#!/usr/bin/env python
"""Single-case accuracy + device-time + PipeUtilization profiler for grouped_matmul_swiglu_quant.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/prof_one.py 4
    python3 bench_local/prof_one.py 1 20
"""
import csv
import glob
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

import cann_bench

# (M, K, N, E, E_eff)
CASES = {
    1: (128, 7168, 4096, 8, 8),
    2: (256, 7168, 4096, 8, 8),
    3: (1024, 7168, 4096, 8, 8),
    4: (2048, 7168, 4096, 8, 8),
    5: (4096, 7168, 4096, 8, 8),
    6: (512, 7168, 4096, 8, 8),
    7: (128, 7168, 4096, 8, 6),
    8: (512, 7168, 4096, 16, 16),
    9: (32, 4096, 10240, 8, 8),
    10: (1024, 3584, 2816, 8, 8),
    11: (256, 4096, 4096, 1, 1),
    12: (64, 256, 512, 2, 2),
    13: (1024, 2048, 4096, 4, 4),
    14: (2048, 4096, 4096, 16, 16),
    15: (1009, 1024, 1024, 4, 4),
    16: (512, 1040, 1024, 4, 4),
    17: (512, 1024, 1056, 4, 4),
    18: (512, 1024, 1024, 4, 4),
    19: (1024, 512, 2048, 8, 8),
    20: (1024, 4096, 4096, 8, 8),
}


def make_group_list(M: int, E: int, E_eff: int):
    base = M // E_eff
    rem = M - base * E_eff
    counts = [base + (1 if i < rem else 0) for i in range(E_eff)] + [0] * (E - E_eff)
    ends = []
    acc = 0
    for c in counts:
        acc += c
        ends.append(acc)
    return ends


def reference(x, weight, weight_scale, x_scale, group_list):
    M, K = x.shape
    E, _, N = weight.shape
    H = N // 2
    y_ref = torch.empty((M, H), dtype=torch.int8, device=x.device)
    ys_ref = torch.empty((M,), dtype=torch.float32, device=x.device)
    s = 0
    for e, end in enumerate(group_list):
        if end == s:
            continue
        # compute in float64/int32 on NPU/CPU for exact integer matmul
        xe = x[s:end].float()
        we = weight[e].float()
        # Use float32 matmul on NPU; int8 inputs in [-127, 127] with K<=7168
        # can exceed 2^24 in float32 if all max, so use CPU int64 for exactness
        mm = torch.matmul(x[s:end].cpu().to(torch.int64), weight[e].cpu().to(torch.int64)).to(
            device=x.device, dtype=torch.float32
        )
        deq = mm * x_scale[s:end, None] * weight_scale[e, None, :]
        left = deq[:, :H]
        right = deq[:, H:]
        act = left * torch.sigmoid(left) * right
        amax = act.abs().amax(dim=-1).clamp_min(1.1754944e-38)
        ysc = amax / 127.0
        q = act / ysc[:, None]
        qi = torch.where(q >= 0.0, torch.floor(q + 0.5), -torch.floor(0.5 - q))
        qi = qi.clamp(-128.0, 127.0).to(torch.int8)
        y_ref[s:end] = qi
        ys_ref[s:end] = ysc
        s = end
    return y_ref, ys_ref


def profile_one(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="prof_gmsq_")
    exp = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=exp,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out),
    ) as prof:
        for _ in range(iters):
            fn()
            prof.step()
        torch.npu.synchronize()

    rows = []
    for path in glob.glob(
        os.path.join(out, "*", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv")
    ):
        with open(path, newline="") as fh:
            rows.extend(list(csv.DictReader(fh)))
    shutil.rmtree(out, ignore_errors=True)
    return rows


def main():
    cid = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    M, K, N, E, E_eff = CASES[cid]
    group_list = make_group_list(M, E, E_eff)

    g = torch.Generator().manual_seed(0)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()

    y_ref, ys_ref = reference(x, w, ws, xs, group_list)
    y, ys = cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list)
    torch.npu.synchronize()

    diff_y = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
    max_y = int(diff_y.max())
    gt1 = int((diff_y > 1).sum())
    gt0 = int((diff_y > 0).sum())
    cos_y = float(
        torch.nn.functional.cosine_similarity(
            y.float().flatten(), y_ref.float().flatten(), dim=0
        )
    )
    rel_ys = float(((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max())
    nf_ys = int((~torch.isfinite(ys)).sum())

    print(f"case {cid}: M={M} K={K} N={N} E={E} E_eff={E_eff} group_list={group_list}")
    print(
        f"  acc y : cos={cos_y:.8f} max_abs={max_y} diff>0={gt0}/{y.numel()} diff>1={gt1}/{y.numel()}"
    )
    print(f"  acc ys: max_rel={rel_ys:.6e} nonfinite={nf_ys}")

    rows = profile_one(
        lambda: cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list),
        iters=iters,
    )
    by_name = {}
    for r in rows:
        name = r.get("Name") or r.get("Op Name") or "?"
        by_name.setdefault(name, []).append(r)

    total_us = 0.0
    metric_keys = [
        "Block Dim",
        "aic_mac_ratio",
        "aic_scalar_ratio",
        "aic_mte1_ratio",
        "aic_mte2_ratio",
        "aic_fixpipe_ratio",
        "aiv_vec_ratio",
        "aiv_scalar_ratio",
        "aiv_mte2_ratio",
        "aiv_mte3_ratio",
    ]
    for name, rlist in by_name.items():
        durs = []
        for r in rlist:
            if "Duration(us)" in r and r["Duration(us)"]:
                durs.append(float(r["Duration(us)"]))
            elif "Duration(ns)" in r and r["Duration(ns)"]:
                durs.append(float(r["Duration(ns)"]))
                durs[-1] /= 1000.0
        mean_us = sum(durs) / iters
        total_us += mean_us
        print(f"  kernel: {name}  calls={len(rlist)}  mean={mean_us:.2f} us")
        sample = rlist[len(rlist) // 2]
        parts = []
        for k_ in metric_keys:
            if k_ in sample and sample[k_] not in ("", "N/A"):
                parts.append(f"{k_}={sample[k_]}")
        if parts:
            print("    " + "  ".join(parts))
    print(f"  TOTAL: {total_us:.2f} us")


if __name__ == "__main__":
    main()
