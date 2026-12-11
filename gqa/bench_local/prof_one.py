#!/usr/bin/env python
"""Single-case accuracy + device-time + PipeUtilization profiler.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/prof_one.py 4
    GQA_TLA_C4_PIPE_OFF=1 python3 bench_local/prof_one.py 4
"""
import csv
import glob
import math
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

import cann_bench

CASES = {
    1: (2, 128, 32, 8, 128, 128, torch.float16, True, -1.0),
    4: (4, 256, 64, 8, 128, 256, torch.bfloat16, False, -1.0),
    6: (2, 256, 128, 8, 256, 256, torch.bfloat16, True, -1.0),
    8: (2, 512, 32, 8, 128, 512, torch.float16, True, -1.0),
    9: (2, 256, 64, 8, 128, 256, torch.bfloat16, False, -1.0),
    10: (2, 256, 128, 8, 128, 256, torch.bfloat16, True, -1.0),
    20: (2, 128, 32, 8, 128, 128, torch.bfloat16, True, 0.08838),
}


def reference(q, k, v, scale, causal):
    B, S, Nq, D = q.shape
    Skv, Nkv = k.shape[1], k.shape[2]
    G = Nq // Nkv
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().permute(0, 2, 1, 3).repeat_interleave(G, dim=1)
    vf = v.float().permute(0, 2, 1, 3).repeat_interleave(G, dim=1)
    s = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        i = torch.arange(S, device=s.device)[:, None]
        j = torch.arange(Skv, device=s.device)[None, :]
        s = s.masked_fill(j > i + (Skv - S), float("-inf"))
    o = torch.matmul(torch.softmax(s, dim=-1), vf)
    return o.permute(0, 2, 1, 3).contiguous()


def profile_one(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="prof_one_")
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
    B, S, Nq, Nkv, D, Skv, dt, causal, scale_in = CASES[cid]
    scale = 1.0 / math.sqrt(D) if scale_in <= 0 else scale_in

    g = torch.Generator().manual_seed(0)
    mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dt).npu()
    q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)

    # Accuracy check with zero-initialized output
    ref = reference(q, k, v, scale, causal)
    orig_empty_like = torch.empty_like
    torch.empty_like = lambda t, *a, **kw: orig_empty_like(t, *a, **kw).zero_()
    try:
        o = cann_bench.gqa(q, k, v, scale_in, causal).float()
    finally:
        torch.empty_like = orig_empty_like

    tol = 2e-2 if dt == torch.bfloat16 else 5e-3
    bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
    nf = int((~torch.isfinite(o)).sum())
    max_abs = float((o - ref).abs().max())
    cos = float(
        torch.nn.functional.cosine_similarity(
            torch.nan_to_num(o).flatten(), ref.flatten(), dim=0
        )
    )
    print(
        f"case {cid} B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} "
        f"{str(dt).replace('torch.', '')} causal={causal}"
    )
    print(
        f"  acc: cos={cos:.8f} max_abs={max_abs:.6f} off-by->tol={bad}/{ref.numel()} nonfinite={nf}"
    )

    rows = profile_one(lambda: cann_bench.gqa(q, k, v, scale_in, causal), iters=iters)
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
                durs.append(float(r["Duration(ns)"]) / 1000.0)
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
