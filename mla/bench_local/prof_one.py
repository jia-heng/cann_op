#!/usr/bin/env python3
"""MLA single-case & suite profiler (accuracy + CANN Level1 PipeUtilization).

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/prof_one.py 1          # profile single case
    python3 bench_local/prof_one.py all        # profile full representative suite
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

# Representative MLA cases covering DeepSeek-V2/V3 decode & prefill shapes:
# (B, S, SKV, NQ, NKV, DN, DR, dtype, layout, is_causal, scaleValue)
CASES = {
    # Decode S=1, NQ=128, DN=512, DR=64 (small/med/large batch & SKV)
    1:  (1,  1,   1024, 128, 1, 512, 64, torch.bfloat16, "BSND", False, -1.0),
    2:  (1,  1,   4096, 128, 1, 512, 64, torch.bfloat16, "BSND", False, -1.0),
    3:  (1,  1,   8192, 128, 1, 512, 64, torch.bfloat16, "BSND", False, -1.0),
    4:  (4,  1,   2048, 128, 1, 512, 64, torch.bfloat16, "BSND", False, -1.0),
    5:  (4,  1,   4096, 128, 1, 512, 64, torch.float16,  "BSND", False, -1.0),
    6:  (16, 1,   1024, 128, 1, 512, 64, torch.bfloat16, "BSND", False, -1.0),
    7:  (32, 1,   2048, 128, 1, 512, 64, torch.bfloat16, "BSND", False, -1.0),
    8:  (8,  1,   4096,  64, 1, 512, 64, torch.bfloat16, "BNSD", False, -1.0),
    9:  (2,  1,   4096,  16, 1, 512, 64, torch.float16,  "BSND", False, -1.0),
    # Speculative decode / chunked query S=2,4,8
    10: (4,  4,   2048, 128, 1, 512, 64, torch.bfloat16, "BSND", True,  -1.0),
    11: (2,  8,   4096,  64, 1, 512, 64, torch.bfloat16, "BSND", True,  -1.0),
    # Prefill / absorbed prefill S=64..512
    12: (1, 128,   128,  16, 1, 512, 64, torch.bfloat16, "BSND", True,  -1.0),
    13: (2, 128,   128,  32, 1, 512, 64, torch.bfloat16, "BNSD", True,  -1.0),
    14: (1, 256,   256,  32, 1, 512, 64, torch.float16,  "BSND", True,  -1.0),
    15: (2, 256,  1024,  16, 1, 512, 64, torch.bfloat16, "BSND", True,  -1.0),
    16: (1, 512,   512,  16, 1, 512, 64, torch.bfloat16, "BSND", True,  -1.0),
    # Non-aligned SKV & smaller DN=128
    17: (2,  1,   1500, 128, 1, 512, 64, torch.bfloat16, "BSND", False, -1.0),
    18: (1, 128,  1500,  32, 1, 512, 64, torch.bfloat16, "BSND", True,  -1.0),
    19: (4, 128,   128,  64, 1, 128, 64, torch.bfloat16, "BSND", True,  -1.0),
    20: (8,  1,   8192, 128, 1, 512, 64, torch.float16,  "BSND", False, -1.0),
}


def make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout, seed=0):
    g = torch.Generator().manual_seed(seed)
    mk = lambda *sh: (torch.randn(sh, generator=g, dtype=torch.float32) * 0.25).to(dt).npu()
    if layout == "BSND":
        qn = mk(B, S, NQ, DN)
        qr = mk(B, S, NQ, DR)
        kn = mk(B, SKV, NKV, DN)
        kr = mk(B, SKV, NKV, DR)
    else:
        qn = mk(B, NQ, S, DN)
        qr = mk(B, NQ, S, DR)
        kn = mk(B, NKV, SKV, DN)
        kr = mk(B, NKV, SKV, DR)
    v = kn
    return qn, qr, kn, kr, v


def reference(qn, qr, kn, kr, v, scale, layout, is_causal):
    if layout == "BSND":
        qn_f = qn.float().permute(0, 2, 1, 3)  # [B, NQ, S, DN]
        qr_f = qr.float().permute(0, 2, 1, 3)
        kn_f = kn.float().permute(0, 2, 1, 3)  # [B, NKV, SKV, DN]
        kr_f = kr.float().permute(0, 2, 1, 3)
        v_f = v.float().permute(0, 2, 1, 3)
    else:
        qn_f, qr_f = qn.float(), qr.float()
        kn_f, kr_f, v_f = kn.float(), kr.float(), v.float()

    B, NQ, S, DN = qn_f.shape
    NKV, SKV = kn_f.shape[1], kn_f.shape[2]
    G = NQ // NKV
    kn_f = kn_f.repeat_interleave(G, dim=1)
    kr_f = kr_f.repeat_interleave(G, dim=1)
    v_f = v_f.repeat_interleave(G, dim=1)

    q_cat = torch.cat([qn_f, qr_f], dim=-1)
    k_cat = torch.cat([kn_f, kr_f], dim=-1)
    scores = torch.matmul(q_cat, k_cat.transpose(-1, -2)) * scale
    if is_causal:
        i = torch.arange(S, device=scores.device)[:, None]
        j = torch.arange(SKV, device=scores.device)[None, :]
        scores = scores.masked_fill(j > i + (SKV - S), float("-inf"))
    p = torch.softmax(scores, dim=-1)
    o = torch.matmul(p, v_f)
    if layout == "BSND":
        o = o.permute(0, 2, 1, 3).contiguous()
    return o


def profile_one(fn, iters=15, warmup=4):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="mla_prof_")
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


def run_case(cid, iters=15, verbose=True):
    B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
    scale = 1.0 / math.sqrt(DN + DR) if scale_in <= 0 else scale_in
    qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)

    ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
    o = cann_bench.mla(qn, qr, kn, kr, v, NKV, scale_in, layout, causal).float()

    tol = 2e-2 if dt == torch.bfloat16 else 5e-3
    bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
    nf = int((~torch.isfinite(o)).sum())
    max_abs = float((o - ref).abs().max())
    cos = float(
        torch.nn.functional.cosine_similarity(
            torch.nan_to_num(o).flatten(), ref.flatten(), dim=0
        )
    )

    rows = profile_one(
        lambda: cann_bench.mla(qn, qr, kn, kr, v, NKV, scale_in, layout, causal),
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
        "aic_mte1_ratio",
        "aic_mte2_ratio",
        "aic_fixpipe_ratio",
        "aiv_vec_ratio",
        "aiv_mte2_ratio",
        "aiv_mte3_ratio",
    ]
    k_summary = []
    for name, rlist in by_name.items():
        durs = []
        for r in rlist:
            if "Duration(us)" in r and r["Duration(us)"]:
                durs.append(float(r["Duration(us)"]))
            elif "Duration(ns)" in r and r["Duration(ns)"]:
                durs.append(float(r["Duration(ns)"]) / 1000.0)
        mean_us = sum(durs) / iters
        total_us += mean_us
        sample = rlist[len(rlist) // 2]
        parts = [f"{k_}={sample[k_]}" for k_ in metric_keys if k_ in sample and sample[k_] not in ("", "N/A")]
        k_summary.append((name, len(rlist), mean_us, " ".join(parts)))

    dt_s = "bf16" if dt == torch.bfloat16 else "fp16"
    if verbose:
        print(
            f"c{cid:02d} B{B} S{S} SKV{SKV} NQ{Nq if False else NQ} DN{DN} DR{DR} {dt_s} {layout} causal={causal}"
        )
        print(
            f"  acc: cos={cos:.8f} max_abs={max_abs:.6f} bad={bad}/{ref.numel()} nf={nf}"
        )
        for name, calls, mean_us, mstr in k_summary:
            print(f"  kernel: {name} calls={calls} mean={mean_us:.2f} us")
            if mstr:
                print(f"    {mstr}")
        print(f"  TOTAL: {total_us:.2f} us")
    else:
        main_k = max(k_summary, key=lambda x: x[2]) if k_summary else ("?", 0, 0.0, "")
        print(
            f"c{cid:02d} | B{B:<2} S{S:<3} SKV{SKV:<4} NQ{NQ:<3} DN{DN:<3} {dt_s} {layout} C={int(causal)} | "
            f"{total_us:7.2f} us | cos={cos:.7f} max={max_abs:.5f} bad={bad:<4} nf={nf} | {main_k[3]}"
        )
    return total_us, cos, max_abs, bad, nf


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "1"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    if arg == "all":
        for cid in sorted(CASES):
            run_case(cid, iters=iters, verbose=False)
    else:
        for tok in arg.split(","):
            run_case(int(tok), iters=iters, verbose=True)


if __name__ == "__main__":
    main()
