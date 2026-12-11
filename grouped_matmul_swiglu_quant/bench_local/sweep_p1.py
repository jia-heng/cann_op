#!/usr/bin/env python
"""Sweep Pass1 configs (var, BM, BN, BK, ns, grid_mode) on a single case.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/sweep_p1.py 3
"""
import csv
import glob
import os
import shutil
import importlib
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

mod = importlib.import_module("cann_bench.grouped_matmul_swiglu_quant")
from bench_local.prof_one import CASES, make_group_list, reference


def profile_p1(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="sweep_gmsq_")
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

    p1_us = 0.0
    p2_us = 0.0
    mac_r = ""
    mte2_r = ""
    for r in rows:
        name = r.get("Name") or r.get("Op Name") or ""
        dur = float(r["Duration(us)"]) if r.get("Duration(us)") else float(r.get("Duration(ns)", 0)) / 1000.0
        if "pass2" in name:
            p2_us += dur
        else:
            p1_us += dur
            mac_r = r.get("aic_mac_ratio", "")
            mte2_r = r.get("aic_mte2_ratio", "")
    return p1_us / iters, p2_us / iters, mac_r, mte2_r


CANDIDATES = {
    1: [
        (3, 16, 256, 128, 2),  # baseline
        (3, 16, 256, 256, 2),
        (3, 16, 256, 256, 3),
        (3, 16, 128, 256, 2),
        (3, 16, 128, 256, 3),
        (3, 16, 128, 512, 2),
        (3, 16, 64, 256, 3),
    ],
    3: [
        (3, 64, 256, 256, 2),   # baseline
        (3, 64, 256, 256, 3),
        (3, 128, 128, 256, 2),
        (3, 128, 128, 256, 3),
        (3, 128, 128, 128, 3),
        (3, 128, 64, 256, 3),
        (4, 128, 256, 256, 3),
    ],
    4: [
        (4, 128, 256, 256, 3),  # baseline
        (3, 128, 128, 256, 2),
        (3, 128, 128, 256, 3),
        (3, 256, 64, 256, 2),
        (3, 256, 64, 256, 3),
        (3, 64, 256, 256, 3),
    ],
    10: [
        (3, 128, 128, 256, 2),  # baseline
        (3, 128, 128, 256, 3),
        (3, 64, 256, 256, 2),
        (3, 128, 64, 256, 3),
        (3, 128, 128, 512, 2),
    ],
}


def main():
    cid = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    M, K, N, E, E_eff = CASES[cid]
    group_list = make_group_list(M, E, E_eff)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    y_ref, ys_ref = reference(x, w, ws, xs, group_list)

    key = (M, K, N, E, E_eff)
    print(f"=== Sweep case {cid}: M={M} K={K} N={N} E={E} ===")
    for cfg in CANDIDATES[cid]:
        mod._CONFIG_TABLE[key] = cfg
        mod._META_CACHE.clear()
        # adjust P2 BH to match BN when STORE_I8 (var 3/4)
        var, BM, BN, BK, ns = cfg
        if (M, K, N) in mod._P2_TABLE and var in (3, 4):
            br, _bh, pw, pg = mod._P2_TABLE[(M, K, N)]
            mod._P2_TABLE[(M, K, N)] = (br, BN, pw, pg)
        try:
            y, ys = mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list)
            torch.npu.synchronize()
            diff_y = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
            gt1 = int((diff_y > 1).sum())
            rel_ys = float(((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max())
            p1, p2, mac_r, mte2_r = profile_p1(
                lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list),
                iters=10, warmup=3,
            )
            print(
                f"  cfg={cfg}  p1={p1:7.2f} us  p2={p2:5.2f} us  tot={p1+p2:7.2f} us  "
                f"mac={mac_r} mte2={mte2_r}  gt1={gt1} rel_ys={rel_ys:.2e}"
            )
        except Exception as e:
            print(f"  cfg={cfg}  FAILED: {type(e).__name__}: {str(e)[:120]}")


if __name__ == "__main__":
    main()
