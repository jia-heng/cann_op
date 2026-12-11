#!/usr/bin/env python
"""Sweep configs for the small-K cases (c15-c19) plus c11/c12.

These cases sit 4-6.7x off the compute roofline.  Hypothesis: the tile count
from the _CONFIG_TABLE entry is smaller than (or awkwardly larger than) the
cube-core count, so Pass1 leaves cores idle, and the var=0 fp32 `act`
workspace round-trip makes Pass2 cost 23-31% of the total.

Candidates therefore vary three things:
  - tile granularity (BM, BN) -> total_tiles vs aicore
  - variant: 0 (fp32 ws) / 3 (int8 ws) / 2 (inline quant, needs T_N == 1,
    which removes Pass2 entirely) / 5 (All-N DP) / 6 (All-N tail Stream-K)
  - BK and num_stages

Usage:
    source /data/jianheng/export.sh
    export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH
    python3 bench_local/sweep_small.py            # all of 15..19
    python3 bench_local/sweep_small.py 18 19
"""
import csv
import glob
import importlib
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton

mod = importlib.import_module("cann_bench.grouped_matmul_swiglu_quant")
from bench_local.prof_one import CASES, make_group_list, reference


def profile_split(fn, iters=10, warmup=3):
    """Return (total_us, [(kernel_name, us, mac, mte2, vec)])."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="small_gmsq_")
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

    agg = {}
    for r in rows:
        name = r.get("Name") or r.get("Op Name") or "?"
        dur = (
            float(r["Duration(us)"])
            if r.get("Duration(us)")
            else float(r.get("Duration(ns)", 0)) / 1000.0
        )
        cur = agg.setdefault(name, [0.0, r])
        cur[0] += dur

    parts = []
    total = 0.0
    for name, (dur, sample) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
        us = dur / iters
        total += us
        parts.append(
            (
                name.replace("_gmsq_", "").replace("_kernel", ""),
                us,
                sample.get("aic_mac_ratio", ""),
                sample.get("aic_mte2_ratio", ""),
                sample.get("aiv_vec_ratio", ""),
            )
        )
    return total, parts


def tile_count(M, N, H, E_eff, var, BM, BN):
    """Replicate the module's tile accounting so each row can be explained."""
    rows_per_e = []
    base, rem = M // E_eff, M % E_eff
    for i in range(E_eff):
        rows_per_e.append(base + (1 if i < rem else 0))
    T_N = triton.cdiv(N, BN) if var in (5, 6) else triton.cdiv(H, BN)
    return sum(triton.cdiv(r, BM) * T_N for r in rows_per_e), T_N


# (var, BM, BN, BK, ns) candidates.  First entry of each list is the current
# _CONFIG_TABLE setting.
CANDIDATES = {
    # c15 M=1009 K=1024 N=1024 H=512 E=4 -> 253 rows/expert
    15: [
        (0, 128, 128, 256, 3),
        (0, 64, 128, 256, 3),
        (0, 32, 128, 256, 3),
        (3, 128, 128, 256, 3),
        (3, 64, 128, 256, 3),
        (2, 32, 512, 256, 3),
        (2, 16, 512, 256, 3),
        (5, 128, 256, 256, 3),
        (6, 128, 256, 256, 3),
        (6, 64, 256, 256, 3),
    ],
    # c16 M=512 K=1040 N=1024 H=512 E=4 -> 128 rows/expert; K not 128-aligned
    16: [
        (0, 128, 128, 128, 3),
        (0, 64, 128, 128, 3),
        (0, 32, 128, 128, 3),
        (3, 128, 128, 128, 3),
        (3, 64, 128, 128, 3),
        (2, 32, 512, 128, 3),
        (2, 16, 512, 128, 3),
        (5, 128, 256, 128, 3),
        (5, 64, 256, 128, 3),
    ],
    # c17 M=512 K=1024 N=1056 H=528 E=4 -> 128 rows/expert; N not 256-aligned
    17: [
        (0, 128, 128, 128, 3),
        (0, 128, 128, 256, 3),
        (0, 64, 128, 256, 3),
        (0, 32, 128, 256, 3),
        (3, 128, 128, 256, 3),
        (3, 64, 128, 256, 3),
        (2, 32, 1024, 256, 3),
        (2, 16, 1024, 256, 3),
    ],
    # c18 M=512 K=1024 N=1024 H=512 E=4 -> 128 rows/expert
    18: [
        (0, 128, 128, 128, 3),
        (0, 128, 128, 256, 3),
        (0, 64, 128, 256, 3),
        (0, 32, 128, 256, 3),
        (0, 64, 64, 256, 3),
        (3, 128, 128, 256, 3),
        (3, 64, 128, 256, 3),
        (2, 32, 512, 256, 3),
        (2, 16, 512, 256, 3),
        (5, 64, 256, 256, 3),
        (6, 64, 256, 256, 3),
    ],
    # c19 M=1024 K=512 N=2048 H=1024 E=8 -> 128 rows/expert
    19: [
        (0, 128, 128, 128, 2),
        (0, 128, 128, 256, 2),
        (0, 64, 128, 256, 2),
        (0, 128, 256, 256, 2),
        (0, 32, 128, 256, 2),
        (3, 128, 128, 256, 2),
        (3, 64, 128, 256, 2),
        (2, 16, 1024, 256, 2),
        (5, 128, 256, 256, 2),
        (6, 128, 256, 256, 2),
    ],
    # c11 M=256 K=4096 N=4096 H=2048 E=1 -> 256 rows (single expert)
    11: [
        (6, 128, 256, 256, 3),
        (5, 128, 256, 256, 3),
        (6, 64, 256, 256, 3),
        (6, 32, 256, 256, 3),
        (5, 64, 256, 256, 3),
        (3, 64, 256, 256, 3),
        (3, 32, 256, 256, 3),
    ],
    # c12 M=64 K=256 N=512 H=256 E=2 -> 32 rows/expert (launch-floor bound)
    12: [
        (2, 16, 256, 256, 2),
        (2, 32, 256, 256, 2),
        (2, 16, 256, 128, 2),
        (0, 16, 256, 256, 2),
    ],
}


def main():
    ids = [int(a) for a in sys.argv[1:]] or [15, 16, 17, 18, 19]
    aicore, veccore = mod._get_cores()
    print(f"# aicore={aicore} veccore={veccore}")

    for cid in ids:
        M, K, N, E, E_eff = CASES[cid]
        H = N // 2
        group_list = make_group_list(M, E, E_eff)
        g = torch.Generator().manual_seed(0)
        x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
        w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
        ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        y_ref, ys_ref = reference(x, w, ws, xs, group_list)

        key = (M, K, N, E, E_eff)
        orig_cfg = mod._CONFIG_TABLE.get(key)
        orig_p2 = mod._P2_TABLE.get((M, K, N))
        print(f"\n=== c{cid}: M={M} K={K} N={N} H={H} E={E}/{E_eff} ===")

        best = None
        for cfg in CANDIDATES[cid]:
            var, BM, BN, BK, ns = cfg
            tiles, T_N = tile_count(M, N, H, E_eff, var, BM, BN)
            waves = triton.cdiv(tiles, aicore)
            util = tiles / (waves * aicore)
            mod._CONFIG_TABLE[key] = cfg
            mod._META_CACHE.clear()
            if orig_p2 is not None:
                br, bh, pw, pg = orig_p2
                mod._P2_TABLE[(M, K, N)] = (br, BN if var == 3 else bh, pw, pg)
            try:
                y, ys = mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list)
                torch.npu.synchronize()
                diff = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
                gt1 = int((diff > 1).sum())
                gt0 = int((diff > 0).sum())
                rel_ys = float(
                    ((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max()
                )
                nf = int((~torch.isfinite(ys)).sum())
                ok = gt1 == 0 and rel_ys < 1e-4 and nf == 0
                total, parts = profile_split(
                    lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list)
                )
                brk = " | ".join(
                    f"{n}={u:.2f}(mac={m},mte2={t},vec={v})" for n, u, m, t, v in parts
                )
                flag = "OK " if ok else "BAD"
                mark = ""
                if ok and (best is None or total < best[0]):
                    best, mark = (total, cfg), " <<"
                print(
                    f"  var={var} BM={BM:>3} BN={BN:>4} BK={BK:>3} ns={ns} | "
                    f"tiles={tiles:>4} T_N={T_N} waves={waves} util={util:.2f} | "
                    f"{total:7.2f} us | {flag} gt0={gt0} gt1={gt1} rel_ys={rel_ys:.1e}{mark}"
                )
                print(f"      {brk}")
            except Exception as e:
                print(
                    f"  var={var} BM={BM:>3} BN={BN:>4} BK={BK:>3} ns={ns} | "
                    f"tiles={tiles:>4} | FAILED: {type(e).__name__}: {str(e)[:100]}"
                )

        if orig_cfg is not None:
            mod._CONFIG_TABLE[key] = orig_cfg
        if orig_p2 is not None:
            mod._P2_TABLE[(M, K, N)] = orig_p2
        mod._META_CACHE.clear()
        if best:
            print(f"  BEST: {best[1]} -> {best[0]:.2f} us")


if __name__ == "__main__":
    main()
