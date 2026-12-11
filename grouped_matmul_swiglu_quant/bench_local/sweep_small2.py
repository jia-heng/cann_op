#!/usr/bin/env python
"""Round 2 for the small-K cases: Split-K, BK/ns/num_warps, and a Pass2 sweep.

Round 1 (sweep_small.py) ruled out finer m-tiling: with BM=128 covering a whole
expert, the weight slice is read exactly once, so halving BM doubles weight
traffic and Pass1 gets slower even though more cores are busy.  What is left:

  (a) Split-K (var=7) raises parallelism without duplicating weight reads
      (each core takes a K partition).  Guard needs K % (2*BK) == 0, H a power
      of two, H <= 2048 -> applies to c15/c18/c19 (+c11/c13), not c16/c17.
  (b) BK / num_stages / num_warps on Pass1, to get more outstanding MTE2.
  (c) Pass2 (BR, BH, num_warps) which is 23-31% of these cases.

Usage:
    source /data/jianheng/export.sh
    export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH
    python3 bench_local/sweep_small2.py p1 15 18 19
    python3 bench_local/sweep_small2.py p2 15 16 17 18 19
"""
import importlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton

mod = importlib.import_module("cann_bench.grouped_matmul_swiglu_quant")
from bench_local.prof_one import CASES, make_group_list, reference
from bench_local.sweep_small import profile_split, tile_count


def make_inputs(cid):
    M, K, N, E, E_eff = CASES[cid]
    group_list = make_group_list(M, E, E_eff)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    return M, K, N, E, E_eff, group_list, x, w, ws, xs


def check(y, ys, y_ref, ys_ref):
    diff = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
    gt1 = int((diff > 1).sum())
    gt0 = int((diff > 0).sum())
    rel = float(((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max())
    nf = int((~torch.isfinite(ys)).sum())
    return (gt1 == 0 and rel < 1e-4 and nf == 0), gt0, gt1, rel


# (var, BM, BN, BK, ns) or (var, BM, BN, BK, ns, num_warps)
P1_CANDIDATES = {
    15: [
        (0, 128, 128, 256, 3),            # current
        (0, 128, 128, 512, 2),
        (0, 128, 128, 256, 2),
        (0, 128, 128, 256, 4),
        (0, 128, 256, 256, 3),
        (0, 128, 128, 256, 3, 2),
        (0, 128, 128, 256, 3, 8),
        (7, 128, 128, 256, 3),            # Split-K SK=2
        (7, 128, 128, 256, 2),
        (7, 128, 256, 256, 3),
    ],
    16: [
        (0, 128, 128, 128, 3),            # current
        (0, 128, 128, 128, 2),
        (0, 128, 128, 128, 4),
        (0, 128, 256, 128, 3),
        (0, 128, 128, 256, 3),
        (0, 128, 128, 128, 3, 2),
        (0, 128, 128, 128, 3, 8),
    ],
    17: [
        (0, 128, 128, 256, 3),            # best of round 1
        (0, 128, 128, 256, 2),
        (0, 128, 128, 256, 4),
        (0, 128, 128, 512, 2),
        (0, 128, 256, 256, 3),
        (0, 128, 128, 256, 3, 2),
        (0, 128, 128, 256, 3, 8),
    ],
    18: [
        (0, 128, 128, 256, 3),            # best of round 1
        (0, 128, 128, 256, 2),
        (0, 128, 128, 256, 4),
        (0, 128, 128, 512, 2),
        (0, 128, 256, 256, 3),
        (0, 128, 128, 256, 3, 2),
        (0, 128, 128, 256, 3, 8),
        (7, 128, 128, 256, 3),            # Split-K SK=2
        (7, 128, 128, 256, 2),
        (7, 128, 256, 256, 3),
    ],
    19: [
        (0, 128, 128, 256, 2),            # best of round 1
        (0, 128, 128, 256, 3),
        (0, 128, 128, 512, 2),
        (0, 128, 128, 256, 2, 2),
        (0, 128, 128, 256, 2, 8),
        (7, 128, 128, 256, 2),            # Split-K SK=2
        (7, 128, 128, 256, 3),
        (7, 128, 256, 256, 2),
    ],
    11: [
        (6, 128, 256, 256, 3),            # current
        (7, 128, 256, 256, 3),
        (7, 128, 128, 256, 3),
        (7, 64, 256, 256, 3),
    ],
    13: [
        (0, 128, 128, 256, 2),            # current
        (7, 128, 128, 256, 2),
        (7, 128, 256, 256, 2),
        (6, 128, 256, 256, 3),
        (5, 128, 256, 256, 3),
    ],
}

# Round 3: widen parallelism in the n direction only.  Shrinking BN raises the
# tile count without duplicating the weight read (each n-block is still read
# once), unlike shrinking BM.  Cost is a narrower MTE2 burst.
# c15 additionally has 253 rows/expert, so BM=128 already forces 2 m-tiles and
# reads the weight twice; BM=256 would read it once.
P1_CANDIDATES3 = {
    15: [
        (0, 128, 128, 256, 4),            # best so far
        (0, 256, 128, 256, 3),
        (0, 256, 64, 256, 3),
        (0, 256, 64, 256, 2),
        (0, 128, 64, 256, 3),
        (0, 128, 32, 256, 3),
    ],
    16: [
        (0, 128, 128, 128, 2),            # best so far
        (0, 128, 64, 128, 2),
        (0, 128, 64, 128, 3),
        (0, 128, 32, 128, 3),
        (3, 128, 64, 128, 2),
    ],
    17: [
        (0, 128, 128, 256, 3, 8),         # best so far
        (0, 128, 64, 256, 3),
        (0, 128, 64, 256, 2),
        (0, 128, 32, 256, 3),
    ],
    18: [
        (0, 128, 128, 256, 2),            # best so far
        (0, 128, 64, 256, 2),
        (0, 128, 64, 256, 3),
        (0, 128, 32, 256, 3),
        (0, 128, 64, 512, 2),
        (3, 128, 64, 256, 2),
    ],
    19: [
        (0, 128, 128, 256, 3),            # best so far
        (0, 128, 64, 256, 3),
        (0, 128, 64, 256, 2),
        (0, 128, 32, 256, 3),
    ],
}

# Round 4: the weight-bandwidth-bound group.  c1 reaches 2.43 TB/s with var=7
# (Split-K) while c7 -- the same shape with E_eff=6 -- only reaches 1.86 TB/s on
# var=3, so the Split-K entry may simply be missing from the table for c2/c6/c7.
# c9 (H=5120) is outside the var=5/6/7 guards, so only var=0/3 apply there.
P1_CANDIDATES4 = {
    7: [
        (3, 32, 256, 256, 3),             # current
        (7, 16, 256, 256, 3),
        (7, 32, 256, 256, 3),
        (7, 16, 256, 256, 2),
        (3, 16, 256, 256, 3),
        (0, 32, 256, 256, 3),
    ],
    2: [
        (3, 32, 256, 256, 3),             # current
        (7, 16, 256, 256, 3),
        (7, 32, 256, 256, 3),
        (7, 16, 256, 256, 2),
        (3, 16, 256, 256, 3),
    ],
    6: [
        (3, 64, 256, 256, 3),             # current
        (7, 32, 256, 256, 3),
        (7, 64, 256, 256, 3),
        (5, 128, 256, 256, 3),
        (6, 128, 256, 256, 3),
        (3, 32, 256, 256, 3),
    ],
    8: [
        (3, 32, 256, 256, 3),             # current
        (7, 32, 256, 256, 3),
        (7, 16, 256, 256, 3),
        (5, 128, 256, 256, 3),
        (6, 128, 256, 256, 3),
    ],
    9: [
        (0, 16, 256, 256, 2),             # current
        (0, 16, 256, 256, 3),
        (0, 32, 256, 256, 2),
        (0, 16, 512, 256, 2),
        (0, 16, 256, 512, 2),
        (3, 16, 256, 256, 2),
    ],
}

# Round 5: c7 is the only bandwidth-bound case with slack (mte2=0.82 vs 0.94
# elsewhere).  Its 48 tiles land on 28 cores as 28+20, so the second wave runs
# at 71% occupancy.  BN=512 halves T_N to 4 -> 24 tiles, a single wave.
P1_CANDIDATES5 = {
    7: [
        (3, 32, 256, 256, 3),             # current: 48 tiles, 2 waves
        (3, 32, 512, 256, 3),             # 24 tiles, 1 wave
        (3, 32, 512, 256, 2),
        (0, 32, 512, 256, 3),
        (3, 64, 256, 256, 3),
        (3, 32, 256, 512, 3),
    ],
    8: [
        (3, 32, 256, 256, 3),             # current
        (3, 32, 512, 256, 3),
        (3, 64, 256, 256, 3),
        (7, 32, 256, 256, 3),
        (0, 32, 256, 256, 3),
    ],
    1: [
        (7, 16, 256, 256, 3),             # current
        (3, 16, 256, 256, 3),
        (7, 16, 512, 256, 3),
        (3, 32, 256, 256, 3),
        (3, 16, 512, 256, 3),
    ],
}

# (BR, BH, num_warps) for Pass2 of var=0 cases
P2_CANDIDATES = [
    (4, 256, 4), (8, 256, 4), (16, 256, 4), (32, 256, 4),
    (8, 512, 4), (16, 512, 4), (32, 512, 4),
    (8, 512, 8), (16, 512, 8), (32, 512, 8),
    (16, 1024, 8), (32, 1024, 8),
]


def run_p1(ids, cand=None):
    cand = cand or P1_CANDIDATES
    aicore, veccore = mod._get_cores()
    print(f"# aicore={aicore} veccore={veccore}")
    for cid in ids:
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_inputs(cid)
        H = N // 2
        y_ref, ys_ref = reference(x, w, ws, xs, gl)
        key = (M, K, N, E, E_eff)
        orig = mod._CONFIG_TABLE.get(key)
        orig_p2 = mod._P2_TABLE.get((M, K, N))
        print(f"\n=== c{cid} P1: M={M} K={K} N={N} H={H} E={E}/{E_eff} ===")
        best = None
        for cfg in cand[cid]:
            var, BM, BN, BK, ns = cfg[:5]
            nw = cfg[5] if len(cfg) > 5 else 0
            tiles, T_N = tile_count(M, N, H, E_eff, var, BM, BN)
            mod._CONFIG_TABLE[key] = cfg
            mod._META_CACHE.clear()
            if orig_p2 is not None:
                br, bh, pw, pg = orig_p2
                mod._P2_TABLE[(M, K, N)] = (br, BN if var == 3 else bh, pw, pg)
            label = f"  var={var} BM={BM:>3} BN={BN:>3} BK={BK:>3} ns={ns} nw={nw or '-'}"
            try:
                y, ys = mod.grouped_matmul_swiglu_quant(x, w, ws, xs, gl)
                torch.npu.synchronize()
                ok, gt0, gt1, rel = check(y, ys, y_ref, ys_ref)
                total, parts = profile_split(
                    lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, gl)
                )
                mark = ""
                if ok and (best is None or total < best[0]):
                    best, mark = (total, cfg), " <<"
                brk = " | ".join(
                    f"{n}={u:.2f}(mac={m},mte2={t})" for n, u, m, t, _v in parts
                )
                print(
                    f"{label} | tiles={tiles:>3} | {total:7.2f} us | "
                    f"{'OK ' if ok else 'BAD'} gt0={gt0} gt1={gt1} rel={rel:.1e}{mark}"
                )
                print(f"      {brk}")
            except Exception as e:
                msg = str(e).replace("\n", " ")[:110]
                print(f"{label} | tiles={tiles:>3} | FAILED: {type(e).__name__}: {msg}")
        if orig is not None:
            mod._CONFIG_TABLE[key] = orig
        if orig_p2 is not None:
            mod._P2_TABLE[(M, K, N)] = orig_p2
        mod._META_CACHE.clear()
        if best:
            print(f"  BEST: {best[1]} -> {best[0]:.2f} us")


def run_p2(ids):
    for cid in ids:
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_inputs(cid)
        H = N // 2
        y_ref, ys_ref = reference(x, w, ws, xs, gl)
        orig_p2 = mod._P2_TABLE.get((M, K, N))
        cfg = mod._CONFIG_TABLE.get((M, K, N, E, E_eff))
        if cfg is None or cfg[0] not in (0, 3):
            print(f"\n=== c{cid} P2: skipped (var={cfg[0] if cfg else '?'}) ===")
            continue
        print(f"\n=== c{cid} P2: M={M} H={H} (var={cfg[0]}, current {orig_p2}) ===")
        best = None
        for BR, BH, NW in P2_CANDIDATES:
            if BH > H:
                continue
            nrb = triton.cdiv(M, BR)
            mod._P2_TABLE[(M, K, N)] = (BR, BH, NW, 112)
            mod._META_CACHE.clear()
            label = f"  BR={BR:>3} BH={BH:>4} nw={NW}  rowblocks={nrb:>4}"
            try:
                y, ys = mod.grouped_matmul_swiglu_quant(x, w, ws, xs, gl)
                torch.npu.synchronize()
                ok, gt0, gt1, rel = check(y, ys, y_ref, ys_ref)
                total, parts = profile_split(
                    lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, gl)
                )
                p2 = sum(u for n, u, *_ in parts if "pass2" in n)
                mark = ""
                if ok and (best is None or p2 < best[0]):
                    best, mark = (p2, (BR, BH, NW)), " <<"
                print(
                    f"{label} | p2={p2:5.2f} us tot={total:7.2f} us | "
                    f"{'OK ' if ok else 'BAD'} gt1={gt1} rel={rel:.1e}{mark}"
                )
            except Exception as e:
                msg = str(e).replace("\n", " ")[:110]
                print(f"{label} | FAILED: {type(e).__name__}: {msg}")
        if orig_p2 is not None:
            mod._P2_TABLE[(M, K, N)] = orig_p2
        mod._META_CACHE.clear()
        if best:
            print(f"  BEST P2: {best[1]} -> {best[0]:.2f} us")


def run_rep(ids, reps=5):
    """Repeat the production config to establish the noise band."""
    print(f"# repeating the shipped config {reps}x per case")
    for cid in ids:
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_inputs(cid)
        mod._META_CACHE.clear()
        runs = []
        for _ in range(reps):
            total, parts = profile_split(
                lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, gl)
            )
            runs.append(total)
        lo, hi, mean = min(runs), max(runs), sum(runs) / len(runs)
        print(
            f"  c{cid:<3} " + " ".join(f"{r:7.2f}" for r in runs)
            + f"  | mean={mean:7.2f} spread={hi - lo:5.2f} ({100 * (hi - lo) / mean:.1f}%)"
        )


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "p1"
    ids = [int(a) for a in sys.argv[2:]] or [15, 16, 17, 18, 19]
    if what == "p2":
        run_p2(ids)
    elif what == "p3":
        run_p1(ids, P1_CANDIDATES3)
    elif what == "p4":
        run_p1(ids, P1_CANDIDATES4)
    elif what == "p5":
        run_p1(ids, P1_CANDIDATES5)
    elif what == "rep":
        run_rep(ids)
    else:
        run_p1(ids)
