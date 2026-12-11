#!/usr/bin/env python
"""Edge-case coverage for var=8 (dual-acc tail Stream-K), added 2026-12-09.

Why this file exists: var=8 is reachable only through three _CONFIG_TABLE keys
(c2, c6, c7).  `_pick_config`'s heuristic never emits it, and none of the seven
edge cases in verify_all20.py lands on those keys -- `tensor_group_list` and
`uneven_c1_group_list` both key to c1, which is var=7.  So the new host-side
slot/segment schedule in `_build_streamk_schedule` is exercised by exactly
three near-even group lists and nothing else.

What is actually risky in that schedule:
  - `num_slots` / `tile_slot_range` assume every tail tile gets at least one
    (pid, seg) pair; an expert with zero rows shifts `tile_lo` and the
    tile -> (expert, bm, bn) decode in the tail_info loop.
  - the `bm_fast` branch decodes `local` as `bn * mte + bm` instead of
    `bm * T_N + bn`; which branch is taken depends on the row counts.
  - EVEN_M / EVEN_N are passed to both the Stream-K Pass1 and the reduce
    kernel, so a partial m-tile or H % BN != 0 has to be right in two places.
  - the fallback at line 1289 (R == 0, K % BK != 0, total_tiles < aicore) must
    actually downgrade to var=3 rather than build an empty schedule.

Each row below forces var=8 into the table for its own shape, runs the real
entry point, then reads back `_META_CACHE` to report which variant was really
used -- so a silent downgrade shows up as `var=3` instead of passing as if it
had tested var=8.

Usage:
    source /data/jianheng/export.sh
    export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH
    python3 bench_local/verify_var8.py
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
import cann_bench
from bench_local.prof_one import reference

# name, M, K, N, E, group_list (cumsum), (var,BM,BN,BK,ns), non_contig, as_tensor,
# expected variant after the guards
SPECS = [
    # control: even rows, 64 tiles on 28 cores -> R=8, takes var=8
    ("even_rows", 256, 2048, 2048, 4, [64, 128, 192, 256],
     (8, 32, 128, 256, 3), False, False, 8),
    # empty experts shift tile_lo and the tail_info expert decode
    ("empty_mid_experts", 256, 2048, 2048, 4, [128, 128, 128, 256],
     (8, 32, 128, 256, 3), False, False, 8),
    ("empty_first_expert", 256, 2048, 2048, 4, [0, 96, 192, 256],
     (8, 32, 128, 256, 3), False, False, 8),
    ("empty_last_expert", 256, 2048, 2048, 4, [96, 176, 256, 256],
     (8, 32, 128, 256, 3), False, False, 8),
    # heavily uneven rows -> partial m-tiles, EVEN_M False in two kernels
    ("uneven_rows", 250, 2048, 2048, 4, [40, 101, 173, 250],
     (8, 32, 128, 256, 3), False, False, 8),
    ("one_row_expert", 256, 2048, 2048, 4, [1, 86, 171, 256],
     (8, 32, 128, 256, 3), False, False, 8),
    # H % BN != 0 -> EVEN_N False in Pass1, reduce and Pass2
    ("unaligned_H", 256, 2048, 2080, 4, [64, 128, 192, 256],
     (8, 32, 128, 256, 3), False, False, 8),
    # input plumbing
    ("non_contig_x", 256, 2048, 2048, 4, [64, 128, 192, 256],
     (8, 32, 128, 256, 3), True, False, 8),
    ("tensor_group_list", 256, 2048, 2048, 4, [64, 128, 192, 256],
     (8, 32, 128, 256, 3), False, True, 8),
    # the three fallback conditions must downgrade to var=3, not build a
    # schedule with R=0 slots
    ("fallback_R0", 256, 2048, 3584, 4, [64, 128, 192, 256],
     (8, 64, 128, 256, 3), False, False, 3),
    ("fallback_K_not_mult_BK", 256, 2000, 2048, 4, [64, 128, 192, 256],
     (8, 32, 128, 256, 3), False, False, 3),
    ("fallback_few_tiles", 64, 2048, 1024, 2, [32, 64],
     (8, 32, 256, 256, 3), False, False, 3),
]


def tiles_of(M, N, H, gl, BM, BN):
    rows, prev = [], 0
    for c in gl:
        rows.append(c - prev)
        prev = c
    T_N = triton.cdiv(H, BN)
    return sum(triton.cdiv(r, BM) * T_N for r in rows if r > 0), T_N


def main():
    aicore, _ = mod._get_cores()
    print(f"# aicore={aicore}")
    all_ok = True

    for (name, M, K, N, E, gl, cfg, non_contig, as_tensor, want) in SPECS:
        H = N // 2
        E_eff = sum(1 for i, c in enumerate(gl) if c - (gl[i - 1] if i else 0) > 0)
        key = (M, K, N, E, E_eff)
        had = key in mod._CONFIG_TABLE
        orig = mod._CONFIG_TABLE.get(key)
        orig_p2 = mod._P2_TABLE.get((M, K, N))
        mod._CONFIG_TABLE[key] = cfg
        mod._P2_TABLE[(M, K, N)] = (16, cfg[2], 4, 112)
        mod._META_CACHE.clear()

        g = torch.Generator().manual_seed(7)
        x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
        if non_contig:
            x = x.t().contiguous().t()
        w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
        ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        gl_in = torch.tensor(gl, dtype=torch.int64, device=x.device) if as_tensor else gl

        tiles, T_N = tiles_of(M, N, H, gl, cfg[1], cfg[2])
        info = f"tiles={tiles} T_N={T_N} R={tiles % aicore}"
        try:
            y_ref, ys_ref = reference(x, w, ws, xs, gl)
            y, ys = cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl_in)
            torch.npu.synchronize()

            used = "?"
            for v in mod._META_CACHE.values():
                used = v[0]
            diff = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
            gt1 = int((diff > 1).sum())
            cos = float(
                torch.nn.functional.cosine_similarity(
                    y.float().flatten(), y_ref.float().flatten(), dim=0
                )
            )
            rel_ys = float(((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max())
            nf = int((~torch.isfinite(ys)).sum())
            acc_ok = cos >= 0.9995 and gt1 == 0 and rel_ys < 1e-4 and nf == 0
            var_ok = used == want
            ok = acc_ok and var_ok
            all_ok &= ok
            note = "" if var_ok else f"  <-- expected var={want}, got var={used}"
            print(
                f"  {name:24s} var={used} {info:28s} | cos={cos:.7f} gt1={gt1} "
                f"rel_ys={rel_ys:.2e} nf={nf} {'OK' if ok else 'FAIL'}{note}"
            )
        except Exception as e:
            all_ok = False
            msg = str(e).replace("\n", " ")[:130]
            print(f"  {name:24s} {info:28s} | FAILED: {type(e).__name__}: {msg}")
        finally:
            if had:
                mod._CONFIG_TABLE[key] = orig
            else:
                mod._CONFIG_TABLE.pop(key, None)
            if orig_p2 is not None:
                mod._P2_TABLE[(M, K, N)] = orig_p2
            else:
                mod._P2_TABLE.pop((M, K, N), None)
            mod._META_CACHE.clear()

    print("\nVAR8_ALL_OK=" + str(all_ok))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
