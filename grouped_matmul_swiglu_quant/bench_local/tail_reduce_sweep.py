#!/usr/bin/env python
"""Is _gmsq_dual_tail_reduce_kernel's 4.9-5.2 us launch-bound or work-bound?

var=8 (new, used by c2/c6/c7) splits the R = total_tiles % aicore tail tiles
along K across all cube cores, then reduces the int32 partials in a separate
vector kernel.  Measured: Pass1 drops 7.8-10.7 us versus var=3, but the reduce
kernel costs 4.89-5.16 us and gives 40-65% of that back.

Two suspects, and they call for different fixes:
  (a) the 2.29 us fixed per-kernel cost (log/launch_floor.log).  Only fixable
      by folding the reduce into Pass2 -- optimization point 4.1.
  (b) grid_red = min(R * (BM // BR_RED), veccore) at line 1385, with
      BR_RED = min(16, BM).  For the three shipped cases that evaluates to
      16, 32 and 40 programs out of 56 vector cores, so the kernel may simply
      be leaving cores idle.  Fixable by lowering BR_RED -- a one-line change.

This launches the reduce kernel standalone over the real schedule (pulled from
_META_CACHE after one call to the operator) with BR_RED and the grid varied.
Partials are random int32: the reduce reads the same bytes and does the same op
count either way, so timing is faithful even though the output is meaningless.
If the time is flat across grids, (a) dominates and only 4.1 helps.

Usage:
    source /data/jianheng/export.sh
    export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH
    python3 bench_local/tail_reduce_sweep.py 2 6 7
"""
import importlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

mod = importlib.import_module("cann_bench.grouped_matmul_swiglu_quant")
import cann_bench
from bench_local.prof_one import CASES, make_group_list
from bench_local.sweep_small import profile_split


def main():
    ids = [int(a) for a in sys.argv[1:]] or [2, 6, 7]
    aicore, veccore = mod._get_cores()
    print(f"# aicore={aicore} veccore={veccore}")

    for cid in ids:
        M, K, N, E, E_eff = CASES[cid]
        H = N // 2
        gl = make_group_list(M, E, E_eff)
        g = torch.Generator().manual_seed(cid)
        x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
        w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
        ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()

        mod._META_CACHE.clear()
        cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl)
        torch.npu.synchronize()
        cfg = list(mod._META_CACHE.values())[-1]
        var, BM, BN, BK, ns, T_N = cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5]
        extra = cfg[12]
        if var != 8:
            print(f"\n=== c{cid}: var={var}, not a var=8 case -- skipped ===")
            continue
        full_tiles, R, num_slots, num_segs, seg_meta, tail_info = extra

        part_l = torch.randint(
            -(2 ** 20), 2 ** 20, (num_slots, BM, BN), dtype=torch.int32
        ).npu()
        part_r = torch.randint(
            -(2 ** 20), 2 ** 20, (num_slots, BM, BN), dtype=torch.int32
        ).npu()
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        pmax = torch.zeros((T_N, M), dtype=torch.float32, device=x.device)

        # bytes the reduce must move: both partial buffers in, the tail slice of
        # y out, plus the pmax column.
        rd = 2 * num_slots * BM * BN * 4 / 1e6
        wr = R * BM * BN / 1e6
        floor = (rd + wr) / 6.2  # 6.2 TB/s streaming, log/launch_floor.log
        print(
            f"\n=== c{cid}: M={M} H={H} BM={BM} BN={BN} | R={R} slots={num_slots} "
            f"segs={num_segs} | read {rd:.2f} MB write {wr:.2f} MB"
        )
        print(
            f"    traffic floor {floor:.2f} us + 2.29 us launch = {floor + 2.29:.2f} us"
        )

        shipped_br = min(16, BM)
        shipped_grid = min(R * (BM // shipped_br), veccore)
        print(f"    shipped: BR_RED={shipped_br} grid={shipped_grid}")

        for BR_RED in (4, 8, 16, 32):
            if BR_RED > BM:
                continue
            chunks = R * (BM // BR_RED)
            for grid in sorted({min(chunks, veccore), chunks, veccore}):
                if grid == 0 or grid > 4 * veccore:
                    continue
                try:
                    total, _ = profile_split(
                        lambda: mod._gmsq_dual_tail_reduce_kernel[(grid,)](
                            part_l, part_r, ws, xs, y, pmax, tail_info,
                            N, H, M, R, grid,
                            BM=BM, BN=BN, BR_RED=BR_RED,
                            EVEN_M=cfg[10], EVEN_N=(H % BN == 0),
                            num_warps=4,
                        ),
                        iters=20,
                    )
                    mark = " <-- shipped" if (
                        BR_RED == shipped_br and grid == shipped_grid
                    ) else ""
                    print(
                        f"    BR_RED={BR_RED:>2} grid={grid:>3} chunks={chunks:>3}"
                        f" | {total:6.2f} us{mark}"
                    )
                except Exception as e:
                    msg = str(e).replace("\n", " ")[:100]
                    print(
                        f"    BR_RED={BR_RED:>2} grid={grid:>3} | FAILED: "
                        f"{type(e).__name__}: {msg}"
                    )
        mod._META_CACHE.clear()


if __name__ == "__main__":
    main()
