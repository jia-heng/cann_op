#!/usr/bin/env python
"""Measure the per-kernel device-time floor on this box.

Why: the small cases (c12 and c15-c19) spend 2.9-4.9 us in Pass2 while Pass2
only moves ~1.3 MB, which at the bandwidth this operator reaches elsewhere
would take well under 1 us.  If the fixed cost of a launch is ~2 us of device
time, then those cases are overhead-dominated and the only lever left is
launching fewer kernels, not making each one faster.

Three measurements:
  1. grid cost: the same vectorized kernel over a fixed tiny buffer, launched
     on 1..64 blocks.  Isolates the cost of the launch and block dispatch.
  2. size cost: a contiguous fp32 copy at sizes bracketing the Pass2 traffic
     of the small cases.  The intercept is the fixed cost, the slope is the
     achievable streaming bandwidth.
  3. a scalar-store kernel, kept because it is what a naive "nop kernel"
     measures -- its per-block scalar store costs more than a vector copy, so
     it overstates the floor.  Reported to make that visible rather than
     silently mixing it into the other two.

Usage:
    source /data/jianheng/export.sh
    export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH
    python3 bench_local/launch_floor.py
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

from bench_local.sweep_small import profile_split


@triton.jit
def _scalar_store_kernel(p):
    pid = tl.program_id(0)
    tl.store(p + pid, pid)


@triton.jit
def _tiny_vec_kernel(src, dst, BLK: tl.constexpr):
    """Every block touches the same 1 KB; work is negligible at any grid."""
    offs = tl.arange(0, BLK)
    tl.store(dst + offs, tl.load(src + offs) + 1.0)


@triton.jit
def _copy_kernel(src, dst, n, BLK: tl.constexpr, NC: tl.constexpr):
    pid = tl.program_id(0)
    for i in range(pid * BLK, n, NC * BLK):
        offs = i + tl.arange(0, BLK)
        m = offs < n
        tl.store(dst + offs, tl.load(src + offs, mask=m, other=0), mask=m)


def main():
    print("# 1. grid cost: identical 1 KB of work per block, varying grid")
    src = torch.randn((256,), dtype=torch.float32).npu()
    dst = torch.empty_like(src)
    prev = None
    for grid in (1, 2, 4, 8, 16, 28, 32, 56, 64, 112):
        total, _ = profile_split(
            lambda: _tiny_vec_kernel[(grid,)](src, dst, BLK=256), iters=20
        )
        delta = "" if prev is None else f"  (+{total - prev:5.3f})"
        print(f"  grid={grid:>3}: {total:6.3f} us{delta}")
        prev = total

    print("\n# 2. size cost: contiguous fp32 copy on grid=56")
    pts = []
    for mb in (0.25, 0.5, 1.0, 1.3, 2.0, 4.0, 8.0, 16.0):
        n = int(mb * 1e6 // 4)
        s = torch.randn((n,), dtype=torch.float32).npu()
        d = torch.empty_like(s)
        total, _ = profile_split(
            lambda: _copy_kernel[(56,)](s, d, n, BLK=2048, NC=56), iters=20
        )
        rw = 2 * n * 4 / 1e6
        pts.append((rw, total))
        # MB/us == TB/s
        print(
            f"  {mb:>5.2f} MB (r+w {rw:>5.2f} MB): {total:6.3f} us"
            f"  -> {rw / total:5.2f} TB/s"
        )
    # least squares on time = a + b * bytes
    nn = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    b = (nn * sxy - sx * sy) / (nn * sxx - sx * sx)
    a = (sy - b * sx) / nn
    print(
        f"  fit: time = {a:.3f} us + {b:.4f} us/MB"
        f"   -> fixed cost {a:.2f} us, marginal {1 / b:.2f} TB/s"
    )

    print("\n# 3. scalar store per block (what a naive nop kernel measures)")
    out = torch.zeros((128,), dtype=torch.int32).npu()
    for grid in (1, 16, 28, 56):
        total, _ = profile_split(lambda: _scalar_store_kernel[(grid,)](out), iters=20)
        print(f"  grid={grid:>3}: {total:6.3f} us")


if __name__ == "__main__":
    main()
