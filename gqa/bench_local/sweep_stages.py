#!/usr/bin/env python
"""Which launch knob stops the lost stores: num_stages, num_warps, or the task loop.

Launches ``_gqa_kernel`` on the fp16 shapes that lose stores and reports how many output
elements keep the NaN pre-fill (i.e. were never stored) for each combination.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

from cann_bench.gqa import _gqa_kernel, _pick_config  # noqa: E402


def launch(B, S, Nq, Nkv, D, Skv, dtype, causal, m_per, cores, stages, warps, runs=3):
    G = Nq // Nkv
    bm, bn, bs, bg, single_kv, _ = _pick_config(S, Skv, G, D, causal)
    g = torch.Generator().manual_seed(0)
    mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
    scale = 1.0 / (D ** 0.5)
    m_blocks = (S + bs - 1) // bs
    gch = max(1, G // bg)
    if single_kv and m_per > 1:
        chunks = (m_blocks + m_per - 1) // m_per
    else:
        m_per = 1
        chunks = m_blocks
    total = B * Nkv * gch * chunks
    grid = (min(cores, total), )
    res = []
    for _ in range(runs):
        out = torch.empty_like(q).fill_(float("nan"))
        _gqa_kernel[grid](
            q, k, v, out, scale,
            QSB=q.stride(0), QSS=q.stride(1), QSH=q.stride(2),
            KSB=k.stride(0), KSS=k.stride(1), KSH=k.stride(2),
            S_C=S, SKV_C=Skv, NKV_C=Nkv, MB_C=m_blocks, CH_C=chunks, GCH_C=gch,
            TT_C=total, NC_C=grid[0],
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_S=bs, BLOCK_G=bg,
            GROUP=G, HEAD_DIM=D, IS_CAUSAL=causal,
            EVEN_KV=(Skv % bn == 0), SINGLE_KV=single_kv, M_PER=m_per,
            EVEN_S=(S % bs == 0), EVEN_G=(bg == G),
            num_warps=warps, num_stages=stages,
        )
        torch.npu.synchronize()
        res.append(int((~torch.isfinite(out.float())).sum()))
    return res, grid[0], total


SHAPES = {
    "c1-fp16-causal": (2, 128, 32, 8, 128, 128, torch.float16, True, 4),
    "c1-fp16-noncausal": (2, 128, 32, 8, 128, 128, torch.float16, False, 4),
    "c9-fp16-noncausal": (2, 256, 64, 8, 128, 256, torch.float16, False, 1),
    "c1-bf16-causal": (2, 128, 32, 8, 128, 128, torch.bfloat16, True, 4),
}

if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for name, (B, S, Nq, Nkv, D, Skv, dt, causal, mp) in SHAPES.items():
        if only and only != name:
            continue
        print(f"\n=== {name}")
        for stages in (1, 2, 3):
            for warps in (1, 4):
                try:
                    res, grid, total = launch(B, S, Nq, Nkv, D, Skv, dt, causal, mp,
                                              28, stages, warps)
                    print(f"  stages={stages} warps={warps} grid={grid} tasks={total}"
                          f" -> unwritten={res}")
                except Exception as exc:
                    print(f"  stages={stages} warps={warps} FAILED "
                          f"{type(exc).__name__}: {str(exc)[:80]}")
        # one task per program: no residual task loop at all
        for stages in (1, 2):
            try:
                res, grid, total = launch(B, S, Nq, Nkv, D, Skv, dt, causal, mp,
                                          100000, stages, 4)
                print(f"  stages={stages} warps=4 grid=total={total} (no task loop)"
                      f" -> unwritten={res}")
            except Exception as exc:
                print(f"  grid=total stages={stages} FAILED {type(exc).__name__}:"
                      f" {str(exc)[:80]}")
