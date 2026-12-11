#!/usr/bin/env python
"""Launch ``_gqa_kernel`` directly with a NaN-prefilled output and sweep the knobs.

Everything the dispatcher decides (dtype, M_PER, grid, BLOCK_*) is passed explicitly, so
a column that comes back with ``unwritten > 0`` names the parameter that loses stores.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

from cann_bench.gqa import _gqa_kernel, _pick_config  # noqa: E402


def run(B, S, Nq, Nkv, D, Skv, dtype, causal, m_per, cores=28, runs=2, verbose=False):
    G = Nq // Nkv
    bm, bn, bs, bg, single_kv, _ = _pick_config(S, Skv, G, D, causal)
    g = torch.Generator().manual_seed(0)
    mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
    scale = 1.0 / (D ** 0.5)

    m_blocks = (S + bs - 1) // bs
    _gch = max(1, G // bg)
    if single_kv and m_per > 1:
        chunks = (m_blocks + m_per - 1) // m_per
    else:
        m_per = 1
        chunks = m_blocks
    total_tasks = B * Nkv * _gch * chunks
    grid = (min(cores, total_tasks),)

    out_n = []
    for _ in range(runs):
        out = torch.empty_like(q).fill_(float("nan"))
        _gqa_kernel[grid](
            q, k, v, out, scale,
            QSB=q.stride(0), QSS=q.stride(1), QSH=q.stride(2),
            KSB=k.stride(0), KSS=k.stride(1), KSH=k.stride(2),
            S_C=S, SKV_C=Skv, NKV_C=Nkv, MB_C=m_blocks, CH_C=chunks, GCH_C=_gch,
            TT_C=total_tasks, NC_C=grid[0],
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_S=bs, BLOCK_G=bg,
            GROUP=G, HEAD_DIM=D, IS_CAUSAL=causal,
            EVEN_KV=(Skv % bn == 0), SINGLE_KV=single_kv, M_PER=m_per,
            EVEN_S=(S % bs == 0), EVEN_G=(bg == G),
            num_warps=4, num_stages=2,
        )
        torch.npu.synchronize()
        out_n.append(int((~torch.isfinite(out.float())).sum()))
    tag = (f"{str(dtype).replace('torch.',''):<8} causal={causal!s:<5} m_per={m_per} "
           f"grid={grid[0]:<3} tasks={total_tasks:<4} chunks={chunks} "
           f"bm={bm} bn={bn} bs={bs} bg={bg} single={single_kv}")
    print(f"  {tag} -> unwritten={out_n}")
    return out_n


if __name__ == "__main__":
    f16, bf16 = torch.float16, torch.bfloat16
    print("c1 shape B2 S128 Nq32 Nkv8 D128 Skv128  (dispatcher picks m_per=4)")
    for dt in (f16, bf16, torch.float32):
        for mp in (1, 2, 4, 8):
            for causal in (True, False):
                try:
                    run(2, 128, 32, 8, 128, 128, dt, causal, mp)
                except Exception as e:
                    print(f"  {dt} m_per={mp} causal={causal} FAILED {type(e).__name__}: {e}")

    print("\nc9 shape B2 S256 Nq64 Nkv8 D128 Skv256 (single_kv, m_per from grouping)")
    for dt in (f16, bf16):
        for mp in (1, 2, 4):
            run(2, 256, 64, 8, 128, 256, dt, False, mp)
