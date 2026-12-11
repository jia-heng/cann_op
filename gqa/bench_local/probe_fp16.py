#!/usr/bin/env python
"""Pin down the fp16 lost-store trigger.

probe A: fp16 q/k/v but an fp32 output buffer -- is the loss in the fp16 store?
probe B: one program, one task -- is it a multi-core race or per-program?
probe C: scale down B / S / grid to find the smallest failing launch.
probe D: fp16 inputs cast to bf16 inside the host, bf16 output (the fallback option).
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

from cann_bench.gqa import _gqa_kernel, _pick_config  # noqa: E402


def go(B, S, Nq, Nkv, D, Skv, dtype, causal, m_per=1, cores=28, out_dtype=None,
       runs=3, label=""):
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
    od = out_dtype or dtype
    res = []
    for _ in range(runs):
        out = torch.full((B, S, Nq, D), float("nan"), dtype=od).npu()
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
            num_warps=4, num_stages=2,
        )
        torch.npu.synchronize()
        res.append(int((~torch.isfinite(out.float())).sum()))
    n = out.numel()
    print(f"  {label:<38} B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} "
          f"in={str(dtype).replace('torch.','')} out={str(od).replace('torch.','')} "
          f"grid={grid[0]} tasks={total} -> unwritten={res} /{n}")
    return res


f16, bf16, f32 = torch.float16, torch.bfloat16, torch.float32

print("A) fp16 in, fp32 out (c1 shape):")
go(2, 128, 32, 8, 128, 128, f16, True, m_per=4, out_dtype=f32, label="fp16 in / fp32 out")
go(2, 128, 32, 8, 128, 128, f16, True, m_per=4, out_dtype=f16, label="fp16 in / fp16 out")
go(2, 128, 32, 8, 128, 128, bf16, True, m_per=4, out_dtype=bf16, label="bf16 in / bf16 out")
go(2, 128, 32, 8, 128, 128, bf16, True, m_per=4, out_dtype=f16, label="bf16 in / fp16 out")

print("\nB) single program:")
go(1, 16, 32, 8, 128, 128, f16, False, cores=1, label="fp16 grid=1")
go(1, 16, 32, 8, 128, 128, bf16, False, cores=1, label="bf16 grid=1")

print("\nC) scale down (fp16, non-causal):")
for B in (1, 2):
    for S in (16, 32, 64, 128):
        go(B, S, 32, 8, 128, 128, f16, False, label=f"fp16 B{B} S{S}")

print("\nD) head count / D sweep (fp16, non-causal, B2 S128):")
for Nq, Nkv, D in ((8, 8, 128), (16, 8, 128), (32, 8, 128), (32, 8, 64), (32, 32, 128)):
    go(2, 128, Nq, Nkv, D, 128, f16, False, label=f"fp16 Nq{Nq} Nkv{Nkv} D{D}")
