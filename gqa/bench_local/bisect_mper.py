#!/usr/bin/env python
"""Does the fp16 corruption track M_PER, SINGLE_KV, or the dtype alone?

Launches ``_gqa_kernel`` directly with every combination and scores cosine similarity
against an fp32 reference.  The output buffer is zero-filled, so a lost store shows up as
a value of 0 rather than stale garbage.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

from cann_bench.gqa import _gqa_kernel, _pick_config  # noqa: E402


def reference(q, k, v, scale, causal):
    B, S, Nq, D = q.shape
    Skv, Nkv = k.shape[1], k.shape[2]
    G = Nq // Nkv
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().permute(0, 2, 1, 3).repeat_interleave(G, dim=1)
    vf = v.float().permute(0, 2, 1, 3).repeat_interleave(G, dim=1)
    s = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        i = torch.arange(S, device=s.device)[:, None]
        j = torch.arange(Skv, device=s.device)[None, :]
        s = s.masked_fill(j > i + (Skv - S), float("-inf"))
    o = torch.matmul(torch.softmax(s, dim=-1), vf)
    return o.permute(0, 2, 1, 3).contiguous()


def go(B, S, Nq, Nkv, D, Skv, dtype, causal, m_per, single_kv=None, bm=None, bn=None,
       cores=28, runs=3):
    G = Nq // Nkv
    _bm, _bn, bs, bg, _single, _ = _pick_config(S, Skv, G, D, causal)
    bm = bm or _bm
    bn = bn or _bn
    single_kv = _single if single_kv is None else single_kv
    bs = bm // bg
    g = torch.Generator().manual_seed(0)
    mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
    scale = 1.0 / (D ** 0.5)
    ref = reference(q, k, v, scale, causal)

    m_blocks = (S + bs - 1) // bs
    gch = max(1, G // bg)
    if single_kv and m_per > 1:
        chunks = (m_blocks + m_per - 1) // m_per
    else:
        m_per = 1
        chunks = m_blocks
    total = B * Nkv * gch * chunks
    grid = (min(cores, total), )
    cs = []
    for _ in range(runs):
        out = torch.zeros_like(q)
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
        cs.append(float(torch.nn.functional.cosine_similarity(
            torch.nan_to_num(out.float()).flatten(), ref.flatten(), dim=0)))
    tag = (f"{str(dtype).replace('torch.',''):<8} causal={causal!s:<5} single={single_kv!s:<5}"
           f" m_per={m_per:<3} bm={bm:<3} bn={bn:<3} bs={bs:<2} bg={bg} grid={grid[0]:<3}"
           f" tasks={total:<4}")
    print(f"  {tag} cos={['%.6f' % c for c in cs]}")


f16, bf16 = torch.float16, torch.bfloat16

print("c1 shape (B2 S128 Nq32 Nkv8 D128 Skv128), fp16 causal -- sweep M_PER:")
for mp in (1, 2, 4, 8):
    go(2, 128, 32, 8, 128, 128, f16, True, mp)
print("same, bf16:")
for mp in (1, 4):
    go(2, 128, 32, 8, 128, 128, bf16, True, mp)

print("\nc1 shape, fp16 causal, SINGLE_KV forced off (loop path):")
for mp in (1, ):
    go(2, 128, 32, 8, 128, 128, f16, True, mp, single_kv=False)
    go(2, 128, 32, 8, 128, 128, f16, True, mp, single_kv=False, bn=64)

print("\nc109 shape (B2 S256 Nq64 Nkv8 D128 Skv256), fp16 non-causal:")
for mp in (1, 2, 32):
    go(2, 256, 64, 8, 128, 256, f16, False, mp)
go(2, 256, 64, 8, 128, 256, f16, False, 1, single_kv=False)
