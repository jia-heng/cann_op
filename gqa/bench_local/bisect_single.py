#!/usr/bin/env python
"""Does replacing the dynamic task loop with a static unroll fix fp16?

The body is a ``@triton.jit`` device function so both loop forms share one copy of it:

  TPP_C == 0 : ``for task in range(pid, TT_C, NC_C)``   -- today's dynamic residual loop
  TPP_C >  0 : ``for i in tl.static_range(TPP_C)``      -- unrolled, needs TT_C == NC_C*TPP_C
  NOLOOP     : no loop at all, one task per program     -- needs grid == TT_C

Scored by cosine similarity against an fp32 reference, zero-filled output.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl


@triton.jit
def _body(task, q_ptr, k_ptr, v_ptr, o_ptr, sm_scale,
          QSB: tl.constexpr, QSS: tl.constexpr, QSH: tl.constexpr,
          KSB: tl.constexpr, KSS: tl.constexpr, KSH: tl.constexpr,
          S_C: tl.constexpr, SKV_C: tl.constexpr, NKV_C: tl.constexpr,
          MB_C: tl.constexpr,
          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr,
          BLOCK_G: tl.constexpr, GROUP: tl.constexpr, HEAD_DIM: tl.constexpr,
          IS_CAUSAL: tl.constexpr):
    NEG: tl.constexpr = -3.0e38
    offs_s = tl.arange(0, BLOCK_S)
    offs_g = tl.arange(0, BLOCK_G)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)

    b = task // (NKV_C * MB_C)
    rem = task - b * (NKV_C * MB_C)
    kh = rem // MB_C
    mb = rem - kh * MB_C

    k_base = k_ptr + b * KSB + kh * KSH
    v_base = v_ptr + b * KSB + kh * KSH
    k_off = offs_n[:, None] * KSS + offs_d[None, :]
    k_tile = tl.load(k_base + k_off)
    v_tile = tl.load(v_base + k_off)
    kt = tl.trans(k_tile)

    s0 = mb * BLOCK_S
    s_idx = s0 + offs_s
    q_off = (b * QSB + s_idx[:, None, None] * QSS
             + (kh * GROUP + offs_g)[None, :, None] * QSH + offs_d[None, None, :])
    q3 = tl.load(q_ptr + q_off)
    q_tile = tl.reshape(q3, (BLOCK_M, HEAD_DIM))
    s_ij = tl.dot(q_tile, kt) * sm_scale
    if IS_CAUSAL:
        jmax_m = s0 + (SKV_C - S_C) + (offs_m // BLOCK_G)
        s_ij = tl.where(offs_n[None, :] <= jmax_m[:, None], s_ij, NEG)
    p = tl.exp(s_ij)
    l_i = tl.sum(p, 1)
    pn = p * (1.0 / tl.where(l_i > 0, l_i, 1.0))[:, None]
    acc = tl.dot(pn.to(q_tile.dtype), v_tile)
    o3 = tl.reshape(acc.to(o_ptr.dtype.element_ty), (BLOCK_S, BLOCK_G, HEAD_DIM))
    tl.store(o_ptr + q_off, o3)


@triton.jit
def kern(q_ptr, k_ptr, v_ptr, o_ptr, sm_scale,
         QSB: tl.constexpr, QSS: tl.constexpr, QSH: tl.constexpr,
         KSB: tl.constexpr, KSS: tl.constexpr, KSH: tl.constexpr,
         S_C: tl.constexpr, SKV_C: tl.constexpr, NKV_C: tl.constexpr,
         MB_C: tl.constexpr,
         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr,
         BLOCK_G: tl.constexpr, GROUP: tl.constexpr, HEAD_DIM: tl.constexpr,
         IS_CAUSAL: tl.constexpr,
         TT_C: tl.constexpr, NC_C: tl.constexpr, TPP_C: tl.constexpr):
    pid = tl.program_id(0)
    if TPP_C == 0:
        for task in range(pid, TT_C, NC_C):
            _body(task, q_ptr, k_ptr, v_ptr, o_ptr, sm_scale, QSB, QSS, QSH,
                  KSB, KSS, KSH, S_C, SKV_C, NKV_C, MB_C, BLOCK_M, BLOCK_N,
                  BLOCK_S, BLOCK_G, GROUP, HEAD_DIM, IS_CAUSAL)
    elif TPP_C == 1:
        _body(pid, q_ptr, k_ptr, v_ptr, o_ptr, sm_scale, QSB, QSS, QSH,
              KSB, KSS, KSH, S_C, SKV_C, NKV_C, MB_C, BLOCK_M, BLOCK_N,
              BLOCK_S, BLOCK_G, GROUP, HEAD_DIM, IS_CAUSAL)
    else:
        for i in tl.static_range(TPP_C):
            _body(pid + i * NC_C, q_ptr, k_ptr, v_ptr, o_ptr, sm_scale, QSB, QSS,
                  QSH, KSB, KSS, KSH, S_C, SKV_C, NKV_C, MB_C, BLOCK_M, BLOCK_N,
                  BLOCK_S, BLOCK_G, GROUP, HEAD_DIM, IS_CAUSAL)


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


def main():
    B, S, Nq, Nkv, D, Skv = 2, 128, 32, 8, 128, 128
    G = Nq // Nkv
    bg, bs = 4, 16
    bm, bn = bg * bs, Skv
    causal = True
    mblocks = S // bs
    total = B * Nkv * mblocks  # 128
    for dt in (torch.float16, torch.bfloat16):
        g = torch.Generator().manual_seed(0)
        mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dt).npu()
        q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
        scale = 1.0 / (D ** 0.5)
        ref = reference(q, k, v, scale, causal)
        print(f"\n{str(dt).replace('torch.','')}  tasks={total}")
        for grid, tpp, label in ((28, 0, "dynamic loop (today)"),
                                 (total, 1, "no loop, grid==tasks"),
                                 (32, 4, "static unroll x4"),
                                 (16, 8, "static unroll x8")):
            cs = []
            for _ in range(2):
                out = torch.zeros_like(q)
                try:
                    kern[(grid, )](q, k, v, out, scale,
                                   QSB=q.stride(0), QSS=q.stride(1), QSH=q.stride(2),
                                   KSB=k.stride(0), KSS=k.stride(1), KSH=k.stride(2),
                                   S_C=S, SKV_C=Skv, NKV_C=Nkv, MB_C=mblocks,
                                   BLOCK_M=bm, BLOCK_N=bn, BLOCK_S=bs, BLOCK_G=bg,
                                   GROUP=G, HEAD_DIM=D, IS_CAUSAL=causal,
                                   TT_C=total, NC_C=grid, TPP_C=tpp,
                                   num_warps=4, num_stages=2)
                    torch.npu.synchronize()
                    cs.append("%.6f" % float(torch.nn.functional.cosine_similarity(
                        torch.nan_to_num(out.float()).flatten(), ref.flatten(), dim=0)))
                except Exception as exc:
                    cs.append(f"{type(exc).__name__}: {str(exc)[:50]}")
            print(f"  grid={grid:<4} TPP={tpp} {label:<22} cos={cs}")


if __name__ == "__main__":
    main()
