#!/usr/bin/env python
"""Control experiment: does a trivial triton kernel lose stores on this build?

Three kernels write a known sentinel over the whole buffer with the same tensor shapes
and dtypes the gqa kernel uses:
  * flat 1-D store, one element per lane;
  * the 3-D (BLOCK_S, BLOCK_G, HEAD_DIM) reshape-then-store pattern gqa uses;
  * the same pattern fed through ``tl.dot``, so the value comes out of the cube unit.
``left`` counts elements that still hold the pre-fill sentinel, i.e. elements no program
stored.  A non-zero ``left`` here is a toolchain problem, not a gqa indexing bug.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

SENT = -12345.0


@triton.jit
def k_flat(o_ptr, N: tl.constexpr, BLK: tl.constexpr, NC: tl.constexpr):
    pid = tl.program_id(0)
    for blk in range(pid, tl.cdiv(N, BLK), NC):
        offs = blk * BLK + tl.arange(0, BLK)
        tl.store(o_ptr + offs, tl.full((BLK, ), 1.0, tl.float32).to(o_ptr.dtype.element_ty),
                 mask=offs < N)


@triton.jit
def k_tile3d(o_ptr, QSB: tl.constexpr, QSS: tl.constexpr, QSH: tl.constexpr,
             B: tl.constexpr, S: tl.constexpr, NQ: tl.constexpr, D: tl.constexpr,
             BS: tl.constexpr, BG: tl.constexpr, NC: tl.constexpr):
    """Same addressing as gqa: (BS positions) x (BG heads) x D, head-major groups."""
    pid = tl.program_id(0)
    mblocks: tl.constexpr = S // BS
    hgroups: tl.constexpr = NQ // BG
    total: tl.constexpr = B * hgroups * mblocks
    offs_s = tl.arange(0, BS)
    offs_g = tl.arange(0, BG)
    offs_d = tl.arange(0, D)
    for task in range(pid, total, NC):
        b = task // (hgroups * mblocks)
        rem = task - b * (hgroups * mblocks)
        hg = rem // mblocks
        mb = rem - hg * mblocks
        s_idx = mb * BS + offs_s
        off = (b * QSB + s_idx[:, None, None] * QSS
               + (hg * BG + offs_g)[None, :, None] * QSH + offs_d[None, None, :])
        val = tl.full((BS, BG, D), 1.0, tl.float32)
        tl.store(o_ptr + off, val.to(o_ptr.dtype.element_ty))


@triton.jit
def k_dot(q_ptr, o_ptr, QSB: tl.constexpr, QSS: tl.constexpr, QSH: tl.constexpr,
          B: tl.constexpr, S: tl.constexpr, NQ: tl.constexpr, D: tl.constexpr,
          BS: tl.constexpr, BG: tl.constexpr, BM: tl.constexpr, NC: tl.constexpr):
    """Value produced by tl.dot, stored through the same 3-D reshape as gqa."""
    pid = tl.program_id(0)
    mblocks: tl.constexpr = S // BS
    hgroups: tl.constexpr = NQ // BG
    total: tl.constexpr = B * hgroups * mblocks
    offs_s = tl.arange(0, BS)
    offs_g = tl.arange(0, BG)
    offs_d = tl.arange(0, D)
    for task in range(pid, total, NC):
        b = task // (hgroups * mblocks)
        rem = task - b * (hgroups * mblocks)
        hg = rem // mblocks
        mb = rem - hg * mblocks
        s_idx = mb * BS + offs_s
        off = (b * QSB + s_idx[:, None, None] * QSS
               + (hg * BG + offs_g)[None, :, None] * QSH + offs_d[None, None, :])
        q3 = tl.load(q_ptr + off)
        qt = tl.reshape(q3, (BM, D))
        acc = tl.dot(qt, tl.trans(qt))          # (BM, BM)
        acc2 = tl.dot(acc.to(qt.dtype), qt)     # (BM, D)
        o3 = tl.reshape(acc2.to(o_ptr.dtype.element_ty), (BS, BG, D))
        tl.store(o_ptr + off, o3)


def left_count(t):
    return int((t.float() == SENT).sum())


def main():
    B, S, NQ, D = 2, 128, 32, 128
    BS, BG = 16, 4
    BM = BS * BG
    cores = 28
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        q = torch.rand((B, S, NQ, D), dtype=torch.float32).npu().to(dt)
        name = str(dt).replace("torch.", "")
        for tag, launch in (
            ("flat1d", lambda o: k_flat[(cores, )](o, N=o.numel(), BLK=1024, NC=cores)),
            ("tile3d", lambda o: k_tile3d[(cores, )](
                o, QSB=q.stride(0), QSS=q.stride(1), QSH=q.stride(2),
                B=B, S=S, NQ=NQ, D=D, BS=BS, BG=BG, NC=cores)),
            ("dot", lambda o: k_dot[(cores, )](
                q, o, QSB=q.stride(0), QSS=q.stride(1), QSH=q.stride(2),
                B=B, S=S, NQ=NQ, D=D, BS=BS, BG=BG, BM=BM, NC=cores)),
        ):
            res = []
            for _ in range(2):
                o = torch.full((B, S, NQ, D), SENT, dtype=dt).npu()
                try:
                    launch(o)
                    torch.npu.synchronize()
                    res.append(left_count(o))
                except Exception as exc:
                    res.append(f"{type(exc).__name__}: {str(exc)[:60]}")
            print(f"  {name:<8} {tag:<7} left={res} / {o.numel()}")


if __name__ == "__main__":
    main()
