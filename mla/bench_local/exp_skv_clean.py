#!/usr/bin/env python3
"""Clean single-loop Split-KV (FlashDecoding) + compiler options experiment for MLA.

Key discoveries from exp_triton.py:
- Two sequential loops (Phase1 + Phase2) caused UB overflow & regbase pipeline failure
  when BM=64 (required 2336768 bits > 2031616 bits).
- Single loop + BM=64, BN=64 fits cleanly in UB (248 KB = 2031616 bits) with double-buffering!
- Even BM=32, BN=128, S=7 cut c02 from 56.85 us -> 22.01 us (2.58x)!
- With single-loop Split-KV at BM=64, BN=64, S=14 (28 cores saturated!), c02 should drop
  even further (~8-12 us)!

Let's also test:
1) Split-KV single-loop (BM=64/32, BN=64/128, S=2..28)
2) Store partial output in fp32 vs bf16/fp16 (note: partial O normalized by l_i before store?
   Wait: if we store O_norm = acc / l_i in fp32 or bf16, and reduce with exp(m_s - m_max) * l_s,
   even fp32 partial O is only B * NSPLIT * M * 512 * 4 bytes, e.g. 1*14*128*512*4 = 3.6 MB!)
3) Single-loop causal fast-skip (only mask when kv0 + BN > s_min + SKV - S, using a runtime `if`
   or keeping single loop with mask only when IS_CAUSAL).
4) Compiler flags: multibuffer, enable_preload, num_stages.
5) Single-loop BN=32, 64, 96, 128 on both decode and prefill!
"""
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

from bench_local.prof_one import CASES, make_inputs, reference, profile_one

NEG = tl.constexpr(-3.0e38)


@triton.jit
def _mla_splitkv_p1_clean(
    qn_ptr, qr_ptr, kn_ptr, kr_ptr,
    po_ptr, pm_ptr, pl_ptr,
    scale,
    M,
    S: tl.constexpr, SKV: tl.constexpr, NQ: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr, BNSD: tl.constexpr, NS: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_m = tl.program_id(1)
    b = tl.program_id(2)

    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    if BNSD:
        s_idx = offs_m % S
    else:
        s_idx = offs_m // NQ

    n_kv_blocks = (SKV + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (n_kv_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    kv_start = pid_s * blocks_per_split * BLOCK_N
    kv_end = tl.minimum((pid_s + 1) * blocks_per_split * BLOCK_N, SKV)

    if IS_CAUSAL:
        if BNSD:
            s_max = tl.max(s_idx, 0)
        else:
            m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
            s_max = m_max // NQ
        causal_hi = tl.minimum(s_max + (SKV - S) + 1, SKV)
        kv_end = tl.minimum(kv_end, causal_hi)

    offs_dn = tl.arange(0, D_NOPE)
    offs_dr = tl.arange(0, D_ROPE)
    offs_kv = tl.arange(0, BLOCK_N)

    q_row = b * M + offs_m
    if EVEN_M:
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :])
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :])
    else:
        m_valid = offs_m < M
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                     mask=m_valid[:, None], other=0.0)
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :],
                     mask=m_valid[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D_NOPE], tl.float32)

    k_base = b * SKV
    ALIGNED: tl.constexpr = (SKV % BLOCK_N == 0)

    for kv0 in tl.range(kv_start, kv_end, BLOCK_N, num_stages=NS):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < kv_end
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :],
                         mask=kv_ok[:, None], other=0.0)
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :],
                         mask=kv_ok[:, None], other=0.0)

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
            allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
            if ALIGNED:
                scores = tl.where(allow, scores, NEG)
            else:
                scores = tl.where((kv < kv_end)[None, :] & allow, scores, NEG)
        elif not ALIGNED:
            scores = tl.where((kv < kv_end)[None, :], scores, NEG)

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
        m_i = m_new

    p_row = (b * NUM_SPLITS + pid_s) * M + offs_m
    if EVEN_M:
        tl.store(po_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :], acc)
        tl.store(pm_ptr + p_row, m_i)
        tl.store(pl_ptr + p_row, l_i)
    else:
        m_valid = offs_m < M
        tl.store(po_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :], acc, mask=m_valid[:, None])
        tl.store(pm_ptr + p_row, m_i, mask=m_valid)
        tl.store(pl_ptr + p_row, l_i, mask=m_valid)


@triton.jit
def _mla_splitkv_reduce_fast(
    po_ptr, pm_ptr, pl_ptr, o_ptr,
    M,
    D_NOPE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    b = tl.program_id(1)

    r0 = pid_r * BLOCK_R
    offs_r = r0 + tl.arange(0, BLOCK_R)
    r_valid = offs_r < M
    offs_dn = tl.arange(0, D_NOPE)

    m_acc = tl.full([BLOCK_R], -1.0e30, tl.float32)
    l_acc = tl.zeros([BLOCK_R], tl.float32)
    o_acc = tl.zeros([BLOCK_R, D_NOPE], tl.float32)

    for s in tl.static_range(NUM_SPLITS):
        p_row = (b * NUM_SPLITS + s) * M + offs_r
        m_s = tl.load(pm_ptr + p_row, mask=r_valid, other=-1.0e30)
        l_s = tl.load(pl_ptr + p_row, mask=r_valid, other=0.0)
        o_s = tl.load(po_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :],
                      mask=r_valid[:, None], other=0.0)

        m_new = tl.maximum(m_acc, m_s)
        a_old = tl.exp(m_acc - m_new)
        a_new = tl.exp(m_s - m_new)
        l_acc = l_acc * a_old + l_s * a_new
        o_acc = o_acc * a_old[:, None] + o_s * a_new[:, None]
        m_acc = m_new

    l_safe = tl.where(l_acc > 0.0, l_acc, 1.0)
    out = o_acc / l_safe[:, None]
    q_row = b * M + offs_r
    tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
             out.to(o_ptr.dtype.element_ty), mask=r_valid[:, None])


@triton.jit
def _mla_fwd_single(
    qn_ptr, qr_ptr, kn_ptr, kr_ptr, o_ptr,
    scale,
    M,
    S: tl.constexpr, SKV: tl.constexpr, NQ: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr, BNSD: tl.constexpr, NS: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    if BNSD:
        s_idx = offs_m % S
    else:
        s_idx = offs_m // NQ

    offs_dn = tl.arange(0, D_NOPE)
    offs_dr = tl.arange(0, D_ROPE)
    offs_kv = tl.arange(0, BLOCK_N)

    q_row = b * M + offs_m
    if EVEN_M:
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :])
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :])
    else:
        m_valid = offs_m < M
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                     mask=m_valid[:, None], other=0.0)
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :],
                     mask=m_valid[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D_NOPE], tl.float32)

    if IS_CAUSAL:
        if BNSD:
            s_max = tl.max(s_idx, 0)
        else:
            m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
            s_max = m_max // NQ
        kv_hi = tl.minimum(s_max + (SKV - S) + 1, SKV)
    else:
        kv_hi = SKV

    k_base = b * SKV
    ALIGNED: tl.constexpr = (SKV % BLOCK_N == 0)

    for kv0 in tl.range(0, kv_hi, BLOCK_N, num_stages=NS):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < kv_hi
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :],
                         mask=kv_ok[:, None], other=0.0)
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :],
                         mask=kv_ok[:, None], other=0.0)

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
            allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
            if ALIGNED:
                scores = tl.where(allow, scores, NEG)
            else:
                scores = tl.where((kv < kv_hi)[None, :] & allow, scores, NEG)
        elif not ALIGNED:
            scores = tl.where((kv < kv_hi)[None, :], scores, NEG)

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
        m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe[:, None]
    if EVEN_M:
        tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                 out.to(o_ptr.dtype.element_ty))
    else:
        tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                 out.to(o_ptr.dtype.element_ty),
                 mask=(offs_m < M)[:, None])


def run_skv_clean(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, is_causal, BM, BN, NS, NSPLIT, BR=8, **kw):
    M = NQ * S
    out = torch.empty_like(qn)
    po = torch.empty((B, NSPLIT, M, DN), dtype=torch.float32, device=qn.device)
    pm = torch.empty((B, NSPLIT, M), dtype=torch.float32, device=qn.device)
    pl = torch.empty((B, NSPLIT, M), dtype=torch.float32, device=qn.device)
    qn2 = qn.reshape(B, M, DN)
    qr2 = qr.reshape(B, M, DR)
    kn2 = kn.reshape(B, SKV, DN)
    kr2 = kr.reshape(B, SKV, DR)
    _mla_splitkv_p1_clean[(NSPLIT, triton.cdiv(M, BM), B)](
        qn2, qr2, kn2, kr2, po, pm, pl, scale, M,
        S=S, SKV=SKV, NQ=NQ, D_NOPE=DN, D_ROPE=DR,
        BLOCK_M=BM, BLOCK_N=BN, NUM_SPLITS=NSPLIT,
        IS_CAUSAL=is_causal, BNSD=(not bsnd), NS=NS,
        EVEN_M=(M % BM == 0), **kw,
    )
    _mla_splitkv_reduce_fast[(triton.cdiv(M, BR), B)](
        po, pm, pl, out, M,
        D_NOPE=DN, NUM_SPLITS=NSPLIT, BLOCK_R=BR,
    )
    return out


def run_single(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, is_causal, BM, BN, NS, **kw):
    M = NQ * S
    out = torch.empty_like(qn)
    qn2 = qn.reshape(B, M, DN)
    qr2 = qr.reshape(B, M, DR)
    kn2 = kn.reshape(B, SKV, DN)
    kr2 = kr.reshape(B, SKV, DR)
    _mla_fwd_single[(triton.cdiv(M, BM), B)](
        qn2, qr2, kn2, kr2, out, scale, M,
        S=S, SKV=SKV, NQ=NQ, D_NOPE=DN, D_ROPE=DR,
        BLOCK_M=BM, BLOCK_N=BN,
        IS_CAUSAL=is_causal, BNSD=(not bsnd), NS=NS,
        EVEN_M=(M % BM == 0), **kw,
    )
    return out


def bench_fn(fn, ref, dt, label, iters=12):
    try:
        o = fn().float()
        torch.npu.synchronize()
    except Exception as e:
        print(f"  [{label:<30}] FAILED: {type(e).__name__}: {str(e).splitlines()[-1][:90]}")
        return None
    tol = 2e-2 if dt == torch.bfloat16 else 5e-3
    bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
    nf = int((~torch.isfinite(o)).sum())
    cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
    rows = profile_one(fn, iters=iters)
    by_name = {}
    for r in rows:
        name = r.get("Name") or r.get("Op Name") or "?"
        by_name.setdefault(name, []).append(r)
    total = 0.0
    parts = []
    for name, rlist in by_name.items():
        durs = [float(r["Duration(us)"]) if r.get("Duration(us)") else float(r["Duration(ns)"]) / 1000.0 for r in rlist]
        mu = sum(durs) / iters
        total += mu
        s = rlist[len(rlist) // 2]
        mac = s.get("aic_mac_ratio", "-")
        mte2 = s.get("aic_mte2_ratio", "-")
        vec = s.get("aiv_vec_ratio", "-")
        parts.append(f"{name.split('_')[-1]}={mu:.2f}(mac={mac},mte2={mte2},vec={vec})")
    print(f"  [{label:<30}] {total:7.2f} us | cos={cos:.7f} bad={bad:<3} nf={nf} | {' + '.join(parts)}")
    return total


def main():
    # Test c02 (B1 SKV4096), c03 (B1 SKV8192), c04 (B4 SKV2048), c20 (B8 SKV8192), c07 (B32 SKV2048), c14 (S256 causal)
    cids = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2, 3, 4, 20, 7]
    for cid in cids:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR) if scale_in <= 0 else scale_in
        bsnd = layout == "BSND"
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        M = NQ * S
        print(f"\n=== c{cid:02d}: B={B} S={S} SKV={SKV} NQ={NQ} M={M} DN={DN} {str(dt).split('.')[1]} {layout} C={int(causal)} ===")

        # Single kernel tests (BM=64 vs 32, BN=32/64, options)
        for BM, BN, kw_lbl, kw in [
            (64, 64, "def", {}),
            (64, 64, "mb=F", {"multibuffer": False}),
            (64, 32, "def", {}),
            (32, 64, "def", {}),
            (32, 32, "def", {}),
        ]:
            bench_fn(
                lambda BM=BM, BN=BN, kw=kw: run_single(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, causal, BM, BN, 1, **kw),
                ref, dt, f"sgl BM{BM} BN{BN} {kw_lbl}",
            )

        # Split-KV clean tests
        if SKV >= 1024:
            for BM, BN, NSPLIT, BR in [
                (64, 64, 2, 8),
                (64, 64, 4, 8),
                (64, 64, 7, 8),
                (64, 64, 14, 8),
                (64, 64, 14, 4),
                (32, 64, 7, 8),
                (32, 64, 14, 8),
                (64, 32, 14, 8),
            ]:
                if triton.cdiv(SKV, BN) < NSPLIT:
                    continue
                if B * triton.cdiv(M, BM) * NSPLIT > 112:
                    continue
                bench_fn(
                    lambda BM=BM, BN=BN, NSPLIT=NSPLIT, BR=BR: run_skv_clean(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, causal, BM, BN, 1, NSPLIT, BR),
                    ref, dt, f"skv BM{BM} BN{BN} S={NSPLIT} BR={BR}",
                )


if __name__ == "__main__":
    main()
