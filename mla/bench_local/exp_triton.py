#!/usr/bin/env python3
"""MLA Triton optimization experiments:
1) Tile / num_stages / multibuffer / exp2 / causal-split / BN=128,256 sweep
2) Split-KV (FlashDecoding) 2-stage kernel for low-M / long-SKV decode shapes

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_triton.py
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
LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _mla_fwd_v2(
    qn_ptr, qr_ptr, kn_ptr, kr_ptr, o_ptr,
    scale_log2,
    M,
    S: tl.constexpr, SKV: tl.constexpr, NQ: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr, BNSD: tl.constexpr, NS: tl.constexpr,
    EVEN_M: tl.constexpr, USE_EXP2: tl.constexpr,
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
            s_min = tl.min(s_idx, 0)
        else:
            m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
            s_max = m_max // NQ
            s_min = m0 // NQ
        kv_hi = tl.minimum(s_max + (SKV - S) + 1, SKV)
        kv_full = tl.minimum(((s_min + (SKV - S) + 1) // BLOCK_N) * BLOCK_N, kv_hi)
    else:
        kv_hi = SKV
        kv_full = (SKV // BLOCK_N) * BLOCK_N

    k_base = b * SKV

    # Phase 1: mask-free full blocks [0, kv_full)
    for kv0 in tl.range(0, kv_full, BLOCK_N, num_stages=NS):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
        kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale_log2

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        if USE_EXP2:
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - m_new[:, None])
        else:
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
        m_i = m_new

    # Phase 2: masked tail / causal diagonal blocks [kv_full, kv_hi)
    for kv0 in tl.range(kv_full, kv_hi, BLOCK_N, num_stages=1):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        kv_ok = kv < kv_hi
        kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :],
                     mask=kv_ok[:, None], other=0.0)
        kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :],
                     mask=kv_ok[:, None], other=0.0)

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale_log2

        if IS_CAUSAL:
            allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
            scores = tl.where(kv_ok[None, :] & allow, scores, NEG)
        else:
            scores = tl.where(kv_ok[None, :], scores, NEG)

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        if USE_EXP2:
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(scores - m_new[:, None])
        else:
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


@triton.jit
def _mla_splitkv_p1(
    qn_ptr, qr_ptr, kn_ptr, kr_ptr,
    po_ptr, pm_ptr, pl_ptr,
    scale_log2,
    M,
    S: tl.constexpr, SKV: tl.constexpr, NQ: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_CAUSAL: tl.constexpr, BNSD: tl.constexpr, NS: tl.constexpr,
    EVEN_M: tl.constexpr, USE_EXP2: tl.constexpr,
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

    # Partition KV across NUM_SPLITS in multiples of BLOCK_N
    n_kv_blocks = (SKV + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (n_kv_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    kv_start = pid_s * blocks_per_split * BLOCK_N
    kv_end = tl.minimum((pid_s + 1) * blocks_per_split * BLOCK_N, SKV)

    if IS_CAUSAL:
        if BNSD:
            s_max = tl.max(s_idx, 0)
            s_min = tl.min(s_idx, 0)
        else:
            m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
            s_max = m_max // NQ
            s_min = m0 // NQ
        causal_hi = tl.minimum(s_max + (SKV - S) + 1, SKV)
        kv_end = tl.minimum(kv_end, causal_hi)
        kv_full_end = tl.minimum(((s_min + (SKV - S) + 1) // BLOCK_N) * BLOCK_N, kv_end)
    else:
        kv_full_end = (kv_end // BLOCK_N) * BLOCK_N

    offs_dn = tl.arange(0, D_NOPE)
    offs_dr = tl.arange(0, D_ROPE)
    offs_kv = tl.arange(0, BLOCK_N)

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D_NOPE], tl.float32)

    if kv_start < kv_end:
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

        k_base = b * SKV
        kv_full_hi = tl.maximum(kv_start, kv_full_end)

        for kv0 in tl.range(kv_start, kv_full_hi, BLOCK_N, num_stages=NS):
            kv = kv0 + offs_kv
            krow = (k_base + kv)[:, None]
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])

            scores = tl.dot(qn, tl.trans(kn))
            scores = tl.dot(qr, tl.trans(kr), acc=scores)
            scores = scores * scale_log2

            m_new = tl.maximum(m_i, tl.max(scores, 1))
            if USE_EXP2:
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(scores - m_new[:, None])
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
            m_i = m_new

        for kv0 in tl.range(kv_full_hi, kv_end, BLOCK_N, num_stages=1):
            kv = kv0 + offs_kv
            krow = (k_base + kv)[:, None]
            kv_ok = kv < kv_end
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :],
                         mask=kv_ok[:, None], other=0.0)
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :],
                         mask=kv_ok[:, None], other=0.0)

            scores = tl.dot(qn, tl.trans(kn))
            scores = tl.dot(qr, tl.trans(kr), acc=scores)
            scores = scores * scale_log2

            if IS_CAUSAL:
                allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
                scores = tl.where(kv_ok[None, :] & allow, scores, NEG)
            else:
                scores = tl.where(kv_ok[None, :], scores, NEG)

            m_new = tl.maximum(m_i, tl.max(scores, 1))
            if USE_EXP2:
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(scores - m_new[:, None])
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
            m_i = m_new

    # Store partial results: po [B, M, NUM_SPLITS, D_NOPE], pm/pl [B, M, NUM_SPLITS]
    # Use layout [B, NUM_SPLITS, M, D_NOPE] so each split writes contiguously in M x D!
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
def _mla_splitkv_reduce(
    po_ptr, pm_ptr, pl_ptr, o_ptr,
    M,
    D_NOPE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    USE_EXP2: tl.constexpr,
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
        if USE_EXP2:
            a_old = tl.exp2(m_acc - m_new)
            a_new = tl.exp2(m_s - m_new)
        else:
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


def run_v2(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, is_causal, BM, BN, NS, use_exp2=True, mb=None):
    M = NQ * S
    out = torch.empty_like(qn)
    qn2 = qn.reshape(B, M, DN)
    qr2 = qr.reshape(B, M, DR)
    kn2 = kn.reshape(B, SKV, DN)
    kr2 = kr.reshape(B, SKV, DR)
    sc = scale * 1.4426950408889634 if use_exp2 else scale
    kw = {}
    if mb is not None:
        kw["multibuffer"] = mb
    _mla_fwd_v2[(triton.cdiv(M, BM), B)](
        qn2, qr2, kn2, kr2, out, sc, M,
        S=S, SKV=SKV, NQ=NQ, D_NOPE=DN, D_ROPE=DR,
        BLOCK_M=BM, BLOCK_N=BN,
        IS_CAUSAL=is_causal, BNSD=(not bsnd), NS=NS,
        EVEN_M=(M % BM == 0), USE_EXP2=use_exp2,
        **kw,
    )
    return out


def run_splitkv(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, is_causal, BM, BN, NS, NSPLIT, BR=8, use_exp2=True):
    M = NQ * S
    out = torch.empty_like(qn)
    po = torch.empty((B, NSPLIT, M, DN), dtype=torch.float32, device=qn.device)
    pm = torch.empty((B, NSPLIT, M), dtype=torch.float32, device=qn.device)
    pl = torch.empty((B, NSPLIT, M), dtype=torch.float32, device=qn.device)
    qn2 = qn.reshape(B, M, DN)
    qr2 = qr.reshape(B, M, DR)
    kn2 = kn.reshape(B, SKV, DN)
    kr2 = kr.reshape(B, SKV, DR)
    sc = scale * 1.4426950408889634 if use_exp2 else scale
    _mla_splitkv_p1[(NSPLIT, triton.cdiv(M, BM), B)](
        qn2, qr2, kn2, kr2, po, pm, pl, sc, M,
        S=S, SKV=SKV, NQ=NQ, D_NOPE=DN, D_ROPE=DR,
        BLOCK_M=BM, BLOCK_N=BN, NUM_SPLITS=NSPLIT,
        IS_CAUSAL=is_causal, BNSD=(not bsnd), NS=NS,
        EVEN_M=(M % BM == 0), USE_EXP2=use_exp2,
    )
    _mla_splitkv_reduce[(triton.cdiv(M, BR), B)](
        po, pm, pl, out, M,
        D_NOPE=DN, NUM_SPLITS=NSPLIT, BLOCK_R=BR, USE_EXP2=use_exp2,
    )
    return out


def bench_fn(fn, ref, dt, label, iters=12):
    try:
        o = fn().float()
        torch.npu.synchronize()
    except Exception as e:
        print(f"  [{label}] FAILED: {type(e).__name__}: {str(e)[:120]}")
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
    print(f"  [{label:<26}] {total:7.2f} us | cos={cos:.7f} bad={bad:<3} nf={nf} | {' + '.join(parts)}")
    return total


def main():
    test_ids = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2, 3, 7, 10, 14, 15, 20]
    for cid in test_ids:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR) if scale_in <= 0 else scale_in
        bsnd = layout == "BSND"
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        print(f"\n=== c{cid:02d}: B={B} S={S} SKV={SKV} NQ={NQ} DN={DN} {str(dt).split('.')[1]} {layout} C={int(causal)} ===")

        # 1. Non-split sweeps
        for BM, BN, NS, exp2 in [
            (64, 64, 1, False),
            (64, 64, 1, True),
            (64, 128, 1, True),
            (64, 128, 2, True),
            (64, 256, 1, True),
            (64, 256, 2, True),
            (32, 128, 1, True),
            (32, 256, 1, True),
        ]:
            if BM > NQ * S and BM == 64:
                pass
            bench_fn(
                lambda BM=BM, BN=BN, NS=NS, exp2=exp2: run_v2(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, causal, BM, BN, NS, exp2),
                ref, dt, f"v2 BM{BM} BN{BN} NS{NS} e2={int(exp2)}",
            )

        # 2. Split-KV sweeps for long SKV / small grid
        if SKV >= 1024:
            for BM, BN, NS, NSPLIT in [
                (64, 64, 1, 14),
                (64, 128, 1, 14),
                (64, 128, 1, 7),
                (64, 128, 1, 8),
                (64, 128, 2, 14),
                (64, 256, 1, 7),
                (64, 256, 1, 14),
                (32, 128, 1, 7),
                (64, 128, 1, 4),
            ]:
                if triton.cdiv(SKV, BN) < NSPLIT:
                    continue
                bench_fn(
                    lambda BM=BM, BN=BN, NS=NS, NSPLIT=NSPLIT: run_splitkv(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, bsnd, causal, BM, BN, NS, NSPLIT),
                    ref, dt, f"skv BM{BM} BN{BN} NS{NS} S={NSPLIT}",
                )


if __name__ == "__main__":
    main()
