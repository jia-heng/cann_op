#!/usr/bin/env python
"""Targeted A/B experiments (round 2):
  A. Case 1: BN=512 (dual-acc & split-K) + faster split-K Pass2 (BH=512)
  B. Case 4: var=4 with EVEN_M/EVEN_N + silu in p1_left + 1-floor round + fp32 vs bf16 dl + BN=512
  C. Case 3 & 10: var=3 with EVEN_M/EVEN_N + 1-floor round + ns=3 + opt Pass2

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_opts2.py
"""
import importlib
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

mod = importlib.import_module("cann_bench.grouped_matmul_swiglu_quant")
from bench_local.prof_one import CASES, make_group_list, reference
from bench_local.exp_opts import (
    profile_fn,
    check_acc,
    build_meta,
    _gmsq_splitk_p1_kernel,
    _gmsq_pass2_opt_kernel,
)


# ---------------------------------------------------------------------------
# Fast Pass1 (var=3) with EVEN_M/EVEN_N + 1-floor round
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_pass1_opt_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr,
    pmax_ptr, y_ptr,
    meta_ptr,
    N, H, M,
    T_N, TOTAL_TILES, NUM_CORES,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_K: tl.constexpr, EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (tile_idx >= bound).to(tl.int32)

        w_base = w_ptr + tl.load(w_delta_ptr + e)
        ws_base = ws_ptr + tl.load(wsd_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

        local = tile_idx - lo_e
        if BM_FAST:
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        bl_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]
        br_ptrs = bl_ptrs + H

        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    bl = tl.load(bl_ptrs)
                    br = tl.load(br_ptrs)
                else:
                    bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                    br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :] & mask_k[:, None], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :] & mask_k[:, None], other=0)
            acc_l += tl.dot(a, bl)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            bl_ptrs += BK * N
            br_ptrs += BK * N

        if EVEN_M:
            xs = tl.load(xs_ptr + offs_m)
        else:
            xs = tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        if EVEN_N:
            wsl = tl.load(ws_base + offs_n)
            wsr = tl.load(ws_base + offs_n + H)
        else:
            wsl = tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
            wsr = tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)

        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        right = acc_r.to(tl.float32) * xs[:, None] * wsr[None, :]
        act = left * (1.0 / (1.0 + tl.exp(-left))) * right

        rmax = tl.max(tl.abs(act), axis=1)
        if not EVEN_M:
            rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        tq = act * (127.0 / tmax)[:, None]
        abs_q = tl.floor(tl.abs(tq) + 0.5)
        tqi = tl.where(tq >= 0.0, abs_q, -abs_q).to(tl.int32)
        tqi = tl.minimum(tl.maximum(tqi, -128), 127)
        if EVEN_M and EVEN_N:
            tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], tqi.to(tl.int8))
            tl.store(pmax_ptr + bn * M + offs_m, rmax)
        else:
            tl.store(
                y_ptr + offs_m[:, None] * H + offs_n[None, :],
                tqi.to(tl.int8),
                mask=mask_m[:, None] & mask_nl[None, :],
            )
            tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)


# ---------------------------------------------------------------------------
# Fast Split-halves (var=4) with EVEN_M/EVEN_N + silu in left + 1-floor round
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_p1_left_opt_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr, dl_ptr,
    meta_ptr,
    N, H, M,
    T_N, TOTAL_TILES, NUM_CORES,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_K: tl.constexpr, EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr, DO_SILU: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (tile_idx >= bound).to(tl.int32)
        w_base = w_ptr + tl.load(w_delta_ptr + e)
        ws_base = ws_ptr + tl.load(wsd_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)
        local = tile_idx - lo_e
        if BM_FAST:
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_nl = offs_n < H

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        bl_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]
        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    bl = tl.load(bl_ptrs)
                else:
                    bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :] & mask_k[:, None], other=0)
            acc_l += tl.dot(a, bl)
            a_ptrs += BK
            bl_ptrs += BK * N

        xs = tl.load(xs_ptr + offs_m) if EVEN_M else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsl = tl.load(ws_base + offs_n) if EVEN_N else tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        if DO_SILU:
            left = left * (1.0 / (1.0 + tl.exp(-left)))
        if EVEN_M and EVEN_N:
            tl.store(dl_ptr + offs_m[:, None] * H + offs_n[None, :], left)
        else:
            tl.store(
                dl_ptr + offs_m[:, None] * H + offs_n[None, :],
                left,
                mask=mask_m[:, None] & mask_nl[None, :],
            )


@triton.jit
def _gmsq_p1_right_opt_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr, dl_ptr,
    pmax_ptr, y_ptr,
    meta_ptr,
    N, H, M,
    T_N, TOTAL_TILES, NUM_CORES,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_K: tl.constexpr, EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr, LEFT_IS_SILU: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (tile_idx >= bound).to(tl.int32)
        w_base = w_ptr + tl.load(w_delta_ptr + e)
        ws_base = ws_ptr + tl.load(wsd_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)
        local = tile_idx - lo_e
        if BM_FAST:
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        br_ptrs = w_base + offs_k[:, None] * N + (offs_n + H)[None, :]
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    br = tl.load(br_ptrs)
                else:
                    br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :] & mask_k[:, None], other=0)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            br_ptrs += BK * N

        xs = tl.load(xs_ptr + offs_m) if EVEN_M else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsr = tl.load(ws_base + offs_n + H) if EVEN_N else tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        right = acc_r.to(tl.float32) * xs[:, None] * wsr[None, :]
        if EVEN_M and EVEN_N:
            left = tl.load(dl_ptr + offs_m[:, None] * H + offs_n[None, :]).to(tl.float32)
        else:
            left = tl.load(
                dl_ptr + offs_m[:, None] * H + offs_n[None, :],
                mask=mask_m[:, None] & mask_nl[None, :],
                other=0.0,
            ).to(tl.float32)
        if LEFT_IS_SILU:
            act = left * right
        else:
            act = left * (1.0 / (1.0 + tl.exp(-left))) * right

        rmax = tl.max(tl.abs(act), axis=1)
        if not EVEN_M:
            rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        tq = act * (127.0 / tmax)[:, None]
        abs_q = tl.floor(tl.abs(tq) + 0.5)
        tqi = tl.where(tq >= 0.0, abs_q, -abs_q).to(tl.int32)
        tqi = tl.minimum(tl.maximum(tqi, -128), 127)
        if EVEN_M and EVEN_N:
            tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], tqi.to(tl.int8))
            tl.store(pmax_ptr + bn * M + offs_m, rmax)
        else:
            tl.store(
                y_ptr + offs_m[:, None] * H + offs_n[None, :],
                tqi.to(tl.int8),
                mask=mask_m[:, None] & mask_nl[None, :],
            )
            tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)


# ---------------------------------------------------------------------------
# Fast Split-K Pass2 (chunked BH so BR can be larger)
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_splitk_p2_fast_kernel(
    part_l_ptr, part_r_ptr, ws_ptr, xs_ptr, y_ptr, ys_ptr,
    row_e_ptr,
    M, N, NUM_CORES,
    H: tl.constexpr, SK: tl.constexpr, BR: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, H)
    num_rb = M // BR
    mh = M * H

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        es = tl.load(row_e_ptr + rows)
        base = rows[:, None] * H + offs_h[None, :]
        sum_l = tl.load(part_l_ptr + base)
        sum_r = tl.load(part_r_ptr + base)
        for s in range(1, SK):
            sum_l += tl.load(part_l_ptr + s * mh + base)
            sum_r += tl.load(part_r_ptr + s * mh + base)

        xs = tl.load(xs_ptr + rows)
        wsl = tl.load(ws_ptr + es[:, None] * N + offs_h[None, :])
        wsr = tl.load(ws_ptr + es[:, None] * N + (offs_h + H)[None, :])

        left = sum_l.to(tl.float32) * xs[:, None] * wsl
        right = sum_r.to(tl.float32) * xs[:, None] * wsr
        act = left * (1.0 / (1.0 + tl.exp(-left))) * right

        amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1.1754944e-38)
        tl.store(ys_ptr + rows, amax * (1.0 / 127.0))

        q = act * (127.0 / amax)[:, None]
        abs_q = tl.floor(tl.abs(q) + 0.5)
        qi = tl.where(q >= 0.0, abs_q, -abs_q).to(tl.int32)
        qi = tl.minimum(tl.maximum(qi, -128), 127)
        tl.store(y_ptr + base, qi.to(tl.int8))


def test_case1():
    cid = 1
    M, K, N, E, E_eff = CASES[cid]
    H = N // 2
    group_list = make_group_list(M, E, E_eff)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    y_ref, ys_ref = reference(x, w, ws, xs, group_list)
    aicore, veccore = mod._get_cores()

    print(f"\n=== Exp2A: Case 1 (M={M} K={K} N={N} E={E}) ===")
    tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
    print(f"  BASELINE: {tot_b:.2f} us [{det_b}]")

    # 1. var=3 opt with BN=256 and BN=512
    for BN, BK, ns in [(256, 256, 3), (512, 256, 2), (512, 256, 3), (512, 128, 3)]:
        BM = 16
        meta, e_c, T_N, total_tiles, bm_fast, even_m = build_meta(M, K, N, E, group_list, BM, BN, x.device)
        nc = total_tiles if total_tiles <= 4 * aicore else min(total_tiles, aicore)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        pmax = torch.empty((T_N, M), dtype=torch.float32, device=x.device)
        TPAD = mod._next_pow2(T_N)
        BR_p2 = 8
        grid2 = (min(triton.cdiv(M, BR_p2), veccore * 2),)

        def run_v3():
            _gmsq_pass1_opt_kernel[(nc,)](
                x, w, ws, xs, pmax, y, meta,
                N, H, M, T_N, total_tiles, nc,
                K=K, BM=BM, BN=BN, BK=BK,
                E_C=e_c, EVEN_K=(K % BK == 0), EVEN_M=even_m, EVEN_N=(H % BN == 0),
                BM_FAST=bm_fast, num_stages=ns,
            )
            _gmsq_pass2_opt_kernel[grid2](
                y, pmax, y, ys, M, H, T_N, grid2[0],
                BR=BR_p2, BH=BN, TPAD=TPAD, EVEN_M=(M % BR_p2 == 0), EVEN_H=(H % BN == 0),
                I8_IN=True, BN=BN, num_warps=4,
            )
            return y, ys

        try:
            yo, yso = run_v3()
            torch.npu.synchronize()
            acc = check_acc(yo, yso, y_ref, ys_ref)
            tot, det = profile_fn(run_v3)
            print(f"  v3_opt BM={BM} BN={BN} BK={BK} ns={ns}: {tot:.2f} us [{det}] {acc}")
        except Exception as e:
            print(f"  v3_opt BN={BN} BK={BK} ns={ns}: FAILED {type(e).__name__}: {str(e)[:120]}")

    # 2. Split-K with BN=512 (SK=2, 4, 7) and BN=256 (SK=2) + fast P2
    row_e_list = []
    s = 0
    for e_idx, end in enumerate(group_list):
        row_e_list.extend([e_idx] * (end - s))
        s = end
    row_e = torch.tensor(row_e_list, dtype=torch.int32, device=x.device)

    for SK, BN, BK, ns, BR in [
        (2, 256, 256, 3, 2),
        (2, 512, 256, 2, 2),
        (2, 512, 256, 3, 2),
        (4, 512, 256, 2, 2),
        (7, 512, 256, 2, 2),
    ]:
        BM = 16
        K_CHUNK = K // SK
        meta, e_c, T_N, mn_tiles, _bmf, even_m = build_meta(M, K, N, E, group_list, BM, BN, x.device)
        total_tiles = mn_tiles * SK
        nc = min(total_tiles, aicore)
        part_l = torch.empty((SK, M, H), dtype=torch.int32, device=x.device)
        part_r = torch.empty((SK, M, H), dtype=torch.int32, device=x.device)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        grid2 = (min(triton.cdiv(M, BR), veccore),)

        def run_sk():
            _gmsq_splitk_p1_kernel[(nc,)](
                x, w, part_l, part_r, meta,
                N, H, M, T_N, mn_tiles, total_tiles, nc,
                K=K, K_CHUNK=K_CHUNK, SK=SK, BM=BM, BN=BN, BK=BK,
                E_C=e_c, EVEN_M=even_m, EVEN_N=(H % BN == 0),
                num_stages=ns,
            )
            _gmsq_splitk_p2_fast_kernel[grid2](
                part_l, part_r, ws, xs, y, ys, row_e,
                M, N, grid2[0],
                H=H, SK=SK, BR=BR, num_warps=4,
            )
            return y, ys

        try:
            yo, yso = run_sk()
            torch.npu.synchronize()
            acc = check_acc(yo, yso, y_ref, ys_ref)
            tot, det = profile_fn(run_sk)
            print(f"  SK={SK} BN={BN} BK={BK} ns={ns}: {tot:.2f} us [{det}] {acc}")
        except Exception as e:
            print(f"  SK={SK} BN={BN} BK={BK} ns={ns}: FAILED {type(e).__name__}: {str(e)[:120]}")


def test_case4():
    cid = 4
    M, K, N, E, E_eff = CASES[cid]
    H = N // 2
    group_list = make_group_list(M, E, E_eff)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    y_ref, ys_ref = reference(x, w, ws, xs, group_list)
    aicore, veccore = mod._get_cores()

    print(f"\n=== Exp2B: Case 4 (M={M} K={K} N={N} E={E}) ===")
    tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
    print(f"  BASELINE: {tot_b:.2f} us [{det_b}]")

    for label, BM, BN, BK, ns, do_silu, dl_dtype in [
        ("v4_opt fp32 silu_L", 128, 256, 256, 3, True, torch.float32),
        ("v4_opt fp32 silu_R", 128, 256, 256, 3, False, torch.float32),
        ("v4_opt fp16 silu_L", 128, 256, 256, 3, True, torch.float16),
        ("v4_opt bf16 silu_L", 128, 256, 256, 3, True, torch.bfloat16),
        ("v4_opt BN512 BM64", 64, 512, 256, 3, True, torch.float32),
        ("v4_opt BN512 BM64 ns2", 64, 512, 256, 2, True, torch.float32),
    ]:
        meta, e_c, T_N, total_tiles, bm_fast, even_m = build_meta(M, K, N, E, group_list, BM, BN, x.device)
        nc = min(total_tiles, aicore)
        dl = torch.empty((M, H), dtype=dl_dtype, device=x.device)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        pmax = torch.empty((T_N, M), dtype=torch.float32, device=x.device)
        TPAD = mod._next_pow2(T_N)
        BR_p2 = 16
        grid2 = (min(triton.cdiv(M, BR_p2), veccore * 2),)

        def run_v4():
            _gmsq_p1_left_opt_kernel[(nc,)](
                x, w, ws, xs, dl, meta,
                N, H, M, T_N, total_tiles, nc,
                K=K, BM=BM, BN=BN, BK=BK,
                E_C=e_c, EVEN_K=(K % BK == 0), EVEN_M=even_m, EVEN_N=(H % BN == 0),
                BM_FAST=bm_fast, DO_SILU=do_silu, num_stages=ns,
            )
            _gmsq_p1_right_opt_kernel[(nc,)](
                x, w, ws, xs, dl, pmax, y, meta,
                N, H, M, T_N, total_tiles, nc,
                K=K, BM=BM, BN=BN, BK=BK,
                E_C=e_c, EVEN_K=(K % BK == 0), EVEN_M=even_m, EVEN_N=(H % BN == 0),
                BM_FAST=bm_fast, LEFT_IS_SILU=do_silu, num_stages=ns,
            )
            _gmsq_pass2_opt_kernel[grid2](
                y, pmax, y, ys, M, H, T_N, grid2[0],
                BR=BR_p2, BH=BN, TPAD=TPAD, EVEN_M=(M % BR_p2 == 0), EVEN_H=(H % BN == 0),
                I8_IN=True, BN=BN, num_warps=4,
            )
            return y, ys

        try:
            yo, yso = run_v4()
            torch.npu.synchronize()
            acc = check_acc(yo, yso, y_ref, ys_ref)
            tot, det = profile_fn(run_v4)
            print(f"  {label}: {tot:.2f} us [{det}] {acc}")
        except Exception as e:
            print(f"  {label}: FAILED {type(e).__name__}: {str(e)[:120]}")


def test_case3_10():
    aicore, veccore = mod._get_cores()
    for cid, configs in [
        (3, [(64, 256, 256, 3, 32), (64, 256, 256, 2, 32), (32, 512, 256, 2, 32)]),
        (10, [(128, 128, 256, 3, 32), (128, 128, 512, 2, 32)]),
    ]:
        M, K, N, E, E_eff = CASES[cid]
        H = N // 2
        group_list = make_group_list(M, E, E_eff)
        g = torch.Generator().manual_seed(0)
        x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
        w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
        ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        y_ref, ys_ref = reference(x, w, ws, xs, group_list)

        print(f"\n=== Exp2C: Case {cid} (M={M} K={K} N={N} E={E}) ===")
        tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
        print(f"  BASELINE: {tot_b:.2f} us [{det_b}]")

        for BM, BN, BK, ns, BR_p2 in configs:
            meta, e_c, T_N, total_tiles, bm_fast, even_m = build_meta(M, K, N, E, group_list, BM, BN, x.device)
            nc = min(total_tiles, aicore)
            y = torch.empty((M, H), dtype=torch.int8, device=x.device)
            ys = torch.empty((M,), dtype=torch.float32, device=x.device)
            pmax = torch.empty((T_N, M), dtype=torch.float32, device=x.device)
            TPAD = mod._next_pow2(T_N)
            grid2 = (min(triton.cdiv(M, BR_p2), veccore * 2),)

            def run_v3():
                _gmsq_pass1_opt_kernel[(nc,)](
                    x, w, ws, xs, pmax, y, meta,
                    N, H, M, T_N, total_tiles, nc,
                    K=K, BM=BM, BN=BN, BK=BK,
                    E_C=e_c, EVEN_K=(K % BK == 0), EVEN_M=even_m, EVEN_N=(H % BN == 0),
                    BM_FAST=bm_fast, num_stages=ns,
                )
                _gmsq_pass2_opt_kernel[grid2](
                    y, pmax, y, ys, M, H, T_N, grid2[0],
                    BR=BR_p2, BH=BN, TPAD=TPAD, EVEN_M=(M % BR_p2 == 0), EVEN_H=(H % BN == 0),
                    I8_IN=True, BN=BN, num_warps=4,
                )
                return y, ys

            try:
                yo, yso = run_v3()
                torch.npu.synchronize()
                acc = check_acc(yo, yso, y_ref, ys_ref)
                tot, det = profile_fn(run_v3)
                print(f"  v3_opt BM={BM} BN={BN} BK={BK} ns={ns}: {tot:.2f} us [{det}] {acc}")
            except Exception as e:
                print(f"  v3_opt BM={BM} BN={BN} BK={BK} ns={ns}: FAILED {type(e).__name__}: {str(e)[:120]}")


if __name__ == "__main__":
    test_case1()
    test_case4()
    test_case3_10()
