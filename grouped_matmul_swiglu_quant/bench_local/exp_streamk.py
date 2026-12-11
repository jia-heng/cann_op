#!/usr/bin/env python
"""A/B benchmark for All-N + Deterministic Tail Stream-K + Fast SwiGLU-Quant Pass2.

Eliminates 28-core wave-tail waste on c1, c3, c4, c5, c10, c14, c20.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_streamk.py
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
from bench_local.exp_opts import profile_fn, check_acc


@triton.jit
def _gmsq_alln_streamk_p1_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr, buf_ptr, part_ptr,
    meta_ptr, seg_meta_ptr,
    N, M,
    T_N, FULL_TILES, NUM_CORES,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    BM_FAST: tl.constexpr, NUM_SEGS: tl.constexpr,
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

    # --- Phase 1: Full data-parallel waves ---
    for tile_idx in range(pid, FULL_TILES, NUM_CORES):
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
        mask_n = offs_n < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            if EVEN_N:
                b = tl.load(b_ptrs)
            else:
                b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
            acc += tl.dot(a, b)
            a_ptrs += BK
            b_ptrs += BK * N

        xs = tl.load(xs_ptr + offs_m) if EVEN_M else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        ws = tl.load(ws_base + offs_n) if EVEN_N else tl.load(ws_base + offs_n, mask=mask_n, other=1.0)
        out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        if EVEN_M and EVEN_N:
            tl.store(buf_ptr + offs_m[:, None] * N + offs_n[None, :], out)
        else:
            tl.store(
                buf_ptr + offs_m[:, None] * N + offs_n[None, :],
                out,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    # --- Phase 2: Tail Stream-K (all NUM_CORES share remaining R tiles) ---
    # seg_meta layout: [NUM_CORES, 2, 4] int32 -> (tile_idx, k_lo, k_hi, slot)
    for seg in range(NUM_SEGS):
        s_off = (pid * 2 + seg) * 4
        t_idx = tl.load(seg_meta_ptr + s_off)
        if t_idx >= 0:
            k_lo = tl.load(seg_meta_ptr + s_off + 1)
            k_hi = tl.load(seg_meta_ptr + s_off + 2)
            slot = tl.load(seg_meta_ptr + s_off + 3)

            e = 0
            for i in range(E_C - 1):
                bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
                e += (t_idx >= bound).to(tl.int32)

            w_base = w_ptr + tl.load(w_delta_ptr + e)
            lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
            row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
            row_hi = tl.load(row_hi_ptr + e).to(tl.int32)

            local = t_idx - lo_e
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
            mask_n = offs_n < N

            k_start = k_lo * BK
            a_ptrs = x_ptr + offs_m[:, None] * K + (k_start + offs_k)[None, :]
            b_ptrs = w_base + (k_start + offs_k)[:, None] * N + offs_n[None, :]

            acc_t = tl.zeros((BM, BN), dtype=tl.int32)
            for _kb in range(k_lo, k_hi):
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    b = tl.load(b_ptrs)
                else:
                    b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
                acc_t += tl.dot(a, b)
                a_ptrs += BK
                b_ptrs += BK * N

            tl.store(
                part_ptr + slot * (BM * BN) + offs_sm[:, None] * BN + offs_sn[None, :],
                acc_t,
            )


@triton.jit
def _gmsq_tail_reduce_kernel(
    part_ptr, ws_ptr, xs_ptr, buf_ptr,
    tail_info_ptr,  # [R, 6] int32: (m_start, row_hi, n_start, e_orig, slot_lo, slot_hi)
    N, R, NUM_BLOCKS,
    BM: tl.constexpr, BN: tl.constexpr, BR_RED: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    chunks_per_tile = BM // BR_RED
    total_chunks = R * chunks_per_tile
    offs_r = tl.arange(0, BR_RED)
    offs_n = tl.arange(0, BN)
    stride_slot = BM * BN

    for cid in range(pid, total_chunks, NUM_BLOCKS):
        t = cid // chunks_per_tile
        rc = cid - t * chunks_per_tile
        base_i = t * 6
        m_start = tl.load(tail_info_ptr + base_i)
        row_hi = tl.load(tail_info_ptr + base_i + 1)
        n_start = tl.load(tail_info_ptr + base_i + 2)
        e_orig = tl.load(tail_info_ptr + base_i + 3)
        slot_lo = tl.load(tail_info_ptr + base_i + 4)
        slot_hi = tl.load(tail_info_ptr + base_i + 5)

        r_local = rc * BR_RED + offs_r
        offs_m = m_start + r_local
        mask_m = offs_m < row_hi
        cols = n_start + offs_n
        mask_n = cols < N

        p_off = r_local[:, None] * BN + offs_n[None, :]
        acc = tl.load(part_ptr + slot_lo * stride_slot + p_off)
        for s in range(slot_lo + 1, slot_hi):
            acc += tl.load(part_ptr + s * stride_slot + p_off)

        xs = tl.load(xs_ptr + offs_m) if EVEN_M else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        ws = tl.load(ws_ptr + e_orig * N + cols) if EVEN_N else tl.load(ws_ptr + e_orig * N + cols, mask=mask_n, other=1.0)
        out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
        if EVEN_M and EVEN_N:
            tl.store(buf_ptr + offs_m[:, None] * N + cols[None, :], out)
        else:
            tl.store(
                buf_ptr + offs_m[:, None] * N + cols[None, :],
                out,
                mask=mask_m[:, None] & mask_n[None, :],
            )


@triton.jit
def _gmsq_swiglu_quant_p2_opt_kernel(
    buf_ptr, y_ptr, ys_ptr,
    M, N, H, NUM_CORES,
    BR: tl.constexpr, HPAD: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_H: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, HPAD)
    mask_h = offs_h < H
    num_rb = M // BR + (1 if M % BR else 0)

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        base_in = rows[:, None] * N + offs_h[None, :]
        if EVEN_M and EVEN_H:
            left = tl.load(buf_ptr + base_in)
            right = tl.load(buf_ptr + base_in + H)
        elif EVEN_M:
            left = tl.load(buf_ptr + base_in, mask=mask_h[None, :], other=0.0)
            right = tl.load(buf_ptr + base_in + H, mask=mask_h[None, :], other=0.0)
        else:
            m2 = mask_r[:, None] & mask_h[None, :]
            left = tl.load(buf_ptr + base_in, mask=m2, other=0.0)
            right = tl.load(buf_ptr + base_in + H, mask=m2, other=0.0)

        act = left * (1.0 / (1.0 + tl.exp(-left))) * right
        if not EVEN_H:
            act = tl.where(mask_h[None, :], act, 0.0)

        amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1.1754944e-38)
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        q = act * (127.0 / amax)[:, None]
        abs_q = tl.floor(tl.abs(q) + 0.5)
        qi = tl.where(q >= 0.0, abs_q, -abs_q).to(tl.int32)
        qi = tl.minimum(tl.maximum(qi, -128), 127)
        base_out = rows[:, None] * H + offs_h[None, :]
        if EVEN_M and EVEN_H:
            tl.store(y_ptr + base_out, qi.to(tl.int8))
        elif EVEN_M:
            tl.store(y_ptr + base_out, qi.to(tl.int8), mask=mask_h[None, :])
        else:
            tl.store(y_ptr + base_out, qi.to(tl.int8), mask=mask_r[:, None] & mask_h[None, :])


def build_streamk_meta(M, K, N, E, group_list, BM, BN, BK, aicore, device):
    T_N = triton.cdiv(N, BN)
    starts = [0] + group_list[:-1]
    w_deltas, wsd_deltas, tile_lo, row_lo_l, row_hi_l, mte_l, e_orig_l = [], [], [0], [], [], [], []
    total_tiles = 0
    even_m = True
    for g in range(E):
        s, e = starts[g], group_list[g]
        if s == e:
            continue
        if (e - s) % BM != 0:
            even_m = False
        w_deltas.append(g * K * N)
        wsd_deltas.append(g * N)
        mte = triton.cdiv(e - s, BM)
        mte_l.append(mte)
        e_orig_l.append(g)
        total_tiles += mte * T_N
        tile_lo.append(total_tiles)
        row_lo_l.append(s)
        row_hi_l.append(e)
    e_c = len(w_deltas)
    meta = torch.tensor(
        w_deltas + wsd_deltas + tile_lo + row_lo_l + row_hi_l + mte_l,
        dtype=torch.int64, device=device,
    )
    bm_fast = any(m > 1 for m in mte_l)

    w_full = total_tiles // aicore
    R = total_tiles - w_full * aicore
    full_tiles = w_full * aicore
    NK = K // BK

    # Build tail stream-K schedule
    seg_meta_list = [-1, 0, 0, 0] * (aicore * 2)
    tail_slots = [[] for _ in range(R)]
    has_seg2 = False
    if R > 0:
        tot_tk = R * NK
        base = tot_tk // aicore
        rem = tot_tk % aicore
        # First collect segments per core, then assign contiguous slots per tail tile
        core_segs = []
        for pid in range(aicore):
            g_lo = pid * base + min(pid, rem)
            g_hi = g_lo + base + (1 if pid < rem else 0)
            segs = []
            if g_lo < g_hi:
                t0 = g_lo // NK
                k0_lo = g_lo - t0 * NK
                k0_hi = min(NK, g_hi - t0 * NK)
                segs.append((t0, k0_lo, k0_hi))
                if g_hi > (t0 + 1) * NK:
                    t1 = t0 + 1
                    k1_lo = 0
                    k1_hi = g_hi - t1 * NK
                    segs.append((t1, k1_lo, k1_hi))
                    has_seg2 = True
            core_segs.append(segs)

        # Assign slots grouped by tail tile t so each tail tile has contiguous [slot_lo, slot_hi)
        slot_cur = 0
        tile_slot_range = []
        seg_to_slot = {}
        for t in range(R):
            s_lo = slot_cur
            for pid in range(aicore):
                for seg_i, (tt, klo, khi) in enumerate(core_segs[pid]):
                    if tt == t:
                        seg_to_slot[(pid, seg_i)] = slot_cur
                        slot_cur += 1
            tile_slot_range.append((s_lo, slot_cur))
        num_slots = slot_cur

        for pid in range(aicore):
            for seg_i, (tt, klo, khi) in enumerate(core_segs[pid]):
                off = (pid * 2 + seg_i) * 4
                seg_meta_list[off] = full_tiles + tt
                seg_meta_list[off + 1] = klo
                seg_meta_list[off + 2] = khi
                seg_meta_list[off + 3] = seg_to_slot[(pid, seg_i)]

        # Build tail_info: (m_start, row_hi, n_start, e_orig, slot_lo, slot_hi)
        tail_info_list = []
        for t in range(R):
            tidx = full_tiles + t
            # find expert index in active list
            ei = 0
            for i in range(e_c - 1):
                if tidx >= tile_lo[i + 1]:
                    ei += 1
            local = tidx - tile_lo[ei]
            if bm_fast:
                mte = mte_l[ei]
                bn = local // mte
                bm = local - bn * mte
            else:
                bm = local // T_N
                bn = local - bm * T_N
            m_start = row_lo_l[ei] + bm * BM
            row_hi = row_hi_l[ei]
            n_start = bn * BN
            s_lo, s_hi = tile_slot_range[t]
            tail_info_list.extend([m_start, row_hi, n_start, e_orig_l[ei], s_lo, s_hi])
    else:
        num_slots = 1
        tail_info_list = [0] * 6

    seg_meta = torch.tensor(seg_meta_list, dtype=torch.int32, device=device)
    tail_info = torch.tensor(tail_info_list, dtype=torch.int32, device=device)
    return (
        meta, seg_meta, tail_info, e_c, T_N, total_tiles, full_tiles, R,
        num_slots, bm_fast, even_m, (2 if has_seg2 else 1),
    )


def test_case(cid, BM, BN, BK, ns=3, BR=4, grid2_mul=1):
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

    print(f"\n=== Stream-K Case {cid}: M={M} K={K} N={N} E={E} ===")
    tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
    print(f"  BASELINE : {tot_b:7.2f} us  [{det_b}]")

    (
        meta, seg_meta, tail_info, e_c, T_N, total_tiles, full_tiles, R,
        num_slots, bm_fast, even_m, num_segs,
    ) = build_streamk_meta(M, K, N, E, group_list, BM, BN, BK, aicore, x.device)

    buf = torch.empty((M, N), dtype=torch.float32, device=x.device)
    part = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
    y = torch.empty((M, H), dtype=torch.int8, device=x.device)
    ys = torch.empty((M,), dtype=torch.float32, device=x.device)
    HPAD = mod._next_pow2(H)
    BR_RED = min(16, BM)
    chunks_red = R * (BM // BR_RED)
    grid_red = (min(chunks_red, veccore),)
    grid2 = (min(triton.cdiv(M, BR), veccore * grid2_mul),)

    def run_sk():
        _gmsq_alln_streamk_p1_kernel[(aicore,)](
            x, w, ws, xs, buf, part, meta, seg_meta,
            N, M, T_N, full_tiles, aicore,
            K=K, BM=BM, BN=BN, BK=BK,
            E_C=e_c, EVEN_M=even_m, EVEN_N=(N % BN == 0),
            BM_FAST=bm_fast, NUM_SEGS=num_segs,
            num_stages=ns,
        )
        if R > 0:
            _gmsq_tail_reduce_kernel[grid_red](
                part, ws, xs, buf, tail_info,
                N, R, grid_red[0],
                BM=BM, BN=BN, BR_RED=BR_RED,
                EVEN_M=even_m, EVEN_N=(N % BN == 0),
                num_warps=4,
            )
        _gmsq_swiglu_quant_p2_opt_kernel[grid2](
            buf, y, ys, M, N, H, grid2[0],
            BR=BR, HPAD=HPAD,
            EVEN_M=(M % BR == 0), EVEN_H=(H == HPAD),
            num_warps=4,
        )
        return y, ys

    try:
        yo, yso = run_sk()
        torch.npu.synchronize()
        acc = check_acc(yo, yso, y_ref, ys_ref)
        tot, det = profile_fn(run_sk)
        print(
            f"  STREAMK (R={R:2d} slots={num_slots:2d} g2={grid2[0]:3d}): "
            f"{tot:7.2f} us ({tot_b/tot:.2f}x)  [{det}]  {acc}"
        )
    except Exception as e:
        print(f"  STREAMK FAILED: {type(e).__name__}: {str(e)[:200]}")


if __name__ == "__main__":
    test_case(1, 16, 256, 256, ns=3, BR=4, grid2_mul=1)
    test_case(3, 128, 256, 256, ns=3, BR=4, grid2_mul=1)
    test_case(4, 128, 256, 256, ns=3, BR=4, grid2_mul=1)
    test_case(5, 128, 256, 256, ns=3, BR=4, grid2_mul=1)
    test_case(10, 128, 256, 256, ns=3, BR=4, grid2_mul=1)
    test_case(14, 128, 256, 256, ns=3, BR=4, grid2_mul=1)
    test_case(20, 128, 256, 256, ns=3, BR=4, grid2_mul=1)
