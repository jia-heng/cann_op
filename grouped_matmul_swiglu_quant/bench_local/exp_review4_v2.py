#!/usr/bin/env python3
"""Follow-up experiments for review items 1, 2, 3, 4:
  1. 2-loop Fused tail_reduce + Pass2 (clean prefix loop + tail suffix loop) for var=6 (c4, c5, c10, c11, c14)
  2. All-N Pass2 floorh on split2 (c10) + fast-sigmoid / TLA check
  3. Dual-acc var=3 Tail Stream-K on c2, c7, c6 (diagnose c6 + test fused tail_reduce into pass2)
  4. c11 var=7 with BM=128 SK=2 vs var=6 fused

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_review4_v2.py 2>&1 | tee log/exp_review4_v2.log
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from triton.language.extra.cann import libdevice

import cann_bench
from cann_bench.grouped_matmul_swiglu_quant import (
    _build_streamk_schedule,
    _get_cores,
    _gmsq_alln_streamk_p1_kernel,
    _gmsq_pass2_kernel,
    _gmsq_splitk_p1_kernel,
    _next_pow2,
)
from bench_local.prof_one import CASES, make_group_list, reference
from bench_local.exp_review4 import (
    _gmsq_dual_streamk_p1_kernel,
    _gmsq_dual_tail_reduce_kernel,
    _gmsq_splitk_p2_opt_kernel,
    build_meta,
    build_rb_tail_map,
    check_acc,
    make_case,
    profile_detail,
)


# ===========================================================================
# 2-loop Fused tail_reduce + Pass2 for var=6 (clean prefix + tail suffix)
# ===========================================================================
@triton.jit
def _p2_fused_2loop_kernel(
    buf_ptr, part_ptr, ws_ptr, xs_ptr,
    tail_info_ptr, rb_range_ptr, rb_tids_ptr,
    y_ptr, ys_ptr,
    M, N, H, TAIL_RB_LO, NUM_CORES,
    BM: tl.constexpr, BN: tl.constexpr,
    BR: tl.constexpr, HPAD: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr, EVEN_H: tl.constexpr,
    USE_FLOORH: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, HPAD)
    mask_h = offs_h < H
    num_rb = M // BR + (1 if M % BR else 0)

    # Loop 1: Clean DP row-blocks (0 .. TAIL_RB_LO - 1), zero buf_ptr store alias
    for rb in range(pid, TAIL_RB_LO, NUM_CORES):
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

        act = left * tl.sigmoid(left) * right
        if not EVEN_H:
            act = tl.where(mask_h[None, :], act, 0.0)

        amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1.1754944e-38)
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        q = act * (127.0 / amax)[:, None]
        if USE_FLOORH:
            qi = tl.floor(q + 0.5).to(tl.int32).to(tl.int8)
        else:
            qi = libdevice.rint(q).to(tl.int32).to(tl.int8)
        base_out = rows[:, None] * H + offs_h[None, :]
        if EVEN_M and EVEN_H:
            tl.store(y_ptr + base_out, qi)
        elif EVEN_M:
            tl.store(y_ptr + base_out, qi, mask=mask_h[None, :])
        else:
            tl.store(y_ptr + base_out, qi, mask=mask_r[:, None] & mask_h[None, :])

    # Loop 2: Tail row-blocks (TAIL_RB_LO .. num_rb - 1)
    offs_bn = tl.arange(0, BN)
    stride_slot = BM * BN
    for rb in range(TAIL_RB_LO + pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M

        e_lo = tl.load(rb_range_ptr + rb * 2)
        e_hi = tl.load(rb_range_ptr + rb * 2 + 1)
        for ei in range(e_lo, e_hi):
            t = tl.load(rb_tids_ptr + ei)
            base_i = t * 6
            m_start = tl.load(tail_info_ptr + base_i)
            row_hi = tl.load(tail_info_ptr + base_i + 1)
            n_start = tl.load(tail_info_ptr + base_i + 2)
            e_orig = tl.load(tail_info_ptr + base_i + 3)
            slot_lo = tl.load(tail_info_ptr + base_i + 4)
            slot_hi = tl.load(tail_info_ptr + base_i + 5)

            m_end = tl.minimum(m_start + BM, row_hi)
            mask_t = (rows >= m_start) & (rows < m_end)
            r_local = tl.where(mask_t, rows - m_start, 0)
            cols = n_start + offs_bn
            mask_n = cols < N
            p_off = r_local[:, None] * BN + offs_bn[None, :]

            if EVEN_M:
                acc = tl.load(part_ptr + slot_lo * stride_slot + p_off)
                for s in range(slot_lo + 1, slot_hi):
                    acc += tl.load(part_ptr + s * stride_slot + p_off)
                xs = tl.load(xs_ptr + rows)
            else:
                acc = tl.load(part_ptr + slot_lo * stride_slot + p_off, mask=mask_t[:, None], other=0)
                for s in range(slot_lo + 1, slot_hi):
                    acc += tl.load(part_ptr + s * stride_slot + p_off, mask=mask_t[:, None], other=0)
                xs = tl.load(xs_ptr + rows, mask=mask_t, other=1.0)
            ws = tl.load(ws_ptr + e_orig * N + cols) if EVEN_N else tl.load(ws_ptr + e_orig * N + cols, mask=mask_n, other=1.0)
            out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
            if EVEN_M and EVEN_N:
                tl.store(buf_ptr + rows[:, None] * N + cols[None, :], out)
            else:
                tl.store(buf_ptr + rows[:, None] * N + cols[None, :], out, mask=mask_t[:, None] & mask_n[None, :])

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

        act = left * tl.sigmoid(left) * right
        if not EVEN_H:
            act = tl.where(mask_h[None, :], act, 0.0)

        amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1.1754944e-38)
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        q = act * (127.0 / amax)[:, None]
        if USE_FLOORH:
            qi = tl.floor(q + 0.5).to(tl.int32).to(tl.int8)
        else:
            qi = libdevice.rint(q).to(tl.int32).to(tl.int8)
        base_out = rows[:, None] * H + offs_h[None, :]
        if EVEN_M and EVEN_H:
            tl.store(y_ptr + base_out, qi)
        elif EVEN_M:
            tl.store(y_ptr + base_out, qi, mask=mask_h[None, :])
        else:
            tl.store(y_ptr + base_out, qi, mask=mask_r[:, None] & mask_h[None, :])


@triton.jit
def _p2_split2_fused_2loop_kernel(
    buf_ptr, part_ptr, ws_ptr, xs_ptr,
    tail_info_ptr, rb_range_ptr, rb_tids_ptr,
    y_ptr, ys_ptr,
    M, N, H, TAIL_RB_LO, NUM_CORES,
    BM: tl.constexpr, BN: tl.constexpr,
    BR: tl.constexpr, H0: tl.constexpr, H1: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    USE_FLOORH: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_0 = tl.arange(0, H0)
    offs_1 = H0 + tl.arange(0, H1)
    mask_1 = offs_1 < H
    num_rb = M // BR + (1 if M % BR else 0)

    # Loop 1: Clean DP row-blocks
    for rb in range(pid, TAIL_RB_LO, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        b0 = rows[:, None] * N + offs_0[None, :]
        b1 = rows[:, None] * N + offs_1[None, :]
        if EVEN_M:
            l0 = tl.load(buf_ptr + b0)
            r0 = tl.load(buf_ptr + b0 + H)
            l1 = tl.load(buf_ptr + b1, mask=mask_1[None, :], other=0.0)
            r1 = tl.load(buf_ptr + b1 + H, mask=mask_1[None, :], other=0.0)
        else:
            l0 = tl.load(buf_ptr + b0, mask=mask_r[:, None], other=0.0)
            r0 = tl.load(buf_ptr + b0 + H, mask=mask_r[:, None], other=0.0)
            m1 = mask_r[:, None] & mask_1[None, :]
            l1 = tl.load(buf_ptr + b1, mask=m1, other=0.0)
            r1 = tl.load(buf_ptr + b1 + H, mask=m1, other=0.0)

        a0 = l0 * tl.sigmoid(l0) * r0
        a1 = tl.where(mask_1[None, :], l1 * tl.sigmoid(l1) * r1, 0.0)
        amax = tl.maximum(
            tl.maximum(tl.max(tl.abs(a0), axis=1), tl.max(tl.abs(a1), axis=1)),
            1.1754944e-38,
        )
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        inv = (127.0 / amax)[:, None]
        if USE_FLOORH:
            qi0 = tl.floor(a0 * inv + 0.5).to(tl.int32).to(tl.int8)
            qi1 = tl.floor(a1 * inv + 0.5).to(tl.int32).to(tl.int8)
        else:
            qi0 = libdevice.rint(a0 * inv).to(tl.int32).to(tl.int8)
            qi1 = libdevice.rint(a1 * inv).to(tl.int32).to(tl.int8)

        o0 = rows[:, None] * H + offs_0[None, :]
        o1 = rows[:, None] * H + offs_1[None, :]
        if EVEN_M:
            tl.store(y_ptr + o0, qi0)
            tl.store(y_ptr + o1, qi1, mask=mask_1[None, :])
        else:
            tl.store(y_ptr + o0, qi0, mask=mask_r[:, None])
            tl.store(y_ptr + o1, qi1, mask=mask_r[:, None] & mask_1[None, :])

    # Loop 2: Tail row-blocks
    offs_bn = tl.arange(0, BN)
    stride_slot = BM * BN
    for rb in range(TAIL_RB_LO + pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M

        e_lo = tl.load(rb_range_ptr + rb * 2)
        e_hi = tl.load(rb_range_ptr + rb * 2 + 1)
        for ei in range(e_lo, e_hi):
            t = tl.load(rb_tids_ptr + ei)
            base_i = t * 6
            m_start = tl.load(tail_info_ptr + base_i)
            row_hi = tl.load(tail_info_ptr + base_i + 1)
            n_start = tl.load(tail_info_ptr + base_i + 2)
            e_orig = tl.load(tail_info_ptr + base_i + 3)
            slot_lo = tl.load(tail_info_ptr + base_i + 4)
            slot_hi = tl.load(tail_info_ptr + base_i + 5)

            m_end = tl.minimum(m_start + BM, row_hi)
            mask_t = (rows >= m_start) & (rows < m_end)
            r_local = tl.where(mask_t, rows - m_start, 0)
            cols = n_start + offs_bn
            mask_n = cols < N
            p_off = r_local[:, None] * BN + offs_bn[None, :]

            if EVEN_M:
                acc = tl.load(part_ptr + slot_lo * stride_slot + p_off)
                for s in range(slot_lo + 1, slot_hi):
                    acc += tl.load(part_ptr + s * stride_slot + p_off)
                xs = tl.load(xs_ptr + rows)
            else:
                acc = tl.load(part_ptr + slot_lo * stride_slot + p_off, mask=mask_t[:, None], other=0)
                for s in range(slot_lo + 1, slot_hi):
                    acc += tl.load(part_ptr + s * stride_slot + p_off, mask=mask_t[:, None], other=0)
                xs = tl.load(xs_ptr + rows, mask=mask_t, other=1.0)
            ws = tl.load(ws_ptr + e_orig * N + cols) if EVEN_N else tl.load(ws_ptr + e_orig * N + cols, mask=mask_n, other=1.0)
            out = acc.to(tl.float32) * xs[:, None] * ws[None, :]
            if EVEN_M and EVEN_N:
                tl.store(buf_ptr + rows[:, None] * N + cols[None, :], out)
            else:
                tl.store(buf_ptr + rows[:, None] * N + cols[None, :], out, mask=mask_t[:, None] & mask_n[None, :])

        b0 = rows[:, None] * N + offs_0[None, :]
        b1 = rows[:, None] * N + offs_1[None, :]
        if EVEN_M:
            l0 = tl.load(buf_ptr + b0)
            r0 = tl.load(buf_ptr + b0 + H)
            l1 = tl.load(buf_ptr + b1, mask=mask_1[None, :], other=0.0)
            r1 = tl.load(buf_ptr + b1 + H, mask=mask_1[None, :], other=0.0)
        else:
            l0 = tl.load(buf_ptr + b0, mask=mask_r[:, None], other=0.0)
            r0 = tl.load(buf_ptr + b0 + H, mask=mask_r[:, None], other=0.0)
            m1 = mask_r[:, None] & mask_1[None, :]
            l1 = tl.load(buf_ptr + b1, mask=m1, other=0.0)
            r1 = tl.load(buf_ptr + b1 + H, mask=m1, other=0.0)

        a0 = l0 * tl.sigmoid(l0) * r0
        a1 = tl.where(mask_1[None, :], l1 * tl.sigmoid(l1) * r1, 0.0)
        amax = tl.maximum(
            tl.maximum(tl.max(tl.abs(a0), axis=1), tl.max(tl.abs(a1), axis=1)),
            1.1754944e-38,
        )
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        inv = (127.0 / amax)[:, None]
        if USE_FLOORH:
            qi0 = tl.floor(a0 * inv + 0.5).to(tl.int32).to(tl.int8)
            qi1 = tl.floor(a1 * inv + 0.5).to(tl.int32).to(tl.int8)
        else:
            qi0 = libdevice.rint(a0 * inv).to(tl.int32).to(tl.int8)
            qi1 = libdevice.rint(a1 * inv).to(tl.int32).to(tl.int8)

        o0 = rows[:, None] * H + offs_0[None, :]
        o1 = rows[:, None] * H + offs_1[None, :]
        if EVEN_M:
            tl.store(y_ptr + o0, qi0)
            tl.store(y_ptr + o1, qi1, mask=mask_1[None, :])
        else:
            tl.store(y_ptr + o0, qi0, mask=mask_r[:, None])
            tl.store(y_ptr + o1, qi1, mask=mask_r[:, None] & mask_1[None, :])


def main():
    aicore, veccore = _get_cores()
    print(f"Device: aicore={aicore}, veccore={veccore}")

    print("\n================ EXP 1v2: 2-loop Fused tail_reduce + Pass2 (var=6) ================")
    for cid in (11, 10, 4, 14, 5):
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(cid)
        H = N // 2
        HPAD = _next_pow2(H)
        y_ref, ys_ref = reference(x, w, ws, xs, gl)
        tot_b, det_b = profile_detail(lambda: cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl))
        print(f"\n  Case {cid} (M={M}, K={K}, N={N}, E={E}) BASELINE: {tot_b:.2f} us [{det_b}]")

        BM, BN, BK, ns = 128, 256, 256, 3
        T_N = triton.cdiv(N, BN)
        e_c, meta, total_tiles, bm_fast, even_m, tile_lo, row_lo_l, row_hi_l, mte_l, e_orig_l = build_meta(
            gl, K, N, BM, T_N, x.device
        )
        full_tiles, R, num_slots, num_segs, seg_meta, tail_info = _build_streamk_schedule(
            total_tiles, aicore, K, BK, e_c, tile_lo, row_lo_l, row_hi_l,
            mte_l, e_orig_l, T_N, BM, BN, bm_fast, x.device,
        )
        BR = 4
        ti_cpu = tail_info.cpu().tolist()
        tail_m_lo = min(ti_cpu[t * 6] for t in range(R))
        tail_rb_lo = tail_m_lo // BR
        rb_range, rb_tids = build_rb_tail_map(M, BR, BM, ti_cpu, x.device)
        buf = torch.empty((M, N), dtype=torch.float32, device=x.device)
        part = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        grid2 = (min(triton.cdiv(M, BR), veccore),)

        for use_floorh in (False, True):
            if H != HPAD and H > 512:
                H0 = HPAD // 2
                H1 = _next_pow2(H - H0)
                def _fn():
                    _gmsq_alln_streamk_p1_kernel[(aicore,)](
                        x, w, ws, xs, buf, part, meta, seg_meta,
                        N, M, T_N, full_tiles, aicore,
                        K=K, BM=BM, BN=BN, BK=BK,
                        E_C=e_c, EVEN_M=even_m, EVEN_N=(N % BN == 0),
                        BM_FAST=bm_fast, NUM_SEGS=num_segs, num_stages=ns,
                    )
                    _p2_split2_fused_2loop_kernel[grid2](
                        buf, part, ws, xs, tail_info, rb_range, rb_tids, y, ys,
                        M, N, H, tail_rb_lo, grid2[0],
                        BM=BM, BN=BN, BR=BR, H0=H0, H1=H1,
                        EVEN_M=(M % BR == 0 and even_m), EVEN_N=(N % BN == 0),
                        USE_FLOORH=use_floorh, num_warps=4,
                    )
            else:
                def _fn():
                    _gmsq_alln_streamk_p1_kernel[(aicore,)](
                        x, w, ws, xs, buf, part, meta, seg_meta,
                        N, M, T_N, full_tiles, aicore,
                        K=K, BM=BM, BN=BN, BK=BK,
                        E_C=e_c, EVEN_M=even_m, EVEN_N=(N % BN == 0),
                        BM_FAST=bm_fast, NUM_SEGS=num_segs, num_stages=ns,
                    )
                    _p2_fused_2loop_kernel[grid2](
                        buf, part, ws, xs, tail_info, rb_range, rb_tids, y, ys,
                        M, N, H, tail_rb_lo, grid2[0],
                        BM=BM, BN=BN, BR=BR, HPAD=HPAD,
                        EVEN_M=(M % BR == 0 and even_m), EVEN_N=(N % BN == 0), EVEN_H=(H == HPAD),
                        USE_FLOORH=use_floorh, num_warps=4,
                    )
            try:
                _fn()
                torch.npu.synchronize()
                cos, gt0, gt1, rel_ys, nf = check_acc(y, ys, y_ref, ys_ref)
                tot, det = profile_detail(_fn)
                tag = "2LOOP+FLOORH" if use_floorh else "2LOOP+RINT  "
                print(
                    f"    {tag} (tail_rb_lo={tail_rb_lo}/{triton.cdiv(M,BR)}): {tot:6.2f} us "
                    f"({tot_b/tot:.2f}x) [{det}] cos={cos:.7f} gt0={gt0} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}"
                )
            except Exception as ex:
                print(f"    2LOOP(floorh={use_floorh}): ERR {ex}")

    print("\n================ EXP 4v2: c11 var=7 BM=128 SK=2 ================")
    M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(11)
    H = N // 2
    y_ref, ys_ref = reference(x, w, ws, xs, gl)
    starts = [0] + gl[:-1]
    row_e = []
    for g_i in range(E):
        if gl[g_i] > starts[g_i]:
            row_e.extend([g_i] * (gl[g_i] - starts[g_i]))
    row_e_t = torch.tensor(row_e, dtype=torch.int32, device=x.device)
    for BM, SK in ((128, 2), (128, 4)):
        BN, BK, ns = 256, 256, 3
        T_N = triton.cdiv(H, BN)
        e_c, meta, total_tiles, _, even_m, *_ = build_meta(gl, K, N, BM, T_N, x.device)
        K_CHUNK = K // SK
        sk_tiles = total_tiles * SK
        nc = min(sk_tiles, aicore)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        part_l = torch.empty((SK, M, H), dtype=torch.int32, device=x.device)
        part_r = torch.empty((SK, M, H), dtype=torch.int32, device=x.device)
        def _fn():
            _gmsq_splitk_p1_kernel[(nc,)](
                x, w, part_l, part_r, meta,
                N, H, M, T_N, total_tiles, sk_tiles, nc,
                K=K, K_CHUNK=K_CHUNK, SK=SK, BM=BM, BN=BN, BK=BK,
                E_C=e_c, EVEN_M=even_m, EVEN_N=(H % BN == 0),
                num_stages=ns,
            )
            grid2 = (min(triton.cdiv(M, 2), veccore),)
            _gmsq_splitk_p2_opt_kernel[grid2](
                part_l, part_r, ws, xs, y, ys, row_e_t,
                M, N, grid2[0], H=H, SK=SK, BR=2, EVEN_M=(M % 2 == 0), num_warps=4,
            )
        try:
            _fn()
            torch.npu.synchronize()
            cos, gt0, gt1, rel_ys, nf = check_acc(y, ys, y_ref, ys_ref)
            tot, det = profile_detail(_fn)
            print(f"    c11 var7 BM={BM} SK={SK}: {tot:6.2f} us [{det}] cos={cos:.7f} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}")
        except Exception as ex:
            print(f"    c11 var7 BM={BM} SK={SK}: ERR {str(ex).splitlines()[-3:]}")

    print("\n================ EXP 3v2: Dual-acc Stream-K on c7 & diagnose c6 ================")
    for cid, BM, BR_P2, ns in ((7, 32, 8, 3), (6, 64, 16, 2), (6, 32, 16, 3)):
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(cid)
        H = N // 2
        y_ref, ys_ref = reference(x, w, ws, xs, gl)
        tot_b, det_b = profile_detail(lambda: cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl))
        BN, BK = 256, 256
        T_N = triton.cdiv(H, BN)
        e_c, meta, total_tiles, bm_fast, even_m, tile_lo, row_lo_l, row_hi_l, mte_l, e_orig_l = build_meta(
            gl, K, N, BM, T_N, x.device
        )
        full_tiles, R, num_slots, num_segs, seg_meta, tail_info = _build_streamk_schedule(
            total_tiles, aicore, K, BK, e_c, tile_lo, row_lo_l, row_hi_l,
            mte_l, e_orig_l, T_N, BM, BN, bm_fast, x.device,
        )
        if R == 0:
            print(f"  Case {cid} BM={BM}: R=0 (skip)")
            continue
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        pmax = torch.empty((T_N, M), dtype=torch.float32, device=x.device)
        part_l = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
        part_r = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
        BR_RED = min(16, BM)
        grid_red = (min(R * (BM // BR_RED), veccore),)
        TPAD = _next_pow2(T_N)
        grid2 = (min(triton.cdiv(M, BR_P2), 112),)

        def _fn():
            _gmsq_dual_streamk_p1_kernel[(aicore,)](
                x, w, ws, xs, y, pmax, part_l, part_r, meta, seg_meta,
                N, H, M, T_N, full_tiles, aicore,
                K=K, BM=BM, BN=BN, BK=BK,
                E_C=e_c, EVEN_M=even_m, EVEN_N=(H % BN == 0),
                BM_FAST=bm_fast, NUM_SEGS=num_segs, num_stages=ns,
            )
            _gmsq_dual_tail_reduce_kernel[grid_red](
                part_l, part_r, ws, xs, y, pmax, tail_info,
                N, H, M, R, grid_red[0],
                BM=BM, BN=BN, BR_RED=BR_RED,
                EVEN_M=even_m, EVEN_N=(H % BN == 0),
                num_warps=4,
            )
            _gmsq_pass2_kernel[grid2](
                y, pmax, y, ys, M, H, T_N, grid2[0],
                BR=BR_P2, BH=BN, TPAD=TPAD,
                EVEN_M=(M % BR_P2 == 0), EVEN_H=(H % BN == 0),
                I8_IN=True, BN=BN, num_warps=4,
            )
        try:
            _fn()
            torch.npu.synchronize()
            cos, gt0, gt1, rel_ys, nf = check_acc(y, ys, y_ref, ys_ref)
            tot, det = profile_detail(_fn)
            print(
                f"  Case {cid} BM={BM} ns={ns} R={R}: {tot:6.2f} us vs {tot_b:.2f} us "
                f"({tot_b/tot:.2f}x) [{det}] cos={cos:.7f} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}"
            )
        except Exception as ex:
            lines = [l for l in str(ex).splitlines() if "error:" in l or "overflow" in l]
            print(f"  Case {cid} BM={BM} ns={ns} R={R}: ERR {lines[:2]}")


if __name__ == "__main__":
    main()
