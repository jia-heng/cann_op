#!/usr/bin/env python3
"""Verify Dual-acc Stream-K accuracy fix on c2, c6, c7 + split2 floorh on c10.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_dual_sk_fix.py 2>&1 | tee log/exp_dual_sk_fix.log
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

import cann_bench
from cann_bench.grouped_matmul_swiglu_quant import (
    _build_streamk_schedule,
    _get_cores,
    _gmsq_pass2_kernel,
    _next_pow2,
)
from bench_local.prof_one import reference
from bench_local.exp_review4 import (
    _gmsq_dual_tail_reduce_kernel,
    build_meta,
    check_acc,
    make_case,
    profile_detail,
)


# 2-loop Dual-acc Stream-K with serialized L->silu->R + floor(q+0.5) (UB-friendly for BM=64)
@triton.jit
def _gmsq_dual_sk_2loop_p1_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr,
    y_ptr, pmax_ptr, part_l_ptr, part_r_ptr,
    meta_ptr, seg_meta_ptr,
    N, H, M,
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

    # Phase 1: Full DP waves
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
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        bl_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]
        br_ptrs = bl_ptrs + H

        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            a = tl.load(a_ptrs) if EVEN_M else tl.load(a_ptrs, mask=mask_m[:, None], other=0)
            if EVEN_N:
                bl = tl.load(bl_ptrs)
                br = tl.load(br_ptrs)
            else:
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            acc_l += tl.dot(a, bl)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            bl_ptrs += BK * N
            br_ptrs += BK * N

        xs = tl.load(xs_ptr + offs_m) if EVEN_M else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsl = tl.load(ws_base + offs_n) if EVEN_N else tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        silu = left * tl.sigmoid(left)
        wsr = tl.load(ws_base + offs_n + H) if EVEN_N else tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        act = silu * (acc_r.to(tl.float32) * xs[:, None] * wsr[None, :])
        if not EVEN_N:
            act = tl.where(mask_nl[None, :], act, 0.0)
        rmax = tl.max(tl.abs(act), axis=1)
        if not EVEN_M:
            rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        tqi = tl.floor(act * (127.0 / tmax)[:, None] + 0.5).to(tl.int32).to(tl.int8)
        if EVEN_M and EVEN_N:
            tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], tqi)
            tl.store(pmax_ptr + bn * M + offs_m, rmax)
        else:
            tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :], tqi, mask=mask_m[:, None] & mask_nl[None, :])
            tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)

    # Phase 2: Tail Stream-K across all NUM_CORES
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
            mask_nl = offs_n < H
            mask_nr = (offs_n + H) < N

            k_start = k_lo * BK
            a_ptrs = x_ptr + offs_m[:, None] * K + (k_start + offs_k)[None, :]
            bl_ptrs = w_base + (k_start + offs_k)[:, None] * N + offs_n[None, :]
            br_ptrs = bl_ptrs + H

            acc_lt = tl.zeros((BM, BN), dtype=tl.int32)
            acc_rt = tl.zeros((BM, BN), dtype=tl.int32)
            for _kb in range(k_lo, k_hi):
                a = tl.load(a_ptrs) if EVEN_M else tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    bl = tl.load(bl_ptrs)
                    br = tl.load(br_ptrs)
                else:
                    bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                    br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
                acc_lt += tl.dot(a, bl)
                acc_rt += tl.dot(a, br)
                a_ptrs += BK
                bl_ptrs += BK * N
                br_ptrs += BK * N

            p_off = slot * (BM * BN) + offs_sm[:, None] * BN + offs_sn[None, :]
            tl.store(part_l_ptr + p_off, acc_lt)
            tl.store(part_r_ptr + p_off, acc_rt)


# Non-serialized split2 + floor(q+0.5) for c10
@triton.jit
def _p2_split2_floorh_kernel(
    buf_ptr, y_ptr, ys_ptr,
    M, N, H, NUM_CORES,
    BR: tl.constexpr, H0: tl.constexpr, H1: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_0 = tl.arange(0, H0)
    offs_1 = H0 + tl.arange(0, H1)
    mask_1 = offs_1 < H
    num_rb = M // BR + (1 if M % BR else 0)

    for rb in range(pid, num_rb, NUM_CORES):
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
        qi0 = tl.floor(a0 * inv + 0.5).to(tl.int32).to(tl.int8)
        qi1 = tl.floor(a1 * inv + 0.5).to(tl.int32).to(tl.int8)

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
    print("=== 2-loop Dual-acc Stream-K (serialized L->silu->R + floorh) ===")
    for cid, BM, BR_P2 in ((2, 32, 8), (7, 32, 8), (6, 64, 16)):
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(cid)
        H = N // 2
        y_ref, ys_ref = reference(x, w, ws, xs, gl)
        tot_b, det_b = profile_detail(lambda: cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl))
        BN, BK, ns = 256, 256, 3
        T_N = triton.cdiv(H, BN)
        e_c, meta, total_tiles, bm_fast, even_m, tile_lo, row_lo_l, row_hi_l, mte_l, e_orig_l = build_meta(
            gl, K, N, BM, T_N, x.device
        )
        full_tiles, R, num_slots, num_segs, seg_meta, tail_info = _build_streamk_schedule(
            total_tiles, aicore, K, BK, e_c, tile_lo, row_lo_l, row_hi_l,
            mte_l, e_orig_l, T_N, BM, BN, bm_fast, x.device,
        )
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
            _gmsq_dual_sk_2loop_p1_kernel[(aicore,)](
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
                f"  c{cid:02d} BM={BM} R={R}: {tot:6.2f} us vs {tot_b:.2f} us ({tot_b/tot:.2f}x) "
                f"[{det}] cos={cos:.7f} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}"
            )
        except Exception as ex:
            lines = [l for l in str(ex).splitlines() if "error:" in l or "overflow" in l]
            print(f"  c{cid:02d} BM={BM} R={R}: ERR {lines[:2]}")

    print("\n=== c10 split2 non-serialized + floorh ===")
    M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(10)
    H = N // 2
    HPAD = _next_pow2(H)
    H0 = HPAD // 2
    H1 = _next_pow2(H - H0)
    g = torch.Generator().manual_seed(109)
    buf = (torch.randn((M, N), generator=g, dtype=torch.float32) * 2.0).npu()
    l_ref, r_ref = buf[:, :H], buf[:, H:]
    act_ref = l_ref * torch.sigmoid(l_ref) * r_ref
    amax_ref = act_ref.abs().amax(dim=1).clamp_min(1.1754944e-38)
    ys_ref = amax_ref / 127.0
    q_ref = act_ref * (127.0 / amax_ref)[:, None]
    y_ref = torch.where(q_ref >= 0, torch.floor(q_ref.abs() + 0.5), -torch.floor(q_ref.abs() + 0.5)).to(torch.int8)
    y = torch.empty((M, H), dtype=torch.int8, device=buf.device)
    ys = torch.empty((M,), dtype=torch.float32, device=buf.device)
    grid2 = (min(triton.cdiv(M, 4), veccore),)
    def _fn10():
        _p2_split2_floorh_kernel[grid2](
            buf, y, ys, M, N, H, grid2[0],
            BR=4, H0=H0, H1=H1, EVEN_M=(M % 4 == 0), num_warps=4,
        )
    _fn10()
    torch.npu.synchronize()
    cos, gt0, gt1, rel_ys, nf = check_acc(y, ys, y_ref, ys_ref)
    tot, det = profile_detail(_fn10)
    print(f"  c10 split2+floorh BR=4: {tot:6.2f} us [{det}] cos={cos:.7f} gt0={gt0} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}")


if __name__ == "__main__":
    main()
