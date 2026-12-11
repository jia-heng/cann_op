#!/usr/bin/env python
"""A/B benchmark for all-N single-kernel Pass1 (BM=128, BN=256) + 1-pass SwiGLU+Quant Pass2.

Tests Cases 1, 3, 4, 10, 14, 20 against current baseline.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_alln.py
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
def _gmsq_alln_p1_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr, buf_ptr,
    meta_ptr,
    N, M,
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
        mask_n = offs_n < N

        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        b_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]

        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                if EVEN_M:
                    a = tl.load(a_ptrs)
                else:
                    a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                if EVEN_N:
                    b = tl.load(b_ptrs)
                else:
                    b = tl.load(b_ptrs, mask=mask_n[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                b = tl.load(b_ptrs, mask=mask_n[None, :] & mask_k[:, None], other=0)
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


@triton.jit
def _gmsq_swiglu_quant_p2_kernel(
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
        else:
            tl.store(y_ptr + base_out, qi.to(tl.int8), mask=mask_r[:, None] & mask_h[None, :])


def build_alln_meta(M, K, N, E, group_list, BM, BN, device):
    T_N = triton.cdiv(N, BN)
    starts = [0] + group_list[:-1]
    w_deltas, wsd_deltas, tile_lo, row_lo_l, row_hi_l, mte_l = [], [], [0], [], [], []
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
    return meta, e_c, T_N, total_tiles, bm_fast, even_m


def test_case(cid, configs):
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

    print(f"\n=== All-N Case {cid}: M={M} K={K} N={N} E={E} ===")
    tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
    print(f"  BASELINE: {tot_b:.2f} us  [{det_b}]")

    HPAD = mod._next_pow2(H)
    for BM, BN, BK, ns, BR in configs:
        meta, e_c, T_N, total_tiles, bm_fast, even_m = build_alln_meta(M, K, N, E, group_list, BM, BN, x.device)
        nc = min(total_tiles, aicore)
        buf = torch.empty((M, N), dtype=torch.float32, device=x.device)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        grid2 = (min(triton.cdiv(M, BR), veccore * 2),)

        def run_alln():
            _gmsq_alln_p1_kernel[(nc,)](
                x, w, ws, xs, buf, meta,
                N, M, T_N, total_tiles, nc,
                K=K, BM=BM, BN=BN, BK=BK,
                E_C=e_c, EVEN_K=(K % BK == 0), EVEN_M=even_m, EVEN_N=(N % BN == 0),
                BM_FAST=bm_fast, num_stages=ns,
            )
            _gmsq_swiglu_quant_p2_kernel[grid2](
                buf, y, ys,
                M, N, H, grid2[0],
                BR=BR, HPAD=HPAD,
                EVEN_M=(M % BR == 0), EVEN_H=(H == HPAD),
                num_warps=4,
            )
            return y, ys

        try:
            yo, yso = run_alln()
            torch.npu.synchronize()
            acc = check_acc(yo, yso, y_ref, ys_ref)
            tot, det = profile_fn(run_alln)
            print(f"  ALLN BM={BM:3d} BN={BN:3d} BK={BK:3d} ns={ns} BR={BR}: {tot:7.2f} us ({tot_b/tot:.2f}x) [{det}] {acc}")
        except Exception as e:
            print(f"  ALLN BM={BM:3d} BN={BN:3d} BK={BK:3d} ns={ns} BR={BR}: FAILED {type(e).__name__}: {str(e)[:120]}")


if __name__ == "__main__":
    test_case(1, [(16, 256, 256, 3, 2), (16, 256, 256, 3, 4)])
    test_case(3, [(128, 256, 256, 3, 4), (128, 256, 256, 3, 8), (128, 256, 256, 2, 4)])
    test_case(4, [(128, 256, 256, 3, 4), (128, 256, 256, 3, 8)])
    test_case(10, [(128, 256, 256, 3, 4), (128, 256, 256, 3, 8)])
    test_case(14, [(128, 256, 256, 3, 4), (128, 256, 256, 3, 8)])
    test_case(20, [(128, 256, 256, 3, 4), (128, 256, 256, 3, 8)])
