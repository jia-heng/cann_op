#!/usr/bin/env python
"""Focused A/B test:
  1. Pass2 SwiGLU+Quant micro-opts (no redundant clamp, num_warps, BR, H=1408 split) on Case 5 & Case 10.
  2. All-N / Stream-K vs Baseline on mid-size cases: Case 6, Case 11, Case 13.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_p2_and_mid.py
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
from bench_local.exp_alln import _gmsq_alln_p1_kernel, build_alln_meta
from bench_local.exp_streamk import (
    _gmsq_alln_streamk_p1_kernel,
    _gmsq_tail_reduce_kernel,
    build_streamk_meta,
)


@triton.jit
def _gmsq_swiglu_quant_p2_v2_kernel(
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
        abs_q = tl.floor(tl.abs(q) + 0.5)
        qi = tl.where(q >= 0.0, abs_q, -abs_q).to(tl.int8)
        base_out = rows[:, None] * H + offs_h[None, :]
        if EVEN_M and EVEN_H:
            tl.store(y_ptr + base_out, qi)
        elif EVEN_M:
            tl.store(y_ptr + base_out, qi, mask=mask_h[None, :])
        else:
            tl.store(y_ptr + base_out, qi, mask=mask_r[:, None] & mask_h[None, :])


@triton.jit
def _gmsq_swiglu_quant_p2_split2_kernel(
    buf_ptr, y_ptr, ys_ptr,
    M, N, H, NUM_CORES,
    BR: tl.constexpr, H0: tl.constexpr, H1: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Split non-pow2 H into H0 (pow2) + H1 (pow2 >= H-H0) to avoid big padding waste."""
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
        q0 = a0 * inv
        aq0 = tl.floor(tl.abs(q0) + 0.5)
        qi0 = tl.where(q0 >= 0.0, aq0, -aq0).to(tl.int8)

        q1 = a1 * inv
        aq1 = tl.floor(tl.abs(q1) + 0.5)
        qi1 = tl.where(q1 >= 0.0, aq1, -aq1).to(tl.int8)

        o0 = rows[:, None] * H + offs_0[None, :]
        o1 = rows[:, None] * H + offs_1[None, :]
        if EVEN_M:
            tl.store(y_ptr + o0, qi0)
            tl.store(y_ptr + o1, qi1, mask=mask_1[None, :])
        else:
            tl.store(y_ptr + o0, qi0, mask=mask_r[:, None])
            tl.store(y_ptr + o1, qi1, mask=mask_r[:, None] & mask_1[None, :])


def bench_p2():
    _aicore, veccore = mod._get_cores()
    print("=== Bench Pass2 SwiGLU+Quant micro-opts ===")
    for cid in [5, 10]:
        M, K, N, E, E_eff = CASES[cid]
        H = N // 2
        HPAD = mod._next_pow2(H)
        buf = (torch.randn((M, N), dtype=torch.float32, device="npu") * 2.0)
        y = torch.empty((M, H), dtype=torch.int8, device="npu")
        ys = torch.empty((M,), dtype=torch.float32, device="npu")

        # Reference
        l_ref, r_ref = buf[:, :H], buf[:, H:]
        act_ref = l_ref * torch.sigmoid(l_ref) * r_ref
        amax_ref = act_ref.abs().amax(dim=-1).clamp_min(1.1754944e-38)
        ys_ref = amax_ref / 127.0
        q_ref = act_ref / ys_ref[:, None]
        y_ref = torch.where(q_ref >= 0.0, torch.floor(q_ref + 0.5), -torch.floor(0.5 - q_ref)).clamp(-128, 127).to(torch.int8)

        print(f"\n  Case {cid} (M={M}, H={H}, HPAD={HPAD}):")
        for br in [2, 4]:
            for nw in [4, 8]:
                g2 = (min(triton.cdiv(M, br), veccore),)
                def run_v2():
                    _gmsq_swiglu_quant_p2_v2_kernel[g2](
                        buf, y, ys, M, N, H, g2[0],
                        BR=br, HPAD=HPAD, EVEN_M=(M % br == 0), EVEN_H=(H == HPAD),
                        num_warps=nw,
                    )
                try:
                    run_v2()
                    torch.npu.synchronize()
                    acc = check_acc(y, ys, y_ref, ys_ref)
                    tot, det = profile_fn(run_v2)
                    print(f"    v2 BR={br} nw={nw}: {tot:6.2f} us [{det}] {acc}")
                except Exception as e:
                    print(f"    v2 BR={br} nw={nw}: FAILED {type(e).__name__}")

        if H != HPAD:
            H0 = HPAD // 2
            H1 = mod._next_pow2(H - H0)
            for br in [2, 4]:
                for nw in [4, 8]:
                    g2 = (min(triton.cdiv(M, br), veccore),)
                    def run_sp():
                        _gmsq_swiglu_quant_p2_split2_kernel[g2](
                            buf, y, ys, M, N, H, g2[0],
                            BR=br, H0=H0, H1=H1, EVEN_M=(M % br == 0),
                            num_warps=nw,
                        )
                    try:
                        run_sp()
                        torch.npu.synchronize()
                        acc = check_acc(y, ys, y_ref, ys_ref)
                        tot, det = profile_fn(run_sp)
                        print(f"    split2({H0}+{H1}) BR={br} nw={nw}: {tot:6.2f} us [{det}] {acc}")
                    except Exception as e:
                        print(f"    split2({H0}+{H1}) BR={br} nw={nw}: FAILED {type(e).__name__}")


def bench_mid():
    aicore, veccore = mod._get_cores()
    print("\n=== Bench Mid Cases (6, 11, 13) ===")
    for cid, BM, BN, BK, ns in [
        (6, 64, 256, 256, 3),
        (11, 128, 256, 256, 3),
        (13, 128, 256, 256, 3),
    ]:
        M, K, N, E, E_eff = CASES[cid]
        H = N // 2
        HPAD = mod._next_pow2(H)
        group_list = make_group_list(M, E, E_eff)
        g = torch.Generator().manual_seed(0)
        x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
        w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
        ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        y_ref, ys_ref = reference(x, w, ws, xs, group_list)

        print(f"\n  Case {cid}: M={M} K={K} N={N} E={E}")
        tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
        print(f"    BASELINE : {tot_b:7.2f} us [{det_b}]")

        # All-N DP
        meta, e_c, T_N, total_tiles, bm_fast, even_m = build_alln_meta(M, K, N, E, group_list, BM, BN, x.device)
        nc = min(total_tiles, aicore)
        buf = torch.empty((M, N), dtype=torch.float32, device=x.device)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        BR = 4
        grid2 = (min(triton.cdiv(M, BR), veccore),)

        def run_dp():
            _gmsq_alln_p1_kernel[(nc,)](
                x, w, ws, xs, buf, meta, N, M, T_N, total_tiles, nc,
                K=K, BM=BM, BN=BN, BK=BK, E_C=e_c, EVEN_K=(K % BK == 0),
                EVEN_M=even_m, EVEN_N=(N % BN == 0), BM_FAST=bm_fast, num_stages=ns,
            )
            _gmsq_swiglu_quant_p2_v2_kernel[grid2](
                buf, y, ys, M, N, H, grid2[0],
                BR=BR, HPAD=HPAD, EVEN_M=(M % BR == 0), EVEN_H=(H == HPAD),
                num_warps=4,
            )
            return y, ys

        yo, yso = run_dp()
        torch.npu.synchronize()
        acc = check_acc(yo, yso, y_ref, ys_ref)
        tot_dp, det_dp = profile_fn(run_dp)
        print(f"    ALLN-DP  : {tot_dp:7.2f} us ({tot_b/tot_dp:.2f}x) [{det_dp}] {acc}")

        # All-N Stream-K
        (
            meta_s, seg_meta, tail_info, e_c, T_N, total_tiles, full_tiles, R,
            num_slots, bm_fast, even_m, num_segs,
        ) = build_streamk_meta(M, K, N, E, group_list, BM, BN, BK, aicore, x.device)
        if R > 0:
            part = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
            BR_RED = min(16, BM)
            grid_red = (min(R * (BM // BR_RED), veccore),)

            def run_sk():
                _gmsq_alln_streamk_p1_kernel[(aicore,)](
                    x, w, ws, xs, buf, part, meta_s, seg_meta,
                    N, M, T_N, full_tiles, aicore,
                    K=K, BM=BM, BN=BN, BK=BK, E_C=e_c, EVEN_M=even_m, EVEN_N=(N % BN == 0),
                    BM_FAST=bm_fast, NUM_SEGS=num_segs, num_stages=ns,
                )
                _gmsq_tail_reduce_kernel[grid_red](
                    part, ws, xs, buf, tail_info, N, R, grid_red[0],
                    BM=BM, BN=BN, BR_RED=BR_RED, EVEN_M=even_m, EVEN_N=(N % BN == 0),
                    num_warps=4,
                )
                _gmsq_swiglu_quant_p2_v2_kernel[grid2](
                    buf, y, ys, M, N, H, grid2[0],
                    BR=BR, HPAD=HPAD, EVEN_M=(M % BR == 0), EVEN_H=(H == HPAD),
                    num_warps=4,
                )
                return y, ys

            yo, yso = run_sk()
            torch.npu.synchronize()
            acc = check_acc(yo, yso, y_ref, ys_ref)
            tot_sk, det_sk = profile_fn(run_sk)
            print(f"    STREAMK(R={R:2d}): {tot_sk:7.2f} us ({tot_b/tot_sk:.2f}x) [{det_sk}] {acc}")


if __name__ == "__main__":
    bench_p2()
    bench_mid()
