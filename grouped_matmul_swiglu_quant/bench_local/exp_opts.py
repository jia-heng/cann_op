#!/usr/bin/env python
"""A/B benchmark for grouped_matmul_swiglu_quant optimizations:
  1. var=5: Single-kernel sequential-halves with L2-hot per-core scratchpad (Case 4, Case 3)
  2. Split-K (SK=2, 7) pure-Cube Pass1 + fused reduce/SwiGLU/quant Pass2 (Case 1)
  3. Optimized Pass2 (hoisted inv_amax, 1-floor round, no redundant clamp, EVEN_H, 56-core grid)

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_opts.py
"""
import csv
import glob
import importlib
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl

mod = importlib.import_module("cann_bench.grouped_matmul_swiglu_quant")
from bench_local.prof_one import CASES, make_group_list, reference


def profile_fn(fn, iters=15, warmup=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="exp_gmsq_")
    exp = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=exp,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out),
    ) as prof:
        for _ in range(iters):
            fn()
            prof.step()
        torch.npu.synchronize()

    rows = []
    for path in glob.glob(
        os.path.join(out, "*", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv")
    ):
        with open(path, newline="") as fh:
            rows.extend(list(csv.DictReader(fh)))
    shutil.rmtree(out, ignore_errors=True)

    by_name = {}
    for r in rows:
        name = r.get("Name") or r.get("Op Name") or "?"
        by_name.setdefault(name, []).append(r)

    total = 0.0
    parts = []
    for name, rlist in by_name.items():
        durs = [
            float(r["Duration(us)"]) if r.get("Duration(us)") else float(r.get("Duration(ns)", 0)) / 1000.0
            for r in rlist
        ]
        m = sum(durs) / iters
        total += m
        s = rlist[len(rlist) // 2]
        mac = s.get("aic_mac_ratio", "")
        mte2 = s.get("aic_mte2_ratio", "")
        vec = s.get("aiv_vec_ratio", "")
        parts.append(f"{name}={m:.2f}us(mac={mac},mte2={mte2},vec={vec})")
    return total, " | ".join(parts)


def check_acc(y, ys, y_ref, ys_ref):
    diff_y = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
    gt1 = int((diff_y > 1).sum())
    gt0 = int((diff_y > 0).sum())
    cos = float(torch.nn.functional.cosine_similarity(y.float().flatten(), y_ref.float().flatten(), dim=0))
    rel_ys = float(((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max())
    nf = int((~torch.isfinite(ys)).sum())
    return f"cos={cos:.7f} gt0={gt0} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}"


# ============================================================================
# Exp 1: Single-kernel sequential-halves with L2-hot per-core scratchpad
# ============================================================================
@triton.jit
def _gmsq_p1_seq_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr,
    scratch_ptr, pmax_ptr, y_ptr,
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

    scr_base = scratch_ptr + pid * (BM * BN)
    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    scr_ptrs = scr_base + offs_sm[:, None] * BN + offs_sn[None, :]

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
        offs_k = tl.arange(0, BK)

        # --- Left half GEMM + SiLU -> per-core L2 scratch ---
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

        xs = tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsl = tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        silu_l = left / (1.0 + tl.exp(-left))
        tl.store(scr_ptrs, silu_l)

        # --- Right half GEMM + SwiGLU + tile-local int8 quant ---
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

        xs2 = tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsr = tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        right = acc_r.to(tl.float32) * xs2[:, None] * wsr[None, :]
        silu_l2 = tl.load(scr_ptrs)
        act = silu_l2 * right
        rmax = tl.max(tl.abs(act), axis=1)
        rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        inv_sc = 127.0 / tmax
        tq = act * inv_sc[:, None]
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


# ============================================================================
# Exp 2: Split-K Pass1 (pure Cube) + Fused K-reduce/SwiGLU/Quant Pass2 (Vector)
# ============================================================================
@triton.jit
def _gmsq_splitk_p1_kernel(
    x_ptr, w_ptr, part_l_ptr, part_r_ptr,
    meta_ptr,
    N, H, M,
    T_N, TOTAL_MN_TILES, TOTAL_TILES, NUM_CORES,
    K: tl.constexpr, K_CHUNK: tl.constexpr, SK: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1

    offs_sm = tl.arange(0, BM)
    offs_sn = tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    for task_idx in range(pid, TOTAL_TILES, NUM_CORES):
        sk = task_idx // TOTAL_MN_TILES
        mn_idx = task_idx - sk * TOTAL_MN_TILES

        e = 0
        for i in range(E_C - 1):
            bound = tl.load(tile_lo_ptr + i + 1).to(tl.int32)
            e += (mn_idx >= bound).to(tl.int32)

        w_base = w_ptr + tl.load(w_delta_ptr + e)
        lo_e = tl.load(tile_lo_ptr + e).to(tl.int32)
        row_lo = tl.load(row_lo_ptr + e).to(tl.int32)
        row_hi = tl.load(row_hi_ptr + e).to(tl.int32)
        local = mn_idx - lo_e
        bm = local // T_N
        bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + offs_sm
        mask_m = offs_m < row_hi
        offs_n = bn * BN + offs_sn
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        k_start = sk * K_CHUNK
        a_ptrs = x_ptr + offs_m[:, None] * K + (k_start + offs_k)[None, :]
        bl_ptrs = w_base + (k_start + offs_k)[:, None] * N + offs_n[None, :]
        br_ptrs = bl_ptrs + H

        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K_CHUNK, BK):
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
            acc_l += tl.dot(a, bl)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            bl_ptrs += BK * N
            br_ptrs += BK * N

        out_off = sk * (M * H) + offs_m[:, None] * H + offs_n[None, :]
        if EVEN_M and EVEN_N:
            tl.store(part_l_ptr + out_off, acc_l)
            tl.store(part_r_ptr + out_off, acc_r)
        else:
            tl.store(part_l_ptr + out_off, acc_l, mask=mask_m[:, None] & mask_nl[None, :])
            tl.store(part_r_ptr + out_off, acc_r, mask=mask_m[:, None] & mask_nr[None, :])


@triton.jit
def _gmsq_splitk_p2_kernel(
    part_l_ptr, part_r_ptr, ws_ptr, xs_ptr, y_ptr, ys_ptr,
    row_e_ptr,
    M, N, NUM_CORES,
    H: tl.constexpr, SK: tl.constexpr, BR: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, H)
    num_rb = M // BR + (1 if M % BR else 0)
    mh = M * H

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        # All rows in a block may span experts; load per-row expert index
        es = tl.load(row_e_ptr + rows, mask=mask_r, other=0)

        sum_l = tl.zeros((BR, H), dtype=tl.int32)
        sum_r = tl.zeros((BR, H), dtype=tl.int32)
        base = rows[:, None] * H + offs_h[None, :]
        for s in range(SK):
            sum_l += tl.load(part_l_ptr + s * mh + base, mask=mask_r[:, None], other=0)
            sum_r += tl.load(part_r_ptr + s * mh + base, mask=mask_r[:, None], other=0)

        xs = tl.load(xs_ptr + rows, mask=mask_r, other=1.0)
        wsl = tl.load(ws_ptr + es[:, None] * N + offs_h[None, :], mask=mask_r[:, None], other=1.0)
        wsr = tl.load(ws_ptr + es[:, None] * N + (offs_h + H)[None, :], mask=mask_r[:, None], other=1.0)

        left = sum_l.to(tl.float32) * xs[:, None] * wsl
        right = sum_r.to(tl.float32) * xs[:, None] * wsr
        act = left * (1.0 / (1.0 + tl.exp(-left))) * right

        amax = tl.max(tl.abs(act), axis=1)
        amax = tl.maximum(amax, 1.1754944e-38)
        ysc = amax / 127.0
        tl.store(ys_ptr + rows, ysc, mask=mask_r)

        inv_ysc = 127.0 / amax
        q = act * inv_ysc[:, None]
        abs_q = tl.floor(tl.abs(q) + 0.5)
        qi = tl.where(q >= 0.0, abs_q, -abs_q).to(tl.int32)
        qi = tl.minimum(tl.maximum(qi, -128), 127)
        tl.store(y_ptr + base, qi.to(tl.int8), mask=mask_r[:, None])


# ============================================================================
# Exp 3: Optimized Pass 2
# ============================================================================
@triton.jit
def _gmsq_pass2_opt_kernel(
    act_ptr, pmax_ptr, y_ptr, ys_ptr,
    M, H, T_N, NUM_CORES,
    BR: tl.constexpr, BH: tl.constexpr, TPAD: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_H: tl.constexpr,
    I8_IN: tl.constexpr = True, BN: tl.constexpr = 256,
):
    pid = tl.program_id(0)
    offs_t = tl.arange(0, TPAD)
    offs_r = tl.arange(0, BR)
    num_rb = M // BR + (1 if M % BR else 0)
    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        if EVEN_M:
            p = tl.load(pmax_ptr + offs_t[:, None] * M + rows[None, :],
                        mask=(offs_t[:, None] < T_N), other=0.0)
        else:
            p = tl.load(pmax_ptr + offs_t[:, None] * M + rows[None, :],
                        mask=(offs_t[:, None] < T_N) & mask_r[None, :], other=0.0)
        amax = tl.max(p, axis=0)
        amax = tl.maximum(amax, 1.1754944e-38)
        ys = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ys)
        else:
            tl.store(ys_ptr + rows, ys, mask=mask_r)

        inv_amax = 1.0 / amax
        for h0 in range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            if I8_IN:
                if EVEN_M:
                    ratio = tl.load(pmax_ptr + (h0 // BN) * M + rows)
                else:
                    ratio = tl.load(pmax_ptr + (h0 // BN) * M + rows, mask=mask_r, other=0.0)
                if EVEN_M and EVEN_H:
                    q = tl.load(act_ptr + rows[:, None] * H + offs_h[None, :]).to(tl.float32)
                else:
                    q = tl.load(act_ptr + rows[:, None] * H + offs_h[None, :],
                                mask=mask_r[:, None] & mask_h[None, :], other=0).to(tl.float32)
                v = q * (ratio * inv_amax)[:, None]
                abs_q = tl.floor(tl.abs(v) + 0.5)
                qi = tl.where(v >= 0.0, abs_q, -abs_q).to(tl.int32)
            else:
                inv_ys = 127.0 * inv_amax
                a = tl.load(act_ptr + rows[:, None] * H + offs_h[None, :],
                            mask=mask_r[:, None] & mask_h[None, :], other=0.0)
                v = a * inv_ys[:, None]
                abs_q = tl.floor(tl.abs(v) + 0.5)
                qi = tl.where(v >= 0.0, abs_q, -abs_q).to(tl.int32)
                qi = tl.minimum(tl.maximum(qi, -128), 127)
            if EVEN_M and EVEN_H:
                tl.store(y_ptr + rows[:, None] * H + offs_h[None, :], qi.to(tl.int8))
            else:
                tl.store(y_ptr + rows[:, None] * H + offs_h[None, :],
                         qi.to(tl.int8), mask=mask_r[:, None] & mask_h[None, :])


def build_meta(M, K, N, E, group_list, BM, BN, device):
    H = N // 2
    T_N = triton.cdiv(H, BN)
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


def run_exp1(cid):
    M, K, N, E, E_eff = CASES[cid]
    H = N // 2
    group_list = make_group_list(M, E, E_eff)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    y_ref, ys_ref = reference(x, w, ws, xs, group_list)

    print(f"\n=== EXP1 (var=5 L2-scratch seq-halves) Case {cid}: M={M} K={K} N={N} E={E} ===")
    tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
    print(f"  BASELINE: {tot_b:.2f} us  [{det_b}]")

    aicore, veccore = mod._get_cores()
    for BM, BN, BK, ns in [(128, 256, 256, 3), (128, 256, 256, 2)]:
        meta, e_c, T_N, total_tiles, bm_fast, even_m = build_meta(M, K, N, E, group_list, BM, BN, x.device)
        nc = min(total_tiles, aicore)
        scratch = torch.empty((nc, BM, BN), dtype=torch.float32, device=x.device)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        pmax = torch.empty((T_N, M), dtype=torch.float32, device=x.device)
        TPAD = mod._next_pow2(T_N)
        BR_p2 = 16 if M >= 1024 else 8
        grid2 = (min(triton.cdiv(M, BR_p2), veccore * 2),)

        def run_seq():
            _gmsq_p1_seq_kernel[(nc,)](
                x, w, ws, xs, scratch, pmax, y, meta,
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
            yo, yso = run_seq()
            torch.npu.synchronize()
            acc = check_acc(yo, yso, y_ref, ys_ref)
            tot, det = profile_fn(run_seq)
            print(f"  SEQ BM={BM} BN={BN} BK={BK} ns={ns}: {tot:.2f} us  [{det}]  {acc}")
        except Exception as e:
            print(f"  SEQ BM={BM} BN={BN} BK={BK} ns={ns}: FAILED {type(e).__name__}: {str(e)[:120]}")


def run_exp2_splitk(cid=1):
    M, K, N, E, E_eff = CASES[cid]
    H = N // 2
    group_list = make_group_list(M, E, E_eff)
    g = torch.Generator().manual_seed(0)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    y_ref, ys_ref = reference(x, w, ws, xs, group_list)

    print(f"\n=== EXP2 (Split-K) Case {cid}: M={M} K={K} N={N} E={E} ===")
    tot_b, det_b = profile_fn(lambda: mod.grouped_matmul_swiglu_quant(x, w, ws, xs, group_list))
    print(f"  BASELINE: {tot_b:.2f} us  [{det_b}]")

    aicore, veccore = mod._get_cores()
    row_e_list = []
    s = 0
    for e_idx, end in enumerate(group_list):
        row_e_list.extend([e_idx] * (end - s))
        s = end
    row_e = torch.tensor(row_e_list, dtype=torch.int32, device=x.device)

    for SK, BM, BN, BK, ns, BR in [
        (2, 16, 256, 256, 3, 2),
        (2, 16, 256, 256, 3, 4),
        (4, 16, 256, 256, 3, 2),
        (7, 16, 256, 256, 3, 2),
    ]:
        if K % (SK * BK) != 0:
            continue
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
            _gmsq_splitk_p2_kernel[grid2](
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
            print(f"  SK={SK} BM={BM} BN={BN} BK={BK} BR={BR}: {tot:.2f} us  [{det}]  {acc}")
        except Exception as e:
            print(f"  SK={SK} BR={BR}: FAILED {type(e).__name__}: {str(e)[:120]}")


def run_exp3_pass2():
    print("\n=== EXP3 (Pass2 Opt) on Cases 1, 3, 4, 10 ===")
    _aicore, veccore = mod._get_cores()
    for cid in [1, 3, 4, 10]:
        M, K, N, E, E_eff = CASES[cid]
        H = N // 2
        cfg = mod._CONFIG_TABLE[(M, K, N, E, E_eff)]
        BN = cfg[2]
        T_N = triton.cdiv(H, BN)
        TPAD = mod._next_pow2(T_N)
        act_i8 = torch.randint(-127, 128, (M, H), dtype=torch.int8, device="npu")
        pmax = (torch.rand((T_N, M), dtype=torch.float32, device="npu") * 10.0 + 0.1)
        y1 = torch.empty((M, H), dtype=torch.int8, device="npu")
        ys1 = torch.empty((M,), dtype=torch.float32, device="npu")
        y2 = torch.empty((M, H), dtype=torch.int8, device="npu")
        ys2 = torch.empty((M,), dtype=torch.float32, device="npu")

        br_b, bh_b, pw_b, pg_b = mod._P2_TABLE[(M, K, N)]
        g_b = (min(triton.cdiv(M, br_b), pg_b),)
        t_b, _ = profile_fn(lambda: mod._gmsq_pass2_kernel[g_b](
            act_i8, pmax, y1, ys1, M, H, T_N, g_b[0],
            BR=br_b, BH=bh_b, TPAD=TPAD, RECIP=0, I8_IN=True, BN=BN, num_warps=pw_b,
        ))
        print(f"  Case {cid} (M={M}, H={H}, BN={BN}): baseline={t_b:.2f} us (BR={br_b}, nw={pw_b})")
        for br in [4, 8, 16, 32]:
            if M < br:
                continue
            g_o = (min(triton.cdiv(M, br), veccore * 2),)
            t_o, _ = profile_fn(lambda: _gmsq_pass2_opt_kernel[g_o](
                act_i8, pmax, y2, ys2, M, H, T_N, g_o[0],
                BR=br, BH=BN, TPAD=TPAD, EVEN_M=(M % br == 0), EVEN_H=(H % BN == 0),
                I8_IN=True, BN=BN, num_warps=4,
            ))
            max_diff = int((y1.to(torch.int32) - y2.to(torch.int32)).abs().max())
            print(f"    opt BR={br:2d} grid={g_o[0]:3d}: {t_o:.2f} us (max_diff={max_diff})")


if __name__ == "__main__":
    run_exp1(4)
    run_exp1(3)
    run_exp2_splitk(1)
    run_exp3_pass2()
