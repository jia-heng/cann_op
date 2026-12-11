#!/usr/bin/env python3
"""Targeted experiments for the 4 grouped_matmul_swiglu_quant review items:
  1. Fuse tail_reduce into Pass2 (var=6: c4, c10, c11, c14)
  2. All-N Pass2 vector op reduction (c3, c4, c5, c10)
  3. Dual-acc var=3 Tail Stream-K minimal verification (c2, c6)
  4. BR_SK sweep on var=7 (c1, c11)

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/exp_review4.py 2>&1 | tee log/exp_review4.log
"""
import csv
import glob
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
from triton.language.extra.cann import libdevice

import cann_bench
from cann_bench.grouped_matmul_swiglu_quant import (
    _build_streamk_schedule,
    _get_cores,
    _gmsq_alln_streamk_p1_kernel,
    _gmsq_pass2_kernel,
    _gmsq_splitk_p1_kernel,
    _gmsq_splitk_p2_kernel,
    _gmsq_swiglu_quant_p2_kernel,
    _gmsq_swiglu_quant_p2_split2_kernel,
    _next_pow2,
)
from bench_local.prof_one import CASES, make_group_list, reference


def make_case(cid):
    M, K, N, E, E_eff = CASES[cid]
    gl = make_group_list(M, E, E_eff)
    g = torch.Generator().manual_seed(cid)
    x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
    w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
    ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
    return M, K, N, E, E_eff, gl, x, w, ws, xs


def check_acc(y, ys, y_ref, ys_ref):
    diff_y = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
    gt0 = int((diff_y > 0).sum())
    gt1 = int((diff_y > 1).sum())
    cos = float(torch.nn.functional.cosine_similarity(
        y.float().flatten(), y_ref.float().flatten(), dim=0
    ))
    rel_ys = float(((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max())
    nf = int((~torch.isfinite(ys)).sum())
    return cos, gt0, gt1, rel_ys, nf


def profile_detail(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="exp_r4_")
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

    by_name = {}
    order = []
    for path in glob.glob(
        os.path.join(out, "*", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv")
    ):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                name = r.get("Name", "unknown")
                dur = float(r["Duration(us)"]) if r.get("Duration(us)") else float(r.get("Duration(ns)", 0)) / 1000.0
                mac = float(r.get("aic_mac_ratio") or 0.0)
                mte2 = float(r.get("aic_mte2_ratio") or 0.0)
                vec = float(r.get("aiv_vec_ratio") or 0.0)
                if name not in by_name:
                    by_name[name] = [0.0, 0.0, 0.0, 0.0, 0]
                    order.append(name)
                by_name[name][0] += dur
                by_name[name][1] += mac
                by_name[name][2] += mte2
                by_name[name][3] += vec
                by_name[name][4] += 1
    shutil.rmtree(out, ignore_errors=True)
    tot = sum(v[0] for v in by_name.values()) / iters
    parts = []
    for n in order:
        d, ma, mt, ve, cnt = by_name[n]
        parts.append(f"{n}={d/iters:.2f}us(mac={ma/cnt:.3f},mte2={mt/cnt:.3f},vec={ve/cnt:.3f})")
    return tot, " | ".join(parts)


def build_meta(ends, K, N, BM, T_N, device):
    E = len(ends)
    starts = [0] + ends[:-1]
    w_deltas, wsd_deltas, tile_lo, row_lo_l, row_hi_l, mte_l, e_orig_l = (
        [], [], [0], [], [], [], [],
    )
    total_tiles = 0
    even_m = True
    for g in range(E):
        s, e = starts[g], ends[g]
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
    return e_c, meta, total_tiles, bm_fast, even_m, tile_lo, row_lo_l, row_hi_l, mte_l, e_orig_l


def build_rb_tail_map(M, BR, BM, tail_info_cpu, device):
    """Map each Pass2 row-block rb -> list of overlapping tail tile indices."""
    num_rb = triton.cdiv(M, BR)
    R = len(tail_info_cpu) // 6
    buckets = [[] for _ in range(num_rb)]
    for t in range(R):
        m_start = tail_info_cpu[t * 6]
        row_hi = tail_info_cpu[t * 6 + 1]
        m_end = min(m_start + BM, row_hi)
        rb_lo = m_start // BR
        rb_hi = (m_end - 1) // BR + 1
        for rb in range(rb_lo, rb_hi):
            buckets[rb].append(t)
    rb_range = []
    rb_tids = []
    for rb in range(num_rb):
        lo = len(rb_tids)
        rb_tids.extend(buckets[rb])
        rb_range.extend([lo, len(rb_tids)])
    if not rb_tids:
        rb_tids = [0]
    return (
        torch.tensor(rb_range, dtype=torch.int32, device=device),
        torch.tensor(rb_tids, dtype=torch.int32, device=device),
    )


# ===========================================================================
# Exp 2 kernels: All-N Pass2 vector op reduction
# ===========================================================================
@triton.jit
def _p2_fast_kernel(
    buf_ptr, y_ptr, ys_ptr,
    M, N, H, NUM_CORES,
    BR: tl.constexpr, HPAD: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_H: tl.constexpr,
    ROUND_MODE: tl.constexpr,  # 0=baseline, 1=rint, 2=round, 3=floor_half
    SILU_DIV: tl.constexpr,    # 0=left*sigmoid(left)*right, 1=(left*right)/(1+exp(-left))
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

        if SILU_DIV == 1:
            act = (left * right) / (1.0 + tl.exp(-left))
        elif SILU_DIV == 2:
            act = (left * right) / (1.0 + tl.exp2(-left * 1.4426950408889634))
        else:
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
        if ROUND_MODE == 0:
            abs_q = tl.floor(tl.abs(q) + 0.5)
            qi = tl.where(q >= 0.0, abs_q, -abs_q).to(tl.int8)
        elif ROUND_MODE == 1:
            qi = libdevice.rint(q).to(tl.int32).to(tl.int8)
        elif ROUND_MODE == 2:
            qi = libdevice.round(q).to(tl.int32).to(tl.int8)
        else:
            qi = tl.floor(q + 0.5).to(tl.int32).to(tl.int8)

        base_out = rows[:, None] * H + offs_h[None, :]
        if EVEN_M and EVEN_H:
            tl.store(y_ptr + base_out, qi)
        elif EVEN_M:
            tl.store(y_ptr + base_out, qi, mask=mask_h[None, :])
        else:
            tl.store(y_ptr + base_out, qi, mask=mask_r[:, None] & mask_h[None, :])


@triton.jit
def _p2_split2_fast_kernel(
    buf_ptr, y_ptr, ys_ptr,
    M, N, H, NUM_CORES,
    BR: tl.constexpr, H0: tl.constexpr, H1: tl.constexpr,
    EVEN_M: tl.constexpr,
    ROUND_MODE: tl.constexpr,
    SILU_DIV: tl.constexpr,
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

        if SILU_DIV == 1:
            a0 = (l0 * r0) / (1.0 + tl.exp(-l0))
            a1 = tl.where(mask_1[None, :], (l1 * r1) / (1.0 + tl.exp(-l1)), 0.0)
        elif SILU_DIV == 2:
            a0 = (l0 * r0) / (1.0 + tl.exp2(-l0 * 1.4426950408889634))
            a1 = tl.where(mask_1[None, :], (l1 * r1) / (1.0 + tl.exp2(-l1 * 1.4426950408889634)), 0.0)
        else:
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
        q1 = a1 * inv
        if ROUND_MODE == 0:
            aq0 = tl.floor(tl.abs(q0) + 0.5)
            qi0 = tl.where(q0 >= 0.0, aq0, -aq0).to(tl.int8)
            aq1 = tl.floor(tl.abs(q1) + 0.5)
            qi1 = tl.where(q1 >= 0.0, aq1, -aq1).to(tl.int8)
        elif ROUND_MODE == 1:
            qi0 = libdevice.rint(q0).to(tl.int32).to(tl.int8)
            qi1 = libdevice.rint(q1).to(tl.int32).to(tl.int8)
        else:
            qi0 = libdevice.round(q0).to(tl.int32).to(tl.int8)
            qi1 = libdevice.round(q1).to(tl.int32).to(tl.int8)

        o0 = rows[:, None] * H + offs_0[None, :]
        o1 = rows[:, None] * H + offs_1[None, :]
        if EVEN_M:
            tl.store(y_ptr + o0, qi0)
            tl.store(y_ptr + o1, qi1, mask=mask_1[None, :])
        else:
            tl.store(y_ptr + o0, qi0, mask=mask_r[:, None])
            tl.store(y_ptr + o1, qi1, mask=mask_r[:, None] & mask_1[None, :])


# ===========================================================================
# Exp 1 kernels: Fused tail_reduce + Pass2 for var=6
# ===========================================================================
@triton.jit
def _p2_fused_tail_kernel(
    buf_ptr, part_ptr, ws_ptr, xs_ptr,
    tail_info_ptr, rb_range_ptr, rb_tids_ptr,
    y_ptr, ys_ptr,
    M, N, H, NUM_CORES,
    BM: tl.constexpr, BN: tl.constexpr,
    BR: tl.constexpr, HPAD: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr, EVEN_H: tl.constexpr,
    USE_RINT: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, HPAD)
    offs_bn = tl.arange(0, BN)
    mask_h = offs_h < H
    num_rb = M // BR + (1 if M % BR else 0)
    stride_slot = BM * BN

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M

        # Fused tail reduce for any tail tiles overlapping this row block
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

        # 1-pass SwiGLU + full-row amax + int8 quant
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
        if USE_RINT:
            qi = libdevice.rint(q).to(tl.int32).to(tl.int8)
        else:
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
def _p2_split2_fused_tail_kernel(
    buf_ptr, part_ptr, ws_ptr, xs_ptr,
    tail_info_ptr, rb_range_ptr, rb_tids_ptr,
    y_ptr, ys_ptr,
    M, N, H, NUM_CORES,
    BM: tl.constexpr, BN: tl.constexpr,
    BR: tl.constexpr, H0: tl.constexpr, H1: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
    USE_RINT: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_0 = tl.arange(0, H0)
    offs_1 = H0 + tl.arange(0, H1)
    offs_bn = tl.arange(0, BN)
    mask_1 = offs_1 < H
    num_rb = M // BR + (1 if M % BR else 0)
    stride_slot = BM * BN

    for rb in range(pid, num_rb, NUM_CORES):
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
        q0 = a0 * inv
        q1 = a1 * inv
        if USE_RINT:
            qi0 = libdevice.rint(q0).to(tl.int32).to(tl.int8)
            qi1 = libdevice.rint(q1).to(tl.int32).to(tl.int8)
        else:
            aq0 = tl.floor(tl.abs(q0) + 0.5)
            qi0 = tl.where(q0 >= 0.0, aq0, -aq0).to(tl.int8)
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


# ===========================================================================
# Exp 3 kernels: Dual-acc var=3 Tail Stream-K (minimal verification on c2/c6)
# ===========================================================================
@triton.jit
def _gmsq_dual_streamk_p1_kernel(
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

    # Phase 1: Full DP waves (STORE_I8)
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
        wsr = tl.load(ws_base + offs_n + H) if EVEN_N else tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        right = acc_r.to(tl.float32) * xs[:, None] * wsr[None, :]
        act = left * tl.sigmoid(left) * right
        if not EVEN_N:
            act = tl.where(mask_nl[None, :], act, 0.0)
        rmax = tl.max(tl.abs(act), axis=1)
        if not EVEN_M:
            rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        tqi = libdevice.rint(act * (127.0 / tmax)[:, None]).to(tl.int32).to(tl.int8)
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


@triton.jit
def _gmsq_dual_tail_reduce_kernel(
    part_l_ptr, part_r_ptr, ws_ptr, xs_ptr, y_ptr, pmax_ptr,
    tail_info_ptr,
    N, H, M, R, NUM_BLOCKS,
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

        bn = n_start // BN
        r_local = rc * BR_RED + offs_r
        offs_m = m_start + r_local
        mask_m = offs_m < row_hi
        cols = n_start + offs_n
        mask_nl = cols < H
        mask_nr = (cols + H) < N

        p_off = r_local[:, None] * BN + offs_n[None, :]
        acc_l = tl.load(part_l_ptr + slot_lo * stride_slot + p_off)
        acc_r = tl.load(part_r_ptr + slot_lo * stride_slot + p_off)
        for s in range(slot_lo + 1, slot_hi):
            acc_l += tl.load(part_l_ptr + s * stride_slot + p_off)
            acc_r += tl.load(part_r_ptr + s * stride_slot + p_off)

        xs = tl.load(xs_ptr + offs_m) if EVEN_M else tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsl = tl.load(ws_ptr + e_orig * N + cols) if EVEN_N else tl.load(ws_ptr + e_orig * N + cols, mask=mask_nl, other=1.0)
        wsr = tl.load(ws_ptr + e_orig * N + cols + H) if EVEN_N else tl.load(ws_ptr + e_orig * N + cols + H, mask=mask_nr, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        right = acc_r.to(tl.float32) * xs[:, None] * wsr[None, :]
        act = left * tl.sigmoid(left) * right
        if not EVEN_N:
            act = tl.where(mask_nl[None, :], act, 0.0)
        rmax = tl.max(tl.abs(act), axis=1)
        if not EVEN_M:
            rmax = tl.where(mask_m, rmax, 0.0)
        tmax = tl.maximum(rmax, 1.1754944e-38)
        tqi = libdevice.rint(act * (127.0 / tmax)[:, None]).to(tl.int32).to(tl.int8)
        if EVEN_M and EVEN_N:
            tl.store(y_ptr + offs_m[:, None] * H + cols[None, :], tqi)
            tl.store(pmax_ptr + bn * M + offs_m, rmax)
        else:
            tl.store(y_ptr + offs_m[:, None] * H + cols[None, :], tqi, mask=mask_m[:, None] & mask_nl[None, :])
            tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)


# ===========================================================================
# Exp 4 kernels: UB-friendly Split-K Pass2 (serialized L/R + rint, and 2-chunk H)
# ===========================================================================
@triton.jit
def _gmsq_splitk_p2_opt_kernel(
    part_l_ptr, part_r_ptr, ws_ptr, xs_ptr, y_ptr, ys_ptr,
    row_e_ptr,
    M, N, NUM_CORES,
    H: tl.constexpr, SK: tl.constexpr, BR: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_r = tl.arange(0, BR)
    offs_h = tl.arange(0, H)
    num_rb = M // BR + (1 if M % BR else 0)
    mh = M * H

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        es = tl.load(row_e_ptr + rows) if EVEN_M else tl.load(row_e_ptr + rows, mask=mask_r, other=0)
        xs = tl.load(xs_ptr + rows) if EVEN_M else tl.load(xs_ptr + rows, mask=mask_r, other=1.0)
        base = rows[:, None] * H + offs_h[None, :]
        if EVEN_M:
            sum_l = tl.load(part_l_ptr + base)
            for s in range(1, SK):
                sum_l += tl.load(part_l_ptr + s * mh + base)
            wsl = tl.load(ws_ptr + es[:, None] * N + offs_h[None, :])
            left = sum_l.to(tl.float32) * xs[:, None] * wsl
            silu_l = left * tl.sigmoid(left)

            sum_r = tl.load(part_r_ptr + base)
            for s in range(1, SK):
                sum_r += tl.load(part_r_ptr + s * mh + base)
            wsr = tl.load(ws_ptr + es[:, None] * N + (offs_h + H)[None, :])
            act = silu_l * (sum_r.to(tl.float32) * xs[:, None] * wsr)
        else:
            sum_l = tl.load(part_l_ptr + base, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sum_l += tl.load(part_l_ptr + s * mh + base, mask=mask_r[:, None], other=0)
            wsl = tl.load(ws_ptr + es[:, None] * N + offs_h[None, :], mask=mask_r[:, None], other=1.0)
            left = sum_l.to(tl.float32) * xs[:, None] * wsl
            silu_l = left * tl.sigmoid(left)

            sum_r = tl.load(part_r_ptr + base, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sum_r += tl.load(part_r_ptr + s * mh + base, mask=mask_r[:, None], other=0)
            wsr = tl.load(ws_ptr + es[:, None] * N + (offs_h + H)[None, :], mask=mask_r[:, None], other=1.0)
            act = silu_l * (sum_r.to(tl.float32) * xs[:, None] * wsr)

        amax = tl.maximum(tl.max(tl.abs(act), axis=1), 1.1754944e-38)
        ysc = amax * (1.0 / 127.0)
        if EVEN_M:
            tl.store(ys_ptr + rows, ysc)
        else:
            tl.store(ys_ptr + rows, ysc, mask=mask_r)

        qi = libdevice.rint(act * (127.0 / amax)[:, None]).to(tl.int32).to(tl.int8)
        if EVEN_M:
            tl.store(y_ptr + base, qi)
        else:
            tl.store(y_ptr + base, qi, mask=mask_r[:, None])


@triton.jit
def _gmsq_splitk_p2_split2_kernel(
    part_l_ptr, part_r_ptr, ws_ptr, xs_ptr, y_ptr, ys_ptr,
    row_e_ptr,
    M, N, NUM_CORES,
    H: tl.constexpr, SK: tl.constexpr, BR: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Split H into 2 halves (H0 = H // 2) so BR=4/8 fits cleanly in UB."""
    pid = tl.program_id(0)
    H0: tl.constexpr = H // 2
    offs_r = tl.arange(0, BR)
    offs_0 = tl.arange(0, H0)
    offs_1 = H0 + tl.arange(0, H0)
    num_rb = M // BR + (1 if M % BR else 0)
    mh = M * H

    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        es = tl.load(row_e_ptr + rows) if EVEN_M else tl.load(row_e_ptr + rows, mask=mask_r, other=0)
        xs = tl.load(xs_ptr + rows) if EVEN_M else tl.load(xs_ptr + rows, mask=mask_r, other=1.0)
        b0 = rows[:, None] * H + offs_0[None, :]
        b1 = rows[:, None] * H + offs_1[None, :]

        if EVEN_M:
            sl0 = tl.load(part_l_ptr + b0)
            for s in range(1, SK):
                sl0 += tl.load(part_l_ptr + s * mh + b0)
            l0 = sl0.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + offs_0[None, :])
            sr0 = tl.load(part_r_ptr + b0)
            for s in range(1, SK):
                sr0 += tl.load(part_r_ptr + s * mh + b0)
            r0 = sr0.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + (offs_0 + H)[None, :])
            a0 = l0 * tl.sigmoid(l0) * r0

            sl1 = tl.load(part_l_ptr + b1)
            for s in range(1, SK):
                sl1 += tl.load(part_l_ptr + s * mh + b1)
            l1 = sl1.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + offs_1[None, :])
            sr1 = tl.load(part_r_ptr + b1)
            for s in range(1, SK):
                sr1 += tl.load(part_r_ptr + s * mh + b1)
            r1 = sr1.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + (offs_1 + H)[None, :])
            a1 = l1 * tl.sigmoid(l1) * r1
        else:
            sl0 = tl.load(part_l_ptr + b0, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sl0 += tl.load(part_l_ptr + s * mh + b0, mask=mask_r[:, None], other=0)
            l0 = sl0.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + offs_0[None, :], mask=mask_r[:, None], other=1.0)
            sr0 = tl.load(part_r_ptr + b0, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sr0 += tl.load(part_r_ptr + s * mh + b0, mask=mask_r[:, None], other=0)
            r0 = sr0.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + (offs_0 + H)[None, :], mask=mask_r[:, None], other=1.0)
            a0 = l0 * tl.sigmoid(l0) * r0

            sl1 = tl.load(part_l_ptr + b1, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sl1 += tl.load(part_l_ptr + s * mh + b1, mask=mask_r[:, None], other=0)
            l1 = sl1.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + offs_1[None, :], mask=mask_r[:, None], other=1.0)
            sr1 = tl.load(part_r_ptr + b1, mask=mask_r[:, None], other=0)
            for s in range(1, SK):
                sr1 += tl.load(part_r_ptr + s * mh + b1, mask=mask_r[:, None], other=0)
            r1 = sr1.to(tl.float32) * xs[:, None] * tl.load(ws_ptr + es[:, None] * N + (offs_1 + H)[None, :], mask=mask_r[:, None], other=1.0)
            a1 = l1 * tl.sigmoid(l1) * r1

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
        qi0 = libdevice.rint(a0 * inv).to(tl.int32).to(tl.int8)
        qi1 = libdevice.rint(a1 * inv).to(tl.int32).to(tl.int8)
        if EVEN_M:
            tl.store(y_ptr + b0, qi0)
            tl.store(y_ptr + b1, qi1)
        else:
            tl.store(y_ptr + b0, qi0, mask=mask_r[:, None])
            tl.store(y_ptr + b1, qi1, mask=mask_r[:, None])


# ===========================================================================
# Runners
# ===========================================================================
def run_exp4(aicore, veccore):
    print("\n================ EXP 4: BR_SK sweep (c1, c11) ================")
    for cid in (1, 11):
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(cid)
        H = N // 2
        y_ref, ys_ref = reference(x, w, ws, xs, gl)
        tot_b, det_b = profile_detail(lambda: cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl))
        print(f"\n  Case {cid} (M={M}, K={K}, N={N}, E={E}/{E_eff}) BASELINE: {tot_b:.2f} us [{det_b}]")

        starts = [0] + gl[:-1]
        row_e = []
        for g_i in range(E):
            if gl[g_i] > starts[g_i]:
                row_e.extend([g_i] * (gl[g_i] - starts[g_i]))
        row_e_t = torch.tensor(row_e, dtype=torch.int32, device=x.device)

        cfgs = [(16, 256, 256, 3, 2)] if cid == 1 else [(32, 256, 256, 3, 2), (64, 256, 256, 3, 2)]
        for BM, BN, BK, ns, SK in cfgs:
            T_N = triton.cdiv(H, BN)
            e_c, meta, total_tiles, _, even_m, *_ = build_meta(gl, K, N, BM, T_N, x.device)
            K_CHUNK = K // SK
            sk_tiles = total_tiles * SK
            nc = min(sk_tiles, aicore)
            p2_variants = [
                ("opt", _gmsq_splitk_p2_opt_kernel, (2, 4, 8)),
                ("split2", _gmsq_splitk_p2_split2_kernel, (2, 4, 8)),
            ]
            for vname, p2_kern, br_list in p2_variants:
                for BR_SK in br_list:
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
                        grid2 = (min(triton.cdiv(M, BR_SK), veccore),)
                        p2_kern[grid2](
                            part_l, part_r, ws, xs, y, ys, row_e_t,
                            M, N, grid2[0],
                            H=H, SK=SK, BR=BR_SK, EVEN_M=(M % BR_SK == 0),
                            num_warps=4,
                        )

                    try:
                        _fn()
                        torch.npu.synchronize()
                        cos, gt0, gt1, rel_ys, nf = check_acc(y, ys, y_ref, ys_ref)
                        tot, det = profile_detail(_fn)
                        print(
                            f"    var7 {vname:6s} BM={BM} SK={SK} BR_SK={BR_SK}: {tot:6.2f} us "
                            f"({tot_b/tot:.2f}x) [{det}] cos={cos:.7f} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}"
                        )
                    except Exception as ex:
                        msg = str(ex).splitlines()[-1] if str(ex) else repr(ex)
                        print(f"    var7 {vname:6s} BM={BM} SK={SK} BR_SK={BR_SK}: ERR {msg[:120]}")


def run_exp2(aicore, veccore):
    print("\n================ EXP 2: All-N Pass2 vector ops (c3, c4, c5, c10) ================")
    for cid in (5, 4, 3, 10):
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(cid)
        H = N // 2
        HPAD = _next_pow2(H)
        g = torch.Generator().manual_seed(cid + 99)
        buf = (torch.randn((M, N), generator=g, dtype=torch.float32) * 2.0).npu()
        # Reference from buf directly
        l_ref = buf[:, :H]
        r_ref = buf[:, H:]
        act_ref = l_ref * torch.sigmoid(l_ref) * r_ref
        amax_ref = act_ref.abs().amax(dim=1).clamp_min(1.1754944e-38)
        ys_ref = amax_ref / 127.0
        q_ref = act_ref * (127.0 / amax_ref)[:, None]
        y_ref = torch.where(q_ref >= 0, torch.floor(q_ref.abs() + 0.5), -torch.floor(q_ref.abs() + 0.5)).to(torch.int8)

        print(f"\n  Case {cid} (M={M}, H={H}, HPAD={HPAD}):")
        configs = [
            ("base_BR4",       4, 0, 0),
            ("rint_BR4",       4, 1, 0),
            ("round_BR4",      4, 2, 0),
            ("rint+div_BR4",   4, 1, 1),
            ("rint+exp2_BR4",  4, 1, 2),
            ("rint_BR8",       8, 1, 0),
        ]
        if H == HPAD:
            configs.append(("floorh_BR4", 4, 3, 0))
        for label, BR, rmode, sdiv in configs:
            y = torch.empty((M, H), dtype=torch.int8, device=buf.device)
            ys = torch.empty((M,), dtype=torch.float32, device=buf.device)
            grid2 = (min(triton.cdiv(M, BR), veccore),)
            even_m = (M % BR == 0)
            if H != HPAD and H > 512:
                H0 = HPAD // 2
                H1 = _next_pow2(H - H0)
                if rmode == 3:
                    continue
                def _fn():
                    _p2_split2_fast_kernel[grid2](
                        buf, y, ys, M, N, H, grid2[0],
                        BR=BR, H0=H0, H1=H1, EVEN_M=even_m,
                        ROUND_MODE=rmode, SILU_DIV=sdiv, num_warps=4,
                    )
            else:
                def _fn():
                    _p2_fast_kernel[grid2](
                        buf, y, ys, M, N, H, grid2[0],
                        BR=BR, HPAD=HPAD, EVEN_M=even_m, EVEN_H=(H == HPAD),
                        ROUND_MODE=rmode, SILU_DIV=sdiv, num_warps=4,
                    )
            try:
                _fn()
                torch.npu.synchronize()
                cos, gt0, gt1, rel_ys, nf = check_acc(y, ys, y_ref, ys_ref)
                tot, det = profile_detail(_fn)
                print(f"    {label:14s}: {tot:6.2f} us [{det}] cos={cos:.7f} gt0={gt0} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}")
            except Exception as ex:
                print(f"    {label:14s}: ERR {ex}")


def run_exp1(aicore, veccore):
    print("\n================ EXP 1: Fuse tail_reduce into Pass2 (var=6: c11, c10, c4, c14) ================")
    for cid in (11, 10, 4, 14):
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
        rb_range, rb_tids = build_rb_tail_map(M, BR, BM, tail_info.cpu().tolist(), x.device)
        buf = torch.empty((M, N), dtype=torch.float32, device=x.device)
        part = torch.empty((num_slots, BM, BN), dtype=torch.int32, device=x.device)
        y = torch.empty((M, H), dtype=torch.int8, device=x.device)
        ys = torch.empty((M,), dtype=torch.float32, device=x.device)
        grid2 = (min(triton.cdiv(M, BR), veccore),)

        for use_rint in (False, True):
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
                    _p2_split2_fused_tail_kernel[grid2](
                        buf, part, ws, xs, tail_info, rb_range, rb_tids, y, ys,
                        M, N, H, grid2[0],
                        BM=BM, BN=BN, BR=BR, H0=H0, H1=H1,
                        EVEN_M=(M % BR == 0 and even_m), EVEN_N=(N % BN == 0),
                        USE_RINT=use_rint, num_warps=4,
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
                    _p2_fused_tail_kernel[grid2](
                        buf, part, ws, xs, tail_info, rb_range, rb_tids, y, ys,
                        M, N, H, grid2[0],
                        BM=BM, BN=BN, BR=BR, HPAD=HPAD,
                        EVEN_M=(M % BR == 0 and even_m), EVEN_N=(N % BN == 0), EVEN_H=(H == HPAD),
                        USE_RINT=use_rint, num_warps=4,
                    )
            try:
                _fn()
                torch.npu.synchronize()
                cos, gt0, gt1, rel_ys, nf = check_acc(y, ys, y_ref, ys_ref)
                tot, det = profile_detail(_fn)
                tag = "FUSED+RINT" if use_rint else "FUSED     "
                print(
                    f"    {tag}: {tot:6.2f} us ({tot_b/tot:.2f}x) [{det}] "
                    f"cos={cos:.7f} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}"
                )
            except Exception as ex:
                msg = str(ex).splitlines()[-1] if str(ex) else repr(ex)
                print(f"    FUSED(rint={use_rint}): ERR {msg[:120]}")


def run_exp3(aicore, veccore):
    print("\n================ EXP 3: Dual-acc var=3 Tail Stream-K (c2, c6) ================")
    for cid, BM, BR_P2 in ((2, 32, 8), (6, 64, 16)):
        M, K, N, E, E_eff, gl, x, w, ws, xs = make_case(cid)
        H = N // 2
        y_ref, ys_ref = reference(x, w, ws, xs, gl)
        tot_b, det_b = profile_detail(lambda: cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl))
        print(f"\n  Case {cid} (M={M}, K={K}, N={N}, E={E}, BM={BM}) BASELINE: {tot_b:.2f} us [{det_b}]")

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
                f"    DUAL-SK(R={R}): {tot:6.2f} us ({tot_b/tot:.2f}x) [{det}] "
                f"cos={cos:.7f} gt1={gt1} rel_ys={rel_ys:.2e} nf={nf}"
            )
        except Exception as ex:
            msg = str(ex).splitlines()[-1] if str(ex) else repr(ex)
            print(f"    DUAL-SK(R={R}): ERR {msg[:120]}")


def main():
    aicore, veccore = _get_cores()
    print(f"Device: aicore={aicore}, veccore={veccore}")
    run_exp4(aicore, veccore)
    run_exp2(aicore, veccore)
    run_exp1(aicore, veccore)
    run_exp3(aicore, veccore)


if __name__ == "__main__":
    main()
