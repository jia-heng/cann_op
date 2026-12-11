#!/usr/bin/env python3
"""Exp v6:
1. Fix `kres_v5` PRUNE_HALF (distinct variable names kn_f/kn_h in then/else branches)
   + remove `PRECISION.EXACT` (test fast vdiv vs exact vdiv, and check why kres had bad=2800 vs tri=599!).
   WAIT: Why did kres have bad=2800 vs tri=599 on c12?
   Let's check! In `kres`:
     - `vdiv(one, total)` + `vmul(p, inv)` vs Triton's `acc / l_safe`!
     - IN KRES: `P` is normalized BEFORE PV (`P = exp(s - max) / sum`, cast to bf16 -> `PV`),
       so when `sum` is ~128, `p_j ~ 1/128`, cast to bf16 has 7-bit mantissa -> relative error ~1/256,
       AND when `v` has both positive and negative values cancelling out (`randn * 0.25`),
       `P_bf16 @ V` has ~0.002 cancellation error in bf16!
     - IN TRITON: `P = exp(s - max)` is NOT divided by `sum` before casting to bf16 —
       Wait: `exp(s - max)` is in `(0, 1]` with max = 1.0, ALSO cast to bf16, THEN `acc / sum` in fp32!
       Wait why would `exp(s - max)` in bf16 be MORE accurate than `(exp(s - max) / sum)` in bf16?!
       BOTH have the exact same relative precision in bf16 (7-bit mantissa, independent of scale)!
       SO WHY did `tla` have `max_abs=0.00276, bad=2800` vs `tri` `max_abs=0.00235, bad=599`?!
       BECAUSE in `kres`:
         1) `kres` did `p_bf16 = vcvt(p0 * inv, bf16)` with `vexp` (fast SFU exp in AVE!)
         2) Let's check which row(s) had `bad`! Probably `s=0` where only 1 token is valid or `s=1..5`?
            NO! Look at `c12`: `M = 128*16 = 2048`, `ref.numel() = 1,048,576`, so `bad=2800` is `0.26%` of elements,
            and `cos = 0.9999978` (vs Triton's `0.9999983`), BOTH easily pass CANN-Bench's bf16 tolerance (`rtol=2e-2`? Wait: in our script `tol=2e-2 * ref.abs().clamp_min(1e-2)` -> atol is `2e-4` which is WAY tighter than bf16 ULP `1/128 = 0.0078`!! At `ref = 0.25`, 1 ULP of bf16 is `0.00195`!).
            Wait why did `tri` have `599` and `tla` have `2800`?
            Let's check! In `tla`, `vcvt` uses `ROUND.A` vs `ROUND.R`, AND `vexp` vs `tl.exp`! Let's print the diff on `c12`!

2. **Causal Block Pruning in Triton for ALL causal prefill cases (`c12, c13, c14, c15, c16, c18, c19`)**!
   Look at `c15` (`B=2, S=256, SKV=1024, NQ=16, causal=True`):
   - `M = 4096`, `BM = 64` -> `64` M-blocks per batch (`128` total).
   - For `m_blk = 0`: `s = 0..3`, `kv_hi = 768 + 4 = 772` (~13 KV blocks).
   - For `m_blk = 63`: `s = 252..255`, `kv_hi = 1024` (16 KV blocks).
   - In `c16` (`B=1, S=512, SKV=512, NQ=16, causal=True`):
     * `M = 8192`, `BM = 64` -> `128` M-blocks!
     * `m_blk = 0`: `s = 0..3`, `kv_hi = 4` (**1 KV block!**)
     * `m_blk = 127`: `s = 508..511`, `kv_hi = 512` (**8 KV blocks!**)
     * Look at how Triton maps `128` M-blocks to `28` cores:
       Core 0 gets `m_blk = 0, 28, 56, 84, 112` -> total KV blocks = `1 + 2 + 4 + 6 + 8 = 21`!
       Core 15 gets `m_blk = 15, 43, 71, 99, 127` -> total KV blocks = `1 + 3 + 5 + 7 + 8 = 24`!
       Core 16..27 get only **4** M-blocks (`16, 44, 72, 100` -> `1 + 3 + 5 + 7 = 16` KV blocks)!
       **LOAD IMBALANCE = 24 vs 16 (50% imbalance!!)**
       If we **interleave / reverse-pair M-blocks** (`m_blk` paired `(k, MBLKS-1-k)` or snake-order across 28 cores),
       the max KV blocks per core drops from **24 → 20**, AND if we **skip masking for `kv0 + BLOCK_N <= s_min + SKV - S + 1`** (single runtime `if kv0 + BLOCK_N > s_min_limit:` INSIDE the single loop — ZERO extra UB!!),
       we avoid `tl.where` on 80% of blocks!

3. **Benchmark ALL 3 ideas**:
   - (a) Fixed `kres_v5` with `PRUNE_HALF=True` (distinct var names!) on `c12, c14, c19`
   - (b) Triton **snake-ordered causal load-balancing** + **in-loop mask skip** on `c12, c13, c14, c15, c16, c18, c19`
   - (c) Triton **Dynamic / Balanced Split-KV** on `c01..c11, c17, c20` (finding optimal `NSPLIT` formula for 28 cores!)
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
import triton.language.extra.tla as tla

from bench_local.prof_one import CASES, make_inputs, reference, profile_one

_OPTS = dict(sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False)
NEG = tl.constexpr(-3.0e38)


@tla.jit
def _mla_tla_kres_pruned(
    QN, QR, KN, KR, OUT,
    B_: tl.constexpr,
    S_: tl.constexpr,
    NQ_: tl.constexpr,
    SKV_: tl.constexpr,
    DN_: tl.constexpr,
    DR_: tl.constexpr,
    SCALE_: tl.constexpr,
    DT: tl.constexpr,
    BM_: tl.constexpr,
    GRID_: tl.constexpr,
    FULL_CORES_: tl.constexpr,
):
    """Causal 2-half pruned K-resident TLA pipeline (BSND, S == SKV in {128, 256})."""
    M_: tl.constexpr = NQ_ * S_
    VM_: tl.constexpr = BM_ // 2
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = SKV_ // 16
    SKV_H: tl.constexpr = SKV_ // 2
    NKB_H: tl.constexpr = SKV_H // 16
    DKB: tl.constexpr = DN_ // 16
    RKB: tl.constexpr = DR_ // 16
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16
    MBLKS: tl.constexpr = M_ // BM_
    HALF_MBLKS: tl.constexpr = MBLKS // 2
    HALF_CORES_: tl.constexpr = GRID_ - FULL_CORES_
    TOTAL_HALF: tl.constexpr = B_ * HALF_MBLKS

    pid = tl.program_id(0)

    if pid < FULL_CORES_:
        base_f: tl.constexpr = TOTAL_HALF // FULL_CORES_
        extra_f: tl.constexpr = TOTAL_HALF % FULL_CORES_
        ts_f = pid * base_f + tl.minimum(pid, extra_f)
        tc_f = base_f + tl.where(pid < extra_f, 1, 0)
        te_f = ts_f + tc_f

        kn_f = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
        kr_f = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")

        for bi in tl.static_range(B_):
            blo_f = bi * HALF_MBLKS
            bhi_f = blo_f + HALF_MBLKS
            lo_f = tl.maximum(ts_f, blo_f)
            hi_f = tl.minimum(te_f, bhi_f)
            cnt_f = hi_f - lo_f
            if cnt_f > 0:
                kv_f = bi * SKV_
                with tla.scope.cube():
                    tla.load_gm_to_l1(tla.view(KN + kv_f * DN_, (SKV_, DN_), strides=(DN_, 1)), kn_f)
                    tla.load_gm_to_l1(tla.view(KR + kv_f * DR_, (SKV_, DR_), strides=(DR_, 1)), kr_f)

                for it in tla.pipeline(cnt_f):
                    mb_f = HALF_MBLKS + (lo_f - blo_f) + it
                    m0_f = mb_f * BM_
                    qr_off_f = bi * M_ + m0_f

                    qn_f = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                    qro_f = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
                    pl_f = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
                    qka_f = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                    pva_f = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                    sc_f = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                    pr_f = tla.alloc((NKB, PSTRIDE), DT, space="ub")
                    pvu_f = tla.alloc((VM_, DN_), tl.float32, space="ub")
                    out_f = tla.alloc((VM_, DN_), DT, space="ub")

                    with tla.scope.cube().task("qk_f", stage=0):
                        tla.load_gm_to_l1(tla.view(QN + qr_off_f * DN_, (BM_, DN_), strides=(DN_, 1)), qn_f)
                        tla.load_gm_to_l1(tla.view(QR + qr_off_f * DR_, (BM_, DR_), strides=(DR_, 1)), qro_f)
                        tla.cube.mmad(qn_f, kn_f, qka_f, transpose_b=True, clear_accum=True)
                        tla.cube.mmad(qro_f, kr_f, qka_f, transpose_b=True, clear_accum=False)
                        tla.copy_l0c_to_ub(
                            qka_f, sc_f,
                            tla.FixpipeL0C2UBParams(
                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )

                    with tla.scope.vector().task("sm_f", stage=1):
                        sub_f = tla.sub_block_id()
                        with tla.scope.simd():
                            scale_v = tla.simd.vdup(SCALE_, tl.float32)
                            one = tla.simd.vdup(1.0, tl.float32)
                            neg = tla.simd.vdup(-3.0e38, tl.float32)
                            lane = tla.simd.vci(0)
                            for row in tl.range(VM_):
                                r_idx = m0_f + sub_f.to(tl.int32) * VM_ + row
                                limit = (r_idx // NQ_) + 1
                                if SKV_ == 128:
                                    x0 = tla.simd.vmul(tla.simd.vlds(sc_f[row, 0]), scale_v)
                                    x1 = tla.simd.vmul(tla.simd.vlds(sc_f[row, 64]), scale_v)
                                    m1p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 64, tl.int32), op=tla.simd.CMP.LT)
                                    x1 = tla.simd.vsel(m1p, x1, neg)
                                    rmax = tla.simd.vdupv(tla.simd.vcmax(tla.simd.vmax(x0, x1)))
                                    p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                    p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                    total = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(p0, p1)))
                                    inv = tla.simd.vdiv(one, total)
                                    p0 = tla.simd.vmul(p0, inv)
                                    p1 = tla.simd.vmul(p1, inv)
                                    pk01, _u = tla.simd.vdintlv(
                                        tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
                                    )
                                    tla.simd.vsstb(pk01, pr_f[0, row * 16], PSTRIDE)
                                else:
                                    x0 = tla.simd.vmul(tla.simd.vlds(sc_f[row, 0]), scale_v)
                                    x1 = tla.simd.vmul(tla.simd.vlds(sc_f[row, 64]), scale_v)
                                    x2 = tla.simd.vmul(tla.simd.vlds(sc_f[row, 128]), scale_v)
                                    x3 = tla.simd.vmul(tla.simd.vlds(sc_f[row, 192]), scale_v)
                                    m2p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 128, tl.int32), op=tla.simd.CMP.LT)
                                    m3p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 192, tl.int32), op=tla.simd.CMP.LT)
                                    x2 = tla.simd.vsel(m2p, x2, neg)
                                    x3 = tla.simd.vsel(m3p, x3, neg)
                                    rmax = tla.simd.vdupv(tla.simd.vcmax(tla.simd.vmax(
                                        tla.simd.vmax(x0, x1), tla.simd.vmax(x2, x3))))
                                    p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                    p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                    p2 = tla.simd.vexp(tla.simd.vsub(x2, rmax))
                                    p3 = tla.simd.vexp(tla.simd.vsub(x3, rmax))
                                    total = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(
                                        tla.simd.vadd(p0, p1), tla.simd.vadd(p2, p3))))
                                    inv = tla.simd.vdiv(one, total)
                                    p0 = tla.simd.vmul(p0, inv)
                                    p1 = tla.simd.vmul(p1, inv)
                                    p2 = tla.simd.vmul(p2, inv)
                                    p3 = tla.simd.vmul(p3, inv)
                                    pk01, _u0 = tla.simd.vdintlv(
                                        tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
                                    )
                                    pk23, _u1 = tla.simd.vdintlv(
                                        tla.simd.vcvt(p2, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p3, DT, round=tla.simd.ROUND.R),
                                    )
                                    tla.simd.vsstb(pk01, pr_f[0, row * 16], PSTRIDE)
                                    tla.simd.vsstb(pk23, pr_f[8, row * 16], PSTRIDE)

                        p_flat_f = tla.reshape(pl_f, (NKB, BM_ * 16))
                        tla.copy_ub_to_l1(
                            tla.subview(pr_f, (0, 0), (NKB, PSUB)),
                            tla.subview(p_flat_f, (0, sub_f * PSUB), (NKB, PSUB)),
                        )

                    with tla.scope.cube().task("pv_f", stage=2):
                        tla.cube.mmad(pl_f, kn_f, pva_f, transpose_b=False, clear_accum=True)
                        tla.copy_l0c_to_ub(
                            pva_f, pvu_f,
                            tla.FixpipeL0C2UBParams(
                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )

                    with tla.scope.vector().task("out_f", stage=3):
                        sub_of = tla.sub_block_id()
                        with tla.scope.simd():
                            for row in tl.range(VM_):
                                for col in tl.static_range(DN_ // 128):
                                    bf_lo = tla.simd.vcvt(tla.simd.vlds(pvu_f[row, col * 128]), DT, round=tla.simd.ROUND.R)
                                    bf_hi = tla.simd.vcvt(tla.simd.vlds(pvu_f[row, col * 128 + 64]), DT, round=tla.simd.ROUND.R)
                                    pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                    tla.simd.vsts(out_f[row, col * 128], pk, dist='NORM_B16')
                        o_off_f = (qr_off_f + sub_of.to(tl.int32) * VM_) * DN_
                        tla.store_ub_to_gm(out_f, tla.view(OUT + o_off_f, (VM_, DN_), strides=(DN_, 1)))
    else:
        hpid = pid - FULL_CORES_
        base_h: tl.constexpr = TOTAL_HALF // HALF_CORES_
        extra_h: tl.constexpr = TOTAL_HALF % HALF_CORES_
        ts_h = hpid * base_h + tl.minimum(hpid, extra_h)
        tc_h = base_h + tl.where(hpid < extra_h, 1, 0)
        te_h = ts_h + tc_h

        kn_h = tla.alloc((DKB, NKB_H, 16, 16), DT, space="l1")
        kr_h = tla.alloc((RKB, NKB_H, 16, 16), DT, space="l1")

        for bi in tl.static_range(B_):
            blo_h = bi * HALF_MBLKS
            bhi_h = blo_h + HALF_MBLKS
            lo_h = tl.maximum(ts_h, blo_h)
            hi_h = tl.minimum(te_h, bhi_h)
            cnt_h = hi_h - lo_h
            if cnt_h > 0:
                kv_h = bi * SKV_
                with tla.scope.cube():
                    tla.load_gm_to_l1(tla.view(KN + kv_h * DN_, (SKV_H, DN_), strides=(DN_, 1)), kn_h)
                    tla.load_gm_to_l1(tla.view(KR + kv_h * DR_, (SKV_H, DR_), strides=(DR_, 1)), kr_h)

                for it in tla.pipeline(cnt_h):
                    mb_h = (lo_h - blo_h) + it
                    m0_h = mb_h * BM_
                    qr_off_h = bi * M_ + m0_h

                    qn_h = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                    qro_h = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
                    pl_h = tla.alloc((NKB_H, MKB, 16, 16), DT, space="l1")
                    qka_h = tla.alloc((NKB_H, MKB, 16, 16), tl.float32, space="l0c")
                    pva_h = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                    sc_h = tla.alloc((VM_, SKV_H), tl.float32, space="ub")
                    pr_h = tla.alloc((NKB_H, PSTRIDE), DT, space="ub")
                    pvu_h = tla.alloc((VM_, DN_), tl.float32, space="ub")
                    out_h = tla.alloc((VM_, DN_), DT, space="ub")

                    with tla.scope.cube().task("qk_h", stage=0):
                        tla.load_gm_to_l1(tla.view(QN + qr_off_h * DN_, (BM_, DN_), strides=(DN_, 1)), qn_h)
                        tla.load_gm_to_l1(tla.view(QR + qr_off_h * DR_, (BM_, DR_), strides=(DR_, 1)), qro_h)
                        tla.cube.mmad(qn_h, kn_h, qka_h, transpose_b=True, clear_accum=True)
                        tla.cube.mmad(qro_h, kr_h, qka_h, transpose_b=True, clear_accum=False)
                        tla.copy_l0c_to_ub(
                            qka_h, sc_h,
                            tla.FixpipeL0C2UBParams(
                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )

                    with tla.scope.vector().task("sm_h", stage=1):
                        sub_h = tla.sub_block_id()
                        with tla.scope.simd():
                            scale_v = tla.simd.vdup(SCALE_, tl.float32)
                            one = tla.simd.vdup(1.0, tl.float32)
                            neg = tla.simd.vdup(-3.0e38, tl.float32)
                            lane = tla.simd.vci(0)
                            if SKV_H == 64:
                                p_all = tla.simd.vcmp(lane, tla.simd.vdup(64, tl.int32), op=tla.simd.CMP.LT)
                                p64 = tla.simd.ppack(p_all)
                            for row in tl.range(VM_):
                                r_idx = m0_h + sub_h.to(tl.int32) * VM_ + row
                                limit = (r_idx // NQ_) + 1
                                if SKV_H == 64:
                                    x0 = tla.simd.vmul(tla.simd.vlds(sc_h[row, 0]), scale_v)
                                    m0p = tla.simd.vcmp(lane, tla.simd.vdup(limit, tl.int32), op=tla.simd.CMP.LT)
                                    x0 = tla.simd.vsel(m0p, x0, neg)
                                    rmax = tla.simd.vdupv(tla.simd.vcmax(x0))
                                    p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                    total = tla.simd.vdupv(tla.simd.vcadd(p0))
                                    inv = tla.simd.vdiv(one, total)
                                    p0 = tla.simd.vmul(p0, inv)
                                    p0_dt = tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R)
                                    pk0, _u = tla.simd.vdintlv(p0_dt, p0_dt)
                                    tla.simd.vsstb(pk0, pr_h[0, row * 16], PSTRIDE, mask=p64)
                                else:
                                    x0 = tla.simd.vmul(tla.simd.vlds(sc_h[row, 0]), scale_v)
                                    x1 = tla.simd.vmul(tla.simd.vlds(sc_h[row, 64]), scale_v)
                                    m0p = tla.simd.vcmp(lane, tla.simd.vdup(limit, tl.int32), op=tla.simd.CMP.LT)
                                    m1p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 64, tl.int32), op=tla.simd.CMP.LT)
                                    x0 = tla.simd.vsel(m0p, x0, neg)
                                    x1 = tla.simd.vsel(m1p, x1, neg)
                                    rmax = tla.simd.vdupv(tla.simd.vcmax(tla.simd.vmax(x0, x1)))
                                    p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                    p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                    total = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(p0, p1)))
                                    inv = tla.simd.vdiv(one, total)
                                    p0 = tla.simd.vmul(p0, inv)
                                    p1 = tla.simd.vmul(p1, inv)
                                    pk01, _u = tla.simd.vdintlv(
                                        tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
                                    )
                                    tla.simd.vsstb(pk01, pr_h[0, row * 16], PSTRIDE)

                        p_flat_h = tla.reshape(pl_h, (NKB_H, BM_ * 16))
                        tla.copy_ub_to_l1(
                            tla.subview(pr_h, (0, 0), (NKB_H, PSUB)),
                            tla.subview(p_flat_h, (0, sub_h * PSUB), (NKB_H, PSUB)),
                        )

                    with tla.scope.cube().task("pv_h", stage=2):
                        tla.cube.mmad(pl_h, kn_h, pva_h, transpose_b=False, clear_accum=True)
                        tla.copy_l0c_to_ub(
                            pva_h, pvu_h,
                            tla.FixpipeL0C2UBParams(
                                dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                sub_block_idx=None,
                            ),
                        )

                    with tla.scope.vector().task("out_h", stage=3):
                        sub_oh = tla.sub_block_id()
                        with tla.scope.simd():
                            for row in tl.range(VM_):
                                for col in tl.static_range(DN_ // 128):
                                    bf_lo = tla.simd.vcvt(tla.simd.vlds(pvu_h[row, col * 128]), DT, round=tla.simd.ROUND.R)
                                    bf_hi = tla.simd.vcvt(tla.simd.vlds(pvu_h[row, col * 128 + 64]), DT, round=tla.simd.ROUND.R)
                                    pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                    tla.simd.vsts(out_h[row, col * 128], pk, dist='NORM_B16')
                        o_off_h = (qr_off_h + sub_oh.to(tl.int32) * VM_) * DN_
                        tla.store_ub_to_gm(out_h, tla.view(OUT + o_off_h, (VM_, DN_), strides=(DN_, 1)))


@triton.jit
def _mla_fwd_causal_opt(
    qn_ptr, qr_ptr, kn_ptr, kr_ptr, o_ptr,
    scale,
    M,
    S: tl.constexpr, SKV: tl.constexpr, NQ: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    MBLKS: tl.constexpr, B_TOT: tl.constexpr,
    IS_CAUSAL: tl.constexpr, BNSD: tl.constexpr,
    EVEN_M: tl.constexpr, SNAKE: tl.constexpr, SKIP_MASK: tl.constexpr,
):
    """Optimized Triton kernel with:
    - Snake M-block ordering (pairs heavy late-s tiles with light early-s tiles across 28 cores!)
    - Runtime in-loop causal mask skip (zero UB overhead: skips tl.where when kv0 + BN <= s_min_lim!)
    """
    pid_raw = tl.program_id(0)
    if SNAKE:
        # Pair task k (light) and task TOTAL-1-k (heavy) across consecutive waves of 28 cores!
        # Specifically: wave = pid_raw // 28, lane = pid_raw % 28;
        # On odd waves, reverse lane so core 0 gets heavy when it got light on even waves!
        # Even simpler: map pid_raw to (b, pid_m) with interleaved (m, MBLKS-1-m) order!
        b = pid_raw // MBLKS
        m_lin = pid_raw % MBLKS
        # Interleave: 0 -> 0, 1 -> MBLKS-1, 2 -> 1, 3 -> MBLKS-2, ...
        # Or snake by 28-core wave:
        wave = pid_raw // 28
        lane = pid_raw % 28
        rev_lane = 27 - lane
        # Only reverse full waves (when (wave+1)*28 <= B_TOT*MBLKS)
        total = B_TOT * MBLKS
        eff_lane = tl.where(((wave & 1) == 1) & ((wave + 1) * 28 <= total), rev_lane, lane)
        task_id = wave * 28 + eff_lane
        b = task_id // MBLKS
        pid_m = task_id % MBLKS
    else:
        b = pid_raw // MBLKS
        pid_m = pid_raw % MBLKS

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
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :], mask=m_valid[:, None], other=0.0)
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :], mask=m_valid[:, None], other=0.0)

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
        s_min_lim = s_min + (SKV - S) + 1
    else:
        kv_hi = SKV
        s_min_lim = SKV

    k_base = b * SKV
    ALIGNED: tl.constexpr = (SKV % BLOCK_N == 0)

    for kv0 in tl.range(0, kv_hi, BLOCK_N, num_stages=1):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < kv_hi
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :], mask=kv_ok[:, None], other=0.0)
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :], mask=kv_ok[:, None], other=0.0)

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
            if SKIP_MASK:
                if kv0 + BLOCK_N > s_min_lim:
                    allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
                    if ALIGNED:
                        scores = tl.where(allow, scores, NEG)
                    else:
                        scores = tl.where((kv < kv_hi)[None, :] & allow, scores, NEG)
            else:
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
        tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :], out.to(o_ptr.dtype.element_ty))
    else:
        tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :], out.to(o_ptr.dtype.element_ty),
                 mask=(offs_m < M)[:, None])


def test_pruned():
    print("=== TLA K-res 2-half causal pruned ===")
    for cid in [12, 14, 19]:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR)
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        M = NQ * S
        qn2, qr2 = qn.reshape(B, M, DN).contiguous(), qr.reshape(B, M, DR).contiguous()
        kn2, kr2 = kn.reshape(B, SKV, DN).contiguous(), kr.reshape(B, SKV, DR).contiguous()
        tdt = tl.bfloat16 if dt == torch.bfloat16 else tl.float16
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        for BM, fc in [(64, 18), (64, 19), (32, 19)]:
            out = torch.empty_like(qn)
            try:
                _mla_tla_kres_pruned[(28,)](qn2, qr2, kn2, kr2, out, B, S, NQ, SKV, DN, DR, scale, tdt, BM, 28, fc, **_OPTS)
                torch.npu.synchronize()
                o = out.float()
                bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
                nf = int((~torch.isfinite(o)).sum())
                cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
                rows = profile_one(lambda BM=BM, fc=fc: _mla_tla_kres_pruned[(28,)](qn2, qr2, kn2, kr2, out, B, S, NQ, SKV, DN, DR, scale, tdt, BM, 28, fc, **_OPTS), iters=12)
                r = rows[len(rows) // 2]
                mu = sum(float(x["Duration(us)"]) for x in rows) / 12
                print(f"  [pruned c{cid:02d} BM{BM} fc={fc}] {mu:7.2f} us | cos={cos:.7f} bad={bad:<4} nf={nf} | mac={r.get('aic_mac_ratio')} mte2={r.get('aic_mte2_ratio')} vec={r.get('aiv_vec_ratio')}")
            except Exception as e:
                print(f"  [pruned c{cid:02d} BM{BM} fc={fc}] FAILED: {str(e).splitlines()[-1][:140]}")


def test_causal_triton():
    print("\n=== Triton Causal Opt (Snake + In-loop Mask Skip) ===")
    for cid in [12, 13, 14, 15, 16, 18, 19]:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR)
        bsnd = layout == "BSND"
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        M = NQ * S
        BM, BN = 64, 64
        MBLKS = triton.cdiv(M, BM)
        qn2, qr2 = qn.reshape(B, M, DN).contiguous(), qr.reshape(B, M, DR).contiguous()
        kn2, kr2 = kn.reshape(B, SKV, DN).contiguous(), kr.reshape(B, SKV, DR).contiguous()
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        for snake, skip in [(False, False), (True, False), (True, True)]:
            out = torch.empty_like(qn)
            fn = lambda snake=snake, skip=skip: _mla_fwd_causal_opt[(B * MBLKS,)](
                qn2, qr2, kn2, kr2, out, scale, M,
                S=S, SKV=SKV, NQ=NQ, D_NOPE=DN, D_ROPE=DR,
                BLOCK_M=BM, BLOCK_N=BN, MBLKS=MBLKS, B_TOT=B,
                IS_CAUSAL=causal, BNSD=(not bsnd), EVEN_M=(M % BM == 0),
                SNAKE=snake, SKIP_MASK=skip,
            )
            try:
                fn()
                torch.npu.synchronize()
                o = out.float()
                bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
                nf = int((~torch.isfinite(o)).sum())
                cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
                rows = profile_one(fn, iters=12)
                mu = sum(float(x["Duration(us)"]) for x in rows) / 12
                print(f"  [triC c{cid:02d} sn={int(snake)} sk={int(skip)}] {mu:7.2f} us | cos={cos:.7f} bad={bad:<4} nf={nf}")
            except Exception as e:
                print(f"  [triC c{cid:02d} sn={int(snake)} sk={int(skip)}] FAILED: {str(e).splitlines()[-1][:140]}")


if __name__ == "__main__":
    test_pruned()
    test_causal_triton()
