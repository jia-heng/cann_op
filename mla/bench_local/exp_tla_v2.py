#!/usr/bin/env python3
"""TLA pipeline v2 for MLA — BM=64 that fits UB & breaks the MTE2 wall!

Key fixes over v1:
1. Reuse `pvub` for `out_ub`? No, out_ub is outside pipeline; instead allocate `out_ub`
   ONLY in epilogue (or eliminate `out_ub` by casting in-place? No, `acc_ub` is 64 KB
   and `pvub` is 64 KB * 2 = 128 KB; total = 192 KB; `out_ub` (32 KB) + `sc` (32 KB) +
   `prob` (16 KB) pushed UB to 304 KB > 248 KB!).
   EVEN BETTER:
   (a) Keep `acc_ub` OUTSIDE pipeline (64 KB), `m_ub` (1 KB), `l_ub` (1 KB).
   (b) For `out_ub`: write output row-by-row or tile-by-tile (`out_tile = (8, DN_)` = 8 KB!),
       so epilogue uses only 8 KB instead of 32 KB!
   (c) Even better: use `BN=64` (sc = 32*64*4 = 8 KB x 2 = 16 KB, prob = 4 KB x 2 = 8 KB) OR
       `BN=128` (sc = 16 KB x 2 = 32 KB, prob = 8 KB x 2 = 16 KB)!
   (d) Wait: total UB with `BM=64 (VM=32), DN=512`:
       - `acc_ub`: 32 * 512 * 4 = 64 KB (1 version)
       - `pvub`: 32 * 512 * 4 = 64 KB (2 versions = 128 KB)
       - `sc`: 32 * 128 * 4 = 16 KB (2 versions = 32 KB) -> sum = 224 KB
       - `prob`: 8 * (32*16+16) * 2 = 8.25 KB (2 versions = 16.5 KB) -> sum = 240.5 KB
       - `out_tile`: 4 * 512 * 2 = 4 KB (1 version) -> sum = 244.5 KB <= 248 KB!
       AND with `BN=64`:
       - `sc`: 32 * 64 * 4 = 8 KB (2 versions = 16 KB)
       - `prob`: 4 * (32*16+16) * 2 = 4.1 KB (2 versions = 8.2 KB)
       - Total UB = 64 + 128 + 16 + 8.2 + 4 + 2 = **222 KB <= 248 KB**!
   (e) AND what about `BN=128` with **split-D PV** (`pv_a0, pv_a1` or `256+256` sub-chunks)
       or `BM=64, BN=128` with `out_tile=(4, 512)`? Wait: let's also check **L0C** for `BM=64, DN=512`:
       `pv_a` = 64 * 512 * 4 = 128 KB (2 versions = 256 KB, L0C is 256 KB so `pv_a` + `qk_a` = 288 KB might overflow L0C if 2 versions!).
       WAIT: In `v1`, `BM=64, BN=128` ONLY failed on **UB** (`2492416 > 2031616 bits`), NOT L0C!!
       That means `L0C` PASSED (the compiler allocated 1 version or fit it)!
       AND look at the exact UB overflow: `2492416 - 2031616 = 460800 bits = 57.6 KB`!
       Where did that 57.6 KB come from?
       - `out_ub`: `(32, 512)` bf16 = 32 KB -> shrink to `(4, 512)` = 4 KB (saves **28 KB**)
       - `m_ub`, `l_ub`, `alpha_ub`: each was `(32, 64)` fp32 = 8 KB! `alpha_ub` was inside pipeline (2 versions = 16 KB), `m_ub` 8 KB, `l_ub` 8 KB = **32 KB**!
         Wait: `m_ub` / `l_ub` / `alpha_ub` only need **1 float per row** = `(32, 8)` or `(64,)` = 256 bytes! Using `(32, 8)` (32B aligned per row, 1 KB each!) instead of `(32, 64)` saves **28 KB**!
         Together: 28 + 28 = **56 KB**! Almost the exact 57.6 KB!
       - Even better: with `BN=64` (saving another 24 KB on `sc` and `prob`) OR storing `m_ub/l_ub/alpha_ub` as `(64,)` single vector (256 B!), we save **> 60 KB** and `BM=64, BN=128` fits in UB with room to spare!

2. ALSO: Why was `v1` at `BM=32, BN=128` only `mac=0.46, mte2=0.52, vec=0.24` (64.8 us)?
   Look at the cycles:
   - `aic_mac_time = 30.0 us`, `aic_mte2_time = 33.3 us`, total `aicore_time = 63.9 us`!
   - `30 + 33 = 63`! **MTE2 and MAC did NOT overlap!**
   WHY? Because inside Stage 0, `load_gm_to_l1(kn_l1)` and `mmad(qn_l1, kn_l1, qk_a)` were in the **SAME stage (stage=0)**!
   So `tla.pipeline` could NOT prefetch `kn_l1(t+1)` while running `mmad(t)` — it waited for `load_gm_to_l1` to finish before issuing `mmad` in the same stage!
   **FIX**: Put `load_gm_to_l1(kn_l1, kr_l1)` in **Stage 0** (cube: `"load_kv"`, stage=0), and `mmad(QK)` in **Stage 1** (cube: `"qk"`, stage=1)!
   Wait — or check if `tla.pipeline` allows cube(stage=0) -> cube(stage=1) -> vector(stage=2) -> cube(stage=3) -> vector(stage=4)!
   Even simpler: if `kn_l1` is loaded in Stage 0 and used in Stage 1 (QK) and Stage 3 (PV), then MTE2 for iteration `t+1` overlaps 100% with MAC(QK) of `t` and MAC(PV) of `t-2`!
   Wait: let's check L1 size if `kn_l1` lives across stages 0..3:
   - `BN=128, DN=512`: `kn_l1` = 128 KB. 4 versions = 512 KB (tight with qn_l1 = 64 KB).
   - `BN=64, DN=512`: `kn_l1` = 64 KB. 4 versions = 256 KB + qn_l1 64 KB + kr 32 KB + p 32 KB = 384 KB <= 512 KB!
   - AND what if `BM=64, BN=64` with `load_kv` in stage 0 vs combined stage 0? Let's test BOTH!

Let's benchmark all of these right now in `exp_tla_v2.py`!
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

_OPTIONS = dict(
    sanitize_overflow=False,
    enable_auto_bind_sub_block=False,
    enable_preload=False,
)


@tla.jit
def _mla_tla_v2(
    QN, QR, KN, KR, OUT,
    M_RT,
    B_: tl.constexpr,
    SKV_: tl.constexpr,
    DN_: tl.constexpr,
    DR_: tl.constexpr,
    SCALE_: tl.constexpr,
    DT: tl.constexpr,
    BM_: tl.constexpr,
    BN_: tl.constexpr,
    GRID_: tl.constexpr,
    NSPLIT_: tl.constexpr,
    PREFETCH_STAGE: tl.constexpr,
    PO, PM, PL,
):
    VM_: tl.constexpr = BM_ // 2
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = BN_ // 16
    DKB: tl.constexpr = DN_ // 16
    RKB: tl.constexpr = DR_ // 16
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16
    TOTAL_KV_BLKS: tl.constexpr = SKV_ // BN_
    BLKS_PER_SPLIT: tl.constexpr = (TOTAL_KV_BLKS + NSPLIT_ - 1) // NSPLIT_
    OUT_ROWS: tl.constexpr = 4  # tiny 4-row staging buffer (4*512*2 = 4 KB!)

    tl.static_assert(BM_ % 32 == 0 and (BN_ == 64 or BN_ == 128) and DN_ % 128 == 0 and DR_ % 16 == 0)
    tl.static_assert(SKV_ % BN_ == 0 and VM_ % OUT_ROWS == 0)

    pid = tl.program_id(0)
    mblks = M_RT // BM_
    total_tasks = B_ * mblks * NSPLIT_

    # Resident L1 buffers for Q (64 KB + 8 KB for BM=64)
    qn_l1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
    qr_l1 = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")

    # Resident UB accumulators (minimal footprint! +8 rows padding so vlds never reads OOB)
    acc_ub = tla.alloc((VM_, DN_), tl.float32, space="ub")   # 64 KB for BM=64
    m_ub = tla.alloc((VM_ + 8, 8), tl.float32, space="ub")   # 1.25 KB (32B aligned row)
    l_ub = tla.alloc((VM_ + 8, 8), tl.float32, space="ub")   # 1.25 KB
    out_tile = tla.alloc((OUT_ROWS, DN_), DT, space="ub")    # 4 KB

    # Stage indices depending on PREFETCH_STAGE
    ST_QK: tl.constexpr = 1 if PREFETCH_STAGE else 0
    ST_SM: tl.constexpr = 2 if PREFETCH_STAGE else 1
    ST_PV: tl.constexpr = 3 if PREFETCH_STAGE else 2
    ST_AC: tl.constexpr = 4 if PREFETCH_STAGE else 3

    for task_id in tl.range(pid, total_tasks, GRID_):
        pid_s = task_id % NSPLIT_
        rem = task_id // NSPLIT_
        pid_m = rem % mblks
        bi = rem // mblks

        q_row = bi * M_RT + pid_m * BM_
        kv_blk_start = pid_s * BLKS_PER_SPLIT
        kv_blk_end = tl.minimum((pid_s + 1) * BLKS_PER_SPLIT, TOTAL_KV_BLKS)
        n_iters = kv_blk_end - kv_blk_start

        with tla.scope.cube():
            tla.load_gm_to_l1(tla.view(QN + q_row * DN_, (BM_, DN_), strides=(DN_, 1)), qn_l1)
            tla.load_gm_to_l1(tla.view(QR + q_row * DR_, (BM_, DR_), strides=(DR_, 1)), qr_l1)

        with tla.scope.vector():
            with tla.scope.simd():
                z = tla.simd.vdup(0.0, tl.float32)
                neg_init = tla.simd.vdup(-1.0e30, tl.float32)
                p8 = tla.simd.vcmp(tla.simd.vci(0), tla.simd.vdup(8, tl.int32), op=tla.simd.CMP.LT)
                for row in tl.range(VM_):
                    tla.simd.vsts(m_ub[row, 0], neg_init, mask=p8, dist='NORM_B32')
                    tla.simd.vsts(l_ub[row, 0], z, mask=p8, dist='NORM_B32')
                    for col in tl.static_range(DN_ // 64):
                        tla.simd.vsts(acc_ub[row, col * 64], z, dist='NORM_B32')

        for it in tla.pipeline(n_iters):
            kv_row = bi * SKV_ + (kv_blk_start + it) * BN_

            kn_l1 = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
            kr_l1 = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")
            p_l1 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
            qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
            pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
            sc = tla.alloc((VM_, BN_), tl.float32, space="ub")
            prob = tla.alloc((NKB, PSTRIDE), DT, space="ub")
            alpha_ub = tla.alloc((VM_ + 8, 8), tl.float32, space="ub")  # 1.25 KB!
            pvub = tla.alloc((VM_, DN_), tl.float32, space="ub")

            if PREFETCH_STAGE:
                with tla.scope.cube().task("load_kv", stage=0):
                    tla.load_gm_to_l1(tla.view(KN + kv_row * DN_, (BN_, DN_), strides=(DN_, 1)), kn_l1)
                    tla.load_gm_to_l1(tla.view(KR + kv_row * DR_, (BN_, DR_), strides=(DR_, 1)), kr_l1)

                with tla.scope.cube().task("qk", stage=ST_QK):
                    tla.cube.mmad(qn_l1, kn_l1, qk_a, transpose_b=True, clear_accum=True)
                    tla.cube.mmad(qr_l1, kr_l1, qk_a, transpose_b=True, clear_accum=False)
                    tla.copy_l0c_to_ub(
                        qk_a, sc,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )
            else:
                with tla.scope.cube().task("qk", stage=0):
                    tla.load_gm_to_l1(tla.view(KN + kv_row * DN_, (BN_, DN_), strides=(DN_, 1)), kn_l1)
                    tla.load_gm_to_l1(tla.view(KR + kv_row * DR_, (BN_, DR_), strides=(DR_, 1)), kr_l1)
                    tla.cube.mmad(qn_l1, kn_l1, qk_a, transpose_b=True, clear_accum=True)
                    tla.cube.mmad(qr_l1, kr_l1, qk_a, transpose_b=True, clear_accum=False)
                    tla.copy_l0c_to_ub(
                        qk_a, sc,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

            with tla.scope.vector().task("softmax", stage=ST_SM):
                sub = tla.sub_block_id()
                with tla.scope.simd():
                    scale_v = tla.simd.vdup(SCALE_, tl.float32)
                    p8 = tla.simd.vcmp(tla.simd.vci(0), tla.simd.vdup(8, tl.int32), op=tla.simd.CMP.LT)
                    if BN_ == 64:
                        p_all = tla.simd.vcmp(tla.simd.vci(0), tla.simd.vdup(64, tl.int32), op=tla.simd.CMP.LT)
                        p64 = tla.simd.ppack(p_all)
                    for row in tl.range(VM_):
                        m_old = tla.simd.vdupv(tla.simd.vlds(m_ub[row, 0]))
                        l_old = tla.simd.vdupv(tla.simd.vlds(l_ub[row, 0]))
                        if BN_ == 64:
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                            rmax = tla.simd.vdupv(tla.simd.vcmax(x0))
                            m_new = tla.simd.vmax(m_old, rmax)
                            alpha = tla.simd.vexp(tla.simd.vsub(m_old, m_new))
                            p0 = tla.simd.vexp(tla.simd.vsub(x0, m_new))
                            rsum = tla.simd.vdupv(tla.simd.vcadd(p0))
                            l_new = tla.simd.vadd(tla.simd.vmul(l_old, alpha), rsum)
                            tla.simd.vsts(m_ub[row, 0], m_new, mask=p8, dist='NORM_B32')
                            tla.simd.vsts(l_ub[row, 0], l_new, mask=p8, dist='NORM_B32')
                            tla.simd.vsts(alpha_ub[row, 0], alpha, mask=p8, dist='NORM_B32')
                            p0_dt = tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A)
                            pk0, _u = tla.simd.vdintlv(p0_dt, p0_dt)
                            # Only store first 64 b16 elements (4 blocks of 16) via mask=p64!
                            tla.simd.vsstb(pk0, prob[0, row * 16], PSTRIDE, mask=p64)
                        else:
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                            x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale_v)
                            rmax = tla.simd.vdupv(tla.simd.vcmax(tla.simd.vmax(x0, x1)))
                            m_new = tla.simd.vmax(m_old, rmax)
                            alpha = tla.simd.vexp(tla.simd.vsub(m_old, m_new))
                            p0 = tla.simd.vexp(tla.simd.vsub(x0, m_new))
                            p1 = tla.simd.vexp(tla.simd.vsub(x1, m_new))
                            rsum = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(p0, p1)))
                            l_new = tla.simd.vadd(tla.simd.vmul(l_old, alpha), rsum)
                            tla.simd.vsts(m_ub[row, 0], m_new, mask=p8, dist='NORM_B32')
                            tla.simd.vsts(l_ub[row, 0], l_new, mask=p8, dist='NORM_B32')
                            tla.simd.vsts(alpha_ub[row, 0], alpha, mask=p8, dist='NORM_B32')
                            pk01, _u = tla.simd.vdintlv(
                                tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)

                p_flat = tla.reshape(p_l1, (NKB, BM_ * 16))
                tla.copy_ub_to_l1(
                    tla.subview(prob, (0, 0), (NKB, PSUB)),
                    tla.subview(p_flat, (0, sub * PSUB), (NKB, PSUB)),
                )

            with tla.scope.cube().task("pv", stage=ST_PV):
                tla.cube.mmad(p_l1, kn_l1, pv_a, transpose_b=False, clear_accum=True)
                tla.copy_l0c_to_ub(
                    pv_a, pvub,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )

            with tla.scope.vector().task("acc", stage=ST_AC):
                with tla.scope.simd():
                    p8 = tla.simd.vcmp(tla.simd.vci(0), tla.simd.vdup(8, tl.int32), op=tla.simd.CMP.LT)
                    for row in tl.range(VM_):
                        alpha = tla.simd.vdupv(tla.simd.vlds(alpha_ub[row, 0]))
                        for col in tl.static_range(DN_ // 64):
                            a_cur = tla.simd.vlds(acc_ub[row, col * 64])
                            pv_cur = tla.simd.vlds(pvub[row, col * 64])
                            a_nxt = tla.simd.vadd(tla.simd.vmul(a_cur, alpha), pv_cur)
                            tla.simd.vsts(acc_ub[row, col * 64], a_nxt, dist='NORM_B32')

        # ---- Epilogue ----
        with tla.scope.vector():
            sub_o = tla.sub_block_id()
            if NSPLIT_ == 1:
                for rb in tl.static_range(VM_ // OUT_ROWS):
                    with tla.scope.simd():
                        one = tla.simd.vdup(1.0, tl.float32)
                        p8 = tla.simd.vcmp(tla.simd.vci(0), tla.simd.vdup(8, tl.int32), op=tla.simd.CMP.LT)
                        for r in tl.static_range(OUT_ROWS):
                            row = rb * OUT_ROWS + r
                            inv = tla.simd.vdiv(one, tla.simd.vdupv(tla.simd.vlds(l_ub[row, 0])))
                            for col in tl.static_range(DN_ // 128):
                                o0 = tla.simd.vmul(tla.simd.vlds(acc_ub[row, col * 128]), inv)
                                o1 = tla.simd.vmul(tla.simd.vlds(acc_ub[row, col * 128 + 64]), inv)
                                pk, _u = tla.simd.vdintlv(
                                    tla.simd.vcvt(o0, DT, round=tla.simd.ROUND.A),
                                    tla.simd.vcvt(o1, DT, round=tla.simd.ROUND.A),
                                )
                                tla.simd.vsts(out_tile[r, col * 128], pk, dist='NORM_B16')
                    o_off = (q_row + sub_o.to(tl.int32) * VM_ + rb * OUT_ROWS) * DN_
                    tla.store_ub_to_gm(out_tile, tla.view(OUT + o_off, (OUT_ROWS, DN_), strides=(DN_, 1)))
            else:
                p_row = (bi * NSPLIT_ + pid_s) * M_RT + pid_m * BM_ + sub_o.to(tl.int32) * VM_
                tla.store_ub_to_gm(acc_ub, tla.view(PO + p_row * DN_, (VM_, DN_), strides=(DN_, 1)))
                tla.store_ub_to_gm(tla.subview(m_ub, (0, 0), (VM_, 8)), tla.view(PM + p_row * 8, (VM_, 8), strides=(8, 1)))
                tla.store_ub_to_gm(tla.subview(l_ub, (0, 0), (VM_, 8)), tla.view(PL + p_row * 8, (VM_, 8), strides=(8, 1)))


@triton.jit
def _tla_skv_reduce8(
    po_ptr, pm_ptr, pl_ptr, o_ptr,
    M,
    D_NOPE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_R: tl.constexpr,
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
        m_s = tl.load(pm_ptr + p_row * 8, mask=r_valid, other=-1.0e30)
        l_s = tl.load(pl_ptr + p_row * 8, mask=r_valid, other=0.0)
        o_s = tl.load(po_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :],
                      mask=r_valid[:, None], other=0.0)
        m_new = tl.maximum(m_acc, m_s)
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


def run_tla_v2(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, BM, BN, NSPLIT, PREFETCH, BR=4):
    M = NQ * S
    out = torch.empty_like(qn)
    qn2 = qn.reshape(B, M, DN).contiguous()
    qr2 = qr.reshape(B, M, DR).contiguous()
    kn2 = kn.reshape(B, SKV, DN).contiguous()
    kr2 = kr.reshape(B, SKV, DR).contiguous()
    dt = tl.bfloat16 if qn.dtype == torch.bfloat16 else tl.float16
    mblks = M // BM
    grid = min(28, B * mblks * NSPLIT)
    if NSPLIT == 1:
        dummy = torch.empty((1,), dtype=torch.float32, device=qn.device)
        _mla_tla_v2[(grid,)](
            qn2, qr2, kn2, kr2, out,
            M, B, SKV, DN, DR, scale, dt, BM, BN, grid, 1, PREFETCH,
            dummy, dummy, dummy, **_OPTIONS,
        )
    else:
        po = torch.empty((B, NSPLIT, M, DN), dtype=torch.float32, device=qn.device)
        pm = torch.empty((B, NSPLIT, M, 8), dtype=torch.float32, device=qn.device)
        pl = torch.empty((B, NSPLIT, M, 8), dtype=torch.float32, device=qn.device)
        _mla_tla_v2[(grid,)](
            qn2, qr2, kn2, kr2, out,
            M, B, SKV, DN, DR, scale, dt, BM, BN, grid, NSPLIT, PREFETCH,
            po, pm, pl, **_OPTIONS,
        )
        _tla_skv_reduce8[(triton.cdiv(M, BR), B)](
            po, pm, pl, out, M,
            D_NOPE=DN, NUM_SPLITS=NSPLIT, BLOCK_R=BR,
        )
    return out


def bench_tla(cid, cfgs):
    B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
    scale = 1.0 / math.sqrt(DN + DR) if scale_in <= 0 else scale_in
    qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
    ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
    print(f"\n=== c{cid:02d}: B={B} S={S} SKV={SKV} NQ={NQ} DN={DN} {str(dt).split('.')[1]} ===")
    for BM, BN, NSPLIT, PF in cfgs:
        label = f"v2 BM{BM} BN{BN} S={NSPLIT} pf={int(PF)}"
        try:
            o = run_tla_v2(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, BM, BN, NSPLIT, PF).float()
            torch.npu.synchronize()
        except Exception as e:
            msg = str(e)
            lines = [ln for ln in msg.splitlines() if "error:" in ln or "overflow" in ln or "assert" in ln.lower()]
            brief = lines[-1][:140] if lines else msg.splitlines()[-1][:140]
            print(f"  [{label:<24}] FAILED: {type(e).__name__}: {brief}")
            continue
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
        nf = int((~torch.isfinite(o)).sum())
        cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
        rows = profile_one(lambda BM=BM, BN=BN, NSPLIT=NSPLIT, PF=PF: run_tla_v2(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, BM, BN, NSPLIT, PF), iters=12)
        by_name = {}
        for r in rows:
            name = r.get("Name") or r.get("Op Name") or "?"
            by_name.setdefault(name, []).append(r)
        total = 0.0
        parts = []
        for name, rlist in by_name.items():
            durs = [float(r["Duration(us)"]) if r.get("Duration(us)") else float(r["Duration(ns)"]) / 1000.0 for r in rlist]
            mu = sum(durs) / 12
            total += mu
            s = rlist[len(rlist) // 2]
            parts.append(f"{name.split('_')[-1]}={mu:.2f}(mac={s.get('aic_mac_ratio','-')},mte2={s.get('aic_mte2_ratio','-')},vec={s.get('aiv_vec_ratio','-')})")
        print(f"  [{label:<24}] {total:7.2f} us | cos={cos:.7f} bad={bad:<3} nf={nf} | {' + '.join(parts)}")


if __name__ == "__main__":
    bench_tla(2, [
        (64, 64, 1, False),
        (64, 64, 1, True),
        (64, 128, 1, False),
        (64, 128, 1, True),
        (64, 64, 14, False),
        (64, 64, 14, True),
        (64, 128, 14, False),
        (32, 64, 7, True),
        (32, 128, 7, True),
    ])
    bench_tla(7, [
        (64, 64, 1, False),
        (64, 64, 1, True),
        (64, 128, 1, False),
        (64, 128, 1, True),
    ])
    bench_tla(20, [
        (64, 64, 1, False),
        (64, 64, 1, True),
        (64, 64, 7, False),
        (64, 64, 7, True),
        (64, 128, 7, False),
    ])
