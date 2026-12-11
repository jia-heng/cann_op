#!/usr/bin/env python3
"""TLA v4: Fix the exact pipeline bubble that kept TLA v2 at 118 us on c07!

ROOT CAUSE DISCOVERED:
In TLA v2/v3, `tla.pipeline` ran:
  Stage 0 (cube): load kn(t), kr(t) -> QK(t) -> fixpipe sc(t)
  Stage 1 (vec):  softmax(t) -> p_l1(t)
  Stage 2 (cube): PV(t) = p_l1(t) @ kn(t) -> fixpipe pvub(t)
  Stage 3 (vec):  acc += pvub(t)

Why did `nd2nz` (MTE2 = 52 us) and `mmadL1` (MAC = 70 us) NOT overlap (giving 118 us instead of ~72 us)?
Because inside Stage 0, `load_gm_to_l1(kn_l1)` is immediately followed by `mmad(qn_l1, kn_l1)` on the
SAME `kn_l1`! Even though `tla.pipeline` versions `kn_l1` across stages 0..2, within Stage 0 there is
only ONE `kn_l1` load before ONE `QK mmad`, so MTE2 and MAC serialize inside Stage 0!

**THE BREAKTHROUGH — TWO IDEAS TO TEST:**

IDEA A (**2x-Unrolled / Ping-Pong K-block inside 4-stage pipeline, or 2-sub-tile QK+PV**):
  Process `BN = 128` as TWO `64`-row half-tiles (`kn0, kr0` and `kn1, kr1`) inside Stage 0:
  - In Stage 0:
    1. `load_gm_to_l1(kn0, kr0)` (first 64 rows -> MTE2)
    2. `load_gm_to_l1(kn1, kr1)` (second 64 rows -> MTE2 runs in parallel with MTE1+MAC of half 0!)
    3. `mmad(qn, kn0 -> qk0)` + `mmad(qr, kr0 -> qk0)` (runs while `kn1, kr1` is STILL loading via MTE2!)
    4. `mmad(qn, kn1 -> qk1)` + `mmad(qr, kr1 -> qk1)`
    5. `fixpipe(qk0 -> sc[:, 0:64])`, `fixpipe(qk1 -> sc[:, 64:128])`
  Wait: even simpler! In Stage 0:
    - Load `kn0, kr0` (64 rows)
    - Load `kn1, kr1` (64 rows) — wait, in auto-sync, if we issue `load(kn0); load(kr0); mmad(kn0); load(kn1); load(kr1); mmad(kn1)`? No, issuing `load(kn0); load(kr0); load(kn1)` BEFORE `mmad(kn0)` might serialize MTE2, OR issuing `load(kn0); mmad(kn0)` waits for `kn0`, then `load(kn1)` overlaps with `mmad(kn0)` ONLY IF `load(kn1)` is issued BEFORE `mmad(kn0)` — actually on Ascend MTE2 and MTE1/MAC are independent hardware pipes!
    So:
    ```
    load(kn0); load(kr0);        # MTE2 #1
    mmad(qn, kn0 -> qk0)         # waits for MTE2 #1; WHILE MAC runs qk0, MTE2 #2 runs!
    load(kn1); load(kr1);        # issued right after mmad(qn, kn0), or BEFORE mmad(qr, kr0)!
    mmad(qr, kr0 -> qk0)
    mmad(qn, kn1 -> qk1)
    mmad(qr, kr1 -> qk1)
    ```
    Even better: `load(kn0); load(kr0); mmad(qn, kn0); load(kn1); load(kr1); mmad(qr, kr0); mmad(qn, kn1); mmad(qr, kr1)`!
    During `mmad(qn, kn0)` (big 64x512x64 MAC!), MTE2 loads `kn1, kr1` IN PARALLEL!

IDEA B (**Persistent Q-outer / K-inner with K-resident across M-blocks!! — MASSIVE FOR B*M > 64!**):
  WAIT A SECOND!! STOP EVERYTHING AND LOOK AT `c07` (`B=32, S=1, NQ=128, SKV=2048`), `c14` (`S=256, NQ=32`), `c15` (`B=2, S=256, NQ=16, SKV=1024`), `c18`, AND EVEN `c02` (`B=1, NQ=128, SKV=4096`)!!
  Look at `M = NQ * S`:
  - For `NQ=128, S=1`: `M = 128 = 2 * 64`! Both `m=0..63` and `m=64..127` share the **EXACT SAME K_nope and K_rope**!!
  - For `c15` (`S=256, NQ=16`): `M = 4096 = 64 * 64`! All 64 M-blocks share the **EXACT SAME K_nope and K_rope**!!
  - If ONE core holds **TWO M-blocks** (`BM = 128` via `2 x 64` Q tiles: `qn0, qr0` and `qn1, qr1`, total Q in L1 = `144 KB`!!), then for EACH `kn_l1` load:
    1) `load(kn_l1, kr_l1)` ONCE!
    2) Compute `QK0 = Q0 @ K^T` AND `QK1 = Q1 @ K^T`! (2x arithmetic intensity, **HALF** the MTE2 traffic!)
    3) Wait: even without `BM=128` in UB, if `Q0` and `Q1` are BOTH in L1 (`144 KB`), and `kn_l1` (`64 KB`) is loaded ONCE for BOTH `Q0` and `Q1`:
       - Wait: `acc_ub` for `BM=128` would be `128 KB` (too big with 2x `pvub`), UNLESS we invert the loop OR put `BM=64` with `BN=128` split into `64+64`!
       - **WAIT A SECOND!!** On `c12, c13, c14, c15, c16, c18, c19` (prefill, `SKV <= 512`) — JUST LIKE GQA `c4/c6`!!
         In GQA `c4/c6`, K/V stayed **100% RESIDENT IN L1** (`SKV=256, D=128` = 64 KB) while looping over `M`!
         In MLA, `DN=512, DR=64` -> `SKV=128` is only `128 * 576 * 2 = 144 KB` (fits in L1 512 KB!), `SKV=256` is `288 KB` (FITS IN L1 512 KB!!), and `SKV=512` can be tiled in 2 chunks of 256!
         When K_nope + K_rope stay **RESIDENT IN L1** (outer loop over KV-chunks of 256, inner `tla.pipeline` over M-tiles!), then:
         - For `c12/c13/c14/c16/c19`: **K is loaded ONCE per core for ALL M-tiles**, MTE2 drops by **16x–64x**, NO `alpha` rescaling needed (single-pass softmax when `SKV <= 256`, EXACTLY like GQA `c4/c6`!!), and `tla.pipeline` runs at **~85% MAC utilization** (2x–3x faster)!!

IDEA C (**Why did Triton BM=64 BN=64 beat TLA v2 on c07 (`103 us` vs `118 us`) even though Triton read K twice?**):
  Let's check! In `tla.pipeline`, why did `nd2nz(kn)` and `mmad(QK)` NOT overlap across iterations?
  BECAUSE in `tla.pipeline`, Stage 0 has `nd2nz(kn) -> mmad(QK) -> fixpipe(sc)`, AND Stage 2 has `mmad(PV) -> fixpipe(pvub)`.
  Let's test IDEA A (splitting `BN=128` into two `64`-row sub-tiles inside Stage 0 + Stage 2) AND also test **no-`tla.pipeline` simple `tl.range`** with `tla`! Wait: can a plain `for it in tl.range(TOTAL_KV_BLKS):` inside `@tla.jit` auto-pipeline with `enable_preload=True` or multi-buffer?! Let's test!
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


@tla.jit
def _mla_tla_v4_splitn(
    QN, QR, KN, KR, OUT,
    M_RT,
    B_: tl.constexpr,
    SKV_: tl.constexpr,
    DN_: tl.constexpr,
    DR_: tl.constexpr,
    SCALE_: tl.constexpr,
    DT: tl.constexpr,
    BM_: tl.constexpr,
    GRID_: tl.constexpr,
):
    """Idea A: BN=128 split into two 64-row K sub-tiles (kn0/kr0, kn1/kr1) so
    MTE2 of half 1 overlaps with MAC of half 0 inside Stage 0, and PV uses kn0 + kn1!
    """
    BN_: tl.constexpr = 128
    BNH: tl.constexpr = 64
    VM_: tl.constexpr = BM_ // 2
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = BN_ // 16    # 8
    NKBH: tl.constexpr = BNH // 16   # 4
    DKB: tl.constexpr = DN_ // 16
    RKB: tl.constexpr = DR_ // 16
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16
    TOTAL_KV_BLKS: tl.constexpr = SKV_ // BN_
    OUT_ROWS: tl.constexpr = 4

    pid = tl.program_id(0)
    mblks = M_RT // BM_
    total_tasks = B_ * mblks

    qn_l1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
    qr_l1 = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
    acc_ub = tla.alloc((VM_, DN_), tl.float32, space="ub")
    m_ub = tla.alloc((VM_ + 8, 8), tl.float32, space="ub")
    l_ub = tla.alloc((VM_ + 8, 8), tl.float32, space="ub")
    out_tile = tla.alloc((OUT_ROWS, DN_), DT, space="ub")

    for task_id in tl.range(pid, total_tasks, GRID_):
        pid_m = task_id % mblks
        bi = task_id // mblks
        q_row = bi * M_RT + pid_m * BM_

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

        for it in tla.pipeline(TOTAL_KV_BLKS):
            kv_row0 = bi * SKV_ + it * BN_
            kv_row1 = kv_row0 + BNH

            kn0 = tla.alloc((DKB, NKBH, 16, 16), DT, space="l1")
            kr0 = tla.alloc((RKB, NKBH, 16, 16), DT, space="l1")
            kn1 = tla.alloc((DKB, NKBH, 16, 16), DT, space="l1")
            kr1 = tla.alloc((RKB, NKBH, 16, 16), DT, space="l1")
            p_l1 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
            qk0 = tla.alloc((NKBH, MKB, 16, 16), tl.float32, space="l0c")
            qk1 = tla.alloc((NKBH, MKB, 16, 16), tl.float32, space="l0c")
            pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
            sc0 = tla.alloc((VM_, BNH), tl.float32, space="ub")
            sc1 = tla.alloc((VM_, BNH), tl.float32, space="ub")
            prob = tla.alloc((NKB, PSTRIDE), DT, space="ub")
            alpha_ub = tla.alloc((VM_ + 8, 8), tl.float32, space="ub")
            pvub = tla.alloc((VM_, DN_), tl.float32, space="ub")

            with tla.scope.cube().task("qk", stage=0):
                # Load half 0
                tla.load_gm_to_l1(tla.view(KN + kv_row0 * DN_, (BNH, DN_), strides=(DN_, 1)), kn0)
                tla.load_gm_to_l1(tla.view(KR + kv_row0 * DR_, (BNH, DR_), strides=(DR_, 1)), kr0)
                # Compute QK half 0 while loading half 1 in parallel!
                tla.cube.mmad(qn_l1, kn0, qk0, transpose_b=True, clear_accum=True)
                tla.load_gm_to_l1(tla.view(KN + kv_row1 * DN_, (BNH, DN_), strides=(DN_, 1)), kn1)
                tla.load_gm_to_l1(tla.view(KR + kv_row1 * DR_, (BNH, DR_), strides=(DR_, 1)), kr1)
                tla.cube.mmad(qr_l1, kr0, qk0, transpose_b=True, clear_accum=False)
                tla.copy_l0c_to_ub(
                    qk0, sc0,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )
                tla.cube.mmad(qn_l1, kn1, qk1, transpose_b=True, clear_accum=True)
                tla.cube.mmad(qr_l1, kr1, qk1, transpose_b=True, clear_accum=False)
                tla.copy_l0c_to_ub(
                    qk1, sc1,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )

            with tla.scope.vector().task("softmax", stage=1):
                sub = tla.sub_block_id()
                with tla.scope.simd():
                    scale_v = tla.simd.vdup(SCALE_, tl.float32)
                    p8 = tla.simd.vcmp(tla.simd.vci(0), tla.simd.vdup(8, tl.int32), op=tla.simd.CMP.LT)
                    for row in tl.range(VM_):
                        m_old = tla.simd.vdupv(tla.simd.vlds(m_ub[row, 0]))
                        l_old = tla.simd.vdupv(tla.simd.vlds(l_ub[row, 0]))
                        x0 = tla.simd.vmul(tla.simd.vlds(sc0[row, 0]), scale_v)
                        x1 = tla.simd.vmul(tla.simd.vlds(sc1[row, 0]), scale_v)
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

            with tla.scope.cube().task("pv", stage=2):
                p0 = tla.subview(p_l1, (0, 0, 0, 0), (NKBH, MKB, 16, 16))
                p1 = tla.subview(p_l1, (NKBH, 0, 0, 0), (NKBH, MKB, 16, 16))
                tla.cube.mmad(p0, kn0, pv_a, transpose_b=False, clear_accum=True)
                tla.cube.mmad(p1, kn1, pv_a, transpose_b=False, clear_accum=False)
                tla.copy_l0c_to_ub(
                    pv_a, pvub,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                    ),
                )

            with tla.scope.vector().task("acc", stage=3):
                with tla.scope.simd():
                    for row in tl.range(VM_):
                        alpha = tla.simd.vdupv(tla.simd.vlds(alpha_ub[row, 0]))
                        for col in tl.static_range(DN_ // 64):
                            a_cur = tla.simd.vlds(acc_ub[row, col * 64])
                            pv_cur = tla.simd.vlds(pvub[row, col * 64])
                            a_nxt = tla.simd.vadd(tla.simd.vmul(a_cur, alpha), pv_cur)
                            tla.simd.vsts(acc_ub[row, col * 64], a_nxt, dist='NORM_B32')

        with tla.scope.vector():
            sub_o = tla.sub_block_id()
            for rb in tl.static_range(VM_ // OUT_ROWS):
                with tla.scope.simd():
                    one = tla.simd.vdup(1.0, tl.float32)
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


@tla.jit
def _mla_tla_v4_kres(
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
    IS_CAUSAL: tl.constexpr,
    BNSD: tl.constexpr,
):
    """Idea B: K-resident single-pass TLA pipeline (for SKV <= 256, e.g. c12/c13/c14/c19)!

    Loads K_nope (SKV, DN) and K_rope (SKV, DR) ONCE per batch into L1,
    then pipelines over all M-tiles (BM=64):
      Stage 0 (cube): load Qn, Qr -> QK -> fixpipe sc
      Stage 1 (vec):  softmax (with optional causal mask!) -> pack P -> p_l1
      Stage 2 (cube): PV = P @ K_nope (K_nope ALREADY IN L1!) -> fixpipe pvub
      Stage 3 (vec):  cast pvub -> out_ub -> GM!
    ZERO online-softmax rescaling, ZERO acc_ub, 1x K load for ALL M-tiles!
    """
    M_: tl.constexpr = NQ_ * S_
    VM_: tl.constexpr = BM_ // 2
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = SKV_ // 16
    DKB: tl.constexpr = DN_ // 16
    RKB: tl.constexpr = DR_ // 16
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16
    MBLKS: tl.constexpr = M_ // BM_
    TOTAL_M: tl.constexpr = B_ * MBLKS

    tl.static_assert(SKV_ == 128 or SKV_ == 256)
    tl.static_assert(M_ % BM_ == 0 and BM_ % 32 == 0 and DN_ % 128 == 0)

    pid = tl.program_id(0)

    # Distribute TOTAL_M tiles across GRID_ cores, grouped by batch bi so K is loaded once per batch!
    # When B_ == 1: every core loads K once, then walks MBLKS/GRID_ tiles.
    # When B_ > 1 and GRID_ >= B_: assign contiguous chunks of TOTAL_M to each core!
    base_t: tl.constexpr = TOTAL_M // GRID_
    extra_t: tl.constexpr = TOTAL_M % GRID_

    # Simple loop over batches assigned to this core:
    # For each batch bi that intersects this core's tile range, load K once then pipeline its tiles!
    kn_l1 = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
    kr_l1 = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")

    t_start = pid * base_t + tl.minimum(pid, extra_t)
    t_count = base_t + tl.where(pid < extra_t, 1, 0)
    t_end = t_start + t_count

    for bi in tl.static_range(B_):
        b_lo = bi * MBLKS
        b_hi = b_lo + MBLKS
        lo = tl.maximum(t_start, b_lo)
        hi = tl.minimum(t_end, b_hi)
        cnt = hi - lo
        if cnt > 0:
            kv_row = bi * SKV_
            with tla.scope.cube():
                tla.load_gm_to_l1(tla.view(KN + kv_row * DN_, (SKV_, DN_), strides=(DN_, 1)), kn_l1)
                tla.load_gm_to_l1(tla.view(KR + kv_row * DR_, (SKV_, DR_), strides=(DR_, 1)), kr_l1)

            for it in tla.pipeline(cnt):
                m_blk = (lo - b_lo) + it
                m0 = m_blk * BM_
                q_row = bi * M_ + m0

                qn_l1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                qr_l1 = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
                p_l1 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
                qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                sc = tla.alloc((VM_, SKV_), tl.float32, space="ub")
                prob = tla.alloc((NKB, PSTRIDE), DT, space="ub")
                pvub = tla.alloc((VM_, DN_), tl.float32, space="ub")
                outb = tla.alloc((VM_, DN_), DT, space="ub")

                with tla.scope.cube().task("qk", stage=0):
                    tla.load_gm_to_l1(tla.view(QN + q_row * DN_, (BM_, DN_), strides=(DN_, 1)), qn_l1)
                    tla.load_gm_to_l1(tla.view(QR + q_row * DR_, (BM_, DR_), strides=(DR_, 1)), qr_l1)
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

                with tla.scope.vector().task("softmax", stage=1):
                    sub = tla.sub_block_id()
                    with tla.scope.simd():
                        scale_v = tla.simd.vdup(SCALE_, tl.float32)
                        one = tla.simd.vdup(1.0, tl.float32)
                        neg = tla.simd.vdup(-3.0e38, tl.float32)
                        lane = tla.simd.vci(0)
                        for row in tl.range(VM_):
                            r_idx = m0 + sub.to(tl.int32) * VM_ + row
                            if IS_CAUSAL:
                                if BNSD:
                                    s_pos = r_idx % S_
                                else:
                                    s_pos = r_idx // NQ_
                                limit = s_pos + (SKV_ - S_) + 1
                            if SKV_ == 128:
                                x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                                x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale_v)
                                if IS_CAUSAL:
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
                                    tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                    tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                                )
                                tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                            else:
                                x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                                x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale_v)
                                x2 = tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale_v)
                                x3 = tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale_v)
                                if IS_CAUSAL:
                                    m0p = tla.simd.vcmp(lane, tla.simd.vdup(limit, tl.int32), op=tla.simd.CMP.LT)
                                    m1p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 64, tl.int32), op=tla.simd.CMP.LT)
                                    m2p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 128, tl.int32), op=tla.simd.CMP.LT)
                                    m3p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 192, tl.int32), op=tla.simd.CMP.LT)
                                    x0 = tla.simd.vsel(m0p, x0, neg)
                                    x1 = tla.simd.vsel(m1p, x1, neg)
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
                                    tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A),
                                    tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.A),
                                )
                                pk23, _u1 = tla.simd.vdintlv(
                                    tla.simd.vcvt(p2, DT, round=tla.simd.ROUND.A),
                                    tla.simd.vcvt(p3, DT, round=tla.simd.ROUND.A),
                                )
                                tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                                tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)

                    p_flat = tla.reshape(p_l1, (NKB, BM_ * 16))
                    tla.copy_ub_to_l1(
                        tla.subview(prob, (0, 0), (NKB, PSUB)),
                        tla.subview(p_flat, (0, sub * PSUB), (NKB, PSUB)),
                    )

                with tla.scope.cube().task("pv", stage=2):
                    tla.cube.mmad(p_l1, kn_l1, pv_a, transpose_b=False, clear_accum=True)
                    tla.copy_l0c_to_ub(
                        pv_a, pvub,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                        ),
                    )

                with tla.scope.vector().task("out", stage=3):
                    sub_o = tla.sub_block_id()
                    with tla.scope.simd():
                        for row in tl.range(VM_):
                            for col in tl.static_range(DN_ // 128):
                                bf_lo = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128]), DT, round=tla.simd.ROUND.A)
                                bf_hi = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128 + 64]), DT, round=tla.simd.ROUND.A)
                                pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                tla.simd.vsts(outb[row, col * 128], pk, dist='NORM_B16')
                    o_off = (q_row + sub_o.to(tl.int32) * VM_) * DN_
                    tla.store_ub_to_gm(outb, tla.view(OUT + o_off, (VM_, DN_), strides=(DN_, 1)))


def test_splitn():
    for cid in [2, 7]:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR)
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        M = NQ * S
        qn2, qr2 = qn.reshape(B, M, DN).contiguous(), qr.reshape(B, M, DR).contiguous()
        kn2, kr2 = kn.reshape(B, SKV, DN).contiguous(), kr.reshape(B, SKV, DR).contiguous()
        tdt = tl.bfloat16 if dt == torch.bfloat16 else tl.float16
        out = torch.empty_like(qn)
        grid = min(28, B * (M // 64))
        try:
            _mla_tla_v4_splitn[(grid,)](qn2, qr2, kn2, kr2, out, M, B, SKV, DN, DR, scale, tdt, 64, grid, **_OPTS)
            torch.npu.synchronize()
            o = out.float()
            bad = int(((o - ref).abs() > 2e-2 * ref.abs().clamp_min(1e-2)).sum())
            nf = int((~torch.isfinite(o)).sum())
            cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
            rows = profile_one(lambda: _mla_tla_v4_splitn[(grid,)](qn2, qr2, kn2, kr2, out, M, B, SKV, DN, DR, scale, tdt, 64, grid, **_OPTS), iters=10)
            r = rows[len(rows) // 2]
            mu = sum(float(x["Duration(us)"]) for x in rows) / 10
            print(f"[splitn c{cid:02d}] {mu:7.2f} us | cos={cos:.7f} bad={bad} nf={nf} | mac={r.get('aic_mac_ratio')} mte2={r.get('aic_mte2_ratio')} vec={r.get('aiv_vec_ratio')}")
        except Exception as e:
            print(f"[splitn c{cid:02d}] FAILED: {str(e).splitlines()[-1][:140]}")


def test_kres():
    for cid in [12, 13, 14, 19]:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR)
        bsnd = layout == "BSND"
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        M = NQ * S
        qn2, qr2 = qn.reshape(B, M, DN).contiguous(), qr.reshape(B, M, DR).contiguous()
        kn2, kr2 = kn.reshape(B, SKV, DN).contiguous(), kr.reshape(B, SKV, DR).contiguous()
        tdt = tl.bfloat16 if dt == torch.bfloat16 else tl.float16
        for BM in [64, 32]:
            out = torch.empty_like(qn)
            grid = min(28, B * (M // BM))
            try:
                _mla_tla_v4_kres[(grid,)](qn2, qr2, kn2, kr2, out, B, S, NQ, SKV, DN, DR, scale, tdt, BM, grid, causal, not bsnd, **_OPTS)
                torch.npu.synchronize()
                o = out.float()
                tol = 2e-2 if dt == torch.bfloat16 else 5e-3
                bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
                nf = int((~torch.isfinite(o)).sum())
                cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
                rows = profile_one(lambda BM=BM, grid=grid: _mla_tla_v4_kres[(grid,)](qn2, qr2, kn2, kr2, out, B, S, NQ, SKV, DN, DR, scale, tdt, BM, grid, causal, not bsnd, **_OPTS), iters=12)
                r = rows[len(rows) // 2]
                mu = sum(float(x["Duration(us)"]) for x in rows) / 12
                print(f"[kres c{cid:02d} BM{BM}] {mu:7.2f} us | cos={cos:.7f} bad={bad} nf={nf} | mac={r.get('aic_mac_ratio')} mte2={r.get('aic_mte2_ratio')} vec={r.get('aiv_vec_ratio')}")
            except Exception as e:
                msg = str(e)
                lines = [ln for ln in msg.splitlines() if "error:" in ln or "overflow" in ln]
                brief = lines[-1][:140] if lines else msg.splitlines()[-1][:140]
                print(f"[kres c{cid:02d} BM{BM}] FAILED: {brief}")


if __name__ == "__main__":
    test_splitn()
    test_kres()
