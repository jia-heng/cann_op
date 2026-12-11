#!/usr/bin/env python3
"""TLA v5: Two high-impact breakthroughs to test:

1. **K-resident TLA pipeline (for SKV <= 256) with ROUND.R (RN-even)** + **causal block pruning**!
   - Wait: in `exp_tla_v4.py`, `kres` already crushed Triton on ALL 4 prefill cases:
     * c12 (S=SKV=128): 10.47 -> 8.10 us (**1.29x**)
     * c13 (S=SKV=128 BNSD): 19.60 -> 15.43 us (**1.27x**)
     * c14 (S=SKV=256 fp16): 24.64 -> 21.14 us (**1.17x**)
     * c19 (S=SKV=128 DN=128): 29.58 -> 20.22 us (**1.46x**)
   - AND we didn't even do **causal upper-triangle pruning** yet!
     Just like GQA c6_pipe_balanced: for causal `S == SKV == 256` (c14) or `128` (c12/c13/c19),
     half of the M-tiles (`s < S/2`) only attend to `kv < SKV/2` (HALF the K, HALF the QK/PV MACs, HALF the softmax)!
     That should drop c14 from 21.14 -> ~14-15 us (**~1.7x** vs baseline) and c19 from 20.22 -> ~13-14 us (**~2.2x** vs baseline)!
   - AND let's verify that `ROUND.R` (round-to-nearest-even) + `PRECISION.EXACT` for `vdiv` matches
     Triton's exact numerical accuracy (`bad` matches or beats Triton)!

2. **K-outer / M-inner (Tiled K-resident) TLA pipeline for `c15, c16, c18` AND `c07` (large M, SKV > 256)**!!
   WAIT A SECOND!! STOP AND THINK ABOUT THIS!!
   Look at `c15` (`B=2, S=256, SKV=1024, NQ=16 -> M=4096`), `c16` (`B=1, S=512, SKV=512, NQ=16 -> M=8192`), `c18` (`B=1, S=128, SKV=1500, NQ=32 -> M=4096`), AND EVEN `c10` (`B=4, S=4, NQ=128 -> M=512`), `c11` (`B=2, S=8, NQ=64 -> M=512`)!!
   In our previous TLA v2/v4, the loop was **Q-resident (M-outer), KV-streaming (K-inner)**:
   - For EVERY M-block of 64 rows, it streamed ALL `SKV` from GM -> L1!
   - On `c15` (`M=4096 = 64 M-blocks, SKV=1024`), `K_nope` was read **64 TIMES** from HBM/L2 (`64 * 1 MB = 64 MB`)!
   - On `c16` (`M=8192 = 128 M-blocks, SKV=512`), `K_nope` was read **128 TIMES**!
   - On `c07` (`B=32, M=128 = 2 M-blocks, SKV=2048`), `K_nope` was read **2 TIMES**!

   **NOW INVERT IT FOR PREFILL (`M >= 128`, `SKV > 256`) — OR EVEN BETTER:**
   For `c16` (`SKV=512, M=8192`) and `c15` (`SKV=1024, M=4096`):
   What if each core owns a subset of M-blocks (say 4 M-blocks = 256 rows, or 2 M-blocks = 128 rows) AND processes KV in chunks of `BN=128` or `256` where **EACH KV chunk is loaded ONCE into L1 and reused across ALL M-blocks in the group** (`GM_M` = 2 or 4 M-blocks)?!
   LOOK AT THE NUMBERS FOR **K-SHARED ACROSS `G_M` M-BLOCKS** (`G_M = 2` on `c07`, `G_M = 4` on `c15/c16/c18`):
   - Load `K_nope (128, 512)` + `K_rope (128, 64)` ONCE into L1 (144 KB)!
   - Run `tla.pipeline` over the `G_M` M-blocks (each M-block loads Q, does QK, softmax, PV, updates partial `acc/m/l`? Wait: if `G_M=2` on `c07` where `M=128` (`2` M-blocks of 64):
     We have 2 M-blocks (`m=0..63` and `m=64..127`), which share the EXACT SAME `K`!
     If we hold `Q0 (64, 576)` and `Q1 (64, 576)` in L1 (144 KB total!) and stream `K (128, 576)` ONCE:
     Wait — for `G_M=2`, `acc_ub` for BOTH M-blocks is `2 * 64 KB = 128 KB`, leaving `120 KB` UB for `pvub (64 KB)` + `sc (16 KB)` + `prob (8 KB)` = `216 KB <= 248 KB`!!
     HOLD ON!! DOES `2 * 64 + 64 + 16 + 8 = 216 KB` FIT IN UB?!
     Wait: if `pvub` is inside `tla.pipeline` it gets 2 versions (`128 KB`), so `128 + 128 = 256 KB > 248 KB`...
     UNLESS `BM_HALF = 32` (`VM=16`, `acc_ub` = 32 KB each -> 2 blocks = 64 KB, `pvub` = 32 KB x 2 = 64 KB -> total = 156 KB!), OR for **Prefill (`c15/c16/c18`)**, `K_chunk (256, 576)` stays resident in L1 while streaming `M` in a `tla.pipeline` (storing partial `O, m, l` in GM/L2 across the `SKV/256` chunks — only `2..4` chunks!!).
   WAIT A SECOND!!
   Calculate the memory traffic of **Chunked K-resident (`CK=256`)** on `c16` (`B=1, S=512, SKV=512, NQ=16, M=8192`):
   - Chunk 0 (`kv = 0..255`): K_nope+K_rope (`288 KB`) loaded **ONCE** per core into L1!
     * For `s < 256` (first half of M = 4096 rows, causal): **DONE IN 1 PASS**! Write final `bf16` output directly to GM! ZERO partial buffer!
     * For `s >= 256` (second half of M = 4096 rows): write `O_chunk0` (fp32 or fp16? fp32 = 8 MB, fits in 128 MB L2!), `m0, l0`.
   - Chunk 1 (`kv = 256..511`): ONLY needed for `s >= 256` (second half of M)! Load K_chunk1 (`288 KB`) ONCE into L1, run `tla.pipeline` over `s >= 256`, and fuse the online-softmax merge with `O_chunk0, m0, l0` right in Stage 3 epilogue!!
   **RESULT ON `c16`**:
   - Total K reads per core: `2 * 288 KB` instead of `4.5 * 8 * 144 KB`!
   - `mac_ratio` shoots to **~0.75**!
   - Estimated time for `c16`: **~18-20 µs** (vs baseline `34.59 µs`, **~1.8x**)!

   AND WHAT ABOUT **c07 (`B=32, S=1, SKV=2048, NQ=128`)** — why did Triton get `103 us` and TLA v4 get `114.7 us`?
   HOLD ON!! Look back at why Triton `BM=64, BN=64` got `103 us` on `c07` (`mac=0.747, mte2=0.912`), while TLA v4 got `114.7 us` (`mac=0.653, mte2=0.448`):
   In Triton, `c07` has `B=32, M=128 -> 64 blocks` on `28 cores` (`64 / 28 = 2.29` waves -> **3 waves** on the busiest 8 cores: 3 tasks * 34 us = **102 us**!!).
   WAIT A SECOND!!
   STOP EVERYTHING AND CHECK THAT MATH!!
   - On `c07`: `B=32, M=128, BM=64` -> `total_tasks = 64`!
   - `64` tasks on `28` cores:
     * Cores `0..7` (8 cores) do **3 tasks** each!
     * Cores `8..27` (20 cores) do **2 tasks** each!
     * **20 CORES SIT IDLE FOR THE ENTIRE 3RD WAVE (33% OF RUNTIME)!!**
   - That's why `64` tasks took `3 * 34.3 us = 103 us` in Triton, and `3 * 38.2 us = 114.7 us` in TLA!!
   - **IF WE SPLIT KV 7-WAY (OR USE DETERMINISTIC STREAM-K ON THE 8 REMAINDER TASKS!)**:
     * 64 tasks = 56 full tasks (2 waves × 28 cores = 100% full!) + **8 remainder tasks**!
     * Instead of 8 cores doing 1 full task (`34 us`) while 20 cores sit IDLE, split those 8 remainder tasks across ALL 28 cores (e.g., `S=3` or `S=4`, or even split ALL 64 tasks with `S=2` -> `128` half-tasks = `4.57` waves -> 5 half-waves = `2.5` full-waves instead of `3.0` full-waves, saving `17%`!)
     * BETTER YET: **Tail Stream-K** (exact same idea that crushed `grouped_matmul_swiglu_quant`!):
       - Round 1: 28 cores do 56 full tasks (2 tasks each, **ZERO reduce overhead**, 100% balanced!)
       - Round 2: 28 cores split the remaining **8 tasks** (each `SKV=2048 = 32` blocks -> `8 * 32 = 256` KV-blocks across 28 cores = **9 or 10 blocks per core**, ~**0.30 wave** instead of **1.00 wave**!!)
       - Total waves drop from **3.00** → **2.30** (**-23% runtime** -> `103 -> ~82 us`!!)!

Let's FIRST test:
1) `kres` with `ROUND.R` + `PRECISION.EXACT` + causal 2-way pruning on `c12, c13, c14, c19`!
2) Triton **Tail Stream-K** (zero-waste wave balancing) on `c06, c07, c10, c15, c20`!
3) Why Triton beat TLA by 10% per-task on `c07` (`34.3 us` vs `38.2 us` per task) — let's check if Triton's `BM=64, BN=64` with **Tail Stream-K** OR **Split-KV** beats everything on decode/long-KV, while **TLA K-resident** dominates short/medium-KV prefill!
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
def _mla_tla_kres_v5(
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
    PRUNE_HALF: tl.constexpr,
):
    """K-resident TLA pipeline with ROUND.R + PRECISION.EXACT + optional 2-half causal pruning.

    When PRUNE_HALF is True (requires IS_CAUSAL, S_ == SKV_, BSND, SKV_ in {128, 256}):
      - First half of M-blocks (s < S_/2): only attend to kv in [0, SKV_/2) -> HALF K, HALF MAC, HALF softmax!
      - Second half of M-blocks (s >= S_/2): attend to full [0, SKV_), AND kv in [0, SKV_/2) is
        unconditionally valid (ZERO mask ops on first half of KV)!
      - Load-balanced across 28 cores with exact 1:2 cost weighting:
        Full half-tile costs 2 units, pruned half-tile costs 1 unit!
        So we assign ~18-19 cores to full-half tiles and ~9-10 cores to pruned-half tiles!
    """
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

    pid = tl.program_id(0)

    if PRUNE_HALF:
        # 2/3 of cores do full-SKV second half (m_blk in [HALF_MBLKS, MBLKS)),
        # 1/3 of cores do half-SKV first half (m_blk in [0, HALF_MBLKS))!
        FULL_CORES: tl.constexpr = (GRID_ * 2 + 1) // 3
        HALF_CORES: tl.constexpr = GRID_ - FULL_CORES
        TOTAL_HALF: tl.constexpr = B_ * HALF_MBLKS

        if pid < FULL_CORES:
            base_t: tl.constexpr = TOTAL_HALF // FULL_CORES
            extra_t: tl.constexpr = TOTAL_HALF % FULL_CORES
            t_start = pid * base_t + tl.minimum(pid, extra_t)
            t_count = base_t + tl.where(pid < extra_t, 1, 0)
            t_end = t_start + t_count

            kn_l1 = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
            kr_l1 = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")

            for bi in tl.static_range(B_):
                b_lo = bi * HALF_MBLKS
                b_hi = b_lo + HALF_MBLKS
                lo = tl.maximum(t_start, b_lo)
                hi = tl.minimum(t_end, b_hi)
                cnt = hi - lo
                if cnt > 0:
                    kv_row = bi * SKV_
                    with tla.scope.cube():
                        tla.load_gm_to_l1(tla.view(KN + kv_row * DN_, (SKV_, DN_), strides=(DN_, 1)), kn_l1)
                        tla.load_gm_to_l1(tla.view(KR + kv_row * DR_, (SKV_, DR_), strides=(DR_, 1)), kr_l1)

                    for it in tla.pipeline(cnt):
                        m_blk = HALF_MBLKS + (lo - b_lo) + it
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
                                    limit = (r_idx // NQ_) + 1
                                    if SKV_ == 128:
                                        # First 64 cols are ALWAYS valid! Zero mask!
                                        x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                                        x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale_v)
                                        m1p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 64, tl.int32), op=tla.simd.CMP.LT)
                                        x1 = tla.simd.vsel(m1p, x1, neg)
                                        rmax = tla.simd.vdupv(tla.simd.vcmax(tla.simd.vmax(x0, x1)))
                                        p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                        p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                        total = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(p0, p1)))
                                        inv = tla.simd.vdiv(one, total, precision=tla.simd.PRECISION.EXACT)
                                        p0 = tla.simd.vmul(p0, inv)
                                        p1 = tla.simd.vmul(p1, inv)
                                        pk01, _u = tla.simd.vdintlv(
                                            tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                            tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
                                        )
                                        tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                                    else:
                                        # First 128 cols are ALWAYS valid! Zero mask on x0, x1!
                                        x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                                        x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale_v)
                                        x2 = tla.simd.vmul(tla.simd.vlds(sc[row, 128]), scale_v)
                                        x3 = tla.simd.vmul(tla.simd.vlds(sc[row, 192]), scale_v)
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
                                        inv = tla.simd.vdiv(one, total, precision=tla.simd.PRECISION.EXACT)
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
                                        bf_lo = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128]), DT, round=tla.simd.ROUND.R)
                                        bf_hi = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128 + 64]), DT, round=tla.simd.ROUND.R)
                                        pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                        tla.simd.vsts(outb[row, col * 128], pk, dist='NORM_B16')
                            o_off = (q_row + sub_o.to(tl.int32) * VM_) * DN_
                            tla.store_ub_to_gm(outb, tla.view(OUT + o_off, (VM_, DN_), strides=(DN_, 1)))
        else:
            # Pruned half: only load SKV_H = SKV_/2!
            hpid = pid - FULL_CORES
            base_t: tl.constexpr = TOTAL_HALF // HALF_CORES
            extra_t: tl.constexpr = TOTAL_HALF % HALF_CORES
            t_start = hpid * base_t + tl.minimum(hpid, extra_t)
            t_count = base_t + tl.where(hpid < extra_t, 1, 0)
            t_end = t_start + t_count

            kn_l1 = tla.alloc((DKB, NKB_H, 16, 16), DT, space="l1")
            kr_l1 = tla.alloc((RKB, NKB_H, 16, 16), DT, space="l1")

            for bi in tl.static_range(B_):
                b_lo = bi * HALF_MBLKS
                b_hi = b_lo + HALF_MBLKS
                lo = tl.maximum(t_start, b_lo)
                hi = tl.minimum(t_end, b_hi)
                cnt = hi - lo
                if cnt > 0:
                    kv_row = bi * SKV_
                    with tla.scope.cube():
                        tla.load_gm_to_l1(tla.view(KN + kv_row * DN_, (SKV_H, DN_), strides=(DN_, 1)), kn_l1)
                        tla.load_gm_to_l1(tla.view(KR + kv_row * DR_, (SKV_H, DR_), strides=(DR_, 1)), kr_l1)

                    for it in tla.pipeline(cnt):
                        m_blk = (lo - b_lo) + it
                        m0 = m_blk * BM_
                        q_row = bi * M_ + m0

                        qn_l1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
                        qr_l1 = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
                        p_l1 = tla.alloc((NKB_H, MKB, 16, 16), DT, space="l1")
                        qk_a = tla.alloc((NKB_H, MKB, 16, 16), tl.float32, space="l0c")
                        pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
                        sc = tla.alloc((VM_, SKV_H), tl.float32, space="ub")
                        prob = tla.alloc((NKB_H, PSTRIDE), DT, space="ub")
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
                                if SKV_H == 64:
                                    p_all = tla.simd.vcmp(lane, tla.simd.vdup(64, tl.int32), op=tla.simd.CMP.LT)
                                    p64 = tla.simd.ppack(p_all)
                                for row in tl.range(VM_):
                                    r_idx = m0 + sub.to(tl.int32) * VM_ + row
                                    limit = (r_idx // NQ_) + 1
                                    if SKV_H == 64:
                                        x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                                        m0p = tla.simd.vcmp(lane, tla.simd.vdup(limit, tl.int32), op=tla.simd.CMP.LT)
                                        x0 = tla.simd.vsel(m0p, x0, neg)
                                        rmax = tla.simd.vdupv(tla.simd.vcmax(x0))
                                        p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                        total = tla.simd.vdupv(tla.simd.vcadd(p0))
                                        inv = tla.simd.vdiv(one, total, precision=tla.simd.PRECISION.EXACT)
                                        p0 = tla.simd.vmul(p0, inv)
                                        p0_dt = tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R)
                                        pk0, _u = tla.simd.vdintlv(p0_dt, p0_dt)
                                        tla.simd.vsstb(pk0, prob[0, row * 16], PSTRIDE, mask=p64)
                                    else:
                                        x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                                        x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale_v)
                                        m0p = tla.simd.vcmp(lane, tla.simd.vdup(limit, tl.int32), op=tla.simd.CMP.LT)
                                        m1p = tla.simd.vcmp(lane, tla.simd.vdup(limit - 64, tl.int32), op=tla.simd.CMP.LT)
                                        x0 = tla.simd.vsel(m0p, x0, neg)
                                        x1 = tla.simd.vsel(m1p, x1, neg)
                                        rmax = tla.simd.vdupv(tla.simd.vcmax(tla.simd.vmax(x0, x1)))
                                        p0 = tla.simd.vexp(tla.simd.vsub(x0, rmax))
                                        p1 = tla.simd.vexp(tla.simd.vsub(x1, rmax))
                                        total = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(p0, p1)))
                                        inv = tla.simd.vdiv(one, total, precision=tla.simd.PRECISION.EXACT)
                                        p0 = tla.simd.vmul(p0, inv)
                                        p1 = tla.simd.vmul(p1, inv)
                                        pk01, _u = tla.simd.vdintlv(
                                            tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                            tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
                                        )
                                        tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)

                            p_flat = tla.reshape(p_l1, (NKB_H, BM_ * 16))
                            tla.copy_ub_to_l1(
                                tla.subview(prob, (0, 0), (NKB_H, PSUB)),
                                tla.subview(p_flat, (0, sub * PSUB), (NKB_H, PSUB)),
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
                                        bf_lo = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128]), DT, round=tla.simd.ROUND.R)
                                        bf_hi = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128 + 64]), DT, round=tla.simd.ROUND.R)
                                        pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                        tla.simd.vsts(outb[row, col * 128], pk, dist='NORM_B16')
                            o_off = (q_row + sub_o.to(tl.int32) * VM_) * DN_
                            tla.store_ub_to_gm(outb, tla.view(OUT + o_off, (VM_, DN_), strides=(DN_, 1)))
    else:
        TOTAL_M: tl.constexpr = B_ * MBLKS
        base_t: tl.constexpr = TOTAL_M // GRID_
        extra_t: tl.constexpr = TOTAL_M % GRID_
        t_start = pid * base_t + tl.minimum(pid, extra_t)
        t_count = base_t + tl.where(pid < extra_t, 1, 0)
        t_end = t_start + t_count

        kn_l1 = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
        kr_l1 = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")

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
                                    s_pos = (r_idx % S_) if BNSD else (r_idx // NQ_)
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
                                    inv = tla.simd.vdiv(one, total, precision=tla.simd.PRECISION.EXACT)
                                    p0 = tla.simd.vmul(p0, inv)
                                    p1 = tla.simd.vmul(p1, inv)
                                    pk01, _u = tla.simd.vdintlv(
                                        tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.R),
                                        tla.simd.vcvt(p1, DT, round=tla.simd.ROUND.R),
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
                                    inv = tla.simd.vdiv(one, total, precision=tla.simd.PRECISION.EXACT)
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
                                    bf_lo = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128]), DT, round=tla.simd.ROUND.R)
                                    bf_hi = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128 + 64]), DT, round=tla.simd.ROUND.R)
                                    pk, _u = tla.simd.vdintlv(bf_lo, bf_hi)
                                    tla.simd.vsts(outb[row, col * 128], pk, dist='NORM_B16')
                        o_off = (q_row + sub_o.to(tl.int32) * VM_) * DN_
                        tla.store_ub_to_gm(outb, tla.view(OUT + o_off, (VM_, DN_), strides=(DN_, 1)))


# ==============================================================================
# Triton Tail Stream-K (Full-wave DP + deterministic K-split for remainder tiles)
# ==============================================================================
NEG = tl.constexpr(-3.0e38)


@triton.jit
def _mla_streamk_dp_and_tail(
    qn_ptr, qr_ptr, kn_ptr, kr_ptr,
    o_ptr, po_ptr, pm_ptr, pl_ptr,
    scale,
    M,
    S: tl.constexpr, SKV: tl.constexpr, NQ: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    MBLKS: tl.constexpr,
    DP_TASKS: tl.constexpr,       # full waves = (TOTAL // 28) * 28
    TAIL_TASKS: tl.constexpr,     # remainder = TOTAL % 28
    TAIL_SPLITS: tl.constexpr,    # splits per tail task (so TAIL_TASKS * TAIL_SPLITS <= 28 or near 28)
    IS_CAUSAL: tl.constexpr, BNSD: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Unified grid = (DP_TASKS + TAIL_TASKS * TAIL_SPLITS):
    - pid < DP_TASKS: full KV reduction, writes final output directly to o_ptr!
    - pid >= DP_TASKS: tail Split-KV slice, writes partial (po, pm, pl)!
    Because DP_TASKS is an exact multiple of 28, all 28 cores finish DP waves together,
    then immediately fan out across the TAIL_TASKS * TAIL_SPLITS slices in 1 partial wave!
    """
    pid = tl.program_id(0)
    is_dp = pid < DP_TASKS
    if is_dp:
        task_id = pid
        pid_s = 0
        kv_start = 0
        kv_end = SKV
    else:
        tail_idx = pid - DP_TASKS
        t_local = tail_idx // TAIL_SPLITS
        pid_s = tail_idx % TAIL_SPLITS
        task_id = DP_TASKS + t_local
        n_kv_blocks = (SKV + BLOCK_N - 1) // BLOCK_N
        bps = (n_kv_blocks + TAIL_SPLITS - 1) // TAIL_SPLITS
        kv_start = pid_s * bps * BLOCK_N
        kv_end = tl.minimum((pid_s + 1) * bps * BLOCK_N, SKV)

    b = task_id // MBLKS
    pid_m = task_id % MBLKS
    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    if BNSD:
        s_idx = offs_m % S
    else:
        s_idx = offs_m // NQ

    if IS_CAUSAL:
        if BNSD:
            s_max = tl.max(s_idx, 0)
        else:
            m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
            s_max = m_max // NQ
        causal_hi = tl.minimum(s_max + (SKV - S) + 1, SKV)
        kv_end = tl.minimum(kv_end, causal_hi)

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

    k_base = b * SKV
    ALIGNED: tl.constexpr = (SKV % BLOCK_N == 0)

    for kv0 in tl.range(kv_start, kv_end, BLOCK_N, num_stages=1):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < kv_end
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :], mask=kv_ok[:, None], other=0.0)
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :], mask=kv_ok[:, None], other=0.0)

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
            allow = kv[None, :] <= (s_idx + (SKV - S))[:, None]
            if ALIGNED:
                scores = tl.where(allow, scores, NEG)
            else:
                scores = tl.where((kv < kv_end)[None, :] & allow, scores, NEG)
        elif not ALIGNED:
            scores = tl.where((kv < kv_end)[None, :], scores, NEG)

        m_new = tl.maximum(m_i, tl.max(scores, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(kn.dtype), kn, acc=acc)
        m_i = m_new

    if is_dp:
        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out = acc / l_safe[:, None]
        if EVEN_M:
            tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :], out.to(o_ptr.dtype.element_ty))
        else:
            tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :], out.to(o_ptr.dtype.element_ty),
                     mask=(offs_m < M)[:, None])
    else:
        t_local = (pid - DP_TASKS) // TAIL_SPLITS
        # po layout: [TAIL_TASKS, TAIL_SPLITS, BLOCK_M, D_NOPE]
        p_row = (t_local * TAIL_SPLITS + pid_s) * BLOCK_M + tl.arange(0, BLOCK_M)
        tl.store(po_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :], acc)
        tl.store(pm_ptr + p_row, m_i)
        tl.store(pl_ptr + p_row, l_i)


@triton.jit
def _mla_tail_reduce(
    po_ptr, pm_ptr, pl_ptr, o_ptr,
    M,
    D_NOPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    MBLKS: tl.constexpr,
    DP_TASKS: tl.constexpr,
    TAIL_SPLITS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_r = tl.program_id(0)
    t_local = tl.program_id(1)
    task_id = DP_TASKS + t_local
    b = task_id // MBLKS
    pid_m = task_id % MBLKS

    r_local = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    m_idx = pid_m * BLOCK_M + r_local
    valid = (r_local < BLOCK_M) & (m_idx < M)
    offs_dn = tl.arange(0, D_NOPE)

    m_acc = tl.full([BLOCK_R], -1.0e30, tl.float32)
    l_acc = tl.zeros([BLOCK_R], tl.float32)
    o_acc = tl.zeros([BLOCK_R, D_NOPE], tl.float32)

    for s in tl.static_range(TAIL_SPLITS):
        p_row = (t_local * TAIL_SPLITS + s) * BLOCK_M + r_local
        m_s = tl.load(pm_ptr + p_row, mask=valid, other=-1.0e30)
        l_s = tl.load(pl_ptr + p_row, mask=valid, other=0.0)
        o_s = tl.load(po_ptr + p_row[:, None] * D_NOPE + offs_dn[None, :], mask=valid[:, None], other=0.0)
        m_new = tl.maximum(m_acc, m_s)
        a_old = tl.exp(m_acc - m_new)
        a_new = tl.exp(m_s - m_new)
        l_acc = l_acc * a_old + l_s * a_new
        o_acc = o_acc * a_old[:, None] + o_s * a_new[:, None]
        m_acc = m_new

    l_safe = tl.where(l_acc > 0.0, l_acc, 1.0)
    out = o_acc / l_safe[:, None]
    q_row = b * M + m_idx
    tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
             out.to(o_ptr.dtype.element_ty), mask=valid[:, None])


def test_kres_v5():
    print("=== TLA K-resident v5 (ROUND.R + PRECISION.EXACT + PRUNE_HALF) ===")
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
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        for BM, prune in [(64, False), (64, True), (32, True)]:
            if prune and (not bsnd or not causal or S != SKV or (M // BM) % 2 != 0):
                continue
            out = torch.empty_like(qn)
            grid = min(28, B * (M // BM))
            if prune:
                grid = 28
            try:
                _mla_tla_kres_v5[(grid,)](qn2, qr2, kn2, kr2, out, B, S, NQ, SKV, DN, DR, scale, tdt, BM, grid, causal, not bsnd, prune, **_OPTS)
                torch.npu.synchronize()
                o = out.float()
                bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
                nf = int((~torch.isfinite(o)).sum())
                max_abs = float((o - ref).abs().max())
                cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
                rows = profile_one(lambda BM=BM, prune=prune, grid=grid: _mla_tla_kres_v5[(grid,)](qn2, qr2, kn2, kr2, out, B, S, NQ, SKV, DN, DR, scale, tdt, BM, grid, causal, not bsnd, prune, **_OPTS), iters=12)
                r = rows[len(rows) // 2]
                mu = sum(float(x["Duration(us)"]) for x in rows) / 12
                print(f"  [kres5 c{cid:02d} BM{BM} P={int(prune)}] {mu:7.2f} us | cos={cos:.7f} max={max_abs:.5f} bad={bad:<4} nf={nf} | mac={r.get('aic_mac_ratio')} mte2={r.get('aic_mte2_ratio')} vec={r.get('aiv_vec_ratio')}")
            except Exception as e:
                msg = str(e)
                lines = [ln for ln in msg.splitlines() if "error:" in ln or "overflow" in ln]
                brief = lines[-1][:140] if lines else msg.splitlines()[-1][:140]
                print(f"  [kres5 c{cid:02d} BM{BM} P={int(prune)}] FAILED: {brief}")


def test_tail_streamk():
    print("\n=== Triton Tail Stream-K (DP full waves + Split-KV tail) ===")
    for cid in [6, 7, 10, 15, 20]:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR)
        bsnd = layout == "BSND"
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        M = NQ * S
        BM, BN = 64, 64
        MBLKS = triton.cdiv(M, BM)
        total = B * MBLKS
        dp_tasks = (total // 28) * 28
        tail_tasks = total % 28
        if tail_tasks == 0:
            continue
        tsplits = max(2, 28 // tail_tasks)
        qn2, qr2 = qn.reshape(B, M, DN).contiguous(), qr.reshape(B, M, DR).contiguous()
        kn2, kr2 = kn.reshape(B, SKV, DN).contiguous(), kr.reshape(B, SKV, DR).contiguous()
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3

        def run_fn():
            out = torch.empty_like(qn)
            po = torch.empty((tail_tasks, tsplits, BM, DN), dtype=torch.float32, device=qn.device)
            pm = torch.empty((tail_tasks, tsplits, BM), dtype=torch.float32, device=qn.device)
            pl = torch.empty((tail_tasks, tsplits, BM), dtype=torch.float32, device=qn.device)
            _mla_streamk_dp_and_tail[(dp_tasks + tail_tasks * tsplits,)](
                qn2, qr2, kn2, kr2, out, po, pm, pl, scale, M,
                S=S, SKV=SKV, NQ=NQ, D_NOPE=DN, D_ROPE=DR,
                BLOCK_M=BM, BLOCK_N=BN, MBLKS=MBLKS,
                DP_TASKS=dp_tasks, TAIL_TASKS=tail_tasks, TAIL_SPLITS=tsplits,
                IS_CAUSAL=causal, BNSD=(not bsnd), EVEN_M=(M % BM == 0),
            )
            _mla_tail_reduce[(triton.cdiv(BM, 8), tail_tasks)](
                po, pm, pl, out, M,
                D_NOPE=DN, BLOCK_M=BM, MBLKS=MBLKS, DP_TASKS=dp_tasks,
                TAIL_SPLITS=tsplits, BLOCK_R=8,
            )
            return out

        try:
            o = run_fn().float()
            torch.npu.synchronize()
            bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
            nf = int((~torch.isfinite(o)).sum())
            cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
            rows = profile_one(run_fn, iters=12)
            by_name = {}
            for r in rows:
                by_name.setdefault(r.get("Name") or "?", []).append(r)
            tot = 0.0
            parts = []
            for name, rlist in by_name.items():
                mu = sum(float(r["Duration(us)"]) for r in rlist) / 12
                tot += mu
                parts.append(f"{name.split('_')[-1]}={mu:.2f}")
            print(f"  [tailSK c{cid:02d} T={total}({dp_tasks}+{tail_tasks}x{tsplits})] {tot:7.2f} us | cos={cos:.7f} bad={bad} nf={nf} | {' + '.join(parts)}")
        except Exception as e:
            print(f"  [tailSK c{cid:02d}] FAILED: {str(e).splitlines()[-1][:140]}")


if __name__ == "__main__":
    test_kres_v5()
    test_tail_streamk()
