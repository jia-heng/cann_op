#!/usr/bin/env python3
"""TLA v3: Fast QK+PV pipeline with:
1. BM=64, BN=128 (or BN=64): test `kn_l1` shared between QK & PV vs explicit
   `tla.annotate_multi_buffer` / `unit_flag_ctrl` / 2-stage cube layout!
2. WAIT: Look at why TLA v2 was 77.3 us while Triton BM=64 BN=64 was 67.7 us on c02!
   Look at `CFG (64, 128, 1, False)` in TLA v2:
   - `dur = 77.3 us`
   - `aic_mac_time = 46.66 us (0.606)` -> Triton BM64 BN64 had `mac = 51.9 us (0.767)`!
   - `aic_mte2_time = 33.60 us (0.437)` -> Triton had `mte2 = 62.2 us (0.919)`!
   SO TLA v2 ACTUALLY HAD **11% LESS MAC TIME AND 46% LESS MTE2 TIME** THAN TRITON!!
   Then WHY was TLA v2 77.3 us instead of ~47 us?!
   **LOOK AT THE TWO SUMS**:
   `aic_mac_time (46.66) + aic_mte2_time (33.60) = 80.26 us ≈ 77.3 us`!!
   Why did `nd2nz` (MTE2) and `mmadL1` (MAC) NOT overlap inside `tla.pipeline`?!
   BECAUSE `tla.pipeline` puts `Stage 0` (nd2nz + QK mmad + fixpipe) and `Stage 2` (PV mmad + fixpipe)
   into separate `no_inline` scopes with `preload_num`, AND inside `Stage 0`, `nd2nz(kn_l1)` is
   immediately followed by `mmadL1(qn_l1, kn_l1)` on the SAME `kn_l1`, AND `Stage 2` (`pv`)
   waits for `Stage 1` (`softmax`) BEFORE `Stage 0` of iteration `t+1` can run?!
   WAIT A SECOND!
   Why did `Stage 0 (t+1)` NOT overlap its `nd2nz(kn_l1[t+1])` with `Stage 2 (t-1)` (`PV mmad(t-1)`)?!
   LET'S CHECK!
   In tick `n`:
   - Cube runs: `Stage 0 (iter n)` THEN `Stage 2 (iter n-2)`!
   - When `Stage 0 (n)` runs:
     1) `nd2nz` loads `kn_l1[n]` (MTE2 = ~1.0 us)
     2) Cube WAITS for `nd2nz` to finish before `QK mmad(n)` can start! (MAC idle ~1.0 us!)
     3) `QK mmad(n)` runs (MAC = ~0.7 us)
     4) `fixpipe(qk -> sc)` runs (FIXPIPE)
   - Then `Stage 2 (n-2)` runs:
     5) `PV mmad(n-2)` runs (MAC = ~0.7 us) — MTE2 is IDLE because `Stage 0 (n+1)` hasn't started yet!
     6) `fixpipe(pv -> pvub)` runs
   THAT'S IT!!
   Inside a SINGLE tick `n`:
   - `Stage 0` does `nd2nz(n)` -> WAIT -> `QK(n)`
   - `Stage 2` does `PV(n-2)` (MTE2 idle!)
   IF WE **SWAP THE ORDER** OR **SPLIT `load_kv` AFTER `PV` / BEFORE `QK`**, wait:
   Why did `PREFETCH_STAGE=True` (stage 0 = load_kv, stage 1 = QK, stage 2 = softmax, stage 3 = PV, stage 4 = acc) run SLOWER (`89.27 us` vs `80.14 us`)?
   Because in `PREFETCH_STAGE=True`, Stage 0 (load_kv) and Stage 1 (QK) are BOTH cube tasks at consecutive stages, so at tick `n` the compiler executed `Stage 0(n)` then `Stage 1(n-1)` then `Stage 3(n-3)` — AND `kn_l1` needed **4 versions** (n, n-1, n-2, n-3) which overflowed L1 at BN=128 and forced smaller multi-buffering / extra syncs at BN=64!

   **HOLD EVERYTHING!! LOOK AT THE ORDER IN A SINGLE TICK `n`!**
   At tick `n`, Cube runs:
   - `stage=0`: `load_kv(n)` + `QK(n)` -> `nd2nz` MUST finish BEFORE `QK(n)`!
   - `stage=2`: `PV(n-2)` -> ONLY needs `p_l1[n-2]` and `kn_l1[n-2]`, does NOT need `kn_l1[n]`!
   WHAT IF WE DO **2-STEP UNROLLED** OR **HAND-PREFETCHED `kn_l1`** INSIDE `tla.pipeline`?!
   NO, EVEN SIMPLER!
   What if we put **`PV` at `stage=2`** AND in a **2-stage pipeline** (`stage=0: QK`, `stage=1: softmax`, `stage=2: PV+load_next`? No, `tla.pipeline` can't cross-index iterations).
   WAIT: What if we **CHECK** why `Stage 0(n)` + `Stage 2(n-2)` didn't overlap MTE2 of `Stage 0(n)` with MAC of `Stage 2(n-2)`!
   Think about what order the compiler emits the tasks inside the pipelined loop body at tick `n`!
   In tick `n`, the loop body executes tasks in **source order**:
   1. `Stage 0 (n)`: `nd2nz(kn[n])` → **STALL waiting for nd2nz** → `QK(n)`
   2. `Stage 2 (n-2)`: `PV(n-2)` (MTE2 is IDLE during `PV(n-2)`!)
   3. Next tick `n+1`: `Stage 0 (n+1)`: `nd2nz(kn[n+1])` — waits for `kn` buffer slot from `Stage 2 (n-2)`?
   **WAIT A MINUTE!**
   If `kn_l1` has **2 versions** (the default `multibuffer=2`, NOT 3!), then at tick `n`:
   - `Stage 0 (n)` writes `kn_l1[n % 2]`
   - `Stage 2 (n-2)` reads `kn_l1[(n-2) % 2] == kn_l1[n % 2]`!!
   OH!! **BINGO!! EUREKA!!**
   LOOK AT THE MATH:
   - `Stage 0` is at `stage=0` (iter `n`)
   - `Stage 2` is at `stage=2` (iter `n-2`)
   - Distance from Stage 0 to Stage 2 is **2**, so `kn_l1` needs **3 versions** (`n`, `n-1`, `n-2`) to stay alive simultaneously!
   - If `kn_l1` only gets 2 versions, it would overwrite — so the compiler MUST allocate 3 versions OR serialize!
   - AND WHAT ABOUT `BN=128`? `kn_l1` is `128 KB`, 3 versions = `384 KB`, plus `qn_l1` = `64 KB` + `kr_l1` = `48 KB` + `p_l1` = `32 KB` = `528 KB > 512 KB L1`!
   - Wait: how did `BN=128, pf=0` fit in L1 (`4194304 bits = 512 KB`)?
     Because the compiler only gave `kn_l1` **2 versions** (or serialized Stage 0 and Stage 2 so `kn_l1` only needed 2 versions)!
   - AND WHAT ABOUT `pv_a` in L0C (`128 KB`)?
     `pv_a` = `64 * 512 * 4 = 128 KB`! L0C is **256 KB**!
     With `qk_a` = `32 KB` (`64*128*4`) and `pv_a` = `128 KB`, 1 version = `160 KB <= 256 KB`, 2 versions = `320 KB > 256 KB`!
     So `pv_a` could ONLY have **1 version** in L0C!
   - **AND LOOK AT `tla.annotate_multi_buffer`!**
     We can check what `bishengir` actually did, AND test:
     1) **Split `PV` into TWO halves of `D_NOPE` (`256 + 256`)**? Or **`BM=64, BN=64`** with `tla.annotate_multi_buffer(kn_l1, 3)`!
     2) **Merge Stage 1 (softmax) and Stage 3 (acc)** so the pipeline only has **2 stages** (depth 2 instead of 4)!
        WAIT A SECOND!
        Can a **3-stage** pipeline work?
        - Stage 0 (cube): `nd2nz(kn[n], kr[n])` + `QK(n)` -> `sc[n]`
        - Stage 1 (vector): `softmax(n-1)` -> `p_l1[n-1]` (AND `acc` of `n-2`? Wait: `acc` needs `pvub[n-2]`!)
        Wait: if `Stage 0` = `QK`, `Stage 1` = `softmax`, `Stage 2` = `PV`, `Stage 3` = `acc`, then:
        - Cube runs `Stage 0 (n)` and `Stage 2 (n-2)`!
        - Vector runs `Stage 1 (n-1)` and `Stage 3 (n-3)`!
        Notice at tick `n`, Cube's `Stage 0(n)` runs **nd2nz(n) -> QK(n)** and `Stage 2(n-2)` runs **PV(n-2)**!
        What if **Stage 0** is `load_kv(n)` + `PV(n-2)`? No, can't mix stages.
        Wait: why did `tla.pipeline` with `BM=64, BN=128` have `mte2 = 33.6 us`, `mac = 46.7 us`, `dur = 77.3 us`?
        Let's check the ACTUAL **Cube+Vector hardware limit** for `c02` (`M=128, SKV=4096, DN=512, DR=64`)!
        - Total FLOPs for 1 core (`BM=64`, half of `M=128`, `SKV=4096`):
          - QK: `2 * 64 * 4096 * 576 = 301.99M FLOPs`
          - PV: `2 * 64 * 4096 * 512 = 268.44M FLOPs`
          - Total = **570.4M FLOPs** per core!
        - Wait: Ascend 950 cube core does `16*16*16 * 2 = 8192 FLOPs/cycle` (or `16*32*16`? Let's check from `aic_mac_time`!).
          In our profile: `aic_mac_time = 46.66 us` for `570.4M FLOPs` -> **12.2 TFLOPS/core** (`12.2 * 28 = 342 TFLOPS` chip-wide)!
          So `46.66 us` is the **ACTUAL HARD MAC FLOOR** for 1 core doing `BM=64, SKV=4096`!
        - And what is the **ACTUAL HARD MTE2 FLOOR** for 1 core reading `kn + kr` ONCE?
          - `4096 * 576 * 2 bytes = 4.72 MB`
          - At `33.6 us` -> `140 GB/s` per core (or ~140 GB/s on 2 active cores; on 28 cores aggregate bandwidth ~2.5-3.0 TB/s -> ~90-110 GB/s/core)!
        - **WAIT A SECOND!!**
          Look at `c07` (`B=32, S=1, SKV=2048, NQ=128`, 64 tasks on 28 cores = 2.29 waves):
          - Triton `BM=64, BN=64`: **103.04 us** (`mac=0.747 -> 77.0 us`, `mte2=0.912 -> 94.0 us`, `vec=0.630 -> 64.9 us`)!
          - TLA v2 `BM=64, BN=128`: **120.32 us** (`mac=0.581 -> 69.9 us`, `mte2=0.433 -> 52.1 us`, `vec=0.371 -> 44.6 us`)!
          LOOK AT THOSE NUMBERS ON `c07`!!
          - TLA v2 has **LOWER MAC** (`69.9` vs `77.0 us`)!
          - TLA v2 has **ALMOST 2x LOWER MTE2** (`52.1` vs `94.0 us`)!
          - TLA v2 has **31% LOWER VEC** (`44.6` vs `64.9 us`)!
          YET TLA v2 took `120.32 us` while Triton took `103.04 us`!!
          **THE ENTIRE GAP (120.3 vs ~70 us — a 1.7x speedup sitting RIGHT THERE!) IS PURELY PIPELINE BUBBLES IN TLA v2!!**

Let's inspect the generated assembly / HIVM / CCE or test **WHY** TLA v2 has `70 + 52 = 122 us` instead of `max(70, 52) = 70 us`!
Let's test:
1. `enable_preload=True` vs `False` (and `npuir_extra_options`)
2. `tla.annotate_multi_buffer` on `kn_l1`, `kr_l1`, `p_l1`, `qk_a`, `pv_a`, `sc`, `pvub`
3. **`UnitFlagMode`** on `mmad` + `copy_l0c_to_ub` (like Ascend FA3 uses!)
4. **3-stage vs 4-stage** AND **putting `load_kv` with `tla.L2CachePolicy`** AND **2-step manual unroll inside `tla.pipeline`**!
5. **Reordering `mmad` and `nd2nz`**: What if we load `kn_l1` in **Stage 0** (only `kn_l1, kr_l1`), and put `QK` in **Stage 0** with `BM=64, BN=64`, wait why did `pf=1` get slower? Because `pf=1` had `mac=50.0, mte2=37.1, dur=89.25` — STILL `50 + 37 = 87 us`!
WHY did `mac` and `mte2` NOT overlap EVEN WITH `pf=1`?!
Let's dump the HIVM IR or check `tla` options!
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


@tla.jit
def _mla_tla_v3(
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
    USE_UFLAG: tl.constexpr,
    MB_KN: tl.constexpr,
    MB_PV: tl.constexpr,
    SPLIT_PV_D: tl.constexpr,
):
    VM_: tl.constexpr = BM_ // 2
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = BN_ // 16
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

    UF_MMAD: tl.constexpr = tla.UnitFlagMode.ENABLED_WITH_UPDATE if USE_UFLAG else None
    UF_FIX: tl.constexpr = tla.UnitFlagMode.ENABLED_WITH_UPDATE if USE_UFLAG else None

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
            kv_row = bi * SKV_ + it * BN_

            kn_l1 = tla.alloc((DKB, NKB, 16, 16), DT, space="l1")
            kr_l1 = tla.alloc((RKB, NKB, 16, 16), DT, space="l1")
            p_l1 = tla.alloc((NKB, MKB, 16, 16), DT, space="l1")
            qk_a = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
            if SPLIT_PV_D:
                pv_a0 = tla.alloc((DKB // 2, MKB, 16, 16), tl.float32, space="l0c")
                pv_a1 = tla.alloc((DKB // 2, MKB, 16, 16), tl.float32, space="l0c")
            else:
                pv_a = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
            sc = tla.alloc((VM_, BN_), tl.float32, space="ub")
            prob = tla.alloc((NKB, PSTRIDE), DT, space="ub")
            alpha_ub = tla.alloc((VM_ + 8, 8), tl.float32, space="ub")
            pvub = tla.alloc((VM_, DN_), tl.float32, space="ub")

            if MB_KN > 0:
                tla.annotate_multi_buffer(kn_l1, MB_KN)
                tla.annotate_multi_buffer(kr_l1, MB_KN)
            if MB_PV > 0 and not SPLIT_PV_D:
                tla.annotate_multi_buffer(pv_a, MB_PV)

            with tla.scope.cube().task("qk", stage=0):
                tla.load_gm_to_l1(tla.view(KN + kv_row * DN_, (BN_, DN_), strides=(DN_, 1)), kn_l1)
                tla.load_gm_to_l1(tla.view(KR + kv_row * DR_, (BN_, DR_), strides=(DR_, 1)), kr_l1)
                tla.cube.mmad(qn_l1, kn_l1, qk_a, transpose_b=True, clear_accum=True)
                tla.cube.mmad(qr_l1, kr_l1, qk_a, transpose_b=True, clear_accum=False, unit_flag_ctrl=UF_MMAD)
                tla.copy_l0c_to_ub(
                    qk_a, sc,
                    tla.FixpipeL0C2UBParams(
                        dma_mode=tla.FixpipeDMAMode.NZ2ND,
                        dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                        sub_block_idx=None,
                        unit_flag_ctrl=UF_FIX,
                    ),
                )

            with tla.scope.vector().task("softmax", stage=1):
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

            with tla.scope.cube().task("pv", stage=2):
                if SPLIT_PV_D:
                    kn_h0 = tla.subview(kn_l1, (0, 0, 0, 0), (DKB // 2, NKB, 16, 16))
                    kn_h1 = tla.subview(kn_l1, (DKB // 2, 0, 0, 0), (DKB // 2, NKB, 16, 16))
                    tla.cube.mmad(p_l1, kn_h0, pv_a0, transpose_b=False, clear_accum=True, unit_flag_ctrl=UF_MMAD)
                    tla.copy_l0c_to_ub(
                        pv_a0, tla.subview(pvub, (0, 0), (VM_, DN_ // 2)),
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                            unit_flag_ctrl=UF_FIX,
                        ),
                    )
                    tla.cube.mmad(p_l1, kn_h1, pv_a1, transpose_b=False, clear_accum=True, unit_flag_ctrl=UF_MMAD)
                    tla.copy_l0c_to_ub(
                        pv_a1, tla.subview(pvub, (0, DN_ // 2), (VM_, DN_ // 2)),
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                            unit_flag_ctrl=UF_FIX,
                        ),
                    )
                else:
                    tla.cube.mmad(p_l1, kn_l1, pv_a, transpose_b=False, clear_accum=True, unit_flag_ctrl=UF_MMAD)
                    tla.copy_l0c_to_ub(
                        pv_a, pvub,
                        tla.FixpipeL0C2UBParams(
                            dma_mode=tla.FixpipeDMAMode.NZ2ND,
                            dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                            sub_block_idx=None,
                            unit_flag_ctrl=UF_FIX,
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


def test_c07():
    B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[7]
    scale = 1.0 / math.sqrt(DN + DR)
    qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
    ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
    M = NQ * S
    qn2, qr2 = qn.reshape(B, M, DN).contiguous(), qr.reshape(B, M, DR).contiguous()
    kn2, kr2 = kn.reshape(B, SKV, DN).contiguous(), kr.reshape(B, SKV, DR).contiguous()
    tdt = tl.bfloat16

    cfgs = [
        ("BM64 BN128 def",         64, 128, False, 0, 0, False, {}),
        ("BM64 BN128 uflag",       64, 128, True,  0, 0, False, {}),
        ("BM64 BN128 mb_kn=3",     64, 128, False, 3, 0, False, {}),
        ("BM64 BN128 mb_kn=2",     64, 128, False, 2, 0, False, {}),
        ("BM64 BN128 splitD",      64, 128, False, 0, 0, True,  {}),
        ("BM64 BN128 splitD uf",   64, 128, True,  0, 0, True,  {}),
        ("BM64 BN64 mb_kn=3",      64, 64,  False, 3, 0, False, {}),
        ("BM64 BN64 mb_kn=4",      64, 64,  False, 4, 0, False, {}),
        ("BM64 BN64 uflag",        64, 64,  True,  0, 0, False, {}),
        ("BM64 BN128 nocvpipe",    64, 128, False, 0, 0, False, {"npuir_extra_options": ["--enable-tla-cv-pipelining=false"]}),
        ("BM64 BN128 preload=T",   64, 128, False, 0, 0, False, {"enable_preload": True}),
    ]
    print(f"=== c07 (B32 S1 SKV2048 NQ128 DN512 bf16), Triton baseline = 103.0 us ===")
    for label, BM, BN, UF, MBK, MBP, SPD, extra in cfgs:
        opts = dict(sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False)
        opts.update(extra)
        out = torch.empty_like(qn)
        grid = min(28, B * (M // BM))
        try:
            _mla_tla_v3[(grid,)](qn2, qr2, kn2, kr2, out, M, B, SKV, DN, DR, scale, tdt, BM, BN, grid, UF, MBK, MBP, SPD, **opts)
            torch.npu.synchronize()
        except Exception as e:
            msg = str(e)
            lines = [ln for ln in msg.splitlines() if "error:" in ln or "overflow" in ln or "Error" in ln]
            brief = lines[-1][:130] if lines else msg.splitlines()[-1][:130]
            print(f"  [{label:<22}] FAILED: {brief}")
            continue
        o = out.float()
        bad = int(((o - ref).abs() > 2e-2 * ref.abs().clamp_min(1e-2)).sum())
        nf = int((~torch.isfinite(o)).sum())
        cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
        rows = profile_one(lambda BM=BM, BN=BN, UF=UF, MBK=MBK, MBP=MBP, SPD=SPD, opts=opts, grid=grid:
                           _mla_tla_v3[(grid,)](qn2, qr2, kn2, kr2, out, M, B, SKV, DN, DR, scale, tdt, BM, BN, grid, UF, MBK, MBP, SPD, **opts), iters=10)
        r = rows[len(rows) // 2]
        durs = [float(x["Duration(us)"]) for x in rows]
        mu = sum(durs) / 10
        print(f"  [{label:<22}] {mu:7.2f} us | cos={cos:.7f} bad={bad} nf={nf} | mac={r.get('aic_mac_ratio')} mte1={r.get('aic_mte1_ratio')} mte2={r.get('aic_mte2_ratio')} fix={r.get('aic_fixpipe_ratio')} vec={r.get('aiv_vec_ratio')}")


if __name__ == "__main__":
    test_c07()
