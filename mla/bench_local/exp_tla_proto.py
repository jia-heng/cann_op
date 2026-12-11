#!/usr/bin/env python3
"""Prototype TLA pipeline MLA kernel (single-load K_nope reused for both QK and PV!).

Key architectural breakthrough over @triton.jit:
- In @triton.jit, `kn` [64, 512] is loaded TWICE per KV block (once for QK, once for PV),
  pushing aic_mte2_ratio to 0.90-0.98 and making the entire kernel MTE2-bound!
- In TLA (`@tla.jit` + `tla.pipeline`), `kn` is loaded ONCE into L1 (`tla.load_gm_to_l1`
  as `(DKB, NKB, 16, 16)` in NZ layout, where logical shape is `(BN, D_NOPE)` = `(64, 512)`),
  and used directly for BOTH:
    1) QK: `tla.cube.mmad(qn_l1, kn_l1, qk_a, transpose_b=True, clear_accum=True)`
    2) PV: `tla.cube.mmad(p_l1, kn_l1, pv_a, transpose_b=False, clear_accum=True)`
  Wait: for PV, `kn` has logical shape `(BN, D_NOPE) = (64, 512)`, so `P @ K_nope` has
  `P: (BM, BN)` x `K_nope: (BN, D_NOPE)` -> `(BM, D_NOPE)` with `transpose_b=False`!
  And for QK, `Q_nope: (BM, D_NOPE)` x `K_nope^T: (D_NOPE, BN)` -> `(BM, BN)` with `transpose_b=True`!
  So the EXACT SAME L1 buffer `kn_l1` works for BOTH QK and PV with ZERO duplicate GM reads!
  That cuts HBM traffic by **2.0x**!

Let's verify L1/L0C/UB memory budget for `BM=64, BN=64, DN=512, DR=64`:
- Resident outside pipeline (1 version):
  - `qn_l1`: `(32, 4, 16, 16)` bf16/fp16 = 64 KB (L1)
  - `qr_l1`: `(4, 4, 16, 16)` bf16/fp16 = 8 KB (L1)
  - `acc_ub`: `(32, 512)` fp32 = 64 KB (UB, per AIV sub-block)
  - `m_ub`, `l_ub`: `(32,)` fp32 (tiny, < 1 KB)
- Inside `tla.pipeline(num_kv_blocks)` (versioned by compiler, ~2-3 versions):
  - `kn_l1`: `(32, 4, 16, 16)` bf16/fp16 = 64 KB (2-3 versions = 128-192 KB; L1 is 512 KB!)
  - `kr_l1`: `(4, 4, 16, 16)` bf16/fp16 = 8 KB
  - `p_l1`: `(4, 4, 16, 16)` bf16/fp16 = 8 KB
  - `qk_a`: `(4, 4, 16, 16)` fp32 = 16 KB (L0C)
  - `pv_a`: `(32, 4, 16, 16)` fp32 = 128 KB (L0C; wait: L0C is 256 KB!
    At 1 version = 128 KB, at 2 versions = 256 KB — tight with qk_a!
    If `BM=64, DN=512`, `pv_a` is 128 KB, so 2 versions of `pv_a` + `qk_a` = 288 KB > 256 KB L0C?
    OR if we split `PV` into TWO halves of `DN` (`256 + 256`), or use `BM=32` where `pv_a` is 64 KB!
    Wait: with `DN=512` split into `2 x 256` or `BM=64` with `pv_a0, pv_a1` or `BM=32`:
    Let's test BOTH `BM=64` (2-half PV or direct) and `BM=32` AND `BN=64 / BN=128`!)

Let's write a quick prototype to test compilation, accuracy, and speed on c02, c07, c20!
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
def _mla_tla_pipe_v1(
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
    PO, PM, PL,
):
    """Non-causal persistent TLA pipeline MLA kernel (supports Split-KV when NSPLIT_ > 1).

    For each task (b, pid_m, pid_s):
      - Load Q_nope (BM_, DN_) and Q_rope (BM_, DR_) once into L1.
      - Pipeline over KV blocks [kv_blk_start, kv_blk_end):
        * Stage 0 (cube): load K_nope (BN_, DN_), K_rope (BN_, DR_) -> L1;
                          qk = Q_nope @ K_nope^T + Q_rope @ K_rope^T -> L0C -> UB (sc)
        * Stage 1 (vector): online softmax on sc (BM_/2, BN_) -> compute alpha, l_i, m_i;
                            pack P (BM_/2, BN_) -> p_l1 (L1); also write alpha to UB buffer
                            so Stage 3 can rescale acc_ub!
        * Stage 2 (cube): pv = P @ K_nope (REUSING K_nope already in L1!) -> L0C -> UB (pvub)
        * Stage 3 (vector): acc_ub = acc_ub * alpha + pvub
      - Epilogue (vector):
        * If NSPLIT_ == 1: out = (acc_ub / l_i).to(DT) -> GM
        * If NSPLIT_ > 1: store acc_ub, m_i, l_i -> PO, PM, PL
    """
    VM_: tl.constexpr = BM_ // 2
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = BN_ // 16
    DKB: tl.constexpr = DN_ // 16
    RKB: tl.constexpr = DR_ // 16
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16
    TOTAL_KV_BLKS: tl.constexpr = SKV_ // BN_
    BLKS_PER_SPLIT: tl.constexpr = (TOTAL_KV_BLKS + NSPLIT_ - 1) // NSPLIT_

    tl.static_assert(BM_ % 32 == 0 and BN_ % 64 == 0 and DN_ % 128 == 0 and DR_ % 16 == 0)
    tl.static_assert(SKV_ % BN_ == 0)

    pid = tl.program_id(0)
    mblks = M_RT // BM_
    total_tasks = B_ * mblks * NSPLIT_

    # Resident L1 buffers for Q (reloaded per task)
    qn_l1 = tla.alloc((DKB, MKB, 16, 16), DT, space="l1")
    qr_l1 = tla.alloc((RKB, MKB, 16, 16), DT, space="l1")
    # Resident UB accumulators (per AIV sub-block)
    acc_ub = tla.alloc((VM_, DN_), tl.float32, space="ub")
    m_ub = tla.alloc((VM_, 64), tl.float32, space="ub")
    l_ub = tla.alloc((VM_, 64), tl.float32, space="ub")
    out_ub = tla.alloc((VM_, DN_), DT, space="ub")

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
                for row in tl.range(VM_):
                    tla.simd.vsts(m_ub[row, 0], neg_init, dist='NORM_B32')
                    tla.simd.vsts(l_ub[row, 0], z, dist='NORM_B32')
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
            alpha_ub = tla.alloc((VM_, 64), tl.float32, space="ub")
            pvub = tla.alloc((VM_, DN_), tl.float32, space="ub")

            # ---- Stage 0 (cube): load K_nope & K_rope ONCE, compute QK ----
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

            # ---- Stage 1 (vector): online softmax + pack P -> L1 ----
            with tla.scope.vector().task("softmax", stage=1):
                sub = tla.sub_block_id()
                with tla.scope.simd():
                    scale_v = tla.simd.vdup(SCALE_, tl.float32)
                    for row in tl.range(VM_):
                        m_old = tla.simd.vlds(m_ub[row, 0])
                        l_old = tla.simd.vlds(l_ub[row, 0])
                        if BN_ == 64:
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                            rmax = tla.simd.vdupv(tla.simd.vcmax(x0))
                            m_new = tla.simd.vmax(m_old, rmax)
                            alpha = tla.simd.vexp(tla.simd.vsub(m_old, m_new))
                            p0 = tla.simd.vexp(tla.simd.vsub(x0, m_new))
                            rsum = tla.simd.vdupv(tla.simd.vcadd(p0))
                            l_new = tla.simd.vadd(tla.simd.vmul(l_old, alpha), rsum)
                            tla.simd.vsts(m_ub[row, 0], m_new, dist='NORM_B32')
                            tla.simd.vsts(l_ub[row, 0], l_new, dist='NORM_B32')
                            tla.simd.vsts(alpha_ub[row, 0], alpha, dist='NORM_B32')
                            p0_dt = tla.simd.vcvt(p0, DT, round=tla.simd.ROUND.A)
                            pk0, _u = tla.simd.vdintlv(p0_dt, p0_dt)
                            # For BN=64 (4 blocks of 16), vdintlv(p0, p0) puts p0[0..63] in low half!
                            # Wait: vdintlv takes two 64-elem b16 (half-regs) -> one 128-elem b16 reg!
                            # Let's check vsstb stride: 4 blocks * 16 elems = 64 elems!
                            # Actually for BN=64, 4 blocks of 16: let's store 4 blocks via vsstb?
                            # Wait: vsstb writes 8 blocks of 16 (128 elems)! So BN=128 is exact for 1 vsstb!
                            # For BN=64, let's check if BN=128 works even better!
                            tla.simd.vsstb(pk0, prob[0, row * 16], PSTRIDE)
                        else:
                            # BN_ == 128 (8 blocks of 16 -> exact 1 vdintlv + 1 vsstb!)
                            x0 = tla.simd.vmul(tla.simd.vlds(sc[row, 0]), scale_v)
                            x1 = tla.simd.vmul(tla.simd.vlds(sc[row, 64]), scale_v)
                            rmax = tla.simd.vdupv(tla.simd.vcmax(tla.simd.vmax(x0, x1)))
                            m_new = tla.simd.vmax(m_old, rmax)
                            alpha = tla.simd.vexp(tla.simd.vsub(m_old, m_new))
                            p0 = tla.simd.vexp(tla.simd.vsub(x0, m_new))
                            p1 = tla.simd.vexp(tla.simd.vsub(x1, m_new))
                            rsum = tla.simd.vdupv(tla.simd.vcadd(tla.simd.vadd(p0, p1)))
                            l_new = tla.simd.vadd(tla.simd.vmul(l_old, alpha), rsum)
                            tla.simd.vsts(m_ub[row, 0], m_new, dist='NORM_B32')
                            tla.simd.vsts(l_ub[row, 0], l_new, dist='NORM_B32')
                            tla.simd.vsts(alpha_ub[row, 0], alpha, dist='NORM_B32')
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

            # ---- Stage 2 (cube): PV = P @ K_nope (REUSES kn_l1!) ----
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

            # ---- Stage 3 (vector): acc = acc * alpha + pvub ----
            with tla.scope.vector().task("acc", stage=3):
                with tla.scope.simd():
                    for row in tl.range(VM_):
                        alpha = tla.simd.vlds(alpha_ub[row, 0])
                        for col in tl.static_range(DN_ // 64):
                            a_cur = tla.simd.vlds(acc_ub[row, col * 64])
                            pv_cur = tla.simd.vlds(pvub[row, col * 64])
                            a_nxt = tla.simd.vadd(tla.simd.vmul(a_cur, alpha), pv_cur)
                            tla.simd.vsts(acc_ub[row, col * 64], a_nxt, dist='NORM_B32')

        # ---- Epilogue: normalize and store ----
        with tla.scope.vector():
            sub_o = tla.sub_block_id()
            if NSPLIT_ == 1:
                with tla.scope.simd():
                    one = tla.simd.vdup(1.0, tl.float32)
                    for row in tl.range(VM_):
                        inv = tla.simd.vdiv(one, tla.simd.vlds(l_ub[row, 0]))
                        for col in tl.static_range(DN_ // 128):
                            o0 = tla.simd.vmul(tla.simd.vlds(acc_ub[row, col * 128]), inv)
                            o1 = tla.simd.vmul(tla.simd.vlds(acc_ub[row, col * 128 + 64]), inv)
                            pk, _u = tla.simd.vdintlv(
                                tla.simd.vcvt(o0, DT, round=tla.simd.ROUND.A),
                                tla.simd.vcvt(o1, DT, round=tla.simd.ROUND.A),
                            )
                            tla.simd.vsts(out_ub[row, col * 128], pk, dist='NORM_B16')
                o_off = (q_row + sub_o.to(tl.int32) * VM_) * DN_
                tla.store_ub_to_gm(out_ub, tla.view(OUT + o_off, (VM_, DN_), strides=(DN_, 1)))
            else:
                p_row = (bi * NSPLIT_ + pid_s) * M_RT + pid_m * BM_ + sub_o.to(tl.int32) * VM_
                tla.store_ub_to_gm(acc_ub, tla.view(PO + p_row * DN_, (VM_, DN_), strides=(DN_, 1)))
                # Store m_ub[:, 0] and l_ub[:, 0] -> extract first element of each row into compact buffer
                m_vec = tla.alloc((VM_,), tl.float32, space="ub")
                l_vec = tla.alloc((VM_,), tl.float32, space="ub")
                for row in tl.static_range(VM_):
                    # Copy 1 element from m_ub[row, 0] -> m_vec[row]
                    pass
                # Simpler: store m_ub (VM_, 64) stride 64? Or just have PO/PM/PL store (VM_, 64) or reduce!
                tla.store_ub_to_gm(m_ub, tla.view(PM + p_row * 64, (VM_, 64), strides=(64, 1)))
                tla.store_ub_to_gm(l_ub, tla.view(PL + p_row * 64, (VM_, 64), strides=(64, 1)))


@triton.jit
def _tla_skv_reduce(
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
        m_s = tl.load(pm_ptr + p_row * 64, mask=r_valid, other=-1.0e30)
        l_s = tl.load(pl_ptr + p_row * 64, mask=r_valid, other=0.0)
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


def run_tla(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, BM, BN, NSPLIT, BR=8):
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
        _mla_tla_pipe_v1[(grid,)](
            qn2, qr2, kn2, kr2, out,
            M, B, SKV, DN, DR, scale, dt, BM, BN, grid, 1,
            dummy, dummy, dummy, **_OPTIONS,
        )
    else:
        po = torch.empty((B, NSPLIT, M, DN), dtype=torch.float32, device=qn.device)
        pm = torch.empty((B, NSPLIT, M, 64), dtype=torch.float32, device=qn.device)
        pl = torch.empty((B, NSPLIT, M, 64), dtype=torch.float32, device=qn.device)
        _mla_tla_pipe_v1[(grid,)](
            qn2, qr2, kn2, kr2, out,
            M, B, SKV, DN, DR, scale, dt, BM, BN, grid, NSPLIT,
            po, pm, pl, **_OPTIONS,
        )
        _tla_skv_reduce[(triton.cdiv(M, BR), B)](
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
    for BM, BN, NSPLIT in cfgs:
        label = f"tla BM{BM} BN{BN} S={NSPLIT}"
        try:
            o = run_tla(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, BM, BN, NSPLIT).float()
            torch.npu.synchronize()
        except Exception as e:
            msg = str(e)
            lines = [ln for ln in msg.splitlines() if "error:" in ln or "Error" in ln or "assert" in ln.lower()]
            brief = lines[0][:140] if lines else msg.splitlines()[-1][:140]
            print(f"  [{label:<22}] FAILED: {type(e).__name__}: {brief}")
            continue
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        bad = int(((o - ref).abs() > tol * ref.abs().clamp_min(1e-2)).sum())
        nf = int((~torch.isfinite(o)).sum())
        cos = float(torch.nn.functional.cosine_similarity(torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
        rows = profile_one(lambda BM=BM, BN=BN, NSPLIT=NSPLIT: run_tla(qn, qr, kn, kr, B, S, NQ, SKV, DN, DR, scale, BM, BN, NSPLIT), iters=12)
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
        print(f"  [{label:<22}] {total:7.2f} us | cos={cos:.7f} bad={bad:<3} nf={nf} | {' + '.join(parts)}")


if __name__ == "__main__":
    bench_tla(2, [(32, 128, 1), (32, 128, 7), (32, 128, 14), (64, 128, 1), (64, 128, 14)])
    bench_tla(7, [(32, 128, 1), (64, 128, 1)])
    bench_tla(20, [(32, 128, 1), (32, 128, 4), (64, 128, 1), (64, 128, 4)])
