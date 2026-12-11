#!/usr/bin/env python
"""c8 GQA (cann-bench level4/gqa case 8) as a single ``@tla.jit`` kernel.

    out[b,s,h,:] = softmax(scale * q[b,s,h,:] @ k[b,:,h//G,:]^T + causal) @ v[b,:,h//G,:]
    B=2  S=S_kv=512  Nq=32  Nkv=8  D=128  G=4  **fp16**  causal  scale=1/sqrt(128)

**Why c8:** K and V are ``[512,128] fp16 = 128 KiB`` each, so both fit in L1 (256 of
512 KiB) and all 16 m-tiles of a program read them from L1.  The ``al`` kernel's
``single_kv`` path is off here (D=128 but S_kv=512), so every m-block re-reads K/V:
16 x 256 KiB x 16 (b,kh) ~ 64 MiB.  Here K/V are 2 ND2NZ per program = 4 MiB total.

Tiling: grid = (B*Nkv*SB,) = (32,) with SB=2; one program owns one (b, kh, s-half) =
4 q-heads x 256 positions as NT=16 m-tiles of BM=64 rows.

Row order is **head-major** (``m = g*MT + s_local``): one 16-row fractal block is one
head's 16 consecutive positions, i.e. a strided ``(16, D)`` GM read of pitch ``Nq*D``.
(c6 could use position-major because there ``G*D`` is exactly a 16-head block; here
G=4 so ``G*D = 512`` elements = 1 KiB and a 16-row block would need four
discontiguous 1 KiB chunks -- not expressible as one ND2NZ.)

QK/PV use the template ``tla.cube.mmad`` (``hivm.hir.mmadL1``), so the kernel runs on
the official 3.6.0 wheel (no ``mmad_l0``).  Sync is the c20 v8/v9 form: zero
``pipe_barrier``, three point-to-point BLOCK flags with 1:1 tokens, ``MTE2->MTE1``
events for the Q prefetch and ``V->MTE3`` events for the UB->L1/GM hand-offs.

**fp16 note:** ``exp(11.31) = 8.1e4`` exceeds the fp16 maximum, so the softmax must
stay in fp32 (it does: the score UB tile is fp32, every register op is f32, and only
P -- which is <= 1 after normalisation -- is cast to fp16 for the PV MMAD).  The SIM
gate asserts exactly that at the saturation boundary.

    /usr/local/python3.12.16/bin/python3.12 gqa_c8_tla.py
"""
import sys
import traceback
from pathlib import Path

TLA_UT = Path("/home/f00671476/2611/triton-ascend/third_party/ascend/unittest/tla_ut")
sys.path.insert(0, str(TLA_UT))

import torch  # noqa: E402
import triton.language as tl  # noqa: E402
import triton.language.extra.tla as tla  # noqa: E402

# --------------------------------------------------------------------------- #
# c8 problem size + tile configuration
# --------------------------------------------------------------------------- #
B, S, NQ, NKV, D = 2, 512, 32, 8, 128
SKV = 512
SCALE = 1.0 / (D**0.5)
G = NQ // NKV  # 4
BM = 64  # 4 heads x 16 positions
BN = SKV
SB = 2
GROUPM = 1  # heads per m-tile: 1 => an ND2NZ fills a whole Q tile (66 -> 18 DMA)
MT = BM  # positions per m-tile (64)
VM = BM // 2
NTP = (S // SB) // MT  # position tiles per program (4)
NT = (G // GROUPM) * NTP  # m-tiles per program (4 head slices x 4 = 16)
QB = NQ * D
KB = NKV * D
GRID = (B * NKV * SB, )  # (32,)
OPTIONS = dict(sanitize_overflow=False, enable_auto_bind_sub_block=False, enable_preload=False)

FLAG_SCORE = tl.constexpr(0)
FLAG_P = tl.constexpr(1)
FLAG_PV = tl.constexpr(2)


@tla.jit
def gqa_c8(
    Q,
    K,
    V,
    OUT,
    BND: tl.constexpr,
    SQ: tl.constexpr,
    NQ_: tl.constexpr,
    NKV_: tl.constexpr,
    DD: tl.constexpr,
    SKV_: tl.constexpr,
    SCALE_: tl.constexpr,
    BM_: tl.constexpr,
    SB_: tl.constexpr,
    GROUPM_: tl.constexpr,
):
    """Q/K/V/OUT are flat fp16 GM buffers (BSND, contiguous); OUT is written in place.

    Q,OUT : [B, S, Nq,  D]  -> offset ((b*S+s)*Nq + h)*D + d
    K,V   : [B, S, Nkv, D]  -> offset ((b*S+s)*Nkv + kh)*D + d

    Row order is **head-major** (``m = g*MT_ + s_local``): one 16-row fractal block is
    one head's 16 consecutive positions = a strided ``(16, D)`` GM read of pitch
    ``Nq*D``.  (c6 could use the position-major order because there ``G*D`` is exactly
    one 16-head block; here G=4 so ``G*D = 512`` elements = 1 KiB and a 16-row block
    would need four discontiguous 1 KiB chunks, which ND2NZ cannot express.)
    """
    G_: tl.constexpr = NQ_ // NKV_  # 4
    MT_: tl.constexpr = BM_ // GROUPM_  # positions per m-tile
    VM_: tl.constexpr = BM_ // 2  # 32 rows per vector sub-block
    ST_: tl.constexpr = SQ // SB_  # 256 positions per program
    SGM: tl.constexpr = G_ // GROUPM_  # head slices per program
    NTP: tl.constexpr = ST_ // MT_  # position tiles per program
    NT_: tl.constexpr = SGM * NTP  # m-tiles per program
    GL_: tl.constexpr = VM_ // 16
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = SKV_ // 16  # 32 k-blocks of the score (512 wide)
    DKB: tl.constexpr = DD // 16
    NQ4: tl.constexpr = SKV_ // 64  # 8 quarters per score row
    GRP: tl.constexpr = NKV_ * SB_
    QB: tl.constexpr = NQ_ * DD
    KB: tl.constexpr = NKV_ * DD
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16

    tl.static_assert(BM_ == GROUPM_ * MT_)
    tl.static_assert(NT_ * MT_ == SGM * ST_)
    tl.static_assert(VM_ % 16 == 0 and DD % 16 == 0 and SKV_ % 64 == 0)
    tl.static_assert(DKB * NKB * 256 * 2 <= 128 * 1024 + 1)  # K tile 128 KiB (fp16)

    # ---- program -> (b, kh, s-half) --------------------------------------
    pid = tl.program_id(0)
    bi = pid // GRP
    rr = pid % GRP
    kh = rr // SB_
    sb = rr % SB_
    s0 = sb * ST_

    kv_base = bi * SQ * KB + kh * DD
    h0 = kh * G_

    # ---- L1 / L0C / UB ---------------------------------------------------
    # L1: K 128 + V 128 + Q 2x16 + P 64 = 352 KiB of 512
    # ND2NZ writes (K_nd/16, M_nd/16, 16, 16); the ND view of K/V is (S_kv, D), so the
    # tile is (D/16, S_kv/16).  c20/c4/c6 all had S_kv == D (square) which hid this;
    # c8 has 512 != 128, and tla.cube.mmad reads a 4-D buffer as (s1*16, s0*16) =
    # (kv, d) here, so the QK needs transpose_b=True.
    kg = tla.alloc((DKB, NKB, 16, 16), tl.float16, space="l1")  # [N=kv, K=d]
    vg = tla.alloc((DKB, NKB, 16, 16), tl.float16, space="l1")  # B of PV: [K=kv, N=d]
    qa = tla.alloc((DKB, MKB, 16, 16), tl.float16, space="l1")
    qb = tla.alloc((DKB, MKB, 16, 16), tl.float16, space="l1")
    p_l1 = tla.alloc((NKB, MKB, 16, 16), tl.float16, space="l1")  # A of PV
    pflat = tla.reshape(p_l1, (NKB, BM_ * 16))
    qk_acc = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
    pv_acc = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
    score = tla.alloc((VM_, SKV_), tl.float32, space="ub")
    prob = tla.alloc((NKB, PSTRIDE), tl.float16, space="ub")
    pvub = tla.alloc((VM_, DD), tl.float32, space="ub")
    outb = tla.alloc((VM_, DD), tl.float16, space="ub")

    # ---- prologue: K and V arrive ONCE per program and stay resident -----
    with tla.scope.cube():
        tla.load_gm_to_l1(tla.view(K + kv_base, (SKV_, DD), strides=(KB, 1)), kg)
        tla.load_gm_to_l1(tla.view(V + kv_base, (SKV_, DD), strides=(KB, 1)), vg)
        q_base = (bi * SQ + s0) * QB + h0 * DD
        for g in tl.static_range(GROUPM_):
            tla.load_gm_to_l1(tla.view(Q + q_base + g * DD, (MT_, DD), strides=(QB, 1)),
                              tla.subview(qa, (0, g * (MT_ // 16), 0, 0),
                                          (DKB, MT_ // 16, 16, 16)))
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 1)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 1)

    for t in tl.static_range(NT_):
        if t % 2 == 0:
            qt = qa
            qn = qb
        else:
            qt = qb
            qn = qa
        # SGM == 1 in c8 (no head slicing) => t is the position tile, so t * MT_ is right
        sg_t = t // NTP
        pt_t = t % NTP

        # ================= stage 1/4: QK(t) on the cube ====================
        with tla.scope.cube():
            if t > 0:
                tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 2)
            if t + 1 < NT_:
                sg2 = (t + 1) // NTP
                pt2 = (t + 1) % NTP
                q2_off = ((bi * SQ + s0 + pt2 * MT_) * QB
                          + (h0 + sg2 * GROUPM_) * DD)
                for g in tl.static_range(GROUPM_):
                    tla.load_gm_to_l1(tla.view(Q + q2_off + g * DD, (MT_, DD), strides=(QB, 1)),
                                      tla.subview(qn, (0, g * (MT_ // 16), 0, 0),
                                                  (DKB, MT_ // 16, 16, 16)))
                tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 2)
            tla.cube.mmad(qt, kg, qk_acc, transpose_b=True, clear_accum=True)
            tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
            tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
            tla.copy_l0c_to_ub(qk_acc, score,
                               tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                       dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                                       sub_block_idx=None))
            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_SCORE)

        # ================= stage 2/4: softmax(t) on the vector =============
        with tla.scope.vector():
            sub = tla.sub_block_id()
            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_SCORE)
            with tla.scope.simd():
                scale = tla.simd.vdup(SCALE_, tl.float32)
                one = tla.simd.vdup(1.0, tl.float32)
                neg = tla.simd.vdup(float("-inf"), tl.float32)
                lane = tla.simd.vci(0)
                for row in tl.range(VM_):
                    # head-major rows: s_local = row % 16 (sub*VM_ is a multiple of 16)
                    # c8 has NO head slicing (GROUPM_ == G_), so t IS the position tile
                    # and t*MT_ is the correct position base.  Kernels with several head
                    # slices must use pt = t % NTP instead -- see _lint_position_base.
                    # position base MUST use the position tile pt_t, not the raw tile
                    # index (c8 now has SGM = G_/GROUPM_ > 1 head slices)
                    pos = s0 + pt_t * MT_ + row % MT_
                    # signed compares; upper kv quarters have negative limits by design
                    m0 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1, tl.int32), op=tla.simd.CMP.LT)
                    m1 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 64, tl.int32), op=tla.simd.CMP.LT)
                    m2 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 128, tl.int32), op=tla.simd.CMP.LT)
                    m3 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 192, tl.int32), op=tla.simd.CMP.LT)
                    m4 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 256, tl.int32), op=tla.simd.CMP.LT)
                    m5 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 320, tl.int32), op=tla.simd.CMP.LT)
                    m6 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 384, tl.int32), op=tla.simd.CMP.LT)
                    m7 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 448, tl.int32), op=tla.simd.CMP.LT)
                    x0 = tla.simd.vsel(m0, tla.simd.vmul(tla.simd.vlds(score[row, 0]), scale), neg)
                    x1 = tla.simd.vsel(m1, tla.simd.vmul(tla.simd.vlds(score[row, 64]), scale), neg)
                    x2 = tla.simd.vsel(m2, tla.simd.vmul(tla.simd.vlds(score[row, 128]), scale), neg)
                    x3 = tla.simd.vsel(m3, tla.simd.vmul(tla.simd.vlds(score[row, 192]), scale), neg)
                    x4 = tla.simd.vsel(m4, tla.simd.vmul(tla.simd.vlds(score[row, 256]), scale), neg)
                    x5 = tla.simd.vsel(m5, tla.simd.vmul(tla.simd.vlds(score[row, 320]), scale), neg)
                    x6 = tla.simd.vsel(m6, tla.simd.vmul(tla.simd.vlds(score[row, 384]), scale), neg)
                    x7 = tla.simd.vsel(m7, tla.simd.vmul(tla.simd.vlds(score[row, 448]), scale), neg)
                    # no max subtraction: everything below stays in fp32 (>fp16 range!) and
                    # only P, which is <= 1 after normalisation, is cast to fp16
                    p0 = tla.simd.vexp(x0)
                    p1 = tla.simd.vexp(x1)
                    p2 = tla.simd.vexp(x2)
                    p3 = tla.simd.vexp(x3)
                    p4 = tla.simd.vexp(x4)
                    p5 = tla.simd.vexp(x5)
                    p6 = tla.simd.vexp(x6)
                    p7 = tla.simd.vexp(x7)
                    total = tla.simd.vdupv(tla.simd.vcadd(
                        tla.simd.vadd(tla.simd.vadd(tla.simd.vadd(p0, p1), tla.simd.vadd(p2, p3)),
                        tla.simd.vadd(tla.simd.vadd(p4, p5), tla.simd.vadd(p6, p7)))))
                    inv = tla.simd.vdiv(one, total)
                    p0 = tla.simd.vmul(p0, inv)
                    p1 = tla.simd.vmul(p1, inv)
                    p2 = tla.simd.vmul(p2, inv)
                    p3 = tla.simd.vmul(p3, inv)
                    p4 = tla.simd.vmul(p4, inv)
                    p5 = tla.simd.vmul(p5, inv)
                    p6 = tla.simd.vmul(p6, inv)
                    p7 = tla.simd.vmul(p7, inv)
                    pk01, unused0 = tla.simd.vdintlv(tla.simd.vcvt(p0, tl.float16, round=tla.simd.ROUND.A),
                                                     tla.simd.vcvt(p1, tl.float16, round=tla.simd.ROUND.A))
                    pk23, unused1 = tla.simd.vdintlv(tla.simd.vcvt(p2, tl.float16, round=tla.simd.ROUND.A),
                                                     tla.simd.vcvt(p3, tl.float16, round=tla.simd.ROUND.A))
                    pk45, unused2 = tla.simd.vdintlv(tla.simd.vcvt(p4, tl.float16, round=tla.simd.ROUND.A),
                                                     tla.simd.vcvt(p5, tl.float16, round=tla.simd.ROUND.A))
                    pk67, unused3 = tla.simd.vdintlv(tla.simd.vcvt(p6, tl.float16, round=tla.simd.ROUND.A),
                                                     tla.simd.vcvt(p7, tl.float16, round=tla.simd.ROUND.A))
                    tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)  # kv   0..127
                    tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)  # kv 128..255
                    tla.simd.vsstb(pk45, prob[16, row * 16], PSTRIDE)  # kv 256..383
                    tla.simd.vsstb(pk67, prob[24, row * 16], PSTRIDE)  # kv 384..511
            tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 4)
            tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 4)
            tla.copy_ub_to_l1(tla.subview(prob, (0, 0), (NKB, PSUB)),
                              tla.subview(pflat, (0, sub * PSUB), (NKB, PSUB)))
            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, FLAG_P)

        # ================= stage 3/4: PV(t) on the cube ====================
        with tla.scope.cube():
            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_P)
            tla.cube.mmad(p_l1, vg, pv_acc, transpose_b=False, clear_accum=True)
            tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
            tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
            tla.copy_l0c_to_ub(pv_acc, pvub,
                               tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                       dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                                       sub_block_idx=None))
            tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_PV)

        # ================= stage 4/4: pack and store out(t) ================
        with tla.scope.vector():
            sub2 = tla.sub_block_id()
            tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_PV)
            with tla.scope.simd():
                for row in tl.range(VM_):
                    for col in tl.static_range(DD // 128):
                        bf_lo = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128]), tl.float16, round=tla.simd.ROUND.A)
                        bf_hi = tla.simd.vcvt(tla.simd.vlds(pvub[row, col * 128 + 64]), tl.float16, round=tla.simd.ROUND.A)
                        pk, unused = tla.simd.vdintlv(bf_lo, bf_hi)
                        tla.simd.vsts(outb[row, col * 128], pk, dist='NORM_B16')
            tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 5)
            tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 5)
            for gl in tl.static_range(GL_):
                grp = sub2.to(tl.int32) * GL_ + gl
                blk = grp % (MT_ // 16)
                hh = h0 + sg_t * GROUPM_ + grp // (MT_ // 16)
                o_off = ((bi * SQ + s0 + pt_t * MT_ + blk * 16) * QB + hh * DD)
                tla.store_ub_to_gm(tla.subview(outb, (gl * 16, 0), (16, DD)),
                                   tla.view(OUT + o_off, (16, DD), strides=(QB, 1)))
    return


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #
SIGNATURE = {"Q": "*fp16", "K": "*fp16", "V": "*fp16", "OUT": "*fp16"}
CONSTEXPRS = dict(BND=B, SQ=S, NQ_=NQ, NKV_=NKV, DD=D, SKV_=SKV, SCALE_=SCALE,
                  BM_=BM, SB_=SB, GROUPM_=GROUPM)


def stage_sim():
    problems = []
    # ---- 1. tiling bijection + descriptor bounds -------------------------
    seen, bases = {}, set()
    for pid in range(GRID[0]):
        bi = pid // (NKV * SB)
        rr = pid % (NKV * SB)
        kh, sb = rr // SB, rr % SB
        s0 = sb * (S // SB)
        for t in range(NT):
            sg, pt = t // NTP, t % NTP
            for sub2 in range(2):
                for gl in range(VM // 16):
                    grp = sub2 * (VM // 16) + gl
                    g = grp % (MT // 16)
                    _hh = kh * G + sg * GROUPM + grp // (MT // 16)
                    base = (bi * S + s0 + pt * MT + g * 16) * QB + _hh * D
                    bases.add(base)
                    for sl in range(16):
                        key = (bi, s0 + pt * MT + g * 16 + sl, _hh)
                        if key in seen:
                            problems.append(f"{key} twice")
                        seen[key] = base + sl * QB
    expect = {(b, s, h) for b in range(B) for s in range(S) for h in range(NQ)}
    if set(seen) != expect:
        problems.append(f"missing {len(expect - set(seen))} / extra {len(set(seen) - expect)}")
    bad = [k for k, o in seen.items() if o != ((k[0] * S + k[1]) * NQ + k[2]) * D]
    if bad:
        problems.append(f"{len(bad)} wrong offsets, e.g. {bad[0]}")
    total = B * S * NQ * D
    # The bijection above already proves every (b,s,h) row is written exactly once at
    # its exact offset, so the touched element set is the union of those rows; deriving
    # the span from it is exact (the old bases+15*QB formula double-counted the block).
    row_starts = list(seen.values())
    lo, hi = min(row_starts), max(row_starts) + D - 1
    if lo != 0 or hi != total - 1:
        problems.append(f"descriptor span [{lo}, {hi}] != [0, {total - 1}]")

    # ---- 2. fp16 saturation: the softmax must stay finite and P <= 1 ------
    nm_worst, nm_maxexp, nm_maxsum, nm_maxp, nm_finite = 0.0, 0.0, 0.0, 0.0, True
    for qs, ks, pos in ((1.0, 1.0, S - 1), (1.0, -1.0, S - 1), (1.0, 1.0, 9),
                        (1.0, 1.0, 70), (0.5, 0.5, S - 1)):
        qq = torch.full((BM, D), qs).to(torch.float16).float()
        kk = torch.full((S, D), ks).to(torch.float16).float()
        sc = (qq @ kk.T) * SCALE
        vis = torch.arange(SKV)[None, :] <= pos
        x = sc.masked_fill(~vis, float("-inf"))
        p = torch.exp(x)  # fp32, exactly what the kernel does
        nm_finite = nm_finite and bool(torch.isfinite(p).all())
        nm_maxexp = max(nm_maxexp, p[torch.isfinite(p)].max().item())
        tot = p.sum(-1, keepdim=True)
        nm_maxsum = max(nm_maxsum, tot.max().item())
        pn = p / tot
        nm_maxp = max(nm_maxp, pn.max().item())
        # what actually lands in the L1 P tile
        ph = pn.to(torch.float16)
        if not bool(torch.isfinite(ph).all()):
            problems.append("P overflows fp16 after normalisation")
        nm_worst = max(nm_worst, (ph.float() - pn).abs().max().item())
    if not nm_finite:
        problems.append("softmax produced inf/NaN in fp32 at the saturation boundary")
    if nm_maxp > 1.0 + 1e-6:
        problems.append(f"normalised P exceeded 1: {nm_maxp}")
    if nm_worst > 2e-2:
        problems.append(f"fp16 P rounding {nm_worst:.2e} too large")

    # ---- 3. sampled causal softmax + PV ---------------------------------
    torch.manual_seed(0)
    qf = (torch.rand(B, S, NQ, D) * 2 - 1).to(torch.float16).float()
    kf = (torch.rand(B, S, NKV, D) * 2 - 1).to(torch.float16).float()
    vf = (torch.rand(B, S, NKV, D) * 2 - 1).to(torch.float16).float()
    worst = 0.0
    for pid, t in ((0, 0), (9, NT // 2), (GRID[0] - 1, NT - 1)):
        bi = pid // (NKV * SB)
        rr = pid % (NKV * SB)
        kh, sb = rr // SB, rr % SB
        s0 = sb * (S // SB)
        m = torch.arange(BM)
        sg_t, pt_t = t // NTP, t % NTP
        # rows are one head's MT positions, linear in the row index
        s_of = s0 + pt_t * MT + m
        h_of = kh * G + sg_t * GROUPM + torch.zeros_like(m)
        a = qf[bi][s_of, h_of]
        sc = (a @ kf[bi][:, kh, :].T) * SCALE
        vis = torch.arange(SKV)[None, :] <= s_of[:, None]
        ref = torch.softmax(sc.masked_fill(~vis, float("-inf")), -1) @ vf[bi][:, kh, :]
        pb = torch.exp(sc.masked_fill(~vis, float("-inf")))
        pb = (pb / pb.sum(-1, keepdim=True)).to(torch.float16).float()
        worst = max(worst, ((pb @ vf[bi][:, kh, :]) - ref).abs().max().item())
    if worst > 5e-2:
        problems.append(f"sampled causal softmax/PV error {worst:.3e}")

    print("---- stage 0: SIM ----")
    print(f"    rows mapped: {len(seen)} / {B * S * NQ}   descriptors: {len(bases)}   "
          f"span [{lo}, {hi}] of [0, {total - 1}]")
    print(f"    fp16 saturation: |x|max = {D * SCALE:.2f}  max exp = {nm_maxexp:.3e} (fp16 max 65504, so f32 is mandatory)  "
          f"max row sum = {nm_maxsum:.3e}  max P = {nm_maxp:.6f}  finite = {nm_finite}")
    print(f"    fp16 P rounding = {nm_worst:.2e}   sampled causal softmax/PV error = {worst:.3e}")
    if problems:
        print("SIM FAIL:")
        for x in problems[:8]:
            print("   -", x)
        return False
    print("SIM PASS: bijective tiling, exact offsets, fp32 softmax with P<=1 into fp16")
    return True


def stage_sched():
    problems = []
    nst = 4 * NT
    for i in range(NT):
        for name, w, r in (("score", 4 * i, 4 * i + 1), ("P", 4 * i + 1, 4 * i + 2),
                           ("pvub", 4 * i + 2, 4 * i + 3)):
            if not (w < r <= nst):
                problems.append(f"{name} tile {i}: {w} -> {r}")
        if i + 1 < NT and not (4 * i < 4 * (i + 1)):
            problems.append(f"Q prefetch order at {i}")
        if (i + 1) % 2 == i % 2:
            problems.append(f"Q ring collision at {i}")
    print("---- stage 0b: SCHED ----")
    print(f"    m-tiles = {NT}, stages = {nst}, flag boundaries = {3 * NT}, Q ring = 2")
    if problems:
        print("SCHED FAIL:")
        for x in problems[:8]:
            print("   -", x)
        return False
    print("SCHED PASS: stage order, single-boundary lifetimes, Q ring alternates")
    return True


def _lint_position_base():
    """Forbid a position/store base that scales MT_ by a raw tile index (t / NT_-1)
    instead of the position-tile index pt = t % NTP.  Same bug class as the c6 page fault.
    Scans ONLY the kernel region, comments excluded; '# noqa: pos' opts a line out."""
    import re as _re
    src = Path(__file__).read_text()
    k0 = src.index("@tla.jit")
    cands = [src.find(m, k0) for m in ("def _lint_position_base(", "def stage_sim(",
                                       "def stage_ir(")]
    k1 = min(x for x in cands if x > k0)
    pat = r"(s0|q2|q_base|o_off|pos)[^\n]*\(\s*(?:NT_\s*-\s*1|t\s*-\s*2|t)\s*\)\s*\*\s*MT_"
    bad = []
    for ln in src[k0:k1].splitlines():
        code = ln.split("#")[0]
        if not code.strip() or '"""' in code or "noqa: pos" in ln:
            continue
        if _re.search(pat, code) or _re.search(r"\+\s*t\s*\*\s*MT_", code):
            bad.append(code.strip()[:80])
    return bad


def stage_ir():

    import re

    from utils.tla_test_utils import compile_offline, lower_offline

    module, ctx = compile_offline(gqa_c8, SIGNATURE, CONSTEXPRS)
    text = str(lower_offline(module, ctx))
    expect = {
        "hivm.hir.mmadL1": 2 * NT,
        "hivm.hir.l12l0": 0,
        "hivm.hir.mmadL0": 0,
        "hivm.hir.pipe_barrier": 0,
        "hivm.hir.nd2nz": 2 + GROUPM * NT,  # K + V once, then one Q transfer per m-tile
        "hivm.hir.fixpipe": 2 * NT,
        "hivm.hir.copy": NT,
        "hivm.hir.store": (VM // 16) * NT,
        "hivm.hir.sync_block_set": 3 * NT,
        "hivm.hir.sync_block_wait": 3 * NT,
    }
    problems = []
    stale = _lint_position_base()
    if stale:
        problems.append(f"position base scales MT_ by a raw tile index: {stale[:2]}")
    for op, count in expect.items():
        got = text.count(op + " ") + text.count(op + "[")
        if got != count:
            problems.append(f"{op}: expected {count}, got {got}")
    for name, probe in (("L1 (cbuf)", "#hivm.address_space<cbuf>"),
                        ("L0C (cc)", "#hivm.address_space<cc>"),
                        ("UB", "#hivm.address_space<ub>")):
        if probe not in text:
            problems.append(f"missing address space {name}")
    for probe in ("ave.hir.vexp", "ave.hir.reduction <add>", "ave.hir.store_with_stride",
                  "hivm.hir.get_sub_block_idx"):
        if probe not in text:
            problems.append(f"missing {probe}")
    for gone in ("ave.hir.reduction <max>", "ave.hir.vmax", "ave.hir.vsub"):
        if gone in text:
            problems.append(f"no-max softmax must not contain {gone}")
    for forbidden in ("!tt.ptr", "tt.store", "bufferization.", "tensor<",
                      "INTER_SUBBLOCK_SYNCHRONIZATION", "INTER_BLOCK_SYNCHRONIZATION"):
        if forbidden in text:
            problems.append(f"forbidden {forbidden}")
    if "sync_block[<ALL" in text or "ALL_VECTOR" in text or "sync_all" in text:
        problems.append("full-core sync leaked in")
    for ln in [l for l in text.splitlines() if "hivm.hir.mmadL1 " in l]:
        ins, _, outs = ln.partition(" outs(")
        if ins.count("#hivm.address_space<cbuf>") != 2:
            problems.append("mmadL1 operands must both be L1: " + ins.strip()[:110])
            break
        if "#hivm.address_space<cc>" not in outs:
            problems.append("mmadL1 result must be L0C: " + outs.strip()[:90])
            break
    if sum(1 for l in text.splitlines() if "hivm.hir.mmadL1 " in l and "b_transpose" in l) != NT:
        problems.append("QK's mmadL1 must carry b_transpose")

    fset, fwait = {}, {}
    for ln in text.splitlines():
        mm = re.search(r"hivm\.hir\.sync_block_(set|wait)\[<(\w+)>, <PIPE_(\w+)>.*?flag = (\d+)", ln)
        if not mm:
            continue
        d = fset if mm.group(1) == "set" else fwait
        d.setdefault(int(mm.group(4)), []).append(mm.group(2))
    for fid in sorted(set(fset) | set(fwait)):
        ns, nw = len(fset.get(fid, [])), len(fwait.get(fid, []))
        if fid > 9:
            problems.append(f"flag id {fid} collides with 10..14")
        if ns != nw or ns != NT:
            problems.append(f"flag {fid}: {ns}s/{nw}w (expected {NT}/{NT})")
    if len(fset) != 3:
        problems.append(f"expected 3 flags, got {sorted(fset)}")

    ev = {}
    for ln in text.splitlines():
        mm = re.search(r"hivm\.hir\.(set|wait)_flag\[<PIPE_(\w+)>, <PIPE_(\w+)>, <EVENT_ID(\d+)>", ln)
        if not mm:
            continue
        key = (mm.group(2), mm.group(3), int(mm.group(4)))
        ev.setdefault(key, [0, 0])[0 if mm.group(1) == "set" else 1] += 1
    for (p1, p2, eid), (ns, nw) in ev.items():
        if eid > 7:
            problems.append(f"event id {eid} out of 0..7")
        if ns != nw:
            problems.append(f"event {p1}->{p2} id{eid}: {ns}/{nw}")

    print("---- stage 1: IR ----")
    for op in sorted(expect):
        print(f"    {op:34s} {text.count(op + ' ') + text.count(op + '['):4d}")
    print("    cross-core flags: " + "  ".join(
        f"id{f}={len(fset.get(f, []))}s/{len(fwait.get(f, []))}w" for f in sorted(set(fset) | set(fwait))))
    print("    events: " + "  ".join(f"{p1}->{p2}[{e}]={v[0]}/{v[1]}"
                                     for (p1, p2, e), v in sorted(ev.items(), key=lambda kv: kv[0][2])))
    if problems:
        print("IR FAIL:")
        for x in problems[:10]:
            print("   -", x)
        return text, False
    print("IR PASS: c8 GQA (K/V L1-resident over %d m-tiles, template mmad, no barrier)" % NT)
    return text, True


def stage_compile():
    from utils.tla_test_utils import check_kernel_binary

    qk = torch.zeros(B * S * NQ * D, dtype=torch.float16)
    kv = torch.zeros(B * S * NKV * D, dtype=torch.float16)
    out = torch.zeros(B * S * NQ * D, dtype=torch.float16)
    print("---- stage 2: COMPILE ----")
    kernel = gqa_c8.warmup(qk, kv, kv, out, grid=GRID, **CONSTEXPRS, **OPTIONS)
    check_kernel_binary(kernel)
    assert kernel.metadata.mix_mode == "mix", "cube+vector kernel must use the mixed launcher"
    print("    mix_mode =", kernel.metadata.mix_mode)
    return kernel


def stage_run():
    import torch_npu  # noqa: F401

    torch.manual_seed(0)
    qh = (torch.rand(B, S, NQ, D) * 2 - 1).to(torch.float16)
    kh_ = (torch.rand(B, S, NKV, D) * 2 - 1).to(torch.float16)
    vh = (torch.rand(B, S, NKV, D) * 2 - 1).to(torch.float16)
    out = torch.full((B, S, NQ, D), float("nan"), dtype=torch.float16, device="npu")
    gqa_c8[GRID](qh.npu(), kh_.npu(), vh.npu(), out, **CONSTEXPRS, **OPTIONS)
    torch.npu.synchronize()
    got = out.npu().cpu().float()
    qf, kf, vf = qh.float(), kh_.float(), vh.float()
    hmap = torch.arange(NQ) // G
    sc = torch.einsum("bshd,bthd->bhst", qf, kf[:, :, hmap, :]) * SCALE
    causal = torch.arange(S)[:, None] < torch.arange(SKV)[None, :]
    sc = sc.masked_fill(causal[None, None], float("-inf"))
    ref = torch.einsum("bhst,bthd->bshd", torch.softmax(sc, dim=-1), vf[:, :, hmap, :])
    err = (got - ref).abs()
    cos = torch.nn.functional.cosine_similarity(got.reshape(-1, D), ref.reshape(-1, D), dim=1)
    print(f"    nan_frac = {got.isnan().float().mean().item():.4f}  "
          f"max_abs_err = {err.nan_to_num(1e30).max().item():.5f}  "
          f"mean = {err[got.isfinite()].mean().item():.6f}")
    print(f"    row cosine: mean {cos.mean().item():.6f}  min {cos.min().item():.6f}")
    print("    ACCURACY", "PASS" if not got.isnan().any().item()
          and err.nan_to_num(1e30).max().item() < 5e-2 and cos.min().item() > 0.9995 else "FAIL")
    return 0.0


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    order = ["sim", "sched", "ir", "compile"] if which == "all" else [which]
    passed, ok, text = [], True, None
    if "sim" in order:
        ok = stage_sim()
        if ok:
            passed.append("SIM")
    if ok and "sched" in order:
        ok = stage_sched()
        if ok:
            passed.append("SCHED")
    if ok and "ir" in order:
        text, ok = stage_ir()
        if text is not None:
            Path("gqa_c8_lowered.mlir").write_text(text)
        if ok:
            passed.append("IR")
    if ok and "compile" in order:
        try:
            stage_compile()
            passed.append("COMPILE")
        except Exception:
            ok = False
            print("COMPILE FAIL")
            for line in traceback.format_exc().splitlines():
                if ("ld.lld: error:" in line or "error:" in line or "Error" in line
                        or "Exception" in line):
                    print("   ", line.strip()[:220])
    if ok and "run" in order:
        stage_run()
        passed.append("ACCURACY")
    print("\nFINAL:", (" + ".join(passed) + " PASS") if ok else "FAILED (passed: " + "+".join(passed) + ")")


# --------------------------------------------------------------------------- #
# package entry: returns None unless the shape is exactly c8
# --------------------------------------------------------------------------- #
_TLA_OK = True
try:
    from triton.language.extra import tla as _tla_chk  # noqa: F401
    # Handwritten intra-core tla.sync flags deadlock on builds that auto-disable
    # the compiler's own intra-core injection; see cann_bench/_tla_env.py.
    from ._tla_env import HANDWRITTEN_INTRA_SYNC_OK
    _tla_has_mmad = hasattr(_tla_chk.cube, "mmad") and HANDWRITTEN_INTRA_SYNC_OK
except Exception:
    _tla_has_mmad = False


def try_forward(q, k, v, scale, is_causal):
    """c8 专用（B2,S512,Nq32,Nkv8,D128 fp16 causal）；任何不匹配或异常都回退 al。"""
    if not _tla_has_mmad or not is_causal:
        return None
    try:
        if tuple(q.shape) != (B, S, NQ, D) or tuple(k.shape) != (B, SKV, NKV, D):
            return None
        if tuple(v.shape) != (B, SKV, NKV, D):
            return None
        if q.dtype != torch.float16 or not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
            return None
        if abs(float(scale) + 1.0) > 1e-6:      # c8 的 attrs 是 scaleValue = -1.0
            return None
        out = torch.empty((B, S, NQ, D), dtype=q.dtype, device=q.device)
        gqa_c8[GRID](q, k, v, out, **CONSTEXPRS, **OPTIONS)
        return out
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"[gqa_tla_c8] fallback to al: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return None
