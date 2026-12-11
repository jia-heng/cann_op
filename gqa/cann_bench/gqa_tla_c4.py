"""c4 (B4 S=Skv=256 Nq=64 Nkv=8 D=128 bf16 **non-causal**) via TLA -- hybrid fast path.

Only this one shape is dispatched here; every other case keeps the existing ``al``
implementation.  Kernel copied verbatim from ``tla_proto_full/gqa_c4_tla.py``:

  * ``al`` is **MTE1 bound** on c4 (mte1 0.744 vs mac 0.679), so the win comes from the
    cross-tile pipeline (same template as c6 v2): ``phase1(t): QK(t) || out(t-2)`` and
    ``phase2(t): PV(t-1) || softmax(t)``, which overlaps the L1->L0 feed with the MMA;
  * K/V are 64 KiB each and stay resident in L1 for all 32 m-tiles (grid = B*Nkv = 32);
  * QK/PV use the template ``tla.cube.mmad`` (``hivm.hir.mmadL1``) -- wheel-safe;
  * row order is head-major with 4 heads per m-tile (position-major cannot fill a 16-row
    block here because ``G*D = 2 KiB`` is only 8 rows);
  * c4 is non-causal: **no mask code at all**; softmax is the fp32 no-max form.

Guards: shape must be exactly (4,256,64,8,128,256), non-causal, bf16, contiguous; any
failure (including an exception) returns None so the caller keeps the ``al`` path.
"""
import os

import torch

try:
    import triton.language as tl
    import triton.language.extra.tla as tla

    # Handwritten intra-core tla.sync flags deadlock on builds that auto-disable
    # the compiler's own intra-core injection; see cann_bench/_tla_env.py.
    from ._tla_env import HANDWRITTEN_INTRA_SYNC_OK
    _AVAILABLE = hasattr(tla.cube, "mmad") and HANDWRITTEN_INTRA_SYNC_OK
except Exception:  # pragma: no cover
    _AVAILABLE = False

# 只接管 c4。**不要**扩展到 c9（B=2）：本 kernel 的 grid = (B*NKV,)，B=2 只有 16 个
# program ⇒ 只用一半核，实测 34.97 vs al 的 24.83（慢 41%）。c9 需要 SB=2 的 grid 变体。
C4_SHAPES = ((4, 256, 64, 8, 128, 256), )
# One head x 64 positions per m-tile: a single ND2NZ then fills the whole Q tile, so a
# program issues one Q transfer per m-tile (DMA merge, proved on c1/c6).
GROUPM = 1
MT = 64
_OPTIONS = dict(sanitize_overflow=False, enable_auto_bind_sub_block=False,
                enable_preload=False)
_WARNED = False

FLAG_SCORE = tl.constexpr(0)
FLAG_P = tl.constexpr(1)
FLAG_PV = tl.constexpr(2)


@tla.jit
def gqa_c4(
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
    GROUPM_: tl.constexpr,
    MT_: tl.constexpr,
):
    """Q/K/V/OUT are flat bf16 GM buffers (BSND, contiguous); OUT is written in place.

    Q,OUT : [B, S, Nq,  D]  -> offset ((b*S+s)*Nq + h)*D + d
    K,V   : [B, S, Nkv, D]  -> offset ((b*S+s)*Nkv + kh)*D + d

    Row order is head-major (``m = g*MT_ + s_local``) with ``GROUPM_`` heads per m-tile:
    one 16-row fractal block is one head's 16 consecutive positions, i.e. a strided
    ``(16, D)`` read of pitch ``Nq*D``.  (Position-major would need ``G*D`` contiguous
    elements per block; here G*D = 2 KiB, i.e. only 8 rows' worth, so it cannot fill a
    16-row block -- unlike c6 where G*D was exactly 16 rows.)

    Softmax is the no-max form and c4 is **non-causal**, so there is no mask code at all
    (the IR gate asserts the absence of vcmp/vsel/vci).
    """
    G_: tl.constexpr = NQ_ // NKV_  # 8 q heads per kv head
    SGM: tl.constexpr = G_ // GROUPM_  # head slices per program (2)
    BM_: tl.constexpr = GROUPM_ * MT_  # 64 rows per m-tile
    VM_: tl.constexpr = BM_ // 2  # 32 rows per vector sub-block
    NTP: tl.constexpr = SQ // MT_  # position tiles (16)
    NT_: tl.constexpr = SGM * NTP  # m-tiles per program (32)
    GL_: tl.constexpr = VM_ // 16  # 16-position groups per sub-block
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = SKV_ // 16
    DKB: tl.constexpr = DD // 16
    NQ4: tl.constexpr = SKV_ // 64  # 4 quarters per score row
    QB: tl.constexpr = NQ_ * DD
    KB: tl.constexpr = NKV_ * DD
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16

    tl.static_assert(BM_ == GROUPM_ * MT_)
    tl.static_assert(NT_ * MT_ == SGM * SQ)
    tl.static_assert(DD % 16 == 0 and SKV_ % 64 == 0 and VM_ % 16 == 0)
    tl.static_assert((NKB + DKB) * MKB * 256 * 4 <= 256 * 1024)  # L0C, one slot per acc

    # ---- program -> (b, kh): the whole sequence, K/V resident ------------
    pid = tl.program_id(0)
    bi = pid // NKV_
    kh = pid % NKV_
    kv_base = bi * SQ * KB + kh * DD
    h0 = kh * G_

    # ---- L1 / L0C / UB ---------------------------------------------------
    # L1: K 64 + V 64 + Q 2x16 + P 2x32 = 224 KiB of 512
    kg = tla.alloc((DKB, NKB, 16, 16), tl.bfloat16, space="l1")  # B of QK: [N=kv, K=d]
    vg = tla.alloc((DKB, NKB, 16, 16), tl.bfloat16, space="l1")  # B of PV: [K=kv, N=d]
    qa = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
    qb = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
    p0_l1 = tla.alloc((NKB, MKB, 16, 16), tl.bfloat16, space="l1")
    p1_l1 = tla.alloc((NKB, MKB, 16, 16), tl.bfloat16, space="l1")
    p0_flat = tla.reshape(p0_l1, (NKB, BM_ * 16))
    p1_flat = tla.reshape(p1_l1, (NKB, BM_ * 16))
    qk0 = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
    qk1 = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
    pv0 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
    pv1 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
    score0 = tla.alloc((VM_, SKV_), tl.float32, space="ub")
    score1 = tla.alloc((VM_, SKV_), tl.float32, space="ub")
    prob = tla.alloc((NKB, PSTRIDE), tl.bfloat16, space="ub")
    pvub0 = tla.alloc((VM_, DD), tl.float32, space="ub")
    pvub1 = tla.alloc((VM_, DD), tl.float32, space="ub")
    outb = tla.alloc((VM_, DD), tl.bfloat16, space="ub")

    # ---- prologue: K and V arrive ONCE per program and stay resident -----
    with tla.scope.cube():
        tla.load_gm_to_l1(tla.view(K + kv_base, (SKV_, DD), strides=(KB, 1)), kg)
        tla.load_gm_to_l1(tla.view(V + kv_base, (SKV_, DD), strides=(KB, 1)), vg)
        for g in tl.static_range(GROUPM_):
            tla.load_gm_to_l1(tla.view(Q + bi * SQ * QB + (h0 + g) * DD, (MT_, DD), strides=(QB, 1)),
                              tla.subview(qa, (0, g * (MT_ // 16), 0, 0),
                                          (DKB, MT_ // 16, 16, 16)))
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 1)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 1)

    # phase1(t): cube QK(t) || vector out(t-2)    phase2(t): cube PV(t-1) || vector softmax(t)
    for t in tl.static_range(NT_ + 1):
        if t % 2 == 0:
            sc_t = score0
            qk_a = qk0
            p_flat = p0_flat
            pv_out = pvub0
        else:
            sc_t = score1
            qk_a = qk1
            p_flat = p1_flat
            pv_out = pvub1
        if (t - 1) % 2 == 0:
            p_prev = p0_l1
            pv_cur = pvub0
            pv_a = pv0
        else:
            p_prev = p1_l1
            pv_cur = pvub1
            pv_a = pv1

        # ================= phase 1: QK(t) || out(t-2) =====================
        if t < NT_:
            sg = t // NTP
            pt = t % NTP
            qs = pt * MT_
            q_head = h0 + sg * GROUPM_
            if t % 2 == 0:
                qt = qa
                qn = qb
            else:
                qt = qb
                qn = qa
            with tla.scope.cube():
                if t > 0:
                    tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 2)
                if t + 1 < NT_:
                    sg2 = (t + 1) // NTP
                    pt2 = (t + 1) % NTP
                    q2 = (bi * SQ + pt2 * MT_) * QB + (h0 + sg2 * GROUPM_) * DD
                    for g in tl.static_range(GROUPM_):
                        tla.load_gm_to_l1(tla.view(Q + q2 + g * DD, (MT_, DD), strides=(QB, 1)),
                                          tla.subview(qn, (0, g * (MT_ // 16), 0, 0),
                                                      (DKB, MT_ // 16, 16, 16)))
                    tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 2)
                tla.cube.mmad(qt, kg, qk_a, transpose_b=True, clear_accum=True)
                tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 0)
                tla.copy_l0c_to_ub(qk_a, sc_t,
                                   tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                           dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                                           sub_block_idx=None))
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_SCORE)
        if t >= 2:
            sg_o = (t - 2) // NTP
            pt_o = (t - 2) % NTP
            with tla.scope.vector():
                sub2 = tla.sub_block_id()
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_PV)
                with tla.scope.simd():
                    for row in tl.range(VM_):
                        # c4 has D=128, so exactly ONE 128-column pack per row
                        for col in tl.static_range(DD // 128):
                            bf_lo = tla.simd.vcvt(tla.simd.vlds(pv_out[row, col * 128]),
                                                  tl.bfloat16, round=tla.simd.ROUND.A)
                            bf_hi = tla.simd.vcvt(tla.simd.vlds(pv_out[row, col * 128 + 64]),
                                                  tl.bfloat16, round=tla.simd.ROUND.A)
                            pk, unused = tla.simd.vdintlv(bf_lo, bf_hi)
                            tla.simd.vsts(outb[row, col * 128], pk, dist='NORM_B16')
                tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 5)
                tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 5)
                for gl in tl.static_range(GL_):
                    grp = sub2.to(tl.int32) * GL_ + gl
                    blk = grp % (MT_ // 16)
                    hh = h0 + sg_o * GROUPM_ + grp // (MT_ // 16)
                    o_off = ((bi * SQ + pt_o * MT_ + blk * 16) * QB + hh * DD)
                    tla.store_ub_to_gm(tla.subview(outb, (gl * 16, 0), (16, DD)),
                                       tla.view(OUT + o_off, (16, DD), strides=(QB, 1)))

        # ================= phase 2: PV(t-1) || softmax(t) =================
        if t >= 1:
            with tla.scope.cube():
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_P)
                tla.cube.mmad(p_prev, vg, pv_a, transpose_b=False, clear_accum=True)
                tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
                tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, 1)
                tla.copy_l0c_to_ub(pv_a, pv_cur,
                                   tla.FixpipeL0C2UBParams(dma_mode=tla.FixpipeDMAMode.NZ2ND,
                                                           dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT,
                                                           sub_block_idx=None))
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.F, FLAG_PV)
        if t < NT_:
            with tla.scope.vector():
                sub = tla.sub_block_id()
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_SCORE)
                with tla.scope.simd():
                    scale = tla.simd.vdup(SCALE_, tl.float32)
                    one = tla.simd.vdup(1.0, tl.float32)
                    for row in tl.range(VM_):
                        # non-causal: every column is valid, no mask at all
                        x0 = tla.simd.vmul(tla.simd.vlds(sc_t[row, 0]), scale)
                        x1 = tla.simd.vmul(tla.simd.vlds(sc_t[row, 64]), scale)
                        x2 = tla.simd.vmul(tla.simd.vlds(sc_t[row, 128]), scale)
                        x3 = tla.simd.vmul(tla.simd.vlds(sc_t[row, 192]), scale)
                        p0 = tla.simd.vexp(x0)
                        p1 = tla.simd.vexp(x1)
                        p2 = tla.simd.vexp(x2)
                        p3 = tla.simd.vexp(x3)
                        total = tla.simd.vdupv(
                            tla.simd.vcadd(tla.simd.vadd(tla.simd.vadd(p0, p1),
                                                         tla.simd.vadd(p2, p3))))
                        inv = tla.simd.vdiv(one, total)
                        p0 = tla.simd.vmul(p0, inv)
                        p1 = tla.simd.vmul(p1, inv)
                        p2 = tla.simd.vmul(p2, inv)
                        p3 = tla.simd.vmul(p3, inv)
                        pk01, unused0 = tla.simd.vdintlv(tla.simd.vcvt(p0, tl.bfloat16, round=tla.simd.ROUND.A),
                                                         tla.simd.vcvt(p1, tl.bfloat16, round=tla.simd.ROUND.A))
                        pk23, unused1 = tla.simd.vdintlv(tla.simd.vcvt(p2, tl.bfloat16, round=tla.simd.ROUND.A),
                                                         tla.simd.vcvt(p3, tl.bfloat16, round=tla.simd.ROUND.A))
                        tla.simd.vsstb(pk01, prob[0, row * 16], PSTRIDE)
                        tla.simd.vsstb(pk23, prob[8, row * 16], PSTRIDE)
                tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 4)
                tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 4)
                tla.copy_ub_to_l1(tla.subview(prob, (0, 0), (NKB, PSUB)),
                                  tla.subview(p_flat, (0, sub * PSUB), (NKB, PSUB)))
                tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.MTE3, FLAG_P)

    # ================= epilogue: out(NT-1) =============================
    sg_l = (NT_ - 1) // NTP
    pt_l = (NT_ - 1) % NTP
    if (NT_ - 1) % 2 == 0:
        pv_last = pvub0
    else:
        pv_last = pvub1
    with tla.scope.vector():
        sub3 = tla.sub_block_id()
        tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_PV)
        with tla.scope.simd():
            for row in tl.range(VM_):
                for col in tl.static_range(DD // 128):
                    bf_lo = tla.simd.vcvt(tla.simd.vlds(pv_last[row, col * 128]), tl.bfloat16, round=tla.simd.ROUND.A)
                    bf_hi = tla.simd.vcvt(tla.simd.vlds(pv_last[row, col * 128 + 64]), tl.bfloat16, round=tla.simd.ROUND.A)
                    pk, unused = tla.simd.vdintlv(bf_lo, bf_hi)
                    tla.simd.vsts(outb[row, col * 128], pk, dist='NORM_B16')
        tla.sync.set_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 5)
        tla.sync.wait_flag(tla.sync.PIPE.V, tla.sync.PIPE.MTE3, 5)
        for gl in tl.static_range(GL_):
            grp = sub3.to(tl.int32) * GL_ + gl
            blk = grp % (MT_ // 16)
            hh = h0 + sg_l * GROUPM_ + grp // (MT_ // 16)
            o_off = ((bi * SQ + pt_l * MT_ + blk * 16) * QB + hh * DD)
            tla.store_ub_to_gm(tla.subview(outb, (gl * 16, 0), (16, DD)),
                               tla.view(OUT + o_off, (16, DD), strides=(QB, 1)))

# --------------------------------------------------------------------------- #
# probe / enable switches (the prototype's probe block was not carried over)
# --------------------------------------------------------------------------- #
import os as _os

_PROBE = _os.environ.get("GQA_TLA_PROBE") == "1"
_ENABLE_C4 = _os.environ.get("GQA_TLA_C4_OFF") != "1"


def _log_probe(query, key, value, scale, is_causal):
    print(f"[probe] q={tuple(query.shape)} {query.dtype} contig={query.is_contiguous()} "
          f"k={tuple(key.shape)} v={tuple(value.shape)} scale={scale} causal={is_causal}")


def _self_timed_run(query, key, value, scale, is_causal):
    pass


_TLA_OK = True
try:
    from triton.language.extra import tla as _tla_chk  # noqa: F401
    # Handwritten intra-core tla.sync flags deadlock on builds that auto-disable
    # the compiler's own intra-core injection; see cann_bench/_tla_env.py.
    from ._tla_env import HANDWRITTEN_INTRA_SYNC_OK
    _tla_has_mmad = hasattr(_tla_chk.cube, "mmad") and HANDWRITTEN_INTRA_SYNC_OK
except Exception:
    _tla_has_mmad = False
_AVAILABLE = _tla_has_mmad and _TLA_OK


def try_forward(query, key, value, scale, is_causal):
    """Run the TLA c4 kernel, or return None so the caller keeps the al path."""
    if _PROBE:
        _log_probe(query, key, value, scale, is_causal)
        _self_timed_run(query, key, value, scale, is_causal)
    if not _ENABLE_C4 or not _AVAILABLE:
        return None
    try:
        if is_causal:
            return None  # this kernel is the non-causal form only
        if query.dim() != 4 or key.dim() != 4:
            return None
        if (query.shape[0], query.shape[1], query.shape[2], key.shape[2],
                query.shape[3], key.shape[1]) not in C4_SHAPES:
            return None
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 \
                or value.dtype != torch.bfloat16:
            return None
        if not (query.is_contiguous() and key.is_contiguous() and value.is_contiguous()):
            return None
        B, S, NQ, D = query.shape
        SKV, NKV = key.shape[1], key.shape[2]
        out = torch.empty_like(query)
        gqa_c4[(B * NKV, )](
            query, key, value, out,
            BND=B, SQ=S, NQ_=NQ, NKV_=NKV, DD=D, SKV_=SKV, SCALE_=float(scale),
            GROUPM_=GROUPM, MT_=MT, **_OPTIONS)
        return out
    except Exception as _exc:  # never break the operator: fall back, but say so once
        global _WARNED
        if not _WARNED:
            _WARNED = True
            import traceback
            print("[gqa_tla_c4] TLA path failed, falling back to al:",
                  type(_exc).__name__, _exc)
            traceback.print_exc()
        return None
