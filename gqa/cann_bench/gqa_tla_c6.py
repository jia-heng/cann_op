"""c6 (B2 S=Skv=256 Nq=128 Nkv=8 D=256 bf16 causal) via TLA -- the hybrid fast path.

Only this one shape is dispatched here; every other case keeps the existing
``al`` implementation.  The kernel is the validated prototype, copied verbatim from
``tla_proto_full/gqa_c6_tla.py``:

  * K and V are pulled GM->L1 **once per program** (2 ND2NZ) and reused by all 32
    m-tiles, so K/V GM traffic drops from ~268 MB (al, D=256 disables its single_kv
    path) to 8 MiB;
  * QK/PV use the template ``tla.cube.mmad`` (``hivm.hir.mmadL1``) -- the official
    triton 3.6.0 wheel has no ``mmad_l0``, so this stays wheel-safe;
  * row order is position-major (``m = s_local*16 + g``) so every Q ND2NZ is one
    contiguous 8 KiB block and the output store is one contiguous (16, D) block;
  * zero ``pipe_barrier``, three point-to-point BLOCK flags, no-max softmax.

Everything is guarded: if the wheel lacks ``tla``, if the shape is not exactly c6, if
the tensors are not contiguous bf16, or if anything raises, ``try_forward`` returns
``None`` and the caller falls back to the ``al`` path.
"""
import torch

try:
    import triton.language as tl
    import triton.language.extra.tla as tla

    # Handwritten intra-core tla.sync flags deadlock on builds that auto-disable
    # the compiler's own intra-core injection; see cann_bench/_tla_env.py.
    from ._tla_env import HANDWRITTEN_INTRA_SYNC_OK
    _AVAILABLE = hasattr(tla.cube, "mmad") and HANDWRITTEN_INTRA_SYNC_OK
except Exception:  # pragma: no cover - a wheel without tla
    _AVAILABLE = False

# the c6 shape this kernel is validated for (B, S, N_q, N_kv, D, S_kv)
C6_SHAPE = (2, 256, 128, 8, 256, 256)
# cross-core point-to-point flags (ids 0..9; 10..14 belong to tla.sync.sync_all)
FLAG_SCORE = tl.constexpr(0)  # cube  -> vector : score tile in UB (fixpipe done)
FLAG_P = tl.constexpr(1)  # vector-> cube   : P tile in L1 (UB->L1 done)
FLAG_PV = tl.constexpr(2)  # cube  -> vector : PV tile in UB (fixpipe done)

BM = 64  # 4 positions x 16 heads
SB = 2  # s-halves -> 2 programs per (b, kh) -> grid 32
_OPTIONS = dict(sanitize_overflow=False, enable_auto_bind_sub_block=False,
                enable_preload=False)
_WARNED = False

@tla.jit
def gqa_c6(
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
):
    """Q/K/V/OUT are flat bf16 GM buffers (BSND, contiguous); OUT is written in place.

    Q,OUT : [B, S, Nq,  D]  -> offset ((b*S+s)*Nq + h)*D + d
    K,V   : [B, S, Nkv, D]  -> offset ((b*S+s)*Nkv + kh)*D + d

    Row order inside an m-tile is **position-major**: ``m = s_local*G_ + g``, so one
    16-row fractal block is one position's 16 heads = ``G_*D`` *contiguous* GM
    elements -> a single stride-free ND2NZ (unlike c20/c4 where the head-group layout
    forced strided loads).
    """
    G_: tl.constexpr = NQ_ // NKV_  # q heads per kv head (16)
    # m-tile = **one head x MT_ positions** (was: all G_ heads x (BM_/G_) positions).
    # That makes an ND2NZ a single strided (MT_, D) read that fills the whole Q tile,
    # so a program issues one Q transfer per m-tile instead of G_ of them:
    # nd2nz 130 -> 34 on c6 (proved on c1: 18 -> 6, MTE2 -61%).
    MT_: tl.constexpr = BM_  # positions per m-tile (64)
    tl.static_assert(BM_ % 16 == 0)
    VM_: tl.constexpr = BM_ // 2  # rows per vector sub-block (Fixpipe ROW_SPLIT)
    ST_: tl.constexpr = SQ // SB_  # positions per program (128)
    SGM: tl.constexpr = G_  # one head slice per m-tile set
    NTP: tl.constexpr = ST_ // MT_  # position tiles per program (2)
    NT_: tl.constexpr = SGM * NTP  # m-tiles per program (16 heads x 2 = 32)
    GL_: tl.constexpr = VM_ // 16  # 16-row groups per sub-block
    MKB: tl.constexpr = BM_ // 16
    NKB: tl.constexpr = SKV_ // 16
    DKB: tl.constexpr = DD // 16
    GRP: tl.constexpr = NKV_ * SB_
    QB: tl.constexpr = NQ_ * DD  # Q/OUT row stride (one position)
    KB: tl.constexpr = NKV_ * DD  # K/V row stride (one kv position)
    PSTRIDE: tl.constexpr = VM_ * 16 + 16
    PSUB: tl.constexpr = VM_ * 16

    tl.static_assert(MT_ == BM_)  # one head x BM_ positions per m-tile
    tl.static_assert(NT_ * MT_ == G_ * ST_)  # heads x position tiles
    tl.static_assert(VM_ % 16 == 0 and DD % 16 == 0 and SKV_ % 16 == 0)
    tl.static_assert(NKB * DKB * 256 * 2 <= 128 * 1024 + 1)  # K tile 128 KiB
    tl.static_assert((NKB * MKB + DKB * MKB) * 256 * 4 <= 256 * 1024)  # L0C

    # ---- program -> (b, kh, s-half) --------------------------------------
    pid = tl.program_id(0)
    bi = pid // GRP
    rr = pid % GRP
    kh = rr // SB_
    sb = rr % SB_
    s0 = sb * ST_

    kv_base = bi * SQ * KB + kh * DD  # K/V[b, 0, kh, 0]
    h0 = kh * G_

    # ---- L1 / L0C / UB ---------------------------------------------------
    # L1: K 128 + V 128 + Q 2x32 + P 2x32 = 384 KiB of 512
    kg = tla.alloc((NKB, DKB, 16, 16), tl.bfloat16, space="l1")  # B of QK: [N=kv, K=d]
    vg = tla.alloc((DKB, NKB, 16, 16), tl.bfloat16, space="l1")  # B of PV: [K=kv, N=d]
    qa = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
    qb = tla.alloc((DKB, MKB, 16, 16), tl.bfloat16, space="l1")
    p0_l1 = tla.alloc((NKB, MKB, 16, 16), tl.bfloat16, space="l1")  # A of PV, even tiles
    p1_l1 = tla.alloc((NKB, MKB, 16, 16), tl.bfloat16, space="l1")  # A of PV, odd tiles
    p0_flat = tla.reshape(p0_l1, (NKB, BM_ * 16))
    p1_flat = tla.reshape(p1_l1, (NKB, BM_ * 16))
    qk_acc0 = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
    qk_acc1 = tla.alloc((NKB, MKB, 16, 16), tl.float32, space="l0c")
    pv_acc0 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
    pv_acc1 = tla.alloc((DKB, MKB, 16, 16), tl.float32, space="l0c")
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
        # Q of m-tile 0: one head's MT_ positions, ONE strided transfer for the tile
        tla.load_gm_to_l1(tla.view(Q + (bi * SQ + s0) * QB + h0 * DD,
                                   (MT_, DD), strides=(QB, 1)),
                          tla.subview(qa, (0, 0, 0, 0), (DKB, MT_ // 16, 16, 16)))
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 1)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE1, 1)

    # phase1(t): cube QK(t) || vector out(t-2)      phase2(t): cube PV(t-1) || vector softmax(t)
    # t = 0..NT; epilogue emits out(NT-1).  score / P / pvub / BOTH accs are double
    # buffered by t%2, so the only events used are v1's four ids (1/2 MTE2->MTE1,
    # 4/5 V->MTE3) -- this is the experiment: if mmadL1's internal staging syncs were
    # colliding with a richer event set, this version is correct.
    for t in tl.static_range(NT_ + 1):
        if t % 2 == 0:
            sc_t = score0
            qk_a = qk_acc0
        else:
            sc_t = score1
            qk_a = qk_acc1
        if t % 2 == 0:
            p_flat = p0_flat
            pv_out = pvub0
        else:
            p_flat = p1_flat
            pv_out = pvub1
        if (t - 1) % 2 == 0:
            p_prev = p0_l1
            pv_cur = pvub0
            pv_a = pv_acc0
        else:
            p_prev = p1_l1
            pv_cur = pvub1
            pv_a = pv_acc1

        # ================= phase 1: QK(t) || out(t-2) =====================
        if t < NT_:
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
                    q2 = (bi * SQ + s0 + pt2 * MT_) * QB + (h0 + sg2) * DD
                    tla.load_gm_to_l1(tla.view(Q + q2, (MT_, DD), strides=(QB, 1)),
                                      tla.subview(qn, (0, 0, 0, 0), (DKB, MT_ // 16, 16, 16)))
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
            with tla.scope.vector():
                sub2 = tla.sub_block_id()
                tla.sync.block_wait_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.S, FLAG_PV)
                with tla.scope.simd():
                    for row in tl.range(VM_):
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
                    hh = h0 + ((t - 2) // NTP)
                    s_ = s0 + ((t - 2) % NTP) * MT_ + blk * 16
                    tla.store_ub_to_gm(tla.subview(outb, (gl * 16, 0), (16, DD)),
                                       tla.view(OUT + (bi * SQ + s_) * QB + hh * DD,
                                                (16, DD), strides=(QB, 1)))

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
                    neg = tla.simd.vdup(float("-inf"), tl.float32)
                    lane = tla.simd.vci(0)
                    for row in tl.range(VM_):
                        # pure position rows: the causal limit is the row's position
                        # (the old (sub*VM+row)//16 was the position-major G_ packing)
                        pos = s0 + (t % NTP) * MT_ + (sub.to(tl.int32) * VM_ + row) % MT_
                        m0 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1, tl.int32), op=tla.simd.CMP.LT)
                        m1 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 64, tl.int32), op=tla.simd.CMP.LT)
                        m2 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 128, tl.int32), op=tla.simd.CMP.LT)
                        m3 = tla.simd.vcmp(lane, tla.simd.vdup(pos + 1 - 192, tl.int32), op=tla.simd.CMP.LT)
                        x0 = tla.simd.vsel(m0, tla.simd.vmul(tla.simd.vlds(sc_t[row, 0]), scale), neg)
                        x1 = tla.simd.vsel(m1, tla.simd.vmul(tla.simd.vlds(sc_t[row, 64]), scale), neg)
                        x2 = tla.simd.vsel(m2, tla.simd.vmul(tla.simd.vlds(sc_t[row, 128]), scale), neg)
                        x3 = tla.simd.vsel(m3, tla.simd.vmul(tla.simd.vlds(sc_t[row, 192]), scale), neg)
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
            # last m-tile is (head slice, position tile) = ((NT_-1)//NTP, (NT_-1)%NTP);
            # using (NT_-1)*MT_ here is what caused the page fault (row 1984+ instead of
            # <=255), because MT_ is now the per-head position count, not a position tile.
            grp = sub3.to(tl.int32) * GL_ + gl
            blk = grp % (MT_ // 16)
            hh = h0 + ((NT_ - 1) // NTP)
            s_ = s0 + ((NT_ - 1) % NTP) * MT_ + blk * 16
            tla.store_ub_to_gm(tla.subview(outb, (gl * 16, 0), (16, DD)),
                               tla.view(OUT + (bi * SQ + s_) * QB + hh * DD,
                                        (16, DD), strides=(QB, 1)))
    return

def try_forward(query, key, value, scale, is_causal):
    """Run the TLA c6 kernel, or return None so the caller keeps the al path."""
    if not _AVAILABLE:
        return None
    try:
        if not is_causal:
            return None
        if query.dim() != 4 or key.dim() != 4:
            return None
        if (query.shape[0], query.shape[1], query.shape[2], key.shape[2],
                query.shape[3], key.shape[1]) != C6_SHAPE:
            return None
        if query.dtype != torch.bfloat16 or key.dtype != torch.bfloat16 \
                or value.dtype != torch.bfloat16:
            return None
        if not (query.is_contiguous() and key.is_contiguous() and value.is_contiguous()):
            return None
        B, S, NQ, D = query.shape
        SKV, NKV = key.shape[1], key.shape[2]
        out = torch.empty_like(query)
        gqa_c6[(B * NKV * SB, )](
            query, key, value, out,
            BND=B, SQ=S, NQ_=NQ, NKV_=NKV, DD=D, SKV_=SKV, SCALE_=float(scale),
            BM_=BM, SB_=SB, **_OPTIONS)
        return out
    except Exception as _exc:  # never break the operator: fall back, but say so once
        global _WARNED
        if not _WARNED:
            _WARNED = True
            import traceback
            print("[gqa_tla_c6] TLA path failed, falling back to al:",
                  type(_exc).__name__, _exc)
            traceback.print_exc()
        return None
