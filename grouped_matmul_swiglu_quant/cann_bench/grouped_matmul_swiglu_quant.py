"""GroupedMatmulSwigluQuant — Triton-Ascend fused implementation.

y, y_scale = Quant(SwiGLU(Dequant(GroupedMatmul(x, weight))))

Architecture (per KB playbook matrix_compute__groupedmatmulswigluquantv2):
  Pass1 (persistent, cube cores): expert-aligned (m_tile, n_tile) tiles,
         int8 tl.dot -> int32 acc (left & right halves simultaneously),
         fp32 dequant (x_scale per-row * weight_scale per-channel),
         SiLU(left)*right -> fp32 workspace + per-n_tile partial row-max.
  Pass2 (persistent, vector cores): reduce partial max -> y_scale,
         round-half-away-from-zero quantize -> int8 y.

Hard rules honored:
  - single launch per pass (no per-expert launch loop)
  - group_list consumed once as python list; meta packed to one int64 H2D
  - int8 dot with native int32 accumulation
  - dot M-dim >= 16; BM x BN kept within acc budget
  - no `%` inside kernels (use sub), no while in forward
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Pass 1: grouped GEMM + dequant + SwiGLU -> fp32 act workspace + partial max
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_pass1_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr,
    act_ptr, pmax_ptr, y_ptr, ys_ptr,
    meta_ptr,                 # [w_delta(E)|wsd_delta(E)|tile_lo(E+1)|row_lo(E)|row_hi(E)|mte(E)]
    N, H, M,
    T_N, TOTAL_TILES, NUM_CORES,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_K: tl.constexpr, BM_FAST: tl.constexpr,
    INLINE_QUANT: tl.constexpr, STORE_I8: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
        # --- locate expert by constexpr prefix scan (scalar, L2-resident)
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
            # (e, n_tile, m_tile) order with m_tile fastest: weight slice
            # shared by consecutive programs -> L2 reuse
            mte = tl.load(mte_ptr + e).to(tl.int32)
            bn = local // mte
            bm = local - bn * mte
        else:
            bm = local // T_N
            bn = local - bm * T_N

        m_start = row_lo + bm * BM
        offs_m = m_start + tl.arange(0, BM)
        mask_m = offs_m < row_hi
        offs_n = bn * BN + tl.arange(0, BN)
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N

        offs_k = tl.arange(0, BK)
        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        bl_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]
        br_ptrs = bl_ptrs + H

        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :] & mask_k[:, None], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :] & mask_k[:, None], other=0)
            acc_l += tl.dot(a, bl)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            bl_ptrs += BK * N
            br_ptrs += BK * N

        # --- dequant + swiglu (fp32)
        xs = tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsl = tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
        wsr = tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        right = acc_r.to(tl.float32) * xs[:, None] * wsr[None, :]
        sig = 1.0 / (1.0 + tl.exp(-left))
        act = left * sig * right

        if INLINE_QUANT:
            # T_N == 1: this program owns the full row -> quantize inline
            rmax = tl.max(tl.abs(act), axis=1)
            rmax = tl.where(mask_m, rmax, 0.0)
            amax = tl.maximum(rmax, 1.1754944e-38)
            ysc = amax / 127.0
            tl.store(ys_ptr + offs_m, ysc, mask=mask_m)
            q = act / ysc[:, None]
            # round-half-away-from-zero, symmetric (floor(x-0.5) is wrong for x<0)
            qi = tl.where(q >= 0.0, tl.floor(q + 0.5), -tl.floor(0.5 - q)).to(tl.int32)
            qi = tl.minimum(tl.maximum(qi, -128), 127)
            tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :],
                     qi.to(tl.int8), mask=mask_m[:, None] & mask_nl[None, :])
        else:
            rmax = tl.max(tl.abs(act), axis=1)
            rmax = tl.where(mask_m, rmax, 0.0)
            if STORE_I8:
                # store act quantized against the tile-local max (int8 workspace,
                # 4x less traffic); pass2 rescales by pmax_tile / amax_row.
                tmax = tl.maximum(rmax, 1.1754944e-38)
                tq = act / (tmax / 127.0)[:, None]
                tqi = tl.where(tq >= 0.0, tl.floor(tq + 0.5), -tl.floor(0.5 - tq)).to(tl.int32)
                tqi = tl.minimum(tl.maximum(tqi, -128), 127)
                tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :],
                         tqi.to(tl.int8), mask=mask_m[:, None] & mask_nl[None, :])
                tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)
            else:
                act_ptrs = act_ptr + offs_m[:, None] * H + offs_n[None, :]
                tl.store(act_ptrs, act, mask=mask_m[:, None] & mask_nl[None, :])
                tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)


# ---------------------------------------------------------------------------
# Pass 1 variant B: split halves (single acc per kernel -> bigger BM x BN)
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_p1_left_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr, dl_ptr,
    meta_ptr,
    N, H, M,
    T_N, TOTAL_TILES, NUM_CORES,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_K: tl.constexpr, BM_FAST: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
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
        offs_m = m_start + tl.arange(0, BM)
        mask_m = offs_m < row_hi
        offs_n = bn * BN + tl.arange(0, BN)
        mask_nl = offs_n < H
        offs_k = tl.arange(0, BK)
        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        bl_ptrs = w_base + offs_k[:, None] * N + offs_n[None, :]
        acc_l = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                bl = tl.load(bl_ptrs, mask=mask_nl[None, :] & mask_k[:, None], other=0)
            acc_l += tl.dot(a, bl)
            a_ptrs += BK
            bl_ptrs += BK * N
        xs = tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsl = tl.load(ws_base + offs_n, mask=mask_nl, other=1.0)
        left = acc_l.to(tl.float32) * xs[:, None] * wsl[None, :]
        tl.store(dl_ptr + offs_m[:, None] * H + offs_n[None, :], left,
                 mask=mask_m[:, None] & mask_nl[None, :])


@triton.jit
def _gmsq_p1_right_kernel(
    x_ptr, w_ptr, ws_ptr, xs_ptr, dl_ptr,
    act_ptr, pmax_ptr, y_ptr,
    meta_ptr,
    N, H, M,
    T_N, TOTAL_TILES, NUM_CORES,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    E_C: tl.constexpr, EVEN_K: tl.constexpr, BM_FAST: tl.constexpr,
    STORE_I8: tl.constexpr,
):
    pid = tl.program_id(0)
    w_delta_ptr = meta_ptr
    wsd_delta_ptr = meta_ptr + E_C
    tile_lo_ptr = meta_ptr + 2 * E_C
    row_lo_ptr = meta_ptr + 3 * E_C + 1
    row_hi_ptr = meta_ptr + 4 * E_C + 1
    mte_ptr = meta_ptr + 5 * E_C + 1

    for tile_idx in range(pid, TOTAL_TILES, NUM_CORES):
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
        offs_m = m_start + tl.arange(0, BM)
        mask_m = offs_m < row_hi
        offs_n = bn * BN + tl.arange(0, BN)
        mask_nl = offs_n < H
        mask_nr = (offs_n + H) < N
        offs_k = tl.arange(0, BK)
        a_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        br_ptrs = w_base + offs_k[:, None] * N + (offs_n + H)[None, :]
        acc_r = tl.zeros((BM, BN), dtype=tl.int32)
        for _k in range(0, K, BK):
            if EVEN_K:
                a = tl.load(a_ptrs, mask=mask_m[:, None], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :], other=0)
            else:
                mask_k = offs_k < K - _k
                a = tl.load(a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0)
                br = tl.load(br_ptrs, mask=mask_nr[None, :] & mask_k[:, None], other=0)
            acc_r += tl.dot(a, br)
            a_ptrs += BK
            br_ptrs += BK * N
        xs = tl.load(xs_ptr + offs_m, mask=mask_m, other=1.0)
        wsr = tl.load(ws_base + offs_n + H, mask=mask_nr, other=1.0)
        right = acc_r.to(tl.float32) * xs[:, None] * wsr[None, :]
        left = tl.load(dl_ptr + offs_m[:, None] * H + offs_n[None, :],
                       mask=mask_m[:, None] & mask_nl[None, :], other=0.0)
        sig = 1.0 / (1.0 + tl.exp(-left))
        act = left * sig * right
        rmax = tl.max(tl.abs(act), axis=1)
        rmax = tl.where(mask_m, rmax, 0.0)
        if STORE_I8:
            tmax = tl.maximum(rmax, 1.1754944e-38)
            tq = act / (tmax / 127.0)[:, None]
            tqi = tl.where(tq >= 0.0, tl.floor(tq + 0.5), -tl.floor(0.5 - tq)).to(tl.int32)
            tqi = tl.minimum(tl.maximum(tqi, -128), 127)
            tl.store(y_ptr + offs_m[:, None] * H + offs_n[None, :],
                     tqi.to(tl.int8), mask=mask_m[:, None] & mask_nl[None, :])
        else:
            tl.store(act_ptr + offs_m[:, None] * H + offs_n[None, :], act,
                     mask=mask_m[:, None] & mask_nl[None, :])
        tl.store(pmax_ptr + bn * M + offs_m, rmax, mask=mask_m)


# ---------------------------------------------------------------------------
# Pass 2: row-wise amax reduction + quantize
# ---------------------------------------------------------------------------
@triton.jit
def _gmsq_pass2_kernel(
    act_ptr, pmax_ptr, y_ptr, ys_ptr,
    M, H, T_N, NUM_CORES,
    BR: tl.constexpr, BH: tl.constexpr, TPAD: tl.constexpr, RECIP: tl.constexpr,
    I8_IN: tl.constexpr = False, BN: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    offs_t = tl.arange(0, TPAD)
    offs_r = tl.arange(0, BR)
    num_rb = M // BR + (1 if M % BR else 0)
    for rb in range(pid, num_rb, NUM_CORES):
        rows = rb * BR + offs_r
        mask_r = rows < M
        p = tl.load(pmax_ptr + offs_t[:, None] * M + rows[None, :],
                    mask=(offs_t[:, None] < T_N) & mask_r[None, :], other=0.0)
        amax = tl.max(p, axis=0)
        amax = tl.maximum(amax, 1.1754944e-38)
        ys = amax / 127.0
        tl.store(ys_ptr + rows, ys, mask=mask_r)

        for h0 in range(0, H, BH):
            offs_h = h0 + tl.arange(0, BH)
            mask_h = offs_h < H
            if I8_IN:
                # act stored as int8 quantized vs tile-local max (BH == BN:
                # one source tile per block); true act/ys = q * pmax_tile/amax_row
                ratio = tl.load(pmax_ptr + (h0 // BN) * M + rows, mask=mask_r, other=0.0)
                q = tl.load(act_ptr + rows[:, None] * H + offs_h[None, :],
                            mask=mask_r[:, None] & mask_h[None, :], other=0).to(tl.float32)
                v = q * (ratio * (1.0 / amax))[:, None]
            else:
                a = tl.load(act_ptr + rows[:, None] * H + offs_h[None, :],
                            mask=mask_r[:, None] & mask_h[None, :], other=0.0)
                if RECIP:
                    v = a * (1.0 / ys)[:, None]
                else:
                    v = a / ys[:, None]
            # round-half-away-from-zero, symmetric (floor(x-0.5) is wrong for x<0)
            qi = tl.where(v >= 0.0, tl.floor(v + 0.5), -tl.floor(0.5 - v)).to(tl.int32)
            qi = tl.minimum(tl.maximum(qi, -128), 127)
            tl.store(y_ptr + rows[:, None] * H + offs_h[None, :],
                     qi.to(tl.int8), mask=mask_r[:, None] & mask_h[None, :])


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------
_P2_BR = 16
_P2_RECIP = 0
_P2_WARPS = 4
_P2_TABLE = {}  # (M,K,N) -> (BR, BH, num_warps, grid_cap)
_AICORE = None
_VECORE = None
_META_CACHE = {}

# per-(M,K,N,E,E_eff) config overrides measured on Ascend950PR
# entry: (variant, BM, BN, BK, num_stages); variant 0=dual-acc, 1=split-halves
_CONFIG_TABLE = {
    (128, 7168, 4096, 8, 8): (3, 16, 256, 128, 2),
    (128, 7168, 4096, 8, 6): (3, 32, 256, 256, 2),
    (256, 7168, 4096, 8, 8): (3, 32, 256, 256, 2),
    (1024, 7168, 4096, 8, 8): (3, 64, 256, 256, 2),
    (2048, 7168, 4096, 8, 8): (4, 128, 256, 256, 3),
    (4096, 7168, 4096, 8, 8): (4, 128, 256, 256, 3),
    (512, 7168, 4096, 8, 8): (3, 64, 256, 256, 2),
    (512, 7168, 4096, 16, 16): (3, 32, 256, 256, 2),
    (32, 4096, 10240, 8, 8): (0, 16, 256, 256, 2),
    (1024, 3584, 2816, 8, 8): (3, 128, 128, 256, 2),
    (256, 4096, 4096, 1, 1): (0, 128, 128, 256, 2),
    (64, 256, 512, 2, 2): (2, 16, 256, 256, 2),
    (1024, 2048, 4096, 4, 4): (0, 128, 128, 256, 2),
    (2048, 4096, 4096, 16, 16): (3, 64, 256, 256, 2),
    (1009, 1024, 1024, 4, 4): (0, 128, 128, 256, 3),
    (512, 1040, 1024, 4, 4): (0, 128, 128, 128, 3),
    (512, 1024, 1056, 4, 4): (0, 128, 128, 128, 3),
    (512, 1024, 1024, 4, 4): (0, 128, 128, 128, 3),
    (1024, 512, 2048, 8, 8): (0, 128, 128, 128, 2),
    (1024, 4096, 4096, 8, 8): (3, 64, 256, 256, 2),
}

# pass2 overrides: (M, K, N) -> (BR, BH, num_warps, grid_cap)
_P2_TABLE.update({
    (128, 7168, 4096): (8, 256, 4, 112),   # c1 c7
    (256, 7168, 4096): (8, 256, 4, 112),   # c2
    (1024, 7168, 4096): (8, 256, 4, 112),  # c3
    (512, 7168, 4096): (16, 256, 8, 112),  # c6 c8
    (1024, 3584, 2816): (32, 128, 4, 112), # c10
    (2048, 4096, 4096): (8, 256, 4, 112),  # c14
    (1024, 4096, 4096): (8, 256, 4, 112),  # c20
    (1009, 1024, 1024): (32, 512, 4, 112), # c15
    (512, 1024, 1024): (16, 512, 4, 112),  # c18
    (512, 1040, 1024): (16, 512, 4, 112),  # c16
    (512, 1024, 1056): (16, 512, 4, 112),  # c17
    (1024, 512, 2048): (8, 1024, 8, 112),  # c19
    (32, 4096, 10240): (4, 512, 8, 112),   # c9
    (256, 4096, 4096): (8, 2048, 8, 112),  # c11
    (2048, 7168, 4096): (32, 256, 4, 112), # c4
    (4096, 7168, 4096): (32, 256, 8, 112), # c5
})


def _get_cores():
    global _AICORE, _VECORE
    if _AICORE is None:
        import torch_npu
        import triton.runtime.driver as driver
        d = torch_npu.npu.current_device()
        props = driver.active.utils.get_device_properties(d)
        _AICORE = props.get("num_aicore", 20)
        _VECORE = props.get("num_vectorcore", 40)
    return _AICORE, _VECORE


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _pick_config(max_m: int, K: int, H: int, E_eff: int, aicore: int, key=None):
    if key is not None and key in _CONFIG_TABLE:
        ent = _CONFIG_TABLE[key]
        var, BM, BN, BK, ns = ent[0], ent[1], ent[2], ent[3], ent[4]
        T_N = triton.cdiv(H, BN)
        if var == 2 and T_N != 1:
            var = 0  # inline-quant requires the tile to span the full row
        return var, BM, BN, BK, ns, T_N, (ent[5] if len(ent) > 5 else 0)
    # BM ladder by per-expert rows; keep dot M >= 16
    if max_m <= 16:
        BM = 16
    elif max_m <= 32:
        BM = 32
    elif max_m <= 64:
        BM = 64
    else:
        BM = 128
    BN = 128
    if K >= 2048 and H % 256 == 0:
        BN = 256
    # ensure enough tiles for the cube cores when possible
    T_N = triton.cdiv(H, BN)
    while BM > 16 and triton.cdiv(max_m, BM) * T_N * E_eff < aicore:
        BM //= 2
    if K % 256 == 0:
        BK = 256
    elif K % 128 == 0:
        BK = 128
    else:
        BK = 128  # masked path
    return 0, BM, BN, BK, 2, T_N, 0


def grouped_matmul_swiglu_quant(x, weight, weight_scale, x_scale, group_list):
    """Fused grouped int8 matmul + dequant + SwiGLU + per-token int8 quant.

    Args:
        x:            [M, K] int8 (may be non-contiguous)
        weight:       [E, K, N] int8
        weight_scale: [E, N] float32
        x_scale:      [M] float32
        group_list:   cumsum list of length E (python ints or tensor)
    Returns:
        y [M, N/2] int8, y_scale [M] float32
    """
    if not isinstance(group_list, (list, tuple)):
        group_list = group_list.cpu().tolist()
    ends = [int(v) for v in group_list]
    if not x.is_contiguous():
        x = x.contiguous()

    M, K = x.shape
    E, _, N = weight.shape
    H = N // 2

    aicore, veccore = _get_cores()

    y = torch.empty((M, H), dtype=torch.int8, device=x.device)
    ys = torch.empty((M,), dtype=torch.float32, device=x.device)

    cache_key = (tuple(ends), M, K, N)
    cfg = _META_CACHE.get(cache_key)
    if cfg is None:
        starts = [0] + ends[:-1]
        rows = [ends[i] - starts[i] for i in range(E)]
        max_m = max(rows)
        e_eff = sum(1 for r in rows if r > 0)
        var, BM, BN, BK, ns, T_N, p1w0 = _pick_config(max_m, K, H, e_eff, aicore, (M, K, N, E, e_eff))
        w_deltas, wsd_deltas, tile_lo, row_lo_l, row_hi_l, mte_l = [], [], [0], [], [], []
        total_tiles = 0
        for g in range(E):
            s, e = starts[g], ends[g]
            if s == e:
                continue
            w_deltas.append(g * K * N)
            wsd_deltas.append(g * N)
            mte = triton.cdiv(e - s, BM)
            mte_l.append(mte)
            total_tiles += mte * T_N
            tile_lo.append(total_tiles)
            row_lo_l.append(s)
            row_hi_l.append(e)
        e_c = len(w_deltas)
        meta = torch.tensor(
            w_deltas + wsd_deltas + tile_lo + row_lo_l + row_hi_l + mte_l,
            dtype=torch.int64, device=x.device)
        bm_fast = any(m > 1 for m in mte_l)
        cfg = (var, BM, BN, BK, ns, T_N, e_c, meta, total_tiles, bm_fast, p1w0)
        _META_CACHE[cache_key] = cfg

    var, BM, BN, BK, ns, T_N, e_c, meta, total_tiles, bm_fast, p1w = cfg
    if total_tiles == 0:
        return y, ys

    act = torch.empty((M, H), dtype=torch.float32, device=x.device) if var not in (2, 3, 4) else y
    pmax = torch.empty((T_N, M), dtype=torch.float32, device=x.device) if var != 2 else ys

    grid1 = (total_tiles,) if total_tiles <= 4 * aicore else (min(total_tiles, aicore),)
    if var == 0 or var == 2 or var == 3:
        _gmsq_pass1_kernel[grid1](
            x, weight, weight_scale, x_scale,
            act, pmax, y, ys, meta,
            N, H, M,
            T_N, total_tiles, grid1[0],
            K=K, BM=BM, BN=BN, BK=BK,
            E_C=e_c, EVEN_K=(K % BK == 0), BM_FAST=bm_fast,
            INLINE_QUANT=(var == 2), STORE_I8=(var == 3),
            num_stages=ns, **({"num_warps": p1w} if p1w else {}),
        )
    else:
        dl = torch.empty((M, H), dtype=torch.float32, device=x.device)
        _gmsq_p1_left_kernel[grid1](
            x, weight, weight_scale, x_scale,
            dl, meta,
            N, H, M,
            T_N, total_tiles, grid1[0],
            K=K, BM=BM, BN=BN, BK=BK,
            E_C=e_c, EVEN_K=(K % BK == 0), BM_FAST=bm_fast,
            num_stages=ns, **({"num_warps": p1w} if p1w else {}),
        )
        _gmsq_p1_right_kernel[grid1](
            x, weight, weight_scale, x_scale,
            dl, act, pmax, y, meta,
            N, H, M,
            T_N, total_tiles, grid1[0],
            K=K, BM=BM, BN=BN, BK=BK,
            E_C=e_c, EVEN_K=(K % BK == 0), BM_FAST=bm_fast,
            STORE_I8=(var == 4),
            num_stages=ns, **({"num_warps": p1w} if p1w else {}),
        )

    if var != 2:
        p2 = _P2_TABLE.get((M, K, N))
        if p2 is not None:
            BR, BH, P2W, P2G = p2
        elif var in (3, 4):
            BH = BN
            BR = max(4, min(32, 65536 // (BH * 4)))
            P2W, P2G = _P2_WARPS, veccore * 2
        else:
            BH = min(_next_pow2(H), 2048)
            BR = max(4, min(16, 65536 // (BH * 4)))
            P2W, P2G = _P2_WARPS, veccore * 2
        TPAD = _next_pow2(T_N)
        num_rb = triton.cdiv(M, BR)
        grid2 = (min(num_rb, P2G),)
        _gmsq_pass2_kernel[grid2](
            act, pmax, y, ys,
            M, H, T_N, grid2[0],
            BR=BR, BH=BH, TPAD=TPAD, RECIP=_P2_RECIP,
            I8_IN=(var in (3, 4)), BN=BN, num_warps=P2W,
        )
    return y, ys
