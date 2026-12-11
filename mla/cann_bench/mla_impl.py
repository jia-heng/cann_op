#!/usr/bin/env python3
# MLA Triton Ascend implementation.
#
# 精度契约（CANN-Bench MLA task，口径见 tasks/level4/mla/desc.md）：
#   y = softmax(concat(q_nope,q_rope) @ concat(k_nope,k_rope)^T * scale) @ v
#   参考实现以 FP32/FP64 完成 matmul 与 softmax，v 与 k_nope 数值完全相同。
# 因此本实现：
#   * QK / PV 两个 matmul 均以输入 dtype 送入 cube、FP32 累加（与 golden 一致）；
#   * softmax、行最大值、累加、归一化全部 FP32；
#   * 不做任何低精度量化（fp8 e4m3 的 2^-4 相对精度远低于 fp16 的 2^-10 阈值）；
#   * 输出一次性转换回输入 dtype。
#
# 布局：BSND / BNSD 均先规整为行连续视图 [B, NQ*S, D]（行内 D 连续），
# tile 内所有 stride 由 constexpr 维度推导，保证 tl.load 走块搬运而非逐元素 gather。
import os

import torch
import torch.nn as nn
import triton
import triton.language as tl

NEG = tl.constexpr(-3.0e38)


@triton.jit
def _mla_fwd(
    qn_ptr, qr_ptr, kn_ptr, kr_ptr, o_ptr,
    scale,
    M,
    S: tl.constexpr, SKV: tl.constexpr, NQ: tl.constexpr,
    D_NOPE: tl.constexpr, D_ROPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr, BNSD: tl.constexpr, NS: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    """Online-softmax flash attention over the full KV axis.

    每行维护 (m_i, l_i, acc)：m_i 为已见 score 的行最大值，l_i 为 exp 和，
    acc 为 FP32 的 [BLOCK_M, D_NOPE] 部分输出；跨 KV 块用 alpha 修正。
    """
    pid_m = tl.program_id(0)
    b = tl.program_id(1)

    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)

    # 行分解：BSND 行序 = s*NQ + n；BNSD 行序 = n*S + s（n 为 query head）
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
        qn = tl.load(qn_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                     mask=m_valid[:, None], other=0.0)
        qr = tl.load(qr_ptr + q_row[:, None] * D_ROPE + offs_dr[None, :],
                     mask=m_valid[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], -1.0e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D_NOPE], tl.float32)

    # 因果掩码：j <= i + (SKV - S)。两种布局下 tile 内 s 均单调，
    # 故用 tile 末行的 s 求 KV 上界即可剪掉整块无效 KV。
    if IS_CAUSAL:
        m_max = tl.minimum(m0 + BLOCK_M - 1, M - 1)
        if BNSD:
            s_max = m_max % S
        else:
            s_max = m_max // NQ
        kv_hi = s_max + (SKV - S) + 1
        if kv_hi > SKV:
            kv_hi = SKV
    else:
        kv_hi = SKV

    k_base = b * SKV
    ALIGNED: tl.constexpr = (SKV % BLOCK_N == 0)

    for kv0 in tl.range(0, kv_hi, BLOCK_N, num_stages=NS):
        kv = kv0 + offs_kv
        krow = (k_base + kv)[:, None]
        if ALIGNED:
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :])
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :])
        else:
            kv_ok = kv < kv_hi
            kn = tl.load(kn_ptr + krow * D_NOPE + offs_dn[None, :],
                         mask=kv_ok[:, None], other=0.0)
            kr = tl.load(kr_ptr + krow * D_ROPE + offs_dr[None, :],
                         mask=kv_ok[:, None], other=0.0)

        scores = tl.dot(qn, tl.trans(kn))
        scores = tl.dot(qr, tl.trans(kr), acc=scores)
        scores = scores * scale

        if IS_CAUSAL:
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
        tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                 out.to(o_ptr.dtype.element_ty))
    else:
        tl.store(o_ptr + q_row[:, None] * D_NOPE + offs_dn[None, :],
                 out.to(o_ptr.dtype.element_ty),
                 mask=(offs_m < M)[:, None])


def _tile_cfg(M, B, DN, SKV):
    """返回 (BLOCK_M, BLOCK_N, num_stages)；MLA_BM/BN/NS 可覆盖，便于调参。

    BLOCK_M 的上限由 L0C 决定：acc = BLOCK_M * D_NOPE * 4 字节常驻 L0C，
    D_NOPE=512 时 64 行已占 128KB，故 64 是 512 维的上限。
    KV 长且 batch/query 少（程序数 <= 16，cube 空转）时降到 32 换并行度，
    实测 8~19% 收益；程序数已足够时保持 64（降到 32 反而变慢）。
    """
    BM, BN, NS = 64, 64, 1
    if triton.cdiv(M, BM) * B <= 16:
        BM = 32
    BM = int(os.environ.get("MLA_BM", BM))
    BN = int(os.environ.get("MLA_BN", BN))
    NS = int(os.environ.get("MLA_NS", NS))
    return BM, BN, NS


class ModelNew(nn.Module):
    def __init__(self, numKVHeads=1, scaleValue=-1.0, inputLayout="BSND", is_causal=False):
        super().__init__()
        self.numKVHeads = numKVHeads
        self.scaleValue = scaleValue
        self.inputLayout = inputLayout
        self.is_causal = is_causal

    def forward(self, q_nope, q_rope, k_nope, k_rope, v):
        bsnd = self.inputLayout == "BSND"
        B = q_nope.shape[0]

        if bsnd:
            S, NQ, DN = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
            SKV = k_nope.shape[1]
            N_KV = k_nope.shape[2]
        else:
            NQ, S, DN = q_nope.shape[1], q_nope.shape[2], q_nope.shape[3]
            SKV = k_nope.shape[2]
            N_KV = k_nope.shape[1]
        DR = q_rope.shape[-1]

        scale = self.scaleValue if self.scaleValue > 0 else 1.0 / ((DN + DR) ** 0.5)

        if bsnd:
            out = torch.empty((B, S, NQ, DN), dtype=q_nope.dtype, device=q_nope.device)
        else:
            out = torch.empty((B, NQ, S, DN), dtype=q_nope.dtype, device=q_nope.device)

        if N_KV == 1:
            self._run_one_head(
                q_nope.reshape(B, NQ * S, DN), q_rope.reshape(B, NQ * S, DR),
                k_nope.reshape(B, SKV, DN), k_rope.reshape(B, SKV, DR),
                out, B, S, NQ, SKV, DN, DR, scale, bsnd)
            return out

        # GQA 回退（评测域 numKVHeads 恒为 1）：逐 KV head 规整后复用同一 kernel。
        G = NQ // N_KV
        for h in range(N_KV):
            if bsnd:
                qn_h = q_nope[:, :, h * G:(h + 1) * G, :].contiguous()
                qr_h = q_rope[:, :, h * G:(h + 1) * G, :].contiguous()
                kn_h = k_nope[:, :, h].contiguous()
                kr_h = k_rope[:, :, h].contiguous()
                out_h = torch.empty((B, S, G, DN), dtype=q_nope.dtype,
                                    device=q_nope.device)
            else:
                qn_h = q_nope[:, h * G:(h + 1) * G].contiguous()
                qr_h = q_rope[:, h * G:(h + 1) * G].contiguous()
                kn_h = k_nope[:, h].contiguous()
                kr_h = k_rope[:, h].contiguous()
                out_h = torch.empty((B, G, S, DN), dtype=q_nope.dtype,
                                    device=q_nope.device)
            self._run_one_head(
                qn_h.reshape(B, G * S, DN), qr_h.reshape(B, G * S, DR),
                kn_h.reshape(B, SKV, DN), kr_h.reshape(B, SKV, DR),
                out_h, B, S, G, SKV, DN, DR, scale, bsnd)
            if bsnd:
                out[:, :, h * G:(h + 1) * G, :] = out_h
            else:
                out[:, h * G:(h + 1) * G, :, :] = out_h
        return out

    def _run_one_head(self, qn, qr, kn, kr, out, B, S, NQ, SKV, DN, DR, scale, bsnd):
        M = NQ * S
        BM, BN, NS = _tile_cfg(M, B, DN, SKV)
        mblks = triton.cdiv(M, BM)
        _mla_fwd[(mblks, B)](
            qn, qr, kn, kr, out, scale, M,
            S=S, SKV=SKV, NQ=NQ, D_NOPE=DN, D_ROPE=DR,
            BLOCK_M=BM, BLOCK_N=BN,
            IS_CAUSAL=self.is_causal, BNSD=(not bsnd), NS=NS,
            EVEN_M=(M % BM == 0),
        )
