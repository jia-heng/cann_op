#!/usr/bin/env python3
"""Edge-case accuracy regression suite for upgraded cann_bench.mla."""
import os
import sys
import torch
import torch_npu

sys.path.insert(0, "/data/jianheng/works/cann_ben/mla")
from cann_bench.mla import mla


def ref_mla(qn, qr, kn, kr, v, numKVHeads=1, scaleValue=-1.0, inputLayout="BSND", is_causal=False):
    bsnd = inputLayout == "BSND"
    if bsnd:
        qn = qn.transpose(1, 2)  # [B, NQ, S, DN]
        qr = qr.transpose(1, 2)
        kn = kn.transpose(1, 2)  # [B, NKV, SKV, DN]
        kr = kr.transpose(1, 2)
        v = v.transpose(1, 2)
    B, NQ, S, DN = qn.shape
    NKV = kn.shape[1]
    SKV = kn.shape[2]
    DR = qr.shape[-1]
    if NKV != NQ:
        rep = NQ // NKV
        kn = kn.repeat_interleave(rep, dim=1)
        kr = kr.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scale = scaleValue if scaleValue > 0 else 1.0 / ((DN + DR) ** 0.5)
    q = torch.cat([qn.float(), qr.float()], dim=-1)
    k = torch.cat([kn.float(), kr.float()], dim=-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        i = torch.arange(S, device=q.device)[:, None]
        j = torch.arange(SKV, device=q.device)[None, :]
        mask = j <= (i + (SKV - S))
        scores = scores.masked_fill(~mask, -1.0e30)
        valid_row = mask.any(dim=-1, keepdim=True)
        probs = torch.softmax(scores, dim=-1) * valid_row.float()
    else:
        probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v.float()).to(qn.dtype)
    if bsnd:
        out = out.transpose(1, 2).contiguous()
    return out


def check_case(name, B, S, SKV, NQ, DN, DR, dtype, layout, is_causal,
               numKVHeads=1, scaleValue=-1.0, non_contig=False, env_override=None):
    torch.manual_seed(42)
    old_env = {}
    if env_override:
        for k, v in env_override.items():
            old_env[k] = os.environ.get(k)
            os.environ[k] = v
    try:
        bsnd = layout == "BSND"
        if bsnd:
            qn = torch.randn(B, S, NQ, DN, dtype=dtype, device="npu") * 0.5
            qr = torch.randn(B, S, NQ, DR, dtype=dtype, device="npu") * 0.5
            kn = torch.randn(B, SKV, numKVHeads, DN, dtype=dtype, device="npu") * 0.5
            kr = torch.randn(B, SKV, numKVHeads, DR, dtype=dtype, device="npu") * 0.5
        else:
            qn = torch.randn(B, NQ, S, DN, dtype=dtype, device="npu") * 0.5
            qr = torch.randn(B, NQ, S, DR, dtype=dtype, device="npu") * 0.5
            kn = torch.randn(B, numKVHeads, SKV, DN, dtype=dtype, device="npu") * 0.5
            kr = torch.randn(B, numKVHeads, SKV, DR, dtype=dtype, device="npu") * 0.5
        if non_contig:
            qn = qn.transpose(1, 2).contiguous().transpose(1, 2)
            qr = qr.transpose(1, 2).contiguous().transpose(1, 2)
            kn = kn.transpose(1, 2).contiguous().transpose(1, 2)
            kr = kr.transpose(1, 2).contiguous().transpose(1, 2)
        v = kn

        out = mla(qn, qr, kn, kr, v, numKVHeads=numKVHeads, scaleValue=scaleValue,
                  inputLayout=layout, is_causal=is_causal)
        torch.npu.synchronize()
        ref = ref_mla(qn, qr, kn, kr, v, numKVHeads=numKVHeads, scaleValue=scaleValue,
                      inputLayout=layout, is_causal=is_causal)

        nf = int((~torch.isfinite(out)).sum().item())
        diff = (out.float() - ref.float()).abs()
        max_abs = float(diff.max().item())
        cos = float(torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item())
        atol = 0.02 if dtype == torch.bfloat16 else 0.005
        rtol = 0.02 if dtype == torch.bfloat16 else 0.005
        bad = int((diff > (atol + rtol * ref.float().abs())).sum().item())
        ok = (nf == 0) and (bad == 0) and (cos > 0.9999)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name:34s} nf={nf} bad={bad} max_abs={max_abs:.6f} cos={cos:.7f}")
        return ok
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def main():
    cases = [
        ("unaligned_S37_SKV100_C1",        1,  37,  100,  16, 512, 64, torch.bfloat16, "BSND", True,  1, -1.0, False, None),
        ("splitkv_unaligned_SKV777",       2,   1,  777, 128, 512, 64, torch.bfloat16, "BSND", False, 1, -1.0, False, None),
        ("bnsd_S96_not_div64_C1",          2,  96,   96,  16, 512, 64, torch.float16,  "BNSD", True,  1, -1.0, False, None),
        ("splitkv_causal_SKV1500",         4,   1, 1500, 128, 512, 64, torch.bfloat16, "BSND", True,  1, -1.0, False, None),
        ("streamk_unaligned_SKV1500",     16,   1, 1500, 128, 512, 64, torch.bfloat16, "BSND", False, 1, -1.0, False, None),
        ("streamk_unaligned_M100",        16,   1, 1024, 100, 512, 64, torch.bfloat16, "BSND", False, 1, -1.0, False, None),
        ("non_contiguous_BSND",            2, 128,  128,  16, 512, 64, torch.bfloat16, "BSND", True,  1, -1.0, True,  None),
        ("gqa_NKV2_BSND",                  2,   1,  512,  32, 512, 64, torch.bfloat16, "BSND", False, 2, -1.0, False, None),
        ("gqa_NKV2_BNSD_C1",               2,  64,   64,  32, 512, 64, torch.float16,  "BNSD", True,  2, -1.0, False, None),
        ("custom_scale_0.05",              1, 128,  128,  16, 512, 64, torch.bfloat16, "BSND", True,  1, 0.05, False, None),
        ("tla_off_fallback_SKV128",        1, 128,  128,  16, 512, 64, torch.bfloat16, "BSND", True,  1, -1.0, False, {"MLA_TLA_OFF": "1"}),
        ("tla_noncausal_SKV128",           1, 128,  128,  16, 512, 64, torch.bfloat16, "BSND", False, 1, -1.0, False, None),
        ("tla_bnsd_SKV256_fp16_C1",        1, 256,  256,  32, 512, 64, torch.float16,  "BNSD", True,  1, -1.0, False, None),
        ("degenerate_S16_gt_SKV8_C1",      1,  16,    8,  16, 512, 64, torch.bfloat16, "BSND", True,  1, -1.0, False, None),
    ]
    all_ok = True
    for c in cases:
        ok = check_case(*c)
        all_ok = all_ok and ok
    print("ALL_OK" if all_ok else "SOME_FAILED")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
