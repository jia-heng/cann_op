#!/usr/bin/env python
"""Local GQA bench: our impl vs torch_npu's fused attention, per case.

Metric mirrors what a throughput harness sees: warm up, then launch N calls back to
back and synchronize once, so host dispatch overlaps device execution unless we are
host bound.  ``--per-call`` additionally reports the synchronized single-call latency,
and the gap between the two numbers *is* the launch overhead.

Usage:
    python3 bench.py                 # all known cases
    python3 bench.py --cases 1,20    # a subset
    python3 bench.py --iters 200
"""
import argparse
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

import cann_bench

# (id, B, S, Nq, Nkv, D, S_kv, dtype, causal, scale)  scale -1 => 1/sqrt(D)
DT = {"bf16": torch.bfloat16, "fp16": torch.float16}
CASES = [
    (1, 2, 128, 32, 8, 128, 128, "fp16", True, -1.0),
    (4, 4, 256, 64, 8, 128, 256, "bf16", False, -1.0),
    (6, 2, 256, 128, 8, 256, 256, "bf16", True, -1.0),
    (8, 2, 512, 32, 8, 128, 512, "fp16", True, -1.0),
    (9, 2, 256, 64, 8, 128, 256, "bf16", False, -1.0),
    (10, 2, 256, 128, 8, 128, 256, "bf16", True, -1.0),
    (20, 2, 128, 32, 8, 128, 128, "bf16", True, 0.08838),
]


def make_inputs(B, S, Nq, Nkv, D, Skv, dtype):
    g = torch.Generator().manual_seed(0)
    q = (torch.rand((B, S, Nq, D), generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    k = (torch.rand((B, Skv, Nkv, D), generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    v = (torch.rand((B, Skv, Nkv, D), generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    return q, k, v


def ref_out(q, k, v, scale, causal):
    """fp32 reference on device, BSND layout, GQA broadcast over the kv head."""
    B, S, Nq, D = q.shape
    Skv, Nkv = k.shape[1], k.shape[2]
    G = Nq // Nkv
    qf = q.float().permute(0, 2, 1, 3)                      # B Nq S D
    kf = k.float().permute(0, 2, 1, 3)                      # B Nkv Skv D
    vf = v.float().permute(0, 2, 1, 3)
    kf = kf.repeat_interleave(G, dim=1)
    vf = vf.repeat_interleave(G, dim=1)
    s = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        # row i attends to columns <= i + (Skv - S)
        i = torch.arange(S, device=s.device)[:, None]
        j = torch.arange(Skv, device=s.device)[None, :]
        s = s.masked_fill(j > i + (Skv - S), float("-inf"))
    p = torch.softmax(s, dim=-1)
    o = torch.matmul(p, vf)                                 # B Nq S D
    return o.permute(0, 2, 1, 3).contiguous()


def accuracy(got, want):
    g = got.float()
    w = want.float()
    nonfinite = int((~torch.isfinite(g)).sum())
    g = torch.nan_to_num(g)
    cos = float(torch.nn.functional.cosine_similarity(g.flatten(), w.flatten(), dim=0))
    rel = float((g - w).abs().max() / w.abs().max().clamp_min(1e-9))
    return cos, rel, nonfinite


def timeit(fn, iters, warmup=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6  # us


def timeit_sync(fn, iters, warmup=10):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e6


def npu_fa(q, k, v, scale, causal):
    """torch_npu fused attention in BSND, the likely harness baseline."""
    B, S, Nq, D = q.shape
    Skv = k.shape[1]
    kwargs = dict(input_layout="BSND", scale=scale, num_key_value_heads=k.shape[2])
    if causal:
        mask = torch.triu(torch.ones(S, Skv, dtype=torch.bool, device=q.device),
                          diagonal=1 + (Skv - S))
        kwargs.update(atten_mask=mask, sparse_mode=0)
    return torch_npu.npu_fusion_attention(q, k, v, Nq, **kwargs)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--per-call", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()

    want = set(int(x) for x in args.cases.split(",") if x) or None
    print(f"{'case':>4} {'shape':<34} {'dt':<5} {'cs':<4} "
          f"{'ours(us)':>9} {'base(us)':>9} {'sp':>6} {'1call':>7}  acc")
    for (cid, B, S, Nq, Nkv, D, Skv, dt, causal, scale_in) in CASES:
        if want and cid not in want:
            continue
        q, k, v = make_inputs(B, S, Nq, Nkv, D, Skv, DT[dt])
        scale = 1.0 / math.sqrt(D) if scale_in <= 0 else scale_in

        got = cann_bench.gqa(q, k, v, scale_in, causal)
        cos, rel, nf = accuracy(got, ref_out(q, k, v, scale, causal))

        ours = timeit(lambda: cann_bench.gqa(q, k, v, scale_in, causal), args.iters)
        one = timeit_sync(lambda: cann_bench.gqa(q, k, v, scale_in, causal), 30) \
            if args.per_call else float("nan")
        base = float("nan")
        if not args.no_baseline:
            try:
                npu_fa(q, k, v, scale, causal)
                base = timeit(lambda: npu_fa(q, k, v, scale, causal), args.iters)
            except Exception as exc:
                print(f"  [baseline failed: {type(exc).__name__}: {exc}]")
        shape = f"B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv}"
        print(f"{cid:>4} {shape:<34} {dt:<5} {str(causal):<5} "
              f"{ours:9.2f} {base:9.2f} {base / ours:6.3f} {one:7.2f}  "
              f"cos={cos:.6f} rel={rel:.2e} nonfinite={nf}")


if __name__ == "__main__":
    main()
