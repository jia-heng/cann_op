#!/usr/bin/env python
"""Per-case accuracy against an fp32 reference, repeated, with a zero-filled output.

``torch.empty_like`` is replaced by a zero-filled allocation so that an element the
kernel never stores reads as 0 instead of stale garbage: every element that differs from
the reference is then either a lost store or a real arithmetic error, and the count is
stable enough to compare across runs.
"""
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

_real = torch.empty_like
torch.empty_like = lambda t, *a, **kw: _real(t, *a, **kw).zero_()

from cann_bench import gqa  # noqa: E402

DT = {"bf16": torch.bfloat16, "fp16": torch.float16}
CASES = [
    (1, 2, 128, 32, 8, 128, 128, "fp16", True, -1.0),
    (4, 4, 256, 64, 8, 128, 256, "bf16", False, -1.0),
    (6, 2, 256, 128, 8, 256, 256, "bf16", True, -1.0),
    (8, 2, 512, 32, 8, 128, 512, "fp16", True, -1.0),
    (9, 2, 256, 64, 8, 128, 256, "bf16", False, -1.0),
    (10, 2, 256, 128, 8, 128, 256, "bf16", True, -1.0),
    (20, 2, 128, 32, 8, 128, 128, "bf16", True, 0.08838),
    # extra fp16 coverage, same shapes as the bf16 cases
    (104, 4, 256, 64, 8, 128, 256, "fp16", False, -1.0),
    (109, 2, 256, 64, 8, 128, 256, "fp16", False, -1.0),
    (110, 2, 256, 128, 8, 128, 256, "fp16", True, -1.0),
]


def inputs(B, S, Nq, Nkv, D, Skv, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    return f(B, S, Nq, D), f(B, Skv, Nkv, D), f(B, Skv, Nkv, D)


def reference(q, k, v, scale, causal):
    B, S, Nq, D = q.shape
    Skv, Nkv = k.shape[1], k.shape[2]
    G = Nq // Nkv
    qf = q.float().permute(0, 2, 1, 3)
    kf = k.float().permute(0, 2, 1, 3).repeat_interleave(G, dim=1)
    vf = v.float().permute(0, 2, 1, 3).repeat_interleave(G, dim=1)
    s = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        i = torch.arange(S, device=s.device)[:, None]
        j = torch.arange(Skv, device=s.device)[None, :]
        s = s.masked_fill(j > i + (Skv - S), float("-inf"))
    o = torch.matmul(torch.softmax(s, dim=-1), vf)
    return o.permute(0, 2, 1, 3).contiguous()


def main():
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    want = set(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    for (cid, B, S, Nq, Nkv, D, Skv, dt, causal, scale_in) in CASES:
        if want and cid not in want:
            continue
        q, k, v = inputs(B, S, Nq, Nkv, D, Skv, DT[dt])
        scale = 1.0 / math.sqrt(D) if scale_in <= 0 else scale_in
        ref = reference(q, k, v, scale, causal)
        tol = 2e-2 if dt == "bf16" else 5e-3
        line = []
        for _ in range(runs):
            o = gqa(q, k, v, scale_in, causal).float()
            bad = (o - ref).abs() > tol * ref.abs().clamp_min(1e-2)
            nf = int((~torch.isfinite(o)).sum())
            cos = float(torch.nn.functional.cosine_similarity(
                torch.nan_to_num(o).flatten(), ref.flatten(), dim=0))
            line.append((int(bad.sum()), nf, cos))
        shape = f"B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} {dt} causal={causal}"
        print(f"case {cid:>3} {shape:<52} n={ref.numel()}")
        for i, (nb, nf, cos) in enumerate(line):
            print(f"         run{i}: off-by->tol={nb:<8} nonfinite={nf:<6} cos={cos:.8f}")


if __name__ == "__main__":
    main()
