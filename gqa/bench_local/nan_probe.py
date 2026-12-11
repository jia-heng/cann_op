#!/usr/bin/env python
"""Localize the non-finite outputs of the ``al`` path.

Each trial prefills the output buffer pattern we can control (via a prefilled tensor
passed through ``out=``-style reuse is not available, so instead we repeat the call and
compare the *same* inputs across runs) and reports where the bad elements sit:
which (b, s, head, d), whether they are NaN or +-inf, and whether the positions move
between runs.  Positions that move run to run mean unwritten output; fixed positions
mean the arithmetic is wrong.
"""
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

from cann_bench import gqa  # noqa: E402
from cann_bench.gqa import ModelNew, _pick_config  # noqa: E402


def inputs(B, S, Nq, Nkv, D, Skv, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    return f(B, S, Nq, D), f(B, Skv, Nkv, D), f(B, Skv, Nkv, D)


def report(tag, B, S, Nq, Nkv, D, Skv, dtype, causal, scale_in=-1.0, runs=3):
    q, k, v = inputs(B, S, Nq, Nkv, D, Skv, dtype)
    G = Nq // Nkv
    cfg = _pick_config(S, Skv, G, D, causal)
    print(f"\n=== {tag}: B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} "
          f"{dtype} causal={causal} | cfg(bm,bn,bs,bg,single,mper)={cfg}")
    prev = None
    for r in range(runs):
        o = gqa(q, k, v, scale_in, causal)
        bad = ~torch.isfinite(o.float())
        n = int(bad.sum())
        idx = bad.nonzero()
        nan = int(torch.isnan(o.float()).sum())
        print(f"  run{r}: nonfinite={n} (nan={nan}) ", end="")
        if n:
            # which dimensions are hit
            b_set = sorted(set(idx[:, 0].tolist()))
            s_set = sorted(set(idx[:, 1].tolist()))
            h_set = sorted(set(idx[:, 2].tolist()))
            d_set = sorted(set(idx[:, 3].tolist()))
            print(f"b={b_set} s(n={len(s_set)})={s_set[:8]} "
                  f"h(n={len(h_set)})={h_set[:8]} d(n={len(d_set)})={d_set[:8]}")
            key = set(map(tuple, idx.tolist()))
            if prev is not None:
                print(f"         same positions as previous run: {key == prev} "
                      f"(|prev|={len(prev)} |now|={len(key)} |inter|={len(key & prev)})")
            prev = key
        else:
            print()


if __name__ == "__main__":
    f16, bf16 = torch.float16, torch.bfloat16
    report("c1 fp16 causal", 2, 128, 32, 8, 128, 128, f16, True)
    report("c1 fp16 non-causal", 2, 128, 32, 8, 128, 128, f16, False)
    report("c1 bf16 causal", 2, 128, 32, 8, 128, 128, bf16, True, scale_in=-1.0)
    report("c8 fp16 causal", 2, 512, 32, 8, 128, 512, f16, True)
    report("small fp16 non-causal", 1, 64, 16, 4, 64, 64, f16, False)
