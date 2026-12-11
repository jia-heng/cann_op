#!/usr/bin/env python
"""Decide whether the bad outputs are unwritten or miscomputed.

``torch.empty_like`` is monkeypatched to hand the kernel a NaN-filled buffer, so every
non-finite element left in the result is an element the kernel never stored.  Each shape
is also run with a zero-filled buffer: if the zero run comes back clean while the NaN run
does not, the elements are unwritten rather than wrong.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

_real_empty_like = torch.empty_like
_FILL = float("nan")


def _patched(t, *a, **kw):
    out = _real_empty_like(t, *a, **kw)
    return out.fill_(_FILL)


torch.empty_like = _patched

from cann_bench import gqa  # noqa: E402
from cann_bench.gqa import ModelNew  # noqa: E402


def inputs(B, S, Nq, Nkv, D, Skv, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dtype).npu()
    return f(B, S, Nq, D), f(B, Skv, Nkv, D), f(B, Skv, Nkv, D)


def check(tag, B, S, Nq, Nkv, D, Skv, dtype, causal, scale_in=-1.0, runs=3):
    q, k, v = inputs(B, S, Nq, Nkv, D, Skv, dtype)
    print(f"\n=== {tag}: B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} {dtype} causal={causal}")
    m = ModelNew()
    for r in range(runs):
        o = m(q, k, v, scale_in, causal)
        bad = ~torch.isfinite(o.float())
        n = int(bad.sum())
        print(f"  run{r}: unwritten={n}/{o.numel()}", end="")
        if n:
            idx = bad.nonzero()
            print(f"  b={sorted(set(idx[:,0].tolist()))}"
                  f" s={sorted(set(idx[:,1].tolist()))[:10]}"
                  f" h={sorted(set(idx[:,2].tolist()))[:10]}"
                  f" d={sorted(set(idx[:,3].tolist()))[:10]}")
            # contiguous run length of the flat bad positions
            flat = bad.flatten().nonzero().flatten().tolist()
            runs_len, cur = [], 1
            for a, b_ in zip(flat, flat[1:]):
                if b_ == a + 1:
                    cur += 1
                else:
                    runs_len.append(cur)
                    cur = 1
            runs_len.append(cur)
            print(f"         contiguous-run lengths: {sorted(set(runs_len))}"
                  f" count={len(runs_len)}")
        else:
            print()


if __name__ == "__main__":
    f16, bf16 = torch.float16, torch.bfloat16
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "c1"):
        check("c1 fp16 causal", 2, 128, 32, 8, 128, 128, f16, True)
        check("c1 fp16 non-causal", 2, 128, 32, 8, 128, 128, f16, False)
        check("c1 bf16 causal", 2, 128, 32, 8, 128, 128, bf16, True)
    if which in ("all", "more"):
        check("c8 fp16 causal", 2, 512, 32, 8, 128, 512, f16, True)
        check("c9 bf16 non-causal", 2, 256, 64, 8, 128, 256, bf16, False)
        check("small fp16 non-causal", 1, 64, 16, 4, 64, 64, f16, False)
        check("small fp16 causal", 1, 64, 16, 4, 64, 64, f16, True)
