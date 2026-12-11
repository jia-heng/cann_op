#!/usr/bin/env python
"""Persistent task loop vs one-task-per-program, device time, across many shapes.

Both launch forms are measured in the same process on the same inputs, so the ratio is
not polluted by process-to-process variation.  ``ratio < 1`` means the loop-free form is
faster.  Accuracy is checked once per shape for each form, because a form that is fast
and wrong is not a candidate.
"""
import itertools
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

import cann_bench
from devtime import device_time

# cann_bench/__init__.py rebinds the name ``gqa`` to the *function*, so reach the module
# through sys.modules -- ``from cann_bench import gqa`` would hand back the function and
# the override below would silently set an attribute on it instead.
gqa_mod = sys.modules["cann_bench.gqa"]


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


SHAPES = [
    # small / decode-ish, the rows with the worst speedups
    (2, 128, 32, 8, 128, 128),
    (1, 128, 32, 8, 128, 128),
    (2, 64, 32, 8, 128, 64),
    (1, 64, 16, 4, 64, 64),
    (2, 1, 32, 8, 128, 128),
    (2, 8, 32, 8, 128, 256),
    # mid
    (2, 256, 64, 8, 128, 256),
    (4, 256, 64, 8, 128, 256),
    (2, 256, 128, 8, 128, 256),
    (2, 256, 128, 8, 256, 256),
    (2, 512, 32, 8, 128, 512),
    # large
    (2, 512, 64, 8, 128, 512),
    (4, 512, 32, 8, 128, 512),
    (2, 1024, 32, 8, 128, 1024),
]


def main():
    dt = torch.bfloat16 if len(sys.argv) < 2 else {"bf16": torch.bfloat16,
                                                   "fp16": torch.float16}[sys.argv[1]]
    print(f"dtype={dt}  (loop = persistent grid<=cores, free = grid==tasks, M_PER=1)")
    print(f"{'shape':<40} {'causal':<6} {'loop(us)':>9} {'free(us)':>9} {'ratio':>7} "
          f"{'cos_loop':>10} {'cos_free':>10}")
    wins = losses = 0
    for (B, S, Nq, Nkv, D, Skv), causal in itertools.product(SHAPES, (False, True)):
        g = torch.Generator().manual_seed(0)
        mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dt).npu()
        q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
        scale = 1.0 / math.sqrt(D)
        ref = reference(q, k, v, scale, causal)
        res = {}
        for mode, flag in (("loop", True), ("free", False)):
            gqa_mod._TASK_LOOP_OVERRIDE = flag
            try:
                o = cann_bench.gqa(q, k, v, -1.0, causal)
                cos = float(torch.nn.functional.cosine_similarity(
                    torch.nan_to_num(o.float()).flatten(), ref.flatten(), dim=0))
                us, _ = device_time(lambda: cann_bench.gqa(q, k, v, -1.0, causal), iters=20)
            except Exception as exc:
                cos, us = float("nan"), float("nan")
                print(f"    [{mode} failed: {type(exc).__name__}: {str(exc)[:70]}]")
            res[mode] = (us, cos)
        gqa_mod._TASK_LOOP_OVERRIDE = None
        (ul, cl), (uf, cf) = res["loop"], res["free"]
        ratio = uf / ul if ul else float("nan")
        if ratio < 0.98:
            wins += 1
        elif ratio > 1.02:
            losses += 1
        shape = f"B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv}"
        print(f"{shape:<40} {str(causal):<6} {ul:9.2f} {uf:9.2f} {ratio:7.3f} "
              f"{cl:10.6f} {cf:10.6f}")
    print(f"\nloop-free faster on {wins}, slower on {losses} of "
          f"{len(SHAPES) * 2} shape/causal combinations")


if __name__ == "__main__":
    main()
