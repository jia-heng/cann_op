#!/usr/bin/env python
"""Separate the two things the loop-free switch changed: M_PER and the grid form.

Three launch modes per shape, measured in one process on the same inputs:

  grouped : today's default -- persistent grid (<= cores) and the K/V-reuse grouping
  mper1   : persistent grid, but one m-block per task
  free    : one task per program (grid == tasks), one m-block per task

``grouped`` vs ``mper1`` isolates the grouping; ``mper1`` vs ``free`` isolates the grid
form.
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
    (2, 128, 32, 8, 128, 128),
    (1, 128, 32, 8, 128, 128),
    (2, 64, 32, 8, 128, 64),
    (2, 1, 32, 8, 128, 128),
    (2, 8, 32, 8, 128, 256),
    (2, 256, 64, 8, 128, 256),
    (4, 256, 64, 8, 128, 256),
    (2, 256, 128, 8, 128, 256),
    (2, 256, 128, 8, 256, 256),
    (2, 512, 32, 8, 128, 512),
    (2, 1024, 32, 8, 128, 1024),
]

MODES = (("grouped", None, True), ("mper1", 1, True), ("free", 1, False))


def main():
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16}[sys.argv[1] if len(sys.argv) > 1
                                                         else "bf16"]
    print(f"dtype={dt}")
    print(f"{'shape':<38} {'cs':<6} {'grouped':>8} {'mper1':>8} {'free':>8} "
          f"{'mper1/g':>8} {'free/g':>8}  cos")
    for (B, S, Nq, Nkv, D, Skv), causal in itertools.product(SHAPES, (False, True)):
        g = torch.Generator().manual_seed(0)
        mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dt).npu()
        q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
        scale = 1.0 / math.sqrt(D)
        ref = reference(q, k, v, scale, causal)
        us, cos = {}, {}
        for name, mper, loop in MODES:
            gqa_mod._M_PER_OVERRIDE = mper
            gqa_mod._TASK_LOOP_OVERRIDE = loop
            try:
                o = cann_bench.gqa(q, k, v, -1.0, causal)
                cos[name] = float(torch.nn.functional.cosine_similarity(
                    torch.nan_to_num(o.float()).flatten(), ref.flatten(), dim=0))
                us[name], _ = device_time(
                    lambda: cann_bench.gqa(q, k, v, -1.0, causal), iters=20)
            except Exception as exc:
                us[name], cos[name] = float("nan"), float("nan")
                print(f"    [{name} failed: {type(exc).__name__}: {str(exc)[:60]}]")
        gqa_mod._M_PER_OVERRIDE = None
        gqa_mod._TASK_LOOP_OVERRIDE = None
        shape = f"B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv}"
        worst = min(cos.values())
        print(f"{shape:<38} {str(causal):<6} {us['grouped']:8.2f} {us['mper1']:8.2f} "
              f"{us['free']:8.2f} {us['mper1'] / us['grouped']:8.3f} "
              f"{us['free'] / us['grouped']:8.3f}  {worst:.6f}")


if __name__ == "__main__":
    main()
