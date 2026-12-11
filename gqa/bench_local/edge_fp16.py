#!/usr/bin/env python
"""fp16 edge shapes for the loop-free launch: large grids, decode, odd G, ragged S.

Every shape here is checked against an fp32 reference twice, so a shape that depends on
run order or on tasks the grid fails to cover shows up as a changing or low cosine.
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

SHAPES = [
    # (B, S, Nq, Nkv, D, Skv, causal) -- label is derived
    (4, 1024, 64, 8, 128, 1024, False),   # large grid (thousands of tasks)
    (4, 1024, 64, 8, 128, 1024, True),
    (2, 1, 32, 8, 128, 128, False),       # decode, S < 16
    (2, 4, 32, 8, 128, 256, False),       # decode, S_kv > 128
    (2, 128, 96, 8, 128, 128, True),      # G = 12, not a power of two
    (2, 100, 32, 8, 128, 100, True),      # S not a multiple of BLOCK_S, odd S_kv
    (1, 64, 16, 4, 64, 64, False),        # small, D = 64
    (3, 256, 40, 8, 128, 256, False),     # G = 5, odd B
    (2, 512, 32, 8, 256, 512, True),      # D = 256
]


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


fails = 0
for dt in (torch.float16, torch.bfloat16):
    print(f"\n{str(dt).replace('torch.', '')}")
    for (B, S, Nq, Nkv, D, Skv, causal) in SHAPES:
        g = torch.Generator().manual_seed(0)
        mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dt).npu()
        q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
        scale = 1.0 / math.sqrt(D)
        ref = reference(q, k, v, scale, causal)
        cs = []
        for _ in range(2):
            try:
                o = gqa(q, k, v, -1.0, causal).float()
                cs.append(float(torch.nn.functional.cosine_similarity(
                    torch.nan_to_num(o).flatten(), ref.flatten(), dim=0)))
            except Exception as exc:
                cs.append(f"{type(exc).__name__}: {str(exc)[:60]}")
        ok = all(isinstance(c, float) and c > 0.999 for c in cs)
        fails += not ok
        mark = "ok " if ok else "BAD"
        print(f"  {mark} B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} G={Nq // Nkv} "
              f"causal={causal!s:<5} cos={['%.6f' % c if isinstance(c, float) else c for c in cs]}")

print(f"\n{'all shapes ok' if not fails else str(fails) + ' shape(s) failed'}")
sys.exit(1 if fails else 0)
