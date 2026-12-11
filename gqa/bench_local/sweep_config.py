#!/usr/bin/env python
"""Block-size sweep for a given shape, by overriding ``_pick_config``.

The dispatcher looks ``_pick_config`` up as a module global on every call, so replacing
it here re-tiles the kernel without touching the source.  Each candidate is checked
against an fp32 reference before it is timed, so an illegal tiling cannot look fast.

    python3 sweep_config.py "2,128,32,8,128,128" causal bf16
"""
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
_orig_pick = gqa_mod._pick_config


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
    B, S, Nq, Nkv, D, Skv = (int(x) for x in sys.argv[1].split(","))
    causal = len(sys.argv) > 2 and sys.argv[2] == "causal"
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16}[sys.argv[3] if len(sys.argv) > 3
                                                         else "bf16"]
    G = Nq // Nkv
    g = torch.Generator().manual_seed(0)
    mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dt).npu()
    q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
    scale = 1.0 / math.sqrt(D)
    ref = reference(q, k, v, scale, causal)
    cores = cann_bench.gqa.__self__.num_cores if hasattr(cann_bench.gqa, "__self__") else 28

    print(f"B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} G={G} causal={causal} "
          f"{str(dt).replace('torch.', '')}   default={_orig_pick(S, Skv, G, D, causal)}")
    print(f"{'bm':>4} {'bn':>4} {'bs':>4} {'bg':>3} {'single':>6} {'gch':>3} "
          f"{'mblk':>4} {'tasks':>5} {'us':>8}  cos")
    seen = set()
    rows = []
    for bm in (16, 32, 64, 128, 256, 512):
        for bg in (1, 2, 4, 8, 16, 32):
            if bg > G or G % bg or bm % bg or bm // bg > S:
                continue
            bs = bm // bg
            for bn in sorted({64, 128, 256, 1 << (Skv - 1).bit_length()}):
                if bn > 2 * Skv:
                    continue
                for single in (True, False):
                    if single and bn < Skv:
                        continue  # single-block path must cover all of K/V
                    key = (bm, bn, bs, bg, single)
                    if key in seen:
                        continue
                    seen.add(key)
                    gqa_mod._pick_config = (
                        lambda *a, _k=key: (_k[0], _k[1], _k[2], _k[3], _k[4], 1))
                    try:
                        o = cann_bench.gqa(q, k, v, -1.0, causal)
                        cos = float(torch.nn.functional.cosine_similarity(
                            torch.nan_to_num(o.float()).flatten(), ref.flatten(), dim=0))
                        if cos < 0.999:
                            rows.append((float("inf"), key, cos, 0, 0))
                            continue
                        us, _ = device_time(
                            lambda: cann_bench.gqa(q, k, v, -1.0, causal), iters=20)
                    except Exception as exc:
                        rows.append((float("inf"), key, float("nan"), 0,
                                     f"{type(exc).__name__}"))
                        continue
                    gch = max(1, G // bg)
                    mblk = -(-S // bs)
                    rows.append((us, key, cos, gch, B * Nkv * gch * mblk))
    gqa_mod._pick_config = _orig_pick
    rows.sort(key=lambda r: r[0])
    for us, (bm, bn, bs, bg, single), cos, gch, tasks in rows:
        if us == float("inf"):
            print(f"{bm:>4} {bn:>4} {bs:>4} {bg:>3} {str(single):>6}   -- rejected "
                  f"(cos={cos}) {tasks}")
            continue
        print(f"{bm:>4} {bn:>4} {bs:>4} {bg:>3} {str(single):>6} {gch:>3} "
              f"{-(-S // bs):>4} {tasks:>5} {us:8.2f}  {cos:.6f}")


if __name__ == "__main__":
    main()
