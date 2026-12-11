#!/usr/bin/env python
"""Explain the nonzero `bad` counts in log/verify_20.log.

prof_one.py scores accuracy as

    bad = |o - ref| > tol * max(|ref|, 1e-2)

which is a pure *relative* test: its absolute allowance is only tol * 1e-2
(2e-4 for bf16, 5e-5 for fp16).  verify_edges.py instead uses the conventional

    bad = |o - ref| > atol + rtol * |ref|        atol = rtol = tol

and reports bad=0 everywhere.  So the question is whether the elements
prof_one flags are genuine errors or just small-|ref| elements where a
relative test has no headroom.

For each case this prints both counts plus, over the flagged elements, the
distribution of |ref| -- if they all sit near zero the strict metric is the
explanation, not the kernel.

Usage:
    source /data/jianheng/export.sh
    export PATH=/data/jianheng/Ascend/921/cann-9.2.1/bin:$PATH
    python3 bench_local/check_bad.py 12 13 14 16 19
"""
import math
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

import cann_bench
from bench_local.prof_one import CASES, make_inputs, reference


def main():
    ids = [int(a) for a in sys.argv[1:]] or [12, 13, 14, 16, 19]
    for cid in ids:
        B, S, SKV, NQ, NKV, DN, DR, dt, layout, causal, scale_in = CASES[cid]
        scale = 1.0 / math.sqrt(DN + DR) if scale_in <= 0 else scale_in
        qn, qr, kn, kr, v = make_inputs(B, S, SKV, NQ, NKV, DN, DR, dt, layout)
        ref = reference(qn, qr, kn, kr, v, scale, layout, causal)
        o = cann_bench.mla(qn, qr, kn, kr, v, NKV, scale_in, layout, causal).float()

        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        err = (o - ref).abs()
        aref = ref.abs()

        strict = err > tol * aref.clamp_min(1e-2)       # prof_one.py
        std = err > (tol + tol * aref)                  # verify_edges.py
        n = ref.numel()

        # What a bf16/fp16 *input* rounding alone costs: the reference itself is
        # only defined to ~eps(dt) * |ref| per element, accumulated over SKV.
        eps = 2 ** -8 if dt == torch.bfloat16 else 2 ** -11

        dt_s = "bf16" if dt == torch.bfloat16 else "fp16"
        print(
            f"\nc{cid:02d} B{B} S{S} SKV{SKV} NQ{NQ} DN{DN} {dt_s} {layout} C={int(causal)}"
            f"  (tol={tol:g}, n={n})"
        )
        print(
            f"  strict (prof_one):  bad={int(strict.sum()):>7}"
            f"  ({100 * float(strict.float().mean()):.3f}%)"
        )
        print(
            f"  atol+rtol (edges):  bad={int(std.sum()):>7}"
            f"  ({100 * float(std.float().mean()):.3f}%)"
        )
        print(
            f"  err: max={float(err.max()):.6f} mean={float(err.mean()):.2e}"
            f"   |ref|: max={float(aref.max()):.4f} mean={float(aref.mean()):.4f}"
        )
        if int(strict.sum()):
            fr = aref[strict]
            fe = err[strict]
            print(
                f"  flagged |ref|: max={float(fr.max()):.5f}"
                f" mean={float(fr.mean()):.5f} p99={float(fr.quantile(0.99)):.5f}"
            )
            print(
                f"  flagged err:   max={float(fe.max()):.6f} mean={float(fe.mean()):.6f}"
            )
            # relative error restricted to elements that are not near zero
            big = aref > 0.1 * float(aref.max())
            rel_big = (err[big] / aref[big]).max()
            print(
                f"  max rel err over |ref| > 10% of peak: {float(rel_big):.2e}"
                f"   (input rounding alone ~{eps:.1e})"
            )


if __name__ == "__main__":
    main()
