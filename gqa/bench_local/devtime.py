#!/usr/bin/env python
"""Device-side kernel time via the CANN profiler.

Wall-clock timing around ``cann_bench.gqa`` is host bound on this box (~45-70 us per
call of Python plus launch), which swamps every kernel we care about.  The official
score is a device-side number, so measure the same thing: profile N calls and sum the
AI Core durations per kernel from ``kernel_details.csv``.

    from devtime import device_time
    us, detail = device_time(lambda: cann_bench.gqa(q, k, v, scale, causal), iters=20)
"""
import csv
import glob
import os
import shutil
import tempfile

import torch
import torch_npu


def device_time(fn, iters=20, warmup=5, keep=False):
    """Mean per-call device time in microseconds, plus a per-kernel breakdown."""
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="prof_")
    exp = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization)
    with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            experimental_config=exp,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out)) as prof:
        for _ in range(iters):
            fn()
            prof.step()
        torch.npu.synchronize()

    rows = []
    for path in glob.glob(os.path.join(out, "*", "ASCEND_PROFILER_OUTPUT",
                                       "kernel_details.csv")):
        with open(path, newline="") as fh:
            rows.extend(list(csv.DictReader(fh)))
    per_kernel = {}
    total = 0.0
    for r in rows:
        name = r.get("Name") or r.get("Op Name") or "?"
        dur = r.get("Duration(us)") or r.get("Duration(ns)") or "0"
        d = float(dur)
        if "ns" in (set(r.keys()) and "Duration(ns)") and "Duration(ns)" in r:
            d /= 1000.0
        per_kernel.setdefault(name, [0, 0.0])
        per_kernel[name][0] += 1
        per_kernel[name][1] += d
        total += d
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    detail = {k: (n, t / iters) for k, (n, t) in per_kernel.items()}
    return total / iters, detail


if __name__ == "__main__":
    import math
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import cann_bench

    cases = [
        (1, 2, 128, 32, 8, 128, 128, torch.float16, True, -1.0),
        (4, 4, 256, 64, 8, 128, 256, torch.bfloat16, False, -1.0),
        (6, 2, 256, 128, 8, 256, 256, torch.bfloat16, True, -1.0),
        (8, 2, 512, 32, 8, 128, 512, torch.float16, True, -1.0),
        (9, 2, 256, 64, 8, 128, 256, torch.bfloat16, False, -1.0),
        (10, 2, 256, 128, 8, 128, 256, torch.bfloat16, True, -1.0),
        (20, 2, 128, 32, 8, 128, 128, torch.bfloat16, True, 0.08838),
    ]
    want = set(int(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for (cid, B, S, Nq, Nkv, D, Skv, dt, causal, scale_in) in cases:
        if want and cid not in want:
            continue
        g = torch.Generator().manual_seed(0)
        mk = lambda *sh: (torch.rand(sh, generator=g, dtype=torch.float32) * 2 - 1).to(dt).npu()
        q, k, v = mk(B, S, Nq, D), mk(B, Skv, Nkv, D), mk(B, Skv, Nkv, D)
        us, detail = device_time(lambda: cann_bench.gqa(q, k, v, scale_in, causal))
        kernels = ", ".join(f"{k.split('_')[0][:28]}x{n}={t:.1f}us"
                            for k, (n, t) in sorted(detail.items(), key=lambda e: -e[1][1]))
        print(f"case {cid:>3} B{B} S{S} Nq{Nq} Nkv{Nkv} D{D} Skv{Skv} "
              f"{str(dt).replace('torch.','')} causal={causal}: {us:7.2f} us  [{kernels}]")
