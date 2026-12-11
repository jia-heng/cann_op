#!/usr/bin/env python
"""Full 20-case accuracy + device-time verification + edge-case regression.

Usage:
    source /data/jianheng/export.sh
    python3 bench_local/verify_all20.py
"""
import csv
import glob
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
import torch_npu  # noqa: F401

import cann_bench
from bench_local.prof_one import CASES, make_group_list, reference


def profile_total_us(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    out = tempfile.mkdtemp(prefix="ver_gmsq_")
    exp = torch_npu.profiler._ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        experimental_config=exp,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out),
    ) as prof:
        for _ in range(iters):
            fn()
            prof.step()
        torch.npu.synchronize()

    total_us = 0.0
    for path in glob.glob(
        os.path.join(out, "*", "ASCEND_PROFILER_OUTPUT", "kernel_details.csv")
    ):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("Duration(us)"):
                    total_us += float(r["Duration(us)"])
                elif r.get("Duration(ns)"):
                    total_us += float(r["Duration(ns)"]) / 1000.0
    shutil.rmtree(out, ignore_errors=True)
    return total_us / iters


def check_one(label, x, w, ws, xs, gl, do_prof=True):
    gl_list = gl.cpu().tolist() if isinstance(gl, torch.Tensor) else list(gl)
    y_ref, ys_ref = reference(x, w, ws, xs, gl_list)
    y, ys = cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl)
    torch.npu.synchronize()

    if y.numel() == 0:
        print(f"  {label:28s}: EMPTY OK")
        return True

    diff_y = (y.to(torch.int32) - y_ref.to(torch.int32)).abs()
    gt1 = int((diff_y > 1).sum())
    cos = float(
        torch.nn.functional.cosine_similarity(
            y.float().flatten(), y_ref.float().flatten(), dim=0
        )
    )
    rel_ys = float(((ys - ys_ref).abs() / ys_ref.abs().clamp_min(1e-12)).max())
    nf = int((~torch.isfinite(ys)).sum())
    ok = (cos >= 0.9995) and (gt1 == 0) and (rel_ys < 1e-4) and (nf == 0)

    if do_prof:
        us = profile_total_us(lambda: cann_bench.grouped_matmul_swiglu_quant(x, w, ws, xs, gl))
        print(
            f"  {label:28s}: {us:7.2f} us | cos={cos:.7f} gt1={gt1} "
            f"rel_ys={rel_ys:.2e} nf={nf} {'OK' if ok else 'FAIL'}"
        )
    else:
        print(
            f"  {label:28s}: cos={cos:.7f} gt1={gt1} "
            f"rel_ys={rel_ys:.2e} nf={nf} {'OK' if ok else 'FAIL'}"
        )
    return ok


def main():
    all_ok = True
    print("=== 20-Case Accuracy + Device Time ===")
    for cid in range(1, 21):
        M, K, N, E, E_eff = CASES[cid]
        gl = make_group_list(M, E, E_eff)
        g = torch.Generator().manual_seed(cid)
        x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
        w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
        ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        lbl = f"c{cid:02d} ({M},{K},{N},E{E}/{E_eff})"
        all_ok &= check_one(lbl, x, w, ws, xs, gl, do_prof=True)

    print("\n=== Edge Cases ===")
    edge_specs = [
        ("empty_mid_experts", 64, 512, 1024, 4, [0, 32, 32, 64], False, False),
        ("non_contig_x", 128, 1024, 1024, 2, [64, 128], True, False),
        ("tensor_group_list", 128, 7168, 4096, 8, [16, 32, 48, 64, 80, 96, 112, 128], False, True),
        ("unaligned_mkn", 73, 300, 600, 3, [19, 51, 73], False, False),
        ("unseen_alln_streamk", 1536, 4096, 4096, 6, [256, 512, 768, 1024, 1280, 1536], False, False),
        ("unseen_alln_nonpow2H", 512, 3584, 2816, 4, [128, 256, 384, 512], False, False),
        ("uneven_c1_group_list", 128, 7168, 4096, 8, [10, 30, 45, 64, 70, 95, 110, 128], False, False),
    ]
    for name, M, K, N, E, gl, non_contig, as_tensor in edge_specs:
        g = torch.Generator().manual_seed(100)
        x = torch.randint(-64, 65, (M, K), generator=g, dtype=torch.int8).npu()
        if non_contig:
            x = x.t().contiguous().t()
        w = torch.randint(-64, 65, (E, K, N), generator=g, dtype=torch.int8).npu()
        ws = (torch.rand((E, N), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        xs = (torch.rand((M,), generator=g, dtype=torch.float32) * 0.02 + 0.005).npu()
        gl_in = torch.tensor(gl, dtype=torch.int64, device=x.device) if as_tensor else gl
        all_ok &= check_one(name, x, w, ws, xs, gl_in, do_prof=False)

    print("\nALL_OK=" + str(all_ok))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
