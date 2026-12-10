"""Measure per-CUDA-kernel time of the render/query pipeline.

Runs render+query forward/backward under torch.autograd.profiler and exports
a chrome trace, then aggregates durations per raw CUDA kernel name. This is
the only way (without Nsight) to see the individual kernels inside the
custom extension, e.g. the cub radix-sort kernels vs. renderCUDA.

Usage:
    python profile_trace.py -s data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone --n 20
"""
import json
import sys
from argparse import ArgumentParser
from collections import defaultdict
from itertools import cycle

import numpy as np
import torch

sys.path.append("./")
from r2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams
from r2_gaussian.dataset import Scene
from r2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian
from r2_gaussian.utils.general_utils import safe_state


def main():
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--out", type=str, default="kernel_trace.json")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    safe_state(args.quiet)
    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)

    scene = Scene(dataset, shuffle=False)
    scanner_cfg = scene.scanner_cfg
    volume_to_world = max(scanner_cfg["sVoxel"])
    scale_bound = (
        np.array([dataset.scale_min, dataset.scale_max]) * volume_to_world
        if dataset.scale_min > 0 and dataset.scale_max > 0
        else None
    )
    gaussians = GaussianModel(scale_bound)
    initialize_gaussian(gaussians, dataset, None)
    gaussians.training_setup(opt)

    cameras = cycle(scene.getTrainCameras())
    tv_n_voxel = torch.tensor([32, 32, 32])
    tv_s_voxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_n_voxel
    tv_center = torch.as_tensor(scanner_cfg["offOrigin"])

    def step():
        render(next(cameras), gaussians, pipe)["render"].sum().backward()
        gaussians.optimizer.zero_grad(set_to_none=True)
        query(gaussians, tv_center, tv_n_voxel, tv_s_voxel, pipe)["vol"].sum().backward()
        gaussians.optimizer.zero_grad(set_to_none=True)

    with torch.autograd.profiler.profile(use_cuda=True, record_shapes=False) as prof:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        for _ in range(args.n):
            step()

    prof.export_chrome_trace(args.out)
    with open(args.out, "r", encoding="utf-8") as f:
        events = json.load(f)["traceEvents"]

    # Aggregate per-kernel durations (kernel events use cat "kernel").
    kernel_ms = defaultdict(float)
    for ev in events:
        if ev.get("cat") == "kernel" and ev.get("ph") in ("X", "begin_end"):
            kernel_ms[ev.get("name", "?")] += ev.get("dur", 0.0)
    if not kernel_ms:
        print("No 'kernel' category events found; dumping sample event fields:")
        for ev in events[:5]:
            print({k: str(v)[:60] for k, v in ev.items()})
        return

    per_iter = args.n
    print(f"Per-kernel time, averaged over {per_iter} steps (ms):")
    print("=" * 64)
    for name, dur in sorted(kernel_ms.items(), key=lambda kv: -kv[1]):
        print(f"{dur / per_iter / 1000.0:>10.3f}  {name}")
    print("=" * 64)


if __name__ == "__main__":
    main()
