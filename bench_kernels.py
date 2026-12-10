"""Micro-benchmark for the custom CUDA kernels (no training loop).

Times render (xray rasterizer) and query (voxelizer) forward+backward in
isolation on the real scene and initialized Gaussians. Run it after
rebuilding the extension to see, in seconds, whether a kernel change helped
and whether gradients still compute without error.

Usage (Anaconda Prompt, from D:\r2_gaussian):
    set "CUDA_VISIBLE_DEVICES=1"
    python bench_kernels.py -s data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone --n_iter 100
"""
import sys
from argparse import ArgumentParser
from itertools import cycle

import numpy as np
import torch

sys.path.append("./")
from r2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams
from r2_gaussian.dataset import Scene
from r2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian
from r2_gaussian.utils.general_utils import safe_state


def timed(fn, n):
    """Warm up, then time fn() n times with CUDA events. Returns ms per call."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / n


def main():
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--n_iter", type=int, default=100)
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

    # TV-patch query config, mirroring the per-iteration query in train.py
    tv_n_voxel = torch.tensor([32, 32, 32])
    tv_s_voxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_n_voxel
    tv_center = torch.as_tensor(scanner_cfg["offOrigin"])

    def render_fwd():
        return render(next(cameras), gaussians, pipe)["render"]

    def render_fwd_bwd():
        render(next(cameras), gaussians, pipe)["render"].sum().backward()
        gaussians.optimizer.zero_grad(set_to_none=True)

    def query_fwd():
        return query(gaussians, tv_center, tv_n_voxel, tv_s_voxel, pipe)["vol"]

    def query_fwd_bwd():
        query(gaussians, tv_center, tv_n_voxel, tv_s_voxel, pipe)["vol"].sum().backward()
        gaussians.optimizer.zero_grad(set_to_none=True)

    n = args.n_iter
    print(f"Benchmarking with {n} iterations per measurement ...")
    render_fwd_ms = timed(render_fwd, n)
    render_bwd_ms = timed(render_fwd_bwd, n) - render_fwd_ms
    query_fwd_ms = timed(query_fwd, n)
    query_bwd_ms = timed(query_fwd_bwd, n) - query_fwd_ms
    per_iter = render_fwd_ms + render_bwd_ms + query_fwd_ms + query_bwd_ms

    print("=" * 56)
    print(f"{'kernel':<20}{'ms/call':>12}{'share':>10}")
    print("=" * 56)
    for name, ms in [
        ("render forward", render_fwd_ms),
        ("render backward", render_bwd_ms),
        ("query  forward", query_fwd_ms),
        ("query  backward", query_bwd_ms),
    ]:
        print(f"{name:<20}{ms:>12.3f}{100.0 * ms / per_iter:>9.1f}%")
    print("-" * 56)
    print(f"{'per-iteration total':<20}{per_iter:>12.3f}")
    print("=" * 56)


if __name__ == "__main__":
    main()
