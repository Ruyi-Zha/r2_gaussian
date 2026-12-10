"""Kernel-level training profiler (torch legacy profiler, use_cuda=True).

Runs the exact same training pipeline as train.py but wraps the whole call
in torch.autograd.profiler, then prints the top CUDA kernels by total GPU
time. This tells you WHICH kernel inside a hot phase (e.g. the xray
rasterizer forward/backward vs. the voxelizer) is the real cost.

Caveats (by design of the legacy profiler):
  * it serializes kernel launches, so the run is slower than normal and
    CPU/GPU overlap is hidden -- use the percentages as the guide, and keep
    --iterations small (100-300).
  * the eval at iteration 1 is part of the profile. Pass
    --test_iterations 999999 to keep later evals out (iteration 1 is
    hardcoded in the pipeline).

Usage (from the repo root, same args as train.py):
    python profile_kernels.py -s data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone ^
        -m output/profile_check --iterations 150 --test_iterations 999999 ^
        --ply_path data/synthetic_dataset/cone_ntrain_90_angle_90/2_10piston_cone/2_10piston_cone/init_2_10piston.npy
"""
import sys

import torch

sys.path.append("./")

from argparse import ArgumentParser

from train import training, reset_output_directory_for_fresh_run
from r2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams
from r2_gaussian.utils.cfg_utils import load_config
from r2_gaussian.utils.general_utils import safe_state
from r2_gaussian.utils.log_utils import prepare_output_and_logger


if __name__ == "__main__":
    parser = ArgumentParser(description="Kernel-level profiling of training")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument(
        "--test_iterations", nargs="+", type=int, default=[5_000, 10_000, 20_000]
    )
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--top_kernels", type=int, default=40)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    args.test_iterations.append(1)

    safe_state(args.quiet)

    args_dict = vars(args)
    if args.config is not None:
        print(f"Loading configuration file from {args.config}")
        cfg = load_config(args.config)
        for key in list(cfg.keys()):
            args_dict[key] = cfg[key]

    reset_output_directory_for_fresh_run(args.model_path, args.start_checkpoint)
    tb_writer = prepare_output_and_logger(args)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    with torch.autograd.profiler.profile(
        use_cuda=True, record_shapes=False, profile_memory=False
    ) as prof:
        training(
            lp.extract(args),
            op.extract(args),
            pp.extract(args),
            tb_writer,
            args.test_iterations,
            args.save_iterations,
            args.checkpoint_iterations,
            args.start_checkpoint,
        )

    print("\n" + "=" * 100)
    print("Top CUDA kernels by total GPU time:")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=args.top_kernels))
    print("\nTop ops by self GPU time (excludes children):")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=args.top_kernels))
