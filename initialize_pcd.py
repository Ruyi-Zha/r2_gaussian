import os
import numpy as np
import sys
import argparse
import os.path as osp
import copy
import torch

sys.path.append("./")
from r2_gaussian.utils.line_ct_utils import reconstruct_line_for_initialization
from r2_gaussian.utils.matlab_circular_ct_utils import (
    reconstruct_matlab_circular_for_initialization,
)
from r2_gaussian.arguments import ParamGroup, ModelParams, PipelineParams
from r2_gaussian.gaussian import GaussianModel, query, initialize_gaussian
from r2_gaussian.utils.image_utils import metric_vol
from r2_gaussian.dataset import Scene
from r2_gaussian.utils.general_utils import t2a

np.random.seed(0)


class InitParams(ParamGroup):
    def __init__(self, parser):
        self.recon_method = "fdk"
        self.n_points = 50000
        self.density_thresh = 0.05
        self.density_rescale = 0.15
        self.random_density_max = 1.0  # Parameters for random mode
        super().__init__(parser, "Initialization Parameters")


def init_pcd(
    projs,
    angles,
    geo,
    scanner_cfg,
    args: InitParams,
    save_path,
    precomputed_volume=None,
):
    "Initialize Gaussians."
    recon_method = args.recon_method
    n_points = args.n_points
    assert recon_method in ["random", "fdk"], "--recon_method not supported."
    if recon_method == "random":
        print(f"Initialize random point clouds.")
        sampled_positions = np.array(scanner_cfg["offOrigin"])[None, ...] + np.array(
            scanner_cfg["sVoxel"]
        )[None, ...] * (np.random.rand(n_points, 3) - 0.5)
        sampled_densities = (
            np.random.rand(
                n_points,
            )
            * args.random_density_max
        )
    else:
        # Use traditional algorithms for initialization
        trajectory = scanner_cfg.get("trajectory", "circular")
        if precomputed_volume is not None:
            vol = precomputed_volume
        elif trajectory == "line":
            print(
                "Initialize point clouds with sensitivity-normalized line-scan "
                "backprojection (FDK is not defined for this trajectory)."
            )
            vol = reconstruct_line_for_initialization(
                projs, scanner_cfg, angles
            )
        elif trajectory == "matlab_circular":
            print(
                "Initialize point clouds with sensitivity-normalized ASTRA "
                "backprojection for the oblique MATLAB circular trajectory."
            )
            vol = reconstruct_matlab_circular_for_initialization(
                projs, scanner_cfg, angles
            )
        else:
            from r2_gaussian.utils.ct_utils import recon_volume

            print(
                f"Initialize point clouds with the volume reconstructed from {recon_method}."
            )
            vol = recon_volume(projs, angles, copy.deepcopy(geo), recon_method)
        # show_one_volume(vol)

        finite_positive = np.isfinite(vol) & (vol > 0.0)
        density_mask = finite_positive & (vol > args.density_thresh)
        valid_indices = np.argwhere(density_mask)

        if valid_indices.shape[0] < n_points:
            positive_values = vol[finite_positive]
            if positive_values.size == 0:
                raise RuntimeError(
                    "Line-scan backprojection contains no positive finite voxels."
                )

            # A fixed CT-value threshold can be too strict for a normalized
            # line-scan backprojection. Keep a pool of up to 4*n_points dense
            # positive voxels, then sample spatially from that pool.
            candidate_count = min(positive_values.size, max(4 * n_points, n_points))
            threshold_index = positive_values.size - candidate_count
            adaptive_threshold = float(
                np.partition(positive_values, threshold_index)[threshold_index]
            )
            density_mask = finite_positive & (vol >= adaptive_threshold)
            valid_indices = np.argwhere(density_mask)
            print(
                f"Only {np.count_nonzero(vol > args.density_thresh)} voxels exceed "
                f"density_thresh={args.density_thresh:g}; using adaptive threshold "
                f"{adaptive_threshold:.6g} with {valid_indices.shape[0]} candidates."
            )

        if valid_indices.shape[0] < n_points:
            print(
                f"Only {valid_indices.shape[0]} positive voxels are available; "
                "initializing with all of them."
            )
            n_points = valid_indices.shape[0]

        offOrigin = np.array(scanner_cfg["offOrigin"])
        dVoxel = np.array(scanner_cfg["dVoxel"])
        sVoxel = np.array(scanner_cfg["sVoxel"])

        sampled_indices = valid_indices[
            np.random.choice(len(valid_indices), n_points, replace=False)
        ]
        sampled_positions = sampled_indices * dVoxel - sVoxel / 2 + offOrigin
        sampled_densities = vol[
            sampled_indices[:, 0],
            sampled_indices[:, 1],
            sampled_indices[:, 2],
        ]
        sampled_densities = sampled_densities * args.density_rescale

    out = np.concatenate([sampled_positions, sampled_densities[:, None]], axis=-1)
    np.save(save_path, out)
    print(f"Initialization saved in {save_path}.")


def main(
    args, init_args: InitParams, model_args: ModelParams, pipe_args: PipelineParams
):
    # Read scene
    data_path = args.data
    model_args.source_path = data_path
    scene = Scene(model_args, False)  #! Here we scale the scene to [-1,1]^3 space.
    train_cameras = scene.getTrainCameras()
    projs_train = np.concatenate(
        [t2a(cam.original_image) for cam in train_cameras], axis=0
    )
    angles_train = np.stack([t2a(cam.angle) for cam in train_cameras], axis=0)
    scanner_cfg = scene.scanner_cfg
    if scanner_cfg.get("trajectory", "circular") in ["line", "matlab_circular"]:
        geo = None
    else:
        from r2_gaussian.utils.ct_utils import get_geometry_tigre

        geo = get_geometry_tigre(scanner_cfg)

    save_path = args.output
    if not save_path:
        if osp.exists(osp.join(data_path, "meta_data.json")):
            save_path = osp.join(data_path, "init_" + osp.basename(data_path) + ".npy")
        elif data_path.split(".")[-1] in ["pickle", "pkl"]:
            save_path = osp.join(
                osp.dirname(data_path),
                "init_" + osp.basename(data_path).split(".")[0] + ".npy",
            )
        else:
            assert False, f"Could not recognize scene type: {args.source_path}."

    if osp.exists(save_path):
        print(f"Initialization file {save_path} exists and will be overwritten.")
    os.makedirs(osp.dirname(save_path), exist_ok=True)

    init_pcd(
        projs=projs_train,
        angles=angles_train,
        geo=geo,
        scanner_cfg=scanner_cfg,
        args=init_args,
        save_path=save_path,
    )

    # Evaluate using ground truth volume (for debug only)
    if args.evaluate:
        with torch.no_grad():
            model_args.ply_path = save_path
            scale_bound = None
            volume_to_world = max(scanner_cfg["sVoxel"])
            if model_args.scale_min and model_args.scale_max:
                scale_bound = (
                    np.array([model_args.scale_min, model_args.scale_max])
                    * volume_to_world
                )
            gaussians = GaussianModel(scale_bound)
            initialize_gaussian(gaussians, model_args, None)
            vol_pred = query(
                gaussians,
                scanner_cfg["offOrigin"],
                scanner_cfg["nVoxel"],
                scanner_cfg["sVoxel"],
                pipe_args,
            )["vol"]
            vol_gt = scene.vol_gt.cuda()
            psnr_3d, _ = metric_vol(vol_gt, vol_pred, "psnr")
            print(f"3D PSNR for initial Gaussians: {psnr_3d}")
            # show_two_volume(vol_gt, vol_pred, title1="gt", title2="init")


if __name__ == "__main__":
    # fmt: off
    parser = argparse.ArgumentParser(description="Generate initialization parameters")
    init_parser = InitParams(parser)
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--data", type=str, help="Path to data.")
    parser.add_argument("--output", default=None, type=str, help="Path to output.")
    parser.add_argument("--evaluate", default=False, action="store_true", help="Add this flag to evaluate quality (given GT volume, for debug only)")
    # fmt: on

    args = parser.parse_args()
    main(args, init_parser.extract(args), lp.extract(args), pp.extract(args))
