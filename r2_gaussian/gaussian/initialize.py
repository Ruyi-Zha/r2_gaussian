import os
import sys
import os.path as osp
import numpy as np

sys.path.append("./")
from r2_gaussian.gaussian.gaussian_model import GaussianModel
from r2_gaussian.arguments import ModelParams
from r2_gaussian.utils.graphics_utils import fetchPly
from r2_gaussian.utils.system_utils import searchForMaxIteration


def initialize_gaussian(gaussians: GaussianModel, args: ModelParams, loaded_iter=None):
    if loaded_iter:
        if loaded_iter == -1:
            loaded_iter = searchForMaxIteration(
                osp.join(args.model_path, "point_cloud")
            )
        ply_path = os.path.join(
            args.model_path,
            "point_cloud",
            "iteration_" + str(loaded_iter),
            "point_cloud.pickle",  # Pickle rather than ply
        )
        assert osp.exists(ply_path), f"Cannot find {ply_path} for loading."
        gaussians.load_ply(ply_path)
        print("Loading trained model at iteration {}".format(loaded_iter))
    else:
        if args.ply_path == "":
            if osp.exists(osp.join(args.source_path, "meta_data.json")):
                ply_path = osp.join(
                    args.source_path, "init_" + osp.basename(args.source_path) + ".npy"
                )
            elif args.source_path.split(".")[-1] in ["pickle", "pkl"]:
                ply_path = osp.join(
                    osp.dirname(args.source_path),
                    "init_" + osp.basename(args.source_path).split(".")[0] + ".npy",
                )
            else:
                raise ValueError("Could not recognize scene type!")
        else:
            ply_path = args.ply_path

        assert osp.exists(
            ply_path
        ), f"Cannot find {ply_path} for initialization. Please specify a valid ply_path or generate point cloud with initialize_pcd.py."

        print(f"Initialize Gaussians with {osp.basename(ply_path)}")
        ply_type = ply_path.split(".")[-1]
        if ply_type == "npz":
            import torch

            with np.load(ply_path, allow_pickle=False) as data:
                xyz = data["xyz"].copy()
                density = data["density"].copy()
                scales = data["scales"].copy()
                rotations = data["rotations"].copy()
            n = len(xyz)
            if (xyz.shape != (n, 3) or density.shape != (n, 1)
                    or scales.shape != (n, 3) or rotations.shape != (n, 4)
                    or n == 0):
                raise ValueError("Invalid adaptive initialization array shapes")
            if not all(np.isfinite(a).all() for a in (xyz, density, scales, rotations)):
                raise ValueError("Non-finite adaptive initialization")
            if (scales <= 0).any() or (density <= 0).any():
                raise ValueError("Initial scales and densities must be positive")
            if not np.allclose(np.linalg.norm(rotations, axis=1), 1, atol=1e-4):
                raise ValueError("Initial quaternions must be normalized (w,x,y,z)")
            gaussians.create_from_pcd(xyz, density, 1.0)
            with torch.no_grad():
                values = torch.as_tensor(scales, device="cuda", dtype=torch.float32)
                if gaussians.scale_bound is not None:
                    lo, hi = gaussians.scale_bound
                    if (values <= lo).any() or (values >= hi).any():
                        raise ValueError("Adaptive scales exceed training scale bounds")
                gaussians._scaling.copy_(gaussians.scaling_inverse_activation(values))
                gaussians._rotation.copy_(torch.as_tensor(rotations, device="cuda"))
            return loaded_iter
        if ply_type == "npy":
            point_cloud = np.load(ply_path)
            xyz = point_cloud[:, :3]
            density = point_cloud[:, 3:4]
        elif ply_type == ".ply":
            point_cloud = fetchPly(ply_path)
            xyz = np.asarray(point_cloud.points)
            density = np.asarray(point_cloud.colors[:, :1])

        gaussians.create_from_pcd(xyz, density, 1.0)

    return loaded_iter
