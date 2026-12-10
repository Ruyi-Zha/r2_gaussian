#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import os
import sys
import math
import torch
from torch import nn
import numpy as np
import pickle
from plyfile import PlyData, PlyElement

sys.path.append("./")

from simple_knn._C import distCUDA2
from r2_gaussian.utils.general_utils import t2a
from r2_gaussian.utils.system_utils import mkdir_p
from r2_gaussian.utils.gaussian_utils import (
    inverse_sigmoid,
    get_expon_lr_func,
    build_rotation,
    inverse_softplus,
    strip_symmetric,
    build_scaling_rotation,
)

EPS = 1e-5


def rotation_matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Convert proper 3x3 rotation matrices to normalized [w, x, y, z]."""
    m00 = matrix[:, 0, 0]
    m01 = matrix[:, 0, 1]
    m02 = matrix[:, 0, 2]
    m10 = matrix[:, 1, 0]
    m11 = matrix[:, 1, 1]
    m12 = matrix[:, 1, 2]
    m20 = matrix[:, 2, 0]
    m21 = matrix[:, 2, 1]
    m22 = matrix[:, 2, 2]

    q_abs = torch.sqrt(
        torch.clamp(
            torch.stack(
                [
                    1.0 + m00 + m11 + m22,
                    1.0 + m00 - m11 - m22,
                    1.0 - m00 + m11 - m22,
                    1.0 - m00 - m11 + m22,
                ],
                dim=1,
            ),
            min=0.0,
        )
    )
    quat_candidates = torch.stack(
        [
            torch.stack([q_abs[:, 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=1),
            torch.stack([m21 - m12, q_abs[:, 1] ** 2, m01 + m10, m02 + m20], dim=1),
            torch.stack([m02 - m20, m01 + m10, q_abs[:, 2] ** 2, m12 + m21], dim=1),
            torch.stack([m10 - m01, m02 + m20, m12 + m21, q_abs[:, 3] ** 2], dim=1),
        ],
        dim=1,
    )
    quat_candidates = quat_candidates / (
        2.0 * q_abs.unsqueeze(-1).clamp_min(0.1)
    )
    batch = torch.arange(matrix.shape[0], device=matrix.device)
    quaternion = quat_candidates[batch, torch.argmax(q_abs, dim=1)]
    return quaternion / torch.linalg.vector_norm(
        quaternion, dim=1, keepdim=True
    ).clamp_min(EPS)


class GaussianModel:
    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        if self.scale_bound is not None:
            scale_min_bound, scale_max_bound = self.scale_bound
            assert (
                scale_min_bound < scale_max_bound
            ), "scale_min must be smaller than scale_max."
            self.scaling_activation = (
                lambda x: torch.sigmoid(x) * (scale_max_bound - scale_min_bound)
                + scale_min_bound
            )
            self.scaling_inverse_activation = lambda x: inverse_sigmoid(
                torch.relu((x - scale_min_bound) / (scale_max_bound - scale_min_bound))
            )
        else:
            self.scaling_activation = torch.exp
            self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation

        self.density_activation = torch.nn.Softplus()  # use softplus for [0, +inf]
        self.density_inverse_activation = inverse_softplus

        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, scale_bound=None):
        self._xyz = torch.empty(0)  # world coordinate
        self._scaling = torch.empty(0)  # 3d scale
        self._rotation = torch.empty(0)  # rotation expressed in quaternions
        self._density = torch.empty(0)  # density
        self._power = torch.empty(0)  # raw generalized-Gaussian exponent
        self.learnable_power_enabled = False
        self.power_active = False
        self.power_min = 2.0
        self.power_max = 4.0
        self.power_init = 2.001
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.residual_guided_split_enabled = False
        self.residual_score_accum = torch.empty(0)
        self.residual_direction_accum = torch.empty(0)
        self.residual_observations = torch.empty(0)
        self.optimizer = None
        self.spatial_lr_scale = 0
        self.scale_bound = scale_bound
        self.setup_functions()

    def capture(self):
        state = (
            self._xyz,
            self._scaling,
            self._rotation,
            self._density,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.scale_bound,
        )
        if self.residual_guided_split_enabled:
            state = state + (
                self.residual_score_accum,
                self.residual_direction_accum,
                self.residual_observations,
            )
        if self.learnable_power_enabled:
            state = state + (
                {
                    "learnable_gaussian_power": True,
                    "power": self._power,
                    "power_min": self.power_min,
                    "power_max": self.power_max,
                    "power_init": self.power_init,
                },
            )
        return state

    def restore(self, model_args, training_args):
        (
            self._xyz,
            self._scaling,
            self._rotation,
            self._density,
            self.max_radii2D,
            xyz_gradient_accum,
            denom,
            opt_dict,
            self.spatial_lr_scale,
            self.scale_bound,
        ) = model_args[:10]
        power_state = next(
            (
                item
                for item in model_args[10:]
                if isinstance(item, dict) and item.get("learnable_gaussian_power")
            ),
            None,
        )
        if power_state is not None:
            self._power = power_state["power"]
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        if self.residual_guided_split_enabled and len(model_args) >= 13:
            self.residual_score_accum = model_args[10]
            self.residual_direction_accum = model_args[11]
            self.residual_observations = model_args[12]
        self.optimizer.load_state_dict(opt_dict)
        self.setup_functions()  # Reset activation functions

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_density(self):
        return self.density_activation(self._density)

    @property
    def get_power(self):
        """Activated per-primitive exponent in [power_min, power_max]."""
        if not self.learnable_power_enabled:
            return self._xyz.new_full((self._xyz.shape[0], 1), 2.0)
        return self.power_min + (self.power_max - self.power_min) * torch.sigmoid(
            self._power
        )

    @property
    def get_power_parameter(self):
        """Tensor passed to CUDA; empty selects the byte-identical p=2 path."""
        if not self.learnable_power_enabled or not self.power_active:
            return self._xyz.new_empty((0, 1))
        return self.get_power

    def _raw_power_from_value(self, value, count, device=None, dtype=None):
        device = device or self._xyz.device
        dtype = dtype or self._xyz.dtype
        if torch.is_tensor(value):
            values = value.to(device=device, dtype=dtype).reshape(-1, 1)
            if values.shape[0] == 1:
                values = values.expand(int(count), 1)
            elif values.shape[0] != int(count):
                raise ValueError(
                    "Power tensor count does not match the requested count."
                )
            normalized = (values - self.power_min) / (
                self.power_max - self.power_min
            )
            normalized = normalized.clamp(EPS, 1.0 - EPS)
            return torch.log(normalized / (1.0 - normalized))
        normalized = (float(value) - self.power_min) / (
            self.power_max - self.power_min
        )
        normalized = min(max(normalized, EPS), 1.0 - EPS)
        raw = math.log(normalized / (1.0 - normalized))
        return torch.full((int(count), 1), raw, device=device, dtype=dtype)

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(
            self.get_scaling, scaling_modifier, self._rotation
        )

    def create_from_pcd(self, xyz, density, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale

        fused_point_cloud = torch.tensor(xyz).float().cuda()
        print(
            "Initialize gaussians from {} estimated points".format(
                fused_point_cloud.shape[0]
            )
        )
        fused_density = (
            self.density_inverse_activation(torch.tensor(density)).float().cuda()
        )
        dist = torch.sqrt(
            torch.clamp_min(
                distCUDA2(fused_point_cloud),
                0.001**2,
            )
        )
        if self.scale_bound is not None:
            dist = torch.clamp(
                dist, self.scale_bound[0] + EPS, self.scale_bound[1] - EPS
            )  # Avoid overflow

        scales = self.scaling_inverse_activation(dist)[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._density = nn.Parameter(fused_density.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        #! Generate one gaussian for debugging purpose
        if False:
            print("Initialize one gaussian")
            fused_xyz = (
                torch.tensor([[0.0, 0.0, 0.0]]).float().cuda()
            )  # position: [0,0,0]
            fused_density = self.density_inverse_activation(
                torch.tensor([[0.8]]).float().cuda()
            )  # density: 0.8
            scales = self.scaling_inverse_activation(
                torch.tensor([[0.5, 0.5, 0.5]]).float().cuda()
            )  # scale: 0.5
            rots = (
                torch.tensor([[1.0, 0.0, 0.0, 0.0]]).float().cuda()
            )  # quaternion: [1, 0, 0, 0]
            # rots = torch.tensor([[0.966, -0.259, 0, 0]]).float().cuda()
            self._xyz = nn.Parameter(fused_xyz.requires_grad_(True))
            self._scaling = nn.Parameter(scales.requires_grad_(True))
            self._rotation = nn.Parameter(rots.requires_grad_(True))
            self._density = nn.Parameter(fused_density.requires_grad_(True))
            self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def training_setup(self, training_args):
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        # The current experimental branch localizes births from a full 3D
        # ASTRA backprojection in train.py.  It does not use the legacy
        # per-Gaussian conservative-split accumulators.  Keeping those tensors
        # enabled changed CUDA allocator/atomic-reduction behavior before the
        # first experimental event, so the branch had already diverged from
        # the baseline by iteration 2000.  Leave the legacy state disabled so
        # iterations before the first residual birth follow the exact baseline
        # model and optimizer layout.
        self.residual_guided_split_enabled = False
        self.residual_score_accum = torch.empty(0, device="cuda")
        self.residual_direction_accum = torch.empty(0, device="cuda")
        self.residual_observations = torch.empty(0, device="cuda")
        self.learnable_power_enabled = bool(
            getattr(training_args, "learnable_gaussian_power", False)
        )
        self.power_from_iter = int(
            getattr(training_args, "gaussian_power_from_iter", 0)
        )
        self.power_active = self.learnable_power_enabled and self.power_from_iter <= 0
        self.power_min = float(getattr(training_args, "gaussian_power_min", 2.0))
        self.power_max = float(getattr(training_args, "gaussian_power_max", 4.0))
        self.power_init = float(getattr(training_args, "gaussian_power_init", 2.001))
        if not self.power_min < self.power_max:
            raise ValueError("gaussian_power_min must be smaller than gaussian_power_max")
        if not self.power_min < self.power_init < self.power_max:
            raise ValueError("gaussian_power_init must lie strictly inside its bounds")
        if self.learnable_power_enabled:
            if self._power.numel() == 0 or self._power.shape[0] != self.get_xyz.shape[0]:
                self._power = self._raw_power_from_value(
                    self.power_init, self.get_xyz.shape[0], device="cuda"
                )
            self._power = nn.Parameter(self._power.detach().requires_grad_(True))

        l = [
            {
                "params": [self._xyz],
                "lr": training_args.position_lr_init * self.spatial_lr_scale,
                "name": "xyz",
            },
            {
                "params": [self._density],
                "lr": training_args.density_lr_init * self.spatial_lr_scale,
                "name": "density",
            },
            {
                "params": [self._scaling],
                "lr": training_args.scaling_lr_init * self.spatial_lr_scale,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": training_args.rotation_lr_init * self.spatial_lr_scale,
                "name": "rotation",
            },
        ]
        if self.learnable_power_enabled:
            l.append(
                {
                    "params": [self._power],
                    "lr": training_args.gaussian_power_lr_init,
                    "name": "power",
                }
            )

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            max_steps=training_args.position_lr_max_steps,
        )
        self.density_scheduler_args = get_expon_lr_func(
            lr_init=training_args.density_lr_init * self.spatial_lr_scale,
            lr_final=training_args.density_lr_final * self.spatial_lr_scale,
            max_steps=training_args.density_lr_max_steps,
        )
        self.scaling_scheduler_args = get_expon_lr_func(
            lr_init=training_args.scaling_lr_init * self.spatial_lr_scale,
            lr_final=training_args.scaling_lr_final * self.spatial_lr_scale,
            max_steps=training_args.scaling_lr_max_steps,
        )
        self.rotation_scheduler_args = get_expon_lr_func(
            lr_init=training_args.rotation_lr_init * self.spatial_lr_scale,
            lr_final=training_args.rotation_lr_final * self.spatial_lr_scale,
            max_steps=training_args.rotation_lr_max_steps,
        )
        if self.learnable_power_enabled:
            self.power_scheduler_args = get_expon_lr_func(
                lr_init=training_args.gaussian_power_lr_init,
                lr_final=training_args.gaussian_power_lr_final,
                max_steps=training_args.gaussian_power_lr_max_steps,
            )

    def update_learning_rate(self, iteration):
        """Learning rate scheduling per step"""
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "density":
                lr = self.density_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "scaling":
                lr = self.scaling_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "rotation":
                lr = self.rotation_scheduler_args(iteration)
                param_group["lr"] = lr
            if param_group["name"] == "power":
                if iteration < self.power_from_iter:
                    param_group["lr"] = 0.0
                else:
                    param_group["lr"] = self.power_scheduler_args(
                        iteration - self.power_from_iter
                    )

    def update_power_activation(self, iteration):
        """Enable the generalized footprint only after the GS warm-up."""
        self.power_active = self.learnable_power_enabled and (
            int(iteration) >= self.power_from_iter
        )

    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        # All channels except the 3 DC
        l.append("density")
        for i in range(self._scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self._rotation.shape[1]):
            l.append("rot_{}".format(i))
        return l

    def save_ply(self, path):
        # We save pickle files to store more information

        mkdir_p(os.path.dirname(path))

        xyz = t2a(self._xyz)
        densities = t2a(self._density)
        scale = t2a(self._scaling)
        rotation = t2a(self._rotation)

        out = {
            "xyz": xyz,
            "density": densities,
            "scale": scale,
            "rotation": rotation,
            "scale_bound": self.scale_bound,
        }
        if self.learnable_power_enabled:
            out.update(
                {
                    "power": t2a(self._power),
                    "power_min": self.power_min,
                    "power_max": self.power_max,
                    "power_init": self.power_init,
                }
            )
        with open(path, "wb") as f:
            pickle.dump(out, f, pickle.HIGHEST_PROTOCOL)

    def reset_density(self, reset_density=1.0):
        densities_new = self.density_inverse_activation(
            torch.min(
                self.get_density, torch.ones_like(self.get_density) * reset_density
            )
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(densities_new, "density")
        self._density = optimizable_tensors["density"]

    def load_ply(self, path):
        # We load pickle file.
        with open(path, "rb") as f:
            data = pickle.load(f)

        self._xyz = nn.Parameter(
            torch.tensor(data["xyz"], dtype=torch.float, device="cuda").requires_grad_(
                True
            )
        )
        self._density = nn.Parameter(
            torch.tensor(
                data["density"], dtype=torch.float, device="cuda"
            ).requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.tensor(
                data["scale"], dtype=torch.float, device="cuda"
            ).requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(
                data["rotation"], dtype=torch.float, device="cuda"
            ).requires_grad_(True)
        )
        self.scale_bound = data["scale_bound"]
        if "power" in data:
            self._power = nn.Parameter(
                torch.tensor(
                    data["power"], dtype=torch.float, device="cuda"
                ).requires_grad_(True)
            )
            self.power_min = float(data.get("power_min", 2.0))
            self.power_max = float(data.get("power_max", 6.0))
            self.power_init = float(data.get("power_init", 2.2))
        self.setup_functions()  # Reset activation functions

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    (group["params"][0][mask].requires_grad_(True))
                )
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._density = optimizable_tensors["density"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.learnable_power_enabled:
            self._power = optimizable_tensors["power"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        if self.residual_guided_split_enabled:
            self.residual_score_accum = self.residual_score_accum[valid_points_mask]
            self.residual_direction_accum = self.residual_direction_accum[
                valid_points_mask
            ]
            self.residual_observations = self.residual_observations[
                valid_points_mask
            ]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)),
                    dim=0,
                )

                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_densities,
        new_scaling,
        new_rotation,
        new_max_radii2D,
        new_power=None,
    ):
        old_point_count = self.get_xyz.shape[0]
        d = {
            "xyz": new_xyz,
            "density": new_densities,
            "scaling": new_scaling,
            "rotation": new_rotation,
        }
        if self.learnable_power_enabled:
            if new_power is None:
                new_power = self._raw_power_from_value(
                    self.power_init, new_xyz.shape[0], device=new_xyz.device,
                    dtype=new_xyz.dtype
                )
            d["power"] = new_power

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._density = optimizable_tensors["density"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if self.learnable_power_enabled:
            self._power = optimizable_tensors["power"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.cat([self.max_radii2D, new_max_radii2D], dim=-1)
        if self.residual_guided_split_enabled:
            new_point_count = self.get_xyz.shape[0] - old_point_count
            self.residual_score_accum = torch.cat(
                [
                    self.residual_score_accum,
                    torch.zeros((new_point_count, 1), device="cuda"),
                ],
                dim=0,
            )
            self.residual_direction_accum = torch.cat(
                [
                    self.residual_direction_accum,
                    torch.zeros((new_point_count, 6), device="cuda"),
                ],
                dim=0,
            )
            self.residual_observations = torch.cat(
                [
                    self.residual_observations,
                    torch.zeros((new_point_count, 1), device="cuda"),
                ],
                dim=0,
            )

    def add_residual_birth_gaussians(self, xyz, density, scale):
        """Append newly localized Gaussians without replacing existing ones.

        The caller supplies activated physical parameters in normalized scene
        coordinates.  This method converts them to the model's internal
        parameterization and attaches them to the existing Adam optimizer.
        """
        if not torch.is_tensor(xyz):
            xyz = torch.as_tensor(xyz, dtype=self.get_xyz.dtype, device="cuda")
        else:
            xyz = xyz.to(device="cuda", dtype=self.get_xyz.dtype)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError("Residual-birth xyz must have shape [N, 3].")
        count = int(xyz.shape[0])
        if count == 0:
            return 0

        if not torch.is_tensor(density):
            density = torch.as_tensor(
                density, dtype=self.get_density.dtype, device="cuda"
            )
        else:
            density = density.to(device="cuda", dtype=self.get_density.dtype)
        density = density.reshape(-1, 1)
        if density.shape[0] != count:
            raise ValueError("Residual-birth density must contain one value per point.")
        density = density.clamp_min(EPS)

        if not torch.is_tensor(scale):
            scale = torch.as_tensor(
                scale, dtype=self.get_scaling.dtype, device="cuda"
            )
        else:
            scale = scale.to(device="cuda", dtype=self.get_scaling.dtype)
        if scale.ndim == 0:
            scale = scale.repeat(count, 3)
        elif scale.ndim == 1 and scale.numel() == 3:
            scale = scale.unsqueeze(0).repeat(count, 1)
        elif scale.ndim == 1 and scale.numel() == count:
            scale = scale[:, None].repeat(1, 3)
        if scale.shape != (count, 3):
            raise ValueError("Residual-birth scale must broadcast to shape [N, 3].")
        if self.scale_bound is not None:
            scale = scale.clamp(
                min=float(self.scale_bound[0]) + EPS,
                max=float(self.scale_bound[1]) - EPS,
            )
        else:
            scale = scale.clamp_min(EPS)

        new_density = self.density_inverse_activation(density)
        new_scaling = self.scaling_inverse_activation(scale)
        new_rotation = torch.zeros((count, 4), device="cuda", dtype=xyz.dtype)
        new_rotation[:, 0] = 1.0
        new_max_radii2D = torch.zeros((count,), device="cuda", dtype=xyz.dtype)
        self.densification_postfix(
            xyz,
            new_density,
            new_scaling,
            new_rotation,
            new_max_radii2D,
            self._raw_power_from_value(self.power_init, count, device=xyz.device, dtype=xyz.dtype)
            if self.learnable_power_enabled
            else None,
        )
        return count

    def densify_and_split(self, grads, grad_threshold, densify_scale_threshold, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values > densify_scale_threshold,
        )

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[
            selected_pts_mask
        ].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        # new_density = self._density[selected_pts_mask].repeat(N, 1)
        new_density = self.density_inverse_activation(
            self.get_density[selected_pts_mask].repeat(N, 1) * (1 / N)
        )
        new_max_radii2D = self.max_radii2D[selected_pts_mask].repeat(N)
        new_power = (
            self._power[selected_pts_mask].repeat(N, 1)
            if self.learnable_power_enabled
            else None
        )

        self.densification_postfix(
            new_xyz,
            new_density,
            new_scaling,
            new_rotation,
            new_max_radii2D,
            new_power,
        )

        prune_filter = torch.cat(
            (
                selected_pts_mask,
                torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool),
            )
        )
        self.prune_points(prune_filter)

    def densify_and_conservative_split(
        self,
        grads,
        grad_threshold,
        densify_scale_threshold,
        split_scale_factor=0.70,
        split_fraction=0.002,
        max_num_gaussians=None,
    ):
        """Replace one broad Gaussian by two moment- and mass-matched children.

        The original splitter samples two arbitrary 3D offsets, shrinks all
        three scales, and divides peak density by two.  For an attenuation
        Gaussian that operation loses most of the integrated mass.  Here the
        children are placed symmetrically along the parent's largest principal
        axis.  Their mixture exactly preserves the parent's center, covariance
        and integrated attenuation before subsequent optimization.
        """
        kappa = float(split_scale_factor)
        if not 0.0 < kappa < 1.0:
            raise ValueError("conservative split scale must be in (0, 1)")
        if not 0.0 < split_fraction <= 1.0:
            raise ValueError("conservative split fraction must be in (0, 1]")

        point_count = int(self.get_xyz.shape[0])
        padded_grad = torch.zeros(point_count, device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()
        scaling = self.get_scaling
        selected_mask = (
            (padded_grad >= grad_threshold)
            & (torch.max(scaling, dim=1).values > densify_scale_threshold)
        )
        candidates = torch.nonzero(selected_mask, as_tuple=False).squeeze(1)
        candidate_count = int(candidates.numel())
        fraction_limit = max(1, int(math.ceil(point_count * split_fraction)))
        capacity = (
            max(0, int(max_num_gaussians) - point_count)
            if max_num_gaussians
            else candidate_count
        )
        selected_count = min(candidate_count, fraction_limit, capacity)
        if selected_count == 0:
            return {
                "selected": 0,
                "candidates": candidate_count,
                "mass_relative_error": 0.0,
                "mean_relative_error": 0.0,
                "covariance_relative_error": 0.0,
            }

        # Prefer a broad Gaussian with a large projection gradient.  The size
        # factor prevents already-small high-gradient primitives from consuming
        # the limited refinement budget.
        priority = padded_grad * torch.max(scaling, dim=1).values
        ranking = torch.topk(priority[candidates], selected_count).indices
        selected = candidates[ranking]
        selected_mask = torch.zeros(point_count, device="cuda", dtype=torch.bool)
        selected_mask[selected] = True

        parent_scaling = scaling[selected]
        parent_rotation_raw = self._rotation[selected]
        parent_rotation = build_rotation(parent_rotation_raw)
        split_axis_local = torch.argmax(parent_scaling, dim=1)
        batch = torch.arange(selected_count, device="cuda")
        split_axis_world = parent_rotation[
            batch, :, split_axis_local
        ]
        parent_axis_scale = parent_scaling[
            batch, split_axis_local
        ]

        # For a symmetric equal-mass mixture, offset^2 + child_variance must
        # equal parent_variance along the split direction.
        offset_length = parent_axis_scale * math.sqrt(1.0 - kappa**2)
        offsets = split_axis_world * offset_length.unsqueeze(1)
        parent_xyz = self.get_xyz[selected]
        new_xyz = torch.stack(
            [parent_xyz - offsets, parent_xyz + offsets], dim=1
        ).reshape(-1, 3)

        child_scaling = parent_scaling.clone()
        child_scaling[batch, split_axis_local] *= kappa
        repeated_child_scaling = child_scaling.repeat_interleave(2, dim=0)
        new_scaling = self.scaling_inverse_activation(repeated_child_scaling)
        new_rotation = parent_rotation_raw.repeat_interleave(2, dim=0)

        # Gaussian integrated attenuation is proportional to
        # density * prod(scales).  Each child has kappa times the parent volume.
        parent_density = self.get_density[selected]
        child_density = parent_density / (2.0 * kappa)
        repeated_child_density = child_density.repeat_interleave(2, dim=0)
        new_density = self.density_inverse_activation(repeated_child_density)
        new_max_radii2D = self.max_radii2D[selected].repeat_interleave(2)
        new_power = (
            self._power[selected].repeat_interleave(2, dim=0)
            if self.learnable_power_enabled
            else None
        )

        parent_mass = parent_density.squeeze(1) * parent_scaling.prod(dim=1)
        child_mass = (
            repeated_child_density.squeeze(1)
            * repeated_child_scaling.prod(dim=1)
        ).reshape(selected_count, 2).sum(dim=1)
        mass_relative_error = torch.abs(child_mass - parent_mass) / (
            torch.abs(parent_mass).clamp_min(EPS)
        )

        recovered_mean = new_xyz.reshape(selected_count, 2, 3).mean(dim=1)
        mean_relative_error = torch.linalg.vector_norm(
            recovered_mean - parent_xyz, dim=1
        ) / parent_axis_scale.clamp_min(EPS)

        parent_covariance = torch.bmm(
            parent_rotation * parent_scaling.square().unsqueeze(1),
            parent_rotation.transpose(1, 2),
        )
        child_covariance = torch.bmm(
            parent_rotation * child_scaling.square().unsqueeze(1),
            parent_rotation.transpose(1, 2),
        )
        offset_outer = torch.bmm(
            offsets.unsqueeze(2), offsets.unsqueeze(1)
        )
        recovered_covariance = child_covariance + offset_outer
        covariance_relative_error = torch.linalg.matrix_norm(
            recovered_covariance - parent_covariance, dim=(-2, -1)
        ) / torch.linalg.matrix_norm(
            parent_covariance, dim=(-2, -1)
        ).clamp_min(EPS)

        self.densification_postfix(
            new_xyz,
            new_density,
            new_scaling,
            new_rotation,
            new_max_radii2D,
            new_power,
        )
        prune_filter = torch.cat(
            [
                selected_mask,
                torch.zeros(
                    2 * selected_count, device="cuda", dtype=torch.bool
                ),
            ]
        )
        self.prune_points(prune_filter)
        return {
            "selected": selected_count,
            "candidates": candidate_count,
            "mass_relative_error": float(mass_relative_error.mean().item()),
            "mean_relative_error": float(mean_relative_error.mean().item()),
            "covariance_relative_error": float(
                covariance_relative_error.mean().item()
            ),
        }

    @torch.no_grad()
    def edge_normal_asymmetric_split(
        self,
        selected,
        world_normals,
        plus_weights,
        split_scale_factor,
        child_power_value=None,
    ):
        """Replace boundary primitives by a one-sided, moment-matched pair.

        The two child masses need not be equal. Their offsets are chosen so the
        weighted mean and covariance exactly recover the parent while allowing
        more attenuation to reside on the material side of a discontinuity.
        """
        selected = selected.reshape(-1).long()
        selected_count = int(selected.numel())
        point_count = int(self.get_xyz.shape[0])
        if selected_count == 0:
            return {
                "selected": 0,
                "points_before": point_count,
                "points_after": point_count,
                "mass_relative_error": 0.0,
                "mean_relative_error": 0.0,
                "covariance_relative_error": 0.0,
                "plus_weight_mean": 0.5,
            }

        kappa = float(split_scale_factor)
        if not 0.0 < kappa < 1.0:
            raise ValueError("edge split scale must be in (0, 1)")
        normals = torch.nn.functional.normalize(world_normals, dim=1)
        plus_weight = plus_weights.reshape(-1).clamp(0.05, 0.95)
        minus_weight = 1.0 - plus_weight

        parent_xyz = self.get_xyz[selected]
        parent_scaling = self.get_scaling[selected]
        parent_rotation_raw = self._rotation[selected]
        parent_rotation = build_rotation(parent_rotation_raw)
        parent_density = self.get_density[selected]
        normal_local = torch.bmm(
            parent_rotation.transpose(1, 2), normals.unsqueeze(-1)
        ).squeeze(-1)
        inverse_normal_variance = torch.sum(
            normal_local.square() / parent_scaling.square().clamp_min(EPS**2),
            dim=1,
        )
        effective_normal_scale = torch.rsqrt(
            inverse_normal_variance.clamp_min(EPS)
        )
        parent_covariance = torch.bmm(
            parent_rotation * parent_scaling.square().unsqueeze(1),
            parent_rotation.transpose(1, 2),
        )
        beta = (1.0 - kappa**2) * effective_normal_scale.square()
        normal_outer = torch.bmm(normals.unsqueeze(2), normals.unsqueeze(1))
        child_covariance = parent_covariance - beta[:, None, None] * normal_outer
        scale_floor = (
            float(self.scale_bound[0]) * 1.001
            if self.scale_bound is not None
            else EPS
        )
        child_eigenvalues, child_rotation = torch.linalg.eigh(child_covariance)
        child_eigenvalues = child_eigenvalues.clamp_min(scale_floor**2)
        reflection = torch.linalg.det(child_rotation) < 0.0
        child_rotation[reflection, :, -1] *= -1.0
        child_scaling = torch.sqrt(child_eigenvalues)
        child_quaternion = rotation_matrix_to_quaternion(child_rotation)

        # Unequal child masses require unequal offsets. These formulas satisfy
        # w_minus*d_minus + w_plus*d_plus = 0 and
        # w_minus*d_minus^2 + w_plus*d_plus^2 = beta exactly.
        base_offset = torch.sqrt(beta.clamp_min(0.0))
        minus_offset = -base_offset * torch.sqrt(
            plus_weight / minus_weight.clamp_min(EPS)
        )
        plus_offset = base_offset * torch.sqrt(
            minus_weight / plus_weight.clamp_min(EPS)
        )
        child_minus_xyz = parent_xyz + normals * minus_offset[:, None]
        child_plus_xyz = parent_xyz + normals * plus_offset[:, None]
        new_xyz = torch.stack([child_minus_xyz, child_plus_xyz], dim=1).reshape(-1, 3)
        repeated_child_scaling = child_scaling.repeat_interleave(2, dim=0)
        new_scaling = self.scaling_inverse_activation(repeated_child_scaling)
        new_rotation = child_quaternion.repeat_interleave(2, dim=0)

        parent_volume_factor = parent_scaling.prod(dim=1, keepdim=True)
        child_volume_factor = child_scaling.prod(dim=1, keepdim=True)
        child_weights = torch.stack([minus_weight, plus_weight], dim=1).reshape(-1, 1)
        repeated_parent_mass = (
            parent_density * parent_volume_factor
        ).repeat_interleave(2, dim=0)
        child_density = (
            repeated_parent_mass
            * child_weights
            / child_volume_factor.repeat_interleave(2, dim=0).clamp_min(EPS)
        )
        new_density = self.density_inverse_activation(child_density)
        new_max_radii2D = self.max_radii2D[selected].repeat_interleave(2)
        if self.learnable_power_enabled:
            if child_power_value is None:
                new_power = self._power[selected].repeat_interleave(2, dim=0)
            else:
                if torch.is_tensor(child_power_value):
                    child_power_value = child_power_value.reshape(-1).repeat_interleave(2)
                new_power = self._raw_power_from_value(
                    child_power_value,
                    2 * selected_count,
                    device=parent_xyz.device,
                    dtype=parent_xyz.dtype,
                )
        else:
            new_power = None

        parent_mass = parent_density.squeeze(1) * parent_volume_factor.squeeze(1)
        recovered_mass = (
            child_density.squeeze(1) * repeated_child_scaling.prod(dim=1)
        ).reshape(selected_count, 2).sum(dim=1)
        child_xyz_pair = new_xyz.reshape(selected_count, 2, 3)
        recovered_mean = (
            child_xyz_pair
            * torch.stack([minus_weight, plus_weight], dim=1)[:, :, None]
        ).sum(dim=1)
        offset_outer_minus = torch.bmm(
            (normals * minus_offset[:, None]).unsqueeze(2),
            (normals * minus_offset[:, None]).unsqueeze(1),
        )
        offset_outer_plus = torch.bmm(
            (normals * plus_offset[:, None]).unsqueeze(2),
            (normals * plus_offset[:, None]).unsqueeze(1),
        )
        recovered_covariance = (
            child_covariance
            + minus_weight[:, None, None] * offset_outer_minus
            + plus_weight[:, None, None] * offset_outer_plus
        )

        parent_mask = torch.zeros(point_count, device="cuda", dtype=torch.bool)
        parent_mask[selected] = True
        self.densification_postfix(
            new_xyz,
            new_density,
            new_scaling,
            new_rotation,
            new_max_radii2D,
            new_power,
        )
        prune_mask = torch.cat(
            [
                parent_mask,
                torch.zeros(2 * selected_count, device="cuda", dtype=torch.bool),
            ]
        )
        self.prune_points(prune_mask)

        mass_relative_error = torch.abs(recovered_mass - parent_mass) / (
            parent_mass.abs().clamp_min(EPS)
        )
        mean_relative_error = torch.linalg.vector_norm(
            recovered_mean - parent_xyz, dim=1
        ) / effective_normal_scale.clamp_min(EPS)
        covariance_relative_error = torch.linalg.matrix_norm(
            recovered_covariance - parent_covariance, dim=(-2, -1)
        ) / torch.linalg.matrix_norm(
            parent_covariance, dim=(-2, -1)
        ).clamp_min(EPS)
        return {
            "selected": selected_count,
            "points_before": point_count,
            "points_after": int(self.get_xyz.shape[0]),
            "mass_relative_error": float(mass_relative_error.mean().item()),
            "mean_relative_error": float(mean_relative_error.mean().item()),
            "covariance_relative_error": float(
                covariance_relative_error.mean().item()
            ),
            "plus_weight_mean": float(plus_weight.mean().item()),
            "plus_weight_abs_offset_mean": float(
                torch.abs(plus_weight - 0.5).mean().item()
            ),
        }

    def densify_and_clone(self, grads, grad_threshold, densify_scale_threshold):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(
            torch.norm(grads, dim=-1) >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values <= densify_scale_threshold,
        )

        new_xyz = self._xyz[selected_pts_mask]
        # new_densities = self._density[selected_pts_mask]
        new_densities = self.density_inverse_activation(
            self.get_density[selected_pts_mask] * 0.5
        )
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_max_radii2D = self.max_radii2D[selected_pts_mask]
        new_power = (
            self._power[selected_pts_mask]
            if self.learnable_power_enabled
            else None
        )

        self._density[selected_pts_mask] = new_densities

        self.densification_postfix(
            new_xyz,
            new_densities,
            new_scaling,
            new_rotation,
            new_max_radii2D,
            new_power,
        )

    def densify_and_prune(
        self,
        max_grad,
        min_density,
        max_screen_size,
        max_scale,
        max_num_gaussians,
        densify_scale_threshold,
        bbox=None,
        conservative_split=False,
        conservative_split_scale=0.70,
        conservative_split_fraction=0.002,
    ):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        # Densify Gaussians if Gaussians are fewer than threshold
        if densify_scale_threshold:
            if not max_num_gaussians or (
                max_num_gaussians and grads.shape[0] < max_num_gaussians
            ):
                self.densify_and_clone(grads, max_grad, densify_scale_threshold)
                if conservative_split:
                    split_stats = self.densify_and_conservative_split(
                        grads,
                        max_grad,
                        densify_scale_threshold,
                        conservative_split_scale,
                        conservative_split_fraction,
                        max_num_gaussians,
                    )
                else:
                    self.densify_and_split(
                        grads, max_grad, densify_scale_threshold
                    )
                    split_stats = None
            else:
                split_stats = None
        else:
            split_stats = None

        # Prune gaussians with too small density
        prune_mask = (self.get_density < min_density).squeeze()
        # Prune gaussians outside the bbox
        if bbox is not None:
            xyz = self.get_xyz
            prune_mask_xyz = (
                (xyz[:, 0] < bbox[0, 0])
                | (xyz[:, 0] > bbox[1, 0])
                | (xyz[:, 1] < bbox[0, 1])
                | (xyz[:, 1] > bbox[1, 1])
                | (xyz[:, 2] < bbox[0, 2])
                | (xyz[:, 2] > bbox[1, 2])
            )

            prune_mask = prune_mask | prune_mask_xyz

        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            prune_mask = torch.logical_or(prune_mask, big_points_vs)
        if max_scale:
            big_points_ws = self.get_scaling.max(dim=1).values > max_scale
            prune_mask = torch.logical_or(prune_mask, big_points_ws)
        self.prune_points(prune_mask)

        torch.cuda.empty_cache()

        return grads, split_stats

    def reset_residual_guided_stats(self):
        if not self.residual_guided_split_enabled:
            return
        self.residual_score_accum.zero_()
        self.residual_direction_accum.zero_()
        self.residual_observations.zero_()

    def add_residual_guided_stats(
        self,
        viewspace_point_tensor,
        update_filter,
        full_proj_transform,
    ):
        """Backproject the 2D projection-loss gradient to a world-space direction.

        The rasterizer returns dL/d(ndc_x, ndc_y) in ``viewspace_point_tensor``.
        For each visible Gaussian, this method evaluates the projective Jacobian
        at its center and accumulates J^T g.  The outer product is accumulated
        rather than the signed vector so opposite scan views do not cancel.
        """
        if not self.residual_guided_split_enabled:
            return
        if viewspace_point_tensor.grad is None or not torch.any(update_filter):
            return

        indices = torch.nonzero(update_filter, as_tuple=False).squeeze(1)
        xyz = self.get_xyz[indices]
        ones = torch.ones((xyz.shape[0], 1), device=xyz.device, dtype=xyz.dtype)
        xyz_h = torch.cat([xyz, ones], dim=1)
        matrix = full_proj_transform.to(device=xyz.device, dtype=xyz.dtype)
        clip = xyz_h @ matrix

        w = clip[:, 3]
        signed_eps = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w)) * EPS
        w_safe = torch.where(torch.abs(w) < EPS, signed_eps, w)
        inv_w2 = 1.0 / (w_safe * w_safe)

        # Row-vector convention: clip = [x, y, z, 1] @ full_proj_transform.
        jac_u = (
            matrix[:3, 0].unsqueeze(0) * w_safe.unsqueeze(1)
            - clip[:, 0].unsqueeze(1) * matrix[:3, 3].unsqueeze(0)
        ) * inv_w2.unsqueeze(1)
        jac_v = (
            matrix[:3, 1].unsqueeze(0) * w_safe.unsqueeze(1)
            - clip[:, 1].unsqueeze(1) * matrix[:3, 3].unsqueeze(0)
        ) * inv_w2.unsqueeze(1)

        grad_uv = viewspace_point_tensor.grad[indices, :2]
        grad_world = (
            jac_u * grad_uv[:, 0:1] + jac_v * grad_uv[:, 1:2]
        )
        magnitude = torch.linalg.vector_norm(grad_world, dim=1, keepdim=True)
        direction = grad_world / magnitude.clamp_min(EPS)
        weight = magnitude
        dx, dy, dz = direction.unbind(dim=1)
        outer_compact = torch.stack(
            [dx * dx, dx * dy, dx * dz, dy * dy, dy * dz, dz * dz],
            dim=1,
        )

        self.residual_score_accum[indices] += magnitude
        self.residual_direction_accum[indices] += outer_compact * weight
        self.residual_observations[indices] += 1

    def residual_guided_conservative_split(
        self,
        grad_threshold,
        max_num_gaussians,
        split_fraction,
        split_scale_factor,
        direction_consistency,
        min_observations,
        min_split_scale,
    ):
        """Split high-residual Gaussians along an arbitrary world direction.

        For residual direction d, the child covariance is the rank-one update
        Sigma_c = Sigma - beta*d*d^T, where
        beta=(1-k^2)/(d^T Sigma^-1 d). Children at +/-sqrt(beta)*d reproduce
        the parent's covariance as a mixture. Their density is derived from
        the actual covariance determinant, so integrated attenuation is also
        conserved up to floating-point precision.
        """
        empty_stats = {
            "selected": 0,
            "candidates": 0,
            "points_before": int(self.get_xyz.shape[0]),
            "points_after": int(self.get_xyz.shape[0]),
            "mass_relative_error": 0.0,
            "second_moment_relative_error": 0.0,
            "mean_score": 0.0,
            "mean_priority": 0.0,
            "mean_consistency": 0.0,
            "mean_effective_scale": 0.0,
            "minimum_selected_score": 0.0,
            "mean_abs_world_direction_x": 0.0,
            "mean_abs_world_direction_y": 0.0,
            "mean_abs_world_direction_z": 0.0,
        }
        if not self.residual_guided_split_enabled or self.get_xyz.shape[0] == 0:
            return empty_stats

        observations = self.residual_observations.squeeze(1)
        score = self.residual_score_accum.squeeze(1) / observations.clamp_min(1.0)
        compact = self.residual_direction_accum
        direction_matrix = torch.zeros(
            (compact.shape[0], 3, 3), device=compact.device, dtype=compact.dtype
        )
        direction_matrix[:, 0, 0] = compact[:, 0]
        direction_matrix[:, 0, 1] = direction_matrix[:, 1, 0] = compact[:, 1]
        direction_matrix[:, 0, 2] = direction_matrix[:, 2, 0] = compact[:, 2]
        direction_matrix[:, 1, 1] = compact[:, 3]
        direction_matrix[:, 1, 2] = direction_matrix[:, 2, 1] = compact[:, 4]
        direction_matrix[:, 2, 2] = compact[:, 5]

        eigenvalues, eigenvectors = torch.linalg.eigh(direction_matrix)
        principal_direction = eigenvectors[:, :, -1]
        consistency = eigenvalues[:, -1] / eigenvalues.sum(dim=1).clamp_min(EPS)

        rotations = build_rotation(self._rotation)
        direction_local = torch.bmm(
            rotations.transpose(1, 2), principal_direction.unsqueeze(-1)
        ).squeeze(-1)
        scaling = self.get_scaling
        inverse_direction_variance = torch.sum(
            direction_local.square() / scaling.square().clamp_min(EPS**2),
            dim=1,
        )
        effective_scale = torch.rsqrt(inverse_direction_variance.clamp_min(EPS))

        kappa = float(split_scale_factor)
        scale_floor = (
            float(self.scale_bound[0]) * 1.001
            if self.scale_bound is not None
            else EPS
        )
        eligible = (
            (observations >= min_observations)
            & (score >= grad_threshold)
            & (consistency >= direction_consistency)
            & (effective_scale * kappa >= min_split_scale)
            & (scaling.min(dim=1).values * kappa >= scale_floor)
        )
        eligible_indices = torch.nonzero(eligible, as_tuple=False).squeeze(1)
        candidate_count = int(eligible_indices.numel())
        if candidate_count == 0:
            self.reset_residual_guided_stats()
            empty_stats["candidates"] = 0
            return empty_stats

        point_count = self.get_xyz.shape[0]
        fraction_limit = max(1, int(math.ceil(point_count * split_fraction)))
        capacity = (
            max_num_gaussians - point_count
            if max_num_gaussians
            else candidate_count
        )
        selected_count = min(candidate_count, fraction_limit, max(0, capacity))
        if selected_count == 0:
            self.reset_residual_guided_stats()
            empty_stats["candidates"] = candidate_count
            return empty_stats

        # Residual alone favors already-small, high-gradient primitives. The
        # product below targets residual-bearing Gaussians that still have
        # spatial extent available for meaningful refinement.
        priority = score * effective_scale
        ranked = torch.topk(priority[eligible_indices], selected_count).indices
        selected = eligible_indices[ranked]
        selected_direction = principal_direction[selected]
        selected_scaling = scaling[selected]
        selected_rotations = rotations[selected]
        selected_effective_scale = effective_scale[selected]

        parent_covariance = torch.bmm(
            selected_rotations * selected_scaling.square().unsqueeze(1),
            selected_rotations.transpose(1, 2),
        )
        beta = (1.0 - kappa**2) * selected_effective_scale.square()
        direction_outer = torch.bmm(
            selected_direction.unsqueeze(2), selected_direction.unsqueeze(1)
        )
        child_covariance = parent_covariance - beta[:, None, None] * direction_outer
        child_eigenvalues, child_rotation = torch.linalg.eigh(child_covariance)
        child_eigenvalues = child_eigenvalues.clamp_min(scale_floor**2)

        # eigh may return a reflection. Flipping one eigenvector preserves the
        # covariance while producing a proper rotation for the quaternion.
        reflection = torch.linalg.det(child_rotation) < 0
        child_rotation[reflection, :, -1] *= -1.0
        child_scaling = torch.sqrt(child_eigenvalues)
        child_quaternion = rotation_matrix_to_quaternion(child_rotation)

        offset_length = torch.sqrt(beta.clamp_min(0.0))
        offsets = selected_direction * offset_length.unsqueeze(1)

        parent_xyz = self.get_xyz[selected]
        new_xyz = torch.stack([parent_xyz - offsets, parent_xyz + offsets], dim=1)
        new_xyz = new_xyz.reshape(-1, 3)

        new_scaling = self.scaling_inverse_activation(
            child_scaling.repeat_interleave(2, dim=0)
        )
        new_rotation = child_quaternion.repeat_interleave(2, dim=0)

        parent_density = self.get_density[selected]
        parent_volume_factor = selected_scaling.prod(dim=1, keepdim=True)
        child_volume_factor = child_scaling.prod(dim=1, keepdim=True)
        child_density = (
            parent_density * parent_volume_factor / (2.0 * child_volume_factor)
        )
        new_density = self.density_inverse_activation(
            child_density.repeat_interleave(2, dim=0)
        )
        new_max_radii2D = self.max_radii2D[selected].repeat_interleave(2)
        new_power = (
            self._power[selected].repeat_interleave(2, dim=0)
            if self.learnable_power_enabled
            else None
        )

        mass_before = torch.sum(parent_density.squeeze(1) * parent_volume_factor.squeeze(1))
        mass_after = torch.sum(
            child_density.repeat_interleave(2, dim=0).squeeze(1)
            * child_scaling.repeat_interleave(2, dim=0).prod(dim=1)
        )
        recovered_covariance = child_covariance + beta[:, None, None] * direction_outer
        second_moment_relative_error = torch.linalg.matrix_norm(
            recovered_covariance - parent_covariance, dim=(-2, -1)
        ) / torch.linalg.matrix_norm(parent_covariance, dim=(-2, -1)).clamp_min(EPS)

        parent_mask = torch.zeros(point_count, device="cuda", dtype=torch.bool)
        parent_mask[selected] = True
        self.densification_postfix(
            new_xyz,
            new_density,
            new_scaling,
            new_rotation,
            new_max_radii2D,
            new_power,
        )
        prune_mask = torch.cat(
            [
                parent_mask,
                torch.zeros(2 * selected_count, device="cuda", dtype=torch.bool),
            ]
        )
        self.prune_points(prune_mask)
        self.reset_residual_guided_stats()

        mass_relative_error = torch.abs(mass_after - mass_before) / torch.abs(
            mass_before
        ).clamp_min(EPS)
        mean_abs_world_direction = torch.abs(principal_direction[selected]).mean(dim=0)
        return {
            "selected": selected_count,
            "candidates": candidate_count,
            "points_before": int(point_count),
            "points_after": int(self.get_xyz.shape[0]),
            "mass_relative_error": float(mass_relative_error.item()),
            "second_moment_relative_error": float(
                second_moment_relative_error.mean().item()
            ),
            "mean_score": float(score[selected].mean().item()),
            "mean_priority": float(priority[selected].mean().item()),
            "mean_consistency": float(consistency[selected].mean().item()),
            "mean_effective_scale": float(
                selected_effective_scale.mean().item()
            ),
            "minimum_selected_score": float(score[selected].min().item()),
            "mean_abs_world_direction_x": float(
                mean_abs_world_direction[0].item()
            ),
            "mean_abs_world_direction_y": float(
                mean_abs_world_direction[1].item()
            ),
            "mean_abs_world_direction_z": float(
                mean_abs_world_direction[2].item()
            ),
        }

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter, :2], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1
