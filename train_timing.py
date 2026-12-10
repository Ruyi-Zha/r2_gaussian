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
import os.path as osp
import copy
import math
import shutil
import time
import torch
import torch.nn.functional as F
from random import randint
import sys
from tqdm import tqdm
from argparse import ArgumentParser
import numpy as np
import yaml
from PIL import Image

sys.path.append("./")
from r2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams
from r2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian
from r2_gaussian.utils.general_utils import safe_state
from r2_gaussian.utils.gaussian_utils import build_rotation
from r2_gaussian.utils.cfg_utils import load_config
from r2_gaussian.utils.log_utils import prepare_output_and_logger
from r2_gaussian.dataset import Scene
from r2_gaussian.utils.loss_utils import (
    edge_preserving_tv_3d_loss,
    gradient_l1_2d_loss,
    l1_loss,
    ssim,
    tv_3d_loss,
)
from r2_gaussian.utils.image_utils import metric_vol, metric_proj
from r2_gaussian.utils.plot_utils import show_two_slice
from r2_gaussian.utils.line_ct_utils import (
    backproject_line_correction,
    backproject_line_residual,
    forward_project_line_scene,
)
from timing_utils import PhaseTimer


def scale_to_uint8(
    img: np.ndarray, value_min: float, value_max: float
) -> np.ndarray:
    """Map fixed numeric limits to grayscale so different slices are comparable."""
    img = np.asarray(img, dtype=np.float32)
    value_range = float(value_max) - float(value_min)
    if value_range < 1e-8:
        return np.zeros(img.shape, dtype=np.uint8, order="C")
    scaled = (img - float(value_min)) / value_range
    scaled = (scaled * 255.0).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(scaled)


def save_uint8_bmp(path: str, img: np.ndarray) -> None:
    """Save a grayscale BMP without relying on OpenCV's NumPy ABI wrapper."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    Image.fromarray(img, mode="L").save(path, format="BMP")


def format_elapsed_time(total_seconds: float) -> str:
    """Format cumulative optimization time for use in directory names."""
    total_seconds = max(0, int(round(float(total_seconds))))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}h{minutes:02d}m{seconds:02d}s"
    return f"{minutes:02d}m{seconds:02d}s"


def reset_output_directory_for_fresh_run(model_path: str, start_checkpoint) -> None:
    """Remove exactly one existing experiment directory before a fresh run.

    Automatic deletion is deliberately restricted to a child of the repository's
    ``output`` directory.  Checkpoint continuation keeps the directory intact.
    """
    if not model_path:
        return
    if start_checkpoint is not None:
        print("Resume mode: keep the existing output directory.")
        return

    project_root = osp.dirname(osp.realpath(__file__))
    output_root = osp.realpath(osp.join(project_root, "output"))
    target = osp.realpath(osp.abspath(model_path))
    if target == output_root or osp.commonpath([output_root, target]) != output_root:
        raise ValueError(
            "Automatic output replacement is allowed only for a child directory "
            f"of {output_root}. Received: {target}"
        )
    if osp.isdir(target):
        shutil.rmtree(target)
        print(f"Removed previous experiment output: {target}")


@torch.no_grad()
def residual_backprojection_birth(
    scene, gaussians, pipe, opt, reference_residual_energy=None
):
    """Create Gaussians at multiview-consistent positive residual peaks."""
    scanner_cfg = scene.scanner_cfg
    if scanner_cfg.get("trajectory") != "line":
        raise ValueError(
            "Residual-backprojection birth currently requires trajectory: line."
        )

    cameras = scene.getTrainCameras()
    residual_views = []
    support_views = []
    positions = []
    positive_sum = 0.0
    positive_max = 0.0
    positive_pixels = 0
    total_pixels = 0

    # Render every measured view with the current model.  Only positive
    # residual means missing attenuation and is therefore allowed to create a
    # new positive-density primitive.
    for camera in cameras:
        prediction = render(camera, gaussians, pipe)["render"]
        positive = torch.clamp(camera.original_image - prediction, min=0.0)
        flat_positive = positive[positive > 0.0]
        support = torch.zeros_like(positive)
        if flat_positive.numel() > 0:
            threshold = torch.quantile(
                flat_positive, float(opt.residual_birth_view_quantile)
            )
            support = (positive >= threshold).to(positive.dtype)
            positive_sum += float(positive.sum().item())
            positive_max = max(positive_max, float(positive.max().item()))
            positive_pixels += int(flat_positive.numel())
        total_pixels += int(positive.numel())
        residual_views.append(
            np.ascontiguousarray(positive.squeeze(0).cpu().numpy(), dtype=np.float32)
        )
        support_views.append(
            np.ascontiguousarray(support.squeeze(0).cpu().numpy(), dtype=np.float32)
        )
        positions.append(float(camera.angle))
        del prediction, positive, support, flat_positive

    positive_residual_mean = positive_sum / max(positive_pixels, 1)
    positive_residual_energy = positive_sum / max(total_pixels, 1)
    if reference_residual_energy is None:
        reference_residual_energy = max(positive_residual_energy, 1.0e-12)
    signal_ratio = float(
        np.clip(
            positive_residual_energy / max(reference_residual_energy, 1.0e-12),
            0.0,
            1.0,
        )
    )
    density_signal_scale = signal_ratio ** float(
        opt.residual_birth_density_power
    )
    adaptive_count = int(
        np.ceil(
            int(opt.residual_birth_count)
            * signal_ratio ** float(opt.residual_birth_count_power)
        )
    )
    if signal_ratio < float(opt.residual_birth_stop_ratio):
        planned_count = 0
    else:
        planned_count = min(
            int(opt.residual_birth_count),
            max(int(opt.residual_birth_min_count), adaptive_count),
        )

    points_before = int(gaussians.get_xyz.shape[0])
    stats = {
        "selected": 0,
        "planned_count": int(planned_count),
        "candidate_peaks": 0,
        "points_before": points_before,
        "points_after": points_before,
        "positive_residual_mean": positive_residual_mean,
        "positive_residual_energy": positive_residual_energy,
        "reference_residual_energy": float(reference_residual_energy),
        "residual_signal_ratio": signal_ratio,
        "density_signal_scale": density_signal_scale,
        "skipped_low_signal": bool(planned_count == 0),
        "positive_residual_max": positive_max,
        "positive_pixel_fraction": positive_pixels / max(total_pixels, 1),
        "confidence_max": 0.0,
        "selected_confidence_mean": 0.0,
        "selected_support_mean": 0.0,
        "initial_density_mean": 0.0,
        "initial_scale": float(opt.residual_birth_scale_voxels)
        * float(max(scanner_cfg["dVoxel"])),
    }
    if planned_count == 0:
        torch.cuda.empty_cache()
        return stats

    residual_views = np.stack(residual_views, axis=0)
    support_views = np.stack(support_views, axis=0)
    positions = np.asarray(positions, dtype=np.float32)

    # ASTRA uses the exact cone_vec geometry that generated this line-scan
    # dataset.  The normalized adjoint fields therefore locate residuals in
    # the same scene coordinates used by the Gaussian model.
    torch.cuda.empty_cache()
    confidence_np = backproject_line_residual(
        residual_views, scanner_cfg, positions
    )
    support_np = backproject_line_residual(support_views, scanner_cfg, positions)
    confidence = torch.from_numpy(confidence_np).to(device="cuda")
    support = torch.from_numpy(support_np).to(device="cuda")
    confidence = torch.where(
        support >= float(opt.residual_birth_min_view_fraction),
        confidence,
        torch.zeros_like(confidence),
    )

    # Voxel-space non-maximum suppression prevents one broad residual region
    # from receiving hundreds of nearly coincident births.
    nms_voxels = int(opt.residual_birth_nms_voxels)
    if nms_voxels % 2 == 0:
        nms_voxels += 1
    pooled = F.max_pool3d(
        confidence[None, None],
        kernel_size=nms_voxels,
        stride=1,
        padding=nms_voxels // 2,
    )[0, 0]
    local_maxima = (confidence > 0.0) & (confidence >= pooled)
    candidate_indices = torch.nonzero(local_maxima, as_tuple=False)
    candidate_count = int(candidate_indices.shape[0])
    capacity = max(0, int(opt.max_num_gaussians) - points_before)
    birth_count = min(planned_count, candidate_count, capacity)
    stats["candidate_peaks"] = candidate_count
    stats["confidence_max"] = float(confidence.max().item())
    stats["skipped_low_signal"] = False
    if birth_count == 0:
        del confidence, support, pooled, local_maxima, candidate_indices
        torch.cuda.empty_cache()
        return stats

    candidate_scores = confidence[
        candidate_indices[:, 0], candidate_indices[:, 1], candidate_indices[:, 2]
    ]
    selected_rank = torch.topk(candidate_scores, birth_count).indices
    selected_indices = candidate_indices[selected_rank]
    selected_scores = candidate_scores[selected_rank]
    selected_support = support[
        selected_indices[:, 0], selected_indices[:, 1], selected_indices[:, 2]
    ]

    d_voxel = torch.as_tensor(
        scanner_cfg["dVoxel"], device="cuda", dtype=torch.float32
    )
    s_voxel = torch.as_tensor(
        scanner_cfg["sVoxel"], device="cuda", dtype=torch.float32
    )
    off_origin = torch.as_tensor(
        scanner_cfg.get("offOrigin", [0.0, 0.0, 0.0]),
        device="cuda",
        dtype=torch.float32,
    )
    xyz = off_origin - 0.5 * s_voxel + (
        selected_indices.to(torch.float32) + 0.5
    ) * d_voxel

    # Scale both the event budget and its initial density by the remaining
    # positive residual energy.  This prevents weak late residuals from
    # receiving the same mass as the first, structurally meaningful event.
    current_density_median = gaussians.get_density.median().clamp_min(1e-6)
    score_median = selected_scores.median().clamp_min(1e-8)
    relative_score = (selected_scores / score_median).clamp(0.5, 2.0)
    initial_density = (
        current_density_median
        * float(opt.residual_birth_density_scale)
        * density_signal_scale
        * relative_score
    ).unsqueeze(1)
    initial_scale = d_voxel * float(opt.residual_birth_scale_voxels)
    added = gaussians.add_residual_birth_gaussians(
        xyz, initial_density, initial_scale
    )

    stats.update(
        {
            "selected": int(added),
            "points_after": int(gaussians.get_xyz.shape[0]),
            "selected_confidence_mean": float(selected_scores.mean().item()),
            "selected_support_mean": float(selected_support.mean().item()),
            "initial_density_mean": float(initial_density.mean().item()),
        }
    )
    del confidence, support, pooled, local_maxima, candidate_indices
    torch.cuda.empty_cache()
    return stats


@torch.no_grad()
def build_exact_projector_target(scene, gaussians, pipe, opt):
    """Build one signed SIRT target from the volume represented by the GS model."""
    scanner_cfg = scene.scanner_cfg
    if scanner_cfg.get("trajectory") != "line":
        raise ValueError(
            "Exact-projector correction currently requires trajectory: line."
        )

    cameras = scene.getTrainCameras()
    positions = np.asarray(
        [float(camera.angle) for camera in cameras], dtype=np.float32
    )
    measured = np.stack(
        [
            np.ascontiguousarray(
                camera.original_image.squeeze(0).detach().cpu().numpy(),
                dtype=np.float32,
            )
            for camera in cameras
        ],
        axis=0,
    )

    current_tensor = query(
        gaussians,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipe,
    )["vol"]
    current = np.ascontiguousarray(
        current_tensor.detach().cpu().numpy(), dtype=np.float32
    )
    del current_tensor
    torch.cuda.empty_cache()

    exact_projection = forward_project_line_scene(
        current, scanner_cfg, positions
    )
    residual = measured - exact_projection
    correction = backproject_line_correction(
        residual, scanner_cfg, positions
    )

    # Robust clipping prevents a few weakly sampled boundary voxels from
    # dominating the target while retaining the correction sign.
    absolute = np.abs(correction)
    clip_value = float(
        np.quantile(absolute, float(opt.exact_correction_clip_quantile))
    )
    if clip_value > 0.0:
        correction = np.clip(correction, -clip_value, clip_value)

    target = np.maximum(
        current + float(opt.exact_correction_relaxation) * correction,
        0.0,
    ).astype(np.float32, copy=False)
    target_tensor = torch.from_numpy(
        np.ascontiguousarray(target)
    ).to(device="cuda")
    stats = {
        "projection_residual_mae": float(np.mean(np.abs(residual))),
        "projection_residual_rmse": float(np.sqrt(np.mean(residual**2))),
        "correction_abs_mean": float(np.mean(np.abs(correction))),
        "correction_abs_max": float(np.max(np.abs(correction))),
        "correction_positive_fraction": float(np.mean(correction > 0.0)),
        "target_abs_change_mean": float(np.mean(np.abs(target - current))),
    }
    return target_tensor, stats


@torch.no_grad()
def _query_exact_line_projection(scene, gaussians, pipe, positions):
    """Voxelize the current GS field and project it with the exact geometry."""
    scanner_cfg = scene.scanner_cfg
    volume_tensor = query(
        gaussians,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipe,
    )["vol"]
    volume = np.ascontiguousarray(
        volume_tensor.detach().cpu().numpy(), dtype=np.float32
    )
    del volume_tensor
    torch.cuda.empty_cache()
    projection = forward_project_line_scene(volume, scanner_cfg, positions)
    return volume, projection


@torch.no_grad()
def _sample_volume_fields_at_gaussians(fields_xyz, xyz, scanner_cfg):
    """Trilinearly sample one or more [X,Y,Z] fields at GS centres."""
    fields = np.stack(
        [np.ascontiguousarray(field, dtype=np.float32) for field in fields_xyz],
        axis=0,
    )
    field_tensor = torch.from_numpy(fields).to(
        device=xyz.device, dtype=xyz.dtype
    )[None]
    center = torch.as_tensor(
        scanner_cfg["offOrigin"], device=xyz.device, dtype=xyz.dtype
    )
    size = torch.as_tensor(
        scanner_cfg["sVoxel"], device=xyz.device, dtype=xyz.dtype
    )
    minimum = center - 0.5 * size
    normalized_xyz = 2.0 * (xyz - minimum) / size - 1.0
    # grid_sample input is [N,C,D,H,W]. Our volume is [X,Y,Z], hence
    # grid coordinates must be ordered [Z,Y,X]. align_corners=False matches
    # the voxelizer's use of half-offset voxel centres.
    grid = normalized_xyz[:, [2, 1, 0]].reshape(1, -1, 1, 1, 3)
    samples = F.grid_sample(
        field_tensor,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0, :, :, 0, 0].transpose(0, 1)
    del field_tensor, grid
    return samples


@torch.no_grad()
def apply_adjoint_density_correction(scene, gaussians, pipe, opt):
    """Perform one accepted exact-projector correction of GS densities.

    This is an alternating reconstruction step rather than a regularizer. The
    exact ASTRA forward/adjoint pair produces a signed, sensitivity-normalized
    adjoint correction field.
    At each Gaussian centre, the correction is assigned in proportion to that
    Gaussian's responsibility for the local attenuation. A backtracking line
    search then accepts a density update only when it lowers projection MSE
    under the exact line-scan operator.
    """
    scanner_cfg = scene.scanner_cfg
    if scanner_cfg.get("trajectory") != "line":
        raise ValueError(
            "Adjoint density correction currently requires trajectory: line."
        )
    if pipe.kernel_type != "gaussian":
        raise ValueError(
            "Adjoint density correction currently supports kernel_type=gaussian."
        )

    cameras = scene.getTrainCameras()
    positions = np.asarray(
        [float(camera.angle) for camera in cameras], dtype=np.float32
    )
    measured = np.stack(
        [
            np.ascontiguousarray(
                camera.original_image.squeeze(0).detach().cpu().numpy(),
                dtype=np.float32,
            )
            for camera in cameras
        ],
        axis=0,
    )

    current_volume, exact_projection = _query_exact_line_projection(
        scene, gaussians, pipe, positions
    )
    residual = measured - exact_projection
    mse_before = float(np.mean(residual**2))
    correction = backproject_line_correction(
        residual, scanner_cfg, positions
    )
    absolute = np.abs(correction)
    clip_value = float(
        np.quantile(absolute, float(opt.adjoint_correction_clip_quantile))
    )
    if clip_value > 0.0:
        correction = np.clip(correction, -clip_value, clip_value)

    old_raw_density = gaussians._density.detach().clone()
    old_density = gaussians.get_density.detach().clone()
    sampled_fields = _sample_volume_fields_at_gaussians(
        [current_volume, correction],
        gaussians.get_xyz.detach(),
        scanner_cfg,
    )
    local_volume = sampled_fields[:, 0:1].clamp_min(1.0e-8)
    local_correction = sampled_fields[:, 1:2]
    responsibility = (old_density / local_volume).clamp(0.0, 1.0)
    density_delta = local_correction * responsibility
    relative_limit = (
        float(opt.adjoint_correction_max_relative_change) * old_density
    )
    density_delta = torch.maximum(
        torch.minimum(density_delta, relative_limit), -relative_limit
    )

    accepted = False
    accepted_factor = 0.0
    mse_after = mse_before
    trial_count = 0
    relaxation = float(opt.adjoint_correction_relaxation)
    minimum_density = 1.0e-8
    for trial in range(int(opt.adjoint_correction_backtracking_steps)):
        trial_count = trial + 1
        factor = relaxation * (0.5**trial)
        candidate_density = torch.clamp(
            old_density + factor * density_delta,
            min=minimum_density,
        )
        gaussians._density.copy_(
            gaussians.density_inverse_activation(candidate_density)
        )
        _, trial_projection = _query_exact_line_projection(
            scene, gaussians, pipe, positions
        )
        trial_mse = float(np.mean((measured - trial_projection) ** 2))
        if trial_mse <= mse_before * (
            1.0 - float(opt.adjoint_correction_min_improvement)
        ):
            accepted = True
            accepted_factor = factor
            mse_after = trial_mse
            break

    if accepted:
        # Adam's density moments refer to gradients before the discontinuous
        # physical correction. Reset only this parameter's moments; positions,
        # scales and rotations retain their accumulated optimizer state.
        density_state = gaussians.optimizer.state.get(gaussians._density, {})
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            value = density_state.get(key)
            if torch.is_tensor(value):
                value.zero_()
    else:
        gaussians._density.copy_(old_raw_density)

    new_density = gaussians.get_density.detach()
    stats = {
        "accepted": bool(accepted),
        "accepted_factor": float(accepted_factor),
        "backtracking_trials": int(trial_count),
        "exact_projection_mse_before": mse_before,
        "exact_projection_mse_after": mse_after,
        "exact_projection_relative_improvement": float(
            (mse_before - mse_after) / max(mse_before, 1.0e-12)
        ),
        "exact_projection_residual_mae": float(np.mean(np.abs(residual))),
        "correction_abs_mean": float(np.mean(absolute)),
        "correction_abs_clip": clip_value,
        "correction_positive_fraction": float(np.mean(correction > 0.0)),
        "gaussian_delta_abs_mean": float(torch.mean(torch.abs(density_delta)).item()),
        "density_abs_change_mean": float(
            torch.mean(torch.abs(new_density - old_density)).item()
        ),
        "density_relative_change_mean": float(
            torch.mean(
                torch.abs(new_density - old_density)
                / old_density.clamp_min(1.0e-8)
            ).item()
        ),
    }
    del sampled_fields, current_volume, correction
    torch.cuda.empty_cache()
    return stats


@torch.no_grad()
def apply_edge_normal_sharpening(scene, gaussians, pipe, opt, iteration):
    """Split a symmetric boundary Gaussian into an unequal-mass pair.

    The current volume supplies a boundary normal and two one-sided attenuation
    samples.  Their contrast determines how the parent mass is distributed
    between two children. Child offsets are asymmetric so mass, mean and
    covariance remain matched even though their densities differ.
    """
    scanner_cfg = scene.scanner_cfg
    if scanner_cfg.get("trajectory") != "line":
        raise ValueError(
            "Edge-normal sharpening currently requires trajectory: line."
        )
    if pipe.kernel_type != "gaussian":
        raise ValueError(
            "Edge-normal sharpening currently supports kernel_type=gaussian."
        )

    cameras = scene.getTrainCameras()
    positions = np.asarray(
        [float(camera.angle) for camera in cameras], dtype=np.float32
    )
    measured = np.stack(
        [
            np.ascontiguousarray(
                camera.original_image.squeeze(0).detach().cpu().numpy(),
                dtype=np.float32,
            )
            for camera in cameras
        ],
        axis=0,
    )
    current_volume, exact_projection = _query_exact_line_projection(
        scene, gaussians, pipe, positions
    )
    mse_before = float(np.mean((measured - exact_projection) ** 2))

    voxel_spacing = np.asarray(scanner_cfg["dVoxel"], dtype=np.float32)
    gradients = np.gradient(
        current_volume,
        float(voxel_spacing[0]),
        float(voxel_spacing[1]),
        float(voxel_spacing[2]),
        edge_order=1,
    )
    gradient_magnitude = np.sqrt(
        gradients[0] ** 2 + gradients[1] ** 2 + gradients[2] ** 2
    ).astype(np.float32, copy=False)
    sampled = _sample_volume_fields_at_gaussians(
        [gradients[0], gradients[1], gradients[2], gradient_magnitude],
        gaussians.get_xyz.detach(),
        scanner_cfg,
    )
    sampled_gradient = sampled[:, :3]
    sampled_magnitude = sampled[:, 3]
    positive_magnitude = sampled_magnitude[sampled_magnitude > 0.0]
    point_count = int(gaussians.get_xyz.shape[0])

    empty_stats = {
        "applied": False,
        "candidates": 0,
        "selected": 0,
        "points_before": point_count,
        "points_after": point_count,
        "gradient_threshold": 0.0,
        "selected_gradient_mean": 0.0,
        "selected_contrast_mean": 0.0,
        "plus_weight_mean": 0.5,
        "plus_weight_abs_offset_mean": 0.0,
        "mass_relative_error": 0.0,
        "mean_relative_error": 0.0,
        "covariance_relative_error": 0.0,
        "exact_projection_mse_before": mse_before,
        "exact_projection_mse_after": mse_before,
        "exact_projection_relative_change": 0.0,
        "attempted_selected": 0,
        "backtracking_trials": 0,
        "projection_budget": float(opt.edge_sharpen_max_projection_increase),
        "selected_power_mean": 2.0,
        "selected_power_min": 2.0,
        "selected_power_max": 2.0,
    }
    if positive_magnitude.numel() == 0 or point_count == 0:
        del sampled, current_volume
        torch.cuda.empty_cache()
        return empty_stats

    gradient_threshold = torch.quantile(
        positive_magnitude, float(opt.edge_sharpen_gradient_quantile)
    )
    normals = sampled_gradient / sampled_magnitude[:, None].clamp_min(1.0e-12)
    rotations = build_rotation(gaussians._rotation)
    scaling = gaussians.get_scaling
    normal_local = torch.bmm(
        rotations.transpose(1, 2), normals.unsqueeze(-1)
    ).squeeze(-1)
    inverse_normal_variance = torch.sum(
        normal_local.square() / scaling.square().clamp_min(1.0e-12), dim=1
    )
    effective_normal_scale = torch.rsqrt(
        inverse_normal_variance.clamp_min(1.0e-12)
    )
    minimum_normal_scale = (
        float(opt.edge_sharpen_min_scale_voxels) * float(max(voxel_spacing))
    )

    # Probe both sides at a distance tied to each primitive's effective normal
    # width. Since the normal follows increasing attenuation, the plus sample
    # is normally the material side and receives more child mass.
    probe_distance = (
        float(opt.edge_sharpen_probe_scale) * effective_normal_scale
    )
    xyz = gaussians.get_xyz.detach()
    probe_points = torch.cat(
        [
            xyz - normals * probe_distance[:, None],
            xyz + normals * probe_distance[:, None],
        ],
        dim=0,
    )
    probe_values = _sample_volume_fields_at_gaussians(
        [current_volume], probe_points, scanner_cfg
    )[:, 0]
    minus_value = probe_values[:point_count].clamp_min(0.0)
    plus_value = probe_values[point_count:].clamp_min(0.0)
    side_sum = minus_value + plus_value
    side_contrast = torch.abs(plus_value - minus_value) / side_sum.clamp_min(1.0e-8)
    eligible = (
        (sampled_magnitude >= gradient_threshold)
        & (effective_normal_scale >= minimum_normal_scale)
        & (side_contrast >= float(opt.edge_sharpen_min_contrast))
        & (gaussians.get_density.squeeze(1) >= float(opt.density_min_threshold))
    )
    candidates = torch.nonzero(eligible, as_tuple=False).squeeze(1)
    candidate_count = int(candidates.numel())
    selection_limit = max(
        1, int(math.ceil(point_count * float(opt.edge_sharpen_fraction)))
    )
    capacity = max(0, int(opt.max_num_gaussians) - point_count)
    selected_count = min(candidate_count, selection_limit, capacity)
    empty_stats["candidates"] = candidate_count
    empty_stats["gradient_threshold"] = float(gradient_threshold.item())
    if selected_count == 0:
        del sampled, current_volume, rotations, probe_values, probe_points
        torch.cuda.empty_cache()
        return empty_stats

    priority = sampled_magnitude * effective_normal_scale * side_contrast
    ranked_candidates = candidates[
        torch.argsort(priority[candidates], descending=True)
    ]
    attempted_selected = selected_count
    projection_budget = float(opt.edge_sharpen_max_projection_increase)
    max_trials = int(opt.edge_sharpen_backtracking_steps)
    model_snapshot = copy.deepcopy(gaussians.capture())
    accepted = False
    trial_count = 0
    mse_after = mse_before
    split_stats = {}
    selected = ranked_candidates[:0]
    selected_power = side_contrast[:0]

    while selected_count > 0 and trial_count < max_trials:
        trial_count += 1
        selected = ranked_candidates[:selected_count]
        selected_normals = normals[selected]
        raw_plus_weight = plus_value[selected] / side_sum[selected].clamp_min(
            1.0e-8
        )
        plus_weight = 0.5 + float(opt.edge_sharpen_asymmetry) * (
            raw_plus_weight - 0.5
        )
        plus_weight = plus_weight.clamp(0.15, 0.85)

        # Stronger material discontinuities receive a higher p. Weak or noisy
        # boundaries remain close to p=2 instead of all receiving the same
        # flat-topped kernel.
        selected_power = 2.0 + (
            float(opt.edge_sharpen_power_init) - 2.0
        ) * side_contrast[selected].clamp(0.0, 1.0).pow(
            float(opt.edge_sharpen_power_gamma)
        )
        selected_power = selected_power.clamp(
            float(opt.gaussian_power_min) + 1.0e-4,
            float(opt.gaussian_power_max) - 1.0e-4,
        )
        split_stats = gaussians.edge_normal_asymmetric_split(
            selected,
            selected_normals,
            plus_weight,
            float(opt.edge_sharpen_normal_scale),
            selected_power if gaussians.learnable_power_enabled else None,
        )
        _, projection_after = _query_exact_line_projection(
            scene, gaussians, pipe, positions
        )
        mse_after = float(np.mean((measured - projection_after) ** 2))
        relative_change = (mse_after - mse_before) / max(mse_before, 1.0e-12)
        if relative_change <= projection_budget:
            accepted = True
            break

        # Restore the complete parameters and Adam moments before retrying a
        # smaller highest-priority subset.
        gaussians.restore(model_snapshot, opt)
        gaussians.update_power_activation(iteration)
        if trial_count >= max_trials or selected_count == 1:
            break
        shrink = min(0.8, 0.9 * projection_budget / max(relative_change, 1.0e-8))
        selected_count = max(1, min(selected_count - 1, int(selected_count * shrink)))

    if not accepted:
        del model_snapshot
        empty_stats.update(
            {
                "candidates": candidate_count,
                "attempted_selected": attempted_selected,
                "backtracking_trials": trial_count,
                "projection_budget": projection_budget,
            }
        )
        del sampled, current_volume, rotations, probe_values, probe_points
        torch.cuda.empty_cache()
        return empty_stats

    stats = {
        "applied": True,
        "candidates": candidate_count,
        "attempted_selected": attempted_selected,
        "backtracking_trials": trial_count,
        "projection_budget": projection_budget,
        "gradient_threshold": float(gradient_threshold.item()),
        "selected_gradient_mean": float(sampled_magnitude[selected].mean().item()),
        "selected_contrast_mean": float(side_contrast[selected].mean().item()),
        "selected_power_mean": float(selected_power.mean().item()),
        "selected_power_min": float(selected_power.min().item()),
        "selected_power_max": float(selected_power.max().item()),
        "exact_projection_mse_before": mse_before,
        "exact_projection_mse_after": mse_after,
        "exact_projection_relative_change": float(
            (mse_after - mse_before) / max(mse_before, 1.0e-12)
        ),
        **split_stats,
    }
    del model_snapshot
    del sampled, current_volume, rotations, probe_values, probe_points
    torch.cuda.empty_cache()
    return stats


def training(
    dataset: ModelParams,
    opt: OptimizationParams,
    pipe: PipelineParams,
    tb_writer,
    testing_iterations,
    saving_iterations,
    checkpoint_iterations,
    checkpoint,
):
    first_iter = 0

    pipe.kernel_type = str(pipe.kernel_type).lower()
    if pipe.kernel_type not in {"gaussian", "matern32"}:
        raise ValueError(
            f"Unsupported kernel_type={pipe.kernel_type!r}; "
            "choose gaussian or matern32."
        )
    if opt.learnable_gaussian_power and pipe.kernel_type != "gaussian":
        raise ValueError(
            "learnable_gaussian_power is defined only for kernel_type=gaussian."
        )
    if opt.gaussian_power_from_iter < 0:
        raise ValueError("gaussian_power_from_iter must be non-negative.")
    if opt.lambda_gaussian_power < 0.0:
        raise ValueError("lambda_gaussian_power must be non-negative.")
    if opt.projection_gradient_loss:
        if opt.lambda_projection_gradient <= 0.0:
            raise ValueError(
                "projection_gradient_loss requires a positive "
                "lambda_projection_gradient."
            )
        if opt.projection_gradient_from_iter < 0:
            raise ValueError(
                "projection_gradient_from_iter must be non-negative."
            )
        if opt.projection_gradient_ramp_iters < 0:
            raise ValueError(
                "projection_gradient_ramp_iters must be non-negative."
            )
    if opt.lambda_matern_plate < 0.0:
        raise ValueError("lambda_matern_plate must be non-negative.")
    if not 0.0 < opt.matern_plate_target_ratio <= 1.0:
        raise ValueError("matern_plate_target_ratio must be in (0, 1].")
    if opt.matern_plate_from_iter < 0:
        raise ValueError("matern_plate_from_iter must be non-negative.")
    if opt.edge_preserving_tv:
        if opt.lambda_tv <= 0.0:
            raise ValueError(
                "edge_preserving_tv requires a positive lambda_tv."
            )
        if opt.edge_preserving_tv_from_iter < 0:
            raise ValueError(
                "edge_preserving_tv_from_iter must be non-negative."
            )
        if opt.edge_preserving_tv_ramp_iters < 0:
            raise ValueError(
                "edge_preserving_tv_ramp_iters must be non-negative."
            )
        if opt.edge_preserving_tv_relative_threshold <= 0.0:
            raise ValueError(
                "edge_preserving_tv_relative_threshold must be positive."
            )
        if not 0.0 <= opt.edge_preserving_tv_min_weight <= 1.0:
            raise ValueError(
                "edge_preserving_tv_min_weight must be in [0, 1]."
            )
        if (
            opt.edge_preserving_tv_guide_kernel <= 0
            or opt.edge_preserving_tv_guide_kernel % 2 == 0
        ):
            raise ValueError(
                "edge_preserving_tv_guide_kernel must be a positive odd integer."
            )

    # Set up dataset
    scene = Scene(dataset, shuffle=False)
    scene.metrics_only = getattr(dataset, "metrics_only", False)

    # Set up some parameters
    scanner_cfg = scene.scanner_cfg
    bbox = scene.bbox
    volume_to_world = max(scanner_cfg["sVoxel"])
    max_scale = opt.max_scale * volume_to_world if opt.max_scale else None
    densify_scale_threshold = (
        opt.densify_scale_threshold * volume_to_world
        if opt.densify_scale_threshold
        else None
    )
    if not 0.0 < opt.conservative_split_scale < 1.0:
        raise ValueError("conservative_split_scale must be in (0, 1).")
    if opt.conservative_split_min_scale_voxels <= 0.0:
        raise ValueError(
            "conservative_split_min_scale_voxels must be positive."
        )
    if not 0.0 < opt.conservative_split_fraction <= 1.0:
        raise ValueError("conservative_split_fraction must be in (0, 1].")
    if opt.adjoint_density_correction:
        if opt.adjoint_correction_from_iter < 0:
            raise ValueError("adjoint_correction_from_iter must be non-negative.")
        if opt.adjoint_correction_until_iter < opt.adjoint_correction_from_iter:
            raise ValueError(
                "adjoint_correction_until_iter must not precede "
                "adjoint_correction_from_iter."
            )
        if opt.adjoint_correction_interval <= 0:
            raise ValueError("adjoint_correction_interval must be positive.")
        if not 0.0 < opt.adjoint_correction_relaxation <= 1.0:
            raise ValueError("adjoint_correction_relaxation must be in (0, 1].")
        if not 0.0 < opt.adjoint_correction_max_relative_change <= 1.0:
            raise ValueError(
                "adjoint_correction_max_relative_change must be in (0, 1]."
            )
        if not 0.0 < opt.adjoint_correction_clip_quantile <= 1.0:
            raise ValueError(
                "adjoint_correction_clip_quantile must be in (0, 1]."
            )
        if opt.adjoint_correction_backtracking_steps <= 0:
            raise ValueError(
                "adjoint_correction_backtracking_steps must be positive."
            )
        if not 0.0 <= opt.adjoint_correction_min_improvement < 1.0:
            raise ValueError(
                "adjoint_correction_min_improvement must be in [0, 1)."
            )
    if opt.edge_normal_sharpening:
        if opt.edge_sharpen_from_iter < 0:
            raise ValueError("edge_sharpen_from_iter must be non-negative.")
        if opt.edge_sharpen_until_iter < opt.edge_sharpen_from_iter:
            raise ValueError(
                "edge_sharpen_until_iter must not precede edge_sharpen_from_iter."
            )
        if opt.edge_sharpen_interval <= 0:
            raise ValueError("edge_sharpen_interval must be positive.")
        if not 0.0 <= opt.edge_sharpen_gradient_quantile < 1.0:
            raise ValueError(
                "edge_sharpen_gradient_quantile must be in [0, 1)."
            )
        if not 0.0 < opt.edge_sharpen_fraction <= 1.0:
            raise ValueError("edge_sharpen_fraction must be in (0, 1].")
        if not 0.0 < opt.edge_sharpen_normal_scale < 1.0:
            raise ValueError("edge_sharpen_normal_scale must be in (0, 1).")
        if opt.edge_sharpen_min_scale_voxels <= 0.0:
            raise ValueError("edge_sharpen_min_scale_voxels must be positive.")
        if opt.edge_sharpen_probe_scale <= 0.0:
            raise ValueError("edge_sharpen_probe_scale must be positive.")
        if not 0.0 <= opt.edge_sharpen_min_contrast < 1.0:
            raise ValueError("edge_sharpen_min_contrast must be in [0, 1).")
        if not 0.0 < opt.edge_sharpen_asymmetry <= 1.0:
            raise ValueError("edge_sharpen_asymmetry must be in (0, 1].")
        if opt.learnable_gaussian_power and not (
            opt.gaussian_power_min
            < opt.edge_sharpen_power_init
            < opt.gaussian_power_max
        ):
            raise ValueError(
                "edge_sharpen_power_init must lie strictly inside the "
                "gaussian-power bounds."
            )
        if opt.edge_sharpen_power_gamma <= 0.0:
            raise ValueError("edge_sharpen_power_gamma must be positive.")
        if opt.edge_sharpen_max_projection_increase < 0.0:
            raise ValueError(
                "edge_sharpen_max_projection_increase must be non-negative."
            )
        if opt.edge_sharpen_backtracking_steps <= 0:
            raise ValueError(
                "edge_sharpen_backtracking_steps must be positive."
            )
    conservative_scale_threshold = (
        float(max(scanner_cfg["dVoxel"]))
        * float(opt.conservative_split_min_scale_voxels)
    )
    if opt.residual_guided_split:
        if opt.residual_birth_from_iter < 0:
            raise ValueError("residual_birth_from_iter must be non-negative.")
        if opt.residual_birth_until_iter < opt.residual_birth_from_iter:
            raise ValueError(
                "residual_birth_until_iter must not precede "
                "residual_birth_from_iter."
            )
        if opt.residual_birth_interval <= 0:
            raise ValueError("residual_birth_interval must be positive.")
        if opt.residual_birth_count <= 0:
            raise ValueError("residual_birth_count must be positive.")
        if opt.residual_birth_min_count <= 0:
            raise ValueError("residual_birth_min_count must be positive.")
        if opt.residual_birth_min_count > opt.residual_birth_count:
            raise ValueError(
                "residual_birth_min_count must not exceed residual_birth_count."
            )
        if not 0.0 <= opt.residual_birth_stop_ratio <= 1.0:
            raise ValueError("residual_birth_stop_ratio must be in [0, 1].")
        if opt.residual_birth_count_power <= 0.0:
            raise ValueError("residual_birth_count_power must be positive.")
        if opt.residual_birth_density_power < 0.0:
            raise ValueError("residual_birth_density_power must be non-negative.")
        if opt.residual_birth_nms_voxels <= 0:
            raise ValueError("residual_birth_nms_voxels must be positive.")
        if opt.residual_birth_scale_voxels <= 0:
            raise ValueError("residual_birth_scale_voxels must be positive.")
        if opt.residual_birth_density_scale <= 0:
            raise ValueError("residual_birth_density_scale must be positive.")
        if not 0.0 <= opt.residual_birth_view_quantile < 1.0:
            raise ValueError("residual_birth_view_quantile must be in [0, 1).")
        if not 0.0 <= opt.residual_birth_min_view_fraction <= 1.0:
            raise ValueError(
                "residual_birth_min_view_fraction must be in [0, 1]."
            )
        if opt.exact_correction_from_iter < 0:
            raise ValueError("exact_correction_from_iter must be non-negative.")
        if opt.exact_correction_until_iter < opt.exact_correction_from_iter:
            raise ValueError(
                "exact_correction_until_iter must not precede "
                "exact_correction_from_iter."
            )
        if opt.exact_correction_interval <= 0:
            raise ValueError("exact_correction_interval must be positive.")
        if not 0.0 < opt.exact_correction_relaxation <= 1.0:
            raise ValueError("exact_correction_relaxation must be in (0, 1].")
        if not 0.0 < opt.exact_correction_clip_quantile <= 1.0:
            raise ValueError(
                "exact_correction_clip_quantile must be in (0, 1]."
            )
        if opt.lambda_exact_volume < 0.0:
            raise ValueError("lambda_exact_volume must be non-negative.")
    scale_bound = None
    if dataset.scale_min > 0 and dataset.scale_max > 0:
        scale_bound = np.array([dataset.scale_min, dataset.scale_max]) * volume_to_world
    queryfunc = lambda x: query(
        x,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipe,
    )

    # Set up Gaussians
    gaussians = GaussianModel(scale_bound)
    initialize_gaussian(gaussians, dataset, None)
    scene.gaussians = gaussians
    gaussians.training_setup(opt)
    if opt.learnable_gaussian_power:
        print(
            "Use per-Gaussian learnable generalized-Gaussian exponent "
            f"p in [{opt.gaussian_power_min:g}, {opt.gaussian_power_max:g}] "
            f"(init={opt.gaussian_power_init:g}, "
            f"lr={opt.gaussian_power_lr_init:g}->"
            f"{opt.gaussian_power_lr_final:g}, "
            f"from={opt.gaussian_power_from_iter}, "
            f"sparse_lambda={opt.lambda_gaussian_power:g})."
        )
    if opt.projection_gradient_loss:
        print(
            "Use ramped measured-projection gradient consistency "
            f"(lambda={opt.lambda_projection_gradient:g}, "
            f"from={opt.projection_gradient_from_iter}, "
            f"ramp={opt.projection_gradient_ramp_iters})."
        )
    if pipe.kernel_type == "matern32":
        print(
            "Use anisotropic Matern-3/2 ellipsoids with plate prior "
            f"(lambda={opt.lambda_matern_plate:g}, "
            f"target z/min(x,y) scale={opt.matern_plate_target_ratio:g}, "
            f"from={opt.matern_plate_from_iter})."
        )
    if opt.residual_guided_split:
        print(
            "Use baseline densification plus positive-residual backprojection births "
            f"(from={opt.residual_birth_from_iter}, "
            f"until={opt.residual_birth_until_iter}, "
            f"interval={opt.residual_birth_interval}, "
            f"max_count={opt.residual_birth_count}, "
            f"min_count={opt.residual_birth_min_count}, "
            f"stop_ratio={opt.residual_birth_stop_ratio:g})."
        )
        print(
            "Use branch-only exact-projector SIRT volume targets "
            f"(from={opt.exact_correction_from_iter}, "
            f"until={opt.exact_correction_until_iter}, "
            f"interval={opt.exact_correction_interval}, "
            f"relaxation={opt.exact_correction_relaxation:g}, "
            f"lambda={opt.lambda_exact_volume:g})."
        )
    if opt.conservative_densification:
        print(
            "Use physics-conserving principal-axis Gaussian densification "
            f"(child_axis_scale={opt.conservative_split_scale:g}, "
            f"min_scale={opt.conservative_split_min_scale_voxels:g} voxels, "
            f"max_fraction={opt.conservative_split_fraction:g})."
        )
    if opt.adjoint_density_correction:
        print(
            "Use alternating exact-projector adjoint density correction "
            f"(from={opt.adjoint_correction_from_iter}, "
            f"until={opt.adjoint_correction_until_iter}, "
            f"interval={opt.adjoint_correction_interval}, "
            f"relaxation={opt.adjoint_correction_relaxation:g}, "
            f"max_relative_change="
            f"{opt.adjoint_correction_max_relative_change:g})."
        )
    if opt.edge_normal_sharpening:
        print(
            "Use asymmetric moment-conserving edge-normal Gaussian splits "
            f"(from={opt.edge_sharpen_from_iter}, "
            f"until={opt.edge_sharpen_until_iter}, "
            f"interval={opt.edge_sharpen_interval}, "
            f"normal_scale={opt.edge_sharpen_normal_scale:g}, "
            f"max_fraction={opt.edge_sharpen_fraction:g}, "
            f"child_power="
            f"{opt.edge_sharpen_power_init if opt.learnable_gaussian_power else 'off'}, "
            f"power_gamma={opt.edge_sharpen_power_gamma:g}, "
            f"projection_budget={opt.edge_sharpen_max_projection_increase:g})."
        )
    cumulative_train_seconds = 0.0
    residual_birth_reference_energy = None
    exact_volume_target = None
    if checkpoint is not None:
        checkpoint_data = torch.load(checkpoint)
        if len(checkpoint_data) >= 3:
            model_params, first_iter, cumulative_train_seconds = checkpoint_data[:3]
        else:
            model_params, first_iter = checkpoint_data
        gaussians.restore(model_params, opt)
        gaussians.update_power_activation(first_iter)
        print(f"Load checkpoint {osp.basename(checkpoint)}.")
        history_path = osp.join(scene.model_path, "residual_birth_history.yml")
        if opt.residual_guided_split and osp.isfile(history_path):
            with open(history_path, "r", encoding="utf-8") as f:
                history = yaml.safe_load(f) or []
            if history:
                residual_birth_reference_energy = history[0].get(
                    "reference_residual_energy",
                    history[0].get("positive_residual_energy"),
                )

    # Set up loss
    if opt.continuous_edge_tv:
        if opt.continuous_tv_decay_end != 0 and not (opt.continuous_tv_from_iter <= opt.continuous_tv_decay_start < opt.continuous_tv_decay_end):
            raise ValueError("Require continuous TV start <= decay_start < decay_end, or decay_end=0")
        if opt.learnable_gaussian_power:
            raise ValueError("Improved continuous TV uses fixed p=2; remove learnable_gaussian_power")
        if opt.continuous_tv_samples < 8 or opt.continuous_tv_samples % 8:
            raise ValueError("continuous_tv_samples must be a multiple of 8")
        if opt.lambda_tv > 0 or opt.edge_preserving_tv:
            raise ValueError("Continuous TV experiment requires lambda_tv=0 and no voxel edge TV")
        if opt.residual_guided_split or opt.adjoint_density_correction or opt.edge_normal_sharpening:
            raise ValueError("Disable voxel-based correction/splitting for the continuous TV experiment")
        if opt.continuous_tv_neighbors < 1 or opt.continuous_tv_samples < 1 or opt.continuous_tv_interval < 1 or opt.continuous_tv_length <= 0 or opt.lambda_continuous_tv < 0 or opt.continuous_tv_from_iter < 0:
            raise ValueError("Invalid continuous TV sampling, timing or weight settings")
        print("Use mesh-free analytic-gradient TV (sampled continuous field; no voxel TV).")
    use_tv = opt.lambda_tv > 0
    use_volume_patch = use_tv or (
        opt.residual_guided_split and opt.lambda_exact_volume > 0.0
    )
    if use_volume_patch:
        tv_vol_size = opt.tv_vol_size
        tv_vol_nVoxel = torch.tensor([tv_vol_size, tv_vol_size, tv_vol_size])
        tv_vol_sVoxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_vol_nVoxel
    if use_tv:
        if opt.edge_preserving_tv:
            print(
                "Use ramped self-guided edge-preserving total variation "
                f"(from={opt.edge_preserving_tv_from_iter}, "
                f"ramp={opt.edge_preserving_tv_ramp_iters}, "
                "relative_threshold="
                f"{opt.edge_preserving_tv_relative_threshold:g}, "
                f"min_weight={opt.edge_preserving_tv_min_weight:g}, "
                f"guide_kernel={opt.edge_preserving_tv_guide_kernel})."
            )
        else:
            print("Use total variation loss")
    # Train
    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    ckpt_save_path = osp.join(scene.model_path, "ckpt")
    os.makedirs(ckpt_save_path, exist_ok=True)

    # Phase-level timing instrumentation: wall-clock + GPU time per phase,
    # printed every 50 iterations and dumped to phase_timing.csv.
    timer = PhaseTimer(
        csv_path=osp.join(scene.model_path, "phase_timing.csv"),
        print_every=50,
        log=tqdm.write,
    )

    # A crash while writing evaluation images can happen after the checkpoint
    # itself has already been saved.  When resuming, regenerate the requested
    # evaluation artifacts for that checkpoint before continuing at the next
    # optimization iteration.  This block is read-only with respect to the
    # Gaussian parameters and optimizer state.
    if checkpoint is not None and (
        first_iter in testing_iterations or first_iter in saving_iterations
    ):
        tqdm.write(f"[ITER {first_iter}] Regenerating evaluation outputs")
        with torch.no_grad():
            training_report(
                tb_writer,
                first_iter,
                {},
                0.0,
                testing_iterations,
                scene,
                lambda x, y: render(x, y, pipe),
                queryfunc,
                saving_iterations,
                cumulative_train_seconds,
            )

    viewpoint_stack = None
    progress_bar = tqdm(range(0, opt.iterations), desc="Train", leave=False)
    progress_bar.update(first_iter)
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        iteration_wall_start = time.perf_counter()
        iter_start.record()

        # Update learning rate
        gaussians.update_learning_rate(iteration)
        gaussians.update_power_activation(iteration)

        # Get one camera for training
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # Render X-ray projection
        timer.start("render")
        render_pkg = render(viewpoint_cam, gaussians, pipe)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )

        timer.start("loss")
        # Compute loss
        gt_image = viewpoint_cam.original_image.cuda()
        loss = {"total": 0.0}
        render_loss = l1_loss(image, gt_image)
        loss["render"] = render_loss
        loss["total"] += loss["render"]
        if opt.lambda_dssim > 0:
            loss_dssim = 1.0 - ssim(image, gt_image)
            loss["dssim"] = loss_dssim
            loss["total"] = loss["total"] + opt.lambda_dssim * loss_dssim

        if (
            opt.projection_gradient_loss
            and iteration >= opt.projection_gradient_from_iter
        ):
            loss_projection_gradient = gradient_l1_2d_loss(image, gt_image)
            if opt.projection_gradient_ramp_iters == 0:
                projection_gradient_blend = 1.0
            else:
                projection_gradient_blend = min(
                    1.0,
                    (
                        iteration
                        - opt.projection_gradient_from_iter
                        + 1
                    )
                    / float(opt.projection_gradient_ramp_iters),
                )
            loss["projection_gradient"] = loss_projection_gradient
            loss["projection_gradient_blend"] = image.new_tensor(
                projection_gradient_blend
            )
            loss["total"] = loss["total"] + (
                opt.lambda_projection_gradient
                * projection_gradient_blend
                * loss_projection_gradient
            )

        # Do not let every primitive become a flat-topped kernel merely to
        # absorb projection residual.  The L1 distance from p=2 is a model-
        # complexity cost: only primitives whose data gradient is stronger
        # than this cost acquire a sharper generalized-Gaussian footprint.
        if (
            gaussians.power_active
            and opt.lambda_gaussian_power > 0.0
        ):
            loss_power = (gaussians.get_power - 2.0).mean()
            loss["gaussian_power"] = loss_power
            loss["total"] = (
                loss["total"] + opt.lambda_gaussian_power * loss_power
            )

        if (opt.continuous_edge_tv and iteration >= opt.continuous_tv_from_iter
                and iteration % opt.continuous_tv_interval == 0
                and (opt.continuous_tv_decay_end == 0 or iteration < opt.continuous_tv_decay_end)):
            from r2_gaussian.utils.continuous_tv_utils import continuous_edge_tv
            from r2_gaussian.utils.regularization_schedule import continuous_tv_weight
            continuous_loss = continuous_edge_tv(gaussians, bbox,
                samples=opt.continuous_tv_samples, length=opt.continuous_tv_length,
                neighbors=opt.continuous_tv_neighbors)
            coefficient = continuous_tv_weight(iteration, opt.lambda_continuous_tv,
                opt.continuous_tv_from_iter, opt.continuous_tv_decay_start, opt.continuous_tv_decay_end)
            loss["continuous_tv"] = continuous_loss
            loss["continuous_tv_effective_weight"] = continuous_loss.new_tensor(coefficient)
            loss.update({"continuous_"+key: value for key, value in gaussians._continuous_tv_stats.items()})
            loss["total"] = loss["total"] + (coefficient
                * opt.continuous_tv_interval * continuous_loss)

        # One random 3D patch is shared by TV and the current exact-projector
        # correction target.  Once a target exists, use integer-aligned voxel
        # coordinates so its crop and the differentiable GS query coincide.
        if use_volume_patch:
            if exact_volume_target is not None:
                n_voxel = [int(value) for value in scanner_cfg["nVoxel"]]
                starts = [
                    randint(0, n_voxel[axis] - tv_vol_size)
                    for axis in range(3)
                ]
                tv_vol_center = (
                    torch.as_tensor(scanner_cfg["offOrigin"])
                    - 0.5 * torch.as_tensor(scanner_cfg["sVoxel"])
                    + (
                        torch.as_tensor(starts, dtype=torch.float32)
                        + 0.5 * tv_vol_nVoxel
                    )
                    * torch.as_tensor(scanner_cfg["dVoxel"])
                )
            else:
                tv_vol_center = (bbox[0] + tv_vol_sVoxel / 2) + (
                    bbox[1] - tv_vol_sVoxel - bbox[0]
                ) * torch.rand(3)
            timer.start("query_tv")
            vol_pred = query(
                gaussians,
                tv_vol_center,
                tv_vol_nVoxel,
                tv_vol_sVoxel,
                pipe,
            )["vol"]
            if use_tv:
                loss_tv_standard = tv_3d_loss(vol_pred, reduction="mean")
                if (
                    opt.edge_preserving_tv
                    and iteration >= opt.edge_preserving_tv_from_iter
                ):
                    loss_tv_edge = edge_preserving_tv_3d_loss(
                        vol_pred,
                        relative_threshold=(
                            opt.edge_preserving_tv_relative_threshold
                        ),
                        min_weight=opt.edge_preserving_tv_min_weight,
                        guide_kernel_size=opt.edge_preserving_tv_guide_kernel,
                        reduction="mean",
                    )
                    if opt.edge_preserving_tv_ramp_iters == 0:
                        edge_tv_blend = 1.0
                    else:
                        edge_tv_blend = min(
                            1.0,
                            (
                                iteration
                                - opt.edge_preserving_tv_from_iter
                                + 1
                            )
                            / float(opt.edge_preserving_tv_ramp_iters),
                        )
                    loss_tv = (
                        (1.0 - edge_tv_blend) * loss_tv_standard
                        + edge_tv_blend * loss_tv_edge
                    )
                    loss["tv_edge"] = loss_tv_edge
                    loss["tv_edge_blend"] = vol_pred.new_tensor(edge_tv_blend)
                else:
                    loss_tv = loss_tv_standard
                loss["tv"] = loss_tv
                loss["total"] = loss["total"] + opt.lambda_tv * loss_tv
            if exact_volume_target is not None:
                target_patch = exact_volume_target[
                    starts[0] : starts[0] + tv_vol_size,
                    starts[1] : starts[1] + tv_vol_size,
                    starts[2] : starts[2] + tv_vol_size,
                ]
                loss_exact_volume = l1_loss(vol_pred, target_patch)
                loss["exact_volume"] = loss_exact_volume
                loss["total"] = (
                    loss["total"]
                    + opt.lambda_exact_volume * loss_exact_volume
                )

        # Matérn-only plate prior.  The existing three learnable scales and
        # quaternion already describe a freely oriented ellipsoid.  Local z is
        # its thickness axis and the quaternion orients the plate in world
        # space.  The hinge stops acting at the requested thickness ratio.
        if (
            pipe.kernel_type == "matern32"
            and opt.lambda_matern_plate > 0.0
            and iteration >= opt.matern_plate_from_iter
        ):
            scales = gaussians.get_scaling
            in_plane_min = scales[:, :2].min(dim=1).values.clamp_min(1.0e-8)
            scale_ratio = scales[:, 2] / in_plane_min
            loss_matern_plate = torch.relu(
                scale_ratio - opt.matern_plate_target_ratio
            ).square().mean()
            loss["matern_plate"] = loss_matern_plate
            loss["total"] = (
                loss["total"]
                + opt.lambda_matern_plate * loss_matern_plate
            )

        timer.start("backward")
        loss["total"].backward()

        iter_end.record()
        torch.cuda.synchronize()

        timer.start("densify")
        with torch.no_grad():
            # Adaptive control
            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
            )
            # Keep the original screen-gradient statistics in both branches.
            # This guarantees that the experimental branch retains the same
            # baseline clone/split candidate selection and cadence.
            gaussians.add_densification_stats(
                viewspace_point_tensor,
                visibility_filter,
            )
            if iteration < opt.densify_until_iter:
                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0
                ):
                    # Main keeps the original random splitter.  The explicit
                    # conservative branch uses voxel-scale principal-axis
                    # refinement while sharing the same gradient statistics
                    # and pruning rules.
                    _, conservative_stats = gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        opt.density_min_threshold,
                        opt.max_screen_size,
                        max_scale,
                        opt.max_num_gaussians,
                        conservative_scale_threshold
                        if opt.conservative_densification
                        else densify_scale_threshold,
                        bbox,
                        conservative_split=opt.conservative_densification,
                        conservative_split_scale=opt.conservative_split_scale,
                        conservative_split_fraction=(
                            opt.conservative_split_fraction
                        ),
                    )
                    if conservative_stats is not None:
                        conservative_stats = {
                            "iteration": int(iteration),
                            **conservative_stats,
                        }
                        split_history_path = osp.join(
                            scene.model_path,
                            "conservative_split_history.yml",
                        )
                        with open(
                            split_history_path, "a", encoding="utf-8"
                        ) as f:
                            yaml.safe_dump(
                                [conservative_stats],
                                f,
                                sort_keys=False,
                                allow_unicode=True,
                            )
                        if conservative_stats["selected"] > 0:
                            tqdm.write(
                                f"[ITER {iteration}] Conservative split: "
                                f"selected={conservative_stats['selected']}, "
                                f"mass_error="
                                f"{conservative_stats['mass_relative_error']:.3e}, "
                                f"covariance_error="
                                f"{conservative_stats['covariance_relative_error']:.3e}"
                            )
                        if tb_writer:
                            for key, value in conservative_stats.items():
                                if key != "iteration":
                                    tb_writer.add_scalar(
                                        f"conservative_split/{key}",
                                        value,
                                        iteration,
                                    )
                if (
                    opt.residual_guided_split
                    and iteration < opt.iterations
                    and iteration >= opt.residual_birth_from_iter
                    and iteration <= opt.residual_birth_until_iter
                    and (
                        iteration - opt.residual_birth_from_iter
                    ) % opt.residual_birth_interval
                    == 0
                ):
                    birth_stats = residual_backprojection_birth(
                        scene,
                        gaussians,
                        pipe,
                        opt,
                        residual_birth_reference_energy,
                    )
                    residual_birth_reference_energy = birth_stats[
                        "reference_residual_energy"
                    ]
                    birth_stats = {
                        "iteration": int(iteration),
                        **birth_stats,
                    }
                    history_path = osp.join(
                        scene.model_path, "residual_birth_history.yml"
                    )
                    with open(history_path, "a", encoding="utf-8") as f:
                        yaml.safe_dump(
                            [birth_stats],
                            f,
                            sort_keys=False,
                            allow_unicode=True,
                        )
                    tqdm.write(
                        f"[ITER {iteration}] Residual births: "
                        f"selected={birth_stats['selected']}, "
                        f"planned={birth_stats['planned_count']}, "
                        f"signal={birth_stats['residual_signal_ratio']:.3f}, "
                        f"candidates={birth_stats['candidate_peaks']}, "
                        f"points={birth_stats['points_before']}->"
                        f"{birth_stats['points_after']}, "
                        f"confidence={birth_stats['selected_confidence_mean']:.3e}, "
                        f"support={birth_stats['selected_support_mean']:.3f}"
                    )
                    if tb_writer:
                        for key, value in birth_stats.items():
                            if key != "iteration":
                                tb_writer.add_scalar(
                                    f"residual_birth/{key}", value, iteration
                                )
            if gaussians.get_density.shape[0] == 0:
                raise ValueError(
                    "No Gaussian left. Change adaptive control hyperparameters!"
                )

            timer.start("optimizer")
            # Optimization
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # First increase boundary representation order, then let the exact
            # forward/adjoint pair restore data consistency in the same event.
            if (
                opt.edge_normal_sharpening
                and iteration < opt.iterations
                and iteration >= opt.edge_sharpen_from_iter
                and iteration <= opt.edge_sharpen_until_iter
                and (iteration - opt.edge_sharpen_from_iter)
                % opt.edge_sharpen_interval
                == 0
            ):
                edge_stats = apply_edge_normal_sharpening(
                    scene, gaussians, pipe, opt, iteration
                )
                edge_stats = {
                    "iteration": int(iteration),
                    **edge_stats,
                }
                edge_history_path = osp.join(
                    scene.model_path, "edge_normal_history.yml"
                )
                with open(edge_history_path, "a", encoding="utf-8") as f:
                    yaml.safe_dump(
                        [edge_stats],
                        f,
                        sort_keys=False,
                        allow_unicode=True,
                    )
                tqdm.write(
                    f"[ITER {iteration}] Asymmetric edge split: "
                    f"applied={edge_stats['applied']}, "
                    f"selected={edge_stats['selected']}/"
                    f"{edge_stats['candidates']}, "
                    f"attempted={edge_stats['attempted_selected']}, "
                    f"trials={edge_stats['backtracking_trials']}, "
                    f"contrast={edge_stats['selected_contrast_mean']:.3f}, "
                    f"power={edge_stats['selected_power_mean']:.3f}, "
                    f"points={edge_stats['points_before']}->"
                    f"{edge_stats['points_after']}, "
                    f"exact_mse="
                    f"{edge_stats['exact_projection_mse_before']:.3e}->"
                    f"{edge_stats['exact_projection_mse_after']:.3e}"
                )
                if tb_writer:
                    for key, value in edge_stats.items():
                        if key != "iteration":
                            tb_writer.add_scalar(
                                f"edge_normal/{key}", value, iteration
                            )

            if (
                opt.adjoint_density_correction
                and iteration < opt.iterations
                and iteration >= opt.adjoint_correction_from_iter
                and iteration <= opt.adjoint_correction_until_iter
                and (
                    iteration - opt.adjoint_correction_from_iter
                )
                % opt.adjoint_correction_interval
                == 0
            ):
                adjoint_stats = apply_adjoint_density_correction(
                    scene, gaussians, pipe, opt
                )
                adjoint_stats = {
                    "iteration": int(iteration),
                    **adjoint_stats,
                }
                adjoint_history_path = osp.join(
                    scene.model_path, "adjoint_density_history.yml"
                )
                with open(
                    adjoint_history_path, "a", encoding="utf-8"
                ) as f:
                    yaml.safe_dump(
                        [adjoint_stats],
                        f,
                        sort_keys=False,
                        allow_unicode=True,
                    )
                tqdm.write(
                    f"[ITER {iteration}] Exact adjoint density correction: "
                    f"accepted={adjoint_stats['accepted']}, "
                    f"factor={adjoint_stats['accepted_factor']:.4f}, "
                    f"exact_mse="
                    f"{adjoint_stats['exact_projection_mse_before']:.3e}->"
                    f"{adjoint_stats['exact_projection_mse_after']:.3e}, "
                    f"improvement="
                    f"{adjoint_stats['exact_projection_relative_improvement']:.3%}"
                )
                if tb_writer:
                    for key, value in adjoint_stats.items():
                        if key != "iteration":
                            tb_writer.add_scalar(
                                f"adjoint_density/{key}", value, iteration
                            )

            if (
                opt.residual_guided_split
                and iteration < opt.iterations
                and iteration >= opt.exact_correction_from_iter
                and iteration <= opt.exact_correction_until_iter
                and (
                    iteration - opt.exact_correction_from_iter
                ) % opt.exact_correction_interval
                == 0
            ):
                exact_volume_target, correction_stats = (
                    build_exact_projector_target(
                        scene,
                        gaussians,
                        pipe,
                        opt,
                    )
                )
                correction_stats = {
                    "iteration": int(iteration),
                    **correction_stats,
                }
                correction_history_path = osp.join(
                    scene.model_path, "exact_correction_history.yml"
                )
                with open(
                    correction_history_path, "a", encoding="utf-8"
                ) as f:
                    yaml.safe_dump(
                        [correction_stats],
                        f,
                        sort_keys=False,
                        allow_unicode=True,
                    )
                tqdm.write(
                    f"[ITER {iteration}] Exact SIRT target: "
                    f"projection_mae="
                    f"{correction_stats['projection_residual_mae']:.3e}, "
                    f"correction_mae="
                    f"{correction_stats['correction_abs_mean']:.3e}, "
                    f"target_change="
                    f"{correction_stats['target_abs_change_mean']:.3e}"
                )
                if tb_writer:
                    for key, value in correction_stats.items():
                        if key != "iteration":
                            tb_writer.add_scalar(
                                f"exact_correction/{key}", value, iteration
                            )

            # Accumulate optimization wall time only. Evaluation and image/
            # volume serialization are intentionally excluded.
            cumulative_train_seconds += time.perf_counter() - iteration_wall_start

            timer.start("eval")
            # Save gaussians
            if not scene.metrics_only and (iteration in saving_iterations or iteration == opt.iterations):
                tqdm.write(f"[ITER {iteration}] Saving Gaussians")
                scene.save(iteration, queryfunc)

            # Save checkpoints
            if not scene.metrics_only and iteration in checkpoint_iterations:
                tqdm.write(f"[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration, cumulative_train_seconds),
                    ckpt_save_path + "/chkpnt" + str(iteration) + ".pth",
                )

            # Progress bar
            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss['total'].item():.1e}",
                        "pts": f"{gaussians.get_density.shape[0]:2.1e}",
                    }
                )
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Logging
            metrics = {}
            for l in loss:
                metrics["loss_" + l] = loss[l].item()
            for param_group in gaussians.optimizer.param_groups:
                metrics[f"lr_{param_group['name']}"] = param_group["lr"]
            training_report(
                tb_writer,
                iteration,
                metrics,
                iter_start.elapsed_time(iter_end),
                testing_iterations,
                scene,
                lambda x, y: render(x, y, pipe),
                queryfunc,
                saving_iterations,
                cumulative_train_seconds,
            )

            timer.tick(iteration)

    timer.finalize()


def training_report(
    tb_writer,
    iteration,
    metrics_train,
    elapsed,
    testing_iterations,
    scene: Scene,
    renderFunc,
    queryFunc,
    saving_iterations,
    cumulative_train_seconds,
):
    # Add training statistics
    if tb_writer:
        for key in list(metrics_train.keys()):
            tb_writer.add_scalar(f"train/{key}", metrics_train[key], iteration)
        tb_writer.add_scalar("train/iter_time", elapsed, iteration)
        tb_writer.add_scalar(
            "train/total_points", scene.gaussians.get_xyz.shape[0], iteration
        )

    if iteration in testing_iterations or iteration in saving_iterations:
        # Evaluate 2D rendering performance
        elapsed_label = format_elapsed_time(cumulative_train_seconds)
        eval_save_path = osp.join(
            scene.model_path,
            "eval",
            f"iter_{iteration:06d}_time_{elapsed_label}",
        )
        os.makedirs(eval_save_path, exist_ok=True)
        with open(osp.join(eval_save_path, "training_time.yml"), "w") as f:
            yaml.safe_dump(
                {
                    "iteration": iteration,
                    "optimization_time_seconds": float(cumulative_train_seconds),
                    "optimization_time_formatted": elapsed_label,
                    "excludes_evaluation_and_serialization": True,
                },
                f,
                sort_keys=False,
            )
        torch.cuda.empty_cache()

        validation_configs = [
            {"name": "render_train", "cameras": scene.getTrainCameras()},
            {"name": "render_test", "cameras": scene.getTestCameras()},
        ]
        psnr_2d, ssim_2d = None, None
        for config in validation_configs:
            if config["cameras"] and len(config["cameras"]) > 0:
                images = []
                gt_images = []
                image_show_2d = []
                # Render projections
                show_idx = np.linspace(0, len(config["cameras"]), 7).astype(int)[1:-1]
                for idx, viewpoint in enumerate(config["cameras"]):
                    image = renderFunc(
                        viewpoint,
                        scene.gaussians,
                    )["render"]
                    gt_image = viewpoint.original_image.to("cuda")
                    images.append(image)
                    gt_images.append(gt_image)
                    if tb_writer and not getattr(scene, "metrics_only", False) and idx in show_idx:
                        image_show_2d.append(
                            torch.from_numpy(
                                show_two_slice(
                                    gt_image[0],
                                    image[0],
                                    f"{viewpoint.image_name} gt",
                                    f"{viewpoint.image_name} render",
                                    vmin=gt_image[0].min() if iteration != 1 else None,
                                    vmax=gt_image[0].max() if iteration != 1 else None,
                                    save=True,
                                )
                            )
                        )
                images = torch.concat(images, 0).permute(1, 2, 0)
                gt_images = torch.concat(gt_images, 0).permute(1, 2, 0)

                psnr_2d, psnr_2d_projs = metric_proj(gt_images, images, "psnr")
                ssim_2d, ssim_2d_projs = metric_proj(gt_images, images, "ssim")
                eval_dict_2d = {
                    "psnr_2d": psnr_2d,
                    "ssim_2d": ssim_2d,
                    "psnr_2d_projs": psnr_2d_projs,
                    "ssim_2d_projs": ssim_2d_projs,
                }
                with open(
                    osp.join(eval_save_path, f"eval2d_{config['name']}.yml"),
                    "w",
                ) as f:
                    yaml.dump(
                        eval_dict_2d, f, default_flow_style=False, sort_keys=False
                    )

                if tb_writer and not getattr(scene, "metrics_only", False):
                    image_show_2d = torch.from_numpy(
                        np.concatenate(image_show_2d, axis=0)
                    )[None].permute([0, 3, 1, 2])
                    tb_writer.add_images(
                        config["name"] + f"/{viewpoint.image_name}",
                        image_show_2d,
                        global_step=iteration,
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/psnr_2d", psnr_2d, iteration
                    )
                    tb_writer.add_scalar(
                        config["name"] + "/ssim_2d", ssim_2d, iteration
                    )

        vol_gt = scene.vol_gt
        # Evaluate 3D reconstruction performance
        vol_pred = queryFunc(scene.gaussians)["vol"]
        psnr_3d, _ = metric_vol(vol_gt, vol_pred, "psnr")
        ssim_3d, ssim_3d_axis = metric_vol(vol_gt, vol_pred, "ssim")

        # Save every reconstructed slice only at requested save iterations.
        if iteration in saving_iterations and not getattr(scene, "metrics_only", False):
            slices_dir_name = (
                f"slices_PSNR_{float(psnr_3d):.3f}_SSIM_{float(ssim_3d):.3f}"
            )
            slices_save_path = osp.join(eval_save_path, slices_dir_name)
            os.makedirs(slices_save_path, exist_ok=True)

            vol_pred_np = vol_pred.detach().cpu().numpy()
            vol_gt_np = vol_gt.detach().cpu().numpy()
            # Use one physical attenuation window for GT and prediction across
            # every slice and iteration. Independent per-slice normalization
            # hides global density bias and makes equal values appear with
            # different grays.
            display_gray_min = float(vol_gt_np.min())
            display_gray_max = float(vol_gt_np.max())
            if display_gray_max - display_gray_min < 1e-8:
                display_gray_max = display_gray_min + 1.0
            with open(
                osp.join(slices_save_path, "display_grayscale.yml"),
                "w",
                encoding="utf-8",
            ) as f:
                yaml.safe_dump(
                    {
                        "black_attenuation": display_gray_min,
                        "white_attenuation": display_gray_max,
                        "shared_by": ["gt", "prediction"],
                        "values_outside_window_are_clipped": True,
                        "window_is_global_ground_truth_range": True,
                    },
                    f,
                    sort_keys=False,
                )
            # Use one absolute-error grayscale for every slice and iteration.
            # Because the ground-truth volume is fixed, this also makes the
            # 10k and 20k difference images directly comparable.
            diff_gray_max = float(vol_gt_np.max() - vol_gt_np.min())
            if diff_gray_max < 1e-8:
                diff_gray_max = 1.0

            with open(osp.join(slices_save_path, "diff_grayscale.yml"), "w") as f:
                yaml.safe_dump(
                    {
                        "black_absolute_error": 0.0,
                        "white_absolute_error": diff_gray_max,
                        "values_above_white_are_clipped": True,
                    },
                    f,
                    sort_keys=False,
                )

            slice_axis = int(scene.scanner_cfg.get("previewSliceAxis", 0))
            if slice_axis not in (0, 1, 2):
                raise ValueError(
                    f"previewSliceAxis must be 0, 1, or 2; received {slice_axis}."
                )
            depth = vol_gt_np.shape[slice_axis]
            for i in range(depth):
                gt_slice = np.take(vol_gt_np, i, axis=slice_axis)
                pred_slice = np.take(vol_pred_np, i, axis=slice_axis)
                if scene.scanner_cfg.get("restoreRawSliceXY", False):
                    gt_slice = gt_slice.T
                    pred_slice = pred_slice.T
                diff_slice = np.abs(pred_slice - gt_slice)

                gt_slice_u8 = scale_to_uint8(
                    gt_slice,
                    value_min=display_gray_min,
                    value_max=display_gray_max,
                )
                pred_slice_u8 = scale_to_uint8(
                    pred_slice,
                    value_min=display_gray_min,
                    value_max=display_gray_max,
                )
                diff_slice_u8 = scale_to_uint8(
                    diff_slice, value_min=0.0, value_max=diff_gray_max
                )

                save_uint8_bmp(
                    osp.join(slices_save_path, f"gt_{i:04d}.bmp"), gt_slice_u8
                )
                save_uint8_bmp(
                    osp.join(slices_save_path, f"pred_{i:04d}.bmp"), pred_slice_u8
                )
                save_uint8_bmp(
                    osp.join(slices_save_path, f"diff_{i:04d}.bmp"), diff_slice_u8
                )

        eval_dict = {
            "psnr_3d": psnr_3d,
            "ssim_3d": ssim_3d,
            "ssim_3d_x": ssim_3d_axis[0],
            "ssim_3d_y": ssim_3d_axis[1],
            "ssim_3d_z": ssim_3d_axis[2],
        }
        if hasattr(scene.gaussians, '_continuous_tv_stats'):
            eval_dict['continuous_last_sample_diagnostics'] = {
                key: float(value.detach().item())
                for key, value in scene.gaussians._continuous_tv_stats.items()}
        if scene.gaussians.learnable_power_enabled:
            power_parameter = scene.gaussians.get_power.detach()
            power = (
                power_parameter
                if scene.gaussians.power_active
                else torch.full_like(power_parameter, 2.0)
            )
            power_stats = {
                "iteration": int(iteration),
                "active": bool(scene.gaussians.power_active),
                "mass_normalized": True,
                "count": int(power.numel()),
                "min": float(power.min().item()),
                "q10": float(torch.quantile(power, 0.10).item()),
                "median": float(torch.quantile(power, 0.50).item()),
                "mean": float(power.mean().item()),
                "q90": float(torch.quantile(power, 0.90).item()),
                "max": float(power.max().item()),
                "fraction_above_2_25": float((power > 2.25).float().mean().item()),
                "fraction_above_3": float((power > 3.0).float().mean().item()),
            }
            with open(osp.join(eval_save_path, "gaussian_power.yml"), "w") as f:
                yaml.safe_dump(power_stats, f, sort_keys=False)
            eval_dict.update(
                {
                    "gaussian_power_mean": power_stats["mean"],
                    "gaussian_power_median": power_stats["median"],
                }
            )
        with open(osp.join(eval_save_path, "eval3d.yml"), "w") as f:
            yaml.dump(eval_dict, f, default_flow_style=False, sort_keys=False)
        if tb_writer and not getattr(scene, "metrics_only", False):
            image_show_3d = np.concatenate(
                [
                    show_two_slice(
                        vol_gt[..., i],
                        vol_pred[..., i],
                        f"slice {i} gt",
                        f"slice {i} pred",
                        vmin=vol_gt[..., i].min(),
                        vmax=vol_gt[..., i].max(),
                        save=True,
                    )
                    for i in np.linspace(0, vol_gt.shape[2], 7).astype(int)[1:-1]
                ],
                axis=0,
            )
            image_show_3d = torch.from_numpy(image_show_3d)[None].permute([0, 3, 1, 2])
            tb_writer.add_images(
                "reconstruction/slice-gt_pred_diff",
                image_show_3d,
                global_step=iteration,
            )
            tb_writer.add_scalar("reconstruction/psnr_3d", psnr_3d, iteration)
            tb_writer.add_scalar("reconstruction/ssim_3d", ssim_3d, iteration)
        message = (
            f"[ITER {iteration}] Evaluating: psnr3d {psnr_3d:.3f}, "
            f"ssim3d {ssim_3d:.3f}, psnr2d {psnr_2d:.3f}, ssim2d {ssim_2d:.3f}"
        )
        if scene.gaussians.learnable_power_enabled:
            message += (
                f", pmean {power_stats['mean']:.3f}, "
                f"p10/p90 {power_stats['q10']:.3f}/{power_stats['q90']:.3f}"
            )
        tqdm.write(message)

        # Record other metrics
        if tb_writer:
            tb_writer.add_histogram(
                "scene/density_histogram", scene.gaussians.get_density, iteration
            )

    torch.cuda.empty_cache()


if __name__ == "__main__":
    # fmt: off
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5_000, 10_000, 20_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    args.test_iterations.append(args.iterations)
    args.test_iterations.append(1)
    # fmt: on

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Load configuration files
    args_dict = vars(args)
    if args.config is not None:
        print(f"Loading configuration file from {args.config}")
        cfg = load_config(args.config)
        for key in list(cfg.keys()):
            args_dict[key] = cfg[key]

    # A fresh experiment owns its exact -m directory.  Reusing the same
    # Gaussian or Matérn path therefore produces a clean one-to-one comparison
    # without stale checkpoints, slices, or TensorBoard events.
    reset_output_directory_for_fresh_run(args.model_path, args.start_checkpoint)

    # Set up logging writer
    tb_writer = prepare_output_and_logger(args)

    print("Optimizing " + args.model_path)

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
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

    # All done
    print("Training complete.")
