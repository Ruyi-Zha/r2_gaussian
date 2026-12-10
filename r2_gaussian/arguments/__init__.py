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
import os.path as osp
from argparse import ArgumentParser, Namespace

sys.path.append("./")
from r2_gaussian.utils.argument_utils import ParamGroup


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self._source_path = ""
        self._model_path = ""
        self.data_device = "cuda"
        self.ply_path = ""  # Path to initialization point cloud (if None, we will try to find `init_*.npy`.)
        self.scale_min = 0.0005  # percent of volume size
        self.scale_max = 0.5  # percent of volume size
        self.eval = True
        self.metrics_only = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = osp.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.compute_cov3D_python = False
        self.debug = False
        # Only the established Gaussian and the plate-capable Matérn-3/2
        # ablation are supported.
        self.kernel_type = "gaussian"
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.0002
        self.position_lr_final = 0.00002
        self.position_lr_max_steps = 30_000
        self.density_lr_init = 0.01
        self.density_lr_final = 0.001
        self.density_lr_max_steps = 30_000
        self.scaling_lr_init = 0.005
        self.scaling_lr_final = 0.0005
        self.scaling_lr_max_steps = 30_000
        self.rotation_lr_init = 0.001
        self.rotation_lr_final = 0.0001
        self.rotation_lr_max_steps = 30_000
        # Experimental Gaussian branch: learn a bounded generalized-Gaussian
        # exponent per primitive.  p=2 is the original Gaussian; larger p
        # produces a flatter core and faster-decaying tail.  The flag is off
        # by default, so the established main branch remains exactly p=2.
        self.learnable_gaussian_power = False
        # Start close to the original Gaussian and activate the extra shape
        # freedom only after the ordinary GS geometry/density has settled.
        self.gaussian_power_init = 2.001
        self.gaussian_power_min = 2.0
        self.gaussian_power_max = 4.0
        self.gaussian_power_from_iter = 4000
        self.gaussian_power_lr_init = 0.01
        self.gaussian_power_lr_final = 0.001
        self.gaussian_power_lr_max_steps = 10_000
        # One-sided sparse prior: most primitives remain Gaussian (p=2),
        # while strong projection evidence may pay the cost of a sharper p.
        self.lambda_gaussian_power = 1.0e-5
        self.lambda_dssim = 0.25
        # Experimental branch: measured projection derivatives provide direct
        # supervision for boundary location and transition sharpness.  It is
        # delayed until the coarse attenuation field has formed and then
        # introduced gradually to avoid fitting early high-frequency error.
        self.projection_gradient_loss = False
        self.lambda_projection_gradient = 0.20
        self.projection_gradient_from_iter = 2000
        self.projection_gradient_ramp_iters = 1000
        self.lambda_tv = 0.05
        self.continuous_edge_tv = False
        self.lambda_continuous_tv = 0.05
        self.continuous_tv_samples = 64
        self.continuous_tv_neighbors = 512
        self.continuous_tv_interval = 4
        self.continuous_tv_from_iter = 2000
        self.continuous_tv_decay_start = 0
        self.continuous_tv_decay_end = 0
        self.continuous_tv_length = 0.0078125
        self.tv_vol_size = 32
        # Experimental branch: preserve established material interfaces while
        # retaining ordinary TV denoising in flat regions.  The guide is a
        # detached, locally averaged reconstruction patch, so this option does
        # not use ground truth and cannot be gamed through its weight gradient.
        self.edge_preserving_tv = False
        self.edge_preserving_tv_from_iter = 2000
        self.edge_preserving_tv_ramp_iters = 1000
        # A guide gradient equal to 5% of the current patch's attenuation range
        # receives roughly half weight. Strong edges asymptote to 10% weight.
        self.edge_preserving_tv_relative_threshold = 0.05
        self.edge_preserving_tv_min_weight = 0.10
        self.edge_preserving_tv_guide_kernel = 3
        # Matérn-only shape prior.  Each primitive already learns three scales
        # and a rotation; local z is designated as thickness while the learned
        # quaternion is free to orient that plate in world space.
        self.lambda_matern_plate = 1.0e-4
        self.matern_plate_target_ratio = 0.20
        self.matern_plate_from_iter = 500
        self.density_min_threshold = 0.00001
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15000
        self.densify_grad_threshold = 5.0e-5
        self.densify_scale_threshold = 0.1  # percent of volume size
        self.max_screen_size = None
        self.max_scale = None  # percent of volume size
        self.max_num_gaussians = 500_000
        # Physics-conserving alternative to the original random Gaussian
        # split.  It is a separate branch flag so the established baseline is
        # byte-for-byte unchanged when the flag is absent.
        self.conservative_densification = False
        self.conservative_split_scale = 0.70
        self.conservative_split_min_scale_voxels = 2.0
        self.conservative_split_fraction = 0.002
        # Alternating exact-projector correction. This is independent of the
        # differentiable rasterizer: ASTRA computes a signed adjoint residual,
        # which is assigned to Gaussian densities by local responsibility.
        # A backtracking line search accepts only corrections that reduce the
        # error under the exact acquisition geometry.
        self.adjoint_density_correction = False
        self.adjoint_correction_from_iter = 3000
        self.adjoint_correction_until_iter = 9000
        self.adjoint_correction_interval = 2000
        self.adjoint_correction_relaxation = 0.5
        self.adjoint_correction_max_relative_change = 0.15
        self.adjoint_correction_clip_quantile = 0.995
        self.adjoint_correction_backtracking_steps = 4
        self.adjoint_correction_min_improvement = 1.0e-5
        # Boundary-aware asymmetric split. A voxelized reconstruction supplies
        # a 3D edge normal and the attenuation on its two sides. A broad,
        # symmetric Gaussian is replaced by two unequal-mass children while
        # exactly preserving parent mass, mean and covariance. This adds the
        # third-order asymmetry needed to represent a material discontinuity.
        self.edge_normal_sharpening = False
        self.edge_sharpen_from_iter = 5000
        self.edge_sharpen_until_iter = 9000
        self.edge_sharpen_interval = 2000
        self.edge_sharpen_gradient_quantile = 0.80
        self.edge_sharpen_fraction = 0.015
        self.edge_sharpen_normal_scale = 0.70
        self.edge_sharpen_min_scale_voxels = 1.50
        self.edge_sharpen_probe_scale = 0.75
        self.edge_sharpen_min_contrast = 0.08
        self.edge_sharpen_asymmetry = 0.75
        # Newly created boundary children receive an explicitly sharper,
        # mass-normalized generalized-Gaussian shape. Non-edge primitives
        # remain effectively p=2.
        self.edge_sharpen_power_init = 3.00
        self.edge_sharpen_power_gamma = 1.00
        # Backtrack the selected edge subset until its exact-projector MSE
        # increase stays within this budget.
        self.edge_sharpen_max_projection_increase = 0.30
        self.edge_sharpen_backtracking_steps = 3
        # Experimental branch. False preserves the original Gaussian
        # clone/split path and therefore the existing baseline command.  The
        # historical flag name is retained so existing branch commands keep
        # working, but the branch now creates Gaussians at peaks of the
        # backprojected positive projection residual instead of splitting
        # existing primitives.
        self.residual_guided_split = False
        self.residual_birth_from_iter = 3000
        self.residual_birth_until_iter = 8000
        self.residual_birth_interval = 1000
        self.residual_birth_count = 256
        # Adaptive residual controller.  Count decreases with the square root
        # of residual-energy ratio; density decreases linearly.  Very weak
        # late residuals are skipped instead of forcing a fixed birth budget.
        self.residual_birth_min_count = 32
        self.residual_birth_stop_ratio = 0.45
        self.residual_birth_count_power = 0.5
        self.residual_birth_density_power = 1.0
        self.residual_birth_nms_voxels = 5
        self.residual_birth_scale_voxels = 1.0
        self.residual_birth_density_scale = 0.5
        self.residual_birth_view_quantile = 0.85
        self.residual_birth_min_view_fraction = 0.10
        # Exact-projector consistency for the experimental branch.  At these
        # events the queried Gaussian volume is forward projected by ASTRA and
        # a sensitivity-normalized SIRT correction becomes a temporary 3D
        # target.  This constrains the volume represented by the Gaussians,
        # rather than only fitting the approximate rasterized projections.
        self.exact_correction_from_iter = 3000
        self.exact_correction_until_iter = 7000
        self.exact_correction_interval = 2000
        self.exact_correction_relaxation = 0.50
        self.exact_correction_clip_quantile = 0.995
        self.lambda_exact_volume = 0.02
        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = osp.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
