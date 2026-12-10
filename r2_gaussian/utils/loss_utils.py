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

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from math import exp
import torch.nn as nn


def tv_3d_loss(vol, reduction="sum"):

    dx = torch.abs(torch.diff(vol, dim=0))
    dy = torch.abs(torch.diff(vol, dim=1))
    dz = torch.abs(torch.diff(vol, dim=2))

    tv = torch.sum(dx) + torch.sum(dy) + torch.sum(dz)

    if reduction == "mean":
        total_elements = (
            (vol.shape[0] - 1) * vol.shape[1] * vol.shape[2]
            + vol.shape[0] * (vol.shape[1] - 1) * vol.shape[2]
            + vol.shape[0] * vol.shape[1] * (vol.shape[2] - 1)
        )
        tv = tv / total_elements
    return tv


def edge_preserving_tv_3d_loss(
    vol,
    relative_threshold=0.05,
    min_weight=0.10,
    guide_kernel_size=3,
    reduction="sum",
):
    """Self-guided 3D TV that does not smooth strong material boundaries.

    A detached, locally averaged copy of ``vol`` supplies the edge guide.  The
    guide gradient is normalized by the dynamic range of the current patch, so
    the threshold is independent of the attenuation units.  Weak gradients
    retain almost the full TV penalty, whereas strong gradients approach
    ``min_weight`` of the ordinary penalty.  Detaching the guide is important:
    it prevents the reconstruction from creating gradients merely to reduce
    its own regularization weight.
    """
    if vol.ndim != 3:
        raise ValueError("edge_preserving_tv_3d_loss expects a 3D tensor")
    if relative_threshold <= 0.0:
        raise ValueError("relative_threshold must be positive")
    if not 0.0 <= min_weight <= 1.0:
        raise ValueError("min_weight must be in [0, 1]")
    if guide_kernel_size <= 0 or guide_kernel_size % 2 == 0:
        raise ValueError("guide_kernel_size must be a positive odd integer")

    guide = vol.detach()
    if guide_kernel_size > 1:
        padding = guide_kernel_size // 2
        guide = F.pad(
            guide[None, None],
            (padding, padding, padding, padding, padding, padding),
            mode="replicate",
        )
        guide = F.avg_pool3d(
            guide,
            kernel_size=guide_kernel_size,
            stride=1,
        )[0, 0]

    # A relative threshold avoids introducing a data-set-specific attenuation
    # scale.  Constant patches fall back to machine epsilon and have zero TV.
    guide_range = (guide.amax() - guide.amin()).clamp_min(
        torch.finfo(vol.dtype).eps
    )
    edge_threshold = float(relative_threshold) * guide_range

    diffs = [torch.diff(vol, dim=axis) for axis in range(3)]
    guide_diffs = [torch.abs(torch.diff(guide, dim=axis)) for axis in range(3)]
    weights = [
        float(min_weight)
        + (1.0 - float(min_weight))
        / (1.0 + (guide_diff / edge_threshold).square())
        for guide_diff in guide_diffs
    ]
    weighted_terms = [
        weight * torch.abs(diff) for weight, diff in zip(weights, diffs)
    ]
    loss = sum(term.sum() for term in weighted_terms)

    if reduction == "mean":
        loss = loss / sum(term.numel() for term in weighted_terms)
    elif reduction != "sum":
        raise ValueError("reduction must be 'sum' or 'mean'")
    return loss


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()


def gradient_l1_2d_loss(network_output, gt):
    """Match horizontal and vertical projection derivatives with an L1 norm.

    CT attenuation fidelity alone can tolerate a slightly displaced or
    broadened transition.  Finite differences expose that transition directly
    while remaining linear, local, and fully differentiable.
    """
    if network_output.shape != gt.shape:
        raise ValueError("network_output and gt must have identical shapes")
    if network_output.ndim < 2:
        raise ValueError("gradient_l1_2d_loss expects at least two dimensions")

    pred_dx = torch.diff(network_output, dim=-1)
    gt_dx = torch.diff(gt, dim=-1)
    pred_dy = torch.diff(network_output, dim=-2)
    gt_dy = torch.diff(gt, dim=-2)
    return 0.5 * (
        torch.abs(pred_dx - gt_dx).mean()
        + torch.abs(pred_dy - gt_dy).mean()
    )


def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [
            exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(
        _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    )
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)
