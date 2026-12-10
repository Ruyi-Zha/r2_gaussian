"""Mesh-free sampled regularization of the summed generalized-Gaussian field."""
import math
import torch
from torch.utils.checkpoint import checkpoint
from r2_gaussian.utils.gaussian_utils import build_rotation


def field_and_gradient(points, xyz, scales, rotations, density, powers, chunk=2048):
    """Analytic spatial derivative; autograd differentiates it w.r.t. parameters.

    No voxel queries, finite differences, support truncation or neighbor lists.
    Uniform spatial sampling estimates a volume average, not an exact integral.
    """
    def evaluate(x, s, r, d, p):
        rotation = build_rotation(r)
        delta = points[:, None, :] - x[None, :, :]
        local = torch.einsum('kni,nij->knj', delta, rotation)
        q = (local / s[None]).square().sum(-1).clamp_min(1e-12)
        p = p.reshape(1, -1)
        log_c = (1.5 * math.log(2 * math.pi) - math.log(4 * math.pi)
                 - (3 / p) * math.log(2) - torch.lgamma(3 / p) + torch.log(p))
        value = d.reshape(1, -1) * torch.exp(log_c - 0.5 * q.pow(p / 2))
        # d exp(-q^(p/2)/2)/dq = -(p/4) q^(p/2-1) exp(...).
        # dq/dlocal = 2*local/s^2. Do not count that factor of two twice.
        grad_local = (-0.25 * p * q.pow(p / 2 - 1) * value)[..., None] * 2 * local / s[None].square()
        grad = torch.einsum('knj,nij->kni', grad_local, rotation)
        return value.sum(1), grad.sum(1)

    value = points.new_zeros(len(points))
    gradient = points.new_zeros((len(points), 3))
    for start in range(0, len(xyz), chunk):
        inputs = tuple(t[start:start+chunk] for t in (xyz, scales, rotations, density, powers))
        if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
            v, g = checkpoint(evaluate, *inputs, use_reentrant=False)
        else:
            v, g = evaluate(*inputs)
        value = value + v
        gradient = gradient + g
    return value, gradient


@torch.no_grad()
def select_candidates(points, xyz, scales, rotations, neighbors=128):
    """Rank by ellipsoidal distance, not Euclidean distance to tiny centres.

    Selection remains O(samples*balls), but has no autograd graph. Top-k is
    an approximation: increase neighbors to audit overlapping broad kernels.
    """
    matrix = build_rotation(rotations)
    scores = []
    for start in range(0, len(xyz), 4096):
        local = torch.einsum('kni,nij->knj',
            points[:, None]-xyz[None, start:start+4096], matrix[start:start+4096])
        scores.append((local / scales[None, start:start+4096]).square().sum(-1))
    return torch.cat(scores, dim=1).topk(min(neighbors, len(xyz)), largest=False).indices


def local_field_and_gradient(points, xyz, scales, rotations, density, powers, indices):
    """Same analytic field as full query, restricted to detached candidates."""
    k, n = indices.shape
    matrix = build_rotation(rotations[indices].reshape(-1, 4)).reshape(k, n, 3, 3)
    local = torch.einsum('kni,knij->knj', points[:, None]-xyz[indices], matrix)
    s = scales[indices]
    q = (local/s).square().sum(-1).clamp_min(1e-12)
    p = powers[indices].squeeze(-1)
    log_c = (1.5*math.log(2*math.pi)-math.log(4*math.pi)
             -3/p*math.log(2)-torch.lgamma(3/p)+torch.log(p))
    value = density[indices].squeeze(-1)*torch.exp(log_c-.5*q.pow(p/2))
    grad_local = (-.5*p*q.pow(p/2-1)*value)[..., None]*local/s.square()
    gradient = torch.einsum('knj,knij->kni', grad_local, matrix)
    return value.sum(1), gradient.sum(1)


@torch.no_grad()
def mixed_points(xyz, scales, density, bounds, samples):
    """Half uniform, half four-point material clusters; deliberately mixed loss.

    This is NOT an unbiased uniform-volume TV estimator. Both strata have
    equal sample counts and hence equal loss weight. Reflection avoids atoms
    at the boundary created by clamping out-of-bounds samples.
    """
    half = samples // 2
    uniform = bounds[0] + torch.rand((half, 3), device=xyz.device) * (bounds[1]-bounds[0])
    mass = (density.flatten()*scales.prod(-1)).clamp_min(1e-20)
    ids = torch.multinomial(mass, half//4, replacement=True)
    centers = xyz[ids]
    radius = scales[ids].square().mean(-1).sqrt().clamp_max((bounds[1]-bounds[0]).min()/4)
    local = centers[:, None] + torch.randn((len(ids), 4, 3), device=xyz.device)*radius[:, None, None]
    span = bounds[1]-bounds[0]
    phase = torch.remainder(local-bounds[0], 2*span)
    local = bounds[0] + torch.minimum(phase, 2*span-phase)
    return torch.cat((uniform, local.reshape(-1, 3)))


@torch.no_grad()
def contribution_candidates(points, xyz, scales, rotation, density, length, cap, coverage):
    """Fixed-p=2 full scan, rank by value plus L1 spatial-gradient magnitude.

    Returns a ragged mask within a bounded candidate array. Residual gradient
    bound is absolute, NOT relative to the possibly cancelling summed gradient.
    """
    matrices = build_rotation(rotation)
    scores, values, gradients = [], points.new_zeros(len(points)), points.new_zeros((len(points), 3))
    magnitudes = points.new_zeros(len(points))
    for start in range(0, len(xyz), 4096):
        end = start+4096
        local = torch.einsum('kni,nij->knj', points[:, None]-xyz[None, start:end], matrices[start:end])
        s = scales[None, start:end]
        value = density[start:end].reshape(1, -1)*torch.exp(-.5*(local/s).square().sum(-1))
        g = torch.einsum('knj,nij->kni', -value[..., None]*local/s.square(), matrices[start:end])
        gm = g.abs().sum(-1)
        scores.append(value+length*gm)
        values += value.sum(1)
        gradients += g.sum(1)
        magnitudes += gm.sum(1)
    score = torch.cat(scores, 1)
    total = score.sum(1)
    top, ids = score.topk(min(cap, len(xyz)), dim=1)
    cumulative = top.cumsum(1)
    mask = (cumulative-top < coverage*total[:, None]) & (top > 0)
    mask[:, 0] = True
    covered = (top*mask).sum(1)
    missing = (total-covered).clamp_min(0)
    stats = {
        'candidate_mean': mask.sum(1).float().mean(),
        'uncovered_score_fraction': (missing/total.clamp_min(1e-20)).mean(),
        'coverage_target_missed_fraction': (covered < coverage*total).float().mean(),
        'omitted_gradient_l1_bound_mean': (missing/length).mean(),
    }
    return ids, mask, values, gradients, stats


def edge_guide_magnitude(gradient, half):
    """Smooth magnitudes, never signed vectors across opposing boundaries.

    Keep pointwise strong edges even when other cluster points are flat.
    The caller detaches this guide; it is not an extra spatial loss.
    """
    magnitude = gradient.abs()
    groups = magnitude[half:].reshape(-1, 4, 3)
    local = torch.maximum(groups, groups.mean(1, keepdim=True))
    return torch.cat((magnitude[:half], local.reshape(-1, 3)), dim=0)


def continuous_edge_tv(model, bbox, samples=64, length=0.0078125,
                       relative_threshold=0.05, min_weight=0.1, neighbors=512):
    xyz = model.get_xyz
    bounds = torch.as_tensor(bbox, device=xyz.device, dtype=xyz.dtype)
    scales, rotation, density = model.get_scaling, model.get_rotation, model.get_density
    if model.learnable_power_enabled:
        raise ValueError('Improved mesh-free regularizer requires fixed p=2')
    if samples < 8 or samples % 8:
        raise ValueError('samples must be a positive multiple of 8')
    points = mixed_points(xyz, scales, density, bounds, samples)
    indices, mask, guide, guide_grad, stats = contribution_candidates(
        points, xyz, scales, rotation, density, length, neighbors, .995)
    with torch.no_grad():
        # Opposite sides of a thin feature must not cancel in the edge guide.
        half = samples//2
        magnitude = edge_guide_magnitude(guide_grad, half)
        measured = torch.quantile(guide, .9).clamp_min(1e-6)
        previous = getattr(model, '_continuous_amplitude_ema', measured)
        amplitude = .95*previous + .05*measured
        model._continuous_amplitude_ema = amplitude.detach()
        weights = min_weight + (1-min_weight) / (1 + (
            magnitude * length / (relative_threshold * amplitude)).square())
        stats['edge_weight_mean'] = weights.mean()
        stats['guide_sign_cancellation_fixed'] = weights.new_tensor(1.)
        model._continuous_tv_stats = stats
    # Specialize p=2: avoid pow/lgamma and build autograd only for candidates.
    k, n = indices.shape
    matrix = build_rotation(rotation[indices].reshape(-1, 4)).reshape(k, n, 3, 3)
    local = torch.einsum('kni,knij->knj', points[:, None]-xyz[indices], matrix)
    s = scales[indices]
    value = density[indices].squeeze(-1)*torch.exp(-.5*(local/s).square().sum(-1))*mask
    gradient = torch.einsum('knj,knij->kni', -value[..., None]*local/s.square(), matrix).sum(1)
    # length supplies explicit physical units; no grid spacing is queried.
    return (weights * gradient.abs() * length).mean()
