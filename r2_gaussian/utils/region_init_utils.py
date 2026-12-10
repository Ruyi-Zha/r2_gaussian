"""Disjoint weighted spatial partitions; each selected BP voxel belongs once."""
import heapq
import time
import numpy as np
from .adaptive_init_utils import rotation_matrix_to_quaternion


def grouped_moments(points, weights, labels, count, spacing):
    """Float64 centered moments for disjoint groups, without per-group reductions."""
    points = np.asarray(points, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    mass = np.bincount(labels, weights=weights, minlength=count)
    numbers = np.bincount(labels, minlength=count)
    if (mass <= 0).any() or (numbers == 0).any():
        raise ValueError('Empty or nonpositive region')
    means = np.stack([np.bincount(labels, weights=weights*points[:,a],
        minlength=count)/mass for a in range(3)], axis=1)
    delta = points-means[labels]
    covariance = np.empty((count,3,3))
    for a in range(3):
        for b in range(a,3):
            value = np.bincount(labels, weights=weights*delta[:,a]*delta[:,b],
                minlength=count)/mass
            covariance[:,a,b] = covariance[:,b,a] = value
    covariance += np.diag(np.asarray(spacing)**2/12)[None]
    average = mass/numbers
    variance = np.bincount(labels, weights=(weights-average[labels])**2,
        minlength=count)/numbers
    contrast = np.sqrt(variance)/np.maximum(average,1e-20)
    return means, covariance, mass, np.minimum(1.,contrast)


def shape_confidence(relative_contrast):
    """Retain covariance shape in contrasting regions, with bounded log-axis gain.

    Zero contrast stays isotropic; 10% CV retains half the log anisotropy.
    The 0.75 cap avoids trusting BP-derived region shape completely.
    """
    c = np.asarray(relative_contrast, dtype=np.float64)
    return np.minimum(.75, c*c/(c*c+.1**2))


def region_priority(mass, variance, relative_contrast):
    """Bounded detail allocation: retain geometric coverage with up to 4x priority.

    Contrast is measured from BP, so this may also prioritize artifacts; the
    bounded gain prevents it from completely excluding uniform material.
    """
    gate = relative_contrast**2/(relative_contrast**2+.1**2)
    return float(mass*np.sum(variance)*(1.+3.*gate))


def choose_region_cut(coordinate, density):
    """Contiguous split minimizing normalized spatial and density SSE.

    Density SSE is unweighted: weighting it again by attenuation would bias
    against low-density structures. The 10% count floor prevents tiny slivers.
    This is a BP fitting heuristic, not a ground-truth boundary detector.
    """
    x = np.asarray(coordinate, dtype=np.float64)
    w = np.asarray(density, dtype=np.float64)
    cuts = np.flatnonzero(np.diff(x)) + 1
    if not len(cuts):
        raise ValueError('No valid coordinate plane')
    balanced = cuts[(cuts >= max(1, len(x)*.1)) & (cuts <= len(x)*.9)]
    if len(balanced):
        cuts = balanced
    score = np.zeros(len(cuts))
    # Normalized SSE alone gives arbitrarily tiny BP fluctuations full weight.
    # Gate by relative contrast; 10% CV gives half the maximum density weight.
    cv = float(w.std()/max(abs(float(w.mean())), 1e-20))
    density_weight = .5 * cv**2/(cv**2 + .1**2)
    for values, importance in ((x, 1.), (w, density_weight)):
        centered = values-values.mean()
        total = np.dot(centered, centered)
        if total <= 1e-20:
            continue
        sums = np.cumsum(centered)[cuts-1]
        reduction = sums**2/cuts + sums**2/(len(x)-cuts)
        score += importance*np.maximum(0., 1.-reduction/total)
    return int(cuts[np.argmin(score)])


def ensure_region_coverage(result, neighbor_distance, factor=1.):
    """Heuristic spacing-based volume floor; preserve each region's integral."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Coverage factor must be finite and positive')
    old = result['scales'].copy()
    distance = np.asarray(neighbor_distance).reshape(-1)
    if len(distance)!=len(old) or not np.isfinite(distance).all() or (distance<=0).any():
        raise ValueError('Invalid region neighbor distances')
    geometric = old.prod(1)**(1/3)
    multiplier = np.maximum(1.,factor*distance/geometric)
    new = (old*multiplier[:,None]).clip(.001001,.999999)
    result['scales'] = new.astype(np.float32)
    result['density'] *= (old.prod(1)/result['scales'].prod(1))[:,None]
    return dict(coverage_factor=factor,expanded_fraction=float(np.mean(multiplier>1.)),
        scale_multiplier_quantiles=np.quantile(multiplier,[0,.5,.9,1]).tolist(),
        scales_before_quantiles=np.quantile(old,[0,.5,.9,1]).tolist(),
        scales_after_quantiles=np.quantile(result['scales'],[0,.5,.9,1]).tolist(),
        neighbor_distance_quantiles=np.quantile(distance,[0,.5,.9,1]).tolist())


def fit_regions(volume, spacing, origin, count, threshold=.05):
    started = time.perf_counter()
    volume = np.asarray(volume)
    spacing, origin = np.asarray(spacing), np.asarray(origin)
    if volume.ndim != 3 or not np.isfinite(volume).all() or count < 1:
        raise ValueError('Invalid volume/count')
    mask = volume > threshold
    if mask.sum() < count:
        positive = volume[volume > 0]
        if positive.size < count:
            raise ValueError('Not enough positive voxels for matched Gaussian count')
        threshold = np.partition(positive, max(0,len(positive)-4*count))[max(0,len(positive)-4*count)]
        mask = (volume > 0) & (volume >= threshold)
    coords = np.argwhere(mask)
    weights = volume[mask].astype(np.float64)
    heap, leaves = [], []
    serial = 0

    def push(ids):
        nonlocal serial
        p, w = coords[ids]*spacing, weights[ids]
        mass = w.sum()
        mean = np.sum(p*w[:,None],axis=0)/mass
        variance = np.sum((p-mean)**2*w[:,None],axis=0)/mass
        axis = int(np.argmax(variance))
        contrast = float(w.std()/max(float(w.mean()),1e-20))
        item = (-region_priority(mass, variance, contrast), serial, ids, axis)
        serial += 1
        (heapq.heappush(heap,item) if len(ids)>1 else leaves.append(item))

    push(np.arange(len(coords)))
    while len(heap)+len(leaves) < count:
        _, _, ids, axis = heapq.heappop(heap)
        order = np.argsort(coords[ids,axis],kind='stable')
        ids = ids[order]
        # Split only between coordinate planes: regions cannot interleave.
        cuts = np.flatnonzero(np.diff(coords[ids,axis]))+1
        if not len(cuts):
            raise RuntimeError('Degenerate region split')
        cut = choose_region_cut(coords[ids,axis], weights[ids])
        push(ids[:cut]); push(ids[cut:])
    partition_seconds = time.perf_counter()-started
    started = time.perf_counter()
    labels = np.empty(len(coords),dtype=np.int64)
    for label, (_, _, ids, _) in enumerate(sorted(heap+leaves,key=lambda x:x[1])):
        labels[ids] = label
    xyz, covariance, sums, relative_contrast = grouped_moments(
        coords*spacing+origin, weights, labels, count, spacing)
    shape_confidences = shape_confidence(relative_contrast)
    values, axes = np.linalg.eigh(covariance)
    log_scale = .5*np.log(np.maximum(values,1e-20))
    log_mean = log_scale.mean(axis=1,keepdims=True)
    sizes = np.exp(log_mean+shape_confidences[:,None]*(log_scale-log_mean))
    sizes = sizes.clip(.001001,.999999).astype(np.float32)
    axes[np.linalg.det(axes)<0,:,0] *= -1
    rotations = [rotation_matrix_to_quaternion(axis) for axis in axes]
    masses = sums*np.prod(spacing)
    covered = len(labels)
    moments_seconds = time.perf_counter()-started
    density = masses/((2*np.pi)**1.5*sizes.prod(1))
    return dict(xyz=np.asarray(xyz,np.float32),scales=sizes,
        rotations=np.asarray(rotations,np.float32),density=density.astype(np.float32)[:,None]), dict(
        selected_voxels=len(coords),assigned_voxels=covered,region_count=count,
        threshold=float(threshold),raw_region_integral=float(masses.sum()),
        moment_backend='grouped_float64_centered_batched_eigh',
        partition_seconds=partition_seconds, moments_seconds=moments_seconds,
        partition_policy='contrast_gated_spatial_and_density_sse',
        partition_density_weight_max=.5, partition_contrast_half_weight=.1,
        partition_min_child_fraction=.1,
        allocation_policy='mass_spread_times_bounded_contrast_priority',
        allocation_max_multiplier=4., allocation_contrast_half_weight=.1,
        anisotropy_policy='contrast_gated_log_axes_constant_volume',
        shape_contrast_half_weight=.1, shape_confidence_max=.75,
        region_contrast_quantiles=np.quantile(relative_contrast,[0,.5,.9,1]).tolist(),
        shape_confidence_quantiles=np.quantile(shape_confidences,[0,.5,.9,1]).tolist(),
        coordinate_convention='index_times_spacing_plus_origin',
        aspect_ratio_quantiles=np.quantile(sizes.max(1)/sizes.min(1),[0,.5,.9,1]).tolist())
