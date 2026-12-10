"""Local BP moments anchored to baseline points; no ground truth involved."""
import numpy as np
from .adaptive_init_utils import rotation_matrix_to_quaternion


def _moments(patches, offsets, spacing):
    """Batched weighted moments in local coordinates, avoiding cancellation."""
    # Full odd-sized windows are lexicographically ordered: reversed offsets
    # are their negatives. Averaging opposite samples cancels any affine ramp.
    # A ramp alone is not evidence for an elongated material component.
    if not np.array_equal(offsets, -offsets[::-1]):
        raise ValueError('Moment windows must contain ordered opposite pairs')
    symmetric = (patches+patches[:, ::-1])*.5
    weights = np.maximum(symmetric-np.quantile(symmetric, .2, axis=1)[:, None], 0)
    total = weights.sum(1)
    normalized = weights / np.maximum(total[:, None], 1e-20)
    coords = offsets * spacing
    # Retain the measured centroid as a position proposal, but its acceptance
    # is gated downstream by symmetric shape contrast and two-window agreement.
    raw_weights = np.maximum(patches-np.quantile(patches, .2, axis=1)[:,None], 0)
    mean = (raw_weights/np.maximum(raw_weights.sum(1)[:,None],1e-20)) @ coords
    covariance = np.einsum('bk,ki,kj->bij', normalized, coords, coords)
    # The symmetric distribution has zero centroid; do not subtract raw mean.
    covariance += np.diag(spacing**2/12)
    support = total**2 / np.maximum((weights**2).sum(1), 1e-20)
    contrast = weights.max(1) / np.maximum(patches.max(1), 1e-20)
    return mean, covariance, support, contrast


def local_geometry(volume, spacing, origin, xyz, scales, density, batch_size=1024, geometry_component='both'):
    if geometry_component not in ('both', 'shape_only', 'centroid_only'):
        raise ValueError('Invalid geometry component')
    volume = np.asarray(volume, dtype=float)
    spacing, origin = np.asarray(spacing, dtype=float), np.asarray(origin, dtype=float)
    xyz, scales, density = (np.asarray(a, dtype=np.float32) for a in (xyz, scales, density))
    if (volume.ndim != 3 or volume.size == 0 or not np.isfinite(volume).all()
            or spacing.shape != (3,) or origin.shape != (3,)
            or not np.isfinite(spacing).all() or not np.isfinite(origin).all()
            or np.any(spacing <= 0)):
        raise ValueError('Invalid BP volume or spacing')
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0
            or scales.shape != xyz.shape or density.shape != (len(xyz), 1)
            or not all(np.isfinite(a).all() for a in (xyz, scales, density))
            or np.any(scales <= 0) or np.any(density <= 0)):
        raise ValueError('Expected finite nonempty Gaussian arrays with positive scales/density')
    volume = np.maximum(volume, 0)
    positions, sizes = xyz.copy(), scales.copy()
    rotations = np.zeros((len(xyz), 4), dtype=np.float32)
    rotations[:, 0] = 1
    confidence = np.zeros(len(xyz))
    peak = max(float(np.quantile(volume, .99)), 1e-12)
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    offsets = np.indices((5, 5, 5)).reshape(3, -1).T-2
    inner = np.all(np.abs(offsets) <= 1, axis=1)
    # Full symmetric windows only: clipped windows bias boundary centroids.
    centers = np.rint((xyz-origin)/spacing).astype(int)
    eligible = np.flatnonzero(np.all((centers >= 2) & (centers < np.array(volume.shape)-2), axis=1))
    stability_all = np.zeros(len(xyz))
    for start in range(0, len(eligible), batch_size):
        ids = eligible[start:start+batch_size]
        indices = centers[ids, None, :] + offsets
        patches = volume[indices[:,:,0], indices[:,:,1], indices[:,:,2]]
        mean, cov, support, contrast = _moments(patches, offsets, spacing)
        small_mean, small_cov, small_support, _ = _moments(patches[:,inner], offsets[inner], spacing)
        normalized = cov / np.trace(cov, axis1=1, axis2=2)[:,None,None]
        small_normalized = small_cov / np.trace(small_cov, axis1=1, axis2=2)[:,None,None]
        # Compare tensors, not eigenvectors (sign and repeated-eigenvalue ambiguity).
        mismatch = np.linalg.norm(normalized-small_normalized, axis=(1,2))
        stability = np.exp(-(mismatch/.25)**2)
        trust = (np.minimum(1., support/16) * np.minimum(1., small_support/6)
                 * contrast * np.minimum(1., patches.max(1)/peak) * stability)
        trust[trust < .1] = 0
        confidence[ids] = trust
        stability_all[ids] = stability
        values, axes = np.linalg.eigh(cov)
        # Local moments set relative axis lengths, not the patch's absolute size.
        # Preserve baseline volume; limit aspect ratio and centroid displacement.
        ratios = np.sqrt(np.maximum(values, 1e-20))
        ratios /= np.prod(ratios, axis=1)[:,None]**(1/3)
        logs = np.log(ratios)
        logs *= np.minimum(1., np.log(1.5)/np.maximum(np.abs(logs).max(1), 1e-12))[:,None]
        candidate_sizes = (np.prod(scales[ids], axis=1)[:,None]**(1/3)*np.exp(trust[:,None]*logs)).clip(.001001, .999999)
        active = trust > 0
        sizes[ids[active]] = candidate_sizes[active]
        # Require centroid agreement across radii; ramps often move the outer
        # centroid much farther than the inner centroid. Use the inner estimate.
        disagreement = np.linalg.norm((mean-small_mean)/spacing, axis=1)
        move_trust = trust*np.exp(-(disagreement/.25)**2)
        shift = (centers[ids]*spacing+origin+small_mean-xyz[ids])/spacing
        shift *= np.minimum(1., .25/np.maximum(np.linalg.norm(shift, axis=1), 1e-12))[:,None]
        positions[ids] = xyz[ids]+move_trust[:,None]*shift*spacing
        axes[np.linalg.det(axes) < 0, :, 0] *= -1
        for j in np.flatnonzero(active):
            rotations[ids[j]] = rotation_matrix_to_quaternion(axes[j])
    if geometry_component == 'shape_only':
        positions = xyz.copy()
    elif geometry_component == 'centroid_only':
        sizes = scales.copy()
        rotations[:] = 0
        rotations[:,0] = 1
    adjusted_density = density * (np.prod(scales, axis=1)/np.prod(sizes, axis=1))[:, None]
    result = dict(xyz=positions, scales=sizes, rotations=rotations, density=adjusted_density)
    report = dict(changed_fraction=float(np.mean(confidence > 0)),
        geometry_component=geometry_component,
        position_changed_fraction=float(np.mean(np.any(positions != xyz,axis=1))),
        scale_changed_fraction=float(np.mean(np.any(sizes != scales,axis=1))),
        estimator='opposite_pair_symmetric_covariance_v7',
        centroid_estimator='raw_weighted_centroid_gated_by_symmetric_shape',
        eligible_fraction=float(len(eligible)/len(xyz)),
        batch_size=batch_size, neighborhoods=[3,5],
        stability_quantiles=np.quantile(stability_all, [0,.5,.9,1]).tolist(),
        confidence_quantiles=np.quantile(confidence, [0, .5, .9, 1]).tolist(),
        shift_voxels_quantiles=np.quantile(np.linalg.norm((positions-xyz)/spacing, axis=1), [0,.5,.9,1]).tolist(),
        aspect_ratio_quantiles=np.quantile(sizes.max(1)/sizes.min(1), [0,.5,.9,1]).tolist(),
        moment_mass_relative_error=float(np.max(np.abs(adjusted_density[:,0]*sizes.prod(1)/(density[:,0]*scales.prod(1))-1))))
    return result, report
