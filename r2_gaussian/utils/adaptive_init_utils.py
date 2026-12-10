"""Deterministic, bounded local moment initialization; no GT or networks."""
import heapq
import numpy as np


def rotation_matrix_to_quaternion(matrix):
    """Convert a proper rotation to unit (w,x,y,z), including 180-degree turns."""
    m = np.asarray(matrix, dtype=np.float64)
    q = np.empty(4, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0:
        s = 2 * np.sqrt(1 + trace)
        q[:] = (s / 4, (m[2, 1]-m[1, 2])/s,
                (m[0, 2]-m[2, 0])/s, (m[1, 0]-m[0, 1])/s)
    else:
        # Choosing the largest diagonal avoids division by a small value.
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(max(0.0, 1 + m[i, i]-m[j, j]-m[k, k]))
        q[0] = (m[k, j]-m[j, k])/s
        q[i+1] = s/4
        q[j+1] = (m[j, i]+m[i, j])/s
        q[k+1] = (m[k, i]+m[i, k])/s
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def fit_moment_gaussians(volume, spacing, origin, count=50000, covariance_blend=0.0):
    if not 0.0 <= covariance_blend <= 1.0:
        raise ValueError("covariance_blend must be in [0, 1]")
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3 or not np.isfinite(volume).all() or count < 1:
        raise ValueError("Expected a finite 3D BP volume and positive point count")
    volume = np.maximum(volume, 0)
    if volume.max() <= 0:
        raise ValueError("BP volume contains no material")
    spacing = np.asarray(spacing, dtype=float)
    origin = np.asarray(origin, dtype=float)
    # Suppress only extremely weak tails; mass remains measured from BP.
    threshold = float(volume.max()) * 0.01
    serial = 0
    heap = []
    leaves = []

    def push(lo, hi):
        nonlocal serial
        a = volume[tuple(slice(l, h) for l, h in zip(lo, hi))]
        mass = float(a.sum(dtype=np.float64))
        if float(a.max()) <= threshold:
            return
        # Split larger, high-contrast regions first. Binary partition preserves
        # disjoint voxel ownership and allows an exact count budget.
        score = mass * (1 + float(a.std()) / (float(a.mean()) + 1e-8))
        item = (-score, serial, tuple(lo), tuple(hi))
        serial += 1
        if max(np.asarray(hi) - lo) <= 1:
            leaves.append(item)
        else:
            heapq.heappush(heap, item)

    push(np.zeros(3, dtype=int), np.array(volume.shape))
    while heap and len(heap) + len(leaves) < count:
        _, _, lo, hi = heapq.heappop(heap)
        lo, hi = np.array(lo), np.array(hi)
        axis = int(np.argmax((hi - lo) * spacing))
        if hi[axis] - lo[axis] < 2:
            axis = int(np.argmax(hi - lo))
        mid = (lo[axis] + hi[axis]) // 2
        end, start = hi.copy(), lo.copy()
        end[axis], start[axis] = mid, mid
        push(lo, end)
        push(start, hi)

    xyz, scales, rotations, densities = [], [], [], []
    for _, _, lo, hi in sorted(heap + leaves, key=lambda item: item[1]):
        a = volume[tuple(slice(l, h) for l, h in zip(lo, hi))].astype(float)
        idx = np.indices(a.shape).reshape(3, -1).T + np.array(lo)
        points = (idx + 0.5) * spacing + origin
        weights = a.ravel()
        mass = weights.sum()
        center = np.sum(points * weights[:, None], axis=0) / mass
        delta = points - center
        cov = (delta.T * weights) @ delta / mass
        cov += np.diag(spacing ** 2 / 12)  # finite voxel support
        eig, axes = np.linalg.eigh(cov)
        eig = np.maximum(eig, max(float(eig.max()) / 36, (spacing.min()*0.5)**2))
        # Blend toward equal variances, preserving trace (overall squared size).
        # This weakens potentially unreliable BP anisotropy, not all scales.
        # The mass-based density below compensates the changed determinant.
        eig = (1.0 - covariance_blend) * eig + covariance_blend * eig.mean()
        scale = np.sqrt(eig)
        if np.linalg.det(axes) < 0:
            axes[:, 0] *= -1
        quat = rotation_matrix_to_quaternion(axes)
        xyz.append(center)
        scales.append(scale)
        rotations.append(quat)
        densities.append(mass * np.prod(spacing) / ((2*np.pi)**1.5 * np.prod(scale)))
    return {"xyz": np.asarray(xyz, dtype=np.float32),
            "scales": np.asarray(scales, dtype=np.float32),
            "rotations": np.asarray(rotations, dtype=np.float32),
            "density": np.asarray(densities, dtype=np.float32)[:, None]}
