"""ASTRA helpers for the oblique circular trajectory in ``fdk1024.m``.

The source and detector centre travel on concentric circles, while the
detector plane stays parallel to the world XY plane.  Consequently the
detector is oblique to its centre ray; this is intentionally different from
the project's original centred circular cone-beam trajectory.
"""

import numpy as np


def _astra():
    try:
        import astra
    except ImportError as exc:
        raise ImportError(
            "MATLAB circular projection requires ASTRA Toolbox. Install it "
            "in the active environment (for example, pip install astra-toolbox)."
        ) from exc
    return astra


def matlab_circular_angles(num_views, total_angle_deg=360.0, start_angle_deg=0.0):
    """Return equally spaced angles with the periodic endpoint excluded."""
    num_views = int(num_views)
    if num_views <= 0:
        raise ValueError("num_views must be positive")
    start = np.deg2rad(float(start_angle_deg))
    total = np.deg2rad(float(total_angle_deg))
    return (
        start + np.arange(num_views, dtype=np.float64) * total / num_views
    ).astype(np.float32)


def _detector_spacing(scanner_cfg):
    if "dDetector" in scanner_cfg:
        spacing = np.asarray(scanner_cfg["dDetector"], dtype=np.float32)
    else:
        spacing = np.asarray(scanner_cfg["sDetector"], dtype=np.float32) / np.asarray(
            scanner_cfg["nDetector"], dtype=np.float32
        )
    if spacing.shape != (2,):
        raise ValueError("dDetector must be [v, u]")
    return spacing


def matlab_circular_vectors(scanner_cfg, angles):
    """Build ASTRA cone_vec rows identical to the loop in ``fdk1024.m``."""
    angles = np.asarray(angles, dtype=np.float32).reshape(-1)
    source_origin = float(scanner_cfg["DSO"])
    source_detector_axial = float(scanner_cfg["DSD"])
    origin_detector = source_detector_axial - source_origin
    if source_detector_axial <= source_origin or source_origin <= 0.0:
        raise ValueError("MATLAB circular geometry requires DSD > DSO > 0")

    tilt = np.deg2rad(float(scanner_cfg.get("tiltAngle", 45.0)))
    tan_tilt = float(np.tan(tilt))
    spacing_v, spacing_u = _detector_spacing(scanner_cfg)
    cos_phi = np.cos(angles)
    sin_phi = np.sin(angles)

    vectors = np.zeros((len(angles), 12), dtype=np.float32)
    # source = [DSO*tan(tilt)*cos(phi), -DSO*tan(tilt)*sin(phi), -DSO]
    vectors[:, 0] = source_origin * tan_tilt * cos_phi
    vectors[:, 1] = -source_origin * tan_tilt * sin_phi
    vectors[:, 2] = -source_origin
    # detector centre = [-(DSD-DSO)*tan(tilt)*cos(phi),
    #                     (DSD-DSO)*tan(tilt)*sin(phi), DSD-DSO]
    vectors[:, 3] = -origin_detector * tan_tilt * cos_phi
    vectors[:, 4] = origin_detector * tan_tilt * sin_phi
    vectors[:, 5] = origin_detector
    # One detector-pixel step in ASTRA's column (u) and row (v) directions.
    vectors[:, 6] = spacing_u * sin_phi
    vectors[:, 7] = spacing_u * cos_phi
    vectors[:, 9] = -spacing_v * cos_phi
    vectors[:, 10] = spacing_v * sin_phi
    return vectors


def _build_geometries(scanner_cfg, angles):
    astra = _astra()
    n_detector = np.asarray(scanner_cfg["nDetector"], dtype=np.int32)
    n_voxel = np.asarray(scanner_cfg["nVoxel"], dtype=np.int32)
    s_voxel = np.asarray(scanner_cfg["sVoxel"], dtype=np.float32)
    off_origin = np.asarray(
        scanner_cfg.get("offOrigin", [0.0, 0.0, 0.0]), dtype=np.float32
    )
    vectors = matlab_circular_vectors(scanner_cfg, angles)
    proj_geom = astra.create_proj_geom(
        "cone_vec", int(n_detector[0]), int(n_detector[1]), vectors
    )
    vol_geom = astra.create_vol_geom(
        int(n_voxel[1]),
        int(n_voxel[0]),
        int(n_voxel[2]),
        float(off_origin[0] - s_voxel[0] / 2),
        float(off_origin[0] + s_voxel[0] / 2),
        float(off_origin[1] - s_voxel[1] / 2),
        float(off_origin[1] + s_voxel[1] / 2),
        float(off_origin[2] - s_voxel[2] / 2),
        float(off_origin[2] + s_voxel[2] / 2),
    )
    return astra, proj_geom, vol_geom


def _astra_forward_raw(volume_xyz, scanner_cfg, angles):
    expected_shape = tuple(int(value) for value in scanner_cfg["nVoxel"])
    if tuple(volume_xyz.shape) != expected_shape:
        raise ValueError(
            f"MATLAB circular volume must have shape {expected_shape} [X,Y,Z], "
            f"received {tuple(volume_xyz.shape)}."
        )
    astra, proj_geom, vol_geom = _build_geometries(scanner_cfg, angles)
    volume_zyx = np.ascontiguousarray(
        np.transpose(volume_xyz, (2, 1, 0)).astype(np.float32, copy=False)
    )
    volume_id = projection_id = algorithm_id = None
    try:
        volume_id = astra.data3d.create("-vol", vol_geom, volume_zyx)
        projection_id = astra.data3d.create("-sino", proj_geom)
        algorithm_cfg = astra.astra_dict("FP3D_CUDA")
        algorithm_cfg["ProjectionDataId"] = projection_id
        algorithm_cfg["VolumeDataId"] = volume_id
        algorithm_id = astra.algorithm.create(algorithm_cfg)
        astra.algorithm.run(algorithm_id)
        projections = astra.data3d.get(projection_id)
    finally:
        if algorithm_id is not None:
            astra.algorithm.delete(algorithm_id)
        if projection_id is not None:
            astra.data3d.delete(projection_id)
        if volume_id is not None:
            astra.data3d.delete(volume_id)

    if projections.shape[1] == len(angles):
        projections = np.transpose(projections, (1, 0, 2))
    elif projections.shape[0] != len(angles):
        raise RuntimeError(f"Unexpected ASTRA projection shape: {projections.shape}")
    return np.ascontiguousarray(projections, dtype=np.float32)


def forward_project_matlab_circular(volume_xyz, scanner_cfg, angles):
    """Return exact ASTRA cone_vec line integrals in the configured units."""
    return _astra_forward_raw(volume_xyz, scanner_cfg, angles)


def _astra_backproject_raw(projections, scanner_cfg, angles):
    astra, proj_geom, vol_geom = _build_geometries(scanner_cfg, angles)
    sino = np.ascontiguousarray(
        np.transpose(projections, (1, 0, 2)).astype(np.float32, copy=False)
    )
    projection_id = volume_id = algorithm_id = None
    try:
        projection_id = astra.data3d.create("-sino", proj_geom, sino)
        volume_id = astra.data3d.create("-vol", vol_geom)
        algorithm_cfg = astra.astra_dict("BP3D_CUDA")
        algorithm_cfg["ProjectionDataId"] = projection_id
        algorithm_cfg["ReconstructionDataId"] = volume_id
        algorithm_id = astra.algorithm.create(algorithm_cfg)
        astra.algorithm.run(algorithm_id)
        volume_zyx = astra.data3d.get(volume_id)
    finally:
        if algorithm_id is not None:
            astra.algorithm.delete(algorithm_id)
        if volume_id is not None:
            astra.data3d.delete(volume_id)
        if projection_id is not None:
            astra.data3d.delete(projection_id)
    return np.ascontiguousarray(
        np.transpose(volume_zyx, (2, 1, 0)).astype(np.float32, copy=False)
    )


def reconstruct_matlab_circular_for_initialization(projections, scanner_cfg, angles):
    """Sensitivity-normalized ASTRA backprojection used to seed Gaussians."""
    projections = np.asarray(projections, dtype=np.float32)
    numerator = _astra_backproject_raw(projections, scanner_cfg, angles)
    ones = np.ones(scanner_cfg["nVoxel"], dtype=np.float32)
    ray_lengths = _astra_forward_raw(ones, scanner_cfg, angles)
    denominator = _astra_backproject_raw(ray_lengths, scanner_cfg, angles)
    reconstruction = numerator / np.maximum(denominator, 1.0e-6)
    reconstruction[~np.isfinite(reconstruction)] = 0.0
    return np.maximum(reconstruction, 0.0).astype(np.float32, copy=False)
