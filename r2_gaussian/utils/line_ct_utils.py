"""ASTRA helpers for the line-scan geometry used by 3DGR-CT.

``scanAxis: x`` uses the reference coordinates directly. ``scanAxis: z``
permutes them for the processed PCB volume so the centre ray integrates its
raw 50-layer direction. In both cases every central ray passes through the
world origin.
"""

import numpy as np


def _astra():
    try:
        import astra
    except ImportError as exc:
        raise ImportError(
            "Line-scan projection requires ASTRA Toolbox. Install it in the "
            "active environment, for example: conda install -c astra-toolbox "
            "-c nvidia astra-toolbox"
        ) from exc
    return astra


def line_scan_positions(num_views, dis_step):
    """Return the source displacement values used by Line_geometry_projector."""
    num_views = int(num_views)
    if num_views <= 0:
        raise ValueError("num_views must be positive")
    half_span = (num_views - 1) * float(dis_step) / 2.0
    return np.linspace(-half_span, half_span, num_views, dtype=np.float32)


def line_scan_vectors(scanner_cfg, positions):
    """Build ASTRA cone_vec rows for the reference line-scan geometry."""
    positions = np.asarray(positions, dtype=np.float32).reshape(-1)
    dsd = float(scanner_cfg["DSD"])
    dso = float(scanner_cfg["DSO"])
    if dsd <= dso or dso <= 0:
        raise ValueError("Line scan requires DSD > DSO > 0")

    detector_spacing = _detector_spacing(scanner_cfg)
    detector_offset = np.asarray(
        scanner_cfg.get("offDetector", [0.0, 0.0]), dtype=np.float32
    )
    if detector_offset.shape != (2,):
        raise ValueError("offDetector must be [u, v]")

    scan_axis = scanner_cfg.get("scanAxis", "x").lower()
    detector_origin_distance = dsd - dso
    detector_ratio = detector_origin_distance / dso
    vectors = np.zeros((len(positions), 12), dtype=np.float32)

    # ASTRA cone_vec layout: source, detector centre, detector-u, detector-v.
    if scan_axis == "x":
        # Reference coordinates used directly: scan along X, beam along Z.
        vectors[:, 0] = -positions
        vectors[:, 2] = -dso
        vectors[:, 3] = positions * detector_ratio + detector_offset[0]
        vectors[:, 4] = detector_offset[1]
        vectors[:, 5] = detector_origin_distance
        vectors[:, 6] = detector_spacing[1]
        vectors[:, 10] = detector_spacing[0]
    elif scan_axis == "z":
        # The processed PCB volume is [raw_Z, raw_Y, raw_X].  Permute the
        # reference projector coordinates so its beam traverses raw_Z (the
        # 50-layer direction) while its linear motion follows raw_X/height.
        vectors[:, 0] = -dso
        vectors[:, 2] = -positions
        vectors[:, 3] = detector_origin_distance
        vectors[:, 4] = detector_offset[1]
        vectors[:, 5] = positions * detector_ratio + detector_offset[0]
        vectors[:, 8] = detector_spacing[1]
        vectors[:, 10] = detector_spacing[0]
    else:
        raise ValueError("Line scan supports scanAxis: x or scanAxis: z")
    return vectors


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


def _voxel_spacing(scanner_cfg):
    if "dVoxel" in scanner_cfg:
        spacing = np.asarray(scanner_cfg["dVoxel"], dtype=np.float32)
    else:
        spacing = np.asarray(scanner_cfg["sVoxel"], dtype=np.float32) / np.asarray(
            scanner_cfg["nVoxel"], dtype=np.float32
        )
    if spacing.shape != (3,):
        raise ValueError("dVoxel must be [x, y, z]")
    if not np.allclose(spacing, spacing[0]):
        raise ValueError(
            "The reference Line_geometry_projector uses one scalar voxel_spacing; "
            "line-scan data therefore requires isotropic voxels."
        )
    return spacing


def _build_geometries(scanner_cfg, positions):
    astra = _astra()
    n_detector = np.asarray(scanner_cfg["nDetector"], dtype=np.int32)
    n_voxel = np.asarray(scanner_cfg["nVoxel"], dtype=np.int32)
    s_voxel = np.asarray(scanner_cfg["sVoxel"], dtype=np.float32)
    off_origin = np.asarray(scanner_cfg.get("offOrigin", [0.0, 0.0, 0.0]))

    vectors = line_scan_vectors(scanner_cfg, positions)
    proj_geom = astra.create_proj_geom(
        "cone_vec", int(n_detector[0]), int(n_detector[1]), vectors
    )

    # ASTRA volume storage is [Z, Y, X] for the project's [X, Y, Z] array.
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


def _astra_forward_raw(volume_xyz, scanner_cfg, positions):
    astra, proj_geom, vol_geom = _build_geometries(scanner_cfg, positions)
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

    if projections.shape[1] == len(positions):
        projections = np.transpose(projections, (1, 0, 2))
    elif projections.shape[0] != len(positions):
        raise RuntimeError(f"Unexpected ASTRA projection shape: {projections.shape}")
    return np.ascontiguousarray(projections, dtype=np.float32)


def forward_project_line(volume_xyz, scanner_cfg, positions):
    """Project [X,Y,Z] data exactly like Projection_LineCT.forward()."""
    raw = _astra_forward_raw(volume_xyz, scanner_cfg, positions)
    return raw / float(_voxel_spacing(scanner_cfg)[0])


def forward_project_line_scene(volume_xyz, scanner_cfg, positions):
    """Return physical line integrals in the normalized training scene.

    Training images are loaded in these units, whereas
    :func:`forward_project_line` intentionally reproduces the reference data
    generator's voxel-normalized output files.
    """
    return _astra_forward_raw(volume_xyz, scanner_cfg, positions)


def _astra_backproject_raw(projections, scanner_cfg, positions):
    astra, proj_geom, vol_geom = _build_geometries(scanner_cfg, positions)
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


def backproject_line_residual(projections, scanner_cfg, positions):
    """Return a sensitivity-normalized adjoint image for line-scan residuals.

    ``projections`` must use the same scene-space line-integral units and
    ``[view, detector_v, detector_u]`` layout as the images loaded for
    training.  Dividing the adjoint residual by the adjoint of an all-one
    sinogram removes the view-dependent sampling sensitivity; the result is a
    3D confidence field for locating missing attenuation, not a CT
    reconstruction by itself.
    """
    residuals = np.asarray(projections, dtype=np.float32)
    positions = np.asarray(positions, dtype=np.float32).reshape(-1)
    expected_shape = (
        len(positions),
        int(scanner_cfg["nDetector"][0]),
        int(scanner_cfg["nDetector"][1]),
    )
    if residuals.shape != expected_shape:
        raise ValueError(
            "Line residuals must have shape "
            f"{expected_shape}, received {residuals.shape}."
        )

    numerator = _astra_backproject_raw(residuals, scanner_cfg, positions)
    sensitivity = _astra_backproject_raw(
        np.ones_like(residuals, dtype=np.float32), scanner_cfg, positions
    )
    confidence = numerator / np.maximum(sensitivity, 1e-6)
    confidence[~np.isfinite(confidence)] = 0.0
    return np.maximum(confidence, 0.0).astype(np.float32, copy=False)


def backproject_line_correction(projections, scanner_cfg, positions):
    """Return a signed, sensitivity-normalized adjoint volume correction.

    For residual sinogram ``r = y - A x`` this computes
    ``A.T r / A.T(A 1)``.  This is a diagonally preconditioned adjoint step,
    not a full iterative SIRT solve. Unlike ``backproject_line_residual`` it retains
    negative values, allowing the correction to remove excess attenuation as
    well as add missing attenuation.
    """
    residuals = np.asarray(projections, dtype=np.float32)
    positions = np.asarray(positions, dtype=np.float32).reshape(-1)
    expected_shape = (
        len(positions),
        int(scanner_cfg["nDetector"][0]),
        int(scanner_cfg["nDetector"][1]),
    )
    if residuals.shape != expected_shape:
        raise ValueError(
            "Line residuals must have shape "
            f"{expected_shape}, received {residuals.shape}."
        )

    numerator = _astra_backproject_raw(residuals, scanner_cfg, positions)
    ones = np.ones(scanner_cfg["nVoxel"], dtype=np.float32)
    ray_lengths = _astra_forward_raw(ones, scanner_cfg, positions)
    denominator = _astra_backproject_raw(ray_lengths, scanner_cfg, positions)
    correction = numerator / np.maximum(denominator, 1.0e-6)
    correction[~np.isfinite(correction)] = 0.0
    return np.ascontiguousarray(correction, dtype=np.float32)


def reconstruct_line_for_initialization(projections, scanner_cfg, positions):
    """Sensitivity-normalized BP used only to seed the Gaussian point cloud."""
    # Dataset loading has already converted the reference projector's
    # voxel-normalized values back to scene-space physical line integrals.
    raw_projections = np.asarray(projections, dtype=np.float32)
    numerator = _astra_backproject_raw(raw_projections, scanner_cfg, positions)

    ones = np.ones(scanner_cfg["nVoxel"], dtype=np.float32)
    ray_lengths = _astra_forward_raw(ones, scanner_cfg, positions)
    denominator = _astra_backproject_raw(ray_lengths, scanner_cfg, positions)
    reconstruction = numerator / np.maximum(denominator, 1e-6)
    reconstruction[~np.isfinite(reconstruction)] = 0.0
    return np.maximum(reconstruction, 0.0).astype(np.float32, copy=False)
