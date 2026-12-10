import os
import os.path as osp
import numpy as np
import yaml
import json
import argparse
from PIL import Image

import sys

sys.path.append("./")
from r2_gaussian.utils.line_ct_utils import (
    forward_project_line,
    line_scan_positions,
)
from r2_gaussian.utils.matlab_circular_ct_utils import (
    forward_project_matlab_circular,
    matlab_circular_angles,
)


def array_to_uint8(array, value_min=None, value_max=None):
    array = np.asarray(array, dtype=np.float32)
    if value_min is None:
        value_min = float(array.min())
    if value_max is None:
        value_max = float(array.max())
    value_range = max(value_max - value_min, 1e-8)
    return ((array - value_min) / value_range * 255.0).clip(0, 255).astype(np.uint8)


def save_uint8_image(path, image):
    """Save a grayscale preview without OpenCV/NumPy ABI coupling."""
    image = np.ascontiguousarray(image, dtype=np.uint8)
    Image.fromarray(image, mode="L").save(path)


def save_preview_images(
    case_save_path,
    vol,
    projection_sets,
    slice_axis,
    restore_raw_slice_xy,
    rotate_projection_preview_180,
    transpose_projection_preview,
):
    preview_path = osp.join(case_save_path, "preview")

    gt_slice_path = osp.join(preview_path, "gt_slices")
    os.makedirs(gt_slice_path, exist_ok=True)
    for slice_index in range(vol.shape[slice_axis]):
        gt_slice = np.take(vol, slice_index, axis=slice_axis)
        if restore_raw_slice_xy:
            gt_slice = gt_slice.T
        save_uint8_image(
            osp.join(gt_slice_path, f"gt_{slice_index:04d}.png"),
            array_to_uint8(gt_slice, 0.0, 1.0),
        )

    for split_name, projections in projection_sets.items():
        projection_path = osp.join(preview_path, "projections", split_name)
        os.makedirs(projection_path, exist_ok=True)
        if len(projections) == 0:
            continue
        projection_min = float(projections.min())
        projection_max = float(projections.max())
        for projection_index, projection in enumerate(projections):
            projection_image = array_to_uint8(
                projection, projection_min, projection_max
            )
            if transpose_projection_preview:
                projection_image = projection_image.T
            if rotate_projection_preview_180:
                projection_image = np.rot90(projection_image, 2)
            save_uint8_image(
                osp.join(
                    projection_path,
                    f"{split_name}_{projection_index:04d}.png",
                ),
                projection_image,
            )

    print(
        f"Saved {vol.shape[slice_axis]} GT slices and "
        f"{sum(len(items) for items in projection_sets.values())} projections "
        f"to {preview_path}"
    )


def main(args):
    """Assume CT is in a unit cube. We synthesize X-ray projections."""
    vol_path = args.vol
    scanner_cfg_path = args.scanner
    n_train = args.n_train
    n_test = args.n_test
    vol_name = osp.basename(vol_path)[:-4]
    output_path = args.output

    # Load configuration
    with open(scanner_cfg_path, "r") as handle:
        scanner_cfg = yaml.safe_load(handle)

    trajectory = scanner_cfg.get("trajectory", "circular")
    if trajectory not in ["circular", "line", "matlab_circular"]:
        raise ValueError(f"Unsupported trajectory: {trajectory}")
    if trajectory == "line" and scanner_cfg.get("scanAxis", "x") not in ["x", "z"]:
        raise ValueError("The line-scan implementation supports scanAxis: x or z")

    if trajectory == "line":
        case_suffix = "line"
    elif trajectory == "matlab_circular":
        case_suffix = "matlab_circular"
    else:
        case_suffix = scanner_cfg["mode"]
    case_name = f"{vol_name}_{case_suffix}"
    print(f"Generate data for case {case_name}")

    # Load volume
    vol = np.load(vol_path).astype(np.float32)

    if trajectory == "line":
        # Same source positions and cone_vec geometry as Line_geometry_projector.py.
        projs_train_parameters = line_scan_positions(n_train, scanner_cfg["disStep"])
        rng = np.random.default_rng(scanner_cfg.get("randomSeed", 0))
        if n_test == 0:
            projs_test_parameters = np.empty(0, dtype=np.float32)
        elif n_train == 1:
            projs_test_parameters = np.zeros(n_test, dtype=np.float32)
        else:
            projs_test_parameters = np.sort(
                rng.uniform(
                    float(projs_train_parameters[0]),
                    float(projs_train_parameters[-1]),
                    n_test,
                )
            ).astype(np.float32)
        projs_train = forward_project_line(
            vol, scanner_cfg, projs_train_parameters
        )
        if n_test > 0:
            projs_test = forward_project_line(
                vol, scanner_cfg, projs_test_parameters
            )
        else:
            projs_test = np.empty(
                (0, scanner_cfg["nDetector"][0], scanner_cfg["nDetector"][1]),
                dtype=np.float32,
            )
        frame_parameter_name = "position"
    elif trajectory == "matlab_circular":
        expected_views = scanner_cfg.get("expectedNumViews")
        if expected_views is not None and n_train != int(expected_views):
            raise ValueError(
                "The MATLAB circular configuration requires "
                f"--n_train {int(expected_views)}, received {n_train}."
            )
        projs_train_parameters = matlab_circular_angles(
            n_train,
            scanner_cfg["totalAngle"],
            scanner_cfg["startAngle"],
        )
        projs_train = forward_project_matlab_circular(
            vol, scanner_cfg, projs_train_parameters
        )
        if n_test > 0:
            rng = np.random.default_rng(scanner_cfg.get("randomSeed", 0))
            start = np.deg2rad(float(scanner_cfg["startAngle"]))
            total = np.deg2rad(float(scanner_cfg["totalAngle"]))
            projs_test_parameters = np.sort(
                rng.uniform(start, start + total, n_test)
            ).astype(np.float32)
            projs_test = forward_project_matlab_circular(
                vol, scanner_cfg, projs_test_parameters
            )
        else:
            projs_test_parameters = np.empty(0, dtype=np.float32)
            projs_test = np.empty(
                (0, scanner_cfg["nDetector"][0], scanner_cfg["nDetector"][1]),
                dtype=np.float32,
            )
        frame_parameter_name = "angle"
    else:
        # TIGRE is only required by the original circular trajectory. Keeping
        # this import local lets line-scan generation run in ASTRA-only
        # environments and avoids loading TIGRE's NumPy-dependent _Ax module.
        import tigre

        from r2_gaussian.utils.ct_utils import get_geometry_tigre

        geo = get_geometry_tigre(scanner_cfg)
        projs_train_parameters = (
            np.linspace(
                0, scanner_cfg["totalAngle"] / 180 * np.pi, n_train + 1
            )[:-1]
            + scanner_cfg["startAngle"] / 180 * np.pi
        )
        projs_train = tigre.Ax(
            np.transpose(vol, (2, 1, 0)).copy(), geo, projs_train_parameters
        )[:, ::-1, :]

        # Generate testing projections within the configured scan range.
        if n_test > 0:
            projs_test_parameters = (
                np.sort(
                    np.random.rand(n_test)
                    * scanner_cfg["totalAngle"]
                    / 180
                    * np.pi
                )
                + scanner_cfg["startAngle"] / 180 * np.pi
            )
            projs_test = tigre.Ax(
                np.transpose(vol, (2, 1, 0)).copy(), geo, projs_test_parameters
            )[:, ::-1, :]
        else:
            projs_test_parameters = np.empty(0, dtype=np.float32)
            projs_test = np.empty(
                (0, scanner_cfg["nDetector"][0], scanner_cfg["nDetector"][1]),
                dtype=np.float32,
            )
        frame_parameter_name = "angle"

    if scanner_cfg["noise"]:
        if trajectory in ["line", "matlab_circular"]:
            raise NotImplementedError(
                "Noise injection for ASTRA vector trajectories is disabled; "
                "set noise: false in the scanner configuration."
            )
        from tigre.utilities import CTnoise

        projs_train = CTnoise.add(
            projs_train,
            Poisson=float(scanner_cfg["possion_noise"]),
            Gaussian=np.array(scanner_cfg["gaussian_noise"]),
        )  #
        projs_train[projs_train < 0.0] = 0.0

    # Save
    case_save_path = osp.join(output_path, case_name)
    os.makedirs(case_save_path, exist_ok=True)
    np.save(osp.join(case_save_path, "vol_gt.npy"), vol)
    file_path_dict = {}
    for split, projs, parameters in zip(
        ["proj_train", "proj_test"],
        [projs_train, projs_test],
        [projs_train_parameters, projs_test_parameters],
    ):
        os.makedirs(osp.join(case_save_path, split), exist_ok=True)
        file_path_dict[split] = []
        if len(projs) > 0:
            projection_min = float(projs.min())
            projection_max = float(projs.max())
        for i_proj in range(projs.shape[0]):
            proj = projs[i_proj]
            frame_save_name = osp.join(split, f"{split}_{i_proj:04d}.npy")
            np.save(osp.join(case_save_path, frame_save_name), proj)

            # Save a directly viewable copy beside every training NPY. This
            # normalization/rotation is display-only and never enters training.
            projection_image = array_to_uint8(
                proj, projection_min, projection_max
            )
            if scanner_cfg.get("transposeProjectionPreview", False):
                projection_image = projection_image.T
            if scanner_cfg.get("rotateProjectionPreview180", False):
                projection_image = np.rot90(projection_image, 2)
            save_uint8_image(
                osp.join(case_save_path, split, f"{split}_{i_proj:04d}.bmp"),
                projection_image,
            )
            file_path_dict[split].append(
                {
                    "file_path": frame_save_name,
                    frame_parameter_name: float(parameters[i_proj]),
                }
            )
    save_preview_images(
        case_save_path,
        vol,
        {
            "proj_train": projs_train,
            "proj_test": projs_test,
        },
        scanner_cfg.get("previewSliceAxis", 2),
        scanner_cfg.get("restoreRawSliceXY", False),
        scanner_cfg.get("rotateProjectionPreview180", False),
        scanner_cfg.get("transposeProjectionPreview", False),
    )
    meta = {
        "scanner": scanner_cfg,
        "vol": "vol_gt.npy",
        "bbox": [[-1, -1, -1], [1, 1, 1]],
        "proj_train": file_path_dict["proj_train"],
        "proj_test": file_path_dict["proj_test"],
    }
    with open(osp.join(case_save_path, "meta_data.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)
    print(f"Generate data for case {case_name} complete!")


if __name__ == "__main__":
    # fmt: off
    parser = argparse.ArgumentParser(description="Data generator parameters")
    
    parser.add_argument("--vol", default="data_generator/synthetic_dataset/volume_gt/3_pcb.npy", type=str, help="Path to volume.")
    parser.add_argument("--scanner", default="data_generator/synthetic_dataset/scanner/cone_beam.yml", type=str, help="Path to scanner configuration.")
    parser.add_argument("--output", default="data/synthetic_dataset/3_PCB_80w/cone_ntrain_75_ntest_50_angle_360", type=str, help="Path to output.")
    parser.add_argument("--n_train", default=75, type=int, help="Number of projections for training.")
    parser.add_argument("--n_test", default=50, type=int, help="Number of projections for evaluation.")
    # fmt: on

    args = parser.parse_args()
    main(args)
