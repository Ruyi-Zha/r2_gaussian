"""Separate line-CT BP/moment initialization experiment (no GT fitting)."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from r2_gaussian.utils.line_ct_utils import reconstruct_line_for_initialization
from r2_gaussian.utils.adaptive_init_utils import fit_moment_gaussians


def main(args):
    started = time.perf_counter()
    path = Path(args.data)
    out = Path(args.output) if args.output else path / "init_adaptive_moments.npz"
    if args.output:
        if out.suffix != '.npz':
            raise ValueError('Explicit adaptive output must end in .npz')
        if out.exists() or out.with_suffix('.json').exists():
            raise FileExistsError(f'Refusing to overwrite explicit initialization: {out}')
        out.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((path / "meta_data.json").read_text())
    cfg = meta["scanner"].copy()
    if cfg.get("trajectory") != "line":
        raise ValueError("This experiment requires line CT")
    scale = 2 / max(cfg["sVoxel"])
    cfg["dVoxel"] = (np.array(cfg["sVoxel"]) / cfg["nVoxel"]).tolist()
    cfg["dDetector"] = (np.array(cfg["sDetector"]) / cfg["nDetector"]).tolist()
    for key in ("dVoxel", "sVoxel", "dDetector", "sDetector", "offOrigin", "offDetector", "DSO", "DSD"):
        cfg[key] = (np.array(cfg[key]) * scale).tolist()
    frames = meta["proj_train"]
    positions = np.array([f["position"] * scale for f in frames], dtype=np.float32)
    projections = np.stack([np.load(path / f["file_path"]) for f in frames])
    projections *= cfg["dVoxel"][0]
    volume = reconstruct_line_for_initialization(projections, cfg, positions)
    bp_seconds = time.perf_counter() - started
    del projections
    result = fit_moment_gaussians(volume, cfg["dVoxel"],
        np.array(cfg["offOrigin"]) - np.array(cfg["sVoxel"])/2, args.n_points,
        covariance_blend=args.covariance_blend)
    print(f"Moment initialization: {len(result['xyz'])} Gaussians", flush=True)
    # Match the bounds of the existing training command.
    old_size = np.prod(result["scales"], axis=1, keepdims=True)
    # Contract BP-derived support without changing each Gaussian's integral.
    # Density calibration and downstream training are otherwise unchanged.
    result["scales"] = (result["scales"] * args.moment_scale).clip(0.001001, 0.999999)
    result["density"] *= old_size / np.prod(result["scales"], axis=1, keepdims=True)
    if args.density_steps:
        import torch
        from r2_gaussian.gaussian import GaussianModel, render
        from r2_gaussian.dataset.dataset_readers import readCTameras
        from r2_gaussian.utils.camera_utils import cameraList_from_camInfos
        model = GaussianModel(np.array([0.001, 1.0]))
        model.create_from_pcd(result["xyz"], result["density"], 1.0)
        with torch.no_grad():
            model._scaling.copy_(model.scaling_inverse_activation(torch.as_tensor(result["scales"], device="cuda")))
            model._rotation.copy_(torch.as_tensor(result["rotations"], device="cuda"))
        for parameter in (model._xyz, model._scaling, model._rotation):
            parameter.requires_grad_(False)
        pipe = SimpleNamespace(kernel_type="gaussian", compute_cov3D_python=False, debug=False)
        # Read only measured projections, never Scene/readBlenderInfo (loads GT).
        indices = np.unique(np.linspace(0, len(frames)-1, min(8, len(frames))).astype(int))
        calibration_meta = dict(meta, scanner=cfg,
                                proj_train=[frames[i] for i in indices])
        infos = readCTameras(calibration_meta, str(path), False, scale)["train"]
        cameras = cameraList_from_camInfos(infos, SimpleNamespace(data_device="cuda"))
        # For fixed geometry the renderer is linear in physical density.
        # Solve the common amplitude before optimizing individual densities.
        with torch.no_grad():
            numerator, denominator = 0.0, 0.0
            for camera in cameras:
                pred = render(camera, model, pipe)["render"]
                target = camera.original_image
                numerator += float((pred * target).sum())
                denominator += float(pred.square().sum())
            if denominator <= 0 or not np.isfinite(numerator + denominator):
                raise ValueError("Invalid projection energy during density calibration")
            gain = max(numerator / denominator, 1e-6)
            model._density.copy_(model.density_inverse_activation(model.get_density * gain))
        optimizer = torch.optim.Adam([model._density], lr=0.03)
        best_loss = float("inf")
        best_density = model._density.detach().clone()
        initial_loss = None
        # Four joint updates cost the same 32 forward/backward view passes as
        # the former 32 single-view updates. Accumulate without retaining graphs.
        for step in range(args.density_steps):
            optimizer.zero_grad(set_to_none=True)
            joint_loss = 0.0
            for camera in cameras:
                pred = render(camera, model, pipe)["render"]
                target = camera.original_image
                loss = (pred-target).square().mean() / target.square().mean().clamp_min(1e-12)
                (loss / len(cameras)).backward()
                joint_loss += float(loss.detach()) / len(cameras)
            if initial_loss is None:
                initial_loss = joint_loss
            if np.isfinite(joint_loss) and joint_loss < best_loss:
                best_loss = joint_loss
                best_density = model._density.detach().clone()
            optimizer.step()
            print(f"Joint density calibration {step+1}/{args.density_steps}: {joint_loss:.6g}", flush=True)
        with torch.no_grad():
            final_loss = 0.0
            for camera in cameras:
                pred = render(camera, model, pipe)["render"]
                target = camera.original_image
                final_loss += float((pred-target).square().mean() /
                                    target.square().mean().clamp_min(1e-12)) / len(cameras)
            if np.isfinite(final_loss) and final_loss < best_loss:
                best_loss = final_loss
            else:
                model._density.copy_(best_density)
        result["density"] = model.get_density.detach().cpu().numpy()
        torch.cuda.synchronize()
    np.savez(out, **result)
    report = {"method": "BP_regularized_moments_joint_density_v5", "n_points": len(result["xyz"]),
              "covariance_blend": args.covariance_blend,
              "calibration_loss_before": initial_loss if args.density_steps else None,
              "calibration_loss_after": best_loss if args.density_steps else None,
              "calibration_backward_views": args.density_steps * len(cameras) if args.density_steps else 0,
              "moment_scale": args.moment_scale,
              "calibration_views": len(cameras) if args.density_steps else 0,
              "density_global_gain": gain if args.density_steps else None,
              "density_steps": args.density_steps, "bp_seconds": bp_seconds,
              "initialization_seconds": time.perf_counter()-started,
              "uses_ground_truth": False, "volume_shape": list(volume.shape)}
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(f"Saved {out}\n{report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--n_points", type=int, default=50000)
    parser.add_argument("--density_steps", type=int, default=4)
    parser.add_argument("--moment_scale", type=float, default=1.0)
    parser.add_argument("--covariance_blend", type=float, default=0.25)
    args = parser.parse_args()
    if args.density_steps < 0:
        parser.error("density_steps must be non-negative")
    if not 0 < args.moment_scale <= 1:
        parser.error("moment_scale must be in (0, 1]")
    if not 0 <= args.covariance_blend <= 1:
        parser.error("covariance_blend must be in [0, 1]")
    main(args)
