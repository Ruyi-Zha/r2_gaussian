"""Run matched edge-sharp experiments, changing only initialization."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import yaml


def run(command):
    start = time.perf_counter()
    subprocess.run([sys.executable] + command, check=True)
    return time.perf_counter() - start


def main(args):
    root = Path("output/init_comparison")
    root.mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    common = dict(iterations=10000, eval=True, metrics_only=True, kernel_type="gaussian",
        test_iterations=list(range(500,10001,500)), save_iterations=[2000,4000,6000,8000,10000],
        checkpoint_iterations=[2000,4000,6000,8000,10000],
        learnable_gaussian_power=True, gaussian_power_init=2.001,
        gaussian_power_min=2.0, gaussian_power_max=4.0, gaussian_power_from_iter=4000,
        gaussian_power_lr_init=0.01, gaussian_power_lr_final=0.001,
        gaussian_power_lr_max_steps=10000, lambda_gaussian_power=1e-5,
        edge_preserving_tv=True, lambda_tv=0.05, tv_vol_size=32,
        edge_preserving_tv_from_iter=2000, edge_preserving_tv_ramp_iters=1000,
        edge_preserving_tv_relative_threshold=0.05, edge_preserving_tv_min_weight=0.1,
        edge_preserving_tv_guide_kernel=3, conservative_densification=True,
        conservative_split_scale=0.70, conservative_split_min_scale_voxels=2.0,
        conservative_split_fraction=0.002, adjoint_density_correction=True,
        adjoint_correction_from_iter=3000, adjoint_correction_until_iter=9000,
        adjoint_correction_interval=2000, adjoint_correction_relaxation=0.5,
        adjoint_correction_max_relative_change=0.15, edge_normal_sharpening=True,
        edge_sharpen_from_iter=5000, edge_sharpen_until_iter=9000,
        edge_sharpen_interval=2000, edge_sharpen_gradient_quantile=0.8,
        edge_sharpen_fraction=0.015, edge_sharpen_normal_scale=0.7,
        edge_sharpen_min_scale_voxels=1.5, edge_sharpen_probe_scale=0.75,
        edge_sharpen_min_contrast=0.08, edge_sharpen_asymmetry=0.75,
        edge_sharpen_power_init=3.0, edge_sharpen_power_gamma=1.0,
        edge_sharpen_max_projection_increase=0.30,
        residual_guided_split=False, projection_gradient_loss=False)
    for name in (["baseline", "adaptive"] if args.mode == "both" else [args.mode]):
        # The baseline uses the original algorithm but a separate output file.
        init = data / ("init_comparison_baseline.npy" if name == "baseline" else "init_adaptive_moments.npz")
        if name == "baseline":
            seconds = run(["initialize_pcd.py", "--data", str(data), "--output", str(init)])
        else:
            seconds = run(["initialize_pcd_adaptive.py", "--data", str(data)])
        model = root / name
        cfg = dict(common, source_path=str(data), model_path=str(model), ply_path=str(init))
        config = root / f"{name}.yml"
        config.write_text(yaml.safe_dump(cfg, sort_keys=False))
        # Timing is outside the model folder, which train.py clears on fresh runs.
        report = {"initialization_wall_seconds": seconds}
        timing = root / f"{name}_timing.json"
        timing.write_text(json.dumps(report, indent=2))
        report["training_wall_seconds"] = run(["train.py", "--config", str(config)])
        timing.write_text(json.dumps(report, indent=2))
    summarize(root)


def summarize(root, expected_iterations=None, require_diagnostics=False):
    curves = {}
    for name in ("baseline", "adaptive"):
        timing = root / f"{name}_timing.json"
        if not timing.exists():
            continue
        init_seconds = json.loads(timing.read_text())["initialization_wall_seconds"]
        rows = []
        paths = list((root/name/"eval").glob("iter_*/eval3d.yml"))
        # Merged downloads may retain multiple directories for one iteration.
        # Refuse to silently combine runs: server fresh-run outputs are unique.
        iterations = [p.parent.name.split("_")[1] for p in paths]
        if len(iterations) != len(set(iterations)):
            raise ValueError(f"Mixed runs in {root/name/'eval'}: duplicate iterations. "
                             "Replace this local experiment folder with one complete server run.")
        for path in sorted(paths):
            metrics = yaml.safe_load(path.read_text())
            times = yaml.safe_load((path.parent/"training_time.yml").read_text())
            rows.append(dict(iteration=times["iteration"], psnr=float(metrics["psnr_3d"]),
                ssim=float(metrics["ssim_3d"]),
                initialization_seconds=init_seconds,
                optimization_seconds=float(times["optimization_time_seconds"]),
                init_plus_optimization_seconds=init_seconds+times["optimization_time_seconds"]))
        curves[name] = rows
    if expected_iterations is not None:
        expected = set(expected_iterations)
        for name in ('baseline', 'adaptive'):
            observed = {r['iteration'] for r in curves.get(name, [])}
            missing = sorted(expected-observed)
            if missing:
                raise ValueError(f'Incomplete {name} comparison: missing iterations {missing}. '
                                 'Existing comparison.json has not been replaced.')
    diagnostics = root/'initializations'/'adaptive.json'
    if require_diagnostics and not diagnostics.is_file():
        raise ValueError('Missing initializations/adaptive.json; preserve it for initialization analysis. '
                         'Existing comparison.json has not been replaced.')
    result = {"curves": curves, "time_note": "Threshold times include initialization but exclude training evaluation, saving and setup; full run wall times are in run_timings."}
    result['run_timings'] = {name: json.loads((root/f'{name}_timing.json').read_text())
        for name in ('baseline','adaptive') if (root/f'{name}_timing.json').is_file()}
    if diagnostics.is_file():
        result['initialization_diagnostics'] = json.loads(diagnostics.read_text())
    if curves.get("baseline") and curves.get("adaptive"):
        result['early_convergence'] = []
        for milestone in (1000, 2000, 4000):
            reference = next((r for r in curves['baseline']
                              if r['iteration'] == milestone), None)
            if reference is None:
                continue
            paired = next((r for r in curves['adaptive']
                           if r['iteration'] == milestone), None)
            result['early_convergence'].append(dict(
                baseline_iteration=milestone, target_psnr=reference['psnr'],
                same_iteration_psnr_gain=(paired['psnr']-reference['psnr'])
                    if paired is not None else None,
                first_observed_crossing={name: next((r for r in rows
                    if r['psnr'] >= reference['psnr']), None)
                    for name, rows in curves.items()}))
        result['early_convergence_note'] = 'Observed evaluation points only; no interpolated iteration savings.'
        target = curves["baseline"][-1]["psnr"]
        result["target_baseline_final_psnr"] = target
        target_ssim = curves["baseline"][-1]["ssim"]
        result["target_baseline_final_ssim"] = target_ssim
        result["first_joint_psnr_ssim_crossing"] = {
            name: next((r for r in rows if r["psnr"] >= target and r["ssim"] >= target_ssim), None)
            for name, rows in curves.items()}
        result["first_observed_crossing"] = {
            name: next((r for r in rows if r["psnr"] >= target), None)
            for name, rows in curves.items()}
    (root/"comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result.get("first_observed_crossing", result), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/synthetic_dataset/line_nproj_90/2_10piston_line")
    parser.add_argument("--mode", choices=["baseline","adaptive","both"], default="both")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(Path("output/init_comparison"))
    else:
        main(args)
