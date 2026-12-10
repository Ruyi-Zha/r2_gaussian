"""Independent, non-overwriting initialization comparison for fixed-p mesh-free GS."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
import shutil
import tempfile
import yaml
from run_init_comparison import summarize


def run(command):
    started = time.perf_counter()
    subprocess.run([sys.executable]+command, check=True)
    return time.perf_counter()-started


def main(args):
    if args.rerun_baseline and args.baseline_run:
        raise ValueError('--rerun_baseline cannot be combined with --baseline_run')
    data = Path(args.data).resolve()
    metadata = json.loads((data/'meta_data.json').read_text())
    if metadata['scanner'].get('trajectory') != 'line':
        raise ValueError('This comparison is for line CT only')
    parent = (Path(__file__).resolve().parent/'output'/'meshfree_init_comparison').resolve()
    root = parent/'current'
    if root.is_symlink() or root.resolve().parent != parent:
        raise ValueError('Unsafe comparison output path')
    common = dict(source_path=str(data), iterations=10000, eval=True, metrics_only=True,
        kernel_type='gaussian', learnable_gaussian_power=False, lambda_tv=0.,
        edge_preserving_tv=False, conservative_densification=False,
        adjoint_density_correction=False, edge_normal_sharpening=False,
        residual_guided_split=False, projection_gradient_loss=False,
        continuous_edge_tv=True, lambda_continuous_tv=.01,
        continuous_tv_samples=64, continuous_tv_neighbors=512,
        continuous_tv_interval=4, continuous_tv_from_iter=2000,
        continuous_tv_decay_start=5000, continuous_tv_decay_end=8000,
        continuous_tv_length=.0078125,
        test_iterations=list(range(500,10001,500)), save_iterations=[], checkpoint_iterations=[])
    candidates = ([Path(args.baseline_run).resolve()] if args.baseline_run else
                  [root]+sorted((p for p in parent.glob('*') if p.is_dir() and p != root), reverse=True))
    if args.rerun_baseline:
        candidates = []
    source = None
    for candidate in candidates:
        required = ['baseline.yml', 'baseline_timing.json', 'scanner_snapshot.json',
                    'initializations/baseline.npy']
        if not all((candidate/f).is_file() for f in required):
            continue
        if not list((candidate/'baseline/eval').glob('iter_010000*/eval3d.yml')):
            continue
        saved = yaml.safe_load((candidate/'baseline.yml').read_text())
        if any(saved.get(k) != v for k,v in common.items() if k != 'source_path'):
            continue
        if Path(saved['source_path']).resolve() != data:
            continue
        if json.loads((candidate/'scanner_snapshot.json').read_text()) != metadata['scanner']:
            continue
        source = candidate
        break
    if source is None and not args.rerun_baseline:
        raise RuntimeError('No matching completed baseline with original baseline.npy found. '
                           'Use --baseline_run PATH to the previous comparison folder; no baseline will be rerun automatically.')
    root.mkdir(parents=True, exist_ok=True)
    init_dir = root/'initializations'
    for target in (init_dir, root/'baseline', root/'adaptive'):
        if target.is_symlink() or root not in target.resolve().parents:
            raise ValueError(f'Unsafe experiment path: {target}')
    init_dir.mkdir(exist_ok=True)
    if source is not None and source != root:
        if (root/'baseline').exists():
            raise RuntimeError('current already contains a different baseline; refusing to replace it')
        shutil.copytree(source/'baseline', root/'baseline')
        for filename in ['baseline.yml','baseline_timing.json','scanner_snapshot.json']:
            shutil.copy2(source/filename, root/filename)
        shutil.copy2(source/'initializations/baseline.npy', init_dir/'baseline.npy')
    if args.rerun_baseline:
        baseline_seconds = 0.
        print('Explicit baseline rerun: original BP initialization and baseline training, then adaptive.', flush=True)
    else:
        baseline_seconds = json.loads((root/'baseline_timing.json').read_text())['initialization_wall_seconds']
        print(f'Reuse completed baseline from {source}; only adaptive will run.', flush=True)
    # Only these explicit generated initialization/report files are replaced.
    for filename in ['initializations/adaptive.npy', 'initializations/adaptive.npz', 'initializations/adaptive.json',
                     'adaptive_timing.json', 'comparison.json']:
        target = root/filename
        if target.is_symlink() or root not in target.resolve().parents:
            raise ValueError(f'Unsafe output path: {target}')
        if target.exists():
            target.unlink()
    for name in (('baseline','adaptive') if args.rerun_baseline else ('adaptive',)):
        init = init_dir/('baseline.npy' if name == 'baseline' else 'adaptive.npz')
        if init.is_symlink() or root not in init.resolve().parents:
            raise ValueError(f'Unsafe initialization path: {init}')
        if name == 'baseline':
            command = ['initialize_pcd.py', '--data', str(data), '--output', str(init)]
        else:
            command = ['initialize_pcd_density.py', '--data', str(data), '--output', str(init),
                       '--baseline', str(init_dir/'baseline.npy'), '--local_geometry',
                       '--geometry_component', getattr(args,'geometry_component','both')]
            if args.init_variant == 'moments_only':
                command.append('--moments_only')
            elif args.init_variant == 'shape_calibration':
                command.append('--refine_geometry')
        seconds = run(command)
        if name == 'baseline':
            baseline_seconds = seconds
        else:
            # Adaptive reuses BP output, but its fair end-to-end cost includes BP.
            seconds += baseline_seconds
        timing = root/f'{name}_timing.json'
        report = dict(initialization_wall_seconds=seconds,
                      geometry_component=getattr(args,'geometry_component','both') if name != 'baseline' else 'original',
                      init_variant='original_baseline' if name == 'baseline' else args.init_variant)
        timing.write_text(json.dumps(report, indent=2))
        if name == 'baseline':
            # Minimal retained provenance required to safely reuse this baseline.
            (root/'baseline.yml').write_text(yaml.safe_dump(common, sort_keys=False))
            (root/'scanner_snapshot.json').write_text(json.dumps(metadata['scanner'], indent=2))
        # The launch configuration is temporary, not an experiment artifact.
        with tempfile.TemporaryDirectory(prefix='meshfree_init_config_') as temporary:
            config = Path(temporary)/'adaptive.yml'
            config.write_text(yaml.safe_dump(dict(common, model_path=str(root/name), ply_path=str(init)), sort_keys=False))
            report['training_wall_seconds'] = run(['train.py', '--config', str(config)])
        timing.write_text(json.dumps(report, indent=2))
    summarize(root, expected_iterations=common['test_iterations'], require_diagnostics=True)
    # Only after successful training/reporting: keep initialization statistics,
    # but discard the adaptive seed arrays and obsolete launch config.
    # Baseline metadata and baseline.npy are inputs for future matched runs.
    for relative in ('initializations/adaptive.npz', 'adaptive.yml'):
        target = root/relative
        if target.is_symlink() or root not in target.resolve().parents:
            raise ValueError(f'Unsafe generated artifact path: {target}')
        if target.is_file():
            target.unlink()
    print(f'Results: {root}/comparison.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/synthetic_dataset/line_nproj_90/2_10piston_line')
    parser.add_argument('--baseline_run', default=None, help='Previous comparison folder containing baseline results and initialization')
    parser.add_argument('--rerun_baseline', action='store_true',
                        help='Explicitly regenerate and train baseline before the adaptive experiment')
    parser.add_argument('--init_variant', choices=['moments_only','moments_density','shape_calibration'],
                        default='moments_only', help='Run one adaptive variant; reuse baseline, overwrite current adaptive only')
    parser.add_argument('--geometry_component', choices=['both','shape_only','centroid_only'], default='both',
                        help='Isolate covariance or centroid initialization without changing training')
    main(parser.parse_args())
