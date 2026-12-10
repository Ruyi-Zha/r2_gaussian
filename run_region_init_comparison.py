"""Reuse the matched regional baseline unless a rerun is explicitly requested."""
import argparse
import json
from pathlib import Path
import tempfile
import yaml
from run_meshfree_init_comparison import run
from run_init_comparison import summarize


def main(args):
    data=Path(args.data).resolve()
    root=Path(__file__).resolve().parent/'output/region_init_comparison_5090/current'
    if root.is_symlink():
        raise ValueError('Symlink output refused')
    root.mkdir(parents=True,exist_ok=True)
    for relative in ('initializations','baseline','adaptive','comparison.json','baseline_timing.json','adaptive_timing.json'):
        target=root/relative
        if target.is_symlink() or root.resolve() not in target.resolve().parents:
            raise ValueError(f'Unsafe output {target}')
    init=root/'initializations'
    init.mkdir(exist_ok=True)
    for relative in ('baseline.npy','adaptive.npz','adaptive.json'):
        if (init/relative).is_symlink():
            raise ValueError('Symlink initialization refused')
    baseline_timing = None
    if not args.rerun_baseline:
        timing_path=root/'baseline_timing.json'
        if not timing_path.is_file():
            raise ValueError('Baseline timing missing; use --rerun_baseline only to rebuild both runs')
        baseline_timing=json.loads(timing_path.read_text())
        for iteration in range(500,10001,500):
            paths=list((root/'baseline/eval').glob(f'iter_{iteration:06d}_*/eval3d.yml'))
            if len(paths)!=1 or not (paths[0].parent/'training_time.yml').is_file():
                raise ValueError(f'Baseline evaluation missing or duplicated at {iteration}')
        print('Reuse existing baseline metrics and timing; only adaptive training will run.',flush=True)
    elapsed=run(['initialize_pcd_regions.py','--data',str(data),'--output',str(init),
                 '--coverage_factor',str(args.coverage_factor),'--scale_policy',args.scale_policy])
    stats=json.loads((init/'adaptive.json').read_text())
    if baseline_timing is not None:
        for key in ('gpu','torch'):
            if baseline_timing.get(key)!=stats.get(key):
                raise ValueError(f'Baseline {key} differs; use --rerun_baseline for a new matched pair')
    common=dict(source_path=str(data),iterations=10000,eval=True,metrics_only=True,
        kernel_type='gaussian',learnable_gaussian_power=False,lambda_tv=0.,
        edge_preserving_tv=False,conservative_densification=False,adjoint_density_correction=False,
        edge_normal_sharpening=False,residual_guided_split=False,projection_gradient_loss=False,
        continuous_edge_tv=True,lambda_continuous_tv=.01,continuous_tv_samples=64,
        continuous_tv_neighbors=512,continuous_tv_interval=4,continuous_tv_from_iter=2000,
        continuous_tv_decay_start=5000,continuous_tv_decay_end=8000,continuous_tv_length=.0078125,
        test_iterations=list(range(500,10001,500)),save_iterations=[],checkpoint_iterations=[])
    # Include measured process startup/I/O overhead once in each standalone cost.
    overhead=max(0.,elapsed-stats['shared_bp_seconds']-stats['baseline_sampling_seconds']-
        stats['region_fitting_and_amplitude_seconds'])
    for name in (('baseline','adaptive') if args.rerun_baseline else ('adaptive',)):
        seconds=overhead+stats['shared_bp_seconds']+stats['baseline_sampling_seconds']
        if name=='adaptive':
            seconds+=stats['region_fitting_and_amplitude_seconds']
        timing=dict(initialization_wall_seconds=seconds,shared_generation_wall_seconds=elapsed,
            initialization_cost_policy='Shared BP/startup charged once per standalone method',
            gpu=stats['gpu'],torch=stats['torch'])
        (root/f'{name}_timing.json').write_text(json.dumps(timing,indent=2))
        with tempfile.TemporaryDirectory(prefix='region_config_') as tmp:
            cfg=Path(tmp)/'run.yml'
            cfg.write_text(yaml.safe_dump(dict(common,model_path=str(root/name),
                ply_path=str(init/('baseline.npy' if name=='baseline' else 'adaptive.npz')))))
            timing['training_wall_seconds']=run(['train.py','--config',str(cfg)])
        (root/f'{name}_timing.json').write_text(json.dumps(timing,indent=2))
    summarize(root,expected_iterations=common['test_iterations'],require_diagnostics=True)
    for filename in ('baseline.npy','adaptive.npz'):
        target=init/filename
        if target.is_symlink() or root.resolve() not in target.resolve().parents:
            raise ValueError('Unsafe generated seed path')
        target.unlink()
    print(f'Completed matched GPU comparison: {root}/comparison.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/synthetic_dataset/line_nproj_90/2_10piston_line')
    p.add_argument('--coverage_factor',type=float,default=1.,help='Region scale floor relative to neighbor distance')
    p.add_argument('--rerun_baseline',action='store_true',help='Explicitly retrain baseline too; default runs adaptive only')
    p.add_argument('--scale_policy',choices=['coverage','baseline_rank'],default='coverage',
                   help='Match baseline geometric scale distribution, or use spacing-based coverage')
    main(p.parse_args())
