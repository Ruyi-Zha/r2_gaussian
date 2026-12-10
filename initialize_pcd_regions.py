"""Generate matched baseline/region seeds from one BP on the current GPU."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from initialize_pcd import init_pcd
from r2_gaussian.gaussian import GaussianModel
from r2_gaussian.utils.line_ct_utils import reconstruct_line_for_initialization
from r2_gaussian.utils.region_init_utils import fit_regions, ensure_region_coverage


def match_baseline_scale_distribution(result, baseline_scales):
    """Match sorted geometric scales, preserving axis ratios and each integral."""
    old = result['scales'].astype(np.float64)
    reference = np.asarray(baseline_scales, dtype=np.float64)
    if reference.shape != old.shape or not np.isfinite(reference).all() or (reference <= 0).any():
        raise ValueError('Expected matched positive baseline scales')
    geometric = np.exp(np.log(old).mean(1))
    target = np.sort(np.exp(np.log(reference).mean(1)))
    assigned = np.empty_like(target)
    assigned[np.argsort(geometric, kind='stable')] = target
    new = (old*(assigned/geometric)[:,None]).clip(.001001,.999999)
    result['scales'] = new.astype(np.float32)
    result['density'] *= (old.prod(1)/result['scales'].astype(np.float64).prod(1))[:,None]
    return dict(policy='baseline_rank_geometric_scale',
        baseline_quantiles=np.quantile(target,[0,.5,.9,1]).tolist(),
        previous_quantiles=np.quantile(geometric,[0,.5,.9,1]).tolist(),
        matched_quantiles=np.quantile(np.exp(np.log(result['scales']).mean(1)),[0,.5,.9,1]).tolist(),
        clipped_fraction=float(np.mean(np.any(new != old*(assigned/geometric)[:,None],axis=1))))


def main(args):
    root, data = Path(args.output), Path(args.data)
    root.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    meta = json.loads((data/'meta_data.json').read_text())
    cfg = meta['scanner'].copy()
    if cfg.get('trajectory') != 'line':
        raise ValueError('Line scans only')
    scale = 2/max(cfg['sVoxel'])
    cfg['dVoxel'] = (np.array(cfg['sVoxel'])/cfg['nVoxel']).tolist()
    cfg['dDetector'] = (np.array(cfg['sDetector'])/cfg['nDetector']).tolist()
    for key in ('dVoxel','sVoxel','dDetector','sDetector','offOrigin','offDetector','DSO','DSD'):
        cfg[key] = (np.array(cfg[key])*scale).tolist()
    frames = meta['proj_train']
    projections = np.stack([np.load(data/f['file_path']) for f in frames])*cfg['dVoxel'][0]
    positions = np.array([f['position']*scale for f in frames],np.float32)
    volume = reconstruct_line_for_initialization(projections,cfg,positions)
    del projections
    torch.cuda.synchronize()
    bp_seconds = time.perf_counter()-started
    started = time.perf_counter()
    np.random.seed(0)
    init_pcd(None,None,None,cfg,SimpleNamespace(recon_method='fdk',n_points=50000,
        density_thresh=.05,density_rescale=.15),str(root/'baseline.npy'),precomputed_volume=volume)
    baseline_seconds = time.perf_counter()-started
    started = time.perf_counter()
    cloud = np.load(root/'baseline.npy')
    result, report = fit_regions(volume,cfg['dVoxel'],
        np.array(cfg['offOrigin'])-np.array(cfg['sVoxel'])/2,len(cloud))
    from simple_knn._C import distCUDA2
    with torch.no_grad():
        points = torch.as_tensor(result['xyz'],device='cuda').contiguous()
        distance = distCUDA2(points).clamp_min(1e-12).sqrt().cpu().numpy()
    report['coverage'] = ensure_region_coverage(result,distance,factor=args.coverage_factor)
    # Match total integral to baseline, not individual original sphere volumes.
    model = GaussianModel(np.array([.001,1.]))
    model.create_from_pcd(cloud[:,:3],cloud[:,3:4],1.)
    if args.scale_policy == 'baseline_rank':
        report['scale_matching'] = match_baseline_scale_distribution(
            result, model.get_scaling.detach().cpu().numpy())
    with torch.no_grad():
        mass = float(((2*np.pi)**1.5*model.get_density.flatten()*model.get_scaling.prod(1)).sum())
    raw_mass = float(((2*np.pi)**1.5*result['density'].flatten()*result['scales'].prod(1)).sum())
    gain = mass/raw_mass
    result['density'] *= gain
    torch.cuda.synchronize()
    region_seconds = time.perf_counter()-started
    np.savez(root/'adaptive.npz',**result)
    report.update(method='region_baseline_scale_v10' if args.scale_policy == 'baseline_rank'
        else 'contrast_shape_region_moments_v9',scale_policy=args.scale_policy,uses_ground_truth=False,
        density_quantiles=np.quantile(result['density'],[0,.5,.9,1]).tolist(),
        shared_bp_seconds=bp_seconds,baseline_sampling_seconds=baseline_seconds,
        region_fitting_and_amplitude_seconds=region_seconds,global_amplitude_gain=gain,
        baseline_total_integral=mass,gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        initialization_cost_note='Adaptive includes baseline sampling required for amplitude/count matching; BP charged once to each.')
    (root/'adaptive.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True); p.add_argument('--output',required=True)
    p.add_argument('--coverage_factor',type=float,default=1.)
    p.add_argument('--scale_policy',choices=['coverage','baseline_rank'],default='coverage')
    main(p.parse_args())
