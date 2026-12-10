"""Bounded density warm start with optional multiscale local BP geometry."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from r2_gaussian.gaussian import GaussianModel, render
from r2_gaussian.dataset.dataset_readers import readCTameras
from r2_gaussian.utils.camera_utils import cameraList_from_camInfos


def fixed_volume_scales(proposed, reference):
    """Project onto constant log-volume; contract toward reference at bounds."""
    change = torch.log(proposed/reference)
    change = change-change.mean(dim=1, keepdim=True)
    lower = torch.maximum(torch.full_like(reference, 1/1.15), .001001/reference)
    upper = torch.minimum(torch.full_like(reference, 1.15), .999999/reference)
    allowed = torch.where(change >= 0, torch.log(upper), -torch.log(lower))
    fraction = (allowed/change.abs().clamp_min(1e-12)).amin(dim=1, keepdim=True).clamp(0.,1.)
    # Scaling the whole zero-sum vector preserves its zero sum even at bounds.
    return reference*torch.exp(change*fraction)


def main(args):
    started = time.perf_counter()
    out = Path(args.output)
    if args.moments_only and (not args.local_geometry or args.refine_geometry):
        raise ValueError('--moments_only requires --local_geometry and forbids --refine_geometry')
    if args.refine_geometry and not args.local_geometry:
        raise ValueError('--refine_geometry requires --local_geometry')
    if out.suffix != ('.npz' if args.local_geometry else '.npy'):
        raise ValueError('Geometry initialization requires .npz; density-only requires .npy')
    if out.exists() or out.with_suffix('.json').exists():
        raise FileExistsError(out)
    cloud = np.load(args.baseline)
    if cloud.ndim != 2 or cloud.shape[1] != 4 or len(cloud) == 0 or not np.isfinite(cloud).all() or (cloud[:, 3] <= 0).any():
        raise ValueError('Expected finite Nx4 baseline with positive densities')
    meta = json.loads((Path(args.data)/'meta_data.json').read_text())
    cfg = meta['scanner'].copy()
    if cfg.get('trajectory') != 'line':
        raise ValueError('Line CT only')
    scale = 2/max(cfg['sVoxel'])
    cfg['dVoxel'] = (np.array(cfg['sVoxel'])/cfg['nVoxel']).tolist()
    cfg['dDetector'] = (np.array(cfg['sDetector'])/cfg['nDetector']).tolist()
    for key in ('dVoxel','sVoxel','dDetector','sDetector','offOrigin','offDetector','DSO','DSD'):
        cfg[key] = (np.array(cfg[key])*scale).tolist()
    frames = meta['proj_train']
    if not frames:
        raise ValueError('Initialization requires measured training projections')
    indices = np.unique(np.linspace(0, len(frames)-1, min(8,len(frames))).astype(int))
    cameras = []
    if not args.moments_only:
        infos = readCTameras(dict(meta, scanner=cfg, proj_train=[frames[i] for i in indices]), args.data, False, scale)['train']
        cameras = cameraList_from_camInfos(infos, SimpleNamespace(data_device='cuda'))
    validation_cameras = []
    if args.refine_geometry:
        remaining = np.setdiff1d(np.arange(len(frames)), indices)
        if len(remaining) < 1:
            raise ValueError('Geometry calibration requires disjoint validation views')
        validation_indices = remaining[np.unique(np.linspace(0,len(remaining)-1,min(4,len(remaining))).astype(int))]
        validation_infos = readCTameras(dict(meta, scanner=cfg,
            proj_train=[frames[i] for i in validation_indices]), args.data, False, scale)['train']
        validation_cameras = cameraList_from_camInfos(validation_infos, SimpleNamespace(data_device='cuda'))
    model = GaussianModel(np.array([.001,1.]))
    model.create_from_pcd(cloud[:,:3], cloud[:,3:4], 1.)
    geometry_report = None
    phase_seconds = {}
    if args.local_geometry:
        from r2_gaussian.utils.line_ct_utils import reconstruct_line_for_initialization
        from r2_gaussian.utils.local_geometry_init_utils import local_geometry
        phase_started = time.perf_counter()
        positions = np.asarray([f['position']*scale for f in frames], dtype=np.float32)
        projections = np.stack([np.load(Path(args.data)/f['file_path']) for f in frames])
        projections *= cfg['dVoxel'][0]
        volume = reconstruct_line_for_initialization(projections, cfg, positions)
        del projections
        torch.cuda.synchronize()
        phase_seconds['bp_including_projection_loading'] = time.perf_counter()-phase_started
        phase_started = time.perf_counter()
        geometry, geometry_report = local_geometry(volume, cfg['dVoxel'],
            np.asarray(cfg['offOrigin'])-np.asarray(cfg['sVoxel'])/2,
            cloud[:,:3], model.get_scaling.detach().cpu().numpy(), cloud[:,3:4],
            geometry_component=args.geometry_component)
        del volume
        phase_seconds['local_moments'] = time.perf_counter()-phase_started
        with torch.no_grad():
            model._xyz.copy_(torch.as_tensor(geometry['xyz'], device='cuda'))
            model._scaling.copy_(model.scaling_inverse_activation(torch.as_tensor(geometry['scales'], device='cuda')))
            model._rotation.copy_(torch.as_tensor(geometry['rotations'], device='cuda'))
            model._density.copy_(model.density_inverse_activation(torch.as_tensor(geometry['density'], device='cuda')))
        print('Local centroid/covariance initialization:', geometry_report, flush=True)
        if args.moments_only:
            # A controlled geometry-only experiment: no renderer, optimizer,
            # global gain or per-point density fitting after local moments.
            torch.cuda.synchronize()
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez(out, **geometry)
            out.with_suffix('.json').write_text(json.dumps(dict(
                method='symmetric_local_moments_component_ablation_v8',
                geometry=geometry_report, phase_seconds=phase_seconds,
                calibration_views=0, updates=0, backward_views=0,
                density_policy='baseline_density_with_moment_volume_compensation_only',
                density_ratio_quantiles=np.quantile(geometry['density'][:,0]/cloud[:,3], [0,.5,.9,1]).tolist(),
                positions_unchanged=bool(np.array_equal(geometry['xyz'],cloud[:,:3])),
                calibration_seconds=0., initialization_seconds=time.perf_counter()-started,
                uses_ground_truth=False), indent=2))
            print('Geometry-only initialization saved; projection calibration skipped.', flush=True)
            return
    for t in (model._xyz,model._scaling,model._rotation):
        t.requires_grad_(args.refine_geometry)
    # Keep the region centroid; sparse projection fitting must not move all seeds.
    model._xyz.requires_grad_(False)
    reference = model.get_density.detach().clone()
    reference_xyz = model.get_xyz.detach().clone()
    reference_scales = model.get_scaling.detach().clone()
    reference_rotation = model.get_rotation.detach().clone()
    spacing = torch.as_tensor(cfg['dVoxel'], device='cuda', dtype=torch.float32)
    torch.cuda.synchronize()
    calibration_started = time.perf_counter()
    groups = [dict(params=[model._density], lr=.03)]
    if args.refine_geometry:
        groups.extend([dict(params=[model._scaling], lr=.02),
                       dict(params=[model._rotation], lr=.01)])
    optimizer = torch.optim.Adam(groups)
    parameters = [model._density, model._xyz, model._scaling, model._rotation]
    pipe = SimpleNamespace(kernel_type='gaussian',compute_cov3D_python=False,debug=False)
    best = [p.detach().clone() for p in parameters]
    best_loss, before, best_step = float('inf'), None, 0
    updates = 8 if args.local_geometry else 12
    lower_ratio, upper_ratio = .75, (1.25 if args.local_geometry else 1.4)
    history = []
    validation_history = []
    best_selection = float('inf')
    for step in range(updates+1):
        optimizer.zero_grad(set_to_none=True)
        score = 0.
        for camera in cameras:
            with torch.set_grad_enabled(step < updates):
                prediction = render(camera,model,pipe)['render']
                target = camera.original_image
                loss = (prediction-target).square().mean()/target.square().mean().clamp_min(1e-12)
                if step < updates:
                    (loss/len(cameras)).backward()
                score += float(loss.detach())/len(cameras)
        if before is None:
            before = score
        history.append(score)
        if not np.isfinite(score):
            raise FloatingPointError('Non-finite initialization projection loss')
        selection_score = score
        if validation_cameras:
            with torch.no_grad():
                selection_score = sum(float((render(c,model,pipe)['render']-c.original_image).square().mean()
                    /c.original_image.square().mean().clamp_min(1e-12)) for c in validation_cameras)/len(validation_cameras)
            validation_history.append(selection_score)
        if not np.isfinite(selection_score):
            raise FloatingPointError('Non-finite held-out calibration loss')
        if selection_score < best_selection:
            best_selection = selection_score
            best_loss, best_step = score, step
            best = [p.detach().clone() for p in parameters]
        if step < updates:
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in parameters):
                raise FloatingPointError('Non-finite initialization gradients')
            optimizer.step()
            with torch.no_grad():
                bounded = torch.maximum(reference*lower_ratio, torch.minimum(reference*upper_ratio,model.get_density))
                model._density.copy_(model.density_inverse_activation(bounded))
                if args.refine_geometry:
                    sizes = fixed_volume_scales(model.get_scaling, reference_scales)
                    model._scaling.copy_(model.scaling_inverse_activation(sizes))
                    rotation = model.get_rotation
                    rotation = torch.where((rotation*reference_rotation).sum(1,keepdim=True)<0, -rotation, rotation)
                    delta = rotation-reference_rotation
                    delta *= (.15/delta.norm(dim=1,keepdim=True).clamp_min(1e-12)).clamp_max(1.)
                    model._rotation.copy_(torch.nn.functional.normalize(reference_rotation+delta,dim=1))
                    # Bound rho*product(sigma), not rho alone: width changes
                    # otherwise multiply the allowed integral change.
                    volume_ratio = (model.get_scaling/reference_scales).prod(1,keepdim=True)
                    density_lower = torch.maximum(reference*lower_ratio,reference*lower_ratio/volume_ratio)
                    density_upper = torch.minimum(reference*upper_ratio,reference*upper_ratio/volume_ratio)
                    # At the configured scale limits these intervals intersect.
                    if (density_lower > density_upper).any():
                        raise ValueError('Incompatible density and mass bounds')
                    model._density.copy_(model.density_inverse_activation(torch.maximum(density_lower,
                        torch.minimum(density_upper,model.get_density))))
    with torch.no_grad():
        for parameter, saved in zip(parameters, best):
            parameter.copy_(saved)
        result = cloud.copy()
        result[:,3] = model.get_density.flatten().cpu().numpy()
        ratios = result[:,3]/reference.flatten().cpu().numpy()
        if args.local_geometry:
            geometry.update(xyz=model.get_xyz.cpu().numpy().copy(),
                scales=model.get_scaling.cpu().numpy().copy(),
                rotations=model.get_rotation.cpu().numpy().copy())
        refinement_report = dict(enabled=args.refine_geometry, best_step=best_step,
            fixed_volume=args.refine_geometry,
            volume_ratio_quantiles=np.quantile((model.get_scaling/reference_scales).prod(1).cpu().numpy(), [0,.5,.9,1]).tolist(),
            position_shift_voxels_quantiles=np.quantile(
                ((model.get_xyz-reference_xyz)/spacing).norm(dim=1).cpu().numpy(), [0,.5,.9,1]).tolist(),
            scale_ratio_quantiles=np.quantile((model.get_scaling/reference_scales).cpu().numpy(), [0,.5,.9,1]).tolist(),
            mass_ratio_quantiles=np.quantile(((model.get_density/reference).flatten()*
                (model.get_scaling/reference_scales).prod(1)).cpu().numpy(), [0,.5,.9,1]).tolist())
    torch.cuda.synchronize()
    phase_seconds['joint_calibration' if args.refine_geometry else 'density_calibration'] = time.perf_counter()-calibration_started
    out.parent.mkdir(parents=True,exist_ok=True)
    if args.local_geometry:
        geometry['density'] = result[:,3:4]
        np.savez(out, **geometry)
    else:
        np.save(out,result)
    out.with_suffix('.json').write_text(json.dumps(dict(method=('fixed_volume_shape_calibration_v5' if args.refine_geometry else
        ('multiscale_local_centroid_covariance_v2' if args.local_geometry else 'baseline_bounded_density_v2')),
        geometry=geometry_report,
        refinement=refinement_report,
        phase_seconds=phase_seconds,
        calibration_views=len(cameras),updates=updates,backward_views=updates*len(cameras),
        loss_before=before,loss_after=best_loss,density_ratio_bounds=[lower_ratio,upper_ratio],
        calibration_loss_history=history,
        validation_loss_history=validation_history,
        validation_views=len(validation_cameras),
        selection_metric='disjoint_projection_nmse' if validation_cameras else 'calibration_projection_nmse',
        selection_loss=best_selection,
        calibration_positions_frozen=True,
        calibration_mass_ratio_bounds=[lower_ratio,upper_ratio] if args.refine_geometry else None,
        upper_bound_fraction=float(np.mean(ratios >= upper_ratio-1e-3)),
        lower_bound_fraction=float(np.mean(ratios <= lower_ratio+1e-3)),
        positions_unchanged=bool(np.array_equal(geometry['xyz'] if args.local_geometry else result[:,:3],cloud[:,:3])),
        calibration_seconds=time.perf_counter()-started,uses_ground_truth=False),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('data','baseline','output'):
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--local_geometry', action='store_true')
    parser.add_argument('--moments_only', action='store_true', help='Save local moment geometry without any projection calibration')
    parser.add_argument('--geometry_component', choices=['both','shape_only','centroid_only'], default='both')
    parser.add_argument('--refine_geometry', action='store_true', help='Fixed-centroid, fixed-volume shape and density projection warm start')
    main(parser.parse_args())
