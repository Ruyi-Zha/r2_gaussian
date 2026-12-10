import numpy as np
from r2_gaussian.utils.region_init_utils import fit_regions, ensure_region_coverage, choose_region_cut, region_priority
from r2_gaussian.utils.region_init_utils import grouped_moments, shape_confidence


def main():
    np.testing.assert_allclose(shape_confidence([0., .1, 1.]), [0., .5, .75])
    logs=np.log(np.array([[.01,.02,.04],[.02,.03,.05]]))
    center=logs.mean(1,keepdims=True)
    shrunk=np.exp(center+shape_confidence([.1,.5])[:,None]*(logs-center))
    np.testing.assert_allclose(shrunk.prod(1),np.exp(logs).prod(1),rtol=1e-12)
    rng=np.random.default_rng(17)
    points=rng.normal(size=(300,3))
    weights=rng.uniform(.1,2.,size=300)
    labels=np.arange(300)%17
    spacing=np.array([.01,.02,.03])
    means,covs,masses,confidence=grouped_moments(points,weights,labels,17,spacing)
    for i in range(17):
        p,w=points[labels==i],weights[labels==i]
        mean=(p*w[:,None]).sum(0)/w.sum()
        delta=p-mean
        cov=(delta.T*w)@delta/w.sum()+np.diag(spacing**2/12)
        np.testing.assert_allclose(means[i],mean,atol=1e-14)
        np.testing.assert_allclose(covs[i],cov,atol=1e-14)
        np.testing.assert_allclose(masses[i],w.sum(),rtol=1e-14)
        np.testing.assert_allclose(confidence[i],min(1.,w.std()/w.mean()),rtol=1e-14)
    assert region_priority(2., [1.,2.,3.], 0.) == 12.
    assert 12. < region_priority(2., [1.,2.,3.], .1) < 48.
    assert region_priority(2., [1.,2.,3.], 100.) <= 48.
    # A non-central material boundary should beat a purely geometric midpoint.
    assert choose_region_cut(np.arange(10), np.array([1.]*3+[4.]*7)) == 3
    assert choose_region_cut(np.arange(10), np.ones(10)) == 5
    # Tiny fluctuations must not masquerade as a strong material boundary.
    assert choose_region_cut(np.arange(10), np.array([1.]*3+[1.0001]*7)) == 5
    # Relative contrast makes the split invariant to attenuation units.
    assert choose_region_cut(np.arange(10), np.array([1.]*3+[4.]*7)*100) == 3
    volume=np.ones((8,9,10),np.float32)
    spacing=np.array([.01,.02,.03])
    origin=np.array([-.1,-.2,-.3])
    result,stats=fit_regions(volume,spacing,origin,32)
    assert result['xyz'].shape==(32,3)
    assert stats['assigned_voxels']==stats['selected_voxels']==volume.size
    mass=(2*np.pi)**1.5*result['density'].flatten()*result['scales'].prod(1)
    np.testing.assert_allclose(mass.sum(),volume.sum()*spacing.prod(),rtol=1e-6)
    center=(result['xyz']*mass[:,None]).sum(0)/mass.sum()
    np.testing.assert_allclose(center,origin+(np.array(volume.shape)-1)*spacing/2,atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(result['rotations'],axis=1),1,atol=1e-6)
    assert (result['scales']>0).all()
    # Uniform material should not inherit anisotropy from rectangular cells.
    np.testing.assert_allclose(result['scales'].max(1),result['scales'].min(1),rtol=1e-6)
    assert stats['shape_confidence_quantiles'][-1] == 0
    repeat,_=fit_regions(volume,spacing,origin,32)
    for key in result:
        np.testing.assert_array_equal(result[key],repeat[key])
    old_mass=result['density'].flatten()*result['scales'].prod(1)
    old_xyz=result['xyz'].copy()
    old_rotation=result['rotations'].copy()
    ensure_region_coverage(result,np.full(32,.1))
    np.testing.assert_allclose(result['density'].flatten()*result['scales'].prod(1),old_mass,rtol=1e-6)
    np.testing.assert_array_equal(result['xyz'],old_xyz)
    np.testing.assert_array_equal(result['rotations'],old_rotation)
    varied=volume.copy()
    varied[3:]=4.
    fitted,diagnostics=fit_regions(varied,spacing,origin,32)
    fitted_mass=(2*np.pi)**1.5*fitted['density'].flatten()*fitted['scales'].prod(1)
    np.testing.assert_allclose(fitted_mass.sum(),varied.sum()*spacing.prod(),rtol=1e-6)
    assert diagnostics['assigned_voxels']==varied.size
    print('Region count, assigned mass, centroid and deterministic fitting tests passed')


if __name__=='__main__':
    main()
