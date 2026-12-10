"""CPU-only checks for anchored moment initialization."""
import numpy as np
from r2_gaussian.utils.local_geometry_init_utils import local_geometry


def covariance_from_result(result, index):
    w, x, y, z = result['rotations'][index]
    matrix = np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    return matrix @ np.diag(result['scales'][index]**2) @ matrix.T


def main():
    grid = np.indices((15,15,15)).astype(float)
    volume = np.exp(-((grid[0]-7.4)**2/.8+(grid[1]-7)**2/10+(grid[2]-7)**2/10))
    xyz = np.array([[.07,.07,.07]], dtype=np.float32)
    scales = np.full((1,3), .015, dtype=np.float32)
    density = np.ones((1,1), dtype=np.float32)
    result, report = local_geometry(volume, [.01]*3, [0]*3, xyz, scales, density)
    assert report['changed_fraction'] == 1
    assert result['xyz'][0,0] > xyz[0,0]
    assert report['shift_voxels_quantiles'][-1] <= .50001
    assert result['scales'].max()/result['scales'].min() > 1.1
    shape, shape_report = local_geometry(volume,[.01]*3,[0]*3,xyz,scales,density,geometry_component='shape_only')
    np.testing.assert_array_equal(shape['xyz'],xyz)
    np.testing.assert_array_equal(shape['scales'],result['scales'])
    assert shape_report['position_changed_fraction'] == 0
    centroid, _ = local_geometry(volume,[.01]*3,[0]*3,xyz,scales,density,geometry_component='centroid_only')
    np.testing.assert_array_equal(centroid['scales'],scales)
    np.testing.assert_array_equal(centroid['density'],density)
    np.testing.assert_array_equal(centroid['xyz'],result['xyz'])
    np.testing.assert_allclose(result['density'][:,0]*result['scales'].prod(1), density[:,0]*scales.prod(1), rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(result['rotations'], axis=1), 1, atol=1e-6)
    # Constant and empty regions must not invent a preferred direction.
    for field in (np.ones_like(volume), np.zeros_like(volume)):
        fallback, stats = local_geometry(field, [.01]*3, [0]*3, xyz, scales, density)
        np.testing.assert_array_equal(fallback['xyz'], xyz)
        np.testing.assert_array_equal(fallback['scales'], scales)
        assert stats['changed_fraction'] == 0
    # Positive affine backgrounds must not create anisotropy or seed motion.
    for slopes in ([.02,0,0], [.01,-.02,.015]):
        ramp = 2+sum(s*grid[axis] for axis,s in enumerate(slopes))
        fallback, stats = local_geometry(ramp,[.01]*3,[0]*3,xyz,scales,density)
        np.testing.assert_array_equal(fallback['xyz'],xyz)
        np.testing.assert_array_equal(fallback['scales'],scales)
        assert stats['changed_fraction'] == 0
    # Batching must not affect output, including boundary fallback.
    points = np.concatenate([xyz, xyz+[.01,0,0], [[0,0,0]]]).astype(np.float32)
    scale_batch, density_batch = np.repeat(scales,3,axis=0), np.repeat(density,3,axis=0)
    one, _ = local_geometry(volume, [.01]*3, [0]*3, points, scale_batch, density_batch, batch_size=1)
    all_at_once, _ = local_geometry(volume, [.01]*3, [0]*3, points, scale_batch, density_batch, batch_size=8)
    for key in one:
        if key == 'rotations':
            # Repeated eigenvalues permit different equivalent axis bases.
            continue
        np.testing.assert_allclose(one[key], all_at_once[key], atol=1e-7)
    for i in range(len(points)):
        np.testing.assert_allclose(covariance_from_result(one,i), covariance_from_result(all_at_once,i), atol=1e-10)
    np.testing.assert_array_equal(one['xyz'][-1], points[-1])
    np.testing.assert_array_equal(one['scales'][-1], scale_batch[-1])
    # The short principal axis of the synthetic plate must be x, not y/z.
    covariance = covariance_from_result(result,0)
    assert covariance[0,0] < covariance[1,1] and covariance[0,0] < covariance[2,2]
    for bad_spacing in ([0,.01,.01], [np.nan,.01,.01]):
        try:
            local_geometry(volume, bad_spacing, [0]*3, xyz, scales, density)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid spacing should fail before fitting')
    print('Local geometry CPU tests passed')


if __name__ == '__main__':
    main()
