"""CUDA smoke test: analytic spatial gradients and parameter backward."""
import torch
from r2_gaussian.utils.continuous_tv_utils import field_and_gradient, local_field_and_gradient, select_candidates

torch.manual_seed(0)
x = torch.randn(3, 3, device='cuda') * .1
xyz = torch.zeros(2, 3, device='cuda', requires_grad=True)
s = torch.full((2, 3), .4, device='cuda', requires_grad=True)
r = torch.tensor([[1., .1, .2, .3], [1., 0., 0., 0.]], device='cuda', requires_grad=True)
d = torch.ones(2, 1, device='cuda', requires_grad=True)
p = torch.tensor([[2.], [3.]], device='cuda', requires_grad=True)
v, g = field_and_gradient(x, xyz, s, r, d, p)
# Independent autograd spatial derivative checks the chain-rule coefficients.
probe = x.detach().clone().requires_grad_(True)
probe_value, _ = field_and_gradient(probe, xyz, s, r, d, p)
automatic = torch.autograd.grad(probe_value.sum(), probe)[0]
torch.testing.assert_close(g, automatic, atol=1e-5, rtol=1e-5)
# Closed-form p=2: grad = -G * (x-center)/sigma^2 for an isotropic ball.
with torch.no_grad():
    value2, grad2 = field_and_gradient(x, xyz[:1], s[:1], r[:1], d[:1], p[:1])
    torch.testing.assert_close(grad2, -value2[:, None]*(x-xyz[0])/s[0].square(),
                               atol=1e-5, rtol=1e-5)
with torch.no_grad():
    for axis in range(3):
        shift = torch.zeros_like(x)
        shift[:, axis] = 1e-4
        hi, _ = field_and_gradient(x+shift, xyz, s, r, d, p)
        lo, _ = field_and_gradient(x-shift, xyz, s, r, d, p)
        torch.testing.assert_close(g[:, axis], (hi-lo)/2e-4, atol=.006, rtol=.006)
g.square().mean().backward()
for t in (xyz, s, r, d, p):
    assert t.grad is not None and torch.isfinite(t.grad).all()
indices = select_candidates(x, xyz, s, r, neighbors=2)
lv, lg = local_field_and_gradient(x, xyz, s, r, d, p, indices)
torch.testing.assert_close(lv, v.detach())
torch.testing.assert_close(lg, g.detach())
for t in (xyz, s, r, d, p):
    t.grad = None
lg.square().mean().backward()
for t in (xyz, s, r, d, p):
    assert t.grad is not None and torch.isfinite(t.grad).all()
print('PASS: analytic gradient and finite parameter gradients')

from types import SimpleNamespace
from r2_gaussian.utils.continuous_tv_utils import edge_guide_magnitude
# Opposite thin-wall gradients cannot disappear during guide smoothing.
opposing = torch.tensor([[0.,0.,0.]]*4 + [[2.,0.,0.],[-2.,0.,0.],
                        [2.,0.,0.],[-2.,0.,0.]], device='cuda')
magnitude = edge_guide_magnitude(opposing, 4)
torch.testing.assert_close(magnitude[4:, 0], torch.full((4,), 2., device='cuda'))
assert not magnitude.requires_grad
from r2_gaussian.utils.continuous_tv_utils import continuous_edge_tv, contribution_candidates, mixed_points
with torch.no_grad():
    ids, mask, full_value, full_grad, stats = contribution_candidates(x, xyz, s, r, d, .01, 2, 1.0)
    reference_v, reference_g = field_and_gradient(x, xyz, s, r, d, torch.full_like(p, 2.))
    torch.testing.assert_close(full_value, reference_v)
    torch.testing.assert_close(full_grad, reference_g)
    bounds = x.new_tensor([[-1., -1., -1.], [1., 1., 1.]])
    points = mixed_points(xyz, s, d, bounds, 64)
    assert points.shape == (64, 3) and ((points >= bounds[0]) & (points <= bounds[1])).all()
model = SimpleNamespace(get_xyz=xyz, get_scaling=s, get_rotation=r, get_density=d,
                        learnable_power_enabled=False)
for t in (xyz, s, r, d):
    t.grad = None
regularizer = continuous_edge_tv(model, bounds, neighbors=2)
regularizer.backward()
assert not model._continuous_amplitude_ema.requires_grad
for t in (xyz, s, r, d):
    assert t.grad is not None and torch.isfinite(t.grad).all()
print('PASS: improved sampler, full contribution guide, parameter gradients')

# Optional representative-size query benchmark; not a training speed claim.
if '--benchmark' in __import__('sys').argv:
    import time
    x = torch.rand(64, 3, device='cuda')*2-1
    xyz = (torch.rand(50000, 3, device='cuda')*2-1).requires_grad_()
    s = torch.full((50000, 3), .03, device='cuda', requires_grad=True)
    r = torch.zeros(50000, 4, device='cuda'); r[:, 0] = 1
    r.requires_grad_()
    d = torch.ones(50000, 1, device='cuda', requires_grad=True)
    p = torch.full_like(d, 2., requires_grad=True)
    for mode in ('full', 'local128', 'local256'):
        for t in (xyz, s, r, d, p):
            t.grad = None
        torch.cuda.synchronize()
        started = time.perf_counter()
        if mode == 'full':
            v, g = field_and_gradient(x, xyz, s, r, d, p)
            reference = g.detach()
        else:
            ids = select_candidates(x, xyz, s, r, int(mode[5:]))
            v, g = local_field_and_gradient(x, xyz, s, r, d, p, ids)
        error = ((g.detach()-reference).norm()/reference.norm().clamp_min(1e-12)).item()
        g.square().mean().backward()
        torch.cuda.synchronize()
        print(mode, 'seconds:', time.perf_counter()-started, 'relative gradient error:', error)
    model = SimpleNamespace(get_xyz=xyz, get_scaling=s, get_rotation=r, get_density=d,
                            learnable_power_enabled=False)
    torch.cuda.synchronize()
    started = time.perf_counter()
    regularizer = continuous_edge_tv(model, bounds, neighbors=512)
    regularizer.backward()
    torch.cuda.synchronize()
    print('improved full regularizer forward/backward seconds:', time.perf_counter()-started)
    print({key: float(value) for key, value in model._continuous_tv_stats.items()})
