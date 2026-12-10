"""Test the production projection function on CPU; requires torch, no CUDA extension."""
import ast
from pathlib import Path
import torch


def main():
    # Load only the pure tensor function; avoid importing the renderer/CUDA extension.
    source = Path(__file__).resolve().parents[1]/'initialize_pcd_density.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'fixed_volume_scales')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), namespace)
    project = namespace['fixed_volume_scales']
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.float64):
        reference = torch.exp(torch.empty(1000,3,dtype=dtype).uniform_(-6.,-1.))
        reference[0] = .001001
        reference[1] = .999999
        proposed = reference*torch.exp(torch.randn_like(reference)*2)
        actual = project(proposed, reference)
        ratio = actual/reference
        torch.testing.assert_close(ratio.prod(1), torch.ones(1000,dtype=dtype), atol=2e-6,rtol=2e-6)
        assert (actual >= .001001-1e-7).all() and (actual <= .999999+1e-7).all()
        assert (ratio >= 1/1.15-1e-6).all() and (ratio <= 1.15+1e-6).all()
        torch.testing.assert_close(project(reference*1.1,reference),reference,atol=1e-7,rtol=1e-6)
    print('Fixed-volume projection tests passed')


if __name__ == '__main__':
    main()
