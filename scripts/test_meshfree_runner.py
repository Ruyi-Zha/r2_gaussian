"""Mock subprocesses to test both-run/reuse dispatch without GPU or training."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import yaml
import run_meshfree_init_comparison as runner


def main():
    with tempfile.TemporaryDirectory(prefix='meshfree_dispatch_test_') as temporary:
        base = Path(temporary)
        data = base/'data'
        data.mkdir()
        (data/'meta_data.json').write_text(json.dumps({'scanner': {'trajectory':'line'}}))
        calls = []

        def fake_run(command):
            calls.append(command[0])
            if command[0].startswith('initialize_'):
                destination = Path(command[command.index('--output')+1])
                destination.write_bytes(b'test seed')
                if command[0] == 'initialize_pcd_density.py':
                    assert '--moments_only' in command
                    destination.with_suffix('.json').write_text('{"method":"mock_moments"}')
            else:
                cfg = yaml.safe_load(Path(command[2]).read_text())
                assert cfg['metrics_only'] and not cfg['checkpoint_iterations']
                for iteration in cfg['test_iterations']:
                    folder = Path(cfg['model_path'])/'eval'/f'iter_{iteration:06d}_time_00m01s'
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder/'eval3d.yml').write_text('psnr_3d: 28\nssim_3d: 0.9\n')
                    (folder/'training_time.yml').write_text(yaml.safe_dump(
                        dict(iteration=iteration, optimization_time_seconds=iteration/100)))
            return 1.

        args = SimpleNamespace(data=str(data),baseline_run=None,rerun_baseline=True,init_variant='moments_only')
        with patch.object(runner,'__file__',str(base/'runner.py')), patch.object(runner,'run',fake_run):
            runner.main(args)
            assert calls == ['initialize_pcd.py','train.py','initialize_pcd_density.py','train.py']
            root = base/'output/meshfree_init_comparison/current'
            assert (root/'initializations/baseline.npy').is_file()
            assert not (root/'initializations/adaptive.npz').exists()
            calls.clear()
            args.rerun_baseline = False
            runner.main(args)
            assert calls == ['initialize_pcd_density.py','train.py']
            result = json.loads((root/'comparison.json').read_text())
            assert result['initialization_diagnostics']['method'] == 'mock_moments'
            assert set(result['curves']) == {'baseline','adaptive'}
    print('Both-run and baseline reuse dispatch tests passed (mock training)')


if __name__ == '__main__':
    main()
