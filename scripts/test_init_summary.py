"""No GPU required: validate self-contained reports and incomplete-run protection."""
import json
from pathlib import Path
import tempfile
import yaml
from run_init_comparison import summarize


def main():
    with tempfile.TemporaryDirectory(prefix='init_summary_test_') as directory:
        root = Path(directory)
        (root/'initializations').mkdir()
        (root/'initializations/adaptive.json').write_text(json.dumps({'method':'test'}))
        for name in ('baseline','adaptive'):
            (root/f'{name}_timing.json').write_text(json.dumps({'initialization_wall_seconds':1}))
            folder = root/name/'eval'/'iter_000500_time_00m01s'
            folder.mkdir(parents=True)
            (folder/'eval3d.yml').write_text(yaml.safe_dump({'psnr_3d':28.,'ssim_3d':.9}))
            (folder/'training_time.yml').write_text(yaml.safe_dump({'iteration':500,'optimization_time_seconds':2.}))
        summarize(root, expected_iterations=[500], require_diagnostics=True)
        original = (root/'comparison.json').read_text()
        report = json.loads(original)
        assert report['initialization_diagnostics']['method'] == 'test'
        assert set(report['run_timings']) == {'baseline','adaptive'}
        try:
            summarize(root, expected_iterations=[500,1000], require_diagnostics=True)
        except ValueError:
            pass
        else:
            raise AssertionError('Incomplete report accepted')
        assert (root/'comparison.json').read_text() == original
    print('Initialization summary tests passed')


if __name__ == '__main__':
    main()
