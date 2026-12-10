# Line CT initialization comparison

Run from `/root/r2_gaussian` with the usual r2_gaussian310 environment and
CUDA library paths. Existing ASTRA, SciPy, PyTorch and the current GS CUDA
extension are required; this change does not alter the extension ABI.

```bash
python run_init_comparison.py --mode both
```

This runs two fresh experiments with identical edge-sharp training settings:

- baseline: original initialize_pcd.py algorithm, output to
  `data/synthetic_dataset/line_nproj_90/2_10piston_line/init_comparison_baseline.npy`;
- adaptive: same normalized BP, disjoint adaptive regions, local moments,
  bounded anisotropic scales and rotations, then 20 density-only volume fits.
  Output: `init_adaptive_moments.npz` in that data directory.

The original `init_2_10piston.npy` is never written. Projection files and GT
are not changed. Adaptive initialization does not load GT; its density fit
uses only the BP volume. Training still loads GT for evaluation as before.

Results: `output/init_comparison/baseline` and `output/init_comparison/adaptive`.
Re-running replaces these experiments' own training outputs. Both runs use
50,000 initial points when sufficient BP support exists. Each adaptive region
owns its voxels exclusively. Regions with max BP <= 1% of global BP maximum
are omitted. Largest mass/contrast regions are split until the count budget.
Voxel support variance is included, scales have a 6:1 maximum axis ratio,
and quaternion order is wxyz. These are experimental heuristics.

Evaluation every 500 steps, image/checkpoint saving every 2,000 steps.
All original time-dependent sharpening/TV/p schedules are retained.

```bash
python run_init_comparison.py --mode baseline
python run_init_comparison.py --mode adaptive
python run_init_comparison.py --summarize
```

`output/init_comparison/comparison.json` contains the PSNR curves and first
observed crossing of the baseline's final PSNR (null means not reached).
Iteration precision is 500 steps; there is no interpolated success claim.
Threshold times include initialization process time and reported optimization
time, excluding evaluation/serialization/training setup. Separate timing JSON
files record full initialization and full training wall time.

To isolate the density fit cost:

```bash
python initialize_pcd_adaptive.py \
  --data data/synthetic_dataset/line_nproj_90/2_10piston_line \
  --density_steps 0
python train.py --config output/init_comparison/adaptive.yml
```

The config is created by the runner; it overrides command-line settings, so
edit its YAML for custom tests. The runner regenerates this YAML on each run.
Do not compare old padded-volume PSNR directly to the 50x256x256 experiment.
CPU moment checks passed; GPU initialization/training must be tested on the
server. No speedup or quality improvement has yet been measured.
