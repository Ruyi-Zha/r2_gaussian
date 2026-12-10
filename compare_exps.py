"""Compare finished training experiments under output/.

Every training run of this fork auto-writes, into its own output directory:
  * eval/iter_XXXXXX_time_HHhMMmSS/eval3d.yml      (psnr_3d, ssim_3d, ...)
  * eval/iter_XXXXXX_time_HHhMMmSS/training_time.yml (optimization seconds)
  * cfg_args.yml                                    (the full parameter list)

This script scans all of them, keeps the latest eval iteration per experiment,
and prints one comparison table (optionally with deltas vs. a baseline).
No experiment is ever modified -- it only reads.

Usage:
    python compare_exps.py                          # all experiments
    python compare_exps.py --baseline piston_cone_full_10k
    python compare_exps.py --csv comparison.csv     # also save the table
"""
import argparse
import csv
import glob
import os
import re

import yaml


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def scan_experiments(output_root):
    experiments = []
    pattern = os.path.join(output_root, "*", "eval", "*", "eval3d.yml")
    for eval3d_path in glob.glob(pattern):
        eval_dir = os.path.dirname(eval3d_path)
        match = re.search(r"iter_(\d+)", os.path.basename(eval_dir))
        if not match:
            continue
        iteration = int(match.group(1))
        exp_dir = os.path.dirname(os.path.dirname(eval_dir))
        exp_name = os.path.basename(exp_dir)

        train_s = None
        time_path = os.path.join(eval_dir, "training_time.yml")
        if os.path.exists(time_path):
            data = load_yaml(time_path) or {}
            if "optimization_time_seconds" in data:
                train_s = float(data["optimization_time_seconds"])

        try:
            metrics = load_yaml(eval3d_path) or {}
            psnr = float(metrics.get("psnr_3d", float("nan")))
            ssim = float(metrics.get("ssim_3d", float("nan")))
        except Exception as exc:  # corrupted/unreadable file: skip quietly
            print(f"  (skipping unreadable {eval3d_path}: {exc})")
            continue

        experiments.append(
            {
                "exp": exp_name,
                "iteration": iteration,
                "psnr_3d": psnr,
                "ssim_3d": ssim,
                "train_s": train_s,
            }
        )

    # keep only the latest eval iteration per experiment
    latest = {}
    for entry in experiments:
        current = latest.get(entry["exp"])
        if current is None or entry["iteration"] > current["iteration"]:
            latest[entry["exp"]] = entry
    return sorted(
        latest.values(),
        key=lambda e: (e["train_s"] is None, e["train_s"] or 0.0),
    )


def fmt_time(seconds):
    if seconds is None:
        return "n/a"
    minutes = seconds / 60.0
    return f"{minutes:.1f}m"


def main():
    parser = argparse.ArgumentParser(description="Compare training experiments")
    parser.add_argument("--output-root", type=str, default="output")
    parser.add_argument("--baseline", type=str, default=None,
                        help="experiment name to compute deltas against")
    parser.add_argument("--csv", type=str, default=None,
                        help="also save the table to this csv path")
    args = parser.parse_args()

    experiments = scan_experiments(args.output_root)
    if not experiments:
        print("No eval3d.yml found under", args.output_root)
        return

    baseline = None
    if args.baseline:
        for entry in experiments:
            if entry["exp"] == args.baseline:
                baseline = entry
                break
        if baseline is None:
            print(f"Baseline '{args.baseline}' not found. Available experiments:")
            for entry in experiments:
                print("  -", entry["exp"])
            return

    header = (f"{'experiment':<42}{'iter':>8}{'psnr3d':>10}{'ssim3d':>10}"
              f"{'train':>10}")
    if baseline:
        header += f"{'d_psnr':>9}{'d_ssim':>9}{'speedup':>9}"
    print("=" * len(header))
    print(header)
    print("=" * len(header))

    rows = []
    for entry in experiments:
        line = (f"{entry['exp']:<42}{entry['iteration']:>8}"
                f"{entry['psnr_3d']:>10.3f}{entry['ssim_3d']:>10.4f}"
                f"{fmt_time(entry['train_s']):>10}")
        row = [entry["exp"], entry["iteration"], entry["psnr_3d"],
               entry["ssim_3d"], entry["train_s"]]
        if baseline:
            d_psnr = entry["psnr_3d"] - baseline["psnr_3d"]
            d_ssim = entry["ssim_3d"] - baseline["ssim_3d"]
            speedup = None
            if baseline["train_s"] and entry["train_s"]:
                speedup = baseline["train_s"] / entry["train_s"]
            line += f"{d_psnr:>+9.3f}{d_ssim:>+9.4f}"
            line += f"{speedup:>9.2f}x" if speedup else f"{'n/a':>9}"
            row += [d_psnr, d_ssim, speedup]
        print(line)
        rows.append(row)
    print("=" * len(header))

    if args.csv:
        columns = ["experiment", "iteration", "psnr_3d", "ssim_3d", "train_s"]
        if baseline:
            columns += ["d_psnr", "d_ssim", "speedup"]
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(rows)
        print(f"Saved table to {args.csv}")


if __name__ == "__main__":
    main()
