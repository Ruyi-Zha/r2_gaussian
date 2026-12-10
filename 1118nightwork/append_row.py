# -*- coding: utf-8 -*-
"""实验结果登记：向 1118nightwork/night_experiments.csv 与根目录 experiments.csv 追加一行。
用法:
  python append_row.py --exp night_mg60k --param "--max_num_gaussians 60000" --cmd "<完整命令>" --note "结论"
  自动从 output/<exp>/eval/iter_*/ 读 psnr_3d/ssim_3d/optimization_time_seconds 与最终点数。
只追加，不改已有行。
"""
import argparse
import csv
import glob
import os
import pickle
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NIGHT = os.path.join(ROOT, "1118nightwork")
NIGHT_CSV = os.path.join(NIGHT, "night_experiments.csv")
ROOT_CSV = os.path.join(ROOT, "experiments.csv")
DATASET = "cone_ntrain_90_angle_90/2_10piston_cone"

NIGHT_HEADER = ["实验名", "改动的参数", "训练时间min", "psnr3d", "ssim3d", "最终高斯数"]
ROOT_HEADER = ["实验名", "数据集", "迭代数", "本实验改动的参数", "完整命令行",
               "训练时间min", "psnr3d", "ssim3d", "Δpsnr3d", "加速比", "结论"]
BASELINE = {"psnr3d": 21.925594329833984, "time": 424.7690725005232}


def read_stats(exp):
    d = sorted(glob.glob(os.path.join(ROOT, "output", exp, "eval", "iter_*", "eval3d.yml")))
    if not d:
        print(f"[ERROR] 找不到 {exp} 的 eval3d.yml", file=sys.stderr)
        sys.exit(1)
    y = yaml.safe_load(open(d[-1]))
    t = yaml.safe_load(open(os.path.join(os.path.dirname(d[-1]), "training_time.yml")))
    pc = os.path.join(ROOT, "output", exp, "point_cloud")
    n = None
    if os.path.isdir(pc):
        iters = sorted(os.listdir(pc))
        pk = os.path.join(pc, iters[-1], "point_cloud.pickle")
        if os.path.exists(pk):
            try:
                n = int(len(pickle.load(open(pk, "rb"))["xyz"]))
            except Exception:
                n = None
    cfg_path = os.path.join(ROOT, "output", exp, "cfg_args.yml")
    iters_cfg = None
    if os.path.exists(cfg_path):
        iters_cfg = yaml.safe_load(open(cfg_path)).get("iterations")
    return y["psnr_3d"], y["ssim_3d"], t["optimization_time_seconds"], n, iters_cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="output/ 下实验目录名")
    ap.add_argument("--param", required=True, help="本实验改动的参数（简述）")
    ap.add_argument("--cmd", default="", help="完整命令行")
    ap.add_argument("--note", default="", help="结论")
    ap.add_argument("--reuse", action="store_true", help="标记为复用的既有实验（命令行留空）")
    args = ap.parse_args()

    psnr, ssim, opt_s, n_gs, iters_cfg = read_stats(args.exp)
    minutes = round(opt_s / 60.0, 2)
    dpsnr = round(psnr - BASELINE["psnr3d"], 3)
    speedup = BASELINE["time"] / opt_s
    speedup_s = f"{speedup:.2f}x"
    n_gs_s = n_gs if n_gs is not None else ""
    cmd = args.cmd if args.cmd else ("（复用既有实验，命令见 output/%s/cfg_args.yml）" % args.exp)

    # night_experiments.csv（首次创建带 BOM；追加用纯 utf-8 防止 BOM 插入行中）
    new_night = not os.path.exists(NIGHT_CSV)
    if new_night:
        with open(NIGHT_CSV, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(NIGHT_HEADER)
    with open(NIGHT_CSV, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([args.exp, args.param, minutes, f"{psnr:.3f}", f"{ssim:.4f}", n_gs_s])

    # 根 experiments.csv（列更多，直接按表头对齐；追加用纯 utf-8）
    with open(ROOT_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([args.exp, DATASET, iters_cfg if iters_cfg else 10000, args.param, cmd,
                    minutes, f"{psnr:.3f}", f"{ssim:.4f}", f"{dpsnr:+.3f}", speedup_s, args.note])

    print(f"[OK] {args.exp}: {minutes}min psnr3d={psnr:.3f} ssim3d={ssim:.4f} "
          f"gs={n_gs_s} d_psnr={dpsnr:+.3f} speedup={speedup_s}")


if __name__ == "__main__":
    main()
