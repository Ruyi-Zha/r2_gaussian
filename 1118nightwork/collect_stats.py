# -*- coding: utf-8 -*-
"""采集 output/ 下实验的 psnr3d/ssim3d/训练时间/最终高斯数，输出到 stdout 或汇总 CSV。
用法: python collect_stats.py [实验名1 实验名2 ...]  (无参数则扫描所有 piston_cone_*/night_* 目录)
"""
import glob
import os
import pickle
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")


def count_gaussians(exp_dir, name=None):
    """从最新 point_cloud 目录的 point_cloud.pickle 读点数；读不到返回 None。"""
    pc_root = os.path.join(exp_dir, "point_cloud")
    if not os.path.isdir(pc_root):
        return None
    iters = sorted(os.listdir(pc_root))
    if not iters:
        return None
    pk = os.path.join(pc_root, iters[-1], "point_cloud.pickle")
    if not os.path.exists(pk):
        return None
    try:
        with open(pk, "rb") as f:
            d = pickle.load(f)
        return int(len(d["xyz"]))
    except Exception as e:
        print(f"  [warn] count_gaussians({name}): {e}")
        return None


def stats(name):
    exp_dir = os.path.join(OUT, name)
    res = {"name": name}
    evals = sorted(glob.glob(os.path.join(exp_dir, "eval", "iter_*", "eval3d.yml")))
    if evals:
        y = yaml.safe_load(open(evals[-1]))
        res["psnr3d"] = y.get("psnr_3d")
        res["ssim3d"] = y.get("ssim_3d")
        res["eval_dir"] = os.path.basename(os.path.dirname(evals[-1]))
    times = sorted(glob.glob(os.path.join(exp_dir, "eval", "iter_*", "training_time.yml")))
    if times:
        t = yaml.safe_load(open(times[-1]))
        for k in t:
            res[k] = t[k]
    res["num_gaussians"] = count_gaussians(exp_dir, name)
    cfg = os.path.join(exp_dir, "cfg_args.yml")
    if os.path.exists(cfg):
        c = yaml.safe_load(open(cfg))
        res["iterations_cfg"] = c.get("iterations")
        res["max_num_gaussians_cfg"] = c.get("max_num_gaussians")
    return res


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        names = sorted(
            d for d in os.listdir(OUT)
            if os.path.isdir(os.path.join(OUT, d)) and (d.startswith("piston_cone") or d.startswith("night_"))
        )
    for n in names:
        r = stats(n)
        print(f"{r['name']:28s} psnr3d={r.get('psnr3d')} ssim3d={r.get('ssim3d')} "
              f"opt_time={r.get('optimization_time_seconds')} gaussians={r.get('num_gaussians')} "
              f"eval={r.get('eval_dir')}")
