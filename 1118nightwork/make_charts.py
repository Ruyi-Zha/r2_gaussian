# -*- coding: utf-8 -*-
"""夜间实验图表生成（PPT 展示优化版）：所有数字直接读取 output/ 真实 yml 与 phase_timing.csv。
生成 4 张 PNG 到 1118nightwork/（画幅与字号按幻灯片显示比例设计）：
  1. chart_cap_experiments.png   高斯上限实验四联图（psnr3d/ssim3d/时间/点数）
  2. chart_phase_timing.png      阶段 GPU 时间堆叠柱状图（宽幅）
  3. chart_ablation.png          消融实验 vs 基线（宽幅双面板）
  4. chart_pareto.png            速度-质量权衡散点图
"""
import csv
import glob
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "output")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

ACCENT = "#E8862E"
GREY = "#8A99A6"


def read_exp(name):
    d = sorted(glob.glob(os.path.join(OUT, name, "eval", "iter_*", "eval3d.yml")))
    y = yaml.safe_load(open(d[-1]))
    t = yaml.safe_load(open(os.path.join(os.path.dirname(d[-1]), "training_time.yml")))
    pc = os.path.join(OUT, name, "point_cloud")
    iters = sorted(os.listdir(pc))
    gs = len(pickle.load(open(os.path.join(pc, iters[-1], "point_cloud.pickle"), "rb"))["xyz"])
    return {"name": name, "psnr": y["psnr_3d"], "ssim": y["ssim_3d"],
            "min": t["optimization_time_seconds"] / 60.0, "gs": gs}


def phase_window(csv_path, window):
    rows = list(csv.reader(open(csv_path)))
    return {r[1]: float(r[3]) for r in rows[1:] if int(r[0]) == window}


baseline = read_exp("piston_cone_full_10k")

# ------------------------------------------------------ 1. 上限实验四联图
caps = [
    ("无上限", baseline),
    ("上限10万", read_exp("night_mg100k")),
    ("上限6万", read_exp("night_mg60k")),
    ("上限3万", read_exp("piston_cone_mg60k")),
    ("上限1万", read_exp("piston_cone_mg10k")),
]
print("cap:", [(c[0], round(c[1]["psnr"], 3), round(c[1]["min"], 2), c[1]["gs"]) for c in caps])

fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2))
labels = [c[0] for c in caps]
data = [c[1] for c in caps]
x = np.arange(len(caps))
colors = ["#5C6B78", "#3E6FA3", "#2E8B74", "#C25B4E", "#B07D3A"]
panels = [
    ("psnr3d (dB)", [d["psnr"] for d in data], "%.2f", 21.4),
    ("ssim3d", [d["ssim"] for d in data], "%.4f", 0.785),
    ("训练时间 (min)", [d["min"] for d in data], "%.2f", 0),
    ("最终高斯点数 (万)", [d["gs"] / 10000 for d in data], "%.2f", 4.2),
]
for ax, (title, vals, fmt, ymin) in zip(axes.flat, panels):
    bars = ax.bar(x, vals, color=colors, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5)
    ax.set_title(title, fontsize=13.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
    bottom = max(0, min(vals) * 0.93) if ymin == 0 else ymin
    ax.set_ylim(bottom, max(vals) * 1.08 + 0.15)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.012,
                fmt % v, ha="center", va="bottom", fontsize=11)
    if "psnr" in title or "ssim" in title:
        ref = baseline["psnr"] if "psnr" in title else baseline["ssim"]
        ax.axhline(ref, color=GREY, lw=1.1, ls=":")
        ax.text(-0.38, ref, "基线", va="bottom", ha="left", fontsize=10.5, color=GREY)
fig.suptitle("高斯数量上限实验（锥束90视角·10000迭代·2080Ti）", fontsize=16, fontweight="bold")
fig.text(0.5, 0.012, "初始化固定5万点：上限低于5万 → 增密自起点冻结（停在约4.9万）；"
                     "上限6万 → 实际冻结在约6.7万（增密按轮次起点计数，单轮可越顶）",
         ha="center", fontsize=11.5, color="#44555F")
fig.tight_layout(rect=[0, 0.045, 1, 0.955])
fig.savefig(os.path.join(HERE, "chart_cap_experiments.png"), dpi=160)
plt.close(fig)
print("saved chart_cap_experiments.png")

# ------------------------------------------------------ 2. 阶段计时堆叠柱状图（宽幅）
csv_path = os.path.join(HERE, "phase_timing.csv")
windows = {500: "增密起步\n第500迭代", 2950: "增密后期\n第2950迭代", 3000: "含评估事件\n第3000迭代"}
phase_order = ["backward", "render", "loss", "query_tv", "densify", "optimizer", "eval"]
phase_cn = {"backward": "backward 反向传播", "render": "render 前向渲染", "loss": "loss(含SSIM卷积)",
            "query_tv": "query_tv 体素化+TV", "densify": "densify 增密", "optimizer": "optimizer 优化器",
            "eval": "eval 评估事件"}
phase_color = {"backward": "#C25B4E", "render": "#3E6FA3", "loss": "#B07D3A", "query_tv": "#2E8B74",
               "densify": "#7C6BA8", "optimizer": "#8A99A6", "eval": "#C3CFD6"}
wdata = [phase_window(csv_path, w) for w in windows]

# 双面板：左侧两个纯训练窗口（小刻度），右侧含评估事件窗口（大刻度），各自独立 y 轴
fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.6, 4.3), gridspec_kw={"width_ratios": [2, 1]})


def draw_stack(ax, wkeys, labels, ylim_top):
    xs = np.arange(len(wkeys))
    bottoms = np.zeros(len(wkeys))
    wdata_sel = [phase_window(csv_path, w) for w in wkeys]
    for ph in phase_order:
        vals = np.array([wd.get(ph, 0.0) for wd in wdata_sel])
        ax.bar(xs, vals, 0.5, bottom=bottoms, label=phase_cn[ph], color=phase_color[ph],
               edgecolor="white", lw=0.7)
        for i, v in enumerate(vals):
            if v >= 4.0:
                ax.text(xs[i], bottoms[i] + v / 2, f"{v:.1f}", ha="center", va="center", fontsize=10.5,
                        color="white" if ph in ("backward", "eval") else "#1A2630", fontweight="bold")
        bottoms += vals
    for i, total in enumerate(bottoms):
        ax.text(xs[i], total + ylim_top * 0.02, f"合计 {total:.1f}", ha="center",
                fontsize=11.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=11.5)
    ax.set_ylim(0, ylim_top)
    ax.grid(axis="y", alpha=0.35, linestyle="--")


draw_stack(axL, [500, 2950], ["增密起步 第500迭代", "增密后期 第2950迭代"], 52)
draw_stack(axR, [3000], ["含评估事件 第3000迭代"], 235)
axL.set_ylabel("GPU 时间 (ms/迭代)", fontsize=12.5)
axL.tick_params(axis="y", labelsize=11)
axR.tick_params(axis="y", labelsize=11)
h, l = axL.get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=10, framealpha=0.95,
           bbox_to_anchor=(0.5, -0.01), columnspacing=1.1, handlelength=1.4)
fig.suptitle("训练阶段 GPU 时间分解（night_timing3000，CUDA event 计时；左右面板 y 轴刻度不同）",
             fontsize=14.5, fontweight="bold")
fig.tight_layout(rect=[0, 0.1, 1, 0.93])
fig.savefig(os.path.join(HERE, "chart_phase_timing.png"), dpi=160)
plt.close(fig)
print("saved chart_phase_timing.png")

# ------------------------------------------------------ 3. 消融对比图（宽幅双面板）
ablations = [
    ("基线", baseline, "#5C6B78"),
    ("门槛\n0.0002", read_exp("piston_cone_dgt2e4"), "#3E6FA3"),
    ("止于\n8000", read_exp("night_dui8000v"), "#2E8B74"),
    ("关SSIM", read_exp("night_nossim"), "#B07D3A"),
    ("关TV", read_exp("night_notv"), "#C25B4E"),
]
alabels = [a[0] for a in ablations]
adata = [a[1] for a in ablations]
acolors = [a[2] for a in ablations]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
x = np.arange(len(ablations))
b1 = ax1.bar(x, [d["psnr"] for d in adata], color=acolors, width=0.58)
ax1.axhline(baseline["psnr"], color=GREY, lw=1.2, ls=":")
ax1.set_ylim(19.4, 22.9)
ax1.set_title("重建质量 psnr3d (dB)", fontsize=13.5, fontweight="bold")
for b, d in zip(b1, adata):
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.035, f"{d['psnr']:.3f}",
             ha="center", fontsize=11)
b2 = ax2.bar(x, [d["min"] for d in adata], color=acolors, width=0.58)
ax2.axhline(baseline["min"], color=GREY, lw=1.2, ls=":")
ax2.set_ylim(0, max(d["min"] for d in adata) * 1.17)
ax2.set_title("训练时间 (min)", fontsize=13.5, fontweight="bold")
for b, d in zip(b2, adata):
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.09, f"{d['min']:.2f}",
             ha="center", fontsize=11)
for ax in (ax1, ax2):
    ax.set_xticks(x)
    ax.set_xticklabels(alabels, fontsize=10.5)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", alpha=0.35, linestyle="--")
fig.suptitle("增密与损失项消融（基线 piston_cone_full_10k；止于8000=night_dui8000v 复跑）",
             fontsize=15, fontweight="bold")
fig.tight_layout(rect=[0, 0.02, 1, 0.93])
fig.savefig(os.path.join(HERE, "chart_ablation.png"), dpi=160)
plt.close(fig)
print("saved chart_ablation.png")

# ------------------------------------------------------ 4. Pareto 散点图
best30k = read_exp("night_best30k")
mg100k = read_exp("night_mg100k")
mg60k_e = read_exp("night_mg60k")
mg30k_e = read_exp("piston_cone_mg60k")
mg10k_e = read_exp("piston_cone_mg10k")
nossim_e = read_exp("night_nossim")
t3k_e = read_exp("night_timing3000")
fast3k_e = read_exp("night_fast3k")
fig, ax = plt.subplots(figsize=(10.0, 6.2))
pts = [
    (baseline["min"], baseline["psnr"], "#5C6B78", "o"),
    (mg100k["min"], mg100k["psnr"], "#3E6FA3", "^"),
    (best30k["min"], best30k["psnr"], "#2C4E6E", "s"),
    (mg60k_e["min"], mg60k_e["psnr"], "#2E8B74", "^"),
    (mg30k_e["min"], mg30k_e["psnr"], "#C25B4E", "^"),
    (mg10k_e["min"], mg10k_e["psnr"], "#B07D3A", "^"),
    (nossim_e["min"], nossim_e["psnr"], "#7C6BA8", "D"),
    (t3k_e["min"], t3k_e["psnr"], "#8A99A6", "v"),
    (fast3k_e["min"], fast3k_e["psnr"], "#E8862E", "P"),
]
for t, p, c, m in pts:
    ax.scatter(t, p, s=200, color=c, marker=m, zorder=3, edgecolor="white", linewidth=1.4)
arrow = dict(arrowstyle="-", color=GREY, lw=0.9, shrinkA=2, shrinkB=6)
ax.annotate("基线(10k)", (baseline["min"], baseline["psnr"]), xytext=(7.35, 21.9), fontsize=11.5)
ax.annotate("上限10万", (mg100k["min"], mg100k["psnr"]), xytext=(7.5, 22.26), fontsize=11.5)
ax.annotate("best30k（无上限·30k）", (best30k["min"], best30k["psnr"]), xytext=(15.3, 23.0), fontsize=11.5)
ax.annotate("上限6万", (mg60k_e["min"], mg60k_e["psnr"]), xytext=(5.25, 22.1), fontsize=11.5)
ax.annotate("上限3万", (mg30k_e["min"], mg30k_e["psnr"]), xytext=(2.7, 21.5), fontsize=11.5, arrowprops=arrow)
ax.annotate("上限1万", (mg10k_e["min"], mg10k_e["psnr"]), xytext=(3.35, 21.28), fontsize=11.5, arrowprops=arrow)
ax.annotate("关SSIM", (nossim_e["min"], nossim_e["psnr"]), xytext=(5.4, 21.6), fontsize=11.5, arrowprops=arrow)
ax.annotate("3000迭代", (t3k_e["min"], t3k_e["psnr"]), xytext=(2.2, 19.55), fontsize=11.5)
ax.annotate("fast3k 极速配置", (fast3k_e["min"], fast3k_e["psnr"]), xytext=(0.15, 20.1), fontsize=11.5)
ax.set_xlabel("训练时间 (min)  ← 越快", fontsize=13)
ax.set_ylabel("psnr3d (dB)  ↑ 越好", fontsize=13)
ax.tick_params(labelsize=11.5)
ax.grid(alpha=0.35, linestyle="--")
ax.set_title("速度-质量权衡全景（今晚全部实测实验）", fontsize=15, fontweight="bold")
ax.set_xlim(0, max(t for t, p, c, m in pts) * 1.14)
ax.set_ylim(min(p for t, p, c, m in pts) - 0.7, max(p for t, p, c, m in pts) + 0.7)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "chart_pareto.png"), dpi=160)
plt.close(fig)
print("saved chart_pareto.png")
print("ALL CHARTS DONE")
