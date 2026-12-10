# -*- coding: utf-8 -*-
"""Plot per-phase training timing from phase_timing.csv.

Outputs (next to the CSV):
  1. timing_gpu_trend.png      GPU ms/iter per phase over iterations
  2. timing_wall_trend.png     Wall ms/iter per phase over iterations
  3. timing_share_stack.png    GPU time share stacked area over iterations
  4. timing_avg_pie.png         Average GPU time share over the whole run
"""
import csv
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ---- Chinese font ----
for fname in ["msyh.ttc", "simhei.ttf", "Deng.ttf"]:
    fp = os.path.join(r"C:\Windows\Fonts", fname)
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=fp).get_name()]
        break
plt.rcParams["axes.unicode_minus"] = False

CSV_PATH = r"D:\r2_gaussian\output\timing_full\phase_timing.csv"
OUT_DIR = os.path.dirname(CSV_PATH)

# Phase order / display labels / professional palette
PHASES = ["render", "loss", "query_tv", "backward", "densify", "optimizer"]
LABELS = {
    "render": "render 前向",
    "loss": "loss 损失",
    "query_tv": "query_tv 体素化+TV",
    "backward": "backward 反向",
    "densify": "densify 致密化",
    "optimizer": "optimizer 优化器",
}
COLORS = {
    "render": "#4C78A8",
    "loss": "#F58518",
    "query_tv": "#54A24B",
    "backward": "#E45756",
    "densify": "#72B7B2",
    "optimizer": "#B279A2",
}

# ---- Parse CSV ----
# data[phase] = {"iter": [...], "wall": [...], "gpu": [...]}
data = {p: {"iter": [], "wall": [], "gpu": []} for p in PHASES}
with open(CSV_PATH, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        phase = row["phase"]
        if phase not in PHASES:
            continue  # eval phase handled separately / excluded from training trend
        it = int(row["window_end_iteration"])
        data[phase]["iter"].append(it)
        data[phase]["wall"].append(float(row["wall_ms_per_iter"]))
        data[phase]["gpu"].append(float(row["gpu_ms_per_iter"]))

# Align to common iteration axis (same 50-step windows for all phases)
iters = np.array(sorted({v for p in PHASES for v in data[p]["iter"]}))


def series(phase, key):
    d = data[phase]
    order = np.argsort(d["iter"])
    return np.array(d["iter"])[order], np.array(d[key])[order]


# ---- Fig 1: GPU ms/iter trend ----
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
for p in PHASES:
    it, g = series(p, "gpu")
    ax.plot(it, g, marker="o", ms=3, lw=1.8, color=COLORS[p], label=LABELS[p])
ax.set_xlabel("迭代轮次 (iteration)")
ax.set_ylabel("GPU 耗时 (ms/iter)")
ax.set_title("各阶段 GPU 耗时随训练轮次变化")
ax.grid(True, ls="--", alpha=0.4)
ax.legend(ncol=2, fontsize=9, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "timing_gpu_trend.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 2: wall ms/iter trend ----
fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
for p in PHASES:
    it, w = series(p, "wall")
    ax.plot(it, w, marker="s", ms=3, lw=1.8, color=COLORS[p], label=LABELS[p])
ax.set_xlabel("迭代轮次 (iteration)")
ax.set_ylabel("Wall 墙钟耗时 (ms/iter)")
ax.set_title("各阶段墙钟耗时随训练轮次变化")
ax.grid(True, ls="--", alpha=0.4)
ax.legend(ncol=2, fontsize=9, framealpha=0.9)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "timing_wall_trend.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 3: stacked GPU share area ----
gpu_matrix = np.vstack([np.interp(iters, *series(p, "gpu")) for p in PHASES])
gpu_matrix = np.nan_to_num(gpu_matrix, nan=0.0)
share = gpu_matrix / gpu_matrix.sum(axis=0, keepdims=True) * 100.0

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
ax.stackplot(iters, share, labels=[LABELS[p] for p in PHASES],
             colors=[COLORS[p] for p in PHASES], alpha=0.88)
ax.set_xlabel("迭代轮次 (iteration)")
ax.set_ylabel("GPU 时间占比 (%)")
ax.set_title("各阶段 GPU 时间占比堆叠（训练迭代阶段）")
ax.set_ylim(0, 100)
ax.legend(ncol=2, fontsize=9, loc="upper left", framealpha=0.9)
ax.grid(True, ls="--", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "timing_share_stack.png"), bbox_inches="tight")
plt.close(fig)

# ---- Fig 4: average GPU share pie ----
avg_gpu = gpu_matrix.mean(axis=1)
avg_share = avg_gpu / avg_gpu.sum() * 100.0

fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
wedges, texts, autotexts = ax.pie(
    avg_share,
    labels=[LABELS[p] for p in PHASES],
    colors=[COLORS[p] for p in PHASES],
    autopct=lambda x: f"{x:.1f}%",
    startangle=90,
    counterclock=False,
    wedgeprops=dict(edgecolor="white", linewidth=1.2),
    textprops=dict(fontsize=10),
)
for t in autotexts:
    t.set_color("white")
    t.set_fontsize(9)
ax.set_title("全程平均 GPU 时间占比（训练迭代阶段）")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "timing_avg_pie.png"), bbox_inches="tight")
plt.close(fig)

# ---- Console summary: average per phase ----
print("Average GPU ms/iter and share over the run:")
for p, g, s in zip(PHASES, avg_gpu, avg_share):
    print(f"  {LABELS[p]:<22} {g:6.2f} ms/iter   {s:5.1f}%")
print("\nFigures saved to:", OUT_DIR)
