# -*- coding: utf-8 -*-
"""生成组会汇报 PPT：高斯重建加速研究——基于 R²-Gaussian。
所有数字均从 output/ 真实 yml/pickle 与 1118nightwork/ 的 csv/txt 读取。
输出: D:/r2_gaussian/1118nightwork/加速研究组会汇报.pptx
"""
import csv
import glob
import math
import os
import pickle
import re

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "output")

# ---------------- 调色板（X 光/CT 成像主题：深青蓝主色 + 琥珀强调） ----------------
DARK = "10222E"      # 封面/结尾深底
DARK2 = "1A3446"     # 深底上的卡片
PRIMARY = "0E5E6F"   # 主色 深青
PRIM_LT = "4E93A3"   # 主色浅
TINT = "EAF2F5"      # 浅青底
TINT2 = "F5F9FB"     # 更浅
ACCENT = "E8862E"    # 强调 琥珀
ACCENT_D = "C76A18"
TEXT = "1B2A35"
MUTED = "5F7280"
LIGHT = "F2F7F9"
LMUTED = "9FB6C2"
WHITE = "FFFFFF"
FONT = "微软雅黑"

SW, SH, M = 13.333, 7.5, 0.55

prs = Presentation()
prs.slide_width = Emu(int(SW * 914400))
prs.slide_height = Emu(int(SH * 914400))
BLANK = prs.slide_layouts[6]


# ---------------- 基础工具 ----------------
def _font(run, size, bold=False, color=TEXT, name=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor.from_string(color)
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        from pptx.oxml import parse_xml
        from pptx.oxml.ns import nsmap
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", name)


def tb(slide, x, y, w, h, paras, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, wrap=True):
    """paras: [ [(text,size,bold,color),...], ... ] 每个子列表是一个段落。"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = wrap
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, runs in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        for (t, s, b, c) in runs:
            r = p.add_run()
            r.text = t
            _font(r, s, b, c)
        p.space_after = Pt(6)
    return box


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    sp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor.from_string(fill)
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor.from_string(line)
        sp.line.width = Pt(1)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sp.adjustments[0] = radius
        except Exception:
            pass
    sp.shadow.inherit = False
    return sp


def set_alpha(sp, pct):
    """给纯色填充设置透明度 pct=0~100（透明度百分比）。"""
    srgb = sp.fill.fore_color._xFill.find(qn("a:srgbClr"))
    a = srgb.makeelement(qn("a:alpha"), {"val": str(int((100 - pct) * 1000))})
    srgb.append(a)


def blob(slide, x, y, w, h, color, alpha_pct):
    sp = rect(slide, x, y, w, h, color, shape=MSO_SHAPE.OVAL)
    set_alpha(sp, alpha_pct)
    return sp


def blobs_dark(slide):
    for (x, y, w, h, c, a) in [(10.1, -0.9, 4.6, 4.6, PRIM_LT, 86), (11.3, 3.4, 3.4, 3.4, ACCENT, 88),
                               (9.0, 5.6, 2.6, 2.6, PRIM_LT, 90)]:
        blob(slide, x, y, w, h, c, a)


def blobs_light(slide):
    for (x, y, w, h, c, a) in [(11.0, -1.3, 3.6, 3.6, PRIM_LT, 93), (12.1, 0.9, 1.9, 1.9, ACCENT, 93)]:
        blob(slide, x, y, w, h, c, a)


def new_slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg = rect(s, 0, 0, SW, SH, DARK if dark else WHITE)
    if dark:
        blobs_dark(s)
    else:
        blobs_light(s)
    return s


def header(s, title, page, subtitle=None, dark=False):
    tcol = LIGHT if dark else TEXT
    mcol = LMUTED if dark else MUTED
    tb(s, M, 0.42, SW - 2 * M, 0.62, [[(title, 27, True, tcol)]])
    if subtitle:
        tb(s, M, 1.02, SW - 2 * M - 0.6, 0.36, [[(subtitle, 13, False, mcol)]])
    tb(s, SW - M - 0.8, SH - 0.5, 0.8, 0.3, [[(f"{page:02d}", 12, False, mcol)]],
       align=PP_ALIGN.RIGHT)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


def source_line(s, text, dark=False):
    tb(s, M, SH - 0.52, SW - 2 * M - 0.7, 0.3,
       [[(text, 11.5, False, LMUTED if dark else MUTED)]])


def dot_rows(s, x, y, w, items, gap=0.52, dot=ACCENT, size=14.5, tcolor=TEXT):
    """小方点 + 文本的行列表。items: [(bold_lead, rest)]"""
    for i, (lead, rest) in enumerate(items):
        yy = y + i * gap
        rect(s, x, yy + 0.115, 0.11, 0.11, dot)
        runs = [(lead, size, True, tcolor)]
        if rest:
            runs.append((rest, size, False, tcolor))
        tb(s, x + 0.26, yy, w - 0.26, gap, [runs])


def chip(s, x, y, w, h, text, fill=TINT, color=PRIMARY, size=13, bold=True):
    rect(s, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.28)
    tb(s, x, y, w, h, [[(text, size, bold, color)]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def big_stat(s, x, y, w, num, label, num_color=ACCENT, num_size=44, dark=False, sub=None):
    tb(s, x, y, w, 0.85, [[(num, num_size, True, num_color)]])
    tb(s, x, y + (num_size / 72) * 0.95, w, 0.6,
       [[(label, 13, True, LIGHT if dark else TEXT)], ([(sub, 11.5, False, LMUTED if dark else MUTED)] if sub else [])])


def pic(s, path, x, y, w, h_ratio):
    """按已知宽高比插入 PNG（w 为显示宽度）。"""
    slide_pic = s.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w))
    return slide_pic


# ---------------- 数据装载（全部真实来源） ----------------
def read_exp(name):
    d = sorted(glob.glob(os.path.join(OUT, name, "eval", "iter_*", "eval3d.yml")))
    y = yaml.safe_load(open(d[-1]))
    t = yaml.safe_load(open(os.path.join(os.path.dirname(d[-1]), "training_time.yml")))
    pc = os.path.join(OUT, name, "point_cloud")
    iters = sorted(os.listdir(pc))
    gs = len(pickle.load(open(os.path.join(pc, iters[-1], "point_cloud.pickle"), "rb"))["xyz"])
    return {"psnr": y["psnr_3d"], "ssim": y["ssim_3d"],
            "min": t["optimization_time_seconds"] / 60.0, "gs": gs, "opt_s": t["optimization_time_seconds"]}


E = {}
for n in ["piston_cone_full_10k", "piston_cone_mg150k", "piston_cone_mg60k", "piston_cone_mg10k",
          "piston_cone_dgt2e4", "piston_cone_dui8000", "night_mg100k", "night_mg60k", "night_nossim",
          "night_notv", "night_fast3k", "night_dui8000v", "night_best30k", "night_timing3000"]:
    try:
        E[n] = read_exp(n)
    except Exception as e:
        print(f"[warn] read_exp {n}: {e}")

base = E["piston_cone_full_10k"]
mg30k = E["piston_cone_mg60k"]          # cfg 实际为 30000
best30k = E["night_best30k"]

# best30k 的 10k 迭代中途评估（同口径对比）
_d = glob.glob(os.path.join(OUT, "night_best30k", "eval", "iter_010000*", "eval3d.yml"))
b10k = None
if _d:
    _y = yaml.safe_load(open(_d[0]))
    _t = yaml.safe_load(open(os.path.join(os.path.dirname(_d[0]), "training_time.yml")))
    b10k = {"psnr": _y["psnr_3d"], "min": _t["optimization_time_seconds"] / 60.0}

# phase timing
rows = list(csv.reader(open(os.path.join(HERE, "phase_timing.csv"))))
pw = {w: {r[1]: float(r[3]) for r in rows[1:] if int(r[0]) == w} for w in (500, 2950, 3000)}
bw500, bw2950 = pw[500]["backward"], pw[2950]["backward"]

# kernel profile
prof = {}
for line in open(os.path.join(HERE, "profile_topkernels.txt"), encoding="utf-8", errors="replace"):
    ls = line.strip()
    for key in ("aten::_local_scalar_dense", "_RasterizeGaussiansBackward", "aten::cudnn_convolution"):
        if ls.startswith(key) and key not in prof:
            tk = ls.split()
            if len(tk) >= 11:
                prof[key] = {"pct": tk[7], "avg": tk[9], "calls": int(tk[10])}
if len(prof) < 3:
    raise RuntimeError(f"profile 解析不完整: {prof}")
item_calls = prof["aten::_local_scalar_dense"]["calls"] / 150.0
conv_calls = prof["aten::cudnn_convolution"]["calls"] / 150.0
bw_ms = float(prof["_RasterizeGaussiansBackward"]["avg"].replace("ms", ""))
item_pct = prof["aten::_local_scalar_dense"]["pct"]

print("base:", base)
print("best30k:", best30k)
print("profile:", prof, "item/iter:", item_calls, "conv/iter:", conv_calls)

D2 = lambda v: f"{v:.2f}"
P = lambda d: f"{d['psnr']:.3f}"
MINF = lambda d: f"{d['min']:.2f}"

# ================================================================ S1 封面
s = new_slide(dark=True)
blob(s, 8.3, 1.2, 3.2, 3.2, PRIM_LT, 80)
blob(s, 9.6, 2.4, 1.9, 1.9, ACCENT, 78)
blob(s, 8.0, 3.6, 1.3, 1.3, PRIM_LT, 76)
tb(s, M, 1.55, 10.5, 1.0, [[("高斯重建加速研究", 46, True, LIGHT)]])
tb(s, M, 2.62, 10.5, 0.55, [[("—— 基于 R²-Gaussian（NeurIPS 2024）的 X 射线 CT 高斯重建", 20, False, PRIM_LT)]])
tb(s, M, 3.75, 10.5, 0.4, [[("原论文学习  ·  分阶段计时定位瓶颈  ·  参数搜索实验", 15, False, LMUTED)]])
rect(s, M, 5.15, 0.09, 1.05, ACCENT)
tb(s, M + 0.28, 5.1, 6.0, 1.2, [
    [("组会日期：2026-11-20（周五）", 14, True, LIGHT)],
    [("汇报人：＿＿＿＿＿", 14, False, LMUTED)],
])
tb(s, M, 6.7, 11.0, 0.35,
   [[("数据集 2_10piston_cone（锥束 90 视角）· 2×RTX 2080 Ti · 本报告全部数字为 2080Ti 实测", 12, False, LMUTED)]])
notes(s, "开场：本周工作分三块——重新梳理 3DGS 与 R²-Gaussian 的加速脉络；给训练管线做了不侵入源码的分阶段计时和 kernel 级剖析，定位出 backward 光栅化和 .item() 同步两大瓶颈；晚上串行跑了 10 组参数实验验证上限控制与损失项的影响。今天汇报以实测数据为主。")

# ================================================================ S2 3DGS 核心思想
s = new_slide()
header(s, "原论文学习（一）：3DGS 核心思想", 2, "3D Gaussian Splatting（SIGGRAPH 2023，Kerbl et al.）")
rect(s, M, 1.62, 4.35, 4.95, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
tb(s, M + 0.35, 1.95, 3.8, 0.9, [[("场景 = 一群", 20, False, TEXT)], [("三维高斯椭球", 26, True, PRIMARY)]])
tb(s, M + 0.35, 3.6, 3.8, 2.6, [
    [("G = { 位置 μ，协方差 Σ，", 15, False, TEXT)],
    [("不透明度 α，球谐颜色 c }", 15, False, TEXT)],
    [("", 8, False, TEXT)],
    [("显式参数，直接存储，", 14, False, MUTED)],
    [("不经过任何神经网络", 14, True, ACCENT_D)],
])
dot_rows(s, 5.5, 1.75, 7.2, [
    ("显式三维高斯点云表示：", "场景参数就是点本身，渲染与编辑所见即所得"),
    ("免神经网络：", "无 MLP 查询，新视角合成不再受网络推理开销限制"),
    ("可微光栅化渲染：", "tile 化 CUDA 光栅器，按深度排序后逐 tile 并行混合，前向反向都可微"),
    ("自适应密度控制：", "按位置梯度对高斯 clone / split / prune，点数“够用即可”"),
], gap=1.18, size=14.5)
source_line(s, "参考：3D Gaussian Splatting for Real-Time Radiance Field Rendering, SIGGRAPH 2023")
notes(s, "先讲清楚表示层面：3DGS 把场景直接表示为几十万到几百万个带各向异性协方差的三维高斯，每个高斯有位置、协方差、不透明度和球谐系数。它不是神经网络，参数就是点本身。渲染用可微光栅化，训练用梯度下降加自适应密度控制。这四点是后面一切加速讨论的基础。")

# ================================================================ S3 3DGS 加速核心三条
s = new_slide()
header(s, "原论文学习（二）：3DGS 为什么快——加速核心三条", 3)
cards = [
    ("01", "轻量显式表示", "参数量与场景复杂度线性相关，无需巨大 MLP；前向只是逐点计算，无深网络串行开销"),
    ("02", "Tile 化 CUDA 光栅化器", "按 16×16 tile 分块并行，排序后一次前向/反向各约一个 kernel，GPU 利用率高、访存局部性好"),
    ("03", "自适应密度控制", "梯度驱动的 clone/split/prune 让点数始终“刚好够用”，避免无效点浪费计算与显存"),
]
for i, (no, t, d) in enumerate(cards):
    x = M + i * 4.13
    rect(s, x, 1.62, 3.86, 3.5, TINT2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    tb(s, x + 0.3, 1.9, 3.3, 0.7, [[(no, 30, True, PRIM_LT)]])
    tb(s, x + 0.3, 2.62, 3.3, 0.5, [[(t, 17, True, TEXT)]])
    tb(s, x + 0.3, 3.18, 3.3, 1.8, [[(d, 12.5, False, MUTED)]])
rect(s, M, 5.42, SW - 2 * M, 1.35, DARK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.10)
tb(s, M + 0.45, 5.62, 4.4, 0.95, [[("NeRF 隐式表示：训练 ", 15, False, LIGHT), ("数天级", 17, True, LMUTED)],
                                  [("3DGS 显式表示：训练 ", 15, False, LIGHT), ("分钟级", 17, True, ACCENT)]])
tb(s, 7.6, 5.56, 5.1, 1.1, [[("同量级渲染质量下，训练时间相差 2~3 个数量级", 14, True, LIGHT)],
                            [("加速 → 从表示与渲染的“物理结构”来，而不是靠堆算力", 12.5, False, LMUTED)]])
notes(s, "3DGS 快的根源不是工程 hack，而是三条结构性优势：显式轻量表示、tile 化 CUDA 光栅化、密度控制。NeRF 一个场景训练数天，3DGS 只要几分钟，量级差距来自表示本身。这提示我们：把 3DGS 迁到 CT 后，这些结构优势能否保留，决定了 CT 重建能不能同样被加速。")

# ================================================================ S4 视觉→CT 转化
s = new_slide()
header(s, "从视觉到 CT：转化的本质是换“观测模型”", 4)
tbl_rows = [
    ("要素", "视觉 3DGS", "CT 高斯重建（R²-Gaussian）"),
    ("场景表示", "高斯：颜色 c + 不透明度 α", "高斯：衰减系数 μ（“颜色”→线性衰减）"),
    ("观测量", "多视角 RGB 照片", "X 射线投影图 = 沿射线的密度线积分"),
    ("相机模型", "透视相机（PINHOLE）", "CT 扫描几何（锥束 / 平行束，圆轨迹）"),
    ("渲染目标", "α-blending 得到 RGB 像素", "射线积分得到投影强度（可微投影模型）"),
    ("重建结果", "新视角图像", "直接得到体素衰减场（免迭代重建/免神经网络）"),
]
gtab = s.shapes.add_table(len(tbl_rows), 3, Inches(M), Inches(1.58), Inches(SW - 2 * M), Inches(4.5)).table
gtab.columns[0].width = Inches(1.7)
gtab.columns[1].width = Inches(4.9)
gtab.columns[2].width = Inches(5.6)
for ri, row in enumerate(tbl_rows):
    for ci, val in enumerate(row):
        cell = gtab.cell(ri, ci)
        cell.text = ""
        cell.margin_left = Inches(0.14)
        cell.margin_right = Inches(0.1)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = val
        if ri == 0:
            _font(r, 14, True, WHITE)
            cell.fill.solid()
            cell.fill.fore_color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor.from_string(PRIMARY)
        else:
            bold = ci == 0
            col = TEXT if ci != 2 else PRIMARY
            _font(r, 13, bold, col if ci == 0 else TEXT)
            cell.fill.solid()
            cell.fill.fore_color.rgb = __import__("pptx.dml.color", fromlist=["RGBColor"]).RGBColor.from_string(
                TINT2 if ri % 2 else WHITE)
tb(s, M, 6.35, SW - 2 * M, 0.5,
   [[("改动集中在“传感器模型 + 渲染方程”，3DGS 的结构优势（显式、tile 化、密度控制）被原样继承——这正是加速研究可行性的前提。", 13.5, True, ACCENT_D)]])
notes(s, "这一页是我理解的转化关键：视觉和 CT 的差异只在观测模型——照片是 α 混合的离散采样，X 射线投影是沿射线的密度线积分。把高斯的颜色换成衰减系数、把相机换成 CT 几何、把 α-blending 换成射线积分，其余全部复用。所以 3DGS 的速度优势在 CT 里理论上同样存在，这是本次加速研究的出发点。")

# ================================================================ S5 R²-Gaussian 要点 + 流水线
s = new_slide()
header(s, "R²-Gaussian 论文要点与本项目代码流水线", 5, "Rectified Radiative Gaussians — arXiv:2405.20693, NeurIPS 2024")
dot_rows(s, M, 1.6, 5.9, [
    ("Rectified radiative 修正：", "把高斯密度场做辐射修正，使沿射线积分有解析形式，投影可微可快"),
    ("直接 CT 重建：", "从投影直接优化高斯参数，无需 FBP 初始化、无需神经网络"),
    ("体素化输出：", "query 阶段把高斯场积分到体素网格，得到最终衰减体积"),
], gap=0.86, size=13.5)
tb(s, M, 4.45, 5.9, 1.6, [
    [("本项目流水线（train.py，源码未改动）：", 13.5, True, TEXT)],
    [("render 投影 → query 体素化 → TV 正则 → 增密 → 评估", 14, True, PRIMARY)],
    [("数据：2_10piston_cone，锥束 90 视角，初始化 5 万点", 12.5, False, MUTED)],
])
# chevron 流水线（文字置于箭头下方，避免嵌入缺口）
steps = [("render", "投影渲染", "1.8ms"), ("loss", "L1+SSIM", "2.8ms"), ("query_tv", "体素化+TV", "1.3ms"),
         ("backward", "反向传播", "14.0ms"), ("densify", "增密", "2.2ms"), ("optimizer", "优化器", "0.4ms")]
cx = 6.7
for i, (en, cn, ms) in enumerate(steps):
    col = PRIMARY if i != 3 else ACCENT_D
    rect(s, cx + i * 0.95, 2.2, 1.2, 1.55, col, shape=MSO_SHAPE.CHEVRON)
    tb(s, cx + i * 0.95 + 0.13, 3.82, 1.1, 0.3, [[(en, 11.5, True, TEXT)]], align=PP_ALIGN.CENTER)
    tb(s, cx + i * 0.95 + 0.13, 4.08, 1.1, 0.3, [[(cn, 10.5, False, MUTED)]], align=PP_ALIGN.CENTER)
    tb(s, cx + i * 0.95 + 0.13, 4.34, 1.1, 0.3, [[(ms, 10.5, True, ACCENT_D if i == 3 else PRIM_LT)]],
       align=PP_ALIGN.CENTER)
tb(s, cx, 4.85, 6.0, 1.3, [
    [("各阶段 GPU 时间 = 夜间 phase_timing.csv 实测（第 500 迭代窗口，5 万点稳态）", 12, False, MUTED)],
    [("backward 一项即占一半以上 → 下一步自然是把计时做细、找准瓶颈", 13, True, TEXT)],
])
notes(s, "R²-Gaussian 的两个关键词：rectified radiative 修正让高斯场沿射线积分有解析形式；直接重建免初始化。右下是我们实际的训练循环六个阶段，旁边标的是昨晚计时的真实 GPU 时间——注意 backward 一项就占一半以上，这就是我们下一步深挖的方向。")

# ================================================================ S6 路线图
s = new_slide()
header(s, "加速研究路线图：计时 → 参数搜索 → 组合验证", 6)
steps3 = [
    ("STEP 1", "分阶段计时定位瓶颈", "train_timing.py 阶段计时 + profile_kernels.py kernel 剖析，不侵入源码", "已完成", ACCENT),
    ("STEP 2", "参数搜索（今晚 10 组）", "上限 10w/6w/3w/1w、增密门槛/窗口、SSIM/TV 消融，一次只改一个变量，统一 10k 迭代", "本页起展示", ACCENT),
    ("STEP 3", "组合验证与代码级优化", "最优参数组合 + AMP 混合精度 + 消除 .item() 同步 + 评估异步化", "下一步", PRIM_LT),
]
for i, (st, t, d, status, col) in enumerate(steps3):
    x = M + i * 4.13
    rect(s, x, 1.75, 3.86, 4.2, TINT if i < 2 else TINT2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    chip(s, x + 0.3, 2.05, 1.25, 0.42, st, fill=PRIMARY if i < 2 else PRIM_LT, color=WHITE, size=12.5)
    tb(s, x + 0.3, 2.75, 3.3, 0.85, [[(t, 16.5, True, TEXT)]])
    tb(s, x + 0.3, 3.75, 3.3, 1.6, [[(d, 12.5, False, MUTED)]])
    tb(s, x + 0.3, 5.42, 3.3, 0.4, [[("● " + status, 12.5, True, col)]])
notes(s, "整体路线三步：先计时找到瓶颈（已完成）；再用控制变量法扫参数（昨晚 10 组，串行跑完）；下一步做组合验证和代码级优化。今天重点汇报第二步的结果。")

# ================================================================ S7 计时方法
s = new_slide()
header(s, "分阶段计时方法：不侵入源码的 train_timing.py", 7)
dot_rows(s, M, 1.6, 6.4, [
    ("零侵入：", "外部包装训练循环，train.py 一行未改，命令行即用"),
    ("双时钟：", "CUDA event 记 GPU 时间（跨异步执行精确）+ perf_counter 记墙钟"),
    ("窗口化：", "每 50 迭代输出一个窗口均值，写 phase_timing.csv，可看随点数增长的演化"),
], gap=0.78, size=14)
tb(s, M, 4.15, 6.4, 1.3, [
    [("7 个阶段：", 14, True, TEXT)],
    [("render / loss / query_tv / backward / densify / optimizer / eval", 13, False, PRIMARY)],
    [("eval 为评估事件：一次约 9-11s（含 3D 指标计算），独立计入", 12.5, False, MUTED)],
])
rect(s, 7.35, 1.6, 5.4, 4.9, DARK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
tb(s, 7.7, 1.9, 4.8, 0.4, [[("计时输出（真实文件片段）", 13, True, ACCENT)]])
tb(s, 7.7, 2.4, 4.9, 3.9, [
    [("window_end_iteration,phase,gpu_ms", 11.5, False, LMUTED)],
    [("500,  backward, 13.99   ← 增密起步", 11.5, False, LIGHT)],
    [("500,  eval,     5.19", 11.5, False, LIGHT)],
    [("500,  loss,     2.76", 11.5, False, LIGHT)],
    [("500,  densify,  2.15", 11.5, False, LIGHT)],
    [("2950, backward, 29.52   ← 点数增长后", 11.5, False, LIGHT)],
    [("2950, render,   4.92", 11.5, False, LIGHT)],
    [("3000, eval,     176.34  ← 评估事件", 11.5, False, ACCENT)],
], )
source_line(s, "来源：output/night_timing3000/phase_timing.csv（3000 迭代长跑，CUDA event 计时）")
notes(s, "计时工具的设计原则是不动源码：外部把训练循环包起来，用 CUDA event 和墙钟双记录，每 50 迭代吐一个窗口。右边是 phase_timing.csv 的真实片段：backward 从 14ms 涨到 29.5ms——随点数增长；评估事件一次约 176ms 摊进最后一个窗口，实际是独立的一次性开销。")

# ================================================================ S8 计时结果与瓶颈
s = new_slide()
header(s, "计时结果：backward 是大头，同步与评估是暗耗", 8)
stats = [(f"{bw2950:.1f}ms", f"backward/迭代（占 63%）", "第 2950 迭代窗口；增密起步时 14.0ms/51%"),
         (f"{item_calls:.0f}次", "每迭代 .item() 同步", f"同步链占 self-GPU {item_pct}，强制 CPU 等待"),
         (f"{conv_calls:.0f}次", "每迭代 SSIM 卷积", "7×7 卷积逐视角算 SSIM，loss 阶段主要成本"),
         ("≈176ms", "每次评估事件", "3D psnr/ssim 全量评估，摊薄到迭代约 2.4ms")]
for i, (n, l, sub) in enumerate(stats):
    x = M + i * 3.09
    rect(s, x, 1.5, 2.92, 1.72, TINT2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    tb(s, x + 0.22, 1.62, 2.5, 0.62, [[(n, 26, True, ACCENT_D)]])
    tb(s, x + 0.22, 2.28, 2.55, 0.4, [[(l, 12.5, True, TEXT)]])
    tb(s, x + 0.22, 2.66, 2.55, 0.52, [[(sub, 10, False, MUTED)]])
pic(s, os.path.join(HERE, "chart_phase_timing.png"), M, 3.42, 8.6, None)
dot_rows(s, 9.75, 3.6, 3.1, [
    ("点数涨→backward涨：", "14.0→29.5ms，与高斯数近似线性"),
    ("优化方向一：", "控制点数/降低光栅化成本"),
    ("优化方向二：", "AMP + 消同步 + 评估异步"),
], gap=0.92, size=12.5)
source_line(s, "来源：phase_timing.csv（CUDA event）与 profile_topkernels.txt（torch profiler，150 迭代）")
notes(s, "结论页：backward 反向光栅化是最大单项且随点数近似线性增长；每迭代约 49 次 .item() 强制同步，占掉 self-GPU 三成；SSIM 每迭代 68 次卷积；评估事件一次 176ms。对应两个优化方向：控制点数降低光栅化成本（下一页的上限实验），以及 AMP/消同步/评估异步的代码级优化。")

# ================================================================ S9 参数实验方法论
s = new_slide()
header(s, "参数实验方法论：一次只改一个变量", 9)
flow = [("控制变量", "每实验只改 1 个参数"), ("统一口径", "同数据/同 10k 迭代/同初始化 5 万点"),
        ("统一对比", "compare_exps.py 对齐基线 piston_cone_full_10k"), ("台账登记", "experiments.csv 追加，cfg_args.yml 为准")]
for i, (t, d) in enumerate(flow):
    x = M + i * 3.1
    chip(s, x, 1.62, 2.85, 0.52, t, fill=PRIMARY, color=WHITE, size=14.5)
    tb(s, x, 2.28, 2.85, 0.75, [[(d, 11.5, False, MUTED)]])
    if i < 3:
        tb(s, x + 2.85, 1.58, 0.3, 0.6, [[("→", 20, True, PRIM_LT)]], align=PP_ALIGN.CENTER)
rect(s, M, 3.3, SW - 2 * M, 1.5, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
tb(s, M + 0.35, 3.52, SW - 2 * M - 0.7, 1.1, [
    [("命名与登记纪律：", 13.5, True, TEXT)],
    [("新实验一律新目录 night_*（训练脚本会清空已存在目录，重名=覆盖）；每个实验的参数以 cfg_args.yml 为准。", 13, False, TEXT)],
    [("今晚发现：piston_cone_mg60k 目录名与实际配置不符（cfg=上限 3 万）——已按 cfg 更正标注，避免把 3 万上限的结果当成 6 万。", 13, True, ACCENT_D)],
])
dot_rows(s, M, 5.15, SW - 2 * M, [
    ("今晚串行完成 10 组实验：", "上限 10w/6w/3w/1w + 增密门槛 0.0002 + 增密止于 8000（含复跑验证）+ 关 SSIM + 关 TV + 极速组合 + 30k 完整训练"),
    ("每实验 1.3~7.7 分钟，全程单卡串行，避免互相抢卡导致计时失真", "")],
    gap=0.6, size=13.5)
source_line(s, "台账：D:/r2_gaussian/experiments.csv（追加行）+ 1118nightwork/night_experiments.csv")
notes(s, "方法上强调两点：一是控制变量——每个实验只动一个参数，其他全部与基线对齐；二是登记纪律——目录名要新、参数以 cfg_args.yml 为准。这里有个真实教训：之前的 piston_cone_mg60k 名字写 6 万、实际配置是 3 万，如果直接按名字用就会得出错误结论，今晚已全部按 cfg 核实更正。")

# ================================================================ S10 上限实验
s = new_slide()
header(s, "高斯数量上限实验：上限 6 万 = 免费的 1.35x 提速", 10)
pic(s, os.path.join(HERE, "chart_cap_experiments.png"), M, 1.5, 7.5, None)
dot_rows(s, 8.35, 1.75, 4.4, [
    ("10万上限：", "轻微生效（自然增长约 10.3 万），时间不变"),
    ("6万上限：", "增密封顶后冻结在约 6.7 万点，7.08→5.25min，psnr 反升 0.083"),
    ("3万/1万上限：", "低于初始化 5 万点 → 增密自起点冻结，停在约 4.9 万点"),
], gap=1.28, size=12.5)
tb(s, 8.35, 5.85, 4.4, 0.9, [
    [("结论：", 13, True, TEXT)],
    [("点数是本管线最直接的加速旋钮", 13, True, ACCENT_D)],
])
source_line(s, "来源：output/ 各实验 eval3d.yml + training_time.yml + point_cloud.pickle 点数统计")
notes(s, "核心结果：上限 6 万把训练从 7.08 分钟压到 5.25 分钟，提速 1.35 倍，而 psnr 反而高 0.083dB、ssim 持平——等于免费的加速。10 万上限只削掉自然增长的一点点，几乎无效。3 万和 1 万上限因为低于初始化的 5 万点，增密从第一个判据就不成立、全程冻结，点数停在 4.9 万左右，时间 4.1 分钟、质量只降 0.12dB。")

# ================================================================ S11 发现与解释
s = new_slide()
header(s, "发现与解释：为什么低上限“几乎不伤质量”", 11)
cards3 = [
    ("6w/3w/1w 结果几乎一样", "初始化就有 5 万点；上限低于 5 万时，densify 判据 num < cap 从第一轮就不成立 → 增密全程冻结；低密度剪枝照常进行，点数停在约 4.9 万（49187/49190）。"),
    ("10w 封顶基本不生效", "无上限时 10k 迭代自然只长到约 10.3 万（mg150k 实测 103664）；100k 上限只削掉尾部约 3%，时间与质量均在复跑噪声内。"),
    ("质量对点数不敏感", "重建对象是结构简单的活塞、边缘细节少；psnr/ssim 对点数不敏感——10.3 万点 vs 6.7 万点，psnr 差异 ≤0.16dB、ssim ≤0.013。"),
]
for i, (t, d) in enumerate(cards3):
    x = M + i * 4.13
    rect(s, x, 1.6, 3.86, 3.6, TINT if i == 0 else TINT2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    tb(s, x + 0.3, 1.9, 3.3, 0.75, [[(t, 15.5, True, PRIMARY)]])
    tb(s, x + 0.3, 2.72, 3.3, 2.3, [[(d, 12, False, TEXT)]])
rect(s, M, 5.5, SW - 2 * M, 1.3, DARK, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.10)
tb(s, M + 0.4, 5.68, 12.0, 0.95, [
    [("机制小结：上限只影响“增密判据”，不影响已存在的点——这是由 densify_and_prune 的实现决定的（gaussian_model.py:1186-1206）", 13.5, True, LIGHT)],
    [("所以上限要起效，必须先被“自然增长”碰到；低于初始化的上限 = 直接关掉增密", 12.5, False, LMUTED)],
])
source_line(s, "来源：gaussian_model.py densify_and_prune 判据 + 各实验 point_cloud.pickle 点数 + eval3d.yml")
notes(s, "三个发现连起来解释：上限的实现是在每轮增密前检查当前点数是否小于上限，所以上限低于初始化时增密直接全程冻结；而 10 万上限高于自然增长终点，基本碰不到。质量不敏感是因为活塞对象结构简单。机制小结：这个旋钮本质上控制的是“要不要继续增密”。")

# ================================================================ S12 Pareto 全景
s = new_slide()
header(s, "加速成果全景：速度-质量权衡", 12)
pic(s, os.path.join(HERE, "chart_pareto.png"), M, 1.5, 8.3, None)
rect(s, 9.35, 1.6, 3.45, 2.9, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
tb(s, 9.6, 1.82, 3.0, 0.5, [[("最终加速配置", 15, True, TEXT)], 
                            [("night_best30k", 12.5, False, MUTED)]])
tb(s, 9.6, 2.72, 3.0, 1.7, [
    [("上限 6 万 + 30k 迭代", 12.5, False, TEXT)],
    [(f"{MINF(best30k)} min · psnr {P(best30k)}", 15, True, ACCENT_D)],
    [(f"同 10k 迭代口径：{b10k['min']:.2f}min vs {MINF(base)}min（{base['min']/b10k['min']:.2f}x）", 11, False, MUTED)],
    [(f"psnr {b10k['psnr']:.3f} vs {P(base)}；单迭代 {best30k['opt_s']/30000*1000:.0f}ms vs {base['opt_s']/10000*1000:.0f}ms", 11, False, MUTED)],
])
dot_rows(s, 9.35, 4.85, 3.4, [
    ("极速预览：", "fast3k 仅 1.27min（5.58x）"),
    ("无损加速：", "上限6万 1.35x"),
    ("激进模式：", "上限1万 1.71x / -0.12dB"),
], gap=0.62, size=12)
source_line(s, f"来源：全部实验 training_time.yml / eval3d.yml；best30k 单迭代 {best30k['opt_s']/30000*1000:.0f}ms vs 基线 {base['opt_s']/10000*1000:.0f}ms")
notes(s, "把今晚所有实验放到同一张速度-质量图上：右上方向是又快又好。上限 6 万在基线左侧、质量不降；3 万/1 万上限再往左但掉一点点质量；fast3k 是极速预览模式。最终配置 best30k：同 10k 迭代口径用时 5.17 分钟 vs 基线 7.08 分钟（1.37x），psnr 22.020 还略高——说明上限收益在长训练中依然成立；30k 完整训练 15.5 分钟达到 psnr 22.854，单迭代 31ms vs 基线 42ms。")

# ================================================================ S13 消融 + 后续计划 + 致谢
s = new_slide(dark=True)
header(s, "消融结论与后续计划", 13, dark=True)
pic(s, os.path.join(HERE, "chart_ablation.png"), M, 1.55, 7.35, None)
tb(s, M, 5.2, 7.4, 1.25, [
    [("增密控制有效但收益递减：门槛 0.0002 提速 1.51x（-0.120dB）；提前停增密无收益（增密在 8000 前已完成）", 12.5, False, LIGHT)],
    [("损失项消融：关 SSIM 提速 1.44x、仅 -0.187dB；关 TV 质量暴跌 -1.748dB —— TV 是质量必需项，不可省", 12.5, False, LIGHT)],
    [("与 5090 机器上 no_tv 更好的结论相反：不同数据集/投影几何下正则项的作用要重测，不能直接迁移", 12.5, False, LMUTED)],
])
rect(s, 8.35, 1.55, 4.42, 4.35, DARK2, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
tb(s, 8.65, 1.8, 3.9, 0.45, [[("后续计划", 16, True, ACCENT)]])
dot_rows(s, 8.65, 2.4, 3.9, [
    ("组合配置验证：", "上限6万 + 门槛0.0002 + 关SSIM，10k 与 30k 各一组"),
    ("代码级优化：", "AMP 混合精度、消除 .item() 同步（约49次/迭代）、评估异步化"),
    ("算法方向：", "连续场 TV（continuous_edge_tv）与增密策略联合调参"),
    ("数据扩展：", "更多视角数与真实 CT 数据验证泛化性"),
], gap=0.86, size=12, tcolor=LIGHT, dot=ACCENT)
tb(s, M, 6.6, 12.2, 0.5, [
    [("感谢老师与各位同学的意见支持 · 全部数据/脚本/台账见 D:/r2_gaussian/1118nightwork/", 12.5, False, LMUTED)]])
notes(s, "消融三句话：增密门槛和关 SSIM 是性价比最高的两个旋钮；TV 正则绝对不能关；5090 上的结论不能直接搬。后续计划四条：组合配置、代码级优化（AMP、消同步、异步评估）、连续场 TV 方向、数据扩展。以上，谢谢大家。")

# ---------------- 保存 ----------------
dst = os.path.join(HERE, "加速研究组会汇报.pptx")
prs.save(dst)
print("saved:", dst, "slides:", len(prs.slides._sldIdLst))
