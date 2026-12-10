# -*- coding: utf-8 -*-
"""PPT 程序化 QA：检查文本框越界、形状重叠（文本类）、缺失备注。"""
from pptx import Presentation
from pptx.util import Emu
import os

HERE = os.path.dirname(os.path.abspath(__file__))
prs = Presentation(os.path.join(HERE, "加速研究组会汇报.pptx"))
SW, SH = prs.slide_width, prs.slide_height
EMU_IN = 914400.0


def boxes(slide, idx):
    out = []
    for sp in slide.shapes:
        if sp.left is None:
            continue
        r = {"id": sp.shape_id, "name": sp.name, "x": sp.left, "y": sp.top,
             "w": sp.width or 0, "h": sp.height or 0, "text": ""}
        if sp.has_text_frame:
            r["text"] = sp.text_frame.text[:40].replace("\n", "|")
        out.append(r)
    return out


problems = []
for i, slide in enumerate(prs.slides, 1):
    bs = boxes(slide, i)
    for b in bs:
        # 越界检查（允许 blob 装饰越界：oval 且无文本）
        is_blob = b["name"].startswith("Oval") and not b["text"]
        if not is_blob:
            if b["x"] < 0 or b["y"] < 0 or b["x"] + b["w"] > SW + 9144 or b["y"] + b["h"] > SH + 9144:
                problems.append(f"S{i} 越界: {b['name']} ({b['x']/EMU_IN:.2f},{b['y']/EMU_IN:.2f},"
                                f"{b['w']/EMU_IN:.2f},{b['h']/EMU_IN:.2f}) text={b['text'][:20]}")
    # 文本框重叠检查
    tboxes = [b for b in bs if b["text"] and b["w"] > 0 and b["h"] > 0]
    for a_i in range(len(tboxes)):
        for b_i in range(a_i + 1, len(tboxes)):
            a, b = tboxes[a_i], tboxes[b_i]
            ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
            oy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
            if ox > 91440 and oy > 91440:  # >0.1in 两个方向都重叠
                problems.append(f"S{i} 重叠: '{a['text'][:18]}' x '{b['text'][:18]}' "
                                f"(重叠 {ox/EMU_IN:.2f}x{oy/EMU_IN:.2f}in)")
    # 备注检查
    if not slide.has_notes_slide or not slide.notes_slide.notes_text_frame.text.strip():
        problems.append(f"S{i} 缺少备注")

print(f"slides={len(prs.slides._sldIdLst)}  problems={len(problems)}")
for p in problems:
    print(" -", p)
