#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build six draft diagrams for note 07. The published SVGs contain manual edits.

Layout rules (identical across all six figures):
  * every box is a vertical stack member of one column; boxes in a column share
    the same x and width, and are separated by a fixed gap
  * box height is derived from the wrapped line count, so no dead space
  * body text is left-aligned and wrapped to the inner width, so lines fill it
  * column bottoms are measured, and the feedback loop and bottom band are
    placed below the tallest column, never across a box
"""

import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gen_arch import DARK, GREY, C, PAD, band, box, chip, collabel, page, esc, BROWN, FONT, DEFS

OUT = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parents[3] / "backup" / "generated" / "Unified-Gen"))

TOP = 58
GAP = 8


class Col:
    """One vertical stack of boxes."""

    def __init__(self, x, w):
        self.x, self.w, self.y = x, w, TOP
        self.parts = []
        self.boxes = []
        self.first = None

    def head(self, label):
        self.parts.append(chip(self.x, self.y, self.w, label))
        self.y += 30

    def box(self, title, lines, kind, dash=False, extra=0, gap=GAP):
        b, h = box(self.x, self.y, self.w, title, lines, *C[kind], dash=dash, extra=extra)
        self.parts.append(b)
        self.boxes.append((self.y, h))
        if self.first is None:
            self.first = (self.y, h)
        self.y += h + gap
        return h

    def tail(self, label):
        self.parts.append(chip(self.x, self.y, self.w, label))
        self.y += 24

    @property
    def bottom(self):
        return self.y - GAP


def arrow(x1, y, x2, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    m = "ab" if dash else "ag"
    col = "#b06a3b" if dash else "#5a6570"
    return (f'  <line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{col}" '
            f'stroke-width="1.1"{d} marker-end="url(#{m})"/>')


def vlink(x, y1, y2):
    return (f'  <line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="#5a6570" '
            f'stroke-width="1.1" marker-end="url(#ag)"/>')


def loop(x_from, y_from, x_gutter, x_into, y_into, label, floor=None):
    """Route the feedback path in the gutter so it never crosses a box."""
    mid = max(y_from, y_into, floor or 0) + 26
    o = [f'  <path d="M {x_from} {y_from} L {x_from} {mid} L {x_gutter} {mid} '
         f'L {x_gutter} {y_into} L {x_into} {y_into}" fill="none" stroke="#b06a3b" '
         f'stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>',
         f'  <text x="{(x_from + x_gutter) / 2}" y="{mid - 7}" font-size="7.6" '
         f'text-anchor="middle" fill="{BROWN}">{esc(label)}</text>']
    return "\n".join(o), mid


def layout(n, total=1180, margin=20, gap=24):
    w = (total - 2 * margin - (n - 1) * gap) / n
    return w, [margin + i * (w + gap) for i in range(n)]


def build(fname, title, labels, cols, band_spec=None, loop_spec=None):
    w, xs = layout(len(labels))
    out = [collabel(xs[i], 48, lab) for i, lab in enumerate(labels)]
    for c in cols:
        out.extend(c.parts)

    # horizontal arrows in the gutters, level with the first box of each column
    for i in range(len(cols) - 1):
        fy, fh = cols[i + 1].first
        ay = fy + fh / 2
        out.append(arrow(xs[i] + w + 3, ay, xs[i + 1] - 3))

    bottoms = [c.bottom for c in cols]
    content = max(bottoms)

    if loop_spec:
        i_from, i_to, label = loop_spec
        fy, fh = cols[i_to].first
        lp, mid = loop(xs[i_from] + w / 2, bottoms[i_from], xs[i_to] - 12,
                       xs[i_to] - 1, fy + fh / 2, label, floor=content)
        out.append(lp)
        content = max(content, mid)

    band_y = content + 22
    if band_spec:
        b, bh = band(20, band_y, 1140, band_spec[0], band_spec[1])
        out.append(b)
        h = band_y + bh + 20
    else:
        h = band_y + 10

    open(f"{OUT}/{fname}", "w", encoding="utf-8").write(page(1180, h, title, "\n".join(out)))
    print(f"{fname:16s} h={h:3d}  widths={w:.0f}  cols={[round(b) for b in bottoms]}")
    return h


# ---------------------------------------------------------------- 1 discrete AR
def fig_dar():
    """Inductive skeleton: image -> integers -> one vocabulary -> one causal LM -> softmax -> loop."""
    o = []
    DASH = ' stroke-dasharray="4 3"'
    T = lambda x, y, s, fs=8.2, fill=DARK, anchor="start", w="400": o.append(
        f'  <text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{w}">{esc(s)}</text>')
    R = lambda x, y, w, h, fill, stroke, dash=False, rx=3: o.append(
        f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1"{DASH if dash else ""}/>')
    L = lambda x1, y1, x2, y2: o.append(
        f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5a6570" stroke-width="1.1" marker-end="url(#ag)"/>')
    NOTE = BROWN

    def grid(x, y, cell, vals, fs=8):
        n = int(len(vals) ** 0.5)
        for i, v in enumerate(vals):
            cx, cy = x + (i % n) * cell, y + (i // n) * cell
            R(cx, cy, cell, cell, C["quant"][0], C["quant"][1], rx=0)
            T(cx + cell / 2, cy + cell / 2 + 3, v, fs, anchor="middle")

    # stage labels
    for x, s in [(20, "① 图像变为整数"), (280, "② 并入同一词表，排成一条序列"),
                 (720, "③ 单一因果主干"), (920, "④ 在 V 上取下一个索引")]:
        o.append(collabel(x, 54, s))

    # 1 image -> index grid
    R(30, 80, 84, 84, C["enc"][0], C["enc"][1], rx=0)
    for k in (1, 2, 3):
        o.append(f'  <line x1="{30 + 21 * k}" y1="80" x2="{30 + 21 * k}" y2="164" stroke="#a9c1de" stroke-width="0.8"/>')
        o.append(f'  <line x1="30" y1="{80 + 21 * k}" x2="114" y2="{80 + 21 * k}" stroke="#a9c1de" stroke-width="0.8"/>')
    T(72, 182, "图像 x", 8.2, anchor="middle")
    T(136, 116, "tokenizer", 7.4, GREY, anchor="middle")
    L(120, 122, 152, 122)
    grid(156, 80, 28, ["417", "23", "980", "61", "552", "7", "305", "88", "731"], 7.8)
    T(198, 182, "码本索引网格", 8.2, anchor="middle")
    T(20, 222, "每格 K 选 1，上限 log2 K 比特，", 8, GREY)
    T(20, 236, "码字利用率决定有效容量", 8, GREY)
    L(244, 122, 266, 122)
    T(255, 140, "训练与", 7, GREY, anchor="middle")
    T(255, 150, "理解时", 7, GREY, anchor="middle")

    # 2 one sequence over one vocabulary: generation row and understanding row
    fill = {"t": C["enc"], "m": C["chip"], "i": C["quant"], "q": ("#ffffff", "#b06a3b"), "qt": ("#ffffff", "#4c78a8")}
    rows = [("生成", 84, [("画", "t"), ("一", "t"), ("只", "t"), ("猫", "t"), ("<boi>", "m"),
                          ("417", "i"), ("23", "i"), ("980", "i"), ("61", "i"), ("…", "i"), ("?", "q")]),
            ("理解", 124, [("<boi>", "m"), ("417", "i"), ("23", "i"), ("980", "i"), ("…", "i"),
                           ("<eoi>", "m"), ("这", "t"), ("是", "t"), ("一", "t"), ("只", "t"), ("?", "qt")])]
    X0, STEP, BW = 312, 33, 31
    for name, y, toks in rows:
        T(296, y + 16, name, 8.2, GREY, anchor="end", w="600")
        for i, (sv, k) in enumerate(toks):
            x = X0 + STEP * i
            R(x, y, BW, 24, fill[k][0], fill[k][1], dash=(k in ("q", "qt")))
            T(x + BW / 2, y + 16, sv, 6.8 if k == "m" else 8, anchor="middle")
    slot = X0 + STEP * 10 + BW / 2
    T(X0, 166, "生成：损失落在图像位置　理解：损失落在文本位置，空位预测文本 token", 8, GREY)
    R(X0, 176, 230, 18, C["enc"][0], C["enc"][1], rx=0)
    R(X0 + 230, 176, 126, 18, C["quant"][0], C["quant"][1], rx=0)
    T(X0 + 115, 189, "V_txt（文本词表）", 7.8, anchor="middle")
    T(X0 + 293, 189, "V_img（K 个码字）", 7.8, anchor="middle")
    T(X0, 222, "理解行读取同一码本，", 8, NOTE)
    T(X0, 236, "与生成争夺码本容量", 8, NOTE)
    L(682, 122, 718, 122)

    # 3 backbone
    R(720, 80, 160, 84, C["back"][0], C["back"][1])
    T(800, 104, "因果 Transformer", 9.4, anchor="middle", w="600")
    T(800, 130, "全部位置同一目标：", 8.2, anchor="middle")
    T(800, 146, "下一 token 交叉熵", 8.2, anchor="middle")
    T(720, 222, "两种模态共享 softmax", 8, NOTE)
    T(720, 236, "与全部权重", 8, NOTE)
    L(882, 122, 918, 122)

    # 4 softmax over V
    base = 164
    hs_t = [4, 3, 5, 3, 4, 2, 3, 4, 3, 2]
    hs_i = [10, 18, 8, 26, 14, 60, 22, 12, 30, 9, 16, 6]
    x = 926
    for h in hs_t:
        R(x, base - h, 8, h, "#c9d6e6", "#c9d6e6", rx=0); x += 10
    x0 = x
    for j, h in enumerate(hs_i):
        top = j == 5
        R(x, base - h, 8, h, "#f58518" if top else "#f3c9a6", "#f58518" if top else "#f3c9a6", rx=0)
        if top:
            sx = x + 4
        x += 10
    o.append(f'  <line x1="922" y1="{base}" x2="{x + 2}" y2="{base}" stroke="#5a6570" stroke-width="0.8"/>')
    T(974, 178, "V_txt", 7.6, GREY, anchor="middle")
    T((x0 + x) / 2, 178, "V_img", 7.6, GREY, anchor="middle")
    T(sx, base - 66, "552", 8.2, "#b06a3b", anchor="middle", w="600")
    T(920, 222, "生成：只在 V_img 区间采样，", 8, NOTE)
    T(920, 236, "理解：在 V_txt 区间预测", 8, NOTE)

    # loop back to the open slot, routed above the boxes
    yl = 70
    o.append(f'  <path d="M {sx} {base - 76} L {sx} {yl} L {slot} {yl} L {slot} 82" fill="none" stroke="#b06a3b" '
             f'stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T((sx + slot) / 2, yl - 5, "采样所得索引填入下一位置，再预测下一个，图像段共 N 步", 8, BROWN, anchor="middle")

    # decode strip
    yd = 270
    o.append(f'  <line x1="20" y1="{yd - 12}" x2="1160" y2="{yd - 12}" stroke="#e1e5ea" stroke-width="1"/>')
    T(20, yd + 30, "图像段生成完毕后", 8.2, GREY)
    grid(140, yd + 6, 13, ["", "", "", "", "", "", "", "", ""], 6)
    L(184, yd + 26, 214, yd + 26)
    R(218, yd + 10, 90, 32, C["white"][0], C["white"][1], dash=True)
    T(263, yd + 30, "解码器 D", 8.6, anchor="middle", w="600")
    L(312, yd + 26, 342, yd + 26)
    R(346, yd + 6, 40, 40, C["enc"][0], C["enc"][1], rx=0)
    T(400, yd + 30, "像素图像。D 与 tokenizer 配套预先训练，主干训练期间不更新", 8.2, GREY)

    h = yd + 62
    open(f"{OUT}/dar_arch.svg", "w", encoding="utf-8").write(
        page(1180, h, "离散自回归：图像变为码本索引，与文本共用一个词表与一个目标，理解与生成只差监督位置", "\n".join(o)))
    print("dar_arch.svg h=", h)


# ------------------------------------------------------------- 2 continuous AR
def fig_car():
    """Inductive skeleton in the §1 style: interface -> one sequence with two supervision
    rows (continuous vectors drawn as bars, no vocabulary band) -> causal trunk ->
    per-position head shown as an iterative denoiser -> top backfill loop and decode strip.
    Brown notes correspond one-to-one with the three problems."""
    o = []
    T = lambda x, y, s, fs=8.2, fill=DARK, anchor="start", wt="400": o.append(
        f'  <text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{wt}">{esc(s)}</text>')

    def R(x, y, wd, ht, fill, stroke, dash=False, rx=5):
        d = ' stroke-dasharray="4 3"' if dash else ""
        o.append(f'  <rect x="{x}" y="{y}" width="{wd}" height="{ht}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>')

    def L(x1, y1, x2, y2):
        o.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5a6570" '
                 f'stroke-width="1.1" marker-end="url(#ag)"/>')

    def bars(x, y, hs):
        """A continuous unit drawn as a dense bar of values, contrasting with an integer tile."""
        R(x, y, 28, 24, C["quant"][0], C["quant"][1], rx=0)
        bx = x + 4
        for k, hh in enumerate(hs):
            o.append(f'  <rect x="{bx}" y="{y + 12 - hh / 2}" width="3" height="{hh}" '
                     f'fill="#b06a3b" rx="0.5"/>')
            bx += 4.6

    NOTE = BROWN

    for x, s in [(30, "① 图像变为连续向量"), (250, "② 一条序列，两种监督位置"),
                 (636, "③ 单一因果主干"), (856, "④ 逐位置分布与采样")]:
        o.append(collabel(x, 54, s))

    # 1 interface
    b1, _ = box(30, 80, 140, "视觉接口 Enc_η",
                ["VAE 潜变量", "码本嵌入：软化查表", "语义编码器特征", "联训 tokenizer"],
                *C["enc"])
    o.append(b1)
    T(20, 222, "理解读同一表示，或另接语义编码器", 8, NOTE)
    L(173, 118, 326, 118)
    T(200, 104, "训练与", 7, GREY, anchor="middle")
    T(200, 114, "理解时", 7, GREY, anchor="middle")

    # 2 one sequence, generation row and understanding row
    fill = {"t": C["enc"], "m": C["chip"], "i": C["quant"], "q": ("#ffffff", "#b06a3b"), "qt": ("#ffffff", "#4c78a8")}
    BH = {"a": [9, 15, 6, 17, 11], "b": [14, 7, 16, 9, 13], "c": [11, 17, 8, 14, 6]}
    rows = [("生成", 84, [("写", "t"), ("一", "t"), ("只", "t"), ("猫", "t"), ("<boi>", "m"),
                          ("a", "v"), ("b", "v"), ("c", "v"), ("…", "i"), ("?", "q")]),
            ("理解", 124, [("<boi>", "m"), ("a", "v"), ("b", "v"), ("c", "v"), ("…", "i"),
                           ("<eoi>", "m"), ("这", "t"), ("是", "t"), ("什", "t"), ("么", "t"), ("?", "qt")])]
    X0, STEP, BW = 250, 30, 28
    for name, y, toks in rows:
        T(244, y + 16, name, 8.2, GREY, anchor="end", wt="600")
        for i, (sv, k) in enumerate(toks):
            x = X0 + STEP * i
            if k == "v":
                bars(x, y, BH[sv])
            else:
                R(x, y, BW, 24, fill[k][0], fill[k][1], dash=(k in ("q", "qt")), rx=0)
                T(x + BW / 2, y + 16, sv, 6.8 if k == "m" else 8, anchor="middle")
    slot = X0 + STEP * 9 + BW / 2
    T(X0, 166, "生成：损失落在连续位置　理解：损失落在文本位置", 8, GREY)
    R(X0, 176, 328, 18, ("#ffffff", "#c3ccd4")[0], ("#ffffff", "#c3ccd4")[1], dash=True, rx=0)
    T(X0 + 164, 189, "不并入词表：单元为实向量，嵌入层不变，可继承预训练权重", 7.6, GREY, anchor="middle")
    L(586, 122, 632, 122)

    # 3 backbone
    R(636, 80, 180, 84, *C["back"])
    T(726, 104, "因果主干 F_θ", 9.4, anchor="middle", wt="600")
    T(726, 128, "全部位置单向因果", 8.2, anchor="middle")
    T(726, 140, "位置 j 输出状态 f_j", 8.2, anchor="middle")
    T(726, 152, "文本与视觉共享权重", 8.2, anchor="middle")
    T(636, 222, "噪声只在头内，主干读干净输入；", 8, NOTE)
    T(636, 236, "改造时只训嵌入与头（Orthus 0.3B）", 8, NOTE)
    L(820, 122, 852, 122)

    # 4 per-position head: an iterative denoiser, then the sampled vector
    R(856, 84, 224, 76, *C["head"])
    T(968, 102, "h_ξ：去噪器 ε_ξ", 9.0, anchor="middle", wt="600")
    T(968, 120, "扩散头：噪声预测", 8.2, anchor="middle")
    T(968, 134, "流匹配头：速度回归", 8.2, anchor="middle")
    T(968, 148, "迭代 T 步后采样", 8.2, anchor="middle")
    T(856, 180, "回归头：不经去噪器，一次前向给出均值", 8, GREY)
    L(1082, 122, 1094, 122)
    bars(1098, 110, [13, 7, 16, 9, 12])
    T(1126, 126, "下一单元", 8.2)

    # generation loop routed above the boxes
    yl = 70
    o.append(f'  <path d="M 1111 110 L 1111 {yl} L {slot} {yl} L {slot} 82" fill="none" '
             f'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(500, yl - 5, "采样所得向量填入下一位置，图像段共 N 步", 8, BROWN, anchor="middle")

    # decode strip
    yd = 270
    o.append(f'  <line x1="20" y1="{yd - 12}" x2="1160" y2="{yd - 12}" stroke="#e1e5ea" stroke-width="1"/>')
    T(20, yd + 30, "图像段生成完毕后", 8.2, GREY)
    for i in range(8):
        R(140 + 15 * i, yd + 14, 11, 24, C["quant"][0], C["quant"][1], rx=0)
    L(262, yd + 26, 292, yd + 26)
    R(296, yd + 10, 86, 32, C["white"][0], C["white"][1], dash=True)
    T(339, yd + 30, "解码器 D", 8.6, anchor="middle", wt="600")
    L(384, yd + 26, 414, yd + 26)
    R(418, yd + 6, 40, 40, C["enc"][0], C["enc"][1], rx=0)
    T(470, yd + 30, "像素图像。D 为 VAE 解码端或另训扩散解码器", 8.2, GREY)
    T(700, yd + 12, "采样代价 = 每位置函数评估次数 × 单元数；", 8, NOTE)
    T(700, yd + 26, "回归头输出特征而非像素，须外接模型还原", 8, NOTE)

    h = yd + 62
    open(f"{OUT}/car_arch.svg", "w", encoding="utf-8").write(
        page(1180, h, "连续自回归：图像写出连续向量，因果主干给出状态，逐位置头给出下一单元的分布，理解与生成只差监督位置",
             "\n".join(o)))
    print("car_arch.svg h=", h)


# ---------------------------------------------------------- 3 discrete diffusion
def fig_dd():
    """Inductive skeleton: indices -> one sequence with the image segment fully masked ->
    bidirectional trunk -> iterative unmasking shown as a state progression; the round loop
    is routed above. Brown notes mark the three design forks; box text is left-aligned."""
    o = []
    T = lambda x, y, s, fs=8.2, fill=DARK, anchor="start", wt="400": o.append(
        f'  <text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{wt}">{esc(s)}</text>')

    def R(x, y, wd, ht, fill, stroke, dash=False, rx=5):
        d = ' stroke-dasharray="4 3"' if dash else ""
        o.append(f'  <rect x="{x}" y="{y}" width="{wd}" height="{ht}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>')

    def L(x1, y1, x2, y2):
        o.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5a6570" '
                 f'stroke-width="1.1" marker-end="url(#ag)"/>')

    def grid(x, y, cell, vals, fs=7.8):
        n = int(len(vals) ** 0.5)
        for i, v in enumerate(vals):
            cx, cy = x + (i % n) * cell, y + (i // n) * cell
            R(cx, cy, cell, cell, C["quant"][0], C["quant"][1], rx=0)
            T(cx + cell / 2, cy + cell / 2 + 3, v, fs, anchor="middle")

    NOTE = BROWN

    for x, s in [(25, "① 图像变为码本索引"), (330, "② 一条序列，图像段全掩"),
                 (716, "③ 双向主干"), (954, "④ 逐轮解掩")]:
        o.append(collabel(x, 54, s))

    # 1 image -> index grid; unit-level note in grey, one line
    R(30, 80, 84, 84, C["enc"][0], C["enc"][1], rx=0)
    for k in (1, 2, 3):
        o.append(f'  <line x1="{30 + 21 * k}" y1="80" x2="{30 + 21 * k}" y2="164" stroke="#a9c1de" stroke-width="0.8"/>')
        o.append(f'  <line x1="30" y1="{80 + 21 * k}" x2="114" y2="{80 + 21 * k}" stroke="#a9c1de" stroke-width="0.8"/>')
    T(72, 182, "图像 x", 8.2, anchor="middle")
    T(136, 116, "tokenizer", 7.4, GREY, anchor="middle")
    L(120, 122, 152, 122)
    grid(156, 80, 28, ["44", "9", "173", "620", "35", "482", "7", "251", "88"], 7.8)
    T(198, 182, "码本索引网格", 8.2, anchor="middle")
    T(25, 222, "码本两型属单元层选择", 8, GREY)
    L(248, 122, 326, 122)
    T(285, 104, "训练与", 7, GREY, anchor="middle")
    T(285, 114, "理解时", 7, GREY, anchor="middle")

    # 2 one sequence: image segment fully masked, text side varies
    fill = {"t": C["enc"], "m": C["chip"], "i": C["quant"], "q": ("#ffffff", "#b06a3b"), "qt": ("#ffffff", "#4c78a8")}
    rows = [("生成", 84, [("画", "t"), ("一", "t"), ("只", "t"), ("猫", "t"), ("<boi>", "m"),
                          ("M", "q"), ("M", "q"), ("M", "q"), ("…", "i"), ("<eoi>", "m")]),
            ("理解", 124, [("<boi>", "m"), ("44", "i"), ("9", "i"), ("173", "i"), ("…", "i"),
                           ("<eoi>", "m"), ("这", "t"), ("是", "t"), ("什", "t"), ("么", "t"), ("?", "qt")])]
    X0, STEP, BW = 330, 30, 28
    for name, y, toks in rows:
        T(324, y + 16, name, 8.2, GREY, anchor="end", wt="600")
        for i, (sv, k) in enumerate(toks):
            x = X0 + STEP * i
            R(x, y, BW, 24, fill[k][0], fill[k][1], dash=(k in ("q", "qt")), rx=0)
            T(x + BW / 2, y + 16, sv, 6.8 if k == "m" else 8, anchor="middle")
    slot = X0 + STEP * 5 + BW / 2
    T(X0, 166, "生成：图像段全掩起解　理解：图像为已编码索引", 8, GREY)
    T(X0, 222, "文本位：自回归或同走掩码", 8, NOTE)
    L(662, 122, 712, 122)

    # 3 trunk, left-aligned title and body
    R(716, 80, 200, 84, *C["back"])
    T(816, 104, "双向主干 F_θ", 9.4, anchor="middle", wt="600")
    T(816, 128, "图像段内全可见", 8.2, anchor="middle")
    T(816, 142, "掩码比例 t 定破坏程度", 8.2, anchor="middle")
    T(716, 222, "损失只计掩码位；ELBO 型加 1/t 权", 8, NOTE)
    L(920, 122, 950, 122)

    # 4 iterative unmasking as a state progression, no large box
    for r, st in enumerate((["M"] * 5, ["s", "s", "s", "M", "M"], ["s"] * 5)):
        y = 84 + r * 26
        for c in range(5):
            x = 954 + c * 40
            k = st[c]
            if k == "M":
                R(x, y, 32, 20, fill["q"][0], fill["q"][1], dash=True, rx=0)
                T(x + 16, y + 13.5, "M", 7.2, anchor="middle")
            else:
                R(x, y, 32, 20, C["quant"][0], C["quant"][1], rx=0)
    T(954, 176, "逐轮解掩，直至全部位置完成", 8, GREY)
    T(954, 222, "拓扑决定代价：轮次、步数或块数", 8, NOTE)

    # round loop routed above the boxes, back to the masked image segment
    yl = 70
    o.append(f'  <path d="M 1150 84 L 1150 {yl} L {slot} {yl} L {slot} 82" fill="none" '
             f'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(580, yl - 5, "已解位置固定，其余重掩，进入下一轮", 8, BROWN, anchor="middle")

    # decode strip
    yd = 270
    o.append(f'  <line x1="20" y1="{yd - 12}" x2="1160" y2="{yd - 12}" stroke="#e1e5ea" stroke-width="1"/>')
    T(20, yd + 30, "图像段全部解出后", 8.2, GREY)
    grid(140, yd + 8, 13, ["", "", "", "", "", "", "", "", ""], 6)
    L(184, yd + 26, 214, yd + 26)
    R(218, yd + 10, 90, 32, C["white"][0], C["white"][1], dash=True)
    T(263, yd + 30, "解码器 D", 8.6, anchor="middle", wt="600")
    L(312, yd + 26, 342, yd + 26)
    R(346, yd + 6, 40, 40, C["enc"][0], C["enc"][1], rx=0)
    T(400, yd + 30, "像素图像。码本自带解码端", 8.2, GREY)

    h = yd + 62
    open(f"{OUT}/dd_arch.svg", "w", encoding="utf-8").write(
        page(1180, h, "离散扩散：图像段不作链式分解，全掩起解、逐轮并行解掩，文本位可自回归也可同走掩码扩散",
             "\n".join(o)))
    print("dd_arch.svg h=", h)


# -------------------------------------------------------- 4 continuous diffusion
def fig_cd():
    """Inductive skeleton in the §1 style: image -> continuous units -> one sequence with
    noised, clean and semantic groups -> causal trunk with an output head -> parallel
    denoising as a state progression; top backfill loop and decode strip.
    Brown notes correspond to the two sections, grey ones carry unit-level or config notes."""
    o = []
    T = lambda x, y, s, fs=8.2, fill=DARK, anchor="start", wt="400": o.append(
        f'  <text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{wt}">{esc(s)}</text>')

    def R(x, y, wd, ht, fill, stroke, dash=False, rx=5):
        d = ' stroke-dasharray="4 3"' if dash else ""
        o.append(f'  <rect x="{x}" y="{y}" width="{wd}" height="{ht}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>')

    def L(x1, y1, x2, y2):
        o.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5a6570" '
                 f'stroke-width="1.1" marker-end="url(#ag)"/>')

    BASE = [8, 14, 20, 10, 18, 12, 22, 16, 9, 15, 11, 19, 13, 17, 10, 14]

    def bars(x, y, wd=52, ht=32, scale=1.0):
        """A continuous unit: a dense bar of values, no integer inside."""
        R(x, y, wd, ht, C["quant"][0], C["quant"][1], rx=0)
        bw = (wd - 8) / len(BASE)
        for k, hh in enumerate(BASE):
            hh = hh * scale * (ht - 6) / 22
            o.append(f'  <rect x="{x + 4 + k * bw:.1f}" y="{y + ht / 2 - hh / 2:.1f}" '
                     f'width="{bw * 0.6:.1f}" height="{hh:.1f}" fill="#b06a3b" rx="0.5"/>')

    NOTE = BROWN

    for x, s in [(30, "① 图像变为连续单元"), (330, "② 一条序列，含噪与干净并置"),
                 (700, "③ 主干与输出端"), (946, "④ 整段并行去噪")]:
        o.append(collabel(x, 54, s))

    # 1 image -> continuous units, unit-level note in grey
    R(30, 80, 72, 72, C["enc"][0], C["enc"][1], rx=0)
    for k in (1, 2, 3):
        o.append(f'  <line x1="{30 + 18 * k}" y1="80" x2="{30 + 18 * k}" y2="152" stroke="#a9c1de" stroke-width="0.8"/>')
        o.append(f'  <line x1="30" y1="{80 + 18 * k}" x2="102" y2="{80 + 18 * k}" stroke="#a9c1de" stroke-width="0.8"/>')
    T(66, 170, "图像", 8.2, anchor="middle")
    L(104, 120, 116, 120)
    R(120, 86, 96, 68, C["enc"][0], C["enc"][1])
    T(168, 108, "视觉编码器", 8.6, anchor="middle", wt="600")
    T(168, 124, "VAE 或语义编码器", 7.6, anchor="middle")
    T(168, 138, "或 CLIP 特征", 7.6, anchor="middle")
    L(220, 120, 232, 120)
    bars(236, 104, 52, 32)
    T(262, 170, "连续单元 z", 8.2, anchor="middle")
    T(25, 222, "单元来源属单元层选择，不经量化", 8, GREY)

    # 2 one sequence: noised, clean and semantic groups in one image slot each
    fill = {"t": C["enc"], "m": C["chip"], "n": ("#ffffff", "#b06a3b"),
            "c": C["quant"], "v": ("#eef3f8", "#4c78a8")}
    rows = [("生成", 84, [("画", "t"), ("一", "t"), ("只", "t"), ("猫", "t"), ("<boi>", "m"),
                          ("n", "n"), ("n", "n"), ("n", "n"), ("…", "c"), ("<eoi>", "m"),
                          ("v", "v"), ("v", "v")]),
            ("理解", 124, [("<boi>", "m"), ("c", "c"), ("c", "c"), ("c", "c"), ("…", "c"),
                           ("<eoi>", "m"), ("v", "v"), ("v", "v"), ("这", "t"), ("是", "t")])]
    X0, STEP, BW = 330, 28, 26
    for name, y, toks in rows:
        T(324, y + 16, name, 8.2, GREY, anchor="end", wt="600")
        for i, (sv, k) in enumerate(toks):
            x = X0 + STEP * i
            R(x, y, BW, 24, fill[k][0], fill[k][1], dash=(k == "n"), rx=0)
            if k in ("n", "c", "v"):
                bx = x + 3
                for kk, hh in enumerate([7, 12, 16, 9, 14, 10, 17, 8, 13, 11]):
                    o.append(f'  <rect x="{bx:.1f}" y="{y + 12 - hh / 2:.1f}" width="1.2" '
                             f'height="{hh}" fill="#b06a3b" rx="0.4"/>')
                    bx += 2.0
            else:
                T(x + BW / 2, y + 16, sv, 8, anchor="middle")
    slot = X0 + 5 * STEP + BW / 2
    # legend: three roles
    for lx, key, lab in [(330, "n", "含噪组：只计损失"), (470, "c", "干净组：作上下文"),
                         (610, "v", "ViT 组：作上下文")]:
        R(lx, 194, 16, 16, fill[key][0], fill[key][1], dash=(key == "n"), rx=0)
        T(lx + 22, 206, lab, 7.8, GREY)
    T(330, 222, "含噪组对后续位置不可见；两路 token 各配一套坐标", 8, NOTE)
    L(666, 122, 692, 122)

    # 3 trunk and output head
    R(700, 80, 190, 100, *C["back"])
    T(795, 102, "Transformer 主干", 9.4, anchor="middle", wt="600")
    T(795, 124, "文本因果，图像段内全可见", 8.2, anchor="middle")
    T(795, 140, "含噪单元直接进主干", 8.2, anchor="middle")
    T(795, 156, "输出端给出噪声或速度", 8.2, anchor="middle")
    T(700, 222, "单步代价随序列长度增长", 8, GREY)
    L(890, 122, 940, 122)

    # 4 parallel denoising as a state progression, one noise level per image
    for r, sc in enumerate((0.35, 0.75, 1.0)):
        y = 84 + r * 26
        for c in range(5):
            x = 946 + c * 44
            R(x, y, 32, 20, C["quant"][0], C["quant"][1], rx=0)
            bx = x + 3
            for hh in [8, 13, 17, 10, 15, 11, 18, 9]:
                hh = hh * sc
                o.append(f'  <rect x="{bx:.1f}" y="{y + 10 - hh / 2:.1f}" width="1.6" '
                         f'height="{hh:.1f}" fill="#b06a3b" rx="0.4"/>')
                bx += 3.3
    T(940, 96, "噪声", 7.4, GREY, anchor="end")
    T(940, 122, "…", 7.4, GREY, anchor="end")
    T(940, 148, "干净", 7.4, GREY, anchor="end")
    T(946, 176, "固定步数，与图像面积无关", 8, GREY)
    T(946, 222, "t 先 logit-normal 采样再按分辨率偏移，多图各取 t_j", 8, NOTE)

    # backfill: a finished image re-enters as clean units for later positions
    yl = 70
    o.append(f'  <path d="M 1154 146 L 1154 {yl} L {slot} {yl} L {slot} 82" fill="none" '
             f'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(575, yl - 5, "生成完成后以干净单元入列，作后续上下文", 8, BROWN, anchor="middle")

    # decode strip
    yd = 270
    o.append(f'  <line x1="20" y1="{yd - 12}" x2="1160" y2="{yd - 12}" stroke="#e1e5ea" stroke-width="1"/>')
    T(20, yd + 30, "图像段全部解出后", 8.2, GREY)
    bars(150, yd + 10, 52, 32)
    L(210, yd + 26, 228, yd + 26)
    R(232, yd + 10, 90, 32, C["white"][0], C["white"][1], dash=True)
    T(277, yd + 30, "解码器 D", 8.6, anchor="middle", wt="600")
    L(326, yd + 26, 356, yd + 26)
    R(360, yd + 6, 40, 40, C["enc"][0], C["enc"][1], rx=0)
    T(414, yd + 30, "像素图像。D 与编码器配套，随主干之外单独训练", 8.2, GREY)

    h = yd + 62
    open(f"{OUT}/cd_arch.svg", "w", encoding="utf-8").write(
        page(1180, h, "连续扩散：连续单元与文本同列，含噪单元进主干整段并行去噪，图像段内全可见",
             "\n".join(o)))
    print("cd_arch.svg h=", h)


def fig_pd():
    """Inductive skeleton in the same four-stage style as the other class figures:
    image -> pixel patches through either a pixel-level or a semantic-level interface ->
    one sequence of text and pixel tokens -> trunk with a clean-patch head ->
    whole-image parallel denoising with a resolution-dependent noise scale.
    Brown notes correspond to the four subsections, grey ones carry config notes."""
    o = []
    T = lambda x, y, s, fs=8.2, fill=DARK, anchor="start", wt="400": o.append(
        f'  <text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{wt}">{esc(s)}</text>')

    def R(x, y, wd, ht, fill, stroke, dash=False, rx=5):
        d = ' stroke-dasharray="4 3"' if dash else ""
        o.append(f'  <rect x="{x}" y="{y}" width="{wd}" height="{ht}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>')

    def L(x1, y1, x2, y2):
        o.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5a6570" '
                 f'stroke-width="1.1" marker-end="url(#ag)"/>')

    def frame(x, y, wd, ht, n=3, col="#a9c1de"):
        R(x, y, wd, ht, C["enc"][0], C["enc"][1], rx=0)
        for k in range(1, n):
            o.append(f'  <line x1="{x + wd * k / n}" y1="{y}" x2="{x + wd * k / n}" y2="{y + ht}" '
                     f'stroke="{col}" stroke-width="0.8"/>')
            o.append(f'  <line x1="{x}" y1="{y + ht * k / n}" x2="{x + wd}" y2="{y + ht * k / n}" '
                     f'stroke="{col}" stroke-width="0.8"/>')

    def patch_token(x, y, wd=26, ht=24, scale=1.0, dash=False):
        """One pixel patch: a dense bar cluster, its dimension is 3p^2."""
        R(x, y, wd, ht, C["quant"][0], C["quant"][1], dash=dash, rx=0)
        bx = x + 3
        for hh in [8, 12, 16, 10, 15, 11, 17, 9, 14, 12]:
            hh = hh * scale
            o.append(f'  <rect x="{bx:.1f}" y="{y + ht / 2 - hh / 2:.1f}" width="1.5" '
                     f'height="{hh:.1f}" fill="#b06a3b" rx="0.4"/>')
            bx += 2.1

    NOTE = BROWN

    for x, s in [(25, "① 图像变为像素 patch"), (330, "② 一条序列，像素与文本同列"),
                 (700, "③ 主干与干净 patch 预测"), (946, "④ 整图并行去噪")]:
        o.append(collabel(x, 54, s))

    # 1 image -> patches through one of two interfaces
    frame(30, 84, 72, 72)
    T(66, 172, "图像 x", 8.2, anchor="middle")
    L(104, 120, 116, 113)
    L(104, 120, 116, 133)
    R(120, 78, 112, 34, *C["enc"])
    T(176, 92, "像素级接口", 8.4, anchor="middle", wt="600")
    T(176, 104, "卷积或线性投影", 7.6, anchor="middle")
    R(120, 116, 112, 34, *C["enc"])
    T(176, 130, "语义级接口", 8.4, anchor="middle", wt="600")
    T(176, 142, "ViT 与 patch merger", 7.6, anchor="middle")
    L(232, 114, 246, 114)
    for r in range(3):
        for c in range(3):
            patch_token(246 + c * 18, 84 + r * 18, wd=16, ht=16, scale=0.55)
    T(273, 172, "像素 patch，3p² 个值", 8, anchor="middle")
    T(25, 222, "单元取自原始像素，不经编码器与码本", 8, GREY)

    # 2 one sequence: text and pixel tokens, plus a masked patch
    fill = {"t": C["enc"], "m": C["chip"], "x": ("#ffffff", "#8f9aa6")}
    rows = [("生成", 84, [("画", "t"), ("一", "t"), ("只", "t"), ("猫", "t"), ("<boi>", "m"),
                          ("px", "p"), ("px", "p"), ("px", "p"), ("px", "p"), ("…", "x"),
                          ("mask", "k"), ("<eoi>", "m")]),
            ("理解", 124, [("<boi>", "m"), ("px", "p"), ("px", "p"), ("px", "p"), ("…", "x"),
                           ("<eoi>", "m"), ("这", "t"), ("是", "t"), ("一", "t"), ("只", "t")])]
    X0, STEP, BW = 330, 28, 26
    for name, y, toks in rows:
        T(324, y + 16, name, 8.2, GREY, anchor="end", wt="600")
        for i, (sv, k) in enumerate(toks):
            x = X0 + STEP * i
            if k == "p":
                patch_token(x, y, BW, 24)
            elif k == "k":
                patch_token(x, y, BW, 24, scale=0.5, dash=True)
                T(x + BW / 2, y + 14, "mask", 5.8, NOTE, anchor="middle")
            else:
                R(x, y, BW, 24, fill[k][0], fill[k][1], dash=(k == "x"), rx=0)
                T(x + BW / 2, y + 16, sv, 6.4 if k == "m" else 8, anchor="middle")
    slot = X0 + 5 * STEP + BW / 2
    for lx, key, lab in [(330, "p", "像素 patch：输出 3p² 个值"), (470, "k", "掩码 patch：替换为 mask token"),
                         (640, "t", "文本 token")]:
        if key == "p":
            patch_token(lx, 178, BW, 18, scale=0.6)
        elif key == "k":
            patch_token(lx, 178, BW, 18, scale=0.6, dash=True)
        else:
            R(lx, 178, BW, 18, fill["t"][0], fill["t"][1], rx=0)
        T(lx + 32, 190, lab, 7.8, GREY)
    T(330, 222, "掩码式特征学习：部分 patch 换为可学习 mask token，补像素空间缺少的归纳偏置", 8, NOTE)
    L(666, 120, 692, 120)

    # 3 trunk and clean-patch head
    R(700, 80, 190, 100, *C["back"])
    T(795, 102, "Transformer 主干", 9.4, anchor="middle", wt="600")
    T(795, 124, "文本因果，图像内双向", 8.2, anchor="middle")
    T(795, 140, "理解与生成共用同一组权重", 8.2, anchor="middle")
    T(795, 156, "输出端给出干净 patch 预测", 8.2, anchor="middle")
    T(700, 208, "损失在速度空间计算，即 x 预测配 v 损失", 8, GREY)
    T(700, 222, "移除块级 AdaLN，时间步以 token 注入并末端调制一次；", 8, NOTE)
    T(700, 236, "噪声尺度按 √(N/N0) 随单元数放大", 8, NOTE)
    L(890, 120, 940, 120)

    # 4 whole-image parallel denoising, noised to clean
    for r, sc in enumerate((0.35, 0.75, 1.0)):
        y = 84 + r * 26
        for c in range(5):
            patch_token(946 + c * 40, y, wd=30, ht=20, scale=sc)
    T(940, 96, "噪声", 7.4, GREY, anchor="end")
    T(940, 122, "…", 7.4, GREY, anchor="end")
    T(940, 148, "干净", 7.4, GREY, anchor="end")
    T(946, 176, "固定步数，与图像面积无关", 8, GREY)

    # backfill: a finished image re-enters as clean pixel tokens
    o.append(f'  <path d="M 1150 146 L 1150 70 L {slot} 70 L {slot} 82" fill="none" '
             f'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(815, 65, "生成完成后以干净 patch 入列，作后续上下文", 8, BROWN, anchor="middle")

    # detail residual: shallow pixels bypass the semantic pathway into the head
    o.append('  <path d="M 30 120 L 12 120 L 12 246 L 285 246 L 285 260" fill="none" '
             'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(150, 240, "浅层 patch 嵌入经瓶颈门控并入解码头", 8, BROWN, anchor="middle")

    # decode strip
    yd = 268
    o.append(f'  <line x1="20" y1="{yd - 10}" x2="1160" y2="{yd - 10}" stroke="#e1e5ea" stroke-width="1"/>')
    T(20, yd + 26, "逐位置输出", 8.2, GREY)
    patch_token(110, yd + 6, wd=24, ht=24)
    patch_token(136, yd + 6, wd=24, ht=24)
    L(164, yd + 18, 184, yd + 18)
    R(190, yd - 6, 190, 46, *C["white"], dash=True)
    T(285, yd + 8, "解码头", 8.6, anchor="middle", wt="600")
    T(285, yd + 22, "线性或感知机直出，容量最轻", 7.6, anchor="middle")
    T(285, yd + 34, "多级头先粗网格预测再联合精修", 7.6, anchor="middle")
    L(384, yd + 18, 404, yd + 18)
    frame(408, yd - 2, 40, 40, n=2)
    T(458, yd + 26, "按网格反 patch 化拼成整图，patch 边界由精修块处理", 8.2, GREY)

    h = yd + 62
    open(f"{OUT}/pd_arch.svg", "w", encoding="utf-8").write(
        page(1180, h, "像素扩散：像素 patch 直接进出主干，以 x 预测配 v 损失整图并行去噪",
             "\n".join(o)))
    print("pd_arch.svg h=", h)


def fig_ed():
    """Inductive skeleton in the four-stage style shared by the other five class figures.

    Stage x-slots are fixed so that no two stages can collide:
      (1) 20..290  reference image and text instruction into the green trunk
      (2) 300..545 two token rows: the generation row stops at the trigger token because
                   the image never becomes tokens, the understanding row reads image
                   tokens and predicts text
      (3) 556..790 the three interfaces as strips of their own length, then one condition z
      (4) 800..1160 the external diffusion model denoises one image in parallel; pixels
                   come out of a VAE
    Brown notes correspond to the three subsections, grey ones carry config notes."""
    o = []
    DASH = ' stroke-dasharray="4 3"'
    T = lambda x, y, s, fs=8.2, fill=DARK, anchor="start", w="400": o.append(
        f'  <text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{w}">{esc(s)}</text>')
    R = lambda x, y, wd, ht, fill, stroke, dash=False, rx=3: o.append(
        f'  <rect x="{x}" y="{y}" width="{wd}" height="{ht}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1"{DASH if dash else ""}/>')
    L = lambda x1, y1, x2, y2: o.append(
        f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5a6570" stroke-width="1.1" marker-end="url(#ag)"/>')
    NOTE = BROWN

    def frame(x, y, wd, ht, n=3, col="#a9c1de", fill=None):
        R(x, y, wd, ht, fill or C["enc"][0], C["enc"][1], rx=0)
        for k in range(1, n):
            o.append(f'  <line x1="{x + wd * k / n}" y1="{y}" x2="{x + wd * k / n}" y2="{y + ht}" '
                     f'stroke="{col}" stroke-width="0.8"/>')
            o.append(f'  <line x1="{x}" y1="{y + ht * k / n}" x2="{x + wd}" y2="{y + ht * k / n}" '
                     f'stroke="{col}" stroke-width="0.8"/>')

    def cell(x, y, wd, ht, n=5):
        """One continuous condition unit: a short bar cluster, no text."""
        R(x, y, wd, ht, C["quant"][0], C["quant"][1], rx=0)
        step = (wd - 3) / n
        for i in range(n):
            hh = 5 + (i * 4) % 7
            o.append(f'  <rect x="{x + 1.5 + i * step:.1f}" y="{y + ht / 2 - hh / 2:.1f}" '
                     f'width="{max(step - 0.8, 0.6):.1f}" height="{hh:.1f}" fill="#b06a3b" rx="0.3"/>')

    for x, s in [(20, "① 参考图与文本进主干"), (300, "② 主干只出文本 token"),
                 (556, "③ 状态经三种接口取条件"), (800, "④ 外接扩散逐图并行去噪")]:
        o.append(collabel(x, 52, s))

    # ---------------------------------------------------------------- 1 trunk
    R(24, 80, 140, 22, *C["chip"])
    T(94, 95, "文本指令 c", 8.2, anchor="middle")
    frame(24, 112, 54, 54)
    T(51, 180, "参考图（可选）", 7.2, GREY, anchor="middle")
    L(168, 91, 190, 91)
    L(78, 139, 190, 139)
    R(192, 74, 92, 104, *C["back"])
    T(238, 92, "主干 F_θ", 8.8, anchor="middle", w="600")
    T(238, 108, "理解走全部参数", 7.4, anchor="middle")
    T(238, 120, "生成时只出状态", 7.4, anchor="middle")
    T(238, 132, "生成的图像段", 7.4, anchor="middle")
    T(238, 144, "不入词表与序列", 7.4, anchor="middle")
    L(286, 126, 308, 126)

    # ------------------------------------------------- 2 two token rows
    fill = {"t": C["enc"], "m": C["chip"], "i": C["quant"],
            "q": ("#ffffff", "#b06a3b"), "qt": ("#ffffff", "#4c78a8")}
    rows = [("生成", 84, [("画", "t"), ("一", "t"), ("只", "t"), ("<IMG>", "m"), ("无图", "q")]),
            ("理解", 122, [("<boi>", "m"), ("im", "i"), ("im", "i"), ("…", "i"),
                           ("<eoi>", "m"), ("这", "t"), ("是", "t"), ("?", "qt")])]
    X0, STEP, BW = 330, 26, 24
    for name, y, toks in rows:
        T(322, y + 16, name, 8.2, GREY, anchor="end", w="600")
        for i, (sv, k) in enumerate(toks):
            x = X0 + STEP * i
            wd = BW + 12 if sv == "无图" else BW
            R(x, y, wd, 24, fill[k][0], fill[k][1], dash=(k in ("q", "qt")))
            T(x + wd / 2, y + 16, sv,
              6.0 if sv in ("<IMG>", "<boi>", "<eoi>") else (6.6 if sv == "无图" else 7.8),
              anchor="middle")
    T(330, 158, "生成行止于触发 token，图像内容不进词表", 7.6, GREY)
    T(330, 168, "理解行读图像 token，预测文本", 7.6, GREY)
    L(686, 126, 716, 126)

    # ------------------------------------------------- 3 interfaces -> z
    T(556, 88, "可学 query", 7.4, GREY)
    for i in range(8):
        cell(650 + i * 9, 80, 8, 16, n=3)
    T(556, 100, "64 至 256", 7.2, GREY)
    T(556, 124, "信号 token", 7.4, GREY)
    for g in range(3):
        for i in range(2):
            cell(650 + g * 30 + i * 11, 112, 10, 16, n=3)
    T(556, 136, "5、9、25", 7.2, GREY)
    T(556, 160, "隐状态直传", 7.4, GREY)
    for i in range(5):
        cell(650 + i * 9, 152, 8, 16, n=3)
    cell(650 + 5 * 9 + 2, 152, 8, 16, n=3)
    T(556, 172, "随文本长度", 7.2, GREY)
    for yy in (88, 120, 160):
        L(736, yy, 748, 122)
    R(750, 113, 24, 18, *C["quant"], rx=0)
    T(762, 126, "z", 8.4, anchor="middle", w="600")

    # ------------------------------------------------- 4 decoder
    L(776, 122, 796, 122)
    R(798, 82, 104, 80, *C["samp"])
    T(850, 100, "外接扩散 p_φ", 8.4, anchor="middle", w="600")
    T(850, 116, "SD v1.5、Sana", 7.2, anchor="middle")
    T(850, 128, "或自建 transformer", 7.2, anchor="middle")
    T(850, 144, "条件只经 z 进入", 7.2, anchor="middle")
    T(850, 156, "单图去噪 T 步", 7.2, anchor="middle")
    L(904, 122, 922, 122)
    T(930, 92, "噪声", 7.4, GREY)
    T(930, 118, "…", 7.4, GREY)
    T(930, 144, "干净", 7.4, GREY)
    for r, col in enumerate(("#efe0cf", "#e9d3ba", "#e0c09c")):
        frame(966, 84 + r * 26, 40, 20, n=4, col=col, fill=C["samp"][0])
    L(1008, 122, 1026, 122)
    R(1028, 98, 44, 48, C["white"][0], C["white"][1], dash=True)
    T(1050, 117, "VAE", 7.8, anchor="middle", w="600")
    T(1050, 131, "解码", 7.0, anchor="middle")
    L(1074, 122, 1092, 122)
    frame(1094, 94, 56, 56)
    T(1120, 162, "像素图像", 7.6, GREY, anchor="end")

    # ------------------------------------------- backfill and gradient paths
    o.append('  <path d="M 1122 94 L 1122 66 L 238 66 L 238 72" fill="none" '
             'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(1122, 44, "DreamLLM 回填作后续上下文", 7.4, BROWN, anchor="end")

    o.append('  <path d="M 850 162 L 850 182 L 762 182 L 762 133" fill="none" '
             'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(880, 178, "得分蒸馏时梯度穿解码器回传", 7.4, NOTE, anchor="middle")

    o.append('  <path d="M 24 139 L 12 139 L 12 200 L 850 200 L 850 164" fill="none" '
             'stroke="#b06a3b" stroke-width="1.1" stroke-dasharray="5 4" marker-end="url(#ab)"/>')
    T(430, 196, "OmniGen2：参考图经 VAE 另行注入解码器，不经主干", 7.4, NOTE, anchor="middle")

    # grey notes, one per stage
    T(20, 214, "理解位置的损失仍落在主干上", 7.6, GREY)
    T(300, 214, "条件长度由接口取形定", 7.6, GREY)
    T(556, 214, "与图像单元数无关", 7.6, GREY)
    T(800, 214, "去噪步数与图像面积无关", 7.6, GREY)

    # brown notes, one per subsection
    T(300, 228, "接口形态定条件长度：64 至 256 或随文本", 7.6, NOTE)
    T(556, 228, "蒸馏、回归两种止于接口，得分蒸馏穿解码器", 7.6, NOTE)
    T(800, 228, "冻结档位定可训参数：50M 至 4B", 7.6, NOTE)

    # strip below the rule: the three proxy objects of section 6.2
    yd = 250
    o.append(f'  <line x1="20" y1="{yd - 10}" x2="1160" y2="{yd - 10}" stroke="#e1e5ea" stroke-width="1"/>')
    T(20, yd + 30, "代理量三取", 8.2, GREY)
    proxies = [
        (120, "蒸馏到条件编码器", ["对齐冻结文本编码器", "训练不跑解码器", "GILL"]),
        (450, "回归外部特征", ["对齐冻结视觉编码器", "ViT 作桥，可分开训练", "SEED-X、NExT-GPT"]),
        (780, "在冻结解码器上作得分蒸馏", ["以解码器噪声预测为目标", "梯度穿解码器回传", "DreamLLM"]),
    ]
    for x, head, lines in proxies:
        R(x, yd + 6, 300, 66, *C["white"], dash=True)
        T(x + 12, yd + 24, head, 8.4, w="600")
        for i, ln in enumerate(lines):
            T(x + 12, yd + 38 + i * 11, ln, 7.4, GREY)

    h = yd + 80
    open(f"{OUT}/ed_arch.svg", "w", encoding="utf-8").write(
        page(1180, h, "外接扩散：主干只出条件，条件经接口映射后由独立扩散模型逐图并行去噪", "\n".join(o)))
    print("ed_arch.svg h=", h)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print("Draft output:", OUT)
    fig_dar()
    fig_car()
    fig_dd()
    fig_cd()
    fig_pd()
    fig_ed()
