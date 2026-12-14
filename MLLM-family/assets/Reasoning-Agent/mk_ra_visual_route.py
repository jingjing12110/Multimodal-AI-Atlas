#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate assets/Reasoning-Agent/ra_visual_route.svg.

Four columns, one per placement of visual evidence relative to the reasoning
chain. Class 2, class 6, 8.1 (LoRe) and 9.3 differ mainly in this placement, so
the figure carries the axis the prose has to cross-reference repeatedly: where
the "look here" decision lives, when it executes, and what it costs at
inference.

Layout: a 150 px label gutter, then four 268 px mechanism columns. Three fixed
attribute rows run beneath all columns so that mechanisms of different lengths
stay comparable. No section numbers appear inside the figure, so renumbering the
note cannot desynchronise it; the mechanism names are the axis labels.

SVG carries no math typesetting, so subscripts are written in plain ASCII
(s_t, z_t) rather than TeX.

Conventions follow mk_ra_landscape.py.
"""

import pathlib

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#777"
BAND = "#EEF2F7"
BAND_ALT = "#F3F4F6"
WARM = "#F6EEDF"
EDGE = "#D5D9DF"
ACCENT = "#E07A1F"

W, H = 1300, 540

GUTTER_R = 152
COL_W = 268
COL_X = [172, 452, 732, 1012]

HEAD_Y, HEAD_H = 84, 28
BOX_Y0, BOX_H, BOX_GAP = 126, 46, 30
ATTR_Y0, ATTR_DY = 380, 26
NAME_Y = 486
FOOT_Y = 524

COLS = [
    dict(
        title="推理期多轮工具调用",
        boxes=[["文本推理段 s_t", "决定看哪里"],
               ["动作 a_t：crop / zoom"],
               ["工具 f 按 a_t 回注像素", "编码为新的 visual token"]],
        attrs=["策略本身，由 RL 塑形",
               "上下文随轮数 T 线性增长",
               "轨迹级奖励加工具塑形项"],
        foot="DeepEyes、Pixel Reasoner",
    ),
    dict(
        title="推理期单轮 KV 强化",
        boxes=[["单次前向内预测相关区域"],
               ["对齐到对应 image patch 特征"],
               ["强化该区域的 KV cache 条目"]],
        attrs=["策略本身，由 RL 塑形",
               "无新增视觉输入，T = 1",
               "区域选择奖励，不追加观测"],
        foot="LoRe",
    ),
    dict(
        title="前向内部连续隐状态",
        boxes=[["教师推理步编码为 z_t"],
               ["以 z_t 递推，不解码为文本"],
               ["解码器读出 y ~ p(y | x, I, z)"]],
        attrs=["由监督目标决定，无显式动作",
               "省去解码，仍有连续态开销",
               "课程 SFT、蒸馏、信息增益 RL"],
        foot="Uni-LaDiR、LARC、QL-VLM",
    ),
    dict(
        title="训练期特权蒸馏",
        boxes=[["teacher 输入原图与",
               "特权视觉信息 c"],
               ["student 只输入原图"],
               ["逐 token KL 迁移 teacher 分布"]],
        attrs=["由 teacher 提供，推理期不可用",
               "不调用工具，推理成本为零",
               "ViCARD 仅在组内全错时启用门控"],
        foot="ViCARD、VC-OPD",
    ),
]

ATTR_LABELS = ["谁决定看哪里", "推理期成本", "训练信号来源"]


def build():
    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT}">')
    add('<rect width="100%" height="100%" fill="white"/>')
    add(f'<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" '
        f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>')
    add(f'<text x="20" y="30" font-size="15" font-weight="bold" fill="{INK}">'
        '视觉证据进入推理链的四种位置</text>')
    add(f'<text x="20" y="52" font-size="11" fill="{SUB}">'
        '四族的差异在于「看哪里」由谁决定、在哪一阶段执行、推理期是否付出成本；'
        '下方三行为固定对照项。</text>')

    # gutter divider
    add(f'<line x1="{GUTTER_R}" y1="{HEAD_Y}" x2="{GUTTER_R}" '
        f'y2="{NAME_Y - 14}" stroke="{EDGE}" stroke-width="0.8"/>')

    for i, col in enumerate(COLS):
        x = COL_X[i]
        cx = x + COL_W / 2
        add(f'<rect x="{x}" y="{HEAD_Y}" width="{COL_W}" height="{HEAD_H}" '
            f'fill="{BAND}" stroke="{EDGE}" stroke-width="0.8" rx="3"/>')
        add(f'<text x="{cx}" y="{HEAD_Y + 19}" font-size="12.5" '
            f'font-weight="bold" text-anchor="middle" fill="{INK}">'
            f'{col["title"]}</text>')

        n = len(col["boxes"])
        for k, lines in enumerate(col["boxes"]):
            y = BOX_Y0 + k * (BOX_H + BOX_GAP)
            fill = WARM if (i == 3 and k == 2) else "white"
            add(f'<rect x="{x}" y="{y}" width="{COL_W}" height="{BOX_H}" '
                f'fill="{fill}" stroke="{INK}" stroke-width="1.1" rx="4"/>')
            if len(lines) == 1:
                add(f'<text x="{cx}" y="{y + 28}" font-size="10.5" '
                    f'text-anchor="middle" fill="{INK}">{lines[0]}</text>')
            else:
                add(f'<text x="{cx}" y="{y + 20}" font-size="10.5" '
                    f'text-anchor="middle" fill="{INK}">{lines[0]}</text>')
                add(f'<text x="{cx}" y="{y + 36}" font-size="10.5" '
                    f'text-anchor="middle" fill="{INK}">{lines[1]}</text>')
            if k < n - 1:
                y1 = y + BOX_H
                add(f'<line x1="{cx}" y1="{y1 + 2}" x2="{cx}" '
                    f'y2="{y1 + BOX_GAP - 6}" stroke="{INK}" stroke-width="1.1" '
                    f'marker-end="url(#arr)"/>')

        # The first column is the only one that repeats; mark the loop with a
        # short note under the last box instead of an arc, which collides with
        # the neighbouring column.
        if i == 0:
            yb = BOX_Y0 + (n - 1) * (BOX_H + BOX_GAP) + BOX_H
            add(f'<text x="{cx}" y="{yb + 16}" font-size="9.5" '
                f'text-anchor="middle" fill="{ACCENT}">观测不足则回到 s_t，'
                'T 随之增加</text>')

        for j, a in enumerate(col["attrs"]):
            y = ATTR_Y0 + j * ATTR_DY
            add(f'<text x="{x + 4}" y="{y}" font-size="10.5" fill="{SUB}">'
                f'{a}</text>')

        add(f'<text x="{x + 4}" y="{NAME_Y}" font-size="10" fill="{MUTE}">'
            f'{col["foot"]}</text>')

    for j, lab in enumerate(ATTR_LABELS):
        y = ATTR_Y0 + j * ATTR_DY
        add(f'<text x="20" y="{y}" font-size="10.5" fill="{MUTE}">{lab}</text>')

    add(f'<line x1="20" y1="{ATTR_Y0 - 22}" x2="{W - 20}" y2="{ATTR_Y0 - 22}" '
        f'stroke="{EDGE}" stroke-width="0.8"/>')
    add(f'<line x1="20" y1="{NAME_Y - 14}" x2="{W - 20}" y2="{NAME_Y - 14}" '
        f'stroke="{EDGE}" stroke-width="0.8"/>')
    add(f'<text x="20" y="{FOOT_Y}" font-size="10.5" fill="{SUB}">'
        '前三列在推理期付出观测或缓存成本，第四列把同一取舍前移到训练期，'
        '推理时与原模型同构。</text>')
    add('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    dest = pathlib.Path(__file__).resolve().parent / "ra_visual_route.svg"
    dest.write_text(build(), encoding="utf-8")
    print(f"wrote {dest}")
