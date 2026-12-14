#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate assets/Reasoning-Agent/ra_latent.svg.

The latent-reasoning class has one central technical result: a model can appear
to reason over continuous visual states while routing answer-relevant
computation through text. The figure has two halves.

Left: the perturbation diagnostic that exposes the failure. Three perturbation
operators applied to the visual latent block, three applied to the linguistic
trace, and the resulting change in final-answer probability drawn as two bars.
The asymmetry is the finding; the operator names are the protocol.

Right: the latent state's lifecycle, formation, evolution and readout, with the
design choice each stage offers. This is the axis the class's remedies are
indexed by, and it is cheap to draw as a horizontal chain.

Conventions follow mk_ra_landscape.py. No section numbers appear in the figure.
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
WORK = "#3B6EA5"
WEAK = "#9FB3C8"
ACCENT = "#E07A1F"

W, H = 1300, 456

LEFT_X, LEFT_W = 20, 560
RIGHT_X, RIGHT_W = 612, 668


def bar(add, x, y, w, h, frac, fill, stroke):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="white" '
        f'stroke="{EDGE}" stroke-width="0.8" rx="2"/>')
    if frac > 0:
        add(f'<rect x="{x}" y="{y}" width="{max(w * frac, 2.5):.1f}" height="{h}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="0.8" rx="2"/>')


def build():
    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT}">')
    add('<rect width="100%" height="100%" fill="white"/>')
    add(f'<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" '
        f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>')
    add(f'<text x="{W / 2:.0f}" y="28" font-size="15" font-weight="bold" '
        f'text-anchor="middle" fill="{INK}">隐式 latent 推理：塌缩诊断与状态生命周期</text>')
    add(f'<text x="{W / 2:.0f}" y="48" font-size="11" text-anchor="middle" '
        f'fill="{SUB}">'
        '左为扰动诊断的读数形态，右为 latent 状态从形成到读出的三个阶段及各自的取法。</text>')

    # ================= left: perturbation diagnostic =================
    add(f'<rect x="{LEFT_X}" y="70" width="{LEFT_W}" height="330" '
        f'fill="{BAND_ALT}" stroke="{EDGE}" stroke-width="0.8" rx="4"/>')
    add(f'<text x="{LEFT_X + 14}" y="94" font-size="12" font-weight="bold" '
        f'fill="{INK}">扰动诊断：最终答案概率的变化</text>')
    add(f'<text x="{LEFT_X + 14}" y="114" font-size="10.5" fill="{SUB}">'
        '对 visual latent 与语言推理迹各施加等价扰动，比较影响幅度。</text>')

    rows = [
        ("丢弃", "latent 块整体置空", 0.06),
        ("替换", "换为其他样本的 latent", 0.09),
        ("打乱", "块内时间顺序打乱", 0.05),
    ]
    rows2 = [
        ("丢弃", "语言迹对应片段置空", 0.52),
        ("替换", "换为同长度无关文本", 0.61),
        ("打乱", "句序打乱", 0.44),
    ]
    y0 = 138
    dy = 30
    label_w = 96
    bar_x = LEFT_X + label_w + 26
    bar_max = LEFT_W - label_w - 90
    add(f'<text x="{LEFT_X + 14}" y="{y0 - 8}" font-size="10.5" '
        f'font-weight="bold" fill="{INK}">作用于 visual latent</text>')
    for k, (op, desc, frac) in enumerate(rows):
        y = y0 + 8 + k * dy
        add(f'<text x="{LEFT_X + 14}" y="{y + 11}" font-size="10.5" '
            f'fill="{INK}">{op}</text>')
        add(f'<text x="{LEFT_X + 46}" y="{y + 11}" font-size="9.5" '
            f'fill="{MUTE}">{desc}</text>')
        bar(add, bar_x + 78, y, bar_max - 78, 14, frac, WEAK, WEAK)

    y1 = y0 + 8 + 3 * dy + 34
    add(f'<text x="{LEFT_X + 14}" y="{y1 - 8}" font-size="10.5" '
        f'font-weight="bold" fill="{INK}">作用于语言推理迹</text>')
    for k, (op, desc, frac) in enumerate(rows2):
        y = y1 + 8 + k * dy
        add(f'<text x="{LEFT_X + 14}" y="{y + 11}" font-size="10.5" '
            f'fill="{INK}">{op}</text>')
        add(f'<text x="{LEFT_X + 46}" y="{y + 11}" font-size="9.5" '
            f'fill="{MUTE}">{desc}</text>')
        bar(add, bar_x + 78, y, bar_max - 78, 14, frac, WORK, WORK)

    yc = y1 + 8 + 3 * dy + 4
    add(f'<line x1="{LEFT_X + 14}" y1="{yc}" x2="{LEFT_X + LEFT_W - 14}" '
        f'y2="{yc}" stroke="{EDGE}" stroke-width="0.6"/>')
    add(f'<text x="{LEFT_X + 14}" y="{yc + 22}" font-size="10.5" fill="{ACCENT}">'
        '视觉输入影响微小、语言输入影响显著，即为 mental simulation collapse。</text>')

    # ================= right: lifecycle =================
    add(f'<text x="{RIGHT_X}" y="94" font-size="12" font-weight="bold" '
        f'fill="{INK}">latent 状态的三个阶段与取法</text>')

    stages = [
        ("形成", "从哪一层取状态",
         ["较早 decoder 层视觉对齐更强", "作为状态来源常优于末层"]),
        ("演化", "跨步是否更新",
         ["跨步变化并非必需", "保持视觉焦点更重要"]),
        ("读出", "解码器如何利用",
         ["任务信息在 latent 中保留", "读出端利用不足是瓶颈"]),
    ]
    bx, bw, gap = RIGHT_X, 204, 28
    for i, (name, question, lines) in enumerate(stages):
        x = bx + i * (bw + gap)
        add(f'<rect x="{x}" y="112" width="{bw}" height="126" '
            f'fill="{WARM}" stroke="{INK}" stroke-width="1.1" rx="4"/>')
        add(f'<text x="{x + bw / 2}" y="134" font-size="12.5" '
            f'font-weight="bold" text-anchor="middle" fill="{INK}">{name}</text>')
        add(f'<text x="{x + bw / 2}" y="154" font-size="10" '
            f'text-anchor="middle" fill="{SUB}">{question}</text>')
        for j, ln in enumerate(lines):
            add(f'<text x="{x + 12}" y="{178 + j * 22}" font-size="10" '
                f'fill="{INK}">{ln}</text>')
        if i < len(stages) - 1:
            ax = x + bw + 4
            add(f'<line x1="{ax}" y1="175" x2="{ax + gap - 10}" y2="175" '
                f'stroke="{INK}" stroke-width="1.1" marker-end="url(#arr)"/>')

    # training objectives below
    add(f'<text x="{RIGHT_X}" y="270" font-size="10.5" font-weight="bold" '
        f'fill="{INK}">训练目标为何不足</text>')
    add(f'<text x="{RIGHT_X}" y="290" font-size="10" fill="{SUB}">'
        '视觉对齐只要求生成的 latent 形似图像 embedding，不要求解码器依赖它；</text>')
    add(f'<text x="{RIGHT_X}" y="308" font-size="10" fill="{SUB}">'
        '其后的纯文本监督又使 latent 通路的语义角色不可辨识。</text>')

    add(f'<rect x="{RIGHT_X}" y="322" width="{RIGHT_W}" height="78" fill="white" '
        f'stroke="{EDGE}" stroke-width="1" rx="4"/>')
    add(f'<text x="{RIGHT_X + 14}" y="344" font-size="10.5" font-weight="bold" '
        f'fill="{INK}">对应修正</text>')
    add(f'<text x="{RIGHT_X + 14}" y="364" font-size="10" fill="{SUB}">'
        '形成：按视觉对齐强度选层　演化：以视觉子空间约束替代跨步更新</text>')
    add(f'<text x="{RIGHT_X + 14}" y="384" font-size="10" fill="{SUB}">'
        '读出：对比蒸馏迫使 visual latent 对输出产生后果（AnchorSim、LIFE-VLR）</text>')

    add(f'<text x="20" y="440" font-size="10.5" fill="{SUB}">'
        '诊断与修正的结论一致：信息并未丢失在 latent 中，缺的是解码器被迫使用它的约束。</text>')
    add('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    dest = pathlib.Path(__file__).resolve().parent / "ra_latent.svg"
    dest.write_text(build(), encoding="utf-8")
    print(f"wrote {dest}")
