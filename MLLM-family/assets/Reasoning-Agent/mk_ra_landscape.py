#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate assets/Reasoning-Agent/ra_landscape.svg, the class timeline for
09-MLLM-Reasoning.md, placed in the note before section 1.

One row per class, ordered 1 to 9. The tinted bar is the class interval, taken
from the last column of the class table. Each filled dot marks a month that has
one representative work; the radius grows with the number of works in that
month, so the figure shows where a class clusters and where it thins out. Work
names are not written in the figure: the note lists them in its reference
section, from which the dots are taken (trigger models and text-only background
papers excluded).

The three external triggers (o1, DeepSeek-R1, o3/o4-mini) are drawn as vertical
rules across the whole panel instead of per-row markers. They are global events,
and a rule lets the reader see at once which classes begin after each of them
without any of the label collisions a per-row marker causes.

The note keeps one temporal view (this figure) and one attribute table.

Conventions follow assets/Molmo/mk_svg_molmo.py: white background, PingFang
font stack, palette shared with assets/check_svg.py. ImageMagick's convert
drops CJK glyphs in the default stack, so render previews with
`convert -font 'Noto-Sans-CJK-SC'`.

Title and subtitle are centred on the canvas; margins are held at the 16 px
gutter used by the flow diagrams in this folder so the plot fills the frame.
"""

import pathlib

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#777"
BAND_A = "#EEF2F7"
BAND_B = "#F3F4F6"
EDGE = "#D5D9DF"
GRID = "#D5D9DF"
WORK = "#3B6EA5"
TRIGGER = "#E07A1F"

M0_YEAR, M0_MONTH = 2023, 1
MONTHS = 48                       # 2023-01 .. 2026-12

W, H = 1240, 482

X_LEFT, X_RIGHT = 200.0, 1152.0
PX = (X_RIGHT - X_LEFT) / (MONTHS - 1)
ROW_TOP, ROW_H = 100.0, 38.0
BAR_H = 18.0

COUNT_X = 1196


def m(year, month):
    return (year - M0_YEAR) * 12 + (month - M0_MONTH)


def x_of(t):
    return X_LEFT + m(*t) * PX


# num, short name, interval bounds and the first-public months of the class's
# works, both taken from the class section of the note.
FAMILIES = [
    (1, "模仿式 CoT", (2023, 2), (2024, 11),
     [(2023, 2), (2024, 11)]),
    (2, "视觉中间态外化", (2023, 12), (2025, 1),
     [(2023, 12), (2024, 3), (2024, 6), (2025, 1)]),
    (3, "o1 式长链", (2024, 12), (2025, 1),
     [(2024, 12), (2024, 12), (2025, 1)]),
    (4, "R1 式结果验证", (2025, 3), (2026, 12),
     [(2025, 3)] * 6 + [(2025, 4), (2025, 8), (2025, 9), (2025, 11)]),
    (5, "PRM 式过程验证", (2025, 3), (2026, 12),
     [(2025, 3), (2025, 4), (2025, 8), (2026, 11)]),
    (6, "o3 式主动感知", (2025, 4), (2026, 12),
     [(2025, 4)] + [(2025, 5)] * 4 + [(2025, 11)]),
    (7, "自进化", (2025, 9), (2026, 12),
     [(2025, 9), (2026, 1), (2026, 1), (2026, 9), (2026, 10), (2026, 11)]),
    (8, "隐式 latent", (2026, 9), (2026, 12),
     [(2026, 9), (2026, 10), (2026, 10), (2026, 11), (2026, 11), (2026, 11)]),
    (9, "视觉归因", (2026, 10), (2026, 12),
     [(2026, 10)] + [(2026, 11)] * 7),
]

# month, label. The three triggers fall within eight months of each other, so an
# inline label per rule collides with its neighbours and with the year ticks. The
# rules carry a circled index instead, and the legend spells the names out. The
# legend drops the months because the rules already sit on the dated axis.
TRIGGERS = [
    ((2024, 9), "o1"),
    ((2025, 1), "DeepSeek-R1"),
    ((2025, 4), "o3、o4-mini"),
]


def build():
    out = []
    add = out.append
    cx = W / 2
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT}">')
    add('<rect width="100%" height="100%" fill="white"/>')
    add(f'<text x="{cx:.0f}" y="28" font-size="15" font-weight="bold" '
        f'text-anchor="middle" fill="{INK}">'
        '九类多模态推理方法的区间与代表工作（2023-01 至 2026-12）</text>')
    add(f'<text x="{cx:.0f}" y="48" font-size="11" text-anchor="middle" '
        f'fill="{SUB}">横条为各类方法的起止月份，点面积随同月篇数增长，'
        '右列为该类代表工作篇数（不计触发模型与纯文本背景文献）；'
        '橙色竖线为外部触发事件。</text>')

    body_top = ROW_TOP - 12
    body_bottom = ROW_TOP + len(FAMILIES) * ROW_H - 12

    for year in range(2023, 2027):
        gx = x_of((year, 1))
        add(f'<line x1="{gx:.1f}" y1="{body_top:.1f}" x2="{gx:.1f}" y2="{body_bottom:.1f}" '
            f'stroke="{GRID}" stroke-dasharray="4,5"/>')
        add(f'<text x="{gx:.1f}" y="{body_top - 16:.1f}" font-size="11" '
            f'text-anchor="middle" fill="{MUTE}">{year}</text>')
        for q in (4, 7, 10):
            qx = x_of((year, q))
            add(f'<line x1="{qx:.1f}" y1="{body_top:.1f}" x2="{qx:.1f}" y2="{body_bottom:.1f}" '
                f'stroke="#ECEEF1" stroke-width="0.8"/>')

    add(f'<text x="{COUNT_X}" y="{body_top - 16:.1f}" font-size="11" text-anchor="middle" '
        f'fill="{MUTE}">篇数</text>')

    # Trigger rules first, so the class bars and dots sit on top of them.
    for k, ((ty, tm), _label) in enumerate(TRIGGERS, start=1):
        tx = x_of((ty, tm))
        add(f'<line x1="{tx:.1f}" y1="{body_top + 6:.1f}" x2="{tx:.1f}" '
            f'y2="{body_bottom:.1f}" stroke="{TRIGGER}" stroke-width="1.2" '
            f'stroke-dasharray="5,4" opacity="0.85"/>')
        add(f'<circle cx="{tx:.1f}" cy="{body_top + 2:.1f}" r="7" fill="{TRIGGER}"/>')
        add(f'<text x="{tx:.1f}" y="{body_top + 5.5:.1f}" font-size="9.5" '
            f'text-anchor="middle" fill="white">{k}</text>')

    for i, (num, name, start, end, dots) in enumerate(FAMILIES):
        yc = ROW_TOP + i * ROW_H + BAR_H / 2
        y0 = yc - BAR_H / 2
        xa, xb = x_of(start), x_of(end)
        fill = BAND_A if i % 2 == 0 else BAND_B
        add(f'<rect x="{xa:.1f}" y="{y0:.1f}" width="{max(xb - xa, 5):.1f}" '
            f'height="{BAR_H}" fill="{fill}" stroke="{EDGE}" stroke-width="0.8" rx="2"/>')
        add(f'<text x="{X_LEFT - 18:.0f}" y="{yc + 4:.1f}" font-size="11.5" '
            f'text-anchor="end" fill="{INK}">{num} {name}</text>')

        # One dot per month that has a representative work; the radius grows with
        # the number of works sharing that month. Classes 8 and 9 span only one or
        # two months, so separate dots for each work would collapse into an
        # unreadable smear; the count is carried by area instead.
        groups = {}
        for t in dots:
            groups[m(*t)] = groups.get(m(*t), 0) + 1
        for k, n in groups.items():
            cxi = X_LEFT + k * PX
            r = 3.4 + 0.8 * (n - 1)
            add(f'<circle cx="{cxi:.1f}" cy="{yc:.1f}" r="{min(r, 6.4):.1f}" fill="{WORK}"/>')

        add(f'<text x="{COUNT_X}" y="{yc + 4:.1f}" font-size="11" text-anchor="middle" '
            f'fill="{SUB}">{len(dots)}</text>')

    ly = body_bottom + 26
    add(f'<circle cx="24" cy="{ly - 4:.1f}" r="3.6" fill="{WORK}"/>')
    add(f'<text x="36" y="{ly:.1f}" font-size="11" fill="{SUB}">'
        '代表工作，面积随同月篇数增长</text>')
    add(f'<line x1="200" y1="{ly - 11:.1f}" x2="200" y2="{ly + 3:.1f}" stroke="{TRIGGER}" '
        f'stroke-width="1.2" stroke-dasharray="5,4"/>')
    add(f'<text x="210" y="{ly:.1f}" font-size="11" fill="{SUB}">外部触发事件：'
        + '、'.join(f'{k} {lab}' for k, (_t, lab) in enumerate(TRIGGERS, start=1))
        + '</text>')
    add(f'<rect x="600" y="{ly - 12:.1f}" width="28" height="15" fill="{BAND_A}" '
        f'stroke="{EDGE}" stroke-width="0.8" rx="2"/>')
    add(f'<text x="636" y="{ly:.1f}" font-size="11" fill="{SUB}">类的区间</text>')
    add(f'<line x1="730" y1="{ly - 11:.1f}" x2="730" y2="{ly + 3:.1f}" stroke="{GRID}" '
        f'stroke-dasharray="4,5"/>')
    add(f'<text x="740" y="{ly:.1f}" font-size="11" fill="{SUB}">年份刻度（细线为季度）</text>')
    add('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    dest = pathlib.Path(__file__).resolve().parent / "ra_landscape.svg"
    dest.write_text(build(), encoding="utf-8")
    print(f"wrote {dest}")
