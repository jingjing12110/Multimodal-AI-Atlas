#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the two cross-family timelines embedded in 00-overview.md.

Layout follows the survey convention: version names stack in vertical
columns rather than sitting at x-positions, so a dense field stays legible.
Columns are grouped by year (one step of a rising spine each) and within a
year by half-year, with the month printed to the left of each name.
A family colour dot marks the family; an underline marks a version whose
visual side (encoder, connector, or visual token construction) changed
relative to its predecessor.

Data source: _drafts/timeline-marks-2026-12-07.md

Run:  python3 assets/common/mk_timeline.py
"""

import pathlib

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK, SUB, MUTE = "#222", "#555", "#666"
BOX, GRID = "#EEF2F7", "#9FB3C8"
OUT = pathlib.Path(__file__).resolve().parent

FAMILY_COLOR = {
    "LLaVA": "#4C78A8",
    "Qwen": "#54A24B",
    "InternVL": "#B279A2",
    "MiniCPM": "#E45756",
    "Molmo": "#F58518",
    "Gemma": "#EECA3B",
    "Claude": "#4C78A8",
    "GPT": "#C98F42",
    "Gemini": "#57A39D",
}


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def label_w(s, size):
    w = 0.0
    for ch in s:
        w += 1.0 if ord(ch) > 0x2E80 else 0.55
    return w * size


def text(x, y, s, size=12, anchor="start", fill=INK, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}">{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke="none", sw=1.0, rx=0):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"/>')


def line(x1, y1, x2, y2, stroke=MUTE, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


# (年, 月标签, 月排序, 家族, 版名, 是否改动视觉结构)
OPEN = [
    ("2023", "04", 4, "LLaVA", "LLaVA", False),
    ("2023", "08", 8, "Qwen", "Qwen-VL", False),
    ("2023", "10", 10, "LLaVA", "LLaVA-1.5", True),
    ("2023", "12", 12, "InternVL", "InternVL 1.0", False),

    ("2024", "01", 1, "LLaVA", "LLaVA-NeXT", True),
    ("2024", "02", 2, "MiniCPM", "MiniCPM-V 1.0", False),
    ("2024", "04", 4, "InternVL", "InternVL 1.5", True),
    ("2024", "04", 4, "MiniCPM", "MiniCPM-V 2.0", True),
    ("2024", "05", 5, "MiniCPM", "MiniCPM-Llama3-V 2.5", False),
    ("2024", "07", 7, "InternVL", "InternVL 2.0", True),
    ("2024", "08", 8, "LLaVA", "LLaVA-OneVision", True),
    ("2024", "08", 8, "MiniCPM", "MiniCPM-V 2.6", False),
    ("2024", "09", 9, "Qwen", "Qwen2-VL", True),
    ("2024", "09", 9, "Molmo", "Molmo", False),
    ("2024", "10", 10, "LLaVA", "LLaVA-Video", False),
    ("2024", "12", 12, "InternVL", "InternVL 2.5", False),
    ("2024", "12", 12, "Gemma", "PaliGemma 2", False),
    ("2024", "05", 5, "Gemma", "PaliGemma", False),

    ("2025", "02", 2, "Qwen", "Qwen2.5-VL", True),
    ("2025", "03", 3, "Gemma", "Gemma 3", True),
    ("2025", "04", 4, "InternVL", "InternVL3", True),
    ("2025", "06", 6, "Gemma", "Gemma 3n", True),
    ("2025", "08", 8, "InternVL", "InternVL3.5", True),
    ("2025", "08", 8, "MiniCPM", "MiniCPM-V 4.0", True),
    ("2025", "08", 8, "MiniCPM", "MiniCPM-V 4.5", True),
    ("2025", "08", 8, "Molmo", "MolmoAct", False),
    ("2025", "09", 9, "LLaVA", "LLaVA-OneVision-1.5", True),
    ("2025", "11", 11, "Qwen", "Qwen3-VL", True),
    ("2025", "12", 12, "Molmo", "Molmo 2", True),

    ("2026", "02", 2, "LLaVA", "OneVision-Encoder", True),
    ("2026", "02", 2, "Qwen", "Qwen3.5", True),
    ("2026", "03", 3, "Gemma", "Gemma 4", True),
    ("2026", "03", 3, "Molmo", "MolmoPoint", False),
    ("2026", "03", 3, "Molmo", "MolmoWeb", False),
    ("2026", "05", 5, "LLaVA", "LLaVA-OneVision-2", True),
    ("2026", "05", 5, "MiniCPM", "MiniCPM-V 4.6", True),
    ("2026", "05", 5, "Molmo", "MolmoAct2", False),
    ("2026", "06", 6, "Gemma", "Gemma 4 12B", True),
    ("2026", "06", 6, "Molmo", "MolmoMotion", False),
    ("2026", "08", 8, "Qwen", "Qwen3.8", False),
    ("2026", "10", 10, "MiniCPM", "MiniCPM-V 4.7", False),
    ("2026", "11", 11, "Molmo", "RoboTrack", False),
    ("2026", "12", 12, "Qwen", "Qwen4-35B-A3B", False),
    ("2026", "12", 12, "Molmo", "Molmo 3", True),
]

CLOSED = [
    ("2023", "12", 12, "Gemini", "Gemini 1.0 Ultra / Pro / Nano", False),

    ("2024", "02", 2, "Gemini", "Gemini 1.5 Pro", False),
    ("2024", "03", 3, "Claude", "Claude 3 Opus / Sonnet / Haiku", False),
    ("2024", "04", 4, "GPT", "GPT-4 Turbo with vision", False),
    ("2024", "05", 5, "GPT", "GPT-4o", False),
    ("2024", "05", 5, "Gemini", "Gemini 1.5 Pro 新版 / 1.5 Flash", False),
    ("2024", "06", 6, "Claude", "Claude 3.5 Sonnet", False),
    ("2024", "09", 9, "GPT", "o1 系列", False),
    ("2024", "10", 10, "Claude", "Claude 3.5 Sonnet（新版）", False),
    ("2024", "12", 12, "Gemini", "Gemini 2.0 Flash / Flash Thinking", False),

    ("2025", "02", 2, "Claude", "Claude 3.7 Sonnet", False),
    ("2025", "02", 2, "Gemini", "Gemini 2.0 Flash / Flash-Lite", False),
    ("2025", "04", 4, "GPT", "GPT-4.1 / 4.1-mini", True),
    ("2025", "05", 5, "Claude", "Claude 4 系列至 Sonnet 4.5", False),
    ("2025", "06", 6, "Gemini", "Gemini 2.5 Pro / Flash 正式版", True),
    ("2025", "08", 8, "GPT", "GPT-5", False),
    ("2025", "11", 11, "Claude", "Claude Opus 4.5", False),
    ("2025", "11", 11, "Gemini", "Gemini 3 Pro", True),
    ("2025", "12", 12, "GPT", "GPT-5.2", True),

    ("2026", "02", 2, "Claude", "Claude Opus 4.6 / Sonnet 4.6", False),
    ("2026", "02", 2, "Gemini", "Gemini 3.1 Pro / 3.1 Flash-Lite", False),
    ("2026", "03", 3, "GPT", "GPT-5.4", False),
    ("2026", "04", 4, "GPT", "GPT-5.5", False),
    ("2026", "04", 4, "Claude", "Claude Opus 4.7", True),
    ("2026", "05", 5, "Claude", "Opus 4.8、Sonnet 5、Opus 5", False),
    ("2026", "06", 6, "Claude", "Claude Fable 5 / Mythos 5", False),
    ("2026", "07", 7, "GPT", "GPT-5.6", False),
    ("2026", "07", 7, "Gemini", "Gemini 3.6 Flash、3.5 Flash-Lite", False),
    ("2026", "08", 8, "Gemini", "Gemini 3.7 Flash", False),
    ("2026", "09", 9, "Claude", "Claude Sonnet 5.5", False),
    ("2026", "09", 9, "Gemini", "Gemini 3.8 Flash", False),
    ("2026", "09", 9, "GPT", "GPT-6 Astra / Sol / Luna 等", False),
    ("2026", "10", 10, "Gemini", "Gemini 4 Argon", False),
    ("2026", "11", 11, "Gemini", "Gemini 4 Carbon / Neon", False),
    ("2026", "11", 11, "Claude", "Fable 5.2 / Mythos 5.2 等", False),
    ("2026", "12", 12, "Gemini", "Gemini 4 Live", False),
]


def build(rows, title, subtitle, fam_order, note, fname, W=None,
          underline=True):
    years = []
    for r in rows:
        if r[0] not in years:
            years.append(r[0])
    years.sort()

    # 每年切成两个半年组；组头标注实际的月份区间
    groups = []
    for y in years:
        for lo, hi in ((1, 6), (7, 12)):
            cells = [r for r in rows if r[0] == y and lo <= r[2] <= hi]
            cells.sort(key=lambda r: (r[2], fam_order.index(r[3])))
            if cells:
                span = (f"{cells[0][1]}–{cells[-1][1]}" if len(cells) > 1
                        else cells[0][1])
                groups.append((y, span, cells))

    # 列宽由该列最长的版名决定，画布宽度随内容收缩
    MARGIN, GAP = 22, 16
    text_x = 28                        # 版名相对列起点的偏移
    col_w = [max(label_w(c[4], 10.6) for c in cells) for _, _, cells in groups]
    col_x = [float(MARGIN)]
    for w in col_w[:-1]:
        col_x.append(col_x[-1] + text_x + w + GAP)
    content_right = col_x[-1] + text_x + col_w[-1]

    fam_sp = 150
    legend_w = (len(fam_order) - 1) * fam_sp + 10 + \
        max(label_w(f, 11.5) for f in fam_order)
    span_needed = max(content_right, MARGIN + legend_w,
                      label_w(title, 16), label_w(subtitle, 12)) + MARGIN
    if W is None:
        W = round(span_needed)

    row_h = 20
    top = 116                          # 首年脊线 y
    step = 5
    year_y = {y: top - i * step for i, y in enumerate(years)}

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="0" '
        f'viewBox="0 0 {W} 0" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="white"/>',
        text(W / 2, 24, title, size=16, anchor="middle", weight="bold"),
        text(W / 2, 45, subtitle, size=12, anchor="middle", fill=SUB),
    ]

    spine, cols = [], []
    max_bottom = 0
    for gi, (y, span, cells) in enumerate(groups):
        x = col_x[gi]
        y0 = year_y[y]
        cols.append(line(x, y0 - 4, x, y0 + 30 + row_h * len(cells),
                         stroke="#DDD", sw=1.0, dash="2 4"))
        cols.append(text(x + 10, y0 + 12, span, size=9.5, fill="#AAA"))
        for ri, (_, mon, _, fam, name, mark) in enumerate(cells):
            ry = y0 + 30 + ri * row_h
            cols.append(f'<circle cx="{x + 6:.1f}" cy="{ry - 3.8:.1f}" r="3" '
                        f'fill="{FAMILY_COLOR[fam]}"/>')
            cols.append(text(x + 12, ry + 1, mon, size=9, fill="#AAA"))
            fill = INK if (mark and underline) else "#4A4A4A"
            cols.append(text(x + 28, ry + 1, name, size=10.6, fill=fill))
            if mark and underline:
                tw = label_w(name, 10.6)
                cols.append(line(x + 28, ry + 4.4, x + 28 + tw, ry + 4.4,
                                 stroke=INK, sw=0.9))
        max_bottom = max(max_bottom, y0 + 30 + row_h * len(cells))

    for i, y in enumerate(years):
        y0 = year_y[y]
        gi0 = next(k for k, g in enumerate(groups) if g[0] == y)
        gi1 = max(k for k, g in enumerate(groups) if g[0] == y)
        x_a = col_x[gi0]
        x_b = col_x[gi1] + text_x + col_w[gi1]
        spine.append(line(x_a, y0 - 18, x_b, y0 - 18, stroke=INK, sw=1.8))
        if i + 1 < len(years):
            spine.append(line(x_b, y0 - 18, x_b,
                              year_y[years[i + 1]] - 18, stroke=INK, sw=1.8))
        bx, by = x_a + 2, y0 - 42
        spine.append(rect(bx, by, 54, 22, BOX, stroke=GRID, sw=1.0, rx=3))
        spine.append(text(bx + 27, by + 15.5, y, size=12.5, anchor="middle",
                          weight="bold"))

    ly = max_bottom + 5
    legend = []
    for i, fam in enumerate(fam_order):
        cx = MARGIN + i * fam_sp
        legend.append(f'<circle cx="{cx:.1f}" cy="{ly - 4:.1f}" r="3.6" '
                      f'fill="{FAMILY_COLOR[fam]}"/>')
        legend.append(text(cx + 10, ly, fam, size=11.5, fill=SUB))
    if underline:
        legend.append(line(MARGIN, ly + 20, MARGIN + 34, ly + 20, stroke=INK, sw=0.9))
        legend.append(text(MARGIN + 42, ly + 24, "下划线：相对前代改动视觉结构", size=11.5,
                           fill=SUB))
        for i, s_ in enumerate(note):
            legend.append(text(MARGIN, ly + 44 + i * 17, s_, size=11, fill=MUTE))

    H = ly + (44 + 17 * len(note) if underline else 10) + 2
    out = out + spine + cols + legend
    out[0] = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
              f'viewBox="0 0 {W} {H}" font-family="{FONT}">')
    body = "\n".join(out) + "\n</svg>\n"
    (OUT / fname).write_text(body, encoding="utf-8")
    print(f"wrote {fname}  {W}x{H}  {len(groups)} 列  {len(rows)} 个版名  "
          f"{sum(1 for r in rows if r[5])} 个下划线")


if __name__ == "__main__":
    build(
        OPEN,
        "开源 MLLM 的版本发布时间线",
        "按年份与半年分列，列内按发布月排列；每名前的色点标识家族。",
        ["LLaVA", "Qwen", "InternVL", "MiniCPM", "Molmo", "Gemma"],
        [],
        "timeline_open.svg",
        underline=False)

    build(
        CLOSED,
        "闭源 MLLM 理解线的版本发布时间线",
        "按年份与半年分列，列内按发布月排列；每名前的色点标识家族。",
        ["Claude", "GPT", "Gemini"],
        [],
        "timeline_closed.svg",
        underline=False)
