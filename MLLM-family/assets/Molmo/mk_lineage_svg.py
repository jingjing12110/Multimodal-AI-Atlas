#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate assets/Molmo/molmo_lineage.svg (Molmo 主线与派生分支的底座关系).

Layout rules for this figure (2026-12-07 revision):
  - title and subtitle centred on the canvas
  - 4-column grid, 168 px boxes, 40 px gutter; margins 44 px on both sides
  - line-style legend in the top-right corner where the graph leaves a hole,
    colour legend as a single bottom row
"""

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#666"
BOX = "#EEF2F7"
POST = "#F6EEDF"
EXC = "#FCE9D6"
ACCENT = "#4C78A8"
DASH_STROKE = "#999"


def rect(x, y, w, h, fill, stroke=INK, sw=1.2, rx=6, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"'
            f' stroke="{stroke}" stroke-width="{sw}" rx="{rx}"{d}/>')


def text(x, y, s, size=11, anchor="middle", fill=INK, weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{fill}" font-weight="{weight}">{s}</text>')


def arrow(x1, y, x2):
    return [f'<line x1="{x1}" y1="{y}" x2="{x2 - 7}" y2="{y}" stroke="{INK}" '
            f'stroke-width="1.3"/>',
            f'<polygon points="{x2},{y} {x2 - 8},{y - 3.5} {x2 - 8},{y + 3.5}" '
            f'fill="{INK}"/>']


def spine(x, y1, y2, color=INK):
    return [f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2 - 1}" stroke="{color}" '
            f'stroke-width="1.3"/>',
            f'<polygon points="{x},{y2} {x - 3.5},{y2 - 8} {x + 3.5},{y2 - 8}" '
            f'fill="{color}"/>']


def build():
    W, H = 880, 370
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<rect width="100%" height="100%" fill="white"/>',
         text(W / 2, 24, "Molmo 主线与派生分支的底座关系", size=15,
              weight="bold"),
         text(W / 2, 46,
              "MolmoWeb 2 不含 Molmo 的 encoder 与 connector，只延续 "
              "MolmoWeb 的数据与生成管线", size=12, fill=SUB)]

    bw, bh = 168, 56
    cols = [44, 252, 460, 668]
    cen = [x + bw / 2 for x in cols]

    def box(x, y, title, sub, fill, dashed=False):
        return [rect(x, y, bw, bh, fill, dash="5,4" if dashed else None),
                text(x + bw / 2, y + 24, title, size=12.5, weight="bold"),
                text(x + bw / 2, y + 43, sub, size=9.5, fill=MUTE)]

    # ---- main line -------------------------------------------------------
    y0 = 72
    main = [(cols[0], "Molmo", "2024-09"),
            (cols[1], "Molmo 2", "2025-12"),
            (cols[2], "Molmo 3", "2026-12")]
    for x, t, d in main:
        o += box(x, y0, t, d, BOX)
    cy = y0 + bh / 2
    o += arrow(cols[0] + bw, cy, cols[1])
    o += arrow(cols[1] + bw, cy, cols[2])

    # ---- line-style legend in the empty top-right corner ------------------
    lx = cols[3] + 8
    o += [f'<line x1="{lx}" y1="84" x2="{lx + 26}" y2="84" stroke="{INK}" '
          f'stroke-width="1.3"/>',
          f'<polygon points="{lx + 30},84 {lx + 22},80.5 {lx + 22},87.5" '
          f'fill="{INK}"/>',
          text(lx + 38, 88, "权重来源或全参数微调", size=9.5, anchor="start",
               fill=MUTE),
          f'<line x1="{lx}" y1="108" x2="{lx + 30}" y2="108" '
          f'stroke="{DASH_STROKE}" stroke-width="1.3" stroke-dasharray="5,4"/>',
          text(lx + 38, 112, "仅延续数据与生成管线", size=9.5, anchor="start",
               fill=MUTE)]

    # ---- derivatives -----------------------------------------------------
    y1 = 184
    o += box(cols[0], y1, "MolmoAct", "2025-08 · Molmo 架构与 caption", POST)
    o += box(cols[1], y1, "MolmoAct2", "2026-05 · Molmo2-ER", POST)
    o += box(cols[2], y1, "MolmoWeb", "2026-03 · Molmo 2 单图 ckpt", POST)
    o += box(cols[3], y1, "MolmoMotion", "2026-06 · Molmo2-4B-Pretrain", POST)

    # Molmo -> MolmoAct
    o += spine(cen[0], y0 + bh, y1)

    # Molmo 2 -> MolmoAct2 / MolmoWeb / MolmoMotion over one bus
    bus = 158
    o.append(f'<path d="M {cen[1]} {y0 + bh} L {cen[1]} {bus} L {cen[3]} {bus}" '
             f'fill="none" stroke="{INK}" stroke-width="1.3"/>')
    for xc in (cen[1], cen[2], cen[3]):
        o += spine(xc, bus, y1)

    # MolmoWeb -> MolmoWeb 2, data pipeline only
    y2 = 274
    o += box(cols[2], y2, "MolmoWeb 2", "2026-12 · Qwen3.5 全参数微调", EXC,
             dashed=True)
    o += [f'<line x1="{cen[2]}" y1="{y1 + bh}" x2="{cen[2]}" y2="{y2 - 1}" '
          f'stroke="{DASH_STROKE}" stroke-width="1.3" stroke-dasharray="5,4"/>',
          f'<polygon points="{cen[2]},{y2} {cen[2] - 3.5},{y2 - 8} '
          f'{cen[2] + 3.5},{y2 - 8}" fill="{DASH_STROKE}"/>']

    # ---- colour legend ---------------------------------------------------
    ly = 344

    def swatch(x, fill, label, stroke=INK, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return [f'<rect x="{x}" y="{ly}" width="20" height="13" fill="{fill}" '
                f'stroke="{stroke}" stroke-width="1" rx="3"{d}/>',
                text(x + 26, ly + 11, label, size=10.5, anchor="start")]

    o += swatch(44, BOX, "主线")
    o += swatch(164, POST, "衍生自 Molmo 的变体")
    o += swatch(392, EXC, "无 Molmo 主干的例外", stroke="#BBB", dash="5,4")

    o.append('</svg>')
    return "\n".join(o)


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).resolve().parent / "molmo_lineage.svg"
    out.write_text(build() + "\n", encoding="utf-8")
    print("wrote", out)
