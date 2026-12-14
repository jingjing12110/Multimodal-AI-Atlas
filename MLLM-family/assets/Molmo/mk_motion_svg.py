#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate assets/Molmo/molmo_motion_pipeline.svg (MolmoMotion-1M 标注流水线).

Layout rules for this figure (2026-12-07 revision):
  - title and subtitle centred on the canvas
  - eight 95 px boxes, 13 px gutter, symmetric 34.5 px side margins
  - group brackets sit 11 px below the box row, colour legend one row at the
    bottom; nothing is padded to a fixed canvas size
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


def rect(x, y, w, h, fill, stroke=INK, sw=1.2, rx=6, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"'
            f' stroke="{stroke}" stroke-width="{sw}" rx="{rx}"{d}/>')


def text(x, y, s, size=11, anchor="middle", fill=INK, weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{fill}" font-weight="{weight}">{s}</text>')


def arrow(x1, y, x2):
    return [f'<line x1="{x1}" y1="{y}" x2="{x2 - 6}" y2="{y}" stroke="{INK}" '
            f'stroke-width="1.3"/>',
            f'<polygon points="{x2},{y} {x2 - 7},{y - 3.2} {x2 - 7},{y + 3.2}" '
            f'fill="{INK}"/>']


def build():
    bw, bh, gap = 95, 78, 13
    x0, y = 34.5, 66
    W = int(round(2 * x0 + 8 * bw + 7 * gap))
    H = 222

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<rect width="100%" height="100%" fill="white"/>',
         text(W / 2, 24, "MolmoMotion-1M 的标注流水线（八步，四段）", size=15,
              weight="bold"),
         text(W / 2, 46,
              "从文本查询到世界坐标系下的米制轨迹，末步按物体运动量重新切分 clip",
              size=12, fill=SUB)]

    steps = [
        ("LLM", "抽取物体短语", "自由文本", BOX),
        ("MolmoPoint", "2D 定位", "三级指向 token", BOX),
        ("SAM 3", "实例掩码", "像素级分割", BOX),
        ("K-means", "取 100 个点", "掩码内采样", BOX),
        ("AllTracker", "跨帧 2D 跟踪", "点轨迹与可见性", POST),
        ("ViPE", "度量深度与位姿", "提升到世界系", POST),
        ("MAD 过滤", "离群剔除", "深度平滑", POST),
        ("重新切分", "按物体运动量", "定稿 clip", EXC),
    ]
    for i, (t, l1, l2, fill) in enumerate(steps):
        x = x0 + i * (bw + gap)
        if i:
            o += arrow(x - gap, y + bh / 2, x - 2)
        o.append(rect(x, y, bw, bh, fill))
        o += [text(x + bw / 2, y + 23, t, size=11.5, weight="bold"),
              text(x + bw / 2, y + 45, l1, size=10.5, fill="#444"),
              text(x + bw / 2, y + 63, l2, size=10, fill=ACCENT)]

    # ---- group brackets --------------------------------------------------
    groups = [("① 文本定位", 0, 2), ("② 掩码与采样", 2, 4),
              ("③ 几何化", 4, 7), ("④ 切分", 7, 8)]
    by = y + bh + 11
    for label, a, b in groups:
        xa = x0 + a * (bw + gap)
        xb = x0 + (b - 1) * (bw + gap) + bw
        o.append(f'<path d="M {xa} {by} L {xa} {by + 8} L {xb} {by + 8} '
                 f'L {xb} {by}" fill="none" stroke="{ACCENT}" '
                 f'stroke-width="1.1"/>')
        o.append(text((xa + xb) / 2, by + 25, label, size=11, fill=ACCENT))

    # ---- colour legend ---------------------------------------------------
    ly = H - 26

    def swatch(x, fill, label):
        return [f'<rect x="{x}" y="{ly}" width="18" height="12" fill="{fill}" '
                f'stroke="{INK}" stroke-width="1" rx="3"/>',
                text(x + 24, ly + 10, label, size=10.5, anchor="start")]

    o += swatch(x0, BOX, "文本与 2D 处理")
    o += swatch(x0 + 176, POST, "几何化（世界坐标系）")
    o += swatch(x0 + 390, EXC, "切分与定稿")

    o.append('</svg>')
    return "\n".join(o)


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).resolve().parent / "molmo_motion_pipeline.svg"
    out.write_text(build() + "\n", encoding="utf-8")
    print("wrote", out)
