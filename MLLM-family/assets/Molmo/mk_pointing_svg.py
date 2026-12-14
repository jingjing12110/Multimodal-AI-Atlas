#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""molmo_pointing.svg —— 05-Molmo §1.3 的示意图：pointing 作为文本输出接口。

事实来源：Molmo 论文 §B.2「Pointing uses an HTML-like format. (x,y) coordinates are
scaled to 0-100」，单点为 `<point x="10.0" y="10.0" alt="…">`，多点把 x1/y1 …
写成属性；Molmo 2 §3.1「compact string，image index 或秒级时间戳 + 对象 ID + 0–1000
的 x, y，分号分隔帧」。训练上限：Molmo 至多 40 个计数目标（§B.2 PixMo-Points），
Molmo 2 视频 pointing 至多 60 点（§3.2）。
"""

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")
MONO = ("SF Mono, Menlo, Consolas, " + FONT)

INK = "#222"
SUB = "#555"
MUTE = "#666"
BOX = "#EEF2F7"
CODE = "#F3F4F6"
ACCENT = "#4C78A8"
TRAIN = "#F58518"
EDGE = "#B85C0F"

# 示例点在 0–100 坐标下的位置，图与文本共用同一组数值
POINTS = [(25.0, 29.0), (71.0, 44.0), (41.0, 76.0), (80.0, 77.0)]

W, H = 800, 292
CX = W / 2


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def t(x, y, s, size=11, anchor="middle", fill=INK, weight="normal", mono=False):
    fam = f' font-family="{MONO}"' if mono else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}"'
            f'{fam}>{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke=INK, sw=1.1, rx=3, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'rx="{rx}"{d}/>')


def build():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<rect width="100%" height="100%" fill="white"/>',
         t(CX, 26, "Pointing 作为文本输出接口（Molmo / Molmo 2）",
           size=15, weight="bold"),
         t(CX, 46,
           "点以纯文本输出，按自上而下、自左向右编号；计数、解释与跟踪复用同一格式",
           size=11.5, fill=SUB)]

    # ------------------------------------------------------------- 左：点选图
    S, x0, y0 = 150, 32, 62
    o.append(rect(x0, y0, S, S, BOX, sw=1.3, rx=2))
    for i, (px, py) in enumerate(POINTS, 1):
        cx, cy = x0 + px * S / 100, y0 + py * S / 100
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="{TRAIN}" '
                 f'stroke="{EDGE}" stroke-width="1.2"/>')
        o.append(t(cx, cy + 3.2, str(i), size=9, fill="#fff", weight="bold"))

    for k, s in enumerate(["Molmo：0–100，1 位小数", "Molmo 2：0–1000"]):
        o.append(t(x0 + S / 2, y0 + S + 16 + k * 13, s, size=9.5, fill=SUB))

    # --------------------------------------------------- 上排：两种文本格式
    o.append(t(216, 62, "Molmo：HTML 风格属性", size=10.5, anchor="start",
               weight="bold"))
    o.append(rect(216, 70, 272, 58, CODE, stroke="#999", sw=0.9, rx=3))
    for k, s in enumerate([
            '<points x1="25.0" y1="29.0" x2="71.0"',
            '        y2="44.0" …',
            '        alt="apple">apple</points>']):
        o.append(t(224, 86 + k * 14, s, size=8.5, anchor="start", fill="#222",
                   mono=True))

    o.append(t(508, 62, "Molmo 2：coords 压缩串", size=10.5, anchor="start",
               weight="bold"))
    o.append(rect(508, 70, 260, 58, CODE, stroke="#999", sw=0.9, rx=3))
    for k, s in enumerate([
            '<points coords="0.0 1 250 290;',
            '   1.0 1 260 300;2.0 1 275 310">']):
        o.append(t(516, 86 + k * 14, s, size=8.5, anchor="start", fill="#222",
                   mono=True))
    o.append(t(516, 112, "帧时间戳 对象 ID  x y", size=8.5, anchor="start",
               fill=MUTE))

    # ------------------------------------------------------- 下排：计数与跟踪
    o.append(t(216, 156, "计数：编号递增，末尾 ID 即总数", size=10.5,
               anchor="start", weight="bold"))
    for k in range(4):
        cx = 224 + k * 26
        o.append(f'<circle cx="{cx}" cy="{178}" r="9" fill="{TRAIN}" '
                 f'stroke="{EDGE}" stroke-width="1.1"/>')
        o.append(t(cx, 181.5, str(k + 1), size=9, fill="#fff", weight="bold"))
        if k < 3:
            o.append(f'<line x1="{cx + 10}" y1="178" x2="{cx + 15}" y2="178" '
                     f'stroke="{EDGE}" stroke-width="1"/>')
    o.append(t(332, 182, "→ 4", size=12, anchor="start", weight="bold"))
    o.append(t(216, 200, "点选本身可正则计数，准确率略低于先点后数",
               size=9, anchor="start", fill=MUTE))

    o.append(t(508, 156, "跟踪：同一对象 ID 跨帧复现", size=10.5,
               anchor="start", weight="bold"))
    fw, fh, gap = 60, 34, 18
    for k in range(3):
        fx = 508 + k * (fw + gap)
        o.append(rect(fx, 168, fw, fh, BOX, stroke=ACCENT, sw=0.9, rx=2))
        dx = fx + 14 + k * 6
        dy = 184 - k * 4
        o.append(f'<circle cx="{dx}" cy="{dy}" r="4.2" fill="{ACCENT}"/>')
        o.append(t(fx + fw / 2, 214, f"{k * 1.0:.1f}s", size=8.5, fill=MUTE))
        if k < 2:
            o.append(f'<line x1="{fx + fw + 2}" y1="184" x2="{fx + fw + gap - 2}" '
                     f'y2="184" stroke="{ACCENT}" stroke-width="1" '
                     f'stroke-dasharray="3 2"/>')

    # ---------------------------------------------------------------- 脚注
    o.append(t(32, 262,
               "Molmo 训练至多 40 个计数目标；Molmo 2 视频 pointing 至多 60 点，"
               "并以对象 ID 承载 track。",
               size=9.5, anchor="start", fill=SUB))
    o.append(t(32, 278,
               "消融（Molmo Table 4）：纯文本坐标优于专用 location token；"
               "先点后数优于仅输出数字或先数后点。",
               size=9.5, anchor="start", fill=SUB))

    o.append('</svg>')
    return "\n".join(o)


if __name__ == "__main__":
    import sys
    s = build()
    if len(sys.argv) > 1:
        import pathlib
        p = pathlib.Path(sys.argv[1])
        p.write_text(s + "\n", encoding="utf-8")
        print("wrote", p)
    else:
        print(s)
