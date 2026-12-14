#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""molmo_crops.svg —— 05-Molmo §1.1 的示意图：重叠多裁剪与 visual token 排布。

几何取自 allenai/molmo 的 model_preprocessor.py（crop_mode="overlap-and-resize-c2"）：
base_image_input_size=336、image_patch_size=14、overlap_margins=(4,4)、max_crops=12。
每个 crop 的左右与上下各让出 4 个 patch，相邻 crop 因此重叠 8 个 patch（112 px）。
1024² 输入经 select_tiling 选中 3×3，重采样到 3×(24-8)×14 + 2×4×14 = 784 px，
拼接为 56×56 patch，2×2 池化得 28×28 = 784 token；全局图 12×12 = 144 token，
合计 928 token，与正文表格中 1024²、3×3 一行一致。
"""

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#666"
BOX = "#EEF2F7"
ACCENT = "#4C78A8"
TRAIN = "#F58518"
BAND = "#F7DDC4"
HAIR = "#DFE6EE"

CROP_PATCH = 24                      # 336 / 14
MARGIN = 4                           # overlap_margins
WINDOW = CROP_PATCH - 2 * MARGIN     # 16 patch，单个 crop 的独占宽度
TILING = 3
GRID_PATCH = TILING * WINDOW + 2 * MARGIN   # 56
GRID_TOKEN = GRID_PATCH // 2                # 28
GLOBAL_TOKEN = CROP_PATCH // 2              # 12

W, H = 800, 348
CX = W / 2


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_text(x, y, s, size=11, anchor="middle", fill=INK, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">'
            f'{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke=INK, sw=1.2, rx=3, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'rx="{rx}"{d}/>')


def build():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<rect width="100%" height="100%" fill="white"/>',
         svg_text(CX, 26, "重叠多裁剪与 visual token 排布（Molmo）",
                  size=15, weight="bold"),
         svg_text(CX, 46,
                  "低分辨率全局图 + 至多 12 个 336² crop；相邻 crop 每侧让出 4 patch，"
                  "重叠 8 patch（112 px），重叠区特征不送入 LLM",
                  size=11.5, fill=SUB)]

    # ------------------------------------------------------------ 左：裁剪网格
    S, x0, y0 = 200, 32, 74
    u = S / GRID_PATCH                     # 每 patch 的像素

    o.append(rect(x0, y0, S, S, BOX, sw=1.3, rx=2))

    # token 粒度淡网格（每 2 patch 一条）
    for k in range(2, GRID_PATCH, 2):
        o.append(f'<line x1="{x0 + k * u:.1f}" y1="{y0}" '
                 f'x2="{x0 + k * u:.1f}" y2="{y0 + S}" stroke="{HAIR}" '
                 f'stroke-width="0.6"/>')
        o.append(f'<line x1="{x0}" y1="{y0 + k * u:.1f}" '
                 f'x2="{x0 + S}" y2="{y0 + k * u:.1f}" stroke="{HAIR}" '
                 f'stroke-width="0.6"/>')

    # 重叠带：相邻 crop 的 8 patch 公共区，用 path 画十字，避免叠加变深
    bands = []
    for k in range(1, TILING):
        p = k * WINDOW
        w = 2 * MARGIN * u
        bands.append(f'M {x0:.1f} {y0 + p * u:.1f} H {x0 + S:.1f} '
                     f'V {y0 + p * u + w:.1f} H {x0:.1f} Z')
        bands.append(f'M {x0 + p * u:.1f} {y0:.1f} V {y0 + S:.1f} '
                     f'H {x0 + p * u + w:.1f} V {y0:.1f} Z')
    o.append(f'<path d="{" ".join(bands)}" fill="{BAND}" '
             f'fill-rule="nonzero"/>')

    # 9 个 crop 窗口：crop i 覆盖 patch [16i, 16i+24)
    for i in range(TILING):
        for j in range(TILING):
            o.append(rect(x0 + j * WINDOW * u, y0 + i * WINDOW * u,
                          CROP_PATCH * u, CROP_PATCH * u, "none",
                          stroke=ACCENT, sw=0.9, rx=0, dash="4,3"))

    lcx = x0 + S / 2
    for k, s in enumerate([
            "重采样到 56×56 patch 网格",
            "尺寸按 {(i,j) : ij ≤ 12} 选取",
            "虚线 = 9 个 crop 窗口，橙色 = 重叠区"]):
        o.append(svg_text(lcx, y0 + S + 17 + k * 14, s, size=9.5, fill=SUB))

    # -------------------------------------------------------- 中：token 换算
    mx, mw = 270, 196
    rows = [
        ("单个 crop（336²）", "336² → 24×24 patch", "2×2 池化 → 12×12 = 144 token"),
        ("9 个 crop 拼接（3×3）", "56×56 patch", "2×2 池化 → 28×28 = 784 token"),
        ("全局图（336²）", "336² → 24×24 patch", "2×2 池化 → 12×12 = 144 token"),
    ]
    for k, (t, l1, l2) in enumerate(rows):
        yb = 90 + k * 57
        o.append(rect(mx, yb, mw, 46, BOX, sw=1.0, rx=3))
        o.append(svg_text(mx + 11, yb + 17, t, size=10.5, anchor="start",
                          weight="bold"))
        o.append(svg_text(mx + 11, yb + 30, l1, size=9.5, anchor="start",
                          fill="#333"))
        o.append(svg_text(mx + 11, yb + 43, l2, size=9.5, anchor="start",
                          fill=ACCENT))
        if k < 2:
            ax = mx + mw / 2
            o.append(f'<line x1="{ax:.1f}" y1="{yb + 47}" x2="{ax:.1f}" '
                     f'y2="{yb + 52}" stroke="{INK}" stroke-width="1.1"/>')
            o.append(f'<polygon points="{ax:.1f},{yb + 55} {ax - 3.2:.1f},'
                     f'{yb + 50} {ax + 3.2:.1f},{yb + 50}" fill="{INK}"/>')

    o.append(svg_text(mx + mw / 2, 90 + 2 * 57 + 46 + 15,
                      "合计 144 + 784 = 928 token", size=10.5, weight="bold"))

    # ------------------------------------------------------ 右：送入 LLM 的序列
    sx = 536                              # token 网格起点
    tx = sx - 26                          # S / E 标记
    pt, rowh = 8.0, 5.2                   # 列距、行距
    sqw, sqh = 6.0, 4.2                   # token 方格

    o.append(svg_text(sx + (GRID_TOKEN * pt + 6) / 2, 66,
                      "送入 LLM 的 token 序列", size=11.5, weight="bold"))

    def marker(y, label):
        return [rect(tx, y - 3, 20, 13, "#444", stroke="none", sw=0, rx=2),
                svg_text(tx + 10, y + 6.5, label, size=8.5, fill="#fff",
                         weight="bold")]

    def token_row(y, n):
        out = [rect(sx + c * pt, y, sqw, sqh, "#DCE6F1", stroke=ACCENT,
                    sw=0.4, rx=0.8) for c in range(n)]
        out.append(rect(sx + n * pt, y, sqw, sqh, TRAIN, stroke="#B85C0F",
                        sw=0.4, rx=0.8))
        return out

    def dots(x, y, k=3):
        return [f'<circle cx="{x:.1f}" cy="{y + i * 3.2:.1f}" r="1.1" '
                f'fill="{MUTE}"/>' for i in range(k)]

    # 全局图：12 行全画
    g0 = 74
    o += marker(g0, "S")
    for r in range(GLOBAL_TOKEN):
        o += token_row(g0 + r * rowh, GLOBAL_TOKEN)
    o.append(svg_text(sx, g0 + GLOBAL_TOKEN * rowh + 12, "全局图 144 token",
                      size=9.5, anchor="start", fill=SUB))

    e1 = g0 + GLOBAL_TOKEN * rowh + 20
    o += marker(e1, "E")

    # 高分辨率段：首 5 行 + 省略 + 末 2 行
    s2 = e1 + 20
    o += marker(s2, "S")
    top_n, bot_n = 5, 2
    for r in range(top_n):
        o += token_row(s2 + r * rowh, GRID_TOKEN)
    dy = s2 + top_n * rowh + 6
    o += dots(sx + (GRID_TOKEN // 2) * pt, dy, 3)
    o += dots(sx + GRID_TOKEN * pt, dy, 3)
    yb2 = dy + 14
    for r in range(bot_n):
        o += token_row(yb2 + r * rowh, GRID_TOKEN)

    cap = yb2 + bot_n * rowh + 12
    o.append(svg_text(sx, cap, "各 crop 按行优先拼接，784 token", size=9.5,
                      anchor="start", fill=SUB))
    o.append(svg_text(sx, cap + 13, "C = column token，标记行结构", size=9.5,
                      anchor="start", fill=MUTE))
    o += marker(cap + 22, "E")

    # ---------------------------------------------------------------- 脚注
    o.append(svg_text(32, H - 14,
                      "S/E = image start / image end。Molmo 2 与 Molmo 3 沿用同一排布："
                      "crop 378² → 27×27 patch，每 crop 196 token；视频帧 3×3 池化，"
                      "每帧 81 token。",
                      size=10, anchor="start", fill=SUB))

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
