#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""molmo_pointing_head.svg —— 05-Molmo §1.3 的示意图：三级指向头的候选收缩。

事实来源：
- MolmoPoint §3.1–3.4：M=512；patch 级 key 由 <IMAGE> 隐状态经线性层与 Norm 得到，
  加 1D RoPE（<IMAGE> 位置对上一个 <PATCH> 选中位置，无则为 0），打分 s_p=K_p^T q_p/√M；
  no-more-points 类的 key 为固定学到的 h_done，其 RoPE 位置取 0，分数硬编码为 0。
- MolmoPoint §3.2：<SUBPATCH> 在 2×2 中选一个 ViT patch（14×14 px），<LOCATION> 用单个
  线性层在该 patch 内选 **3×3** 个位置之一，精度约 4.7 px。
- Molmo 3 Table 26：location grid 改为 **4×4**；三处 key/query 维度 512 / 512 / 32；
  subpatch 与 location key 改由 SwiGLU MLP 生成，输入为 ViT 特征上 3×3 卷积与视觉 token
  末层隐状态之和。stop 类概率作 presence 置信度，阈值默认 0.50；mask 分辨率 3.5 px。
"""

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#666"
BOX = "#EEF2F7"
POST = "#F6EEDF"
ACCENT = "#4C78A8"
TRAIN = "#F58518"

W, H = 812, 336
CX = W / 2


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def t(x, y, s, size=11, anchor="middle", fill=INK, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}">'
            f'{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke=INK, sw=1.1, rx=4, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" '
            f'rx="{rx}"{d}/>')


def arrow(x1, y, x2, color=INK):
    return [f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2 - 5:.1f}" y2="{y:.1f}" '
            f'stroke="{color}" stroke-width="1.2"/>',
            f'<polygon points="{x2:.1f},{y:.1f} {x2 - 5:.1f},{y - 2.8:.1f} '
            f'{x2 - 5:.1f},{y + 2.8:.1f}" fill="{color}"/>']


def build():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<rect width="100%" height="100%" fill="white"/>',
         t(CX, 26, "三级指向头：候选集逐级收缩（MolmoPoint → Molmo 3）",
           size=15, weight="bold"),
         t(CX, 46,
           "每级以该级特殊 token 的隐状态乘 W 得 query，与该级候选 key 取内积后 argmax；"
           "下一级只在上一级选中区域内的候选中选",
           size=11, fill=SUB)]

    # ------------------------------------------------------------- 上排：主流程
    yc, bh = 68, 84
    cy = yc + bh / 2

    o.append(rect(26, yc + 14, 88, 56, BOX))
    o.append(t(70, yc + 36, "隐状态  h", size=10.5))
    o.append(t(70, yc + 53, "每级各一个", size=8.5, fill=MUTE))
    o += arrow(116, cy, 132)

    levels = [
        (135, 176, "L1  patch", ["候选为全部视觉 token",
                                 "1024²：8 crop 725，24 crop 1,960"]),
        (327, 166, "L2  subpatch", ["2×2 中选一个 ViT patch",
                                    "每格 14×14 px",
                                    "key 512 维"]),
        (509, 176, "L3  location", ["patch 内选一个位置",
                                    "MolmoPoint 3×3，约 4.7 px",
                                    "Molmo 3 为 4×4，3.5 px"]),
    ]
    for x, w, name, lines in levels:
        o.append(rect(x, yc, w, bh, BOX))
        o.append(t(x + w / 2, yc + 19, name, size=11, weight="bold"))
        for k, s in enumerate(lines):
            fill = ACCENT if x >= 500 and k == 1 else "#333"
            o.append(t(x + w / 2, yc + 37 + k * 15, s,
                       size=9 if x >= 500 and k == 1 else 9.5, fill=fill))

    for x in (311, 493):
        o += arrow(x, cy, x + 16)

    o += arrow(685, cy, 702)
    o.append(rect(704, yc + 20, 80, 48, "#FCE9D6", stroke="#B85C0F"))
    o.append(t(744, yc + 38, "≈ 3.5 px", size=10.5, weight="bold"))
    o.append(t(744, yc + 54, "Molmo 3 精度", size=8.5, fill=MUTE))

    o.append(t(249, yc + bh + 13, "725 → 4 → 1", size=9.5,
               fill=ACCENT))

    # ------------------------------------------------------- 下排：三级缩放示意
    o.append(t(28, 184, "三级缩放：每级候选框落在上一级选中的格内（L3 并出两种网格口径）", size=10.5,
               anchor="start", weight="bold"))

    S, y0 = 80, 194

    def panel(x, n, hi=(0, 0)):
        out = [rect(x, y0, S, S, BOX, sw=1.2, rx=3)]
        for k in range(1, n):
            p = x + k * S / n
            q = y0 + k * S / n
            out.append(f'<line x1="{p:.1f}" y1="{y0}" x2="{p:.1f}" '
                       f'y2="{y0 + S}" stroke="#9FB3C8" stroke-width="0.9"/>')
            out.append(f'<line x1="{x}" y1="{q:.1f}" x2="{x + S}" '
                       f'y2="{q:.1f}" stroke="#9FB3C8" stroke-width="0.9"/>')
        cw = S / n
        out.append(f'<rect x="{x + hi[1] * cw:.1f}" y="{y0 + hi[0] * cw:.1f}" '
                   f'width="{cw:.1f}" height="{cw:.1f}" fill="{TRAIN}" '
                   f'fill-opacity="0.30" stroke="none"/>')
        return out

    p1 = 28
    o += panel(p1, 1)
    o.append(t(p1 + S / 2, y0 + S + 14, "L1  一个视觉 token", size=9.5))
    o.append(t(p1 + S / 2, y0 + S + 27, "28×28 px", size=9, fill=MUTE))

    p2 = 140
    o += arrow(p1 + S + 2, y0 + S / 2, p2 - 2)
    o += panel(p2, 2)
    o.append(t(p2 + S / 2, y0 + S + 14, "L2  2×2 个 ViT patch", size=9.5))
    o.append(t(p2 + S / 2, y0 + S + 27, "每格 14×14 px", size=9, fill=MUTE))

    p3 = 252
    o += arrow(p2 + S + 2, y0 + S / 2, p3 - 2)
    o += panel(p3, 4)
    o.append(t(p3 + S / 2, y0 + S + 14, "L3  Molmo 3：4×4", size=9.5))
    o.append(t(p3 + S / 2, y0 + S + 27, "每格 3.5 px", size=9, fill=MUTE))

    # MolmoPoint 的 3×3 与 Molmo 3 的 4×4 是同一级的两种口径，不接箭头
    p4 = 364
    o += panel(p4, 3)
    o.append(t(p4 + S / 2, y0 + S + 14, "L3  MolmoPoint：3×3", size=9.5))
    o.append(t(p4 + S / 2, y0 + S + 27, "每格约 4.7 px", size=9, fill=MUTE))


    # ------------------------------------------------------------ 右：stop 类
    o.append(rect(496, 194, 288, 92, "white", stroke="#999", sw=0.9,
                  dash="4,3"))
    o.append(t(510, 211, "stop 类只加在 L1", size=10.5, anchor="start",
               weight="bold"))
    for k, s in enumerate([
            "key 为固定向量 h_done，RoPE 位置取 0",
            "分数硬编码 0，选中即结束该点列表",
            "其概率 P(stop) 作 absence 分数",
            "故 presence 置信度为 1 − P(stop)，阈值 0.50"]):
        o.append(t(510, 227 + k * 13.5, s, size=9, anchor="start", fill=MUTE))

    # ---------------------------------------------------------------- 脚注
    o.append(t(28, H - 14,
               "候选数按 1024² 输入计，由官方 image_processing_molmo2.py 复算；"
               "Molmo 2 起使用该头，Molmo 本身仍输出文本坐标。",
               size=9, anchor="start", fill=SUB))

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
