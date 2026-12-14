#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""molmo_training_stages.svg —— 05-Molmo §2 的示意图：三代训练阶段与阶段规模。

事实来源：
- Molmo Table 6：预训练 22.3k 步、batch 128；微调 batch 256、步数 30k/30k/32k/20k
  （1B-E / 7B-D / 7B-O / 72B，即 20k–32k 随尺寸而异）；正文记预训练与微调的最大序列
  长度均为 2,304。SFT 数据为 PixMo 七套加开源学术集，按规模平方根采样。
- Molmo 2 §3.1：预训练 32k 步、batch 128、caption 60% / image pointing 30% / NLP 10%，
  约 4 epoch；联合 SFT 30k 步、batch 128、seq 16,384；长上下文 SFT 2k 步、seq 36,864、
  F=384，用 8 卡 context parallelism 与 Ulysses attention。类别内按数据集规模平方根采样。
- Molmo 3 Appendix C.3/C.4 与 Table 26：Stage 1 图像独训，32,322 步、packed 4,096
  token、global batch 128、12.9M 样本；Stage 2 加视频与多图，57,437 步、seq 16,384、
  至多 8 图或 128 帧、40.5M 次抽样（22.3M 不重复）。D.13 明确 Molmo 3 无长上下文阶段。
- 三代主线均无 RL：三份原文全文检索 reinforcement / RLHF / PPO / GRPO 均无对应训练阶段。
"""

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#666"
BOX = "#EEF2F7"
POST = "#F6EEDF"
ACCENT = "#4C78A8"
LONG = "#FCE9D6"
EMPTY = "#BBB"

W, H = 748, 322
CX = W / 2

COLX = [96, 312, 528]       # 三列左边界
CW = 196                    # 列宽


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


def arrow(x1, y, x2):
    return [f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2 - 5:.1f}" y2="{y:.1f}" '
            f'stroke="{INK}" stroke-width="1.2"/>',
            f'<polygon points="{x2:.1f},{y:.1f} {x2 - 5:.1f},{y - 2.8:.1f} '
            f'{x2 - 5:.1f},{y + 2.8:.1f}" fill="{INK}"/>']


ROWS = [
    ("Molmo", [
        ("Pre-training", "PixMo-Cap 单套，全参数", "22.3k 步 · batch 128", BOX),
        ("混合 SFT", "PixMo 七套 + 16 个学术集", "20k–32k 步 · batch 256", POST),
        None,
    ]),
    ("Molmo 2", [
        ("图像预训练", "caption 60 / pointing 30 / 文本 10",
         "32k 步 · batch 128", BOX),
        ("联合 SFT", "图像 + 视频 + 多图", "30k 步 · seq 16,384", POST),
        ("长上下文 SFT", "帧上限 384", "2k 步 · seq 36,864", LONG),
    ]),
    ("Molmo 3", [
        ("图像阶段 Stage 1", "9 类技能，caption 27.7% / 内参 21.0%",
         "32,322 步 · seq 4,096", BOX),
        ("联合阶段 Stage 2", "视频 + 多图 + 新几何，8 图或 128 帧",
         "57,437 步 · seq 16,384", POST),
        None,
    ]),
]

BH, GAPY = 56, 15
Y0 = 78


def build():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
         f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
         '<rect width="100%" height="100%" fill="white"/>',
         t(CX, 26, "三代训练阶段与阶段规模（主线均无 RL）", size=15,
           weight="bold"),
         t(CX, 46,
           "三代共用三列阶段位；虚线空槽表示该代没有这一阶段。"
           "方框三行依次为阶段名、数据构成、步数与序列设置",
           size=10.5, fill=SUB)]

    # 列标题
    for i, lab in enumerate(["图像预训练", "联合阶段（SFT）", "长上下文阶段"]):
        o.append(t(COLX[i] + CW / 2, 70, lab, size=10, fill=MUTE))

    for r, (name, stages) in enumerate(ROWS):
        y = Y0 + r * (BH + GAPY)
        cy = y + BH / 2
        o.append(t(COLX[0] - 12, cy + 4, name, size=12, anchor="end",
                   weight="bold"))
        for i, st in enumerate(stages):
            x = COLX[i]
            if st is None:
                o.append(rect(x, y, CW, BH, "white", stroke=EMPTY, sw=1.0,
                              dash="4,3"))
                o.append(t(x + CW / 2, cy + 3.5, "无此阶段", size=9.5,
                           fill="#AAA"))
                continue
            title, l1, l2, fill = st
            o.append(rect(x, y, CW, BH, fill))
            if i:
                o += arrow(x - 11, cy, x - 3)
            o.append(t(x + CW / 2, y + 17, title, size=10.5, weight="bold"))
            o.append(t(x + CW / 2, y + 32, l1, size=8.5, fill="#333"))
            o.append(t(x + CW / 2, y + 46, l2, size=8.5, fill=ACCENT))

    # ---------------------------------------------------------------- 脚注
    o.append(t(26, H - 30,
               "Molmo 的序列长度 2,304 出自正文，预训练与微调两步同设；"
               "Molmo 3 在 D.13 明确省去长上下文阶段以控制算力。",
               size=8.5, anchor="start", fill=SUB))

    # 配色图例
    ly = H - 12
    for k, (fill, lab, dash) in enumerate([
            (BOX, "预训练", None),
            (POST, "SFT / 联合阶段", None),
            (LONG, "长上下文", None),
            ("white", "无此阶段", "4,3")]):
        lx = 26 + k * 150
        o.append(rect(lx, ly - 9, 16, 10, fill,
                      stroke=EMPTY if dash else INK, sw=0.9, rx=2, dash=dash))
        o.append(t(lx + 21, ly, lab, size=8.5, anchor="start", fill=SUB))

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
