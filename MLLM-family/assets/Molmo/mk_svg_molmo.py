#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate three technical diagrams for 05-Molmo.md, following the
visual convention of assets/LLaVA, assets/Qwen-VL, assets/InternVL:
white background, #EEF2F7 stage boxes, #F58518 train-state, #D5D9DF frozen,
PingFang font stack, in-figure annotations and a bottom legend.
"""

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#666"
BOX = "#EEF2F7"
POST = "#F6EEDF"
TRAIN = "#F58518"
FROZEN = "#D5D9DF"
GRID = "#9FB3C8"
ACCENT = "#4C78A8"


def head(w, h, title, subtitle=None):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" font-family="{FONT}">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="40" y="34" font-size="15" text-anchor="start" '
           f'fill="{INK}" font-weight="bold">{title}</text>']
    if subtitle:
        out.append(f'<text x="40" y="58" font-size="12" text-anchor="start" '
                   f'fill="{SUB}" font-weight="normal">{subtitle}</text>')
    return out


def rect(x, y, w, h, fill, stroke=INK, sw=1.2, rx=6, dash=None, op=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' fill-opacity="{op}"' if op else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"'
            f'{o} stroke="{stroke}" stroke-width="{sw}" rx="{rx}"{d}/>')


def text(x, y, s, size=11, anchor="middle", fill=INK, weight="normal"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'fill="{fill}" font-weight="{weight}">{s}</text>')


def arrow(x1, y, x2, label=None, ly=None):
    out = [f'<line x1="{x1}" y1="{y}" x2="{x2 - 7}" y2="{y}" stroke="{INK}" '
           f'stroke-width="1.3"/>',
           f'<polygon points="{x2},{y} {x2 - 8},{y - 3.5} {x2 - 8},{y + 3.5}" '
           f'fill="{INK}"/>']
    if label:
        out.append(text((x1 + x2) / 2, ly if ly else y - 8, label,
                        size=10, fill=MUTE))
    return out


def grid_panel(x, y, s, n, hi=None, sw=1.4):
    """A square with an n×n grid; cell (0,0) or `hi` highlighted."""
    out = [rect(x, y, s, s, BOX, sw=sw)]
    step = s / n
    for k in range(1, n):
        out.append(f'<line x1="{x + k * step}" y1="{y}" x2="{x + k * step}" '
                   f'y2="{y + s}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<line x1="{x}" y1="{y + k * step}" x2="{x + s}" '
                   f'y2="{y + k * step}" stroke="{GRID}" stroke-width="1"/>')
    if hi is not None:
        cx, cy_ = hi
        out.append(rect(x + cx * step, y + cy_ * step, step, step, TRAIN,
                        stroke="none", sw=0, rx=0, op="0.28"))
    return out


def swatch(x, y, fill, label, stroke=INK, dash=None):
    return [f'<rect x="{x}" y="{y}" width="22" height="14" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1" rx="3"'
            + (f' stroke-dasharray="{dash}"' if dash else "") + '/>',
            text(x + 30, y + 12, label, size=12, anchor="start", fill=INK)]


# ---------------------------------------------------------------- diagram 1
def pointing_head():
    W, H = 1180, 512
    o = head(W, H, "三级指向头：候选集逐级收缩（MolmoPoint → Molmo 3）",
             "每级以当前 token 的隐状态经线性层得 query，与该级候选 key 取内积后 argmax；"
             "下一级的候选集由上一级选中区域决定")
    yc, bh = 96, 104
    cy = yc + bh / 2

    o.append(rect(40, yc + 16, 100, 72, BOX))
    o += [text(90, yc + 48, "隐状态", size=11),
          text(90, yc + 70, "h", size=13)]

    o += arrow(144, cy, 172)
    o.append(rect(174, yc + 25, 100, 54, POST))
    o += [text(224, yc + 48, "W h", size=12),
          text(224, yc + 66, "query", size=10.5, fill=MUTE)]
    o += arrow(278, cy, 306)

    levels = [
        (310, "L1  patch 级", "候选 725 个视觉 token", "+ 1 个 stop 类",
         "key 512 维 · 1D RoPE", BOX),
        (560, "L2  subpatch 级", "候选 2×2 个 ViT patch", "共 4 个",
         "key 512 维", BOX),
        (810, "L3  location 级", "候选 4×4 个位置", "共 16 个",
         "key 32 维", BOX),
    ]
    for x, name, l1, l2, l3, fill in levels:
        o.append(rect(x, yc, 214, bh, fill))
        o += [text(x + 107, yc + 28, name, size=12, weight="bold"),
              text(x + 107, yc + 52, l1, size=10.5, fill="#444"),
              text(x + 107, yc + 70, l2, size=10.5, fill="#444"),
              text(x + 107, yc + 94, l3, size=10.5, fill=ACCENT)]

    o += arrow(528, cy, 556)
    o += arrow(778, cy, 806)

    o += arrow(1028, cy, 1054)
    o.append(rect(1056, yc + 28, 48, 48, "#FCE9D6", stroke="#B85C0F"))
    o += [text(1080, yc + 48, "3.5", size=12, fill=INK, weight="bold"),
          text(1080, yc + 64, "px", size=10, fill=MUTE)]

    # 候选收缩写在两个框之间的下方，避免压线
    o.append(text(543, yc + bh + 20, "725 → 4", size=10.5, fill=ACCENT))
    o.append(text(793, yc + bh + 20, "4 → 16", size=10.5, fill=ACCENT))

    # --- granularity inset -------------------------------------------------
    o.append(text(40, 250, "三次缩放：每一级的候选框落在上一级选中的格内",
                  size=12, anchor="start", fill=INK, weight="bold"))

    s = 150
    x0, y0 = 62, 272
    panels = [
        (1, None, "L1  整个视觉 token", "28×28 px，候选 725 个"),
        (2, (0, 0), "L2  该 token 内的 2×2 个 ViT patch", "每格 14×14 px，候选 4 个"),
        (4, (0, 0), "L3  该 patch 内的 4×4 个位置", "每格 3.5×3.5 px，候选 16 个"),
    ]
    xs = []
    for i, (n, hi, cap, sub) in enumerate(panels):
        x = x0 + i * (s + 96)
        xs.append(x)
        if i:
            o += arrow(x - 96 + 12, y0 + s / 2, x - 14)
        o += grid_panel(x, y0, s, n, hi=hi)
        o += [text(x + s / 2, y0 + s + 24, cap, size=11),
              text(x + s / 2, y0 + s + 42, sub, size=10.5, fill=MUTE)]

    # --- stop class note ---------------------------------------------------
    o.append(rect(860, 262, 280, 150, "white", stroke="#999", sw=1, dash="4,3"))
    o += [text(880, 288, "stop 类只出现在 L1", size=11.5, anchor="start",
               weight="bold"),
          text(880, 310, "分数恒为 0，选中即结束点列表", size=10.5, anchor="start",
               fill=MUTE),
          text(880, 328, "L2 与 L3 无 stop 类", size=10.5, anchor="start",
               fill=MUTE),
          text(880, 356, "存在置信度 p = 1 − P(stop)，取首个", size=10.5,
               anchor="start", fill=MUTE),
          text(880, 374, "grounding 元素处；阈值默认 0.50", size=10.5,
               anchor="start", fill=MUTE),
          text(880, 392, "p>0.50 至少输出一个，否则返回无匹配", size=10.5,
               anchor="start", fill=MUTE)]

    o.append(text(40, 496, "候选数按 1024² 输入、默认 8 crop 计；推理 24 crop 时视觉 token 为 1,960",
                  size=11, anchor="start", fill=SUB))
    o.append('</svg>')
    return "\n".join(o)


# ---------------------------------------------------------------- diagram 2
def training_stages():
    W, H = 1030, 540
    o = head(W, H, "三代训练阶段与阶段规模（主线均无 RL）",
             "三代共用三列阶段位；虚线空槽表示该代没有这一阶段，浅橙为扩展序列与视频帧数的独立阶段")
    bw, bh, gap = 210, 96, 40
    x0 = 132
    rows = [
        ("Molmo", 96, [
            ("Pre-training", "PixMo-Cap 全参数", "22.3k 步 · batch 128", BOX),
            ("混合 SFT", "PixMo 七套 + 16 学术集", "采样率 ∝ 规模的平方根", POST),
            None,
        ], "2 阶段"),
        ("Molmo 2", 226, [
            ("图像预训练", "caption 60 / pointing 30", "32k 步 · batch 128", BOX),
            ("联合 SFT", "图像 + 视频 + 多图", "30k 步 · seq 16,384", POST),
            ("长上下文 SFT", "帧上限 384", "2k 步 · seq 36,864", "#FCE9D6"),
        ], "3 阶段"),
        ("Molmo 3", 356, [
            ("图像阶段", "caption + 几何 + 指向", "32,322 步 · seq 4,096", BOX),
            ("联合阶段", "视频 + 多图 + 新几何", "57,437 步 · seq 16,384", POST),
            None,
        ], "2 阶段"),
    ]

    # column headers
    heads = ["图像预训练", "联合阶段（SFT）", "长上下文阶段"]
    for i, hlabel in enumerate(heads):
        cx = x0 + i * (bw + gap) + bw / 2
        o.append(text(cx, 84, hlabel, size=11, fill=MUTE))

    for name, y, stages, note in rows:
        o.append(text(110, y + bh / 2 + 5, name, size=13, anchor="end",
                      weight="bold"))
        for i, st in enumerate(stages):
            x = x0 + i * (bw + gap)
            if st is None:
                o.append(rect(x, y, bw, bh, "white", stroke="#BBB", sw=1.1,
                              rx=6, dash="5,4"))
                o.append(text(x + bw / 2, y + bh / 2 + 4, "无此阶段", size=10.5,
                              fill="#AAA"))
                continue
            t, l1, l2, fill = st
            if i:
                o += arrow(x - gap + 6, y + bh / 2, x - 6)
            o.append(rect(x, y, bw, bh, fill))
            o += [text(x + bw / 2, y + 28, t, size=12, weight="bold"),
                  text(x + bw / 2, y + 53, l1, size=10.5, fill="#444"),
                  text(x + bw / 2, y + 74, l2, size=10.5, fill=ACCENT)]
        o.append(text(20, y + bh / 2 + 34, note, size=10, anchor="start",
                      fill=MUTE))

    o.append(text(40, 496, "方框内第二行为数据构成，第三行为步数、序列长度或采样设定",
                  size=11, anchor="start", fill=SUB))

    ly = 516
    o += swatch(x0, ly, BOX, "预训练")
    o += swatch(x0 + 150, ly, POST, "SFT 或联合阶段")
    o += swatch(x0 + 360, ly, "#FCE9D6", "长上下文阶段")
    o += swatch(x0 + 560, ly, "white", "该代无此阶段", stroke="#BBB", dash="5,4")
    o.append('</svg>')
    return "\n".join(o)


# ---------------------------------------------------------------- diagram 3
def motion_pipeline():
    W, H = 1240, 316
    o = head(W, H, "MolmoMotion-1M 的标注流水线（八步，四段）",
             "从文本查询到世界坐标系下的米制轨迹；几何化一段将 2D 像素点提升到三维并平滑，"
             "末步按物体运动量重新切分 clip")
    bw, bh, gap = 132, 88, 16
    steps = [
        ("LLM", "抽取物体短语", "自由文本", BOX),
        ("MolmoPoint", "2D 定位", "三级指向 token", BOX),
        ("SAM3", "实例掩码", "像素级分割", BOX),
        ("K-means", "取 100 个点", "掩码内采样", BOX),
        ("AllTracker", "跨帧 2D 跟踪", "点轨迹", POST),
        ("ViPE", "度量深度与位姿", "提升到世界系", POST),
        ("MAD 过滤", "离群剔除", "深度平滑", POST),
        ("重新切分", "按物体运动量", "定稿 clip", "#FCE9D6"),
    ]
    y = 96
    for i, (t, l1, l2, fill) in enumerate(steps):
        x = 40 + i * (bw + gap)
        if i:
            o += arrow(x - gap + 3, y + bh / 2, x - 3)
        o.append(rect(x, y, bw, bh, fill))
        o += [text(x + bw / 2, y + 24, t, size=11.5, weight="bold"),
              text(x + bw / 2, y + 46, l1, size=10.5, fill="#444"),
              text(x + bw / 2, y + 65, l2, size=10, fill=ACCENT)]

    # group brackets under the row
    groups = [("① 文本定位", 0, 2), ("② 掩码与采样", 2, 4),
              ("③ 几何化", 4, 7), ("④ 切分", 7, 8)]
    by = y + bh + 12
    for label, a, b in groups:
        xa = 40 + a * (bw + gap)
        xb = 40 + (b - 1) * (bw + gap) + bw - 1
        o.append(f'<path d="M {xa} {by} L {xa} {by + 10} L {xb} {by + 10} '
                 f'L {xb} {by}" fill="none" stroke="{ACCENT}" '
                 f'stroke-width="1.2"/>')
        o.append(text((xa + xb) / 2, by + 30, label, size=11, fill=ACCENT))

    ly = 262
    o += swatch(40, ly, BOX, "文本与 2D 处理")
    o += swatch(230, ly, POST, "几何化（世界坐标系）")
    o += swatch(470, ly, "#FCE9D6", "切分与定稿")
    o.append('</svg>')
    return "\n".join(o)


# ---------------------------------------------------------------- diagram 4
def lineage():
    W, H = 1060, 560
    o = head(W, H, "Molmo 主线与派生分支的底座关系",
             "实线箭头为权重初始化或全参数微调的来源，虚线表示只延续数据与生成管线；"
             "MolmoWeb 2 不含 Molmo 的 encoder 与 connector")
    bw, bh = 176, 62

    def box(x, y, title, sub, fill, dashed=False):
        return [rect(x, y, bw, bh, fill, dash="5,4" if dashed else None),
                text(x + bw / 2, y + 28, title, size=12.5, weight="bold"),
                text(x + bw / 2, y + 48, sub, size=10, fill=MUTE)]

    def spine(x, y1, y2, color=INK):
        tail = (f'<polygon points="{x},{y2 + 8} {x - 3.5},{y2} {x + 3.5},{y2}" '
                f'fill="{color}"/>')
        return [f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" stroke="{color}" '
                f'stroke-width="1.3"/>', tail]

    main = [(60, "Molmo", "2024-09"), (300, "Molmo 2", "2025-12"),
            (540, "Molmo 3", "2026-12")]
    for x, t, d in main:
        o += box(x, 84, t, d, BOX)
    o += arrow(240, 115, 296)
    o += arrow(480, 115, 536)

    o += box(60, 260, "MolmoAct", "2025-08 · Molmo 架构与 caption 配方", POST)
    o += box(300, 260, "MolmoAct2", "2026-05 · Molmo2-ER", POST)
    o += box(520, 260, "MolmoWeb", "2026-03 · Molmo 2 单图 ckpt", POST)
    o += box(740, 260, "MolmoMotion", "2026-06 · Molmo2-4B-Pretrain", POST)
    o += box(520, 386, "MolmoWeb 2", "2026-12 · Qwen3.5 全参数微调", "#FCE9D6",
             dashed=True)

    # Molmo -> MolmoAct
    o += spine(148, 146, 252)
    # Molmo 2 -> MolmoAct2 / MolmoWeb / MolmoMotion, via one bus
    bus = 210
    o.append(f'<path d="M 388 146 L 388 {bus} L 828 {bus}" fill="none" '
             f'stroke="{INK}" stroke-width="1.3"/>')
    for xc in (388, 608, 828):
        o += spine(xc, bus, 252)
    # MolmoWeb -> MolmoWeb 2, data pipeline only
    o.append(f'<line x1="608" y1="322" x2="608" y2="378" stroke="#999" '
             f'stroke-width="1.3" stroke-dasharray="5,4"/>')
    o.append('<polygon points="608,386 604.5,378 611.5,378" fill="#999"/>')
    o.append(text(626, 358, "仅延续数据与生成管线", size=10, anchor="start",
                  fill=MUTE))

    ly = H - 44
    o += swatch(60, ly, BOX, "主线")
    o += swatch(240, ly, POST, "衍生自 Molmo 的变体")
    o += swatch(620, ly, "#FCE9D6", "无 Molmo 主干的例外", stroke="#BBB",
                dash="5,4")
    o.append('</svg>')
    return "\n".join(o)


if __name__ == "__main__":
    import pathlib
    out = pathlib.Path(__file__).resolve().parent
    for name, fn in [("molmo_pointing_head.svg", pointing_head),
                     ("molmo_training_stages.svg", training_stages),
                     ("molmo_motion_pipeline.svg", motion_pipeline),
                     ("molmo_lineage.svg", lineage)]:
        (out / name).write_text(fn() + "\n", encoding="utf-8")
        print("wrote", out / name)
