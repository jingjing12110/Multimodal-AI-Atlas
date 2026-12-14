#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate the three cross-family diagrams for 00-overview.md.

Conventions follow assets/Molmo/mk_svg_molmo.py and the other scripted
diagrams: white background, #EEF2F7 stage boxes, #F58518 train-state,
#D5D9DF frozen, PingFang font stack, annotations inside the figure.

  token_scaling.svg       visual token 数随图像边长变化的四种契约
  training_freeze.svg     各家族预训练阶段的可训练模块
  arch_convergence.svg    encoder / connector / LLM 三槽位的平行坐标

Run:  python3 assets/common/mk_overview_figs.py
"""

import math
import pathlib

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK, SUB, MUTE = "#222", "#555", "#666"
BOX, POST, TRAIN, FROZEN = "#EEF2F7", "#F6EEDF", "#F58518", "#D5D9DF"
GRID, ACCENT = "#9FB3C8", "#4C78A8"
OUT = pathlib.Path(__file__).resolve().parent


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=12, anchor="start", fill=INK, weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{fill}" '
            f'font-weight="{weight}">{esc(s)}</text>')


def rect(x, y, w, h, fill, stroke="none", sw=1.0, rx=0, op=None):
    o = f' fill-opacity="{op}"' if op is not None else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" rx="{rx}"{o}/>')


def line(x1, y1, x2, y2, stroke=MUTE, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def head(w, h, title, subtitle=None):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" font-family="{FONT}">',
           '<rect width="100%" height="100%" fill="white"/>',
           text(w / 2, 30, title, size=16, anchor="middle", weight="bold")]
    if subtitle:
        out.append(text(w / 2, 50, subtitle, size=12, anchor="middle", fill=SUB))
    return out


def save(name, lines):
    body = "\n".join(lines) + "\n</svg>\n"
    (OUT / name).write_text(body, encoding="utf-8")
    print(f"wrote {name}  ({len(body)} bytes)")


# ---------------------------------------------------------------- 1. token 数

def label_w(s, size):
    """Rough advance width; CJK and full-width punctuation ~1em, rest ~0.55em."""
    w = 0.0
    for ch in s:
        w += 1.0 if ord(ch) > 0x2E80 else 0.55
    return w * size


def ceil_div(a, b):
    return -(-a // b)


def claude_tokens(s):
    """28 px patch 覆盖，无乘数。"""
    return ceil_div(s, 28) ** 2


def gpt_tokens(s):
    """32 px patch，patch 数乘 1.2 后上取整。"""
    return math.ceil(ceil_div(s, 32) ** 2 * 1.2)


def gemini_tile(s):
    """≤384 px 计 258；否则按 768² 切块，每块 258。"""
    if s <= 384:
        return 258
    return 258 * ceil_div(s, 768) ** 2


def token_scaling():
    W, H = 1000, 654
    X0, X1, Y0, Y1 = 108, 900, 470, 100        # 绘图区
    SMIN, SMAX, VMAX = 256, 2048, 5800

    def px(s):
        return X0 + (s - SMIN) / (SMAX - SMIN) * (X1 - X0)

    def py(v):
        return Y0 - v / VMAX * (Y0 - Y1)

    out = head(
        W, H,
        "视觉 token 数随图像边长的增长契约",
        "方形输入，边长 256 至 2,048 px。纵轴为 token 数，横轴为边长。四种契约的差异在 1,024² 处不可见，"
        "在两端才显现。")

    # 网格与坐标轴
    for v in range(0, 6000, 1000):
        out.append(line(X0, py(v), X1, py(v), stroke="#EEE" if v else "#BBB", sw=1.0))
        out.append(text(X0 - 10, py(v) + 4, f"{v:,}", size=11, anchor="end", fill=MUTE))
    for s in (256, 512, 768, 1024, 1536, 2048):
        out.append(line(px(s), Y0, px(s), Y0 + 5, stroke=MUTE))
        out.append(text(px(s), Y0 + 20, f"{s}", size=11, anchor="middle", fill=MUTE))
    out.append(text((X0 + X1) / 2, Y0 + 42, "图像边长（px，方形）", size=12,
                    anchor="middle", fill=SUB))
    out.append(text(X0 - 10, Y1 - 14, "token", size=12, anchor="end", fill=SUB))

    # Gemini 档位制：与尺寸无关的水平线
    out.append(line(X0, py(1120), X1, py(1120), stroke="#B85C0F", sw=1.6, dash="6 4"))
    out.append(text(X0 + 8, py(1120) - 8, "Gemini 4 档位制 high = 1,120", size=11,
                    fill="#B85C0F"))
    for tier, name in ((2240, "ultra_high 2,240"), (560, "medium 560"), (280, "low 280")):
        out.append(line(X0, py(tier), X1, py(tier), stroke="#E07A1F", sw=0.9, dash="2 5"))
        out.append(text(X0 + 8, py(tier) - 6, name, size=10, fill="#B85C0F"))

    # Gemini tile 阶梯
    pts = []
    for s in range(SMIN, SMAX + 1, 8):
        prev = gemini_tile(s - 8) if s > SMIN else gemini_tile(s)
        cur = gemini_tile(s)
        if prev != cur:
            pts.append((px(s), py(prev)))
            pts.append((px(s), py(cur)))
        pts.append((px(s), py(cur)))
    out.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) +
               '" fill="none" stroke="#57A39D" stroke-width="2"/>')
    out.append(text(px(1180), py(1032) - 10, "Gemini tile 制", size=11, fill="#2F6F6A"))

    # GPT 与 Claude 曲线
    for fn, color, dash in ((gpt_tokens, "#C98F42", None), (claude_tokens, "#4C78A8", None)):
        pts = [(px(s), py(fn(s))) for s in range(SMIN, SMAX + 1, 16)]
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append('<polyline points="' +
                   " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) +
                   f'" fill="none" stroke="{color}" stroke-width="2.2"{d}/>')

    # 端点标注
    for fn, color in ((claude_tokens, "#4C78A8"), (gpt_tokens, "#C98F42")):
        v = fn(2048)
        out.append(text(px(2048) - 8, py(v) + 4, f"{v:,}", size=12, anchor="end",
                        fill=color, weight="bold"))
    v = gemini_tile(2048)
    out.append(text(px(2048) - 8, py(v) - 10, f"{v:,}", size=12,
                    anchor="end", fill="#57A39D", weight="bold"))
    for s_ in (1024, 1536):
        out.append(text(px(s_) + 5, py(claude_tokens(s_)) - 8,
                        f"{claude_tokens(s_):,}", size=10, anchor="start", fill="#4C78A8"))

    # 1,024² 竖线
    out.append(line(px(1024), Y1, px(1024), Y0, stroke="#999", sw=1.0, dash="4 4"))
    out.append(text(px(1024) + 6, Y1 + 12, "1,024²", size=11, fill=MUTE))

    # 图例
    ly = 540
    items = (
        ("#4C78A8", "0", "Claude：28 px patch 覆盖，无乘数"),
        ("#C98F42", "0", "GPT（5.2 及之后）：32 px patch，patch 数 × 1.2 上取整"),
        ("#57A39D", "0", "Gemini tile 制：384 px 阈值后按 768² 切块，每块 258"),
        ("#B85C0F", "6 4", "Gemini 档位制：token 数由 media_resolution 给定，与尺寸无关"),
    )
    for i, (color, dash, label) in enumerate(items):
        y = ly + i * 24
        out.append(line(46, y - 4, 86, y - 4, stroke=color, sw=2.4,
                        dash=None if dash == "0" else dash))
        out.append(text(96, y, label, size=12, fill=SUB))

    out.append(text(46, 636,
                    "假设：方形输入、单块图像、无 tile 上限与 patch 预算截断；GPT 取 5.2 及之后的 patch 制。",
                    size=11, fill=MUTE))
    save("token_scaling.svg", out)


# ------------------------------------------------------- 2. 训练阶段冻结策略

# 每个单元为 (阶段名, ViT, connector, LLM)，取值 T 可训练 / F 冻结 / N 不适用
ROWS = [
    ("LLaVA-1.5", "LLaVA", [
        ("S1 对齐", "F", "T", "F"),
        ("S2 指令", "F", "T", "T")]),
    ("LLaVA-OneVision-2", "LLaVA", [
        ("S1 30 秒", "T", "T", "T"),
        ("S2 60 至 180 秒", "T", "T", "T"),
        ("S3 至 384 帧", "T", "T", "T"),
        ("S4 codec 重编码", "T", "T", "T")]),
    ("Qwen2.5-VL", "Qwen", [
        ("S1 视觉", "T", "F", "F"),
        ("S2 多模态", "T", "T", "T"),
        ("S3 长上下文", "T", "T", "T")]),
    ("Qwen4", "Qwen", [("未公开", None, None, None)]),
    ("InternVL 2.5", "InternVL", [
        ("S1 MLP warmup", "F", "T", "F"),
        ("S1.5 ViT（可选）", "T", "T", "F"),
        ("S2 指令", "T", "T", "T")]),
    ("InternVL3.5", "InternVL", [
        ("联合预训练", "T", "T", "T"),
        ("SFT", "T", "T", "T"),
        ("Cascade RL", "T", "T", "T")]),
    ("MiniCPM-V 4.7", "MiniCPM", [("未公开", None, None, None)]),
    ("Molmo", "Molmo", [
        ("PixMo-Cap", "T", "T", "T"),
        ("联合 SFT", "T", "T", "T")]),
    ("Molmo 3", "Molmo", [
        ("Stage 1", "T", "T", "T"),
        ("Stage 2 联合", "T", "T", "T")]),
    ("PaliGemma 2", "Gemma", [
        ("S1 224²", "T", "T", "T"),
        ("S2 448 与 896²", "T", "T", "T"),
        ("S3 任务迁移", "T", "T", "T")]),
    ("Gemma 4", "Gemma", [
        ("沿用 Gemma 3 配方", "F", "T", "T"),
        ("IT 蒸馏与 RL", "F", "T", "T")]),
]

FAMILY_COLOR = {
    "LLaVA": "#4C78A8", "Qwen": "#54A24B", "InternVL": "#B279A2",
    "MiniCPM": "#E45756", "Molmo": "#F58518", "Gemma": "#EECA3B",
}


def training_freeze():
    row_h, cell_gap = 52, 14
    sq, gap = 20, 6
    NCOL = 4
    MARGIN = 20

    stage_w = max(label_w(c[0], 10.5) for r in ROWS for c in r[2]
                  if c[1] is not None)
    swatch_w = 3 * sq + 2 * gap
    cell_w = 16 + 8 + max(stage_w, swatch_w) + 8
    name_w = max(label_w(r[0], 12.5) for r in ROWS)
    name_x = MARGIN + 14
    x_start = name_x + name_w + 22
    content_right = x_start + (NCOL - 1) * (cell_w + cell_gap) + cell_w

    title, sub = ("预训练阶段的可训练模块",
                  "每格内三个方块依次为 ViT、connector、LLM；橙为可训练，灰为冻结，"
                  "空白为该模型无此模块或未披露。")
    W = round(max(content_right + MARGIN,
                  label_w(title, 16) + 2 * MARGIN,
                  label_w(sub, 12) + 2 * MARGIN))

    top = 110                          # 首行 y
    ly = top + row_h * len(ROWS) + 20  # 图例行基线
    H = ly + 90

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT}">',
        '<rect width="100%" height="100%" fill="white"/>',
        text(W / 2, 27, title, size=16, anchor="middle", weight="bold"),
        text(W / 2, 47, sub, size=12, anchor="middle", fill=SUB),
    ]

    # 阶段序列表头
    out.append(text(name_x + name_w, 88, "模型", size=12, anchor="end",
                    fill=SUB, weight="bold"))
    for i in range(NCOL):
        cx = x_start + i * (cell_w + cell_gap)
        out.append(text(cx + 2, 88, f"第 {i + 1} 阶段", size=11, fill=SUB))

    def swatch(x, y, state):
        if state is None:
            return rect(x, y, sq, sq, "#FFFFFF", stroke="#BBB", sw=1.0, rx=2)
        fill = TRAIN if state == "T" else FROZEN
        return rect(x, y, sq, sq, fill, stroke="#999", sw=0.8, rx=2, op=0.85)

    for r, (name, fam, cells) in enumerate(ROWS):
        y = top + r * row_h
        out.append(line(MARGIN, y + row_h - 8, content_right, y + row_h - 8,
                        stroke="#F3F4F6", sw=1.0))
        out.append(rect(MARGIN, y + 8, 5, 22, FAMILY_COLOR[fam], rx=2))
        out.append(text(name_x, y + 25, name, size=12.5, weight="bold"))
        if cells and cells[0][1] is None:
            out.append(rect(x_start, y + 2,
                            NCOL * (cell_w + cell_gap) - cell_gap, 36,
                            "#F3F4F6", stroke="#D5D9DF", sw=1.0, rx=3))
            out.append(text(x_start + 14, y + 25, "训练配方未公开", size=11.5,
                            fill=MUTE))
            continue
        for i, (stage, vit, conn, llm) in enumerate(cells):
            cx = x_start + i * (cell_w + cell_gap)
            out.append(rect(cx, y + 2, cell_w - 16, 36, BOX, sw=0))
            out.append(text(cx + 8, y + 16, stage, size=10.5, fill=MUTE))
            for k, state in enumerate((vit, conn, llm)):
                out.append(swatch(cx + 8 + k * (sq + gap), y + 20, state))

    out.append(rect(MARGIN, ly - 12, 18, 18, TRAIN, stroke="#999", sw=0.8, rx=2, op=0.85))
    out.append(text(MARGIN + 26, ly + 2, "可训练", size=12, fill=SUB))
    out.append(rect(MARGIN + 100, ly - 12, 18, 18, FROZEN, stroke="#999", sw=0.8, rx=2, op=0.85))
    out.append(text(MARGIN + 126, ly + 2, "冻结", size=12, fill=SUB))
    out.append(text(MARGIN + 204, ly + 2, "方块自左至右为 ViT、connector、LLM",
                    size=12, fill=SUB))

    out.append(text(MARGIN, ly + 40,
                    "ViT 全程冻结只剩两例：LLaVA-1.5 的指令阶段与 Gemma 4。",
                    size=11, fill=MUTE))
    out.append(text(MARGIN, ly + 60,
                    "先只训 connector、随后全参数训练，是其余各家的共同形状。",
                    size=11, fill=MUTE))
    out.append(text(MARGIN, ly + 80,
                    "细节见各家族页 §2.1；本图只取 00 页总表所列版本。",
                    size=11, fill=MUTE))
    save("training_freeze.svg", out)


# ----------------------------------------------------- 3. 三槽位平行坐标

ENC = ["CLIP ViT-L", "SigLIP", "SigLIP2", "自训 ViT", "OneVision-Encoder"]
CONN = ["单层线性", "2 层 MLP", "2×2 merge + MLP", "注意力池化 + MLP", "池化压缩"]
BACK = ["Vicuna", "Qwen 系", "InternLM", "OLMo", "Gemma"]

MODELS = [
    ("LLaVA-1.5", "LLaVA", "CLIP ViT-L", "2 层 MLP", "Vicuna"),
    ("LLaVA-OneVision-2", "LLaVA", "OneVision-Encoder", "2×2 merge + MLP", "Qwen 系"),
    ("Qwen2.5-VL", "Qwen", "自训 ViT", "2×2 merge + MLP", "Qwen 系"),
    ("Qwen4", "Qwen", "SigLIP2", "2×2 merge + MLP", "Qwen 系"),
    ("InternVL 2.5", "InternVL", "自训 ViT", "2×2 merge + MLP", "InternLM"),
    ("InternVL3.5", "InternVL", "自训 ViT", "2×2 merge + MLP", "Qwen 系"),
    ("MiniCPM-V 4.7", "MiniCPM", "SigLIP2", "池化压缩", "Qwen 系"),
    ("Molmo", "Molmo", "CLIP ViT-L", "注意力池化 + MLP", "OLMo"),
    ("Molmo 3", "Molmo", "SigLIP2", "注意力池化 + MLP", "Qwen 系"),
    ("PaliGemma 2", "Gemma", "SigLIP", "单层线性", "Gemma"),
    ("Gemma 4", "Gemma", "自训 ViT", "池化压缩", "Gemma"),
]


def arch_convergence():
    W, H = 1000, 650
    axes = [("encoder", ENC), ("connector", CONN), ("LLM backbone", BACK)]
    top, bot = 128, 470
    out = head(
        W, H,
        "encoder、connector 与 LLM backbone 的取值分布",
        "每条折线是一个模型，依次取其三个槽位的取值；折线在同一档汇聚即表示该槽位趋同。")

    # 三条轴的水平位置由标签宽度推出：左贴 46，右侧留出一个轴名半宽
    MARGIN, pad = 46.0, 12.0
    max_w = [max(label_w(c, 11.5) for c in cats) for _, cats in axes]
    hw = label_w(axes[2][0], 13) / 2
    x_enc = MARGIN + max_w[0] + pad
    x_back = W - MARGIN - hw
    x_conn = (x_enc + x_back) / 2
    axes = [(axes[0][0], axes[0][1], x_enc),
            (axes[1][0], axes[1][1], x_conn),
            (axes[2][0], axes[2][1], x_back)]

    pos = {}
    axis_labels = []
    for ax_name, cats, x in axes:
        n = len(cats)
        span = bot - top
        for i, c in enumerate(cats):
            y = top + i * span / (n - 1)
            pos[(ax_name, c)] = y
            out.append(line(x - 6, y, x + 6, y, stroke=GRID, sw=1.2))
            tx = x - pad
            w = label_w(c, 11.5)
            x0 = tx - w
            axis_labels.append(
                f'<rect x="{x0 - 3:.1f}" y="{y - 10:.1f}" width="{w + 6:.1f}" '
                f'height="17" fill="white"/>')
            axis_labels.append(
                text(tx, y + 4, c, size=11.5, anchor="end", fill=SUB))
        out.append(text(x, 96, ax_name, size=13, anchor="middle", fill=SUB,
                        weight="bold"))
        out.append(line(x, top - 8, x, bot + 8, stroke="#D5D9DF", sw=1.0))

    for name, fam, e, c, b in MODELS:
        pts = [(axes[0][2], pos[("encoder", e)]),
               (axes[1][2], pos[("connector", c)]),
               (axes[2][2], pos[("LLM backbone", b)])]
        d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in pts)
        out.append(f'<path d="{d}" fill="none" stroke="{FAMILY_COLOR[fam]}" '
                   'stroke-width="2" stroke-linejoin="round" opacity="0.9"/>')
        for x, y in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" '
                       f'fill="{FAMILY_COLOR[fam]}" stroke="white" stroke-width="1"/>')

    out.extend(axis_labels)

    left = MARGIN
    ly = 526
    for i, (fam, color) in enumerate(FAMILY_COLOR.items()):
        x = left + (i % 3) * 180
        y = ly + (i // 3) * 24
        out.append(line(x, y - 4, x + 30, y - 4, stroke=color, sw=2.8))
        out.append(text(x + 38, y, fam, size=12, fill=SUB))

    out.append(text(left, 574,
                    "汇聚最明显的是 connector：11 个模型中 5 个取 2×2 merge 加 MLP。",
                    size=11, fill=MUTE))
    out.append(text(left, 594,
                    "LLM backbone 同样向 Qwen 系集中，11 个中 6 个取 Qwen2.5、Qwen3 或 Qwen3.5。",
                    size=11, fill=MUTE))
    out.append(text(left, 614,
                    "encoder 一列反而分散：SigLIP2 占 3 个，自训 ViT 占 4 个，不存在单一收敛点。",
                    size=11, fill=MUTE))
    out.append(text(left, 634,
                    "归并说明：MiniCPM-V 4.7 的 window merger、Gemma 4 的 3×3 平均池化机理不同，同归入池化压缩；"
                    "InternVL 2.5 的 backbone 另有 Qwen2.5 配置。",
                    size=11, fill=MUTE))
    save("arch_convergence.svg", out)


if __name__ == "__main__":
    token_scaling()
    training_freeze()
    arch_convergence()
