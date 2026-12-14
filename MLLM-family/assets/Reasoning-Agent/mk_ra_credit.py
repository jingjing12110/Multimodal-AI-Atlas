#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate assets/Reasoning-Agent/ra_credit.svg.

The visual-credit class (class 9) exists because of two properties of the
sequence-level advantage in GRPO-style RLVR: it is broadcast to every token, and
it is identically zero when a whole rollout group fails. The figure draws those
two failure modes on the top row and the three families of remedy on the bottom
row, so that the reader sees the failure each remedy targets before reading the
mechanism names.

Failure mode A: a token strip, uniform weight, one strip with a reweighted
variant beneath it. Failure mode B: a reward bar chart over a rollout group, all
bars at zero, with the standard deviation collapsing.

Conventions follow mk_ra_landscape.py. No section numbers appear in the figure.
"""

import pathlib

FONT = ("PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, "
        "Noto Serif CJK SC, Helvetica, Arial, sans-serif")

INK = "#222"
SUB = "#555"
MUTE = "#777"
BAND = "#EEF2F7"
BAND_ALT = "#F3F4F6"
WARM = "#F6EEDF"
EDGE = "#D5D9DF"
WORK = "#3B6EA5"
WEAK = "#9FB3C8"
ACCENT = "#E07A1F"

W, H = 1300, 524

# ---- top row: two failure modes -------------------------------------------
TOP_Y = 78
PANEL_H = 196
PANEL_W = 616
PANEL_X = [20, 664]

TOK_N = 11
TOK_W, TOK_H, TOK_GAP = 40, 26, 4


def token_strip(add, x0, y, weights, label, sub=None):
    """Draw one strip of tokens; weights are 0..1, mapped to fill opacity band."""
    for k in range(TOK_N):
        x = x0 + k * (TOK_W + TOK_GAP)
        w = weights[k]
        if w >= 0.75:
            fill, stroke = WORK, WORK
        elif w >= 0.35:
            fill, stroke = WEAK, WEAK
        else:
            fill, stroke = "white", EDGE
        add(f'<rect x="{x}" y="{y}" width="{TOK_W}" height="{TOK_H}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1" rx="2"/>')
    add(f'<text x="{x0}" y="{y - 6}" font-size="10.5" fill="{INK}">{label}</text>')
    if sub:
        add(f'<text x="{x0 + TOK_N * (TOK_W + TOK_GAP) - TOK_GAP}" y="{y - 6}" '
            f'font-size="10" text-anchor="end" fill="{MUTE}">{sub}</text>')


def build():
    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="{FONT}">')
    add('<rect width="100%" height="100%" fill="white"/>')
    add(f'<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" '
        f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{INK}"/></marker></defs>')
    add(f'<text x="{W / 2:.0f}" y="30" font-size="15" font-weight="bold" '
        f'text-anchor="middle" fill="{INK}">序列级优势的两个失效模式及其修补</text>')
    add(f'<text x="{W / 2:.0f}" y="50" font-size="11" text-anchor="middle" '
        f'fill="{SUB}">'
        '上排为 GRPO 式 RLVR 在多模态下的两处信号缺陷，下排为对应的三类修补手段。</text>')

    # ---- panel A: uniform broadcast ----
    px = PANEL_X[0]
    add(f'<rect x="{px}" y="{TOP_Y}" width="{PANEL_W}" height="{PANEL_H}" '
        f'fill="{BAND_ALT}" stroke="{EDGE}" stroke-width="0.8" rx="4"/>')
    add(f'<text x="{px + 14}" y="{TOP_Y + 22}" font-size="12" font-weight="bold" '
        f'fill="{INK}">A  token 级均匀广播</text>')
    add(f'<text x="{px + 14}" y="{TOP_Y + 40}" font-size="10.5" fill="{SUB}">'
        '同一条轨迹内所有 token 取同一优势，看错与想错不可区分。</text>')

    tx = px + 18
    ty = TOP_Y + 66
    token_strip(add, tx, ty, [0.8] * TOK_N, "统一优势 Â_i", "全部 token 同值")
    add(f'<text x="{tx}" y="{ty + TOK_H + 20}" font-size="10" fill="{MUTE}">'
        '视觉证据 token 与模板 token 得到相同更新幅度</text>')
    ty2 = ty + TOK_H + 52
    weights = [0.25, 0.25, 0.9, 0.9, 0.25, 0.25, 0.9, 0.9, 0.25, 0.25, 0.25]
    token_strip(add, tx, ty2, weights, "加权优势 Â_i,t = w_i,t · Â_i",
                "深色为视觉相关 token")
    add(f'<text x="{tx}" y="{ty2 + TOK_H + 20}" font-size="10" fill="{MUTE}">'
        'w_i,t 由视觉依赖度度量给出，见下表</text>')

    # ---- panel B: all-fail group ----
    px = PANEL_X[1]
    add(f'<rect x="{px}" y="{TOP_Y}" width="{PANEL_W}" height="{PANEL_H}" '
        f'fill="{BAND_ALT}" stroke="{EDGE}" stroke-width="0.8" rx="4"/>')
    add(f'<text x="{px + 14}" y="{TOP_Y + 22}" font-size="12" font-weight="bold" '
        f'fill="{INK}">B  组内全错</text>')
    add(f'<text x="{px + 14}" y="{TOP_Y + 40}" font-size="10.5" fill="{SUB}">'
        '感知错误使 G 条轨迹全错，组内标准差为零，优势为零，该 query 无梯度。</text>')

    bx = px + 40
    by = TOP_Y + 148
    bar_w = 46
    for k in range(6):
        x = bx + k * (bar_w + 16)
        add(f'<rect x="{x}" y="{by - 4}" width="{bar_w}" height="8" '
            f'fill="white" stroke="{EDGE}" stroke-width="1" rx="1"/>')
        add(f'<text x="{x + bar_w / 2}" y="{by + 18}" font-size="9.5" '
            f'text-anchor="middle" fill="{MUTE}">r_{k + 1}</text>')
    add(f'<text x="{bx + 6 * (bar_w + 16) + 8}" y="{by + 4}" font-size="10.5" '
        f'fill="{INK}">= 0</text>')
    add(f'<text x="{bx}" y="{by - 22}" font-size="10.5" fill="{INK}">'
        'G 条 rollout 的验证器奖励</text>')
    add(f'<text x="{bx}" y="{by + 44}" font-size="10.5" fill="{SUB}">'
        'std(r) = 0  ⇒  Â_i = 0：正确轨迹从未被采样到，也就无从强化</text>')

    # ---- bottom row: three remedies ----
    RY = TOP_Y + PANEL_H + 58
    RW = 404
    RX = [20, 448, 876]
    remedies = [
        ("加权优势", "重分配而非替换",
         ["Â_i,t = w_i,t · Â_i，token 与轨迹两级",
          "不引入外部模型与额外数据",
          "HiCCR、ClueRL、AuxCA"]),
        ("模块路由", "改变被更新的参数",
         ["感知奖励只回流 vision encoder",
          "projector 与 LLM 仍用结果奖励",
          "MSPO"]),
        ("特权蒸馏", "为全错组注入正确轨迹",
         ["teacher 看到特权视觉信息 c",
          "ViCARD 门控：仅组内全错且 teacher 答对",
          "ViCARD、VC-OPD"]),
    ]
    for i, (name, tag, lines) in enumerate(remedies):
        x = RX[i]
        add(f'<rect x="{x}" y="{RY}" width="{RW}" height="150" fill="white" '
            f'stroke="{INK}" stroke-width="1.1" rx="4"/>')
        add(f'<rect x="{x}" y="{RY}" width="{RW}" height="30" fill="{BAND}" '
            f'stroke="{INK}" stroke-width="1.1" rx="4"/>')
        add(f'<rect x="{x}" y="{RY + 18}" width="{RW}" height="12" '
            f'fill="{BAND}"/>')
        add(f'<text x="{x + 12}" y="{RY + 20}" font-size="12" font-weight="bold" '
            f'fill="{INK}">{name}</text>')
        add(f'<text x="{x + RW - 12}" y="{RY + 20}" font-size="10" '
            f'text-anchor="end" fill="{SUB}">{tag}</text>')
        for j, ln in enumerate(lines):
            add(f'<text x="{x + 14}" y="{RY + 52 + j * 24}" font-size="10.5" '
                f'fill="{SUB}">· {ln}</text>')
        add(f'<line x1="{x + 14}" y1="{RY + 118}" x2="{x + RW - 14}" '
            f'y2="{RY + 118}" stroke="{EDGE}" stroke-width="0.6"/>')
        add(f'<text x="{x + 14}" y="{RY + 138}" font-size="10" fill="{MUTE}">'
            f'{"作用于 A 的幅度" if i == 0 else ("作用于梯度回流路径" if i == 1 else "作用于无梯度组")}'
            f'</text>')

    add(f'<text x="20" y="512" font-size="10.5" fill="{SUB}">'
        'A 与 B 共享同一成因：序列级奖励不区分贡献。三类修补分别在不同环节介入，'
        '模块路由是唯一改变被更新参数的方案。</text>')
    add('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    dest = pathlib.Path(__file__).resolve().parent / "ra_credit.svg"
    dest.write_text(build(), encoding="utf-8")
    print(f"wrote {dest}")
