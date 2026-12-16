#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Optional diagrams for Halcyon and SenseNova-U1.5."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Unified-Gen"))
from gen_arch import (box, page, band, chip, arrow, collabel, esc,
                      C, DARK, GREY, BROWN)


def layout(n, total=1140, margin=20, gap=20):
    w = (total - 2 * margin - (n - 1) * gap) / n
    return w, [margin + i * (w + gap) for i in range(n)]

OUT = os.environ.get("FIG_OUT", HERE)


def T(x, y, s, fs=8.2, fill=DARK, anchor="start", weight="400"):
    return (f'  <text x="{x}" y="{y}" font-size="{fs}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{esc(s)}</text>')


def R(x, y, w, h, fill, stroke, rx=4, dash=False):
    d = ' stroke-dasharray="4 3"' if dash else ""
    return (f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1"{d}/>')


def L(x1, y1, x2, y2, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    m = "ab" if dash else "ag"
    col = "#b06a3b" if dash else "#5a6570"
    return (f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" '
            f'stroke-width="1.1"{d} marker-end="url(#{m})"/>')


def B(o, x, y, w, title, lines, kind="white", dash=False):
    s, h = box(x, y, w, title, lines, *C[kind], dash=dash)
    o.append(s)
    return y + h


def fig_halcyon():
    W = 1180
    o = []
    RH = 30
    KIND = dict(txt=C["enc"], img=C["quant"], mk=C["chip"])

    o.append(R(40, 42, 22, 12, C["enc"][0], C["enc"][1], rx=2))
    o.append(T(68, 51, "实心：已给定，作为条件", 7.6, GREY))
    o.append(R(238, 42, 22, 12, "#ffffff", C["enc"][1], rx=2, dash=True))
    o.append(T(266, 51, "虚线：待预测，计损失", 7.6, GREY))
    o.append(R(430, 42, 16, 12, *C["chip"], rx=2))
    o.append(T(452, 51, "起止标记", 7.6, GREY))

    def strip(x, y, parts):
        geo, cx = [], x
        for kind, w, label in parts:
            if kind == "gap":
                cx += w
                geo.append((kind, cx, w))
                continue
            if kind == "ghost":
                o.append(R(cx, y, w, RH, "#fbfbfc", "#c3ccd4", rx=3, dash=True))
                o.append(T(cx + w / 2, y + RH / 2 + 2.6, label, 7.2, "#8f9aa6", "middle"))
            else:
                fill, stroke = KIND[kind]
                if kind == "mk":
                    o.append(R(cx, y, w, RH, fill, stroke, rx=2))
                    o.append(T(cx + w / 2, y + RH / 2 + 2.4, label, 6.4, DARK, "middle"))
                elif label.endswith("·"):
                    o.append(R(cx, y, w, RH, "#ffffff", stroke, rx=3, dash=True))
                    o.append(T(cx + w / 2, y + RH / 2 + 2.6, label[:-1], 7.2, DARK, "middle"))
                else:
                    o.append(R(cx, y, w, RH, fill, stroke, rx=3))
                    o.append(T(cx + w / 2, y + RH / 2 + 2.6, label, 7.2, DARK, "middle"))
            geo.append((kind, cx, w))
            cx += w
        return geo

    def panel(x, y, head, parts, src=None, dst=None, note=""):
        o.append(T(x, y, head, 8.8, DARK, "start", "600"))
        geo = strip(x, y + 12, parts)
        yy = y + 12
        if src is not None and dst is not None:
            x1 = geo[src][1] + geo[src][2] / 2
            x2 = geo[dst][1] + 6
            o.append(T((x1 + x2) / 2, yy + RH + 13, "条件信号", 7.0, "#5a6570", "middle"))
            o.append(arrow(x1, yy + RH + 17, x2))
        o.append(T(x, yy + RH + 36, note, 7.4, GREY))

    panel(40, 74, "s_T2I：字幕在前", [
        ("txt", 165, "y（字幕）"), ("gap", 6, ""), ("mk", 28, "[SOV]"), ("img", 110, "x·"),
        ("mk", 28, "[EOV]")], src=0, dst=3,
        note="每个图像 token 都看得见全部字幕")

    panel(420, 74, "s_I2T：字幕在后", [
        ("mk", 28, "[SOV]"), ("img", 110, "x"), ("mk", 28, "[EOV]"), ("gap", 6, ""),
        ("txt", 165, "y（字幕）·")], src=1, dst=4,
        note="每个字幕 token 都看得见整幅图像")

    panel(800, 74, "s_I：字幕被丢弃", [
        ("ghost", 165, "字幕被丢弃"), ("gap", 6, ""), ("mk", 28, "[SOV]"),
        ("img", 110, "x·"), ("mk", 28, "[EOV]")],
        note="前缀不变，条件段为空：CFG 的无条件支")

    o.append(T(590, 196, "同一因果掩码、同一套参数与目标：条件方向只由段的先后决定", 7.8, BROWN, "middle"))
    H = 210
    open(f"{OUT}/halcyon_method.svg", "w", encoding="utf-8").write(
        page(W, H, "Halcyon：段序决定条件方向", "\n".join(o)))
    print("halcyon", H)


def fig_u15():
    W = 1180
    o = []
    y0 = 58
    a = B(o, 40, y0, 250, "图像", ["两层卷积 + GELU", "2D 正弦 PE 插在两层之间", "1 token / 32×32 px"], "enc")
    t = B(o, 40, a + 10, 250, "文本", ["语言模型原 tokenizer", "不做语义抽象"], "seq")

    o.append(f'  <rect x="350" y="{y0}" width="300" height="{t - y0}" rx="5" fill="{C["chip"][0]}" stroke="{C["chip"][1]}"/>')
    o.append(T(500, y0 + 18, "同一条序列", 9.4, DARK, "middle", "600"))
    chips = [("x_t", "seq"), ("<img>", "mk"), ("x_v", "enc"), ("</img>", "mk"), ("x_t", "seq")]
    cx = 380
    for label, kind in chips:
        fill, stroke = C["seq"] if kind == "seq" else (C["chip"] if kind == "mk" else C["enc"])
        o.append(R(cx, y0 + 30, 48, 22, fill, stroke, rx=2))
        o.append(T(cx + 24, y0 + 44.6, label, 7.0, DARK, "middle"))
        cx += 54
    o.append(T(500, y0 + 70, "文本因果，图像块内双向", 7.4, GREY, "middle"))
    o.append(T(500, y0 + 84, "<img> / </img> 每幅图一对", 7.4, GREY, "middle"))
    o.append(T(500, y0 + 102, "干净与噪声图各自成段", 7.4, GREY, "middle"))

    d = B(o, 720, y0, 420, "Native-RoPE", ["T/H/W 解耦，文本 H = W = 0", "同图共享 t，h 与 w 逐位置递增",
                                           "β_T = 5×10⁶，β_H = β_W = 10⁴",
                                           "head 维 128 重分为 64 / 32 / 32"], "quant")
    o.append(arrow(292, y0 + 26, 346))
    o.append(arrow(292, t - 18, 346))
    o.append(arrow(652, y0 + 30, 716))

    bar_x, bar_y, bar_h = 730, d + 8, 16
    o.append(R(bar_x, bar_y, 100, bar_h, C["quant"][0], C["quant"][1], rx=2))
    o.append(R(bar_x + 100, bar_y, 50, bar_h, "#ffffff", C["quant"][1], rx=2))
    o.append(R(bar_x + 150, bar_y, 50, bar_h, "#ffffff", C["quant"][1], rx=2))
    o.append(T(bar_x + 50, bar_y + 11.4, "T 64", 6.8, DARK, "middle"))
    o.append(T(bar_x + 125, bar_y + 11.4, "H 32", 6.8, DARK, "middle"))
    o.append(T(bar_x + 175, bar_y + 11.4, "W 32", 6.8, DARK, "middle"))
    o.append(T(bar_x + 214, bar_y + 11.4, "白色两段供高宽，文本位置置零", 7.0, GREY))

    top = bar_y + bar_h + 34
    o.append(f'  <rect x="40" y="{top}" width="1100" height="148" rx="5" fill="#fbfbfc" stroke="#c3ccd4"/>')
    o.append(T(590, top + 20, "主干 42 层，层内结构相同：注意力共享，参数按 token 类型分属", 9.0, DARK, "middle", "600"))
    o.append(T(590, top + 36, "前段 Pre-Buffer 随机初始化，后段继承预训练语言模型，预训练结束后两段合并", 7.4, GREY, "middle"))
    B(o, 70, top + 48, 330, "理解流参数 U", ["Q/K/V、输出投影", "归一化与前馈"], "enc")
    B(o, 780, top + 48, 330, "生成流参数 G", ["Q/K/V、输出投影", "归一化与前馈"], "head")
    B(o, 440, top + 48, 300, "共享 self-attention", ["两流唯一的交换面"], "back")
    o.append(arrow(402, top + 88, 436))
    o.append(arrow(778, top + 88, 744))
    o.append(T(590, top + 138, "干净 token 不可见噪声 token，反向不成立", 7.6, BROWN, "middle"))

    bot = top + 148 + 40
    e = B(o, 40, bot, 430, "理解输出", ["线性头 → 词表", "p(y | x)"], "white")
    f = B(o, 500, bot, 640, "生成输出", ["像素流匹配，x 预测，σ_R = σ0·√(N/N₀) 经正弦 MLP 与时间步相加",
                                         "空间解码器：隐藏状态重排回 h×w 网格，Pixel Shuffle 2 / 2 / 8",
                                         "级间 3×3 卷积 → 4K"], "dec")
    o.append(f'  <line x1="232" y1="{top + 128}" x2="232" y2="{bot - 4}" stroke="#5a6570" stroke-width="1.1" marker-end="url(#ag)"/>')
    o.append(f'  <line x1="820" y1="{top + 128}" x2="820" y2="{bot - 4}" stroke="#5a6570" stroke-width="1.1" marker-end="url(#ag)"/>')

    H = max(e, f) + 22
    open(f"{OUT}/sensenova_u15.svg", "w", encoding="utf-8").write(
        page(W, H, "SenseNova-U1.5：共享注意力，参数按 token 类型分属", "\n".join(o)))
    print("u15", H)


if __name__ == "__main__":
    fig_halcyon()
    fig_u15()
