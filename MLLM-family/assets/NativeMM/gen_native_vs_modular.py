"""Generate assets/NativeMM/native_vs_modular.svg: 拼接式 MLLM 与原生多模态在 A/T/O 三列的取值差别.

Layout: content block 52..988 on a 1040 canvas, four equal 32px gutters, both rules flush
with the content edges, T box exactly spanning the two input rows, O box centred on T.
"""
import sys

FONT = "PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, Microsoft YaHei, Helvetica, Arial, sans-serif"
ACC, GREY, INK, SUB, LINE = "#B85C0F", "#8f9aa6", "#222", "#555", "#D5D9DF"
BLUE, BLUEBG, BLUELN = "#2F5D8A", "#EAF2FA", "#4C78A8"
GREYBG, ACCENTBG, BOXBG = "#F7F7F7", "#FDF0E3", "#EEF2F7"
INBG, INLN = "#FFFFFF", "#B9C0C8"

W = 1040
L, R = 52, 988                      # content edges, symmetric margins
GUT = 32                            # uniform gutter between boxes

X_IN, W_IN = L, 130
X_A, W_A = L + W_IN + GUT, 370
X_T, W_T = X_A + W_A + GUT, 190
X_O, W_O = X_T + W_T + GUT, 150
assert X_O + W_O == R, (X_O + W_O, R)
CX_A, CX_T, CX_O = X_A + W_A / 2, X_T + W_T / 2, X_O + W_O / 2
CX_IN = X_IN + W_IN / 2

BOX_H, GAP_IN = 54, 16              # input rows
T_H = BOX_H * 2 + GAP_IN            # 124: T spans exactly the two input rows

Y_RULE1, Y_DIV = 103, 298
LBL_OFF = 27                        # rule -> row label baseline, identical for both rows
Y_LBL1, Y_LBL2 = Y_RULE1 + LBL_OFF, Y_DIV + LBL_OFF
Y1, Y2 = Y_LBL1 + 10, Y_LBL2 + 10   # box top 10px under its label baseline
Y_FOOT = Y2 + T_H + 24
H = Y_FOOT + 15


def box(x, y, w, h, stroke, fill, dash=False):
    d = ' stroke-dasharray="5,4"' if dash else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.4"{d}/>')


def txt(x, y, s, fs=12.5, fill=INK, bold=False, anchor="middle"):
    fw = ' font-weight="bold"' if bold else ""
    return f'<text x="{x}" y="{y}" font-size="{fs}" text-anchor="{anchor}" fill="{fill}"{fw}>{s}</text>'


def arrow(x1, x2, y, dashed=False):
    if dashed:
        return (f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{GREY}" stroke-width="1.6" '
                f'marker-end="url(#ag)" stroke-dasharray="5,4"/>')
    return (f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{SUB}" stroke-width="1.6" '
            f'marker-end="url(#a)"/>')


def row_edges(y_in):
    """Return (image-centre, text-centre, T-centre) for an input group starting at y_in."""
    yi = y_in + BOX_H / 2
    yt = y_in + BOX_H + GAP_IN + BOX_H / 2
    return yi, yt, y_in + T_H / 2


o = []
t = o.append
t(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
t('<defs>'
  '<marker id="a" markerWidth="9" markerHeight="9" refX="8" refY="3" orient="auto">'
  '<path d="M0,0 L8,3 L0,6 z" fill="#555"/></marker>'
  '<marker id="ag" markerWidth="9" markerHeight="9" refX="8" refY="3" orient="auto">'
  '<path d="M0,0 L8,3 L0,6 z" fill="#8f9aa6"/></marker>'
  '</defs>')
t('<rect width="100%" height="100%" fill="white"/>')
t(txt(W / 2, 32, "拼接式 MLLM 与原生多模态的三处结构差别", 17, INK, True))
t(txt(W / 2, 55, "三列对应三个条件，两行在每一列的取值不同", 12.5, SUB))

t(txt(CX_A, 93, "输入映射（A）", 13, BLUE, True))
t(txt(CX_T, 93, "主干初始参数与预训练（T）", 13, BLUE, True))
t(txt(CX_O, 93, "输出端（O）", 13, BLUE, True))
t(f'<line x1="{L}" y1="{Y_RULE1}" x2="{R}" y2="{Y_RULE1}" stroke="{LINE}" stroke-width="1"/>')

# ---------------- row 1: 拼接式 ----------------
t(txt(L, Y_LBL1, "拼接式 MLLM", 14, BLUE, True, anchor="start"))
yi, yt, yT = row_edges(Y1)
t(box(X_IN, Y1, W_IN, BOX_H, INLN, INBG) + txt(CX_IN, Y1 + 31, "图像 patch", 12.5, SUB, True))
t(box(X_IN, Y1 + BOX_H + GAP_IN, W_IN, BOX_H, INLN, INBG)
  + txt(CX_IN, Y1 + BOX_H + GAP_IN + 31, "文本 token", 12.5, SUB, True))

t(box(X_A, Y1, W_A, BOX_H, BLUELN, BLUEBG))
t(txt(CX_A, Y1 + 23, "预训练视觉编码器", 12.5, INK, True))
t(txt(CX_A, Y1 + 40, "SigLIP / CLIP / EVA-CLIP ＋ connector", 11.5, SUB))

t(box(X_T, Y1, W_T, T_H, INK, BOXBG))
t(txt(CX_T, yT - 14, "文本预训练 LLM", 13, INK, True))
t(txt(CX_T, yT + 4, "主干由文本语料预训练", 12, SUB))
t(txt(CX_T, yT + 22, "多模态能力后补", 12, SUB))

t(box(X_O, yT - BOX_H / 2, W_O, BOX_H, GREY, GREYBG, dash=True))
t(txt(CX_O, yT - 4, "外接生成器", 12.5, INK, True))
t(txt(CX_O, yT + 13, "另训，不在优化变量内", 11.5, SUB))

t(arrow(X_IN + W_IN, X_A - 2, yi))
t(arrow(X_A + W_A, X_T - 2, yi))
t(arrow(X_IN + W_IN, X_T - 2, yt))
t(arrow(X_T + W_T, X_O - 2, yT, dashed=True))

# ---------------- row 2: 原生多模态 ----------------
t(f'<line x1="{L}" y1="{Y_DIV}" x2="{R}" y2="{Y_DIV}" stroke="{LINE}" stroke-width="1"/>')
t(txt(L, Y_LBL2, "原生多模态", 14, ACC, True, anchor="start"))
yi, yt, yT = row_edges(Y2)
t(box(X_IN, Y2, W_IN, BOX_H, INLN, INBG) + txt(CX_IN, Y2 + 31, "图像 patch / 帧", 12.5, SUB, True))
t(box(X_IN, Y2 + BOX_H + GAP_IN, W_IN, BOX_H, INLN, INBG)
  + txt(CX_IN, Y2 + BOX_H + GAP_IN + 31, "文本 token", 12.5, SUB, True))

t(box(X_A, Y2, W_A, BOX_H, ACC, ACCENTBG))
t(txt(CX_A, Y2 + 23, "无语义预训练的输入映射", 12.5, INK, True))
t(txt(CX_A, Y2 + 40, "patch 线性投影 / 卷积 PEL / VQ 码本 / VAE 潜变量", 11.5, SUB))

t(box(X_T, Y2, W_T, T_H, ACC, BOXBG))
t(txt(CX_T, yT - 14, "随机初始化主干", 13, INK, True))
t(txt(CX_T, yT + 4, "首步即含多模态数据", 12, SUB))
t(txt(CX_T, yT + 22, "单一主干，无模态专属参数", 12, SUB))

t(box(X_O, yT - BOX_H / 2, W_O, BOX_H, ACC, ACCENTBG))
t(txt(CX_O, yT - 4, "非文本单元", 12.5, INK, True))
t(txt(CX_O, yT + 13, "ψ 与主干同训", 11.5, SUB))

t(arrow(X_IN + W_IN, X_A - 2, yi))
t(arrow(X_A + W_A, X_T - 2, yi))
t(arrow(X_IN + W_IN, X_T - 2, yt))
t(arrow(X_T + W_T, X_O - 2, yT))

t(txt(L, Y_FOOT, "两行仅示意结构差别，不对应具体模型。虚线框表示非文本单元由另训且不在优化变量内的生成器产生。",
      11.5, GREY, anchor="start"))
t('</svg>')

open(sys.argv[1], "w").write("\n".join(o))
print("written")
