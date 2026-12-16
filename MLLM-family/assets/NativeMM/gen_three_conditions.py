"""Generate assets/NativeMM/three_conditions.svg: eight A/T/O combinations, tiered by count."""
import sys
FONT = "PingFang SC, Hiragino Sans GB, Noto Sans CJK SC, Microsoft YaHei, Helvetica, Arial, sans-serif"
ACC, GREY, INK, SUB, LINE = "#B85C0F", "#9AA3AD", "#222", "#555", "#D5D9DF"
W, H = 1000, 332
CW, CH, GI, GT, X0 = 104, 156, 8, 24, 32
tiers = [
    ("满足三项", [((1,1,1), "A + T + O", ["Chameleon", "Emu3", "Transfusion"])]),
    ("满足两项", [((1,1,0), "A + T", ["Gemma 4 12B"]),
                ((1,0,1), "A + O", ["Show-o", "LMFusion", "PixelUMM"]),
                ((0,1,1), "T + O", ["Gemini 1.0", "Unified-IO 2", "JUICE", "LongCat-Next"])]),
    ("满足一项", [((1,0,0), "仅 A", ["EVE", "SOLO", "NEO"]),
                ((0,1,0), "仅 T", ["MiniMax-M4", "Youtu-VL 2.0"]),
                ((0,0,1), "仅 O", ["Janus-Pro", "BAGEL", "VILA-U"])]),
    ("均不满足", [((0,0,0), "拼接式", ["LLaVA", "Qwen-VL"])]),
]
def tw_(s, fs):
    return sum(fs if ord(c) > 0x2E80 else fs*0.6 for c in s)

o = []
t = o.append
t(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{FONT}">')
t('<rect width="100%" height="100%" fill="white"/>')
t(f'<text x="{W/2}" y="30" font-size="17" text-anchor="middle" fill="{INK}" font-weight="bold">三个条件的八种组合与代表模型</text>')
# band
band = [("A", "输入映射 φ", "不含语义预训练的权重"),
        ("T", "主干 θ", "随机初始化，首步即含多模态"),
        ("O", "输出端 ψ", "同训产生非文本单元")]
bw = (W - 2*X0 - 2*16) / 3
for i, (k, part, cond) in enumerate(band):
    x = X0 + i*(bw + 16)
    t(f'<rect x="{x}" y="50" width="{bw}" height="40" rx="6" fill="#F7F7F7" stroke="{LINE}"/>')
    cx, cy = x + 24, 70
    t(f'<circle cx="{cx}" cy="{cy}" r="11" fill="{ACC}"/>')
    t(f'<text x="{cx}" y="{cy+4.5}" font-size="13" text-anchor="middle" fill="white" font-weight="bold">{k}</text>')
    t(f'<text x="{cx+20}" y="{cy+4.5}" font-size="13" fill="{INK}" font-weight="bold">{part}</text>')
    t(f'<text x="{cx+20+tw_(part,13)+16}" y="{cy+4.5}" font-size="12.5" fill="{SUB}">{cond}</text>')
# cells
x = X0
Y0 = 132
for ti, (tname, cells) in enumerate(tiers):
    tw = len(cells)*CW + (len(cells)-1)*GI
    t(f'<text x="{x + tw/2}" y="{Y0-12}" font-size="13" text-anchor="middle" fill="#2F5D8A" font-weight="bold">{tname}</text>')
    for ci, (bits, name, models) in enumerate(cells):
        cx0 = x + ci*(CW+GI)
        full = all(bits)
        stroke = ACC if full else ("#888" if not any(bits) else "#B9C0C8")
        fill = "#FDF0E3" if full else "#FFFFFF"
        t(f'<rect x="{cx0}" y="{Y0}" width="{CW}" height="{CH}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
        for k, (b, L) in enumerate(zip(bits, "ATO")):
            dx = cx0 + CW/2 + (k-1)*26
            if b:
                t(f'<circle cx="{dx}" cy="{Y0+24}" r="10" fill="{ACC}"/>')
                t(f'<text x="{dx}" y="{Y0+28.5}" font-size="12" text-anchor="middle" fill="white" font-weight="bold">{L}</text>')
            else:
                t(f'<circle cx="{dx}" cy="{Y0+24}" r="9.3" fill="white" stroke="{GREY}" stroke-width="1.4"/>')
                t(f'<text x="{dx}" y="{Y0+28.5}" font-size="12" text-anchor="middle" fill="{GREY}">{L}</text>')
        t(f'<text x="{cx0+CW/2}" y="{Y0+62}" font-size="13.5" text-anchor="middle" fill="{INK}" font-weight="bold">{name}</text>')
        t(f'<line x1="{cx0+14}" y1="{Y0+74}" x2="{cx0+CW-14}" y2="{Y0+74}" stroke="{LINE}"/>')
        for mi, m in enumerate(models):
            t(f'<text x="{cx0+CW/2}" y="{Y0+94+mi*17}" font-size="12" text-anchor="middle" fill="{SUB}">{m}</text>')
    x += tw
    if ti < len(tiers)-1:
        t(f'<line x1="{x+GT/2}" y1="{Y0-26}" x2="{x+GT/2}" y2="{Y0+CH}" stroke="{LINE}" stroke-width="1"/>')
        x += GT
t(f'<text x="{X0}" y="{H-16}" font-size="12" fill="#8f9aa6">圆点自左至右为 A、T、O，实心表示满足。</text>')
t('</svg>')
open(sys.argv[1], "w").write("\n".join(o))
print("right edge", x)
