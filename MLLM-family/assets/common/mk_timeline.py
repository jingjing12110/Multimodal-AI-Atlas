#!/usr/bin/env python3
"""Draw family swimlanes from the first Mermaid timeline in each model note."""
from pathlib import Path
import re
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
FAMILIES = [
    ('01', 'LLaVA', '#2459ac'), ('02', 'Qwen-VL', '#087565'),
    ('03', 'InternVL', '#7142a0'), ('04', 'MiniCPM-V', '#b34439'),
    ('05', 'Molmo', '#975110'), ('06', 'Gemma', '#086988'),
    ('10', 'Claude', '#ae4823'), ('11', 'GPT', '#087565'),
    ('12', 'Gemini', '#2459ac'),
]
HIGHLIGHTS = {
    'LLaVA-NeXT': 'AnyRes 动态切片', 'LLaVA-OneVision-2': '长视频压缩',
    'Qwen2-VL': '动态分辨率 · M-RoPE', 'Qwen3-VL': 'DeepStack',
    'InternVL 1.5': '动态切块 · 像素重排', 'MiniCPM-V 2.0': '高分辨率切片',
    'Molmo': 'PixMo 点标注', 'Molmo 2': '跨帧跟踪', 'Gemma 3': '视觉特征池化',
    'Claude 3.5 Sonnet（新版）': '屏幕交互', 'Claude Opus 4.7': '高分辨率输入',
    'GPT-4o': '端到端多模态', 'GPT-5.2': '按 patch 计量',
    'Gemini 3 Pro': '按分辨率档位计量',
}


def releases(number):
    path, = OUT.parents[1].glob(f'{number}-*.md')
    block = re.search(r'```mermaid\s+timeline\s+(.*?)```', path.read_text(), re.S)
    if not block:
        raise ValueError(f'Missing model timeline in {path}')
    for row in block[1].splitlines():
        row = row.strip()
        if not row or row.startswith(('title ', '%%')):
            continue
        date, name, *_ = map(str.strip, row.split(':'))
        year, month = map(int, date.split('-'))
        if not 1 <= month <= 12:
            raise ValueError(row)
        yield year, month, name


def caption(name):
    return (name.removeprefix('Claude ').removeprefix('Gemini ')
            .replace('（Ultra / Pro / Nano）', ' Ultra / Pro / Nano')
            .replace('（Opus / Sonnet / Haiku）', ' Opus / Sonnet / Haiku'))


def draw(kind, title, lanes, years):
    left, col = 154, 258
    width = left + len(years) * col + 20
    parts = []
    add = parts.append

    def label(x, y, value, size=16, color='#1c3046', weight=400):
        add(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}">{escape(str(value))}</text>')

    add(f'<rect x="16" y="14" width="{width-32}" height="40" rx="7" fill="#192f49"/>')
    label(29, 41, '模型家族', 16, 'white', 600)
    for j, year in enumerate(years):
        label(left+j*col+12, 41, year, 19, 'white', 600)
    top = 54
    for i, (number, family, color, events) in enumerate(lanes):
        counts = [sum(1 + (name in HIGHLIGHTS) for y, _, name in events if y == year)
                  for year in years]
        height = 44 + max(counts)*22
        if i % 2 == 0:
            add(f'<rect x="16" y="{top}" width="{width-32}" height="{height}" fill="#f2f6fa"/>')
        label(29, top+27, family, 19, color, 700)
        rail = top+17
        months = sorted({years.index(y)*12+m-1 for y, m, _ in events})
        xs = [left + (m+.5)*col/12 for m in months]
        add(f'<path d="M{xs[0]} {rail} H{xs[-1]}" stroke="{color}" stroke-width="2" opacity=".5"/>')
        for x in xs:
            add(f'<circle cx="{x}" cy="{rail}" r="5" fill="{color}" stroke="white" stroke-width="1.5"/>')
        for j, year in enumerate(years):
            x, base = left+j*col, top+44
            for y, m, name in events:
                if y != year:
                    continue
                add(f'<g><title>{y}-{m:02} · {escape(name)}</title>')
                label(x+9, base, f'{m:02}', 14, color, 600)
                label(x+36, base, caption(name), 15 if len(caption(name))>24 else 16)
                if name in HIGHLIGHTS:
                    base += 22
                    label(x+36, base, '↳ '+HIGHLIGHTS[name], 15, color, 600)
                add('</g>')
                base += 22
        top += height
    for j in range(len(years)):
        x = left+j*col
        add(f'<path d="M{x} 54 V{top}" stroke="#dbe4ed"/>')
    h = top+14
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" '
           f'viewBox="0 0 {width} {h}" font-family="Arial, PingFang SC, sans-serif">',
           f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>',
           *parts, '</svg>']
    (OUT/f'timeline_{kind}.svg').write_text('\n'.join(svg)+'\n')


if __name__ == '__main__':
    lanes = [(n, f, c, sorted(releases(n), key=lambda e: e[:2])) for n, f, c in FAMILIES]
    dates = [y for *_, events in lanes for y, _, _ in events]
    years = range(min(dates), max(dates)+1)
    draw('open', '开源多模态模型 · 版本时间线', lanes[:6], years)
    draw('closed', '闭源多模态模型 · 理解模型时间线', lanes[6:], years)
