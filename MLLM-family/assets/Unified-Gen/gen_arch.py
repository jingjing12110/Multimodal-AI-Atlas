#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared SVG layout helpers for the Unified-Gen and NativeMM diagrams."""

C = dict(
    chip=("#eef2f6", "#8f9aa6"),
    enc=("#e8f0fb", "#4c78a8"),
    quant=("#f6f1e8", "#b06a3b"),
    seq=("#f7f9fb", "#c3ccd4"),
    back=("#f4f7f4", "#54a24b"),
    head=("#fbeee4", "#f58518"),
    samp=("#fdf6ef", "#b06a3b"),
    dec=("#eef2f6", "#8f9aa6"),
    white=("#ffffff", "#8f9aa6"),
    band=("#f6f1e8", "#c9ab8a"),
)
GREY = "#3d5568"
DARK = "#2b333b"
BROWN = "#7a5a3b"

PAD = 10
TITLE_FS = 9.4
BODY_FS = 7.8
LH = 12
TITLE_GAP = 13

CLOSERS = "、。，）】：；」』%,"
OPENS = "（【「『"


def cw(ch, fs):
    if ord(ch) > 0x2E80:
        return fs
    if ch in "·×":
        return fs * 0.6
    return fs * 0.52


def _atoms(text):
    """Split into unbreakable atoms: runs of ASCII word chars stay together."""
    out, buf = [], ""
    for ch in text:
        if ch.isascii() and (ch.isalnum() or ch in "_./-+'"):
            buf += ch
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(ch)
    if buf:
        out.append(buf)
    return out


def wrap(text, maxw, fs=BODY_FS):
    lines, cur, w = [], "", 0.0
    for atom in _atoms(text):
        aw = sum(cw(c, fs) for c in atom)
        if aw > maxw:
            for ch in atom:
                c = cw(ch, fs)
                if w + c > maxw and cur:
                    lines.append(cur)
                    cur, w = ch, c
                else:
                    cur += ch
                    w += c
            continue
        if w + aw > maxw and cur:
            lines.append(cur)
            cur, w = atom, aw
        else:
            cur += atom
            w += aw
    if cur:
        lines.append(cur)
    # rebalance a stub last line first, then repair punctuation at line edges,
    # so the two passes cannot undo each other
    while len(lines) > 1 and len(lines[-1]) <= 4 and len(lines[-2]) >= 10:
        lines[-1] = lines[-2][-1] + lines[-1]
        lines[-2] = lines[-2][:-1]
    for i in range(1, len(lines)):
        while lines[i] and lines[i][0] in CLOSERS:
            lines[i - 1] += lines[i][0]
            lines[i] = lines[i][1:]
        while len(lines[i - 1]) > 1 and lines[i - 1][-1] in OPENS:
            lines[i] = lines[i - 1][-1] + lines[i]
            lines[i - 1] = lines[i - 1][:-1]
    return [l for l in lines if l]


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def box(x, y, w, title, lines, fill, stroke, dash=False, fs=BODY_FS,
        tfs=TITLE_FS, lh=LH, extra=0):
    inner = w - 2 * PAD
    wrapped = []
    for ln in lines:
        wrapped.extend(wrap(ln, inner, fs))
    top = 16 + (TITLE_GAP if title else 0)
    h = top + (len(wrapped) - 1) * lh + PAD + 4 + extra
    o = []
    d = ' stroke-dasharray="4 3"' if dash else ""
    o.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" '
             f'fill="{fill}" stroke="{stroke}"{d}/>')
    if title:
        o.append(f'  <text x="{x + w / 2}" y="{y + 15}" font-size="{tfs}" '
                 f'text-anchor="middle" fill="{DARK}" font-weight="600">{esc(title)}</text>')
    y0 = y + top
    for i, ln in enumerate(wrapped):
        o.append(f'  <text x="{x + w / 2}" y="{y0 + i * lh}" font-size="{fs}" '
                 f'text-anchor="middle" fill="{GREY}">{esc(ln)}</text>')
    return "\n".join(o), h


def chip(x, y, w, label, fill="#eef2f6", stroke="#8f9aa6", h=22, fs=8.4):
    return (f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" '
            f'fill="{fill}" stroke="{stroke}"/>\n'
            f'  <text x="{x + w / 2}" y="{y + h / 2 + fs * 0.36}" font-size="{fs}" '
            f'text-anchor="middle" fill="{DARK}">{esc(label)}</text>')


def arrow(x1, y, x2, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    m = "ab" if dash else "ag"
    col = "#b06a3b" if dash else "#5a6570"
    return (f'  <line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{col}" '
            f'stroke-width="1.1"{d} marker-end="url(#{m})"/>')


def loop(x_from, y_bottom, x_to, y_top, label):
    mid = y_bottom + 20
    o = [f'  <path d="M {x_from} {y_bottom} L {x_from} {mid} L {x_to} {mid} '
         f'L {x_to} {y_top}" fill="none" stroke="#b06a3b" stroke-width="1.1" '
         f'stroke-dasharray="5 4" marker-end="url(#ab)"/>',
         f'  <text x="{(x_from + x_to) / 2}" y="{mid - 7}" font-size="7.6" '
         f'text-anchor="middle" fill="{BROWN}">{esc(label)}</text>']
    return "\n".join(o), mid


def band(x, y, w, heading, cols):
    inner_w = w - 2 * PAD
    n = len(cols)
    seg = inner_w / n
    blocks, maxn = [], 0
    for i, (head, lines) in enumerate(cols):
        cx = x + PAD + seg * i + seg / 2
        wrapped = []
        for ln in lines:
            wrapped.extend(wrap(ln, seg - 14, 7.6))
        blocks.append((cx, head, wrapped))
        maxn = max(maxn, len(wrapped))
    hh = 32 + 13 + (maxn - 1) * 12 + PAD + 2
    o = [f'  <rect x="{x}" y="{y}" width="{w}" height="{hh}" rx="4" '
         f'fill="{C["band"][0]}" stroke="{C["band"][1]}"/>',
         f'  <text x="{x + w / 2}" y="{y + 17}" font-size="9.4" text-anchor="middle" '
         f'fill="{DARK}">{esc(heading)}</text>']
    for i, (cx, head, wrapped) in enumerate(blocks):
        o.append(f'  <text x="{cx}" y="{y + 33}" font-size="8.2" text-anchor="middle" '
                 f'fill="{DARK}" font-weight="600">{esc(head)}</text>')
        for j, ln in enumerate(wrapped):
            o.append(f'  <text x="{cx}" y="{y + 46 + j * 12}" font-size="7.6" '
                     f'text-anchor="middle" fill="{GREY}">{esc(ln)}</text>')
    for i in range(1, n):
        xx = x + PAD + seg * i
        o.append(f'  <line x1="{xx}" y1="{y + 27}" x2="{xx}" y2="{y + hh - 8}" '
                 f'stroke="#d8c8b4" stroke-width="1"/>')
    return "\n".join(o), hh


DEFS = """  <defs>
    <marker id="ag" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#5a6570"/>
    </marker>
    <marker id="ab" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="#b06a3b"/>
    </marker>
  </defs>"""

FONT = ("-apple-system, 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', "
        "'Microsoft YaHei', sans-serif")


def page(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" font-family="{FONT}">\n'
            f'{DEFS}\n  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>\n'
            f'  <text x="{w / 2}" y="24" font-size="14" text-anchor="middle" '
            f'fill="#1a1a1a" font-weight="600">{esc(title)}</text>\n'
            f'{body}\n</svg>\n')


def collabel(x, y, t):
    return (f'  <text x="{x}" y="{y}" font-size="10.5" fill="#8a9099" '
            f'font-weight="600">{esc(t)}</text>')
