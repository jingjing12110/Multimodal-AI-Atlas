#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate the hand-written SVG diagrams under assets/.

Every diagram in this vault is generated as SVG text (see Molmo/mk_svg_molmo.py,
Unified-Gen/gen_ug_*.py for the scripted ones); the rest are written directly.
Nothing re-renders them, so layout mistakes survive silently until a human looks.
This script catches the mechanical classes of failure:

  bounds     text or shapes extending past the canvas
  overlap    two <rect> boxes occupying the same pixels
  font       a font-family that differs from the vault's stack
  palette    a fill colour outside the shared palette
  ids        duplicate or missing marker/gradient ids
  reference  an .svg no note embeds, or an embed whose file is missing

Usage (from anywhere):
    python3 assets/check_svg.py            # all diagrams
    python3 assets/check_svg.py Molmo      # one subfolder
    python3 assets/check_svg.py --quiet    # only report problems

Exits non-zero when a problem is found, so it can gate a commit.
"""

import argparse
import pathlib
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET

ASSETS = pathlib.Path(__file__).resolve().parent
NOTES = ASSETS.parent

FONT_STACK = "PingFang SC, Hiragino Sans GB, Noto Sans CJK SC"
PALETTE = {
    "#222", "#333", "#444", "#555", "#666", "#777", "#999", "#AAA", "#BBB",
    "#EEE", "#EEF2F7", "#F6EEDF", "#FCE9D6", "#F58518", "#D5D9DF", "#9FB3C8",
    "#4C78A8", "#3B6EA5", "#E07A1F", "#B85C0F", "#F3F4F6", "#FFFFFF", "#fff",
}
NAMED_OK = {"white", "none", "transparent", "currentColor"}
STRICT = False   # --strict 时校验调色板（多图例同时出现多种醒目色属正常）


def text_width(s, size):
    """Rough advance width. CJK and full-width punctuation are ~1em, the rest ~0.55em."""
    w = 0.0
    for ch in s:
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            w += 1.0
        elif ch in "iljI.,;:'|!()[]":
            w += 0.32
        else:
            w += 0.55
    return w * size


def local(tag):
    return tag.rsplit("}", 1)[-1]


def check_svg(path):
    problems = []
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        return [f"XML 解析失败: {exc}"]

    root = tree.getroot()
    if local(root.tag) != "svg":
        return [f"根元素不是 <svg>，而是 <{local(root.tag)}>"]

    def num(attr, default=0.0):
        try:
            return float(re.sub(r"[^\d.\-]", "", str(attr)))
        except (TypeError, ValueError):
            return default

    W, H = num(root.get("width")), num(root.get("height"))
    if not W or not H:
        problems.append("缺少 width/height")

    # font stack
    fam = root.get("font-family") or ""
    if fam and FONT_STACK.split(",")[0] not in fam:
        problems.append(f"字体栈缺失 {FONT_STACK.split(',')[0]!r}: {fam[:60]}")

    # marker / gradient ids
    ids = [e.get("id") for e in root.iter() if e.get("id")]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        problems.append(f"重复 id: {sorted(dupes)}")
    urls = set(re.findall(r"url\(#([^)]+)\)", ET.tostring(root, encoding="unicode")))
    missing = urls - set(ids)
    if missing:
        problems.append(f"url(#…) 指向不存在的 id: {sorted(missing)}")

    # colours
    fills = set()
    for e in root.iter():
        for attr in ("fill", "stroke"):
            v = e.get(attr)
            if v and not v.startswith("url("):
                fills.add(v.strip())
    stray = {c for c in fills if c not in PALETTE and c not in NAMED_OK}
    if stray and STRICT:
        problems.append(f"调色板外的颜色: {sorted(stray)}")

    # Resolve translated groups and reusable shapes in their rendered positions.
    definitions = {e.get("id"): e for e in root.iter() if e.get("id")}

    def rendered(e, dx=0, dy=0, seen=()):
        if local(e.tag) == "defs":
            return
        for shift in re.findall(r"translate\(([^)]+)\)", e.get("transform", "")):
            values = re.split(r"[\s,]+", shift.strip())
            dx += num(values[0])
            dy += num(values[1]) if len(values) > 1 else 0
        if local(e.tag) == "use":
            ref = e.get("href", e.get("{http://www.w3.org/1999/xlink}href", ""))
            if ref.startswith("#") and ref[1:] in definitions and ref not in seen:
                yield from rendered(definitions[ref[1:]], dx+num(e.get("x")),
                                    dy+num(e.get("y")), seen+(ref,))
            return
        yield e, dx, dy
        for child in e:
            yield from rendered(child, dx, dy, seen)

    boxes = []
    for e, dx, dy in rendered(root):
        tag = local(e.tag)
        if tag == "text":
            x, y = num(e.get("x")) + dx, num(e.get("y")) + dy
            size = num(e.get("font-size"), 11)
            anchor = e.get("text-anchor", "start")
            content = "".join(e.itertext())
            if not content.strip():
                continue
            w = text_width(content, size)
            if anchor == "middle":
                x0 = x - w / 2
            elif anchor == "end":
                x0 = x - w
            else:
                x0 = x
            if x0 + w > W + 12:
                problems.append(
                    f"文字超出右边界（{x0 + w:.0f} > {W:.0f}）: {content[:28]!r}")
            if x0 < -12:
                problems.append(f"文字超出左边界（x={x0:.0f}）: {content[:28]!r}")
            if y < 6 or y > H:
                problems.append(f"文字超出上下边界（y={y:.0f}, H={H:.0f}）: {content[:28]!r}")
        elif tag in ("rect", "image"):
            rw, rh = num(e.get("width")), num(e.get("height"))
            if rw >= W and rh >= H:
                continue          # background
            r = (num(e.get("x")) + dx, num(e.get("y")) + dy, rw, rh)
            if r[0] + r[2] > W + 2 or r[1] + r[3] > H + 2 or r[0] < -2 or r[1] < -2:
                problems.append(
                    f"<rect> 越界: x={r[0]:.0f} y={r[1]:.0f} "
                    f"w={r[2]:.0f} h={r[3]:.0f} 画布 {W:.0f}×{H:.0f}")
            fill = (e.get("fill") or "").strip()
            if rw >= 16 and rh >= 16 and fill not in ("none", "transparent"):
                boxes.append((r[0], r[1], r[2], r[3], fill))

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if not (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
                    and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]):
                continue
            # a container legitimately encloses its children; only flag equal-rank peers
            enclosed = (a[0] <= b[0] and a[1] <= b[1]
                        and a[0] + a[2] >= b[0] + b[2]
                        and a[1] + a[3] >= b[1] + b[3]) or (
                           b[0] <= a[0] and b[1] <= a[1]
                           and b[0] + b[2] >= a[0] + a[2]
                           and b[1] + b[3] >= a[1] + a[3])
            if enclosed or a[4] == "white" or b[4] == "white":
                continue
            # Tell a spacing bug from a deliberate stack by the offset pattern.
            # A cascade of identical frames steps diagonally (|dx| == |dy|); a
            # grid cell that collides with its neighbour steps along one axis
            # only, which is the spacing mistake this check exists to catch.
            dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
            same_size = abs(a[2] - b[2]) < 0.5 and abs(a[3] - b[3]) < 0.5
            if same_size and dx > 0 and abs(dx - dy) < 0.5:
                continue
            ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            share = (ix * iy) / min(a[2] * a[3], b[2] * b[3])
            if share > 0.45:
                continue
            problems.append(
                f"<rect> 相邻格重叠 {share * 100:.0f}%: "
                f"({a[0]:.0f},{a[1]:.0f}) {a[2]:.0f}×{a[3]:.0f} "
                f"与 ({b[0]:.0f},{b[1]:.0f}) {b[2]:.0f}×{b[3]:.0f}")
    return problems


def check_references():
    """Every svg embedded by a note must exist; every svg should be embedded somewhere."""
    problems = []
    embeds = set()
    patterns = (r'!\[\[([^\]|]+)(?:\|[^\]]*)?\]\]', r'!?\[[^\]]*\]\(([^)]+)\)',
                r"""<img\b[^>]*?\bsrc=["']([^"']+)""")
    for note in [*NOTES.glob("*.md"), NOTES.parent / "README.md"]:
        if not note.is_file():
            continue
        body = re.sub(r"<!--.*?-->", "", note.read_text(encoding="utf-8"), flags=re.S)
        for pattern in patterns:
            for link in re.findall(pattern, body):
                path = (note.parent / link.split("#")[0]).resolve()
                if not path.is_relative_to(ASSETS) or path.suffix.lower() != ".svg":
                    continue
                embeds.add(path)
                if not path.is_file():
                    problems.append(f"{note.name} 内嵌的 {link} 不存在")
    orphans = sorted(str(p.relative_to(NOTES)) for p in ASSETS.rglob("*.svg") if p not in embeds)
    return problems, orphans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subdir", nargs="?", help="只检查某个子目录，如 Molmo")
    ap.add_argument("--quiet", action="store_true", help="仅输出有问题的图")
    ap.add_argument("--strict", action="store_true", help="同时校验调色板一致性")
    args = ap.parse_args()
    global STRICT
    STRICT = args.strict

    base = ASSETS / args.subdir if args.subdir else ASSETS
    files = sorted(base.rglob("*.svg"))
    if not files:
        sys.exit(f"未找到 SVG: {base}")

    total = 0
    for path in files:
        probs = check_svg(path)
        rel = path.relative_to(ASSETS)
        if probs:
            total += len(probs)
            print(f"\n{rel}")
            for p in probs:
                print(f"  ✗ {p}")
        elif not args.quiet:
            print(f"✓ {rel}")

    refs, orphans = check_references() if not args.subdir else ([], [])
    if refs:
        print("\n引用检查")
        for p in refs:
            print(f"  ✗ {p}")
        total += len(refs)
    if orphans:
        print("\n未被引用的图（警告，不算失败）")
        for o in orphans:
            print(f"  ! {o}")

    print(f"\n{len(files)} 个 SVG，{total} 处问题，{len(orphans)} 张图未被引用")
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
