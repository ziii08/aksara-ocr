#!/usr/bin/env python3
"""Make copies of the Sundanese fonts with the other shape of the letter ja.

Ja (U+1B8F) has two printed shapes. In every font of the training set its stem carries a bar to the
right at the top; other fonts, common on web pages and signs, draw it with a bar to the left, like the
top of za (U+1B90), followed by the same two strokes. A model that never saw the second shape reads it
as za. This tool joins the top half of a font's za to the bottom half of its ja and writes the result
as variant_zja_<name>; everything else in the font stays. The generator uses the copy like the
original font (training or held out, as the original).

Fonts without both letters, or whose letters have no height where only the stem is left, are skipped.
The copies fall under the terms of the originals: keep them local (git ignores them).

    python tools/make_font_variants.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "variant_zja_"
JA, ZA = 0x1B8F, 0x1B90
STEPS = 8     # straight pieces per curve
OVERLAP = 2   # font units the two halves share

Contour = list[tuple[float, float]]


def _bezier(points: list, t: float) -> tuple[float, float]:
    while len(points) > 1:
        points = [((1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1]) for a, b in zip(points, points[1:])]
    return points[0]


def outlines(glyphs, name: str) -> list[Contour]:
    """The closed contours of a glyph as polygons."""
    pen = DecomposingRecordingPen(glyphs)
    glyphs[name].draw(pen)
    done, cur = [], []
    for op, args in pen.value:
        if op == "moveTo":
            cur = [args[0]]
        elif op == "lineTo":
            cur.append(args[0])
        elif op == "curveTo":
            start = cur[-1]
            cur += [_bezier([start, *args], i / STEPS) for i in range(1, STEPS + 1)]
        elif op == "qCurveTo":  # on-curve points between two off-curve ones are implied
            *off, end = args
            for i, q in enumerate(off):
                nxt = end if i == len(off) - 1 else ((q[0] + off[i + 1][0]) / 2, (q[1] + off[i + 1][1]) / 2)
                start = cur[-1]
                cur += [_bezier([start, q, nxt], k / STEPS) for k in range(1, STEPS + 1)]
        else:
            done.append(cur)
    return done


def clip(contour: Contour, y: float, above: bool) -> Contour | None:
    """The part of a polygon above or below a height."""
    sign, out = (1 if above else -1), []
    for a, b in zip(contour, contour[1:] + contour[:1]):
        a_in, b_in = sign * (a[1] - y) >= 0, sign * (b[1] - y) >= 0
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (y - a[1]) / (b[1] - a[1])
            out.append((a[0] + t * (b[0] - a[0]), y))
    return out if len(out) > 2 else None


def crossings(contours: list[Contour], y: float) -> list[float]:
    return sorted(a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0])
                  for c in contours for a, b in zip(c, c[1:] + c[:1]) if (a[1] - y) * (b[1] - y) < 0)


def z_shaped_ja(ja: list[Contour], za: list[Contour]) -> tuple[list[Contour], float] | None:
    """Contours of the new letter and how much wider it is; None if the two do not fit together."""
    if not ja or not za or ja == za:
        return None
    ys = [p[1] for c in ja for p in c]
    low, high = min(ys), max(ys)
    for step in range(60, 86, 2):
        y = low + step / 100 * (high - low) + 0.37  # off the grid, so no corner lies on the cut
        a, b = crossings(ja, y), crossings(za, y)
        if len(a) == len(b) == 2 and abs((a[1] - a[0]) - (b[1] - b[0])) < 0.35 * (a[1] - a[0]):
            break
    else:
        return None
    dx = a[0] - b[0]
    new = [part for c in ja if (part := clip(c, y + OVERLAP, above=False))]
    new += [[(px + dx, py) for px, py in part] for c in za if (part := clip(c, y - OVERLAP, above=True))]
    left_ja, left_new = (min(p[0] for c in cs for p in c) for cs in (ja, new))
    wider = max(0.0, 0.6 * (left_ja - left_new))
    return [[(px + wider, py) for px, py in c] for c in new], wider


def convert(path: Path) -> Path | None:
    font = TTFont(path)
    cmap = font.getBestCmap() or {}
    if JA not in cmap or ZA not in cmap:
        return None
    glyphs = font.getGlyphSet()
    made = z_shaped_ja(outlines(glyphs, cmap[JA]), outlines(glyphs, cmap[ZA]))
    if made is None:
        return None
    contours = [[(round(x), round(y)) for x, y in c] for c in made[0]]
    name = cmap[JA]
    width = font["hmtx"][name][0] + round(made[1])
    pen = TTGlyphPen(None) if "glyf" in font else T2CharStringPen(width, None)
    for c in contours:
        pen.moveTo(c[0])
        for p in c[1:]:
            pen.lineTo(p)
        pen.closePath()
    if "glyf" in font:
        font["glyf"][name] = pen.glyph()
    else:
        strings = font["CFF "].cff.topDictIndex[0].CharStrings
        strings[name] = pen.getCharString(private=strings[name].private, globalSubrs=strings[name].globalSubrs)
    font["hmtx"][name] = (width, min(p[0] for c in contours for p in c))
    for tag in ("fvar", "gvar", "avar", "cvar", "HVAR", "MVAR", "STAT"):  # the new outline has no variations
        if tag in font:
            del font[tag]
    out = path.with_name(PREFIX + path.name)
    font.save(out)
    return out


def main() -> int:
    for path in sorted((ROOT / "data/fonts/sunda").glob("*.[ot]tf")):
        if path.name.startswith(PREFIX):
            continue
        out = convert(path)
        print(f"{'wrote' if out else 'skip '} {out.name if out else path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
