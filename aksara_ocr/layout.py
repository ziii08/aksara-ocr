# SPDX-License-Identifier: Apache-2.0
"""What keeps the lines of a page from being told apart: a frame, an upright rule, a picture, bent paper.

Lines are found by the empty rows between them. A frame, a rule or a picture puts ink into every row, and on a page
that bends towards the spine of its book the lines rise into each other's rows. All of this is measured on
a small copy of the page's ink (see smaller): at full size it would take longer than the reading."""
from __future__ import annotations

import cv2
import numpy as np

FRAME_SHARE, FRAME_DEPTH, FRAME_ROUND, FRAME_LETTERS = 0.3, 0.06, 0.8, 5  # see frame()
SMALL = 800  # pixels
RULE = 6.0  # letter heights: ink this tall is no letter
DUST = 0.1  # share of the ink, see letter_height()
PICTURE_WIDE, PICTURE_RULES = 0.5, 0.05  # see upright_rules()
STRIPS, BANDS = 14, 7  # see bend()
BEND_GAIN, BEND_LEAST, BEND_AGREED = 1.15, 0.35, 0.85  # sharper rows, letter heights, share of the strips


def _box(k: int) -> np.ndarray:
    return np.ones((k, k), np.uint8)


def smaller(ink: np.ndarray) -> tuple[np.ndarray, float]:
    """How much of each pixel of a copy of at most 800 pixels is ink, 0..1, and the scale of the copy."""
    f = min(1.0, SMALL / max(ink.shape))
    return cv2.resize(ink.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA), f


def frame(small: np.ndarray) -> tuple[np.ndarray, bool] | None:
    """Where a printed frame lies, and whether it is made of motifs: a line, or a row of small motifs, that runs
    around text. It is one shape that lies along the outside of its own outline nearly all the way round, with
    several letters inside. Motifs are joined first by thickening the ink step by step; the frame is there before
    the text joins it. small: ink, 0 or 1."""
    sh, sw = small.shape
    for grow in (1, 3, 5, 7, 9):
        thick = cv2.dilate(small, _box(grow)) if grow > 1 else small
        _, labels, st, _ = cv2.connectedComponentsWithStats(thick, connectivity=8)
        for i in np.flatnonzero((st[:, 2] >= FRAME_SHARE * sw) & (st[:, 3] >= FRAME_SHARE * sh)):
            if i == 0:
                continue
            x, y, bw, bh, _ = st[i]
            shape = np.pad((labels[y:y + bh, x:x + bw] == i).astype(np.uint8), 1)
            hull = cv2.convexHull(cv2.findNonZero(shape))
            whole = cv2.fillConvexPoly(np.zeros_like(shape), hull, 1)
            depth = cv2.distanceTransform(whole, cv2.DIST_L2, 3)
            on = shape > 0
            limit = min(3 * float(np.median(depth[on])) + 1, FRAME_DEPTH * min(bw, bh))
            if (depth[on] <= limit).mean() < 0.85:
                continue
            outline = (whole > 0) & (depth < 1.5)
            if cv2.dilate(shape, _box(2 * int(limit) + 1))[outline].mean() < FRAME_ROUND:
                continue
            inside = np.pad(small[y:y + bh, x:x + bw], 1) & (depth > limit) & ~on
            if cv2.connectedComponents(inside.astype(np.uint8))[0] <= FRAME_LETTERS:
                continue
            ring = np.zeros_like(small)  # a letter may touch the frame: only what is near the outside
            ring[y:y + bh, x:x + bw] = (on & (depth <= limit))[1:-1, 1:-1]
            return cv2.dilate(ring, _box(3)).astype(bool), grow > 1
    return None


def letters_in(ink: np.ndarray, where: np.ndarray, body: float) -> np.ndarray:
    """The letters among the ink there. In the small copy a letter close to a line has grown together with it;
    at full size it is a shape of its own, as high as a letter, which no piece of a line is."""
    _, labels, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    w, h = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]
    letter = (h >= 0.5 * body) & (h <= 3 * body) & (w >= 0.3 * body) & (w <= 4 * body)
    letter[0] = False
    return letter[labels] & where


def upright_rules(small: np.ndarray, body: float) -> np.ndarray | None:
    """Where ink runs down the page for several letter heights without a break, such as the dark fold beside a
    page or the line between columns. A shape that has such ink over most of its width is a picture, and all of
    it is taken; text that only touches a rule stays. small: ink, 0 or 1; body = letter height."""
    tall = int(RULE * body)
    if tall < 15 or small.shape[0] < 1.3 * tall:
        return None
    m = cv2.dilate(small, np.ones((1, 3), np.uint8))  # it may lean a little
    m = cv2.dilate(cv2.erode(m, np.ones((tall, 1), np.uint8)), np.ones((tall, 1), np.uint8))
    if not m.any():
        return None
    rules = cv2.dilate(m, np.ones((1, 3), np.uint8)).astype(bool)
    _, labels, st, _ = cv2.connectedComponentsWithStats(small, connectivity=8)
    on = labels * rules
    for i in np.unique(on[on > 0]):
        x, y, bw, bh, area = st[i]
        part = on[y:y + bh, x:x + bw] == i
        across = np.flatnonzero(part.any(axis=0))
        if bw > 2 * body and across[-1] - across[0] + 1 >= PICTURE_WIDE * bw and part.sum() >= PICTURE_RULES * area:
            rules[y:y + bh, x:x + bw] |= cv2.dilate((labels[y:y + bh, x:x + bw] == i).astype(np.uint8), _box(3)) > 0
    return rules


def letter_height(parts: np.ndarray, h: int) -> float:
    """Height of the shape that holds the middle pixel of the ink, by height: dust has little ink, however
    much of it there is. parts: OpenCV's stats of the connected pieces of ink, h: height of the page."""
    st = parts[1:]
    tall = st[:, cv2.CC_STAT_HEIGHT]
    small = tall < h / 6  # not frames, rules, pictures
    if st[small, cv2.CC_STAT_AREA].sum() < DUST * st[:, cv2.CC_STAT_AREA].sum():
        small = tall < 0.9 * h  # next to no other ink: a word in large letters, with some dust around it
    st = st[small]
    if not len(st):
        return 0.0
    st = st[np.argsort(st[:, cv2.CC_STAT_HEIGHT])]
    area = np.cumsum(st[:, cv2.CC_STAT_AREA])
    return float(st[np.searchsorted(area, area[-1] / 2), cv2.CC_STAT_HEIGHT])


def _sharpness(ink: np.ndarray) -> float:
    return float((np.diff(ink.sum(axis=1)) ** 2).sum())


def shifted(ink: np.ndarray, down: np.ndarray, fill: float = 0, how: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Every pixel taken from `down` pixels further down."""
    h, w = ink.shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(ink, x, y + down, how, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def _terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """x, y in -1..1: what a page can bend like; 0 in the middle column"""
    return np.stack([x, x * x, x ** 3, x * y, x * x * y, x ** 3 * y, x * y * y], axis=-1)


def bend(small: np.ndarray, body: float) -> np.ndarray | None:
    """How far down each pixel's row lies compared with the middle of the page, for a page whose lines are
    not straight; None if they are. The page is cut into upright strips; the rows of neighbouring strips
    are compared band by band, and one smooth surface is laid through the differences.
    small: ink, 0..1; body = letter height."""
    sh, sw = small.shape
    least = BEND_LEAST * body
    edges = np.linspace(0, sw, STRIPS + 1).astype(int)
    middle, bands = (edges[1:] + edges[:-1]) / sw - 1, (np.arange(BANDS) + 1) / (BANDS + 1) * 2 - 1
    inked = np.stack([small[int(j * sh / BANDS):int((j + 1) * sh / BANDS), a:b].sum() for j in range(BANDS)
                      for a, b in zip(edges, edges[1:])]).reshape(BANDS, STRIPS)
    coarse = _terms(*np.meshgrid(middle, bands))[inked > 0.2 * inked.mean()]
    level, coef, surface = small, np.zeros(7), None
    for _ in range(3):
        found = _bend_step(level, edges, middle)
        if found is None:
            return None
        coef, agreed = coef + found[0], found[1]
        if surface is None:
            if np.ptp(coarse @ coef) < 0.7 * least:  # most pages: nothing to do
                return None
            surface = _terms(*np.meshgrid(np.linspace(-1, 1, sw, dtype=np.float32), np.linspace(-1, 1, sh, dtype=np.float32)))
        down = surface @ coef.astype(np.float32)
        level = shifted(small, down)
    ys, xs = np.nonzero(small > 0.3)
    if agreed < BEND_AGREED or np.ptp(np.percentile(down[ys, xs], [2, 98])) < least \
            or _sharpness(level) < BEND_GAIN * _sharpness(small):
        return None
    return down


def _bend_step(level: np.ndarray, edges: np.ndarray, middle: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The weights of _terms that bring neighbouring strips to the same height, and the share of strips
    that agree with them."""
    sh, most = level.shape[0], max(3, int(0.012 * level.shape[0]))
    rows = np.stack([level[:, a:b].sum(axis=1) for a, b in zip(edges, edges[1:])]).astype(np.float32)
    rows = cv2.GaussianBlur(rows, (0, 0), sigmaX=1.0, sigmaY=0.01)
    near = np.lib.stride_tricks.sliding_window_view(np.pad(rows[1:], ((0, 0), (most, most))), 2 * most + 1, axis=1)
    lean, by, weights = [], [], []
    for j in range(BANDS):
        y0, y1 = int(j * sh / (BANDS + 1)), int((j + 2) * sh / (BANDS + 1))
        u = rows[:-1, y0:y1] - rows[:-1, y0:y1].mean(axis=1, keepdims=True)
        v = near[:, y0:y1] - near[:, y0:y1].mean(axis=1, keepdims=True)
        score = np.einsum("ky,kys->ks", u, v) / np.sqrt((u * u).sum(axis=1)[:, None] * (v * v).sum(axis=1) + 1e-6)
        y = np.float64((y0 + y1) / sh - 1)
        for k in np.flatnonzero(score.max(axis=1) >= 0.3):
            lean.append(_terms(middle[k + 1], y) - _terms(middle[k], y))
            by.append(int(np.argmax(score[k])) - most)
            weights.append(score[k].max())
    if len(by) < 20:
        return None
    a, b, weight, step = np.array(lean), np.array(by, float), np.array(weights), np.zeros(7)
    for _ in range(5):  # a strip may be matched with the wrong line: trust what fits
        trust = np.sqrt(weight / (1 + (a @ step - b) ** 2))
        step = np.linalg.lstsq(np.vstack([a * trust[:, None], 0.05 * np.eye(7)]), np.concatenate([b * trust, np.zeros(7)]), rcond=None)[0]
    return step, float((np.abs(a @ step - b) < 1.5).mean())


COLUMN, NARROW, FILLED = 8.0, 0.3, 0.75  # see blocks(): letter heights, share of the wider column, share of a line
GUTTER = {2: 3.0, 3: 2.2, 4: 1.6}  # lines beside a gutter (or more): its least width in letter heights
FLUSH = 0.7  # ... of which this much is enough when the lines to the right all start at the same place


def _starts(ink: np.ndarray, body: float) -> list[int]:
    """Where the lines of text begin that are long enough for a column, with letters nearly all along: numbers and
    words far apart are the cells of a table, which is read across. Marks above or below the letters have rows of
    their own in clear print; they are no lines."""
    on = np.flatnonzero(np.diff(np.concatenate([[0], (ink.sum(axis=1) > 0.3).astype(np.int8), [0]])))
    starts, last = [], -np.inf
    for a, b in zip(on[::2], on[1::2]):
        xs = np.flatnonzero(ink[a:b].max(axis=0) > 0.3)
        if b - a < 0.7 * body or not xs.size or xs[-1] - xs[0] < COLUMN * body:
            continue
        gaps = np.diff(xs) - 1
        if gaps[gaps > 1.5 * body].sum() > (1 - FILLED) * (xs[-1] - xs[0]):
            continue
        if (a + b) / 2 - last >= 2 * body:
            starts.append(int(xs[0]))
            last = (a + b) / 2
    return starts


def _gutter(ink: np.ndarray, body: float) -> tuple[int, int, int, int] | None:
    """The tallest empty strip (left, right, top, bottom) with lines of text on both sides. Two lines may have
    wide spaces above each other by chance: the fewer lines beside it, the wider it must be."""
    h, w = ink.shape
    wide = max(3, round(FLUSH * min(GUTTER.values()) * body))
    if w < 2 * COLUMN * body:
        return None
    empty = cv2.erode((ink < 0.1).astype(np.uint8), np.ones((1, wide), np.uint8), borderValue=0)
    run, best, end = np.zeros(w, int), np.zeros(w, int), np.zeros(w, int)
    for y in range(h):
        run = (run + 1) * empty[y]
        longer = run > best
        best[longer], end[longer] = run[longer], y + 1
    tried: list[tuple[int, int]] = []
    for x in np.argsort(-best, kind="stable"):
        a, b = int(end[x] - best[x]), int(end[x])
        if b - a < 3 * body or len(tried) > 12:
            return None
        if any(abs(x - u) < wide and abs(a - v) < body for u, v in tried):
            continue
        tried.append((int(x), a))
        left, right = ink[a:b, :x], ink[a:b, x:]
        starts = _starts(right, body)
        lines = min(len(_starts(left, body)), len(starts))
        if lines < min(GUTTER):
            continue
        xs, us = np.flatnonzero(left.max(axis=0) > 0.3), np.flatnonzero(right.max(axis=0) > 0.3)
        x0, x1 = int(xs[-1]) + 1, int(x + us[0])
        widths = int(xs[-1] - xs[0]), int(us[-1] - us[0])
        if min(widths) >= NARROW * max(widths) and \
                x1 - x0 >= GUTTER[min(lines, max(GUTTER))] * body * (FLUSH if np.ptp(starts) < 0.5 * body else 1):
            return x0, x1, a, b
    return None


def blocks(ink: np.ndarray, body: float) -> list[tuple[int, int, int, int]] | None:
    """Blocks of text (left, right, top, bottom) in reading order, for a page set in columns: what is above the
    columns, each column from left to right, what is below. None for any other page, also when a strip would
    cut off a part too narrow for lines of text: the numbers of a list, or the cells of a letter chart, are
    read across. ink: small copy, 0..1; body = letter height."""
    if body < 3:
        return None
    found = _blocks(ink, body, 0)
    return found if found and len(found) > 1 else None


def _blocks(ink: np.ndarray, body: float, depth: int) -> list[tuple[int, int, int, int]] | None:
    h, w = ink.shape
    cut = _gutter(ink, body) if depth < 4 else None
    if cut is None:
        return [(0, w, 0, h)]
    left, right, a, b = cut
    middle, out = (left + right) // 2, []
    across = ink.sum(axis=1)
    if a > 0:  # the emptiest row between the text above and the columns
        a += int(np.argmin(across[a:a + max(1, round(body))]))
    if b < h:
        first = max(a + 1, b - max(1, round(body)))
        b = first + int(np.argmin(across[first:b]))
    for x0, x1, y0, y1 in ((0, w, 0, a), (0, middle, a, b), (middle, w, a, b), (0, w, b, h)):
        part = ink[y0:y1, x0:x1]
        if not part.size or part.sum() < 0.1 * body * body:
            continue
        xs = np.flatnonzero(part.sum(axis=0) > 0.1)
        if y0 == a and (xs.size == 0 or xs[-1] - xs[0] < COLUMN * body):
            return None
        inner = _blocks(part, body, depth + 1)
        if inner is None:
            return None
        out += [(x0 + u, x0 + v, y0 + t, y0 + s) for u, v, t, s in inner]
    return out


RULING = 6  # this many parallel lines at even distances are ruled paper


def ruling(dark: np.ndarray) -> list[tuple[float, float]] | None:
    """The printed lines of ruled paper, as (height in the middle, slope), or None. dark: how much darker than
    what is above and below it each pixel is, at most SMALL pixels wide and high. Lines on other pages (tables,
    underlines, a frame) are few or at uneven distances."""
    w = dark.shape[1]
    on = cv2.dilate((dark > 14).astype(np.uint8), np.ones((2, 1), np.uint8))
    on = cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((1, max(9, int(0.03 * w))), np.uint8))
    found = cv2.HoughLinesP(on, 1, np.pi / 720, int(0.2 * w), minLineLength=0.35 * w, maxLineGap=0.12 * w)
    if found is None:
        return None
    x0, y0, x1, y1 = found.reshape(-1, 4).astype(float).T
    slope = (y1 - y0) / np.maximum(x1 - x0, 1)
    middle = y0 + slope * (w / 2 - x0)
    lines: list[tuple[float, float]] = []
    for k in np.argsort(x0 - x1):  # the longest first
        if abs(slope[k]) < 0.17 and all(abs(middle[k] - m) > 5 for m, _ in lines):
            lines.append((float(middle[k]), float(slope[k])))
    lines.sort()
    gaps = np.diff([m for m, _ in lines])
    if len(gaps) < RULING - 1:
        return None
    even = np.abs(gaps[1:] - gaps[:-1]) < 0.2 * np.minimum(gaps[1:], gaps[:-1])  # in perspective they change slowly
    return lines if even.sum() >= max(RULING - 2, 0.5 * len(even)) else None
