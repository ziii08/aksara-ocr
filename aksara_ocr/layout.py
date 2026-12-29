# SPDX-License-Identifier: Apache-2.0
"""What keeps the lines of a page from being told apart: a printed frame, an upright rule, bent paper.

Lines are found by the empty rows between them. A frame or a rule puts ink into every row, and on a page
that bends towards the spine of its book the lines rise into each other's rows. All functions here take
the ink of a page (True or 1 = ink)."""
from __future__ import annotations

import cv2
import numpy as np

FRAME_SHARE, FRAME_DEPTH, FRAME_ROUND, FRAME_LETTERS = 0.3, 0.06, 0.8, 5  # see frame()
RULE = 6.0  # letter heights: ink this tall is no letter
STRIPS, BANDS = 14, 7  # see bend()
BEND_GAIN, BEND_LEAST, BEND_AGREED = 1.15, 0.35, 0.85  # sharper rows, letter heights, share of the strips


def _box(k: int) -> np.ndarray:
    return np.ones((k, k), np.uint8)


def frame(ink: np.ndarray) -> np.ndarray | None:
    """Where a printed frame lies: a line, or a row of small motifs, that runs around text. It is one shape
    that lies along the outside of its own outline nearly all the way round, with several letters inside.
    Motifs are joined first by thickening the ink step by step; the frame is there before the text joins it."""
    h, w = ink.shape
    f = min(1.0, 800 / max(h, w))
    small = ink.astype(np.uint8)
    if f < 1:
        small = (cv2.resize(ink.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA) > 0.25).astype(np.uint8)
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
            return cv2.resize(cv2.dilate(ring, _box(3)), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return None


def upright_rules(ink: np.ndarray, body: float) -> np.ndarray | None:
    """Where ink runs down the page for several letter heights without a break, such as the dark fold beside a
    page or the line between columns. body = letter height."""
    tall = int(RULE * body)
    if body < 5 or ink.shape[0] < 1.3 * tall:
        return None
    side = np.ones((1, 5), np.uint8)  # it may lean a little
    m = cv2.dilate(ink.astype(np.uint8), side)
    m = cv2.dilate(cv2.erode(m, np.ones((tall, 1), np.uint8)), np.ones((tall, 1), np.uint8))
    return cv2.dilate(m, side).astype(bool) if m.any() else None


def letter_height(ink: np.ndarray) -> float:
    """Height of the shape that holds the middle pixel of the ink, by height: dust has little ink, however
    much of it there is."""
    st = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)[2][1:]
    st = st[st[:, cv2.CC_STAT_HEIGHT] < ink.shape[0] / 6]  # frames, rules, pictures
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


def bend(ink: np.ndarray) -> np.ndarray | None:
    """How far down each pixel's row lies compared with the middle of the page, for a page whose lines are
    not straight; None if they are. The page is cut into upright strips; the rows of neighbouring strips are
    compared band by band, and one smooth surface is laid through the differences."""
    h, w = ink.shape
    f = min(1.0, 800 / max(h, w))
    small = cv2.resize(ink.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    least = BEND_LEAST * f * letter_height(ink)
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
    return cv2.resize(down / f, (w, h), interpolation=cv2.INTER_LINEAR)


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
