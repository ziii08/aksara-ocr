"""The Aksara Lens OCR pipeline: page cleanup, line finding, recognition of whole lines, word
spaces at cuts (Sunda), letter boxes for the text layer, and the non-aksara line filter.

Everything that reads an image (Lens, the evaluators, the command line) goes through
run_pipeline(), so benchmark numbers describe what users get."""
from __future__ import annotations

import base64
import unicodedata
from functools import cache

import cv2
import numpy as np

from . import decode, layout, letter_order, script_filter
from .measure import per_image, remember, round_morphology
from .models import get_model
from .orthography import ALL_MARKS, JAWA_BASE, JAWA_HAS_VOWEL, RULES, is_valid
from .recognizer import OCR, background_is_bright, ink_box, otsu_threshold, read_lines
from .scripts import SCRIPTS

MAX_SIDE = 2000          # downscale big phone photos before segmentation
SURE_AKSARA = 0.9        # script filter: next to this many lines that are surely aksara, a line that is ...
SURE_READ = 0.85         # ... and read this clearly, in the right direction (unsure)
SURE_LINES = 2           # ... more likely other text, and is read unsurely as well, is dropped (doubtful_lines)
JUNK_CONF = 0.45         # auto mode: a line read this unsure next to good lines is noise, not text ...
JUNK_HEIGHT = 0.7        # ... if it is also lower than this x the tallest good line
LOW_CONF = 0.60          # characters below this are flagged in the UI
ALT_CONF = 0.05  # an unsure letter may be something else that is at least this probable
DOUBLED = frozenset("꧈꧉꧊꧋.,:!?")  # printed twice now and then, but more often one mark read twice: always asked for
WORD_SPACE_GAP = 0.35    # gap between chunks >= this * line height -> word space (scripts that have them)
# cleanup: "focus" (crop to bright panel), "frame" (edge bars, page borders), "dots" (halftone background, specks),
# "light" (uneven lighting)
DEFAULT_PREP = ("focus", "frame", "dots", "light")
PER_LINE_SCRIPT = True  # script "auto": a line may go to the other model (mix_scripts)
PER_LINE_MARGIN = 0.15  # ... when that model is this much more confident
PROBE_LINES = 2  # script "auto": so many clear lines tell the script of the page (run_pipelines)
CLEAR_LEAD = 0.05  # ... clear: one model leads by this much on a line of at least ...
CLEAR_LETTERS = 10  # ... this many letters, or is more confident by 2 x PER_LINE_MARGIN on a shorter one
LETTER_ORDER = 0.03  # script "auto": weight of how well the letters follow each other, next to the confidence ...
ORDER_LETTERS = 5  # ... in full from this many letters on; the order says nothing about a single letter
MISSED_LETTERS = 0.3  # script "auto": a model that read less than half the letters of another loses up to this much
MIN_EXTRA_LETTERS = 3   # ... and a line only that model kept is added if it has this many letters
ORTHO_DECODE = True     # re-read lines whose greedy reading cannot be written (decode.constrained_beam)
DEFAULT_MODE = "auto"    # whole line at once; only very long lines are cut (see split_long_line)
DOT_LIMIT = 4.0          # isolated dots per 1000 px that mark a dotted background
MAX_LINE_ASPECT = 16.0   # ink width / ink height above which a line is cut



# ------------------------------------------------------------------ segmentation with boxes
# Mirrors recognizer.segment_into_lines / recognizer.segment_line_vertically but also returns coordinates.
# check_parity() asserts the crops are identical to the eval functions.
def lines_with_boxes(gray: np.ndarray, min_lh: int | None = None) -> list[tuple[int, int]]:
    """min_lh: shortest run of text rows kept as a line (default: 2.5% of the image, 5-24 px).
    Mode auto passes a small value and lets drop_thin_strips judge short runs by their ink:
    a line without marks above/below can be under 2.5% of a page of many lines."""
    h, w = gray.shape
    otsu = otsu_threshold(gray)
    text_mask = gray <= otsu if background_is_bright(gray) else gray > otsu
    is_text_row = text_mask.sum(axis=1) > min(max(int(np.ceil(w * 0.003)), 1), 6)
    if min_lh is None:
        min_lh = min(max(int(np.ceil(h * 0.025)), 5), 24)
    max_gap = min(max(int(round(min_lh * 0.8)), 6), 25)
    spans, start, blank = [], None, 0

    def emit(s, e):
        lh = e - s
        if lh >= min_lh:
            pad = min(max(int(np.ceil(lh * 0.15)), 4), 15)
            y0 = max(0, s - pad)
            spans.append((y0, y0 + min(h - y0, lh + 2 * pad)))

    for y in range(h):
        if is_text_row[y]:
            if start is None:
                start = y
            blank = 0
        elif start is not None:
            blank += 1
            if blank > max_gap:
                # last text row is y - blank. The end is exclusive, so this drops that row; the
                # model was trained on these crops and +1 made NusaAksara Sunda worse (53 -> 63 edits)
                emit(start, y - blank)
                start, blank = None, 0
    if start is not None:
        emit(start, h - blank)
    return spans or [(0, h)]


def chunks_with_boxes(line: np.ndarray) -> list[tuple[int, int]]:
    """x-ranges (in line coordinates) of the chunks recognizer.segment_line_vertically produces."""
    h, w = line.shape
    otsu = otsu_threshold(line)
    text_mask = line <= otsu if background_is_bright(line) else line > otsu
    col = text_mask.sum(axis=0)
    thr = min(max(int(np.ceil(h * 0.015)), 1), 4)
    active = np.where(col > thr)[0]
    if active.size == 0:
        return [(0, w)]
    side = min(max(int(round(h * 0.12)), 4), 18)
    x0, x1 = max(0, int(active.min()) - side), min(w - 1, int(active.max()) + side)
    dens = col[x0: x1 + 1]
    tw = x1 + 1 - x0
    runs, inb, s = [], False, 0
    for x, b in enumerate(dens <= thr):
        if b and not inb:
            s, inb = x, True
        elif not b and inb:
            runs.append((s, x))
            inb = False
    if inb:
        runs.append((s, tw))
    max_w = min(max(int(round(h * 4.2)), 120), 420)
    min_w = min(max(int(round(h * 0.9)), 32), 120)
    min_gap = min(max(int(round(h * 0.08)), 3), 14)
    whole = [(x0, x1 + 1)]
    if tw <= max_w or not runs:
        return whole
    cands = [(a + b) // 2 for a, b in runs if b - a >= min_gap and min_w < (a + b) // 2 < tw - min_w]
    if not cands:
        return whole
    segs, cur = [], 0
    while tw - cur > max_w:
        ideal = cur + max_w
        before = [x for x in cands if cur + min_w < x <= ideal]
        after = [x for x in cands if x > cur + min_w]
        split = before[-1] if before else after[0] if after else min(max(ideal, cur + min_w), tw)
        segs.append((x0 + cur, x0 + split))
        cur = min(max(split, cur + 1), tw)
    if cur < tw:
        segs.append((x0 + cur, x0 + tw))
    return segs if len(segs) > 1 else whole


@per_image
def segmentation_mask(gray: np.ndarray) -> np.ndarray:
    """Ink mask for finding lines only (reading uses the image itself). Photos of screens carry
    moire: thin wavy lines over the whole page, so no row looks empty and all lines merge. When the
    letters are clearly thicker than those waves, an opening removes the waves and keeps the text."""
    mask = _ink_mask(gray).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    if not (dist > 0).any():
        return mask.astype(bool)
    stroke = 2 * float(np.median(dist[dist > 0]))
    if stroke >= 3.5:
        k = max(3, int(round(stroke * 0.6)) | 1)
        mask = round_morphology(mask, cv2.MORPH_OPEN, k)
    return mask.astype(bool)


# a light band is a line of its own, not marks, when it is this far from the next line and holds this many shapes
# this tall (in line heights)
MARK_GAP, MARK_TALL, MARK_SHAPES = 1.0, 0.4, 5


def split_at_gaps(gray: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Cut a span at rows that are nearly empty compared with its text rows (a blank row in a
    photo still has some noise). Close bands with little ink (the marks above or below one line) are
    joined to the nearest line instead of becoming lines of their own."""
    mask = segmentation_mask(gray)
    out = []

    def letters(top: int, bottom: int, tall: int) -> bool:
        if bottom - top < MARK_TALL * tall:
            return False
        _, _, st, _ = cv2.connectedComponentsWithStats(mask[top:bottom].astype(np.uint8), 8)
        high, wide = st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_WIDTH]
        return int(((high >= MARK_TALL * tall) & (wide < 4 * tall)).sum()) >= MARK_SHAPES
    for a, b in spans:
        row = mask[a:b].sum(axis=1).astype(np.float32)
        if (row > 0).sum() < 4:
            out.append((a, b))
            continue
        text = row > 0.06 * np.percentile(row[row > 0], 90)
        runs, y = [], 0
        while y < len(text):
            if text[y]:
                e = y
                while e < len(text) and text[e]:
                    e += 1
                runs.append([y, e])
                y = e
            else:
                y += 1
        # a gap between lines is wide compared with the lines; the gap between a letter and its
        # pasangan or marks is narrow
        merged = [runs[0]]
        for run in runs[1:]:
            gap, tall = run[0] - merged[-1][1], min(run[1] - run[0], merged[-1][1] - merged[-1][0])
            if gap < max(3, 0.35 * tall):
                merged[-1][1] = run[1]
            else:
                merged.append(run)
        mass = [float(row[x:y].sum()) for x, y in merged]

        while len(merged) > 1:
            # (ink, band, nearest neighbour) of the bands that are light and close enough to be marks
            marks = []
            for k, (x, y) in enumerate(merged):
                near = [(max(merged[n][0] - y, x - merged[n][1]), n) for n in (k - 1, k + 1) if 0 <= n < len(merged)]
                gap, n = min(near)
                tall = merged[n][1] - merged[n][0]
                if mass[k] < 0.25 * max(mass) and (gap < MARK_GAP * tall or not letters(a + x, a + y, tall)):
                    marks.append((mass[k], k, n))
            if not marks:
                break
            _, k, n = min(marks)
            lo, hi = min(k, n), max(k, n)
            merged[lo] = [merged[lo][0], merged[hi][1]]
            mass[lo] += mass[hi]
            del merged[hi], mass[hi]
        if len(merged) == 1:
            out.append((a, b))
            continue
        ends = [0, *(y for _, y in merged[:-1])], [*(x for x, _ in merged[1:]), b - a]
        for (x, y), before, after in zip(merged, *ends):
            pad = max(4, int(0.15 * (y - x)))  # a band may hold many lines: never reach into the next one
            out.append((a + max(before, x - pad), a + min(after, y + pad)))
    return out


CLEAR_REPEAT = 0.5  # how alike the rows of a block are one line further down, when its lines are beyond doubt


def split_stacked_lines(gray: np.ndarray, spans: list[tuple[int, int]], ac_min: float = 0.3) -> list[tuple[int, int]]:
    """Tightly set text (marks of one line touching the next) leaves no empty row between lines,
    so one span holds several lines and the model, which reads one line, returns nonsense.
    The line pitch is the first strong repeat of the row profile, searched from just above the
    height of a letter body (the old 18%-of-span lower bound missed pitches of blocks of more
    than ~5 lines). Line centres are the profile peaks that are the densest within +-0.6 pitch,
    so a short last line counts as a line, while a band of marks next to a line does not.
    Synthetic tight paragraphs (eval/seg_bench.py, 120 pages): Jawa 95 -> 110, Sunda 74 -> 100."""
    mask = segmentation_mask(gray)
    out, known = [], []  # known: (pitch, letter height) of every line cut out of a block
    for a, b in spans:
        parts, body = [(a, b)], body_height(mask[a:b])
        h, row = b - a, mask[a:b].sum(axis=1).astype(np.float32)
        if h >= 24 and row.sum() > 0 and body >= 3 and h >= 1.8 * body:
            d = row - row.mean()
            ac = np.correlate(d, d, "full")[h - 1:]
            lo, hi = max(2, int(1.15 * body)), int(0.8 * h)
            peaks = [k for k in range(lo, hi) if ac[k] >= ac[k - 1] and ac[k] > ac[k + 1] and ac[k] > ac_min * ac[0]]
            if peaks:
                top = max(ac[k] for k in peaks)
                pitch = min(k for k in peaks if ac[k] >= 0.75 * top)  # the first strong repeat, not a multiple of it
                clear = top >= CLEAR_REPEAT * ac[0] and h >= 5 * pitch
                parts = _cut_at_pitch(mask, a, b, pitch, clear)
                if len(parts) > 1:
                    known += [(pitch, body)] * len(parts)
        out += parts
    if len(known) < 4:  # most lines stood alone already
        known = [(q[0] - p[0], body_height(mask[p[0]:p[1]])) for p, q in zip(out, out[1:])]
        apart = np.array([k for k, _ in known])
        if len(known) < 4 or (np.abs(apart - np.median(apart)) < 0.2 * np.median(apart)).mean() < 0.6:
            return out
    # two lines are too few to see them repeat, but the rest of the page tells how far apart lines are
    pitch, body = (float(v) for v in np.median(known, axis=0))
    spans, out = out, []
    for a, b in spans:
        tall = b - a >= 1.6 * pitch and 0 < body_height(mask[a:b]) <= 1.4 * body  # and no line of larger letters
        out += _cut_at_pitch(mask, a, b, int(pitch), True) if tall else [(a, b)]
    return out


def _cut_at_pitch(mask: np.ndarray, a: int, b: int, pitch: int, sure: bool) -> list[tuple[int, int]]:
    """Cut the rows a..b into lines about one pitch apart, or leave them as they are if that does not look
    like lines. sure: the pitch is beyond doubt, so a line may also be very short."""
    m, h = mask[a:b], b - a
    row = m.sum(axis=1).astype(np.float32)
    sm = cv2.GaussianBlur(row.reshape(-1, 1), (1, 0), max(1.0, 0.12 * pitch)).ravel()
    win = max(3, int(0.6 * pitch)) * 2 + 1
    local = cv2.dilate(sm.reshape(-1, 1), np.ones((win, 1), np.uint8)).ravel()
    least_ink, least_core = (0.01, 0.04) if sure else (0.06, 0.15)
    cand = [y for y in range(1, h - 1) if sm[y] >= sm[y - 1] and sm[y] > sm[y + 1]
            and sm[y] >= 0.999 * local[y] and sm[y] > min(0.12, least_core) * sm.max()]
    keep: list[int] = []
    for y in sorted(cand, key=lambda y: -sm[y]):
        if all(abs(y - k) >= 0.6 * pitch for k in keep):
            keep.append(y)
    keep.sort()
    if sure:  # a short or small line between two full ones hardly stands out
        for p, q in [(p, q) for p, q in zip(keep, keep[1:]) if q - p > 1.6 * pitch]:
            u, v = p + int(0.6 * pitch), q - int(0.6 * pitch)
            y = u + int(np.argmax(sm[u:v + 1]))
            if u < y < v or sm[y] > 1.15 * max(sm[p:y].min(), sm[y:q].min()):
                keep.append(y)
        keep.sort()
    if len(keep) < 2:
        return [(a, b)]
    cuts = [p + int(np.argmin(sm[p:q])) for p, q in zip(keep, keep[1:])]
    edges = [0] + cuts + [h]
    parts = [(a + x, a + y) for x, y in zip(edges, edges[1:])]
    mass = [float(row[x - a:y - a].sum()) for x, y in parts]
    core = [float(sm[x - a:y - a].max()) for x, y in parts]
    valley = [float(sm[c]) for c in cuts]
    # lines of a paragraph are much wider than their pitch; one big letter (an alphabet
    # chart) has repeating bars, but no wide line
    cols = np.where(m.any(axis=0))[0]
    wide = cols.size > 0 and (cols[-1] - cols[0] + 1) >= 2.5 * pitch
    spacing = np.diff(keep)
    middle = pitch if sure else np.median(spacing)
    # lines repeat at an even pitch, each has a dense band, and the valleys between are real
    if min(mass) < least_ink * max(mass) or min(core) < least_core * max(core) or not wide \
            or spacing.max() > (2.3 if sure else 1.6) * middle or spacing.min() < 0.6 * middle \
            or max(v / min(core[i], core[i + 1]) for i, v in enumerate(valley)) > 0.85:
        return [(a, b)]
    return parts


def close_stroke_breaks(mask: np.ndarray) -> np.ndarray:
    """Stencil typefaces leave a narrow gap in the vertical strokes of a letter.
    Closing it keeps the halves of a letter from being measured as two letters."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    if not (dist > 0).any():
        return mask
    k = int(round(float(np.median(dist[dist > 0])))) | 1  # a wider kernel joins tightly set lines
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8)) if k >= 3 else mask


def body_height(mask: np.ndarray) -> float:
    """Typical height of a letter body: median height of the bigger half of the ink components."""
    mask = close_stroke_breaks(mask.astype(np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return 0.0
    hs, areas = st[1:, cv2.CC_STAT_HEIGHT].astype(float), st[1:, cv2.CC_STAT_AREA].astype(float)
    big = hs[areas >= np.percentile(areas, 50)]
    tall = float(np.median(big))
    return tall if tall >= 3 else layout.letter_height(st, mask.shape[0])  # more specks of dust than letters


def letter_count(mask: np.ndarray, body: float, k: float = 0.5) -> int:
    """Shapes in this band about as tall as a letter body (marks and dust are smaller, a rule is
    one long thin shape)."""
    if body < 3:
        return 0
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    return sum(1 for x, y, cw, ch, area in st[1:] if ch >= k * body and cw >= 0.25 * body and cw <= 4 * max(ch, body))


def drop_thin_strips(gray: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Rules, bezels and dust rows are segmented as lines a few pixels high and read as junk
    text. A strip under 40% of the typical (75th percentile) line height is kept only when it
    holds at least two letter-sized shapes (a short line of letters without marks above or
    below it); a rule is one long shape, dust is tiny."""
    if len(spans) < 2:
        return spans
    heights = [b - a for a, b in spans]
    mask = segmentation_mask(gray)
    ink = [int(mask[a:b].sum()) for a, b in spans]
    # a speck or a mouse pointer is no line to measure by
    limit = 0.4 * float(np.percentile([h for h, n in zip(heights, ink) if n >= 0.05 * max(ink)], 75))
    body = body_height(mask)
    out = []
    for (a, b), hh in zip(spans, heights):
        if hh >= limit:
            out.append((a, b))
            continue
        if letter_count(mask[a:b], body) >= 2:
            out.append((a, b))
    return out


def split_long_line(line: np.ndarray, max_aspect: float | None = None) -> list[tuple[int, int]]:
    """The model reads a whole line better than pieces of it (NusaAksara exact match 8 -> 12%
    Jawa, 37 -> 43% Sunda). Only lines so long that squeezing them into 512 px makes letters
    unreadable are cut, into equal parts, each cut placed in the best nearby gap."""
    max_aspect = max_aspect or MAX_LINE_ASPECT
    h, w = line.shape
    otsu = otsu_threshold(line)
    mask = line <= otsu if bright_background(line) else line > otsu
    cols, rows = np.where(mask.any(axis=0))[0], np.where(mask.any(axis=1))[0]
    if cols.size == 0:
        return [(0, w)]
    x0, x1, ink_h = int(cols[0]), int(cols[-1]) + 1, int(rows[-1] - rows[0]) + 1
    n = int(np.ceil((x1 - x0) / (max_aspect * ink_h)))
    if n < 2 or ink_h < 0.4 * h:  # a thin strip is a leftover rule or bezel, not a long line
        return [(0, w)]
    n = min(n, 16)  # (a cap, not a reason to read a 64x line in one squeezed piece as before)
    dens, part = mask.sum(axis=0), (x1 - x0) / n
    cuts = []
    for i in range(1, n):
        target, reach = x0 + part * i, part * 0.3
        a, b = int(target - reach), int(target + reach)
        empty = dens[a:b] <= max(1, 0.015 * ink_h)
        best, j = (-1e9, int(target)), 0
        while j < len(empty):
            if empty[j]:
                e = j
                while e < len(empty) and empty[e]:
                    e += 1
                mid = a + (j + e) // 2
                best = max(best, ((e - j) - abs(mid - target) / reach * 0.3 * ink_h, mid))
                j = e
            else:
                j += 1
        cuts.append(best[1])
    edges = [0] + cuts + [w]
    return list(zip(edges, edges[1:]))


@per_image
def ink_extent(img: np.ndarray) -> tuple[int, int] | None:
    """Leftmost/rightmost ink column, for measuring word gaps between chunks."""
    otsu = otsu_threshold(img)
    mask = img <= otsu if background_is_bright(img) else img > otsu
    cols = np.where(mask.any(axis=0))[0]
    return (int(cols.min()), int(cols.max())) if cols.size else None


# ------------------------------------------------------------------ recognition
def canvas_to_crop(ocr: OCR, crop: np.ndarray):
    """x on the 512 px model input -> x in the crop. Same arithmetic as OCR.preprocess."""
    found = ink_box(crop)
    if found is None:
        return None
    binary, left, top, right, bottom = found
    cw, ch = right - left, bottom - top
    larger = binary.shape[1] / crop.shape[1]  # small lines are enlarged first
    scale = min((ocr.h - 12) / ch, (ocr.w - 20) / cw)
    nw = max(1, int(cw * scale))
    off = (ocr.w - nw) // 2
    return lambda cx: (left + (cx - off) * cw / nw) / larger


# letters that start a new place on the line (everything else is a mark on the letter before)
def _is_base(ch: str) -> bool:
    return ch not in ALL_MARKS


def _has_vowel(group: list) -> bool:
    for lab, _, _ in reversed(group):
        if lab in JAWA_BASE:
            return False
        if lab in JAWA_HAS_VOWEL:
            return True
    return True


def text_cells(ocr: OCR, labels: list[str], xs: list[float], low: dict[int, list[str]]) -> list[tuple[str, float, list[str]]] | None:
    """Group the line's labels into letters with their marks (taling waits for its letter, a
    pasangan joins the letter before) and give each group the x where the model read it and what
    else it may be. low: index of an unsure label -> the labels it may be instead ("" = nothing
    there); an unsure space is no unsure letter, the second of two equal punctuation marks always is
    one. None when the groups do not spell exactly the line text."""
    groups, pending = [], []
    chars = [ocr.label_to_char.get(lab, "") for lab in labels]
    for k, (lab, x) in enumerate(zip(labels, xs)):
        alts, ch = low.get(k, []) if lab != "space" else [], chars[k]
        if ch in DOUBLED and chars[k - 1:k] == [ch] and chars[k - 2:k - 1] != [ch] and chars[k + 1:k + 2] != [ch]:
            alts = [*alts, ""]
        item = (lab, x, alts)
        if lab in ocr.early and (not groups or _has_vowel(groups[-1])):
            pending.append(item)  # drawn before the next letter (normalize_jawa_label_order)
        elif _is_base(ch) and not (groups and ocr.label_to_char.get(groups[-1][-1][0], "-") == RULES[ocr.script].stacker) or not groups:
            groups.append(pending + [item])
            pending = []
        else:
            groups[-1].append(item)
    if pending:
        groups.append(pending)
    cells = []
    for g in groups:
        names = [lab for lab, _, _ in g]
        text = ocr.to_unicode(names)
        others = [ocr.to_unicode([n for n in names[:k] + [o] + names[k + 1:] if n]) for k, (_, _, alts) in enumerate(g) for o in alts]
        if is_valid(ocr.script, text):  # two wulu on one letter look like one: nothing to choose between
            others = [o for o in others if is_valid(ocr.script, o)]
        cells.append((text, float(np.mean([x for _, x, _ in g])), [o for o in dict.fromkeys(others) if o != text]))
    return cells if "".join(t for t, _, _ in cells) == ocr.to_unicode(labels) else None


def _run_center(ids: np.ndarray, t: int) -> float:
    """Middle of the run of frames from t that keep the label of frame t."""
    e = t
    while e + 1 < len(ids) and ids[e + 1] == ids[t]:
        e += 1
    return (t + e + 1) / 2


def read_labels(ocr: OCR, probs: np.ndarray, ortho: bool | None = None) -> tuple[list[tuple[int, int]], bool]:
    """(label index, first step) of the reading; greedy unless that spells something that cannot be
    written, then the most probable valid reading (decode.constrained_beam). Second value: whether
    the constrained search changed the reading."""
    path = decode.greedy(probs, ocr.blank, len(ocr.labels))
    if ortho is None:
        ortho = ORTHO_DECODE
    if not ortho or ocr.writable([ocr.labels[i] for i, _ in path]):
        return path, False
    fixed = decode.constrained_beam(
        probs, ocr.blank, lambda pre: all(k < len(ocr.labels) for k in pre)
        and ocr.can_follow([ocr.labels[k] for k in pre]))
    if fixed is None or not ocr.writable([ocr.labels[i] for i, _ in fixed]):
        return path, False
    return fixed, True


def recognize(ocr: OCR, crop: np.ndarray, want_debug: bool, read: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """read: model input and output, when the crop was read already."""
    x, probs = read or (None, None)
    if x is None:
        x = ocr.preprocess(crop)
        probs = ocr.probs(x)
    path, changed = read_labels(ocr, probs)
    ids = probs.argmax(axis=1)
    labels = [ocr.labels[i] for i, _ in path]
    confs = [float(probs[t, i]) for i, t in path]
    alts = []
    for _, t in path:
        top = np.argsort(probs[t])[::-1][:3]
        alts.append([{"ch": ocr.label_to_char.get(ocr.labels[i], "∅") if i < len(ocr.labels) else "∅",
                      "label": ocr.labels[i] if i < len(ocr.labels) else "blank",
                      "p": round(float(probs[t, i]), 3)} for i in top])
    # where each label sits on the model input (middle of its run of frames), to place text on the picture
    steps = [_run_center(ids, t) * ocr.w / len(ids) for _, t in path]
    feat = script_filter.features(ocr.script, x, probs, ocr.blank, labels)
    out = {
        "_feat": feat,
        "steps": steps,
        "orthography_fixed": changed,
        "labels": labels,
        "conf": round(float(np.mean(confs)), 3) if confs else 0.0,
        "min_conf": round(float(np.min(confs)), 3) if confs else 0.0,
        "low": [{"pos": i, "label": l, "ch": ocr.label_to_char.get(l, l), "p": round(c, 3), "alts": a}
                for i, (l, c, a) in enumerate(zip(labels, confs, alts)) if c < LOW_CONF],
    }
    if want_debug:
        ok, png = cv2.imencode(".png", x)
        out["input_png"] = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()
    return out


# ------------------------------------------------------------------ whole-image cleanup (before segmentation)
@per_image
def bright_background(gray: np.ndarray) -> bool:
    """Ink is the minority class. Falls back to the border test only when the two Otsu
    classes are about even. (The border-only test of the app fails when a crop keeps a
    dark screen edge or shadow along its border.)"""
    frac_bright = np.count_nonzero(gray > otsu_threshold(gray)) / gray.size
    if frac_bright >= 0.6:
        return True
    if frac_bright <= 0.4:
        return False
    return background_is_bright(gray)


def clear_frame(gray: np.ndarray) -> np.ndarray:
    """Remove ink that is clearly not text: bars running along a whole side of the image
    (monitor bezel, page edge, screenshot frame). Without this
    the bars are read as extra characters at the start/end of a line, and a bar spanning all
    rows merges every line of a paragraph into one. Tuned on NusaAksara (tight crops whose
    glyphs often touch the top+bottom edge): neutral there (75.22 -> 75.21% Jawa)."""
    h, w = gray.shape
    st = _ink_parts(gray)
    at_side = (st[:, 0] == 0) | (st[:, 1] == 0) | (st[:, 0] + st[:, 2] == w) | (st[:, 1] + st[:, 3] == h)
    drop = []
    for i in np.flatnonzero(at_side[1:]) + 1:
        x, y, bw, bh, area = (int(v) for v in st[i])
        left_or_right = x == 0 or x + bw == w
        top_or_bottom = y == 0 or y + bh == h
        vbar = left_or_right and y == 0 and y + bh == h and bw <= 0.12 * w and bw <= 0.35 * bh
        hbar = top_or_bottom and x == 0 and x + bw == w and bh <= 0.25 * h
        # (no "big dark blob" rule: on shaded photos the shadow merges with the text and the
        #  rule erased both; uneven lighting is handled by flatten_light instead)
        if vbar or hbar:
            drop.append(i)
    if not drop:
        return gray
    out = gray.copy()
    _, lab, _, _ = cv2.connectedComponentsWithStats(_ink_mask(gray).astype(np.uint8), connectivity=8)
    out[np.isin(lab, drop)] = 255 if bright_background(gray) else 0
    return out


def clear_ornaments(gray: np.ndarray) -> np.ndarray:
    """Remove a printed page border: a narrow column of one small motif repeated down the whole
    side of the image, apart from the text. Read as text it gives an extra letter at the start or
    end of every line. A column of list numbers also repeats, but at the line pitch, more than
    twice the letter height; the motifs follow each other at about the letter height or less."""
    mask = _ink_mask(gray)
    h, w = mask.shape
    ink_cols = np.flatnonzero(mask.any(axis=0))
    if h < 24 or ink_cols.size < 2:
        return gray
    out = None
    for cols in (ink_cols, (w - 1 - ink_cols)[::-1]):  # from the left, from the right
        side = mask if cols is ink_cols else mask[:, ::-1]
        start = 0
        for _ in range(3):  # specks may lie outside the border
            end = start + 1
            while end < cols.size and cols[end] - cols[end - 1] <= max(3, 0.4 * (cols[end - 1] - cols[start] + 1)):
                end += 1
            if end >= cols.size:
                break
            x0, x1 = int(cols[start]), int(cols[end - 1]) + 1
            if side[:, x0:x1].any(axis=1).sum() < 0.3 * h:
                start = end
                continue
            pitch, body = _motif_pitch(side[:, x0:x1]), body_height(side[:, x1:])
            # a thin rule or a dark page edge is left alone: the models were trained with them
            if pitch and pitch <= 1.3 * body and x1 - x0 >= 0.4 * body and side[:, x0:x1].mean() < 0.7:
                out = gray.copy() if out is None else out
                a, b = (x0, x1) if side is mask else (w - x1, w - x0)
                out[:, a:b][mask[:, a:b] > 0] = 255 if bright_background(gray) else 0
            break
    return gray if out is None else out


def _motif_pitch(col: np.ndarray) -> int:
    """Distance between the repeated motifs of a border column, 0 if it is not one."""
    h, w = col.shape
    rows = np.flatnonzero(col.any(axis=1))
    if rows.size == 0 or rows[-1] - rows[0] + 1 < 0.85 * h:
        return 0
    lo, hi = max(4, int(0.5 * w)), min(int(1.6 * w) + 1, h // 4)
    img = col.astype(np.float32) - col.mean(axis=0)  # per column: a solid bar does not count as repeating
    best, pitch = 0.0, 0
    for p in range(lo, hi + 1):  # the picture itself has to repeat, not only its rows
        a, b = img[:-p], img[p:]
        r = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
        if r > best:
            best, pitch = r, p
    if best < 0.45 or np.diff(rows).max() > 0.6 * pitch:
        return 0
    return pitch


def _past_shadows(small: np.ndarray, x: int, y: int, bw: int, bh: int) -> tuple[int, int, int, int]:
    """Move the sides of the panel outwards as long as it only gets darker gradually: that is paper in the
    shade. At the real edge of a page or screen the brightness drops at once, and to less than half."""
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    step, least = 8, 0.5 * float(np.median(paper[y:y + bh, x:x + bw]))

    def end(profile: np.ndarray, start: int) -> int:  # towards the end of the profile
        at = start
        while at + step < profile.size and profile[at + step] >= max(least, 0.75 * profile[at]):
            at += 1
        if at - start < 0.03 * profile.size:  # only the blur of the edge
            return start
        return profile.size - 1 if at + step >= profile.size else at
    cols = np.median(paper[y:y + bh], axis=0).astype(np.float32)
    x1, x0 = end(cols, x + bw - 1), cols.size - 1 - end(cols[::-1], cols.size - 1 - x)
    rows = np.median(paper[:, x0:x1 + 1], axis=1).astype(np.float32)
    y1, y0 = end(rows, y + bh - 1), rows.size - 1 - end(rows[::-1], rows.size - 1 - y)
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def _bright_panels(gray: np.ndarray, dense: bool = False) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Bright areas without the dark text on them: the image at 800 px, its scale, the brightness
    threshold, and the labels and stats of the connected areas (0 = background). dense: small close lines
    of text, which leave no wide strip of paper, are filled in first."""
    h, w = gray.shape
    f = 800 / max(h, w) if max(h, w) > 800 else 1.0
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
    otsu = otsu_threshold(small)
    bright = (small > otsu).astype(np.uint8)
    # opening first erases thin bright strokes (UI text, timestamps) so they cannot bridge
    # into the panel; closing then fills the holes the dark text leaves in the panel
    k = max(5, int(min(small.shape) * 0.03) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    if dense:
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((k // 2 | 1, k // 2 | 1), np.uint8))
    bright = cv2.morphologyEx(cv2.morphologyEx(bright, cv2.MORPH_OPEN, se), cv2.MORPH_CLOSE, se)
    _, lab, st, _ = cv2.connectedComponentsWithStats(bright, 8)
    return small, f, otsu, lab, st


PAGE_SHARE = 0.02  # smallest page, as a share of the photo
PAGE_EDGE = 0.6  # what lies outside the edge of a page has at most this share of its brightness


def _four_sides(hull: np.ndarray, w: int, h: int) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """The outline of a page as four sides (from, to). A page that is partly outside the photo has more: the
    edges of the photo are left out first."""
    def on_photo_edge(a: np.ndarray, b: np.ndarray) -> bool:
        return any(max(abs(a[k] - v), abs(b[k] - v)) <= 3 for k, v in ((0, 0), (0, w - 1), (1, 0), (1, h - 1)))
    for share in np.arange(0.01, 0.08, 0.005):
        q = cv2.approxPolyDP(hull, share * cv2.arcLength(hull, True), True)[:, 0].astype(np.float32)
        sides = list(zip(q, np.roll(q, -1, axis=0)))
        while len(sides) > 4:
            cut = [k for k, side in enumerate(sides) if on_photo_edge(*side)]
            if not cut:
                break
            sides.pop(min(cut, key=lambda k: np.hypot(*(sides[k][1] - sides[k][0]))))
        if len(sides) == 4:
            return sides
    return None


def _fit_edge(lit: np.ndarray, a: np.ndarray, b: np.ndarray, middle: np.ndarray, size: float) -> tuple[np.ndarray, float] | None:
    """The straight edge of a page near the line from a to b, as (direction, point), and how far the points of
    the edge lie from it. lit: bright pixels, with a dark rim of one pixel around the photo."""
    along = (b - a) / max(1e-6, float(np.hypot(*(b - a))))
    out = np.array([along[1], -along[0]])
    out *= -np.sign(out @ (middle - a))
    dark = max(4, int(0.05 * size))  # outside the page it stays dark at least this far; a stroke of ink is thinner
    offsets = np.arange(-int(0.1 * size) - 2, int(0.3 * size) + 3 + dark)
    at = a + np.linspace(0.04, 0.96, 60)[:, None] * (b - a)
    x, y = np.round(at[:, None] + offsets[None, :, None] * out).astype(int).transpose(2, 0, 1) + 1
    h, w = lit.shape
    on = lit[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    seen = np.concatenate([np.zeros((60, 1), int), np.cumsum(on, axis=1)], axis=1)
    n = offsets.size - dark
    ends = on[:, :n] & (seen[:, dark + 1:dark + 1 + n] == seen[:, 1:n + 1])  # bright, then nothing for a while
    found, k = ends.any(axis=1), np.argmax(ends, axis=1)
    rows = np.arange(60)
    inside = (x[rows, k] > 2) & (x[rows, k] < w - 3) & (y[rows, k] > 2) & (y[rows, k] < h - 3)
    if (found & inside).sum() >= 10:
        found &= inside  # where the photo ends there is no edge to see
    if found.sum() < 10:
        return None
    rim = (at + offsets[k][:, None] * out)[found].astype(np.float32)
    for _ in range(2):
        line = cv2.fitLine(rim, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        off = np.abs((rim - line[2:]) @ (-line[1], line[0]))
        rest = float(np.median(off))
        rim = rim[off <= 3 * rest + 1]
    return line, rest


def find_page(gray: np.ndarray) -> np.ndarray | None:
    """The four corners (top left first, clockwise) of a sheet of paper or a screen in a darker photo, or
    None. It has to be all or nearly all in the photo. Shadows end gradually, and other bright things are not
    four-sided with dark ink on them. Works on a copy of 800 px, so it costs next to nothing compared with reading."""
    if background_is_bright(gray):
        return None
    small, f, otsu, lab, st = _bright_panels(gray, dense=True)
    if len(st) < 2:
        return None
    h, w = small.shape
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    # lines of text cut into the bright area, so the page is what its outline encloses
    outline, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.concatenate(outline))
    page = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1)
    if page.sum() < PAGE_SHARE * small.size:
        return None
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    inner = cv2.erode(page, np.ones((9, 9), np.uint8)) > 0
    if not inner.any() or not 0.005 <= float((small[inner] < 0.85 * paper[inner]).mean()) <= 0.45:  # dark ink on it
        return None
    sides = _four_sides(hull, w, h)
    if sides is None:
        return None
    middle = np.mean([a for a, _ in sides], axis=0)
    size = float(np.sqrt(page.sum()))
    lit = np.zeros((h + 2, w + 2), bool)
    lit[1:-1, 1:-1] = small > otsu
    lines = []
    for a, b in sides:
        for _ in range(3):  # text next to an edge cuts the outline short, so the first guess can be askew
            fit = _fit_edge(lit, a, b, middle, size)
            if fit is None:
                return None
            (vx, vy, px, py), rest = fit
            a, b = ((px, py) + ((p - (px, py)) @ (vx, vy)) * np.array([vx, vy]) for p in (a, b))
        if rest > max(1.0, 0.008 * size):
            return None  # no straight edge
        lines.append((-vy, vx, vy * px - vx * py))
        at = a + np.linspace(0.06, 0.94, 60)[:, None] * (b - a)
        out = np.array([-vy, vx])
        out *= -np.sign(out @ (middle - a))
        # a little outside it must be much darker than a little inside, unless the photo ends there
        gap = max(4.0, 0.015 * size)
        ox, oy = np.round(at + gap * out).astype(int).T
        ix, iy = np.round(at - gap * out).astype(int).T
        seen = (np.minimum(ox, ix) >= 0) & (np.minimum(oy, iy) >= 0) & (np.maximum(ox, ix) < w) & (np.maximum(oy, iy) < h)
        if seen.sum() > 5 and np.median(small[oy[seen], ox[seen]]) > PAGE_EDGE * np.percentile(small[iy[seen], ix[seen]], 75):
            return None
    corners = [np.cross(lines[k - 1], lines[k]) for k in range(4)]
    if any(abs(c[2]) < 1e-6 for c in corners):
        return None
    quad = np.array([c[:2] / c[2] for c in corners], np.float32)
    if not cv2.isContourConvex(quad):
        return None
    # a page that goes on outside the photo: how it lies can only be guessed from a part, better leave it as it is
    beyond = np.maximum(-quad, quad - (w - 1, h - 1)) / (w, h)
    if beyond.max() > 0.12 or any((beyond[[k - 1, k]] > -0.005).all(axis=0).any() for k in range(4)):
        return None
    inside = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), np.round(quad).astype(np.int32), 1)
    if not 0.9 <= inside.sum() / page.sum() <= 1.4:
        return None
    if cv2.contourArea(quad, True) < 0:  # clockwise on the screen
        quad = quad[::-1]
    return np.roll(quad, -int(np.argmin(quad.sum(axis=1))), axis=0) / f


def text_outside(gray: np.ndarray, corners: np.ndarray) -> bool:
    """Is there so much fine detail, dark or light, around the page that more could be written there than on it?"""
    f = min(1.0, 500 / max(gray.shape))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    se = np.ones((11, 11), np.uint8)
    fine = np.maximum(cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, se), cv2.morphologyEx(small, cv2.MORPH_TOPHAT, se)) > 40
    page = cv2.fillConvexPoly(np.zeros(small.shape, np.uint8), np.round(corners * f).astype(np.int32), 1)
    around = cv2.dilate(page, np.ones((17, 17), np.uint8)) == 0
    return bool((fine & around).sum() > 0.5 * (fine & (page > 0)).sum())


def lay_flat(gray: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The page seen from straight above and the matrix that takes points back."""
    side = [float(np.hypot(*(corners[k] - corners[k - 3]))) for k in range(4)]  # top, right, bottom, left
    w, h = max(side[0], side[2]), max(side[1], side[3])
    k = min(1.0, MAX_SIDE / max(w, h))
    w, h = max(2, int(w * k)), max(2, int(h * k))
    level = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), level)
    if k < 0.7:  # no moire from skipping pixels
        gray = cv2.GaussianBlur(gray, (0, 0), 0.4 / k)
    flat = cv2.warpPerspective(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    r = max(2, max(w, h) // 400)
    if min(w, h) > 4 * r:  # the outermost pixels are half table: taken for ink, they widened the line up to the edge
        flat = cv2.copyMakeBorder(flat[r:h - r, r:w - r], r, r, r, r, cv2.BORDER_REPLICATE)
    return flat, np.linalg.inv(m)


def focus_content(gray: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Photo of a screen / paper on a dark table: the image border is dark but the text sits
    on one big bright panel. Without this, polarity is guessed from the dark border (text
    read inverted) and UI text around the panel is read too. Crops to that panel; returns
    (crop, x offset, y offset). Light-text-on-dark images are left alone: there the bright
    components are the thin letters, never one panel covering a fifth of the image."""
    h, w = gray.shape
    if background_is_bright(gray):
        return gray, 0, 0
    small, f, otsu, _, st = _bright_panels(gray)
    if len(st) < 2:
        return gray, 0, 0
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = (int(v) for v in st[i])
    if area < 0.2 * small.size or bw * bh > 0.97 * small.size:
        return gray, 0, 0
    panel = small[y:y + bh, x:x + bw]
    dark_frac = float((panel <= otsu).mean())
    if not 0.003 <= dark_frac <= 0.45:  # a panel must hold some dark ink, not be mostly dark
        return gray, 0, 0
    x, y, bw, bh = _past_shadows(small, x, y, bw, bh)
    inset_x, inset_y = int(bw * 0.01) + 1, int(bh * 0.01) + 1
    x0, y0 = int((x + inset_x) / f), int((y + inset_y) / f)
    x1, y1 = int((x + bw - inset_x) / f), int((y + bh - inset_y) / f)
    return gray[y0:y1, x0:x1], x0, y0


@per_image
def _ink_mask(gray: np.ndarray) -> np.ndarray:
    otsu = otsu_threshold(gray)
    return gray <= otsu if bright_background(gray) else gray > otsu


@per_image
def _ink_parts(gray: np.ndarray) -> np.ndarray:
    """OpenCV's stats (x, y, width, height, area) of the connected pieces of ink; row 0 is the background."""
    return cv2.connectedComponentsWithStats(_ink_mask(gray).astype(np.uint8), connectivity=8)[2]


@per_image
def _small_ink(gray: np.ndarray) -> tuple[np.ndarray, float]:
    return layout.smaller(_ink_mask(gray))


def _letter_height(gray: np.ndarray) -> float:
    return layout.letter_height(_ink_parts(gray), gray.shape[0])


def _dot_density(gray: np.ndarray) -> float:
    """isolated ink dots of at most 6 px, per 1000 px"""
    return float((_ink_parts(gray)[1:, cv2.CC_STAT_AREA] <= 6).sum()) / gray.size * 1000


def remove_dots(gray: np.ndarray, limit: float | None = None) -> np.ndarray:
    """Old prints and photocopies have a dotted (halftone) background; Otsu keeps the dots as
    ink and the model saw text on a grey carpet. Blur just enough for the dots to melt into
    the paper. Images without such a background are returned untouched.
    NusaAksara lines with dots: 71 -> 84% Jawa, 78 -> 86% Sunda."""
    limit = limit or DOT_LIMIT
    if _dot_density(gray) < limit:
        return gray
    out = gray
    for sigma in (1.0, 1.5, 2.0, 2.6):
        out = cv2.GaussianBlur(gray, (0, 0), sigma)
        if _dot_density(out) < 0.45:
            break
    return out


def remove_specks(line: np.ndarray, k: float = 0.0025) -> np.ndarray:
    """Erase ink blobs far smaller than any mark of a line of this height (dust). They are read
    as extra marks, and dust far from the text shrinks it when the ink box is fitted."""
    h = line.shape[0]
    _, lab, st, _ = cv2.connectedComponentsWithStats(_ink_mask(line).astype(np.uint8), connectivity=8)
    area = st[:, cv2.CC_STAT_AREA].copy()
    area[0] = 1 << 30
    if not (area[1:] > 0.01 * h * h).any():
        return line
    out = line.copy()
    out[(area < max(3, k * h * h))[lab]] = 255 if bright_background(line) else 0
    return out


LIGHT_KERNEL = 31  # px; larger closings run on a copy reduced to about this kernel


def flatten_light(gray: np.ndarray) -> np.ndarray:
    """Divide out uneven lighting (phone photos: shadows, gradients) so one global Otsu
    threshold works across the whole image. Background is estimated with a large
    closing (dark text on light) / opening (light text on dark) and blur."""
    h, w = gray.shape
    k = max(15, (min(h, w) // 8) | 1)
    bright = bright_background(gray)
    g = gray if bright else 255 - gray
    # on a big photo the background is estimated on a reduced copy: a 200 px kernel is slow. Reduced by the
    # maximum of each cell, which is what the closing starts with; averaging would mix in the ink.
    f = max(1, k // LIGHT_KERNEL)
    small = g
    if f > 1:
        small = cv2.resize(cv2.dilate(g, np.ones((f, f), np.uint8)), (w // f, h // f), interpolation=cv2.INTER_NEAREST)
    k = (k // f) | 1
    bg = cv2.GaussianBlur(round_morphology(small, cv2.MORPH_CLOSE, k), (0, 0), k / 4)
    if f > 1:
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    share = np.divide(g, np.maximum(bg, 1), dtype=np.float32)  # in place from here on: a page has millions of pixels
    share *= 255
    flat = np.minimum(share, 255, out=share).astype(np.uint8)
    return flat if bright else 255 - flat


PAGE_MIN = 200  # px; a smaller image is a cut-out line, whose letters may fill a side
WEDGE, WEDGE_DEPTH = 0.25, 0.35  # shares of the image: shortest wedge along a side, deepest into the page


def _dark_from_side(mask: np.ndarray) -> np.ndarray | None:
    """Ink that runs from the left side into the image, where it does so along a good part of that side
    (None: nowhere)."""
    h, w = mask.shape
    if np.count_nonzero(mask[:, 0]) < WEDGE * h:
        return None
    depth = np.where(mask.all(axis=1), w, np.argmin(mask, axis=1))  # ink pixels from the side, per row
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (depth > 0).astype(np.int8), [0]])))
    long = np.zeros(h, bool)
    for a, b in zip(edges[::2], edges[1::2]):
        long[a:b] = b - a >= WEDGE * h
    depth = np.where(long & (depth <= WEDGE_DEPTH * w), depth, 0)
    return np.arange(w)[None, :] < depth[:, None] if depth.any() else None


def clear_wedges(gray: np.ndarray) -> np.ndarray:
    """A page photographed at a slight angle keeps a dark wedge of the table along its sides after the
    crop to the page, and an area drawn by hand often has table all around. That is ink in every row,
    so no gap between lines is empty and they merge into one. Runs on the evenly lit image, where a
    shadow is paper again and only the table is dark; what is dark from a side inwards becomes paper."""
    h, w = gray.shape
    if min(h, w) < PAGE_MIN:
        return gray
    m = _ink_mask(gray)
    dark = np.zeros((h, w), bool)
    for turned, view in ((m, dark), (m[:, ::-1], dark[:, ::-1]), (m.T, dark.T), (m[::-1].T, dark[::-1].T)):
        found = _dark_from_side(turned)
        if found is not None:
            view |= found
    if not dark.any():
        return gray
    rim = 2 * max(1, min(h, w) // 300) + 1  # its blurred edge
    out = gray.copy()
    out[cv2.dilate(dark.astype(np.uint8), np.ones((rim, rim), np.uint8)) > 0] = 255 if bright_background(gray) else 0
    return out


def prepare(gray: np.ndarray, prep: tuple[str, ...]) -> tuple[tuple[np.ndarray, int, int, bool], tuple[np.ndarray, float] | None]:
    """Whole-image cleanup. Returns (image, x offset, y offset of the kept part, dotted background), and how to
    make ruled paper level (clear_ruling)."""
    fx = fy = 0
    ruled = None
    if "focus" in prep:
        gray, fx, fy = focus_content(gray)
    # order matters: flattening first breaks a dark bar into pieces the frame rule misses
    if "frame" in prep:
        gray, ruled = clear_ruling(gray)
        gray = clear_ornaments(clear_frame(gray))
    dotted = "dots" in prep and _dot_density(gray) >= DOT_LIMIT
    if dotted:
        gray = remove_dots(gray)
    if "light" in prep:
        gray = flatten_light(gray)
    if "frame" in prep:
        gray = clear_rules(clear_wedges(gray))
    return (gray, fx, fy, dotted), ruled


def clear_ruling(gray: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, float] | None]:
    """Remove the lines of ruled paper, and tell how far down each pixel must come from to make them level (in a
    photo taken at an angle each has its own slope) and how far apart they are; None on other pages. They fill
    the gaps between the lines of text, and tie letters to a dark edge of the photo, which is then erased with the
    letters on it. Only ink as thin as the lines goes."""
    if min(gray.shape) < PAGE_MIN or not bright_background(gray):
        return gray, None
    f = min(1.0, layout.SMALL / max(gray.shape))
    small = shrink(gray, f)
    lines = layout.ruling(cv2.morphologyEx(small, cv2.MORPH_BLACKHAT, np.ones((7, 1), np.uint8)))
    if lines is None:
        return gray, None
    h, w = gray.shape
    reach = max(2, int(round(3 / f)))
    xs = np.linspace(0, w - 1, 120).astype(int)
    ys = np.array([(m + s * (xs * f - small.shape[1] / 2)) / f for m, s in lines])
    # how thick the lines are: the dark run in columns across them
    rows = np.clip(ys.round().astype(int)[..., None] + np.arange(-2 * reach, 2 * reach + 1), 0, h - 1)
    across = gray[rows, xs[None, :, None]].astype(np.float32)
    paper, darkest = np.median(across, axis=2), across.min(axis=2)
    runs = (across < ((paper + darkest) / 2)[..., None]).sum(axis=2)[paper - darkest > 10]
    if not runs.size:
        return gray, None
    k = 2 * int(np.ceil(np.median(runs))) + 1
    band = np.zeros_like(gray)
    for y in ys:
        cv2.line(band, (0, int(round(y[0]))), (w - 1, int(round(y[-1]))), 1, 2 * reach + 1)
    without = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, 1), np.uint8))
    middles, slopes = (np.array(v) for v in zip(*lines))
    slope = np.interp(np.arange(h) * f, middles, slopes).astype(np.float32)
    down = slope[:, None] * (np.arange(w, dtype=np.float32) - w / 2)
    return np.where(band > 0, without, gray), (down, float(np.median(np.diff(middles))) / f)


def level_ruled(gray: np.ndarray, down: np.ndarray, gap: float) -> np.ndarray:
    """A sheet of ruled paper with its lines level (they were `gap` apart), without what is far too thick for a
    pen and taller than a line of text: the binding of the notebook or a dark thing beside it, which would fill
    the gaps between the lines."""
    gray = layout.shifted(gray, down, 255, cv2.INTER_CUBIC)
    ink, k = _ink_mask(gray).astype(np.uint8), int(0.3 * gap) | 1
    solid = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, label, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    tall = np.array([i > 0 and st[i, cv2.CC_STAT_HEIGHT] > gap for i in range(n)])
    if tall.any():
        solid = tall[label].astype(np.uint8)
        gray[(cv2.dilate(solid, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) & ink) > 0] = 255
    return gray


def clear_rules(gray: np.ndarray) -> np.ndarray:
    """Remove printed frames and long upright rules: they fill the empty rows between the lines."""
    if min(gray.shape) < PAGE_MIN:
        return gray
    (share, f), body = _small_ink(gray), _letter_height(gray)
    ink = (share > 0.25).astype(np.uint8)
    gone, motifs = np.zeros_like(ink), np.zeros_like(ink)
    for _ in range(3):  # a frame of several lines, or several boxes
        found = layout.frame(ink)
        if found is None:
            break
        ring, joined = found
        (motifs if joined else gone)[ring], ink[ring] = 1, 0
    rules = layout.upright_rules(ink, f * body)
    if rules is not None:
        gone[rules] = 1
    if not (gone.any() or motifs.any()):
        return gray
    gone, motifs = (cv2.resize(m, gray.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0 for m in (gone, motifs))
    if gone.any():
        gone &= ~layout.letters_in(_ink_mask(gray), gone, body)
    gone |= motifs
    out = gray.copy()
    out[gone] = 255 if bright_background(gray) else 0
    return out


def unbend(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """The page with its bent lines made straight, and how far down each pixel lay before (None: not bent)."""
    if min(gray.shape) < PAGE_MIN:
        return gray, None
    share, f = _small_ink(gray)
    down = layout.bend(share, f * _letter_height(gray))
    if down is None:
        return gray, None
    down = cv2.resize(down / f, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return layout.shifted(gray, down, 255 if bright_background(gray) else 0, cv2.INTER_CUBIC), down


def doubtful_lines(lines: list[dict]) -> list[bool]:
    """Handwritten or decorative Latin can look a little like aksara to the script filter, whose
    threshold is low so that no real line is lost. Beside lines that are surely aksara there is
    something to compare with: a line that is probably not, and that the model could not read
    clearly either, is other text. Page numbers look odd to the filter too, but are read clearly."""
    sure = sum(l["_p"] is not None and l["_p"] >= SURE_AKSARA and l["conf"] >= 0.75 for l in lines)
    return [sure >= SURE_LINES and l["_p"] is not None and l["_p"] < 0.7 and l["conf"] < 0.8 for l in lines]


def noise_lines(lines: list[dict]) -> list[bool]:
    """Noise next to clearly read lines (moire strips above or below the text on screen photos) is
    read with low confidence and is thin. A line as tall as the good ones is text the model is
    unsure of, such as an unusual typeface, and is kept."""
    tall = max((l["box"][3] for l in lines if l["conf"] >= 0.75), default=0)
    return [l["conf"] < JUNK_CONF and l["box"][3] < JUNK_HEIGHT * tall for l in lines]


LARGE, MARK_NEAR = 45, 0.2  # letter height in pixels, share of it: see join_mark_rows()


def join_mark_rows(gray: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """In large letters the gap between the letters and their marks is wide enough to look like a gap between
    lines. A band is a row of marks when it holds fewer shapes than the line it all but touches, all of them small
    against the letters of that line, and little ink."""
    if len(spans) < 2:
        return spans
    mask = segmentation_mask(gray)
    bands = []
    for i, (a, b) in enumerate(spans):  # (the padding of close bands overlaps)
        a, b = (max(a, spans[i - 1][1]) if i else a), (max(a + 1, min(b, spans[i + 1][0])) if i + 1 < len(spans) else b)
        row = mask[a:b].sum(axis=1) if b > a else np.zeros(1)
        rows = np.flatnonzero(row)
        if not rows.size:
            bands.append(None)
            continue
        _, _, st, _ = cv2.connectedComponentsWithStats(mask[a:b].astype(np.uint8), 8)
        st = st[1:][st[1:, cv2.CC_STAT_AREA] >= 12]
        bands.append((a + int(rows[0]), a + int(rows[-1]) + 1, body_height(mask[a:b]), st[:, cv2.CC_STAT_HEIGHT], int(row.sum())))
    joined = [list(s) for s in spans]
    gone = set()
    for i, band in enumerate(bands):
        for n in (i + 1, i - 1):  # most marks are above
            if band is None or not 0 <= n < len(bands) or bands[n] is None or n in gone or not band[3].size:
                continue
            tall = bands[n][2]
            gap = max(bands[n][0] - band[1], band[0] - bands[n][1])
            if tall >= LARGE and gap <= MARK_NEAR * tall and band[3].max() <= 0.75 * tall \
                    and band[3].size <= bands[n][3].size and band[4] < 0.4 * bands[n][4]:
                joined[n] = [min(joined[i][0], joined[n][0]), max(joined[i][1], joined[n][1])]
                gone.add(i)
                break
    return [(a, b) for i, (a, b) in enumerate(joined) if i not in gone]


def settle_marks(gray: np.ndarray, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Give every mark above or below the letters to the line it is nearest to. A level line can have
    an empty row between its letters and their marks, and the cut then fell there: the marks were lost
    or went to the next line. Where marks of two lines share rows, that cut stays as it is."""
    mask = segmentation_mask(gray)
    _, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    bodies = []
    for i, (a, b) in enumerate(spans):
        if i + 1 < len(spans):
            b = max(a + 1, min(b, spans[i + 1][0]))  # the padding of close lines overlaps
        row = mask[a:b].sum(axis=1)
        rows = np.flatnonzero(row >= 0.35 * row.max()) if row.any() else np.array([0, b - a - 1])
        bodies.append((a + int(rows[0]), a + int(rows[-1]) + 1))
    # first row of the marks above each line's letters, last row of those below
    first, last = [a for a, _ in bodies], [b for _, b in bodies]
    for x, y, w, h, area in st[1:]:
        near, line = 1e9, None
        for i, (a, b) in enumerate(bodies):
            tall = b - a
            if area < max(12, 0.004 * tall * tall) or h > 0.6 * tall or w > 1.5 * tall:
                continue
            if y + h <= a and y >= a - 0.7 * tall:
                ink = np.flatnonzero(mask[y + h:b, x:x + w].any(axis=1))
                gap = int(ink[0]) if ink.size else 1e9
            elif y >= b and y + h <= b + 0.7 * tall:
                ink = np.flatnonzero(mask[a:y, x:x + w].any(axis=1))
                gap = y - a - 1 - int(ink[-1]) if ink.size else 1e9
            else:
                continue
            if gap < min(near, 0.35 * tall):
                near, line = gap, i
        if line is not None:
            first[line], last[line] = min(first[line], int(y)), max(last[line], int(y + h))
    out = [[a, b] for a, b in spans]
    for i in range(len(spans)):
        above = last[i - 1] if i else 0
        below = first[i + 1] if i + 1 < len(spans) else gray.shape[0]
        if above <= first[i]:
            out[i][0] = max(min(out[i][0], first[i] - 4), above)
        if last[i] <= below:
            out[i][1] = min(max(out[i][1], last[i] + 4), below)
    return [(int(a), int(b)) for a, b in out]


def find_lines(gray: np.ndarray, mode: str) -> list[tuple[int, int]]:
    """Row spans of the text lines."""
    if mode != "auto":
        return lines_with_boxes(gray)
    spans_y = lines_with_boxes(gray, min_lh=5)
    spans_y = split_stacked_lines(gray, split_at_gaps(gray, spans_y))
    return settle_marks(gray, drop_thin_strips(gray, join_mark_rows(gray, spans_y)))


def find_blocks(gray: np.ndarray, mode: str) -> list[tuple[int, int, int, int]]:
    """Rows and columns (top, bottom, left, right) of the text lines in reading order: column by column where the
    page has columns (layout.blocks), else over the whole width."""
    h, w = gray.shape
    parts = None
    if mode == "auto" and min(h, w) >= PAGE_MIN:
        ink, f = _small_ink(gray)
        parts = layout.blocks(ink, f * _letter_height(gray))
    if parts is None:
        return [(a, b, 0, w) for a, b in find_lines(gray, mode)]
    out = []
    for x0, x1, y0, y1 in (np.round(np.array(parts) / f).astype(int).tolist()):
        out += [(y0 + a, y0 + b, x0, min(x1, w)) for a, b in find_lines(gray[y0:y1, x0:x1].copy(), mode)]
    return out


MAX_TILT, MIN_TILT, TILT_GAIN = 6.0, 0.75, 1.15  # degrees, degrees, how much sharper the rows must get


def page_tilt(gray: np.ndarray) -> float:
    """Angle in degrees by which the text lines fall to the right, 0 when turning would not help. At the
    right angle the rows of text and the gaps between them differ the most."""
    if min(gray.shape) < PAGE_MIN:
        return 0.0
    f = min(1.0, 600 / max(gray.shape))
    ink = cv2.resize(_ink_mask(gray).astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    h, w = ink.shape

    @cache
    def sharpness(angle: float) -> float:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return float((np.diff(cv2.warpAffine(ink, m, (w, h)).sum(axis=1)) ** 2).sum())
    level = sharpness(0.0)
    best = max(np.arange(-MAX_TILT, MAX_TILT + 0.1, 0.5), key=sharpness)
    best = max(best + np.array([-0.25, 0.0, 0.25]), key=sharpness)
    return float(best) if abs(best) >= MIN_TILT and sharpness(best) >= TILT_GAIN * level else 0.0


def turn_to_text(gray: np.ndarray, points: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    """Like turn_image, cut to the part that holds ink: turning adds corners, and a page that fills little of
    the picture is not recognised as one."""
    turned, back = turn_image(gray, angle)
    x, y = cv2.invertAffineTransform(back) @ np.stack([points[0], points[1], np.ones(points.shape[1])])
    h, w = turned.shape
    margin = 0.06 * max(gray.shape)
    x0, x1 = (int(v) for v in np.clip(np.percentile(x, [0.2, 99.8]) + [-margin, margin], 0, w))
    y0, y1 = (int(v) for v in np.clip(np.percentile(y, [0.2, 99.8]) + [-margin, margin], 0, h))
    back = back.copy()
    back[:, 2] += back[:, :2] @ (x0, y0)
    return turned[y0:y1, x0:x1], back


def straighten(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """The page turned so that its lines are level, and the matrix that takes points back (None: not turned)."""
    angle = page_tilt(gray)
    if not angle:
        return gray, None
    return turn_image(gray, angle, 255 if bright_background(gray) else 0)


TURN_GAIN = 1.3  # how much sharper the rows must get before a page is turned by more than MAX_TILT


def _ink_points(gray: np.ndarray) -> np.ndarray | None:
    """Ink of a photo as it is, before the page is cut out: (x, y, darkness) rows in image pixels. Ink is
    what is darker (or lighter) than its close surroundings, so a table or a shadow does not count."""
    f = min(1.0, 500 / max(gray.shape))
    small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se).astype(np.float32)
    dark = (paper - small) / (paper + 50)  # +50: noise on a dark table is no ink
    light = cv2.morphologyEx(small, cv2.MORPH_TOPHAT, se).astype(np.float32) / (paper + 50)
    ink = dark if dark.sum() >= light.sum() else light
    y, x = np.nonzero(ink > 0.2)
    if y.size < 50:
        return None
    # spread inside the pixel: on the bare grid 45 degrees looks sharp for any picture
    spread = np.random.default_rng(0).uniform(0, 1, (2, y.size))
    return np.stack([(x + spread[0]) / f, (y + spread[1]) / f, ink[y, x]])


def text_direction(points: np.ndarray, size: float) -> float:
    """Rough angle in degrees (-90 to 90) by which the text of a photo is turned clockwise, 0 when it is
    about level. Text that is upside down looks level. size: the longer side of the photo."""
    x, y = points[0] * 500 / size, points[1] * 500 / size

    def sharpness(angle: float) -> float:
        a = np.deg2rad(angle)
        rows = np.bincount((y * np.cos(a) - x * np.sin(a) + 750).astype(int), points[2])
        return float((np.diff(rows) ** 2).sum())
    level = max(sharpness(a) for a in np.arange(-MAX_TILT, MAX_TILT + 1))
    best = max(np.arange(-90.0, 90.0), key=sharpness)
    return float(best) if abs(best) > MAX_TILT and sharpness(best) >= TURN_GAIN * level else 0.0


PLANE_GAIN = 1.05  # how much more must be read once the text is laid flat (text_plane)
LEAN_LEAST = 0.15  # see text_plane(): share by which the letters at the ends differ from those in the middle


def _gathered(values: np.ndarray, step: float) -> float:
    """How well values, the rows or columns of ink, gather in few bins of width step. The root keeps one heavy
    slanting stroke, as in a full stop, from deciding for all letters."""
    at = values / step
    return -float(np.sqrt(np.bincount((at - at.min()).astype(int))).sum())


def text_plane(gray: np.ndarray) -> np.ndarray | None:
    """The matrix that lays text flat that was photographed from the side, so that its letters get smaller towards
    one end; None when they do not. For a photo that shows no edges of the paper (find_page). Seen from the side,
    a letter's height grows evenly along the line: a straight line through the heights of all shapes tells the
    slant. Then the lines are levelled and the upright strokes set upright, at each end by its own amount."""
    st = _ink_parts(gray)[1:]
    body = _letter_height(gray)
    x, tall = st[:, 0] + st[:, 2] / 2, st[:, 3].astype(float)
    letter = (tall > 0.35 * body) & (tall < 3 * body) & (st[:, 2] > 0.35 * body) & (st[:, 2] < 6 * body)
    box, x, tall = st[letter], x[letter], tall[letter]
    if x.size < 8 or np.ptp(x) < 6 * body:
        return None
    middle, half = (x.min() + x.max()) / 2, np.ptp(x) / 2
    a, weight = np.stack([np.ones(x.size), (x - middle) / half], axis=1), np.ones(x.size)
    for _ in range(12):  # least absolute differences: letters with a tail are twice as tall as others
        size, grow = np.linalg.lstsq(a * weight[:, None], tall * weight, rcond=None)[0]
        fit = np.maximum(a @ (size, grow), 0.2 * body)
        weight = 1 / np.sqrt(np.maximum(np.abs(tall - fit) / fit, 0.03)) / fit
    lean = float(np.clip(grow / size, -0.6, 0.6))
    if abs(lean) < LEAN_LEAST:
        return None
    level = float(np.median(box[:, 1] + box[:, 3] / 2))
    y0, y1 = box[:, 1].min(), (box[:, 1] + box[:, 3]).max()
    v, u = np.nonzero(_ink_mask(gray)[y0:y1, box[:, 0].min():(box[:, 0] + box[:, 2]).max()])
    if u.size > 8000:
        few = np.random.default_rng(0).choice(u.size, 8000, replace=False)
        u, v = u[few], v[few]
    u, v = u + box[:, 0].min() - middle, v + y0 - level
    k = 1 + lean / half * u
    u, v = u / k, v / k
    step = max(1.0, body / 12)
    tilt = float(max(np.arange(-0.2, 0.201, 0.005), key=lambda t: _gathered(v + t * u, step)))
    v = v + tilt * u
    side = v * u / np.abs(u).max()
    skew = turn = 0.0
    for ways in (np.arange(-0.8, 0.81, 0.1), np.arange(-0.08, 0.081, 0.04)):
        skew, turn = max(((skew + a, turn + b) for a in ways for b in ways), key=lambda w: _gathered(u + w[0] * v + w[1] * side, step))
    turn = float(turn / np.abs(u).max())
    flat = np.array([[1, skew, 0], [0, 1, 0], [0, -turn, 1.0]]) @ np.array([[1, 0, 0], [tilt, 1, 0], [lean / half, 0, 1.0]]) \
        @ np.array([[1, 0, -middle], [0, 1, -level], [0, 0, 1.0]])
    x0, x1 = box[:, 0].min() - body, (box[:, 0] + box[:, 2]).max() + body
    corners = flat @ np.array([[x0, x0, x1, x1], [y0 - body, y1 + body, y0 - body, y1 + body], [1, 1, 1, 1.0]])
    if corners[2].min() < 0.1:
        return None
    left, top = (corners[:2] / corners[2]).min(axis=1)
    return np.array([[1, 0, body - left], [0, 1, body - top], [0, 0, 1.0]]) @ flat


def lay_text_flat(gray: np.ndarray, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The image seen straight from above (see text_plane), and the matrix that takes points back."""
    h, w = gray.shape
    back = np.linalg.inv(flat)
    ends = flat @ np.array([[0, 0, w, w], [0, h, 0, h], [1, 1, 1, 1.0]])
    ends = ends[:2] / np.maximum(ends[2], 0.2)
    nw, nh = (int(v) for v in np.clip(ends.max(axis=1), 50, 2 * max(h, w)))
    fill = int(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])))
    return cv2.warpPerspective(gray, flat, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=fill), back / back[2, 2]


def turn_image(gray: np.ndarray, angle: float, fill: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The whole image turned back by angle, on a canvas that holds all of it, and the matrix that takes
    points back. The new corners get the brightness fill, by default that of the image border."""
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(np.ceil(w * c + h * s)), int(np.ceil(h * c + w * s))
    m[:, 2] += (nw - w) / 2, (nh - h) / 2
    if fill is None:
        fill = int(np.median(np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])))
    return cv2.warpAffine(gray, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=fill), cv2.invertAffineTransform(m)


def clean_page(gray: np.ndarray, mode: str, prep: tuple[str, ...]
               ) -> tuple[tuple, list[tuple[int, int, int, int]], np.ndarray | None, np.ndarray | None]:
    """The cleaned image (see prepare), where its lines are (see find_blocks), and the way back to the image that
    came in: how far its lines were bent, and the matrix if it was turned; the same for every script."""
    page, ruled = prepare(gray, prep)
    down = back = None
    if mode == "auto":
        level = page[0]
        if ruled is None:
            level, back = straighten(level)
            if back is not None and "frame" in prep:  # the lines of ruled paper are only found when they are nearly level
                level, ruled = clear_ruling(level)
        if ruled is None:
            level, down = unbend(level)
        else:
            level, down = level_ruled(level, *ruled), ruled[0]
        page = (level, *page[1:])
    return page, find_blocks(page[0], mode), down, back


def _seam(line: np.ndarray, left: int, right: int) -> tuple[int, int]:
    h, w = line.shape
    return max(0, left - 3 * h), min(w, right + 3 * h)


def _read_seams(ocr: OCR, lines: list, reads: dict[int, list]) -> dict[tuple[int, int, int], tuple]:
    """What seam_has_space will ask the model about these lines, read at once: (line, left, right) -> input, output."""
    work = {}
    for n, pieces in reads.items():
        line, spans = lines[n]
        before = None  # right edge of the ink in the last piece with any, and whether it ends in a space
        for (a, b), (_, probs) in zip(spans, pieces) if len(spans) > 1 else ():
            ink = ink_extent(line[:, a:b])
            path = [ocr.labels[i] for i, _ in decode.greedy(probs, ocr.blank, len(ocr.labels))]
            if ink is None:
                continue
            left, right = before, a + ink[0]
            before = a + ink[1] if path[-1:] != ["space"] else None
            if left is not None and path[:1] != ["space"]:
                u, v = _seam(line, left, right)
                work[n, left, right] = ocr.preprocess(line[:, u:v])
    return {k: (x, probs) for (k, x), probs in zip(work.items(), read_lines((ocr, x) for x in work.values()))}


def seam_has_space(ocr: OCR, line: np.ndarray, left: int, right: int, read: tuple | None = None) -> bool:
    """Is there a word space between two chunks of a line (Sundanese)? Cuts are placed in the widest
    gaps, i.e. mostly word spaces, and once cut the model cannot see the space. Read the line
    again around the cut (3 line heights each side) and look for a space the model places
    between the two chunks' ink. eval/space_bench.py (80 long lines, 44 with letters right):
    exact with spaces 3 -> 43.
    Falls back to the gap width when that read gives no positions. read: see recognize."""
    h = line.shape[0]
    a, b = _seam(line, left, right)
    win = line[:, a:b]
    r = recognize(ocr, win, False, read)
    to_crop = canvas_to_crop(ocr, win)
    if r["steps"] is None or to_crop is None:
        return right - left - 1 >= WORD_SPACE_GAP * h  # blank columns between the inks
    margin = 0.15 * h
    return any(lab == "space" and left - margin <= a + to_crop(x) <= right + margin
               for lab, x in zip(r["labels"], r["steps"]))


def page_lines(page: tuple, mode: str, width: int) -> list[tuple[np.ndarray, list[tuple[int, int]]]]:
    """Each line of a cleaned page and the pieces in which a model with inputs of this width reads it."""
    (gray, _, _, dotted), where, _, _ = page
    out = []
    for y0, y1, x0, x1 in where:
        line = gray[y0:y1, x0:x1]
        if dotted:  # what is left of a dotted background; on clean images this would eat real marks
            line = remove_specks(line)
        spans = chunks_with_boxes(line) if mode == "app" else \
            split_long_line(line, MAX_LINE_ASPECT * width / 512) if mode == "auto" else [(0, line.shape[1])]
        out.append((line, spans))
    return out


def run_pipelines(gray: np.ndarray, scripts: list[str], set_key: str, mode: str, debug: bool,
                  prep: tuple[str, ...] = (), only_aksara: bool = True) -> list[dict]:
    """Clean the page once, and read its lines in each script, several at the same time.

    Two lines mostly tell the script. The other models then read only the lines that may still go to them (see
    mix_scripts): those that the model of that script is unsure of or takes for no text at all."""
    page = clean_page(gray, mode, prep)
    ocrs = [get_model(set_key, s) for s in scripts]
    lines = {w: page_lines(page, mode, w) for w in {ocr.w for ocr in ocrs}}
    inputs = {size: [[ocr.preprocess(line[:, a:b]) for a, b in spans] for line, spans in lines[ocr.w]]
              for size, ocr in {(ocr.h, ocr.w): ocr for ocr in ocrs}.items()}
    reads: list[dict[int, list]] = [{} for _ in ocrs]  # of each model: line -> model input and output of its pieces

    def read(work: list[tuple[int, int]]) -> None:
        work = [(m, n) for m, n in work if n not in reads[m]]
        pieces = [(m, n, x) for m, n in work for x in inputs[ocrs[m].h, ocrs[m].w][n]]
        for m, n in work:
            reads[m][n] = []
        for (m, n, x), probs in zip(pieces, read_lines((ocrs[m], x) for m, _, x in pieces)):
            reads[m][n].append((x, probs))

    def result(m: int) -> dict:
        return _put_together(ocrs[m], page, lines[ocrs[m].w], reads[m], debug, mode, only_aksara)

    def results() -> list[dict]:
        return [main if m == best else result(m) for m in range(len(ocrs))]

    best, main = None, {}
    everything = range(len(page[1]))
    if len(ocrs) > 1 and mode == "auto" and PER_LINE_SCRIPT:
        some, clear, enough = inputs[ocrs[0].h, ocrs[0].w], [], max(1, min(PROBE_LINES, len(everything)))
        # the largest text first: small lines are often Latin captions, which no model is sure of
        largest = sorted(everything, key=lambda n: (page[1][n][0] - page[1][n][1])
                         * sum(np.count_nonzero(x.any(axis=0)) for x in some[n]))
        while len(clear) < enough and largest:
            now, largest = largest[:PROBE_LINES], largest[PROBE_LINES:]
            read([(m, n) for m in range(len(ocrs)) for n in now])
            for n in now:
                told = _clear_script(scripts, [_reading(ocr, [p for _, p in of[n]]) for ocr, of in zip(ocrs, reads)])
                if told is not None:
                    clear.append(told)
        if len(clear) >= enough and len(set(clear)) == 1:
            best = clear[0]
            read([(best, n) for n in everything])
            main = result(best)
            settled = {line["_row"] for line in main["lines"] if line["conf"] > 1 - PER_LINE_MARGIN}
            open_lines = [n for n in everything if n not in settled]
            read([(m, n) for m in range(len(ocrs)) if m != best for n in open_lines])
            reads = [{n: of[n] for n in open_lines} for of in reads]
            main["main"] = True
            return results()
    read([(m, n) for m in range(len(ocrs)) for n in everything])
    return results()


def _reading(ocr: OCR, pieces: list[np.ndarray]) -> tuple[float, str]:
    """Confidence and text of a line, from the model output of its pieces."""
    paths = [decode.greedy(probs, ocr.blank, len(ocr.labels)) for probs in pieces]
    sure = [float(np.mean([probs[t, i] for i, t in path])) if path else 0.0 for path, probs in zip(paths, pieces)]
    return float(np.mean(sure)), ocr.to_unicode([ocr.labels[i] for path in paths for i, _ in path])


def script_scores(scripts: list[str], readings: list[list[tuple[float, str]]]) -> list[float]:
    """How well the reading of each model, (confidence, text) of its lines, fits its script. Confidence alone mixes
    up scripts with similar letters: Javanese and Balinese models are both sure of each other's text, but the
    letters then rarely make words. And one letter read surely is no better than a word read a little less so."""
    sizes = [[len(letter_order.letters(text)) for _, text in lines] for lines in readings]
    longest = max(map(sum, sizes))
    weight = LETTER_ORDER * min(1.0, max(0, longest - 1) / (ORDER_LETTERS - 1))
    scores = []
    for script, lines, size in zip(scripts, readings, sizes):
        order = letter_order.likelihood(script, [text for _, text in lines])
        if order is None:
            scores.append(-1.0)
            continue
        conf = sum(c * n for (c, _), n in zip(lines, size)) / sum(size)
        scores.append(conf + weight * order - MISSED_LETTERS * max(0.0, 1 - 2 * sum(size) / longest))
    return scores


def _clear_script(scripts: list[str], readings: list[tuple[float, str]]) -> int | None:
    """Which model a line clearly belongs to, given the confidence and text that each model read."""
    by_conf = sorted((conf for conf, _ in readings), reverse=True)
    if by_conf[0] >= 0.9 and by_conf[0] - by_conf[1] >= 2 * PER_LINE_MARGIN:
        return [conf for conf, _ in readings].index(by_conf[0])
    scores = script_scores(scripts, [[reading] for reading in readings])
    second, best = np.argsort(scores)[-2:]
    long = len(letter_order.letters(readings[best][1])) >= CLEAR_LETTERS
    return int(best) if long and readings[best][0] >= 0.9 and scores[best] - scores[second] >= CLEAR_LEAD else None


def run_pipeline(gray: np.ndarray, script: str, set_key: str, mode: str, debug: bool,
                 prep: tuple[str, ...] = (), only_aksara: bool = True) -> dict:
    return _without_rows(run_pipelines(gray, [script], set_key, mode, debug, prep, only_aksara)[0])


def _without_rows(res: dict) -> dict:
    """The result without the number that says which line of the page each of its lines is."""
    for line in res["lines"]:
        line.pop("_row", None)
    return res


def _put_together(ocr: OCR, page: tuple, lines: list[tuple[np.ndarray, list[tuple[int, int]]]],
                  reads: dict[int, list], debug: bool, mode: str, only_aksara: bool) -> dict:
    """What one model makes of the lines in reads: model input and output of each piece of a line."""
    (_, fx, fy, _), where, down, back = page
    script, seams = ocr.script, _read_seams(ocr, lines, reads) if SCRIPTS[ocr.script].word_spaces else {}
    lines_out, all_lines_text = [], []
    for n in sorted(reads):
        (y0, y1, x0, x1), (line, spans), read = where[n], lines[n], iter(reads[n])
        chunk_out, labels_line, prev_right, xs_line, low = [], [], None, [], {}
        for (cx0, cx1) in spans:
            crop = line[:, cx0:cx1]
            r = recognize(ocr, crop, debug, next(read))
            ext = ink_extent(crop)
            if SCRIPTS[script].word_spaces and prev_right is not None and ext is not None and labels_line \
                    and labels_line[-1] != "space" and (not r["labels"] or r["labels"][0] != "space"):
                nxt = cx0 + ext[0]
                if seam_has_space(ocr, line, prev_right, nxt, seams.get((n, prev_right, nxt))):
                    labels_line.append("space")
                    xs_line.append((prev_right + nxt) / 2)
            if ext is not None:
                prev_right = cx0 + ext[1]
            low |= {len(labels_line) + c["pos"]: ["" if a["label"] == "blank" else a["label"] for a in c["alts"]
                                                  if a["label"] != c["label"] and a["p"] >= ALT_CONF] for c in r["low"]}
            labels_line.extend(r["labels"])
            steps, to_crop = r.pop("steps"), canvas_to_crop(ocr, crop)
            if steps is not None and to_crop is not None:
                xs_line.extend(cx0 + to_crop(x) for x in steps)
            else:
                xs_line.extend([float("nan")] * len(r["labels"]))
            r["box"] = [x0 + cx0, y0, cx1 - cx0, y1 - y0]
            mask = _ink_mask(crop) if r["labels"] else None
            if mask is not None and mask.any():  # tight box around the ink, for the text layer of the page
                rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
                r["ink"] = [x0 + cx0 + int(cols[0]), y0 + int(rows[0]), int(cols[-1] - cols[0]) + 1, int(rows[-1] - rows[0]) + 1]
            r["text"] = ocr.to_unicode(r["labels"])
            chunk_out.append(r)
        text = ocr.to_unicode(labels_line).strip()
        all_lines_text.append(text)
        confs = [c["conf"] for c in chunk_out if c["labels"]]
        feats = [(c.pop("_feat"), len(c["labels"])) for c in chunk_out]
        feats = [(f, n) for f, n in feats if f is not None]
        p_aksara = script_filter.aksara_probability(script, [f for f, _ in feats], [n for _, n in feats],
                                                    ocr.model_dir)
        out_line = {"box": [x0, y0, x1 - x0, y1 - y0], "text": text, "_p": p_aksara, "_n": len(labels_line), "_row": n,
                    "aksara": None if p_aksara is None else round(p_aksara, 3),
                    "conf": round(float(np.mean(confs)), 3) if confs else 0.0, "chunks": chunk_out}
        inks = [c["ink"] for c in chunk_out if "ink" in c]
        cells = text_cells(ocr, labels_line, xs_line, low) if inks and not np.isnan(xs_line).any() else None
        if cells:
            # each letter owns the stretch of the line halfway to its neighbours
            ix0, ix1 = min(b[0] for b in inks), max(b[0] + b[2] for b in inks)
            iy0, iy1 = min(b[1] for b in inks), max(b[1] + b[3] for b in inks)
            while cells and not cells[0][0].strip():
                cells.pop(0)
            while cells and not cells[-1][0].strip():
                cells.pop()
            mids = [min(max(x0 + x, ix0), ix1) for _, x, _ in cells]
            for k in range(1, len(mids)):
                mids[k] = max(mids[k], mids[k - 1])
            edges = [ix0] + [(a + b) / 2 for a, b in zip(mids, mids[1:])] + [ix1]
            out_line["cells"] = [{"t": t, "box": [edges[k], iy0, max(1.0, edges[k + 1] - edges[k]), iy1 - iy0], "alts": o}
                                 for k, (t, _, o) in enumerate(cells)]
        lines_out.append(out_line)
    if only_aksara:
        # Latin and other non-aksara text on the page (menus, dates, captions): see script_filter.py
        thr = script_filter.threshold(script, ocr.model_dir)
        keep = [l["_p"] is None or l["_p"] >= thr and not d or not l["text"] for l, d in zip(lines_out, doubtful_lines(lines_out))]
        # a crop of one short reading (a single letter, a word from an alphabet chart) is what the
        # user pointed at: rare letters read with low confidence look "not aksara" to the filter
        # (Sunda single letters: correct 81 -> 74 of 102 with the filter, Codex review B7)
        if not any(keep) and len([l for l in lines_out if l["text"]]) == 1:
            keep = [bool(l["text"]) and l["_n"] <= 3 for l in lines_out]
        lines_out = [l for l, k in zip(lines_out, keep) if k]
        all_lines_text = [t for t, k in zip(all_lines_text, keep) if k]
    if mode == "auto" and any(l["conf"] >= 0.75 for l in lines_out):
        keep = [not n for n in noise_lines(lines_out)]
        lines_out = [l for l, k in zip(lines_out, keep) if k]
        all_lines_text = [t for t, k in zip(all_lines_text, keep) if k]
    for line in lines_out:
        line.pop("_p", None)
        line.pop("_n", None)
        for b in _boxes(line):
            if down is not None:
                x, y = int(b[0] + b[2] / 2), int(b[1] + b[3] / 2)
                b[1] += float(down[min(max(y, 0), down.shape[0] - 1), min(max(x, 0), down.shape[1] - 1)])
            if back is not None:
                _move_box(b, back)
            b[0] += fx
            b[1] += fy
    turn = 0.0 if back is None else float(np.degrees(np.arctan2(back[1, 0], back[0, 0])))
    return {"script": script, "turn": turn, "text": "\n".join(t for t in all_lines_text if t), "lines": lines_out,
            "conf": round(float(np.mean([l["conf"] for l in lines_out if l["text"]] or [0])), 3)}


def decode_image(data_url: str) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(data_url.split(",", 1)[-1]), np.uint8)
    jpeg = raw[:2].tobytes() == b"\xff\xd8"  # never transparent, and large when it comes from a phone: read once
    img = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE if jpeg else cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("gambar tidak bisa dibaca")
    if img.ndim == 3 and img.shape[2] == 4:  # transparent PNG: flatten on white
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if jpeg:
        return img
    # IMREAD_UNCHANGED ignores the EXIF orientation of phone photos, the browser applies it:
    # decode again so the picture (and the crop the user drew on it) is upright
    return cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)


def _boxes(line: dict) -> list[list[float]]:
    """Every box of a line: its own and those of its parts."""
    return [line["box"]] + [c["box"] for c in line["chunks"]] + [c["ink"] for c in line["chunks"] if "ink" in c] \
        + [c["box"] for c in line.get("cells", [])]


def _move_box(b: list[float], back: np.ndarray) -> None:
    """Move the centre of a box to where it was before the image was turned; its size stays."""
    x, y = back @ (b[0] + b[2] / 2, b[1] + b[3] / 2, 1.0)
    b[0], b[1] = float(x - b[2] / 2), float(y - b[3] / 2)


def _from_page(res: dict, back: np.ndarray) -> None:
    """Take the boxes of a page that was laid flat, and the angle of its text, to the photo."""
    def to_photo(p: np.ndarray) -> np.ndarray:
        q = back @ (*p, 1.0)
        return q[:2] / q[2]
    a = np.deg2rad(res["turn"])
    along, down = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])  # the text's own directions
    middles = [np.array([b[0] + b[2] / 2, b[1] + b[3] / 2]) for b in (line["box"] for line in res["lines"] if line["text"])]
    if middles:
        m = np.mean(middles, axis=0)
        dx, dy = to_photo(m + along) - to_photo(m)
        res["turn"] = float(np.degrees(np.arctan2(dy, dx)))
    for line in res["lines"]:
        for b in _boxes(line):
            p = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])
            q = to_photo(p)
            w, h = b[2] * float(np.hypot(*(to_photo(p + along) - q))), b[3] * float(np.hypot(*(to_photo(p + down) - q)))
            b[:] = [float(q[0] - w / 2), float(q[1] - h / 2), w, h]


def _letters(text: str) -> int:
    """Base letters in a reading, without marks, digits, punctuation and letters joined below another."""
    return sum(unicodedata.category(c) == "Lo" and text[i - 1:i] not in ("\uA9C0", "\u1B44") for i, c in enumerate(text))


def mix_scripts(main: dict, *others: dict) -> dict:
    """Pages that mix the scripts (a Sundanese caption under Javanese text, bilingual signs): the page
    goes to the most confident model, and a line goes to another model when that model reads it
    far more confidently (PER_LINE_MARGIN) or when only that model kept it. All runs share the page
    cleanup and line finding, so lines match by their number on the page ("_row")."""
    by_row: dict[int, list[dict]] = {}
    for other in others:
        for line in other["lines"]:
            by_row.setdefault(line["_row"], []).append({**line, "script": other["script"]})
    lines, switched = [], 0
    for line in main["lines"]:
        better = [alt for alt in by_row.pop(line["_row"], [])
                  if alt["text"] and alt["conf"] - line["conf"] >= PER_LINE_MARGIN
                  and 2 * _letters(alt["text"]) >= _letters(line["text"])
                  and (alt["aksara"] or 0) >= (line["aksara"] or 0)]
        if better:
            lines.append(max(better, key=lambda alt: alt["conf"]))
            switched += 1
        else:
            lines.append({**line, "script": main["script"]})
    # lines the main model's filters dropped but the other model kept with confidence
    # (a shorter one is nearly always a scrap of Latin text or a picture)
    left = (max(kept, key=lambda line: line["conf"]) for kept in by_row.values())
    extra = [line for line in left if line["conf"] >= 0.75 and _letters(line["text"]) >= MIN_EXTRA_LETTERS]
    if not switched and not extra:
        return main
    lines = sorted(lines + extra, key=lambda l: l["_row"])
    out = dict(main, lines=lines, text="\n".join(l["text"] for l in lines if l["text"]))
    out["scripts"] = sorted({l["script"] for l in lines if l["text"]})
    return out


def _amount_read(res: dict) -> float:
    """Letters read, weighted by how sure the model is. The weight is steep: in the wrong direction a word gives
    more letters than it has, at 0.75 to 0.9, and in the right one nearly always 0.97 or more."""
    return sum(max(0.0, 2 * line["conf"] - 1) ** 4 * _letters(line["text"]) for line in res["lines"])


def unsure(res: dict) -> bool:
    """Is this reading doubtful enough to try the page the other way up? Not when some lines are surely aksara:
    handwriting has doubtful lines in the right direction too, and trying the others took half of the time."""
    sure = sum((line.get("aksara") or 0) >= SURE_AKSARA and line["conf"] >= SURE_READ for line in res["lines"])
    return sure < SURE_LINES and (res["conf"] < 0.9 or _amount_read(res) == 0)


def read_page(gray: np.ndarray, script: str, scripts: list[str], set_key: str, mode: str, prep: tuple[str, ...],
              only_aksara: bool, debug: bool) -> dict:
    """Clean the page once and read it; script "auto" runs every model and keeps the reading that fits its script best."""
    cands = run_pipelines(gray, [s for s in SCRIPTS if s in scripts] if script == "auto" else [script], set_key, mode,
                          debug, prep, only_aksara)
    if script != "auto":
        return _without_rows(cands[0])
    res = next((r for r in cands if r.pop("main", False)), None)
    if res is None:
        scores = script_scores([r["script"] for r in cands], [[(x["conf"], x["text"]) for x in r["lines"]] for r in cands])
        res = cands[int(np.argmax(scores))]
    res["auto"] = {r["script"]: r["conf"] for r in cands}
    if PER_LINE_SCRIPT:
        res = mix_scripts(res, *(r for r in cands if r is not res))
    return _without_rows(res)


def shrink(gray: np.ndarray, scale: float) -> np.ndarray:
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


TURN_BODY = 48  # pixels: letter height at which other directions are tried


def _turns(points: np.ndarray, angle: float) -> tuple[list[float], list[float], bool]:
    """Angles that the lines of the page point to, guesses for a page whose lines do not tell, and whether its ink is
    taller than wide. angle: see text_direction. Sideways text may face either way. An unsure reading may come from
    a page that is upside down, or from a sideways word: a few large letters have no rows to tell the direction
    by, but most words are longer than they are tall, and read sideways they give one letter or two a line."""
    likely = [angle, angle - 180 if angle > 0 else angle + 180] if abs(angle) > 45 else [angle] if angle else []
    wide, tall = (np.subtract(*np.percentile(p, [95, 5])) for p in points[:2])
    guesses = [90.0, -90.0, 180.0] if tall > wide else [180.0, 90.0, -90.0]
    return likely, [g for g in guesses if all(abs((g - a + 180) % 360 - 180) > 20 for a in likely)], tall > wide


def read_any_angle(gray: np.ndarray, script: str, scripts: list[str], set_key: str, mode: str, prep: tuple[str, ...],
                   only_aksara: bool, debug: bool, turn: bool = True) -> dict:
    """Read an image; when its text is not level, turn it first (unless turn is False)."""
    scale = 1.0
    if max(gray.shape) > MAX_SIDE:
        scale = MAX_SIDE / max(gray.shape)
        gray = shrink(gray, scale)
    res = read_page(gray, script, scripts, set_key, mode, prep, only_aksara, debug)
    points = _ink_points(gray) if turn and mode == "auto" and min(gray.shape) >= PAGE_MIN else None
    if points is not None:
        angle = text_direction(points, max(gray.shape))
        level = _amount_read(res)
        # large letters do not need all their pixels to tell which way is up
        body = _letter_height(gray)
        f = min(1.0, TURN_BODY / body) if body else 1.0
        small, few = (shrink(gray, f), points * [[f], [f], [1]]) if f < 1 else (gray, points)
        likely, guesses, tall = _turns(points, angle)
        for angle in likely + guesses:
            if angle in guesses and not (unsure(res) or tall and _letters(res["text"]) <= 2 * len(res["lines"])):
                break
            turned, back = turn_to_text(small, few, angle)
            other = read_page(turned, script, scripts, set_key, mode, prep, only_aksara, debug)
            if _amount_read(other) > max(_amount_read(res), 1.5 * level):
                back[:, 2] /= f
                for line in other["lines"]:
                    for b in _boxes(line):
                        b[:] = [v / f for v in b]
                        _move_box(b, back)
                other["turn"] += angle
                res = other
        plane = text_plane(small) if abs(res["turn"]) <= 2 * MAX_TILT else None
        if plane is not None:
            flat, back = lay_text_flat(small, plane)
            other = read_page(flat, script, scripts, set_key, mode, prep, only_aksara, debug)
            if _amount_read(other) > PLANE_GAIN * _amount_read(res):
                _from_page(other, back)
                for line in other["lines"]:
                    for b in _boxes(line):
                        b[:] = [v / f for v in b]
                res = other
    for line in res["lines"]:
        for b in _boxes(line):
            b[:] = [v / scale for v in b]
    return res


@remember()
def ocr_image(gray: np.ndarray, script: str = "auto", set_key: str | None = None, mode: str = DEFAULT_MODE,
              prep: tuple[str, ...] = DEFAULT_PREP, only_aksara: bool = True, debug: bool = False,
              crop: dict | None = None) -> dict:
    """OCR a grayscale image. crop = {x, y, w, h} in image pixels. script "auto" runs every model
    and keeps the most confident reading. A sheet of paper or a screen in the photo is found first and laid flat;
    text at any angle is turned level. Boxes in the result are in image coordinates; "turn" is the clockwise angle
    in degrees by which to turn each about its centre to lie on the text."""
    from .models import available_sets_map, default_set

    set_key = set_key or default_set()
    scripts = available_sets_map().get(set_key, [])
    if not scripts:
        raise ValueError(f"model set {set_key!r} not found (see models/README.md)")
    if script != "auto" and script not in scripts:
        raise ValueError(f"model set {set_key!r} has no {script} model (it has {', '.join(scripts)})")
    ox = oy = 0
    if crop:  # crop at full resolution before any downscale: a small paragraph in a 4000 px
        ox, oy = max(0, int(crop["x"])), max(0, int(crop["y"]))  # photo keeps all its detail
        gray = gray[oy: oy + max(1, int(crop["h"])), ox: ox + max(1, int(crop["w"]))]
    how = (script, scripts, set_key, mode, prep, only_aksara, debug)
    res = None
    corners = find_page(gray) if mode == "auto" and "focus" in prep and min(gray.shape) >= PAGE_MIN else None
    if corners is not None:
        flat, back = lay_flat(gray, corners)
        res = read_any_angle(flat, *how)
        _from_page(res, back)
    # a small page may not be all there is to read, and a doubtful one may be no page
    if corners is None or unsure(res) or cv2.contourArea(corners) < 0.2 * gray.size and text_outside(gray, corners):
        whole = read_any_angle(gray, *how, turn=res is None or unsure(res))
        if res is None or _amount_read(whole) > _amount_read(res):
            res = whole
    for line in res["lines"]:  # back to the coordinates of the image that came in
        for b in _boxes(line):
            b[0] += ox
            b[1] += oy
    res["model_set"], res["mode"] = set_key, mode
    return res
