"""TFLite line recognizer (64 px high input, greedy CTC) and the Flutter app's line/chunk
segmentation, kept as the "app" baseline mode of the evaluator."""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter

from . import orthography
from .measure import per_image
from .metrics import clean
from .orthography import normalize_jawa_label_order
from .scripts import SCRIPTS


# Segmentation of the Flutter test app (port of its Dart code), the "app" mode of eval/nusaaksara_eval.py.
@per_image
def otsu_threshold(gray: np.ndarray) -> int:
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return int(t)


@per_image
def background_is_bright(gray: np.ndarray) -> bool:
    h, w = gray.shape
    sw = min(max(int(np.ceil(w * 0.05)), 2), 20)
    sh = min(max(int(np.ceil(h * 0.05)), 2), 20)
    if h <= 2 * sh or w <= 2 * sw:  # all of it is border
        return float(gray.mean()) > 128.0
    inner = gray[sh:h - sh, :]
    sides = (gray[:sh], gray[h - sh:], inner[:, :sw], inner[:, w - sw:])
    return sum(int(s.sum()) for s in sides) / sum(s.size for s in sides) > 128.0


def segment_into_lines(gray: np.ndarray) -> list[np.ndarray]:
    h, w = gray.shape
    otsu = otsu_threshold(gray)
    text_mask = gray <= otsu if background_is_bright(gray) else gray > otsu
    is_text_row = text_mask.sum(axis=1) > min(max(int(np.ceil(w * 0.003)), 1), 6)
    min_lh = min(max(int(np.ceil(h * 0.025)), 5), 24)
    max_gap = min(max(int(round(min_lh * 0.8)), 6), 25)
    lines, start, blank = [], None, 0

    def emit(s, e):
        lh = e - s
        if lh >= min_lh:
            pad = min(max(int(np.ceil(lh * 0.15)), 4), 15)
            y0 = max(0, s - pad)
            lines.append(gray[y0: y0 + min(h - y0, lh + 2 * pad), :])

    for y in range(h):
        if is_text_row[y]:
            if start is None:
                start = y
            blank = 0
        elif start is not None:
            blank += 1
            if blank > max_gap:
                emit(start, y - blank)
                start, blank = None, 0
    if start is not None:
        emit(start, h - blank)
    return lines or [gray]


def segment_line_vertically(line: np.ndarray) -> list[np.ndarray]:
    h, w = line.shape
    otsu = otsu_threshold(line)
    text_mask = line <= otsu if background_is_bright(line) else line > otsu
    col = text_mask.sum(axis=0)
    thr = min(max(int(np.ceil(h * 0.015)), 1), 4)
    active = np.where(col > thr)[0]
    if active.size == 0:
        return [line]
    side = min(max(int(round(h * 0.12)), 4), 18)
    x0, x1 = max(0, int(active.min()) - side), min(w - 1, int(active.max()) + side)
    trimmed, dens = line[:, x0: x1 + 1], col[x0: x1 + 1]
    tw = trimmed.shape[1]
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
    if tw <= max_w or not runs:
        return [trimmed]
    cands = [(a + b) // 2 for a, b in runs if b - a >= min_gap and min_w < (a + b) // 2 < tw - min_w]
    if not cands:
        return [trimmed]
    segs, cur = [], 0
    while tw - cur > max_w:
        ideal = cur + max_w
        before = [x for x in cands if cur + min_w < x <= ideal]
        after = [x for x in cands if x > cur + min_w]
        split = before[-1] if before else after[0] if after else min(max(ideal, cur + min_w), tw)
        segs.append(trimmed[:, cur:split])
        cur = min(max(split, cur + 1), tw)
    if cur < tw:
        segs.append(trimmed[:, cur:tw])
    return segs if len(segs) > 1 else [trimmed]


# Lines lower than SMALL_LINE are enlarged to LINE_HEIGHT before they turn black and white, or small letters run
# together. Larger ones stay as they are: the models were trained on lines of 30 to 120 px that were not enlarged.
SMALL_LINE, LINE_HEIGHT = 56, 96
# Edges wider than this (px at LINE_HEIGHT) are blurred: sharp print measures 3 to 6, letters that are hard to
# tell apart 8 and more.
BLURRED_EDGE = 7.0


def edge_width(line: np.ndarray) -> float:
    """How many pixels the letters of a line need from paper to ink: its contrast over its steepest edges."""
    soft = cv2.GaussianBlur(line.astype(np.float32), (0, 0), 1.2)
    low, high = np.percentile(soft, (0.5, 99.5))
    slope = np.hypot(cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=1 / 8))
    return float((high - low) / max(1e-3, np.percentile(slope, 99)))


@per_image
def clear_line(gray: np.ndarray) -> np.ndarray:
    """Dark ink on light paper, large and sharp enough to be cut into black and white; other lines unchanged."""
    if gray.mean() <= 127 or min(gray.shape) < 4:
        return gray
    k = LINE_HEIGHT / gray.shape[0]
    same = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA)
    if gray.shape[0] < SMALL_LINE:
        gray = same
    if edge_width(same) <= BLURRED_EDGE:
        return gray
    h = gray.shape[0]
    soft = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.012 * h)  # the noise is not to be sharpened too
    sharp = np.clip(5 * soft - 4 * cv2.GaussianBlur(soft, (0, 0), 0.06 * h), 0, 255)
    low, high = np.percentile(sharp, (1, 99))
    return np.clip((sharp - low) * 255 / max(1.0, high - low), 0, 255).astype(np.uint8)


@per_image
def ink_box(gray: np.ndarray) -> tuple[np.ndarray, int, int, int, int] | None:
    """The line as the model sees it (see clear_line), white ink on black, and (left, top, right, bottom) of its ink
    with a rim of 4 px; None when there is no ink."""
    gray = clear_line(gray)
    if gray.mean() > 127:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, binary = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    x, y, w, h = cv2.boundingRect(binary)
    if not w:
        return None
    return binary, max(0, x - 4), max(0, y - 4), min(gray.shape[1], x + w + 4), min(gray.shape[0], y + h + 4)


@per_image
def model_input(gray: np.ndarray, height: int, width: int) -> np.ndarray:
    """The line scaled into the middle of a height x width canvas, white ink on black."""
    canvas = np.zeros((height, width), dtype=np.uint8)
    found = ink_box(gray)
    if found is None:
        return canvas
    binary, left, top, right, bottom = found
    crop = binary[top:bottom, left:right]
    ch, cw = crop.shape
    scale = min((height - 12) / ch, (width - 20) / cw)
    nw, nh = max(1, int(cw * scale)), max(1, int(ch * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y: y + nh, x: x + nw] = resized
    return canvas


# --------------------------------------------------------------------------- model
# Lines read at the same time. More threads for one line do not help (its LSTM goes step by step: 209 ms with four,
# 220 ms with one on a Snapdragon 680), but four lines at once take 79-131 ms each.
WORKERS = min(4, os.cpu_count() or 1)


@lru_cache(maxsize=1)
def _workers(n: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(n, "read")


def read_lines(work: Iterable[tuple[OCR, np.ndarray]]) -> list[np.ndarray]:
    """OCR.probs for each (model, model input), several at once."""
    work = list(work)
    if WORKERS < 2 or len(work) < 2:
        return [ocr.probs(x) for ocr, x in work]
    return list(_workers(WORKERS).map(lambda job: job[0].probs(job[1]), work))


class OCR:
    def __init__(self, script: str, models: Path | str):
        models = Path(models)
        self.script = script
        self.model_dir = models
        data = json.loads((models / f"labels_{script}.json").read_text(encoding="utf-8"))
        self.labels = list(data["class_names"])
        self.label_to_char = dict(data.get("label_to_char", {}))
        self.blank = len(self.labels)
        self.vocab = {c for v in self.label_to_char.values() for c in clean(v)}
        self.it = self._interpreter()
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]
        _, self.h, self.w, _ = (int(x) for x in self.inp["shape"])
        self.idle = [self.it]  # an interpreter reads one line at a time: each thread takes one that is free

    def _interpreter(self) -> Interpreter:
        it = Interpreter(model_path=str(self.model_dir / f"aksara_{self.script}_ocr.tflite"))
        it.allocate_tensors()
        return it

    @property
    def early(self) -> frozenset[str]:
        return SCRIPTS[self.script].early

    def preprocess(self, gray: np.ndarray) -> np.ndarray:
        """Same as TFLiteOCR.preprocess_line in current_model_regression_eval.py."""
        return model_input(gray, self.h, self.w)

    def probs(self, x: np.ndarray) -> np.ndarray:
        """What the model makes of a model input (see preprocess): a row per step, a column per label."""
        try:
            it = self.idle.pop()
        except IndexError:
            it = self._interpreter()
        try:
            it.set_tensor(self.inp["index"], x.reshape(1, self.h, self.w, 1).astype(np.float32) / 255.0)
            it.invoke()
            return it.get_tensor(self.out["index"])[0].copy()
        finally:
            self.idle.append(it)

    def predict(self, gray: np.ndarray) -> list[str]:
        res, prev = [], -1
        for idx in self.probs(self.preprocess(gray)).argmax(axis=1):
            idx = int(idx)
            if idx != self.blank and idx != prev and idx < len(self.labels):
                res.append(self.labels[idx])
            prev = idx
        return res

    def writable(self, labels: list[str], prefix: bool = False) -> bool:
        """Can the text these labels spell be written (orthography.check)? prefix=True for a
        beginning of a line: a taling / dirga mure at its end still waits for its letter."""
        text = self.to_unicode(labels)
        if prefix and self.early:
            text = text.rstrip("".join(self.label_to_char[l] for l in self.early))
        return orthography.is_valid(self.script, text)

    @cached_property
    def _ends(self) -> dict[tuple[str, ...], bool]:
        return {}  # the ends of lines that can_follow has judged: there are few, and each comes up very often

    def can_follow(self, labels: Sequence[str]) -> bool:
        """writable(labels, prefix=True) for labels of which all but the last are known to be writable: only
        the end of the line is looked at, from a letter on that nothing before it can change."""
        if self.early:
            # a taling is read before its letter and is not judged at the end of a line, so the letter before
            # the last one is checked again, and the part starts at a letter with no taling waiting for it
            start, letters = None, 0
            for k in range(len(labels) - 1, -1, -1):
                if labels[k] in orthography.JAWA_BASE:
                    if start is not None:
                        break
                    letters += 1
                    start = k if letters > 1 else None
                elif labels[k] in self.early:
                    start = None
        else:
            bases = orthography.RULES[self.script].bases
            start = next((k for k in range(len(labels) - 1, -1, -1) if self.label_to_char.get(labels[k], "") in bases), 0)
        end = tuple(labels[start or 0:])
        if end not in self._ends:
            if len(self._ends) > 50_000:
                self._ends.clear()
            self._ends[end] = self.writable(end, prefix=True)
        return self._ends[end]

    def to_unicode(self, labels: list[str]) -> str:
        if self.early:
            labels = normalize_jawa_label_order(labels)
        return orthography.spell(self.script, "".join(self.label_to_char.get(l, "") for l in labels))

    def run(self, gray: np.ndarray, mode: str) -> tuple[str, int, int]:
        if mode == "direct":
            return self.to_unicode(self.predict(gray)), 1, 1
        lines = segment_into_lines(gray)
        labels, chunks = [], 0
        for line in lines:
            for chunk in segment_line_vertically(line):
                chunks += 1
                labels.extend(self.predict(chunk))
        return self.to_unicode(labels), len(lines), chunks


# --------------------------------------------------------------------------- main
