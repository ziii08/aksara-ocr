"""Work that is the same every time, done once: what is measured about an image, and round morphology.

Many steps of the pipeline ask the same things about the same image (its Otsu threshold, which pixels are ink,
...). Inside `remember()` the functions marked `@per_image` answer from memory after the first time. An image
that was measured there must not be changed any more; the pipeline always changes a copy."""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps

import cv2
import numpy as np

_local = threading.local()  # .known: (function, image, arguments) -> (answer, image) while remembering


def place(a: np.ndarray) -> tuple:
    """Which piece of memory an array shows. It stands for the image as long as somebody keeps the array."""
    return a.__array_interface__["data"][0], a.shape, a.strides, a.dtype.str


@contextmanager
def remember() -> Iterator[None]:
    """Keep what is measured until the end of the outermost `with remember()`."""
    if getattr(_local, "known", None) is not None:
        yield
        return
    _local.known = {}
    try:
        yield
    finally:
        _local.known = None


def start_over() -> None:
    """Forget what was measured and remember from now on, without an end (web/engine.py runs one request
    several times)."""
    _local.known = {}


def per_image(f: Callable) -> Callable:
    """Measure f(image, ...) once per image inside `remember()`. The answer is shared: do not change it."""
    @wraps(f)
    def g(gray: np.ndarray, *args):
        known = getattr(_local, "known", None)
        if known is None:
            return f(gray, *args)
        key = (f.__qualname__, place(gray), args)
        if key not in known:
            known[key] = (f(gray, *args), gray)  # keeping the image keeps its memory from being used again
        return known[key][0]
    return g


def _round_steps(k: int) -> list[tuple[int, int]]:
    """Rectangles (width, height) that together cover exactly the k x k ellipse of OpenCV, widest first."""
    ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    widths = ellipse[k // 2:].sum(axis=1).tolist()  # from the middle row outwards: never wider
    return [(w, 2 * i + 1) for i, w in enumerate(widths) if i + 1 == len(widths) or widths[i + 1] < w]


def _round_step(img: np.ndarray, k: int, step: Callable, join: Callable) -> np.ndarray:
    """step (cv2.dilate or cv2.erode) with the k x k ellipse. The rectangles lie inside each other, so each is
    made from the one before with a few more columns and rows, from the narrowest and tallest on."""
    (width, height), *wider = _round_steps(k)[::-1]
    across = step(img, np.ones((1, width), np.uint8))
    out = across
    for w, h in wider:
        across = step(across, np.ones((1, w - width + 1), np.uint8))
        out = join(step(out, np.ones((height - h + 1, 1), np.uint8)), across)
        width, height = w, h
    return step(out, np.ones((height, 1), np.uint8))


def round_morphology(img: np.ndarray, op: int, k: int) -> np.ndarray:
    """cv2.morphologyEx(img, op, <k x k ellipse>) for op MORPH_OPEN or MORPH_CLOSE and an odd k, the same to the
    pixel. OpenCV visits every pixel of the ellipse, which takes a second on a phone when it is large."""
    if k < 9:
        return cv2.morphologyEx(img, op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    steps = [(cv2.erode, cv2.min), (cv2.dilate, cv2.max)]
    for step, join in steps if op == cv2.MORPH_OPEN else steps[::-1]:
        img = _round_step(img, k, step, join)
    return img
