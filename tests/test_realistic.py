"""Damaged training lines: small and blurred ones are kept as long as their letters can still be told apart."""
import random

import cv2
import numpy as np
import pytest

pytest.importorskip("PIL")
from training import realistic  # noqa: E402


def ink(height: int = 72) -> np.ndarray:
    """0..1, pairs of strokes with a gap between them that is as wide as a stroke."""
    x = np.zeros((height, height * 8), np.float32)
    step = height // 12
    for left in range(height // 2, height * 7, height):
        for k in (0, 2):
            x[step: -step, left + k * step: left + (k + 1) * step] = 1
    return x


def photo(x: np.ndarray, blur: float = 0) -> np.ndarray:
    g = 220 - 170 * x
    return (cv2.GaussianBlur(g, (0, 0), blur) if blur else g).astype(np.uint8)


def test_letters_that_ran_together_are_not_legible():
    x = ink()
    assert realistic._legible(photo(x), x) > 0.9
    assert realistic._legible(photo(x, 2), x) > realistic.LEGIBLE
    assert realistic._legible(photo(x, 9), x) < realistic.LEGIBLE
    dots = np.zeros_like(x)
    dots[28:36, 100:108] = 1  # no gaps that could close
    assert realistic._legible(photo(dots), dots) > 0.9
    assert realistic._legible(np.full(x.shape, 220, np.uint8), x) == 0


@pytest.mark.parametrize("knob", ["SMALL_RATIO", "BLUR_RATIO"])
def test_small_and_blurred_lines_reach_the_model(monkeypatch, knob):
    monkeypatch.setattr(realistic, "SMALL_RATIO", 0.0)
    monkeypatch.setattr(realistic, "BLUR_RATIO", 0.0)
    monkeypatch.setattr(realistic, knob, 1.0)
    random.seed(1)
    np.random.seed(1)
    seen, legible = [], realistic._legible
    monkeypatch.setattr(realistic, "_legible", lambda line, x: seen.append((line.shape[0], legible(line, x))) or seen[-1][1])
    x = ink(128)
    for _ in range(40):
        assert realistic._capture(x, old=False).shape == (realistic.CANVAS_H, realistic.CANVAS_W)
    assert sum(score >= realistic.LEGIBLE for _, score in seen) > 12
    if knob == "SMALL_RATIO":
        assert all(height <= 30 for height, _ in seen)
