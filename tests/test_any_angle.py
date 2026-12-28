"""Text at any angle: the direction is found, the page is turned, and boxes point back to the photo."""
import json

import cv2
import numpy as np
import pytest
from test_tilted_page import photo

from aksara_ocr import pipeline
from tools import export_corrections


def page():
    """Rows of boxes of different widths, as in text: no columns."""
    img, rng = np.full((700, 900), 230, np.uint8), np.random.default_rng(1)
    for i in range(5):
        x = 120
        while x < 740:
            w = int(rng.integers(14, 40))
            cv2.rectangle(img, (x, 110 + i * 105), (x + w, 148 + i * 105), 90, 6)
            x += w + int(rng.integers(14, 30))
    return img


@pytest.mark.parametrize("angle", [-80, -40, -15, 10, 25, 60, 90])
def test_direction(angle):
    img = photo(page(), angle, margin=500)
    got = pipeline.text_direction(pipeline._ink_points(img), max(img.shape))
    assert abs((got - angle + 90) % 180 - 90) <= 2


@pytest.mark.parametrize("img", [page(), photo(page(), 3), np.full((400, 400), 200, np.uint8)])
def test_level_or_empty_pages_have_no_direction(img):
    points = pipeline._ink_points(img)
    assert points is None or pipeline.text_direction(points, max(img.shape)) == 0


def fake_reader(doubt: float):
    """Stands in for the models: reads the page when its marker is at the top left, and else gives a doubtful letter."""
    def read(gray, *_):
        spot = np.argwhere(gray < 5)  # the marker drawn over the first letter
        ok = len(spot) and spot[:, 0].mean() < gray.shape[0] / 2 and spot[:, 1].mean() < gray.shape[1] / 2
        cy, cx = spot.mean(0) if len(spot) else (0, 0)
        box = [float(cx - 10), float(cy - 5), 20.0, 10.0]
        text, conf = ("ᮃᮃᮃᮃᮃᮃ", 0.99) if ok else ("ᮃ", doubt)
        return {"script": "sunda", "text": text, "conf": conf, "turn": 0.0,
                "lines": [{"text": text, "conf": conf, "box": box, "chunks": []}]}
    return read


@pytest.mark.parametrize("angle", [-40, 60, -90, 90, 180])
def test_boxes_point_back_to_the_photo(monkeypatch, angle):
    img = cv2.copyMakeBorder(page(), 300, 300, 300, 300, cv2.BORDER_CONSTANT, value=230)
    cv2.rectangle(img, (420, 410), (446, 448), 0, -1)
    m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), -angle, 1.0)
    img = cv2.warpAffine(img, m, img.shape[::-1], borderValue=230)
    monkeypatch.setattr(pipeline, "read_page", fake_reader(0.8))
    monkeypatch.setattr("aksara_ocr.models.available_sets_map", lambda: {"x": ["sunda"]})
    monkeypatch.setattr("aksara_ocr.models.default_set", lambda: "x")
    res = pipeline.ocr_image(img)
    assert len(res["text"]) == 6
    assert abs((res["turn"] - angle + 180) % 360 - 180) <= 2
    x, y, w, h = res["lines"][0]["box"]
    want = m @ (433, 429, 1)
    assert np.hypot(x + w / 2 - want[0], y + h / 2 - want[1]) < 6
    json.dumps(res)


def test_paper_in_the_shade_is_not_cut_off():
    img = page().astype(np.float32) * np.linspace(0.55, 1, 900)
    big = cv2.copyMakeBorder(img.astype(np.uint8), 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=12)
    crop, x, y = pipeline.focus_content(big)
    assert x < 70 and crop.shape[1] > 840
    lit = cv2.copyMakeBorder(page(), 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=12)  # the table is still cut away
    crop, x, y = pipeline.focus_content(lit)
    assert 185 < x < 215 and 880 < crop.shape[1] < 920


def test_export_cuts_a_turned_line_level():
    img = np.full((600, 600), 255, np.uint8)
    cv2.rectangle(img, (150, 280), (450, 320), 0, -1)
    m = cv2.getRotationMatrix2D((300, 300), -30, 1.0)
    out = export_corrections.crop(cv2.warpAffine(img, m, (600, 600), borderValue=255), [150, 280, 300, 40], turn=30)
    assert out.shape == (56, 316)
    assert out[14:42, 14:302].max() < 60 and out[:4].min() > 200
