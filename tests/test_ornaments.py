"""Printed page borders are removed, everything that is text stays."""
import cv2
import numpy as np

from aksara_ocr.pipeline import clear_ornaments

H, W = 110, 700


def text_line(img, y=40, body=26, x0=90, x1=600):
    for x in range(x0, x1, 34):  # letter-like shapes
        cv2.rectangle(img, (x, y), (x + 20, y + body), 0, 4)
        cv2.line(img, (x + 20, y + body), (x + 14, y + body + 14), 0, 4)


def border(img, x, pitch=18):
    for y in range(-4, img.shape[0], pitch):
        cv2.ellipse(img, (x + 5, y), (3, 7), 20, 0, 360, 0, -1)
        cv2.ellipse(img, (x + 16, y), (3, 7), -20, 0, 360, 0, -1)


def page(h=H):
    return np.full((h, W), 255, np.uint8)


def test_border_on_both_sides_is_removed():
    clean = page()
    text_line(clean)
    img = clean.copy()
    border(img, 5)
    border(img, W - 40)
    assert (clear_ornaments(img) == clean).all()


def test_light_text_on_dark():
    clean = page()
    text_line(clean)
    img = clean.copy()
    border(img, 5)
    assert (clear_ornaments(255 - img) == 255 - clean).all()


def test_line_without_border_is_unchanged():
    img = page()
    text_line(img)
    assert clear_ornaments(img) is img


def test_list_numbers_stay():
    img = page(6 * 60)
    for i in range(6):
        text_line(img, y=10 + 60 * i)
        cv2.rectangle(img, (10, 10 + 60 * i), (26, 36 + 60 * i), 0, 4)
    assert clear_ornaments(img) is img


def test_rule_and_dark_edge_stay():
    for width in (3, 16):
        img = page()
        text_line(img)
        img[:, 10:10 + width] = 0
        assert clear_ornaments(img) is img
