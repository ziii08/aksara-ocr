"""A sheet of paper or a screen somewhere in a darker photo: found by its corners and laid flat."""
import cv2
import numpy as np
import pytest

from aksara_ocr import pipeline

PAPER = np.array([[0, 0], [900, 0], [900, 700], [0, 700]], np.float32)


def page():
    """Rows of boxes of different widths; the last row almost touches the lower edge."""
    img, rng = np.full((700, 900), 200, np.uint8), np.random.default_rng(1)
    for i in range(6):
        x = 60
        while x < 800:
            w = int(rng.integers(14, 40))
            cv2.rectangle(img, (x, 70 + i * 115), (x + w, 108 + i * 115), 50, 6)
            x += w + int(rng.integers(14, 30))
    return img


def photo(corners, size=(1200, 1600)):
    m = cv2.getPerspectiveTransform(PAPER, np.array(corners, np.float32))
    return cv2.warpPerspective(page(), m, size, flags=cv2.INTER_AREA, borderValue=20)


@pytest.mark.parametrize("corners", [
    [[400, 600], [760, 600], [760, 880], [400, 880]],
    [[380, 560], [800, 620], [740, 930], [360, 880]],  # turned and seen from the side, about a tenth of the photo
    [[100, 300], [1100, 420], [1040, 1300], [60, 1200]],
])
def test_corners(corners):
    got = pipeline.find_page(photo(corners))
    assert got is not None and np.abs(got - np.array(corners)).max() < 8


def test_laid_flat_and_back():
    corners = [[380, 560], [800, 620], [740, 930], [360, 880]]
    img = photo(corners)
    flat, back = pipeline.lay_flat(img, np.array(corners, np.float32))
    ink = flat < 125
    rows = ink.mean(axis=1) > 0.1
    assert np.count_nonzero(np.diff(rows.astype(int)) == 1) >= 6  # the rows are level and apart
    for x, y in ((0, 0), (flat.shape[1], flat.shape[0])):
        p = back @ (x, y, 1.0)
        assert min(np.hypot(*(p[:2] / p[2] - c)) for c in corners) < 1


@pytest.mark.parametrize("img", [
    page(),  # bright all over
    np.full((900, 900), 20, np.uint8),
    photo([[300, 500], [900, 500], [600, 1100], [599, 1101]]),  # a triangle
    photo([[-500, 200], [1900, 300], [1800, 1400], [-400, 1300]]),  # only a part of the page is in the photo
    cv2.warpPerspective(np.full((700, 900), 200, np.uint8), cv2.getPerspectiveTransform(
        PAPER, np.float32([[400, 600], [760, 600], [760, 880], [400, 880]])), (1200, 1600), borderValue=20),  # no ink
])
def test_not_a_page(img):
    assert pipeline.find_page(img) is None


def test_boxes_of_a_page_go_back_to_the_photo():
    back = np.linalg.inv(cv2.getPerspectiveTransform(np.float32([[100, 100], [300, 100], [300, 300], [100, 300]]),
                                                     np.float32([[0, 0], [100, 0], [100, 100], [0, 100]])))
    res = {"turn": 0.0, "lines": [{"text": "ᮃ", "box": [10, 20, 40, 10], "chunks": [{"box": [10, 20, 40, 10]}]}]}
    pipeline._from_page(res, back)
    assert np.allclose(res["lines"][0]["box"], [120, 140, 80, 20]) and abs(res["turn"]) < 1e-6
    assert np.allclose(res["lines"][0]["chunks"][0]["box"], [120, 140, 80, 20])


def test_text_outside_the_page():
    corners = np.float32([[400, 600], [760, 600], [760, 880], [400, 880]])
    img = photo(corners)
    assert not pipeline.text_outside(img, corners)
    for i in range(6):
        for x in range(100, 1100, 40):
            cv2.rectangle(img, (x, 1000 + 80 * i), (x + 20, 1030 + 80 * i), 230, 5)
    assert pipeline.text_outside(img, corners)


def test_rim_of_a_flat_page_is_paper():
    """Half of the outermost pixels came from the table; as ink they made the box of a line start there."""
    corners = np.float32([[330, 270], [1120, 435], [975, 1090], [165, 890]])
    flat, _ = pipeline.lay_flat(cv2.GaussianBlur(photo(corners), (0, 0), 0.8), corners)
    rim = np.concatenate([flat[:, 0], flat[:, -1], flat[0], flat[-1]])
    assert rim.min() > 160
