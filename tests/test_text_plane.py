"""Text photographed from the side, with no edge of the paper in the picture."""
import cv2
import numpy as np
import pytest

from aksara_ocr import pipeline


def text(lines=1, w=1100):
    img = np.full((160 + 110 * lines, w), 235, np.uint8)
    for i in range(lines):
        for x in range(120, w - 140, 46):
            cv2.rectangle(img, (x, 100 + 110 * i), (x + 28, 140 + 110 * i), 25, 6)
    return img


def from_the_side(img, small=0.55, left=True):
    """The paper turned away on one side, where everything is `small` times as large."""
    h, w = img.shape
    d = h * (1 - small) / 2
    to = [[0, d], [w * 0.8, 0], [w * 0.8, h], [0, h - d]] if left else [[0, 0], [w * 0.8, d], [w * 0.8, h - d], [0, h]]
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), np.float32(to))
    return cv2.warpPerspective(img, m, (int(w * 0.8), h), borderValue=235), m


def heights(img):
    _, _, st, _ = cv2.connectedComponentsWithStats((img < 128).astype(np.uint8))
    st = st[1:][st[1:, 3] > 10]
    return st[np.argsort(st[:, 0]), 3]


@pytest.mark.parametrize("lines", [1, 4])
@pytest.mark.parametrize("left", [True, False])
def test_letters_become_equally_large(lines, left):
    img, _ = from_the_side(text(lines), left=left)
    before = heights(img)
    assert before.max() > 1.4 * before.min()
    flat, _ = pipeline.lay_text_flat(img, pipeline.text_plane(img))
    after = heights(flat)
    assert len(after) == len(before) and after.max() < 1.25 * after.min()


def test_places_go_back_to_the_photo():
    img, m = from_the_side(text())
    plane = pipeline.text_plane(img)
    flat, back = pipeline.lay_text_flat(img, plane)
    ys, xs = np.nonzero(flat < 100)
    points = back @ np.stack([xs[::50], ys[::50], np.ones(len(xs[::50]))])
    x, y = np.rint(points[:2] / points[2]).astype(int)
    assert np.median(img[np.clip(y, 0, img.shape[0] - 1), np.clip(x, 0, img.shape[1] - 1)]) < 100


def test_flat_text_is_left_alone():
    assert pipeline.text_plane(text()) is None and pipeline.text_plane(text(5)) is None
    assert pipeline.text_plane(np.full((300, 400), 240, np.uint8)) is None
    turned = cv2.warpAffine(text(3), cv2.getRotationMatrix2D((550, 240), 5, 1), (1100, 490), borderValue=235)
    assert pipeline.text_plane(turned) is None
