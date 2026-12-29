"""Frames, rules and bent paper: what keeps the lines of a whole page from being told apart."""
import cv2
import numpy as np

from aksara_ocr import layout, pipeline


def page(lines=16, w=900, h=1200, bend=0.0):
    """Rows of letter-like boxes; bend: how far the lines drop towards the left side, in pixels."""
    img = np.full((h, w), 240, np.uint8)
    for i in range(lines):
        for x in range(130, w - 130, 34):
            y = 100 + i * 64 + int(bend * (1 - x / w) ** 3)
            cv2.rectangle(img, (x, y), (x + 20, y + 28), 20, 5)
    return img


def spans(img):
    return pipeline.clean_page(img, "auto", pipeline.DEFAULT_PREP)[1]


def framed(gap=None):
    img = page()
    if gap is None:
        cv2.rectangle(img, (60, 40), (840, 1160), 20, 4)
        return img
    for x in range(60, 841, gap):
        cv2.circle(img, (x, 40), 6, 20, -1)
        cv2.circle(img, (x, 1160), 6, 20, -1)
    for y in range(40, 1161, gap):
        cv2.circle(img, (60, y), 6, 20, -1)
        cv2.circle(img, (840, y), 6, 20, -1)
    return img


def test_frames_are_removed_and_the_text_stays():
    plain = pipeline.clear_rules(page())
    broken = framed(18)
    broken[30:50, 300:360] = 240  # faded motifs
    for img in (framed(), framed(18), broken):
        out = pipeline.clear_rules(img)
        assert np.array_equal(out[80:1130, 100:800], plain[80:1130, 100:800])
        assert (out[:, 52:69] > 128).all() and (out[1150:1170] > 128).all()
        assert len(spans(img)) == 16


def test_a_ring_without_text_is_a_letter():
    img = np.full((400, 400), 240, np.uint8)
    cv2.circle(img, (200, 200), 150, 20, 14)  # a zero
    assert np.array_equal(pipeline.clear_rules(img), img)
    assert layout.frame(page() < 128) is None


def test_an_upright_rule_is_removed():
    img = page()
    img[:, 820:840] = 10  # the fold of a book, with a strip of paper beside it
    assert (pipeline.clear_rules(img)[:, 815:845] > 200).all()
    assert len(spans(img)) == 16
    assert layout.upright_rules(page() < 128, 33) is None


def test_bent_lines_are_made_straight():
    img = page(bend=90)
    level, down = pipeline.unbend(img)
    assert down is not None and len(spans(img)) == 16
    rows = np.flatnonzero((level < 128).any(axis=1))
    assert (np.diff(rows) > 15).sum() == 15  # empty rows between all lines
    assert pipeline.unbend(page())[1] is None


def test_points_of_a_bent_page_go_back():
    img = page(bend=90)
    level, down = pipeline.unbend(img)
    ys, xs = np.nonzero(level < 60)
    back = np.rint(ys + down[ys, xs]).astype(int)
    keep = back < img.shape[0]
    assert (img[back[keep], xs[keep]] < 200).mean() > 0.97


def test_dust_does_not_count_as_letters():
    img = page()
    rng = np.random.default_rng(1)
    img[rng.integers(0, 1200, 1500), rng.integers(0, 900, 1500)] = 20
    assert 25 <= layout.letter_height(img < 128) <= 40
    assert pipeline.body_height(img < 128) >= 25
