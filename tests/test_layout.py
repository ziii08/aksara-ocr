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
    return [s[:2] for s in pipeline.clean_page(img, "auto", pipeline.DEFAULT_PREP)[1]]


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
    assert layout.frame((page() < 128).astype(np.uint8)) is None


def test_an_upright_rule_is_removed():
    img = page()
    img[:, 820:840] = 10  # the fold of a book, with a strip of paper beside it
    assert (pipeline.clear_rules(img)[:, 815:845] > 200).all()
    assert len(spans(img)) == 16
    assert layout.upright_rules((page() < 128).astype(np.uint8), 33) is None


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
    assert 25 <= pipeline._letter_height(img) <= 40
    assert pipeline.body_height(img < 128) >= 25


def test_a_picture_beside_the_text_is_removed_as_a_whole():
    img = page()
    img[300:900, 100:420] = 240
    want = img.copy()
    for k in range(5):  # a figure of upright strokes and what hangs on them
        cv2.line(img, (140 + 50 * k, 380), (140 + 50 * k, 800), 20, 14)
    cv2.line(img, (120, 420), (380, 360), 20, 6)
    cv2.line(img, (120, 700), (380, 760), 20, 6)
    out = pipeline.clear_rules(img)
    assert (out[320:880, 110:400] > 200).all()
    assert np.array_equal(out[:, 430:] < 128, want[:, 430:] < 128)
    assert len(spans(img)) == 16


def test_a_letter_close_to_the_frame_stays():
    img = cv2.resize(page(), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    body = pipeline._letter_height(img)
    cv2.rectangle(img, (120, 60), (1800, 2300), 20, 4)
    x, y = 128, 1000  # a pixel or two from the line: one shape with it in the small copy
    cv2.rectangle(img, (x, y), (x + 40, y + 56), 20, 8)
    out = pipeline.clear_rules(img)
    assert body > 20 and (out[100:900, 118:123] > 200).all()
    assert (out[y:y + 56, x:x + 40] < 128).sum() > 0.8 * (img[y:y + 56, x:x + 40] < 128).sum()
