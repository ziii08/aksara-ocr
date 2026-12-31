"""Photos of a page at a slight angle: the table along the sides, the turn, and marks away from their letters."""
import cv2
import numpy as np
import pytest

from aksara_ocr import pipeline


def page(lines=5, w=900, h=700):
    """Rows of letter-like boxes on paper."""
    img = np.full((h, w), 230, np.uint8)
    for i in range(lines):
        for x in range(120, w - 160, 45):
            cv2.rectangle(img, (x, 110 + i * 105), (x + 26, 148 + i * 105), 30, 6)
    return img


def photo(img, angle, margin=60):
    h, w = img.shape
    big = cv2.copyMakeBorder(img, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=15)
    m = cv2.getRotationMatrix2D((big.shape[1] / 2, big.shape[0] / 2), -angle, 1.0)
    return cv2.warpAffine(big, m, big.shape[::-1], flags=cv2.INTER_CUBIC, borderValue=15)


@pytest.mark.parametrize("angle", [-4, -2, 0, 2, 4])
def test_lines_of_a_tilted_page_stay_apart(angle):
    (level, *_), spans, _, back = pipeline.clean_page(photo(page(), angle), "auto", pipeline.DEFAULT_PREP)
    # a corner of the table may be left as a strip at the top or bottom; the models drop it
    text = [(a, b) for a, b, _, _ in spans if a > 0 and b < level.shape[0]]
    assert len(text) == 5 and all(b - a < 80 for a, b in text)
    assert (back is None) == (angle == 0)


def test_tilt_is_measured_and_points_go_back():
    img = photo(page(), 3)
    (level, fx, fy, _), spans, _, back = pipeline.clean_page(img, "auto", pipeline.DEFAULT_PREP)
    assert abs(pipeline.page_tilt(pipeline.prepare(img, pipeline.DEFAULT_PREP)[0][0]) - 3) <= 0.5
    middle = (spans[2][0] + spans[2][1]) / 2  # the third of five lines runs through the middle of the page
    x, y = back @ (level.shape[1] / 2, middle, 1.0)
    want = pipeline.clean_page(photo(page(), 0), "auto", pipeline.DEFAULT_PREP)
    assert abs(y + fy - (sum(want[1][2][:2]) / 2 + want[0][2])) < 12


def test_level_or_small_images_are_not_turned():
    assert pipeline.page_tilt(page()) == 0
    assert pipeline.page_tilt(photo(page(), 3)[:150]) == 0


def test_wedge_is_removed_and_text_at_the_side_stays():
    img = page()
    cv2.fillPoly(img, [np.array([[0, 0], [40, 0], [5, 699], [0, 699]])], 0)
    out = pipeline.clear_wedges(img)
    assert out[:, :30].min() == 255 or out[350, 5] == 255
    assert np.array_equal(out[:, 100:], img[:, 100:])
    side = page()
    side[110:148, 0:20] = 0  # one letter at the edge
    assert np.array_equal(pipeline.clear_wedges(side), side)


def test_marks_go_to_the_nearest_letters():
    img = np.full((300, 600), 255, np.uint8)
    for x in range(40, 560, 50):
        cv2.rectangle(img, (x, 60), (x + 28, 108), 0, 6)
        cv2.rectangle(img, (x, 160), (x + 28, 208), 0, 6)
    for x in (90, 240, 390):  # marks of the second line
        cv2.rectangle(img, (x + 8, 138), (x + 20, 148), 0, -1)
    (_, upper), (lower, _) = pipeline.settle_marks(img, [(50, 154), (152, 220)])
    assert upper <= 138 and lower <= 138


def test_small_light_line_is_not_taken_for_marks():
    img = np.full((400, 1200), 255, np.uint8)
    for x in range(40, 1100, 50):
        cv2.rectangle(img, (x, 230), (x + 30, 300), 0, 8)
        cv2.rectangle(img, (x + 8, 205), (x + 20, 213), 0, -1)  # marks of this line
    for x in range(40, 400, 30):  # a caption in small thin letters above it
        cv2.rectangle(img, (x, 40), (x + 16, 80), 0, 2)
    spans = pipeline.split_at_gaps(img, [(30, 310)])
    assert len(spans) == 2 and spans[0][1] < 150 and 150 < spans[1][0] <= 205
