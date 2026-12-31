"""Text in columns is read one column after the other; everything else stays one block."""
import cv2
import numpy as np
import pytest

from aksara_ocr import pipeline


def page(rows, w=1200, h=700):
    """rows: (top, [(left, right), ...]) of letter-like boxes."""
    img = np.full((h, w), 240, np.uint8)
    for y, parts in rows:
        for left, right in parts:
            for x in range(left, right - 20, 34):
                cv2.rectangle(img, (x, y), (x + 20, y + 28), 20, 5)
    return img


def blocks(img):
    """(left, right) of every line that is read, top to bottom within a column."""
    return [(a, b) for _, _, a, b in pipeline.find_blocks(img, "auto")]


def tops(img):
    return [y for y, _, _, _ in pipeline.find_blocks(img, "auto")]


ROWS = range(100, 500, 90)


def test_the_left_column_is_read_first():
    img = page([(y, [(60, 530), (660, 1130)]) for y in ROWS])
    lines = pipeline.find_blocks(img, "auto")
    assert len(lines) == 2 * len(ROWS)
    left, right = lines[:len(ROWS)], lines[len(ROWS):]
    assert all(b <= 660 for _, _, _, b in left) and all(a >= 520 for _, _, a, _ in right)
    assert [y for y, *_ in left] == sorted(y for y, *_ in left) and [y for y, *_ in right] == sorted(y for y, *_ in right)


def test_a_heading_over_both_columns_comes_first():
    img = page([(60, [(250, 950)])] + [(y, [(60, 530), (660, 1130)]) for y in range(190, 560, 90)])
    lines = pipeline.find_blocks(img, "auto")
    assert lines[0][2:] == (0, 1200) and lines[0][0] < 100
    assert [b <= 660 for _, _, _, b in lines[1:]] == [True] * 5 + [False] * 5


@pytest.mark.parametrize("rows", [
    [(y, [(60, 1130)]) for y in ROWS],                                              # ordinary lines
    [(y, [(60, 100), (190, 1130)]) for y in ROWS],                                  # numbers before the lines
    [(y, [(x, x + 45) for x in range(80, 1100, 200)]) for y in ROWS],               # a chart of letters
    [(y, [(60, 240), (400, 580), (740, 920)]) for y in ROWS],                       # a table, read across
    [(100, [(60, 530), (660, 1130)])],                                              # one line with a wide space
    [(y, [(60, 560 - 40 * (i % 2)), (610, 1130)]) for i, y in enumerate(ROWS[:2])],  # word spaces above each other
])
def test_other_layouts_stay_whole(rows):
    img = page(rows)
    assert set(blocks(img)) == {(0, 1200)} and tops(img) == sorted(tops(img))


def test_a_model_gets_only_the_letters_of_its_column():
    img = page([(y, [(60, 530), (660, 1130)]) for y in ROWS])
    cleaned = pipeline.clean_page(img, "auto", pipeline.DEFAULT_PREP)
    widths = [np.ptp(np.flatnonzero((line < 128).any(axis=0))) for line, _ in pipeline.page_lines(cleaned, "auto", 512)]
    assert len(widths) == 2 * len(ROWS) and max(widths) < 500
