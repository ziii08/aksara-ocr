"""A photo of one word in large letters, with a mouse pointer or a speck beside it."""
import cv2
import numpy as np
import pytest

from aksara_ocr import pipeline


def word(marks=False, tail=True):
    """Four letters of 200 pixels, the last with a long tail below, on 1300 x 900."""
    img = np.full((900, 1300), 240, np.uint8)
    for x in range(150, 951, 260):
        cv2.rectangle(img, (x, 250), (x + 170, 450), 20, 30)
    if tail:
        cv2.line(img, (1120, 250), (1120, 760), 20, 30)
    if marks:
        for x in (200, 720):
            cv2.circle(img, (x, 190), 26, 20, -1)
    cv2.circle(img, (400, 840), 8, 60, -1)
    return img


def test_letters_are_measured_not_the_speck():
    assert 180 <= pipeline._letter_height(word()) <= 560


def test_long_strokes_are_no_rules():
    img = word()
    cleaned = pipeline.clear_rules(img)
    assert (cleaned[img < 50] < 50).all()


@pytest.mark.parametrize("speck", [True, False])
def test_marks_stay_with_their_letters(speck):
    img = word(marks=True, tail=False)
    if not speck:
        img[800:] = 240
    spans = pipeline.find_lines(img, "auto")
    assert len([s for s in spans if s[0] < 450]) == 1
    assert spans[0][0] <= 164 and spans[0][1] >= 460


def test_a_line_of_small_letters_is_no_row_of_marks():
    img = word(tail=False)
    for x in range(150, 1100, 60):
        cv2.rectangle(img, (x, 170), (x + 36, 208), 20, 8)
    assert len([s for s in pipeline.find_lines(img, "auto") if s[0] < 450]) == 2


def test_a_tall_picture_is_tried_sideways_first():
    points = pipeline._ink_points(np.rot90(word()).copy())
    likely, guesses, tall = pipeline._turns(points, 0.0)
    assert not likely and tall and guesses == [90.0, -90.0, 180.0]
    assert pipeline._turns(points, 88.0)[1] == [180.0]  # both sideways angles are known already


def test_short_and_sure_beats_long_and_unsure():
    right = {"lines": [{"text": "ꦏꦥꦫ", "conf": 1.0}]}
    wrong = {"lines": [{"text": "ᮄᮝᮠᮕᮓᮝᮕ", "conf": 0.8}]}
    assert pipeline._amount_read(right) > pipeline._amount_read(wrong)
