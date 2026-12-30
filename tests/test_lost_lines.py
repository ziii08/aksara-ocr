"""Lines that the page pipeline used to lose: unsure lines next to good ones, stencil letters."""
import numpy as np

from aksara_ocr import pipeline


def line(conf: float, height: int) -> dict:
    return {"conf": conf, "box": [0, 0, 500, height]}


def test_only_thin_unsure_lines_are_noise():
    lines = [line(0.9, 100), line(0.4, 95), line(0.4, 30), line(0.6, 30)]
    assert pipeline.noise_lines(lines) == [False, False, True, False]


def test_nothing_is_noise_without_a_good_line():
    assert pipeline.noise_lines([line(0.3, 100), line(0.3, 20)]) == [False, False]


def stencil_letters(gap: int) -> np.ndarray:
    """Ten letters 40 px tall made of 8 px strokes, cut across the middle."""
    mask = np.zeros((60, 400), np.uint8)
    for x in range(10, 400, 39):
        mask[10:50, x:x + 8] = 1
        mask[10:50, x + 18:x + 26] = 1
        mask[10:18, x:x + 26] = 1
    mask[30:30 + gap] = 0
    return mask


def test_a_cut_through_the_strokes_does_not_halve_the_letters():
    assert pipeline.body_height(stencil_letters(0)) == 40
    assert pipeline.body_height(stencil_letters(2)) == 40


def test_a_wide_gap_stays_a_gap():
    assert pipeline.body_height(stencil_letters(12)) < 25


def test_a_doubtful_line_is_dropped_only_beside_sure_aksara():
    def read(p, conf):
        return {"_p": p, "conf": conf}
    sure = [read(0.99, 0.95), read(0.95, 0.9)]
    latin, number, unsure = read(0.44, 0.57), read(0.3, 0.95), read(0.8, 0.5)
    assert pipeline.doubtful_lines([*sure, latin, number, unsure]) == [False, False, True, False, False]
    assert not any(pipeline.doubtful_lines([sure[0], latin, number, unsure]))


def test_other_directions_are_not_tried_once_two_lines_are_sure():
    def read(aksara, conf):
        return {"aksara": aksara, "conf": conf, "text": "ꦏꦤ"}
    sure, poor = [read(0.99, 0.92), read(0.95, 0.88)], [read(0.8, 0.5)] * 6
    assert not pipeline.unsure({"conf": 0.6, "lines": sure + poor})
    assert pipeline.unsure({"conf": 0.6, "lines": sure[:1] + poor})
    assert pipeline.unsure({"conf": 0.73, "lines": [read(0.97, 0.74), read(0.93, 0.73)]})  # as read upside down
