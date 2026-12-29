"""Whole pages: every line is found once."""
import cv2
import numpy as np

from aksara_ocr import pipeline


def test_bands_of_many_lines_do_not_reach_into_each_other():
    line = np.full((36, 900), 240, np.uint8)
    for x in range(130, 770, 34):
        cv2.rectangle(line, (x, 3), (x + 20, 31), 20, 5)
    img = np.full((1060, 900), 240, np.uint8)
    for top, count in ((40, 5), (330, 16)):  # two blocks of tight lines, a clear gap between them
        for i in range(count):
            y = top + i * 42
            img[y:y + 36] = line
            for x in range(130 + 34 * (i % 2), 770, 68):  # marks that touch the next line
                img[y + 30:y + 44, x:x + 20] = 20
    first, second = pipeline.split_at_gaps(img, [(0, 1060)])
    assert first[1] <= 330 and second[0] >= 40 + 5 * 42


def test_a_short_line_does_not_stop_the_block_from_being_cut():
    img = np.full((1000, 900), 240, np.uint8)
    for i in range(14):
        end = 230 if i == 6 else 800  # one short line in the middle
        for x in range(100, end, 34):
            cv2.rectangle(img, (x, 40 + i * 60), (x + 20, 40 + i * 60 + 28), 20, 5)
        if i < 13:
            cv2.line(img, (110 + 34 * (i % 3), 68 + i * 60), (110 + 34 * (i % 3), 100 + i * 60), 20, 5)  # joins two lines
    assert len(pipeline.find_lines(img, "auto")) == 14
