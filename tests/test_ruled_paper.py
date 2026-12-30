"""Photos of notebooks: the printed lines fill the gaps between the lines of text."""
import cv2
import numpy as np

from aksara_ocr import pipeline

PITCH = 60


def sheet(slope: float = 0.0, lines: int = 14, pitch: int = PITCH, uneven: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """A page with thin lines, and the same page with rows of thick strokes on it. The lines spread like a fan."""
    img = np.full((1000, 900), 225, np.uint8)
    for k in range(lines):
        y = 70 + k * pitch + (17 * (k % 3) if uneven else 0)
        s = slope * (k - lines / 2) / lines
        cv2.line(img, (20, int(y - 430 * s)), (880, int(y + 430 * s)), 150, 2)
    written = img.copy()
    for y in range(100, 900, 2 * PITCH):
        for x in range(120, 780, 40):
            cv2.rectangle(written, (x, y), (x + 8, y + 45), 40, -1)
    return img, written


def test_the_lines_go_and_the_letters_stay():
    empty, written = sheet()
    cleaned, ruled = pipeline.clear_ruling(empty)
    assert ruled is not None and cleaned[:, 40:860].min() > 200
    assert abs(ruled[1] - PITCH) < 3
    cleaned, _ = pipeline.clear_ruling(written)
    strokes = written == 40
    assert (cleaned[strokes] < 60).mean() > 0.99


def test_lines_that_spread_are_made_level():
    empty, _ = sheet(slope=0.12)
    _, ruled = pipeline.clear_ruling(empty)
    assert ruled is not None
    level = pipeline.layout.shifted(empty, ruled[0], 225)
    dark = np.where((level[:, 100:800] < 190).mean(axis=1) > 0.6)[0]
    assert len(np.split(dark, np.where(np.diff(dark) > 5)[0] + 1)) >= 12  # nearly every line lies in rows of its own


def test_few_or_uneven_lines_are_no_ruled_paper():
    for page in (sheet(lines=4)[0], sheet(lines=9, pitch=95, uneven=True)[0], np.full((900, 900), 230, np.uint8)):
        out, ruled = pipeline.clear_ruling(page)
        assert ruled is None and out is page


def test_a_dark_binding_goes_but_not_a_small_blot():
    page = np.full((800, 600), 240, np.uint8)
    page[50:700, 540:580] = 20
    page[300:325, 200:225] = 20
    out = pipeline.level_ruled(page, np.zeros(page.shape, np.float32), PITCH)
    assert out[100:650, 545:575].min() == 255 and out[305:320, 205:220].max() < 60
