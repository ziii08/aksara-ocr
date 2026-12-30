import random

import pytest

pytest.importorskip("fontTools")
pytest.importorskip("PIL")
pytest.importorskip("scipy")
import numpy as np  # noqa: E402

from training import generate_sequence  # noqa: E402
from training.generate_sequence import font_pasangan_distinct, fonts_covering, real_copies  # noqa: E402


def test_real_copies_caps_long_books():
    rows = [{"file": f"big/{i}.png"} for i in range(1000)] + [{"file": f"small/{i}.png"} for i in range(100)]
    copies = real_copies(rows, repeat=2, cap=250, rnd=random.Random(0))
    big, small = sum(copies[:1000]), sum(copies[1000:])
    assert small == 200                      # under the cap: every line twice
    assert abs(big - 500) < 60               # over the cap: about cap * repeat in total
    assert set(copies[:1000]) <= {0, 1}      # spread over all lines of the book
    assert real_copies(rows, 2, 0, random.Random(0)) == [2] * len(rows)   # cap 0 = off


def _font(path, shapes):
    """A font whose letters are rectangles of the given size; every other character is .notdef."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    def box(width, height):
        pen = TTGlyphPen(None)
        pen.moveTo((50, 0))
        for point in ((50, height), (50 + width, height), (50 + width, 0)):
            pen.lineTo(point)
        pen.closePath()
        return pen.glyph()

    names = {ch: f"u{ord(ch):04X}" for ch in shapes}
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", *names.values()])
    fb.setupCharacterMap({ord(ch): name for ch, name in names.items()})
    fb.setupGlyf({".notdef": box(500, 700), **{names[ch]: box(*size) for ch, size in shapes.items()}})
    fb.setupHorizontalMetrics({name: (900, 50) for name in [".notdef", *names.values()]})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": path.stem, "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    fb.save(path)
    return path


def test_fonts_that_draw_boxes_are_rejected(tmp_path):
    ka, na, ma, sa, ha = "ꦏꦤꦩꦱꦲ"
    shapes = {ka: (300, 600), na: (700, 90), ma: (420, 300), sa: (150, 640), ha: (600, 200)}
    good = _font(tmp_path / "good.ttf", shapes)
    boxes = _font(tmp_path / "boxes.ttf", {**shapes, ka: (500, 700)})
    same = _font(tmp_path / "same.ttf", {**dict.fromkeys(shapes, (300, 600)), na: (700, 90)})
    fonts = [good, boxes, same]
    assert fonts_covering(ka, fonts) == [good]           # .notdef box, or the shape of every letter
    assert fonts_covering(na, fonts) == fonts            # a letter such a font does have
    assert fonts_covering("ꦔ", fonts) == []              # not in the cmap


def test_murda_pasangan_drawn_like_the_plain_one(monkeypatch):
    font_pasangan_distinct.cache_clear()
    shape = {"ꦏ": 10, "ꦑ": 10, "ꦧ": 12, "ꦨ": 20}
    monkeypatch.setattr(generate_sequence, "_ink_mask", lambda path, text: np.ones((8, shape[text[-1]]), bool))
    assert not font_pasangan_distinct("x.ttf", "ꦑ")      # label says murda, picture shows ka
    assert font_pasangan_distinct("x.ttf", "ꦏ")          # the plain letter is what is drawn
    assert font_pasangan_distinct("x.ttf", "ꦨ")
    font_pasangan_distinct.cache_clear()


def test_lines_in_another_script_have_empty_labels(monkeypatch):
    rows = [{"labels": ["aksara_ka"] * n, "text": "x", "filename": f"{n}.png", "profile": "realistic"} for n in (1, 3, 4, 9)]
    monkeypatch.setattr(generate_sequence, "_worker", lambda job: rows)
    got = generate_sequence._other_worker(("jawa", "train", 4, 0, 0.5, None, 1))
    assert [r["filename"] for r in got] == ["4.png", "9.png"]  # shorter ones may look the same in both scripts
    assert all(r["labels"] == [] and r["profile"] == "other_script" and r["source"] == "jawa" for r in got)
