import random
from pathlib import Path

import pytest

pytest.importorskip("fontTools")
pytest.importorskip("scipy")
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont, features  # noqa: E402

from tools import convert_legacy_fonts as legacy  # noqa: E402
from training import realistic  # noqa: E402
from training.generate_sequence import LEGACY_HELD_OUT, font_split  # noqa: E402

# code -> height of the box that stands for its letter, so that a picture shows which glyph was drawn
HEIGHTS = {"k": 100, "[": 200, "K": 300, "i": 400, "u": 500, "|": 600, "\\": 700, "o": 800}


def latin_font(path: Path) -> None:
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    def box(height):
        pen = TTGlyphPen(None)
        if height:
            pen.moveTo((20, 0))
            for point in ((20, height), (80, height), (80, 0)):
                pen.lineTo(point)
            pen.closePath()
        return pen.glyph()

    names = {code: f"g{i}" for i, code in enumerate(HEIGHTS)}
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "space", *names.values()])
    fb.setupCharacterMap({32: "space"} | {ord(code): name for code, name in names.items()})
    fb.setupGlyf({".notdef": box(900), "space": box(3)} | {names[code]: box(h) for code, h in HEIGHTS.items()})
    fb.setupHorizontalMetrics({name: (100, 20) for name in fb.font.getGlyphOrder()})
    fb.setupHorizontalHeader(ascent=1000, descent=0)
    fb.setupNameTable({"familyName": "Old", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    fb.save(path)


def drawn(path: Path, text: str) -> list[int]:
    """Heights of the boxes from left to right."""
    font = ImageFont.truetype(str(path), 1000, layout_engine=ImageFont.Layout.RAQM)
    img = Image.new("L", (1000, 1100))
    ImageDraw.Draw(img).text((0, 1000), text, font=font, fill=255, anchor="ls")
    ink = np.asarray(img)[:, 50::100] > 127
    return [int(h) for h in ink.sum(axis=0) if h]


@pytest.mark.skipif(not features.check("raqm"), reason="Pillow without Raqm")
def test_converted_font_is_shaped_like_a_unicode_font(tmp_path):
    latin_font(tmp_path / "old.ttf")
    missing = legacy.convert(tmp_path / "old.ttf", tmp_path / "new.ttf", "jawa", legacy.LAYOUTS["jawa"]["GEKA.ttf"])
    assert "ꦤ" in missing and "ꦏ" not in missing

    def near(text, heights):
        got = drawn(tmp_path / "new.ttf", text)
        assert len(got) == len(heights) and all(abs(a - b) <= 2 for a, b in zip(got, heights)), (text, got)

    near("ꦏꦶ", [100, 400])
    near("ꦏꦺꦴ", [200, 100, 800])                  # taling goes to the front
    near("ꦏ꧀ꦏ", [100, 300])                      # pangkon + ka = pasangan ka
    near("ꦏ꧀ꦏꦺ", [200, 100, 300])                # to the front of the whole cluster
    near("ꦏꦸ", [100, 500])
    near("ꦏ꧀ꦏꦸ", [100, 300, 600])                # the lower suku
    near("ꦏ꧀ꦏꦶꦸ", [100, 300, 400, 600])
    near("ꦏ꧀", [100, 700])
    near("ꦏ ꦏ", [100, 100])                       # the space draws nothing


def test_layout_tables_name_every_font_once():
    for script, layouts in legacy.LAYOUTS.items():
        for name, layout in layouts.items():
            codes = [c for ch, c in layout.chars.items()] + list(layout.pasangan.values())
            assert len(codes) == len(set(codes)), (script, name)
    names = {f"legacy_{n}" for layouts in legacy.LAYOUTS.values() for n in layouts}
    assert LEGACY_HELD_OUT <= names


def test_converted_fonts_do_not_move_the_font_split(tmp_path):
    fonts = []
    for i in range(10):
        fonts.append(tmp_path / f"font{i}.ttf")
        fonts[-1].write_bytes(bytes([i]))
    extra = [tmp_path / "legacy_GEKA.ttf", tmp_path / "legacy_Adipati_Genk.ttf"]
    for i, path in enumerate(extra):
        path.write_bytes(bytes([100 + i]))
    assert font_split(fonts + extra, "train") == font_split(fonts, "train") + [extra[1]]
    assert font_split(fonts + extra, "val") == font_split(fonts, "val") + [extra[0]]


def test_restyle_keeps_the_letters():
    random.seed(0)
    np.random.seed(0)
    ink = np.zeros((80, 400), np.uint8)
    for x in range(20, 380, 40):
        ink[20:60, x: x + 12] = 255
    for _ in range(50):
        out = realistic.restyle(ink, 60)
        columns = (out > 127).any(axis=0)
        assert (np.diff(columns.astype(int)) == 1).sum() + columns[0] == 9
