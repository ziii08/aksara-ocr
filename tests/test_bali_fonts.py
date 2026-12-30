"""The committed Balinese fonts draw what the labels say, and lines are taken apart only between letters."""
import random
import unicodedata
from pathlib import Path

import pytest

pytest.importorskip("fontTools")
pytest.importorskip("scipy")
features = pytest.importorskip("PIL.features")

from aksara_ocr.orthography import is_valid  # noqa: E402
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from training import generate_sequence as gs  # noqa: E402
from training.realistic import _clusters  # noqa: E402

FONTS = sorted((Path(__file__).parents[1] / "data/fonts/bali").glob("*.ttf"))


def test_letters_stay_with_their_marks():
    assert _clusters("ᬲ᭄ᬢ᭄ᬭᬷᬓᬾᬂ᭞᭑") == ["ᬲ᭄ᬢ᭄ᬭᬷ", "ᬓᬾᬂ", "᭞", "᭑"]
    assert _clusters("ꦤ꧀ꦠꦺꦴꦁ") == ["ꦤ꧀ꦠꦺꦴꦁ"] and _clusters("ᮊᮤᮀ ᮊ") == ["ᮊᮤᮀ", " ", "ᮊ"]


@pytest.mark.skipif(not features.check("raqm"), reason="Pillow without Raqm")
@pytest.mark.parametrize("font", FONTS, ids=lambda p: p.stem)
def test_font_draws_every_letter_in_its_place(font):
    path = str(font)
    assert gs.fonts_covering("".join(c for c in SCRIPTS["bali"].chars if unicodedata.category(c)[0] != "M"), [font])
    assert gs.font_places_prebase(path, "ᬳ", "ᬓ", "ᬾ")      # taling between the letters, not after them
    assert gs.font_places_above(path, "ᬓ", "ᬶ")
    stacked, side = gs._ink_mask(path, "ᬦ᭄ᬤ"), gs._ink_mask(path, "ᬦᬤ")
    assert stacked.shape[1] < 0.8 * side.shape[1]            # gantungan below, no visible adeg-adeg


def test_random_words_can_be_written():
    random.seed(1)
    words = [w for _ in range(300) for w in gs.random_bali_words(0.3)]
    assert sum(is_valid("bali", w) for w in words) > 0.99 * len(words)


def test_one_whole_font_is_kept_for_testing():
    train, val = gs.font_split(FONTS, "train"), gs.font_split(FONTS, "val")
    assert [p.name for p in val] == ["PustakaBali.ttf"] and len(train) == len(FONTS) - 1
