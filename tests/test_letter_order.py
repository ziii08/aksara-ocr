"""Script "auto": the letters of a reading should follow each other as in real text."""
import json

import pytest

from aksara_ocr import letter_order, pipeline
from aksara_ocr.scripts import SCRIPTS

JAWA = "꧋ꦩ꧀ꦧꦺꦔꦶꦏꦸꦮꦶꦭ"  # a Javanese line, and what the Balinese model made of it (0.999 sure)
AS_BALI = "᭟ᬫ᭄ᬪ᭚ᬗᬶᬓᬸᬯᬶᬮ"


def test_every_script_has_a_table():
    assert set(json.loads(letter_order.TABLE.read_text(encoding="utf-8"))) == set(SCRIPTS)


def test_words_are_likelier_than_the_same_letters_shuffled():
    word = "ꦲꦤꦏꦁꦥꦸꦤꦶꦏ"
    assert letter_order.likelihood("jawa", [word]) > letter_order.likelihood("jawa", [word[::-1]]) + 0.5


def test_spaces_empty_lines_and_composed_letters_do_not_matter():
    one = letter_order.likelihood("bali", ["ᬳᭀᬓ"])
    assert one == letter_order.likelihood("bali", ["", " ᬳ\u1b3e\u1b35 ᬓ "])
    assert letter_order.likelihood("bali", ["", " "]) is None


def best(*readings):
    scores = pipeline.script_scores(["jawa", "bali"], list(readings))
    return scores.index(max(scores))


def test_the_better_words_win_when_both_models_are_sure():
    assert best([(0.984, JAWA)], [(0.999, AS_BALI)]) == 0
    assert best([], [(0.1, AS_BALI)]) == 1  # nothing read


def test_a_single_letter_goes_to_the_surer_model():
    assert best([(0.90, "ꦲ")], [(0.91, "ᬯ")]) == 1 and best([(0.91, "ꦲ")], [(0.90, "ᬯ")]) == 0


def test_one_sure_letter_does_not_beat_a_word():
    assert best([(0.86, "ꦲꦺꦔꦶꦏꦸ")], [(0.997, "ᬭ")]) == 0  # a real scan
    assert best([(0.95, JAWA), (0.2, "ꦲ")], [(0.80, AS_BALI)]) == 0  # nor does a scrap below a good line cost much


@pytest.mark.parametrize("readings, told", [
    ([(0.99, "x"), (0.6, "x")], 0),  # far more confident
    ([(0.97, JAWA), (0.95, AS_BALI)], 0),  # a long line that only makes sense in one script
    ([(0.97, JAWA[:4]), (0.95, AS_BALI[:4])], None),  # too short to tell
    ([(0.8, JAWA), (0.6, AS_BALI)], None),  # nobody is sure
])
def test_clear_lines(readings, told):
    assert pipeline._clear_script(["jawa", "bali"], readings) == told
