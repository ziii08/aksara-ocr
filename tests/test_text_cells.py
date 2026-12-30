import pytest

from aksara_ocr import pipeline
from aksara_ocr.models import get_model, model_sets


@pytest.mark.parametrize("script, letters, unsure, others", [
    ("sunda", "ᮃ ᮊ ᮪ space ᮞ", {2: ["ᮧ", ""], 3: [""]}, [[], ["ᮊᮧ", "ᮊ"], []]),  # ᮪ belongs to ᮊ; a space is no letter
    ("jawa", "ꦲ ꦶ ꦺ ꦤ ꦏ", {3: ["ꦢ"]}, [[], ["ꦢꦺ"], []]),  # taling is drawn before its letter
    ("jawa", "ꦲ ꧉ ꧉ ꦤ", {}, [[], [], [""], []]),  # a mark read twice may be there once
    ("jawa", "ꦏ ꦶ ꦁ ꦤ", {2: ["", "ꦶ"]}, [["ꦏꦶ"], []]),  # a second wulu cannot be written and looks like one
    ("jawa", "ꦲ ꦏ ꦸ", {1: ["ꦤ", ""]}, [[], ["ꦤꦸ"]]),  # nor can a mark without its letter
    ("sunda", "ᮃ . . space ᮞ", {}, [[], [], [""], []]),
    ("sunda", "ᮃ . . . ᮞ", {}, [[], [], [], [], []]),  # an ellipsis is meant
])
def test_an_unsure_letter_comes_with_what_else_it_may_be(script, letters, unsure, others):
    sets = [k for k, s in model_sets().items() if script in s["scripts"]]
    if not sets:
        pytest.skip("no model set installed")
    ocr = get_model(sets[0], script)
    name = {ch: label for label, ch in ocr.label_to_char.items()}
    labels = [name.get(t, t) for t in letters.split()]
    low = {k: [name.get(t, t) for t in alts] for k, alts in unsure.items()}
    cells = pipeline.text_cells(ocr, labels, [float(k) for k in range(len(labels))], low)
    assert "".join(t for t, _, _ in cells) == ocr.to_unicode(labels)
    assert [o for t, _, o in cells if t.strip()] == others, cells
