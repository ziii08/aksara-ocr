import pytest

from aksara_ocr import pipeline
from aksara_ocr.models import get_model, model_sets


@pytest.mark.parametrize("script, letters, unsure, marked", [
    ("sunda", "ᮃ ᮊ ᮪ space ᮞ", {2, 3}, [False, True, False]),  # ᮪ belongs to ᮊ; an unsure space marks no letter
    ("jawa", "ꦲ ꦶ ꦺ ꦤ ꦏ", {2}, [False, True, False]),  # taling is drawn before its letter
])
def test_the_letter_of_an_unsure_label_is_marked(script, letters, unsure, marked):
    sets = [k for k, s in model_sets().items() if script in s["scripts"]]
    if not sets:
        pytest.skip("no model set installed")
    ocr = get_model(sets[0], script)
    name = {ch: label for label, ch in ocr.label_to_char.items()}
    labels = [name.get(t, t) for t in letters.split()]
    cells = pipeline.text_cells(ocr, labels, [float(k) for k in range(5)], unsure)
    assert "".join(t for t, _, _ in cells) == ocr.to_unicode(labels)
    assert [low for t, _, low in cells if t.strip()] == marked, cells
