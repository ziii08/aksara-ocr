"""The label layout is the model's output layout: it must not change by accident."""
import hashlib

import pytest

from aksara_ocr.scripts import SCRIPTS
from aksara_ocr.vocab import ScriptVocab

# sha256 of the sorted label names; update only together with a model whose output layer matches
LAYOUT = {
    "jawa": (91, "5527e39b7d1d2c1c"),
    "sunda": (69, "6545b2c3832304dc"),
    "bali": (74, "777d0cec5314f1f3"),
}


@pytest.mark.parametrize("script", SCRIPTS)
def test_label_layout_is_frozen(script):
    v = ScriptVocab(script)
    n, digest = LAYOUT[script]
    assert v.num_classes == n
    assert hashlib.sha256("\n".join(v.labels).encode()).hexdigest()[:16] == digest


@pytest.mark.parametrize("script", SCRIPTS)
def test_mapping_is_one_to_one(script):
    v = ScriptVocab(script)
    assert len(set(v.char_to_label)) == len(set(v.char_to_label.values())) == v.num_classes
    assert v.labels == sorted(v.labels)


def test_text_to_labels_skips_unknown():
    v = ScriptVocab("jawa")
    assert v.text_to_labels("ꦲ ꦤ x") == ["ha", "na"]
    assert ScriptVocab("sunda").text_to_labels("ᮊ ᮔ") == ["nga_ka", "space", "nga_na"]


def test_a_balinese_pair_is_two_labels():
    v = ScriptVocab("bali")
    assert v.text_to_labels("ᬓᭀ") == v.text_to_labels("ᬓᭀ") == ["aksara_ka", "taling", "tedung"]
