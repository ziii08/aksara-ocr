"""Every script in the table has what the rest of the package asks for."""
import pytest

from aksara_ocr.orthography import RULES, is_valid, spell
from aksara_ocr.scripts import SCRIPTS
from aksara_ocr.vocab import CHARS, ScriptVocab


def test_the_tables_name_the_same_scripts():
    assert list(SCRIPTS) == list(RULES) == list(CHARS)


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_is_complete(script):
    s, rules, vocab = SCRIPTS[script], RULES[script], ScriptVocab(script)
    assert s.chars is vocab.char_to_label
    assert not rules.bases & rules.marks
    assert rules.marks <= set(rules.rank)            # every mark has a place in its cluster
    assert s.early <= set(vocab.labels)
    assert (" " in s.chars) == s.word_spaces
    assert any(s.misread(label) for label in vocab.labels) and not all(s.misread(label) for label in vocab.labels)
    letter = next(c for c in s.chars if c in rules.bases)
    assert is_valid(script, letter) and spell(script, letter) == letter
