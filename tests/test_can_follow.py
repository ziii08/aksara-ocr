"""The quick check of a line that grew by one letter must agree with the check of the whole line."""
import random

import pytest

from aksara_ocr.recognizer import OCR
from aksara_ocr.scripts import SCRIPTS
from aksara_ocr.vocab import ScriptVocab


@pytest.mark.parametrize("script", SCRIPTS)
def test_same_answer_as_the_whole_line(script):
    vocab = ScriptVocab(script)
    ocr = OCR.__new__(OCR)  # the rules only: no model file needed
    ocr.script, ocr.label_to_char = script, vocab.label_to_char
    labels = list(vocab.labels)
    marks = [k for k in labels if any(m in k for m in ("taling", "dirga", "pangkon", "suku", "wulu", "cakra", "rarangken"))]
    rng, rejected = random.Random(3), 0
    for _ in range(400):
        line = []
        for _ in range(30):
            longer = line + [rng.choice(marks if rng.random() < 0.4 else labels)]
            whole = ocr.writable(longer, prefix=True)
            assert ocr.can_follow(longer) == whole, longer
            rejected += not whole
            line = longer if whole else line
    assert rejected > 500
