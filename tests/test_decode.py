import numpy as np

from aksara_ocr import decode, orthography
from aksara_ocr.vocab import ScriptVocab

V = ScriptVocab("jawa")
BLANK = V.num_classes


def frames(seq, n_classes=V.num_classes + 1, p=0.9):
    """One frame per entry: a label name (or None for blank) gets probability p."""
    out = np.full((len(seq), n_classes), (1 - p) / (n_classes - 1), dtype=np.float32)
    for t, lab in enumerate(seq):
        out[t, BLANK if lab is None else V.label_to_idx[lab]] = p
    return out


def text(path):
    return "".join(V.label_to_char[V.labels[i]] for i, _ in path)


def test_greedy_collapses_repeats_and_blanks():
    probs = frames(["ka", "ka", None, "ka", "wulu", None])
    assert text(decode.greedy(probs, BLANK, len(V.labels))) == "ꦏꦏꦶ"


def test_constrained_beam_avoids_unwritable_reading():
    # greedy reads ka + wulu + pangkon (pangkon after a vowel: cannot be written);
    # the pangkon frame is uncertain between pangkon and blank
    probs = frames(["ka", "wulu", "pangkon"])
    probs[2, V.label_to_idx["pangkon"]] = 0.5
    probs[2, BLANK] = 0.45
    assert not orthography.is_valid("jawa", text(decode.greedy(probs, BLANK, len(V.labels))))

    def ok(prefix):
        return orthography.is_valid("jawa", "".join(V.label_to_char[V.labels[k]] for k in prefix))

    fixed = decode.constrained_beam(probs, BLANK, ok)
    assert text(fixed) == "ꦏꦶ"


def test_constrained_beam_keeps_valid_reading():
    probs = frames(["ha", None, "na", "ca", None, "ra"])
    fixed = decode.constrained_beam(probs, BLANK, lambda p: True)
    assert text(fixed) == "ꦲꦤꦕꦫ"
    assert [t for _, t in fixed] == [0, 2, 3, 5]


def test_steps_of_a_corrected_reading_are_where_its_letters_are():
    """The confidence of a line is read off at these steps; the first faint trace of a letter made it far too low."""
    seq = [None, None, "ka", "ka", None, None, "wulu", "pangkon", None, "ka", None]
    probs = frames(seq)
    probs[0, V.label_to_idx["ka"]] = 0.01  # a trace of the first letter, long before it
    path = decode.constrained_beam(probs, BLANK, lambda pre: orthography.is_valid(
        "jawa", "".join(V.label_to_char[V.labels[k]] for k in pre)))
    assert text(path) in ("ꦏꦶꦏ", "ꦏ꧀ꦏ")
    assert all(probs[t, i] > 0.8 for i, t in path)
    steps = [t for _, t in path]
    assert steps == sorted(set(steps))


def test_align_needs_a_blank_between_equal_labels():
    ka = V.label_to_idx["ka"]
    assert decode.align(frames(["ka", "ka", None, "ka"]), BLANK, (ka, ka)) in ([0, 3], [1, 3])
    assert decode.align(frames([None, None]), BLANK, ()) == []
