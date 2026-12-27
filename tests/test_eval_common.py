from eval.common import letters, nusaaksara_group, score, summarize


def test_groups_default_to_print():
    assert nusaaksara_group("jawa", "jawa/Jawa_60_1.png") == "handwritten"
    assert nusaaksara_group("jawa", "jawa/Jawa_15_0.png") == "print_bold"
    assert nusaaksara_group("jawa", "jawa/Jawa_2_0.png") == "print"
    assert nusaaksara_group("sunda", "sunda/Sunda_3_0.png") == "print"


def test_letters_ignores_punctuation_only():
    assert letters("sunda", "ᮞᮥᮔ᮪ᮓ, ᮃᮊ᮪ᮞᮛ.") == "ᮞᮥᮔ᮪ᮓᮃᮊ᮪ᮞᮛ"
    assert letters("jawa", "ꦲꦤ꧈ꦕꦫ꧉") == "ꦲꦤꦕꦫ"


def test_score_and_summarize():
    row = score("sunda", "ᮞᮥᮔ᮪ᮓ.", "ᮞᮥᮔ᮪ᮓ")
    assert (row["edits"], row["n"], row["exact"]) == (1, 6, False)
    assert (row["letters_edits"], row["letters_exact"]) == (0, True)
    s = summarize([row, score("sunda", "ᮃ", "ᮃ")])
    assert s["images"] == 2 and s["exact"] == 50.0 and abs(s["chars"] - 100 * 6 / 7) < 1e-9
