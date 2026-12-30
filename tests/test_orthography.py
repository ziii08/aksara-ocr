import pytest

from aksara_ocr import orthography as O


@pytest.mark.parametrize("text", [
    "ꦲꦤꦕꦫꦏ",            # hanacaraka
    "ꦱꦼꦏꦺꦴꦭꦃ",          # sekolah: pepet, taling-tarung, wignyan
    "ꦥꦿꦶꦪꦪꦶ",           # cakra, wulu, pengkal-less ya
    "ꦲꦏ꧀ꦱꦫ",            # aksara: pangkon + pasangan
    "ꦩꦼꦤ꧀",             # word-final pangkon
    "ꦏꦽꦠ",              # keret
    "ꦏꦽꦴ",              # keret + tarung (reu)
    "ꦥ꦳ꦶꦏꦶꦂ",           # cecak telu
    "ꦆꦁꦏꦁ",             # independent vowel with a final
    "꧋ꦲꦶꦏꦸ꧈ ꦲꦶꦏꦸ꧉",    # punctuation and a space
    "꧇꧑꧒꧇",             # digits between pada pangkat
])
def test_valid_jawa(text):
    assert O.check("jawa", text) == []


@pytest.mark.parametrize("text,rule", [
    ("ꦶꦏ", "mark_without_letter"),
    ("ꦏ ꦸ", "mark_without_letter"),
    ("꧑ꦶ", "mark_without_letter"),
    ("ꦏꦶꦸ", "two_vowel_signs"),
    ("ꦏꦺꦴꦴ", "repeated_mark"),
    ("ꦏꦁꦁ", "two_finals"),
    ("ꦏꦁꦃ", "two_finals"),
    ("ꦏꦶ꧀", "pangkon_after_vowel"),
    ("ꦏꦁ꧀", "pangkon_after_vowel"),
    ("ꦏ꧀ꦶ", "mark_without_letter"),
    ("ꦄꦶ", "mark_on_independent_vowel"),
    ("ꦏꦿꦽ", "cakra_and_keret"),
    ("ꦏꦽꦸ", "vowel_sign_after_keret"),
    ("ꦏꦶ꦳", "cecak_telu_not_on_consonant"),
])
def test_invalid_jawa(text, rule):
    assert rule in {i.rule for i in O.check("jawa", text)}


@pytest.mark.parametrize("text", [
    "ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ",     # aksara sunda
    "ᮘᮥᮊᮥ",             # buku
    "ᮕᮢᮤᮀ",             # medial + vowel + final
    "ᮙᮨᮜᮩᮂ",            # pamepet, paneuleung, pangwisad
    "ᮃᮀ",               # independent vowel + final
    "|᮱᮲|",             # digits between pipes
])
def test_valid_sunda(text):
    assert O.check("sunda", text) == []


@pytest.mark.parametrize("text,rule", [
    ("ᮤᮊ", "mark_without_letter"),
    ("ᮊᮤᮥ", "two_vowel_signs"),
    ("ᮊᮤ᮪", "pamaaeh_with_vowel_or_final"),
    ("ᮞ᮪ᮂ", "pamaaeh_with_vowel_or_final"),
    ("ᮊᮀᮂ", "two_finals"),
    ("ᮃᮤ", "mark_on_independent_vowel"),
])
def test_invalid_sunda(text, rule):
    assert rule in {i.rule for i in O.check("sunda", text)}


def test_pasangan_starts_its_own_cluster():
    cl = [c for c in O.clusters("jawa", "ꦲꦏ꧀ꦱꦫ") if isinstance(c, O.Cluster)]
    assert [c.text for c in cl] == ["ꦲ", "ꦏ꧀", "ꦱ", "ꦫ"]
    assert cl[2].after_pangkon and not cl[1].after_pangkon


def test_canonical_order():
    assert O.canonical_order("jawa", "ꦏꦴꦺ") == "ꦏꦺꦴ"      # tarung after taling
    assert O.canonical_order("jawa", "ꦏꦶꦿ") == "ꦏꦿꦶ"      # medial before vowel
    assert O.canonical_order("jawa", "ꦏꦁꦶ") == "ꦏꦶꦁ"      # final after vowel
    assert O.canonical_order("sunda", "ᮊᮤᮢ") == "ᮊᮢᮤ"
    assert O.canonical_order("sunda", "ᮊᮀᮤ") == "ᮊᮤᮀ"
    text = "꧋ꦱꦼꦏꦺꦴꦭꦃ ꦲꦏ꧀ꦱꦫ"
    assert O.canonical_order("jawa", text) == text
    assert O.misordered("jawa", "ꦏꦴꦺ") and not O.misordered("jawa", text)


def test_normalize_jawa_label_order_moves_taling_after_its_letter():
    assert O.normalize_jawa_label_order(["taling", "ka", "tarung"]) == ["ka", "taling", "tarung"]
    assert O.normalize_jawa_label_order(["ka", "taling"]) == ["ka", "taling"]


@pytest.mark.parametrize("text", [
    "ᬩᬮᬶ", "ᬓ᭄ᬱᬭ", "ᬲ᭄ᬢ᭄ᬭᬷ", "ᬫᬓ᭄ᬮᭀ᭟", "ᬓᬾᬂ", "ᬳᭀᬁ", "᭑᭔᭘᭞", "ᬅᬓ᭄", "ᬆ", "ᬓ᭄ᬋ", "ᬓᭃᬃ",
])
def test_valid_bali(text):
    assert O.check("bali", text) == []
    assert O.spell("bali", text) == text


@pytest.mark.parametrize("text,rule", [
    ("ᬶ", "mark_without_letter"),
    ("ᬓ᭄ᬶ", "mark_without_letter"),
    ("ᬓᬶ᭄", "adeg_adeg_after_vowel"),
    ("᭞ᬸ", "mark_without_letter"),
    ("ᬓᬶᭂ", "two_vowel_signs"),
    ("ᬓᬂᬂ", "repeated_mark"),
    ("ᬓᬂᬄ", "two_finals"),
])
def test_invalid_bali(text, rule):
    assert [i.rule for i in O.check("bali", text)] == [rule]


def test_spell_bali_gives_one_spelling_to_what_looks_the_same():
    assert O.spell("bali", "ᬓᬂᬸ") == "ᬓᬸᬂ"                       # fonts draw the first with a dotted circle
    assert O.spell("bali", "ᬓᭀ") == "ᬓᭀ"                        # taling + tedung
    assert O.spell("bali", "ᬓ᭄ᬮᭂ") == O.spell("bali", "ᬓᬼ") == "ᬓᬼ"
    assert O.spell("bali", "ᬓ᭄ᬮ ᬮᭂ") == "ᬓ᭄ᬮ ᬮᭂ"                  # not stacked: another shape
