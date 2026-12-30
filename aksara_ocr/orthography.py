"""Writing rules of Javanese (Hanacaraka), Sundanese and Balinese script, as the OCR needs them.

The scripts are abugidas: a written cluster is one base letter (a consonant, which carries the
inherent vowel a, or an independent vowel) followed by marks that change it. The Unicode encoding
(The Unicode Standard, chapters on Javanese, Sundanese and Balinese) fixes the order of those marks:

    Javanese   base  [cecak telu]  [pengkal] [cakra | keret]  [vowel sign(s)]  [final]  [pangkon]
    Sundanese  base  [medial(s)]  [vowel sign | pamaaeh]  [final]
    Balinese   base  [rerekan]  [vowel sign left, above, below, tedung]  [final]  or  base  [adeg-adeg]

A pangkon (Javanese virama) removes the vowel. Followed by a consonant it makes that consonant a
pasangan (written below); the pasangan starts a cluster of its own with its own marks. The Balinese adeg-adeg does the same.

This module

* splits text into clusters (`clusters`),
* lists sequences that cannot be written (`check`): a mark with no letter, two vowels on one
  letter, a pangkon after a vowel, a final twice, ... - every one of them makes a font draw a
  dotted circle, so neither a correct label nor a correct OCR reading can contain them,
* puts the marks of each cluster in encoding order (`canonical_order`), which is how the same
  visible text gets one spelling.

`normalize_jawa_label_order` and `canonical_sort_jawa` are the older normalisations used by the
evaluators since V2.1; they stay unchanged so that scores remain comparable over versions.
"""
from __future__ import annotations

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------- Javanese
J_CONSONANTS = {chr(c) for c in range(0xA98F, 0xA9B3)}          # ꦏ .. ꦲ
J_VOWELS = {chr(c) for c in range(0xA984, 0xA98F)}              # ꦄ .. ꦎ (independent)
J_NUKTA = "\uA9B3"                                              # ꦳ cecak telu
J_PENGKAL, J_CAKRA, J_KERET = "\uA9BE", "\uA9BF", "\uA9BD"      # ꦾ ꦿ ꦽ
J_TARUNG, J_TOLONG = "\uA9B4", "\uA9B5"                         # ꦴ ꦵ
J_TALING, J_DIRGA_MURE, J_PEPET = "\uA9BA", "\uA9BB", "\uA9BC"  # ꦺ ꦻ ꦼ
J_VOWEL_SIGNS = {"\uA9B6", "\uA9B7", "\uA9B8", "\uA9B9", J_TALING, J_DIRGA_MURE, J_PEPET, J_TARUNG, J_TOLONG}
J_FINALS = {"\uA980", "\uA981", "\uA982", "\uA983"}             # ꦀ panyangga, ꦁ cecak, ꦂ layar, ꦃ wignyan
J_PANGKON = "\uA9C0"                                            # ꧀
J_DIGITS = {chr(c) for c in range(0xA9D0, 0xA9DA)}
J_PUNCT = {chr(c) for c in range(0xA9C1, 0xA9CF)} | {"\uA9CF", "\uA9DE", "\uA9DF"}
J_MARKS = {J_NUKTA, J_PENGKAL, J_CAKRA, J_KERET, J_PANGKON} | J_VOWEL_SIGNS | J_FINALS
# two vowel signs on one letter: taling-tarung (o), dirga mure-tarung (au), pepet-tarung (eu, in
# Sundanese words written in Javanese script); keret (re) + tarung (reu) is checked separately
J_VOWEL_PAIRS = {(J_TALING, J_TARUNG), (J_DIRGA_MURE, J_TARUNG), (J_PEPET, J_TARUNG)}
J_PRE_BASE = {J_TALING, J_DIRGA_MURE}  # drawn left of their letter
# encoding order of the marks inside a cluster (Unicode canonical shaping order)
J_RANK = {J_NUKTA: 0, J_PENGKAL: 1, J_CAKRA: 2, J_KERET: 2,
          J_TALING: 3, J_DIRGA_MURE: 3, J_PEPET: 3, "\uA9B6": 3, "\uA9B7": 3, "\uA9B8": 3, "\uA9B9": 3,
          J_TARUNG: 4, J_TOLONG: 4, "\uA980": 5, "\uA981": 5, "\uA982": 5, "\uA983": 5, J_PANGKON: 6}

# ----------------------------------------------------------------------------- Sundanese
S_CONSONANTS = {chr(c) for c in range(0x1B8A, 0x1BA1)} | {"\u1BAE", "\u1BAF", "\u1BBD", "\u1BBE", "\u1BBF"}  # + kha sya bha, final k/m
S_VOWELS = {chr(c) for c in range(0x1B83, 0x1B8A)} | {"\u1BBB", "\u1BBC"}  # ᮃ .. ᮉ, reu leu
S_MEDIALS = {"\u1BA1", "\u1BA2", "\u1BA3", "\u1BAC", "\u1BAD"}  # ᮡ ᮢ ᮣ ᮬ ᮭ
S_VOWEL_SIGNS = {chr(c) for c in range(0x1BA4, 0x1BAA)}         # ᮤ ᮥ ᮦ ᮧ ᮨ ᮩ
S_PAMAAEH = "\u1BAA"                                             # ᮪
S_VIRAMA = "\u1BAB"                                              # ᮫ (stacking, Old Sundanese)
S_FINALS = {"\u1B80", "\u1B81", "\u1B82"}                        # ᮀ ᮁ ᮂ
S_DIGITS = {chr(c) for c in range(0x1BB0, 0x1BBA)}
S_LETTERLIKE = {"\u1BBA"}                                        # ᮺ avagraha
S_MARKS = S_MEDIALS | S_VOWEL_SIGNS | S_FINALS | {S_PAMAAEH, S_VIRAMA}
S_RANK = {**{m: 1 for m in S_MEDIALS}, **{v: 2 for v in S_VOWEL_SIGNS}, S_PAMAAEH: 2, S_VIRAMA: 2,
          **{f: 3 for f in S_FINALS}}
# ------------------------------------------------------------------------------ Balinese
B_CONSONANTS = {chr(c) for c in range(0x1B13, 0x1B34)} | {chr(c) for c in range(0x1B45, 0x1B4D)}  # ᬓ .. ᬳ + Sasak
B_VOWELS = {chr(c) for c in range(0x1B05, 0x1B13)}              # ᬅ .. ᬒ (independent)
B_REREKAN, B_TEDUNG, B_ADEG = "\u1B34", "\u1B35", "\u1B44"      # ᬴ ᬵ ᭄
B_LEFT = {"\u1B3E", "\u1B3F"}                                   # ᬾ ᬿ drawn left of the letter
B_ABOVE = {"\u1B36", "\u1B37", "\u1B42", "\u1B3C"}              # ᬶ ᬷ ᭂ ᬼ
B_BELOW = {"\u1B38", "\u1B39", "\u1B3A"}                        # ᬸ ᬹ ᬺ
B_FINALS = {chr(c) for c in range(0x1B00, 0x1B05)}              # ᬀ ᬁ ᬂ ᬃ ᬄ
B_PAIRS = {"\u1B3B", "\u1B3D", "\u1B40", "\u1B41", "\u1B43"}    # vowel sign + tedung as one character
B_MARKS = B_LEFT | B_ABOVE | B_BELOW | B_FINALS | B_PAIRS | {B_REREKAN, B_TEDUNG, B_ADEG}
# every Balinese font draws a dotted circle when marks come in another order than this
B_RANK = {B_REREKAN: 0, **{c: 1 for c in B_LEFT}, **{c: 2 for c in B_ABOVE}, **{c: 3 for c in B_BELOW},
          B_TEDUNG: 4, **{c: 4 for c in B_PAIRS}, "\u1B00": 5, "\u1B01": 5, "\u1B02": 5, "\u1B03": 6, "\u1B04": 7, B_ADEG: 8}


@dataclass
class Cluster:
    start: int                 # index of the base (or of the first mark when there is no base)
    base: str                  # "" when the marks have no letter
    marks: str = ""
    after_pangkon: bool = False  # a consonant written below the one before (Javanese pasangan)

    @property
    def text(self) -> str:
        return self.base + self.marks


@dataclass
class Issue:
    pos: int
    rule: str
    text: str
    detail: str = ""

    def __str__(self) -> str:
        return f"{self.pos}: {self.rule} {self.text!r}" + (f" ({self.detail})" if self.detail else "")


def clusters(script: str, text: str) -> list[Cluster | str]:
    """Split into clusters; characters that are neither bases nor marks (spaces, punctuation,
    digits, Latin) are returned as plain strings between them."""
    rules = RULES[script]
    out: list[Cluster | str] = []
    for i, ch in enumerate(text):
        if ch in rules.marks:
            last = out[-1] if out else None
            if isinstance(last, Cluster) and not rules.stacks_after(last.marks):
                last.marks += ch
            else:  # nothing to attach to (start, after a space/digit, or after a pangkon)
                out.append(Cluster(i, "", ch))
        elif ch in rules.bases:
            prev = out[-1] if out else None
            after = isinstance(prev, Cluster) and rules.stacks_after(prev.marks) and ch in rules.stacked
            out.append(Cluster(i, ch, "", after))
        else:
            out.append(ch)
    return out


def _check_jawa(c: Cluster) -> list[Issue]:
    issues: list[Issue] = []
    m = c.marks
    vowels = [x for x in m if x in J_VOWEL_SIGNS]
    finals = [x for x in m if x in J_FINALS]
    medials = [x for x in m if x in (J_PENGKAL, J_CAKRA, J_KERET)]
    if len(set(m)) < len(m):
        issues.append(Issue(c.start, "repeated_mark", c.text))
    if J_NUKTA in m and (c.base not in J_CONSONANTS or m[0] != J_NUKTA):
        issues.append(Issue(c.start, "cecak_telu_not_on_consonant", c.text))
    if c.base in J_VOWELS and (medials or [v for v in vowels if v != J_TARUNG] or J_PANGKON in m):
        issues.append(Issue(c.start, "mark_on_independent_vowel", c.text))
    if J_CAKRA in medials and J_KERET in medials:
        issues.append(Issue(c.start, "cakra_and_keret", c.text))
    if len(vowels) > 1:
        pair = tuple(sorted(vowels, key=lambda v: v == J_TARUNG))
        if len(vowels) > 2 or pair not in J_VOWEL_PAIRS:
            issues.append(Issue(c.start, "two_vowel_signs", c.text))
    if J_KERET in medials and [v for v in vowels if v not in (J_TARUNG,)]:
        issues.append(Issue(c.start, "vowel_sign_after_keret", c.text, "keret already writes re"))
    if len(finals) > 1:
        issues.append(Issue(c.start, "two_finals", c.text))
    if J_PANGKON in m and (vowels or finals or J_KERET in medials):
        issues.append(Issue(c.start, "pangkon_after_vowel", c.text, "pangkon removes a vowel that is not there"))
    return issues


def _check_sunda(c: Cluster) -> list[Issue]:
    issues: list[Issue] = []
    m = c.marks
    medials = [x for x in m if x in S_MEDIALS]
    vowels = [x for x in m if x in S_VOWEL_SIGNS]
    finals = [x for x in m if x in S_FINALS]
    if len(set(m)) < len(m):
        issues.append(Issue(c.start, "repeated_mark", c.text))
    if c.base in S_VOWELS and (medials or vowels or S_PAMAAEH in m):
        issues.append(Issue(c.start, "mark_on_independent_vowel", c.text))
    if len(medials) > 2:
        issues.append(Issue(c.start, "three_medials", c.text))
    if len(vowels) > 1:
        issues.append(Issue(c.start, "two_vowel_signs", c.text))
    if S_PAMAAEH in m and (vowels or finals):
        issues.append(Issue(c.start, "pamaaeh_with_vowel_or_final", c.text))
    if len(finals) > 1:
        issues.append(Issue(c.start, "two_finals", c.text))
    return issues


def _check_bali(c: Cluster) -> list[Issue]:
    issues: list[Issue] = []
    m = unicodedata.normalize("NFD", c.marks)
    if len(set(m)) < len(m):
        issues.append(Issue(c.start, "repeated_mark", c.text))
    if any(len(set(m) & place) > 1 for place in (B_LEFT, B_ABOVE, B_BELOW)):
        issues.append(Issue(c.start, "two_vowel_signs", c.text, "in the same place"))
    if len(set(m) & B_FINALS) > 1:
        issues.append(Issue(c.start, "two_finals", c.text))
    if B_ADEG in m and len(m) > 1 + (B_REREKAN in m):
        issues.append(Issue(c.start, "adeg_adeg_after_vowel", c.text, "it removes a vowel that is not there"))
    return issues


def spell_bali(text: str) -> str:
    """Marks in encoding order, and one spelling (NFC) for text that looks the same: gantungan la with
    a pepet is the vowel sign la lenga (ᬓ᭄ᬮᭂ = ᬓᬼ; four of seven fonts draw them alike)."""
    text = canonical_order("bali", unicodedata.normalize("NFD", text))
    return unicodedata.normalize("NFC", text.replace("\u1B44\u1B2E\u1B42", "\u1B3C"))


@dataclass(frozen=True)
class Rules:
    bases: set[str]                          # letters that marks attach to
    marks: set[str]
    rank: dict[str, int]                     # encoding order of the marks inside a cluster
    check: Callable[[Cluster], list[Issue]]  # what cannot be written on one letter
    spell: Callable[[str], str] = str        # the one spelling used in readings and scores (see `spell`)
    stacker: str = ""                        # the mark that puts the next letter below this one
    stacked: set[str] = field(default_factory=set)  # letters that can stand there

    def stacks_after(self, marks: str) -> bool:
        return bool(self.stacker) and marks.endswith(self.stacker)


def spell(script: str, text: str) -> str:
    """`text` in the spelling that readings and scores use, where a script has more than one."""
    return RULES[script].spell(text)


def check(script: str, text: str) -> list[Issue]:
    """Sequences no font can draw without a dotted circle. Order of the marks is not checked here
    (see `misordered`): a wrong order is a spelling to normalise, not an impossible text."""
    issues: list[Issue] = []
    for c in clusters(script, text):
        if not isinstance(c, Cluster):
            continue
        if not c.base:
            issues.append(Issue(c.start, "mark_without_letter", c.marks))
            continue
        issues += RULES[script].check(c)
    return issues


def is_valid(script: str, text: str) -> bool:
    return not check(script, text)


def misordered(script: str, text: str) -> list[Issue]:
    """Clusters whose marks are not in encoding order (same look, different code points)."""
    rank = RULES[script].rank
    out = []
    for c in clusters(script, text):
        if isinstance(c, Cluster) and c.base:
            r = [rank.get(x, 9) for x in c.marks]
            if r != sorted(r) or (script == "jawa" and _jawa_vowel_order(c.marks) != [x for x in c.marks if x in J_VOWEL_SIGNS]):
                out.append(Issue(c.start, "mark_order", c.text))
    return out


def _jawa_vowel_order(marks: str) -> list[str]:
    return sorted((x for x in marks if x in J_VOWEL_SIGNS), key=lambda v: v in (J_TARUNG, J_TOLONG))


def canonical_order(script: str, text: str) -> str:
    """Marks of every cluster in encoding order: Javanese  base, cecak telu, pengkal, cakra/keret,
    vowel sign(s) with tarung last, final, pangkon;  Sundanese  base, medials, vowel/pamaaeh, final.
    A stable sort, so marks of the same rank keep their order; text with nothing out of order is
    returned unchanged."""
    rank = RULES[script].rank
    out = []
    for c in clusters(script, text):
        if isinstance(c, Cluster):
            out.append(c.base + "".join(sorted(c.marks, key=lambda x: rank.get(x, 9))) if c.base else c.marks)
        else:
            out.append(c)
    return "".join(out)


# ----------------------------------------------------------------------------- label order (V2.1)
JAWA_BASE = {
    "ha", "na", "ca", "ra", "ka", "da", "ta", "sa", "wa", "la", "pa", "dha", "ja", "ya", "nya", "ma",
    "ga", "ba", "tha", "nga", "qa", "ka_murda", "ga_murda", "ca_murda", "ja_murda", "ja_mahaprana",
    "tha_murda", "dha_murda", "na_murda", "ta_murda", "da_mahaprana", "pa_murda", "ba_murda",
    "ra_agung", "sa_murda", "sa_mahaprana", "swara_a", "swara_i", "swara_u", "swara_e", "swara_o",
    "swara_i_mahaprana", "swara_i_dirga", "pa_cerek", "nga_lelet", "nga_lelet_raswadi", "swara_ai",
    *[f"angka_{d}" for d in range(10)],
}
JAWA_HAS_VOWEL = {"cecak", "layar", "wignyan", "panyangga", "pangkon", "wulu", "suku", "taling",
                  "pepet", "tarung", "dirga_mure", "wulu_melik", "suku_mendut", "tolong"}


def normalize_jawa_label_order(labels: list[str]) -> list[str]:
    """Move a taling / dirga mure that the model read before its letter (where it is drawn) to
    after it, as encoded. Port of OcrService.normalizeJawaLabelOrder of the Flutter test app."""
    out: list[str] = []
    pending: list[str] = []

    def base_already_has_vowel() -> bool:
        for label in reversed(out):
            if label in JAWA_BASE:
                return False
            if label in JAWA_HAS_VOWEL:
                return True
        return True

    for label in labels:
        if label in ("taling", "dirga_mure") and base_already_has_vowel():
            pending.append(label)
            continue
        if label in JAWA_BASE and pending:
            out.append(label)
            out.extend(pending)
            pending.clear()
            continue
        out.append(label)
    out.extend(pending)
    return out


def canonical_sort_jawa(text: str) -> str:
    """Older mark ordering used by the evaluators (V2.1-V2.5 scores): base, cecak telu, medials,
    vowels, finals/pangkon, each group in reading order. See canonical_order for the full rules."""
    def is_base(c): return 0xA98F <= c <= 0xA9B2 or 0xA984 <= c <= 0xA98E
    def is_medial(c): return c in (0xA9BE, 0xA9BF, 0xA9BD)
    def is_vowel(c): return 0xA9B4 <= c <= 0xA9BC
    def is_final(c): return 0xA980 <= c <= 0xA983 or c == 0xA9C0

    res: list[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if is_base(ord(ch)):
            telu, med, vow, fin = "", [], [], []
            i += 1
            while i < len(text):
                c = ord(text[i])
                if c == 0xA9B3:
                    telu = text[i]
                elif is_medial(c):
                    med.append(text[i])
                elif is_vowel(c):
                    vow.append(text[i])
                elif is_final(c):
                    fin.append(text[i])
                else:
                    break
                i += 1
            res.append(ch + telu + "".join(med) + "".join(vow) + "".join(fin))
        else:
            res.append(ch)
            i += 1
    return "".join(res)


RULES = {
    "jawa": Rules(J_CONSONANTS | J_VOWELS, J_MARKS, J_RANK, _check_jawa, canonical_sort_jawa, J_PANGKON, J_CONSONANTS),
    "sunda": Rules(S_CONSONANTS | S_VOWELS, S_MARKS, S_RANK, _check_sunda),
    "bali": Rules(B_CONSONANTS | B_VOWELS, B_MARKS, B_RANK, _check_bali, spell_bali, B_ADEG, B_CONSONANTS | B_VOWELS),
}
ALL_MARKS = frozenset().union(*(r.marks for r in RULES.values()))


@dataclass
class Report:
    """Counts over many texts, for tools/lint_labels.py."""
    texts: int = 0
    invalid: int = 0
    rules: dict = field(default_factory=dict)
    examples: dict = field(default_factory=dict)

    def add(self, script: str, text: str, ref: str = "") -> list[Issue]:
        self.texts += 1
        issues = check(script, text)
        if issues:
            self.invalid += 1
        for it in issues:
            self.rules[it.rule] = self.rules.get(it.rule, 0) + 1
            self.examples.setdefault(it.rule, [])
            if len(self.examples[it.rule]) < 5:
                self.examples[it.rule].append((ref, it.text, text[max(0, it.pos - 6): it.pos + 8]))
        return issues
