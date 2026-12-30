"""The scripts this package knows, described in one place.

Adding a script: its letters in vocab.py, its writing rules in orthography.py (RULES), and an entry
here. Code that treats scripts differently asks this table instead of comparing names."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .vocab import CHARS


@dataclass(frozen=True)
class Script:
    key: str                       # in file names, arguments and results
    name: str
    word_spaces: bool              # print separates words with spaces, and the model reads them
    misread: Callable[[str], bool]  # labels that a misread Latin line gives far more often than real text
    early: frozenset[str] = frozenset()  # labels the model may read before their letter, where they are drawn

    @property
    def chars(self) -> dict[str, str]:
        return CHARS[self.key]


SCRIPTS = {s.key: s for s in (
    Script("jawa", "Javanese", word_spaces=False, early=frozenset({"taling", "dirga_mure"}),
           misread=lambda l: l.startswith(("angka_", "pada_", "rerenggan", "piseleh")) or l.endswith("_murda")
           or "mahaprana" in l),
    Script("sunda", "Sundanese", word_spaces=True,
           misread=lambda l: l.startswith(("digit_", "punct"))
           or l in {"nga_qa", "nga_za", "nga_fa", "nga_va", "nga_xa", "nga_kha", "nga_sya", "avagraha", "space"}),
    Script("bali", "Balinese", word_spaces=False,
           misread=lambda l: l.startswith(("digit_", "carik_", "pa")) or l.endswith("_mahaprana")
           or l in {"windu", "ulu_ricem", "ulu_candra", "taling_repa"}),
)}
