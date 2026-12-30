#!/usr/bin/env python3
"""Text corpus from Wikisource pages in the script itself (CC BY-SA 4.0), for rendering training lines.

    python tools/real_lines/build_text_corpus.py [--script jawa|bali]

Leaves out every passage that also occurs in the NusaAksara test set (compared on the
consonant skeleton, so spelling differences do not hide a match). Test text is only used to
REMOVE training text. Output: data/<script>/corpus_v2/wikisource.jsonl.gz; for Balinese, which has no
other corpus, also test.jsonl: clauses of works that are in no training text (eval/synthetic_stress.py).
"""
import argparse
import gzip
import json
import random
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aksara_ocr.orthography import RULES, is_valid, spell  # noqa: E402
from aksara_ocr.vocab import ScriptVocab  # noqa: E402
from eval.common import DATA  # noqa: E402

GRAM, CHUNK, TOTAL = 10, 110, 30000
# wiki: folder of .cache/wikisource; per_book: chunks kept of one work; skip: titles that are in NusaAksara
SOURCES = {
    "jawa": {"wiki": "jv", "per_book": 1500, "skip": ("Pararaton", "AJA NYUPLIK", "Kajawen 52"),
             "run": r"[\ua980-\ua9df\u200b-\u200d ]{12,}", "letters": (0xA984, 0xA9B2), "signs": (0xA9C1, 0xA9DF)},
    "bali": {"wiki": "ban", "per_book": 60, "skip": (),
             "run": r"[\u1b00-\u1b60\u200b-\u200d ]{12,}", "letters": (0x1B05, 0x1B33), "signs": (0x1B50, 0x1B60)},
}
TEST_SHARE = 4  # % of the Balinese works that only test.jsonl uses


def skeleton(t, letters):
    return "".join(c for c in t if letters[0] <= ord(c) <= letters[1])


def test_grams(script, letters):
    g = set()
    for l in open(DATA / "manifest.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["script"] == script:
            s = skeleton(spell(script, r["transcription"]), letters)
            g.update(s[i:i + GRAM] for i in range(len(s) - GRAM + 1))
    return g


def leaks(t, grams, letters):
    s = skeleton(t, letters)
    return any(s[i:i + GRAM] in grams for i in range(len(s) - GRAM + 1))


def clean_wiki(t):
    t = re.sub(r"<noinclude>.*?</noinclude>|<ref[^>]*>.*?</ref>|<!--.*?-->", "\n", t, flags=re.S)
    t = re.sub(r"\{\{\s*([\ua9c1-\ua9cd])\s*\}\}", r"\1", t)
    t = t.replace("{{!lb}}", "")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", choices=list(SOURCES), default="jawa")
    script = ap.parse_args().script
    src, stacker, labels = SOURCES[script], RULES[script].stacker, ScriptVocab(script)
    letters, signs = src["letters"], src["signs"]
    grams, rnd = test_grams(script, letters), random.Random(1)
    books, dropped, seen = defaultdict(list), Counter(), set()
    for line in open(ROOT / ".cache/wikisource" / src["wiki"] / "aksara.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if p["ns"] not in ("0", "250") or (p["ns"] == "250" and p["q"] not in ("3", "4")) or any(s in p["title"] for s in src["skip"]):
            continue
        book = p["title"].rsplit("/", 1)[0]
        for run in re.findall(src["run"], clean_wiki(p["text"])):
            run = "".join(c for c in run if ord(c) >= 0x1B00 and not 0x2000 <= ord(c) < 0x2010)
            if script != "jawa":  # the Javanese corpus keeps the spelling of its source
                run = spell(script, run)
            starts = [i for i, c in enumerate(run) if (letters[0] <= ord(c) <= letters[1] and (i == 0 or run[i - 1] != stacker))
                      or signs[0] <= ord(c) <= signs[1]]
            a = 0
            while a < len(run) - 11:
                b = max([s for s in starts if a < s <= a + CHUNK] or [len(run)]) if len(run) - a > CHUNK else len(run)
                t, a = run[a:b], b
                if len(t) < 12 or len(t) > CHUNK + 20:
                    continue
                if script == "jawa" and not set(t) <= set(labels.char_to_label):
                    dropped["char outside vocab"] += 1
                elif script != "jawa" and not is_valid(script, t):
                    dropped["cannot be written"] += 1
                elif t in seen:
                    dropped["duplicate"] += 1
                elif leaks(t, grams, letters):
                    dropped["in test set"] += 1
                else:
                    seen.add(t)
                    books[book].append(t)
    rows = []
    for b, ts in books.items():
        rnd.shuffle(ts)
        rows += [{"text": t, "source": b} for t in ts[:src["per_book"]]]
    rnd.shuffle(rows)
    folder = ROOT / "data" / script / "corpus_v2"
    folder.mkdir(parents=True, exist_ok=True)
    if script == "bali":
        for_test = [r for r in rows if zlib.crc32(r["source"].encode()) % 100 >= 100 - TEST_SHARE]
        rows = [r for r in rows if zlib.crc32(r["source"].encode()) % 100 < 100 - TEST_SHARE]
        clauses = [{"unicode_continuous": c, "source": r["source"]} for r in for_test
                   for c in re.findall(r"[^\u1b5a-\u1b60]{12,60}[\u1b5e\u1b5f]", r["text"]) if is_valid(script, c)]
        rnd.shuffle(clauses)
        (folder / "test.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in clauses[:600]), encoding="utf-8")
        print("test clauses", len(clauses), "of", len({c["source"] for c in clauses}), "works")
    rows = rows[:TOTAL]
    out = folder / "wikisource.jsonl.gz"
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        for r in rows:
            f.write((json.dumps(r, ensure_ascii=False) + "\n").encode())
    n = Counter(labels.label_to_char[l] for r in rows for l in labels.text_to_labels(r["text"]))
    tot = sum(n.values())
    print("books", len(books), "chunks", len(rows), "chars", tot, "dropped", dict(dropped), f"{out.stat().st_size / 1e6:.1f} MB")
    print("per 1000:", " ".join(f"{labels.char_to_label[c]} {1000 * k / tot:.2f}" for c, k in n.most_common()))
    print("letters never seen:", sorted(set(labels.labels) - {labels.char_to_label[c] for c in n}))


if __name__ == "__main__":
    main()
