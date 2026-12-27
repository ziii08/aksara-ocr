#!/usr/bin/env python3
"""Fetch scans of printed Javanese books from Wikimedia Commons for which jv.wikisource has a
human-proofread transcription in Javanese script (page quality 3 = proofread, 4 = validated).

Text: CC BY-SA 4.0 (Wikisource contributors). Scans: public domain (old prints).
Reads .cache/wikisource/jv/aksara.jsonl (made from the official dump), writes
.cache/wikisource/pages/<book id>/<page>.jpg and books.json. Downloads the original PDF of each
book once (page thumbnails are rate limited) and renders the transcribed pages with pdftoppm.
Pages already on disk are kept, so raising --max-pages later only fetches the new ones.
"""
import argparse
import hashlib
import json
import subprocess
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "wikisource"
OUT = CACHE / "pages"
UA = {"User-Agent": "aksara-ocr-research/0.1"}
WIDTH, MIN_CHARS, MIN_PAGES = 1280, 250, 6
# handwriting (different letterforms), and the source of several NusaAksara test lines
SKIP = ("BL MSS", "L.Or.", "D Or.", "Add. ", "Serat Damar Wulan", "Pararaton", "AJA NYUPLIK", "Kajawen 52")


def get(url):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300).read()
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
            print("HTTP", e.code, e.headers.get("Retry-After"), flush=True)
            time.sleep(max(float(e.headers.get("Retry-After") or 0), 8 * (attempt + 1)))
        except OSError:
            time.sleep(5 * (attempt + 1))
    return None


def fetch_licenses(names):
    """One request per 50 files; "unverified" ones must be checked before the lines are used."""
    out = {}
    for i in range(0, len(names), 50):
        q = dict(action="query", titles="|".join("File:" + n for n in names[i:i + 50]), prop="imageinfo",
                 iiprop="extmetadata|size|url", iiextmetadatafilter="LicenseShortName", format="json", formatversion=2)
        try:
            url = "https://commons.wikimedia.org/w/api.php"
            j = json.load(urllib.request.urlopen(urllib.request.Request(url, urllib.parse.urlencode(q).encode(), UA), timeout=60))
        except (OSError, ValueError) as e:
            print("licence lookup failed:", e, flush=True)
            continue
        for p in j.get("query", {}).get("pages", []):
            if p.get("imageinfo"):
                i = p["imageinfo"][0]
                out[p["title"].split(":", 1)[1]] = (i["extmetadata"].get("LicenseShortName", {}).get("value", ""), i["size"], i["url"].split("?")[0])
        time.sleep(2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-pages", type=int, default=0, help="proofread pages per book, spread over the book (0 = all; V2.5 data used 90)")
    ap.add_argument("--max-pdf-mb", type=float, default=140, help="skip books whose PDF is larger")
    a = ap.parse_args()
    books = defaultdict(list)
    for line in open(CACHE / "jv" / "aksara.jsonl", encoding="utf-8"):
        p = json.loads(line)
        if p["ns"] == "250" and p["q"] in ("3", "4") and "/" in p["title"] and p["k"] >= MIN_CHARS:
            name, page = p["title"].split(":", 1)[1].rsplit("/", 1)
            if page.isdigit() and not any(s in name for s in SKIP):
                books[name].append(int(page))
    index = {}
    names = sorted(n for n, p in books.items() if len(p) >= MIN_PAGES)
    files = fetch_licenses(names)
    for name in names:
        lic, size, url = files.get(name, ("unknown", 0, ""))
        if "public domain" not in lic.lower() and not lic.upper().startswith("CC"):
            print("skip (licence):", lic, name, flush=True)
            continue
        if size > a.max_pdf_mb * 1e6 or not name.lower().endswith(".pdf"):
            print("skip (size):", round(size / 1e6), "MB", name, flush=True)
            continue
        pages = sorted(books[name])
        limit = a.max_pages or len(pages)
        step = max(1, len(pages) / limit)
        chosen = sorted({pages[int(i * step)] for i in range(min(limit, len(pages)))})
        index[hashlib.sha1(name.encode()).hexdigest()[:8]] = {"name": name, "license": lic, "url": url, "mb": round(size / 1e6), "pages": chosen}
    (OUT / "books.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    print("books", len(index), "pages", sum(len(b["pages"]) for b in index.values()), "MB", sum(b["mb"] for b in index.values()), flush=True)
    for bid, b in sorted(index.items(), key=lambda t: t[1]["mb"]):
        (OUT / bid).mkdir(exist_ok=True)
        todo = [p for p in b["pages"] if not (OUT / bid / f"{p}.jpg").exists()]
        if not todo:
            continue
        pdf = CACHE / "pdf" / f"{bid}.pdf"
        pdf.parent.mkdir(exist_ok=True)
        if not pdf.exists():
            data = get(b["url"])
            if not data:
                print("download failed", b["name"], flush=True)
                continue
            pdf.write_bytes(data)
            time.sleep(3)
        for p in todo:
            out = OUT / bid / str(p)
            subprocess.run(["pdftoppm", "-f", str(p), "-l", str(p), "-singlefile", "-gray", "-jpeg", "-scale-to-x", str(WIDTH),
                            "-scale-to-y", "-1", str(pdf), str(out)], capture_output=True)
        pdf.unlink()
        print(b["name"], sum(1 for _ in (OUT / bid).glob("*.jpg")), "pages", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
