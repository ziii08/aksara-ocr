#!/usr/bin/env python3
"""The unsure items of tools/label_review.py as a page: one card at a time, answered by a second reviewer.

    python tools/review_page.py                    # http://127.0.0.1:8766
    python tools/review_page.py --tailscale        # also on this machine's Tailscale IP (your phone, privately)
    python tools/label_review.py apply --answers outputs/label_review/answers.json outputs/label_review/answers_human.json

`--check` items that the first reviewer did decide are mixed in, unmarked; `--report` compares the two
reviewers on them. Every answer is saved at once, so the page can be closed and opened again.
"""
from __future__ import annotations

import argparse
import base64
import json
import random
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from label_review import CLUSTER, CONTEXT, DATA, OUT, find_letters, load_images, place  # noqa: E402

from aksara_ocr.scan_labels import read_jsonl  # noqa: E402

FONT = ROOT / "data/fonts/jawa/NotoSansJavanese-Regular.ttf"
# "x": none of the readings matches. Not "-", which means "nothing is printed there" to label_review.py;
# `apply` leaves an "x" line unsure.
CHOICES = {*"ABCDEF", "?", "x"}


def choose(items: list[dict], answers: dict[str, str], check: int, seed: int) -> list[int]:
    """The unsure items and `check` decided ones, shuffled together."""
    review = [n for n, i in enumerate(items) if i["kind"] == "review"]
    unsure = [n for n in review if answers.get(str(n), "?") == "?"]
    decided = [n for n in review if answers.get(str(n)) in set("ABCDEF")]
    chosen = unsure + random.Random(seed).sample(decided, min(check, len(decided)))
    random.Random(seed).shuffle(chosen)
    return chosen


def make_cards(items: list[dict], chosen: list[int], cache: Path, images_tar: Path, model_set: str) -> list[dict]:
    if cache.exists():
        cards = json.loads(cache.read_text(encoding="utf-8"))
        if [c["id"] for c in cards] == chosen:
            return cards
    truth = {r["file"]: CLUSTER.findall(r["text"]) for r in read_jsonl(DATA / "val.jsonl")}
    images = load_images(images_tar, {items[n]["file"] for n in chosen})
    boxes = find_letters(images, model_set, 2)
    cards = []
    for n in chosen:
        item, gt = items[n], truth[items[n]["file"]]
        image = images[item["file"]]
        left, right, c0, c1 = place(gt, item, image, boxes[item["file"]])
        crop = image[:, c0:c1]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        png = base64.b64encode(cv2.imencode(".png", crop)[1]).decode()
        cards.append({"id": n, "image": f"data:image/png;base64,{png}",
                      "mark": [(left - c0) / (c1 - c0), (right - c0) / (c1 - c0)],
                      "before": "".join(gt[max(0, item["start"] - CONTEXT): item["start"]]),
                      "after": "".join(gt[item["end"]: item["end"] + CONTEXT]),
                      "options": [item["options"][o] for o in item["shown"]]})
    cache.write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
    return cards


def report(answers: dict[str, str], human: dict[str, str]) -> str:
    both = [(answers[n], a) for n, a in human.items() if answers.get(n, "?") != "?" and a not in "?x"]
    decided = sum(answers.get(n, "?") == "?" and a not in "?x" for n, a in human.items())
    return (f"{len(human)} answered; {decided} unsure items decided; "
            f"same answer as the first reviewer on {sum(x == y for x, y in both)} of {len(both)} check items")


class Handler(BaseHTTPRequestHandler):
    cards: list[dict] = []
    out: Path
    lock = Lock()

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/font.ttf":
            self._send(200, FONT.read_bytes(), "font/ttf")
        elif self.path == "/api/cards":
            saved = json.loads(self.out.read_text(encoding="utf-8")) if self.out.exists() else {}
            self._send(200, json.dumps({"cards": self.cards, "answers": saved}, ensure_ascii=False).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):  # noqa: N802
        # a page of another site cannot send application/json without asking first, so it cannot write answers
        if self.path != "/api/answer" or self.headers.get("Content-Type") != "application/json":
            return self._send(404, b"not found", "text/plain")
        try:
            data = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 1000)))
            number, answer = int(data["id"]), str(data["answer"]).replace("-", "x")
        except (ValueError, KeyError, TypeError):
            return self._send(400, b"bad request", "text/plain")
        card = next((c for c in self.cards if c["id"] == number), None)
        if card is None or answer not in CHOICES or answer in "ABCDEF"[len(card["options"]):]:
            return self._send(400, b"bad answer", "text/plain")
        with self.lock:
            saved = json.loads(self.out.read_text(encoding="utf-8")) if self.out.exists() else {}
            saved[str(number)] = answer
            part = self.out.with_suffix(".part")
            part.write_text(json.dumps(saved, indent=0), encoding="utf-8")
            part.replace(self.out)
        self._send(200, b"{}", "application/json")

    def log_message(self, fmt, *args):
        pass


PAGE = """<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cek label aksara</title>
<style>
@font-face { font-family: Jawa; src: url(/font.ttf); }
:root { color-scheme: light dark; --line: #8886; --accent: #c62828; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 640px; padding: 12px 16px 24px; font: 16px/1.45 system-ui, sans-serif; }
header { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
header button { width: auto; min-height: 44px; padding: 0 14px; }
progress { width: 100%; height: 6px; accent-color: var(--accent); }
.scan { background: #fff; border: 1px solid var(--line); border-radius: 10px; overflow-x: auto; margin: 10px 0; }
.scan div { position: relative; padding: 6px 0; width: max-content; margin: 0 auto; }
.scan img { display: block; height: 130px; }
.scan i { position: absolute; top: 2px; bottom: 2px; border: 3px solid var(--accent); border-radius: 8px; background: #c628281a; }
button { font: inherit; color: inherit; background: transparent; border: 1px solid var(--line); border-radius: 10px;
         width: 100%; min-height: 48px; margin: 0; cursor: pointer; }
button:focus-visible { outline: 3px solid var(--accent); outline-offset: 2px; }
button.on { border: 3px solid var(--accent); }
/* white like the scan in both themes, on one line: the shapes are compared with the picture above */
.option { font-family: Jawa, "Noto Sans Javanese", serif; font-size: clamp(22px, 6.8vw, 34px); line-height: 2.1;
          margin-bottom: 10px; overflow-x: auto; white-space: nowrap; background: #fff; color: #111; }
.option span { color: var(--accent); }
.option small { font: 15px/1.4 system-ui, sans-serif; display: block; padding-bottom: 8px; }
.empty { white-space: normal; }
.other { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
#error { color: var(--accent); font-weight: 600; }
</style>
</head>
<body>
<header><button id="back">Kembali</button><span id="count" aria-live="polite"></span></header>
<progress id="bar" max="1" value="0"></progress>
<main id="card"></main>
<p id="error" role="alert"></p>
<script>
const $ = id => document.getElementById(id);
let cards = [], answers = {}, at = 0, busy = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function show() {
  const done = cards.filter(c => answers[c.id]).length, main = $("card");
  $("count").textContent = `${done} dari ${cards.length} selesai`;
  $("bar").value = done / cards.length;
  $("back").disabled = at === 0;
  main.replaceChildren();
  if (at >= cards.length) {
    main.append(el("h1", "", "Selesai, terima kasih!"), el("p", "", "Semua jawaban sudah tersimpan. Halaman ini boleh ditutup."));
    return;
  }
  const c = cards[at], scan = el("div", "scan"), inner = el("div"), img = el("img"), mark = el("i");
  img.src = c.image; img.alt = "Potongan hasil scan";
  mark.style.left = `calc(${100 * c.mark[0]}% - 10px)`;  // a little room: letter positions are approximate
  mark.style.width = `calc(${100 * Math.max(0, c.mark[1] - c.mark[0])}% + 20px)`;
  inner.append(img, mark); scan.append(inner);
  main.append(el("p", "", "Lihat huruf di dalam kotak merah pada gambar. Pilihan mana yang huruf merahnya berbentuk sama?"), scan);
  img.onload = () => { scan.scrollLeft = inner.offsetWidth * (c.mark[0] + c.mark[1]) / 2 - scan.clientWidth / 2; };
  c.options.forEach((text, n) => {
    const b = el("button", "option"), key = "ABCDEF"[n];
    b.append(c.before, el("span", "", text), c.after);
    if (!text) b.classList.add("empty");
    if (!text) b.append(el("small", "", "  (kotak merah: tidak ada huruf, atau hanya hiasan)"));
    if (answers[c.id] === key) b.classList.add("on");
    b.onclick = () => answer(c.id, key);
    main.append(b);
  });
  const other = el("div", "other");
  for (const [key, text] of [["?", "Tidak jelas"], ["x", "Tidak ada yang cocok"]]) {
    const b = el("button", answers[c.id] === key ? "on" : "", text);
    b.onclick = () => answer(c.id, key);
    other.append(b);
  }
  main.append(other);
}
async function answer(id, key) {
  if (busy) return;
  busy = true; $("error").textContent = "";
  try {
    const r = await fetch("/api/answer", {method: "POST", headers: {"Content-Type": "application/json"},
                                          body: JSON.stringify({id, answer: key})});
    if (!r.ok) throw new Error(r.status);
    answers[id] = key; at++; show(); scrollTo(0, 0);
  } catch (e) {
    $("error").textContent = "Jawaban belum tersimpan. Cek koneksi ke laptop, lalu ketuk lagi.";
  }
  busy = false;
}
$("back").onclick = () => { if (at > 0) { at--; show(); } };
fetch("/api/cards").then(r => r.json()).then(d => {
  cards = d.cards; answers = d.answers;
  const next = cards.findIndex(c => !answers[c.id]);
  at = next < 0 ? cards.length : next;
  show();
}).catch(() => { $("error").textContent = "Halaman gagal dimuat. Cek koneksi ke laptop, lalu muat ulang."; });
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--answers", type=Path, default=OUT / "answers.json", help="answers of the first reviewer")
    ap.add_argument("--out", type=Path, default=OUT / "answers_human.json")
    ap.add_argument("--check", type=int, default=20, help="decided items mixed in to compare the reviewers")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--images", type=Path, default=DATA / "images.tar")
    ap.add_argument("--set", default="v2.5", help="model set used to find the place in the picture")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--tailscale", action="store_true", help="also listen on this machine's Tailscale IP")
    ap.add_argument("--report", action="store_true", help="compare the two reviewers and stop")
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    answers = json.loads(a.answers.read_text(encoding="utf-8"))
    if a.report:
        return print(report(answers, json.loads(a.out.read_text(encoding="utf-8"))))
    items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))
    Handler.cards = make_cards(items, choose(items, answers, a.check, a.seed), OUT / "cards.json", a.images, a.set)
    Handler.out = a.out
    hosts = ["127.0.0.1"]
    if a.tailscale:
        ts = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True).stdout.split()
        if not ts:
            sys.exit("tailscale: no IPv4 address (is tailscale up?)")
        hosts.append(ts[0])
    servers = [ThreadingHTTPServer((h, a.port), Handler) for h in hosts]
    for h in hosts:
        print(f"{len(Handler.cards)} cards -> http://{h}:{a.port}")
    for srv in servers[1:]:
        Thread(target=srv.serve_forever, daemon=True).start()
    servers[0].serve_forever()


if __name__ == "__main__":
    main()
