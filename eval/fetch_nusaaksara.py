"""Download the NusaAksara OCR subset (scripts in aksara_ocr/scripts.py only) as a locked real-image test set.

Source: https://huggingface.co/datasets/NusaAksara/NusaAksara  (config "Image Transcription (OCR)")
Paper:  NusaAksara, ACL 2025 (arXiv 2502.18148). License stated in the paper: NON-COMMERCIAL.
        Use for evaluation only unless the authors grant otherwise.

Output: data/nusaaksara/<script>/<file>.png + manifest.jsonl (git-ignored; $AKSARA_NUSAAKSARA overrides)
Usage:  python eval/fetch_nusaaksara.py
Never train on these images or their transcriptions, and do not commit or redistribute them.
Idempotent: files already on disk are skipped, so it can be re-run after network failures.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from eval.common import DATA as OUT  # noqa: E402

PARQUET_URL = (
    "https://huggingface.co/datasets/NusaAksara/NusaAksara/resolve/main/"
    "Image%20Transcription%20%28OCR%29/train-00000-of-00001.parquet"
)
UA = {"User-Agent": "aksara-ocr-eval/0.1"}
ALLOWED_HOST = "indo-aksara-image-data.s3.us-east-1.amazonaws.com"


def fetch(url: str, attempts: int = 5, timeout: int = 30) -> bytes:
    last: Exception | None = None
    for i in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # network on this box is flaky (connection resets)
            last = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"failed after {attempts} attempts: {url}: {last}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parquet_path = OUT / "ocr_subset.parquet"
    if not parquet_path.exists():
        parquet_path.write_bytes(fetch(PARQUET_URL, timeout=90))

    rows = [r for r in pq.read_table(parquet_path).to_pylist() if r["script"] in SCRIPTS]
    jobs = []
    manifest = []
    for r in rows:
        url = r["image"]
        parsed = urllib.parse.urlparse(url)
        if parsed.netloc != ALLOWED_HOST or not parsed.path.lower().endswith(".png"):
            print("skip unexpected url:", url)
            continue
        name = Path(parsed.path).name
        dest = OUT / r["script"] / name
        manifest.append({
            "file": str(dest.relative_to(OUT)),
            "script": r["script"],
            "transcription": r["transcription"],
            "source_url": url,
        })
        if not dest.exists():
            jobs.append((url, dest))

    print(f"{len(manifest)} rows, {len(jobs)} to download")

    def worker(job):
        url, dest = job
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            data = fetch(url)
        except RuntimeError as exc:
            return str(exc)
        if not data.startswith(b"\x89PNG"):
            return f"not a PNG: {url}"
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dest)
        return None

    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, err in enumerate(pool.map(worker, jobs), 1):
            if err:
                failures.append(err)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}")

    with (OUT / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    present = sum(1 for m in manifest if (OUT / m["file"]).exists())
    print(f"present: {present}/{len(manifest)}; failures this run: {len(failures)}")
    for e in failures[:10]:
        print("  ", e)


if __name__ == "__main__":
    main()
