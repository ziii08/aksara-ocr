# Scanned Javanese lines

Line images cut from public-domain books on Wikimedia Commons whose text was transcribed by
volunteers on Javanese Wikisource (jv.wikisource.org), paired with that transcription.
Built by `tools/real_lines/` (see the docstrings there). 19,030 training lines from 34 books and
600 validation lines from 4 other books (d692b5eb, a416c508, 2e0b6f70, 1eeb0280).

- `train.jsonl`, `val.jsonl`: `{"file": "<book>/<page>_<line>.png", "text": "<transcription>", ...}`
- `attribution.json`: book titles, Commons sources and licenses
- `images.tar` (63 MB, not in git): download with `python tools/fetch_models.py --real-lines`

Images: public domain (scans of works whose copyright has expired, as marked on Commons).
Transcriptions: Wikisource contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Lines of books whose text appears in the NusaAksara test set (Serat Pararaton, Kajawen 52) are left
out, and 4 lines that matched NusaAksara were removed. About 0.8% of the transcriptions contain
sequences that cannot be written (a doubled cecak, a pangkon after a vowel); the generator skips
them (`tools/lint_labels.py` lists them).
