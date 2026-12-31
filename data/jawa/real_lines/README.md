# Scanned Javanese lines

Line images cut from public-domain books on Wikimedia Commons whose text was transcribed by
volunteers on Javanese Wikisource (jv.wikisource.org), paired with that transcription.
Built by `tools/real_lines/` (see the docstrings there). 48,501 training lines from every proofread
page of 34 books and 600 validation lines from 4 other books (d692b5eb, a416c508, 2e0b6f70, 1eeb0280).
Three books hold half of the training lines (two Bible translations and Iki Tjarita Satus Papat);
`REAL_BOOK_CAP` in the generator limits how much any one book weighs.

Version 1 (release `data-real-lines-jawa-v1`, used for the V2.5 models): 19,030 training lines, at
most 90 pages and 1,600 lines per book. Version 2 contains all of them unchanged, and the same
validation lines.

- `train.jsonl`, `val.jsonl`: `{"file": "<book>/<page>_<line>.png", "text": "<transcription>", ...}`
- `val_corrections.jsonl`: labels corrected in a blind review against the scan
  (`tools/label_review.py`, by an AI assistant, and by the maintainer where it could not decide); lines marked `unsure` hold
  a place nobody could read and are not used. `aksara_ocr.scan_labels.load` applies the corrections;
  `val.jsonl` itself stays as the volunteers wrote it
- `val_left_out.json`: two validation pages whose text a training book prints as well; they are not used
- `train_corrections.jsonl`: labels corrected without a person looking at each one, where V2.5 and V2.6
  agree against the transcription (`tools/clean_labels.py apply --min-gain 4 --max-cost 0.5`): 9,068 lines
  corrected, 212 left out because the text does not fit the picture. On the checked validation lines
  93.9% of such corrections are right
- `attribution.json`: book titles, Commons sources and licenses
- `images.tar` (167 MB, not in git): download with `python tools/fetch_models.py --real-lines`

Images: public domain (scans of works whose copyright has expired, as marked on Commons).
Transcriptions: Wikisource contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Lines of books whose text appears in the NusaAksara test set (Serat Pararaton, Kajawen 52) are left
out, and 4 lines that matched NusaAksara were removed. About 0.8% of the transcriptions contain
sequences that cannot be written (a doubled cecak, a pangkon after a vowel); the generator skips
them (`tools/lint_labels.py` lists them).
