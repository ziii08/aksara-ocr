# Data and licenses

| What | Where | License | In git |
|---|---|---|---|
| NusaX sentences, transliterated | `data/<script>/corpus_v2/{train,val,test}.jsonl` | CC BY-SA 4.0 ([NusaX](https://github.com/IndoNLP/nusax)) | yes |
| Wikisource running text | `data/<script>/corpus_v2/wikisource.jsonl.gz` | CC BY-SA 4.0 (jv/su/ban.wikisource.org contributors) | yes |
| Counts of letter pairs in that text | `aksara_ocr/letter_order.json` (`tools/make_letter_order.py`) | CC BY-SA 4.0, as the text | yes |
| Scanned Javanese lines: transcriptions | `data/jawa/real_lines/*.jsonl` | CC BY-SA 4.0 (Wikisource contributors) | yes |
| Scanned Javanese lines: images | `data/jawa/real_lines/images.tar` | public domain (Wikimedia Commons) | release asset |
| Fonts | `data/fonts/<script>/` | per font, see `data/fonts/README.md` | redistributable ones only |
| Generated training images | `data/dataset/<script>/` | derived from the above | no (generate) |
| NusaAksara test set | `data/nusaaksara/` | **non-commercial, evaluation only** | **never** |

Each corpus record keeps its source (`source`, `source_id`, Wikisource page/book) and license.
The Sundanese corpora and the Javanese NusaX sentences were transliterated from Latin with the
rule-based converters of two separate applications (not part of this repository); the
Javanese and Balinese Wikisource text is in aksara already (the Balinese pages are transcriptions of
palm-leaf manuscripts, so their spelling is older than that of modern print). Passages that also occur in NusaAksara were removed
from all training text (10-letter consonant skeleton match), and so were Wikisource chunks sharing
text with the scanned validation books.

## Rules for contributions

- Training data must be redistributable under terms compatible with CC BY-SA 4.0 or more
  permissive, with its source recorded.
- Never add NusaAksara images, transcriptions, predictions on it, or anything derived from it
  (language models, thresholds) to training.
- No photos of people or private documents, also not in issues and tests.
- Every text must pass `python tools/lint_labels.py`.
