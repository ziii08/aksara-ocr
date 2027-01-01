# Model card: Aksara OCR V3.1

V3.1 adds a Balinese model. The other two are those of V3.0, which brought new Javanese and Sundanese models that were also trained on small and blurred lines. The Javanese one is the
first since V2.5 that reads real documents better (docs/EVALUATION.md).

## What the models do

Read one line of printed **Javanese (Hanacaraka, U+A980–A9DF)**, **Sundanese (U+1B80–1BBF)**
or **Balinese (U+1B00–1B7F)** script and return Unicode text. A separate model for each, run by the pipeline in `aksara_ocr/`, which
finds the lines on a photo, screenshot or scan, cleans the page and decides between the scripts.

| | Jawa | Sunda | Bali |
|---|---|---|---|
| Architecture | CNN (6 blocks) + 2×BiLSTM(256) + CTC | CNN (6 blocks) + 1×BiLSTM(128) + CTC | as Jawa |
| Input | 64×512 grayscale, white ink on black | same | same |
| Output | 128 steps × 92 (91 labels + blank) | 128 steps × 70 (69 labels + blank) | 128 steps × 75 (74 labels + blank) |
| Labels | letters, murda, swara, sandhangan, pada, digits | letters, rarangken, digits, space, `. , - ? ! \| : " ( )` | letters, vowel letters, signs, carik, digits |
| File | `aksara_jawa_ocr.tflite`, 4.8 MB (int8 weights) | `aksara_sunda_ocr.tflite`, 6.5 MB (float32) | `aksara_bali_ocr.tflite`, 4.8 MB (int8 weights) |
| Training | V3.0: V2.5 weights + 15 epochs, Kaggle T4 | V3.0: V2.9 weights + 15 epochs, Kaggle T4 | V3.0 Jawa weights + 120,000 lines, then 6 epochs with other scripts, Kaggle T4 |

## Training data

- Text: NusaX sentences (CC BY-SA 4.0) and running text from Javanese, Sundanese and Balinese Wikisource
  (CC BY-SA), transliterated to aksara where the source is Latin. Wikisource works are split
  between training and validation by work.
- Fonts: 35 Javanese fonts and 18 Sundanese ones (some of both converted from Latin key positions,
  `tools/convert_legacy_fonts.py`) plus copies of ten of these with the other printed shape of ja
  (`tools/make_font_variants.py`), about 20% of them held out for validation (data/fonts/README.md). Only 10 are
  redistributable; the others were used locally, five of the Sundanese ones with the written permission of their author,
  Rizal Budi Leksono. The Javanese font SATATAGAMA, one of those held out, is used with the written permission of
  Satatagama Studio.
- Jawa scans: 48,289 lines, a fifth of their labels corrected automatically (`tools/clean_labels.py`), from public-domain books (Wikimedia Commons) with Wikisource
  transcriptions; 4 more books for validation (data/jawa/real_lines/README.md).
- Bali: rendered lines only, in six open fonts (a seventh is held out), 148,739 lines of which 28,739 are Javanese or
  Sundanese with an empty label. The text comes from transcribed palm-leaf manuscripts, whose spelling is older than print.
- Not used for training: NusaAksara, user photos.

## How well they read

NusaAksara (real documents; the pipeline as shipped, orthography-constrained decoding on):

| | chars correct | lines exact |
|---|---:|---:|
| Jawa, 809 lines | **92.70%** | **28.3%** |
| Sunda, 823 lines | **96.54%** | **61.4%** |
| Bali, 445 lines | **97.68%** | **50.6%** |

By kind of document (`eval/nusaaksara_groups.json`, judged by eye per document):

| | lines | chars correct | lines exact | letters only (no punctuation) |
|---|---:|---:|---:|---:|
| Jawa, standard print | 243 | 95.80% | 32.5% | 96.15% |
| Jawa, bold old print | 72 | 94.94% | 31.9% | 94.85% |
| Jawa, handwritten | 470 | 90.38% | 24.5% | 91.23% |
| Jawa, letter charts | 24 | 65.31% | 50.0% | 62.22% |
| Sunda, print (all) | 823 | 96.54% | 61.4% | 97.93% |

More than half of the Javanese test lines are handwritten, which the models are not trained for.
Development set (600 lines from 4 scanned Javanese books, not NusaAksara, `eval/dev_eval.py`):
98.98% chars, 73.3% exact on 543 lines: 30 have a place nobody could read, and two pages (27 lines) are left out because a
training book prints the same text (with them: 99.03% / 74.4%). The labels are the volunteers'
transcription corrected by a blind review against the scan (`tools/label_review.py`): an AI assistant judged
656 places, the maintainer the 97 it could not decide. Neither is a Javanese philologist, and errors that the
label and both models share are not found this way. On the
uncorrected labels V2.5 scores 95.65% / 36.2%, mostly because the transcription misses commas and medials
the scan shows.

History (same metric): July 2026 app model Jawa 55.9% / Sunda 83.1%, V2.1 75.3 / 89.8,
V2.3 86.6 / 93.5 (with the pipeline of V2.5), V2.4 90.5 / 95.7, V2.5 91.1 / 95.9, V2.9 91.0 / 96.4. In the NusaAksara paper, GPT-4o,
Gemini 1.5 Flash and PP-OCRv3 have a character error rate above 100% on both scripts.

Synthetic stress test (sentences the models never saw, all fonts, clean/photo/edge/screen):
Jawa 97.23%, unseen fonts 90.93%; Sunda 99.43%.

Small and blurred print (`eval/small_print.py`, lines 32 px high): out of focus Jawa 76.8% (unseen fonts 53.1%), Sunda
95.7% (94.3%); badly out of focus Jawa 47.6%, Sunda 68.1%. Sharp print of 14 px: Jawa 80.9% (49.0%), Sunda 95.9% (95.5%).

## Known limits

- The confidence of a line says how sure the model is of its letters, not how likely the whole line is right: on
  unusual fonts and slanted photos it can be high and wrong.
- **Jawa and Bali have no space or Latin punctuation class**: spaces in such a text are not returned (Sunda has them),
  so "literal" exact is lower than "exact" (24.5% vs 28.3%).
- Old prints draw dha like ꦣ; NusaAksara transcribes it ꦝ and the model reads what it sees
  (~128 such errors; Lens has a "dha spelling" option that rewrites ꦣ→ꦝ).
- Frequent Jawa confusions: cecak missing or added, ꦶ↔ꦼ, ꦢ↔ꦤ, ꦩ↔ꦥ. Sunda: ᮩ→ᮨ, small dots
  and quotes.
- **Bali was only trained on rendered text.** The digits ᭒ ᭓ ᭖ and the letters ᬍ ᬑ ᬏ look the same; only their neighbours tell
  them apart. Photos of signs and lontar were not measured.
- Columns of text are read one after the other, tables row by row; a page that mixes both may be read in the wrong order.
- Printed text only; handwriting, manuscripts (lontar, pegon) and decorative lettering were not
  trained.
- With `script="auto"` a few NusaAksara images are not entirely read in their own script: Jawa 92.70 -> 92.65%, Sunda
  96.54 -> 96.38%, Bali 97.68 -> 97.54%; most are single letters, some of which look alike;
  set the script when you know it. Mixed pages are read per line.
- Latin text next to aksara is dropped by a classifier: about 92% (Jawa) and 97% (Sunda) of Latin lines go, and 1-2% of real aksara lines in
  difficult renderings with them. Lens can show everything ("Teks lain").
- Very long lines are cut; Sundanese word spaces at a cut are re-read but can still be lost.

## Intended use and risks

Copying printed aksara text (books, signs, screens, teaching material) into editable Unicode.
Always proofread: a 93% character rate still means about one error per fourteen characters.
Do not use the output as an authoritative transcription of historical or legal documents without
review by someone who reads the script.

## License of the weights

The released weights (V2.5 and later, unless a release says otherwise) are licensed under the
[Apache License 2.0](../LICENSE), like the code.

They were trained on CC BY-SA text and on images rendered with fonts under various licenses
(above), some of them not free. No font file, glyph image or training sentence is distributed with
the weights; this follows common practice for OCR and language models (for example Tesseract's
models, trained on text rendered in many commercial fonts, and BERT, trained on Wikipedia, are both
released under Apache-2.0). This is not legal advice: if your use depends on it, check the training
sources yourself.

## Citation

See [CITATION.cff](../CITATION.cff). Please also cite NusaAksara when you report numbers on it.
