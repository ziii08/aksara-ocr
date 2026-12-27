# Model card: Aksara OCR V2.5

## What the models do

Read one line of printed **Javanese (Hanacaraka, U+A980–A9DF)** or **Sundanese (U+1B80–1BBF)**
script and return Unicode text. Two separate models, run by the pipeline in `aksara_ocr/`, which
finds the lines on a photo, screenshot or scan, cleans the page and decides between the scripts.

| | Jawa | Sunda |
|---|---|---|
| Architecture | CNN (6 blocks) + 2×BiLSTM(256) + CTC | CNN (6 blocks) + 1×BiLSTM(128) + CTC |
| Input | 64×512 grayscale, white ink on black | same |
| Output | 128 steps × 92 (91 labels + blank) | 128 steps × 70 (69 labels + blank) |
| Labels | letters, murda, swara, sandhangan, pada, digits | letters, rarangken, digits, space, `. , - ? ! \| : " ( )` |
| File | `aksara_jawa_ocr.tflite`, 4.8 MB (int8 weights) | `aksara_sunda_ocr.tflite`, 6.5 MB (float32) |
| Training | V2.4 weights + 15 epochs, Colab T4 | same |

## Training data

- Text: NusaX sentences (CC BY-SA 4.0) and running text from Javanese and Sundanese Wikisource
  (CC BY-SA), transliterated to aksara where the source is Latin. Wikisource works are split
  between training and validation by work.
- Fonts: 27 Javanese and 13 Sundanese fonts, 20% of them held out for validation
  (data/fonts/README.md). Only 10 are redistributable; the others were used locally.
- Jawa scans: 19,030 lines from 34 public-domain books (Wikimedia Commons) with Wikisource
  transcriptions; 4 more books for validation (data/jawa/real_lines/README.md).
- Not used for training: NusaAksara, user photos.

## How well they read

NusaAksara (real documents; the pipeline as shipped, orthography-constrained decoding on):

| | chars correct | lines exact |
|---|---:|---:|
| Jawa, 809 lines | **91.07%** | **24.6%** |
| Sunda, 823 lines | **95.85%** | **57.8%** |

By kind of document (`eval/nusaaksara_groups.json`, judged by eye per document):

| | lines | chars correct | lines exact | letters only (no punctuation) |
|---|---:|---:|---:|---:|
| Jawa, standard print | 243 | 95.36% | 33.7% | 95.67% |
| Jawa, bold old print | 72 | 88.97% | 12.5% | 88.67% |
| Jawa, handwritten | 470 | 88.87% | 20.4% | 89.79% |
| Jawa, letter charts | 24 | 67.35% | 50.0% | 64.44% |
| Sunda, print (all) | 823 | 95.85% | 57.8% | 97.33% |

More than half of the Javanese test lines are handwritten, which the models are not trained for.
Development set (600 lines from 4 scanned Javanese books, not NusaAksara, `eval/dev_eval.py`):
98.79% chars, 70.5% exact on the 570 lines whose label could be checked. The labels are the volunteers'
transcription corrected by a blind review against the scan (`tools/label_review.py`): an AI assistant judged
656 places, the maintainer the 97 it could not decide. Neither is a Javanese philologist, and errors that the
label and both models share are not found this way. 30 lines with an unreadable place are left out. On the
uncorrected labels V2.5 scores 95.65% / 36.2%, mostly because the transcription misses commas and medials
the scan shows.

History (same metric): July 2026 app model Jawa 55.9% / Sunda 83.1%, V2.1 75.3 / 89.8,
V2.3 86.6 / 93.5 (with the current pipeline), V2.4 90.5 / 95.7. In the NusaAksara paper, GPT-4o,
Gemini 1.5 Flash and PP-OCRv3 have a character error rate above 100% on both scripts.

Synthetic stress test (sentences the models never saw, all fonts, clean/photo/edge/screen):
Jawa 97.31% chars (67.1% exact), unseen fonts 87.7%; Sunda 97.62% (75.9% exact).

## Known limits

- **Jawa has no space or Latin punctuation class**: spaces in a Javanese text are not returned,
  so "literal" exact is lower than "exact" (19.9% vs 24.6%).
- Old prints draw dha like ꦣ; NusaAksara transcribes it ꦝ and the model reads what it sees
  (~128 such errors; Lens has a "dha spelling" option that rewrites ꦣ→ꦝ).
- Frequent Jawa confusions: cecak missing or added, ꦶ↔ꦼ, ꦢ↔ꦤ, ꦩ↔ꦥ. Sunda: ᮩ→ᮨ, small dots
  and quotes.
- Printed text only; handwriting, manuscripts (lontar, pegon) and decorative lettering were not
  trained.
- With `script="auto"`, 7 of 809 NusaAksara Javanese images are read as Sundanese (chars 91.07 -> 90.35%);
  set the script when you know it. Mixed pages are read per line.
- Very long lines are cut; Sundanese word spaces at a cut are re-read but can still be lost.

## Intended use and risks

Copying printed aksara text (books, signs, screens, teaching material) into editable Unicode.
Always proofread: a 91% character rate still means about one error per eleven characters.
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
