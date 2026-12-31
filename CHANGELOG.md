# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow [Semantic Versioning](https://semver.org/) for the code and the model release number
(`2.5` = V2.5 models). NusaAksara numbers are "chars correct / lines exact" through the full pipeline.

## [Unreleased]

## [3.2.1] - 2026-12-31

The models are those of 3.1.0.

### Fixed
- When the first download of the models was stopped halfway, `aksara-ocr photo.jpg` went on with the models that were there
  and could print nothing at all. It now fetches the missing files first.

## [3.2.0] - 2026-12-31

The models are those of 3.1.0.

### Added
- Text in two or more columns is read one column after the other, also below a heading over the whole width. Tables,
  numbered lines and letter charts are still read across. 24 rendered pages in three scripts: 34 -> 98% of the characters.
- Text photographed from the side, with no edge of the paper in the picture, is laid flat before it is read (`text_plane`).
  42 slanted lines of an outside test: 71 -> 97%. Only used when clearly more can be read that way.
- `val_left_out.json`: development lines that are not used because a training book prints the same text.

### Changed
- Development set: 543 lines instead of 570 (98.98 / 73.3 with the 3.0 model, before 99.03 / 74.4). Two pages had the same
  text as a training book.
- `letter_order.json` is counted without the validation works, as its script said; script "auto" chooses the same
  (351 of 360).

### Fixed
- `tools/real_lines/pack_lines.py` no longer ran after the Balinese text was added; it now also drops training lines with
  the text of a validation line.
- The browser version ships the NOTICE file.

## [3.1.0] - 2026-12-31

The Javanese and Sundanese models are those of 3.0.0.

### Added
- **Balinese script.** A model for printed Balinese (NusaAksara, 445 lines: 97.7 / 50.6), its letters and writing rules,
  running text and seven open fonts. Script "auto" now chooses between three scripts; NusaAksara with "auto" stays the
  same for Javanese (92.68 -> 92.65) and Sundanese (96.39 -> 96.38).
- `generate_sequence.py --other-samples`: lines in the other scripts that a model should read nothing in, and
  `eval/script_choice.py`, which measures how often script "auto" picks the right model.

### Changed
- Script "auto" also asks whether the letters follow each other as in real text (`aksara_ocr/letter_order.py`), and a
  model that read one letter surely no longer beats one that read the whole word. Javanese and Balinese models are both
  sure of each other's text; of 1,020 rendered sentences and words in three scripts, the right one is now chosen for 954
  instead of 925. Long lines settle the script sooner: ten book pages took a third less computing with three models.
- Lens also asks about the second of two equal punctuation marks (꧉꧉): it is more often one mark read twice.
- Faster, with the same readings: up to four lines are read at the same time, and once two lines have told the script
  the other model reads only the doubtful lines (43% fewer readings on book pages).
- A page with two surely read lines is no longer tried in the other directions, even if the rest is doubtful (handwriting).

### Fixed
- Unsure letters are only offered spellings that can be written: a doubled wulu looked exactly like a single one, so two choices seemed the same.
- Photos of ruled notebook paper: the printed lines are removed first and used to level the page. Before, they joined the
  lines of text, letters on them were erased, and the page could be read upside down.
- Latin handwriting beside aksara is dropped more often: next to two lines that are surely aksara, a line that is probably not and is read unsurely goes.
- Lens on your own computer kept using the model that was current when a setting was last changed. It now goes over to
  a new standard model.
- A photo of one word in large letters: long strokes were erased as rules, marks were cut off, and a word photographed
  from the side was read as several lines.
- Lens shows that the camera is opening, and impatient taps no longer take a photo.

## [3.0.0] - 2026-12-29

### Added
- V3.0 models for both scripts, trained on small and blurred lines as well; `tools/fetch_models.py` now gets them.
  NusaAksara: Javanese 91.0 / 24.7 -> 92.7 / 28.3 (bold old print 88.8 -> 94.9), Sundanese 96.4 / 62.0 -> 96.5 / 61.4.
  Blurred print, 32 px: Javanese 70.6 -> 76.8%, Sundanese 92.2 -> 95.7%.
- Training lines as small as 14 px and out of focus (`SMALL_RATIO`, `BLUR_RATIO`). Until now nearly all of them were
  replaced by the undamaged line.
- `eval/small_print.py` measures how small and how blurred print may be.

### Changed
- Lens asks for one unsure letter of a line at a time, so it is clear which letter the answers belong to.

### Fixed
- Small and blurred print: lines are enlarged and, when their edges are soft, sharpened before they turn black and
  white. Print of 14 px: Sundanese 85 -> 95%, Javanese 54 -> 68%; blurred print: 82 -> 93% and 63 -> 68% (chars
  correct over all fonts, docs/EVALUATION.md).

## [2.12.0] - 2026-12-29

The models are those of 2.9.0.

### Added
- Lens shows the picture of the camera in the page where the browser allows it (https or localhost) and opens the
  phone's camera app elsewhere. The picture stays in the page; only a photo that is taken is read.
- "Correct" lists the lines one by one, each under its piece of the photo, with the letters the model is unsure of in
  yellow: tap the right one instead of typing it. The cells of a line carry what else a letter may be (`alts`).
- Visitors of the browser version can send a photo with its corrected text, after a question that shows the photo and
  says what happens with it. It goes to a small Cloudflare Worker (`receiver/`); a page built without
  `web/build.py --receiver` cannot send anything. `tools/fetch_corrections.py` downloads what was sent.

### Changed
- Lens has a new look on phones and laptops: a large camera view, the read lines lit up on the photo, buttons beside
  the selected line, and the text in a sheet that can be pulled up (a panel beside the photo on a laptop).

## [2.11.0] - 2026-12-29

The models are those of 2.9.0.

### Added
- Lens in English: the page follows the browser's language, `?lang=en` or `?lang=id` chooses one, and Indonesian
  stays the default. All texts are in one table at the top of `lens/index.html` (#29).
- Two example images in Lens for visitors without a photo at hand ("No photo yet? Try an example").
- An ID / EN button in Lens. It switches in place, so the photo and the corrected text stay, and is remembered.

### Changed
- Reading takes about a third less time in the browser version, with the same result to the last digit on 544 test
  images. Redmi Note 11 (2022), median: a 12-megapixel photo 6.6 -> 4.5 s, small pictures 3.5 -> 2.5 s, opening the page
  again 13.5 -> 12 s.

### Fixed
- Whole book pages: 82 -> 93% of the characters on 76 scanned pages of 38 books that were not looked at while
  working on this. Single lines are read as before. A full page takes about a third longer, as more of it is read.
  - A block of many lines got a margin of 15% of its own height, so that lines next to it were read twice.
  - One short line no longer keeps a block of tight lines from being cut, and what is left uncut is cut at the
    line distance of the page.
  - Printed frames around the text, the dark fold of a book and pictures beside the text are removed before lines
    are looked for.
  - Lines that bend towards the spine of a book are made straight; the highlighting in Lens follows the bend.
- Lens on a phone no longer tells to drag an image or to press Ctrl+V.

## [2.10.0] - 2026-12-28

The models are those of 2.9.0.

### Added
- The page is found first: a sheet of paper or a screen in a darker photo is located by its four corners and laid flat,
  which removes tilt, perspective and the table around it in one step. It may fill as little as 2% of the photo (before:
  20%), and a drawn area may be larger than the page. 48 made-up photos of small pages: 56 -> 97% of the characters;
  finding the page takes about 0.02 s. Without a clear page the whole photo is read as before.
- Text at any angle: a page that lies askew, sideways or upside down is turned before it is read, and Lens draws the
  highlight along the text. 66 made-up photos of three Sundanese pages turned by 8 to 180 degrees: 8 -> 99% of the
  characters. Level pages read exactly as before; turned ones take about twice as long. The result has a new field
  `turn` (degrees clockwise), and saved corrections keep it so that `tools/export_corrections.py` cuts level lines.

### Fixed
- Pages photographed at an angle. The strip of dark table left along the sides joined all lines into one, which was then
  dropped, also inside an area drawn by hand. The strip is now removed and the page turned level (up to 6 degrees).
  63 made-up photos of three pages, -4 to 4 degrees: 55 -> 97% of the characters, with an area 44 -> 97%.
- Marks above or below the letters that an empty row separates from them are no longer cut off or given to the next line.
  Other pages stay as they were: rendered pages Jawa 95.44 -> 95.63%, Sunda 99.20 -> 99.46%, NusaAksara within 0.02 points.
- A small pale line, such as a Latin caption, is no longer taken for the vowel marks of the line below it; in Lens the
  highlight of that line covered the caption as well.
- Paper that is partly in the shade is no longer cut off at the edge of the shadow.
- The highlight of a line on a page that was laid flat no longer starts at the edge of the paper (#30).
- The confidence of a reading corrected by the writing rules was taken at the wrong place in the image and came out far
  too low; the right reading of a turned page could then lose to a worse one.
- `web/`: when a download fails, the page tries again up to three times instead of asking for a reload (#28).

### Changed
- `web/`: finished lines are kept while the others are read.
- `web/`: up to four lines are read at the same time, images are not hashed again and again, and the check whether a line
  can be written looks only at its end. In Chrome on a laptop two photos of small pages take 2.2 and 2.6 instead of 7.0
  and 7.6 s, three other images 1.6 to 3.1 instead of 2.5 to 5.6 s, with the same text.
- The photo around a small page is read as well only when it holds at least half as much detail as the page.

## [2.9.1] - 2026-12-28

### Fixed
- First version on PyPI (`pip install aksara-ocr`): PyPI refused 2.9.0 because it has no "Sundanese" language classifier.
  The code and the models are those of 2.9.0.

## [2.9.0] - 2026-12-28

### Models
- New Sundanese model V2.9: it reads both printed shapes of ja (ᮏ). V2.8 took one of them for za (ᮐ) in 142 of 161 cases,
  V2.9 in none. NusaAksara 96.07 / 59.1 -> 96.28% / 60.8%; fonts without that shape stay level (docs/EVALUATION.md).
  The Javanese model is still that of V2.5, the script filter that of V2.8.
- The V2.9 set is the default; `--set v2.8` and `--set v2.5` still work.

### Added
- `web/`: Aksara Lens as a static page that runs in the visitor's browser (Pyodide + LiteRT.js); the image is not
  uploaded. Same readings as the desktop version on 15 of 15 test images.
- The package works without the repository: `aksara-ocr photo.jpg` downloads the models on the first run (11 MB, to the
  user cache), `aksara-ocr --download` does only that. `tools/fetch_models.py` still fills `models/` in a checkout.
- A release tagged `v*` is published to PyPI by `.github/workflows/publish.yml`.
- `tools/make_font_variants.py`: copies of the Sundanese fonts with the second printed shape of ja, which V2.8 reads as
  za in 142 of 161 cases. V2.9 is trained with them.

### Changed
- Page cleanup runs once instead of once per script, and the lighting of big photos is estimated on a reduced copy:
  phone photos take about 40% less time. Readings: 8 of 685 synthetic pages change (Jawa 94.44 -> 94.45%), no photo does.

### Fixed
- Automatic script choice: a line that only the less confident model kept needs at least 3 letters. A scrap of a Latin
  caption no longer turns up as Javanese on a Sundanese page.
- `tools/fetch_models.py` retries an interrupted download and goes on where it stopped, also in a later run.
- A printed page border (a column of one small motif down the side) is no longer read as a letter at the start or end
  of each line. Scanned Javanese lines 98.80 / 70.7 -> 98.99% / 73.9%, all of it in the one book that has such a border.

## [2.8.0] - 2026-12-28

### Models
- New Sundanese model V2.8: NusaAksara 95.85 / 57.8 -> 96.07% / 59.1%, typefaces it was not trained on 97.5 -> 99.0%,
  the converted fonts 65 -> 99% (docs/EVALUATION.md). The Javanese model is still that of V2.5.
- The set has its own script filter. It drops about 95% of Latin lines (V2.5: Jawa 87%, Sunda 76%), such as menus and
  captions on photos. The price is a real line now and then: Sundanese fonts V2.5 already knew go from 97.8 to 97.0%.
- `tools/fetch_models.py` downloads V2.8 by default; `--set v2.5` still works.

### Added
- `tools/convert_legacy_fonts.py`: 10 Javanese and 5 Sundanese fonts that were skipped because they draw boxes for
  Unicode text do hold aksara, on Latin key positions. The tool makes Unicode copies the generator can use:
  21 -> 28 Javanese and 10 -> 14 Sundanese training fonts, 4 -> 7 and 3 -> 4 held-out ones. V2.5 reads 86.5% of the
  characters in the 10 Javanese ones, against 98.6% in fonts it was trained on.
- `RESTYLE_RATIO`: training lines redrawn as if from another typeface (width, stroke weight, bent outlines).
- `eval/synthetic_stress.py --fonts`: only fonts whose name contains a text.
- Script choice per line for `script="auto"`: on pages with one Javanese and one Sundanese line both
  are read (Jawa line 18 -> 56 of 60, Sunda 42 -> 60), single-script pages unchanged.
- Training: warm start that maps the output layer by label name (new classes no longer discard the
  old output layer), `--mixed-precision`, configurable input width (`IMG_WIDTH`, e.g. 768).
- `eval/lens_eval.py --auto` scores the automatic script choice.
- NusaAksara results per kind of document (standard print, bold old print, handwritten, charts) and
  a `letters` metric without punctuation: Javanese printed lines 93.82%, handwritten 88.87% (58% of
  the lines); Sundanese letters 97.33%.
- `eval/dev_eval.py`: development set of 600 scanned Javanese lines from 4 books outside training
  (98.79% with V2.5), so that variants are chosen without looking at NusaAksara.

- Lens: "Simpan koreksi" keeps the photo and the text you confirmed or corrected, line by line, on
  your machine (`outputs/lens_corrections/`); `tools/export_corrections.py` turns them into line images
  for `eval/dev_eval.py`. A way to build a real Sundanese test set, which does not exist openly.
- Scanned Javanese lines version 2: every proofread page of the 34 training books instead of at most
  90, 19,030 -> 48,501 lines (validation lines unchanged). `REAL_BOOK_CAP` keeps the longest books
  (two Bible translations) from dominating; `tools/real_lines/fetch_pages.py --max-pages`,
  `pack_lines.py --max-per-book` and `--new-val` make the old limits options.

- Keras weights of the V2.5 models in the v2.5.0 release, to fine-tune:
  `python tools/fetch_models.py --checkpoints`.

- Checked validation labels: `val_corrections.jsonl` corrects 272 of the 600 scanned Javanese validation
  lines and leaves out 30 with a place that stays unreadable. Of 656 places where V2.5 or V2.6 disagreed with
  the volunteers' transcription, a blind review (an AI assistant, then the maintainer for the 97 places it could
  not decide) found 445 errors of the transcription. On the checked lines V2.5 reads 98.79% of the characters
  (70.5% of the lines exactly); on the old labels it seemed 95.65% (36.2%).
- `tools/label_review.py` (blind review of labels against the picture, with control and repeated items),
  `tools/clean_labels.py` (automatic correction where two models agree against a label; 93.9% of the
  corrections right at `--min-gain 4`, measured on the checked lines), `eval/dev_eval.py --rescore`.
- `train_corrections.jsonl`: 9,068 of the 48,501 scanned training lines corrected by `clean_labels.py`,
  212 left out.
- `docs/EVALUATION.md`: results of the Javanese V2.6 and V2.7 training runs, which are not released.
- `tools/review_page.py`: the places the first reviewer could not decide, one card at a time on a phone.

### Fixed
- `tools/train_script_filter.py` no longer trains on fonts that draw boxes as if they were aksara.
- Whole lines no longer disappear from a page: a line read with low confidence next to good ones was removed as
  noise even when it was as tall as they are. Only thin strips are removed now.
- Stencil typefaces are no longer cut into several lines through the gaps in their strokes. With both fixes V2.5
  goes from 84.7% to 88.7% on Javanese typefaces it was not trained on (80 synthetic images); NusaAksara and the
  scanned lines are unchanged.
- Training keeps the checkpoint with the best mean of scanned-line and unseen-font error, not of scanned lines alone.
- Generator: a font is not used for a letter it answers with a placeholder box, nor for a murda
  pasangan it draws exactly like the plain one (AB_wulang, Djoharudin, Istaka and Nawatura android).
- `OCR()` accepts a model folder given as a string.

## [2.5.0] - 2026-12-27

First release as one repository (it replaces OCR-CRNN-AksaraJawa and OCR-CRNN-AksaraSunda).
The V2.5 model weights are published with this release under Apache-2.0.

### Added
- `aksara_ocr` package: recognizer, page pipeline (as in Lens), model-set discovery, command line
  (`python -m aksara_ocr image.jpg`).
- Writing rules for both scripts (`aksara_ocr/orthography.py`) and CTC decoding restricted to
  writable text (`aksara_ocr/decode.py`): NusaAksara Jawa 91.02 → 91.07%, Sunda 95.84 → 95.85%,
  every output writable.
- `tools/lint_labels.py`; the generator skips training text that cannot be written (≈1% of the
  Javanese Wikisource text, 0.8% of scan transcriptions, 7.5% of random Sundanese syllables).
- `eval/lens_eval.py`: literal-copy metric, writability, bootstrap interval by source document.
- Script filter weights per model set; filter trainer with k-fold thresholds.
- Font manifest with SHA-256 and license of every training font; only redistributable fonts in git.
- Contribution rules (Conventional Commits, DCO), CI, issue and pull request templates.

### Changed
- One training pipeline for both scripts (the two copies had drifted apart); the recurrent head
  is chosen per script (`RNN_HEADS`).
- `training/run_all.sh` takes the script as argument, writes only inside the repository and
  rebuilds the dataset when generator, corpora, fonts or settings change.
- Lens stores uploaded images only with `--log`.

### Models
- V2.5 (15 epochs on Colab from V2.4): NusaAksara Jawa 91.07% / 24.6%, Sunda 95.85% / 57.8%;
  stress test Jawa 97.31%, Sunda 97.62%.

## Earlier versions (separate repositories)

| Version | Date | NusaAksara Jawa | NusaAksara Sunda | Main change |
|---|---|---:|---:|---|
| July 2026 | 2026-07 | 55.9% | 83.1% | first CRNN line models |
| V2.1 | 2026-12-20 | 75.3% | 89.8% | inference polarity, printed (no-space) Jawa, Sunda punctuation |
| V2.2 | 2026-12-21 | 78.3% | 90.5% | glyph variation, clutter |
| V2.3 | 2026-12-21 | 86.6%\* | 93.5%\* | missing letters (pepet, ᮦ), font placement checks |
| V2.4 | 2026-12-22 | 90.5% | 95.7% | scanned book lines, Wikisource text, CER-based checkpoints |

\* with the V2.4 page pipeline.

[Unreleased]: https://github.com/ziii08/aksara-ocr/compare/v3.2.1...HEAD
[3.2.1]: https://github.com/ziii08/aksara-ocr/compare/v3.2.0...v3.2.1
[3.2.0]: https://github.com/ziii08/aksara-ocr/compare/v3.1.0...v3.2.0
[3.1.0]: https://github.com/ziii08/aksara-ocr/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/ziii08/aksara-ocr/compare/v2.12.0...v3.0.0
[2.12.0]: https://github.com/ziii08/aksara-ocr/compare/v2.11.0...v2.12.0
[2.11.0]: https://github.com/ziii08/aksara-ocr/compare/v2.10.0...v2.11.0
[2.10.0]: https://github.com/ziii08/aksara-ocr/compare/v2.9.1...v2.10.0
[2.9.1]: https://github.com/ziii08/aksara-ocr/compare/v2.9.0...v2.9.1
[2.9.0]: https://github.com/ziii08/aksara-ocr/compare/v2.8.0...v2.9.0
[2.8.0]: https://github.com/ziii08/aksara-ocr/compare/v2.5.0...v2.8.0
[2.5.0]: https://github.com/ziii08/aksara-ocr/releases/tag/v2.5.0
