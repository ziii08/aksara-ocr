# Evaluation

## NusaAksara (real pages, locked test set)

[NusaAksara](https://huggingface.co/datasets/NusaAksara/NusaAksara) (ACL 2025) has 816 Javanese
and 823 Sundanese line images from real documents with Unicode transcriptions. **Its license is
non-commercial: we use it only to measure, never to train, tune thresholds on, build language
models from, or redistribute.** 7 lines transcribed in Latin are left out.

```bash
python eval/fetch_nusaaksara.py                 # once, into data/nusaaksara/ (git-ignored)
python eval/lens_eval.py --script jawa --tag v25
python eval/lens_eval.py --script jawa --tag new --compare outputs/lens_eval/v25_jawa
```

`lens_eval.py` runs the full pipeline (what Lens returns) and reports:

- **chars**: 1 − edits / reference characters, ignoring whitespace and format characters, Jawa
  marks in the order of `orthography.canonical_sort_jawa`. Comparable with all earlier versions.
- **exact**: share of lines read without any error under the same normalisation.
- **literal**: the text as a person would copy it (spaces and ZWNJ count).
- **letters**: chars without punctuation and symbols. NusaAksara Sundanese labels often leave out a
  printed full stop or quote, so this shows how well the letters themselves are read.
- **writable**: share of outputs that the writing rules accept.
- `--compare`: change in chars with a 95% bootstrap interval resampled **by source document**
  (lines of one page are not independent).

Every metric is also reported per kind of document, from `eval/nusaaksara_groups.json` (judged by
eye, one line per document): standard print, bold old print, handwritten and letter charts.
**printed** (both kinds of print) is what the models are trained for. More than half of the
Javanese lines are handwritten; their numbers are reported but are not the target yet.

`eval/nusaaksara_eval.py` scores the old segmentation of the Flutter test app (modes `app` and
`direct`); kept for the history in the changelog.

## Development set (choose here, report on NusaAksara)

```bash
python eval/dev_eval.py --script jawa --tag v25                    # needs fetch_models.py --real-lines
python eval/dev_eval.py --script jawa --tag new --compare outputs/dev_eval/v25_jawa
```

The 600 validation lines of `data/jawa/real_lines/` (4 scanned books that are not in the training
set, 98.79% chars with V2.5) run through the same pipeline, with the same metrics and a bootstrap
resampled by book. Choose between variants (thresholds, decoder settings, checkpoints) here, then
report NusaAksara once. There is no Sundanese real-document development set yet; use the stress test
on unseen fonts.

## Synthetic stress test

```bash
python eval/synthetic_stress.py --script jawa --varied --mode auto --prep focus,frame,dots,light --tag v25
```

Sentences from the corpus *test* split rendered with every font (training fonts and the 20% held
out), as short words, single lines and paragraphs, in four conditions: clean, phone photo, dark
edge, photo of a screen. `--script-auto` lets the pipeline choose the script as Lens does.

## Other benches

- `eval/small_print.py`: how small and how blurred print may be, in every font (table below).
- `eval/seg_bench.py`: line finding on dense paragraphs of 1–12 lines.
- `eval/space_bench.py`: Sundanese word spaces at the points where long lines are cut.
- `tools/lint_labels.py`: training text against the writing rules.

## Accepting a new model or pipeline change

A change that alters what the OCR reads is chosen on the development set and accepted when, on
both scripts, NusaAksara chars (all lines and printed lines) do not drop (the 95% interval of the
change stays above −0.1 points), exact does not drop, the stress
test on unseen fonts does not drop, and short lines/single letters are not lost. Report the numbers
in the pull request.

## Small and blurred print

`eval/small_print.py`: three held-out lines per font (29 Javanese, 23 Sundanese fonts), as a photo with uneven light,
noise and JPEG. Size is the height of the ink of a line, blur the radius as a share of it. Chars correct in percent
with the V2.9 models, before and after lines are enlarged and sharpened ahead of the black-and-white step
(`clear_line`):

| size, px | blur | Jawa before | after | Sunda before | after |
|---:|---:|---:|---:|---:|---:|
| 60 | 0.02 | 92.7 | 92.7 | 99.7 | 99.7 |
| 32 | 0.02 | 89.4 | 91.8 | 99.2 | 99.5 |
| 24 | 0.02 | 85.9 | 89.5 | 97.9 | 99.4 |
| 18 | 0.02 | 71.7 | 83.8 | 94.7 | 98.5 |
| 14 | 0.02 | 53.6 | 68.1 | 85.3 | 94.8 |
| 60 | 0.06 | 62.9 | 68.2 | 82.2 | 93.4 |
| 32 | 0.06 | 57.4 | 65.1 | 78.1 | 92.1 |
| 60 | 0.09 | 22.4 | 41.7 | 12.1 | 68.0 |
| 32 | 0.09 | 19.9 | 40.4 | 5.7 | 59.5 |

Real lines stay the same within 0.1 points: dev set 98.91 -> 98.89 (285 lines), NusaAksara (report only, every fourth
image) Jawa 90.80 -> 90.80, Sunda 96.44 -> 96.49.

## Training runs after V2.5 (Javanese, not released)

V2.6 continues V2.5 with 48,501 instead of 19,030 scanned lines; V2.7 continues V2.6 with the corrected
training labels. 15 epochs each. Chars correct / lines or images exact, in percent:

| | V2.5 | V2.6 | V2.7 best (epoch 1) | V2.7 latest (epoch 15) |
|---|---:|---:|---:|---:|
| dev set, 570 checked lines | 98.79 / 70.5 | 98.88 / 73.5 | 98.91 / 73.3 | 98.76 / 71.6 |
| stress test, 264 images | 95.91 / 60.6 | 96.50 / 63.3 | 96.47 / 65.2 | 95.94 / 65.9 |
| stress test, 4 unseen fonts | 82.71 / 36.4 | 85.63 / 38.6 | 85.60 / 38.6 | 82.22 / 40.9 |
| NusaAksara (report only) | 91.07 / 24.6 | 91.20 / 24.2 | 91.23 / 24.6 | 91.45 / 25.5 |

V2.7 best and V2.6 cannot be told apart. More lines of the same books and cleaner labels no longer help on
scanned print; what remains is typefaces the model has not seen (Satatagama: 65%, at this size a broken
1 px outline that is hard to read by eye too). The stress test ran with
`--mode auto --prep focus,frame,dots,light --varied --per-font 1`.

## Do the converted fonts help? (short comparison before V2.8)

Three trainings of 2 epochs from the V2.5 weights, 15,000 rendered lines each (Jawa: plus the same 3,000 scanned
lines), LR 1e-4: **A** with the fonts used so far, **B** with the converted legacy fonts as well, **C** like B with
`RESTYLE_RATIO=0.3`. Stress test with `--per-font 3 --seed 128`, chars correct in percent:

| | images | V2.5 | A | B | C |
|---|---:|---:|---:|---:|---:|
| Jawa, unseen fonts | 238 | 83.49 | 83.82 | 83.88 | 83.89 |
| Jawa, converted fonts trained on in B and C | 252 | 88.93 | 89.47 | 92.17 | 91.88 |
| Jawa, dev set | 570 | 98.79 | 98.74 | 98.70 | 98.73 |
| Sunda, unseen fonts | 123 | 97.61 | 97.03 | 97.94 | 97.89 |
| Sunda, converted fonts trained on in B and C | 126 | 74.09 | 73.19 | 80.23 | 79.82 |

A to B on unseen fonts: Jawa +0.06 (95% interval over images -1.02..+1.07), Sunda +0.91 (+0.27..+2.09; three of
its four unseen fonts are one family). Restyling adds nothing, so it stays off. The unseen Javanese fonts were held
back by the page pipeline, not by the model: with the two fixes for lost and split lines V2.5 itself goes from 84.67
to 88.66 on them (another set of 80 images). The runs above were made before those fixes.

## V2.9 Sunda (released)

Ja (ᮏ) has two printed shapes. In one the top bar runs to the left, like za (ᮐ), and no training font had it, so V2.8 read
it as za. V2.9: V2.8 weights, 15 epochs at LR 2e-4 on 90,000 rendered lines, 30,680 of them in fonts with that shape
(`tools/make_font_variants.py`); best checkpoint: epoch 9. Chars correct / images or lines exact, in percent:

| | V2.8 | V2.9 | 95% interval of the gain in chars |
|---|---:|---:|---:|
| NusaAksara, 823 lines (report only) | 96.07 / 59.1 | 96.28 / 60.8 | +0.04..+0.43 |
| second shape of ja, 221 images | 98.43 / 52.9 | 99.63 / 84.2 | +1.04..+1.39 |
| - of these in fonts not trained on, 72 | 98.34 / 52.8 | 99.37 / 68.1 | +0.75..+1.34 |
| stress test, all fonts, 306 images | 98.03 / 66.0 | 98.44 / 76.8 | +0.26..+0.55 |
| - fonts without the second shape or conversion, 145 | 97.66 / 73.8 | 97.62 / 74.5 | -0.18..+0.09 |
| - converted fonts, 50 | 98.54 / 70.0 | 98.77 / 74.0 | +0.00..+0.51 |
| long lines cut in parts (`eval/space_bench.py`), exact of 80 | 43 | 56 | |

Of the 161 ja in the 221 images V2.8 reads 10 as ja and V2.9 all 161. Stress test: `--mode auto
--prep focus,frame,dots,light --varied`, `--per-font 2 --seed 229 --fonts variant_zja` (second shape) and `--per-font 1
--seed 228` (all fonts); the NusaAksara interval resamples documents. The 306 images are not the 193 of the V2.8 table,
because the test now includes the variant fonts.

The set keeps the script filter of V2.8. One trained on the readings of V2.9 dropped slightly more Latin (98% against 97% of
new rendered lines) but also a whole paragraph in the stress test (98.04% instead of 98.44%), so it was not used.

## V2.8 Sunda

V2.5 weights, 15 epochs at LR 2e-4 on 90,000 rendered lines, 19,304 of them in the converted fonts; the best checkpoint
is about epoch 6. Chars correct / images or lines exact, in percent:

| | V2.5 | V2.8 |
|---|---:|---:|
| NusaAksara, 823 lines (report only) | 95.85 / 57.8 | 96.07 / 59.1 |
| stress test, all fonts, 193 images | 89.64 / 56.5 | 97.82 / 76.2 |
| - fonts V2.5 was trained on, 109 | 97.83 / 78.0 | 97.02 / 78.0 |
| - converted fonts, new in the training, 44 | 64.79 / 13.6 | 98.86 / 77.3 |
| - fonts neither was trained on, 40 | 97.54 / 45.0 | 99.01 / 70.0 |
| long lines cut in parts (`eval/space_bench.py`), exact of 80 | 44 | 54 |

NusaAksara with the same script filter: +0.24 points (95% interval by document +0.01..+0.46). The stress test ran with
`--mode auto --prep focus,frame,dots,light --varied --per-font 1 --seed 228`, each set
with its own script filter. The loss on the fonts V2.5 knew comes from the new filter, not from the model: with the filter
of V2.5 the new model reads 97.93% there. The new filter drops one short image and one paragraph line, both in Carangcang
Tihang.

**Script filter.** Its training had used every font, also those that draw boxes, so boxes counted as aksara. Without them,
on 500 new Latin and 500 new aksara lines per script: Latin lines dropped, Jawa 87 -> 95%, Sunda 76 (V2.5) -> 95% (V2.8);
aksara lines kept 99% (Jawa) and 98-99% (Sunda). Compared with the V2.5 filter it costs
0.06 (Jawa) and 0.02 (Sunda) points on NusaAksara; the Javanese stress test goes from 95.31 to 95.40% (382 images).

The Javanese threshold (`--keep jawa=0.999`) was raised from 0.995 after both the synthetic lines (98.0% of the aksara
kept, 99.0% after) and the NusaAksara report (90.92%, 91.01% after) had been seen, so that Javanese figure is not fully
independent of the test set.
