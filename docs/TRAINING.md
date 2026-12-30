# Training

One model per script, CRNN + CTC (`training/architecture.py`): six convolution blocks turn a
64×512 line image into 128 steps of features, a bidirectional LSTM reads them, and every step
outputs a probability for each label plus "blank". Jawa: Dense 512 + 2×BiLSTM(256), 91 labels.
Sunda: Dense 256 + 1×BiLSTM(128), 69 labels (with space and Latin punctuation).

## 1. Make a dataset

```bash
pip install -e ".[train]"          # TensorFlow, Pillow with Raqm, SciPy, fontTools
python tools/fonts_manifest.py     # which fonts you have (see data/fonts/README.md)
python tools/convert_legacy_fonts.py  # Unicode copies of the fonts on Latin key positions, if you have them
python tools/make_font_variants.py    # Sunda: copies of the fonts with the other printed shape of ja
python tools/fetch_models.py --real-lines   # Jawa only: scanned lines (167 MB), optional
python training/generate_sequence.py --script jawa --train-samples 100000 --val-samples 5000 \
    --natural-ratio 0.7 --seed 25
```

The generator refuses to run without Raqm: without text shaping, pasangan and sandhangan are drawn
in the wrong place and the labels stop matching the images. Where the lines come from:

| Source | Share (defaults) | |
|---|---|---|
| Text corpora, `data/<script>/corpus_v2/` | 70% (`--natural-ratio`) | NusaX sentences and Wikisource running text (`WIKISOURCE_RATIO` 0.8 of them) |
| Random syllables | 30% | hard negatives: rare letters, confusable pairs, every sandhangan/rarangken |
| Scanned lines (Jawa) | + 2 copies of each (`REAL_REPEAT`), fewer for books over `REAL_BOOK_CAP` lines | `data/jawa/real_lines/` |

80% of the rendered lines are drawn on a page and cut out and cleaned the way the OCR pipeline
does it (`REALISTIC_RATIO`, `training/realistic.py`); the rest go straight onto the canvas. A quarter of
those pages are photographed from far away, with lines of 14 to 30 px (`SMALL_RATIO`), and 30% are out of
focus (`BLUR_RATIO`); where the letters can no longer be told apart, the undamaged line is used. On top
come phone-camera degradations, old-print halftone, glyph thickening/thinning, neighbouring-line
clutter, letters missing from NusaX (`SPELLING_VARIATION_RATIO`) and a few letters swapped for their
usual misreading (`MINIMAL_PAIR_RATIO`). `RESTYLE_RATIO` (off) redraws lines as if from another
typeface; a short comparison showed no gain (docs/EVALUATION.md). 20% of the fonts are held out for validation
(`font_split`), so validation measures unseen typefaces.

`--other-samples N` adds N lines in each other script with empty labels, so that the model reads nothing in a related
script instead of guessing (Javanese and Balinese share many shapes). `other_read` in the training log is the share of
such validation lines in which it still reads something. `python eval/script_choice.py` measures what it is for: whether
script "auto" picks the right model.

Every line passes `aksara_ocr.orthography.check` before it is used: text that no font can draw
without a dotted circle (typos in sources, a pamaéh after a vowel) is skipped. Check a dataset
with `python tools/lint_labels.py --dataset data/dataset/jawa --script jawa`.

## 2. Train

```bash
python tools/fetch_models.py --checkpoints        # released Keras weights -> checkpoints/v3.1/{jawa,sunda,bali}.weights.h5
python training/train.py --script jawa --epochs 15 --lr 2e-4 \
    --initial-weights checkpoints/v3.1/jawa.weights.h5                    # warm start (optional)
```

- Online augmentation every epoch, Adam with EMA weights, warm-up then cosine decay.
- The checkpoint kept as "best" is the one with the lowest character error rate, not the lowest loss: on the
  validation renders (Sunda), or the geometric mean of the renders and the scanned validation lines (Jawa).
- `--resume` continues an interrupted run (weights, schedule step, best CER from `train_state.json`).
  `--initial-weights` starts a new schedule from another run; layers whose shape changed (a
  different number of labels) are initialised fresh.
- `--time-limit-hours` fits the number of epochs into a time budget (Kaggle/Colab sessions).
- `--initial-labels` gives the labels.json of `--initial-weights` when it is not next to the file.
  When the label list changed (a class was added), the output layer is rebuilt per label by name:
  old labels keep their weights, only new ones start fresh.
- `--mixed-precision` (or `MIXED_PRECISION=1`): float16 compute on tensor-core GPUs (T4); weights,
  logits and the CTC loss stay float32. Measure the speed and the CER against a float32 run once.
- `IMG_WIDTH=768` (environment, for the generator *and* training): 192 CTC steps instead of 128, so
  long lines keep more detail. A dataset made at one width cannot train another.
- Outputs in `checkpoints/<script>/`: `crnn_checkpoint.weights.h5` (best), `latest_checkpoint.weights.h5`,
  `training_log.csv`, `labels.json`, `aksara_crnn.tflite` (best) and `aksara_crnn_latest.tflite`.

`training/run_all.sh jawa` does both steps and only regenerates the dataset when the generator,
corpora, fonts or settings changed (`training/dataset_config.py`).

## 3. On a free GPU (Colab)

A T4 takes about 10 minutes per Jawa epoch (143k lines) and 7 minutes per Sunda epoch. Keep the
dataset and checkpoints on Google Drive so a disconnected session can resume:

```python
from google.colab import drive; drive.mount('/content/drive')
D = '/content/drive/MyDrive/aksara_ocr'
!git clone --depth 1 https://github.com/ziii08/aksara-ocr.git /content/aksara-ocr
%cd /content/aksara-ocr
!pip install -q -e ".[train]"
# generate once on a CPU runtime and store it:   tar cf $D/dataset_jawa.tar -C data/dataset jawa
!mkdir -p data/dataset && tar xf {D}/dataset_jawa.tar -C data/dataset
!python training/train.py --script jawa --epochs 15 --lr 2e-4 --resume --save-dir {D}/jawa
```

Run the training in the background (`subprocess.Popen`, `PYTHONUNBUFFERED=1`, log to Drive) and
print its progress from the notebook, so the session stays attached; `--resume` picks up after a
disconnect.

## 4. Use the model

```bash
mkdir -p models/mine
cp checkpoints/jawa/aksara_crnn_latest.tflite models/mine/aksara_jawa_ocr.tflite
cp checkpoints/jawa/labels.json models/mine/labels_jawa.json
python tools/train_script_filter.py --model-set mine     # non-aksara line filter for these models
python eval/lens_eval.py --script jawa --set mine --tag mine --compare outputs/lens_eval/<previous>_jawa
```

Pick between the best and the last epoch with the evaluators (docs/EVALUATION.md); for V2.5 the
last epoch read real pages better for both scripts.
