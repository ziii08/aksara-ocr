#!/usr/bin/env bash
# Generate a dataset and train one script's model.
#
#   training/run_all.sh jawa          # or: sunda
#
# Outputs: data/dataset/<script>/ (images, git-ignored) and checkpoints/<script>/ (weights,
# training_log.csv, labels.json, aksara_crnn.tflite). Nothing outside this repository is touched.
# A real run needs a GPU (Colab/Kaggle, see docs/TRAINING.md); on a laptop use small numbers:
#   TRAIN_SAMPLES=500 VAL_SAMPLES=100 EPOCHS=1 training/run_all.sh sunda
set -euo pipefail

SCRIPT="${1:-${SCRIPT:-}}"
if [ "$SCRIPT" != "jawa" ] && [ "$SCRIPT" != "sunda" ]; then
    echo "usage: $0 jawa|sunda" >&2
    exit 2
fi
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
DATASET_DIR="${DATASET_DIR:-$REPO_DIR/data/dataset/$SCRIPT}"
SAVE_DIR="${SAVE_DIR:-$REPO_DIR/checkpoints/$SCRIPT}"

TRAIN_SAMPLES="${TRAIN_SAMPLES:-100000}"
VAL_SAMPLES="${VAL_SAMPLES:-5000}"
EPOCHS="${EPOCHS:-25}"
LR="${LR:-5e-4}"
RESUME="${RESUME:-1}"
CLEAN_DATASET="${CLEAN_DATASET:-0}"
FORCE_REGENERATE="${FORCE_REGENERATE:-0}"
INITIAL_WEIGHTS="${INITIAL_WEIGHTS:-}"
NATURAL_RATIO="${NATURAL_RATIO:-0.7}"
SEED="${SEED:-25}"
# Data knobs read by training/generate_sequence.py from the environment (docs/TRAINING.md).
export LIGHT_BG_RATIO="${LIGHT_BG_RATIO:-0.0}"                 # inference is always white-on-black
export CONTINUOUS_RATIO="${CONTINUOUS_RATIO:-0.75}"            # Jawa: share of no-space (printed) lines
export INFERENCE_LIKE_RATIO="${INFERENCE_LIKE_RATIO:-0.35}"    # share passed through inference-style preprocess
export GLYPH_VARIATION_RATIO="${GLYPH_VARIATION_RATIO:-0.35}"  # stroke weight / slant variation
export CLUTTER_RATIO="${CLUTTER_RATIO:-0.15}"                  # neighbour-line fragments / side bars
export SPELLING_VARIATION_RATIO="${SPELLING_VARIATION_RATIO:-1.0}"  # letters rare in NusaX: pepet, dda, murda / é
export REALISTIC_RATIO="${REALISTIC_RATIO:-0.8}"               # rendered on a page and cleaned like inference
export WIKISOURCE_RATIO="${WIKISOURCE_RATIO:-0.8}"             # share of corpus lines from Wikisource
export OLD_PRINT_RATIO="${OLD_PRINT_RATIO:-0.35}"              # halftone paper / slanted old type
export REAL_REPEAT="${REAL_REPEAT:-2}"                         # copies of each scanned line (data/<script>/real_lines)
export REAL_BOOK_CAP="${REAL_BOOK_CAP:-2400}"                 # lines per book before its copies are scaled down
export MINIMAL_PAIR_RATIO="${MINIMAL_PAIR_RATIO:-0.1}"         # letters swapped for their usual misreading
export SMALL_RATIO="${SMALL_RATIO:-0.25}"                      # realistic lines photographed from far away (14-30 px)
export BLUR_RATIO="${BLUR_RATIO:-0.3}"                         # realistic lines out of focus
export RESTYLE_RATIO="${RESTYLE_RATIO:-0.0}"                   # another typeface by distortion: no gain measured

echo "== $SCRIPT: $TRAIN_SAMPLES train / $VAL_SAMPLES val samples, $EPOCHS epochs, lr $LR, seed $SEED"
echo "   dataset $DATASET_DIR"
echo "   checkpoints $SAVE_DIR"
"$PYTHON" "$REPO_DIR/tools/fonts_manifest.py" || true

# The dataset is reused only if it was made with the same settings (generator code, corpus,
# fonts, knobs); otherwise it is rebuilt. FORCE_REGENERATE=1 always rebuilds.
CONFIG_HASH="$("$PYTHON" "$REPO_DIR/training/dataset_config.py" "$SCRIPT" "$TRAIN_SAMPLES" "$VAL_SAMPLES" "$NATURAL_RATIO" "$SEED")"
if [ "$CLEAN_DATASET" = "1" ]; then
    rm -rf "$DATASET_DIR"
fi
if [ "$FORCE_REGENERATE" = "1" ] || [ ! -f "$DATASET_DIR/metadata.json" ] \
        || [ "$(cat "$DATASET_DIR/config_hash" 2>/dev/null)" != "$CONFIG_HASH" ]; then
    echo "[1/2] generating images"
    rm -rf "$DATASET_DIR"
    "$PYTHON" "$REPO_DIR/training/generate_sequence.py" --script "$SCRIPT" \
        --train-samples "$TRAIN_SAMPLES" --val-samples "$VAL_SAMPLES" \
        --natural-ratio "$NATURAL_RATIO" --seed "$SEED" --output-dir "$DATASET_DIR"
    echo "$CONFIG_HASH" > "$DATASET_DIR/config_hash"
else
    echo "[1/2] reusing $DATASET_DIR (same settings, hash $CONFIG_HASH)"
fi

echo "[2/2] training"
TRAIN_ARGS=(--script "$SCRIPT" --epochs "$EPOCHS" --lr "$LR" --data-dir "$DATASET_DIR" --save-dir "$SAVE_DIR")
if [ "$RESUME" = "1" ]; then
    TRAIN_ARGS+=(--resume)
fi
if [ -n "$INITIAL_WEIGHTS" ]; then
    TRAIN_ARGS+=(--initial-weights "$INITIAL_WEIGHTS")
fi
"$PYTHON" "$REPO_DIR/training/train.py" "${TRAIN_ARGS[@]}"
echo "done: $SAVE_DIR/aksara_crnn.tflite + labels.json"
