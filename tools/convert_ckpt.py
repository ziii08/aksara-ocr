#!/usr/bin/env python3
"""Convert a training checkpoint (.weights.h5) to TFLite, exactly like training/train.py does
(on the CPU; Jawa with dynamic-range quantisation, Sunda in float32).

    python tools/convert_ckpt.py jawa checkpoints/jawa/latest_checkpoint.weights.h5 models/mine/aksara_jawa_ocr.tflite
"""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # LSTMs built with a GPU become CuDNN ops TFLite cannot convert
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tensorflow as tf  # noqa: E402

from aksara_ocr.vocab import ScriptVocab  # noqa: E402
from training.architecture import create_model  # noqa: E402
from training.train import IMG_HEIGHT, IMG_WIDTH  # noqa: E402


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    script, weights, out = sys.argv[1:4]
    vocab = ScriptVocab(script)
    training_model, inference_model, _ = create_model(vocab.num_classes, IMG_WIDTH, IMG_HEIGHT, script)
    training_model(tf.zeros((1, IMG_HEIGHT, IMG_WIDTH, 1)))
    training_model.load_weights(weights)
    conv = tf.lite.TFLiteConverter.from_keras_model(inference_model)
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    if script != "sunda":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    blob = conv.convert()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(blob)
    print(f"{script}: {len(blob) / 1024:.1f} KB -> {out}")


if __name__ == "__main__":
    main()
