"""Training code paths that need TensorFlow (skipped when it is not installed: pip install -e ".[train]")."""
from pathlib import Path

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from aksara_ocr.scripts import SCRIPTS  # noqa: E402
from aksara_ocr.vocab import ScriptVocab  # noqa: E402
from training import train  # noqa: E402
from training.architecture import RNN_HEADS, create_model  # noqa: E402


@pytest.mark.parametrize("script", SCRIPTS)
def test_heads_and_output_shape(script):
    v = ScriptVocab(script)
    model, inference, base = create_model(v.num_classes, 512, 64, script)
    out = base(np.zeros((1, 64, 512, 1), np.float32))
    assert out.shape == (1, 128, v.num_classes + 1)
    lstms = [layer for layer in base.layers if layer.name.startswith("lstm")]
    assert len(lstms) == RNN_HEADS[script]["lstm_layers"]


def test_warm_start_maps_output_by_label_name(tmp_path: Path):
    v = ScriptVocab("sunda")
    old_labels = [l for l in v.labels if l not in ("punct_colon", "space")]
    old, _, _ = create_model(len(old_labels), 512, 64, "sunda")
    old(tf.zeros((1, 64, 512, 1)))
    path = tmp_path / "old.weights.h5"
    old.save_weights(str(path))
    new, _, _ = create_model(v.num_classes, 512, 64, "sunda")
    new(tf.zeros((1, 64, 512, 1)))
    train.load_weights_tolerant(new, path, "sunda", v, old_labels)
    x = np.random.default_rng(0).random((1, 64, 512, 1)).astype("float32")
    po, pn = old.base_model(x).numpy()[0], new.base_model(x).numpy()[0]
    keep = [v.labels.index(l) for l in old_labels] + [v.num_classes]
    np.testing.assert_allclose(pn[:, keep], po, atol=1e-4)


def test_width_gives_time_steps():
    model, _, base = create_model(ScriptVocab("sunda").num_classes, 768, 64, "sunda")
    assert base(np.zeros((1, 64, 768, 1), np.float32)).shape[1] == 192
