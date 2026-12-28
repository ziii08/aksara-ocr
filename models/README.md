# Model sets

A model set is a folder here with, for one or both scripts:

    aksara_<script>_ocr.tflite   # input [1, 64, 512, 1] float32 (white ink on black), output [1, 128, classes+1] softmax
    labels_<script>.json         # class_names (index order; blank = last), label_to_char
    script_filter.json           # optional: non-aksara line filter trained for these models
    info.json                    # optional: {"label": "V2.8", "default": true, "order": 0}

Download the released set:

```bash
python tools/fetch_models.py            # -> models/v2.8/
```

Or point `AKSARA_MODELS` at other folders (separated by `:`). Lens, the CLI and the evaluators
list every set they find; the one marked `default` (else the first by name) is used when none is
given. A checkpoint from training becomes a set with `tools/convert_ckpt.py` plus the
`labels.json` that training writes (rename it to `labels_<script>.json`).

What the models were trained on, how well they read, and the terms of the released weights:
[docs/MODEL_CARD.md](../docs/MODEL_CARD.md).
