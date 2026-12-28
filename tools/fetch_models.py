#!/usr/bin/env python3
"""Download released model sets (and the scanned-line images used for training) from GitHub Releases.

    python tools/fetch_models.py                 # default model set -> models/v2.8/
    python tools/fetch_models.py --set v2.5 --real-lines
    python tools/fetch_models.py --checkpoints         # Keras weights to fine-tune -> checkpoints/v2.8/

The code and the checksums are in aksara_ocr/download.py, so that an installed package can use them too.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aksara_ocr.download import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
