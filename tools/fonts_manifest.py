#!/usr/bin/env python3
"""Check the training fonts in data/fonts/<script>/ against data/fonts/manifest.json.

Only fonts whose license allows redistribution are committed. The others are listed in the
manifest (file name, SHA-256, copyright and license as stated in the font) so that anyone who
obtains them from their authors can drop them into data/fonts/<script>/ and get the same
training data. `--write` rebuilds the manifest from the fonts present (maintainers only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aksara_ocr.scripts import SCRIPTS  # noqa: E402

FONTS = ROOT / "data" / "fonts"
MANIFEST = FONTS / "manifest.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def name_record(path: Path, ids: tuple[int, ...]) -> str:
    from fontTools.ttLib import TTFont

    names = TTFont(path, lazy=True)["name"]
    for i in ids:
        value = names.getDebugName(i)
        if value:
            return " ".join(value.split())[:300]
    return ""


def write(manifest: dict) -> None:
    old = {f["file"]: f for f in manifest.get("fonts", [])}
    fonts = []
    for script in SCRIPTS:
        for path in sorted((FONTS / script).glob("*")):
            if path.suffix.lower() not in {".ttf", ".otf"} or path.name.startswith("legacy_"):  # made here
                continue
            key = f"{script}/{path.name}"
            entry = old.get(key, {"file": key, "license": "unknown", "redistributable": False, "source": None})
            entry.update(sha256=sha256(path), copyright=name_record(path, (0,)),
                         license_in_font=name_record(path, (13, 14)))
            fonts.append(entry)
    manifest["fonts"] = fonts
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(fonts)} fonts to {MANIFEST.relative_to(ROOT)}")


def check(manifest: dict) -> int:
    missing, bad = [], []
    for f in manifest["fonts"]:
        path = FONTS / f["file"]
        if not path.exists():
            missing.append(f)
        elif sha256(path) != f["sha256"]:
            bad.append(f["file"])
    for script in SCRIPTS:
        have = sum(1 for f in manifest["fonts"] if f["file"].startswith(script + "/") and (FONTS / f["file"]).exists())
        total = sum(1 for f in manifest["fonts"] if f["file"].startswith(script + "/"))
        print(f"{script}: {have}/{total} fonts present")
    for f in missing:
        print(f"  missing  {f['file']}  ({f['license']}; {f['copyright'][:70]})")
    for name in bad:
        print(f"  CHANGED  {name}: SHA-256 differs from the manifest, training data will not match")
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="rebuild the manifest from the fonts present")
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    if args.write:
        write(manifest)
    else:
        sys.exit(check(manifest))


if __name__ == "__main__":
    main()
