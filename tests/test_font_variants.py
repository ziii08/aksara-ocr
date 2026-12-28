"""tools/make_font_variants.py: ja with the bar of za."""
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_font_variants as mv  # noqa: E402

from training import generate_sequence as gs  # noqa: E402


def ink(font: Path, text: str):
    im = Image.new("L", (200, 160), 255)
    ImageDraw.Draw(im).text((60, 20), text, font=ImageFont.truetype(str(font), 90), fill=0)
    box = im.point(lambda v: 255 * (v < 128)).getbbox()
    return im.crop(box)


@pytest.mark.parametrize("name", ["NotoSansSundanese-Regular.ttf", "NotoSansSundanese-Bold.ttf", "Sun Sarip.ttf"])
def test_only_ja_changes(tmp_path, name):
    src = tmp_path / name
    shutil.copy(ROOT / "data/fonts/sunda" / name, src)
    out = mv.convert(src)
    assert out.name == mv.PREFIX + name
    old, new = ink(src, "\u1b8f"), ink(out, "\u1b8f")
    assert new.height == old.height
    top = new.crop((0, 0, new.width, 6)).point(lambda v: 255 * (v < 128)).getbbox()
    assert top[0] < 0.15 * new.width  # the bar now starts at the left
    for ch in "\u1b8a\u1b90\u1b94":
        assert ink(src, ch).tobytes() == ink(out, ch).tobytes()


def test_variant_follows_its_original():
    names = [f"{c}.ttf" for c in "abcdefghij"]
    fonts = [Path("/nowhere") / n for n in names] + [Path("/nowhere") / (gs.VARIANT_PREFIX + n) for n in ("a.ttf", "j.ttf")]
    gs_hash = gs._font_hash
    gs._font_hash = lambda p: p
    try:
        train, val = ([p.name for p in gs.font_split(fonts, s)] for s in ("train", "val"))
    finally:
        gs._font_hash = gs_hash
    assert train == names[:8] + [gs.VARIANT_PREFIX + "a.ttf"]
    assert val == names[8:] + [gs.VARIANT_PREFIX + "j.ttf"]
    assert mv.PREFIX == gs.VARIANT_PREFIX
