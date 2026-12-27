"""Turn old aksara fonts that sit on Latin key positions into Unicode fonts.

Many Javanese and Sundanese fonts put their letters on the codes of Latin letters: `k` draws ka, `K`
its pasangan. Asked for Unicode text they draw boxes, so the generator used to skip them. This tool
writes a copy with a Unicode cmap and the OpenType rules the script needs (Javanese pasangan, lower
marks under a pasangan, joined marks; the text shaper itself moves taling and paneleng to the front).
The copy works like any other font in the generator and the tests.

A character whose picture is missing or doubtful in a font is left out of its table below; the
generator then does not use the font for text with that character. The copies fall under the terms
of the originals: keep them local (git ignores them).

    python tools/convert_legacy_fonts.py        # data/fonts/<script>/<name> -> legacy_<name>
"""
from __future__ import annotations

import argparse
import io
from dataclasses import dataclass, field
from pathlib import Path

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
from fontTools.ttLib.tables._g_l_y_f import Glyph

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Layout:
    """Which Latin code draws which character."""
    chars: dict[str, str]
    pasangan: dict[str, str] = field(default_factory=dict)
    side: str = ""  # pasangan that stand on the line; all others hang below it
    lower: dict[str, str] = field(default_factory=dict)  # the mark below a hanging pasangan
    joined: dict[str, str] = field(default_factory=dict)  # two marks drawn as one glyph
    joined_lower: dict[str, str] = field(default_factory=dict)


def _pairs(chars: str, codes: str) -> dict[str, str]:
    return dict(zip(chars, codes, strict=True))


# --- Javanese: the layout of Hanacaraka (2005), also used by the Genk Kobra fonts
_JAWA = Layout(
    chars=_pairs("ꦲꦤꦕꦫꦏꦢꦠꦱꦮꦭꦥꦝꦗꦪꦚꦩꦒꦧꦛꦔ", "ancrkftswlpdjyvmgbqz")
    | _pairs("ꦉꦊꦄꦆꦈꦌꦎ", "xXAIUEO") | _pairs("ꦑꦓꦘꦟꦡꦦꦨꦯ", "@&^!#%*$")
    | {"ꦶ": "i", "ꦸ": "u", "ꦺ": "[", "ꦻ": "{", "ꦼ": "e", "ꦴ": "o", "ꦁ": "=", "ꦂ": "/", "ꦃ": "h", "꦳": "+",
       "ꦽ": "}", "ꦾ": "-", "ꦿ": "]", "꧀": "\\", "꧇": ":", "꧈": ",", "꧉": ".", "꧋": "?", " ": " "}
    | _pairs("꧐꧑꧒꧓꧔꧕꧖꧗꧘꧙", "0123456789"),
    pasangan=_pairs("ꦲꦤꦕꦫꦏꦢꦠꦱꦮꦭꦥꦝꦗꦪꦚꦩꦒꦧꦛꦔ", "HNCRKFTSWLPDJYVMGBQZ"),
    side="ꦲꦱꦥ",
    lower={"ꦸ": "|", "ꦿ": "`", "ꦽ": "~", "ꦾ": "\xc2"},
    joined={"ꦼꦁ": "_", "ꦿꦸ": "("},
    joined_lower={"ꦿꦸ": ")"},
)
_HANACARAKA = Layout(  # these codes hold other pictures in the Genk Kobra fonts
    _JAWA.chars, _JAWA.pasangan, _JAWA.side, _JAWA.lower,
    _JAWA.joined | {"ꦶꦁ": "\xc5", "ꦼꦂ": "\xd0", "ꦴꦁ": "\xce", "ꦾꦸ": "\xdb"},
    _JAWA.joined_lower | {"ꦾꦸ": "\xdc"},
)

# --- Sundanese: the same idea, each font with codes of its own
_SUNDA = (_pairs("ᮊᮌᮎᮏᮒᮓᮔᮕᮖᮗᮘᮙᮚᮛᮜᮝᮞᮠᮤᮥᮨᮧ", "kgcjtdnpfvbmyrlwshiueo")
          | _pairs("᮰᮱᮲᮳᮴᮵᮶᮷᮸᮹", "0123456789") | {" ": " "})
_NGALAGENA = _SUNDA | _pairs("ᮃᮄᮅᮇᮈᮍᮑᮋᮟᮀᮁᮂᮡᮢᮣ᮪", "AIUOEGJqxNQHYRL;")
_PUNCTUATION = {c: c for c in ".,-?!"}

SCRIPT_TAGS = {"jawa": "java", "sunda": "sund"}
LAYOUTS: dict[str, dict[str, Layout]] = {
    "jawa": {name: _JAWA for name in (
        "Adipati_Genk.ttf", "GEKA.ttf", "Genk-Kobra_Elysanti_rev.ttf", "Genk-Kobra_Java_rev.ttf",
        "Genk-Kobra_Jawa_rev.ttf", "Genk-Kobra_JeJe_Rev.ttf", "Genk-Kobra_ndomblong_Rev.ttf",
        "Java_Genk-Kobra_Rev.ttf", "gerbangpraja.ttf")} | {"Hanacaraka_Normal.ttf": _HANACARAKA},
    "sunda": {
        "Ngalagena.ttf": Layout(_NGALAGENA | {"ᮐ": "z"}),
        "Sundara-Latin 1.1.ttf": Layout(_NGALAGENA | {"ᮆ": "{", "ᮉ": "}", "ᮦ": "[", "ᮩ": "]"}),
        "Sundakelapa.otf": Layout(
            _SUNDA | _PUNCTUATION | _pairs("ᮃᮄᮅᮆᮇᮈᮉᮍᮑᮋᮟᮐᮀᮁᮂᮡᮢᮣ᮪ᮦᮩ", "aIUFPDANYqXzGRHJQLxEO"),
            joined={"ᮣᮥ": "V", "ᮢᮥ": "W", "ᮡᮥ": "Z"}),
        "MalayaNgacarakan.ttf": Layout(
            _SUNDA | _PUNCTUATION | _pairs("ᮃᮄᮅᮍᮑᮋᮟᮀᮁᮂᮡᮢᮣ᮪ᮦᮩ", "aIUGJqxNQHYRL;[]")),
        "Bahnoo pakuan.otf": Layout(
            _SUNDA | _PUNCTUATION | _pairs("ᮃᮄᮅᮆᮇᮈᮉᮍᮑᮀᮁᮂᮡᮢᮣ᮪ᮦᮩ", "aIU{OE}GJNQHYRL;[]")),
    },
}


def convert(source: Path, target: Path, script: str, layout: Layout) -> list[str]:
    """Write the Unicode copy; returns the characters the font turned out to have no drawing for."""
    font = TTFont(source)
    if "glyf" in font:  # plain glyph names: some of the old ones are not allowed in feature code
        font["post"].formatType = 3.0
        plain = io.BytesIO()
        font.save(plain)
        font = TTFont(plain)
    old, glyphs = font.getBestCmap(), font.getGlyphSet()

    def glyph(code: str) -> str | None:
        name = old.get(ord(code))
        if name is None or code == " ":
            return name
        pen = BoundsPen(glyphs)
        glyphs[name].draw(pen)
        return name if pen.bounds else None

    chars = {ch: glyph(code) for ch, code in layout.chars.items()}
    pasangan = {ch: glyph(code) for ch, code in layout.pasangan.items()}
    missing = [ch for ch, name in chars.items() if name is None] + ["꧀" + ch for ch, name in pasangan.items() if name is None]
    chars = {ch: name for ch, name in chars.items() if name}
    pasangan = {ch: name for ch, name in pasangan.items() if name and ch in chars}
    joined = {m: glyph(code) for m, code in layout.joined.items() if glyph(code) and all(c in chars for c in m)}
    low = {chars[m]: glyph(code) for m, code in layout.lower.items() if m in chars and glyph(code)}
    low |= {joined[m]: glyph(code) for m, code in layout.joined_lower.items() if m in joined and glyph(code)}

    if "glyf" in font:  # Ngalagena draws a hairline for the space
        font["glyf"][chars[" "]] = Glyph()

    table = CmapSubtable.newSubtable(4)
    table.platformID, table.platEncID, table.language = 3, 1, 0
    table.cmap = {ord(ch): name for ch, name in chars.items()}
    font["cmap"] = newTable("cmap")
    font["cmap"].tableVersion, font["cmap"].tables = 0, [table]
    for tag in ("GSUB", "GPOS", "GDEF", "kern", "DSIG", "morx", "mort"):
        if tag in font:
            del font[tag]

    # the script tag makes HarfBuzz use its rules for this script (without it: no pasangan, taling not moved)
    fea = ["languagesystem DFLT dflt;", f"languagesystem {SCRIPT_TAGS[script]} dflt;"]
    if pasangan:
        fea += ["feature blwf {", *(f"sub {chars['꧀']} {chars[ch]} by {name};" for ch, name in pasangan.items()), "} blwf;"]
    fea.append(f"feature ccmp {{ sub {chars[' ']} by {chars[' ']}; }} ccmp;")  # a script tag needs a rule to be kept
    if joined:
        fea += ["lookup JOIN {", *(f"sub {' '.join(chars[c] for c in m)} by {name};" for m, name in joined.items()), "} JOIN;",
                "feature blws { lookup JOIN; } blws;"]
    if low:
        hanging = " ".join(name for ch, name in pasangan.items() if ch not in layout.side)
        above = " ".join(chars[c] for c in "ꦶꦼꦁꦂ꦳" if c in chars)
        fea += ["lookup LOW {", *(f"sub {a} by {b};" for a, b in low.items()), "} LOW;",
                f"@hanging = [{hanging}]; @above = [{above}]; @low = [{' '.join(low)}];",
                "feature blws { lookup BELOW { sub @hanging @low' lookup LOW; sub @hanging @above @low' lookup LOW; } BELOW; } blws;"]
    # every glyph is a "base": the shaper must keep the widths the designer gave the marks
    fea.append(f"table GDEF {{ GlyphClassDef [{' '.join(n for n in font.getGlyphOrder() if n != '.notdef')}], , , ; }} GDEF;")
    addOpenTypeFeaturesFromString(font, "\n".join(fea))
    font.save(target)
    return missing


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fonts", type=Path, default=ROOT / "data" / "fonts", help="folder with jawa/ and sunda/")
    a = ap.parse_args()
    for script, layouts in LAYOUTS.items():
        for name, layout in layouts.items():
            source = a.fonts / script / name
            if not source.exists():
                print(f"{script}/{name}: not here, skipped")
                continue
            target = source.with_name(f"legacy_{name}")
            missing = convert(source, target, script, layout)
            print(f"{script}/{name} -> {target.name}" + (f", without {' '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
