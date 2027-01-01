# Training fonts

Images for training are rendered with many Javanese, Sundanese and Balinese fonts, because real books, signs
and screens use many typefaces. Only fonts whose license allows redistribution are kept in this
repository:

| File | License | Copyright (as stated in the font) |
|---|---|---|
| `bali/GodyaDisplayBalinese-Regular.ttf` | OFL-1.1 | Copyright © 2025 by Yunita Virayani |
| `bali/Kadiri.ttf`, `bali/PustakaBali.ttf`, `bali/Vimala.ttf` | OFL-1.1 | Copyright 2020 Aditya Bayu Perdana |
| `bali/NotoSansBalinese-Bold.ttf`, `bali/NotoSansBalinese-Regular.ttf` | OFL-1.1 | Copyright 2020 Google LLC |
| `bali/NotoSerifBalinese-Regular.ttf` | OFL-1.1 | Copyright 2017 Google Inc. |
| `jawa/ARDemakbeta-Regular.ttf` | Apache-2.0 | AR Demak beta (c) 2021 Arif Budiarto (arif@budiarto.id) ---------------------------------------------------------------------------------------------- <PERHATIAN> { Bhinneka } mengandung: 1) modifikasi glif dari { Open Sans } oleh Google Inc. yang dirilis dengan Lisensi Apache, Versi 2.0 sebagai pen |
| `jawa/NotoSansJavanese-Bold.ttf` | OFL-1.1 | Copyright 2018 Google Inc. All Rights Reserved. |
| `jawa/NotoSansJavanese-Regular.ttf` | OFL-1.1 | Copyright 2022 The Noto Project Authors (https://github.com/notofonts/javanese) |
| `jawa/Sehulbari.ttf` | Apache-2.0 | Sehulbari (c) 2021 Arif Budiarto (arif@budiarto.id) ---------------------------------------------------------------------------------------------- <PERHATIAN> { Sehulbari } mengandung: 1) modifikasi glif dari { Open Sans } oleh Google Inc. yang dirilis dengan Lisensi Apache, Versi 2.0 sebagai pengis |
| `jawa/TuladhaJejegOT-Regular.ttf` | OFL-1.1 | Copyright 2011-2013 Tuladha Jejeg R.S. Wihananto, Copyright 2022 Fadhl Haqq (https://www.github.com/akufadhl/Tuladha-Jejeg-OT) |
| `jawa/TuladhaJejeg_gr.ttf` | OFL-1.1 | Copyright (c) 2011-2013 R.S. Wihananto. |
| `sunda/AwiGombong.ttf` | OFL-1.1 | Copyright (c) 2022, Rizal Budi Leksono |
| `sunda/NotoSansSundanese-Bold.ttf` | OFL-1.1 | Copyright 2017 Google LLC. All Rights Reserved. |
| `sunda/NotoSansSundanese-Regular.ttf` | OFL-1.1 | Copyright 2022 The Noto Project Authors (https://github.com/notofonts/sundanese) |
| `sunda/Sun Sarip.ttf` | CC-BY-SA-4.0 | CC BY-SA 4.0 |

License texts: [`licenses/OFL-1.1.txt`](licenses/OFL-1.1.txt) (SIL Open Font License 1.1, the
copyright line of each font is in the table above and in the font itself),
[`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt), and
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) for Sun Sarip (Komunitas Wikipédia
Sunda). The fonts are unmodified. Reserved Font Names (for example "Awi Gombong Sunda") stay with
their authors.

## The other fonts

**With thanks to Rizal Budi Leksono**, who gave written permission (30 December 2026) to use Carangcang Tihang,
Carangcang Tihang Kuna, Caringin, Gede Pangrango and Hanjuang to develop these OCR models. The permission is for this
project; the font files are not in this repository, so ask the author before you use them.

**With thanks to Satatagama Studio**, who gave written permission (1 January 2027) to use the Javanese font
**SATATAGAMA** for these OCR models. The font names Apri Nugroho and Bagus Satatagama as its designers. So far it
is a test font: no released model was trained on it. The file is not in this repository either.

The released models were also trained with 30 more fonts whose licenses do not allow us to
share them (all rights reserved, freeware without a redistribution grant, CC BY-NC-ND).
[`manifest.json`](manifest.json) lists every font with its SHA-256, the copyright and license
text found in the font, and whether the generator uses it. If you obtain a font from its author,
put it in `data/fonts/<script>/` and check it:

```bash
python tools/fonts_manifest.py
```

Fonts from before Unicode keep their aksara on Latin key positions and draw boxes for Unicode text.
`python tools/convert_legacy_fonts.py` writes Unicode copies (`legacy_*`) of 15 such fonts next to
them; the generator uses the copies. They stay under the terms of the originals and are not in git.

The Sundanese letter ja has two printed shapes, and all these fonts draw the same one.
`python tools/make_font_variants.py` writes copies with the other one (`variant_zja_*`), also only local. A copy is
trained on or held out like its original.

Training works with only the committed fonts; the models will then see fewer typefaces and do
somewhat worse on unusual fonts. Font licenses that allow "personal use" may not cover training
a model that you distribute: read them.
