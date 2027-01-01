# Aksara OCR

**Open-source OCR for Javanese (ꦲꦤꦕꦫꦏ), Sundanese (ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ) and Balinese (ᬅᬓ᭄ᬱᬭ ᬩᬮᬶ) script.** Point it at a photo,
a screenshot or a scan, get Unicode text you can copy, from a single word to a page.

[Bahasa Indonesia](https://github.com/ziii08/aksara-ocr/blob/main/README.id.md) · [Model card](https://github.com/ziii08/aksara-ocr/blob/main/docs/MODEL_CARD.md) · [Training](https://github.com/ziii08/aksara-ocr/blob/main/docs/TRAINING.md) ·
[Evaluation](https://github.com/ziii08/aksara-ocr/blob/main/docs/EVALUATION.md) · [Writing rules](https://github.com/ziii08/aksara-ocr/blob/main/docs/ORTHOGRAPHY.md) · [Contributing](https://github.com/ziii08/aksara-ocr/blob/main/CONTRIBUTING.md)

**Try it in the browser**: https://huggingface.co/spaces/ziii08/aksara-ocr. Nothing to install; it runs on your device
and the image is not uploaded ([how it is built](https://github.com/ziii08/aksara-ocr/blob/main/web/README.md)).

## Examples

**A Javanese book page**, public domain, from a book the model was not trained on. Two of three lines are read exactly;
in the second the full stop (꧉) comes out twice.

![Three lines of a scanned Javanese book, and the same lines highlighted](https://raw.githubusercontent.com/ziii08/aksara-ocr/main/docs/images/jawa-book.jpg)

```
꧋ꦱꦤꦗꦤ꧀ꦗꦸꦫꦁꦔꦺꦗꦼꦫꦺꦴꦭꦤ꧀ꦚꦩꦂꦫꦶꦧꦔꦼꦠ꧀ꦲꦺꦮꦢꦺꦤꦺꦲꦺꦴꦫꦢꦶꦥꦶꦏꦶꦂ꧉
ꦱꦪꦃꦲꦺꦴꦫꦏꦲꦺꦠꦸꦁ꧉꧉ꦱꦶꦁꦢꦶꦥꦤ꧀ꦢꦼꦁꦩꦸꦁꦕꦼꦩ꧀ꦥꦺꦤꦺ꧈ꦏꦁꦩꦲꦸꦤꦺꦏꦠꦿꦶꦮꦭ꧀
ꦱꦲꦶꦏꦶꦏꦼꦠꦼꦩꦸꦩꦤꦺꦃ꧉
```

**A tilted page in Sundanese** (made-up photo). All four lines are read exactly.

![A sheet of Sundanese text lying askew on a table, and its lines highlighted](https://raw.githubusercontent.com/ziii08/aksara-ocr/main/docs/images/sunda-photo.jpg)

```
ᮝᮤᮜᮥᮏᮨᮀ ᮞᮥᮙ᮪ᮕᮤᮀ
ᮠᮚᮥ ᮅᮛᮀ ᮓᮤᮃᮏᮁ ᮙᮎ
ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ
ᮒᮤ ᮃᮚᮩᮔ
```

## Accuracy

| NusaAksara (real documents) | characters correct | lines exactly right |
|---|---:|---:|
| Javanese, printed, 315 lines | **95.6%** | 32.4% |
| Javanese, handwritten, 470 lines | 90.4% | 24.5% |
| Sundanese, printed, 823 lines | **96.5%** | 61.4% |
| Balinese, printed, 445 lines | **97.7%** | 50.6% |

The models are trained for printed text; handwriting is read but not targeted yet. All 809 Javanese
lines: 92.7% / 28.3%. The Balinese lines are
long, 49 characters on average, so fewer of them are free of any error. Sundanese labels often leave out printed punctuation; the letters alone are
97.9% correct. On 543 checked lines of other scanned Javanese books (development set): 99.0% / 73.3%.

General-purpose models do far worse on these scripts: in the NusaAksara paper GPT-4o, Gemini 1.5
Flash and PP-OCRv3 have character error rates above 100%.

## Quick start

```bash
pip install aksara-ocr   # numpy, opencv-python-headless, ai-edge-litert
aksara-ocr photo.jpg             # prints the text; --script jawa|sunda|bali, --json for boxes
```

The first run downloads the V3.1 models (16 MB, checksums verified) to your user cache; `aksara-ocr --download`
does only that. The web app, training and evaluation need the repository:

```bash
git clone https://github.com/ziii08/aksara-ocr.git && cd aksara-ocr
pip install -e .
python tools/fetch_models.py     # models -> models/v3.1/
python lens/server.py            # Aksara Lens web app on http://127.0.0.1:8765
```

From Python:

```python
import cv2
from aksara_ocr.pipeline import ocr_image

result = ocr_image(cv2.imread("photo.jpg", cv2.IMREAD_GRAYSCALE))   # script="auto"
print(result["script"], result["text"])
for line in result["lines"]:
    print(line["box"], line["conf"], line["text"])
```

**Aksara Lens** works like Google Lens: point the camera at a text, and the lines it read light up on the photo;
select letters or whole lines and copy them. Letters it is unsure of are yellow, with the other readings to choose from. It runs on your machine; open it from your
phone over a private network (`--tailscale`). Images are not stored unless you start it with `--log`
or press **Simpan koreksi**, which keeps that photo with the text you corrected, on your machine, as test
data (`tools/export_corrections.py`).

## How it works

1. **Page cleanup**: crop to the bright panel of a screen photo, remove dark edges, halftone dots and
   uneven light (`aksara_ocr/pipeline.py`).
2. **Lines**: projection profiles, splitting at gaps and at the repeat period of dense paragraphs;
   very long lines are cut, and Sundanese word spaces at a cut are read again.
3. **Recognition**: a CRNN (CNN + BiLSTM, CTC) per script, 64×512 input, TFLite, ~5 MB.
4. **Writing rules**: if the most likely reading is something no font can draw (a pangkon after a
   vowel, two finals on a letter, ...), the decoder picks the most likely reading that can be
   written ([docs/ORTHOGRAPHY.md](https://github.com/ziii08/aksara-ocr/blob/main/docs/ORTHOGRAPHY.md)).
5. **Script and noise**: the models read the page, the one that is surer and whose letters follow each other as in real text wins,
   and single lines can go to another script on mixed pages; lines that look like Latin text (menus, dates, captions) are
   dropped by a small classifier.

The models are trained on rendered lines (NusaX and Wikisource text, 40 fonts, phone-photo,
screen and old-print degradations) plus 19,000 scanned lines from public-domain Javanese books
with Wikisource transcriptions.

## Repository

```
aksara_ocr/   the library: vocab, writing rules, decoding, recognizer, page pipeline, CLI
lens/         Aksara Lens web app (stdlib HTTP server + one HTML page)
training/     dataset generator and CRNN training (TensorFlow)
eval/         NusaAksara and synthetic stress evaluation
tools/        fonts manifest, label lint, model download/conversion, Wikisource scan tools
data/         text corpora, scan transcriptions, redistributable fonts (+ manifest of the rest)
docs/         model card, training, evaluation, data, writing rules
```

## Contributing

Bug reports, wrong readings (with images you may share), data and code are welcome. Read
[CONTRIBUTING.md](https://github.com/ziii08/aksara-ocr/blob/main/CONTRIBUTING.md): Conventional Commits, signed-off commits (DCO), one concern per
pull request, before/after numbers for anything that changes what the OCR reads. Please follow the
[Code of Conduct](https://github.com/ziii08/aksara-ocr/blob/main/CODE_OF_CONDUCT.md); report security issues as described in [SECURITY.md](https://github.com/ziii08/aksara-ocr/blob/main/SECURITY.md).

## License

Code and released model weights: [Apache-2.0](https://github.com/ziii08/aksara-ocr/blob/main/LICENSE) (see the
[model card](https://github.com/ziii08/aksara-ocr/blob/main/docs/MODEL_CARD.md#license-of-the-weights)). Data and fonts keep their own licenses ([NOTICE](https://github.com/ziii08/aksara-ocr/blob/main/NOTICE),
[docs/DATA.md](https://github.com/ziii08/aksara-ocr/blob/main/docs/DATA.md)): text corpora CC BY-SA 4.0, scans public domain, fonts OFL / Apache /
CC BY-SA. The NusaAksara test set (non-commercial) is used for evaluation only and not distributed.

## Acknowledgements

[NusaX](https://github.com/IndoNLP/nusax), the contributors of Javanese, Sundanese and Balinese Wikisource,
Wikimedia Commons, Rizal Budi Leksono for permission to train with five Sundanese fonts, Satatagama Studio for permission to use
the Javanese font SATATAGAMA, the authors of the fonts listed in [data/fonts/README.md](https://github.com/ziii08/aksara-ocr/blob/main/data/fonts/README.md),
and [NusaAksara](https://huggingface.co/datasets/NusaAksara/NusaAksara) for an honest test set.
