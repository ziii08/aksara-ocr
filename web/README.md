# Aksara Lens in the browser

The Lens page as static files: no server, and the image stays on the visitor's device
unless they choose to send a correction. The first visit downloads about
35 MB (Python, OpenCV and the models), which the browser then keeps.

```bash
python web/build.py                                      # -> web/dist/
python -m http.server -d web/dist --bind 127.0.0.1 8790   # try it on http://127.0.0.1:8790
```

| File | |
|---|---|
| `build.py` | makes `dist/` from `lens/index.html`, `aksara_ocr/`, the default model set and the files here |
| `engine.js` | answers the page's `/api/` calls from the workers |
| `worker.js`, `engine.py` | [Pyodide](https://pyodide.org) runs the same `aksara_ocr` code as the desktop version |
| `models.js` | [LiteRT.js](https://www.npmjs.com/package/@litertjs/core) runs the `.tflite` models |
| `send.js` | "Send correction", only in a page built with `--receiver`: asks, then sends to [`receiver/`](../receiver) |
| `SPACE.md` | becomes `dist/README.md`: the settings of a static Hugging Face Space |

The public demo is updated by `.github/workflows/demo.yml` after each change on `main` that it shows.

A 12-megapixel photo takes about 2 s on a laptop and 4 to 5 s on a mid-range phone of 2022 (Redmi Note 11), where
opening the page again takes about 12 s. The runtimes come from the jsDelivr CDN and the page fonts from Google Fonts, so those two see that somebody opened the page, but not the image.
