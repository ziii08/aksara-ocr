# Security policy

## Supported versions

Security fixes go into the latest release and `main`.

## Reporting a vulnerability

Please **do not open a public issue**. Use
[private vulnerability reporting](https://github.com/ziii08/aksara-ocr/security/advisories/new)
on GitHub. Describe the problem, how to reproduce it and the impact. You will get an answer within
7 days; we will agree with you on a disclosure date once a fix is ready.

## Scope and known limits

- **Aksara Lens is a development tool.** Its HTTP server (`lens/server.py`) has no authentication
  and decodes any uploaded image. It listens on 127.0.0.1 by default; use `--tailscale` or a
  private network to reach it from a phone, and do not expose it to the internet.
- With `--log`, Lens stores every uploaded image under `outputs/lens_log/` on the machine running it.
- "Simpan koreksi" stores that one image and its corrected text under `outputs/lens_corrections/`.
- Model files are loaded with the TFLite runtime; only load model sets you trust, and check
  downloads against the SHA-256 in `aksara_ocr/download.py` (the script does this).
