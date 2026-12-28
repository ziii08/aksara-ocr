# Aksara OCR

**OCR open source untuk aksara Jawa (ꦲꦤꦕꦫꦏ) dan Sunda (ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ).** Arahkan ke foto, tangkapan
layar atau hasil scan, dan dapatkan teks Unicode yang bisa disalin, dari satu kata sampai satu halaman.

[English](README.md) · [Model card](docs/MODEL_CARD.md) · [Training](docs/TRAINING.md) ·
[Evaluasi](docs/EVALUATION.md) · [Aturan penulisan](docs/ORTHOGRAPHY.md) · [Kontribusi](CONTRIBUTING.md)

**Coba langsung di browser**: https://huggingface.co/spaces/ziii08/aksara-ocr. Tidak perlu memasang apa pun; berjalan
di perangkatmu sendiri dan gambarnya tidak diunggah.

## Contoh

**Halaman buku Jawa**, domain publik, dari buku yang tidak dipakai melatih model. Dua dari tiga baris terbaca persis;
di baris ketiga huruf pertamanya yang pudar (ꦱ) terlewat.

![Tiga baris buku Jawa hasil scan, dan baris yang sama disorot](docs/images/jawa-book.jpg)

```
꧋ꦱꦤꦗꦤ꧀ꦗꦸꦫꦁꦔꦺꦗꦼꦫꦺꦴꦭꦤ꧀ꦚꦩꦂꦫꦶꦧꦔꦼꦠ꧀ꦲꦺꦮꦢꦺꦤꦺꦲꦺꦴꦫꦢꦶꦥꦶꦏꦶꦂ꧉
ꦱꦪꦃꦲꦺꦴꦫꦏꦲꦺꦠꦸꦁ꧉ꦱꦶꦁꦢꦶꦥꦤ꧀ꦢꦼꦁꦩꦸꦁꦕꦼꦩ꧀ꦥꦺꦤꦺ꧈ꦏꦁꦩꦲꦸꦤꦺꦏꦠꦿꦶꦮꦭ꧀
ꦲꦶꦏꦶꦏꦼꦠꦼꦩꦸꦩꦤꦺꦃ꧉
```

**Halaman aksara Sunda yang miring** (foto buatan). Keempat barisnya terbaca persis.

![Selembar teks Sunda miring di atas meja, dan barisnya disorot](docs/images/sunda-photo.jpg)

```
ᮝᮤᮜᮥᮏᮨᮀ ᮞᮥᮙ᮪ᮕᮤᮀ
ᮠᮚᮥ ᮅᮛᮀ ᮓᮤᮃᮏᮁ ᮙᮎ
ᮃᮊ᮪ᮞᮛ ᮞᮥᮔ᮪ᮓ
ᮒᮤ ᮃᮚᮩᮔ
```

## Akurasi

| NusaAksara (dokumen asli) | karakter benar | baris persis benar |
|---|---:|---:|
| Jawa, cetakan, 315 baris | **93,8%** | 29,2% |
| Jawa, tulisan tangan, 470 baris | 88,8% | 20,4% |
| Sunda, cetakan, 823 baris | **96,3%** | 60,8% |

Model dilatih untuk teks cetakan; tulisan tangan tetap dibaca tapi belum jadi sasaran. Semua 809
baris Jawa: 91,0% / 24,7%. Label Sunda sering tidak menulis tanda baca yang tercetak; hurufnya saja
97,7% benar. Pada 570 baris scan buku Jawa lain yang labelnya sudah dicek (data dev): 98,8% / 70,5%.

## Mulai cepat

```bash
pip install aksara-ocr
aksara-ocr foto.jpg              # cetak teksnya; --script jawa|sunda, --json untuk kotak per baris
```

Saat pertama dijalankan, model V2.9 (11 MB) diunduh ke folder cache. Untuk aplikasi web, training, dan evaluasi,
ambil repo-nya:

```bash
git clone https://github.com/ziii08/aksara-ocr.git && cd aksara-ocr
pip install -e .
python tools/fetch_models.py     # model -> models/v2.9/
python lens/server.py            # Aksara Lens di http://127.0.0.1:8765 (--tailscale untuk dibuka dari HP)
```

**Aksara Lens** mirip Google Lens: foto digelapkan, teks yang terbaca disorot, dan huruf atau baris
bisa diblok lalu disalin. Berjalan di komputer sendiri; gambar tidak disimpan kecuali server
dijalankan dengan `--log`.

## Cara kerja singkat

Halaman dibersihkan (panel layar, tepi gelap, titik halftone, cahaya tidak rata), baris dicari, tiap
baris dibaca model CRNN+CTC per aksara (TFLite, ~5 MB), lalu **aturan penulisan aksara** dipakai:
kalau bacaan paling mungkin tidak bisa ditulis (pangkon setelah sandhangan swara, dua panyigeg, pamaéh
setelah vokal, ...), decoder memilih bacaan sah yang paling mungkin. Model dilatih dari baris
render (teks NusaX dan Wikisource, 40 font, simulasi foto HP, layar dan cetakan lama) plus 19.000
baris scan buku Jawa domain publik dengan transkripsi Wikisource.

## Kontribusi

Laporan bacaan salah (dengan gambar yang boleh dibagikan), data dan kode sangat diterima. Baca
[CONTRIBUTING.md](CONTRIBUTING.md): format commit Conventional Commits, commit ditandatangani
(`git commit -s`, DCO), satu PR satu topik, dan angka sebelum/sesudah untuk perubahan yang
memengaruhi hasil OCR.

## Lisensi

Kode dan bobot model yang dirilis: [Apache-2.0](LICENSE) (lihat
[model card](docs/MODEL_CARD.md#license-of-the-weights)). Data dan font mengikuti lisensinya masing-masing ([NOTICE](NOTICE)):
korpus teks CC BY-SA 4.0, scan domain publik, font OFL / Apache / CC BY-SA. Data uji NusaAksara
(non-komersial) hanya dipakai untuk evaluasi dan tidak disebarkan.
