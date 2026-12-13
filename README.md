# The Jamed: Band 3D

![The Jamed](docs/banner.jpg)

Band kartun 3D yang memainkan lagu pilihanmu. Unggah file lagu (atau tempel link YouTube), lalu drummer, gitaris, dan bassis The Jamed memainkannya di sebuah garasi, ditonton penonton yang ikut bergoyang. Semua pengenalan lagu (drum, kunci gitar, vokal) berjalan langsung di browser, tanpa server AI.

Dibuat dengan [three.js](https://threejs.org/) dan TensorFlow.js dalam satu file HTML.

## Cuplikan

| Lebar 16:9 (YouTube) | Vertikal 9:16 (Shorts/Reels/TikTok) |
| --- | --- |
| ![Tampilan 16:9](docs/layar-16x9.jpg) | <img src="docs/layar-9x16.jpg" alt="Tampilan 9:16" width="300"> |

Tampilan halaman dengan kontrol dan jalur ketukan:

![Tampilan halaman](docs/tampilan-halaman.jpg)

## Fitur

- **Band animasi mengikuti lagu.**
  - Drummer memukul sesuai drum yang terdengar: bass, snare, tom, hi-hat, ride, dan crash.
  - Gitaris menggenjreng mengikuti kunci gitar dan bernyanyi saat ada vokal.
  - Bassis ikut beraksi.
- **Ekspresi dan aksi panggung.**
  - Wajah personil berubah mengikuti suasana lagu (sedih atau garang).
  - Penonton bergoyang dan berteriak.
  - Kadang seorang penonton naik ke panggung untuk moshing lalu stage-dive. Sesekali 2–3 orang menyerbu dari kiri panggung.
  - Di akhir lagu, gitar dibanting.
- **Penampilan personil.** Pilih baju, rambut, topi, kacamata, aksesori, dan warna alat musik untuk tiap personil. Pilihan tersimpan otomatis di browser.
- **Sumber lagu.**
  - Unggah file audio, atau seret file ke halaman.
  - Tempel link YouTube; ini perlu `serve.py`, lihat bawah.
  - Ada juga irama demo bawaan.
- **Rekam video.**
  - Rekam langsung ke file WebM berukuran 1920×1080 (16:9) atau 1080×1920 (9:16).
  - Mode 9:16 menata ulang posisi band dan penonton, bukan hanya mengecilkan gambar 16:9.
  - Audio dan video tersinkron.
- **Rekam bagian.** Rekam hanya momen tertentu: ketik waktu mulai dan akhir, atau tandai saat lagu diputar. Rekaman berhenti sendiri di waktu akhir.
- **Mode Pemula / Mahir dan Kepekaan.** Atur seberapa banyak pukulan yang dimainkan.

## Cara menjalankan

Perlu Python 3. Dari folder ini, jalankan:

```bash
python serve.py
```

Lalu buka <http://localhost:5178> di Chrome atau Edge.

Untuk memakai kolom **link YouTube**, pasang juga [yt-dlp](https://github.com/yt-dlp/yt-dlp):

```bash
pip install yt-dlp
```

Detail `serve.py`:
- Server hanya bisa diakses dari komputer sendiri (`127.0.0.1`).
- Server hanya mengambil audionya.
- Video lebih dari 20 menit dan link playlist ditolak.

Tanpa yt-dlp, atau kalau halaman dibuka lewat server statis biasa (`python -m http.server`), semua fitur lain tetap jalan.

## Struktur

```
index.html          halaman, adegan 3D, animasi, perekam
serve.py            server lokal + endpoint /api/yt (yt-dlp)
model/pengenal.js   mesin pengenal lagu (drum, kunci, vokal, bagian lagu)
model/*.js          bobot model (ADTOF, deep chroma, Spleeter)
docs/               gambar untuk README
```

## Catatan soal lagu dan hak cipta

Ketentuan Layanan YouTube tidak mengizinkan mengunduh konten di luar fitur resminya. Lagu milik orang lain tetap bisa kena klaim hak cipta saat videonya diunggah, dari mana pun audionya diambil. Pakai lagu milikmu sendiri, lagu berlisensi bebas, atau lagu yang sudah kamu dapat izinnya.

## Kredit dan lisensi pihak ketiga

- Drum: model [ADTOF](https://github.com/MZehren/ADTOF) (Zehren, Alunno & Bientinesi, 2021/2023), **CC BY-NC-SA 4.0**, hanya untuk penggunaan non-komersial.
- Kunci gitar: deep chroma + CRF dari [madmom](https://github.com/CPJKU/madmom).
- Vokal: U-Net vokal dari [Spleeter](https://github.com/deezer/spleeter) (Deezer, MIT).
- 3D: [three.js](https://threejs.org/) (MIT).

Karena model drum berlisensi non-komersial, proyek ini secara keseluruhan juga hanya untuk penggunaan non-komersial.
