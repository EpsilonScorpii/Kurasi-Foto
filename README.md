# Kurasi Foto — Deteksi Foto Mirip & Pemilihan Kualitas Terbaik

Aplikasi web lokal untuk mengelompokkan foto yang mirip (duplikat, hasil kompresi ulang, maupun jepretan beruntun/*burst*) lalu memilih foto dengan kualitas terbaik secara otomatis. Seluruh pemrosesan berjalan 100% lokal menggunakan metode **Pengolahan Citra Digital klasik** (OpenCV, NumPy, SciPy, scikit-image) tanpa pelatihan model Deep Learning dan tanpa mengubah file foto asli.

---

## Prasyarat

- **Python 3.10 atau lebih baru** ([python.org/downloads](https://www.python.org/downloads/)).
  - Saat instalasi di Windows, pastikan mencentang opsi **"Add python.exe to PATH"**.
- Koneksi internet (hanya dibutuhkan sekali saat setup pertama untuk mengunduh library di `requirements.txt`).

---

## Cara Setup & Menjalankan Aplikasi

### Opsi 1 — Otomatis 1-Klik (Windows, Paling Mudah)
1. Jika mengunduh file ZIP, **ekstrak** terlebih dahulu hingga muncul folder `Kurasi-Foto`.
2. Buka folder `Kurasi-Foto`, lalu **klik ganda** file `run_app.bat`.
3. Pada pemakaian pertama, skrip akan otomatis membuat `.venv` dan menginstall seluruh dependensi (tunggu 1–3 menit tergantung koneksi internet).
4. Setelah selesai, server lokal aktif dan browser otomatis membuka **`http://127.0.0.1:8000`**.
5. Untuk pemakaian berikutnya, cukup klik ganda `run_app.bat` dan aplikasi langsung terbuka dalam hitungan detik. Tekan `Ctrl+C` di jendela terminal untuk menghentikan server.

### Opsi 2 — Manual via Terminal

**Windows (PowerShell):**
```powershell
cd Kurasi-Foto
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

**macOS / Linux:**
```bash
cd Kurasi-Foto
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python app.py
```

Lalu buka **`http://127.0.0.1:8000`** di browser jika tidak terbuka otomatis.

---

## Cara Menggunakan Aplikasi

1. **Masukkan Foto**
   - **Tab Unggah file**: tarik (*drag-and-drop*) foto ke area tengah atau klik untuk memilih file dari perangkat (format `JPG`, `JPEG`, `PNG`, `WEBP`, `BMP`; cocok untuk 5–30 foto). Klik **Mulai proses**.
   - **Tab Folder lokal**: masukkan path folder berisi foto (mis. `D:\Foto\Liburan`), centang *Termasuk foto di dalam subfolder* jika perlu, lalu klik **Pindai folder** (cocok untuk 50–200 foto).
2. **Tinjau Hasil Pengelompokan**
   - **Tab Foto serupa**: menampilkan grup-grup foto mirip. Foto dengan kualitas tertinggi di tiap grup otomatis diberi tanda **Terpilih**.
   - **Tab Foto tunggal**: menampilkan foto unik yang tidak memiliki kembaran.
   - Untuk mengganti pilihan secara manual di sebuah grup, cukup **klik kartu foto** yang diinginkan (tanda berubah menjadi **Pilihan manual**). Klik **Kembalikan pilihan** jika ingin kembali ke rekomendasi sistem.
3. **Bandingkan Dua Foto Secara Detail**
   - Klik **Bandingkan** pada sebuah grup (atau arahkan kursor ke kartu kandidat lalu klik **Bandingkan**).
   - Gunakan mode **Berdampingan** atau **Geser** (*split-slider* interaktif) untuk mengecek ketajaman langsung pada piksel foto, dibantu grafik perbandingan 5 aspek (*Ketajaman, Pencahayaan, Kebersihan, Kontras, Resolusi*).
4. **Ubah Pengaturan & Mode Lanjutan (Opsional)**
   - Klik **Pengaturan** di bar atas untuk mengganti tingkat kemiripan (*Ketat / Seimbang / Longgar*) atau prioritas penilaian (*Seimbang / Utamakan ketajaman / Utamakan resolusi asli*) — hasil langsung diperbarui tanpa memindai ulang foto.
   - Nyalakan sakelar **Mode lanjutan** di bar atas (atau di dalam jendela *Bandingkan*) untuk membuka ambang kemiripan manual, pilihan *Average/Complete linkage*, bobot 5 pilar, rincian metrik mentah, serta tab **Peta ketajaman 6×6**, **Histogram luminance**, dan **Pencocokan fitur (ORB + 2D-DCT pHash)**.
5. **Simpan Hasil (Aman / Tanpa Mengubah File Asli)**
   - Klik **Simpan pilihan** di kanan atas.
   - Centang atau hapus centang **Sertakan foto tunggal** sesuai kebutuhan.
   - Pilih **Unduh arsip ZIP** atau **Salin langsung ke folder lokal**. File asli disalin utuh bit-per-bit tanpa kompresi ulang, disertai ringkasan penilaian `summary_report.csv`. Folder sumber asli tidak diubah atau dihapus.

---

## Troubleshooting Singkat

- **`python` tidak dikenali / Python tidak ditemukan**: Install ulang Python 3.10+ dari [python.org/downloads](https://www.python.org/downloads/) dan pastikan mencentang **"Add python.exe to PATH"**, lalu tutup dan buka ulang jendela terminal / `run_app.bat`.
- **Gagal saat memasang dependensi di setup pertama**: Pastikan internet aktif (beberapa paket seperti `opencv-python` dan `scipy` berukuran ~100–200 MB). Jika terputus di tengah jalan, hapus folder `.venv` lalu jalankan ulang `run_app.bat`.
- **Browser tidak membuka otomatis**: Buka manual `http://127.0.0.1:8000` di Chrome/Edge/Firefox selama jendela terminal masih berjalan.
- **Beberapa file dilewati saat pemindaian**: Format yang didukung adalah `JPG`, `JPEG`, `PNG`, `WEBP`, dan `BMP`. File berformat lain atau rusak akan dilewati otomatis tanpa menghentikan proses.

---

## Ringkasan Metode Pengolahan Citra

### 1. Deteksi Kemiripan 2-Tahap & Pengelompokan
- **Normalisasi Input**: Auto-orientasi berdasarkan tag EXIF, dukungan `JPG/JPEG, PNG, WEBP, BMP`, serta melewati file korup/non-gambar secara aman.
- **Shortcut Duplikat Identik**: Hash `SHA-256` langsung memberi skor kemiripan `1.0`.
- **Tahap 1 — Saringan Cepat**:
  - **pHash (2D-DCT)**: Transformasi DCT `32×32`, mengambil blok frekuensi rendah `8×8` (63 koefisien AC tanpa komponen DC agar tahan perubahan kecerahan).
  - **HSV Color Histogram**: Gabungan histogram global 2D H-S dan grid spasial `2×2` dengan jarak Bhattacharyya serta stabilisasi Hue untuk piksel akromatik (`S < 20`).
- **Tahap 2 — Verifikasi Adaptif**:
  - **SSIM**: Mengukur kemiripan struktural pada citra grayscale ternormalisasi (`256×256`).
  - **ORB + Lowe's Ratio Test + RANSAC Homography**: Tahan terhadap pergeseran sudut, rotasi ringan, dan *crop* `10–30%` pada foto *burst* (dengan validasi determinan homografi dan sebaran spasial inlier).
  - **Adaptive Fusion**: Menangkap kasus foto *blur* parah melalui jalur `pHash + SSIM` sekaligus kasus foto *burst* bergeser melalui jalur `ORB + RANSAC`.
- **Anti-Chaining Clustering**: `Agglomerative Clustering` (`scipy.cluster.hierarchy`, *Average/Complete Linkage*) agar pasangan berantai `A~B~C` tidak menggabungkan momen berbeda ke dalam satu grup.

### 2. Penilaian Kualitas Citra Tanpa Referensi (NR-IQA 5 Pilar, Skala 0–100)
1. **Ketajaman (35%)**: Resolusi kerja maks `1024px`, *Gaussian pre-smoothing* (`3×3`, σ = 0.8), gabungan *Tenengrad (Sobel)*, *Structure Tensor minor eigenvalue* (mendeteksi *1D motion blur*), dan *Laplacian Variance* pada **Top-30% patch grid 6×6** (70%) + global (30%) agar foto *bokeh* bersubjek tajam dinilai adil, disertai kompensasi lantai noise dan diskon artefak blok JPEG.
2. **Pencahayaan (20%)**: Keseimbangan mean luminance, penalti *dark/bright clipping* (`<=5` dan `>=250`), serta proporsi *midtone*.
3. **Kebersihan Noise (15%)**: Estimasi σ berbasis *Homogeneous-Block MAD-Immerkaer* `3×3` (tahan tekstur halus alami seperti bulu/dedaunan sambil tetap menangkap noise sensor).
4. **Kontras & Rentang Dinamis (15%)**: *RMS Contrast*, rentang persentil `P95 - P5`, dan *Shannon Entropy* histogram luminance.
5. **Resolusi & Artefak Kompresi (15%)**: Skala log megapiksel asli + deteksi diskontinuitas blok JPEG `8×8` pada citra asli tanpa resize.
- **Tie-Breaker Deterministik**: Jika selisih skor `< 1.0` poin, pemenang ditentukan berurutan dari resolusi piksel lebih besar, ukuran file asli lebih besar, ketajaman lebih tinggi, lalu urutan nama file.

---

## Struktur Direktori

```text
Kurasi-Foto/
├── core/                  # Engine pengolahan citra klasik (independen dari UI)
│   ├── config.py          # Preset sensitivitas & bobot kualitas
│   ├── models.py          # Struktur data ter-tipe (hemat memori)
│   ├── io_utils.py        # Loader EXIF-aware, SHA-256, thumbnail
│   ├── similarity.py      # Pipeline kemiripan 2-tahap (pHash, HSV, SSIM, ORB+RANSAC)
│   ├── clustering.py      # Agglomerative clustering & ranking + tie-breaker
│   ├── quality.py         # NR-IQA 5 pilar klasik
│   ├── pipeline.py        # Orkestrator batch & re-clustering instan
│   ├── visualize.py       # Generator heatmap, histogram, ORB match, 2D-DCT
│   └── exporter.py        # Export lossless (ZIP & salin folder) + summary_report.csv
├── web/                   # Antarmuka Web Darkroom (FastAPI + HTML/CSS/JS)
│   ├── server.py          # REST API lokal
│   └── static/            # index.html, styles.css, app.js
├── eval/                  # Modul evaluasi akademis 3-lapis
│   ├── loaders.py         # Loader Copydays, TID2013, Custom Burst, & Smoke Sample
│   ├── metrics.py         # Precision/Recall/F1, B-Cubed F1, Top-1 Acc, SRCC/PLCC/KRCC
│   └── report_plots.py    # Grafik laporan berlatar putih siap tempel ke Word/PPT
├── tests/                 # Automated tests (core, web API, evaluasi)
├── datasets/              # Tempat menyimpan dataset eksternal (lihat datasets/README.md)
├── evaluation.ipynb       # Notebook eksperimen & evaluasi 3-lapis
├── app.py                 # Entrypoint aplikasi web lokal
├── run_app.bat            # Launcher + auto-setup 1-klik Windows
└── requirements.txt       # Daftar dependensi terisolasi
```

---

## Menjalankan Evaluasi & Pengujian (Opsional)

### 1. Automated Tests (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
```

### 2. Notebook Evaluasi (`evaluation.ipynb`)
Daftarkan kernel Jupyter sekali dari `.venv`:
```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name projek-akhir-pcd --display-name "Python (.venv Projek Akhir PCD)"
```
Lalu buka `evaluation.ipynb` menggunakan kernel **`Python (.venv Projek Akhir PCD)`**. Notebook dibagi menjadi 4 bagian independen:
1. **Smoke Benchmark (Langsung Jalan)**: berjalan otomatis tanpa mengunduh dataset eksternal.
2. **Benchmark 1 — INRIA Copydays** (`datasets/copydays/`): uji clustering *near-duplicate* & *Top-1 Original Accuracy*.
3. **Benchmark 2 — TID2013** (`datasets/tid2013/`): korelasi **SRCC / PLCC / KRCC** terhadap skor persepsi manusia (**MOS**).
4. **Benchmark 3 — Foto Burst Nyata** (`datasets/custom_burst/`): evaluasi foto *burst* kamera HP atau subset UKBench.

Lihat panduan lengkap penempatan dataset di [datasets/README.md](datasets/README.md).
