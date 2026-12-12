# Kurasi Foto — Deteksi Foto Mirip & Pemilihan Kualitas Terbaik

Projek Akhir mata kuliah **Pengolahan Citra**. Sistem ini mengelompokkan foto yang mirip (duplikat, hasil kompresi ulang, maupun jepretan beruntun/*burst*) lalu memilih foto dengan kualitas citra terbaik menggunakan 100% metode **Pengolahan Citra Digital klasik** (OpenCV, NumPy, SciPy, scikit-image) tanpa pelatihan model Deep Learning.

---

## Ringkasan Metode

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
Projek Akhir/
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
├── run_app.bat            # Launcher 1-klik Windows
└── requirements.txt       # Daftar dependensi terisolasi
```

---

## Cara Menjalankan Aplikasi Web

### Opsi Cepat (Windows)
Klik ganda [run_app.bat](run_app.bat), atau jalankan di PowerShell:
```powershell
cd "d:\Semester 5\Pengolahan Citra\Projek Akhir"
.\run_app.bat
```
Browser akan terbuka otomatis ke `http://127.0.0.1:8000`.

### Instalasi Ulang Environment (di Komputer Lain)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name projek-akhir-pcd --display-name "Python (.venv Projek Akhir PCD)"
```

### Mode Standar vs Mode Lanjutan di UI
- **Mode Standar (Default)**: Fokus untuk pengguna umum — unggah/pindai folder, lihat grup foto serupa, klik kartu untuk mengganti pilihan, buka modal **Bandingkan** (*berdampingan* atau *slider geser*), lalu **Simpan pilihan** sebagai ZIP atau salin ke folder lokal (file asli utuh tanpa re-encode).
- **Mode Lanjutan (Sakelar `Mode lanjutan` di bar atas)**: Menampilkan pengaturan ambang kemiripan, *Average/Complete linkage*, bobot manual 5 pilar, tabel metrik mentah, serta tab **Peta ketajaman 6×6**, **Histogram luminance**, dan **Pencocokan fitur ORB + 2D-DCT** — dirancang khusus untuk verifikasi teknis dan demo presentasi.

---

## Menjalankan Evaluasi & Pengujian

### 1. Automated Tests (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
```

### 2. Notebook Evaluasi (`evaluation.ipynb`)
Buka `evaluation.ipynb` menggunakan kernel **`Python (.venv Projek Akhir PCD)`** (`projek-akhir-pcd`). Notebook dibagi menjadi 4 bagian yang dapat dijalankan independen:
1. **Smoke Benchmark (Langsung Jalan)**: berjalan otomatis tanpa perlu mengunduh dataset eksternal, menghasilkan metrik awal dan grafik di `eval/figures/`.
2. **Benchmark 1 — INRIA Copydays** (`datasets/copydays/`): menguji *Precision, Recall, F1, B-Cubed F1*, *threshold sweep*, dan *Top-1 Accuracy* memilih foto `original` dibanding versi terkompresi `jpegqual` dan `crop` ringan (`<=30%`).
3. **Benchmark 2 — TID2013** (`datasets/tid2013/`): menghitung korelasi **SRCC** (global & rata-rata *within-scene*), **PLCC**, **KRCC**, dan *Top-1 Accuracy* skor NR-IQA terhadap skor persepsi manusia (**MOS**).
4. **Benchmark 3 — Foto Burst Nyata** (`datasets/custom_burst/`): evaluasi pada foto *burst* kamera HP atau subset UKBench.

Lihat panduan lengkap struktur folder dan sumber dataset di [datasets/README.md](datasets/README.md).
