# Panduan Folder `datasets/`

Folder ini disiapkan untuk pengujian 3-lapis pada `evaluation.ipynb` maupun demo di aplikasi web lokal (`run_app.bat`). File gambar dataset tidak ikut dikomit ke git (lihat `.gitignore`).

## 1. `datasets/copydays/` — INRIA Copydays Dataset
- Sumber resmi/mirror:
  - INRIA Thoth / Hervé Jégou (*INRIA Copydays*): `original`, `jpegqual`, `crop`, `strong`.
  - Mirror Hugging Face: `galilai-group/INRIA-CopyDays`.
- Struktur yang didukung otomatis oleh loader evaluasi:
  ```text
  datasets/copydays/
  ├── original/     (mis. 200000.jpg, 200100.jpg, ...)
  ├── jpegqual/     (mis. 200001.jpg, 200002.jpg, ...)
  └── crop/         (opsional, difokuskan ke crop ringan 10-30%)
  ```

## 2. `datasets/tid2013/` — Tampere Image Database 2013 (Subset NR-IQA vs MOS)
- Sumber: TID2013 (`ponomarenko.info` / Kaggle mirror TID2013).
- Struktur yang didukung otomatis:
  ```text
  datasets/tid2013/
  ├── reference_images/
  ├── distorted_images/
  └── mos_with_names.txt
  ```

## 3. `datasets/custom_burst/` — Foto Burst Nyata (HP / Kamera / UKBench)
- Buat 1 subfolder per grup foto yang mirip (minimal 2 foto per grup), dan opsional subfolder `_unique/` untuk foto unik tanpa kembaran:
  ```text
  datasets/custom_burst/
  ├── grup_01_pemandangan/
  │   ├── IMG_001.jpg
  │   ├── IMG_002.jpg
  │   └── IMG_003.jpg
  ├── grup_02_produk/
  │   ├── IMG_010.jpg
  │   └── IMG_011.jpg
  └── _unique/
      └── IMG_099.jpg
  ```
- Opsional: tambahkan file `best_labels.csv` di dalam `datasets/custom_burst/` dengan kolom `group_name,best_filename` jika ingin menghitung akurasi *Top-1 Best-Pick* secara otomatis terhadap pilihan manualmu.
