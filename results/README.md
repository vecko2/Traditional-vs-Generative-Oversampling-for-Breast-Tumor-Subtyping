# Hasil run holdout 128×128 sebelumnya

Evaluasi memakai satu split tetap untuk semua skenario dan seed 0, 1, dan 2. Data latih mencakup 823 citra dari 31 pasien dan data uji mencakup 294 citra asli dari 13 pasien. Setiap pasien hanya berada di salah satu partisi. Ada 18 fit classifier GPU (6 skenario) dan 36 fit CPU (12 skenario).

| Skenario GPU | Akurasi rata-rata | Macro-F1 rata-rata | Macro-AUC rata-rata |
| --- | ---: | ---: | ---: |
| ConvNeXt, tanpa oversampling | 47,05% | 0,463 | 0,785 |
| ConvNeXt + Random Oversampling | 46,15% | 0,452 | 0,791 |
| ConvNeXt + cGAN | 48,75% | 0,479 | 0,793 |
| ConvNeXt + StyleGAN2-ADA | 47,28% | 0,469 | 0,791 |

cGAN memberi akurasi rata-rata tertinggi pada ConvNeXt, dengan selisih **+1,70 poin persentase** dari baseline (CI 95% −1,74 hingga +5,33 poin). Ketiga perbandingan oversampling ConvNeXt terhadap baseline memiliki interval yang mencakup nol. Random Forest dengan Haralick dan histogram RGB tanpa oversampling memberi hasil klasik tertinggi pada split ini (akurasi 41,16%, macro-F1 0,422).


## Berkas hasil

- [Metrik gabungan CPU dan GPU](breakhis-holdout-combined-metrics.csv)
- [Ringkasan GPU](breakhis-neural-a10-holdout-v1/summary), [metrik per seed](breakhis-neural-a10-holdout-v1/summary/per_seed.csv), [interval bootstrap GPU](breakhis-neural-a10-holdout-v1/summary/paired_patient_bootstrap.csv)
- [Ringkasan CPU](breakhis-classical-local-holdout-v1/summary), [metrik per seed](breakhis-classical-local-holdout-v1/summary/per_seed.csv), [interval bootstrap CPU](breakhis-classical-local-holdout-v1/summary/paired_patient_bootstrap.csv)
- [Konfigurasi GPU](breakhis-neural-a10-holdout-v1/config.json), [manifest pasien](breakhis-neural-a10-holdout-v1/folds.csv), dan [distribusi train/test](breakhis-neural-a10-holdout-v1/fold_distribution.csv)
- Setiap subfolder skenario dalam ringkasan memuat prediksi per citra, metrik per kelas, confusion matrix, dan kurva ROC per seed.
- [Run Modal](https://modal.com/apps/lombaaaa/main/ap-wGeNxzeUgbbaIe2R2jHMdv) dan [panduan pengambilan artefak](../TRAINING_MODAL.md#hasil-yang-disimpan) menyediakan akses ke checkpoint dan citra sintetis bagi akun yang memiliki akses Volume.

## XAI

[Indeks XAI](breakhis-neural-a10-holdout-v1/summary/xai_index.csv) mencatat **450 panel**, masing-masing berisi Grad-CAM dan Score-CAM. Panel PNG, array NPZ, dan indeks per skenario tersedia di [folder XAI seed 0](breakhis-neural-a10-holdout-v1/fold-1/seed-0), [seed 1](breakhis-neural-a10-holdout-v1/fold-1/seed-1), dan [seed 2](breakhis-neural-a10-holdout-v1/fold-1/seed-2). [Ringkasan AOI](breakhis-neural-a10-holdout-v1/summary/xai_aoi_summary.csv) mencatat **0 panel beranotasi tumor**. Interpretasi XAI terbatas pada inspeksi visual.

Citra asli pada panel XAI berasal dari BreaKHis oleh Spanhol, Oliveira, Petitjean, dan Heutte. Panel mengubah ukuran citra dan menambahkan overlay Grad-CAM dan Score-CAM untuk evaluasi riset. [Dataset dan lisensi CC BY 4.0](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-BreakHis/) · [Sitasi dataset](https://doi.org/10.1109/TBME.2015.2496264)

## Model klasik dengan fitur citra 224 × 224

Sebagai tindak lanjut efek resolusi pada fitur buatan tangan, seluruh 24
kombinasi model-fitur-sampling dilatih ulang pada 224 × 224. Ini mencakup
baseline, Random Oversampling, cGAN, dan StyleGAN2-ADA pada tiga classifier
klasik. [Laporan dan seluruh artefak SVM, Random Forest, dan k-NN](../reports/breakhis-classical-128-to-224/README.md). Catatan: generator run ini beresolusi 128 × 128, sementara citra untuk ekstraksi fitur di-resize ke 224 × 224.

## Eksperimen terbaru 256 → 224

Run terbaru menghasilkan citra cGAN dan StyleGAN2-ADA pada 256 × 256, lalu memakai input classifier 224 × 224. ConvNeXt diuji pada empat kondisi dengan tiga seed; machine learning tradisional mencakup 24 kombinasi classifier, fitur, dan sampling. Laporan, visualisasi, konfigurasi, prediksi, confusion matrix, kurva ROC, serta ringkasan XAI ada di [laporan 256 → 224](../reports/breakhis-256-224/README.md).

Untuk ConvNeXt, cGAN memberi akurasi rata-rata 48,64% dibanding baseline 47,05%. Untuk model klasik, akurasi tertinggi 43,42% berasal dari Random Forest dengan Haralick + histogram RGB tanpa oversampling. Hasil lengkap per seed tersedia di folder artefak laporan.

Run ResNet50, ViT-B/16, dan Swin-T dengan split dan ukuran yang sama berhenti sebelum evaluasi selesai karena workspace Modal dinonaktifkan. Metriknya belum termasuk pada laporan ini; lihat status dan log progres di [laporan 256 → 224](../reports/breakhis-256-224/README.md).
