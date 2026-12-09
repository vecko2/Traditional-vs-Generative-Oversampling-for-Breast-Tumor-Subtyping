# Eksperimen BreaKHis 256→224

Laporan ini merangkum run terbaru dengan citra sintetis berukuran **256×256** dan input classifier **224×224**. Semua skenario memakai BreaKHis 200×, split pasien yang sama, dan seed pelatihan 0, 1, dan 2.

## Ringkasan hasil

### ConvNeXt-Tiny

ConvNeXt-Tiny memakai bobot awal ImageNet dan dilatih 25 epoch per seed. Rata-rata dan simpangan baku dihitung dari tiga seed pada test set yang sama.

| Data train | Akurasi | Macro-F1 | Macro-AUC |
| --- | ---: | ---: | ---: |
| Tanpa oversampling | 47,05% ± 3,16 | 0,463 ± 0,026 | 0,785 ± 0,002 |
| Random Oversampling | 46,15% ± 1,93 | 0,452 ± 0,022 | 0,791 ± 0,009 |
| cGAN | **48,64% ± 1,56** | **0,487 ± 0,021** | **0,800 ± 0,009** |
| StyleGAN2-ADA | 46,03% ± 1,19 | 0,456 ± 0,016 | 0,784 ± 0,014 |

cGAN memberi selisih akurasi **+1,59 poin persentase** dari baseline. Bootstrap berpasangan per pasien (2.000 resample) menghasilkan interval 95% **+0,22 hingga +3,26 poin** untuk selisih akurasi. Selisih macro-F1 adalah +0,024, dengan interval 95% −0,003 hingga +0,034 yang mencakup nol. Interpretasi ini masih bersifat eksploratif: hanya ada satu split test tetap dengan 13 pasien.

![Metrik ConvNeXt untuk empat kondisi oversampling](convnext-metrics.png)

![Bootstrap berpasangan untuk perubahan akurasi ConvNeXt](convnext-paired-delta.png)

### Machine learning tradisional

Ada 24 kombinasi: SVM RBF, Random Forest, dan k-NN; fitur PFTAS atau Haralick + histogram RGB; serta empat kondisi sampling. Tabel lengkap tersedia di [`metrics_by_scenario.csv`](artifacts/breakhis-classical-gan-256-parallel-v1/summary/metrics_by_scenario.csv), metrik per seed di [`per_seed.csv`](artifacts/breakhis-classical-gan-256-parallel-v1/summary/per_seed.csv), dan interval bootstrap di [`paired_patient_bootstrap.csv`](artifacts/breakhis-classical-gan-256-parallel-v1/summary/paired_patient_bootstrap.csv).

Versi tabel Markdown yang siap dibaca ada di [`metrics-classical.md`](metrics-classical.md).

| Hasil tertinggi | Kombinasi | Skor rata-rata |
| --- | --- | ---: |
| Akurasi | Random Forest + Haralick/RGB, tanpa oversampling | 43,42% ± 1,04 |
| Macro-F1 | Random Forest + Haralick/RGB, tanpa oversampling | 0,444 ± 0,012 |
| Macro-AUC | Random Forest + Haralick/RGB + cGAN | 0,752 ± 0,013 |

Hasil klasik tidak menunjukkan bahwa GAN selalu membantu. Pada pasangan Random Forest + Haralick/RGB, akurasi turun dari 43,42% tanpa oversampling menjadi 35,94% dengan cGAN dan 36,96% dengan StyleGAN2-ADA. Performa juga bergantung pada classifier dan jenis fitur.

![Akurasi 24 kombinasi model klasik, fitur, dan sampling](classical-accuracy.png)

![Heatmap accuracy, macro-F1, dan macro-AUC model klasik](classical-metric-heatmap.png)

## Metode dan protokol

- **Data:** 1.117 citra PNG BreaKHis 200× dari tujuh subtipe. Fold 1 berisi 823 citra train dari 31 pasien dan 294 citra test dari 13 pasien. Pasien train dan test terpisah.
- **Distribusi fold 1:**

  | Subtipe | Kelompok | Train | Test |
  | --- | --- | ---: | ---: |
  | Adenosis | Benign | 79 | 32 |
  | Fibroadenoma | Benign | 192 | 72 |
  | Phyllodes tumor | Benign | 56 | 52 |
  | Tubular adenoma | Benign | 107 | 33 |
  | Lobular carcinoma | Malignant | 145 | 18 |
  | Mucinous carcinoma | Malignant | 128 | 68 |
  | Papillary carcinoma | Malignant | 116 | 19 |
- **Perbandingan:** tanpa oversampling, Random Oversampling, cGAN, dan StyleGAN2-ADA. Oversampling hanya diterapkan pada train; test selalu berisi citra asli.
- **Jumlah tambahan:** 521 citra per metode dan seed. Citra sintetis melengkapi kelas train yang lebih kecil sampai jumlah kelas terbesar, 192 citra per kelas. Random Oversampling memakai jumlah target yang sama.
- **Resolusi:** generator cGAN dan StyleGAN2-ADA menghasilkan citra 256×256. ConvNeXt melatih crop acak 224×224 setelah resize train ke 256×256; validasi/test di-resize ke 224×224. Ekstraksi fitur klasik me-resize citra asli dan sintetis ke 224×224 dengan interpolasi bilinear.
- **cGAN:** 200 epoch. **StyleGAN2-ADA:** anggaran run 100 kimg.
- **Classifier:** ConvNeXt-Tiny pretrained, batch 8, 25 epoch per seed; classifier klasik menggunakan SVM RBF (C=5), Random Forest (300 pohon), dan k-NN (5 tetangga berbobot jarak).
- **Preprocessing ConvNeXt:** train memakai resize ke 256, random crop 224, flip horizontal/vertikal, rotasi, color jitter, dan blur acak. Test di-resize ke 224 dan semua input dinormalisasi dengan statistik ImageNet. Evaluasi memakai checkpoint epoch ke-25; tidak ada pemilihan epoch berdasarkan test.
- **Fitur klasik:** PFTAS 162 dimensi; Haralick 13 nilai digabung dengan histogram RGB 32 bin per kanal, total 109 dimensi. Scaler dipasang pada train asli.
- **Skor:** akurasi, macro-F1, dan macro-AUC. Bootstrap berpasangan mempertahankan pasangan pasien dan seed.

## Explainability

Run ConvNeXt mencatat 300 sampel XAI; setiap panel menampilkan Grad-CAM dan Score-CAM. Contoh sintetis berikut memperlihatkan prediksi untuk kelas yang dituju:

| Sampel | Kelas target dan prediksi | Panel |
| --- | --- | --- |
| cGAN | Papillary carcinoma | ![Contoh cGAN papillary carcinoma](xai-examples/cgan-papillary_carcinoma-017.png) |
| StyleGAN2-ADA | Mucinous carcinoma | ![Contoh StyleGAN2-ADA mucinous carcinoma](xai-examples/stylegan-mucinous_carcinoma-023.png) |

Ini contoh kualitatif, bukan bukti kuantitatif bahwa heatmap berada pada area tumor. Belum ada mask anotasi yang cocok untuk panel run ini: **0 dari 300 panel memiliki anotasi AOI**. Gunakan [indeks XAI](artifacts/breakhis-convnext-a10-256-parallel-v1/summary/xai_index.csv) dan [ringkasan AOI](artifacts/breakhis-convnext-a10-256-parallel-v1/summary/xai_aoi_summary.csv) untuk audit.

## Artefak dan reproduksi

- [Konfigurasi ConvNeXt](artifacts/breakhis-convnext-a10-256-parallel-v1/config.json)
- [Konfigurasi ML klasik](artifacts/breakhis-classical-gan-256-parallel-v1/config.json)
- [Metrik ConvNeXt](artifacts/breakhis-convnext-a10-256-parallel-v1/summary/metrics_by_scenario.csv)
- [Prediksi, confusion matrix, ROC, metrik per kelas, dan riwayat seed ConvNeXt](artifacts/breakhis-convnext-a10-256-parallel-v1/summary/)
- [Prediksi, confusion matrix, ROC, metrik per kelas, dan riwayat seed ML klasik](artifacts/breakhis-classical-gan-256-parallel-v1/summary/)
- [Skrip pembuatan laporan dan gambar](build_report.py)
- [Perintah training ulang ML klasik dari run lokal dan data 256px](../../scripts/run_classical_256.sh)

File checkpoint model dan kumpulan gambar sintetis tidak disalin ke Git. Checkpoint generator dan classifier tetap ada di Modal Volume run masing-masing; artefak evaluasi yang ringkas disertakan di folder `artifacts/`.

Untuk menjalankan ulang ML klasik, siapkan dataset PNG asli, baseline holdout, dan run ConvNeXt beserta manifest `samples.csv` dan folder gambar sintetis di direktori `results/`. Pasang dependensi di `TRAINING_MODAL.md`, lalu jalankan `scripts/run_classical_256.sh` dari repo.

### Run backbone tambahan yang terhenti

ResNet50, ViT-B/16, dan Swin-T memakai split, seed, empat kondisi oversampling, resolusi GAN 256×256, input model 224×224, dan target 25 epoch yang sama. Run pada profil Modal `honeylim3sour` berhenti pada 9 Desember 2026 karena workspace dinonaktifkan. Log terakhir menunjukkan training belum mencapai 25 epoch; karena itu tidak ada metrik test lengkap dan run ini tidak masuk ke tabel perbandingan.

File progres parsial masih tersimpan di Modal Volume. Jangan menafsirkan checkpoint atau training loss parsial sebagai hasil evaluasi. Untuk memperoleh hasil yang dapat dibandingkan, jalankan ulang setelah workspace aktif; konfigurasi memakai seed dan split yang sama.

- ResNet50 + Swin-T: `breakhis-256-resnet50-swin-seeds012-v1`
- ViT-B/16: `breakhis-256-vit-honey-seeds012-v1`

Log terakhir yang tersedia menunjukkan ViT mencapai sekitar epoch 14 pada `vit_random` seed 0, dan ResNet50 mencapai sekitar epoch 13 pada `resnet50_stylegan` seed 0 sebelum berhenti. XAI tidak diaktifkan pada run tambahan ini.
