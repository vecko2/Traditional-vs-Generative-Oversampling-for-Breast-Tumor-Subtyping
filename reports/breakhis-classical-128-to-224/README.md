# ML klasik: GAN 128 → fitur 224

Hasil run ML klasik lama sudah disertakan di repo. **Generator cGAN dan StyleGAN2-ADA pada run ini menghasilkan citra 128 × 128**; citra asli dan sintetis kemudian di-resize ke 224 × 224 sebelum ekstraksi fitur. Run ML terbaru dengan generator 256 × 256 dan input fitur 224 × 224 ada di [laporan 256 → 224](../breakhis-256-224/README.md).

Eksperimen ini menyelesaikan 24 kombinasi classifier, fitur, dan kondisi sampling dengan tiga seed (72 fit), menggunakan split pasien yang sama. Classifier-nya SVM, Random Forest, dan k-NN; fiturnya PFTAS atau Haralick + histogram RGB. Perbandingan mencakup tanpa oversampling, Random Oversampling, cGAN, dan StyleGAN2-ADA.

## Ringkasan Haralick + RGB

| Classifier | Sampling | Akurasi | Macro-F1 |
| --- | --- | ---: | ---: |
| Random Forest | Tanpa oversampling | 43,42% | 0,4444 |
| Random Forest | Random Oversampling | 37,53% | 0,3967 |
| Random Forest | cGAN | 38,78% | 0,4038 |
| Random Forest | StyleGAN2-ADA | 40,59% | 0,4410 |
| SVM | Tanpa oversampling | 33,67% | 0,3395 |
| SVM | Random Oversampling | 31,63% | 0,3239 |
| SVM | cGAN | 30,61% | 0,3206 |
| SVM | StyleGAN2-ADA | 32,77% | 0,3556 |
| k-NN | Tanpa oversampling | 27,89% | 0,2857 |
| k-NN | Random Oversampling | 25,62% | 0,2808 |
| k-NN | cGAN | 28,91% | 0,3060 |
| k-NN | StyleGAN2-ADA | 29,25% | 0,3143 |

Macro-F1 terbaik untuk RF berasal dari baseline tanpa oversampling; untuk SVM dan k-NN, nilainya tertinggi dengan StyleGAN2-ADA. Interval bootstrap 95% untuk perbandingan GAN dengan baseline mencakup nol pada seluruh 24 pasangan model-fitur-metrik. Hasil ini terbatas pada satu split uji berisi 13 pasien.

## Artefak

Folder [artefak run](artifacts/breakhis-classical-gan-224-holdout-v1/) berisi konfigurasi, split, distribusi fold, dan ringkasan lengkap.

- [Metrik 24 skenario](artifacts/breakhis-classical-gan-224-holdout-v1/summary/metrics_by_scenario.csv)
- [Metrik per seed dan skenario](artifacts/breakhis-classical-gan-224-holdout-v1/summary/per_seed.csv)
- [Bootstrap pasien berpasangan](artifacts/breakhis-classical-gan-224-holdout-v1/summary/paired_patient_bootstrap.csv)
- [Perbandingan fitur pada resolusi asli dan 224](artifacts/breakhis-classical-gan-224-holdout-v1/summary/comparison_with_native_sizes.csv)
- Folder skenario memuat prediksi, metrik per kelas, confusion matrix, dan kurva ROC.
