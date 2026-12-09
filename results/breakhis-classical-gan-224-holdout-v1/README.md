# Classifier klasik dengan fitur dari citra 224 × 224

Semua citra train dan test, termasuk citra cGAN dan StyleGAN2-ADA, di-resize
ke 224 × 224 dengan interpolasi bilinear sebelum menghitung fitur. SVM,
Random Forest, dan k-NN masing-masing memakai PFTAS atau Haralick + histogram
RGB. Empat kondisi sampling diuji memakai tiga seed dan split pasien yang
sama dengan run GPU. Hasil tanpa oversampling dan Random Oversampling turut
dilatih ulang pada resolusi yang sama.

Semua 72 fit selesai, dengan 24 skenario dan 3 seed per skenario. Model klasik
terbaik pada konfigurasi ini adalah Random Forest dengan Haralick + RGB tanpa
oversampling.

| Random Forest + Haralick/RGB | Akurasi rata-rata | Macro-F1 rata-rata |
| --- | ---: | ---: |
| Tanpa oversampling | 43,42% | 0,4444 |
| Random Oversampling | 37,53% | 0,3967 |
| cGAN | 38,78% | 0,4038 |
| StyleGAN2-ADA | 40,59% | 0,4410 |

Dibanding ekstraksi fitur pada resolusi asli, resize ke 224 menaikkan macro-F1
semua kondisi Random Forest + Haralick/RGB sekitar 0,021–0,024. Namun,
perbandingan tetap terbatas oleh satu split pasien dengan 13 pasien uji.
Pada resolusi 224, interval bootstrap 95% untuk selisih GAN terhadap baseline
masih mencakup nol untuk seluruh 24 pasangan model-fitur-metrik.

## Berkas

- [Metrik 24 skenario](summary/metrics_by_scenario.csv)
- [Selisih per seed](summary/per_seed.csv)
- [Perbandingan CI berpasangan](summary/paired_patient_bootstrap.csv)
- [Perbandingan resolusi asli dan 224](summary/comparison_with_native_sizes.csv)
- [Metrik per fit](summary/per_fold_seed.csv)
