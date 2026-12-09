# Eksperimen BreaKHis 200×

## Protokol

Eksperimen utama mencakup ConvNeXt-Tiny dan tiga model ML tradisional. Keduanya menguji empat skenario: tanpa oversampling, Random Oversampling, cGAN, dan StyleGAN2-ADA. Run backbone tambahan berada di luar cakupan perbandingan ini.

Split pasien tetap (fold 1) berisi 823 citra latih dari 31 pasien dan 294 citra uji dari 13 pasien. Seed pelatihan 0, 1, dan 2 memakai split yang sama. Evaluasi memakai checkpoint epoch terakhir tanpa pemilihan model dari test. Distribusi kelas tersimpan di [distribusi split](../results/breakhis-neural-a10-holdout-v1/fold_distribution.csv).

Setelah split, Random Oversampling menduplikasi citra latih dan kedua GAN menghasilkan citra tambahan berdasarkan label. Ketiganya menambah 521 sampel hingga setiap kelas memiliki 192 citra latih. Set uji berisi citra asli. Kedua model GAN dilatih dari partisi train dan ML lokal memakai kembali gambar yang sudah dibuat untuk ConvNeXt pada fold dan seed yang sama.

| Konfigurasi | 128 → 224 | 256 → 224 |
| --- | --- | --- |
| cGAN | 200 epoch | 200 epoch |
| StyleGAN2-ADA | 200 kimg | 100 kimg |
| ConvNeXt | 25 epoch, batch 8, crop train 224×224 | Sama |
| Ekstraksi fitur ML | Resize bilinear ke 224×224 | Sama |

ConvNeXt dilatih lima epoch dengan backbone beku dan 20 epoch fine tuning. ML lokal menguji SVM RBF (C=5), Random Forest (300 pohon), dan k-NN (5 tetangga berbobot jarak). PFTAS memiliki 162 fitur. Haralick (13 nilai) ditambah histogram RGB (96 bin) menghasilkan 109 fitur. Scaler dipasang pada fitur citra latih asli. Tiap resolusi mencakup 12 fit ConvNeXt dan 72 fit ML, termasuk tiga seed. Satu kimg berarti 1.000 gambar yang diproses saat melatih discriminator. Karena anggarannya juga berubah, perbandingan antarrun StyleGAN2-ADA menggabungkan perubahan ukuran dan durasi training.

## Reproduksi

Jalankan dari root repo. Training ConvNeXt dan GAN memakai NVIDIA A10 di Modal. Ekstraksi fitur dan training model klasik berjalan di CPU lokal. Modal otomatis mengunduh dataset resmi jika volume data kosong. ZIP di folder dataset berisi JPEG pratinjau. Gunakan PNG asli untuk training.

```bash
python -m pip install modal
modal setup

# Opsional, untuk memakai arsip PNG asli yang sudah ada.
modal volume create breakhis-original-data
modal volume put breakhis-original-data /path/to/BreaKHis-200x-original.zip /BreaKHis-200x-original.zip

RES=256   # pilih 128 atau 256
KIMG=100  # gunakan 200 untuk RES=128
GAN_RUN="convnext-repro-$RES"
SCENARIOS=convnext_original,convnext_random,convnext_cgan,convnext_stylegan
modal run --detach -m breast_experiment.modal_train::main \
  --run-id "$GAN_RUN" --folds 1 --seeds 0,1,2 --scenarios "$SCENARIOS" \
  --gan-resolution "$RES" --gan-epochs 200 --style-kimg "$KIMG"
```

Gunakan run ID baru untuk perubahan konfigurasi. Jika run terputus, `modal run --detach -m breast_experiment.modal_train::continue_run --run-id <run-id>` membaca konfigurasi tersimpan dan memakai checkpoint yang tersedia. StyleGAN2-ADA bisa mengulang fit jika snapshot target belum ada. Untuk memakai citra sintetis dari run yang tersedia pada volume yang sama, pilih `--reuse-generators-from <run-id>` dengan konfigurasi GAN, fold, dan seed yang cocok.

Setelah run GPU selesai, jalankan ML lokal dengan konfigurasi dan sampel GAN dari run tersebut. Unduhan harus mencakup `train.csv` dan `test.csv` tiap seed, serta `samples.csv` dan folder `images/` untuk kedua generator.

```bash
modal volume get breakhis-experiment-results "/runs/$GAN_RUN" "results/$GAN_RUN"
python -m pip install numpy==1.26.4 scikit-learn==1.7.2 mahotas==1.4.18 \
  joblib==1.5.2 Pillow==11.3.0 matplotlib==3.10.7
python -m breast_experiment.classical_gan \
  --data results/source-data \
  --baseline results/breakhis-classical-local-holdout-v1 \
  --gan-run "results/$GAN_RUN" \
  --output "results/classical-repro-$RES" --image-size 224
```

`results/source-data` harus berisi `BreaKHis_v1/histology_slides/` dari PNG asli. Direktori ini, checkpoint, dan arsip sintetis lokal berada di luar Git. Untuk Kaggle gunakan [notebook reproduksi 128](../breast_experiment/kaggle-reproduce-breakhis-128.ipynb) dengan `results/generated-datasets-128.zip` dan PNG asli.

## Artefak hasil

Konfigurasi asli tersedia untuk [ConvNeXt 128](../results/breakhis-neural-a10-holdout-v1/config.json), [ConvNeXt 256](../results/breakhis-convnext-a10-256-parallel-v1/config.json), [ML 128](../results/breakhis-classical-gan-224-holdout-v1/config.json), dan [ML 256](../results/breakhis-classical-gan-256-parallel-v1/config.json). Buka `summary/coverage.json` di setiap run untuk melihat fold, seed, dan skenario yang selesai.

| Run | Ringkasan lengkap |
| --- | --- |
| ConvNeXt 128 → 224 | [Metrik](../results/breakhis-neural-a10-holdout-v1/summary/metrics_by_scenario.csv) · [Per seed](../results/breakhis-neural-a10-holdout-v1/summary/per_seed.csv) · [Bootstrap](../results/breakhis-neural-a10-holdout-v1/summary/paired_patient_bootstrap.csv) |
| ML 128 → 224 | [24 kombinasi](../results/breakhis-classical-gan-224-holdout-v1/summary/metrics_by_scenario.csv) · [Per seed](../results/breakhis-classical-gan-224-holdout-v1/summary/per_seed.csv) · [Bootstrap](../results/breakhis-classical-gan-224-holdout-v1/summary/paired_patient_bootstrap.csv) |
| ConvNeXt 256 → 224 | [Metrik](../results/breakhis-convnext-a10-256-parallel-v1/summary/metrics_by_scenario.csv) · [Per seed](../results/breakhis-convnext-a10-256-parallel-v1/summary/per_seed.csv) · [Bootstrap](../results/breakhis-convnext-a10-256-parallel-v1/summary/paired_patient_bootstrap.csv) |
| ML 256 → 224 | [24 kombinasi](../results/breakhis-classical-gan-256-parallel-v1/summary/metrics_by_scenario.csv) · [Per seed](../results/breakhis-classical-gan-256-parallel-v1/summary/per_seed.csv) · [Bootstrap](../results/breakhis-classical-gan-256-parallel-v1/summary/paired_patient_bootstrap.csv) |

Subfolder skenario menyimpan prediksi, metrik per subtipe, confusion matrix, serta kurva ROC. Ringkasan historis 128 juga mencatat model tambahan dari run asal. Notebook analisis mengambil baris ConvNeXt untuk perbandingan utama. Grafik siap presentasi tersedia untuk [128→224](../results/figures/128-to-224/) dan [256→224](../results/figures/256-to-224/), dengan [ringkasan perbandingan akurasi](../results/figures/accuracy-overview.png). Buat ulang grafik dengan `python -m breast_experiment.plot_results`.

Pada ConvNeXt, kenaikan akurasi cGAN terhadap baseline sebesar 1,70 poin persentase pada run 128 (CI 95% −1,74 hingga +5,33) dan 1,59 poin pada run 256 (CI 95% +0,22 hingga +3,26). CI macro-F1 untuk run 256 mencakup nol. Bootstrap menggunakan 2.000 resample berpasangan per pasien. Ukuran test 13 pasien membatasi generalisasi.

Pada ML tradisional, Random Forest + Haralick/RGB tanpa oversampling memberi akurasi tertinggi di kedua run (43,42%). Untuk perbandingan GAN terhadap baseline, CI akurasi mencakup nol pada 12 dari 12 pasangan di run 128 dan 11 dari 12 di run 256. Pengecualiannya adalah Random Forest + Haralick/RGB dengan StyleGAN2-ADA pada run 256, yang menurunkan akurasi (CI 95% −13,02 hingga −0,13 poin persentase).

### XAI dan area tumor

Panel menampilkan Grad-CAM dan Score-CAM pada citra asli dan sampel sintetis. Lihat [contoh cGAN](../results/figures/256-to-224/xai-examples/cgan-papillary_carcinoma-017.png) dan [contoh StyleGAN2-ADA](../results/figures/256-to-224/xai-examples/stylegan-mucinous_carcinoma-023.png). Kedua run mencatat masing-masing 300 panel ConvNeXt dan 0 panel dengan mask AOI. Penilaian saat ini terbatas pada inspeksi visual.

Untuk mengukur lokalisasi, simpan mask PNG biner sesuai kolom `annotation_key` di [indeks XAI](../results/breakhis-convnext-a10-256-parallel-v1/summary/xai_index.csv). Letakkan file mask sesuai path relatif dari kolom tersebut. Unggah mask dan jalankan penilaian pada akun yang memiliki artefak XAI lengkap.

```bash
modal volume put breakhis-original-data ./annotations /annotations
modal run -m breast_experiment.modal_train::score_aoi --run-id "$GAN_RUN"
```

Kolom `annotated` di `summary/xai_aoi_summary.csv` menghitung mask yang cocok. Kolom `gradcam_hit_rate` dan `scorecam_hit_rate` mengukur proporsi titik terpanas yang jatuh di dalam mask.

Rujukan dataset, fitur, GAN, dan XAI ada di [referensi](referensi.md).
