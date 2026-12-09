# Menjalankan eksperimen di Modal

Gunakan entry point [modal_train.py](modal_train.py) dari direktori repo ini. [Indeks paper](papers/README.md) memuat DOI, tautan PDF resmi, dan checksum salinan lokal. [Catatan metode](catatan-metode-eksperimen.md) menjelaskan dasar pemilihan model dan fitur.

## Run terbaru 256 → 224

Run terbaru sudah menyelesaikan ConvNeXt-Tiny dan semua 24 kombinasi machine learning tradisional pada split pasien fold 1, seed 0, 1, dan 2. cGAN dilatih selama 200 epoch dan StyleGAN2-ADA menggunakan anggaran 100 kimg; keduanya menghasilkan citra 256 × 256. ConvNeXt memakai crop train 224 × 224 dan input test 224 × 224. Fitur PFTAS dan Haralick + histogram RGB dihitung setelah resize bilinear ke 224 × 224.

| Run | Status | Isi |
| --- | --- | --- |
| `breakhis-convnext-a10-256-parallel-v1` | Selesai | ConvNeXt-Tiny × baseline, Random, cGAN, StyleGAN2-ADA; XAI aktif |
| `breakhis-classical-gan-256-parallel-v1` | Selesai | SVM, Random Forest, k-NN × dua set fitur × empat kondisi sampling; CPU lokal |
| `breakhis-256-resnet50-swin-seeds012-v1` | Terhenti | ResNet50 dan Swin-T, tiga seed, empat kondisi; hasil test belum lengkap |
| `breakhis-256-vit-honey-seeds012-v1` | Terhenti | ViT-B/16, tiga seed, empat kondisi; hasil test belum lengkap |

Kedua aplikasi Modal berhenti pada 9 Desember 2026 karena workspace dinonaktifkan. Log terakhir menunjukkan training masih berlangsung dan belum mencapai 25 epoch; hasil parsialnya tertinggal di volume `breakhis-experiment-results` dan `breakhis-vit-results` pada profil `honeylim3sour`. Karena belum ada evaluasi lengkap, ketiga backbone tambahan belum digabungkan dengan tabel hasil. Run ViT memakai volume hasil terpisah melalui `BREAKHIS_RESULTS_VOLUME=breakhis-vit-results`; kode mendukung nama volume data/hasil yang diatur lewat environment.

Laporan dan hasil terpilih yang sudah disalin dari Modal/lokal ke repo ada di [laporan 256 → 224](reports/breakhis-256-224/README.md). Isinya mencakup konfigurasi, manifest split, ringkasan per seed, prediksi, metrik per kelas, confusion matrix, kurva ROC, bootstrap pasien, grafik, dan contoh XAI. Checkpoint model serta seluruh citra sintetis tetap disimpan di Modal Volume dan tidak masuk ke Git.

## Dataset dan pembagian pasien

Pipeline menyiapkan 1.117 PNG asli BreaKHis 200× berukuran 700×460 atau 700×456. Ia otomatis mengambil arsip resmi jika volume data belum memiliki dataset. Untuk melewati unduhan arsip penuh, unggah ZIP asli yang digunakan oleh notebook dengan SHA-256 `c55b7c96954d0fb8d0a04e532b846fe3e062efc11ebb1bd685baddc624ef9509`. ZIP preview JPEG di repo dipakai untuk melihat contoh citra.

```bash
python -m pip install modal
modal setup

# Opsional, jika ZIP PNG asli sudah tersedia di komputer.
modal volume create breakhis-original-data
modal volume put breakhis-original-data /path/to/BreaKHis-200x-original.zip /BreaKHis-200x-original.zip

# Siapkan dataset dan manifest untuk run final sebelum memakai GPU.
modal run modal_train.py::main --run-id breakhis-holdout-reproduction-v1 --folds 1 --style-kimg 200 --prepare-only
```

Pemisahan memakai `StratifiedGroupKFold` dengan tiga fold tetap dan seed pembagian **2**. Kode memeriksa bahwa setiap fold punya tujuh kelas di data train dan test, setiap citra menjadi data uji tepat sekali, dan ID pasien train dan test terpisah. Seed pembagian berbeda peran dengan tiga seed pelatihan **0, 1, 2**. Oversampling diterapkan pada data train. Pemilihan model memakai jumlah epoch tetap sehingga fold uji tidak dipakai untuk memilih checkpoint.

## Uji coba dan training

```bash
# Uji infrastruktur, satu fold, sebagian kecil data, bobot awal acak.
modal run modal_train.py::main --run-id breakhis-smoke-a10-v1 --folds 1 --seeds 0 \
  --scenarios convnext_original,convnext_random,convnext_cgan,svm_original,svm_random \
  --smoke --no-xai

# Semua pembanding klasik saja, memakai CPU.
modal run modal_train.py::main --run-id breakhis-classical-modal-v1 --scenarios classical --folds 1 --seeds 0,1,2

# Eksperimen GPU dengan split tetap dan tiga seed.
modal run --detach modal_train.py::main --run-id breakhis-holdout-reproduction-v1 \
  --scenarios neural --folds 1 --seeds 0,1,2 --style-kimg 200
```

| Model | Skenario |
| --- | --- |
| ConvNeXt-Tiny | Asli, Random Oversampling, cGAN, StyleGAN2-ADA |
| SVM RBF, Random Forest, dan k-NN | PFTAS atau Haralick + histogram RGB. Setiap kombinasi memakai data asli dan Random Oversampling. |

Default per job memakai satu NVIDIA A10, 4 vCPU, dan 16 GiB RAM. Pelatihan classifier memakai FP16 dengan GradScaler, batch 8, dan 25 epoch. Anggaran cGAN adalah 200 epoch dan StyleGAN2-ADA 200 kimg pada run holdout. Kedua GAN menghasilkan citra 128×128. ConvNeXt-Tiny diinisialisasi dengan bobot ImageNet. Resize input, resolusi GAN, dan anggaran StyleGAN2-ADA adalah adaptasi eksperimen.

PFTAS menghasilkan 162 fitur dari tiga kanal RGB. Set fitur kedua menggabungkan 13 fitur Haralick dengan 96 bin histogram RGB, total 109 fitur. Scaler dan gamma SVM dihitung dari fitur train asli setiap fold dan dipakai pada kedua skenario sampling. SVM melaporkan skor keputusan untuk ROC-AUC. Random Forest dan k-NN melaporkan probabilitas kelas, sementara classifier neural melaporkan softmax. Pada skenario oversampling, angka target tiap kelas mengikuti jumlah kelas terbesar di train fold. Saat menjalankan lebih dari satu classifier pada sampel GAN yang sama, pipeline memakai himpunan citra sintetis yang sama untuk fold dan seed tersebut. Jumlah epoch dan ukuran batch dijaga sama. Skenario oversampling memproses lebih banyak batch daripada baseline, dan jumlah update dicatat di log.

Perintah GPU menjalankan 18 fit classifier dan sampai enam fit generator. Perintah CPU menjalankan 36 fit classifier klasik. Modal menjalankan satu job GPU pada satu waktu dan paling banyak tiga job CPU klasik sekaligus. Opsi `--scenarios classical` menjalankan 12 skenario klasik dengan CPU saja. Opsi `--scenarios neural` menjalankan enam skenario neural. Untuk menguji jalur StyleGAN2-ADA lebih awal, pakai run ID baru dengan `--folds 1 --seeds 0 --scenarios convnext_stylegan --smoke --no-xai`.

Jalankan ulang perintah yang sama jika job terputus. Classifier dan cGAN memuat checkpoint lokal dari volume. StyleGAN2-ADA memakai kembali snapshot yang mencapai anggaran training, atau mengulang fit dari awal jika belum selesai. Skenario yang sudah selesai dilewati. Pakai run ID baru untuk mengganti seleksi skenario, seed, epoch, atau source code.

## Hasil yang disimpan

```bash
mkdir -p modal-download
modal volume get breakhis-experiment-results /runs/breakhis-neural-a10-holdout-v1 ./modal-download
```

- `config.json`, `folds.csv`, dan `fold_distribution.csv` menyimpan parameter, hash kode, commit StyleGAN2-ADA, ID pasien, dan jumlah gambar.
- `fold-*/seed-*/` menyimpan environment, partisi train/test, vektor PFTAS dan Haralick + RGB, manifest training, log, checkpoint, citra sintetis, prediksi, confusion matrix, ROC, dan metrik per kelas.
- `summary/metrics_by_scenario.csv` merangkum akurasi, macro-F1, dan macro-AUC. `summary/per_fold_seed.csv` dan `summary/per_seed.csv` menyimpan angka pembentuk. Plot ROC dan confusion matrix per seed ada di subdirektori skenario.
- `summary/paired_patient_bootstrap.csv` menyimpan selisih akurasi dan macro-F1 beserta interval persentil 95% dari bootstrap berpasangan per pasien. Perhitungan mempertahankan pasangan pasien dan seed. Ini mengukur ketidakpastian pada prediksi uji yang terkumpul.
- `summary/coverage.json` menjelaskan fold/seed yang selesai. Gunakan file ini untuk membedakan run penuh dari hasil sementara.

## XAI dan anotasi area lesi

Grad-CAM dan Score-CAM memakai kelas anotasi yang sama sebagai target pada semua model. Panel juga mencatat kelas prediksi. Citra uji yang sama per subtipe dipakai lintas model, dengan beberapa kasus salah sebagai tambahan. Sampel sintetis XAI menggunakan noise terpisah dari himpunan sintetis yang masuk train. Setiap panel menyimpan array heatmap mentah dalam NPZ, gambar PNG, dan kunci mask di `summary/xai_index.csv`.

Penilai dapat membuat mask biner PNG, dengan piksel bukan nol untuk area lesi. Gunakan nama/path pada kolom `annotation_key` relatif terhadap folder `annotations`. Untuk citra asli, mask boleh dibuat pada ukuran asli. Untuk sintetis, samakan mask dengan pembingkaian citra sintetis. Skor AOI dapat dihitung setelah training selesai.

```bash
modal volume put breakhis-original-data ./annotations /annotations
modal run modal_train.py::score_aoi --run-id breakhis-neural-a10-holdout-v1
```

`summary/xai_aoi_summary.csv` menyimpan jumlah panel yang memiliki anotasi serta proporsi titik terpanas Grad-CAM dan Score-CAM yang masuk dalam mask. Baris tanpa anotasi menjadi analisis visual. Tanda pada panel menunjukkan area yang dipakai untuk pengecekan dan prediksi model tetap tercatat di indeks.

Rujukan penggunaan CLI, fungsi GPU, dan penyimpanan [Modal GPU](https://modal.com/docs/guide/gpu), [Modal Volumes](https://modal.com/docs/guide/volumes), [Modal Run](https://modal.com/docs/cli/latest/run).

## Verifikasi lokal

- Pembagian ulang dari manifest menghasilkan test fold berisi 294, 385, dan 438 citra. Ketiganya memuat tujuh kelas dengan pasien terpisah dari train.
- Uji CPU memeriksa training ConvNeXt satu epoch dan pemuatan checkpoint, forward/backward cGAN 64×64 dan 128×128, serta ekstraksi PFTAS dan fitting SVM pada data uji buatan.
- Uji CPU tambahan menjalankan seluruh 12 skenario klasik pada sampel preview, memeriksa keluaran prediksi, dan mengulang job untuk memastikan skenario yang selesai dilewati.
- Uji keluaran memeriksa plot ROC, confusion matrix, bootstrap berpasangan, file Grad-CAM dan Score-CAM, serta penghitungan ulang AOI.
- CLI StyleGAN2-ADA resmi menerima dataset kondisional 128×128 melalui dry run. Uji CPU juga memeriksa gradien orde kedua untuk transformasi geometris ADA setelah penyesuaian ke PyTorch 2.5.

Run holdout sudah menyelesaikan semua skenario pada CPU dan Modal A10. Lihat [ringkasan hasil](results/README.md).

## Konfigurasi run yang dilaporkan

```bash
Run ID: breakhis-neural-a10-holdout-v1
```

Flag `--folds 1` memilih satu split tetap dari pembagian pasien yang sudah dibuat
(31 pasien train, 13 pasien test). Ketiga seed memakai pasien test yang sama.
Hasil model klasik untuk pembanding memakai prediksi dari split ini juga.
Run ini memakai checkpoint StyleGAN2-ADA tepat 200 kimg dan cGAN 200 epoch
dari run T4 sebelumnya untuk seed 0. Kedua generator untuk seed 1 dan 2
dilatih dari awal di A10.

## Model klasik dengan data sintetis GAN

Setelah run klasik dan GPU selesai, unduh artefak keduanya. Run GPU lokal
perlu memuat `config.json`, `folds.csv`, serta `samples.csv` dan folder `images/`
di bawah setiap generator. Data sintetis dihasilkan oleh run GPU yang sama.

```bash
python -m pip install numpy==1.26.4 scikit-learn==1.7.2 mahotas==1.4.18 \
  joblib==1.6.0 Pillow==13.0.0 matplotlib==3.10.7
python -m breast_experiment.classical_gan \
  --data results/source-data \
  --baseline results/breakhis-classical-local-holdout-v1 \
  --gan-run results/breakhis-neural-a10-holdout-v1 \
  --output results/breakhis-classical-gan-224-holdout-v1 --image-size 224
```

Ekstensi CPU menjalankan SVM, Random Forest, dan k-NN dengan PFTAS serta
Haralick + histogram RGB. Dengan `--image-size 224`, seluruh citra train dan
test, termasuk citra sintetis, di-resize ke 224 × 224 memakai interpolasi
bilinear sebelum ekstraksi fitur. Semua classifier dilatih ulang untuk
keempat kondisi sampling. Scaler tetap dihitung dari citra latih asli.
Tanpa opsi ukuran, runner hanya melatih metode GAN dan memakai hasil baseline
serta Random Oversampling dari run klasik pada ukuran semula.
