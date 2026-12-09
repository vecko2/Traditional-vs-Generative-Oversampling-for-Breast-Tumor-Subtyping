# Metode eksperimen dan rujukan


## Pembanding machine learning tradisional

Gunakan **SVM RBF, Random Forest, dan k-NN** dengan dua set fitur. Spanhol dkk. menguji PFTAS dan SVM pada BreaKHis untuk klasifikasi jinak vs ganas. Boumaraf dkk. membandingkan ketiga classifier untuk delapan subtipe BreaKHis. Pada 200×, Random Forest dan k-NN memperoleh akurasi lebih tinggi daripada SVM di protokol mereka. Studi ini memakai tujuh subtipe dan fold pasien sendiri. [Spanhol dkk., Tabel VI](https://www.inf.ufpr.br/lesoliveira/download/TBME-00608-2015-R2-preprint.pdf), [Boumaraf dkk., Tabel 1](https://doi.org/10.3390/diagnostics11030528)

- **PFTAS** menghasilkan 54 nilai per kanal merah, hijau, dan biru, total 162 fitur per citra.
- **Haralick + histogram RGB** menggabungkan 13 fitur tekstur yang dirata-ratakan dari empat arah dengan 32 bin histogram ternormalisasi per kanal, total 109 fitur. Ini adaptasi dari studi multikelas yang memakai fitur tekstur dan warna bersama deskriptor bentuk. [Sharma dan Mehra](https://pmc.ncbi.nlm.nih.gov/articles/PMC7256154/), [Boumaraf dkk.](https://doi.org/10.3390/diagnostics11030528)

Latih setiap pasangan classifier dan fitur pada data asli serta Random Oversampling. Gunakan scaler yang sama dari data train asli setiap fold. Tetapkan SVM RBF dengan C=5 dan gamma dari data train asli, Random Forest dengan 300 pohon, serta k-NN dengan lima tetangga dan bobot jarak. Gunakan seed yang sama untuk sampling dan Random Forest pada perbandingan berpasangan.

## Skenario eksperimen

| Model | Skenario data train | Perbandingan |
| --- | --- | --- |
| ConvNeXt-Tiny | Asli, Random Oversampling, cGAN, StyleGAN2-ADA kondisional | Bandingkan strategi oversampling dengan classifier tetap. |
| SVM RBF, Random Forest, k-NN | Dua set fitur, masing-masing diuji dengan data asli dan Random Oversampling | Ukur efek fitur, classifier, dan oversampling dalam 12 skenario. |

Gunakan target kelas terbesar pada bagian train untuk ketiga strategi oversampling. Untuk cGAN dan StyleGAN2-ADA, latih generator hanya di bagian train. Rancangan awal memakai resolusi sintetis 128×128 untuk keduanya agar resolusi output sama dalam perbandingan generatif. Zhou dkk. menghasilkan 100 citra per kelas pada 1024×1024 di BACH. Di proyek ini, jumlah tambahan mengikuti kekurangan tiap kelas pada BreaKHis. [Zhou dkk., bagian Data generation module](https://pmc.ncbi.nlm.nih.gov/articles/PMC12482568/), [Karras dkk., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/8d30aa96e72440759f74bd2306c1fa3d-Abstract.html), [Implementasi resmi StyleGAN2-ADA PyTorch](https://github.com/NVlabs/stylegan2-ada-pytorch)


## Evaluasi

Laporkan akurasi, macro-F1, recall tiap subtipe, dan confusion matrix. Pada pasangan yang ingin dibandingkan, gunakan fold dan seed yang sama. Untuk selisih akurasi, rangkum prediksi uji dari tiga seed pada split yang sama dan gunakan bootstrap berpasangan dengan pasien sebagai unit resampling. Laporkan interval kepercayaan dan variasi antarseed. Gunakan Grad-CAM dan Score-CAM pada citra uji asli yang sama serta sampel sintetis terpisah. Jika penilai menandai area lesi, laporkan proporsi titik terpanas heatmap yang berada di dalam area itu.
