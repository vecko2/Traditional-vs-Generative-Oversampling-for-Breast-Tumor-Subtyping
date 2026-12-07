# Perbandingan Random Oversampling, cGAN, dan StyleGAN2-ADA untuk Klasifikasi Tujuh Subtipe Tumor Payudara dengan ConvNeXt-Tiny pada Dataset BreaKHis 200×

## Pembagian tugas

### 1. Muhammad Fatih Al Fawwaz — Dataset dan Random Oversampling

- Siapkan citra BreaKHis 200× untuk tujuh subtipe, cek distribusi kelas, dan samakan prapemrosesan untuk semua skenario.
- Susun split 75:25 dan fold validasi silang berdasarkan ID pasien. Bagikan daftar pembagian data dan jumlah citra per kelas pada setiap bagian latih.
- Terapkan Random Oversampling dengan mengambil ulang citra kelas minoritas di bagian latih. Serahkan daftar indeks sampel ke Berliana. Untuk pembanding machine learning klasik, jalankan SVM pada fitur citra dengan dan tanpa Random Oversampling.

### 2. Muhammad Hisyam Al Arby — Oversampling dengan cGAN dan StyleGAN2-ADA

- Siapkan cGAN sebagai metode GAN awal dan tingkatkan resolusi keluarannya dari 64×64 ke 128×128. Latih generator untuk menghasilkan citra kelas minoritas.
- Terapkan StyleGAN2-ADA sebagai pembanding langsung dari metode pada paper ResViT-GANNet. Gunakan target jumlah citra per kelas yang sama dengan cGAN dan Random Oversampling. Catat bahwa paper menerapkan StyleGAN2-ADA pada BACH, sedangkan eksperimen ini mengujinya pada BreaKHis 200×. [Zhou dkk., 2025](https://doi.org/10.1186/s12880-025-01940-6)
- Latih kedua generator hanya pada bagian latih tiap split atau fold. Serahkan citra sintetis, label, dan jumlah sampel per kelas ke Berliana. Siapkan sampel sintetis terpisah untuk analisis XAI oleh Nazhif.

### 3. Berliana Sarlita Rahajeng — Pelatihan ConvNeXt-Tiny dan evaluasi

- Latih ConvNeXt-Tiny dengan konfigurasi yang sama pada empat skenario: tanpa oversampling sebagai baseline, Random Oversampling, cGAN, dan StyleGAN2-ADA.
- Jalankan hold-out 75:25 dan validasi silang terstratifikasi hingga tujuh fold sesuai jumlah pasien per kelas. Gunakan citra asli untuk evaluasi dan simpan model serta prediksi tiap skenario.
- Bandingkan akurasi, macro-F1, precision, recall, ROC-AUC, dan confusion matrix. Hitung selisih akurasi terhadap baseline dengan bootstrap berpasangan per pasien dan laporkan interval kepercayaan 95%. Bahas perubahan performa kelas minoritas.

### 4. Nazhif Berlian Nashrullah — Analisis heatmap XAI dan rangkuman hasil

- Bandingkan Grad-CAM dan Score-CAM dari keempat model pada citra uji asli yang sama. Sertakan prediksi benar dan salah.
- Buat heatmap pada sampel sintetis terpisah dari cGAN dan StyleGAN2-ADA. Cek apakah titik terpanas berada dalam area tumor yang ditandai oleh penilai dengan kompetensi histopatologi. Laporkan persentasenya jika anotasi tersedia. Jika area tumor belum bisa diverifikasi, sajikan hasil sebagai pengamatan visual.
- Satukan tabel performa dan panel citra asli, citra sintetis, anotasi area tumor, serta heatmap untuk laporan dan presentasi.

## Alur kerja tim

- **Mulai paralel.** Fatih menyiapkan split, Hisyam menyiapkan kedua generator, Berliana menyiapkan pipeline pelatihan dan evaluasi, dan Nazhif menyiapkan Grad-CAM, Score-CAM, serta cara menilai area tumor.
- **Kunci pembagian data.** Fatih membagikan daftar pasien dan citra tiap bagian. Setelah itu, Berliana menjalankan baseline, Fatih menyiapkan Random Oversampling, dan Hisyam mulai melatih cGAN serta StyleGAN2-ADA. Semua oversampling dilakukan pada bagian latih.
- **Serahkan hasil per skenario.** Fatih dan Hisyam mengirim hasil yang sudah siap ke Berliana agar pelatihan langsung berjalan. Berliana menyerahkan model dan prediksi ke Nazhif secara bertahap, dimulai dari baseline.
- **Gabungkan hasil.** Catat penanggung jawab, status, dan tautan keluaran tiap skenario dalam satu tabel progres. Cocokkan ID split atau fold sebelum menggabungkan hasil performa dan heatmap.
