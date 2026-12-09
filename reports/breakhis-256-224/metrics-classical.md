# Hasil lengkap ML tradisional, tiga seed

Semua angka adalah rata-rata ± simpangan baku pada test split yang sama.

| Model | Fitur | Sampling | Akurasi | Macro-F1 | Macro-AUC |
| --- | --- | --- | ---: | ---: | ---: |
| KNN | PFTAS | cGAN | 0.331 ± 0.005 | 0.314 ± 0.005 | 0.636 ± 0.003 |
| KNN | PFTAS | Tanpa oversampling | 0.330 ± 0.000 | 0.313 ± 0.000 | 0.636 ± 0.000 |
| KNN | PFTAS | Random | 0.271 ± 0.014 | 0.270 ± 0.014 | 0.618 ± 0.002 |
| KNN | PFTAS | StyleGAN2-ADA | 0.312 ± 0.021 | 0.304 ± 0.012 | 0.641 ± 0.006 |
| KNN | Haralick + RGB | cGAN | 0.264 ± 0.013 | 0.282 ± 0.017 | 0.640 ± 0.005 |
| KNN | Haralick + RGB | Tanpa oversampling | 0.279 ± 0.000 | 0.286 ± 0.000 | 0.651 ± 0.000 |
| KNN | Haralick + RGB | Random | 0.256 ± 0.021 | 0.281 ± 0.014 | 0.644 ± 0.002 |
| KNN | Haralick + RGB | StyleGAN2-ADA | 0.269 ± 0.012 | 0.280 ± 0.008 | 0.649 ± 0.009 |
| RF | PFTAS | cGAN | 0.333 ± 0.018 | 0.328 ± 0.020 | 0.650 ± 0.004 |
| RF | PFTAS | Tanpa oversampling | 0.317 ± 0.004 | 0.320 ± 0.004 | 0.645 ± 0.002 |
| RF | PFTAS | Random | 0.323 ± 0.006 | 0.322 ± 0.009 | 0.643 ± 0.004 |
| RF | PFTAS | StyleGAN2-ADA | 0.313 ± 0.012 | 0.311 ± 0.013 | 0.656 ± 0.008 |
| RF | Haralick + RGB | cGAN | 0.359 ± 0.008 | 0.393 ± 0.020 | 0.752 ± 0.013 |
| RF | Haralick + RGB | Tanpa oversampling | 0.434 ± 0.010 | 0.444 ± 0.012 | 0.748 ± 0.008 |
| RF | Haralick + RGB | Random | 0.375 ± 0.025 | 0.397 ± 0.018 | 0.749 ± 0.003 |
| RF | Haralick + RGB | StyleGAN2-ADA | 0.370 ± 0.026 | 0.385 ± 0.026 | 0.747 ± 0.006 |
| SVM | PFTAS | cGAN | 0.357 ± 0.016 | 0.353 ± 0.016 | 0.642 ± 0.019 |
| SVM | PFTAS | Tanpa oversampling | 0.340 ± 0.000 | 0.333 ± 0.000 | 0.638 ± 0.000 |
| SVM | PFTAS | Random | 0.337 ± 0.003 | 0.333 ± 0.005 | 0.638 ± 0.004 |
| SVM | PFTAS | StyleGAN2-ADA | 0.328 ± 0.007 | 0.326 ± 0.017 | 0.638 ± 0.011 |
| SVM | Haralick + RGB | cGAN | 0.289 ± 0.016 | 0.320 ± 0.024 | 0.693 ± 0.014 |
| SVM | Haralick + RGB | Tanpa oversampling | 0.337 ± 0.000 | 0.339 ± 0.000 | 0.723 ± 0.000 |
| SVM | Haralick + RGB | Random | 0.316 ± 0.000 | 0.324 ± 0.007 | 0.712 ± 0.003 |
| SVM | Haralick + RGB | StyleGAN2-ADA | 0.308 ± 0.020 | 0.305 ± 0.024 | 0.705 ± 0.010 |
