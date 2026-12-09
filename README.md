# A Comparison of Random Oversampling, cGAN, and StyleGAN2-ADA for Classifying Seven Breast Tumor Subtypes with ConvNeXt-Tiny on the BreaKHis 200× Dataset

Eksperimen ini membandingkan strategi oversampling untuk klasifikasi tujuh subtipe tumor payudara pada 1.117 citra BreaKHis 200×. Data dibagi berdasarkan pasien menjadi **823 citra train dari 31 pasien** dan **294 citra test dari 13 pasien**. Tiga seed pelatihan (0, 1, 2) memakai split yang sama.

| Jalur | Model dan fitur | Kombinasi per resolusi GAN |
| --- | --- | ---: |
| Deep learning | ConvNeXt-Tiny pretrained ImageNet | 4 skenario |
| ML tradisional | SVM RBF, Random Forest, k-NN × PFTAS atau Haralick + histogram RGB | 24 kombinasi |

Kedua jalur menguji empat skenario latih **tanpa oversampling**, **Random Oversampling**, **cGAN**, dan **StyleGAN2-ADA**. Oversampling hanya dilakukan pada train. cGAN dan StyleGAN2-ADA menghasilkan citra **128×128** atau **256×256**. Input ConvNeXt dan ekstraksi fitur ML berukuran **224×224** pada kedua eksperimen.

```mermaid
flowchart LR
    A["BreaKHis 200×"] --> B["Split berdasarkan pasien"]
    B --> C["Train · 823 citra"]
    B --> D["Test asli → input 224×224"]
    C --> E["Baseline / Random / cGAN / StyleGAN2-ADA"]
    E --> F["Input 224×224"]
    F --> G["Latih ConvNeXt-Tiny"]
    F --> H["Ekstraksi 2 set fitur dan latih 3 model ML"]
    G --> I["Evaluasi ConvNeXt"]
    H --> J["Evaluasi ML"]
    D --> I
    D --> J
```

## Ringkasan hasil

| GAN → input | ConvNeXt baseline | ConvNeXt terbaik | ML tradisional terbaik |
| --- | ---: | --- | --- |
| 128 → 224 | 47,05% | cGAN · 48,75% | RF + Haralick/RGB, baseline · 43,42% |
| 256 → 224 | 47,05% | cGAN · 48,64% | RF + Haralick/RGB, baseline · 43,42% |

Angka menunjukkan akurasi uji rata-rata dari tiga seed pada split pasien yang sama. Random Forest + Haralick/RGB tanpa oversampling adalah ML terbaik pada kedua eksperimen.

## Visualisasi hasil

### Perbandingan akurasi

![Bar chart akurasi empat skenario ConvNeXt dan model ML terbaik untuk kedua ukuran GAN](results/figures/accuracy-overview.png)

Garis pada bar menunjukkan simpangan baku (SD) antar seed. Grafik interval bootstrap di bawah memakai CI 95% berpasangan per pasien.

### ConvNeXt-Tiny

**GAN 128 → input 224**

![Bar chart akurasi, macro-F1, dan macro-AUC ConvNeXt untuk GAN 128](results/figures/128-to-224/convnext-metrics.png)

**GAN 256 → input 224**

![Bar chart akurasi, macro-F1, dan macro-AUC ConvNeXt untuk GAN 256](results/figures/256-to-224/convnext-metrics.png)

### ML tradisional · 24 kombinasi per eksperimen

<details>
<summary>GAN 128 → input 224 · bar chart akurasi dan heatmap ketiga metrik</summary>

![Bar chart akurasi 24 kombinasi ML untuk GAN 128](results/figures/128-to-224/classical-accuracy.png)

![Heatmap akurasi, macro-F1, dan macro-AUC untuk 24 kombinasi ML pada GAN 128](results/figures/128-to-224/classical-metric-heatmap.png)

</details>

<details>
<summary>GAN 256 → input 224 · bar chart akurasi dan heatmap ketiga metrik</summary>

![Bar chart akurasi 24 kombinasi ML untuk GAN 256](results/figures/256-to-224/classical-accuracy.png)

![Heatmap akurasi, macro-F1, dan macro-AUC untuk 24 kombinasi ML pada GAN 256](results/figures/256-to-224/classical-metric-heatmap.png)

</details>

### Perubahan terhadap baseline dan hasil per subtipe

Garis vertikal nol menandai baseline pada grafik bootstrap. Heatmap recall membandingkan empat skenario ConvNeXt dengan kombinasi ML berakurasi tertinggi.

<details>
<summary>GAN 128 → input 224 · bootstrap ConvNeXt dan ML, serta recall tujuh subtipe</summary>

![CI bootstrap ConvNeXt untuk GAN 128](results/figures/128-to-224/convnext-paired-delta.png)

![CI bootstrap ML tradisional untuk GAN 128](results/figures/128-to-224/classical-paired-delta.png)

![Heatmap recall rata-rata tujuh subtipe untuk GAN 128](results/figures/128-to-224/subtype-recall.png)

</details>

<details>
<summary>GAN 256 → input 224 · bootstrap ConvNeXt dan ML, serta recall tujuh subtipe</summary>

![CI bootstrap ConvNeXt untuk GAN 256](results/figures/256-to-224/convnext-paired-delta.png)

![CI bootstrap ML tradisional untuk GAN 256](results/figures/256-to-224/classical-paired-delta.png)

![Heatmap recall rata-rata tujuh subtipe untuk GAN 256](results/figures/256-to-224/subtype-recall.png)

</details>

### Confusion matrix, ROC, dan panel XAI

Contoh confusion matrix dan kurva ROC dari **seed 0**. Artefak tiap skenario dan seed ada di [indeks hasil lengkap](docs/eksperimen.md#artefak-hasil).

| Eksperimen | ConvNeXt + cGAN | Random Forest + Haralick/RGB tanpa oversampling |
| --- | --- | --- |
| 128 → 224 | [Confusion matrix](results/breakhis-neural-a10-holdout-v1/summary/convnext_cgan/seed-0/confusion.png) · [ROC](results/breakhis-neural-a10-holdout-v1/summary/convnext_cgan/seed-0/roc.png) | [Confusion matrix](results/breakhis-classical-gan-224-holdout-v1/summary/rf_texture_color_original/seed-0/confusion.png) · [ROC](results/breakhis-classical-gan-224-holdout-v1/summary/rf_texture_color_original/seed-0/roc.png) |
| 256 → 224 | [Confusion matrix](results/breakhis-convnext-a10-256-parallel-v1/summary/convnext_cgan/seed-0/confusion.png) · [ROC](results/breakhis-convnext-a10-256-parallel-v1/summary/convnext_cgan/seed-0/roc.png) | [Confusion matrix](results/breakhis-classical-gan-256-parallel-v1/summary/rf_texture_color_original/seed-0/confusion.png) · [ROC](results/breakhis-classical-gan-256-parallel-v1/summary/rf_texture_color_original/seed-0/roc.png) |

Panel Grad-CAM dan Score-CAM memperlihatkan contoh citra asli dan sintetis. Belum ada mask area tumor untuk mengukur kecocokan heatmap.

<details>
<summary>Contoh panel XAI · GAN 128 → input 224</summary>

![Citra asli dengan Grad-CAM dan Score-CAM](results/figures/128-to-224/xai-examples/real-lobular_carcinoma-004.png)

![cGAN dengan Grad-CAM dan Score-CAM](results/figures/128-to-224/xai-examples/cgan-mucinous_carcinoma-016.png)

![StyleGAN2-ADA dengan Grad-CAM dan Score-CAM](results/figures/128-to-224/xai-examples/stylegan-lobular_carcinoma-022.png)

</details>

<details>
<summary>Contoh panel XAI · GAN 256 → input 224</summary>

![Citra asli dengan Grad-CAM dan Score-CAM](results/figures/256-to-224/xai-examples/real-lobular_carcinoma-004.png)

![cGAN dengan Grad-CAM dan Score-CAM](results/figures/256-to-224/xai-examples/cgan-papillary_carcinoma-017.png)

![StyleGAN2-ADA dengan Grad-CAM dan Score-CAM](results/figures/256-to-224/xai-examples/stylegan-mucinous_carcinoma-023.png)

</details>

## Isi repo

| Folder | Isi |
| --- | --- |
| [docs/](docs/) | Protokol, perintah reproduksi, indeks hasil, dan referensi |
| [breast_experiment/](breast_experiment/) | Training ConvNeXt dan GAN di Modal, ML lokal, evaluasi, skrip grafik, serta notebook penilaian dan Kaggle |
| [results/](results/) | Metrik, prediksi, konfigurasi, grafik, dan panel XAI |
| [dataset/](dataset/) | Contoh citra untuk pratinjau |

Mulai dari [panduan eksperimen](docs/eksperimen.md) untuk perintah training dan hasil lengkap.
