# A Comparison of Random Oversampling, cGAN, and StyleGAN2-ADA for Classifying Seven Breast Tumor Subtypes with ConvNeXt-Tiny on the BreaKHis 200× Dataset

## Abstract

Breast tumor subtypes with fewer training images can be harder to classify. This study compares three oversampling methods against a ConvNeXt-Tiny baseline and uses Grad-CAM and Score-CAM to visualize classifier responses on real and synthetic images.

## Dataset

The study used 1,117 H&E-stained images from the BreaKHis 200× subset. Classifier inputs were prepared at 224 × 224 pixels and normalized using ImageNet statistics. [BreaKHis dataset paper](https://pubmed.ncbi.nlm.nih.gov/26540668/)

- **Benign (623 images)** — adenosis, fibroadenoma, phyllodes tumor, and tubular adenoma.
- **Malignant (494 images)** — lobular carcinoma, mucinous carcinoma, and papillary carcinoma.

The notebook uses the original 200× PNGs for all four scenarios and resizes images during preprocessing. To use the original subset ZIP, place `BreaKHis-200x-original.zip` in `/content` on Colab or set `BREAKHIS_ORIGINAL_ZIP` to its location. If the subset ZIP is unavailable, the notebook can download the official archive and extract the seven 200× classes. [Dataset source and license](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-BreakHis/)

The [preview archive](dataset/breakhis-200x-preview.zip) contains 224 × 224 lossy JPEGs for browsing and a manifest with source filenames and patient identifiers. Use the original PNGs for classifier training, GAN training, evaluation, and XAI.

### BreaKHis 200× image previews

One H&E-stained image per subtype from the preview archive.

**Benign**

| Adenosis | Fibroadenoma | Phyllodes tumor | Tubular adenoma |
| --- | --- | --- | --- |
| <img src="asset/adenosis.jpg" width="150" alt="BreaKHis 200× adenosis"> | <img src="asset/fibroadenoma.jpg" width="150" alt="BreaKHis 200× fibroadenoma"> | <img src="asset/phyllodes-tumor.jpg" width="150" alt="BreaKHis 200× phyllodes tumor"> | <img src="asset/tubular-adenoma.jpg" width="150" alt="BreaKHis 200× tubular adenoma"> |

**Malignant**

| Lobular carcinoma | Mucinous carcinoma | Papillary carcinoma |
| --- | --- | --- |
| <img src="asset/lobular-carcinoma.jpg" width="150" alt="BreaKHis 200× lobular carcinoma"> | <img src="asset/mucinous-carcinoma.jpg" width="150" alt="BreaKHis 200× mucinous carcinoma"> | <img src="asset/papillary-carcinoma.jpg" width="150" alt="BreaKHis 200× papillary carcinoma"> |

## Model and oversampling methods

All four scenarios start with the same ImageNet-pretrained ConvNeXt-Tiny model and use the same training settings.

| Scenario | Training data |
| --- | --- |
| No oversampling | Real images with their original class distribution |
| Random Oversampling | Extra copies of real images from classes with fewer samples |
| cGAN | Real images plus synthetic images generated for specific tumor subtypes |
| StyleGAN2-ADA | Real images plus synthetic images generated using StyleGAN2-ADA |

All oversampling methods use the same target count per class (192 training images per subtype, adding 521 samples to the original 823 training images). Two GAN generation resolutions were trained and evaluated in this repository: an initial **128 × 128** run and the latest **256 × 256** run (with ConvNeXt-Tiny training on 224 × 224 crops). The classical comparison tests SVM (RBF, C=5), Random Forest (300 trees), and k-NN (k=5, distance-weighted) with PFTAS (162 features) or Haralick + RGB histograms (109 features) across **all four** sampling conditions (24 combinations total) at 224 × 224 resolution.

## Evaluation

- **Data split.** Use one fixed patient holdout (`fold-1`) with 823 training images from 31 patients and 294 test images from 13 unseen patients. All three training seeds (0, 1, 2) use this exact split. Oversampling is applied only to training images; test evaluation uses only original PNGs.
- **Performance.** Compare accuracy, macro F1, macro ROC AUC, per-class precision/recall/F1, and confusion matrices. Report paired patient-level bootstrap 95% confidence intervals (2,000 resamples) against the unbalanced baseline.
- **Heatmaps.** Apply Grad-CAM and Score-CAM to real test images across all four ConvNeXt scenarios and to separate synthetic samples from cGAN and StyleGAN2-ADA. Because expert tumor region masks (AOI) are unavailable (`0` annotated panels), XAI interpretation is limited to qualitative visual inspection.

## Results

### ConvNeXt-Tiny (256→224 and 128→224 GAN runs)

All metrics below are mean ± SD across three training seeds (0, 1, 2) on the same 294 held-out test images from 13 unseen patients.

#### Latest 256→224 run (`reports/breakhis-256-224`)

Synthetic images were generated at 256 × 256 (cGAN: 200 epochs; StyleGAN2-ADA: 100 kimg). ConvNeXt-Tiny trained on 224 × 224 crops for 25 epochs (5 frozen + 20 fine-tuned).

| ConvNeXt-Tiny training data | Mean accuracy | Mean macro-F1 | Mean macro-AUC | Δ accuracy vs. baseline (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| No oversampling | 47.05% ± 3.16 | 0.463 ± 0.026 | 0.785 ± 0.002 | — |
| Random Oversampling | 46.15% ± 1.93 | 0.452 ± 0.022 | 0.791 ± 0.009 | −0.91 pp |
| cGAN | **48.64% ± 1.56** | **0.487 ± 0.021** | **0.800 ± 0.009** | +1.59 pp (+0.22 to +3.26) |
| StyleGAN2-ADA | 46.03% ± 1.19 | 0.456 ± 0.016 | 0.784 ± 0.014 | −1.02 pp |

In the 256→224 run, cGAN achieved the highest ConvNeXt mean accuracy (+1.59 percentage points; paired patient bootstrap 95% CI: +0.22 to +3.26), while its macro-F1 difference (+0.024, 95% CI: −0.003 to +0.034) still crossed zero. Because the test split contains only 13 patients, treat the result as exploratory.

#### Initial 128→224 run (`results/breakhis-neural-a10-holdout-v1`)

Synthetic images were generated at 128 × 128 (cGAN: 200 epochs; StyleGAN2-ADA: 200 kimg) and resized to 224 × 224 for ConvNeXt-Tiny.

| ConvNeXt-Tiny training data | Mean accuracy | Mean macro-F1 | Mean macro-AUC | Δ accuracy vs. baseline (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| No oversampling | 47.05% ± 3.16 | 0.463 ± 0.026 | 0.785 ± 0.002 | — |
| Random Oversampling | 46.15% ± 1.93 | 0.452 ± 0.022 | 0.791 ± 0.009 | −0.91 pp (−3.32 to +1.48) |
| cGAN | **48.75% ± 2.08** | **0.479 ± 0.033** | **0.793 ± 0.012** | +1.70 pp (−1.74 to +5.33) |
| StyleGAN2-ADA | 47.28% ± 1.89 | 0.469 ± 0.039 | 0.791 ± 0.003 | +0.23 pp (−4.42 to +4.48) |

In the 128→224 run, cGAN also led ConvNeXt accuracy (+1.70 pp), but all three 95% patient-bootstrap intervals against the baseline crossed zero. Across all four ConvNeXt scenarios, the minority subtype `phyllodes_tumor` remained at 0.000 recall/F1.

![ConvNeXt metrics across four oversampling conditions](reports/breakhis-256-224/convnext-metrics.png)

### Classical Machine Learning (24 combinations at 224 × 224)

All 24 combinations (SVM RBF, Random Forest, k-NN × PFTAS, Haralick + RGB × No oversampling, ROS, cGAN, StyleGAN2-ADA; 72 fits per run across 3 seeds) were evaluated after resizing training and test images to 224 × 224.

| Experiment | Best combination | Mean accuracy | Mean macro-F1 | Mean macro-AUC |
| --- | --- | ---: | ---: | ---: |
| 256→224 (overall best) | Random Forest + Haralick/RGB (No oversampling) | **43.42% ± 1.04** | **0.444 ± 0.012** | 0.748 ± 0.008 |
| 256→224 (best AUC) | Random Forest + Haralick/RGB + cGAN | 35.94% ± 0.80 | 0.393 ± 0.020 | **0.752 ± 0.013** |
| 256→224 (best SVM) | SVM + PFTAS + cGAN | 35.7% ± 1.6 | 0.353 ± 0.016 | 0.642 ± 0.019 |
| 256→224 (best k-NN) | k-NN + PFTAS + cGAN | 33.1% ± 0.5 | 0.314 ± 0.005 | 0.636 ± 0.003 |
| 128→224 (best RF + GAN) | Random Forest + Haralick/RGB + StyleGAN2-ADA | 40.59% ± 2.55 | 0.441 ± 0.024 | **0.767 ± 0.006** |
| Native size baseline | Random Forest + Haralick/RGB (No oversampling) | 41.16% ± 1.18 | 0.422 ± 0.010 | 0.751 ± 0.007 |

Across both 224 × 224 classical runs, Random Forest with Haralick + RGB histograms and no oversampling achieved the highest accuracy and macro-F1, and paired patient bootstrap 95% intervals for GAN vs. baseline crossed zero across all 24 combinations. ConvNeXt-Tiny (+ cGAN) outperformed the best classical classifier by more than 5 percentage points.

![Classical ML accuracy across 24 combinations (256→224)](reports/breakhis-256-224/classical-accuracy.png)

### Explainability (Grad-CAM and Score-CAM)

The 256→224 ConvNeXt run generated **300 XAI panels** (and the 128→224 run index recorded **450 panels**), each pairing the input image with Grad-CAM and Score-CAM overlays across real test images and synthetic GAN samples. Because BreaKHis does not include tumor-region segmentation masks and no expert histopathologist annotations are available (**0 annotated AOI panels** in both runs), these heatmaps are interpreted qualitatively rather than as clinical proof of tumor localization.

| Sample | Target & predicted class | Grad-CAM & Score-CAM panel |
| --- | --- | --- |
| cGAN (256×256) | Papillary carcinoma | ![cGAN papillary carcinoma XAI example](reports/breakhis-256-224/xai-examples/cgan-papillary_carcinoma-017.png) |
| StyleGAN2-ADA (256×256) | Mucinous carcinoma | ![StyleGAN2-ADA mucinous carcinoma XAI example](reports/breakhis-256-224/xai-examples/stylegan-mucinous_carcinoma-023.png) |

## Artifacts and repository index

- [256→224 full report, plots, and XAI examples](reports/breakhis-256-224/README.md) · [24 classical combinations table (256→224)](reports/breakhis-256-224/metrics-classical.md)
- [128→224 classical ML report](reports/breakhis-classical-128-to-224/README.md) · [128→224 results overview](results/README.md)
- [Evaluation notebook](penilaian-breakhis.ipynb)
- **Excluded incomplete runs:** Additional `ResNet50`, `Swin-T`, and `ViT-B/16` Modal runs (`breakhis-256-resnet50-swin-seeds012-v1`, `breakhis-256-vit-honey-seeds012-v1`) stopped before completing 25 epochs when the workspace was deactivated on 9 December 2026 and are excluded from all comparison tables.

## Training on Modal

[Modal training and output guide](TRAINING_MODAL.md) covers the patient holdout, training, result downloads, and AOI scoring. [Research papers and source links](papers/README.md) and the [experiment methods](catatan-metode-eksperimen.md) are stored in this repository.
