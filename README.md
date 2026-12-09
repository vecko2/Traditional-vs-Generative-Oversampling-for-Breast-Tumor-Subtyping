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

## Latest 256→224 experiment

Synthetic images were generated at 256 × 256. ConvNeXt-Tiny trained on 224 × 224 crops, and classical ML features were extracted after a 224 × 224 resize.

| ConvNeXt-Tiny training data | Mean accuracy | Mean macro-F1 | Mean macro-AUC |
| --- | ---: | ---: | ---: |
| No oversampling | 47.05% | 0.463 | 0.785 |
| Random Oversampling | 46.15% | 0.452 | 0.791 |
| cGAN | **48.64%** | **0.487** | **0.800** |
| StyleGAN2-ADA | 46.03% | 0.456 | 0.784 |

cGAN had the highest ConvNeXt mean accuracy. Its paired patient-bootstrap accuracy difference from the baseline was +1.59 percentage points (95% interval: +0.22 to +3.26); its macro-F1 interval crossed zero. The test split contains 13 patients, so treat the result as exploratory. Classical ML ran 24 classifier-feature-sampling combinations; its highest accuracy was 43.42% from Random Forest with Haralick + RGB histogram features and no oversampling.

[Full report, plots, XAI examples, and per-seed result artifacts](reports/breakhis-256-224/README.md)

## Training on Modal

[Modal training and output guide](TRAINING_MODAL.md) covers the patient holdout, training, result downloads, and AOI scoring. [Research papers and source links](papers/README.md) and the [experiment methods](catatan-metode-eksperimen.md) are stored in this repository.
