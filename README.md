# A Comparison of Random Oversampling, cGAN, and StyleGAN2-ADA for Classifying Seven Breast Tumor Subtypes with ConvNeXt-Tiny on the BreaKHis 200× Dataset

## Abstract

Breast tumor subtypes with fewer training images can be harder to classify. This project will compare three ways to balance the training data and measure how they affect ConvNeXt-Tiny's performance. It will also use heatmaps to check whether the model highlights tumor regions in real and synthetic images.

## Dataset

The study will use 1,117 H&E-stained images from the BreaKHis 200× subset. Images will be prepared at 224 × 224 pixels and normalized using ImageNet statistics. [BreaKHis dataset paper](https://pubmed.ncbi.nlm.nih.gov/26540668/)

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

All four scenarios will start with the same ImageNet-pretrained ConvNeXt-Tiny model and use the same training settings.

| Scenario | Training data |
| --- | --- |
| No oversampling | Real images with their original class distribution |
| Random Oversampling | Extra copies of real images from classes with fewer samples |
| cGAN | Real images plus synthetic images generated for specific tumor subtypes |
| StyleGAN2-ADA | Real images plus synthetic images generated using the GAN method from ResViT-GANNet |

All oversampling methods will use the same target count per class. A separate SVM comparison will test Random Oversampling with a traditional classifier. [ResViT-GANNet paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12482568/)

## Evaluation

- **Data split.** Use a 75:25 hold-out split and up to seven cross-validation folds. Keep each patient's images together, oversample only the training data, and evaluate on real images.
- **Performance.** Compare accuracy, macro F1, ROC AUC, per-class precision and recall, and confusion matrices. Report accuracy differences from the baseline with 95% confidence intervals based on patient-level resampling.
- **Heatmaps.** Apply Grad-CAM and Score-CAM to the same real test images across all four models and to separate synthetic samples from both GANs. If expert annotations are available, measure how often the heatmap peak falls inside the marked tumor region.
