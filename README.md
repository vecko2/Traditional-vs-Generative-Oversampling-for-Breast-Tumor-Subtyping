# A Comparison of Random Oversampling, cGAN, and StyleGAN2-ADA for Classifying Seven Breast Tumor Subtypes with ConvNeXt-Tiny on the BreaKHis 200× Dataset

## Abstract

Breast tumor subtypes with fewer training images can be harder to classify. This project will compare three ways to balance the training data and measure how they affect ConvNeXt-Tiny's performance. It will also use heatmaps to check whether the model highlights tumor regions in real and synthetic images.

## Dataset

The study will use 1,117 H&E-stained images from the BreaKHis 200× subset. Images will be prepared at 224 × 224 pixels and normalized using ImageNet statistics. [BreaKHis dataset paper](https://pubmed.ncbi.nlm.nih.gov/26540668/)

- **Benign (623 images)** — adenosis, fibroadenoma, phyllodes tumor, and tubular adenoma.
- **Malignant (494 images)** — lobular carcinoma, mucinous carcinoma, and papillary carcinoma.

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
