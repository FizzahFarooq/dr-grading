# Diabetic Retinopathy Grading with Transfer Learning

*An ablation study with explainability on the APTOS 2019 dataset. Fizzah Farooq, BS Data Science, COMSATS University Islamabad. Course: Artificial Neural Networks & Deep Learning.*

> Research and educational project. Not a medical device. Not for diagnosis.

All results come from files in `results/`. The confidence intervals and the image-size baseline are produced by `python -m src.robustness` (`results/robustness.json`, `results/tables/robustness.md`).

## 1. Summary

This project builds a deep learning system that looks at a photograph of the back of the eye (a **fundus photograph**) and grades **diabetic retinopathy (DR)** on the standard 5-level scale, from 0 (no DR) to 4 (proliferative DR). It also answers the clinical yes/no question: does this eye need to be **referred** to a specialist (grade 2 or higher)?

The data is the public **APTOS 2019** dataset (3,662 labelled images). Five controlled experiments compare a CNN trained from scratch, three modern pretrained CNNs, three transfer-learning strategies, a classification versus a regression output, and two training choices. The best model, **EfficientNet-B3** fine-tuned as a regression model, reached a quadratic weighted kappa (QWK) of **0.896** (95% CI 0.870 to 0.918) on a held-out test set that was predicted only once. For the referral decision it reached a sensitivity of **91.1%** (86.8% to 94.9%), a specificity of **91.6%** (88.6% to 94.5%) and an ROC-AUC of **0.971** (0.959 to 0.983).

These scores need one important warning. A simple model that sees **only the width and height of the image file** already reaches a test QWK of 0.644 and a referable ROC-AUC of 0.891. Image size stands for the camera, so part of the score of the deep network may come from recognising the camera and not from recognising disease.

On a second dataset, **IDRiD** (516 images, used only for testing), the unchanged model scores clearly lower: QWK **0.756** (0.719 to 0.790) and referable ROC-AUC **0.940** (0.917 to 0.958). See Section 8.5.

The report also covers what did **not** work: perceptual hashing, a common method for finding duplicate images, failed on this data and was replaced; the dataset contains a camera-related shortcut; and in several heatmaps, most clearly for the most severe grade, the model responds to the edge of the retina instead of to visible lesions.

**Disclaimer:** this is a research and educational project. It is not a medical device and must not be used for diagnosis.

## 2. Introduction

### 2.1 The medical problem

Diabetes slowly damages the small blood vessels of the retina. This damage is called diabetic retinopathy and is one of the leading causes of preventable blindness. It can be treated if it is found early, but screening needs trained eye specialists, and in many countries there are not enough of them. An automatic grading system could help by sorting photographs, so that specialists spend their time on the patients who need them.

### 2.2 The grading scale

| Grade | Name | What it means (simplified) |
|---|---|---|
| 0 | No DR | No visible damage. |
| 1 | Mild | Only microaneurysms: tiny bulges in the vessel walls. |
| 2 | Moderate | More lesions: small bleeds (haemorrhages), yellow fatty deposits (exudates). |
| 3 | Severe | Many bleeds in all parts of the retina; high risk of getting worse. |
| 4 | Proliferative | New, fragile blood vessels grow; they can bleed and cause blindness. |

*Table 1. The 5-level diabetic retinopathy scale used by APTOS 2019.*

**Referable DR** means grade 2 or higher. These patients should see a specialist. We report this yes/no task as well as the full 0–4 grade, because it is the decision a screening programme actually makes.

### 2.3 Goals of the project

1. Build a complete, reproducible pipeline: preprocessing, data splits, training, evaluation.
2. Answer five questions with controlled experiments (E1–E5), one change at a time.
3. Train the best configuration once more and test it a single time on unseen images.
4. Show where the model looks (Grad-CAM heatmaps) and discuss honestly whether that is sensible.

## 3. Dataset and exploration

### 3.1 APTOS 2019

The APTOS 2019 Blindness Detection dataset was published on Kaggle by the Aravind Eye Hospital in India. Only the labelled training part is used: **3,662 images**, each with one grade from 0 to 4. The competition's own test images have no public labels, so they cannot be used for evaluation. All checks passed: no missing images, no missing labels, 3,662 unique image IDs.

### 3.2 Class imbalance

| Grade | Images | Share |
|---|---|---|
| 0 No DR | 1,805 | 49.3% |
| 1 Mild | 370 | 10.1% |
| 2 Moderate | 999 | 27.3% |
| 3 Severe | 193 | 5.3% |
| 4 Proliferative | 295 | 8.1% |

*Table 2. Number of images per grade.*

![Figure 1. Class distribution of the APTOS 2019 training labels.](../results/figures/eda_class_distribution.png)

*Figure 1. Class distribution of the APTOS 2019 training labels.*

The classes are very unbalanced: almost half of the images are grade 0, and the largest class is **9.35 times** bigger than the smallest one (Severe). This has three consequences:

- **Accuracy alone is misleading.** A model that always says "no DR" would already be right 49% of the time. We therefore use QWK as the main metric (Section 6.4).
- **The splits are stratified:** every split keeps the same share of each grade.
- **The loss gives rare grades more weight.** Each class gets a weight of (N / count)^0.5, the inverse square root of its frequency, computed on the training images only. The square root is a gentle correction: full inverse weights would let the 193 Severe images dominate training.

### 3.3 A hidden shortcut: the camera

The images come in 17 different resolutions, probably because different cameras and clinics were used. Comparing resolution with grade revealed a strong link (Cramér's V = **0.47**). Three resolutions are almost only grade 0 (for example 2048×1536: 100% grade 0), while others contain almost no healthy eyes.

![Figure 2. Grade mix inside each image resolution (each row adds up to 100%).](../results/figures/eda_resolution_by_grade.png)

*Figure 2. Grade mix inside each image resolution (each row adds up to 100%).*

Why this matters: a neural network could learn **which camera** took the photo instead of **which lesions** are visible, and still get a good score. A random split does not remove this, because the test images come from the same cameras. We cannot fully fix it with this dataset, but we measure its size in Section 8.4 and discuss it in Sections 9 and 10.

## 4. Preprocessing

### 4.1 Steps

1. **Crop to the retina:** remove the black background around the eye (pixels darker than 7 out of 255).
2. **Pad to a square** with black (no stretching, so the round retina keeps its shape).
3. **Resize** to 384 × 384 pixels.
4. **Retina mask:** keep only real retina pixels, everything else is set to black.
5. **Ben Graham enhancement:** subtract a blurred copy of the image (Gaussian blur, sigma 10) and multiply the difference by 4. This removes slow changes in brightness and colour between cameras and makes small lesions stand out.

![Figure 3. One image per grade: original, cropped, plain Ben Graham (with artefacts) and the masked Ben Graham version that is actually used.](../results/figures/preprocessing_examples.png)

*Figure 3. One image per grade: original, cropped, plain Ben Graham (with artefacts) and the masked Ben Graham version that is actually used.*

### 4.2 A problem we found and fixed

The first version used the standard Ben Graham formula. When we looked at the result (third column of Figure 3) we saw **grey bands** where the photo had been cut off and a **bright ring** around the edge of the retina. Their size depends on how each camera frames the eye, so they would have made the camera shortcut of Section 3.3 even easier to learn.

The fix is called a **masked** Ben Graham: the blurred average is computed only from retina pixels (blur of image×mask divided by blur of mask). In the middle of the retina the result is identical to the original formula; at the edge the halo disappears (fourth column of Figure 3). The mask itself is the largest bright connected region inside the image area, with holes filled and 2 pixels shaved off its rim, because some retinas are slightly smaller than the photographed disc.

One camera cue is known to remain: some cameras burn a small notch into the edge of the retina, and it survives preprocessing.

## 5. Duplicates and data splits

### 5.1 Why duplicates matter

If the same eye photo appears twice and one copy lands in training and the other in testing, the model has already "seen the answer". This is called **data leakage** and makes the test score too optimistic. All copies of an image must therefore stay in the same split.

### 5.2 Finding duplicates

The first attempt used a perceptual hash (pHash). On this data it **failed**: it gave identical hashes to photos of different eyes, because almost all fundus photos share the same rough layout (an orange disc with a bright spot on one side). At a Hamming distance of 4 or less it also chained 392 images into a single "duplicate" group (`results/tables/dedup_threshold_sweep.csv`).

We replaced it with a comparison of **blood-vessel patterns**, which are unique to every eye, like a fingerprint. Each enhanced image is shrunk to 64 × 64 pixels and compared with every other image (correlation over retina pixels only). Figure 4 shows a very clean result: true copies have a similarity of about 1.00, while every other image's closest match is at most 0.71.

![Figure 4. For each image, the similarity to its most similar other image. True duplicates sit alone on the far right.](../results/figures/dedup_corr_hist.png)

*Figure 4. For each image, the similarity to its most similar other image. True duplicates sit alone on the far right.*

With a threshold of 0.75 (inside the empty gap) we found **131 duplicate groups containing 270 images**; the largest group has 4 images. In **37 of these groups the same picture has different grades** (for example 2 and 4). This is label noise in the dataset itself: no model can be right on both copies, which limits the best possible score. All images are kept. Mirrored or rotated copies would not be detected by this method.

### 5.3 The splits

| Split | Images | Share | Used for |
|---|---|---|---|
| Train | 2,567 | 70.1% | Learning the weights |
| Validation | 548 | 15.0% | Choosing models and settings (all experiments) |
| Test | 547 | 14.9% | Used once, at the very end |

*Table 3. The fixed data splits.*

The split is **stratified** by grade and by camera resolution, and **group-aware** (duplicate groups never cross splits; this is checked automatically). Because a single random split can drift away from the overall grade mix, 50 random seeds were tried and the split whose grade and camera mix was closest to the whole dataset was kept. The largest difference in any grade share is now **1.58 percentage points**. This choice uses only label counts, never model results, so it cannot leak information about model performance.

**What the split cannot guarantee:** APTOS has no patient IDs. The two eyes of one patient, or two visits of the same patient, may therefore be in different splits. Only copies of the same photo are controlled.

## 6. Methods

### 6.1 Model architecture

Every model has the same two parts:

- **Backbone:** a convolutional neural network (CNN) that turns the 384 × 384 image into a stack of feature maps. We compare a small CNN written from scratch and three networks pretrained on ImageNet (1.2 million everyday photos).
- **Head:** GeM pooling → Dropout(0.3) → one Linear layer.

| Backbone | Key idea | Parameters |
|---|---|---|
| Scratch CNN | 4 blocks of [3×3 convolution → BatchNorm → ReLU] × 2 → max-pooling; channels 32-64-128-256. Trained from random weights. | 1.2 M |
| ResNet50 | Residual (skip) connections: each block learns a correction to its input, which lets very deep networks train. | 23.5 M |
| DenseNet121 | Dense connections: every layer receives the feature maps of all earlier layers in its block, so features are reused. | 7.0 M |
| EfficientNet-B3 | Compound scaling: depth, width and input resolution are scaled up together in a balanced way. | 10.7 M |

*Table 4. The four backbones (parameter counts include the head).*

**GeM pooling** (Generalised Mean) is a custom layer written for this project. It summarises each feature map with (mean of x^p)^(1/p). With p = 1 this is average pooling, and for large p it approaches max pooling. Lesions are small and sparse, so plain averaging would dilute them; the network **learns p itself** (it started at 3.0 and ended at 2.83 in the final model).

### 6.2 Output: regression or classification

The grades are **ordered**: predicting 3 when the truth is 4 is a smaller mistake than predicting 0. A **regression** head outputs one number (for example 2.7) and is trained to be close to the true grade. The number is turned into a grade with cut points 0.5, 1.5, 2.5 and 3.5 (that is, rounding). The alternative, a **classification** head, outputs 5 probabilities and treats every mistake as equally bad. Experiment E4 compares the two.

### 6.3 Training setup

| Setting | Value | Why |
|---|---|---|
| Optimizer | AdamW, weight decay 0.01 | Adam with correct (decoupled) weight decay, a standard choice for fine-tuning. |
| Learning rates | Backbone 0.0001, head 0.001 | Pretrained filters should change slowly; the new head starts from random weights. |
| LR schedule | 1 epoch linear warm-up, then cosine decay | Warm-up protects pretrained weights from large early updates; cosine lowers the step size smoothly. |
| Loss (regression) | SmoothL1 with class weights | Less sensitive to wrong labels than squared error. |
| Loss (classification) | Cross-entropy, label smoothing 0.1, class weights | Standard for classes; smoothing helps with noisy labels. |
| Batch size | 16 (EfficientNet), 32 (others) | Largest size that fits comfortably in GPU memory. |
| Epochs | Maximum 10, early stopping after 3 epochs without improvement | Course time budget; stops when validation QWK stops improving. |
| Augmentation | Flips, rotation up to 180°, small shifts/zoom, mild brightness/contrast | The retina looks valid at any rotation. No colour changes: colour carries medical meaning. |
| Hardware | Kaggle notebook, NVIDIA Tesla T4 GPU, mixed precision | Free GPU; mixed precision is faster and uses less memory. |
| Reproducibility | Fixed random seed 42, all settings in YAML files | Runs can be repeated closely; some GPU operations are not fully deterministic. |

*Table 5. Training setup used in all experiments (unless the experiment changes it).*

### 6.4 How models are evaluated

- **Quadratic weighted kappa (QWK)** is the main metric. It measures agreement between predicted and true grades, where a mistake costs more the further it is from the truth (squared distance), and it corrects for agreement by chance. 1 means perfect agreement and 0 means chance level. It was also the official metric of the APTOS competition.
- **Accuracy:** share of images with exactly the right grade.
- **Macro-F1:** the average F1 score over the 5 grades, so rare grades count as much as common ones.
- **Referable DR sensitivity:** of all images with referable DR, the share the model catches. Missing them is the most dangerous error.
- **Referable DR specificity:** of all images without referable DR, the share correctly not referred.
- **ROC-AUC:** the chance that a random referable image gets a higher score than a random non-referable one (1.0 = perfect, 0.5 = guessing).

All model choices are made on the **validation** set. The **test** set is touched exactly once, for the final model. A further detail: cut points tuned on the validation images and scored on the same images would look better than they are, so tuned cut points are always scored on the other half of the validation set ("cross-fitting").

**Confidence intervals.** All 95% intervals are bootstrap percentile intervals with 2,000 resamples and a fixed seed. Whole duplicate groups are resampled, because copies of one photo are not independent. To compare two runs, both are scored on the same resampled validation images and the difference is taken each time (a **paired** bootstrap). These intervals describe the uncertainty from having a limited number of images. They do **not** include the variation between training runs: every configuration was trained with a **single seed**.

## 7. Experiments and results

All numbers in this section are on the **validation set (548 images)**. Each experiment changes one thing and keeps everything else fixed. Every run trained for at most 10 epochs with one seed. Section 7.5 compares the selected run with every other run using paired confidence intervals.

### 7.1 E1 and E2: scratch CNN versus pretrained CNNs

| Run | Val QWK | Accuracy | Macro-F1 | Referable AUC | Parameters | Time | Best / run epochs |
|---|---|---|---|---|---|---|---|
| E1 Scratch CNN | 0.863 | 0.701 | 0.522 | 0.974 | 1.17 M | 6.6 min | 10 / 10 |
| E2 ResNet50 | 0.877 | 0.723 | 0.541 | 0.976 | 23.51 M | 3.9 min | 4 / 7 |
| E2 DenseNet121 | 0.905 | 0.774 | 0.603 | 0.980 | 6.95 M | 6.3 min | 10 / 10 |
| E2 EfficientNet-B3 | 0.917 | 0.836 | 0.691 | 0.980 | 10.7 M | 6.9 min | 8 / 10 |

*Table 6. E1 and E2 (full fine-tuning, regression head).*

- **The selected pretrained model beats the scratch CNN:** QWK 0.917 versus 0.863, a difference of 0.054 (95% CI 0.035 to 0.075). Pretraining and architecture change together here, so the gap is not due to pretraining alone.
- **EfficientNet-B3 has the highest validation score** and was selected. It is ahead of ResNet50 (difference 0.040, CI 0.020 to 0.060), with less than half the parameters. Its lead over DenseNet121 is not established (0.012, CI -0.003 to 0.027).
- The scratch CNN was still improving at epoch 10, so it was limited by the 10-epoch budget (underfitting).

### 7.2 E3: transfer-learning strategy (EfficientNet-B3)

| Run | Val QWK | Accuracy | Macro-F1 | Referable AUC | Parameters | Time | Best / run epochs |
|---|---|---|---|---|---|---|---|
| Full fine-tuning (= E2 run) | 0.917 | 0.836 | 0.691 | 0.980 | 10.7 M | 6.9 min | 8 / 10 |
| E3 Gradual unfreezing | 0.904 | 0.768 | 0.621 | 0.980 | 10.7 M | 5.5 min | 7 / 10 |
| E3 Frozen backbone | 0.831 | 0.690 | 0.480 | 0.967 | 10.7 M | 3.6 min | 6 / 9 |

*Table 7. E3: how much of the pretrained network is trained.*

- **Frozen:** only the head is trained; the pretrained backbone is a fixed feature extractor. Clearly the worst (full fine-tuning is 0.086 higher, CI 0.058 to 0.113): ImageNet features alone are not enough for enhanced eye photos.
- **Gradual unfreezing:** epochs 1–2 head only, epochs 3–4 also the last backbone stage, from epoch 5 everything. Not distinguishable from full fine-tuning (difference 0.013, CI -0.002 to 0.027), and under the 10-epoch budget the whole network is trained for only 6 epochs.
- **Full fine-tuning** (everything trainable from the start, with a smaller learning rate for the backbone) had the highest score and is kept.
- When a backbone is frozen, its BatchNorm layers are also kept in evaluation mode; otherwise their statistics would silently keep changing.

### 7.3 E4: regression versus classification

| Run | Val QWK | Accuracy | Macro-F1 | Referable AUC | Parameters | Time | Best / run epochs |
|---|---|---|---|---|---|---|---|
| Regression (= E2 run) | 0.917 | 0.836 | 0.691 | 0.980 | 10.7 M | 6.9 min | 8 / 10 |
| E4 Classification head | 0.908 | 0.843 | 0.701 | 0.983 | 10.7 M | 7.7 min | 5 / 8 |

*Table 8. E4: one output number versus five class probabilities.*

Regression has the higher QWK in this run, while classification has the higher accuracy (0.843 vs 0.836). The QWK difference is 0.009 with a CI of -0.006 to 0.024, so **regression is not proven better**. It was kept because it had the highest validation QWK and because it respects the order of the grades. The classification model overfitted sooner in this run (Section 7.6). Tuned cut points did not help regression once they were scored fairly (cross-fitted QWK 0.914 vs 0.917 with simple rounding), so the final model uses plain rounding.

### 7.4 E5: training choices

| Run | Val QWK | Accuracy | Macro-F1 | Referable AUC | Parameters | Time | Best / run epochs |
|---|---|---|---|---|---|---|---|
| Cosine LR + dropout 0.3 (= E2 run) | 0.917 | 0.836 | 0.691 | 0.980 | 10.7 M | 6.9 min | 8 / 10 |
| E5 Constant learning rate | 0.906 | 0.805 | 0.608 | 0.978 | 10.7 M | 6.4 min | 6 / 9 |
| E5 Dropout 0.0 | 0.906 | 0.765 | 0.615 | 0.980 | 10.7 M | 6.4 min | 6 / 9 |

*Table 9. E5: learning-rate schedule and dropout.*

Both alternatives scored slightly lower, but neither difference is established: 0.011 against the constant learning rate (CI -0.004 to 0.024) and 0.011 against no dropout (CI -0.003 to 0.025). **Cosine decay and dropout 0.3 are not proven better.** They were kept because nothing suggested that removing them helps.

### 7.5 How certain are the differences?

| Selected run minus | QWK difference | 95% CI (paired bootstrap) | CI excludes 0 |
|---|---|---|---|
| E1 Scratch CNN | +0.054 | +0.035 to +0.075 | yes |
| E2 ResNet50 | +0.040 | +0.020 to +0.060 | yes |
| E2 DenseNet121 | +0.012 | -0.003 to +0.027 | no |
| E3 Frozen backbone | +0.086 | +0.058 to +0.113 | yes |
| E3 Gradual unfreezing | +0.013 | -0.002 to +0.027 | no |
| E4 Classification head | +0.009 | -0.006 to +0.024 | no |
| E5 Constant learning rate | +0.011 | -0.004 to +0.024 | no |
| E5 Dropout 0.0 | +0.011 | -0.003 to +0.025 | no |

*Table 10. Validation QWK of EfficientNet-B3 (full fine-tuning, regression, cosine, dropout 0.3) minus each other run.*

Three differences are clear on this validation set: against the scratch CNN, ResNet50 and the frozen backbone. The other five are too small to separate from chance. Two things make even these intervals optimistic. Every run used one seed, so the variation between training runs is not included. The reference run was also chosen because it scored highest on these same images, which favours it slightly.

### 7.6 Learning curves: underfitting or overfitting?

A learning curve plots the score on training and validation images after every epoch. If both are still rising, the model is **underfitting** (it needs more training or capacity). If the training score keeps rising while validation stalls or falls, the model is **overfitting** (it memorises the training images). Validation loss is often below training loss here because training images are augmented and dropout is only active during training.

| Run | Last epoch: train / val QWK | Diagnosis |
|---|---|---|
| E1 Scratch CNN | 0.820 / 0.863 | Underfitting: both curves still rising at epoch 10. |
| E2 ResNet50 | 0.857 / 0.874 | Noisy validation; best at epoch 4, stopped early at epoch 7. No clear overfitting. |
| E2 DenseNet121 | 0.876 / 0.905 | Slight underfitting: still improving at epoch 10. |
| E2 EfficientNet-B3 | 0.933 / 0.911 | Good fit: curves meet around epoch 6, validation levels off after epoch 7-8; only a small gap at the end. |
| E3 Frozen | 0.798 / 0.821 | Underfitting: only the small head can learn. |
| E3 Gradual | 0.904 / 0.904 | Dip at epoch 3 when new layers are unfrozen, then recovers; no overfitting. |
| E4 Classification | 0.944 / 0.907 | Overfitting: validation loss rises after epoch 4 while training keeps improving. |
| E5 Constant LR | 0.934 / 0.892 | Overfitting: the gap grows after epoch 6, validation falls. |
| E5 Dropout 0.0 | 0.935 / 0.905 | Mild overfitting, noisy validation. |

*Table 11. Learning-curve diagnosis for every run.*

![Figure 5. Learning curves of the selected model (EfficientNet-B3, regression).](../results/runs/e2_efficientnet_b3/curves.png)

*Figure 5. Learning curves of the selected model (EfficientNet-B3, regression).*

![Figure 6. Learning curves of the classification head: a typical overfitting pattern (validation loss rises after epoch 4).](../results/runs/e4_classification/curves.png)

*Figure 6. Learning curves of the classification head: a typical overfitting pattern (validation loss rises after epoch 4).*

## 8. Final model and test results

### 8.1 The final model

The configuration with the highest validation QWK was **EfficientNet-B3, full fine-tuning, regression head, cosine learning rate, dropout 0.3**. It was trained once more on train and validation together (3,115 images) for 8 epochs, the epoch at which it was best on validation, so no validation set was needed to decide when to stop. Training took 7.1 minutes. Then the test set (547 images, never used before) was predicted **once**.

### 8.2 Test results

| Metric | Test result | 95% CI | Meaning |
|---|---|---|---|
| QWK | 0.896 | 0.870 to 0.918 | Strong agreement with the specialists' grades (validation was 0.917). |
| Accuracy | 78.6% | 75.0% to 82.1% | Images with exactly the right grade. |
| Macro-F1 | 0.639 | not computed | Lower, because the rare grades are harder. |
| Referable DR sensitivity | 91.1% | 86.8% to 94.9% | 205 of 225 images with referable DR were caught; 20 were missed. |
| Referable DR specificity | 91.6% | 88.6% to 94.5% | 295 of 322 images without referable DR were correctly not referred. |
| Referable DR ROC-AUC | 0.971 | 0.959 to 0.983 | Very good separation of referable and non-referable images. |

*Table 12. Final model on the held-out test set (predicted once; the intervals are computed from the saved predictions).*

These are counts of **images**, not patients: APTOS has no patient IDs.

The test QWK is 0.021 lower than on validation. Some drop is expected, because the validation set was used to pick the best of many runs. The test score is the fairer estimate for images from the same source, but it shares the camera shortcut (Section 8.4).

### 8.3 Where the mistakes are

| True \ Predicted | No DR | Mild | Moderate | Severe | Prolif. |
|---|---|---|---|---|---|
| 0 No DR | 251 | 9 | 1 | 0 | 0 |
| 1 Mild | 1 | 34 | 24 | 2 | 0 |
| 2 Moderate | 2 | 14 | 108 | 24 | 0 |
| 3 Severe | 0 | 2 | 7 | 22 | 3 |
| 4 Proliferative | 0 | 2 | 9 | 17 | 15 |

*Table 13. Confusion matrix on the test set (rows = true grade, columns = predicted grade).*

| Grade | Precision | Recall | Test images |
|---|---|---|---|
| 0 No DR | 0.988 | 0.962 | 261 |
| 1 Mild | 0.557 | 0.557 | 61 |
| 2 Moderate | 0.725 | 0.730 | 148 |
| 3 Severe | 0.338 | 0.647 | 34 |
| 4 Proliferative | 0.833 | 0.349 | 43 |

*Table 14. Precision (how often a predicted grade is right) and recall (how many of the true cases are found) per grade.*

- **Grade 0 is handled very well** (recall 0.96, precision 0.99): healthy eyes are rarely graded as diseased.
- **Most mistakes are one grade away** from the truth, which is why QWK stays high.
- **Grade 4 is the weak spot:** only 35% of proliferative cases are graded 4; most are called 3 or 2. They are still referred (grade 2 or higher), so for the referral decision this error is less harmful.
- **Grade 3 is over-predicted** (precision 0.34): many grade-2 and grade-4 eyes are called severe. With only 193 Severe images in the whole dataset, this class is the hardest to learn.

![Figure 7. ROC curve for referable DR on the test set.](../results/runs/final/roc_final.png)

*Figure 7. ROC curve for referable DR on the test set.*

### 8.4 How much could come from the camera?

To measure the shortcut of Section 3.3 directly, two random forests (500 trees, at least 5 images per leaf) were trained on train and validation using **only the width and height** of each original image. They never see a pixel.

| Model | Test QWK | Referable ROC-AUC |
|---|---|---|
| Image size only | 0.644 | 0.891 |
| Final model | 0.896 | 0.971 |

*Table 15. A baseline that sees only the image size, compared with the final model.*

The final model is clearly above this baseline, so it uses more than the image size. But the baseline is far above chance (QWK 0, AUC 0.5). **Part of the final score may come from the camera shortcut**, and this dataset cannot tell us how much. The network receives resized 384 × 384 images, so it does not see the size itself, but it can still pick up camera traces such as framing, sharpness and colour.

A second check looks at the test QWK **inside** each resolution group, where image size gives little or no help:

| Resolution | Images | Images per grade 0 / 1 / 2 / 3 / 4 | QWK |
|---|---|---|---|
| 1050x1050 | 151 | 136 / 2 / 10 / 0 / 3 | 0.899 |
| 2416x1736 | 103 | 3 / 39 / 42 / 10 / 9 | 0.632 |
| 2588x1958 | 86 | 36 / 6 / 23 / 9 / 12 | 0.873 |
| 3216x2136 | 57 | 0 / 3 / 43 / 7 / 4 | 0.551 |
| 819x614 | 33 | 32 / 1 / 0 / 0 / 0 | 1.000 |
| other (mixed sizes) | 32 | 3 / 8 / 10 / 6 / 5 | 0.706 |

*Table 16. Test QWK per resolution group (at least 25 test images and more than one grade).*

In 2588x1958, which contains every grade in useful numbers, the QWK stays high (0.873). That suggests the model does read disease signs. In 2416x1736 and 3216x2136 it is much lower (0.632 and 0.551). These numbers must be read with care: the groups are small, and QWK also drops when a group contains mostly one or two neighbouring grades, even if the model is equally good. The perfect score for 819x614 rests on a single image that is not grade 0 and means very little.

### 8.5 External validation on IDRiD

**Question:** does the model still work on photos from another source? IDRiD (Part B, disease grading) contains 516 images from an eye clinic in Nanded, India [12]. None were used for training. The plan was written and committed before the model was run on them (`configs/external_idrid.yaml`). The model, the preprocessing and the cut points were not changed.

**Checks before the result**

- **Same pipeline.** The 547 APTOS test originals were preprocessed and predicted again in the same Kaggle run. All 547 preprocessed images were identical and no predicted grade changed.
- **No shared photos.** The vessel-pattern search of Section 5.2 found 0 IDRiD images in APTOS. The highest similarity was 0.554, below the threshold of 0.75. Mirrored copies would not be found.
- **Image sizes, read from the files.** All 516 images are 4288x2848. With a single size, image size carries no information inside IDRiD and cannot act as a shortcut there. Other camera traces, learned on APTOS, can still influence the output.
- **Label noise.** IDRiD contains 6 pairs of identical photos, and 3 of these pairs carry different grades.

| Metric | APTOS test | IDRiD, all images (main result) | IDRiD official test set |
|---|---|---|---|
| Images | 547 | 516 | 103 |
| Images per grade 0-4 | 261 / 61 / 148 / 34 / 43 | 168 / 25 / 168 / 93 / 62 | 34 / 5 / 32 / 19 / 13 |
| Referable share | 41.1% | 62.6% | 62.1% |
| QWK | 0.896 (0.870 to 0.918) | 0.756 (0.719 to 0.790) | 0.649 (0.539 to 0.737) |
| Accuracy | 0.786 (0.750 to 0.821) | 0.483 (0.440 to 0.526) | 0.369 (0.282 to 0.466) |
| Macro-F1 | 0.639 (0.579 to 0.688) | 0.406 (0.365 to 0.448) | 0.321 (0.231 to 0.411) |
| Referable sensitivity | 0.911 (0.868 to 0.949) | 0.796 (0.751 to 0.840) | 0.781 (0.672 to 0.881) |
| Referable specificity | 0.916 (0.886 to 0.945) | 0.948 (0.913 to 0.977) | 0.897 (0.791 to 0.976) |
| Referable ROC-AUC | 0.971 (0.959 to 0.983) | 0.940 (0.917 to 0.958) | 0.911 (0.853 to 0.962) |
| Recall grade 0 | 0.962 (0.938 to 0.983) | 0.607 (0.535 to 0.682) | 0.382 (0.212 to 0.541) |
| Recall grade 1 | 0.557 (0.414 to 0.689) | 0.440 (0.227 to 0.654) | 0.600 (0.000 to 1.000) |
| Recall grade 2 | 0.730 (0.652 to 0.806) | 0.530 (0.453 to 0.609) | 0.438 (0.265 to 0.615) |
| Recall grade 3 | 0.647 (0.467 to 0.806) | 0.409 (0.313 to 0.511) | 0.368 (0.143 to 0.588) |
| Recall grade 4 | 0.349 (0.200 to 0.500) | 0.145 (0.067 to 0.242) | 0.077 (0.000 to 0.250) |

*Table 17. The same model on APTOS and IDRiD, with 95% bootstrap CIs. The official test set is part of the 516 images. Its CIs are wide because it is small; it has only 5 images of grade 1.*

| True \ Predicted | No DR | Mild | Moderate | Severe | Prolif. |
|---|---|---|---|---|---|
| 0 No DR | 102 | 57 | 8 | 1 | 0 |
| 1 Mild | 13 | 11 | 1 | 0 | 0 |
| 2 Moderate | 12 | 47 | 89 | 20 | 0 |
| 3 Severe | 1 | 5 | 46 | 38 | 3 |
| 4 Proliferative | 0 | 1 | 14 | 38 | 9 |

*Table 18. Confusion matrix on IDRiD, all 516 images.*

**What it shows**

- **The exact grades do not transfer well.** QWK and accuracy drop far beyond their CIs. Predictions are pulled towards the middle: healthy eyes are graded too high and severe eyes too low.
- **The ranking transfers better.** The referable AUC falls from 0.971 to 0.940, much less than the accuracy. The model still puts most diseased eyes above healthy ones, but the cut points learned on APTOS fit IDRiD poorly. They were not re-tuned, because that would use IDRiD for training.
- **More referrals are missed.** Sensitivity is 0.796: 66 of 323 referable images are missed, most of them Moderate. This is the more dangerous kind of error.

**Is it only the grade mix?** QWK and accuracy depend on how many images each grade has, and IDRiD has more disease (62.6% referable against 41.1%), so the two columns are not directly comparable. To test this, the IDRiD images were re-weighted to the grade mix of the APTOS test set. QWK is then 0.748 (0.707 to 0.785) and accuracy 0.519 (0.472 to 0.566). The mix therefore does not explain the drop. Sensitivity, specificity and AUC are less affected by the share of referable images.

**The risk recorded before the run.** All 52 APTOS images of size 4288x2848 are grade 1 or higher, so the model might link that look with disease and give false alarms on healthy IDRiD eyes.

| Images with true grade 0 | Count | Mean output | Median | 95th percentile | Predicted grade 0 / 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|
| APTOS test | 261 | 0.06 | 0.01 | 0.41 | 251 / 9 / 1 / 0 / 0 |
| IDRiD, all images | 168 | 0.52 | 0.37 | 1.50 | 102 / 57 / 8 / 1 / 0 |
| IDRiD official test set | 34 | 0.71 | 0.59 | 1.52 | 13 / 18 / 3 / 0 / 0 |

*Table 19. Raw model outputs for healthy eyes.*

![Figure 8. Raw model outputs for images with true grade 0, APTOS test and IDRiD.](../results/external_idrid/grade0_outputs.png)

*Figure 8. Raw model outputs for images with true grade 0, APTOS test and IDRiD.*

The outputs for healthy eyes are indeed higher on IDRiD, and the recall of grade 0 falls from 0.962 to 0.607. Most of these false alarms stop at Mild, below the referral cut. Specificity is therefore not lower (0.948 against 0.916), but this hides part of the problem: specificity also counts Mild images, which are rare in IDRiD. Among healthy eyes alone, 9 of 168 would be referred on IDRiD, against 1 of 261 on APTOS. This pattern **fits** the camera explanation but does **not prove** it.

**Possible reasons for the drop.** This test cannot separate them:

1. The camera and the look of the images differ from most of the training data.
2. The APTOS score itself is probably helped by the camera shortcut (Section 8.4), which does not work in the same way on IDRiD.
3. Different specialists graded the two datasets and may draw the line between grades differently. Both datasets contain label noise.
4. Severe and Proliferative images are rare in the training data, and Proliferative was already weak on APTOS.

**Limits of this test.** IDRiD is small and also comes from India. It tests a different source, not a different country or population. It has no patient IDs in the files used here, so the results are per image.

![Figure 9. IDRiD examples, two per grade: original, cropped and masked, model input. Images: IDRiD, Porwal et al. 2018, CC BY 4.0; cropped, resized and contrast-enhanced.](../results/external_idrid/idrid_preprocessing.png)

*Figure 9. IDRiD examples, two per grade: original, cropped and masked, model input. Images: IDRiD, Porwal et al. 2018 [12], [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); cropped, resized and contrast-enhanced.*

## 9. Explainability: where does the model look?

**Grad-CAM** creates a heatmap of the image regions that pushed the model's output up. It uses the gradients flowing into the last convolutional layer of EfficientNet-B3 (a 12 × 12 grid, enlarged to the image size, so the maps are coarse). Red means strong influence, blue means little. For the regression model, red therefore means "this region makes the model think the disease is more severe".

Figure 10 shows, for every grade, one test image the model graded correctly and one it got wrong (chosen at random with a fixed seed). The target layer is `conv_head`, the last convolution before pooling, and the heatmap is masked to the retina.

![Figure 10a. Grad-CAM, grades 0 and 1 (left: original retina, middle: model input, right: heatmap; red = pushes the predicted grade up).](../results/figures/gradcam_grid_grades01.png)

*Figure 10a. Grad-CAM, grades 0 and 1 (left: original retina, middle: model input, right: heatmap; red = pushes the predicted grade up).*

![Figure 10b. Grad-CAM, grades 2 and 3.](../results/figures/gradcam_grid_grades23.png)

*Figure 10b. Grad-CAM, grades 2 and 3.*

![Figure 10c. Grad-CAM, grade 4.](../results/figures/gradcam_grid_grade4.png)

*Figure 10c. Grad-CAM, grade 4.*

**What we see:** (only 10 images, so these are impressions and not measurements)

- **Healthy eye (grade 0, correct):** almost no heat, and the output is close to 0. This is the expected behaviour.
- **Grades 1–3: mixed.** In some examples part of the heat falls on visible lesions, such as clusters of bright exudates. In others it does not: for the correctly graded Moderate image the strongest heat is at the top and bottom border, not on the exudates in the centre.
- **Grade 4 and the severe→proliferative error:** the heat often runs along the **edge of the retina**. This could be real lesions in the periphery, but it is also what a model using camera or border cues (Section 3.3) would do. We cannot rule out a shortcut.
- Grad-CAM is a coarse, approximate tool. It shows where the model is sensitive, not why, and it cannot prove that the reasoning is medically correct.

## 10. Limitations and ethics

- **Limited external validation.** All training images come from one hospital network in India. On IDRiD, a second Indian source, QWK falls to 0.756 (Section 8.5), so the APTOS score should not be expected elsewhere. IDRiD is small, and performance in other countries and populations is unknown.
- **No patient IDs.** APTOS does not say which images belong to the same patient, so two eyes of one patient may be in different splits. This could make the test score optimistic, and it means results are per image, not per patient.
- **Camera shortcut.** Image resolution, and probably the camera, is strongly linked to the grade (Section 3.3). A model that sees only width and height reaches a test QWK of 0.644 and a referable AUC of 0.891 (Section 8.4). The test set shares this link, so part of the reported score may come from the camera.
- **Label noise.** 37 groups of identical images carry different grades. This limits any model and also makes the evaluation slightly noisy.
- **Single seed.** Every configuration was trained once. The confidence intervals cover the choice of images, not the variation between training runs. Regression, cosine decay, dropout 0.3, full over gradual fine-tuning, and EfficientNet-B3 over DenseNet121 are choices, not proven improvements (Table 10).
- **Short training.** At most 10 epochs per run; some models (scratch CNN, DenseNet) were still improving.
- **Ethics.** A missed referral can cost a patient their sight. A system like this must only support, never replace, a qualified specialist, and must be validated clinically before any use. This project is not a medical device.

## 11. Conclusion and future work

A pretrained EfficientNet-B3, fine-tuned as a regression model on carefully preprocessed images, grades diabetic retinopathy with a test QWK of 0.896 (95% CI 0.870 to 0.918) and detects referable DR with an AUC of 0.971 (0.959 to 0.983). On validation it was clearly better than a CNN trained from scratch, a pretrained ResNet50 and a frozen backbone. The other design choices (DenseNet121, gradual unfreezing, classification head, constant learning rate, no dropout) could not be separated from it. Image size alone reaches a QWK of 0.644, so part of the result may be a camera effect, and on the external IDRiD dataset the QWK falls to 0.756 (0.719 to 0.790) and the AUC to 0.940 (0.917 to 0.958). The model still ranks images by severity there, but its exact grades are not reliable outside APTOS. Checking the data also found label noise, a preprocessing artefact and a failing duplicate detector, and the last two were fixed.

Planned next steps:

- Repeat the key runs with several random seeds, to measure the variation between training runs.
- 5-fold cross-validation with an ensemble of the 5 models and test-time augmentation.
- Uncertainty estimates, so that unsure cases are automatically sent to a specialist.
- External validation on larger datasets from other countries, and training on several sources to reduce the camera effect.
- A small web demo for research use.

## 12. Course outline mapping

| Course unit | Where it appears in this project |
|---|---|
| Unit 2: Practical ANN training | Warm-up + cosine learning rate, batch size, weight decay, dropout, early stopping, learning-curve diagnosis (Sections 6.3, 7.4, 7.6). |
| Unit 4: Deep learning computation | Custom nn.Module blocks, custom GeM layer with a learnable parameter, custom head, parameter groups with different learning rates, GPU and mixed precision (Sections 6.1, 6.3). |
| Unit 5: CNNs and modern CNNs | Scratch CNN with BatchNorm (E1); ResNet50 vs DenseNet121 vs EfficientNet-B3 (E2) (Sections 6.1, 7.1). |
| Unit 6: Transfer learning and fine-tuning | Frozen vs full vs gradual fine-tuning (E3), BatchNorm handling when frozen (Section 7.2). |

*Table 20. How the project covers the course units.*

## 13. Glossary

| Term | Simple explanation |
|---|---|
| CNN | Convolutional neural network: a network that learns small image filters (edges, spots, textures) and combines them into larger patterns. |
| Transfer learning | Starting from a network already trained on another large dataset (here ImageNet) instead of from random weights. |
| Fine-tuning | Continuing to train a pretrained network on the new task, usually with a small learning rate. |
| Epoch | One full pass over all training images. |
| Learning rate | How big a step the optimizer takes when it updates the weights. |
| Dropout | Randomly switching off some neurons during training, so the network cannot rely on single features (reduces overfitting). |
| BatchNorm | A layer that normalises activations, which makes training faster and more stable. |
| Overfitting / underfitting | Learning the training images too specifically / not learning enough yet. |
| Data leakage | Information from the test data reaching training, which makes results look better than they are. |
| QWK | Quadratic weighted kappa: agreement between two graders that punishes big mistakes more than small ones. |
| Sensitivity / specificity | Share of sick patients found / share of healthy patients correctly cleared. |
| ROC-AUC | How well a score separates two groups, from 0.5 (random) to 1.0 (perfect). |
| Grad-CAM | A heatmap showing which image regions most influenced the network's output. |

*Table 21. Glossary.*

## 14. Implementation notes

Details that are not covered above but matter when reading or re-running the code.

- **Compute.** The development PC has no NVIDIA GPU, so preprocessing and training ran on Kaggle (Tesla T4). The data stays on Kaggle. `results/env/` records the package versions, and `requirements.txt` is pinned to them.
- **Configs.** Each experiment file inherits from `configs/base.yaml` and lists only what it changes, so the file shows exactly what the experiment tests.
- **Weight decay** is not applied to biases, BatchNorm parameters or the GeM exponent.
- **Early stopping with gradual unfreezing** starts counting only when the whole network is trainable. Otherwise the run could stop before the backbone is ever fine-tuned.
- **Test set handling.** In `--final` mode the training loop logs training metrics only. The test set is predicted once after training, with the cut points fixed beforehand, and no setting was changed afterwards. For the IDRiD check (Section 8.5) the test images were predicted again with the same model, only to confirm that the outputs are identical. The Grad-CAM figure was redrawn later from the saved model to fix its layout.
- **Cross-validation folds.** `data/splits/folds.csv` holds 5 group-aware folds. They are prepared but not used in the results of this report.
- **Notebook.** `notebooks/01_eda.py` is the source; `tools/py_to_ipynb.py` converts it, and the `.ipynb` contains the executed outputs.

## 15. References

1. Asia Pacific Tele-Ophthalmology Society (APTOS). APTOS 2019 Blindness Detection. Kaggle competition, 2019. https://www.kaggle.com/c/aptos2019-blindness-detection
2. Wilkinson C. P. et al. Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. Ophthalmology, 110(9), 2003.
3. He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. CVPR, 2016.
4. Huang G., Liu Z., van der Maaten L., Weinberger K. Q. Densely connected convolutional networks. CVPR, 2017.
5. Tan M., Le Q. V. EfficientNet: Rethinking model scaling for convolutional neural networks. ICML, 2019.
6. Radenović F., Tolias G., Chum O. Fine-tuning CNN image retrieval with no human annotation. IEEE TPAMI, 2018 (GeM pooling).
7. Graham B. Kaggle Diabetic Retinopathy Detection competition report. 2015.
8. Loshchilov I., Hutter F. Decoupled weight decay regularization (AdamW). ICLR, 2019.
9. Loshchilov I., Hutter F. SGDR: Stochastic gradient descent with warm restarts (cosine schedule). ICLR, 2017.
10. Cohen J. Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. Psychological Bulletin, 70(4), 1968.
11. Selvaraju R. R. et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV, 2017.
12. Porwal P., Pachade S., Kamble R., Kokare M., Deshmukh G., Sahasrabuddhe V., Meriaudeau F. Indian Diabetic Retinopathy Image Dataset (IDRiD): A Database for Diabetic Retinopathy Screening Research. Data, 3(3):25, 2018. https://doi.org/10.3390/data3030025 (dataset: https://doi.org/10.21227/H25W98, CC BY 4.0)
