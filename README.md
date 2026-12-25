# Diabetic Retinopathy Grading with Transfer Learning

> Research and educational project. **Not a medical device. Not for diagnosis.**

This project grades fundus photographs (photos of the back of the eye) on the 5-level diabetic retinopathy (DR) scale, from 0 (no DR) to 4 (proliferative). It also reports **referable DR** (grade 2 or higher), the point at which a specialist should look. It compares nine training runs on the public APTOS 2019 data and checks how far the result can be trusted. Details are in the [full report](report/report.md).

## Main result

EfficientNet-B3, pretrained on ImageNet and fine-tuned with a regression head, on 547 held-out test images that were not used for training or for any model choice:

| Metric | Test | 95% CI |
|---|---|---|
| Quadratic weighted kappa (QWK) | **0.896** | 0.870 to 0.918 |
| Accuracy | 0.786 | 0.750 to 0.821 |
| Referable DR sensitivity (205 of 225 images) | 0.911 | 0.868 to 0.949 |
| Referable DR specificity (295 of 322 images) | 0.916 | 0.886 to 0.945 |
| Referable DR ROC-AUC | 0.971 | 0.959 to 0.983 |
| *Baseline using only image width and height: QWK / AUC* | *0.644 / 0.891* | |

**Read this score with care.** In APTOS, image size (a stand-in for the camera) is linked to the grade. A model that never sees a pixel already reaches QWK 0.644, so part of the final score may come from this camera shortcut and not from disease signs. On a second dataset the score is clearly lower (next section).

![Confusion matrix on the test set](results/runs/final/cm_final.png)

## External validation

The same model, preprocessing and cut points on all 516 images of [IDRiD](https://doi.org/10.3390/data3030025), a different Indian dataset that was not used for training. The [plan](configs/external_idrid.yaml) was committed before the run. 95% CIs in brackets.

| Metric | APTOS test (547 images) | IDRiD (516 images) |
|---|---|---|
| QWK | 0.896 (0.870 to 0.918) | **0.756** (0.719 to 0.790) |
| Accuracy | 0.786 (0.750 to 0.821) | 0.483 (0.440 to 0.526) |
| Referable sensitivity | 0.911 (0.868 to 0.949) | 0.796 (0.751 to 0.840) |
| Referable specificity | 0.916 (0.886 to 0.945) | 0.948 (0.913 to 0.977) |
| Referable ROC-AUC | 0.971 (0.959 to 0.983) | 0.940 (0.917 to 0.958) |
| Recall of grade 0 | 0.962 (0.938 to 0.983) | 0.607 (0.535 to 0.682) |

- **The exact grades do not transfer well.** Healthy eyes are graded too high and severe eyes too low. 66 of 323 referable images are missed.
- **The ranking transfers better:** the AUC falls much less than the accuracy.
- **Grade mix does not explain the drop.** IDRiD has more disease (62.6% referable against 41.1%), but re-weighted to the APTOS mix its QWK is still 0.748.
- All IDRiD images have one size, so image size cannot act as a shortcut there. No IDRiD photo was found in APTOS.
- On the official 103-image IDRiD test set alone, QWK is 0.649 (0.539 to 0.737). [All results](results/external_idrid/external_idrid.md).

## Experiments

Validation set, 548 images, one seed per run. The last column is EfficientNet-B3 minus that run, with a paired bootstrap 95% CI.

| Experiment | Run | Val QWK | Accuracy | Referable AUC | QWK difference (95% CI) |
|---|---|---|---|---|---|
| E1 from scratch | Small CNN | 0.863 | 0.701 | 0.974 | +0.054 (+0.035 to +0.075) |
| E2 backbone | ResNet50 | 0.877 | 0.723 | 0.976 | +0.040 (+0.020 to +0.060) |
| | DenseNet121 | 0.905 | 0.774 | 0.980 | +0.012 (-0.003 to +0.027) |
| | **EfficientNet-B3 (selected)** | **0.917** | 0.836 | 0.980 | reference |
| E3 fine-tuning | Frozen backbone | 0.831 | 0.690 | 0.967 | +0.086 (+0.058 to +0.113) |
| | Gradual unfreezing | 0.904 | 0.768 | 0.980 | +0.013 (-0.002 to +0.027) |
| E4 output | Classification head | 0.908 | 0.843 | 0.983 | +0.009 (-0.006 to +0.024) |
| E5 training | Constant learning rate | 0.906 | 0.805 | 0.978 | +0.011 (-0.004 to +0.024) |
| | No dropout | 0.906 | 0.765 | 0.980 | +0.011 (-0.003 to +0.025) |

## Key findings

- **Clear differences:** the selected model beats the scratch CNN, ResNet50 and the frozen backbone.
- **Not proven:** regression over classification, cosine over constant learning rate, dropout 0.3 over none, full over gradual fine-tuning, and EfficientNet-B3 over DenseNet121. All of these intervals include zero.
- **Performance varies by camera:** test QWK is 0.873 inside the 2588x1958 images but 0.632 inside 2416x1736 ([all groups](results/tables/robustness.md)).
- **Duplicates:** perceptual hashing matched different eyes, so duplicates are found by comparing vessel patterns. All 131 duplicate groups stay inside one split; 37 of them carry conflicting labels.
- **Grad-CAM is mixed:** some heat falls on lesions, but for grade 4 it mostly follows the edge of the retina. That could be real peripheral lesions or a shortcut.

![Grad-CAM for two grade 4 test images: original, model input, heatmap](results/figures/gradcam_grid_grade4.png)

## Limitations

- **Camera shortcut:** the test set shares it, so the score may be optimistic.
- **No patient IDs in APTOS:** two eyes of one patient may be in different splits. All counts are images, not patients.
- **One seed per run:** the intervals cover the choice of images, not the variation between training runs.
- **Limited external validation:** IDRiD is small and also from India, so it tests a different source, not a different country or population. The cause of the lower score is not established.
- **Weak on grade 4:** only 15 of 43 proliferative images are graded 4. Most of the others are graded 2 or 3, so they are still referred.

## How to reproduce

The confidence intervals, the image-size baseline and the IDRiD metrics need only a CPU and the files in this repo:

```bash
pip install numpy pandas scipy scikit-learn pyyaml matplotlib
python -m src.robustness    # writes results/robustness.json and results/tables/robustness.md
python -m src.external evaluate    # IDRiD metrics from the saved predictions
```

Training and IDRiD inference run on Kaggle (T4 GPU). Accept the [APTOS 2019 rules](https://www.kaggle.com/c/aptos2019-blindness-detection), install the Kaggle CLI (`pip install kaggle`) and save your API token in `~/.kaggle/`. Then upload the code and run the kernels in `kaggle/kernels/` in number order:

```bash
python tools/kaggle_ops.py push-code -m "run"
python tools/kaggle_ops.py run phase4_e1_e2       # then: status, pull
python -m src.summarize                           # rebuilds the experiment tables
```

## Repository layout

```
configs/      one YAML file per experiment, all inheriting from base.yaml
src/          preprocessing, duplicate search and splits, models, training, evaluation, robustness, IDRiD
data/splits/  fixed train/val/test split with duplicate groups, and CV folds
kaggle/       one kernel per pipeline step
notebooks/    exploratory data analysis
results/      metrics, predictions, tables and figures written by the scripts
report/       full report
tools/        Kaggle helper, notebook converter, Grad-CAM figure splitter
```

## Data credits

- APTOS 2019 Blindness Detection, Kaggle.
- IDRiD: Porwal P. et al., *Indian Diabetic Retinopathy Image Dataset (IDRiD)*, Data 3(3):25, 2018, [doi:10.3390/data3030025](https://doi.org/10.3390/data3030025), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [IDRiD example figure](results/external_idrid/idrid_preprocessing.png) shows cropped, resized and contrast-enhanced versions.
