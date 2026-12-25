# Diabetic Retinopathy Grading with Transfer Learning

> Research and educational project. **Not a medical device. Not for diagnosis.**

This project grades fundus photographs (photos of the back of the eye) on the 5-level diabetic retinopathy (DR) scale, from 0 (no DR) to 4 (proliferative). It also reports **referable DR** (grade 2 or higher), the point at which a specialist should look. It compares nine training runs on the public APTOS 2019 data and checks how far the result can be trusted. Details are in the [full report](report/report.md).

## Main result

EfficientNet-B3, pretrained on ImageNet and fine-tuned with a regression head, on 547 held-out test images that were predicted once:

| Metric | Test | 95% CI |
|---|---|---|
| Quadratic weighted kappa (QWK) | **0.896** | 0.870 to 0.918 |
| Accuracy | 0.786 | 0.750 to 0.821 |
| Referable DR sensitivity (205 of 225 images) | 0.911 | 0.868 to 0.949 |
| Referable DR specificity (295 of 322 images) | 0.916 | 0.886 to 0.945 |
| Referable DR ROC-AUC | 0.971 | 0.959 to 0.983 |
| *Baseline using only image width and height: QWK / AUC* | *0.644 / 0.891* | |

**Read this score with care.** In APTOS, image size (a stand-in for the camera) is linked to the grade. A model that never sees a pixel already reaches QWK 0.644, so part of the final score may come from this camera shortcut and not from disease signs.

![Confusion matrix on the test set](results/runs/final/cm_final.png)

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
- **One data source:** there is no external validation.
- **Weak on grade 4:** only 15 of 43 proliferative images are graded 4. Most of the others are graded 2 or 3, so they are still referred.

## How to reproduce

The confidence intervals and the image-size baseline need only a CPU and the files in this repo:

```bash
pip install numpy pandas scipy scikit-learn pyyaml
python -m src.robustness    # writes results/robustness.json and results/tables/robustness.md
```

Training runs on Kaggle (T4 GPU). Accept the [APTOS 2019 rules](https://www.kaggle.com/c/aptos2019-blindness-detection), install the Kaggle CLI (`pip install kaggle`) and save your API token in `~/.kaggle/`. Then upload the code and run the kernels in `kaggle/kernels/` in number order:

```bash
python tools/kaggle_ops.py push-code -m "run"
python tools/kaggle_ops.py run phase4_e1_e2       # then: status, pull
python -m src.summarize                           # rebuilds the experiment tables
```

## Repository layout

```
configs/      one YAML file per experiment, all inheriting from base.yaml
src/          preprocessing, duplicate search and splits, models, training, evaluation, robustness
data/splits/  fixed train/val/test split with duplicate groups, and CV folds
kaggle/       one kernel per pipeline step
notebooks/    exploratory data analysis
results/      metrics, predictions, tables and figures written by the scripts
report/       full report
tools/        Kaggle helper, notebook converter, Grad-CAM figure splitter
```
