# Diabetic Retinopathy Grading with Transfer Learning

*Five controlled experiments (an ablation study) with Grad-CAM explainability on APTOS 2019. Course project for Artificial Neural Networks & Deep Learning.*

> **Disclaimer:** research and educational project. **Not a medical device. Not for diagnosis.**

The model grades fundus photographs on the 5-level diabetic retinopathy (DR) scale (0 No DR → 4 Proliferative). It also reports **referable DR**, meaning grade ≥ 2 (the patient should see a specialist).

**Full report:** [`report/DR_Grading_Report.docx`](report/DR_Grading_Report.docx) (Word) · [`report/report.md`](report/report.md) (same content) · design rationale in [`report/design_decisions.md`](report/design_decisions.md).

## Final result: held-out test set (547 images, evaluated once)

| Metric | Test |
|---|---|
| Quadratic weighted kappa (QWK) | **0.896** |
| Accuracy | 0.786 |
| Macro-F1 | 0.639 |
| Referable DR: sensitivity / specificity | 0.911 / 0.916 |
| Referable DR: ROC-AUC | 0.971 |

**Final model:** EfficientNet-B3 (ImageNet-pretrained) with a GeM-pooling regression head. It was fully fine-tuned with a cosine learning rate and dropout 0.3, retrained on train+val for 8 epochs, and grades come from plain rounding. Source: `results/runs/final/metrics.json`.

## Experiments (validation set, 548 images)

| Experiment | Run | Val QWK | Accuracy | Referable AUC |
|---|---|---|---|---|
| E1: from scratch | Scratch CNN (1.2 M params) | 0.863 | 0.701 | 0.974 |
| E2: backbone | ResNet50 | 0.877 | 0.723 | 0.976 |
| | DenseNet121 | 0.905 | 0.774 | 0.980 |
| | **EfficientNet-B3** | **0.917** | 0.836 | 0.980 |
| E3: fine-tuning | Frozen backbone | 0.831 | 0.690 | 0.967 |
| | Gradual unfreezing | 0.904 | 0.768 | 0.980 |
| E4: output | Classification head (vs regression 0.917) | 0.908 | 0.843 | 0.983 |
| E5: training | Constant LR (vs cosine 0.917) | 0.906 | 0.805 | 0.978 |
| | Dropout 0.0 (vs 0.3: 0.917) | 0.906 | 0.765 | 0.980 |

Every run is single-seed and at most 10 epochs. Differences of about 0.01 QWK are within run-to-run noise. Full table: `results/tables/all_experiments.md`.

## What makes this project careful

- **Camera shortcut found:** image resolution predicts the grade (Cramér's V = 0.47), so splits are stratified by grade and by resolution.
- **Leak-free splits:** duplicates are detected by vessel-pattern correlation. pHash failed on fundus images: it matched different eyes. 131 duplicate groups are kept inside one split, and 37 of those groups carry conflicting labels.
- **Masked Ben Graham preprocessing:** removes the border halo that plain Ben Graham creates.
- **Test set used once:** thresholds are only tuned with cross-fitting on validation (tuning did not help, so plain rounding is used).
- **Honest Grad-CAM:** grades 1–3 focus on lesions. For grade 4 the model often attends to the retina border, which could be a shortcut.

## Repository layout

```
configs/        YAML configs (base + one per experiment + final)
src/            preprocess, dedup_split, dataset, models (GeM, scratch CNN), losses,
                thresholds, train, evaluate, summarize, explain (Grad-CAM)
data/splits/    split.csv (train/val/test + duplicate groups), folds.csv
kaggle/         bootstrap + one kernel per phase (all compute runs on Kaggle)
tools/          kaggle_ops.py (push/run/pull), build_report.js, split_gradcam.py
notebooks/      01_eda (exploratory analysis)
results/        metrics, tables, figures, per-run folders (generated, never hand-edited)
report/         Word report, Markdown report, design decisions
```

## How to reproduce (all compute on Kaggle)

1. Install the Kaggle CLI locally (`pip install kaggle`) and save your API token in `~/.kaggle/`.
2. Join the [APTOS 2019 competition](https://www.kaggle.com/c/aptos2019-blindness-detection) and accept its rules.
3. Upload the code, then run each phase in order: `phase1_eda`, `phase2_preprocess`, `phase2_split`, `phase3_smoke`, `phase4_e1_e2`, `phase4_e3`, `phase5_e4_e5`, `phase6_final`.

   ```bash
   python tools/kaggle_ops.py push-code -m "run"
   python tools/kaggle_ops.py run phase4_e1_e2
   python tools/kaggle_ops.py status phase4_e1_e2
   python tools/kaggle_ops.py pull phase4_e1_e2
   ```
4. Run `python -m src.summarize` (rebuilds the tables), `python tools/split_gradcam.py`, then `node tools/build_report.js` (rebuilds the report from `results/`; needs the npm package `docx`).

Hardware used: Kaggle T4 GPU (16 GB). One EfficientNet-B3 epoch at 384 px takes about 40–50 s.

## Limitations

The data comes from one source (APTOS, India) and there is no external validation. Each run is single-seed with no confidence intervals. There is label noise and a camera confound. Planned next steps are 3-seed repeats with bootstrap CIs, 5-fold CV ensembling, TTA, uncertainty estimation, IDRiD external validation, and an image-size-only baseline.
