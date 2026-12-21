# PROJECT SPEC — Diabetic Retinopathy Screening & Grading System

**Owner:** Fizzah Farooq (BS Data Science, COMSATS Islamabad)
**Context:** Course project for *Artificial Neural Networks & Deep Learning*; also a portfolio project for Erasmus Mundus applications (IPCVai, MAIA, EMJM Imaging).
**Working title:** *Diabetic Retinopathy Grading with Transfer Learning: An Ablation Study with Explainability and Uncertainty Estimation*

> **Instructions for Claude Code:** Read this whole file before writing code. Build the project **phase by phase** (Section 18). At the end of each phase: run that phase's checks, show me the results, and wait for my go-ahead before you start the next phase. Never invent or estimate metrics. Every number in the README must come from a real run saved in `results/`. Before a training run that takes more than ~5 minutes, tell me how long you expect it to take and ask first.
>
> **Section 22 (Amendments) overrides anything earlier in this file that it contradicts.**

---

## 1. Problem statement

Diabetic retinopathy (DR) is a leading cause of preventable blindness. Screening it needs specialists, and they are scarce in many countries. The goal is to build a deep learning system that grades retina (fundus) photographs on the 5-level DR scale, explains each prediction with a heatmap, and flags uncertain cases for referral to a specialist.

| Grade | Meaning |
|---|---|
| 0 | No DR |
| 1 | Mild |
| 2 | Moderate |
| 3 | Severe |
| 4 | Proliferative DR |

**Clinical framing:** grade ≥ 2 = **referable DR**. Report this binary task as well as the 5-class grading.

**Disclaimer (must appear in the README and the app):** research and educational project; not a medical device; not for diagnosis.

---

## 2. Course outline coverage (must be visible in the report and README)

| Course unit | Where it appears |
|---|---|
| Unit 2 — Practical ANN training | LR warmup + cosine schedule, batch size and epoch choices, weight decay, dropout, early stopping, learning-curve plots and their interpretation (experiment E5) |
| Unit 4 — Deep learning computation | PyTorch `nn.Module` blocks, a custom GeM pooling layer, custom heads, parameter groups with different LRs, GPU and mixed precision |
| Unit 5 — CNNs and modern CNNs | Scratch CNN with BatchNorm (E1); ResNet50 (residual) vs DenseNet121 (dense connections) vs EfficientNet-B3 (E2) |
| Unit 6 — Transfer learning and fine-tuning | Frozen feature extraction vs full fine-tuning vs gradual unfreezing (E3) |

---

## 3. Dataset

### 3.1 Primary: APTOS 2019 Blindness Detection (Kaggle)
- Link: https://www.kaggle.com/c/aptos2019-blindness-detection/data
- Use **only `train.csv` + `train_images/`** (3,662 labelled PNG images). The competition `test_images/` have no public labels, so do **not** use them for evaluation.
- Columns: `id_code`, `diagnosis` (0–4).
- Access: see Section 22 (the competition is attached directly to Kaggle kernels; nothing is downloaded to the local PC).

### 3.2 Splits (fixed, saved to disk, reused by every experiment)
- **Duplicate check first:** compute a perceptual hash (`imagehash.phash`) for every image. Group images with Hamming distance ≤ 4 as duplicates. Log the groups to `results/duplicates.csv`. If duplicates have conflicting labels, keep the group but note it in the report. All images in a duplicate group must land in the **same** split (use a group-aware split), to avoid leakage.
- Stratified, group-aware split: **70% train / 15% validation / 15% test**, seed 42 → save to `data/splits/split.csv` (`id_code, diagnosis, split, group_id`).
- The **test split is touched only once**, at the end (Phase 6). All model selection uses validation.
- For the final model: 5-fold stratified group cross-validation on train+val (`data/splits/folds.csv`). Report on the held-out test split.

### 3.3 External dataset (Phase 8)
- **IDRiD** (Indian Diabetic Retinopathy Image Dataset), Disease Grading subset, which uses the same 0–4 scale. Use it for **external validation only**: no training, no fine-tuning. Report the drop in performance from APTOS-test to IDRiD.

---

## 4. Environment

- Python 3.10+ (Kaggle currently runs 3.13), **PyTorch** (2.x), `timm`, `albumentations`, `opencv-python`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `imagehash`, `Pillow`, `pytorch-grad-cam`, `gradio`, `pyyaml`, `tqdm`.
- Pin versions in `requirements.txt` (pinned to the versions actually recorded on Kaggle).
- Training runs on a **Kaggle notebook GPU** (see Section 22). Code must detect the device automatically.
- Every script must support `--smoke-test`: 64 images, 1 epoch, CPU-friendly. It checks the pipeline end to end in under 2 minutes.
- Reproducibility: one `set_seed(seed)` utility (python, numpy, torch, cudnn deterministic flags). Seed 42 by default.
- Configuration via YAML files in `configs/`. No hard-coded hyperparameters in the code.

---

## 5. Repository structure

```
dr-grading/
├── README.md
├── PROJECT_SPEC.md
├── requirements.txt
├── requirements-kaggle.txt       # extras installed on top of the Kaggle image
├── configs/                      # base.yaml + one YAML per experiment
├── data/
│   ├── raw/                      # gitignored (unused: data lives on Kaggle)
│   ├── processed/384/            # gitignored
│   └── splits/                   # split.csv, folds.csv (committed)
├── src/                          # utils, preprocess, dedup_split, dataset, models, losses,
│                                 # train, thresholds, evaluate, explain, uncertainty, external_eval
├── kaggle/
│   ├── bootstrap.py              # prepended to every kernel
│   └── kernels/<phase>/          # body.py + kernel.json per Kaggle job
├── tools/kaggle_ops.py           # push code, run kernels, pull results
├── notebooks/                    # 01_eda, 02_results_analysis, 03_explainability
├── results/
│   ├── env/                      # recorded Kaggle environment
│   ├── runs/<experiment_name>/   # config copy, history.csv, best.pt (gitignored), metrics.json, curves.png
│   ├── tables/
│   └── figures/
├── app/app.py                    # Gradio demo
└── report/
    ├── report.md
    └── design_decisions.md
```

`.gitignore`: `data/raw`, `data/processed`, `*.pt`, `__pycache__`, `.ipynb_checkpoints`, `build/`, `kaggle.json`.

---

## 6. Preprocessing (`src/preprocess.py`)

For every image, in this order:
1. Read with OpenCV (BGR → RGB).
2. **Crop to the retina:** grayscale → threshold (intensity > 7) → bounding box of the non-black pixels → crop. If the mask is empty, keep the original.
3. **Circular crop:** pad to a square, then apply a circular mask centred on the image.
4. Resize to **384 × 384**.
5. **Ben Graham enhancement:** `img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0,0), sigmaX=10), -4, 128)`, then re-apply the circular mask. Make this a config flag (`ben_graham: true/false`), so that one E5 ablation can turn it off.
6. Save as PNG to `data/processed/384/<id_code>.png` (and `data/processed/384_raw/` without Ben Graham, for the ablation).

Run once with multiprocessing. Skip files that already exist. Save a figure `results/figures/preprocessing_examples.png` showing original → cropped → Ben Graham for one image of each grade.

---

## 7. Data pipeline (`src/dataset.py`)

- `DRDataset(df, img_dir, transforms, task)` returns `(image_tensor, target)`. The target is a float for regression and a long for classification.
- **Train augmentation** (albumentations): HorizontalFlip(0.5), VerticalFlip(0.5), Rotate(limit=180, p=0.7, border black), RandomBrightnessContrast(0.15, 0.15, p=0.5), ShiftScaleRotate(shift 0.05, scale 0.1, rotate 0, p=0.3), Normalize(ImageNet mean/std), ToTensorV2. **No strong hue or colour jitter**: colour carries clinical meaning.
- **Val/test:** Normalize + ToTensorV2 only.
- **Class imbalance:** the config chooses between `none`, `weighted_loss` (inverse-sqrt frequency) and `weighted_sampler`. Default: `weighted_loss`.
- DataLoader: `num_workers` from config, `pin_memory=True` on CUDA.

---

## 8. Models (`src/models.py`)

### 8.1 `ScratchCNN` (E1, Unit 5)
4 blocks of `[Conv3×3 → BatchNorm → ReLU] × 2 → MaxPool`, with channels 32-64-128-256 → GeM → Dropout(0.3) → Linear. Write it from scratch as `nn.Module` blocks (Unit 4: Layers & Blocks).

### 8.2 `GeM` pooling (custom layer, Unit 4)
Generalised Mean Pooling with a **learnable** parameter p (init 3.0): `(mean(x.clamp(min=eps)^p))^(1/p)`. Use it as a custom `nn.Module` with an `nn.Parameter`.

### 8.3 Pretrained backbones (via `timm`, `num_classes=0`, `global_pool=''`)
- `resnet50`: residual connections
- `densenet121`: dense connections
- `efficientnet_b3`: compound scaling, the expected best model

### 8.4 Head
`GeM → Dropout(p) → Linear(features, out)`, with `out = 1` (regression) or `5` (classification).

### 8.5 `build_model(cfg)`
Returns the model. It also exposes `backbone` and `head` attributes, so that freezing, unfreezing and parameter groups are easy.

### 8.6 Fine-tuning strategies (E3, Unit 6)
- `frozen`: backbone `requires_grad=False`; train the head only.
- `full`: everything trainable from epoch 1, with discriminative LRs (backbone 1e-4, head 1e-3).
- `gradual`: epochs 1–2 head only; epochs 3–4 unfreeze the last stage of the backbone; epoch 5 onward unfreeze everything. Rebuild the optimizer parameter groups when the stages change. Log every freeze/unfreeze event.

---

## 9. Training (`src/train.py`)

- Entry point: `python -m src.train --config configs/<file>.yaml [--fold k] [--smoke-test]`
- Optimizer: **AdamW**, weight decay 1e-2 (config).
- LR schedule: **linear warmup for 1 epoch + cosine decay** (config option: `constant`, for the E5 ablation).
- Mixed precision (`torch.amp`), gradient clipping at a max norm of 1.0.
- Defaults: image size 384, batch size 16 (EfficientNet-B3) / 32 (ResNet/DenseNet, if memory allows), max 15 epochs, **early stopping patience 3 on validation QWK**.
- Loss: regression → `SmoothL1Loss`; classification → `CrossEntropyLoss(label_smoothing=0.1, weight=class_weights)`.
- For regression: clip predictions to [0, 4]. QWK during training uses the default thresholds [0.5, 1.5, 2.5, 3.5].
- Each epoch, log to `history.csv`: train loss, val loss, val QWK, val accuracy, LR, epoch time.
- Save `best.pt` (best val QWK), a copy of the config used, and `curves.png` (loss and QWK vs epoch, train vs val).
- Print the parameter count (total and trainable) at start. Save it to `metrics.json` together with the total training time.

---

## 10. Experiments (all on the fixed split; select on **validation**)

| ID | Question | Runs | Fixed settings |
|---|---|---|---|
| **E1** | How far does a CNN trained from scratch get? | ScratchCNN | regression head, 384 px, Ben Graham on |
| **E2** | Which modern CNN architecture works best? | ResNet50, DenseNet121, EfficientNet-B3 | full fine-tune, regression head |
| **E3** | Which transfer-learning strategy? | frozen / full / gradual | best backbone from E2 |
| **E4** | Classification vs ordinal regression? | CE head vs regression head + optimised thresholds | best from E3 |
| **E5** | Do the training choices matter? | (a) cosine vs constant LR, (b) dropout 0.3 vs 0.0, (c) Ben Graham on vs off | best from E4 |

After each experiment, generate `results/tables/<exp>.md` with: model, val QWK (with bootstrap CI), val accuracy, referable-DR AUC, parameters, training time, epochs until early stopping. Plus a combined `results/tables/all_experiments.md`.

**Learning-curve interpretation (Unit 2):** for each run, `notebooks/02_results_analysis.ipynb` must include 2–3 sentences saying whether the model is underfitting or overfitting, and why (gap between the train and val curves).

---

## 11. Threshold optimisation (`src/thresholds.py`)

For the regression models: optimise the 4 cut points to maximise QWK, using `scipy.optimize.minimize` (Nelder-Mead), starting from [0.5, 1.5, 2.5, 3.5]. Keep them sorted. Save them to `thresholds.json`. Report val QWK with default thresholds and with optimised thresholds (cross-fitted, see Section 22).

---

## 12. Final model (Phase 6)

- Best configuration from E1–E5, trained with **5-fold CV** on train+val.
- Ensemble = average of the 5 fold models' regression outputs.
- **TTA:** original + horizontal flip + vertical flip (average).
- Thresholds: optimised on the out-of-fold predictions.
- Evaluate **once** on the held-out test split.

---

## 13. Evaluation (`src/evaluate.py`)

Report on val (during experiments) and on test (final only):
- **Quadratic Weighted Kappa** (primary): `cohen_kappa_score(weights='quadratic')`
- Accuracy, macro-F1, per-class precision and recall
- Confusion matrix, as counts and row-normalised → `results/figures/cm_<run>.png`
- **Referable DR (grade ≥ 2):** sensitivity, specificity, ROC-AUC, ROC curve figure. Score = continuous regression output (regression head) or P(grade ≥ 2) = sum of softmax probabilities of grades 2–4 (classification head).
- Calibration of the referable-DR score: reliability diagram + ECE.
- 95% bootstrap confidence intervals (1,000 resamples) for QWK and AUC (val during experiments, test at the end).

Save everything to `metrics.json` + figures.

---

## 14. Explainability (`src/explain.py`, Phase 7)

- **Grad-CAM** (`pytorch-grad-cam`) on the last convolutional stage of the final backbone. For regression, use the model output as the target (note in the report: for grade-0 images this highlights "evidence of more disease", so those maps are hard to interpret).
- Figure grid `results/figures/gradcam_grid.png`: for each grade, one correct and one incorrect test prediction (original | heatmap overlay | true vs predicted grade).
- `notebooks/03_explainability.ipynb`: discuss whether the attention falls on plausible lesion regions (haemorrhages, exudates, microaneurysms) or on artefacts (image borders, camera glare). Be honest about failure cases.

---

## 15. Uncertainty (`src/uncertainty.py`, Phase 7)

- **Deep-ensemble uncertainty (primary):** standard deviation of the 5 fold models' predictions.
- **MC-dropout (comparison):** at inference, enable only the dropout layers (keep BatchNorm in eval mode). Run T = 20 forward passes. Prediction = mean, uncertainty = standard deviation. Requires dropout > 0 in the final model.
- Plot: test QWK vs **referral rate** for both methods. Sort by uncertainty, "refer" the most uncertain 0%, 5%, 10% … 30% to a specialist, and compute QWK (plus accuracy and referable-DR AUC) on the remaining cases. Save `results/figures/uncertainty_referral.png`.
- Choose a referral threshold for the app (e.g. the top 10% most uncertain cases) on the **out-of-fold** predictions.

---

## 16. Demo app (`app/app.py`, Phase 7)

Gradio interface:
- Input: upload a fundus image.
- Pipeline: the same preprocessing as training → final model (one fold model on CPU) → threshold → grade.
- Output: predicted grade + name, referable yes/no, confidence level (from MC-dropout: "Confident" / "Uncertain — refer to specialist"), Grad-CAM overlay.
- Clear on-screen disclaimer: research tool, not a medical diagnosis.
- Must run on CPU. Write it so it can be deployed to Hugging Face Spaces (add `app/requirements.txt` and model download/loading instructions).

---

## 17. External validation (Phase 8, core)

`src/external_eval.py`: apply the same preprocessing to the IDRiD Disease Grading test images and evaluate the final model **without any retraining**. Report QWK, referable-DR AUC (both with bootstrap CIs; n = 103, so they will be wide) and the confusion matrix next to the APTOS test results. Discuss the domain shift (different cameras, image quality; note both datasets come from India, so population shift is limited).

---

## 18. Build phases and acceptance checks

| Phase | Work | Done when |
|---|---|---|
| **0. Setup** | Repo structure, requirements, `utils.py`, configs/base.yaml, `.gitignore`, Kaggle tooling | Phase 0 kernel passes on Kaggle (`import src`, all packages present, APTOS attached: 3,662 rows/images); `requirements.txt` pinned to the recorded versions |
| **1. Data + EDA** | `notebooks/01_eda.ipynb`: class distribution (counts + %), image size distribution, sample grid per grade | Figures saved to `results/figures/`; class imbalance written up in one paragraph |
| **2. Preprocess + split** | `preprocess.py`, `dedup_split.py` | All 3,662 images cached at 384 px; duplicate group-size distribution inspected; `split.csv` + `folds.csv` saved; duplicate report saved; preprocessing example figure saved |
| **3. Pipeline** | `dataset.py`, `models.py`, `losses.py`, `train.py`, `evaluate.py`, `thresholds.py` | `--smoke-test` passes for ScratchCNN and EfficientNet-B3, both regression and classification |
| **4. Experiments E1–E3** | Full runs | Tables and curves saved; best backbone and strategy chosen from **validation** |
| **5. Experiments E4–E5** | Full runs | Tables saved; final configuration chosen and justified in writing |
| **6. Final model** | 5-fold CV, ensemble, TTA, single test evaluation | `results/runs/final/metrics.json` with test metrics + bootstrap CIs |
| **7. Explainability, uncertainty, demo** | `explain.py`, `uncertainty.py`, `app/app.py` | Grad-CAM grid, referral plot, working local Gradio app |
| **8. External validation** | IDRiD evaluation | Comparison table APTOS-test vs IDRiD |
| **9. Documentation** | README.md + report/report.md | See Section 19 |

---

## 19. README requirements (portfolio-facing)

1. Title + one-sentence summary + a demo GIF or screenshot
2. Disclaimer
3. Problem and motivation (3–4 sentences)
4. Dataset + preprocessing figure
5. Method overview diagram (preprocessing → backbone → GeM → head → thresholds → TTA/ensemble → Grad-CAM + uncertainty)
6. **Results table** (all experiments, validation) + **final test results with CIs**, taken from `results/`, never typed in by hand
7. Grad-CAM grid + uncertainty-referral plot
8. Key findings (3–5 bullets, e.g. "transfer learning improved QWK from X to Y")
9. Limitations: a single dataset source, label noise, duplicates, not clinically validated
10. How to run (install, Kaggle setup, preprocess, train, evaluate, launch app)
11. Course outline mapping table (Section 2)

---

## 20. Report (`report/report.md`) outline for the course submission

Abstract · Introduction · Related work (brief: APTOS 2019, EfficientNet, Grad-CAM, MC-dropout, deep ensembles) · Dataset & preprocessing · Methods (architectures, transfer-learning strategies, losses, training setup) · Experiments & results (E1–E5 tables + curves + interpretation) · Final model & test evaluation · Explainability & uncertainty · External validation · Limitations & ethics · Conclusion & future work · References.

---

## 21. Rules for Claude Code

1. Work **one phase at a time**, run that phase's checks, summarise the results, and wait for my go-ahead.
2. **Never fabricate results.** If a run hasn't happened, leave a `TODO` placeholder.
3. Never use the test split for any decision before Phase 6.
4. Keep the code modular, typed where reasonable, and commented so that I can explain every design choice in my viva. After each phase, add a short "Why this choice" note to `report/design_decisions.md`.
5. Before any long training run, state the estimated time and the hardware assumption, and ask.
6. If GPU memory runs out, lower the batch size first, then use gradient accumulation. Don't silently lower the image size.

---

## 22. Amendments (agreed 2026-12-20) — these override earlier sections

1. **Compute & storage.** The local PC (no NVIDIA GPU) only holds and edits code, at `D:\dr-grading`. Dataset access, preprocessing, training and evaluation all run on **Kaggle**. The APTOS competition is attached to each Kaggle kernel as an input; no data is downloaded to the PC. Workflow via `tools/kaggle_ops.py`: `push-code` (code → private Kaggle dataset) → `run <kernel>` → `status` → `pull` (results back into the repo). Local requirement: the `kaggle` CLI and `~/.kaggle/kaggle.json` (API token only).
2. **Unbiased threshold reporting (§11, E4).** Optimised thresholds are cross-fitted on validation (fit on one half, score on the other, swap, average) for any reported val QWK. E4 also reports both heads with default thresholds.
3. **Seeds and CIs.** Every val result carries a bootstrap 95% CI. Key comparisons (E2 all backbones; winners vs runners-up in E3 and E5) are repeated with 3 seeds (42, 43, 44); report mean ± std. Differences inside the noise are reported as "no clear difference".
4. **Uncertainty.** Deep-ensemble (5-fold) disagreement is the primary uncertainty; MC-dropout is the comparison. If E5(b) prefers dropout 0.0, the final model still uses dropout 0.3 only if the val difference is within noise; otherwise MC-dropout is dropped and this is reported.
5. **Referral threshold** is chosen on out-of-fold predictions, not on the original val split (which is part of CV training in Phase 6).
6. **Frozen strategy** also puts backbone BatchNorm layers in eval mode (`freeze_bn_when_frozen`).
7. **Gradual unfreezing:** early-stopping patience starts counting only after the backbone is fully unfrozen.
8. **Duplicates:** pHash is computed on the cropped retina; the group-size distribution and sample pairs are inspected before splitting; the Hamming threshold may be tuned and the choice is documented.
9. **Class weights** (CE and per-sample weights for SmoothL1) are computed on the training split only.
10. **External validation (IDRiD)** is promoted from stretch goal to a core phase.
11. **Calibration** (reliability diagram + ECE for the referable-DR score) is added to evaluation.

### Added 2026-12-21 after the Phase 1 EDA (resolution ↔ grade confound, Cramér's V = 0.47)

12. **Camera-aware splits.** Splits and CV folds are stratified on grade × resolution group (top-8 resolutions + "other"; strata with fewer than 20 images fall back to grade × "rare"), and stay group-aware for duplicates. `split.csv` and `folds.csv` carry `resolution` and `res_group` columns.
13. **E0: camera-only baseline.** A simple classifier (gradient-boosted trees / logistic regression) that sees only image width and height, trained on train and scored on validation (QWK, accuracy, referable-DR AUC). It goes first in every results table, as the "shortcut" reference point.
14. **Within-camera evaluation.** Every run also reports QWK on the mixed-grade resolutions only (2416×1736 and 2588×1958, each containing every grade), where resolution cannot reveal the answer. Both "overall" and "within-camera" numbers appear in the tables.
15. **Shortcut evidence.** IDRiD external validation (different camera) and Grad-CAM checks for attention on borders/field-of-view edges are the main evidence that the model grades lesions rather than cameras, and are discussed explicitly in the report.

### Added 2026-12-22 during Phase 2 (evidence in report/design_decisions.md)

16. **Masked Ben Graham (§6).** The local mean is computed over retina pixels only (normalised convolution), with a retina mask = largest bright region ∩ disc ∩ image area. The plain formula produced grey padding bands and an edge halo whose size depends on the camera.
17. **Duplicate detection (§3.2).** Groups come from vessel-pattern correlation (64×64 masked Ben Graham, cosine similarity ≥ 0.75), not pHash ≤ 4. pHash gave identical hashes for different eyes and chained 286 unrelated images into one group. pHash results are still reported.
18. **Balanced split search.** 50 split seeds are tried; the split closest to the full data's grade/camera mix is kept (label and resolution counts only).

---

## 23. Course scope (agreed 2026-12-22) — overrides earlier sections for the course deadline

**In scope:** Phase 2 (done), Phase 3 pipeline + smoke tests, E1, E2, E3, E4, E5 (only (a) cosine vs constant LR and (b) dropout 0.3 vs 0.0), final model (best config trained once on train+val for the best run's epoch count, evaluated once on test: QWK, accuracy, macro-F1, confusion matrix, referable-DR sensitivity/specificity/AUC), Grad-CAM grid, short README + report.

**Training:** max 10 epochs per run, early stopping patience 3 on val QWK.

**Deferred to the portfolio version:** 3-seed repeats and bootstrap CIs, 5-fold CV + ensemble, TTA, MC-dropout / ensemble uncertainty, calibration, Gradio app, IDRiD external validation, E0 camera-only baseline and within-camera scores, E5(c) Ben Graham ablation.
