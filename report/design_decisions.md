# Design decisions ("why this choice")

Short notes, one per decision, so every choice can be defended in the viva.

## Phase 0 — Setup

**Why Kaggle for all compute.** The development PC has no NVIDIA GPU. Kaggle gives a free T4/P100 GPU with a weekly quota and can attach the APTOS competition data directly, so no data is copied to the PC and the dataset licence terms stay with Kaggle. The code is pushed as a private Kaggle dataset; each phase is a small kernel script; results are pulled back into `results/` and committed. This makes every number in the README traceable to a Kaggle run.

**Why YAML configs with inheritance.** Every experiment differs from `base.yaml` in one or two settings. Keeping only the differences in each experiment file makes the ablations self-documenting (the diff *is* the experiment) and guarantees that nothing else changed between runs.

**Why a single `set_seed` + deterministic cuDNN.** Ablation differences in DR grading are often small (≈0.01 QWK). Fixing seeds removes one source of variation so that differences come from the change being tested. GPU kernels are not perfectly deterministic, so key comparisons are also repeated over 3 seeds rather than trusting one run.

**Why `import src` stays light.** `src/__init__.py` imports nothing heavy, so tools and data scripts can import config helpers without loading PyTorch.

**Recorded environment (Phase 0 run on Kaggle).** Python 3.13, Tesla T4 (15.6 GB), 4 vCPUs, torch 2.11.0 (CUDA 13.0 build), timm 1.0.30. APTOS attached at `/kaggle/input/competitions/aptos2019-blindness-detection`: 3,662 rows in `train.csv`, 3,662 PNGs. The T4 is the hardware assumption for all later time estimates. `num_workers: 2` matches the 4 vCPUs.

**Why notebooks are authored as `.py` files.** `notebooks/01_eda.py` (percent format) is converted to `.ipynb` by `tools/py_to_ipynb.py` and executed on Kaggle with `nbconvert`. The plain-text source is easy to review and diff. The executed `.ipynb` keeps the real outputs.

**Why pin requirements from the real environment.** `requirements.txt` is pinned to the exact versions recorded on Kaggle (`results/env/kaggle_env.json`), not to guessed versions, so the reported results can be reproduced.

## Phase 1 — EDA

**Why QWK, not accuracy.** 49.3% of the images are grade 0, so a model that always answers "No DR" already reaches 49.3% accuracy. QWK credits the ordering of grades (predicting 3 for a 4 is less wrong than predicting 0) and corrects for chance agreement.

**Why inverse-sqrt class weights.** The majority-to-minority ratio is 9.35 : 1 (No DR 1,805 vs Severe 193). Full inverse-frequency weights would multiply each Severe image's loss by about 9, so a handful of images would dominate the gradient (high variance). The square root halves that correction on a log scale. The weights are computed on the training split only, to avoid leakage.

**Why we check resolution against grade.** Resolution stands in for camera/clinic. Cramér's V = 0.47 between resolution and grade, and three resolutions (1,612 images) are 92–100% grade 0. A CNN can exploit such a shortcut. A data split cannot remove it, because the confound sits inside the dataset, so it has to be *measured*: a camera-only baseline, within-camera evaluation, Grad-CAM border checks, and external validation on IDRiD.

## Phase 2 — Preprocessing, duplicates, splits

**Why crop to the retina and pad (not stretch) to a square.** The black background carries no information and differs between cameras. Padding keeps the retina round. Stretching would distort lesion shapes differently for each camera's aspect ratio.

**Why Ben Graham enhancement.** Subtracting a Gaussian-blurred copy (σ = 10 at 384 px) removes slow changes in illumination and colour cast and amplifies local contrast ×4. Small lesions (microaneurysms, haemorrhages, exudates) stand out, and differences between cameras in global brightness and colour shrink.

**Why a *masked* Ben Graham (deviation from the spec formula).** The first full run used the plain formula `addWeighted(img, 4, blur(img), −4, 128)` and the example figure showed two artefacts:
- black padding inside the circle turned into **grey bands**;
- a **bright halo ring** appeared along the retina edge, because the blur averages in black background.

The size of those bands depends on how each camera frames the eye, so they would hand the network a camera shortcut (Phase 1 found resolution/camera ↔ grade, Cramér's V = 0.47). Fix:
1. the mask is now the disc ∩ the real image area (padding excluded);
2. the local mean is computed over retina pixels only, by normalised convolution: `blur(img·mask) / blur(mask)`.

Away from the edge this is identical to the spec's formula. `preprocessing_examples.png` shows the plain and masked versions side by side. Config flag: `data.ben_graham_masked`.

**Why a tighter retina mask.** Some retinas are slightly smaller than the disc. The dark ring between them still produced a halo (grade-4 example in the first figure). The mask is now the largest bright connected region inside (disc ∩ image area), with holes filled and eroded by 2 px.

**Why duplicates are found by vessel-pattern correlation, not pHash (deviation from the spec).** The spec's 64-bit pHash with distance ≤ 4 failed on this data.
- Example pairs showed **different eyes with identical hashes (d = 0)**. An 8×8 DCT only encodes the rough layout (orange disc, bright optic disc on one side), and nearly every fundus photo shares it.
- At d ≤ 4, single-link chaining merged **286 unrelated images into one group**, which distorted the split (test came out at 9.5% instead of 15%).

Retinal vessel patterns are individual, like a fingerprint. Each masked Ben Graham image (vessels enhanced) is reduced to a 64×64 grayscale vector, centred and normalised over retina pixels only (so black borders, which differ per camera, add nothing). Duplicates are pairs with high cosine similarity.

The nearest-neighbour similarity histogram is **clearly bimodal**:
- about 170 images have a partner at r ≈ 1.00 (true copies);
- every other image's best match is ≤ 0.71 (typical ≈ 0.45);
- one pair sits at r = 0.80 and looks like the same eye photographed twice.

The threshold was set to **0.75**, inside the empty gap, so that same-eye pair also stays in one split. pHash is still computed and reported (`dedup_threshold_sweep.csv`, `dup_pairs_by_distance.png`) as evidence. Limitation: mirrored or rotated copies would not be detected.

**Label noise found by deduplication.** 37 of the 130 exact-duplicate groups (r ≈ 1.0) carry *different* grades for the same image, e.g. 2 vs 4 and 2 vs 3 (`results/duplicates.csv`). This is real label noise in APTOS. It puts a ceiling on achievable QWK and is reported as a limitation. All images are kept (spec 3.2), and each group stays inside one split.

**Why search over split seeds.** With 29 grade × camera strata spread over 20 group-aware bins, a single random split can drift: one run gave validation 42.2% grade 0 against 49.3% overall (a 7.1-point gap). Every model-selection decision uses validation, so 50 seeds were tried, and the split whose grade mix, camera mix and sizes best match the whole dataset was kept. The choice uses only label and resolution counts, never model outputs, so nothing about performance leaks into it. Result: seed 71, largest grade gap 1.58 points, largest camera gap 1.80 points, sizes 70.1 / 15.0 / 14.9%. The CV folds use the base seed; their grade mix differs from the overall by up to about 4 points (e.g. fold 4 has 4.2% grade 4 vs 8.1% overall), which is acceptable for averaging across folds.

**Known remaining camera cue.** Some cameras burn a small square notch into the retina edge (visible in the EDA sample grid). It survives preprocessing. Grad-CAM checks in Phase 7 will show whether the model attends to it.

## Phase 3 — Training pipeline

**Why regression on the grade (default head).** DR grades are ordered. With cross-entropy, predicting 0 for a true 4 costs the same as predicting 3. Regressing the grade as a number makes a big mistake cost more, which matches QWK. E4 tests this choice against classification.

**Why SmoothL1 for regression.** It is quadratic for small errors and linear for large ones. APTOS has label noise (37 duplicate groups with conflicting grades), so a few wrong labels should not dominate the gradient the way they would under MSE.

**Why GeM pooling.** Lesions are small and sparse. Average pooling dilutes them across the whole retina, and max pooling keeps only one location. GeM's learnable exponent p sits between the two, and the network learns it (the final p is saved in metrics.json).

**Why discriminative learning rates (backbone 1e-4, head 1e-3).** The pretrained filters are already useful and should change slowly. The new head starts from random weights and needs a larger step size.

**Why warmup + cosine.** The first epoch ramps the learning rate up linearly, so the random head's large early gradients do not damage the pretrained filters. Cosine decay then lowers the step size smoothly towards the end. E5 compares it with a constant LR.

**Why no weight decay on 1-D parameters.** Biases, BatchNorm scales/shifts and GeM p are not the weights that overfit; decaying them only pulls them away from useful values.

**Why BatchNorm stays in eval mode when frozen.** 
equires_grad = False stops weight updates, but in train mode BatchNorm still overwrites its running statistics with APTOS data. A "frozen" backbone would then quietly change. reeze_frozen_bn() puts every BatchNorm whose parameters are frozen into eval mode each epoch.

**Why early stopping counts only after full unfreezing.** In gradual unfreezing, epochs 1–2 train only the head, and validation QWK is expected to plateau there. Counting patience then could stop the run before the backbone is ever fine-tuned.

**Why test is never evaluated inside the training loop.** In --final mode the loop logs only training metrics. Test is predicted once, after training, with thresholds fixed beforehand from the selected validation run.

**Why cross-fitted QWK for tuned thresholds.** Thresholds tuned and scored on the same validation images are optimistic (a synthetic check gave 0.878 in-sample vs 0.865 cross-fitted). Tables report the cross-fitted value; the in-sample one is kept in metrics.json for transparency.

## Phase 4 — E1–E3 selections (validation only; numbers from results/tables/)

**Backbone: EfficientNet-B3.** Highest validation QWK in E2 (0.917, vs DenseNet121 0.905 and ResNet50 0.877), with the fewest errors on the minority grades (macro-F1 0.691). It also has fewer parameters than ResNet50 (10.7 M vs 23.5 M): compound scaling spends capacity on resolution and width, which suits small lesions at 384 px. These are single runs, so the 0.012 gap to DenseNet is suggestive, not conclusive.

**Strategy: full fine-tuning with discriminative LRs.** E3 on EfficientNet-B3: full 0.917 > gradual 0.904 > frozen 0.831. Frozen ImageNet features are not enough: the domain gap (Ben-Graham-enhanced fundus images vs natural photos) needs the filters themselves to adapt. Gradual unfreezing protects the pretrained weights early on, but under a 10-epoch budget it fine-tunes the whole network for only 6 epochs. That is a fair caveat for the comparison: with more epochs gradual might catch up.

## Phase 5 — E4–E5 and the final configuration

**E4: regression beats classification on the primary metric.** Val QWK: regression 0.917 vs cross-entropy 0.908. Classification is slightly better on accuracy (0.843 vs 0.836), macro-F1 (0.701 vs 0.691) and referable AUC (0.983 vs 0.980). It is optimised for exact class hits, while regression is optimised for distance between grades, which is what QWK rewards. Classification also overfits sooner: train QWK reaches 0.944, val QWK peaks at epoch 5 and val loss rises after epoch 4.

**E5: cosine and dropout 0.3 are kept.** A constant LR gave 0.906 vs 0.917 for cosine. Its train/val gap widens after epoch 6 (train QWK 0.934, val falling to 0.892), so without the decay the model keeps fitting noise. Dropout 0.0 gave 0.906 vs 0.917 for dropout 0.3, with a noisier validation curve and the lowest val accuracy (0.765).

**Honest caveat.** Every E4/E5 difference is about 0.01 QWK from a single run on 548 validation images, which is the same size as run-to-run noise. The conclusion is "no evidence that the alternatives help", not "proven better". The portfolio version will repeat key runs over 3 seeds with bootstrap CIs.

**Final model.** The best validation configuration is the e2_efficientnet_b3 setup. It is retrained once on train+val (3,115 images) for 8 epochs, the best epoch on validation, so no validation set is needed for early stopping. It uses default thresholds, because tuned thresholds did not improve the cross-fitted QWK. Test (547 images) is evaluated exactly once.

## Phase 6–7: final model, test evaluation and Grad-CAM

**One training run, one test evaluation.** The final model was trained on train+val (3,115 images) for exactly 8 epochs, the best epoch of the selected configuration on validation. Without a validation set there is nothing to early-stop on, so the epoch count had to be fixed in advance. The test split was predicted once, after training finished, and no setting was changed afterwards. The test QWK (0.896) is 0.021 below validation (0.917). That is the expected selection optimism, because validation was used to pick the best of 9 runs.

**Grad-CAM target layer.** For EfficientNet-B3 the target is `conv_head`, the last convolution before pooling, at 12×12 resolution for a 384 px input. Earlier layers give sharper maps but explain less of the final decision. For regression the target is the single output, so a red region means "pushes the predicted grade up". The heatmap is masked to the retina to keep the black padding out of the figure. The examples are 1 correct and 1 incorrect test case per grade, drawn at random with a fixed seed, not hand-picked.

**Grad-CAM reading.** Grades 1–3 mostly highlight lesion areas. For grade 4, and for the Severe→Proliferative error, the heat often follows the retina border. That pattern fits the camera/border shortcut found in Phase 1, so it is reported as a limitation, not as evidence of lesion-based grading.

**Figure fix without touching the test set.** The first grid had its title overlapping the top row. It was redrawn by a separate CPU kernel (`phase7_gradcam`) from the saved `best.pt` and the saved `preds_test.csv`, with no retraining and no new predictions used for any decision.

**Report generation.** `tools/build_report.js` builds the Word report and `report.md` from one content definition. Every table is read from `results/` at build time, so the report cannot drift from the actual results. The Word file uses black text and white tables with thin black borders, as requested.
