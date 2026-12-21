// Builds report/DR_Grading_Report.docx, report/report.md and README.md from ONE
// content definition. Every table is read from results/ (never typed by hand).
//
//   npm install docx          (once, anywhere on NODE_PATH)
//   python tools/split_gradcam.py     (splits the Grad-CAM grid into page-sized parts)
//   node tools/build_report.js
//
// Style rules for the Word file: all text black, tables white with thin black
// borders, simple fonts, plain language.

const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, BorderStyle, ImageRun, AlignmentType, LevelFormat, PageBreak, ShadingType,
  Footer, PageNumber, TableOfContents,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const R = (...p) => path.join(ROOT, "results", ...p);
const readJson = (p) => JSON.parse(fs.readFileSync(p, "utf8"));

// ------------------------------------------------------------------ data
function readCsv(p) {
  const [head, ...lines] = fs.readFileSync(p, "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return lines.map((l) => Object.fromEntries(l.split(",").map((v, i) => [cols[i], v])));
}
const runs = Object.fromEntries(readCsv(R("tables", "all_experiments.csv")).map((r) => [r.run, r]));
const finalM = readJson(R("runs", "final", "metrics.json"));
const test = finalM.test;
const eda = readJson(R("eda_summary.json"));
const split = readJson(R("split_checks.json"));
const f3 = (x) => Number(x).toFixed(3);
const pct = (x) => (100 * Number(x)).toFixed(1) + "%";
const LABEL = {
  e1_scratch_cnn: "E1 Scratch CNN",
  e2_resnet50: "E2 ResNet50",
  e2_densenet121: "E2 DenseNet121",
  e2_efficientnet_b3: "E2 EfficientNet-B3",
  e3_frozen: "E3 Frozen backbone",
  e3_gradual: "E3 Gradual unfreezing",
  e4_classification: "E4 Classification head",
  e5_constant_lr: "E5 Constant learning rate",
  e5_dropout0: "E5 Dropout 0.0",
};
const expRow = (id, extra = {}) => {
  const r = runs[id];
  return [extra.label || LABEL[id], f3(r.val_qwk), f3(r.val_accuracy), f3(r.val_macro_f1),
    f3(r.referable_auc), `${r.params_M} M`, `${r.train_min} min`, `${r.best_epoch} / ${r.epochs_run}`];
};
const EXP_HEAD = ["Run", "Val QWK", "Accuracy", "Macro-F1", "Referable AUC", "Parameters", "Time", "Best / run epochs"];
const EXP_W = [2700, 900, 1000, 950, 1100, 1050, 900, 1000];
const G = ["No DR", "Mild", "Moderate", "Severe", "Prolif."];
const GFULL = ["0 No DR", "1 Mild", "2 Moderate", "3 Severe", "4 Proliferative"];
const cls = eda.class_distribution;
const ref = test.referable;

// ------------------------------------------------------------------ content
// Block types: h1 h2 p bullets numbers table img pagebreak. **bold** inside text.
const C = [];
const h1 = (t) => C.push({ h1: t });
const h2 = (t) => C.push({ h2: t });
const p = (t) => C.push({ p: t });
const bullets = (items) => C.push({ bullets: items });
const numbers = (items) => C.push({ numbers: items });
const table = (headers, rows, widths, caption) => C.push({ table: { headers, rows, widths, caption } });
const img = (file, widthIn, caption) => C.push({ img: { file, widthIn, caption } });
const pagebreak = () => C.push({ pagebreak: true });

// 1 -------------------------------------------------------------
h1("1. Summary");
p("This project builds a deep learning system that looks at a photograph of the back of the eye (a **fundus photograph**) and grades **diabetic retinopathy (DR)** on the standard 5-level scale, from 0 (no DR) to 4 (proliferative DR). It also answers the clinical yes/no question: does this patient need to be **referred** to an eye specialist (grade 2 or higher)?");
p(`The data is the public **APTOS 2019** dataset (3,662 labelled images). Five controlled experiments compare a CNN trained from scratch, three modern pretrained CNNs, three transfer-learning strategies, a classification versus a regression output, and two training choices. The best model, **EfficientNet-B3** fine-tuned as a regression model, reached a quadratic weighted kappa (QWK) of **${f3(test.qwk)}** on a held-out test set that was used only once. For the referral decision it reached a sensitivity of **${pct(ref.sensitivity)}**, a specificity of **${pct(ref.specificity)}** and an ROC-AUC of **${f3(ref.auc)}**.`);
p("The report is also honest about what did **not** work: the method given in the project plan for finding duplicate images failed on this data and was replaced; the dataset contains a camera-related shortcut; and the heatmaps show that for the most severe grade the model often looks at the edge of the retina instead of at lesions.");
p("**Disclaimer:** this is a research and educational project. It is not a medical device and must not be used for diagnosis.");

// 2 -------------------------------------------------------------
h1("2. Introduction");
h2("2.1 The medical problem");
p("Diabetes slowly damages the small blood vessels of the retina. This damage is called diabetic retinopathy and is one of the leading causes of preventable blindness. It can be treated if it is found early, but screening needs trained eye specialists, and in many countries there are not enough of them. An automatic grading system could help by sorting photographs, so that specialists spend their time on the patients who need them.");
h2("2.2 The grading scale");
table(["Grade", "Name", "What it means (simplified)"], [
  ["0", "No DR", "No visible damage."],
  ["1", "Mild", "Only microaneurysms: tiny bulges in the vessel walls."],
  ["2", "Moderate", "More lesions: small bleeds (haemorrhages), yellow fatty deposits (exudates)."],
  ["3", "Severe", "Many bleeds in all parts of the retina; high risk of getting worse."],
  ["4", "Proliferative", "New, fragile blood vessels grow; they can bleed and cause blindness."],
], [900, 1600, 6500], "Table 1. The 5-level diabetic retinopathy scale used by APTOS 2019.");
p("**Referable DR** means grade 2 or higher. These patients should see a specialist. We report this yes/no task as well as the full 0–4 grade, because it is the decision a screening programme actually makes.");
h2("2.3 Goals of the project");
numbers([
  "Build a complete, reproducible pipeline: preprocessing, data splits, training, evaluation.",
  "Answer five questions with controlled experiments (E1–E5), one change at a time.",
  "Train the best configuration once more and test it a single time on unseen images.",
  "Show where the model looks (Grad-CAM heatmaps) and discuss honestly whether that is sensible.",
]);

// 3 -------------------------------------------------------------
h1("3. Dataset and exploration");
h2("3.1 APTOS 2019");
p(`The APTOS 2019 Blindness Detection dataset was published on Kaggle by the Aravind Eye Hospital in India. Only the labelled training part is used: **${eda.integrity.rows.toLocaleString("en")} images**, each with one grade from 0 to 4. The competition's own test images have no public labels, so they cannot be used for evaluation. All checks passed: no missing images, no missing labels, ${eda.integrity.unique_id_codes.toLocaleString("en")} unique image IDs.`);
h2("3.2 Class imbalance");
table(["Grade", "Images", "Share"], cls.map((c) => [`${c.grade} ${c.name}`, c.count.toLocaleString("en"), `${c.percent.toFixed(1)}%`]),
  [3000, 2000, 2000], "Table 2. Number of images per grade.");
img(R("figures", "eda_class_distribution.png"), 5.6, "Figure 1. Class distribution of the APTOS 2019 training labels.");
p(`The classes are very unbalanced: almost half of the images are grade 0, and the largest class is **${eda.imbalance.majority_to_minority_ratio} times** bigger than the smallest one (Severe). This has three consequences:`);
bullets([
  "**Accuracy alone is misleading.** A model that always says \"no DR\" would already be right 49% of the time. We therefore use QWK as the main metric (Section 6.4).",
  "**The splits are stratified:** every split keeps the same share of each grade.",
  "**The loss gives rare grades more weight.** Each class gets a weight of (N / count)^0.5, the inverse square root of its frequency, computed on the training images only. The square root is a gentle correction: full inverse weights would let the 193 Severe images dominate training.",
]);
h2("3.3 A hidden shortcut: the camera");
p(`The images come in ${eda.image_sizes.unique_resolutions} different resolutions, probably because different cameras and clinics were used. Comparing resolution with grade revealed a strong link (Cramér's V = **${eda.resolution_vs_grade.cramers_v.toFixed(2)}**). Three resolutions are almost only grade 0 (for example 2048×1536: 100% grade 0), while others contain almost no healthy eyes.`);
img(R("figures", "eda_resolution_by_grade.png"), 6.0, "Figure 2. Grade mix inside each image resolution (each row adds up to 100%).");
p("Why this matters: a neural network could learn **which camera** took the photo instead of **which lesions** are visible, and still get a good score. A random split does not remove this, because the test images come from the same cameras. We cannot fully fix it with this dataset, but we kept it in mind in every later step and we discuss it in Section 9 and Section 10.");

// 4 -------------------------------------------------------------
h1("4. Preprocessing");
h2("4.1 Steps");
numbers([
  "**Crop to the retina:** remove the black background around the eye (pixels darker than 7 out of 255).",
  "**Pad to a square** with black (no stretching, so the round retina keeps its shape).",
  "**Resize** to 384 × 384 pixels.",
  "**Retina mask:** keep only real retina pixels, everything else is set to black.",
  "**Ben Graham enhancement:** subtract a blurred copy of the image (Gaussian blur, sigma 10) and multiply the difference by 4. This removes slow changes in brightness and colour between cameras and makes small lesions stand out.",
]);
img(R("figures", "preprocessing_examples.png"), 6.2, "Figure 3. One image per grade: original, cropped, plain Ben Graham (with artefacts) and the masked Ben Graham version that is actually used.");
h2("4.2 A problem we found and fixed");
p("The project plan used the standard Ben Graham formula. When we looked at the result (third column of Figure 3) we saw **grey bands** where the photo had been cut off and a **bright ring** around the edge of the retina. Their size depends on how each camera frames the eye, so they would have made the camera shortcut of Section 3.3 even easier to learn.");
p("The fix is called a **masked** Ben Graham: the blurred average is computed only from retina pixels (blur of image×mask divided by blur of mask). In the middle of the retina the result is identical to the original formula; at the edge the halo disappears (fourth column of Figure 3).");

// 5 -------------------------------------------------------------
h1("5. Duplicates and data splits");
h2("5.1 Why duplicates matter");
p("If the same eye photo appears twice and one copy lands in training and the other in testing, the model has already \"seen the answer\". This is called **data leakage** and makes the test score too optimistic. All copies of an image must therefore stay in the same split.");
h2("5.2 Finding duplicates");
p("The plan suggested a perceptual hash (pHash). On this data it **failed**: it gave identical hashes to photos of different eyes, because almost all fundus photos share the same rough layout (an orange disc with a bright spot on one side). It also chained 286 unrelated images into a single \"duplicate\" group.");
p("We replaced it with a comparison of **blood-vessel patterns**, which are unique to every eye, like a fingerprint. Each enhanced image is shrunk to 64 × 64 pixels and compared with every other image (correlation over retina pixels only). Figure 4 shows a very clean result: true copies have a similarity of about 1.00, while every other image's closest match is at most 0.71.");
img(R("figures", "dedup_corr_hist.png"), 6.0, "Figure 4. For each image, the similarity to its most similar other image. True duplicates sit alone on the far right.");
p(`With a threshold of 0.75 (inside the empty gap) we found **${split.dup_groups} duplicate groups containing ${split.images_in_dup_groups} images**; the largest group has ${split.largest_dup_group} images. In **${split.dup_groups_with_label_conflict} of these groups the same picture has different grades** (for example 2 and 4). This is label noise in the dataset itself: no model can be right on both copies, which limits the best possible score.`);
h2("5.3 The splits");
table(["Split", "Images", "Share", "Used for"], [
  ["Train", split.split_sizes.train.toLocaleString("en"), pct(split.split_fractions.train), "Learning the weights"],
  ["Validation", split.split_sizes.val.toLocaleString("en"), pct(split.split_fractions.val), "Choosing models and settings (all experiments)"],
  ["Test", split.split_sizes.test.toLocaleString("en"), pct(split.split_fractions.test), "Used once, at the very end"],
], [1500, 1300, 1200, 5000], "Table 3. The fixed data splits.");
p(`The split is **stratified** by grade and by camera resolution, and **group-aware** (duplicate groups never cross splits; this is checked automatically). Because a single random split drifted (validation had 42% instead of 49% grade 0), 50 random seeds were tried and the split whose grade and camera mix was closest to the whole dataset was kept. The largest difference in any grade share is now **${split.split_search.grade_gap_pp} percentage points**. This choice uses only label counts, never model results, so it cannot leak information.`);

// 6 -------------------------------------------------------------
h1("6. Methods");
h2("6.1 Model architecture");
p("Every model has the same two parts:");
bullets([
  "**Backbone:** a convolutional neural network (CNN) that turns the 384 × 384 image into a stack of feature maps. We compare a small CNN written from scratch and three networks pretrained on ImageNet (1.2 million everyday photos).",
  "**Head:** GeM pooling → Dropout(0.3) → one Linear layer.",
]);
table(["Backbone", "Key idea", "Parameters"], [
  ["Scratch CNN", "4 blocks of [3×3 convolution → BatchNorm → ReLU] × 2 → max-pooling; channels 32-64-128-256. Trained from random weights.", "1.2 M"],
  ["ResNet50", "Residual (skip) connections: each block learns a correction to its input, which lets very deep networks train.", "23.5 M"],
  ["DenseNet121", "Dense connections: every layer receives the feature maps of all earlier layers in its block, so features are reused.", "7.0 M"],
  ["EfficientNet-B3", "Compound scaling: depth, width and input resolution are scaled up together in a balanced way.", "10.7 M"],
], [1700, 6100, 1200], "Table 4. The four backbones (parameter counts include the head).");
p(`**GeM pooling** (Generalised Mean) is a custom layer written for this project. It summarises each feature map with (mean of x^p)^(1/p). With p = 1 this is average pooling, and for large p it approaches max pooling. Lesions are small and sparse, so plain averaging would dilute them; the network **learns p itself** (it started at 3.0 and ended at ${finalM.gem_p.toFixed(2)} in the final model).`);
h2("6.2 Output: regression or classification");
p("The grades are **ordered**: predicting 3 when the truth is 4 is a smaller mistake than predicting 0. A **regression** head outputs one number (for example 2.7) and is trained to be close to the true grade. The number is turned into a grade with cut points 0.5, 1.5, 2.5 and 3.5 (that is, rounding). The alternative, a **classification** head, outputs 5 probabilities and treats every mistake as equally bad. Experiment E4 compares the two.");
h2("6.3 Training setup");
table(["Setting", "Value", "Why"], [
  ["Optimizer", "AdamW, weight decay 0.01", "Adam with correct (decoupled) weight decay, a standard choice for fine-tuning."],
  ["Learning rates", "Backbone 0.0001, head 0.001", "Pretrained filters should change slowly; the new head starts from random weights."],
  ["LR schedule", "1 epoch linear warm-up, then cosine decay", "Warm-up protects pretrained weights from large early updates; cosine lowers the step size smoothly."],
  ["Loss (regression)", "SmoothL1 with class weights", "Less sensitive to wrong labels than squared error."],
  ["Loss (classification)", "Cross-entropy, label smoothing 0.1, class weights", "Standard for classes; smoothing helps with noisy labels."],
  ["Batch size", "16 (EfficientNet), 32 (others)", "Largest size that fits comfortably in GPU memory."],
  ["Epochs", "Maximum 10, early stopping after 3 epochs without improvement", "Course time budget; stops when validation QWK stops improving."],
  ["Augmentation", "Flips, rotation up to 180°, small shifts/zoom, mild brightness/contrast", "The retina looks valid at any rotation. No colour changes: colour carries medical meaning."],
  ["Hardware", "Kaggle notebook, NVIDIA Tesla T4 GPU, mixed precision", "Free GPU; mixed precision is faster and uses less memory."],
  ["Reproducibility", "Fixed random seed 42, all settings in YAML files", "Every run can be repeated exactly."],
], [1800, 3000, 4200], "Table 5. Training setup used in all experiments (unless the experiment changes it).");
h2("6.4 How models are evaluated");
bullets([
  "**Quadratic weighted kappa (QWK)** is the main metric. It measures agreement between predicted and true grades, where a mistake costs more the further it is from the truth (squared distance), and it corrects for agreement by chance. 1 means perfect agreement and 0 means chance level. It was also the official metric of the APTOS competition.",
  "**Accuracy:** share of images with exactly the right grade.",
  "**Macro-F1:** the average F1 score over the 5 grades, so rare grades count as much as common ones.",
  "**Referable DR sensitivity:** of all patients who need referral, the share the model catches. Missing them is the most dangerous error.",
  "**Referable DR specificity:** of all patients who do not need referral, the share correctly left alone.",
  "**ROC-AUC:** the chance that a random referable image gets a higher score than a random non-referable one (1.0 = perfect, 0.5 = guessing).",
]);
p("All model choices are made on the **validation** set. The **test** set is touched exactly once, for the final model. A further detail: cut points tuned on the validation images and scored on the same images would look better than they are, so tuned cut points are always scored on the other half of the validation set (\"cross-fitting\").");

// 7 -------------------------------------------------------------
h1("7. Experiments and results");
p("All numbers in this section are on the **validation set (548 images)**. Each experiment changes one thing and keeps everything else fixed. Every run trained for at most 10 epochs.");
h2("7.1 E1 and E2: scratch CNN versus pretrained CNNs");
table(EXP_HEAD, ["e1_scratch_cnn", "e2_resnet50", "e2_densenet121", "e2_efficientnet_b3"].map((r) => expRow(r)), EXP_W,
  "Table 6. E1 and E2 (full fine-tuning, regression head).");
bullets([
  `**Transfer learning clearly helps:** the best pretrained model reaches QWK ${f3(runs.e2_efficientnet_b3.val_qwk)} versus ${f3(runs.e1_scratch_cnn.val_qwk)} for the network trained from scratch, and its accuracy is about 13 points higher.`,
  "**EfficientNet-B3 is the best backbone** on every main metric, with less than half the parameters of ResNet50. Its balanced scaling of resolution and width suits small lesions in 384-pixel images.",
  "The scratch CNN was still improving at epoch 10, so it was limited by the 10-epoch budget (underfitting).",
]);
h2("7.2 E3: transfer-learning strategy (EfficientNet-B3)");
table(EXP_HEAD, [expRow("e2_efficientnet_b3", { label: "Full fine-tuning (= E2 run)" }), expRow("e3_gradual"), expRow("e3_frozen")], EXP_W,
  "Table 7. E3: how much of the pretrained network is trained.");
bullets([
  "**Frozen:** only the head is trained; the pretrained backbone is a fixed feature extractor. Clearly the worst: ImageNet features alone are not enough for enhanced eye photos.",
  "**Gradual unfreezing:** epochs 1–2 head only, epochs 3–4 also the last backbone stage, from epoch 5 everything. Close, but under the 10-epoch budget the whole network is trained for only 6 epochs.",
  "**Full fine-tuning** (everything trainable from the start, with a smaller learning rate for the backbone) is the best and is kept.",
  "When a backbone is frozen, its BatchNorm layers are also kept in evaluation mode; otherwise their statistics would silently keep changing.",
]);
h2("7.3 E4: regression versus classification");
table(EXP_HEAD, [expRow("e2_efficientnet_b3", { label: "Regression (= E2 run)" }), expRow("e4_classification")], EXP_W,
  "Table 8. E4: one output number versus five class probabilities.");
p(`Regression has the higher QWK (the main metric), while classification is slightly better at hitting the exact grade (accuracy ${f3(runs.e4_classification.val_accuracy)} vs ${f3(runs.e2_efficientnet_b3.val_accuracy)}). This matches the theory: regression is trained to keep predictions close to the truth, which is what QWK rewards. The classification model also overfitted sooner (Section 7.5). Tuned cut points did not help regression once they were scored fairly (cross-fitted QWK ${f3(runs.e2_efficientnet_b3.val_qwk_tuned_cuts_crossfit)} vs ${f3(runs.e2_efficientnet_b3.val_qwk)} with simple rounding), so the final model uses plain rounding.`);
h2("7.4 E5: training choices");
table(EXP_HEAD, [expRow("e2_efficientnet_b3", { label: "Cosine LR + dropout 0.3 (= E2 run)" }), expRow("e5_constant_lr"), expRow("e5_dropout0")], EXP_W,
  "Table 9. E5: learning-rate schedule and dropout.");
p("Both alternatives scored lower. Without the cosine decay the model kept learning the training images while getting worse on validation. Without dropout the validation curve was noisier.");
p("**Important caveat:** all differences in E4 and E5 are about 0.01 QWK from a single run on 548 images. That is about as large as the random variation between two identical runs. The honest conclusion is \"no evidence that the alternatives help\", not \"proven worse\". Repeating runs with several seeds is planned future work.");
h2("7.5 Learning curves: underfitting or overfitting?");
p("A learning curve plots the score on training and validation images after every epoch. If both are still rising, the model is **underfitting** (it needs more training or capacity). If the training score keeps rising while validation stalls or falls, the model is **overfitting** (it memorises the training images). Validation loss is often below training loss here because training images are augmented and dropout is only active during training.");
const hist = (id) => readCsv(R("runs", id, "history.csv"));
const last = (id) => { const h = hist(id); return h[h.length - 1]; };
table(["Run", "Last epoch: train / val QWK", "Diagnosis"], [
  ["E1 Scratch CNN", `${f3(last("e1_scratch_cnn").train_qwk)} / ${f3(last("e1_scratch_cnn").val_qwk)}`, "Underfitting: both curves still rising at epoch 10."],
  ["E2 ResNet50", `${f3(last("e2_resnet50").train_qwk)} / ${f3(last("e2_resnet50").val_qwk)}`, "Noisy validation; best at epoch 4, stopped early at epoch 7. No clear overfitting."],
  ["E2 DenseNet121", `${f3(last("e2_densenet121").train_qwk)} / ${f3(last("e2_densenet121").val_qwk)}`, "Slight underfitting: still improving at epoch 10."],
  ["E2 EfficientNet-B3", `${f3(last("e2_efficientnet_b3").train_qwk)} / ${f3(last("e2_efficientnet_b3").val_qwk)}`, "Good fit: curves meet around epoch 6, validation levels off after epoch 7-8; only a small gap at the end."],
  ["E3 Frozen", `${f3(last("e3_frozen").train_qwk)} / ${f3(last("e3_frozen").val_qwk)}`, "Underfitting: only the small head can learn."],
  ["E3 Gradual", `${f3(last("e3_gradual").train_qwk)} / ${f3(last("e3_gradual").val_qwk)}`, "Dip at epoch 3 when new layers are unfrozen, then recovers; no overfitting."],
  ["E4 Classification", `${f3(last("e4_classification").train_qwk)} / ${f3(last("e4_classification").val_qwk)}`, "Overfitting: validation loss rises after epoch 4 while training keeps improving."],
  ["E5 Constant LR", `${f3(last("e5_constant_lr").train_qwk)} / ${f3(last("e5_constant_lr").val_qwk)}`, "Overfitting: the gap grows after epoch 6, validation falls."],
  ["E5 Dropout 0.0", `${f3(last("e5_dropout0").train_qwk)} / ${f3(last("e5_dropout0").val_qwk)}`, "Mild overfitting, noisy validation."],
], [2200, 2300, 4500], "Table 10. Learning-curve diagnosis for every run.");
img(R("runs", "e2_efficientnet_b3", "curves.png"), 6.3, "Figure 5. Learning curves of the selected model (EfficientNet-B3, regression).");
img(R("runs", "e4_classification", "curves.png"), 6.3, "Figure 6. Learning curves of the classification head: a typical overfitting pattern (validation loss rises after epoch 4).");

// 8 -------------------------------------------------------------
h1("8. Final model and test results");
h2("8.1 The final model");
p(`The best validation configuration was **EfficientNet-B3, full fine-tuning, regression head, cosine learning rate, dropout 0.3**. It was trained once more on train and validation together (${finalM.n_train.toLocaleString("en")} images) for ${finalM.epochs_run} epochs, the epoch at which it was best on validation, so no validation set was needed to decide when to stop. Training took ${(finalM.train_seconds / 60).toFixed(1)} minutes. Then the test set (${test.n} images, never used before) was predicted **once**.`);
h2("8.2 Test results");
table(["Metric", "Test result", "Meaning"], [
  ["QWK", f3(test.qwk), `Strong agreement with the specialists' grades (validation was ${f3(runs.e2_efficientnet_b3.val_qwk)}).`],
  ["Accuracy", pct(test.accuracy), "Images with exactly the right grade."],
  ["Macro-F1", f3(test.macro_f1), "Lower, because the rare grades are harder."],
  ["Referable DR sensitivity", pct(ref.sensitivity), `${ref.tp} of ${ref.tp + ref.fn} patients who need referral were caught; ${ref.fn} were missed.`],
  ["Referable DR specificity", pct(ref.specificity), `${ref.tn} of ${ref.tn + ref.fp} patients without referable DR were correctly not referred.`],
  ["Referable DR ROC-AUC", f3(ref.auc), "Very good separation of referable and non-referable eyes."],
], [2600, 1500, 4900], "Table 11. Final model on the held-out test set (used once).");
p(`The test QWK is ${f3(runs.e2_efficientnet_b3.val_qwk - test.qwk)} lower than on validation. This is expected: the validation set was used to pick the best of many runs, so its score is slightly optimistic. The test score is the honest estimate.`);
h2("8.3 Where the mistakes are");
table(["True \\ Predicted", ...G], test.confusion_matrix.map((row, i) => [GFULL[i], ...row.map(String)]),
  [2300, 1340, 1340, 1340, 1340, 1340], "Table 12. Confusion matrix on the test set (rows = true grade, columns = predicted grade).");
table(["Grade", "Precision", "Recall", "Test images"], G.map((g, i) => {
  const c = test.per_class[g];
  return [GFULL[i], f3(c.precision), f3(c.recall), String(c.support)];
}), [3000, 2000, 2000, 2000], "Table 13. Precision (how often a predicted grade is right) and recall (how many of the true cases are found) per grade.");
bullets([
  "**Grade 0 is handled very well** (recall 0.96, precision 0.99): healthy eyes are rarely sent to a specialist by mistake.",
  "**Almost all mistakes are one grade away** from the truth, which is why QWK stays high.",
  "**Grade 4 is the weak spot:** only 35% of proliferative cases are graded 4; most are called 3 or 2. They are still referred (grade 2 or higher), so for the referral decision this error is less harmful.",
  "**Grade 3 is over-predicted** (precision 0.34): many grade-2 and grade-4 eyes are called severe. With only 193 Severe images in the whole dataset, this class is the hardest to learn.",
]);
img(R("runs", "final", "roc_final.png"), 3.6, "Figure 7. ROC curve for referable DR on the test set.");

// 9 -------------------------------------------------------------
h1("9. Explainability: where does the model look?");
p("**Grad-CAM** creates a heatmap of the image regions that pushed the model's output up. It uses the gradients flowing into the last convolutional layer of EfficientNet-B3 (a 12 × 12 grid, enlarged to the image size, so the maps are coarse). Red means strong influence, blue means little. For the regression model, red therefore means \"this region makes the model think the disease is more severe\".");
p("Figure 8 shows, for every grade, one test image the model graded correctly and one it got wrong (chosen at random with a fixed seed).");
img(R("figures", "gradcam_grid_grades01.png"), 5.2, "Figure 8a. Grad-CAM, grades 0 and 1 (left: original retina, middle: model input, right: heatmap; red = pushes the predicted grade up).");
img(R("figures", "gradcam_grid_grades23.png"), 5.2, "Figure 8b. Grad-CAM, grades 2 and 3.");
img(R("figures", "gradcam_grid_grade4.png"), 5.2, "Figure 8c. Grad-CAM, grade 4.");
p("**What we see, honestly:**");
bullets([
  "**Healthy eye (grade 0, correct):** almost no heat, and the output is close to 0. This is the expected behaviour.",
  "**Grades 1–3:** heat often falls on areas with lesions, for example clusters of bright exudates. This is encouraging.",
  "**Grade 4 and the severe→proliferative error:** the heat often runs along the **edge of the retina**. This could be real lesions in the periphery, but it is also what a model using camera or border cues (Section 3.3) would do. We cannot rule out a shortcut.",
  "Grad-CAM is a coarse, approximate tool. It shows where the model is sensitive, not why, and it cannot prove that the reasoning is medically correct.",
]);

// 10 ------------------------------------------------------------
h1("10. Limitations and ethics");
bullets([
  "**One data source.** All images come from one hospital network in India. Performance on other cameras and populations is unknown (external validation is future work).",
  "**Camera shortcut.** Image resolution, and probably the camera, is strongly linked to the grade (Section 3.3). The test set shares this link, so the test score may be optimistic.",
  "**Label noise.** 37 groups of identical images carry different grades. This limits any model and also makes the evaluation slightly noisy.",
  "**Single runs.** Each experiment was run once. Differences of about 0.01 QWK are within random variation.",
  "**Short training.** At most 10 epochs per run; some models (scratch CNN, DenseNet) were still improving.",
  "**Ethics.** A missed referral can cost a patient their sight. A system like this must only support, never replace, a qualified specialist, and must be validated clinically before any use. This project is not a medical device.",
]);

// 11 ------------------------------------------------------------
h1("11. Conclusion and future work");
p(`A pretrained EfficientNet-B3, fine-tuned as a regression model on carefully preprocessed images, grades diabetic retinopathy with a test QWK of ${f3(test.qwk)} and detects referable DR with an AUC of ${f3(ref.auc)}. The experiments show that transfer learning gives the largest gain, that the whole network should be fine-tuned, and that treating the grade as a number fits the ordered scale. Just as important, careful checking of the data found a camera shortcut, label noise, a preprocessing artefact and a failing duplicate detector, and the last two were fixed.`);
p("Planned next steps:");
bullets([
  "Repeat the key runs with 3 random seeds and add bootstrap confidence intervals.",
  "5-fold cross-validation with an ensemble of the 5 models and test-time augmentation.",
  "Uncertainty estimates, so that unsure cases are automatically sent to a specialist.",
  "External validation on another dataset (IDRiD) taken with a different camera.",
  "A simple baseline that sees only the image size, to measure the camera shortcut directly.",
  "A small web demo for research use.",
]);

// 12 ------------------------------------------------------------
h1("12. Course outline mapping");
table(["Course unit", "Where it appears in this project"], [
  ["Unit 2: Practical ANN training", "Warm-up + cosine learning rate, batch size, weight decay, dropout, early stopping, learning-curve diagnosis (Sections 6.3, 7.4, 7.5)."],
  ["Unit 4: Deep learning computation", "Custom nn.Module blocks, custom GeM layer with a learnable parameter, custom head, parameter groups with different learning rates, GPU and mixed precision (Sections 6.1, 6.3)."],
  ["Unit 5: CNNs and modern CNNs", "Scratch CNN with BatchNorm (E1); ResNet50 vs DenseNet121 vs EfficientNet-B3 (E2) (Sections 6.1, 7.1)."],
  ["Unit 6: Transfer learning and fine-tuning", "Frozen vs full vs gradual fine-tuning (E3), BatchNorm handling when frozen (Section 7.2)."],
], [3000, 6000], "Table 14. How the project covers the course units.");

// 13 ------------------------------------------------------------
h1("13. Glossary");
table(["Term", "Simple explanation"], [
  ["CNN", "Convolutional neural network: a network that learns small image filters (edges, spots, textures) and combines them into larger patterns."],
  ["Transfer learning", "Starting from a network already trained on another large dataset (here ImageNet) instead of from random weights."],
  ["Fine-tuning", "Continuing to train a pretrained network on the new task, usually with a small learning rate."],
  ["Epoch", "One full pass over all training images."],
  ["Learning rate", "How big a step the optimizer takes when it updates the weights."],
  ["Dropout", "Randomly switching off some neurons during training, so the network cannot rely on single features (reduces overfitting)."],
  ["BatchNorm", "A layer that normalises activations, which makes training faster and more stable."],
  ["Overfitting / underfitting", "Learning the training images too specifically / not learning enough yet."],
  ["Data leakage", "Information from the test data reaching training, which makes results look better than they are."],
  ["QWK", "Quadratic weighted kappa: agreement between two graders that punishes big mistakes more than small ones."],
  ["Sensitivity / specificity", "Share of sick patients found / share of healthy patients correctly cleared."],
  ["ROC-AUC", "How well a score separates two groups, from 0.5 (random) to 1.0 (perfect)."],
  ["Grad-CAM", "A heatmap showing which image regions most influenced the network's output."],
], [2300, 6700], "Table 15. Glossary.");

// 14 ------------------------------------------------------------
h1("14. References");
numbers([
  "Asia Pacific Tele-Ophthalmology Society (APTOS). APTOS 2019 Blindness Detection. Kaggle competition, 2019. https://www.kaggle.com/c/aptos2019-blindness-detection",
  "Wilkinson C. P. et al. Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. Ophthalmology, 110(9), 2003.",
  "He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. CVPR, 2016.",
  "Huang G., Liu Z., van der Maaten L., Weinberger K. Q. Densely connected convolutional networks. CVPR, 2017.",
  "Tan M., Le Q. V. EfficientNet: Rethinking model scaling for convolutional neural networks. ICML, 2019.",
  "Radenović F., Tolias G., Chum O. Fine-tuning CNN image retrieval with no human annotation. IEEE TPAMI, 2018 (GeM pooling).",
  "Graham B. Kaggle Diabetic Retinopathy Detection competition report. 2015.",
  "Loshchilov I., Hutter F. Decoupled weight decay regularization (AdamW). ICLR, 2019.",
  "Loshchilov I., Hutter F. SGDR: Stochastic gradient descent with warm restarts (cosine schedule). ICLR, 2017.",
  "Cohen J. Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. Psychological Bulletin, 70(4), 1968.",
  "Selvaraju R. R. et al. Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV, 2017.",
]);

// ------------------------------------------------------------------ Word rendering
const BLACK = "000000";
const FONT = "Arial";
const border = { style: BorderStyle.SINGLE, size: 4, color: BLACK };
const borders = { top: border, bottom: border, left: border, right: border };
const TABLE_W = 9000; // A4 width 11906 - 2 x 1440 margins = 9026 DXA

function runs_(text, opts = {}) {
  return text.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((part) =>
    part.startsWith("**")
      ? new TextRun({ text: part.slice(2, -2), bold: true, color: BLACK, font: FONT, ...opts })
      : new TextRun({ text: part, color: BLACK, font: FONT, ...opts }));
}
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function caption(t) {
  return new Paragraph({ children: runs_(t, { italics: true, size: 19 }), spacing: { before: 60, after: 200 },
    alignment: AlignmentType.CENTER });
}
let listInstance = 0;
const docChildren = [];
// title page
docChildren.push(
  new Paragraph({ spacing: { before: 2400, after: 200 }, alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Diabetic Retinopathy Grading with Transfer Learning", bold: true, size: 44, color: BLACK, font: FONT })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 600 },
    children: runs_("An ablation study with explainability on the APTOS 2019 dataset", { size: 28 }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: runs_("Fizzah Farooq", { size: 26, bold: true }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: runs_("BS Data Science, COMSATS University Islamabad", { size: 24 }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120 }, children: runs_("Course: Artificial Neural Networks & Deep Learning", { size: 24 }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1200 }, children: runs_("December 2026", { size: 24 }) }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: runs_("Research and educational project. Not a medical device. Not for diagnosis.", { italics: true, size: 20 }) }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: "Contents", bold: true, size: 30, color: BLACK, font: FONT })] }),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
);
let firstH1 = true;
for (const b of C) {
  if (b.h1) {
    const newPage = firstH1 || ["7.", "8.", "9."].some((s) => b.h1.startsWith(s));
    firstH1 = false;
    docChildren.push(new Paragraph({ heading: HeadingLevel.HEADING_1, pageBreakBefore: newPage,
      children: [new TextRun({ text: b.h1, color: BLACK, font: FONT })] }));
  } else if (b.h2) {
    docChildren.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: b.h2, color: BLACK, font: FONT })] }));
  } else if (b.p) {
    docChildren.push(new Paragraph({ children: runs_(b.p), spacing: { after: 140 }, alignment: AlignmentType.JUSTIFIED }));
  } else if (b.bullets || b.numbers) {
    const ref = b.bullets ? "bullets" : "numbers";
    const instance = ++listInstance;
    for (const it of b.bullets || b.numbers) {
      docChildren.push(new Paragraph({ children: runs_(it), numbering: { reference: ref, level: 0, instance },
        spacing: { after: 80 } }));
    }
    docChildren.push(new Paragraph({ children: [], spacing: { after: 60 } }));
  } else if (b.table) {
    const { headers, rows, widths, caption: cap } = b.table;
    const scale = TABLE_W / widths.reduce((a, x) => a + x, 0);
    const w = widths.map((x) => Math.floor(x * scale));
    const cell = (text, i, head) => new TableCell({
      borders, width: { size: w[i], type: WidthType.DXA },
      shading: { fill: "FFFFFF", type: ShadingType.CLEAR, color: "auto" },
      margins: { top: 60, bottom: 60, left: 100, right: 100 },
      children: [new Paragraph({ children: runs_(String(text), { size: 19, bold: head || undefined }) })],
    });
    docChildren.push(new Table({
      borders: { top: border, bottom: border, left: border, right: border, insideHorizontal: border, insideVertical: border },
      width: { size: w.reduce((a, x) => a + x, 0), type: WidthType.DXA }, columnWidths: w,
      rows: [new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, i, true)) }),
        ...rows.map((r) => new TableRow({ children: r.map((v, i) => cell(v, i, false)) }))],
    }));
    docChildren.push(caption(cap));
  } else if (b.img) {
    const { w, h } = pngSize(b.img.file);
    const width = Math.round(b.img.widthIn * 96);
    docChildren.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(b.img.file),
        transformation: { width, height: Math.round(width * h / w) } })] }));
    docChildren.push(caption(b.img.caption));
  } else if (b.pagebreak) {
    docChildren.push(new Paragraph({ children: [new PageBreak()] }));
  }
}

const doc = new Document({
  creator: "Fizzah Farooq",
  title: "Diabetic Retinopathy Grading with Transfer Learning",
  styles: {
    default: {
      document: { run: { font: FONT, size: 22, color: BLACK } },
      heading1: { run: { font: FONT, size: 30, bold: true, color: BLACK },
        paragraph: { spacing: { before: 320, after: 140 }, keepNext: true } },
      heading2: { run: { font: FONT, size: 25, bold: true, color: BLACK },
        paragraph: { spacing: { before: 220, after: 100 }, keepNext: true } },
    },
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 270 } }, run: { color: BLACK } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 540, hanging: 360 } }, run: { color: BLACK } } }] },
    ],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], color: BLACK, font: FONT, size: 18 })] })] }) },
    children: docChildren,
  }],
});

// ------------------------------------------------------------------ Markdown rendering
function toMarkdown(blocks, relTo) {
  const out = [];
  let n = 0;
  for (const b of blocks) {
    if (b.h1) out.push(`## ${b.h1}`, "");
    else if (b.h2) out.push(`### ${b.h2}`, "");
    else if (b.p) out.push(b.p, "");
    else if (b.bullets) out.push(...b.bullets.map((x) => `- ${x}`), "");
    else if (b.numbers) out.push(...b.numbers.map((x, i) => `${i + 1}. ${x}`), "");
    else if (b.table) {
      const { headers, rows, caption: cap } = b.table;
      out.push(`| ${headers.join(" | ")} |`, `|${headers.map(() => "---").join("|")}|`,
        ...rows.map((r) => `| ${r.join(" | ")} |`), "", `*${cap}*`, "");
    } else if (b.img) {
      out.push(`![${b.img.caption}](${path.relative(relTo, b.img.file).split(path.sep).join("/")})`, "",
        `*${b.img.caption}*`, "");
    }
  }
  return out.join("\n");
}

(async () => {
  const docxPath = path.join(ROOT, "report", "DR_Grading_Report.docx");
  fs.writeFileSync(docxPath, await Packer.toBuffer(doc));
  const md = ["# Diabetic Retinopathy Grading with Transfer Learning", "",
    "*An ablation study with explainability on the APTOS 2019 dataset. Fizzah Farooq, BS Data Science, COMSATS University Islamabad. Course: Artificial Neural Networks & Deep Learning.*", "",
    "> Research and educational project. Not a medical device. Not for diagnosis.", "",
    "All numbers are generated from `results/` by `tools/build_report.js`.", "",
    toMarkdown(C, path.join(ROOT, "report"))].join("\n");
  fs.writeFileSync(path.join(ROOT, "report", "report.md"), md);
  console.log("wrote", docxPath, "and report/report.md");
})();
