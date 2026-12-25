# %% [markdown]
# # 01 — Exploratory Data Analysis: APTOS 2019
#
# **Goal:** understand the labelled training data before any modelling: class balance, image
# sizes, and visual appearance per grade. Every number below is computed from the data in this
# run; nothing is typed in by hand.
#
# Grades: 0 No DR · 1 Mild · 2 Moderate · 3 Severe · 4 Proliferative. Referable DR = grade ≥ 2.
#
# > Research and educational project. Not a medical device. Not for diagnosis.

# %%
import sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from scipy.stats import chi2_contingency

from src.utils import load_config, save_json, set_seed

cfg = load_config(ROOT / "configs" / "base.yaml")
set_seed(cfg["seed"])
APTOS = Path(cfg["paths"]["aptos_dir"])
RESULTS = Path(cfg["paths"]["results_dir"])
FIG, TAB = RESULTS / "figures", RESULTS / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
print("APTOS dir:", APTOS)

GRADE_NAMES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}
# Ordinal blue ramp (one hue, light -> dark = higher grade); validated for an ordinal scale.
GRADE_COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE_SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 11,
})

# %% [markdown]
# ## 1. Integrity checks

# %%
df = pd.read_csv(APTOS / "train.csv")
img_dir = APTOS / "train_images"
df["path"] = df["id_code"].map(lambda i: img_dir / f"{i}.png")
df["exists"] = df["path"].map(Path.exists)

integrity = {
    "rows": len(df),
    "unique_id_codes": int(df["id_code"].nunique()),
    "missing_image_files": int((~df["exists"]).sum()),
    "label_values": sorted(int(v) for v in df["diagnosis"].unique()),
    "null_labels": int(df["diagnosis"].isna().sum()),
}
integrity

# %% [markdown]
# ## 2. Class distribution

# %%
counts = df["diagnosis"].value_counts().sort_index()
dist = pd.DataFrame({
    "grade": counts.index,
    "name": [GRADE_NAMES[g] for g in counts.index],
    "count": counts.values,
    "percent": (100 * counts / counts.sum()).round(2).values,
})
dist.to_csv(TAB / "eda_class_distribution.csv", index=False)

referable = int((df["diagnosis"] >= cfg["data"]["referable_min_grade"]).sum())
imbalance = {
    "majority_to_minority_ratio": round(counts.max() / counts.min(), 2),
    "majority_grade": int(counts.idxmax()),
    "minority_grade": int(counts.idxmin()),
    "referable_count": referable,
    "referable_percent": round(100 * referable / len(df), 2),
    "inverse_sqrt_weights": {int(g): round(float(w), 3) for g, w in
                             ((counts.sum() / counts) ** cfg["loss"]["weight_power"]
                              / ((counts.sum() / counts) ** cfg["loss"]["weight_power"]).mean()).items()},
}
display(dist)
imbalance

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.bar([f"{g}\n{GRADE_NAMES[g]}" for g in dist["grade"]], dist["count"],
              color="#257de0", width=0.62, edgecolor="white", linewidth=2)
for b, c, p in zip(bars, dist["count"], dist["percent"]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + counts.max() * 0.015,
            f"{c:,}  ({p:.1f}%)", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_ylabel("Images")
ax.set_title(f"APTOS 2019 training labels by DR grade (n = {len(df):,})", loc="left")
ax.grid(axis="x", visible=False)
ax.set_ylim(0, counts.max() * 1.12)
fig.savefig(FIG / "eda_class_distribution.png")
plt.show()

# %% [markdown]
# ## 3. Image sizes
# Only the PNG headers are read (PIL opens lazily), so this is fast.

# %%
def image_meta(p: Path) -> tuple[int, int, str]:
    with Image.open(p) as im:
        return im.width, im.height, im.mode

meta = [image_meta(p) for p in df["path"]]
df["width"], df["height"], df["mode"] = zip(*meta)
df["file_kb"] = df["path"].map(lambda p: p.stat().st_size / 1024)
df["resolution"] = df["width"].astype(str) + "x" + df["height"].astype(str)
df["aspect"] = (df["width"] / df["height"]).round(3)
df.drop(columns=["path", "exists"]).to_csv(TAB / "eda_image_meta.csv", index=False)

res_counts = df["resolution"].value_counts()
size_summary = {
    "unique_resolutions": int(res_counts.size),
    "width_min_median_max": [int(df.width.min()), int(df.width.median()), int(df.width.max())],
    "height_min_median_max": [int(df.height.min()), int(df.height.median()), int(df.height.max())],
    "modes": df["mode"].value_counts().to_dict(),
    "file_kb_median": round(float(df.file_kb.median()), 1),
    "top_resolutions": res_counts.head(10).to_dict(),
}
size_summary

# %%
top = res_counts.head(10)[::-1]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.1, 1]})
axes[0].barh(top.index, top.values, color="#257de0", height=0.62, edgecolor="white", linewidth=2)
for y, v in enumerate(top.values):
    axes[0].text(v + top.max() * 0.01, y, f"{v:,}", va="center", fontsize=9, color=INK)
axes[0].set_xlabel("Images")
axes[0].set_title("10 most common resolutions (width x height)", loc="left")
axes[0].grid(axis="y", visible=False)
axes[0].set_xlim(0, top.max() * 1.15)

axes[1].scatter(df["width"], df["height"], s=14, color="#257de0", alpha=0.35,
                edgecolors="white", linewidths=0.4)
axes[1].set_xlabel("Width (px)")
axes[1].set_ylabel("Height (px)")
axes[1].set_title("Width vs height, all images", loc="left")
fig.tight_layout()
fig.savefig(FIG / "eda_image_sizes.png")
plt.show()

# %% [markdown]
# ## 4. Is image resolution related to the grade? (shortcut-learning check)
# If different cameras/clinics (which show up as different resolutions) supplied different
# mixes of grades, a CNN could learn "which camera" instead of "which lesions". Preprocessing
# resizes every image to 384 px, but camera-specific colour, field of view and black borders can
# still leak. We quantify the association with a chi-square test and Cramér's V.

# %%
TOP_K = 8
res_group = df["resolution"].where(df["resolution"].isin(res_counts.head(TOP_K).index), "other")
ct = pd.crosstab(res_group, df["diagnosis"])
ct = ct.loc[[*res_counts.head(TOP_K).index, "other"]]
ct_pct = (100 * ct.div(ct.sum(axis=1), axis=0)).round(1)
chi2, pval, dof, _ = chi2_contingency(ct)
cramers_v = float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))
ct.assign(total=ct.sum(axis=1)).to_csv(TAB / "eda_resolution_by_grade.csv")
shortcut = {"chi2": round(float(chi2), 1), "dof": int(dof), "p_value": float(pval),
            "cramers_v": round(cramers_v, 3), "groups": f"top {TOP_K} resolutions + other"}
display(ct_pct)
shortcut

# %%
fig, ax = plt.subplots(figsize=(8, 4.6))
im = ax.imshow(ct_pct.values, cmap=BLUE_SEQ, vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(5), [f"{g} {GRADE_NAMES[g]}" for g in range(5)])
ax.set_yticks(range(len(ct_pct)), [f"{r}  (n={ct.loc[r].sum():,})" for r in ct_pct.index])
for i in range(ct_pct.shape[0]):
    for j in range(ct_pct.shape[1]):
        v = ct_pct.values[i, j]
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                color="white" if v >= 50 else INK)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("DR grade")
ax.set_title(f"Grade mix within each resolution (row %)  ·  Cramér's V = {cramers_v:.2f}", loc="left")
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("% of images in that resolution")
cb.outline.set_visible(False)
fig.savefig(FIG / "eda_resolution_by_grade.png")
plt.show()

# %% [markdown]
# ## 5. Sample images per grade (raw, before preprocessing)
# Random images (seed 42), shown as stored: note the differences in field of view, black
# borders, brightness and colour between images. These motivate the crop + Ben Graham
# preprocessing (`src/preprocess.py`).

# %%
N_PER = 4
rng = np.random.default_rng(cfg["seed"])
fig, axes = plt.subplots(5, N_PER, figsize=(N_PER * 2.4, 5 * 2.5))
for g in range(5):
    ids = df.loc[df["diagnosis"] == g, "id_code"].to_numpy()
    for j, idc in enumerate(rng.choice(ids, size=N_PER, replace=False)):
        ax = axes[g, j]
        with Image.open(img_dir / f"{idc}.png") as im_:
            thumb = im_.convert("RGB")
            thumb.thumbnail((320, 320))
        ax.imshow(thumb)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(idc[:8], fontsize=7.5, color=INK2)
        if j == 0:
            ax.set_ylabel(f"{g} · {GRADE_NAMES[g]}", fontsize=10, color=INK, rotation=0,
                          ha="right", va="center", labelpad=10)
fig.suptitle("Random training images per DR grade (raw)", x=0.02, ha="left",
             fontweight="bold", fontsize=12)
fig.tight_layout()
fig.savefig(FIG / "eda_samples_per_grade.png")
plt.show()

# %% [markdown]
# ## 6. Saved summary

# %%
summary = {"integrity": integrity, "class_distribution": dist.to_dict(orient="records"),
           "imbalance": imbalance, "image_sizes": size_summary, "resolution_vs_grade": shortcut}
save_json(summary, RESULTS / "eda_summary.json")
print("saved", RESULTS / "eda_summary.json")

# %% [markdown]
# ## 7. Findings
# All numbers come from `results/eda_summary.json` (this run).
#
# **Data integrity.** 3,662 rows, 3,662 unique `id_code`s, 0 missing image files, 0 missing labels, labels 0–4 only. All images are RGB PNGs.
#
# **Class imbalance.** The labels are heavily imbalanced. Grade 0 (No DR) is 1,805 images (49.3%), and grade 3 (Severe) has only 193 (5.3%): a 9.35 : 1 majority-to-minority ratio. Mild (370, 10.1%) and Proliferative (295, 8.1%) are also rare. Moderate is the second-largest class (999, 27.3%). Referable DR (grade ≥ 2) is 1,487 images (40.6%), so the *binary* referable task is fairly balanced while the 5-class task is not. Three consequences for the method:
# - Plain accuracy is misleading: always predicting "No DR" would already score 49.3%. QWK is the primary metric, with macro-F1 and per-class recall reported alongside.
# - Splits are stratified, so every split keeps these proportions.
# - The loss uses inverse-square-root frequency weights. Computed on all labels for illustration and normalised to mean 1, they are 0.50 / 1.10 / 0.67 / 1.52 / 1.23 for grades 0–4. During training they are recomputed on the train split only. Inverse-sqrt is a softer correction than inverse frequency: it does not let 193 Severe images dominate the gradient, which would add variance.
#
# A 15% test split holds only about 29 Severe images (15% of 193), so per-class Severe metrics will have wide confidence intervals.
#
# **Image sizes.** There are 17 distinct resolutions. Width ranges from 474 to 4,288 px (median 2,144) and height from 358 to 2,848 px (median 1,536); the median file is 1.9 MB. Everything is resized to 384 × 384 during preprocessing. Images also differ visibly in field of view, black borders, brightness and colour (sample grid), which motivates the retina crop + Ben Graham preprocessing.
#
# **Important: resolution is strongly associated with grade (possible shortcut).** Cramér's V between resolution group and grade is **0.47** (χ² = 3,243, 32 dof, p ≈ 0). Three resolutions are almost entirely grade 0: 1050×1050 (n = 974, 92% grade 0), 2048×1536 (n = 351, 100%) and 819×614 (n = 287, 97%). Together they make up 1,612 images (44% of the data). Other resolutions contain almost no grade-0 images: 3216×2136 (0%), 3388×2588 (0%), 1504×1000 (0%). Resolution most likely stands for the camera or clinic, so a CNN could partly learn "which camera" (border shape, colour cast, sharpness after resizing) instead of "which lesions". This does not invalidate APTOS results, but it does mean that:
# 1. a random or group-aware split does **not** remove the confound, because the test split has the same camera/grade mix, so test scores may be optimistic;
# 2. we should measure how much a trivial camera-only shortcut can achieve, and check performance *within* the mixed-grade resolutions (2416×1736 and 2588×1958, which contain every grade);
# 3. external validation on IDRiD (a different camera) and Grad-CAM checks for attention on borders become essential, not optional.
