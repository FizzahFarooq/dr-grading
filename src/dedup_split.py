"""Near-duplicate detection + fixed, group-aware, camera-aware splits.

Steps
1. Per image: pHash (64 bit) of the cropped image AND a vessel-pattern vector:
   the masked Ben Graham image as a 64x64 grayscale, centred and L2-normalised
   over retina pixels only.
2. pHash: all pairwise Hamming distances + sweep 0..10 (kept as evidence of
   why it was not used). Correlation: all pairwise cosine similarities of the vessel
   vectors (one matrix product) + sweep over thresholds.
3. Duplicate groups by the configured method (default: correlation >=
   `corr_threshold`), via union-find (transitive closure). The largest group
   is reported, because single-link chaining can merge unrelated images.
4. Stratified *group* split (70/15/15) and 5 CV folds on train+val, stratified
   on grade x resolution group (camera proxy, see notebooks/01_eda.ipynb).

Why not pHash alone: an 8x8 DCT hash captures the rough layout (orange disc,
bright optic disc on one side), which nearly all fundus photos share. In the
first run it gave identical hashes to different eyes. Retinal vessel patterns
are individual, like a fingerprint, so their correlation separates true
duplicates from different eyes.

Outputs
    data/splits/split.csv, data/splits/folds.csv
    results/duplicates.csv, results/split_checks.json
    results/tables/dedup_threshold_sweep.csv (pHash), dedup_corr_sweep.csv,
    results/tables/split_summary.{csv,md}
    results/figures/dup_pairs_by_distance.png (pHash), dup_pairs_by_corr.png,
    results/figures/dedup_corr_hist.png, dedup_threshold_sweep.png

Usage:
    python -m src.dedup_split --config configs/base.yaml [--smoke-test]
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import Timer, df_to_markdown, get_logger, load_config, save_json, set_seed

GRADE_NAMES = {0: "No DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferative"}


# --------------------------------------------------------------------------- #
# Per-image features
# --------------------------------------------------------------------------- #
def vessel_vector(bg_img: Image.Image, size: int) -> np.ndarray:
    """Ben Graham image -> size x size grayscale, centred + L2-normalised over
    retina pixels. Non-retina pixels are set to 0 after centring, so they add
    nothing to the correlation (black borders differ per camera)."""
    g = np.asarray(bg_img.convert("L").resize((size, size), Image.BOX), dtype=np.float32)
    m = g > 60                      # retina is ~128 after Ben Graham; background is 0
    if m.sum() < 10:
        return np.zeros(size * size, dtype=np.float32)
    v = np.where(m, g - g[m].mean(), 0.0).astype(np.float32).ravel()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _features(id_code: str, raw_dir: str, bg_dir: str, orig_dir: str,
              size: int) -> tuple[str, int, int, int, bytes]:
    with Image.open(Path(raw_dir) / f"{id_code}.png") as im:
        h = imagehash.phash(im)                      # 8x8 = 64 bits
    value = int.from_bytes(np.packbits(h.hash.flatten().astype(np.uint8)).tobytes(), "big")
    with Image.open(Path(bg_dir) / f"{id_code}.png") as im:
        vec = vessel_vector(im, size)
    with Image.open(Path(orig_dir) / f"{id_code}.png") as im:   # header only
        w, ht = im.size
    return id_code, value, w, ht, vec.tobytes()


# --------------------------------------------------------------------------- #
# Pairwise comparisons
# --------------------------------------------------------------------------- #
def pairs_within(hashes: np.ndarray, max_d: int, block: int = 512) -> pd.DataFrame:
    """All pairs (i < j) with Hamming distance <= max_d, computed block-wise."""
    out_i, out_j, out_d = [], [], []
    for s in range(0, len(hashes), block):
        d = np.bitwise_count(hashes[s:s + block, None] ^ hashes[None, :])   # popcount
        ii, jj = np.nonzero(d <= max_d)
        keep = (ii + s) < jj
        out_i.append(ii[keep] + s); out_j.append(jj[keep]); out_d.append(d[ii[keep], jj[keep]])
    return pd.DataFrame({"i": np.concatenate(out_i), "j": np.concatenate(out_j),
                         "dist": np.concatenate(out_d).astype(int)})


def corr_pairs(vecs: np.ndarray, min_sim: float, block: int = 512) -> tuple[pd.DataFrame, np.ndarray]:
    """All pairs (i < j) with cosine similarity >= min_sim, plus each image's
    nearest-neighbour similarity (max over all other images)."""
    out_i, out_j, out_s = [], [], []
    nn = np.full(len(vecs), -1.0, dtype=np.float32)
    for s in range(0, len(vecs), block):
        sim = vecs[s:s + block] @ vecs.T
        rows = np.arange(sim.shape[0])
        sim[rows, rows + s] = -1.0                   # ignore self-similarity
        nn[s:s + block] = sim.max(axis=1)
        ii, jj = np.nonzero(sim >= min_sim)
        keep = (ii + s) < jj
        out_i.append(ii[keep] + s); out_j.append(jj[keep]); out_s.append(sim[ii[keep], jj[keep]])
    return (pd.DataFrame({"i": np.concatenate(out_i), "j": np.concatenate(out_j),
                          "corr": np.concatenate(out_s).astype(float)}), nn)


def connected_groups(n: int, pairs: pd.DataFrame) -> np.ndarray:
    """Union-find: group id per image (transitive closure of the pair links)."""
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(pairs["i"].to_numpy(), pairs["j"].to_numpy()):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(a) for a in range(n)])
    _, gid = np.unique(roots, return_inverse=True)   # dense 0..G-1
    return gid


def sweep(df: pd.DataFrame, pairs: pd.DataFrame, col: str, thresholds, ge: bool) -> pd.DataFrame:
    """Group statistics for each threshold (pairs with col >= t if ge else <= t)."""
    rows = []
    labels = df["diagnosis"].to_numpy()
    for t in thresholds:
        sel = pairs[pairs[col] >= t] if ge else pairs[pairs[col] <= t]
        gid = connected_groups(len(df), sel)
        sizes = np.bincount(gid)
        multi = np.flatnonzero(sizes > 1)
        conflicts = sum(len(set(labels[gid == g])) > 1 for g in multi)
        rows.append({"threshold": t, "pairs": len(sel), "dup_groups": len(multi),
                     "images_in_dup_groups": int(sizes[multi].sum()),
                     "largest_group": int(sizes.max()),
                     "groups_with_label_conflict": int(conflicts)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": "#191919", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666",
                         "axes.edgecolor": "#c2c2c2", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e7e7e7", "axes.axisbelow": True})
    return plt


def plot_sweep(sw: pd.DataFrame, chosen: float, xlabel: str, out: Path) -> None:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, col, title in [(axes[0], "images_in_dup_groups", "Images inside a duplicate group"),
                           (axes[1], "largest_group", "Largest duplicate group (images)")]:
        ax.plot(sw["threshold"], sw[col], color="#257de0", lw=2, marker="o", ms=5)
        ax.axvline(chosen, color="#666666", lw=1, ls="--")
        ax.annotate(f"chosen = {chosen}", (chosen, 0.92), xycoords=("data", "axes fraction"),
                    xytext=(4, 0), textcoords="offset points", color="#666666")
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_nn_hist(nn: np.ndarray, chosen: float, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(nn, bins=np.linspace(min(0.0, nn.min()), 1.0, 101), color="#257de0",
            edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.axvline(chosen, color="#666666", lw=1, ls="--")
    ax.annotate(f"threshold = {chosen}", (chosen, 0.92), xycoords=("data", "axes fraction"),
                xytext=(-4, 0), textcoords="offset points", ha="right", color="#666666")
    ax.set_xlabel("Vessel-pattern correlation with the most similar other image")
    ax.set_ylabel("Images (log scale)")
    ax.set_title("Nearest-neighbour similarity per image: duplicates sit at the far right",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_pairs(df: pd.DataFrame, pairs: pd.DataFrame, col: str, bins, img_dir: Path,
               hashes: np.ndarray, vecs: np.ndarray, seed: int, title: str, out: Path) -> None:
    """Random example pairs per bin of `col`, for visual inspection of a threshold."""
    plt = _plt()
    rng = np.random.default_rng(seed)
    per_bin = 3
    fig, axes = plt.subplots(len(bins), per_bin * 2, figsize=(per_bin * 2 * 1.7, len(bins) * 2.1))
    for r, (lo, hi, label) in enumerate(bins):
        sub = pairs[(pairs[col] >= lo) & (pairs[col] < hi)]
        pick = sub.iloc[rng.choice(len(sub), size=min(per_bin, len(sub)), replace=False)] \
            if len(sub) else sub
        for k in range(per_bin):
            for m in range(2):
                ax = axes[r, 2 * k + m]
                ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
                if k >= len(pick):
                    continue
                i, j = int(pick.iloc[k]["i"]), int(pick.iloc[k]["j"])
                row = df.iloc[i if m == 0 else j]
                with Image.open(img_dir / f"{row.id_code}.png") as im:
                    ax.imshow(im.convert("RGB").resize((160, 160)))
                txt = f"g{row.diagnosis} {row.resolution}"
                if m == 0:
                    d = int(np.bitwise_count(hashes[i] ^ hashes[j]))
                    txt += f"\nr={float(vecs[i] @ vecs[j]):.3f} d={d}"
                ax.set_title(txt, fontsize=6.3, color="#666666")
        axes[r, 0].set_ylabel(f"{label}\n(n={len(sub)} pairs)", fontsize=9, color="#191919")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def make_strata(df: pd.DataFrame, top_k: int, min_size: int) -> tuple[pd.Series, pd.Series]:
    """Grade x resolution-group strata; tiny strata fall back to grade x 'rare'."""
    top = df["resolution"].value_counts().head(top_k).index
    res_group = df["resolution"].where(df["resolution"].isin(top), "other")
    strata = df["diagnosis"].astype(str) + "_" + res_group
    counts = strata.map(strata.value_counts())
    strata = strata.where(counts >= min_size, df["diagnosis"].astype(str) + "_rare")
    return res_group, strata


def group_split(df: pd.DataFrame, strata: pd.Series, n_bins: int, seed: int) -> pd.Series:
    """70/15/15 via stratified group bins (20 bins: 3 test, 3 val, 14 train)."""
    sgkf = StratifiedGroupKFold(n_splits=n_bins, shuffle=True, random_state=seed)
    bin_id = np.empty(len(df), dtype=int)
    for b, (_, idx) in enumerate(sgkf.split(df, strata, groups=df["group_id"])):
        bin_id[idx] = b
    n_test = max(1, round(n_bins * 0.15))
    return pd.Series(np.where(bin_id < n_test, "test",
                              np.where(bin_id < 2 * n_test, "val", "train")), index=df.index)


def mix_deviation(df: pd.DataFrame, split: pd.Series) -> tuple[float, float]:
    """Largest absolute gap (percentage points) between any split's grade mix /
    resolution-group mix and the whole dataset's."""
    def gap(col: str) -> float:
        per = pd.crosstab(split, df[col], normalize="index")
        return float((per - df[col].value_counts(normalize=True)).abs().max().max() * 100)
    return gap("diagnosis"), gap("res_group")


def best_group_split(df: pd.DataFrame, strata: pd.Series, n_bins: int, seed: int,
                     trials: int, log) -> tuple[pd.Series, dict]:
    """Try `trials` seeds; keep the split whose grade and camera mix is closest
    to the full data (score = max of the two gaps, in percentage points).
    Uses only label/resolution counts, never model results, so it cannot leak."""
    best = None
    for k in range(trials):
        s = group_split(df, strata, n_bins, seed + k)
        sizes = s.value_counts(normalize=True)
        g_gap, r_gap = mix_deviation(df, s)
        size_gap = float((sizes - pd.Series({"train": .70, "val": .15, "test": .15})).abs().max() * 100)
        score = max(g_gap, r_gap, size_gap)
        if best is None or score < best[0]:
            best = (score, s, {"split_seed": seed + k, "grade_gap_pp": round(g_gap, 2),
                               "res_gap_pp": round(r_gap, 2), "size_gap_pp": round(size_gap, 2)})
    log.info(f"best of {trials} split seeds: {best[2]}")
    return best[1], best[2]


def summarise(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = pd.crosstab(df[by], df["diagnosis"], normalize="index").mul(100).round(1)
    g.columns = [f"grade{c}_%" for c in g.columns]
    g.insert(0, "n", df[by].value_counts())
    g.insert(1, "share_%", (100 * df[by].value_counts(normalize=True)).round(1))
    return g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, smoke_test=args.smoke_test)
    sc = cfg["split"]
    set_seed(cfg["seed"])
    results = Path(cfg["paths"]["results_dir"])
    tag = "smoke_" if args.smoke_test else ""
    log = get_logger("dedup_split", results / "logs" / f"{tag}dedup_split.log")
    (results / "tables").mkdir(parents=True, exist_ok=True)
    (results / "figures").mkdir(parents=True, exist_ok=True)

    aptos = Path(cfg["paths"]["aptos_dir"])
    proc = Path(cfg["paths"]["processed_dir"])
    size = cfg["data"]["img_size"]
    raw_dir, bg_dir = proc / f"{size}_raw", proc / str(size)
    df = pd.read_csv(aptos / "train.csv")
    if args.smoke_test:
        df = df[df["id_code"].map(lambda i: (raw_dir / f"{i}.png").exists())]
        df = df.head(cfg["smoke_test"]["n_images"])
    df = df.reset_index(drop=True)
    log.info(f"{len(df)} images, features from {raw_dir} and {bg_dir}")

    # 1) features
    fn = partial(_features, raw_dir=str(raw_dir), bg_dir=str(bg_dir),
                 orig_dir=str(aptos / "train_images"), size=sc["corr_size"])
    with Timer() as t, Pool(os.cpu_count()) as pool:
        rows = pool.map(fn, df["id_code"].tolist(), chunksize=16)
    ids, hvals, ws, hs, vbytes = zip(*rows)
    assert list(ids) == df["id_code"].tolist()
    df["width"], df["height"] = ws, hs
    df["resolution"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    hashes = np.array(hvals, dtype=np.uint64)
    vecs = np.stack([np.frombuffer(b, dtype=np.float32) for b in vbytes])
    log.info(f"features in {t.seconds:.0f}s")

    # 2a) pHash (not used for grouping, kept as evidence)
    ph_pairs = pairs_within(hashes, sc["phash_sweep_max"])
    ph_sweep = sweep(df, ph_pairs, "dist", range(sc["phash_sweep_max"] + 1), ge=False)
    ph_sweep.rename(columns={"threshold": "max_distance"}).to_csv(
        results / "tables" / f"{tag}dedup_threshold_sweep.csv", index=False)
    plot_sweep(ph_sweep, sc["phash_max_distance"], "pHash Hamming distance threshold",
               results / "figures" / f"{tag}dedup_threshold_sweep.png")
    plot_pairs(df, ph_pairs, "dist", [(0, 1, "d = 0"), (1, 3, "d = 1-2"), (3, 5, "d = 3-4"),
                                      (5, 7, "d = 5-6"), (7, 9, "d = 7-8"), (9, 11, "d = 9-10")],
               raw_dir, hashes, vecs, cfg["seed"],
               "pHash: random pairs per Hamming distance (r = vessel correlation)",
               results / "figures" / f"{tag}dup_pairs_by_distance.png")
    log.info("pHash sweep:\n" + ph_sweep.to_string(index=False))

    # 2b) vessel-pattern correlation
    c_pairs, nn = corr_pairs(vecs, sc["corr_min_report"])
    grid = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
    c_sweep = sweep(df, c_pairs, "corr", grid, ge=True)
    c_sweep.to_csv(results / "tables" / f"{tag}dedup_corr_sweep.csv", index=False)
    np.save(results / f"{tag}nn_similarity.npy", nn)
    plot_sweep(c_sweep, sc["corr_threshold"], "Correlation threshold (duplicate if >=)",
               results / "figures" / f"{tag}dedup_corr_sweep.png")
    plot_nn_hist(nn, sc["corr_threshold"], results / "figures" / f"{tag}dedup_corr_hist.png")
    plot_pairs(df, c_pairs, "corr", [(0.98, 1.01, "r >= 0.98"), (0.95, 0.98, "r 0.95-0.98"),
                                     (0.92, 0.95, "r 0.92-0.95"), (0.90, 0.92, "r 0.90-0.92"),
                                     (0.85, 0.90, "r 0.85-0.90"), (0.80, 0.85, "r 0.80-0.85")],
               raw_dir, hashes, vecs, cfg["seed"],
               "Vessel-pattern correlation: random pairs per similarity bin (d = pHash distance)",
               results / "figures" / f"{tag}dup_pairs_by_corr.png")
    log.info("correlation sweep:\n" + c_sweep.to_string(index=False))

    # 3) duplicate groups by the configured method
    if sc["dedup_method"] == "phash":
        chosen = ph_pairs[ph_pairs["dist"] <= sc["phash_max_distance"]]
        rule = f"phash distance <= {sc['phash_max_distance']}"
    else:
        chosen = c_pairs[c_pairs["corr"] >= sc["corr_threshold"]]
        rule = f"vessel correlation >= {sc['corr_threshold']}"
    df["group_id"] = connected_groups(len(df), chosen)
    gsize = df["group_id"].map(df["group_id"].value_counts())
    glabels = df.groupby("group_id")["diagnosis"].agg(lambda s: sorted(set(s)))
    dups = df[gsize > 1].assign(
        group_size=gsize[gsize > 1],
        labels_in_group=lambda d: d["group_id"].map(lambda g: " ".join(map(str, glabels[g]))),
        label_conflict=lambda d: d["group_id"].map(lambda g: len(glabels[g]) > 1),
    ).sort_values(["group_id", "id_code"])
    dups[["group_id", "id_code", "diagnosis", "resolution", "group_size", "labels_in_group",
          "label_conflict"]].to_csv(results / f"{tag}duplicates.csv", index=False)

    # 4) splits + folds
    df["res_group"], strata = make_strata(df, sc["top_k_resolutions"], sc["min_stratum_size"])
    n_bins = sc["n_bins"] if not args.smoke_test else 4   # smoke: mechanics only
    trials = sc.get("search_trials", 1) if not args.smoke_test else 2
    df["split"], split_choice = best_group_split(df, strata, n_bins, cfg["seed"], trials, log)

    tv = df[df["split"] != "test"].copy()
    n_folds = sc["n_folds"] if not args.smoke_test else 2
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=cfg["seed"])
    tv["fold"] = -1
    for k, (_, idx) in enumerate(sgkf.split(tv, strata[tv.index], groups=tv["group_id"])):
        tv.iloc[idx, tv.columns.get_loc("fold")] = k

    # Checks (fail loudly: a leaky split would invalidate every later number)
    checks = {
        "n_images": len(df),
        "all_ids_unique": bool(df["id_code"].is_unique),
        "dedup_rule": rule,
        "split_search": split_choice,
        "groups_spanning_splits": int((df.groupby("group_id")["split"].nunique() > 1).sum()),
        "groups_spanning_folds": int((tv.groupby("group_id")["fold"].nunique() > 1).sum()),
        "unassigned_fold": int((tv["fold"] < 0).sum()),
        "split_sizes": df["split"].value_counts().to_dict(),
        "split_fractions": df["split"].value_counts(normalize=True).round(4).to_dict(),
        "fold_sizes": tv["fold"].value_counts().sort_index().to_dict(),
        "dup_groups": int((df["group_id"].value_counts() > 1).sum()),
        "images_in_dup_groups": int((gsize > 1).sum()),
        "largest_dup_group": int(gsize.max()),
        "dup_groups_with_label_conflict": int(dups.loc[dups["label_conflict"], "group_id"].nunique()),
        "strata": int(strata.nunique()),
        "max_grade_pct_deviation_from_overall": round(float(
            (pd.crosstab(df["split"], df["diagnosis"], normalize="index")
             - df["diagnosis"].value_counts(normalize=True)).abs().max().max() * 100), 2),
    }
    save_json(checks, results / f"{tag}split_checks.json")
    log.info(checks)
    assert checks["all_ids_unique"] and checks["groups_spanning_splits"] == 0
    assert checks["groups_spanning_folds"] == 0 and checks["unassigned_fold"] == 0

    summary = pd.concat({"split": summarise(df, "split"), "fold": summarise(tv, "fold")})
    summary.to_csv(results / "tables" / f"{tag}split_summary.csv")
    res_mix = pd.crosstab(df["res_group"], df["split"], normalize="columns").mul(100).round(1)
    with open(results / "tables" / f"{tag}split_summary.md", "w", encoding="utf-8") as f:
        f.write(f"# Split summary\n\nDuplicate rule: {rule}\n\n")
        f.write("## Grade mix per split and per CV fold (row %)\n\n")
        f.write(df_to_markdown(summary) + "\n\n## Resolution-group mix per split (column %)\n\n")
        f.write(df_to_markdown(res_mix) + "\n")

    cols = ["id_code", "diagnosis", "split", "group_id", "resolution", "res_group"]
    splits_dir = (Path("/kaggle/working/data/splits") if Path("/kaggle/working").exists()
                  else Path(cfg["paths"]["splits_dir"]))
    out_dir = splits_dir / "smoke" if args.smoke_test else splits_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df[cols].sort_values("id_code").to_csv(out_dir / "split.csv", index=False)
    tv[["id_code", "diagnosis", "fold", "group_id", "resolution", "res_group"]] \
        .sort_values("id_code").to_csv(out_dir / "folds.csv", index=False)
    log.info(f"wrote {out_dir / 'split.csv'} and {out_dir / 'folds.csv'}")


if __name__ == "__main__":
    main()
