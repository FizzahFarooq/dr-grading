"""Robustness checks on saved predictions. No training of networks, CPU only.

    python -m src.robustness   -> results/robustness.json + results/tables/robustness.md

a) 95% bootstrap confidence intervals for the final model on the test set.
b) Image-size-only baseline: random forests that see only width and height.
c) Test QWK inside each resolution group, where the camera cue is mostly fixed.
d) Paired bootstrap of the validation QWK gap between the selected run and every other run.

The bootstrap resamples duplicate groups (group_id in split.csv), not single
images, because copies of the same photo are not independent. It measures the
uncertainty from the finite set of images only. It does not include the
variation between training seeds, since every run used one seed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, roc_auc_score

from src.thresholds import DEFAULT, apply_thresholds, qwk
from src.utils import PROJECT_ROOT, df_to_markdown, load_json, save_json

SEED = 42
N_BOOT = 2000
REFERABLE_MIN = 2
MIN_GROUP_IMAGES = 25
REFERENCE_RUN = "e2_efficientnet_b3"
METRICS = ["qwk", "accuracy", "sensitivity", "specificity", "auc"]
LABELS = {"qwk": "QWK", "accuracy": "Accuracy", "sensitivity": "Referable sensitivity",
          "specificity": "Referable specificity", "auc": "Referable ROC-AUC"}


# --------------------------------------------------------------------------- #
# Bootstrap. A resample is stored as one weight per image: how often it was drawn.
# --------------------------------------------------------------------------- #
def bootstrap_weights(groups: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n_images) weights from drawing whole groups with replacement."""
    _, idx = np.unique(groups, return_inverse=True)
    n_groups = idx.max() + 1
    draws = np.random.default_rng(seed).multinomial(n_groups, np.full(n_groups, 1 / n_groups),
                                                    size=n_boot)
    return draws[:, idx].astype(float)


def weighted_qwk(y: np.ndarray, grades: np.ndarray, w: np.ndarray) -> np.ndarray:
    """QWK of every resample, from its weighted 5x5 confusion matrix."""
    cm = (w @ np.eye(25)[y * 5 + grades]).reshape(-1, 5, 5)
    penalty = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    expected = cm.sum(2)[:, :, None] * cm.sum(1)[:, None, :] / cm.sum((1, 2))[:, None, None]
    return 1 - (cm * penalty).sum((1, 2)) / (expected * penalty).sum((1, 2))


def weighted_metrics(y: np.ndarray, grades: np.ndarray, score: np.ndarray,
                     w: np.ndarray) -> dict[str, np.ndarray]:
    pos, hit = y >= REFERABLE_MIN, grades >= REFERABLE_MIN
    wp, wn = w[:, pos], w[:, ~pos]
    # AUC = share of (referable, non-referable) pairs ranked correctly; ties count half
    diff = score[pos][:, None] - score[~pos][None, :]
    wins = (diff > 0) + 0.5 * (diff == 0)
    return {
        "qwk": weighted_qwk(y, grades, w),
        "accuracy": w @ (y == grades) / w.sum(1),
        "sensitivity": wp @ hit[pos] / wp.sum(1),
        "specificity": wn @ ~hit[~pos] / wn.sum(1),
        "auc": ((wp @ wins) * wn).sum(1) / (wp.sum(1) * wn.sum(1)),
    }


def ci95(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def check_against_sklearn(y, grades, score, w, boot, n: int = 20) -> None:
    """The fast formulas must equal scikit-learn on explicitly repeated images."""
    for b in range(n):
        i = np.repeat(np.arange(len(y)), w[b].astype(int))
        yb = y[i] >= REFERABLE_MIN
        ref = {"qwk": qwk(y[i], grades[i]), "accuracy": accuracy_score(y[i], grades[i]),
               "auc": roc_auc_score(yb, score[i]),
               "sensitivity": (grades[i][yb] >= REFERABLE_MIN).mean(),
               "specificity": (grades[i][~yb] < REFERABLE_MIN).mean()}
        for k, v in ref.items():
            assert np.isclose(boot[k][b], v), f"{k}: fast {boot[k][b]} vs sklearn {v}"


# --------------------------------------------------------------------------- #
# The four analyses
# --------------------------------------------------------------------------- #
def load_preds(path: Path, split: pd.DataFrame, name: str) -> pd.DataFrame:
    """Predictions joined to split.csv, checked to cover exactly that split."""
    p = pd.read_csv(path)
    s = split[split["split"] == name]
    assert p["id_code"].is_unique and set(p["id_code"]) == set(s["id_code"]), path
    m = p.merge(s, on="id_code", validate="1:1").sort_values("id_code", ignore_index=True)
    assert (m["y"] == m["diagnosis"]).all(), path
    return m


def test_cis(test: pd.DataFrame, saved: dict) -> dict:
    y, g, s = (test[c].to_numpy() for c in ["y", "pred_grade", "referable_score"])
    point = weighted_metrics(y, g, s, np.ones((1, len(y))))
    for k, v in {**saved, **saved["referable"]}.items():      # must reproduce metrics.json
        if k in point:
            assert np.isclose(point[k][0], v), f"{k}: {point[k][0]} vs metrics.json {v}"
    w = bootstrap_weights(test["group_id"].to_numpy())
    boot = weighted_metrics(y, g, s, w)
    check_against_sklearn(y, g, s, w, boot)
    return {"n_images": len(y), "n_groups": int(test["group_id"].nunique()),
            "metrics": {k: {"value": float(point[k][0]), "ci95": ci95(boot[k])} for k in METRICS}}


def size_only_baseline(meta: pd.DataFrame, split: pd.DataFrame) -> dict:
    d = split[["id_code", "diagnosis", "split"]].merge(
        meta[["id_code", "width", "height"]], on="id_code", validate="1:1")
    train, test = d[d["split"] != "test"], d[d["split"] == "test"]
    x_train, x_test = train[["width", "height"]], test[["width", "height"]]
    params = dict(n_estimators=500, min_samples_leaf=5, random_state=SEED, n_jobs=4)
    reg = RandomForestRegressor(**params).fit(x_train, train["diagnosis"])
    clf = RandomForestClassifier(**params).fit(x_train, train["diagnosis"] >= REFERABLE_MIN)
    grades = apply_thresholds(reg.predict(x_test), DEFAULT)
    return {"features": ["width", "height"], "n_train": len(train), "n_test": len(test),
            "qwk": qwk(test["diagnosis"], grades),
            "referable_auc": float(roc_auc_score(test["diagnosis"] >= REFERABLE_MIN,
                                                 clf.predict_proba(x_test)[:, 1]))}


def qwk_by_resolution(test: pd.DataFrame) -> list[dict]:
    rows = []
    for name, g in test.groupby("res_group"):
        if len(g) >= MIN_GROUP_IMAGES and g["y"].nunique() > 1:
            rows.append({"res_group": name, "n": len(g),
                         "n_per_grade": np.bincount(g["y"], minlength=5).tolist(),
                         "qwk": qwk(g["y"], g["pred_grade"])})
    return sorted(rows, key=lambda r: -r["n"])


def paired_val_differences(runs: Path, split: pd.DataFrame) -> list[dict]:
    names = sorted(p.parent.name for p in runs.glob("*/preds_val.csv")
                   if not p.parent.name.startswith("smoke_"))
    preds = {n: load_preds(runs / n / "preds_val.csv", split, "val") for n in names}
    ref = preds[REFERENCE_RUN]
    y, w = ref["y"].to_numpy(), bootstrap_weights(ref["group_id"].to_numpy())
    one = np.ones((1, len(y)))

    def both(n):
        g = preds[n]["pred_grade"].to_numpy()
        # "pred_grade" may use tuned cuts; the tables use plain rounding, so do the same here
        if "output" in preds[n]:
            g = apply_thresholds(preds[n]["output"].to_numpy(), DEFAULT)
        return float(weighted_qwk(y, g, one)[0]), weighted_qwk(y, g, w)

    ref_point, ref_boot = both(REFERENCE_RUN)
    rows = []
    for n in names:
        if n != REFERENCE_RUN:
            point, boot = both(n)              # same resamples as the reference: paired
            lo, hi = ci95(ref_boot - boot)
            rows.append({"other_run": n, "val_qwk": point, "difference": ref_point - point,
                         "ci95": [lo, hi], "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    return rows


def write_markdown(r: dict, path: Path) -> None:
    def table(rows, index):
        return df_to_markdown(pd.DataFrame(rows).set_index(index))

    rng = lambda c: f"{c[0]:.3f} to {c[1]:.3f}"
    t, b = r["test_ci"], r["size_only_baseline"]
    parts = [
        "# Robustness checks",
        f"Generated by `python -m src.robustness`. {r['n_boot']} bootstrap resamples, seed "
        f"{r['seed']}, resampling duplicate groups. The intervals cover the choice of images, "
        "not the variation between training seeds.",
        f"## Final model on test ({t['n_images']} images, {t['n_groups']} groups)",
        table([{"Metric": LABELS[k], "Value": f"{m['value']:.3f}", "95% CI": rng(m["ci95"])}
               for k, m in t["metrics"].items()], "Metric"),
        "## Image-size-only baseline (random forests on width and height)",
        table([{"Model": "Image size only", "Test QWK": f"{b['qwk']:.3f}",
                "Referable ROC-AUC": f"{b['referable_auc']:.3f}"},
               {"Model": "Final model", "Test QWK": f"{t['metrics']['qwk']['value']:.3f}",
                "Referable ROC-AUC": f"{t['metrics']['auc']['value']:.3f}"}], "Model"),
        f"## Test QWK by resolution group (n >= {MIN_GROUP_IMAGES}, more than one grade)",
        table([{"Resolution": g["res_group"], "Images": g["n"],
                "Images per grade 0-4": " / ".join(map(str, g["n_per_grade"])),
                "QWK": f"{g['qwk']:.3f}"} for g in r["qwk_by_resolution"]], "Resolution"),
        f"## Validation QWK: {REFERENCE_RUN} minus each other run (paired bootstrap)",
        table([{"Other run": d["other_run"], "Its QWK": f"{d['val_qwk']:.3f}",
                "Difference": f"{d['difference']:+.3f}",
                "95% CI": f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}",
                "CI excludes 0": "yes" if d["ci_excludes_zero"] else "no"}
               for d in r["paired_val_qwk"]], "Other run"),
    ]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    results = PROJECT_ROOT / "results"
    split = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "split.csv")
    meta = pd.read_csv(results / "tables" / "eda_image_meta.csv")
    final = results / "runs" / "final"
    test = load_preds(final / "preds_test.csv", split, "test")
    out = {
        "seed": SEED, "n_boot": N_BOOT, "resampling_unit": "group_id",
        "versions": {"numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "test_ci": test_cis(test, load_json(final / "metrics.json")["test"]),
        "size_only_baseline": size_only_baseline(meta, split),
        "qwk_by_resolution": qwk_by_resolution(test),
        "paired_val_qwk": paired_val_differences(results / "runs", split),
    }
    save_json(out, results / "robustness.json")
    write_markdown(out, results / "tables" / "robustness.md")
    print((results / "tables" / "robustness.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
