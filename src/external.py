"""External validation of the final model on IDRiD. Inference only, no training or tuning.

    python -m src.external predict --run-dir <folder with best.pt>   (Kaggle, GPU)
    python -m src.external evaluate                                  (local, CPU)

The plan is fixed in configs/external_idrid.yaml.

predict
1. Sanity check: preprocess the APTOS test originals again, predict them and compare with
   the saved preds_test.csv. Stops here if the outputs do not match.
2. Preprocess IDRiD with the same code and settings.
3. Look for photos shared with APTOS (vessel-pattern correlation).
4. Predict all IDRiD images.
evaluate
   Metrics with bootstrap CIs for IDRiD and, computed the same way, for the APTOS test set.

Outputs in results/external_idrid/.
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import GRADE_NAMES, compute_metrics
from src.robustness import bootstrap_weights, load_preds, weighted_metrics, weighted_qwk
from src.utils import (KAGGLE_INPUT, PROJECT_ROOT, df_to_markdown, get_device, get_logger,
                       load_config, load_json, save_json, set_seed)

CONFIG = "configs/external_idrid.yaml"
CREDIT = "Images: IDRiD, Porwal et al. 2018, CC BY 4.0 (cropped, resized and contrast-enhanced)"


# --------------------------------------------------------------------------- #
# predict (Kaggle)
# --------------------------------------------------------------------------- #
def find_idrid(cfg: dict, link_dir: Path) -> pd.DataFrame:
    """Labels of all IDRiD images, plus links <link_dir>/<prefixed id>.png -> original jpg.

    The preprocessing code opens <id>.png. Image readers detect the format from the file
    content, so the links let it run on the jpg files without any change.
    """
    link_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for name, folder, labels in [("train", "a. Training Set", "a. IDRiD_*Training Labels.csv"),
                                 ("test", "b. Testing Set", "b. IDRiD_*Testing Labels.csv")]:
        csvs = list(KAGGLE_INPUT.rglob(labels))
        dirs = [d for d in KAGGLE_INPUT.rglob(folder) if d.is_dir()]
        assert len(csvs) == 1 and len(dirs) == 1, (name, csvs, dirs)
        t = pd.read_csv(csvs[0]).rename(columns=str.strip)
        t = pd.DataFrame({"image_name": t["Image name"].str.strip(),
                          "diagnosis": t["Retinopathy grade"].astype(int), "split": name})
        files = {f.stem: f for f in dirs[0].glob("*.jpg")}
        assert t["image_name"].is_unique and set(files) == set(t["image_name"]), name
        assert len(t) == cfg["external"]["expected_images"][name], (name, len(t))
        t["id_code"] = cfg["external"]["id_prefix"][name] + t["image_name"].str.split("_").str[-1]
        for idc, img in zip(t["id_code"], t["image_name"]):
            (link_dir / f"{idc}.png").symlink_to(files[img])
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    assert df["id_code"].is_unique and df["diagnosis"].between(0, 4).all()
    return df


def preprocess_all(ids: list[str], src_dir: Path, proc: Path, cfg: dict) -> pd.DataFrame:
    from src.preprocess import _process_one

    size = cfg["data"]["img_size"]
    out_bg, out_raw = proc / str(size), proc / f"{size}_raw"
    for d in (out_bg, out_raw):
        d.mkdir(parents=True, exist_ok=True)
    fn = partial(_process_one, src_dir=str(src_dir), out_bg=str(out_bg), out_raw=str(out_raw),
                 cfg_data=cfg["data"])
    with Pool(os.cpu_count()) as pool:
        meta = pd.DataFrame(pool.map(fn, ids, chunksize=8))
    assert (meta["status"] == "written").all()
    return meta


def predict_images(df: pd.DataFrame, proc: Path, model, cfg: dict, device) -> np.ndarray:
    """Raw model outputs, through the same loader and precision as the final test run."""
    from src.dataset import make_loader
    from src.evaluate import predict

    c = {**cfg, "paths": {**cfg["paths"], "processed_dir": str(proc)}}
    out, y = predict(model, make_loader(df, c, train=False, device=device), device,
                     cfg["train"]["amp"] and device.type == "cuda")
    assert (y == df["diagnosis"].to_numpy()).all()
    return out


def _vector(path: str, size: int) -> np.ndarray:
    from PIL import Image

    from src.dedup_split import vessel_vector
    with Image.open(path) as im:
        return vessel_vector(im, size)


def _same_pixels(id_code: str, a: str, b: str) -> bool:
    import cv2
    return np.array_equal(cv2.imread(f"{a}/{id_code}.png"), cv2.imread(f"{b}/{id_code}.png"))


def find_overlap(idrid: pd.DataFrame, proc: Path, aptos_ids: list[str], aptos_proc: Path,
                 cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IDRiD rows with group ids and best APTOS match, plus all similar pairs."""
    from src.dedup_split import connected_groups, corr_pairs

    sc, size = cfg["split"], str(cfg["data"]["img_size"])
    paths = [str(aptos_proc / size / f"{i}.png") for i in aptos_ids] \
        + [str(proc / size / f"{i}.png") for i in idrid["id_code"]]
    with Pool(os.cpu_count()) as pool:
        vecs = np.stack(pool.map(partial(_vector, size=sc["corr_size"]), paths, chunksize=32))
    n, ids = len(aptos_ids), aptos_ids + idrid["id_code"].tolist()
    pairs, _ = corr_pairs(vecs, sc["corr_min_report"])
    pairs = pairs[pairs["j"] >= n].copy()                     # at least one IDRiD image
    sim = vecs[n:] @ vecs[:n].T
    dup = pairs[pairs["corr"] >= sc["corr_threshold"]]
    inside = dup[dup["i"] >= n] - [n, n, 0]                    # copies within IDRiD
    out = idrid.assign(group_id=connected_groups(len(idrid), inside),
                       best_aptos_match=[aptos_ids[k] for k in sim.argmax(1)],
                       best_aptos_corr=sim.max(1).round(4),
                       in_aptos=sim.max(1) >= sc["corr_threshold"])
    named = pd.DataFrame({"image_a": [ids[k] for k in pairs["i"]],
                          "image_b": [ids[k] for k in pairs["j"]],
                          "corr": pairs["corr"].round(4),
                          "a_is_aptos": pairs["i"] < n}).sort_values("corr", ascending=False)
    return out, named


def examples_figure(df: pd.DataFrame, links: Path, proc: Path, cfg: dict, out: Path) -> None:
    """Two random images per grade: original | cropped and masked | model input."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    size, rng = cfg["data"]["img_size"], np.random.default_rng(cfg["seed"])
    fig, axes = plt.subplots(5, 6, figsize=(14, 11.5))
    for g in range(5):
        for k, idc in enumerate(rng.choice(df.loc[df["diagnosis"] == g, "id_code"], 2, replace=False)):
            panels = [(links, "original"), (proc / f"{size}_raw", "cropped + mask"),
                      (proc / str(size), "model input")]
            for c, (folder, title) in enumerate(panels):
                im = cv2.cvtColor(cv2.imread(str(folder / f"{idc}.png")), cv2.COLOR_BGR2RGB)
                h, w = im.shape[:2]
                if w > size:
                    im = cv2.resize(im, (size, round(size * h / w)), interpolation=cv2.INTER_AREA)
                ax = axes[g, 3 * k + c]
                ax.imshow(im)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{idc}\ngrade {g}, {title}" if c == 0 else title, fontsize=8)
    fig.text(0.01, 0.005, CREDIT, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=90)
    plt.close(fig)


def run_predict(run: Path) -> None:
    import torch
    from PIL import Image

    from src.models import build_model
    from src.thresholds import DEFAULT

    cfg = load_config(CONFIG)
    ext, size = cfg["external"], str(cfg["data"]["img_size"])
    out = Path(cfg["paths"]["results_dir"]) / "external_idrid"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("external", out / "predict.log")
    set_seed(cfg["seed"])
    device = get_device()

    saved = load_config(run / "config.yaml")
    for part in ("data", "model"):
        assert cfg[part] == saved[part], f"config section '{part}' differs from the final run"
    assert list(ext["cuts"]) == list(DEFAULT)
    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
    state = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    log.info(f"checkpoint {run / 'best.pt'} (epoch {state['epoch']}) on {device}")

    # 1) the pipeline must reproduce the saved APTOS test predictions
    work, aptos = Path("/tmp/external"), Path(cfg["paths"]["aptos_dir"])
    cache = Path(cfg["paths"]["processed_dir"])
    split = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "split.csv")
    test = split[split["split"] == "test"].reset_index(drop=True)
    preprocess_all(test["id_code"].tolist(), aptos / "train_images", work / "aptos", cfg)
    with Pool(os.cpu_count()) as pool:
        same = pool.map(partial(_same_pixels, a=str(work / "aptos" / size), b=str(cache / size)),
                        test["id_code"].tolist())
    ref = pd.read_csv(run / "preds_test.csv")
    rep = test[["id_code"]].assign(output=predict_images(test, work / "aptos", model, cfg, device))
    rep = ref[["id_code", "output"]].merge(rep, on="id_code", suffixes=("_saved", "_new"),
                                           validate="1:1")
    assert len(rep) == len(ref) == len(test)
    rep.to_csv(out / "aptos_reproduction.csv", index=False)
    diff = (rep["output_saved"] - rep["output_new"]).abs()
    grade = lambda c: np.digitize(rep[c], ext["cuts"])
    check = {"n_images": len(rep), "images_with_identical_preprocessing": int(sum(same)),
             "max_abs_output_diff": float(diff.max()), "mean_abs_output_diff": float(diff.mean()),
             "tolerance": ext["sanity_max_abs_output_diff"],
             "changed_grades": int((grade("output_saved") != grade("output_new")).sum()),
             "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
             "passed": bool(diff.max() <= ext["sanity_max_abs_output_diff"])}
    save_json(check, out / "sanity_check.json")
    log.info(f"sanity check: {check}")
    if not check["passed"]:
        raise SystemExit("STOP: the APTOS test predictions were not reproduced. IDRiD was not predicted.")

    # 2) IDRiD, same preprocessing
    links, proc = work / "idrid_links", work / "idrid"
    idrid = find_idrid(cfg, links)
    meta = preprocess_all(idrid["id_code"].tolist(), links, proc, cfg)
    idrid = idrid.merge(meta.rename(columns={"orig_w": "width", "orig_h": "height"})
                        .drop(columns="status"), on="id_code", validate="1:1")
    for idc, w, h in zip(idrid["id_code"], idrid["width"], idrid["height"]):
        with Image.open(links / f"{idc}.png") as im:           # size stored in the file itself
            assert im.size == (w, h), (idc, im.size, w, h)
    log.info(f"{len(idrid)} IDRiD images | sizes {idrid.groupby(['width', 'height']).size().to_dict()}"
             f" | empty masks {int(idrid['mask_empty'].sum())}")
    examples_figure(idrid, links, proc, cfg, out / "idrid_preprocessing.png")

    # 3) photos shared with APTOS
    idrid, pairs = find_overlap(idrid, proc, split["id_code"].tolist(), cache, cfg)
    pairs.to_csv(out / "similar_pairs.csv", index=False)
    log.info(f"copies of APTOS images: {int(idrid['in_aptos'].sum())} | highest similarity to APTOS "
             f"{idrid['best_aptos_corr'].max()} | IDRiD groups {idrid['group_id'].nunique()}")

    # 4) predictions
    raw = predict_images(idrid, proc, model, cfg, device)
    idrid["output"] = raw
    idrid["referable_score"] = np.clip(raw, 0, 4)
    idrid["pred_grade"] = np.digitize(idrid["referable_score"], ext["cuts"])
    idrid.rename(columns={"diagnosis": "y"}).to_csv(out / "preds_idrid.csv", index=False)
    log.info("IDRiD predictions saved")


# --------------------------------------------------------------------------- #
# evaluate (local)
# --------------------------------------------------------------------------- #
def grade_metrics(y: np.ndarray, g: np.ndarray, w: np.ndarray) -> dict[str, np.ndarray]:
    """Macro-F1 and recall per grade for every (weighted) resample."""
    cm = (w @ np.eye(25)[y * 5 + g]).reshape(-1, 5, 5)
    tp, true, pred = np.einsum("bii->bi", cm), cm.sum(2), cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.nan_to_num(2 * tp / (true + pred))
        rec = tp / true                                        # nan if a grade was not drawn
    return {"macro_f1": f1.mean(1), **{f"recall_{c}": rec[:, c] for c in range(5)}}


def evaluate_set(d: pd.DataFrame, target_mix: np.ndarray | None = None) -> dict:
    d = d.sort_values("id_code", ignore_index=True)
    y, g, s = (d[c].to_numpy() for c in ["y", "pred_grade", "referable_score"])
    w = bootstrap_weights(d["group_id"].to_numpy())
    allm = lambda ww: {**weighted_metrics(y, g, s, ww), **grade_metrics(y, g, ww)}
    point, boot = allm(np.ones((1, len(y)))), allm(w)
    ref = compute_metrics(y, g, s)                             # scikit-learn, as in training
    for k, v in {"qwk": ref["qwk"], "accuracy": ref["accuracy"], "macro_f1": ref["macro_f1"],
                 **{k: ref["referable"][k] for k in ("sensitivity", "specificity", "auc")},
                 **{f"recall_{c}": ref["per_class"][GRADE_NAMES[c]]["recall"] for c in range(5)}}.items():
        assert np.isclose(point[k][0], v), (k, point[k][0], v)
    ci = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
    counts = np.bincount(y, minlength=5)
    zero = d.loc[d["y"] == 0, "output"]
    r = {"n_images": len(d), "n_groups": int(d["group_id"].nunique()),
         "n_per_grade": counts.tolist(), "referable_share": float((y >= 2).mean()),
         "metrics": {k: {"value": float(point[k][0]), "ci95": ci(boot[k])} for k in point},
         "confusion_matrix": ref["confusion_matrix"],
         "referable_counts": {k: ref["referable"][k] for k in ("tp", "fn", "tn", "fp")},
         "grade0_outputs": {"n": len(zero), "mean": float(zero.mean()),
                            **{f"p{q}": float(np.percentile(zero, q)) for q in (5, 25, 50, 75, 95)},
                            "predicted_grades": np.bincount(g[y == 0], minlength=5).tolist()}}
    if target_mix is not None:
        iw = (target_mix / (counts / counts.sum()))[y]
        acc = lambda ww: ww @ (y == g) / ww.sum(1)
        r["reweighted_to_aptos_mix"] = {
            "qwk": {"value": float(weighted_qwk(y, g, iw[None])[0]), "ci95": ci(weighted_qwk(y, g, w * iw))},
            "accuracy": {"value": float(acc(iw[None])[0]), "ci95": ci(acc(w * iw))}}
    return r


def plot_grade0(aptos: pd.DataFrame, idrid: pd.DataFrame, cuts: list, out: Path) -> None:
    from src.evaluate import _plt

    plt = _plt()
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.4), sharex=True)
    bins = np.arange(-0.5, 4.51, 0.1)
    for ax, d, name, col in [(axes[0], aptos, "APTOS test", "#257de0"), (axes[1], idrid, "IDRiD", "#f47230")]:
        v = d.loc[d["y"] == 0, "output"]
        ax.hist(v.clip(bins[0], bins[-1]), bins=bins, weights=np.full(len(v), 100 / len(v)), color=col)
        for c in cuts:
            ax.axvline(c, color="#666666", lw=1, ls="--")
        ax.set_title(f"{name}: {len(v)} images with true grade 0", loc="left", fontweight="bold")
        ax.set_ylabel("% of images")
    axes[1].set_xlabel("Raw model output (dashed lines: cut points between predicted grades)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def write_markdown(r: dict, path: Path) -> None:
    sets = {"APTOS test": r["aptos_test"], "IDRiD, main result": r["idrid_main"],
            "IDRiD official test set": r["idrid_official_test"]}
    names = {"qwk": "QWK", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
             "sensitivity": "Referable sensitivity", "specificity": "Referable specificity",
             "auc": "Referable ROC-AUC", **{f"recall_{c}": f"Recall grade {c}" for c in range(5)}}
    cell = lambda m: f"{m['value']:.3f} ({m['ci95'][0]:.3f} to {m['ci95'][1]:.3f})"
    tab = lambda rows: df_to_markdown(pd.DataFrame(rows).set_index(list(rows[0])[0]))
    grid = lambda s: tab([{"True \\ Predicted": f"{c} {GRADE_NAMES[c]}",
                           **{str(p): v for p, v in enumerate(row)}}
                          for c, row in enumerate(s["confusion_matrix"])])
    rw, o, c = r["idrid_main"]["reweighted_to_aptos_mix"], r["overlap"], r["copies_within_idrid"]
    parts = [
        "# External validation on IDRiD",
        "Generated by `python -m src.external evaluate`. Plan: `configs/external_idrid.yaml`. "
        "95% bootstrap CIs in brackets.",
        tab([{"": "Images", **{k: s["n_images"] for k, s in sets.items()}},
             {"": "Images per grade 0-4", **{k: " / ".join(map(str, s["n_per_grade"])) for k, s in sets.items()}},
             {"": "Referable share", **{k: f"{s['referable_share'] * 100:.1f}%" for k, s in sets.items()}}]
            + [{"": n, **{k: cell(s["metrics"][m]) for k, s in sets.items()}} for m, n in names.items()]),
        f"IDRiD main result re-weighted to the APTOS test grade mix: QWK {cell(rw['qwk'])}, "
        f"accuracy {cell(rw['accuracy'])}.",
        f"Copies of APTOS images: {o['in_aptos']} of {o['n_idrid']} (highest similarity "
        f"{o['max_corr_to_aptos']:.3f}, threshold {o['threshold']}). Image sizes: "
        + ", ".join(f"{k} ({v})" for k, v in r["idrid_image_sizes"].items()) + ".",
        f"Copies within IDRiD: {c['pairs']} pairs, {c['pairs_with_different_grades']} with different grades, "
        f"{c['pairs_across_official_train_test']} across the official train and test sets. Each pair is "
        "resampled together in the bootstrap.",
        "## Raw model outputs for images with true grade 0",
        tab([{"Set": k, "Images": s["grade0_outputs"]["n"], "Mean": f"{s['grade0_outputs']['mean']:.2f}",
              **{q: f"{s['grade0_outputs'][q]:.2f}" for q in ("p5", "p25", "p50", "p75", "p95")},
              "Predicted grade 0 / 1 / 2 / 3 / 4": " / ".join(map(str, s["grade0_outputs"]["predicted_grades"]))}
             for k, s in sets.items()]),
        "## Confusion matrix, IDRiD main result", grid(r["idrid_main"]),
        "## Confusion matrix, IDRiD official test set", grid(r["idrid_official_test"]),
    ]
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def run_evaluate(out: Path) -> None:
    from src.evaluate import plot_confusion

    cfg = load_config(CONFIG)
    ext, results = cfg["external"], PROJECT_ROOT / "results"
    boot = load_json(results / "robustness.json")
    assert (boot["n_boot"], boot["seed"]) == (ext["bootstrap"]["resamples"], ext["bootstrap"]["seed"])
    split = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "split.csv")
    aptos = load_preds(results / "runs" / "final" / "preds_test.csv", split, "test")
    rep = pd.read_csv(out / "aptos_reproduction.csv").merge(aptos, on="id_code", validate="1:1")
    assert len(rep) == len(aptos) and np.allclose(rep["output_saved"], rep["output"], atol=1e-6)
    sanity = load_json(out / "sanity_check.json")
    assert sanity["passed"]

    d = pd.read_csv(out / "preds_idrid.csv")
    assert d["id_code"].is_unique and d["split"].value_counts().to_dict() == ext["expected_images"]
    assert (np.digitize(d["output"].clip(0, 4), ext["cuts"]) == d["pred_grade"]).all()
    main, test = d[~d["in_aptos"]], d[d["split"] == "test"]
    a = evaluate_set(aptos)
    for k, m in boot["test_ci"]["metrics"].items():            # same numbers as robustness.json
        assert np.allclose([m["value"], *m["ci95"]], [a["metrics"][k]["value"], *a["metrics"][k]["ci95"]]), k
    mix = np.array(a["n_per_grade"]) / a["n_images"]
    meta = pd.read_csv(results / "tables" / "eda_image_meta.csv")
    risk = meta[meta["resolution"] == ext["risk_size"]]
    sizes = (d["width"].astype(str) + "x" + d["height"].astype(str)).value_counts()
    pairs = pd.read_csv(out / "similar_pairs.csv")
    pairs = pairs[~pairs["a_is_aptos"] & (pairs["corr"] >= cfg["split"]["corr_threshold"])]
    label, part = d.set_index("id_code")["y"], d.set_index("id_code")["split"]
    pa, pb = pairs["image_a"], pairs["image_b"]
    r = {"sanity_check": sanity, "aptos_test": a, "idrid_main": evaluate_set(main, mix),
         "idrid_official_test": evaluate_set(test, mix),
         "overlap": {"n_idrid": len(d), "in_aptos": int(d["in_aptos"].sum()),
                     "in_aptos_official_test": int(test["in_aptos"].sum()),
                     "max_corr_to_aptos": float(d["best_aptos_corr"].max()),
                     "threshold": cfg["split"]["corr_threshold"]},
         "copies_within_idrid": {
             "pairs": len(pairs), "pairs_with_different_grades": int((label[pa].values != label[pb].values).sum()),
             "pairs_across_official_train_test": int((part[pa].values != part[pb].values).sum())},
         "idrid_image_sizes": {k: int(v) for k, v in sizes.items()},
         "aptos_images_of_risk_size": {"size": ext["risk_size"], "n_per_grade":
                                       np.bincount(risk["diagnosis"], minlength=5).tolist()}}
    save_json(r, out / "metrics.json")
    write_markdown(r, out / "external_idrid.md")
    plot_confusion(r["idrid_main"]["confusion_matrix"], "IDRiD", out / "cm_idrid.png")
    plot_grade0(aptos, main, ext["cuts"], out / "grade0_outputs.png")
    print((out / "external_idrid.md").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["predict", "evaluate"])
    ap.add_argument("--run-dir", help="folder with best.pt, config.yaml and preds_test.csv")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "results" / "external_idrid"))
    a = ap.parse_args()
    if a.stage == "predict":
        run_predict(Path(a.run_dir))
    else:
        run_evaluate(Path(a.out))


if __name__ == "__main__":
    main()
