"""Collect results/runs/*/ into experiment tables.

    python -m src.summarize            -> results/tables/<experiment>.md + all_experiments.{md,csv}

Validation metrics are recomputed from each run's saved predictions
(preds_val.csv), so every number is traceable to a file and computed the same
way for every run:
    regression     -> default cuts [0.5, 1.5, 2.5, 3.5] (no tuning on val)
    classification -> argmax
The tuned-threshold QWK is the cross-fitted value (tuned on one half of val,
scored on the other), taken from metrics.json.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import compute_metrics
from src.thresholds import DEFAULT, apply_thresholds
from src.utils import PROJECT_ROOT, df_to_markdown, load_config, load_json


def val_metrics(run: Path, task: str) -> dict:
    p = pd.read_csv(run / "preds_val.csv")
    y = p["y"].to_numpy()
    if task == "regression":
        out = np.clip(p["output"].to_numpy(), 0, 4)
        grades, score = apply_thresholds(out, DEFAULT), out
    else:
        logits = p[[c for c in p.columns if c.startswith("logit_")]].to_numpy()
        e = np.exp(logits - logits.max(1, keepdims=True))
        prob = e / e.sum(1, keepdims=True)
        grades, score = prob.argmax(1), prob[:, 2:].sum(1)
    return compute_metrics(y, grades, score)


def collect(results: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((results / "runs").glob("*/metrics.json")):
        m = load_json(f)
        if m["run"].startswith("smoke_") or m.get("eval_split") != "val":
            continue
        v = val_metrics(f.parent, m["task"])
        rows.append({
            "experiment": m.get("experiment", ""), "run": m["run"],
            "baseline_run": m.get("baseline_run"), "model": m["model"],
            "task": m["task"], "strategy": m["strategy"], "lr_schedule": m["lr_schedule"],
            "dropout": m["dropout"],
            "val_qwk": round(v["qwk"], 4),
            "val_qwk_tuned_cuts_crossfit": round(m["val_qwk_optimised_crossfit"], 4)
            if "val_qwk_optimised_crossfit" in m else None,
            "val_accuracy": round(v["accuracy"], 4), "val_macro_f1": round(v["macro_f1"], 4),
            "referable_auc": round(v["referable"]["auc"], 4),
            "referable_sens": round(v["referable"]["sensitivity"], 4),
            "referable_spec": round(v["referable"]["specificity"], 4),
            "params_M": round(m["parameters"]["total"] / 1e6, 2),
            "train_min": round(m["train_seconds"] / 60, 1),
            "epochs_run": m["epochs_run"], "best_epoch": m["best_epoch"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    results = Path(load_config(PROJECT_ROOT / "configs" / "base.yaml")["paths"]["results_dir"])
    df = collect(results)
    out = results / "tables"
    out.mkdir(parents=True, exist_ok=True)
    if df.empty:
        print("no finished runs yet")
        return
    note = ("Validation set (n = 548). val_qwk: default cuts (regression) or argmax "
            "(classification), recomputed from preds_val.csv. val_qwk_tuned_cuts_crossfit: "
            "thresholds tuned on one half of val, scored on the other half.\n\n")
    for exp, g in df.groupby("experiment"):
        base = set(g["baseline_run"].dropna())        # reference arm from an earlier experiment
        g = pd.concat([df[df["run"].isin(base)], g]).drop_duplicates("run")
        (out / f"{exp}.md").write_text(f"# {exp}\n\n{note}" + df_to_markdown(g.set_index("run")) + "\n",
                                       encoding="utf-8")
    df.to_csv(out / "all_experiments.csv", index=False)
    (out / "all_experiments.md").write_text("# All experiments (validation)\n\n" + note
                                            + df_to_markdown(df.set_index("run")) + "\n",
                                            encoding="utf-8")
    print(df.drop(columns=["task", "strategy", "lr_schedule", "dropout"]).to_string(index=False))


if __name__ == "__main__":
    main()
