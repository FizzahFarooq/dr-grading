"""Metrics and figures (PROJECT_SPEC Section 13, course scope).

QWK (primary), accuracy, macro-F1, per-class precision/recall, confusion matrix
(counts + row-normalised), and the clinical binary task: referable DR
(grade >= 2) sensitivity, specificity and ROC-AUC.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve)

from src.thresholds import qwk

GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]


def predict(model, loader, device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    """Raw model outputs (N,) for regression or (N, 5) logits, plus labels."""
    import torch   # local import: metrics/tables work without torch installed

    model.eval()
    outs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                out = model(x)
            outs.append(out.float().cpu())
            ys.append(y)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy().astype(int)


def to_grades_and_score(outputs: np.ndarray, task: str, cuts=None,
                        referable_min: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Grades 0-4 and a continuous referable-DR score.

    regression:     grade = thresholded output; score = the output itself
    classification: grade = argmax; score = P(grade >= 2) = sum of softmax 2..4
    """
    if task == "regression":
        from src.thresholds import DEFAULT, apply_thresholds
        pred = np.clip(outputs, 0, 4)
        return apply_thresholds(pred, cuts or DEFAULT), pred
    e = np.exp(outputs - outputs.max(1, keepdims=True))
    p = e / e.sum(1, keepdims=True)
    return p.argmax(1), p[:, referable_min:].sum(1)


def compute_metrics(y: np.ndarray, grades: np.ndarray, score: np.ndarray,
                    referable_min: int = 2, referable_cut: float | None = None) -> dict:
    prec, rec, _, sup = precision_recall_fscore_support(y, grades, labels=range(5),
                                                        zero_division=0)
    yb = (y >= referable_min).astype(int)
    pb = (grades >= referable_min).astype(int)
    tp, fn = int(((pb == 1) & (yb == 1)).sum()), int(((pb == 0) & (yb == 1)).sum())
    tn, fp = int(((pb == 0) & (yb == 0)).sum()), int(((pb == 1) & (yb == 0)).sum())
    m = {
        "n": int(len(y)),
        "qwk": qwk(y, grades),
        "accuracy": float(accuracy_score(y, grades)),
        "macro_f1": float(f1_score(y, grades, average="macro", labels=range(5), zero_division=0)),
        "per_class": {GRADE_NAMES[c]: {"precision": float(prec[c]), "recall": float(rec[c]),
                                       "support": int(sup[c])} for c in range(5)},
        "confusion_matrix": confusion_matrix(y, grades, labels=range(5)).tolist(),
        "referable": {
            "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1),
            "auc": float(roc_auc_score(yb, score)) if 0 < yb.sum() < len(yb) else float("nan"),
            "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        },
    }
    return m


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
                         "axes.spines.right": False, "axes.axisbelow": True})
    return plt


def plot_confusion(cm: list, title: str, out: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plt()
    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, data, sub in [(axes[0], cm, "counts"), (axes[1], norm * 100, "row %")]:
        ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                v = data[i, j]
                ax.text(j, i, f"{v:.0f}" if sub == "counts" else f"{v:.0f}%", ha="center",
                        va="center", fontsize=8.5, color="white" if norm[i, j] >= 0.5 else "#191919")
        ax.set_xticks(range(5), GRADE_NAMES, rotation=30)
        ax.set_yticks(range(5), GRADE_NAMES)
        ax.set_xlabel("Predicted grade")
        ax.set_ylabel("True grade")
        ax.set_title(f"{title} ({sub})", loc="left", fontweight="bold")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_roc(y: np.ndarray, score: np.ndarray, auc: float, title: str, out: Path,
             referable_min: int = 2) -> None:
    plt = _plt()
    fpr, tpr, _ = roc_curve((y >= referable_min).astype(int), score)
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color="#c2c2c2", lw=1, ls="--")
    ax.plot(fpr, tpr, color="#257de0", lw=2)
    ax.text(0.55, 0.1, f"AUC = {auc:.3f}", color="#191919")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.grid(color="#e7e7e7")
    ax.set_title(title, loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_curves(hist, title: str, out: Path) -> None:
    """Loss and QWK vs epoch, train vs val (learning-curve diagnosis, Unit 2)."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, key, name in [(axes[0], "loss", "Loss"), (axes[1], "qwk", "QWK")]:
        ax.plot(hist["epoch"], hist[f"train_{key}"], color="#257de0", lw=2, marker="o", ms=4,
                label="train")
        ax.plot(hist["epoch"], hist[f"val_{key}"], color="#f47230", lw=2, marker="o", ms=4,
                label="validation")
        ax.set_xlabel("Epoch")
        ax.set_title(name, loc="left", fontweight="bold")
        ax.grid(color="#e7e7e7")
        ax.legend(frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
