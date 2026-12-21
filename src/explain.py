"""Grad-CAM heatmaps for the final model (PROJECT_SPEC Section 14, course scope).

    python -m src.explain --run final

For each grade 0-4, one correctly and one incorrectly graded TEST image is
picked at random (seed 42) from preds_test.csv. Each row of the grid shows:
cropped retina | model input (Ben Graham) | Grad-CAM overlay | true vs predicted.

Grad-CAM weights the last convolutional feature maps by the gradient of the
output with respect to them, so the heatmap marks regions that *increase* the
output. For the regression head the output is the predicted grade, so a hot
spot means "this region pushes the grade up". For grade-0 images this
highlights weak evidence of disease, which is hard to interpret; the report
discusses this.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.dataset import eval_transforms
from src.evaluate import GRADE_NAMES
from src.models import build_model
from src.utils import get_device, load_config, set_seed


class OutputAs2D(nn.Module):
    """pytorch-grad-cam expects (B, n_outputs); the regression model returns (B,)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out.unsqueeze(1) if out.ndim == 1 else out


def target_layer(model) -> nn.Module:
    name = model.name
    b = model.backbone
    if name.startswith("efficientnet"):
        return b.conv_head            # last convolution (1x1, 1536 channels, 12x12 at 384 px)
    if name.startswith("resnet"):
        return b.layer4[-1]
    if name.startswith("densenet"):
        return b.features.denseblock4
    return b.blocks[-1]


def pick_cases(preds: pd.DataFrame, seed: int) -> list[tuple[int, str, pd.Series]]:
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(5):
        sub = preds[preds["y"] == g]
        for kind, cand in [("correct", sub[sub["pred_grade"] == g]),
                           ("incorrect", sub[sub["pred_grade"] != g])]:
            if len(cand):
                rows.append((g, kind, cand.iloc[int(rng.integers(len(cand)))]))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="final")
    ap.add_argument("--run-dir", default=None,
                    help="folder with best.pt, config.yaml, preds_test.csv (default results/runs/<run>)")
    args = ap.parse_args()

    base = load_config("configs/base.yaml")
    run = Path(args.run_dir) if args.run_dir else Path(base["paths"]["results_dir"]) / "runs" / args.run
    cfg = load_config(run / "config.yaml")
    cfg["paths"] = base["paths"]          # data locations of *this* machine/kernel
    set_seed(cfg["seed"])
    device = get_device()

    model = build_model({**cfg, "model": {**cfg["model"], "pretrained": False}})
    state = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    preds = pd.read_csv(run / "preds_test.csv")
    cases = pick_cases(preds, cfg["seed"])
    proc = Path(cfg["paths"]["processed_dir"])
    size = cfg["data"]["img_size"]
    tf = eval_transforms()
    cam = GradCAM(model=OutputAs2D(model), target_layers=[target_layer(model)])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(cases), 3, figsize=(8.4, 2.9 * len(cases)))
    axes = np.atleast_2d(axes)
    for r, (g, kind, row) in enumerate(cases):
        raw = cv2.cvtColor(cv2.imread(str(proc / f"{size}_raw" / f"{row.id_code}.png")), cv2.COLOR_BGR2RGB)
        inp = cv2.cvtColor(cv2.imread(str(proc / str(size) / f"{row.id_code}.png")), cv2.COLOR_BGR2RGB)
        x = tf(image=inp)["image"].unsqueeze(0).to(device)
        tgt = 0 if cfg["model"]["task"] == "regression" else int(row.pred_grade)
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(tgt)])[0]
        mask = raw.sum(2) > 0
        heat = heat * mask                                   # no heat outside the retina
        overlay = show_cam_on_image(raw.astype(np.float32) / 255.0, heat, use_rgb=True,
                                    image_weight=0.55)
        extra = f"output {row.output:.2f}" if "output" in row else ""
        titles = [f"{row.id_code[:8]} · {kind}", "Model input (Ben Graham)",
                  f"true {g} {GRADE_NAMES[g]} → pred {int(row.pred_grade)} {GRADE_NAMES[int(row.pred_grade)]}"
                  + (f"\n{extra}" if extra else "")]
        for c, (im, t) in enumerate(zip([raw, inp, overlay], titles)):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(t, fontsize=8, color="#191919" if kind == "correct" or c != 2 else "#c0392b")
    fig.suptitle("Grad-CAM on held-out test images: one correct and one incorrect case per grade",
                 x=0.01, y=0.998, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.subplots_adjust(top=1 - 0.7 / fig.get_size_inches()[1])   # room for the title
    out = Path(base["paths"]["results_dir"]) / "figures" / "gradcam_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    pd.DataFrame([{"grade": g, "kind": k, "id_code": r.id_code, "pred_grade": int(r.pred_grade)}
                  for g, k, r in cases]).to_csv(out.with_suffix(".csv"), index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
