"""Loss functions (PROJECT_SPEC Section 9).

regression     -> SmoothL1 on the grade as a number, optionally weighted per
                  sample by its class weight (weighted mean)
classification -> CrossEntropy with label smoothing and class weights

Class weights are computed from the TRAIN split only (no leakage).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedSmoothL1(nn.Module):
    """SmoothL1 (Huber, beta=1): quadratic for small errors, linear for large
    ones, so a few badly-labelled images (APTOS has label noise) do not
    dominate the gradient the way they would under MSE."""

    def __init__(self, class_weights: torch.Tensor | None):
        super().__init__()
        self.register_buffer("w", class_weights if class_weights is not None else None)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = F.smooth_l1_loss(pred.float(), target.float(), reduction="none")
        if self.w is None:
            return loss.mean()
        w = self.w[target.long().clamp(0, len(self.w) - 1)]
        return (loss * w).sum() / w.sum()


def build_loss(cfg: dict, class_weights: torch.Tensor | None) -> nn.Module:
    use_w = cfg["loss"]["imbalance"] == "weighted_loss"
    w = class_weights if use_w else None
    if cfg["model"]["task"] == "regression":
        return WeightedSmoothL1(w)
    return nn.CrossEntropyLoss(weight=w, label_smoothing=cfg["loss"]["label_smoothing"])
