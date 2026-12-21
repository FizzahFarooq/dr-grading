"""Cut points that turn a continuous regression output into a grade 0-4.

Default cuts [0.5, 1.5, 2.5, 3.5] = rounding. Because QWK, not MSE, is the
target metric, and the classes are imbalanced, slightly shifted cuts usually
score higher. They are tuned with Nelder-Mead on validation predictions.

Honest reporting: a threshold tuned and scored on the same images is
optimistic. `crossfit_qwk` fits on one half of validation and scores on the
other (and vice versa), and that number is what the tables report.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score

DEFAULT = [0.5, 1.5, 2.5, 3.5]


def apply_thresholds(pred: np.ndarray, cuts) -> np.ndarray:
    return np.digitize(pred, np.sort(np.asarray(cuts))).astype(int)


def qwk(y: np.ndarray, grades: np.ndarray) -> float:
    return float(cohen_kappa_score(y, grades, weights="quadratic"))


def optimise_thresholds(pred: np.ndarray, y: np.ndarray, init=DEFAULT) -> list[float]:
    """Maximise QWK over 4 sorted cut points (Nelder-Mead, derivative-free:
    QWK is a step function of the cuts, so gradients are useless)."""
    res = minimize(lambda c: -qwk(y, apply_thresholds(pred, c)), np.asarray(init, float),
                   method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 2000})
    return sorted(float(c) for c in res.x)


def crossfit_qwk(pred: np.ndarray, y: np.ndarray, seed: int = 42) -> float:
    """2-fold cross-fitted QWK: thresholds never scored on the images they were tuned on."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    halves = [[], []]
    for c in np.unique(y):                      # stratified halves
        members = rng.permutation(idx[y == c])
        halves[0] += list(members[::2])
        halves[1] += list(members[1::2])
    a, b = np.array(halves[0]), np.array(halves[1])
    out = np.empty(len(y), dtype=int)
    out[b] = apply_thresholds(pred[b], optimise_thresholds(pred[a], y[a]))
    out[a] = apply_thresholds(pred[a], optimise_thresholds(pred[b], y[b]))
    return qwk(y, out)
