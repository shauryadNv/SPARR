"""Predicting failure a few ticks into a contact, before the trial times out.

Logistic regression (numpy only) on where the plug touched down relative to
the hole and what the force sensor saw. Fitted offline by the library builder
on a run's own successes and failures; the decision threshold is picked from
out-of-fold predictions, grouped by run, as the lowest that still meets the
target precision -- so it fires only when confident.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .features import Calibration, TrialFeatures

FEATURE_NAMES = (
    "lateral_x_mm", "lateral_y_mm", "lateral_mm", "height_above_seat_mm", "descent_mm",
    "force_x_n", "force_y_n", "force_z_n", "force_lateral_n",
)


def contact_features(features: TrialFeatures, t: int, contact_steps: int,
                     calibration: Calibration) -> Optional[np.ndarray]:
    """The predictor's input at observation ``t``, ``contact_steps`` ticks into a contact."""
    first = t - (contact_steps - 1)
    if first < 0 or t >= len(features.tip):
        return None
    tip = features.tip[t]
    lateral = (tip[:2] - np.asarray(calibration.hole_xy)) * 1e3
    force = features.force[t]
    x = np.array([
        lateral[0], lateral[1], float(np.linalg.norm(lateral)),
        (tip[2] - calibration.seated_height) * 1e3,
        (features.tip[first, 2] - tip[2]) * 1e3,
        force[0], force[1], force[2], float(np.linalg.norm(force[:2])),
    ])
    return x if np.all(np.isfinite(x)) else None


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_logistic(x: np.ndarray, y: np.ndarray, *, l2: float = 1.0,
                 iterations: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Newton's method on standardized features. Returns (mean, scale, weights, bias)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-9] = 1.0
    xb = np.hstack([(x - mean) / scale, np.ones((len(x), 1))])
    penalty = np.full(xb.shape[1], float(l2))
    penalty[-1] = 0.0  # the bias is not shrunk
    w = np.zeros(xb.shape[1])
    for _ in range(iterations):
        p = _sigmoid(xb @ w)
        gradient = xb.T @ (p - y) + penalty * w
        hessian = xb.T @ (xb * (p * (1 - p))[:, None]) + np.diag(penalty + 1e-9)
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return mean, scale, w[:-1], float(w[-1])


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve (Mann-Whitney), ties averaged."""
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels, bool)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels].sum() - positives * (positives + 1) / 2)
                 / (positives * negatives))


def pick_threshold(scores: np.ndarray, labels: np.ndarray, target_precision: float,
                   min_flagged: int = 10) -> Optional[tuple[float, float, float]]:
    """Lowest threshold whose flagged set has the target precision.

    Returns (threshold, precision, recall), or None if no threshold reaches it.
    """
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels, bool)
    best: Optional[tuple[float, float, float]] = None
    positives = max(int(labels.sum()), 1)
    for threshold in np.unique(scores)[::-1]:
        flagged = scores >= threshold
        count = int(flagged.sum())
        if count < min_flagged:
            continue
        precision = float(labels[flagged].mean())
        if precision >= target_precision:
            best = (float(threshold), precision, float(labels[flagged].sum()) / positives)
    return best


@dataclass(frozen=True)
class FailurePredictor:
    contact_steps: int
    mean: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    threshold: float
    target_precision: float
    #: Out-of-fold estimates at ``threshold`` (folds grouped by run).
    cv_precision: float
    cv_recall: float
    cv_auc: float
    failures: int
    successes: int
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def probability(self, x: Sequence[float]) -> float:
        z = (np.asarray(x, np.float64) - np.asarray(self.mean)) / np.asarray(self.scale)
        return float(_sigmoid(np.asarray(z @ np.asarray(self.weights) + self.bias)))

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FailurePredictor":
        values = dict(data)
        for key in ("mean", "scale", "weights", "feature_names"):
            values[key] = tuple(values[key])
        return cls(**values)

    def describe(self) -> str:
        return (f"failure predictor at {self.contact_steps} contact ticks: threshold "
                f"{self.threshold:.2f} -> precision {self.cv_precision:.0%}, recall "
                f"{self.cv_recall:.0%} (AUC {self.cv_auc:.2f}; {self.failures} failures, "
                f"{self.successes} successes)")


def fit_predictor(
    x: np.ndarray,
    failed: np.ndarray,
    groups: Sequence[str],
    *,
    contact_steps: int,
    target_precision: float = 0.9,
    folds: int = 5,
    min_examples: int = 10,
    seed: int = 0,
) -> tuple[Optional[FailurePredictor], str]:
    """Fit on all rows; estimate precision/recall out of fold. Returns (model, note)."""
    x = np.asarray(x, np.float64)
    failed = np.asarray(failed, bool)
    if int(failed.sum()) < min_examples or int((~failed).sum()) < min_examples:
        return None, (f"too few examples to fit a failure predictor "
                      f"({int(failed.sum())} failures, {int((~failed).sum())} successes; "
                      f"need {min_examples} of each)")
    rng = np.random.default_rng(seed)
    names = np.asarray(list(groups))
    unique = rng.permutation(np.unique(names))
    if len(unique) >= folds:
        fold_of_group = {g: i % folds for i, g in enumerate(unique)}
        fold = np.asarray([fold_of_group[g] for g in names])
    else:
        fold = rng.permutation(np.arange(len(x)) % folds)
    scores = np.full(len(x), np.nan)
    for k in range(folds):
        test = fold == k
        train = ~test
        if not test.any() or failed[train].all() or not failed[train].any():
            continue
        mean, scale, w, b = fit_logistic(x[train], failed[train])
        scores[test] = _sigmoid(((x[test] - mean) / scale) @ w + b)
    valid = np.isfinite(scores)
    picked = pick_threshold(scores[valid], failed[valid], target_precision)
    area = auc(scores[valid], failed[valid])
    if picked is None:
        return None, (f"no threshold reaches {target_precision:.0%} precision out of fold "
                      f"(AUC {area:.2f}); the predictor would not be confident enough")
    threshold, precision, recall = picked
    mean, scale, w, b = fit_logistic(x, failed)
    model = FailurePredictor(
        contact_steps=int(contact_steps), mean=tuple(mean), scale=tuple(scale),
        weights=tuple(w), bias=b, threshold=threshold, target_precision=float(target_precision),
        cv_precision=precision, cv_recall=recall, cv_auc=area,
        failures=int(failed.sum()), successes=int((~failed).sum()),
    )
    return model, model.describe()
