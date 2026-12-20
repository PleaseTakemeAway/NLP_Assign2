"""Predictive-performance metrics shared by every Phase A model.

- multiclass (OneStopEnglish, HateXplain): argmax prediction; accuracy, macro-F1,
  one-vs-rest macro AUROC, per-class F1. Model selection uses macro-F1.
- multilabel (UNFAIR-ToS): per-label decision thresholds tuned on validation
  (same procedure for every model), then micro-F1, macro-F1, macro AUROC over labels,
  per-label F1. Model selection uses micro-F1 (macro-F1 is dominated by labels with
  very few positives, e.g. 7 Arbitration clauses in test).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
SELECTION_METRIC = {"multiclass": "macro_f1", "multilabel": "micro_f1"}


def tune_thresholds(y_true: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Per-label threshold maximizing validation F1 (ties -> closest to 0.5)."""
    thresholds = []
    for j in range(y_true.shape[1]):
        scores = [f1_score(y_true[:, j], proba[:, j] >= t, zero_division=0) for t in THRESHOLD_GRID]
        best = max(scores)
        candidates = [t for t, s in zip(THRESHOLD_GRID, scores) if s == best]
        thresholds.append(min(candidates, key=lambda t: abs(t - 0.5)))
    return np.asarray(thresholds)


def evaluate(task: str, y_true: np.ndarray, proba: np.ndarray, class_names: list[str],
             thresholds: np.ndarray | None = None) -> dict[str, float]:
    if task == "multiclass":
        pred = proba.argmax(axis=1)
        out = {
            "accuracy": accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
            # Binary: sklearn expects the positive-class score as a 1-d array.
            "auroc_macro": (roc_auc_score(y_true, proba[:, 1]) if proba.shape[1] == 2 else
                            roc_auc_score(y_true, proba, multi_class="ovr", average="macro",
                                          labels=list(range(len(class_names))))),
        }
        per_class = f1_score(y_true, pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    elif task == "multilabel":
        if thresholds is None:
            raise ValueError("multilabel evaluation needs thresholds tuned on validation")
        pred = proba >= thresholds
        has_both = [j for j in range(y_true.shape[1]) if 0 < y_true[:, j].sum() < len(y_true)]
        out = {
            "micro_f1": f1_score(y_true, pred, average="micro", zero_division=0),
            "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
            "auroc_macro": float(np.mean([roc_auc_score(y_true[:, j], proba[:, j]) for j in has_both])),
        }
        per_class = f1_score(y_true, pred, average=None, zero_division=0)
    else:
        raise ValueError(task)
    out.update({f"f1__{c}": float(v) for c, v in zip(class_names, per_class)})
    return {k: float(v) for k, v in out.items()}
