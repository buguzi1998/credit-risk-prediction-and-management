"""Model evaluation: metrics beyond accuracy, curves and bootstrap intervals."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)


@dataclass
class EvaluationResult:
    """Everything the dashboard needs to show about one model."""

    model_name: str
    metrics: Dict[str, float]
    threshold: float
    confusion: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    precision_curve: np.ndarray
    recall_curve: np.ndarray
    calib_observed: np.ndarray
    calib_predicted: np.ndarray
    ci: Dict[str, Tuple[float, float]] = field(default_factory=dict)


class ModelEvaluator:
    """Computes metrics for predicted default probabilities."""

    def __init__(self, n_bootstrap: int = 200, random_state: int = 42) -> None:
        self._n_boot = n_bootstrap
        self._rng_seed = random_state

    @staticmethod
    def best_f1_threshold(y_true: np.ndarray, p: np.ndarray) -> float:
        """Threshold that maximises F1 (used as the decision point for precision/recall)."""
        prec, rec, thr = precision_recall_curve(y_true, p)
        f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
        return float(thr[int(np.argmax(f1))]) if len(thr) else 0.5

    @staticmethod
    def ks_statistic(y_true: np.ndarray, p: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, p)
        return float(np.max(tpr - fpr))

    def _bootstrap(self, y: np.ndarray, p: np.ndarray, func) -> Tuple[float, float]:
        rng = np.random.default_rng(self._rng_seed)
        values = []
        n = len(y)
        for _ in range(self._n_boot):
            idx = rng.integers(0, n, n)
            if y[idx].min() == y[idx].max():
                continue
            values.append(func(y[idx], p[idx]))
        lo, hi = np.percentile(values, [2.5, 97.5])
        return float(lo), float(hi)

    def evaluate(self, name: str, y_true: Iterable, p: Iterable, threshold: float = 0.5) -> EvaluationResult:
        """Evaluate calibrated probabilities ``p`` against true labels."""
        y = np.asarray(y_true).astype(int)
        p = np.asarray(p, dtype=float)
        pred = (p >= threshold).astype(int)
        auc = roc_auc_score(y, p)
        fpr, tpr, _ = roc_curve(y, p)
        prec_c, rec_c, _ = precision_recall_curve(y, p)
        obs, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        metrics = {
            "ROC-AUC": auc,
            "PR-AUC": average_precision_score(y, p),
            "Gini": 2 * auc - 1,
            "KS": self.ks_statistic(y, p),
            "Brier": brier_score_loss(y, p),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "Accuracy": accuracy_score(y, pred),
        }
        ci = {"ROC-AUC": self._bootstrap(y, p, roc_auc_score),
              "PR-AUC": self._bootstrap(y, p, average_precision_score)}
        return EvaluationResult(name, metrics, float(threshold), confusion_matrix(y, pred, labels=[0, 1]),
                                fpr, tpr, prec_c, rec_c, obs, mean_pred, ci)

    @staticmethod
    def compare(results: Iterable[EvaluationResult]) -> pd.DataFrame:
        """One row per model, best PR-AUC first."""
        rows = []
        for r in results:
            row = {"Model": r.model_name, **{k: round(v, 4) for k, v in r.metrics.items()}}
            lo, hi = r.ci["PR-AUC"]
            row["PR-AUC 95% CI"] = f"{lo:.3f} - {hi:.3f}"
            rows.append(row)
        return pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
