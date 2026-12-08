"""Risk classification and decision-support logic.

The classifier converts a calibrated default probability into Low / Medium /
High using two configurable thresholds. It *supports* a lending decision; it
never makes one: Medium and High cases are routed to a credit officer.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd

from .config import RISK_LEVELS, Settings
from .exceptions import ConfigurationError


class RiskClassifier:
    """Assigns risk bands from probabilities using thresholds ``t1 < t2``."""

    def __init__(self, t1: float = 0.10, t2: float = 0.30) -> None:
        self._t1, self._t2 = 0.0, 1.0
        self.set_thresholds(t1, t2)

    @property
    def t1(self) -> float:
        return self._t1

    @property
    def t2(self) -> float:
        return self._t2

    def set_thresholds(self, t1: float, t2: float) -> None:
        """Validate and set the thresholds (encapsulated so they can never be inconsistent)."""
        if not (0 < t1 < t2 < 1):
            raise ConfigurationError(f"Thresholds must satisfy 0 < t1 < t2 < 1 (got {t1}, {t2})")
        self._t1, self._t2 = float(t1), float(t2)

    def classify(self, p) -> pd.Categorical:
        """Risk band for each probability."""
        p = np.asarray(p, dtype=float)
        labels = np.select([p < self._t1, p < self._t2], ["Low", "Medium"], default="High")
        return pd.Categorical(labels, categories=list(RISK_LEVELS), ordered=True)

    @staticmethod
    def requires_review(categories) -> np.ndarray:
        """High-risk cases need a mandatory officer review; Medium cases are reviewed with the explanation."""
        return np.isin(np.asarray(categories, dtype=object), ["Medium", "High"])

    @staticmethod
    def cost_curve(y_true, p, cost_fn: float, cost_fp: float) -> pd.DataFrame:
        """Expected cost ``C(t) = cost_fn * FN(t) + cost_fp * FP(t)`` over a grid of thresholds."""
        y = np.asarray(y_true).astype(int)
        p = np.asarray(p, dtype=float)
        rows = []
        for t in np.round(np.arange(0.02, 0.98, 0.01), 2):
            pred = p >= t
            fn = int(((~pred) & (y == 1)).sum())
            fp = int((pred & (y == 0)).sum())
            tp = int((pred & (y == 1)).sum())
            rows.append({"threshold": t, "cost": cost_fn * fn + cost_fp * fp, "FN": fn, "FP": fp,
                         "precision": tp / (tp + fp) if (tp + fp) else np.nan,
                         "flagged_share": pred.mean()})
        return pd.DataFrame(rows)

    @classmethod
    def fit_thresholds(cls, y_true, p, settings: Settings) -> Tuple["RiskClassifier", pd.DataFrame]:
        """Choose thresholds from validation data.

        * ``t1`` (Low/Medium) is the threshold with the lowest expected cost.
        * ``t2`` (Medium/High) is the first threshold above ``t1`` at which at
          least ``precision_target`` of flagged borrowers really default.
        Falls back to the configured defaults if the data gives no usable pair.
        """
        curve = cls.cost_curve(y_true, p, settings.cost_fn, settings.cost_fp)
        t1 = float(curve.loc[curve["cost"].idxmin(), "threshold"])
        above = curve[(curve["threshold"] > t1) & (curve["precision"] >= settings.precision_target)]
        t2 = float(above["threshold"].iloc[0]) if not above.empty else min(t1 + 0.20, 0.95)
        if not (0 < t1 < t2 < 1):
            t1, t2 = settings.default_t1, settings.default_t2
        return cls(t1, t2), curve
