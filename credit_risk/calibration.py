"""Probability calibration.

Class-weighted models over-state default probabilities. A lender needs a score
that means what it says (of loans scored 0.20, about one in five should
default), so we map raw scores to calibrated probabilities on held-out data.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .exceptions import ConfigurationError, ModelNotFittedError


class Calibrator:
    """Maps raw model scores to calibrated probabilities (isotonic or Platt)."""

    METHODS = ("isotonic", "platt")

    def __init__(self, method: str = "isotonic") -> None:
        if method not in self.METHODS:
            raise ConfigurationError(f"method must be one of {self.METHODS}")
        self._method = method
        self._mapper: Optional[object] = None

    @property
    def method(self) -> str:
        return self._method

    @property
    def is_fitted(self) -> bool:
        return self._mapper is not None

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self._method == "isotonic":
            self._mapper = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, y)
        else:
            self._mapper = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(scores), y)
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise ModelNotFittedError("Calibrator must be fitted before use.")
        if self._method == "isotonic":
            return np.asarray(self._mapper.predict(scores), dtype=float)
        return self._mapper.predict_proba(self._logit(scores))[:, 1]
