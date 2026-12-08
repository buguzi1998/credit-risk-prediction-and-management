"""Predictive models.

``BaseModel`` is an abstract class that fixes the interface (``fit``,
``predict_proba``, ``feature_importance``) and implements everything the models
have in common. Each algorithm is a small subclass that only says *how to build
its estimator* and *how to report feature importance*. Because every model
honours the same interface, the pipeline can treat them interchangeably
(polymorphism).
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .exceptions import ConfigurationError, ModelNotFittedError

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract default-probability model."""

    name: str = "Base model"
    param_distributions: Dict[str, List[Any]] = {}

    def __init__(self, random_state: int = 42, **params: Any) -> None:
        self._random_state = random_state
        self._params = params
        self._estimator: Optional[Any] = None
        self._feature_names: List[str] = []
        self.best_params_: Optional[Dict[str, Any]] = None

    # ---- hooks each subclass must provide (abstraction) ----------------------
    @abstractmethod
    def _build_estimator(self) -> Any:
        """Return a fresh, unfitted scikit-learn estimator."""

    @abstractmethod
    def _importance(self) -> np.ndarray:
        """Return one non-negative importance value per feature."""

    # ---- hooks subclasses may override ---------------------------------------
    def _fit_kwargs(self, y: pd.Series) -> Dict[str, Any]:
        """Extra keyword arguments for ``estimator.fit`` (e.g. sample weights)."""
        return {}

    # ---- shared behaviour -----------------------------------------------------
    @property
    def is_fitted(self) -> bool:
        return self._estimator is not None

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise ModelNotFittedError(f"{self.name} must be fitted before use.")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        """Train on features ``X`` and 0/1 labels ``y``."""
        estimator = self._build_estimator()
        estimator.fit(X, y, **self._fit_kwargs(y))
        self._estimator = estimator
        self._feature_names = list(X.columns)
        logger.info("%s trained on %d rows", self.name, len(X))
        return self

    def tune(self, X: pd.DataFrame, y: pd.Series, n_iter: int = 6, cv: int = 3) -> "BaseModel":
        """Random-search hyperparameters (scored by PR-AUC) and keep the best model."""
        if not self.param_distributions:
            return self.fit(X, y)
        search = RandomizedSearchCV(
            self._build_estimator(), self.param_distributions, n_iter=n_iter,
            scoring="average_precision", random_state=self._random_state,
            cv=StratifiedKFold(cv, shuffle=True, random_state=self._random_state), n_jobs=-1)
        search.fit(X, y, **self._fit_kwargs(y))
        self._estimator = search.best_estimator_
        self._feature_names = list(X.columns)
        self.best_params_ = search.best_params_
        logger.info("%s tuned: %s", self.name, self.best_params_)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return the probability of default (class 1) for each row."""
        self._require_fitted()
        return self._estimator.predict_proba(X[self._feature_names])[:, 1]

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Return 0/1 predictions using ``threshold`` on the probability."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def feature_importance(self) -> pd.Series:
        """Feature importance, normalised to sum to 1 and sorted high to low."""
        self._require_fitted()
        values = np.abs(np.asarray(self._importance(), dtype=float))
        total = values.sum() or 1.0
        return pd.Series(values / total, index=self._feature_names).sort_values(ascending=False)

    def __repr__(self) -> str:
        state = "fitted" if self.is_fitted else "not fitted"
        return f"<{self.__class__.__name__} '{self.name}' ({state})>"


class LogisticModel(BaseModel):
    """Transparent scorecard baseline: coefficients are easy to explain."""

    name = "Logistic regression"
    param_distributions = {"C": [0.01, 0.1, 1.0, 10.0]}

    def _build_estimator(self) -> LogisticRegression:
        params = {"C": 1.0, "max_iter": 1000, "class_weight": "balanced", **self._params}
        return LogisticRegression(random_state=self._random_state, **params)

    def _importance(self) -> np.ndarray:
        return self._estimator.coef_[0]

    def coefficients(self) -> pd.Series:
        """Signed coefficients (positive = raises default risk)."""
        self._require_fitted()
        return pd.Series(self._estimator.coef_[0], index=self._feature_names).sort_values()


class DecisionTreeModel(BaseModel):
    """Readable rule-like model."""

    name = "Decision tree"
    param_distributions = {"max_depth": [3, 4, 5, 6, 8], "min_samples_leaf": [20, 50, 100]}

    def _build_estimator(self) -> DecisionTreeClassifier:
        params = {"max_depth": 5, "min_samples_leaf": 50, "class_weight": "balanced", **self._params}
        return DecisionTreeClassifier(random_state=self._random_state, **params)

    def _importance(self) -> np.ndarray:
        return self._estimator.feature_importances_


class RandomForestModel(BaseModel):
    """Average of many decorrelated trees; robust and non-linear."""

    name = "Random forest"
    param_distributions = {"n_estimators": [200, 300], "max_depth": [6, 8, 12, None],
                           "min_samples_leaf": [5, 10, 20]}

    def _build_estimator(self) -> RandomForestClassifier:
        params = {"n_estimators": 300, "min_samples_leaf": 10, "max_depth": 12,
                  "class_weight": "balanced_subsample", "n_jobs": -1, **self._params}
        return RandomForestClassifier(random_state=self._random_state, **params)

    def _importance(self) -> np.ndarray:
        return self._estimator.feature_importances_


class GradientBoostingModel(BaseModel):
    """Trees built sequentially to correct earlier errors; often strongest on tabular data."""

    name = "Gradient boosting"
    param_distributions = {"n_estimators": [100, 200, 300], "learning_rate": [0.03, 0.05, 0.1],
                           "max_depth": [2, 3, 4]}

    def _build_estimator(self) -> GradientBoostingClassifier:
        params = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3,
                  "subsample": 0.8, **self._params}
        return GradientBoostingClassifier(random_state=self._random_state, **params)

    def _fit_kwargs(self, y: pd.Series) -> Dict[str, Any]:
        # Overrides the hook: this estimator has no class_weight option, so we
        # balance the classes with per-row sample weights instead.
        return {"sample_weight": compute_sample_weight("balanced", y)}

    def _importance(self) -> np.ndarray:
        return self._estimator.feature_importances_


class ModelFactory:
    """Creates models by name so new algorithms can be added in one line."""

    _registry = {cls.name: cls for cls in
                 (LogisticModel, DecisionTreeModel, RandomForestModel, GradientBoostingModel)}

    @classmethod
    def available(cls) -> List[str]:
        return list(cls._registry)

    @classmethod
    def create(cls, name: str, random_state: int = 42) -> BaseModel:
        if name not in cls._registry:
            raise ConfigurationError(f"Unknown model '{name}'. Choose from: {', '.join(cls.available())}")
        return cls._registry[name](random_state=random_state)

    @classmethod
    def create_all(cls, random_state: int = 42) -> Dict[str, BaseModel]:
        return {name: klass(random_state=random_state) for name, klass in cls._registry.items()}
