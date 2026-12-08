"""Cleaning, feature engineering and scaling.

The ``Preprocessor`` keeps its fitted state private (encapsulation) and exposes
only ``fit`` / ``transform``. Fitting happens on training data alone so that no
information from validation or test rows leaks into the model.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (BILL_COLS, OPTIONAL_COLUMNS, PAY_AMT_COLS, PAY_COLS, Settings,
                     normalise_columns)
from .exceptions import InvalidDataError, ModelNotFittedError

logger = logging.getLogger(__name__)


class Preprocessor:
    """Turns validated raw records into a numeric feature matrix."""

    BASE_NUMERIC = ("LIMIT_BAL",) + PAY_COLS + BILL_COLS + PAY_AMT_COLS
    ENGINEERED = ("UTILISATION", "REPAYMENT_RATIO", "LATE_PAYMENTS", "AVG_BILL", "BILL_TREND")
    CATEGORICAL = ("EDUCATION",)

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings or Settings()
        self._transformer: Optional[ColumnTransformer] = None
        self._numeric_cols: List[str] = []
        self._feature_names: List[str] = []

    # ------------------------------------------------------------------ state
    @property
    def is_fitted(self) -> bool:
        return self._transformer is not None

    @property
    def feature_names(self) -> List[str]:
        """Names of the output columns (available after ``fit``)."""
        self._require_fitted()
        return list(self._feature_names)

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise ModelNotFittedError("Preprocessor must be fitted before use.")

    # --------------------------------------------------------------- stateless
    @staticmethod
    def clean(df: pd.DataFrame) -> pd.DataFrame:
        """Fix documented quirks of the data.

        Undocumented education codes (0, 5, 6) are merged into 'other' (4) and
        the undocumented marital code 0 into 'other' (3).
        """
        out = normalise_columns(df)
        out["EDUCATION"] = out["EDUCATION"].where(out["EDUCATION"].isin([1, 2, 3, 4]), 4).astype(int)
        if "MARRIAGE" in out.columns:
            out["MARRIAGE"] = out["MARRIAGE"].where(out["MARRIAGE"].isin([1, 2, 3]), 3)
        return out

    @staticmethod
    def engineer(df: pd.DataFrame) -> pd.DataFrame:
        """Add ratio and aggregate features that credit analysts already use."""
        out = df.copy()
        bills = out[list(BILL_COLS)]
        pays = out[list(PAY_AMT_COLS)]
        limit = out["LIMIT_BAL"].replace(0, np.nan)
        out["UTILISATION"] = (bills["BILL_AMT1"] / limit).clip(0, 2)
        out["REPAYMENT_RATIO"] = (pays.sum(axis=1) / (bills.clip(lower=0).sum(axis=1) + 1)).clip(0, 5)
        out["LATE_PAYMENTS"] = (out[list(PAY_COLS)] > 0).sum(axis=1)
        out["AVG_BILL"] = bills.mean(axis=1)
        out["BILL_TREND"] = ((bills["BILL_AMT1"] - bills["BILL_AMT6"]) / limit).clip(-2, 2)
        return out

    # ------------------------------------------------------------- fit/transform
    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.engineer(self.clean(df))

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        """Learn imputation, scaling and encoding parameters from training data."""
        prepared = self._prepare(df)
        optional = [c for c in OPTIONAL_COLUMNS
                    if c in prepared.columns and c not in self._settings.excluded_features]
        self._numeric_cols = list(self.BASE_NUMERIC) + list(self.ENGINEERED) + optional
        categorical = list(self.CATEGORICAL)

        transformer = ColumnTransformer(
            [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), self._numeric_cols),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)],
            verbose_feature_names_out=False)
        transformer.set_output(transform="pandas")
        transformer.fit(prepared[self._numeric_cols + categorical])
        self._transformer = transformer
        self._feature_names = list(transformer.get_feature_names_out())
        logger.info("Preprocessor fitted: %d features", len(self._feature_names))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the learned transformation to any raw (or already-valid) records."""
        self._require_fitted()
        prepared = self._prepare(df)
        wanted = self._numeric_cols + list(self.CATEGORICAL)
        missing = [c for c in wanted if c not in prepared.columns]
        if missing:
            raise InvalidDataError(f"Cannot transform: missing column(s) {', '.join(missing)}")
        return self._transformer.transform(prepared[wanted])

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
