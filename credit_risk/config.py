"""Central configuration and dataset schema.

Everything that describes the *shape* of the data (column names, required
columns) or tunable policy (split sizes, error costs, thresholds) lives here, so
the rest of the code base never hard-codes these values.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd

from .exceptions import ConfigurationError

MONTHS = range(1, 7)
PAY_COLS: Tuple[str, ...] = tuple(f"PAY_{i}" for i in MONTHS)
BILL_COLS: Tuple[str, ...] = tuple(f"BILL_AMT{i}" for i in MONTHS)
PAY_AMT_COLS: Tuple[str, ...] = tuple(f"PAY_AMT{i}" for i in MONTHS)

TARGET = "default"
RAW_TARGET = "default payment next month"
ID_COL = "ID"

REQUIRED_COLUMNS: Tuple[str, ...] = ("LIMIT_BAL", "EDUCATION") + PAY_COLS + BILL_COLS + PAY_AMT_COLS
OPTIONAL_COLUMNS: Tuple[str, ...] = ("SEX", "MARRIAGE", "AGE")

RISK_LEVELS: Tuple[str, ...] = ("Low", "Medium", "High")


@dataclass(frozen=True)
class Settings:
    """Immutable run settings.

    Attributes:
        random_state: Seed used everywhere randomness appears (reproducibility).
        test_size / val_size: Fractions of the data for the final test and the
            validation (calibration + threshold) sets.
        excluded_features: Protected attributes never used as predictors.
        cost_fn / cost_fp: Relative cost of missing a defaulter (false negative)
            and of rejecting a good borrower (false positive).
        precision_target: Precision required before a case is rated High risk.
        default_t1 / default_t2: Fallback risk thresholds (low/medium, medium/high).
    """

    random_state: int = 42
    test_size: float = 0.15
    val_size: float = 0.15
    excluded_features: Tuple[str, ...] = ("SEX", "MARRIAGE", "AGE")
    cost_fn: float = 5.0
    cost_fp: float = 1.0
    precision_target: float = 0.7
    default_t1: float = 0.10
    default_t2: float = 0.30

    def __post_init__(self) -> None:
        if not (0 < self.test_size < 1 and 0 < self.val_size < 1):
            raise ConfigurationError("test_size and val_size must be between 0 and 1")
        if self.test_size + self.val_size >= 0.9:
            raise ConfigurationError("test_size + val_size must leave room for training data")
        if self.cost_fn <= 0 or self.cost_fp <= 0:
            raise ConfigurationError("error costs must be positive")
        if not (0 < self.default_t1 < self.default_t2 < 1):
            raise ConfigurationError("thresholds must satisfy 0 < t1 < t2 < 1")


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with canonical column names.

    The public UCI file calls the latest repayment status ``PAY_0`` (skipping
    ``PAY_1``) and the label ``default payment next month``. We rename them to
    ``PAY_1`` and ``default`` so every later step sees one consistent schema.
    """
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    rename = {}
    if "PAY_0" in out.columns and "PAY_1" not in out.columns:
        rename["PAY_0"] = "PAY_1"
    if RAW_TARGET in out.columns and TARGET not in out.columns:
        rename[RAW_TARGET] = TARGET
    return out.rename(columns=rename)


def feature_label(name: str) -> str:
    """Human-readable label for a model feature (used in explanations and plots)."""
    if name.startswith("PAY_AMT"):
        return f"Payment made, month {name[-1]}"
    if name.startswith("PAY_"):
        return f"Repayment status, month {name[-1]}"
    if name.startswith("BILL_AMT"):
        return f"Bill amount, month {name[-1]}"
    if name.startswith("EDUCATION_"):
        return {"1": "Education: graduate school", "2": "Education: university",
                "3": "Education: high school", "4": "Education: other"}.get(name.split("_")[1], name)
    return {
        "LIMIT_BAL": "Credit limit",
        "UTILISATION": "Credit utilisation",
        "REPAYMENT_RATIO": "Repayment ratio",
        "LATE_PAYMENTS": "Number of late payments",
        "AVG_BILL": "Average bill amount",
        "BILL_TREND": "Bill trend (recent vs oldest)",
    }.get(name, name)
