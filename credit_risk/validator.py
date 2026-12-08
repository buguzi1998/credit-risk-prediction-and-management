"""Data validation: structural checks plus row-level rules with logged rejections."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Tuple

import pandas as pd

from .config import (ID_COL, OPTIONAL_COLUMNS, PAY_AMT_COLS, PAY_COLS,
                     REQUIRED_COLUMNS, TARGET, normalise_columns)
from .exceptions import InvalidDataError

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    """Outcome of validating a dataset."""

    n_input: int
    n_valid: int
    reason_counts: Dict[str, int] = field(default_factory=dict)
    rejected: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def n_rejected(self) -> int:
        return self.n_input - self.n_valid

    @property
    def rejection_rate(self) -> float:
        return self.n_rejected / self.n_input if self.n_input else 0.0

    def summary(self) -> str:
        if not self.n_rejected:
            return f"All {self.n_input} records passed validation."
        parts = ", ".join(f"{k}: {v}" for k, v in self.reason_counts.items())
        return f"{self.n_valid} of {self.n_input} records valid; rejected {self.n_rejected} ({parts})."


class DataValidator:
    """Checks schema, types, ranges and duplicates.

    Structural problems (missing columns, empty data) raise ``InvalidDataError``.
    Bad *rows* are removed and recorded with a reason so nothing disappears silently.
    """

    RANGES: Dict[str, Tuple[float, float]] = {
        "LIMIT_BAL": (1, 1e9),
        "AGE": (18, 100),
        "SEX": (1, 2),
        "MARRIAGE": (0, 3),
        "EDUCATION": (0, 6),
    }
    PAY_STATUS_RANGE = (-2, 9)

    def __init__(self, require_target: bool = True) -> None:
        self._require_target = require_target

    def validate(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, ValidationReport]:
        """Validate ``df`` and return ``(valid_rows, report)``."""
        if df is None or df.empty:
            raise InvalidDataError("The dataset is empty.")
        data = normalise_columns(df).reset_index(drop=True)

        needed = list(REQUIRED_COLUMNS) + ([TARGET] if self._require_target else [])
        missing = [c for c in needed if c not in data.columns]
        if missing:
            raise InvalidDataError(f"Missing required column(s): {', '.join(missing)}")

        checked = [c for c in needed + list(OPTIONAL_COLUMNS) if c in data.columns]
        for col in checked:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        reasons = pd.Series("", index=data.index, dtype=object)

        def flag(mask: pd.Series, text: str) -> None:
            reasons.loc[(reasons == "") & mask] = text

        for col in checked:
            flag(data[col].isna(), f"missing/non-numeric {col}")
        for col, (lo, hi) in self.RANGES.items():
            if col in data.columns:
                flag((data[col] < lo) | (data[col] > hi), f"{col} out of range")
        lo, hi = self.PAY_STATUS_RANGE
        for col in PAY_COLS:
            flag((data[col] < lo) | (data[col] > hi), f"{col} out of range")
        for col in PAY_AMT_COLS:
            flag(data[col] < 0, f"{col} negative")
        if self._require_target:
            flag(~data[TARGET].isin([0, 1]), "default flag not 0/1")
        if ID_COL in data.columns:
            flag(data[ID_COL].notna() & data[ID_COL].duplicated(keep="first"), "duplicate ID")

        bad = reasons != ""
        rejected = data[bad].assign(reject_reason=reasons[bad])
        valid = data[~bad].reset_index(drop=True)
        report = ValidationReport(
            n_input=len(data), n_valid=len(valid),
            reason_counts=reasons[bad].value_counts().to_dict(), rejected=rejected)

        if valid.empty:
            raise InvalidDataError("Every record was rejected. " + report.summary())
        if self._require_target:
            valid[TARGET] = valid[TARGET].astype(int)
        if report.n_rejected:
            logger.warning(report.summary())
        else:
            logger.info(report.summary())
        return valid, report
