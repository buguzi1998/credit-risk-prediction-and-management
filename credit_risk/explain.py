"""Per-applicant explanations.

Model-agnostic occlusion: replace one feature at a time with its typical
(training-average) value and measure how much the default probability changes.
Because it only needs a scoring function, it works for every ``BaseModel``.
"""
from __future__ import annotations

from typing import Callable, List

import numpy as np
import pandas as pd

from .config import feature_label


class Explainer:
    """Explains one prediction as the main factors raising or lowering risk."""

    def __init__(self, scorer: Callable[[pd.DataFrame], np.ndarray], baseline: pd.Series) -> None:
        self._scorer = scorer
        self._baseline = baseline
        self._features: List[str] = list(baseline.index)

    def explain(self, row: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
        """Return the ``top_n`` features with the largest effect on this applicant's PD.

        ``effect`` is the change in default probability caused by this feature's
        value, compared with a typical borrower (positive = raises risk).
        """
        x = row[self._features].iloc[0]
        n = len(self._features)
        occluded = pd.DataFrame(np.tile(x.to_numpy(dtype=float), (n, 1)), columns=self._features)
        for j, name in enumerate(self._features):
            occluded.iat[j, j] = self._baseline[name]
        p0 = float(self._scorer(row[self._features])[0])
        effect = p0 - self._scorer(occluded)
        out = pd.DataFrame({"feature": [feature_label(f) for f in self._features], "effect": effect})
        out["direction"] = np.where(out["effect"] >= 0, "raises risk", "lowers risk")
        order = out["effect"].abs().sort_values(ascending=False).index[:top_n]
        return out.loc[order].reset_index(drop=True)
