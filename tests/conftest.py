"""Shared fixtures: a small synthetic dataset with the same schema as the real one."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_raw(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """Synthetic borrowers in the raw UCI layout; late payment drives default."""
    rng = np.random.default_rng(seed)
    pay = rng.choice([-1, 0, 0, 0, 1, 2, 3], size=(n, 6))
    limit = rng.integers(10_000, 500_000, n)
    bills = (rng.random((n, 6)) * limit[:, None]).astype(int)
    pay_amt = (rng.random((n, 6)) * bills * 0.3).astype(int)
    score = 0.9 * pay[:, 0] + 0.5 * pay[:, 1] + rng.normal(0, 1, n) - 0.8
    df = pd.DataFrame({"ID": np.arange(1, n + 1), "LIMIT_BAL": limit,
                       "SEX": rng.integers(1, 3, n), "EDUCATION": rng.integers(0, 7, n),
                       "MARRIAGE": rng.integers(0, 4, n), "AGE": rng.integers(21, 70, n)})
    for i, col in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        df[col] = pay[:, i]
    for i in range(6):
        df[f"BILL_AMT{i + 1}"] = bills[:, i]
        df[f"PAY_AMT{i + 1}"] = pay_amt[:, i]
    df["default payment next month"] = (score > 0.6).astype(int)
    return df


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def trained_pipeline(raw_df):
    from credit_risk import CreditRiskPipeline
    pipe = CreditRiskPipeline()
    pipe.run(raw_df)
    return pipe
