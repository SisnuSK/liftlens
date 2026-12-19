"""Shared fixtures: a small, valid Hillstrom-shaped frame and the real data when present."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liftlens import data


def make_raw(n: int = 600, seed: int = 0) -> pd.DataFrame:
    """A small frame with the exact raw schema and plausible values."""
    rng = np.random.default_rng(seed)
    history = np.round(rng.gamma(1.5, 160.0, n) + 29.99, 2)
    seg_labels = ["1) $0 - $100", "2) $100 - $200", "3) $200 - $350", "4) $350 - $500"]
    df = pd.DataFrame(
        {
            "recency": rng.integers(1, 13, n),
            "history_segment": rng.choice(seg_labels, n),
            "history": history,
            "mens": rng.integers(0, 2, n),
            "womens": rng.integers(0, 2, n),
            "zip_code": rng.choice(data.ZIP_CODES, n),
            "newbie": rng.integers(0, 2, n),
            "channel": rng.choice(data.CHANNELS, n),
            "segment": np.repeat(data.SEGMENTS, n // 3 + 1)[:n],
            "visit": rng.binomial(1, 0.15, n),
        }
    )
    df["conversion"] = df["visit"] * rng.binomial(1, 0.3, n)
    df["spend"] = np.where(df["conversion"] == 1, np.round(rng.gamma(2.0, 50.0, n), 2), 0.0)
    return df[data.EXPECTED_COLUMNS]


@pytest.fixture
def raw_small() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def small(raw_small: pd.DataFrame) -> pd.DataFrame:
    """Validated small frame with customer_id, as load_raw would return it."""
    data.validate(raw_small, expected_rows=None)
    df = raw_small.copy()
    df.insert(0, "customer_id", np.arange(len(df)))
    return df


requires_data = pytest.mark.skipif(
    not data.RAW_PATH.exists(), reason="data/raw/hillstrom.csv not present"
)


@pytest.fixture(scope="session")
def real() -> pd.DataFrame:
    if not data.RAW_PATH.exists():
        pytest.skip("data/raw/hillstrom.csv not present")
    return data.load_raw()
