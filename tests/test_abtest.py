"""A/B statistics against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from liftlens import abtest

Z975 = 1.959963984540054


def test_smd_hand_computed() -> None:
    # (0.6 - 0.5) / sqrt((0.24 + 0.25) / 2) = 0.1 / sqrt(0.245)
    assert abtest.smd(0.6, 0.24, 0.5, 0.25) == pytest.approx(0.1 / math.sqrt(0.245))
    assert abtest.smd(1.0, 0.0, 1.0, 0.0) == 0.0


def test_two_proportion_hand_computed() -> None:
    # p_t = 30/100, p_c = 20/100.
    r = abtest.two_proportion_diff(30, 100, 20, 100)
    se = math.sqrt(0.3 * 0.7 / 100 + 0.2 * 0.8 / 100)  # unpooled: 0.0608276
    assert r["diff"] == pytest.approx(0.1)
    assert r["ci_low"] == pytest.approx(0.1 - Z975 * se)  # -0.01922
    assert r["ci_high"] == pytest.approx(0.1 + Z975 * se)  # 0.21922
    assert r["relative_lift"] == pytest.approx(0.5)
    # pooled test: p = 0.25, se0 = sqrt(0.25*0.75*(1/100+1/100)), z = 1.63299
    z = 0.1 / math.sqrt(0.25 * 0.75 * 0.02)
    assert r["z"] == pytest.approx(z)
    assert r["p_value"] == pytest.approx(0.10247043485974937)


def test_welch_hand_computed() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0])  # mean 2.5, var 5/3
    b = np.array([1.0, 1.0, 2.0])  # mean 4/3, var 1/3
    r = abtest.welch_diff(a.mean(), a.var(ddof=1), len(a), b.mean(), b.var(ddof=1), len(b))
    va, vb = (5 / 3) / 4, (1 / 3) / 3
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / 3 + vb**2 / 2)  # Welch-Satterthwaite: 4.3494
    assert r["diff"] == pytest.approx(2.5 - 4 / 3)
    assert r["df"] == pytest.approx(df)
    assert r["t"] == pytest.approx((2.5 - 4 / 3) / se)
    assert r["p_value"] == pytest.approx(0.17784298133091753)
    assert r["ci_low"] == pytest.approx(-0.7880502895014829)
    assert r["ci_high"] == pytest.approx(3.1213836228348164)


@pytest.mark.parametrize(
    "p",
    [
        [0.01, 0.04, 0.03, 0.20, 0.005, 0.5],
        [0.001, 0.001, 0.9, 0.04],
        [0.5],
        [0.03, 0.02, 0.04, 0.01],
    ],
)
def test_holm_matches_statsmodels(p: list[float]) -> None:
    expected = multipletests(p, method="holm")[1]
    np.testing.assert_allclose(abtest.holm(p), expected)


def test_holm_hand_computed() -> None:
    # sorted: 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04 (monotone max), back to input order
    np.testing.assert_allclose(abtest.holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])


def test_rule_mask_frozen_bounds() -> None:
    import pandas as pd

    df = pd.DataFrame({"history": [10.0, 50.0, 100.0, 500.0], "recency": [1, 4, 9, 12]})
    cuts = (40.0, 90.0, 200.0)
    q2 = {"mode": "include", "condition": abtest.segment_condition("history_quartile", "Q2", cuts)}
    assert abtest.rule_mask(df, q2).tolist() == [False, True, False, False]
    ex = {**q2, "mode": "exclude"}
    assert abtest.rule_mask(df, ex).tolist() == [True, False, True, True]
    rec = {
        "mode": "include",
        "condition": abtest.segment_condition("recency_bucket", "07-09", cuts),
    }
    assert abtest.rule_mask(df, rec).tolist() == [False, False, True, False]


def test_run_on_fixture_is_complete(small) -> None:
    import json

    from liftlens.pipeline import to_jsonable

    out = abtest.run(small)
    assert len(out["effects"]["items"]) == 6
    assert out["effects"]["items"]["p_holm"].ge(out["effects"]["items"]["p_value"]).all()
    assert out["segments"]["split"] == "train" and out["simple_rule"]["chosen_on"] == "train"
    assert set(out["segments"]["items"]["dimension"]) == set(abtest.SEGMENT_DIMENSIONS)
    json.dumps(to_jsonable(out))
