"""Profit model, profit curves, optimal depth and policy bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from liftlens import policy


def _toy() -> tuple[np.ndarray, np.ndarray]:
    # 4 treated (2 convert), 4 control (1 converts)
    t = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    return t, y


def test_email_no_one_is_zero() -> None:
    t, y = _toy()
    r = policy.incremental_profit(t, y, np.zeros(8, bool), value_per_conversion=30.0)
    assert r["n_targeted"] == 0 and r["incremental_conversions"] == 0 and r["profit"] == 0


def test_email_everyone_hand_computed() -> None:
    t, y = _toy()
    r = policy.incremental_profit(t, y, np.ones(8, bool), value_per_conversion=30.0, email_cost=0.1)
    # ATE = 2/4 - 1/4 = 0.25; inc conv = 0.25 * 8 = 2; profit = 2*30 - 8*0.1 = 59.2
    assert r["incremental_conversions"] == pytest.approx(2.0)
    assert r["profit"] == pytest.approx(59.2)
    assert r["profit_per_10k"] == pytest.approx(59.2 / 8 * 10_000)


def test_subset_hand_computed() -> None:
    t, y = _toy()
    mask = np.array([1, 0, 1, 0, 1, 1, 0, 0], bool)  # treated: y=1,0 ; control: y=1,0
    r = policy.incremental_profit(t, y, mask, value_per_conversion=30.0, email_cost=0.1)
    assert r["incremental_conversions"] == pytest.approx(0.0)
    assert r["profit"] == pytest.approx(-0.4)


def test_value_per_conversion() -> None:
    t = np.array([1, 1, 1, 0])
    y = np.array([1, 1, 0, 1])
    spend = np.array([100.0, 50.0, 0.0, 999.0])  # control converter ignored
    assert policy.value_per_conversion(t, y, spend, margin=0.3) == pytest.approx(75.0 * 0.3)


# ---------------------------------------------------------------------------
# Profit curves, optimal depth, bootstrap
# ---------------------------------------------------------------------------

# 8 customers in score order; top half has uplift 1 - 0 = 1, bottom half 0 - 1 = -1.
S8 = np.array([8, 7, 6, 5, 4, 3, 2, 1], float)
T8 = np.array([1, 0, 1, 0, 1, 0, 1, 0])
Y8 = np.array([1, 0, 1, 0, 0, 1, 0, 1])


def test_profit_curve_hand_computed() -> None:
    cur = policy.profit_curve(S8, T8, Y8, value_per_conversion=10.0, email_cost=1.0, ks=[0.5, 1.0])
    # k=0.5: top 4, uplift = 2/2 - 0/2 = 1, inc = 4, profit = 4*10 - 4*1 = 36
    # k=1.0: uplift = 2/4 - 2/4 = 0, profit = -8
    assert cur["incremental_conversions"].tolist() == pytest.approx([4.0, 0.0])
    assert cur["profit"].tolist() == pytest.approx([36.0, -8.0])
    assert cur["profit_per_10k"].iloc[0] == pytest.approx(36 / 8 * 10_000)


def test_choose_optimal_k_averages_folds() -> None:
    folds = [(S8, T8, Y8), (S8, T8, Y8)]
    k, curve = policy.choose_optimal_k(
        folds, value_per_conversion=10.0, email_cost=1.0, ks=[0.25, 0.5, 0.75, 1.0]
    )
    assert k == 0.5
    assert len(curve) == 4


def test_policy_bootstrap_matches_point_and_pairs() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    t = rng.integers(0, 2, n)
    x = rng.integers(0, 2, n)
    y = rng.binomial(1, 0.05 + 0.05 * t * x)
    masks = {"everyone": np.ones(n, bool), "no one": np.zeros(n, bool), "x": x == 1}
    reps = policy.bootstrap_policies(masks, t, y, n_boot=200, seed=1)
    summ = policy.summarize_policies(
        masks, t, y, reps, value_per_conversion=20.0, email_cost=0.1, pairs=[("x", "everyone")]
    )
    tab = summ["policies"].set_index("policy")
    assert tab.loc["no one", "profit_per_10k"] == 0
    assert tab.loc["no one", "ci_low"] == 0 and tab.loc["no one", "ci_high"] == 0
    ev = policy.incremental_profit(t, y, masks["everyone"], 20.0, 0.1)
    assert tab.loc["everyone", "profit_per_10k"] == pytest.approx(ev["profit_per_10k"])
    for p in masks:
        assert tab.loc[p, "ci_low"] <= tab.loc[p, "profit_per_10k"] <= tab.loc[p, "ci_high"]
    d = summ["paired"].set_index("pair").loc["x - everyone"]
    assert d["estimate"] == pytest.approx(
        tab.loc["x", "profit_per_10k"] - tab.loc["everyone", "profit_per_10k"]
    )
