"""Profit model: value per conversion and incremental profit."""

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
