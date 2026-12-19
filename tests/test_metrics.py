"""Uplift metrics against hand-computed examples (written before metrics.py)."""

from __future__ import annotations

import numpy as np
import pytest

from liftlens import metrics

# Tiny example, already in score order.
#   i : score t y
#   0 : 0.9   1 1
#   1 : 0.8   0 0
#   2 : 0.7   1 0
#   3 : 0.6   0 1
S = np.array([0.9, 0.8, 0.7, 0.6])
T = np.array([1, 0, 1, 0])
Y = np.array([1, 0, 0, 1])


def test_qini_curve_hand_computed() -> None:
    # prefix n=1: yt=1, yc=0, nt=1, nc=0 -> Q = 1 - 0 = 1 (empty control contributes 0)
    # n=2: yt=1, yc=0, nt=1, nc=1 -> 1;  n=3: nt=2, nc=1 -> 1;  n=4: 1 - 1*(2/2) = 0
    x, q = metrics.qini_curve(S, T, Y)
    np.testing.assert_allclose(x, [0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(q, np.array([0, 1, 1, 1, 0]) / 4)


def test_uplift_curve_hand_computed() -> None:
    # U(n) = (yt/nt - yc/nc) * n, empty-arm rate = 0
    # n=1: (1-0)*1 = 1; n=2: (1-0)*2 = 2; n=3: (0.5-0)*3 = 1.5; n=4: (0.5-0.5)*4 = 0
    x, u = metrics.uplift_curve(S, T, Y)
    np.testing.assert_allclose(u, np.array([0, 1, 2, 1.5, 0]) / 4)


def test_areas_hand_computed() -> None:
    # Qini trapezoid area = .25*(0+.25)/2 + .25*.25 + .25*.25 + .25*(.25+0)/2 = 0.1875;
    # random line ends at Q(N)=0 so its area is 0.
    assert metrics.qini_area(S, T, Y) == pytest.approx(0.1875)
    # Uplift: .25*(0+.25)/2 + .25*(.25+.5)/2 + .25*(.5+.375)/2 + .25*(.375+0)/2 = 0.28125
    assert metrics.auuc(S, T, Y) == pytest.approx(0.28125)
    # Perfect ranking (treated converters first, control converters last) has the same
    # area here, so the normalized Qini coefficient is exactly 1.
    assert metrics.qini_coefficient(S, T, Y) == pytest.approx(1.0)


def test_ties_are_grouped_and_order_invariant() -> None:
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, 200)
    y = rng.binomial(1, 0.3, 200)
    s = np.zeros(200)  # one tie group -> straight line from 0 to Q(N) -> coefficient 0
    assert metrics.qini_coefficient(s, t, y) == pytest.approx(0.0, abs=1e-12)
    s2 = rng.integers(0, 3, 200).astype(float)  # three tie groups
    perm = rng.permutation(200)
    a = metrics.qini_coefficient(s2, t, y)
    b = metrics.qini_coefficient(s2[perm], t[perm], y[perm])
    assert a == pytest.approx(b)


def _synthetic(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tau = rng.uniform(-0.1, 0.3, n)
    t = rng.integers(0, 2, n)
    y = rng.binomial(1, 0.3 + tau * t)
    return tau, t, y, rng.normal(size=n)


def test_perfect_random_inverted() -> None:
    tau, t, y, noise = _synthetic(20_000, 1)
    good = metrics.qini_coefficient(tau, t, y)
    inverted = metrics.qini_coefficient(-tau, t, y)
    rnd = metrics.qini_coefficient(noise, t, y)
    assert good > 0.1
    assert inverted < -0.1
    assert abs(rnd) < good / 3
    # the observed-outcome perfect ranking is the maximum
    perfect = y * t - y * (1 - t)
    assert metrics.qini_coefficient(perfect.astype(float), t, y) == pytest.approx(1.0)
    assert good < 1.0


def test_random_scores_average_zero() -> None:
    tau, t, y, _ = _synthetic(2_000, 2)
    rng = np.random.default_rng(3)
    vals = [metrics.qini_coefficient(rng.normal(size=len(t)), t, y) for _ in range(200)]
    assert abs(np.mean(vals)) < 3 * np.std(vals) / np.sqrt(len(vals))


def test_uplift_at_k() -> None:
    # top 50% = rows 0,1: treated rate 1, control rate 0
    assert metrics.uplift_at_k(S, T, Y, 0.5) == pytest.approx(1.0)
    # top 100%: 0.5 - 0.5
    assert metrics.uplift_at_k(S, T, Y, 1.0) == pytest.approx(0.0)


def test_decile_table() -> None:
    tau, t, y, _ = _synthetic(10_000, 4)
    tab = metrics.decile_table(tau, t, y)
    assert list(tab["decile"]) == list(range(1, 11))
    assert tab["n"].sum() == 10_000
    assert tab["uplift"].iloc[0] > tab["uplift"].iloc[-1]
    assert (tab["ci_low"] <= tab["uplift"]).all() and (tab["uplift"] <= tab["ci_high"]).all()


def test_bootstrap_contains_point_and_narrows() -> None:
    widths = []
    for n in (2_000, 20_000):
        tau, t, y, noise = _synthetic(n, 5)
        scores = {"oracle": tau, "random": noise}
        res = metrics.bootstrap(scores, t, y, n_boot=100, seed=0, pairs=[("oracle", "random")])
        ci = res["metrics"]["oracle"]["qini_coefficient"]
        assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
        widths.append(ci["ci_high"] - ci["ci_low"])
        d = res["paired"]["oracle - random"]["qini_coefficient"]
        assert d["ci_low"] <= d["estimate"] <= d["ci_high"]
    assert widths[1] < widths[0]


def test_bootstrap_is_stratified_by_arm() -> None:
    t = np.array([1] * 30 + [0] * 70)
    idx = metrics.stratified_resample(t, np.random.default_rng(0))
    assert (t[idx] == 1).sum() == 30 and len(idx) == 100
