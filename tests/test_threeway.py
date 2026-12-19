"""Three-way policy: hand-computed profit and arm-stratified resampling."""

from __future__ import annotations

import numpy as np
import pytest

from liftlens import threeway

# arms: 0 = none, 1 = mens, 2 = womens
ARM = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2])
Y = np.array([0, 1, 1, 1, 0, 1, 0, 0, 0])
ASSIGN = np.array([1, 1, 1, 1, 2, 2, 0, 0, 0])


def test_profit_hand_computed() -> None:
    # Assigned mens: rows 0-3. Treated-mens rows 2,3 rate 1; control rows 0,1 rate 0.5.
    #   uplift 0.5, |S| = 4 -> 2 incremental conversions.
    # Assigned womens: rows 4,5 (both womens-treated, rate 0.5), no control row -> uplift
    #   undefined -> counted as 0 incremental conversions (empty arm contributes 0).
    # Profit = 2 * 10 - 6 emails * 1 = 14; per 10k over N = 9.
    r = threeway.policy_profit(ARM, Y, ASSIGN, value_per_conversion=10.0, email_cost=1.0)
    assert r["incremental_conversions"] == pytest.approx(2.0)
    assert r["n_emailed"] == 6
    assert r["profit"] == pytest.approx(14.0)
    assert r["profit_per_10k"] == pytest.approx(14.0 / 9 * 10_000)


def test_no_one_is_zero_and_single_arm_matches_two_arm_formula() -> None:
    r0 = threeway.policy_profit(ARM, Y, np.zeros(9, int), 10.0, 1.0)
    assert r0["profit"] == 0
    everyone_mens = threeway.policy_profit(ARM, Y, np.ones(9, int), 10.0, 1.0)
    # mens rate 2/3, control rate 1/3 -> uplift 1/3 * 9 = 3 conversions; 9 emails
    assert everyone_mens["incremental_conversions"] == pytest.approx(3.0)
    assert everyone_mens["profit"] == pytest.approx(30.0 - 9.0)


def test_assign_by_value() -> None:
    tau_m = np.array([0.02, 0.001, 0.05])
    tau_w = np.array([0.01, 0.002, 0.06])
    a = threeway.assign(tau_m, tau_w, value_per_conversion=10.0, email_cost=0.1)
    # row 0: mens 0.1 > womens 0.0 > none 0 -> mens(1); row 1: both negative -> none;
    # row 2: womens 0.5 > mens 0.4 -> womens(2)
    assert a.tolist() == [1, 0, 2]


def test_stratified_resample_keeps_arm_sizes() -> None:
    idx = threeway.resample_by_arm(ARM, np.random.default_rng(0))
    assert np.bincount(ARM[idx]).tolist() == np.bincount(ARM).tolist()


def test_run_fits_on_train_only(monkeypatch) -> None:
    from liftlens import data, learners
    from tests.conftest import make_raw

    raw = make_raw(6_000, seed=3)
    raw.insert(0, "customer_id", np.arange(len(raw)))
    seen = []
    orig = learners.TLearner.fit

    def spy(self, X, t, y):
        seen.append(X.index.to_numpy())
        return orig(self, X, t, y)

    monkeypatch.setattr(learners.TLearner, "fit", spy)
    out = threeway.run(raw, n_boot=20)
    test_ids = set(out["test_ids"].tolist())
    assert set(out["train_ids"].tolist()).isdisjoint(test_ids)
    assert len(seen) == 2
    assert set(np.concatenate(seen).tolist()).isdisjoint(test_ids)
    pol = out["policies"].set_index("policy")
    assert pol.loc["Email no one", "profit"] == 0
    assert len(out["test_ids"]) == round(len(raw) * data.TEST_SIZE)
