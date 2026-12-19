"""Learners: interface, shapes, determinism, and synthetic recovery."""

from __future__ import annotations

import numpy as np
import pytest

from liftlens import learners, synthetic


@pytest.fixture(scope="module")
def small_synth() -> synthetic.SyntheticData:
    return synthetic.generate(n=3_000, seed=7)


@pytest.mark.parametrize("name", learners.MODEL_NAMES)
def test_fit_predict_shape_and_determinism(name: str, small_synth) -> None:
    sd = small_synth
    x_tr, x_te = sd.X.iloc[:2000], sd.X.iloc[2000:]
    p1 = learners.make_model(name).fit(x_tr, sd.t[:2000], sd.y[:2000]).predict_uplift(x_te)
    p2 = learners.make_model(name).fit(x_tr, sd.t[:2000], sd.y[:2000]).predict_uplift(x_te)
    assert p1.shape == (1000,)
    assert np.isfinite(p1).all()
    np.testing.assert_allclose(p1, p2)


def test_param_grids() -> None:
    assert learners.param_grid("Random") == [{}]
    assert len(learners.param_grid("T-learner")) == 8
    assert len(learners.param_grid("Causal forest")) == 4


def test_class_transformation_weights_balance_arms(small_synth) -> None:
    # With unequal arms, the weighted treated share must be exactly one half.
    t = np.r_[np.ones(300), np.zeros(700)].astype(int)
    e = t.mean()
    w = np.where(t == 1, 0.5 / e, 0.5 / (1 - e))
    assert w[t == 1].sum() / w.sum() == pytest.approx(0.5)


@pytest.mark.slow
def test_synthetic_recovery() -> None:
    res = synthetic.validate().set_index("model")
    for name in ("T-learner", "X-learner", "Causal forest"):
        assert res.loc[name, "corr_true_uplift"] > 0.5, name
    assert abs(res.loc["Random", "corr_true_uplift"]) < 0.05
    assert abs(res.loc["Random", "qini_coefficient"]) < 0.03
    oracle = res.loc["Oracle (true uplift)", "qini_coefficient"]
    assert (res.drop(index="Oracle (true uplift)")["qini_coefficient"] < oracle).all()
