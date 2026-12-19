"""End-to-end runs on small data, including the no-leakage check."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liftlens import data, learners, pipeline, policy
from tests.conftest import make_raw

FAST_GRIDS = {
    **{m: [learners.LGBM_DEFAULT] for m in learners.MODEL_NAMES if m != "Causal forest"},
    "Causal forest": [learners.CF_DEFAULT],
    "Random": [{}],
}


@pytest.fixture(scope="module")
def mid() -> pd.DataFrame:
    """A 6,000-row fixture with enough conversions for 5-fold CV."""
    raw = make_raw(6_000, seed=11)
    rng = np.random.default_rng(11)
    treated = raw["segment"] != data.CONTROL
    raw["conversion"] = rng.binomial(1, np.where(treated & (raw["newbie"] == 1), 0.12, 0.05))
    raw["spend"] = np.where(raw["conversion"] == 1, 100.0, 0.0)
    data.validate(raw, expected_rows=None)
    raw.insert(0, "customer_id", np.arange(len(raw)))
    return raw


def _cfg() -> pipeline.Config:
    return pipeline.Config(n_boot=20, outcomes=("conversion",), grids=FAST_GRIDS, synthetic_n=None)


def test_no_test_rows_reach_fit_or_selection(mid: pd.DataFrame, monkeypatch) -> None:
    seen: list[np.ndarray] = []
    for cls in learners.MODEL_CLASSES.values():
        orig = cls.fit

        def spy(self, X, t, y, _orig=orig):
            seen.append(X.index.to_numpy())
            return _orig(self, X, t, y)

        monkeypatch.setattr(cls, "fit", spy)

    k_inputs: list[int] = []
    orig_k = policy.choose_optimal_k

    def spy_k(folds, *a, **kw):
        k_inputs.append(sum(len(f[0]) for f in folds))
        return orig_k(folds, *a, **kw)

    monkeypatch.setattr(policy, "choose_optimal_k", spy_k)

    # Control customers belong to both comparisons, each with its own split, so the
    # check is done one comparison at a time.
    for comp in (data.PRIMARY, data.SECONDARY):
        seen.clear()
        k_inputs.clear()
        cfg = _cfg()
        cfg.comparisons = (comp,)
        res, tables = pipeline.run_models(mid, cfg)
        out, _ = pipeline.run_policy(mid, pipeline.to_jsonable(res), tables, cfg)
        tr, te = data.comparison_split(mid, comp)
        fitted = set(np.concatenate(seen).tolist())
        assert seen, "spy saw no fit calls"
        assert fitted.isdisjoint(set(te["customer_id"]))
        assert fitted <= set(tr["customer_id"])
        # optimal k only ever sees the out-of-fold scores of the train split
        assert k_inputs and set(k_inputs) == {len(tr)}
        assert out["comparisons"][comp.name]["optimal_k"] in policy.KS


def test_run_outputs_complete(mid: pd.DataFrame) -> None:
    cfg = _cfg()
    res, tables = pipeline.run_models(mid, cfg)
    r = res["comparisons"]["womens_vs_none/conversion"]
    assert set(r["test"]["metrics"]) == set(learners.MODEL_NAMES)
    assert f"{r['best_model']} - Random" in r["test"]["paired"]
    assert r["best_model"] != "Random"
    out, _ = pipeline.run_policy(mid, pipeline.to_jsonable(res), tables, cfg)
    pol = out["comparisons"]["womens_vs_none"]["policies"].set_index("policy")
    assert pol.loc["Email no one", "profit_per_10k"] == 0
    assert len(out["comparisons"]["womens_vs_none"]["sensitivity"]) == 16
    import json

    json.dumps(pipeline.to_jsonable(out))
