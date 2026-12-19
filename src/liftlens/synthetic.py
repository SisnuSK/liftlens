"""Synthetic data with a known uplift, to check that learners can recover it.

Features mimic Hillstrom's. Baseline conversion follows a logistic model and the true
uplift tau(x) is a known step function on the probability scale:

    +0.10  new customers who buy on the web           ("persuadables", ~23%)
    +0.05  recent (<= 3 months) women's-wear buyers    (~14%; adds to the above)
    -0.06  lapsed (>= 10 months) big spenders (> $400) ("sleeping dogs", ~6%)
     0     everyone else

The true individual effect is p1(x) - p0(x) after clipping p1 to [0.001, 0.999].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from liftlens import data, learners, metrics


@dataclass
class SyntheticData:
    X: pd.DataFrame
    t: np.ndarray
    y: np.ndarray
    tau: np.ndarray
    p0: np.ndarray


def generate(n: int = 50_000, seed: int = 42) -> SyntheticData:
    """Generate ``n`` customers with a 50/50 random treatment and known uplift ``tau``."""
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame(
        {
            "recency": rng.integers(1, 13, n),
            "history": np.round(np.minimum(29.99 + rng.gamma(1.1, 210.0, n), 3500), 2),
            "mens": rng.binomial(1, 0.55, n),
            "womens": rng.binomial(1, 0.55, n),
            "newbie": rng.binomial(1, 0.5, n),
            "zip_code": rng.choice(data.ZIP_CODES, n, p=[0.15, 0.45, 0.40]),
            "channel": rng.choice(data.CHANNELS, n, p=[0.12, 0.44, 0.44]),
        }
    )
    web = (raw["channel"] == "Web").to_numpy()
    logit = (
        -2.0
        - 0.08 * raw["recency"].to_numpy()
        + 0.35 * np.log(raw["history"].to_numpy() / 100)
        + 0.3 * raw["womens"].to_numpy()
        + 0.25 * web
    )
    p0 = 1 / (1 + np.exp(-logit))
    tau_step = (
        0.10 * ((raw["newbie"] == 1).to_numpy() & web)
        + 0.05 * ((raw["recency"] <= 3) & (raw["womens"] == 1)).to_numpy()
        - 0.06 * ((raw["recency"] >= 10) & (raw["history"] > 400)).to_numpy()
    )
    p1 = np.clip(p0 + tau_step, 0.001, 0.999)
    tau = p1 - p0
    t = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, np.where(t == 1, p1, p0))
    return SyntheticData(X=data.build_features(raw), t=t, y=y, tau=tau, p0=p0)


def validate(n: int = 50_000, seed: int = 42, models: list[str] | None = None) -> pd.DataFrame:
    """Fit each learner (default hyperparameters) on 70% and score the other 30%.

    Reports, on the held-out 30%: Pearson correlation of predicted with true uplift, the
    Qini coefficient on observed outcomes, and that Qini as a share of the oracle's
    (ranking by true tau). An "Oracle" row is included.
    """
    sd = generate(n, seed)
    tr, te = data.split_indices(sd.t, sd.y, seed=seed)
    xtr, xte = sd.X.iloc[tr], sd.X.iloc[te]
    tte, yte, tau_te = sd.t[te], sd.y[te], sd.tau[te]
    perfect = metrics.qini_area(metrics.perfect_scores(tte, yte), tte, yte)
    oracle_q = metrics.qini_coefficient(tau_te, tte, yte, perfect)
    rows = []
    for name in models or learners.MODEL_NAMES:
        m = learners.make_model(name, seed=seed).fit(xtr, sd.t[tr], sd.y[tr])
        pred = m.predict_uplift(xte)
        q = metrics.qini_coefficient(pred, tte, yte, perfect)
        rows.append(
            {
                "model": name,
                "corr_true_uplift": float(np.corrcoef(pred, tau_te)[0, 1]),
                "qini_coefficient": q,
                "qini_share_of_oracle": q / oracle_q,
            }
        )
    rows.append(
        {
            "model": "Oracle (true uplift)",
            "corr_true_uplift": 1.0,
            "qini_coefficient": oracle_q,
            "qini_share_of_oracle": 1.0,
        }
    )
    out = pd.DataFrame(rows)
    out.attrs.update(
        n=n, n_test=len(te), true_ate=float(sd.tau.mean()), base_rate=float(sd.p0.mean())
    )
    return out
