"""Three-way policy choosing Mens, Womens or no email for each customer.

Design (fixed before looking at results):
* One new split of all 64,000 customers: 70/30, stratified by arm x conversion, seed 42.
* For each email, a T-learner with default hyperparameters (no tuning, so no extra
  selection step) is fitted on train rows of that email arm plus control.
* Value per conversion = mean spend of converters in either email arm (train) x margin.
* Policy: for each test customer, pick the action with the highest expected incremental
  profit: 0 for no email, tau_a(x) * value - email_cost for email a.
* Evaluation on test: for each email a, with S_a = customers assigned a,
      incremental conversions_a = (ybar[T=a, S_a] - ybar[T=none, S_a]) * |S_a|
  (an empty arm inside S_a contributes 0), and
      profit = sum_a (incremental conversions_a * value - |S_a| * email_cost).
  This is the same estimator as policy.incremental_profit, applied per assigned email.
* 95% CIs from 500 bootstrap resamples of the test set stratified by arm; the paired
  difference "three-way minus Mens to everyone" decides whether personalization helps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from liftlens import data, learners, policy

ARMS = {0: data.CONTROL, 1: data.MENS, 2: data.WOMENS}


def arm_codes(df: pd.DataFrame) -> np.ndarray:
    """0 = no email, 1 = Mens, 2 = Womens."""
    code = {v: k for k, v in ARMS.items()}
    return df["segment"].map(code).to_numpy().astype(int)


def assign(
    tau_mens: np.ndarray,
    tau_womens: np.ndarray,
    value_per_conversion: float,
    email_cost: float = policy.EMAIL_COST,
) -> np.ndarray:
    """argmax over {none: 0, mens: tau_m * v - c, womens: tau_w * v - c}; ties go to none."""
    gains = np.column_stack(
        [
            np.zeros(len(tau_mens)),
            np.asarray(tau_mens) * value_per_conversion - email_cost,
            np.asarray(tau_womens) * value_per_conversion - email_cost,
        ]
    )
    return gains.argmax(axis=1)


def _counts(arm: np.ndarray, y: np.ndarray, act: np.ndarray, a: int) -> tuple[float, int]:
    s = act == a
    tr, ct = s & (arm == a), s & (arm == 0)
    rt = y[tr].mean() if tr.any() else 0.0
    rc = y[ct].mean() if ct.any() else 0.0
    n_s = int(s.sum())
    return (rt - rc) * n_s if (tr.any() and ct.any()) else 0.0, n_s


def policy_profit(
    arm: np.ndarray,
    y: np.ndarray,
    act: np.ndarray,
    value_per_conversion: float,
    email_cost: float = policy.EMAIL_COST,
) -> dict[str, float]:
    """Incremental conversions and profit of action vector ``act`` (see module docstring)."""
    arm, y, act = np.asarray(arm), np.asarray(y, float), np.asarray(act)
    inc, n_mail = 0.0, 0
    per_arm = {}
    for a in (1, 2):
        i, n = _counts(arm, y, act, a)
        inc += i
        n_mail += n
        per_arm[ARMS[a]] = n / len(arm)
    profit = inc * value_per_conversion - n_mail * email_cost
    return {
        "incremental_conversions": inc,
        "n_emailed": n_mail,
        "share_mens": per_arm[data.MENS],
        "share_womens": per_arm[data.WOMENS],
        "profit": profit,
        "profit_per_10k": profit / len(arm) * 10_000,
        "incremental_conversions_per_10k": inc / len(arm) * 10_000,
    }


def resample_by_arm(arm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap indices drawn with replacement within each arm."""
    return np.concatenate(
        [rng.choice(np.flatnonzero(arm == a), (arm == a).sum()) for a in np.unique(arm)]
    )


def run(df: pd.DataFrame, n_boot: int = 500, seed: int = 42) -> dict[str, Any]:
    """Fit, assign and evaluate the three-way policy against single-email policies."""
    arm_all = arm_codes(df)
    idx = np.arange(len(df))
    tr, te = train_test_split(
        idx,
        test_size=data.TEST_SIZE,
        random_state=seed,
        stratify=arm_all * 2 + df["conversion"].to_numpy(),
    )
    tr, te = np.sort(tr), np.sort(te)
    train, test = df.iloc[tr], df.iloc[te]
    xtr, xte = data.build_features(train), data.build_features(test)
    arm_tr, arm_te = arm_all[tr], arm_all[te]
    ytr, yte = train["conversion"].to_numpy(), test["conversion"].to_numpy()

    conv = (arm_tr > 0) & (ytr == 1)
    aov = float(train["spend"].to_numpy()[conv].mean())
    v = aov * policy.MARGIN

    taus = {}
    for a in (1, 2):
        rows = (arm_tr == a) | (arm_tr == 0)
        m = learners.make_model("T-learner", learners.LGBM_DEFAULT, seed)
        m.fit(xtr[rows], (arm_tr[rows] == a).astype(int), ytr[rows])
        taus[a] = m.predict_uplift(xte)
    act3 = assign(taus[1], taus[2], v, policy.EMAIL_COST)
    n = len(te)
    actions = {
        "Email no one": np.zeros(n, int),
        "Mens to everyone": np.ones(n, int),
        "Womens to everyone": np.full(n, 2),
        "Three-way (model picks per customer)": act3,
    }
    point = {k: policy_profit(arm_te, yte, a, v) for k, a in actions.items()}
    rng = np.random.default_rng(seed)
    reps = {k: np.empty(n_boot) for k in actions}
    for b in range(n_boot):
        i = resample_by_arm(arm_te, rng)
        for k, a in actions.items():
            reps[k][b] = policy_profit(arm_te[i], yte[i], a[i], v)["profit_per_10k"]
    rows = []
    for k in actions:
        lo, hi = np.quantile(reps[k], [0.025, 0.975])
        rows.append({"policy": k, **point[k], "ci_low": float(lo), "ci_high": float(hi)})
    d = reps["Three-way (model picks per customer)"] - reps["Mens to everyone"]
    lo, hi = np.quantile(d, [0.025, 0.975])
    return {
        "design": __doc__,
        "n_train": len(tr),
        "n_test": n,
        "model": "T-learner (default hyperparameters), one per email",
        "value_per_conversion": v,
        "average_order_value_train": aov,
        "email_cost": policy.EMAIL_COST,
        "margin": policy.MARGIN,
        "n_boot": n_boot,
        "policies": pd.DataFrame(rows),
        "paired_threeway_minus_mens_everyone": {
            "estimate": point["Three-way (model picks per customer)"]["profit_per_10k"]
            - point["Mens to everyone"]["profit_per_10k"],
            "ci_low": float(lo),
            "ci_high": float(hi),
        },
        "test_ids": test["customer_id"].to_numpy(),
        "train_ids": train["customer_id"].to_numpy(),
    }
