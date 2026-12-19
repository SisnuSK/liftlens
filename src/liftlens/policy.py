"""Profit model for targeting policies.

Incremental profit of emailing a set of customers, profit curves over targeting depth,
choice of depth by cross-validation on train, and bootstrap CIs for policy comparisons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from liftlens.metrics import stratified_resample, top_k_mask

EMAIL_COST = 0.10
MARGIN = 0.30


def value_per_conversion(
    t: np.ndarray, y: np.ndarray, spend: np.ndarray, margin: float = MARGIN
) -> float:
    """Value of one conversion = mean spend among treated converters x ``margin``.

    Call this with TRAIN data only.
    """
    t, y, spend = np.asarray(t), np.asarray(y), np.asarray(spend, dtype=float)
    sel = (t == 1) & (y == 1)
    if not sel.any():
        raise ValueError("No treated converters: value per conversion is undefined")
    return float(spend[sel].mean() * margin)


def incremental_profit(
    t: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    value_per_conversion: float,
    email_cost: float = EMAIL_COST,
) -> dict[str, float]:
    """Estimated incremental profit of emailing the customers in ``mask``.

    With S = {i : mask_i}, |S| = number of customers in S (both arms):

        incremental conversions = (ybar_{treated, S} - ybar_{control, S}) * |S|
        profit = incremental conversions * value_per_conversion - |S| * email_cost
        profit_per_10k = profit / N * 10,000, with N = len(t)

    An empty S gives 0 for everything. If S contains no treated or no control
    customers the uplift is undefined and a ValueError is raised.
    """
    t = np.asarray(t).astype(int)
    y = np.asarray(y).astype(float)
    mask = np.asarray(mask).astype(bool)
    n_total = len(t)
    n_s = int(mask.sum())
    if n_s == 0:
        return {
            "n_targeted": 0,
            "share_targeted": 0.0,
            "uplift": 0.0,
            "incremental_conversions": 0.0,
            "profit": 0.0,
            "profit_per_10k": 0.0,
            "incremental_conversions_per_10k": 0.0,
        }
    tr, ct = mask & (t == 1), mask & (t == 0)
    if not tr.any() or not ct.any():
        raise ValueError("Targeted set needs both treated and control customers")
    uplift = float(y[tr].mean() - y[ct].mean())
    inc = uplift * n_s
    profit = inc * value_per_conversion - n_s * email_cost
    return {
        "n_targeted": n_s,
        "share_targeted": n_s / n_total,
        "uplift": uplift,
        "incremental_conversions": inc,
        "profit": profit,
        "profit_per_10k": profit / n_total * 10_000,
        "incremental_conversions_per_10k": inc / n_total * 10_000,
    }


# ---------------------------------------------------------------------------
# Targeting depth, policy comparison and bootstrap
# ---------------------------------------------------------------------------

KS: list[float] = [round(0.05 * i, 2) for i in range(1, 21)]  # 5%, 10%, ..., 100%


def profit_curve(
    scores: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    value_per_conversion: float,
    email_cost: float = EMAIL_COST,
    ks: list[float] | None = None,
) -> pd.DataFrame:
    """incremental_profit of emailing the top k share by score, for each k in ``ks``."""
    rows = []
    for k in ks or KS:
        res = incremental_profit(t, y, top_k_mask(scores, k), value_per_conversion, email_cost)
        rows.append({"k": k, **res})
    return pd.DataFrame(rows)


def choose_optimal_k(
    train_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    value_per_conversion: float,
    email_cost: float = EMAIL_COST,
    ks: list[float] | None = None,
) -> tuple[float, pd.DataFrame]:
    """Pick the targeting depth k on TRAIN by cross-validation.

    ``train_folds`` holds (out-of-fold scores, t, y) for each validation fold of the train
    split. Each fold gets its own profit curve (customers ranked within the fold); the
    curves are averaged in profit per 10,000 customers, and k* = argmax (smallest k on ties).
    Returns (k*, averaged curve).
    """
    curves = [
        profit_curve(s, t, y, value_per_conversion, email_cost, ks).set_index("k")
        for s, t, y in train_folds
    ]
    cols = ["profit_per_10k", "incremental_conversions_per_10k", "share_targeted"]
    avg = sum(c[cols] for c in curves) / len(curves)
    avg = avg.reset_index()
    best = avg.loc[avg["profit_per_10k"].idxmax(), "k"]
    return float(best), avg


def bootstrap_policies(
    masks: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Bootstrap (stratified by arm) incremental conversions per 10k and share targeted.

    Each policy's mask is attached to customers, so a resampled customer keeps its
    targeting decision. Returns arrays of shape (n_boot, n_policies) under keys
    ``inc_per_10k`` and ``share``; profit for any economics is then
    inc_per_10k * value_per_conversion - share * 10,000 * email_cost.
    """
    t = np.asarray(t).astype(float)
    y = np.asarray(y).astype(float)
    m = np.vstack([np.asarray(v, bool) for v in masks.values()]).astype(float)
    n = len(t)
    rng = np.random.default_rng(seed)
    inc = np.empty((n_boot, len(masks)))
    share = np.empty((n_boot, len(masks)))
    for b in range(n_boot):
        idx = stratified_resample(t, rng)
        mb, tb, yb = m[:, idx], t[idx], y[idx]
        nt, nc = mb @ tb, mb @ (1 - tb)
        yt, yc = mb @ (tb * yb), mb @ ((1 - tb) * yb)
        rt = np.divide(yt, nt, out=np.zeros_like(yt), where=nt > 0)
        rc = np.divide(yc, nc, out=np.zeros_like(yc), where=nc > 0)
        n_s = mb.sum(axis=1)
        inc[b] = (rt - rc) * n_s / n * 10_000
        share[b] = n_s / n
    return {"inc_per_10k": inc, "share": share, "policies": np.array(list(masks))}


def summarize_policies(
    masks: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    reps: dict[str, np.ndarray],
    value_per_conversion: float,
    email_cost: float = EMAIL_COST,
    pairs: list[tuple[str, str]] | None = None,
    alpha: float = 0.05,
) -> dict:
    """Point estimates and percentile CIs of profit per 10k for each policy, plus paired diffs."""
    names = list(masks)
    prof = reps["inc_per_10k"] * value_per_conversion - reps["share"] * 10_000 * email_cost
    q = [alpha / 2, 1 - alpha / 2]
    rows, point = [], {}
    for j, name in enumerate(names):
        r = incremental_profit(t, y, masks[name], value_per_conversion, email_cost)
        point[name] = r
        lo, hi = np.quantile(prof[:, j], q)
        ilo, ihi = np.quantile(reps["inc_per_10k"][:, j], q)
        rows.append(
            {
                "policy": name,
                "share_targeted": r["share_targeted"],
                "n_targeted": r["n_targeted"],
                "incremental_conversions_per_10k": r["incremental_conversions_per_10k"],
                "inc_ci_low": float(ilo),
                "inc_ci_high": float(ihi),
                "profit_per_10k": r["profit_per_10k"],
                "ci_low": float(lo),
                "ci_high": float(hi),
            }
        )
    paired = []
    for a, b in pairs or []:
        ia, ib = names.index(a), names.index(b)
        d = prof[:, ia] - prof[:, ib]
        lo, hi = np.quantile(d, q)
        paired.append(
            {
                "pair": f"{a} - {b}",
                "estimate": point[a]["profit_per_10k"] - point[b]["profit_per_10k"],
                "ci_low": float(lo),
                "ci_high": float(hi),
                "excludes_zero": bool(lo > 0 or hi < 0),
            }
        )
    return {"policies": pd.DataFrame(rows), "paired": pd.DataFrame(paired)}
