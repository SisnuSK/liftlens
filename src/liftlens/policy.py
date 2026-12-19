"""Profit model for targeting policies.

Value of a conversion and the incremental profit of emailing a fixed set of customers.
"""

from __future__ import annotations

import numpy as np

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
