"""Uplift evaluation metrics, implemented from scratch.

Conventions
-----------
* Customers are ranked by predicted uplift, highest first. **Ties are grouped**: a curve
  is evaluated only at the end of each group of equal scores and is linear in between.
  This makes every curve and area independent of row order. ``uplift_at_k`` and the
  decile table need hard cut-offs; they break ties by original row position (stable sort).
* Curves are expressed per customer in the whole evaluated population: x = n / N (share
  targeted), y = curve value / N.
* For a prefix with n_t treated, n_c control, and Y_t, Y_c conversions:
    Qini:   Q(n) = Y_t - Y_c * n_t / n_c
    Uplift: U(n) = (Y_t / n_t - Y_c / n_c) * n
  An empty arm contributes 0 (its rate and the ratio are taken as 0).
* Areas use the trapezoid rule over x in [0, 1]. The random line runs straight from
  (0, 0) to (1, curve(N) / N).
* **Qini coefficient** = (A_model - A_random) / (A_perfect - A_random), where A_perfect
  is the Qini area of the perfect ranking on the observed outcomes: treated converters
  first, control converters last, everyone else tied in between (score y*t - y*(1-t)).
  1 = perfect, 0 = random, < 0 = worse than random.
* **AUUC** = uplift-curve area minus random-line area (unnormalized, conversion-rate units).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

KS: tuple[float, ...] = (0.1, 0.2, 0.3)


def _prefix_counts(
    s: np.ndarray, t: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cumulative (n, n_t, n_c, Y_t, Y_c) at the end of each tie group, with a leading 0."""
    s = np.asarray(s, dtype=float)
    t = np.asarray(t).astype(np.int64)
    y = np.asarray(y).astype(np.float64)
    order = np.argsort(-s, kind="stable")
    ss, ts, ys = s[order], t[order], y[order]
    ends = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    nt = np.cumsum(ts)[ends]
    yt = np.cumsum(ys * ts)[ends]
    n = ends + 1
    nc = n - nt
    yc = np.cumsum(ys * (1 - ts))[ends]
    z = np.zeros(1)
    return (np.r_[z, n], np.r_[z, nt], np.r_[z, nc], np.r_[z, yt], np.r_[z, yc])


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a, dtype=float)
    np.divide(a, b, out=out, where=b != 0)
    return out


def qini_curve(s: np.ndarray, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve: x = n/N, y = (Y_t - Y_c * n_t / n_c) / N at each tie-group end."""
    n, nt, nc, yt, yc = _prefix_counts(s, t, y)
    total = n[-1]
    return n / total, (yt - yc * _safe_div(nt, nc)) / total


def uplift_curve(s: np.ndarray, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uplift curve: x = n/N, y = (Y_t/n_t - Y_c/n_c) * n / N at each tie-group end."""
    n, nt, nc, yt, yc = _prefix_counts(s, t, y)
    total = n[-1]
    return n / total, (_safe_div(yt, nt) - _safe_div(yc, nc)) * n / total


def _area_above_random(x: np.ndarray, v: np.ndarray) -> float:
    """Trapezoid area under (x, v) minus the area under the line from (0,0) to (1, v[-1])."""
    return float(np.trapezoid(v, x) - v[-1] / 2)


def qini_area(s: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    """Area between the Qini curve and the random line."""
    return _area_above_random(*qini_curve(s, t, y))


def perfect_scores(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Scores of the perfect ranking on observed outcomes: y*t - y*(1-t)."""
    t, y = np.asarray(t), np.asarray(y)
    return (y * t - y * (1 - t)).astype(float)


def qini_coefficient(
    s: np.ndarray, t: np.ndarray, y: np.ndarray, perfect_area: float | None = None
) -> float:
    """Normalized Qini: (A_model - A_random) / (A_perfect - A_random); NaN if A_perfect = 0."""
    if perfect_area is None:
        perfect_area = qini_area(perfect_scores(t, y), t, y)
    if perfect_area == 0:
        return float("nan")
    return qini_area(s, t, y) / perfect_area


def auuc(s: np.ndarray, t: np.ndarray, y: np.ndarray) -> float:
    """Area between the uplift curve and the random line (per-customer units)."""
    return _area_above_random(*uplift_curve(s, t, y))


def top_k_mask(s: np.ndarray, k: float) -> np.ndarray:
    """Top ceil(k*N) customers by score; ties broken by row position."""
    s = np.asarray(s, dtype=float)
    m = math.ceil(round(k * len(s), 9))
    order = np.argsort(-s, kind="stable")
    mask = np.zeros(len(s), dtype=bool)
    mask[order[:m]] = True
    return mask


def uplift_at_k(s: np.ndarray, t: np.ndarray, y: np.ndarray, k: float) -> float:
    """Observed treated minus control conversion rate among the top ``k`` share."""
    t, y = np.asarray(t), np.asarray(y, dtype=float)
    m = top_k_mask(s, k)
    tr, ct = m & (t == 1), m & (t == 0)
    if not tr.any() or not ct.any():
        return float("nan")
    return float(y[tr].mean() - y[ct].mean())


def decile_table(
    s: np.ndarray, t: np.ndarray, y: np.ndarray, n_bins: int = 10, alpha: float = 0.05
) -> pd.DataFrame:
    """Observed uplift by predicted-uplift decile (1 = highest scores), with Wald 95% CIs.

    uplift = p_t - p_c; CI = uplift +/- z * sqrt(p_t(1-p_t)/n_t + p_c(1-p_c)/n_c).
    """
    s, t, y = np.asarray(s, float), np.asarray(t), np.asarray(y, float)
    order = np.argsort(-s, kind="stable")
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for d, idx in enumerate(np.array_split(order, n_bins), start=1):
        tt, yy = t[idx], y[idx]
        nt, nc = int((tt == 1).sum()), int((tt == 0).sum())
        pt = yy[tt == 1].mean() if nt else float("nan")
        pc = yy[tt == 0].mean() if nc else float("nan")
        se = math.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc) if nt and nc else float("nan")
        rows.append(
            {
                "decile": d,
                "n": len(idx),
                "n_treated": nt,
                "n_control": nc,
                "mean_score": float(s[idx].mean()),
                "rate_treated": pt,
                "rate_control": pc,
                "uplift": pt - pc,
                "ci_low": pt - pc - z * se,
                "ci_high": pt - pc + z * se,
            }
        )
    return pd.DataFrame(rows)


def all_metrics(
    s: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    ks: Sequence[float] = KS,
    perfect_area: float | None = None,
) -> dict[str, float]:
    """Qini coefficient, raw Qini area, AUUC and uplift@k for one score vector."""
    if perfect_area is None:
        perfect_area = qini_area(perfect_scores(t, y), t, y)
    qa = qini_area(s, t, y)
    out = {
        "qini_coefficient": qa / perfect_area if perfect_area else float("nan"),
        "qini_area": qa,
        "auuc": auuc(s, t, y),
    }
    for k in ks:
        out[f"uplift_at_{round(k * 100)}"] = uplift_at_k(s, t, y, k)
    return out


def stratified_resample(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap indices drawn with replacement separately within each arm (arm sizes kept)."""
    t = np.asarray(t)
    parts = []
    for arm in (1, 0):
        idx = np.flatnonzero(t == arm)
        parts.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(parts)


def _ci(est: float, reps: np.ndarray, alpha: float) -> dict[str, float]:
    reps = reps[~np.isnan(reps)]
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": float(est),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se": float(reps.std(ddof=1)),
    }


def bootstrap(
    scores: dict[str, np.ndarray],
    t: np.ndarray,
    y: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
    pairs: Sequence[tuple[str, str]] = (),
    ks: Sequence[float] = KS,
    alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap CIs (resampling stratified by arm) for every model's metrics.

    The same resample is used for all models, so ``pairs`` (a, b) give paired CIs for
    metric(a) - metric(b). Point estimates are on the original sample.
    """
    t, y = np.asarray(t), np.asarray(y)
    names = list(scores)
    point = {m: all_metrics(scores[m], t, y, ks) for m in names}
    keys = list(point[names[0]])
    reps = {m: {k: np.empty(n_boot) for k in keys} for m in names}
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        idx = stratified_resample(t, rng)
        tb, yb = t[idx], y[idx]
        pa = qini_area(perfect_scores(tb, yb), tb, yb)
        for m in names:
            vals = all_metrics(np.asarray(scores[m])[idx], tb, yb, ks, perfect_area=pa)
            for k in keys:
                reps[m][k][b] = vals[k]
    out = {
        "n_boot": n_boot,
        "seed": seed,
        "metrics": {m: {k: _ci(point[m][k], reps[m][k], alpha) for k in keys} for m in names},
        "paired": {},
    }
    for a, b in pairs:
        out["paired"][f"{a} - {b}"] = {
            k: _ci(point[a][k] - point[b][k], reps[a][k] - reps[b][k], alpha) for k in keys
        }
    return out


def downsample_curve(x: np.ndarray, v: np.ndarray, n_points: int = 201) -> dict[str, list]:
    """Curve values interpolated on an even grid of x in [0, 1] (for JSON and plotting)."""
    grid = np.linspace(0, 1, n_points)
    return {"x": grid.tolist(), "y": np.interp(grid, x, v).tolist()}
