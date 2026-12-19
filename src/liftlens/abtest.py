"""A/B test analysis: balance, average effects, Holm, segment effects.

SQL in ``sql/`` does the aggregation; this module adds the statistics.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from liftlens import data, policy  # noqa: E402

ALPHA = 0.05
SMD_THRESHOLD = 0.1
OUTCOMES = ["visit", "conversion", "spend"]
BINARY_OUTCOMES = {"visit", "conversion"}
CHI2_COVARIATES = ["zip_code", "channel", "history_segment", "mens", "womens", "newbie"]
SEGMENT_DIMENSIONS = ["newbie", "zip_code", "channel", "recency_bucket", "history_quartile"]
RECENCY_BUCKETS = {"01-03": (1, 3), "04-06": (4, 6), "07-09": (7, 9), "10-12": (10, 12)}

# ---------------------------------------------------------------------------
# Core statistics
# ---------------------------------------------------------------------------


def _z(alpha: float) -> float:
    return float(stats.norm.ppf(1 - alpha / 2))


def smd(mean_t: float, var_t: float, mean_c: float, var_c: float) -> float:
    """Standardized mean difference: (mean_t - mean_c) / sqrt((var_t + var_c) / 2).

    Variances are sample variances (ddof=1). Returns 0 when both variances are 0.
    """
    pooled = math.sqrt((var_t + var_c) / 2)
    if pooled == 0:
        return 0.0
    return (mean_t - mean_c) / pooled


def two_proportion_diff(
    x_t: int, n_t: int, x_c: int, n_c: int, alpha: float = ALPHA
) -> dict[str, float]:
    """Difference of two proportions p_t - p_c.

    CI (unpooled Wald z-interval):
        (p_t - p_c) +/- z_{1-alpha/2} * sqrt(p_t(1-p_t)/n_t + p_c(1-p_c)/n_c)
    Test (two-sided pooled z-test), with p = (x_t + x_c) / (n_t + n_c):
        z = (p_t - p_c) / sqrt(p (1-p) (1/n_t + 1/n_c))
    Relative lift = (p_t - p_c) / p_c.
    """
    p_t, p_c = x_t / n_t, x_c / n_c
    diff = p_t - p_c
    se = math.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    half = _z(alpha) * se
    p_pool = (x_t + x_c) / (n_t + n_c)
    se0 = math.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = diff / se0 if se0 > 0 else 0.0
    return {
        "mean_treated": p_t,
        "mean_control": p_c,
        "diff": diff,
        "se": se,
        "ci_low": diff - half,
        "ci_high": diff + half,
        "relative_lift": diff / p_c if p_c > 0 else float("nan"),
        "z": z,
        "p_value": float(2 * stats.norm.sf(abs(z))),
    }


def welch_diff(
    mean_t: float,
    var_t: float,
    n_t: int,
    mean_c: float,
    var_c: float,
    n_c: int,
    alpha: float = ALPHA,
) -> dict[str, float]:
    """Welch difference of means mean_t - mean_c.

    se = sqrt(var_t/n_t + var_c/n_c); t = diff / se;
    df = se^4 / ((var_t/n_t)^2/(n_t-1) + (var_c/n_c)^2/(n_c-1))  (Welch-Satterthwaite);
    CI = diff +/- t_{1-alpha/2, df} * se; two-sided p from Student t with df.
    """
    a, b = var_t / n_t, var_c / n_c
    se = math.sqrt(a + b)
    diff = mean_t - mean_c
    df = (a + b) ** 2 / (a**2 / (n_t - 1) + b**2 / (n_c - 1))
    t = diff / se
    half = float(stats.t.ppf(1 - alpha / 2, df)) * se
    return {
        "mean_treated": mean_t,
        "mean_control": mean_c,
        "diff": diff,
        "se": se,
        "ci_low": diff - half,
        "ci_high": diff + half,
        "relative_lift": diff / mean_c if mean_c != 0 else float("nan"),
        "t": t,
        "df": df,
        "p_value": float(2 * stats.t.sf(abs(t), df)),
    }


def holm(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values.

    With p sorted ascending p_(1) <= ... <= p_(m):
        adj_(i) = min(1, max_{j <= i} (m - j + 1) * p_(j)),
    returned in the original order.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    scaled = (m - np.arange(m)) * p[order]
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m)
    out[order] = adj_sorted
    return out


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


def overview(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Per-arm sizes, visit and conversion rates and spend (sql/01_overview.sql)."""
    return data.run_sql(con, "01_overview.sql")


def balance(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> dict[str, Any]:
    """Randomization checks: SMD of each email arm vs. control per covariate, chi-square tests.

    Covariate means and variances come from sql/02_balance.sql. Chi-square tests
    (arm x level, 3 arms) use scipy.stats.chi2_contingency without continuity correction.
    """
    long = data.run_sql(con, "02_balance.sql")
    ctrl = long[long["segment"] == data.CONTROL].set_index("covariate")
    rows = []
    for arm in (data.WOMENS, data.MENS):
        trt = long[long["segment"] == arm].set_index("covariate")
        for cov in ctrl.index:
            rows.append(
                {
                    "arm": arm,
                    "covariate": cov,
                    "mean_treated": float(trt.loc[cov, "mean"]),
                    "mean_control": float(ctrl.loc[cov, "mean"]),
                    "smd": smd(
                        trt.loc[cov, "mean"],
                        trt.loc[cov, "var"],
                        ctrl.loc[cov, "mean"],
                        ctrl.loc[cov, "var"],
                    ),
                }
            )
    smd_df = pd.DataFrame(rows)
    smd_df["flag"] = smd_df["smd"].abs() > SMD_THRESHOLD

    chi = []
    for cov in CHI2_COVARIATES:
        table = pd.crosstab(df["segment"], df[cov])
        res = stats.chi2_contingency(table.to_numpy(), correction=False)
        chi.append({"covariate": cov, "chi2": res.statistic, "dof": res.dof, "p_value": res.pvalue})
    chi_df = pd.DataFrame(chi)
    return {
        "means_by_arm": long,
        "smd": smd_df,
        "chi2": chi_df,
        "max_abs_smd": float(smd_df["smd"].abs().max()),
        "n_flagged": int(smd_df["flag"].sum()),
        "min_chi2_p": float(chi_df["p_value"].min()),
    }


def average_effects(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The 6 tests (2 email arms x visit, conversion, spend) with 95% CIs and Holm p-values.

    Binary outcomes: two_proportion_diff; spend: welch_diff. Holm is applied across all 6.
    """
    raw = data.run_sql(con, "03_effects.sql")
    rows = []
    for r in raw.itertuples(index=False):
        if r.outcome in BINARY_OUTCOMES:
            x_t = round(r.mean_treated * r.n_treated)
            x_c = round(r.mean_control * r.n_control)
            st = two_proportion_diff(x_t, int(r.n_treated), x_c, int(r.n_control))
            test = "two-proportion z (pooled); unpooled Wald CI"
        else:
            st = welch_diff(
                r.mean_treated,
                r.var_treated,
                int(r.n_treated),
                r.mean_control,
                r.var_control,
                int(r.n_control),
            )
            test = "Welch t; Welch-Satterthwaite CI"
        rows.append(
            {
                "arm": r.arm,
                "outcome": r.outcome,
                "n_treated": int(r.n_treated),
                "n_control": int(r.n_control),
                **{
                    k: st[k]
                    for k in (
                        "mean_treated",
                        "mean_control",
                        "diff",
                        "ci_low",
                        "ci_high",
                        "relative_lift",
                        "p_value",
                    )
                },
                "test": test,
            }
        )
    out = pd.DataFrame(rows)
    order = {data.WOMENS: 0, data.MENS: 1}
    out = out.sort_values(
        ["arm", "outcome"], key=lambda s: s.map(order) if s.name == "arm" else s.map(OUTCOMES.index)
    ).reset_index(drop=True)
    out["p_holm"] = holm(out["p_value"].to_numpy())
    out["significant_holm"] = out["p_holm"] < ALPHA
    return out


def history_cuts(history: np.ndarray) -> tuple[float, float, float]:
    """Quartile cut points of ``history`` (linear interpolation, same as DuckDB QUANTILE_CONT)."""
    q = np.quantile(np.asarray(history, dtype=float), [0.25, 0.5, 0.75])
    return float(q[0]), float(q[1]), float(q[2])


def segment_effects(con: duckdb.DuckDBPyConnection, train: pd.DataFrame) -> pd.DataFrame:
    """Exploratory conversion uplift within segment levels, on the TRAIN split only.

    ``train`` must be a comparison frame (column ``t``). Counts come from
    sql/04_segments.sql; each level gets a two_proportion_diff, and Holm is applied
    across all levels of all dimensions.
    """
    cols = ["t", "conversion", "newbie", "zip_code", "channel", "recency", "history"]
    con.register("segment_input", train[cols])
    try:
        counts = data.run_sql(con, "04_segments.sql")
    finally:
        con.unregister("segment_input")
    rows = []
    for r in counts.itertuples(index=False):
        st = two_proportion_diff(
            int(r.conv_treated), int(r.n_treated), int(r.conv_control), int(r.n_control)
        )
        rows.append(
            {
                "dimension": r.dimension,
                "level": r.level,
                "n_treated": int(r.n_treated),
                "conv_treated": int(r.conv_treated),
                "n_control": int(r.n_control),
                "conv_control": int(r.conv_control),
                **{
                    k: st[k]
                    for k in (
                        "mean_treated",
                        "mean_control",
                        "diff",
                        "ci_low",
                        "ci_high",
                        "p_value",
                    )
                },
            }
        )
    out = pd.DataFrame(rows)
    out["dimension"] = pd.Categorical(out["dimension"], SEGMENT_DIMENSIONS, ordered=True)
    out = out.sort_values(["dimension", "level"]).reset_index(drop=True)
    out["dimension"] = out["dimension"].astype(str)
    out["p_holm"] = holm(out["p_value"].to_numpy())
    out["significant_holm"] = out["p_holm"] < ALPHA
    return out


# ---------------------------------------------------------------------------
# Simple targeting rule (chosen on train)
# ---------------------------------------------------------------------------


def segment_condition(dimension: str, level: str, cuts: tuple[float, float, float]) -> dict:
    """A self-contained, data-independent filter for one segment level.

    History quartile bounds are frozen from the train cut points so the rule
    can be applied unchanged to test data.
    """
    if dimension == "newbie":
        return {"column": "newbie", "op": "eq", "value": int(level)}
    if dimension in ("zip_code", "channel"):
        return {"column": dimension, "op": "eq", "value": level}
    if dimension == "recency_bucket":
        lo, hi = RECENCY_BUCKETS[level]
        return {"column": "recency", "op": "between", "low": lo, "high": hi}
    if dimension == "history_quartile":
        edges = [-math.inf, *cuts, math.inf]
        i = int(level[1]) - 1
        return {"column": "history", "op": "gt_le", "low": edges[i], "high": edges[i + 1]}
    raise ValueError(f"Unknown dimension {dimension!r}")


def rule_mask(df: pd.DataFrame, rule: dict) -> np.ndarray:
    """Boolean mask of customers targeted by ``rule`` (see choose_simple_rule)."""
    cond = rule["condition"]
    col = df[cond["column"]]
    if cond["op"] == "eq":
        m = col == cond["value"]
    elif cond["op"] == "between":
        m = col.between(cond["low"], cond["high"])
    elif cond["op"] == "gt_le":
        m = (col > cond["low"]) & (col <= cond["high"])
    else:
        raise ValueError(f"Unknown op {cond['op']!r}")
    m = m.to_numpy()
    return ~m if rule["mode"] == "exclude" else m


def choose_simple_rule(
    train: pd.DataFrame,
    segments: pd.DataFrame,
    email_cost: float = policy.EMAIL_COST,
    margin: float = policy.MARGIN,
) -> tuple[dict, pd.DataFrame]:
    """Pick one simple targeting rule on TRAIN by estimated incremental profit.

    Candidates (fixed before looking at profits): for every segment level L, "email
    only customers in L" and "email everyone except L" (complements that duplicate
    another candidate are dropped). Score: policy.incremental_profit per 10,000 train
    customers at the default economics, with value per conversion from the train
    treated arm. Ties go to the rule that emails more customers.
    """
    vpc = policy.value_per_conversion(
        train["t"], train["conversion"], train["spend"], margin=margin
    )
    cuts = history_cuts(train["history"].to_numpy())
    t, y = train["t"].to_numpy(), train["conversion"].to_numpy()
    cands, seen = [], set()
    # All "only" rules first, so a complement that equals another level keeps the plainer form.
    for mode in ("include", "exclude"):
        for r in segments.itertuples(index=False):
            cond = segment_condition(r.dimension, r.level, cuts)
            rule = {"dimension": r.dimension, "level": r.level, "mode": mode, "condition": cond}
            mask = rule_mask(train, rule)
            key = mask.tobytes()
            if key in seen:
                continue
            seen.add(key)
            desc = (
                f"{r.dimension} = {r.level} only"
                if mode == "include"
                else f"everyone except {r.dimension} = {r.level}"
            )
            res = policy.incremental_profit(t, y, mask, vpc, email_cost)
            cands.append({**rule, "description": desc, **res})
    table = pd.DataFrame(cands).sort_values(
        ["profit_per_10k", "n_targeted"], ascending=[False, False]
    )
    best = table.iloc[0].to_dict()
    everyone = policy.incremental_profit(t, y, np.ones(len(t), bool), vpc, email_cost)
    rule = {
        "description": best["description"],
        "dimension": best["dimension"],
        "level": best["level"],
        "mode": best["mode"],
        "condition": best["condition"],
        "chosen_on": "train",
        "criterion": "max train incremental profit per 10k at default economics",
        "email_cost": email_cost,
        "margin": margin,
        "value_per_conversion_train": vpc,
        "history_cuts_train": list(cuts),
        "train": {k: best[k] for k in everyone},
        "train_email_everyone": everyone,
    }
    return rule, table.drop(columns=["condition"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def plot_forest(effects: pd.DataFrame, path: Path) -> None:
    """Forest plot of the 6 average effects with 95% CIs, one panel per outcome."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    units = {"visit": "pp", "conversion": "pp", "spend": "$"}
    for ax, outcome in zip(axes, OUTCOMES, strict=True):
        sub = effects[effects["outcome"] == outcome].reset_index(drop=True)
        scale = 100.0 if units[outcome] == "pp" else 1.0
        ypos = np.arange(len(sub))[::-1]
        d = sub["diff"] * scale
        err = np.vstack([d - sub["ci_low"] * scale, sub["ci_high"] * scale - d])
        ax.errorbar(d, ypos, xerr=err, fmt="o", color="#1f4e79", capsize=4)
        ax.axvline(0, color="grey", lw=1, ls="--")
        ax.set_yticks(ypos, [a.replace(" E-Mail", "") for a in sub["arm"]])
        ax.set_ylim(-0.7, len(sub) - 0.3)
        ax.set_title(f"{outcome} (Δ, {units[outcome]})")
        for yv, row in zip(ypos, sub.itertuples(), strict=True):
            ax.annotate(f"Holm p={row.p_holm:.1g}", (row.diff * scale, yv + 0.18), fontsize=7)
    fig.suptitle("Average effect of each email vs. no email (95% CI)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_segments(seg: pd.DataFrame, overall: dict, path: Path) -> None:
    """Exploratory conversion uplift by segment level (train split), with 95% CIs."""
    labels = [f"{r.dimension}: {r.level}" for r in seg.itertuples()]
    ypos = np.arange(len(seg))[::-1]
    d = seg["diff"] * 100
    err = np.vstack([d - seg["ci_low"] * 100, seg["ci_high"] * 100 - d])
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(seg) + 1.4))
    colors = ["#c0392b" if s else "#1f4e79" for s in seg["significant_holm"]]
    ax.errorbar(d, ypos, xerr=err, fmt="none", ecolor="#999999", capsize=3)
    ax.scatter(d, ypos, c=colors, zorder=3)
    ax.axvline(0, color="grey", lw=1, ls="--")
    ax.axvline(overall["diff"] * 100, color="#2e8b57", lw=1, label="overall (train)")
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.set_xlabel("Conversion uplift, percentage points (Womens e-mail vs. none)")
    ax.set_title("EXPLORATORY: segment effects on train split (red = Holm p<0.05)", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run(df: pd.DataFrame, figures_dir: Path | None = None) -> dict[str, Any]:
    """Run the full A/B analysis on the validated raw frame and return a JSON-able dict."""
    con = data.connect(df)
    ov = overview(con)
    bal = balance(con, df)
    eff = average_effects(con)

    train, test = data.comparison_split(df, data.PRIMARY)
    seg = segment_effects(con, train)
    tr = train
    overall_train = two_proportion_diff(
        int(tr.loc[tr.t == 1, "conversion"].sum()),
        int((tr.t == 1).sum()),
        int(tr.loc[tr.t == 0, "conversion"].sum()),
        int((tr.t == 0).sum()),
    )
    rule, candidates = choose_simple_rule(train, seg)

    if figures_dir is not None:
        figures_dir.mkdir(parents=True, exist_ok=True)
        plot_forest(eff, figures_dir / "ate_forest.png")
        plot_segments(seg, overall_train, figures_dir / "segment_effects.png")

    return {
        "dataset": {
            "n_rows": len(df),
            "sha256": data.EXPECTED_SHA256,
            "segment_labels": data.SEGMENTS,
            "zip_code_labels": data.ZIP_CODES,
            "channel_labels": data.CHANNELS,
        },
        "overview": ov,
        "balance": {
            "smd_threshold": SMD_THRESHOLD,
            "smd_formula": "(mean_t - mean_c) / sqrt((var_t + var_c) / 2), sample variances",
            "max_abs_smd": bal["max_abs_smd"],
            "n_flagged": bal["n_flagged"],
            "smd": bal["smd"],
            "chi2": bal["chi2"],
            "min_chi2_p": bal["min_chi2_p"],
        },
        "effects": {
            "alpha": ALPHA,
            "correction": "Holm across the 6 tests",
            "items": eff,
        },
        "segments": {
            "label": "EXPLORATORY",
            "comparison": data.PRIMARY.name,
            "outcome": "conversion",
            "split": "train",
            "n_train": len(train),
            "n_test": len(test),
            "history_cuts_train": list(history_cuts(train["history"].to_numpy())),
            "correction": "Holm across all segment levels",
            "overall_train": overall_train,
            "items": seg,
        },
        "simple_rule": rule,
        "simple_rule_candidates": candidates,
    }
