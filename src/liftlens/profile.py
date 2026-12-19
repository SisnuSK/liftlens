"""Who are the persuadables?

A depth-3 regression tree is fitted on TRAIN with the features as inputs and the best
model's out-of-fold predicted uplift as the target. It is only a readable summary of the
model. Each leaf becomes a plain-language segment, and its uplift is then measured on the
test set (treated minus control conversion rate, with a 95% CI).
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.tree import DecisionTreeRegressor, plot_tree  # noqa: E402

from liftlens.abtest import two_proportion_diff  # noqa: E402

MAX_DEPTH = 3
MIN_LEAF_SHARE = 0.05
SEED = 42

_BINARY_TEXT = {
    "mens": ("bought men's merchandise", "no men's purchases"),
    "womens": ("bought women's merchandise", "no women's purchases"),
    "newbie": ("new customer", "returning customer"),
}


def _binary_text(feature: str, value: int) -> str:
    if feature in _BINARY_TEXT:
        return _BINARY_TEXT[feature][0 if value else 1]
    if feature.startswith("zip_code_"):
        area = feature.removeprefix("zip_code_").replace("Surburban", "Suburban").lower()
        return f"{area} area" if value else f"not {area} area"
    if feature.startswith("channel_"):
        ch = feature.removeprefix("channel_").lower()
        return f"buys via {ch}" if value else f"does not buy via {ch}"
    raise KeyError(feature)


def _range_text(feature: str, lo: float, hi: float) -> str:
    if feature == "recency":
        a = math.floor(lo) + 1 if lo > -math.inf else None
        b = math.floor(hi) if hi < math.inf else None
        if a and b:
            return f"last purchase {a}-{b} months ago"
        return f"last purchase {a}+ months ago" if a else f"last purchase within {b} months"
    if feature == "history":
        if lo > -math.inf and hi < math.inf:
            return f"spent ${lo:,.0f}-${hi:,.0f} last year"
        return (
            f"spent over ${lo:,.0f} last year"
            if lo > -math.inf
            else (f"spent up to ${hi:,.0f} last year")
        )
    raise KeyError(feature)


def leaf_descriptions(tree: DecisionTreeRegressor, feature_names: list[str]) -> dict[int, str]:
    """Plain-language description of every leaf's path, keyed by leaf node id."""
    tr = tree.tree_
    out: dict[int, str] = {}

    def walk(node: int, bounds: dict[str, list[float]]) -> None:
        if tr.children_left[node] == -1:
            parts = []
            for f, (lo, hi) in bounds.items():
                if f in ("recency", "history"):
                    parts.append(_range_text(f, lo, hi))
                else:
                    parts.append(_binary_text(f, 1 if lo >= 0.5 else 0))
            out[node] = ", ".join(parts) if parts else "everyone"
            return
        f = feature_names[tr.feature[node]]
        thr = float(tr.threshold[node])
        lo, hi = bounds.get(f, [-math.inf, math.inf])
        walk(tr.children_left[node], {**bounds, f: [lo, min(hi, thr)]})
        walk(tr.children_right[node], {**bounds, f: [max(lo, thr), hi]})

    walk(0, {})
    return out


def fit_profile(
    X_train: pd.DataFrame,
    uplift_train: np.ndarray,
    X_test: pd.DataFrame,
    t_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[DecisionTreeRegressor, pd.DataFrame]:
    """Fit the surrogate tree on train and describe its leaves with observed test uplift.

    Leaves are sorted by the tree's predicted uplift (highest first).
    """
    tree = DecisionTreeRegressor(
        max_depth=MAX_DEPTH,
        min_samples_leaf=max(1, int(MIN_LEAF_SHARE * len(X_train))),
        random_state=SEED,
    ).fit(X_train, uplift_train)
    desc = leaf_descriptions(tree, list(X_train.columns))
    leaf_tr = tree.apply(X_train)
    leaf_te = tree.apply(X_test)
    t_test, y_test = np.asarray(t_test), np.asarray(y_test)
    rows = []
    for leaf, text in desc.items():
        m = leaf_te == leaf
        tm, cm = m & (t_test == 1), m & (t_test == 0)
        row = {
            "leaf": int(leaf),
            "segment": text,
            "n_train": int((leaf_tr == leaf).sum()),
            "share_train": float((leaf_tr == leaf).mean()),
            "predicted_uplift": float(tree.tree_.value[leaf].ravel()[0]),
            "n_test": int(m.sum()),
        }
        if tm.any() and cm.any():
            st = two_proportion_diff(
                int(y_test[tm].sum()), int(tm.sum()), int(y_test[cm].sum()), int(cm.sum())
            )
            row.update(
                observed_uplift=st["diff"],
                ci_low=st["ci_low"],
                ci_high=st["ci_high"],
                rate_treated=st["mean_treated"],
                rate_control=st["mean_control"],
            )
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values("predicted_uplift", ascending=False)
    return tree, tab.reset_index(drop=True)


def plot_profile_tree(tree: DecisionTreeRegressor, feature_names: list[str], path: Path) -> None:
    """Save the surrogate tree (values = mean predicted uplift)."""
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(
        tree,
        feature_names=feature_names,
        filled=True,
        impurity=False,
        precision=4,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Surrogate tree of predicted uplift (train). value = mean predicted uplift")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
