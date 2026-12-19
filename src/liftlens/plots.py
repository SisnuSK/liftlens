"""Figures for model evaluation and targeting policy."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {
    "Random": "#9e9e9e",
    "S-learner": "#1f77b4",
    "T-learner": "#ff7f0e",
    "X-learner": "#2ca02c",
    "Class transformation": "#9467bd",
    "Causal forest": "#d62728",
}


def plot_curves(
    curves: dict[str, dict[str, list]],
    kind: str,
    title: str,
    path: Path,
    best: str | None = None,
) -> None:
    """Qini or uplift curves for all models, with the random line (curve units per customer)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    end = None
    for name, c in curves.items():
        x, y = np.asarray(c["x"]), np.asarray(c["y"]) * 10_000
        lw = 2.5 if name == best else 1.4
        ax.plot(
            x * 100,
            y,
            label=name + (" (CV best)" if name == best else ""),
            color=COLORS.get(name),
            lw=lw,
        )
        end = y[-1]
    if end is not None:
        ax.plot([0, 100], [0, end], color="black", ls="--", lw=1, label="random targeting")
    ax.set_xlabel("Share of customers targeted (%), ranked by predicted uplift")
    ylabel = (
        "Qini: incremental conversions"
        if kind == "qini"
        else "Uplift curve: incremental conversions"
    )
    ax.set_ylabel(f"{ylabel} per 10,000 customers")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_deciles(tab: pd.DataFrame, title: str, path: Path) -> None:
    """Observed uplift (with 95% CI) by predicted-uplift decile."""
    fig, ax = plt.subplots(figsize=(7, 4))
    d = tab["uplift"] * 100
    err = np.vstack([d - tab["ci_low"] * 100, tab["ci_high"] * 100 - d])
    ax.bar(tab["decile"], d, color="#1f4e79", alpha=0.8)
    ax.errorbar(tab["decile"], d, yerr=err, fmt="none", ecolor="black", capsize=3)
    ax.axhline(0, color="grey", lw=1)
    ax.set_xticks(tab["decile"])
    ax.set_xlabel("Predicted-uplift decile (1 = highest)")
    ax.set_ylabel("Observed uplift, pp (treated - control)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_profit_curve(
    test_curve: pd.DataFrame,
    cv_curve: pd.DataFrame,
    refs: dict[str, tuple[float, float, float]],
    k_star: float,
    title: str,
    path: Path,
) -> None:
    """Test-set profit per 10k vs. targeting depth (95% bootstrap band), train-CV curve, refs.

    ``refs`` maps a policy name to (estimate, ci_low, ci_high) drawn as horizontal lines.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    k = test_curve["k"] * 100
    ax.fill_between(
        k,
        test_curve["ci_low"],
        test_curve["ci_high"],
        color="#1f4e79",
        alpha=0.15,
        label="95% bootstrap band (test)",
    )
    ax.plot(
        k,
        test_curve["profit_per_10k"],
        color="#1f4e79",
        marker="o",
        ms=3,
        label="model top-k% (test)",
    )
    ax.plot(
        cv_curve["k"] * 100,
        cv_curve["profit_per_10k"],
        color="#1f4e79",
        ls=":",
        label="model top-k% (train CV, used to pick k)",
    )
    styles = {"Email everyone": "#2e8b57", "Simple rule": "#c0392b"}
    for name, (est, _lo, _hi) in refs.items():
        ax.axhline(est, color=styles.get(name, "grey"), ls="--", lw=1.2, label=f"{name} (test)")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(k_star * 100, color="grey", ls="-.", lw=1, label=f"k chosen on train = {k_star:.0%}")
    ax.set_xlabel("Share of customers emailed (%), ranked by predicted uplift")
    ax.set_ylabel("Incremental profit per 10,000 customers ($)")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
