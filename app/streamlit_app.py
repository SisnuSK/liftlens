"""LiftLens Streamlit app. Reads only precomputed files in results/; trains nothing.

Run with `make app` after `make all`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from liftlens import policy

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COMPARISONS = {
    "Womens e-mail vs. no e-mail": "womens_vs_none",
    "Mens e-mail vs. no e-mail": "mens_vs_none",
}
ARM = {"womens_vs_none": "Womens E-Mail", "mens_vs_none": "Mens E-Mail"}

st.set_page_config(page_title="LiftLens", layout="wide")


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


needed = ["abtest.json", "uplift_models.json", "policy.json"]
missing = [n for n in needed if not (RESULTS / n).exists()]
if missing:
    st.error(f"Missing {', '.join(missing)} in results/. Run `make all` first.")
    st.stop()

ab, mod, pol = (load_json(n) for n in needed)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("LiftLens")
comp_label = st.sidebar.selectbox("Comparison", list(COMPARISONS))
comp = COMPARISONS[comp_label]
outcome = st.sidebar.selectbox("Outcome", ["conversion", "visit"])
res = mod["comparisons"][f"{comp}/{outcome}"]
models = list(res["test"]["metrics"])
best = res["best_model"]
model = st.sidebar.selectbox(
    "Model", models, index=models.index(best), help=f"Default: {best}, the best model by train CV"
)
email_cost = st.sidebar.slider("Email cost ($ per email)", 0.01, 1.00, policy.EMAIL_COST, 0.01)
margin = st.sidebar.slider("Margin (share of revenue)", 0.05, 0.80, policy.MARGIN, 0.05)
st.sidebar.caption(
    "Profit uses the conversion outcome. Value per conversion = average order of treated "
    "converters in the train split x margin."
)

n_test = res["n_test"]


def caption(extra: str = "") -> None:
    st.caption(
        f"Data: Hillstrom MineThatData e-mail experiment (2008), 64,000 customers. "
        f"{comp_label}; held-out test set n = {n_test:,}. "
        f"Intervals are 95% (bootstrap for model and policy metrics). {extra}"
    )


TABS = ["Experiment", "Models", "Targeting", "Persuadables"]
_default_tab = st.query_params.get("tab", TABS[0])  # e.g. ?tab=Models (used for screenshots)
tab1, tab2, tab3, tab4 = st.tabs(TABS, default=_default_tab if _default_tab in TABS else TABS[0])

# ---------------------------------------------------------------------------
# 1. Experiment
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("The experiment")
    caption("Average effects use all 64,000 customers; Holm-adjusted across 6 tests.")
    ov = pd.DataFrame(ab["overview"])
    ov_show = ov[["segment", "n", "visit_rate", "conversion_rate", "mean_spend"]].copy()
    ov_show["visit_rate"] = (ov_show["visit_rate"] * 100).round(2).astype(str) + "%"
    ov_show["conversion_rate"] = (ov_show["conversion_rate"] * 100).round(3).astype(str) + "%"
    ov_show["mean_spend"] = ov_show["mean_spend"].map("${:.3f}".format)
    c1, c2 = st.columns([1, 1])
    c1.markdown("**Arm sizes and outcomes**")
    c1.dataframe(ov_show, hide_index=True)

    smd = pd.DataFrame(ab["balance"]["smd"])
    smd = smd[smd["arm"] == ARM[comp]][["covariate", "mean_treated", "mean_control", "smd", "flag"]]
    c2.markdown(
        f"**Balance** ({ARM[comp]} vs. control): max |SMD| over all arms = "
        f"{ab['balance']['max_abs_smd']:.4f}; flagged (|SMD| > 0.1): {ab['balance']['n_flagged']}"
    )
    c2.dataframe(smd.round(4), hide_index=True)

    eff = pd.DataFrame(ab["effects"]["items"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.8))
    for ax, oc in zip(axes, ["visit", "conversion", "spend"], strict=True):
        sub = eff[eff["outcome"] == oc].reset_index(drop=True)
        sc = 100 if oc != "spend" else 1
        d = sub["diff"] * sc
        ax.errorbar(
            d,
            range(len(sub)),
            xerr=[d - sub["ci_low"] * sc, sub["ci_high"] * sc - d],
            fmt="o",
            capsize=4,
        )
        ax.axvline(0, color="grey", ls="--")
        ax.set_yticks(range(len(sub)), [a.replace(" E-Mail", "") for a in sub["arm"]])
        ax.set_ylim(-0.6, len(sub) - 0.4)
        ax.set_title(f"{oc} ({'pp' if oc != 'spend' else '$'})")
    fig.tight_layout()
    st.markdown("**Average effect vs. no e-mail (95% CI)**")
    st.pyplot(fig)
    show = eff[
        ["arm", "outcome", "diff", "ci_low", "ci_high", "relative_lift", "p_value", "p_holm"]
    ]
    st.dataframe(
        show,
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.4g") for c in show.columns[2:]},
    )

# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
with tab2:
    st.subheader(f"Uplift models: {outcome}")
    caption(f"Best model chosen by 5-fold CV Qini on train: {best}. Test set used once.")
    c1, c2 = st.columns([1.1, 1])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, cur in res["curves"]["qini"].items():
        ax.plot(
            np.array(cur["x"]) * 100,
            np.array(cur["y"]) * 10_000,
            label=name,
            lw=2.5 if name == model else 1.2,
        )
    end = cur["y"][-1] * 10_000
    ax.plot([0, 100], [0, end], "k--", lw=1, label="random targeting")
    ax.set_xlabel("Share targeted (%)")
    ax.set_ylabel("Qini: incremental conversions per 10k")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    c1.pyplot(fig)

    rows = []
    for name, ms in res["test"]["metrics"].items():
        row = {"model": name, "CV Qini (train)": res["tuning"][name]["best_score"]}
        for mk, label in [
            ("qini_coefficient", "Qini coef."),
            ("auuc", "AUUC"),
            ("uplift_at_10", "uplift@10%"),
            ("uplift_at_30", "uplift@30%"),
        ]:
            v = ms[mk]
            row[label] = f"{v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]"
        rows.append(row)
    c2.markdown("**Test-set metrics, 95% bootstrap CI**")
    c2.dataframe(pd.DataFrame(rows), hide_index=True)
    pr = [
        {"pair": k, **{f: v["qini_coefficient"][f] for f in ("estimate", "ci_low", "ci_high")}}
        for k, v in res["test"]["paired"].items()
    ]
    pr = pd.DataFrame(pr)
    pr["verdict"] = np.where(
        (pr["ci_low"] > 0) | (pr["ci_high"] < 0), "differs", "not distinguishable"
    )
    c2.markdown("**Paired differences in Qini coefficient**")
    c2.dataframe(pr.round(4), hide_index=True)

    dec = pd.DataFrame(res["deciles"][model])
    fig, ax = plt.subplots(figsize=(7, 3))
    d = dec["uplift"] * 100
    ax.bar(dec["decile"], d)
    ax.errorbar(
        dec["decile"],
        d,
        yerr=[d - dec["ci_low"] * 100, dec["ci_high"] * 100 - d],
        fmt="none",
        ecolor="black",
        capsize=3,
    )
    ax.axhline(0, color="grey")
    ax.set_xlabel(f"{model}: predicted-uplift decile (1 = highest)")
    ax.set_ylabel("Observed uplift, pp")
    st.pyplot(fig)

# ---------------------------------------------------------------------------
# 3. Targeting
# ---------------------------------------------------------------------------
with tab3:
    p = pol["comparisons"][comp]
    pmodel = p["model"]
    st.subheader(f"Who to email: profit at ${email_cost:.2f} per email and {margin:.0%} margin")
    caption(f"Policy model: {pmodel} (conversion). Depth k is chosen on train CV, never on test.")
    if outcome != "conversion":
        st.info("Targeting is always based on the conversion outcome.")
    v = p["average_order_value_train"] * margin
    boot = load_csv(f"policy_boot_{comp}.csv")

    def profit_reps(name: str) -> np.ndarray:
        return (
            boot[f"inc|{name}"].to_numpy() * v - boot[f"share|{name}"].to_numpy() * 1e4 * email_cost
        )

    cv = pd.DataFrame(p["cv_curve"])
    cv_profit = cv["incremental_conversions_per_10k"] * v - cv["share_targeted"] * 1e4 * email_cost
    k_star = float(cv.loc[cv_profit.idxmax(), "k"])
    tc = pd.DataFrame(p["test_curve"])
    test_profit = (
        tc["incremental_conversions_per_10k"] * v - tc["share_targeted"] * 1e4 * email_cost
    )
    band = np.array([np.quantile(profit_reps(n), [0.025, 0.975]) for n in tc["policy"]])

    def summary(name: str, point_inc: float, share: float) -> dict:
        reps = profit_reps(name)
        lo, hi = np.quantile(reps, [0.025, 0.975])
        return {
            "policy": name,
            "share emailed": f"{share:.0%}",
            "profit per 10k": round(point_inc * v - share * 1e4 * email_cost, 1),
            "95% CI": f"[{lo:,.0f}, {hi:,.0f}]",
        }

    pols = pd.DataFrame(p["policies"]).set_index("policy")
    top_name = f"Model top {round(k_star * 100)}%"
    tci = tc.set_index("policy")
    table = [
        summary(n, pols.loc[n, "incremental_conversions_per_10k"], pols.loc[n, "share_targeted"])
        for n in ("Email everyone", "Email no one", "Simple rule")
    ]
    table.append(
        {
            **summary(
                top_name,
                tci.loc[top_name, "incremental_conversions_per_10k"],
                tci.loc[top_name, "share_targeted"],
            ),
            "policy": f"Model, optimal k ({k_star:.0%})",
        }
    )
    diff = profit_reps(top_name) - profit_reps("Simple rule")
    dlo, dhi = np.quantile(diff, [0.025, 0.975])

    c1, c2 = st.columns([1.3, 1])
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.fill_between(tc["k"] * 100, band[:, 0], band[:, 1], alpha=0.15)
    ax.plot(tc["k"] * 100, test_profit, marker="o", ms=3, label=f"{pmodel} top-k (test)")
    ax.plot(cv["k"] * 100, cv_profit, ls=":", label="train CV (picks k)")
    ax.axhline(table[0]["profit per 10k"], color="green", ls="--", label="email everyone")
    ax.axhline(table[2]["profit per 10k"], color="red", ls="--", label="simple rule")
    ax.axvline(k_star * 100, color="grey", ls="-.", label=f"k* = {k_star:.0%}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Share emailed (%)")
    ax.set_ylabel("Incremental profit per 10k customers ($)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    c1.pyplot(fig)
    c2.markdown(f"**Simple rule:** {p['simple_rule']['description']} (chosen on train)")
    c2.dataframe(pd.DataFrame(table), hide_index=True)
    verdict = "differs" if (dlo > 0 or dhi < 0) else "not distinguishable"
    d_point = table[3]["profit per 10k"] - table[2]["profit per 10k"]
    c2.markdown(
        f"Model (k*) minus simple rule: **{d_point:,.0f}**"
        f" per 10k, 95% CI "
        f"[{dlo:,.0f}, {dhi:,.0f}], **{verdict}**."
    )

    st.markdown("**Download the test-set customers to email**")
    k_pick = st.select_slider(
        "Targeting depth", options=policy.KS, value=k_star, format_func=lambda k: f"{k:.0%}"
    )
    sc = load_csv(f"scores_test_{comp}_conversion.csv")
    chosen = sc.loc[policy.top_k_mask(sc[pmodel].to_numpy(), k_pick), ["customer_id", pmodel]]
    chosen = chosen.rename(columns={pmodel: "predicted_uplift"}).sort_values(
        "predicted_uplift", ascending=False
    )
    st.download_button(
        f"Download {len(chosen):,} customer IDs (top {k_pick:.0%})",
        chosen.to_csv(index=False),
        file_name=f"liftlens_{comp}_top{round(k_pick * 100)}.csv",
    )

# ---------------------------------------------------------------------------
# 4. Persuadables
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Who are the persuadables?")
    caption(
        "Depth-3 surrogate tree fitted on train; observed uplift measured on test (Wald 95% CI)."
    )
    leaves = pd.DataFrame(res["profile"]["leaves"])
    st.markdown(f"Summary of {res['profile']['target']}, {outcome}. Sorted by predicted uplift.")
    show = leaves[
        [
            "segment",
            "share_train",
            "predicted_uplift",
            "n_test",
            "observed_uplift",
            "ci_low",
            "ci_high",
        ]
    ].copy()
    for c in ("predicted_uplift", "observed_uplift", "ci_low", "ci_high"):
        show[c] = (show[c] * 100).round(2)
    show["share_train"] = (show["share_train"] * 100).round(1)
    st.dataframe(
        show.rename(
            columns={
                "share_train": "% of customers",
                "predicted_uplift": "predicted uplift (pp)",
                "observed_uplift": "observed test uplift (pp)",
                "ci_low": "CI low",
                "ci_high": "CI high",
            }
        ),
        hide_index=True,
    )
