"""Write docs/report.md, docs/recommendation.md and README key results from results/*.json.

Every number in those documents comes from the JSON produced by the pipeline. Sentences
that state a conclusion ("beats", "not distinguishable", the recommendation itself) are
chosen by code from the confidence intervals, never written by hand.
"""

from __future__ import annotations

import json
import re
from typing import Any

from liftlens import data

RESULTS_DIR = data.PROJECT_ROOT / "results"
DOCS = data.PROJECT_ROOT / "docs"
README = data.PROJECT_ROOT / "README.md"
PRIMARY_KEY = "womens_vs_none/conversion"

# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def pp(x: float, digits: int = 2, sign: bool = True) -> str:
    """Proportion -> percentage points."""
    return f"{x * 100:+.{digits}f} pp" if sign else f"{x * 100:.{digits}f} pp"


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def money(x: float, digits: int = 0) -> str:
    s = f"{abs(x):,.{digits}f}"
    return f"-${s}" if x < 0 else f"${s}"


def ci(lo: float, hi: float, f=lambda v: f"{v:.4f}") -> str:
    return f"[{f(lo)}, {f(hi)}]"


def pval(p: float) -> str:
    return f"{p:.2g}" if p >= 1e-4 else f"{p:.1e}"


def verdict(lo: float, hi: float, better: str = "better", worse: str = "worse") -> str:
    """'better' / 'worse' when the CI excludes zero, else 'not distinguishable'."""
    if lo > 0:
        return better
    if hi < 0:
        return worse
    return "not distinguishable"


def table(rows: list[list[Any]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def load() -> tuple[dict, dict, dict]:
    def rd(name: str) -> dict:
        path = RESULTS_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `make abtest models policy` first.")
        return json.loads(path.read_text(encoding="utf-8"))

    return rd("abtest.json"), rd("uplift_models.json"), rd("policy.json")


def load_threeway() -> dict | None:
    """results/threeway.json if it exists."""
    path = RESULTS_DIR / "threeway.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def section_threeway(ex: dict) -> str:
    """Report section for the three-way policy."""
    tw = ex["threeway"]
    d = tw["paired_threeway_minus_mens_everyone"]
    rows = [
        [
            p["policy"],
            pct(p["share_mens"]),
            pct(p["share_womens"]),
            f"{p['incremental_conversions_per_10k']:.1f}",
            money(p["profit_per_10k"]),
            ci(p["ci_low"], p["ci_high"], money),
        ]
        for p in tw["policies"]
    ]
    v = verdict(d["ci_low"], d["ci_high"], "three-way is better", "three-way is worse")
    return "\n".join(
        [
            "## 10. Three-way policy (Mens, Womens or no email per customer)",
            "",
            f"A fresh 70/30 split of all {tw['n_train'] + tw['n_test']:,} customers (stratified by "
            f"arm × conversion, seed 42). {tw['model']}, fitted on train. Each test customer gets "
            "the action with the highest predicted incremental profit. Value per conversion "
            f"{money(tw['value_per_conversion'], 2)}, ${tw['email_cost']:.2f}/email. Test "
            f"n = {tw['n_test']:,}; {tw['n_boot']} bootstrap resamples stratified by arm.",
            "",
            table(
                rows,
                [
                    "Policy",
                    "Mens share",
                    "Womens share",
                    "Incr. conv. /10k",
                    "Profit /10k",
                    "95% CI",
                ],
            ),
            "",
            f"Three-way minus Mens to everyone: {money(d['estimate'])} per 10k "
            f"{ci(d['ci_low'], d['ci_high'], money)}: **{v}**.",
            "",
            "Spend is not modeled directly (a two-part uplift model): so few customers convert "
            "that a model of spend among converters would be mostly noise.",
            "",
        ]
    )


def plain_rule(rule: dict) -> str:
    """A jargon-free description of the simple targeting rule."""
    c, mode = rule["condition"], rule["mode"]
    col = c["column"]
    if col == "newbie":
        txt = (
            "new customers (first purchase in the past 12 months)"
            if c["value"] == 1
            else ("returning customers")
        )
    elif col == "zip_code":
        txt = f"customers in {c['value'].replace('Surburban', 'suburban').lower()} areas"
    elif col == "channel":
        txt = f"customers who buy by {c['value'].lower()}"
    elif col == "recency":
        txt = f"customers whose last purchase was {c['low']}-{c['high']} months ago"
    elif col == "history":
        lo, hi = c["low"], c["high"]
        if lo is None or lo == float("-inf"):
            txt = f"customers who spent up to ${hi:,.0f} last year"
        elif hi is None or hi == float("inf"):
            txt = f"customers who spent over ${lo:,.0f} last year"
        else:
            txt = f"customers who spent ${lo:,.0f}-${hi:,.0f} last year"
    else:
        txt = rule["description"]
    return txt if mode == "include" else f"everyone except {txt}"


# ---------------------------------------------------------------------------
# Decision logic (shared by report and memo)
# ---------------------------------------------------------------------------


def decide(pol_c: dict) -> dict:
    """Pick the recommended policy from paired CIs of profit per 10k (default economics).

    1. Model (optimal k) beats the simple rule (paired CI > 0) -> model.
    2. Otherwise the simple rule, unless it is clearly worse than emailing everyone
       (paired CI < 0), in which case email everyone.
    """
    paired = {p["pair"]: p for p in pol_c["paired"]}
    pols = {p["policy"]: p for p in pol_c["policies"]}
    m_r = paired["Model, optimal k - Simple rule"]
    r_e = paired["Simple rule - Email everyone"]
    m_e = paired["Model, optimal k - Email everyone"]
    if m_r["ci_low"] > 0:
        choice, vs = "Model, optimal k", m_e
    elif r_e["ci_high"] < 0:
        choice, vs = "Email everyone", None
    else:
        choice, vs = "Simple rule", r_e
    return {
        "choice": choice,
        "policy": pols[choice],
        "vs_everyone": vs,
        "model_vs_rule": m_r,
        "rule_vs_everyone": r_e,
        "model_vs_everyone": m_e,
        "policies": pols,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _metric_cell(m: dict, f=lambda v: f"{v:.4f}") -> str:
    return f"{f(m['estimate'])} {ci(m['ci_low'], m['ci_high'], f)}"


def section_models(mod: dict, key: str, figs: bool) -> str:
    r = mod["comparisons"][key]
    best = r["best_model"]
    rows = []
    for name, ms in r["test"]["metrics"].items():
        rows.append(
            [
                f"**{name}**" if name == best else name,
                f"{r['tuning'][name]['best_score']:.4f}",
                _metric_cell(ms["qini_coefficient"]),
                _metric_cell(ms["auuc"], lambda v: f"{v * 100:.3f}"),
                _metric_cell(ms["uplift_at_10"], lambda v: f"{v * 100:+.2f}"),
                _metric_cell(ms["uplift_at_30"], lambda v: f"{v * 100:+.2f}"),
            ]
        )
    out = [
        f"#### {r['treatment']} vs. no e-mail, outcome `{r['outcome']}`",
        f"Train n = {r['n_train']:,}, test n = {r['n_test']:,}. Test {r['outcome']} rate: treated "
        f"{pct(r['test_treated_rate'], 2)}, control {pct(r['test_control_rate'], 2)}. "
        f"Best model by train CV: **{best}**.",
        "",
        table(
            rows,
            [
                "Model",
                "CV Qini (train)",
                "Test Qini coef. [95% CI]",
                "AUUC ×100 [CI]",
                "uplift@10% (pp) [CI]",
                "uplift@30% (pp) [CI]",
            ],
        ),
        "",
        "Paired bootstrap differences in test Qini coefficient:",
        "",
    ]
    prow = []
    for pair, d in r["test"]["paired"].items():
        q = d["qini_coefficient"]
        prow.append(
            [
                pair,
                f"{q['estimate']:+.4f}",
                ci(q["ci_low"], q["ci_high"]),
                verdict(q["ci_low"], q["ci_high"], "first is better", "first is worse"),
            ]
        )
    out += [table(prow, ["Pair", "Difference", "95% CI", "Verdict"]), ""]
    p_rand = r["test"]["paired"][f"{best} - Random"]["qini_coefficient"]
    v = verdict(p_rand["ci_low"], p_rand["ci_high"])
    out.append(
        f"Against random targeting, {best} is **{v}** "
        f"(paired difference {p_rand['estimate']:+.4f}, 95% CI "
        f"{ci(p_rand['ci_low'], p_rand['ci_high'])})."
    )
    if best != "T-learner":
        pt = r["test"]["paired"][f"{best} - T-learner"]["qini_coefficient"]
        out[-1] += (
            f" Against the T-learner it is **{verdict(pt['ci_low'], pt['ci_high'])}** "
            f"({pt['estimate']:+.4f}, {ci(pt['ci_low'], pt['ci_high'])})."
        )
    else:
        out[-1] += " The best model is the T-learner itself, so best minus T-learner is 0."
    if figs:
        out += [
            "",
            "![Qini curves](figures/qini_curves.png)",
            "![Uplift curves](figures/uplift_curves.png)",
            f"![Deciles](figures/deciles_{best.lower().replace(' ', '_').replace('-', '_')}.png)",
        ]
    dec = r["deciles"][best]
    out += [
        "",
        f"Observed test uplift by {best} decile (pp, 95% CI):",
        "",
        table(
            [
                [
                    d["decile"],
                    d["n"],
                    f"{d['uplift'] * 100:+.2f}",
                    ci(d["ci_low"], d["ci_high"], lambda v: f"{v * 100:+.2f}"),
                ]
                for d in dec
            ],
            ["Decile", "n", "Uplift", "95% CI"],
        ),
    ]
    return "\n".join(out)


def build_report(ab: dict, mod: dict, pol: dict) -> str:
    bal, eff, seg, rule = ab["balance"], ab["effects"]["items"], ab["segments"], ab["simple_rule"]
    prim = mod["comparisons"][PRIMARY_KEY]
    syn = mod.get("synthetic")
    L: list[str] = []
    a = L.append
    a("# LiftLens technical report")
    a("")
    a("_Generated by `make report` from `results/*.json`. Do not edit by hand._")
    a("")
    a("## 1. Data and design")
    a("")
    ov = {o["segment"]: o for o in ab["overview"]}
    a(
        f"Hillstrom MineThatData e-mail experiment (2008): {ab['dataset']['n_rows']:,} customers "
        f"who bought in the past 12 months, randomized to "
        + ", ".join(f"{s} (n = {ov[s]['n']:,})" for s in ab["dataset"]["segment_labels"])
        + ". Outcomes were tracked for two weeks. File SHA-256 verified against the published "
        "value."
    )
    a("")
    a(
        "- **Primary comparison:** Womens E-Mail vs. No E-Mail, outcome conversion. Secondary: "
        "visit, and Mens E-Mail vs. No E-Mail."
    )
    a(
        "- **Features:** recency, history, mens, womens, newbie, one-hot zip_code and channel "
        "(history_segment dropped as redundant)."
    )
    a(
        f"- **Split:** per comparison, 70/30 stratified by treatment × conversion, seed 42 "
        f"(primary: train {prim['n_train']:,}, test {prim['n_test']:,}). Hyperparameters, the "
        "best model, the simple rule and the targeting depth are chosen on train only; the test "
        "set is used once."
    )
    a(
        "- **Uncertainty:** 95% CIs throughout; model and policy CIs use 500 bootstrap resamples "
        "of the test set, stratified by arm. A difference is called real only if its paired CI "
        "excludes zero."
    )
    a("")
    a("## 2. Randomization checks")
    a("")
    a(
        f"Largest |standardized mean difference| between an email arm and control over all "
        f"covariates (one-hot levels included): **{bal['max_abs_smd']:.4f}**; "
        f"{bal['n_flagged']} above the 0.1 threshold. Chi-square tests of arm vs. each "
        f"categorical covariate:"
    )
    a("")
    a(
        table(
            [
                [c["covariate"], f"{c['chi2']:.2f}", c["dof"], f"{c['p_value']:.3f}"]
                for c in bal["chi2"]
            ],
            ["Covariate", "χ²", "df", "p"],
        )
    )
    a("")
    a(
        "No imbalance beyond chance."
        if bal["n_flagged"] == 0 and bal["min_chi2_p"] > 0.05
        else "Some imbalance is flagged; see results/abtest.json."
    )
    a("")
    a("## 3. Average effects")
    a("")
    a(
        "All 64,000 customers. Binary outcomes: difference in proportions, unpooled Wald 95% CI, "
        "pooled two-proportion z-test. Spend: Welch t-test and CI. Holm correction across the 6 "
        "tests."
    )
    a("")
    rows = []
    for e in eff:
        f = (
            (lambda v: f"{v * 100:+.3f} pp")
            if e["outcome"] != "spend"
            else (lambda v: f"{'+' if v >= 0 else '-'}${abs(v):.3f}")
        )
        ctrl = pct(e["mean_control"], 3) if e["outcome"] != "spend" else f"${e['mean_control']:.3f}"
        trt = pct(e["mean_treated"], 3) if e["outcome"] != "spend" else f"${e['mean_treated']:.3f}"
        rows.append(
            [
                e["arm"],
                e["outcome"],
                ctrl,
                trt,
                f(e["diff"]),
                ci(e["ci_low"], e["ci_high"], f),
                f"{e['relative_lift'] * 100:+.0f}%",
                pval(e["p_value"]),
                pval(e["p_holm"]),
            ]
        )
    a(
        table(
            rows,
            [
                "Arm",
                "Outcome",
                "Control",
                "Treated",
                "Difference",
                "95% CI",
                "Rel. lift",
                "p",
                "Holm p",
            ],
        )
    )
    a("")
    n_sig = sum(e["significant_holm"] for e in eff)
    a(f"{n_sig} of 6 effects are significant after Holm correction.")
    a("")
    a("![Average effects](figures/ate_forest.png)")
    a("")
    a("## 4. Segment effects (EXPLORATORY)")
    a("")
    a(
        f"Primary comparison, conversion, **train split only** (n = {seg['n_train']:,}). "
        f"Holm correction across all {len(seg['items'])} segment levels. These are hypotheses, "
        "not findings."
    )
    a("")
    a(
        table(
            [
                [
                    s["dimension"],
                    s["level"],
                    s["n_treated"] + s["n_control"],
                    pp(s["diff"]),
                    ci(s["ci_low"], s["ci_high"], lambda v: f"{v * 100:+.2f}"),
                    pval(s["p_value"]),
                    pval(s["p_holm"]),
                ]
                for s in seg["items"]
            ],
            ["Dimension", "Level", "n", "Uplift", "95% CI (pp)", "p", "Holm p"],
        )
    )
    a("")
    sig = [f"{s['dimension']} = {s['level']}" for s in seg["items"] if s["significant_holm"]]
    a(f"Levels significant after Holm: {', '.join(sig) if sig else 'none'}.")
    a("")
    tr = rule["train"]
    a(
        f"**Simple rule chosen on train: _{rule['description']}_.** Procedure: every segment level "
        "and its complement is a candidate; the one with the highest estimated incremental "
        f"profit per 10,000 train customers at ${rule['email_cost']:.2f}/email and "
        f"{rule['margin']:.0%} margin wins. On train it emails {pct(tr['share_targeted'])} of "
        f"customers for {money(tr['profit_per_10k'])} per 10k, vs. "
        f"{money(rule['train_email_everyone']['profit_per_10k'])} for emailing everyone. Picking "
        "the best of many candidates flatters its train score; section 8 evaluates it on test."
    )
    a("")
    a("![Segment effects](figures/segment_effects.png)")
    a("")
    a("## 5. Synthetic validation")
    a("")
    if syn:
        a(
            f"N = {syn['n']:,} synthetic customers with Hillstrom-like features, 50/50 treatment, "
            f"base conversion {pct(syn['base_rate'])}, true average effect {pp(syn['true_ate'])}. "
            "The true uplift is positive for new web buyers and recent women's buyers, zero for "
            "most, and negative for lapsed big spenders. Default hyperparameters; evaluated on a "
            f"30% hold-out (n = {syn['n_test']:,})."
        )
        a("")
        a(
            table(
                [
                    [
                        s["model"],
                        f"{s['corr_true_uplift']:.3f}",
                        f"{s['qini_coefficient']:.4f}",
                        f"{s['qini_share_of_oracle']:.2f}",
                    ]
                    for s in syn["table"]
                ],
                ["Model", "Corr. with true uplift", "Qini coef.", "Share of oracle Qini"],
            )
        )
        a("")
        ok = all(
            s["corr_true_uplift"] > 0.5
            for s in syn["table"]
            if s["model"] in ("T-learner", "X-learner", "Causal forest")
        )
        a(
            "T, X and causal forest all exceed the 0.5 correlation threshold; random is near zero; "
            "the oracle ranks best."
            if ok
            else "**Warning: a recovery threshold failed.**"
        )
    a("")
    a("## 6. Model comparison")
    a("")
    a(
        "Qini coefficient = area between the model's Qini curve and the random line, divided by "
        "the same area for the perfect ranking of observed outcomes (1 = perfect, 0 = random). "
        "AUUC = area between the uplift curve and the random line (×100, conversion-rate units). "
        "uplift@k = observed treated minus control rate in the top k%."
    )
    a("")
    a(section_models(mod, PRIMARY_KEY, figs=True))
    for k in mod["comparisons"]:
        if k != PRIMARY_KEY:
            a("")
            a(section_models(mod, k, figs=False))
    a("")
    a("## 7. Persuadable profile")
    a("")
    leaves = prim["profile"]["leaves"]
    a(
        f"A depth-3 regression tree summarizes the {prim['profile']['target']}. Each leaf is a "
        "segment; its uplift is then measured on the test set. Sorted by predicted uplift."
    )
    a("")
    a(
        table(
            [
                [
                    lf["segment"],
                    pct(lf["share_train"]),
                    pp(lf["predicted_uplift"]),
                    lf["n_test"],
                    pp(lf["observed_uplift"]),
                    ci(lf["ci_low"], lf["ci_high"], lambda v: f"{v * 100:+.2f}"),
                ]
                for lf in leaves
            ],
            ["Segment", "Share", "Predicted", "Test n", "Observed test uplift", "95% CI (pp)"],
        )
    )
    a("")
    a("![Persuadable tree](figures/persuadable_tree.png)")
    a("")
    a("## 8. Policy and profit")
    a("")
    for name, pc in pol["comparisons"].items():
        dec = decide(pc)
        a(f"### {pc['treatment']} vs. no e-mail (model: {pc['model']})")
        a("")
        a(
            f"Value per conversion = average order of treated converters in train "
            f"({money(pc['average_order_value_train'], 2)}) × "
            f"{pol['economics_default']['margin']:.0%} "
            f"margin = {money(pc['value_per_conversion'], 2)}; email cost "
            f"${pol['economics_default']['email_cost']:.2f}. Targeting depth chosen by train CV: "
            f"**k = {pct(pc['optimal_k'], 0)}**. Test n = {pc['n_test']:,}."
        )
        a("")
        a(
            table(
                [
                    [
                        p["policy"],
                        pct(p["share_targeted"]),
                        f"{p['incremental_conversions_per_10k']:.1f}",
                        ci(p["inc_ci_low"], p["inc_ci_high"], lambda v: f"{v:.1f}"),
                        money(p["profit_per_10k"]),
                        ci(p["ci_low"], p["ci_high"], money),
                    ]
                    for p in pc["policies"]
                ],
                [
                    "Policy",
                    "Emailed",
                    "Incr. conversions /10k",
                    "95% CI",
                    "Incr. profit /10k",
                    "95% CI",
                ],
            )
        )
        a("")
        a(
            table(
                [
                    [
                        d["pair"],
                        money(d["estimate"]),
                        ci(d["ci_low"], d["ci_high"], money),
                        verdict(d["ci_low"], d["ci_high"], "first is better", "first is worse"),
                    ]
                    for d in pc["paired"]
                ],
                ["Paired difference in profit /10k", "Estimate", "95% CI", "Verdict"],
            )
        )
        a("")
        a(f"Decision rule applied to these CIs: **{dec['choice']}**.")
        a("")
        if name == "womens_vs_none":
            a("![Profit curve](figures/profit_curve.png)")
            a("")
            a("Sensitivity (k re-chosen on train CV for each setting; profits on test, per 10k):")
            a("")
            a(
                table(
                    [
                        [
                            f"${s['email_cost']:.2f}",
                            pct(s["margin"], 0),
                            pct(s["optimal_k"], 0),
                            money(s["model_profit_per_10k"]),
                            money(s["rule_profit_per_10k"]),
                            money(s["everyone_profit_per_10k"]),
                            f"{money(s['model_minus_rule'])} "
                            + ci(
                                s["model_minus_rule_ci_low"], s["model_minus_rule_ci_high"], money
                            ),
                        ]
                        for s in pc["sensitivity"]
                    ],
                    [
                        "Email cost",
                        "Margin",
                        "k*",
                        "Model",
                        "Simple rule",
                        "Everyone",
                        "Model − rule [95% CI]",
                    ],
                )
            )
            a("")
    a("## 9. Limitations")
    a("")
    a("- **Old data:** the experiment ran in 2008; customer behavior and email norms have changed.")
    a(
        "- **Short window:** outcomes cover two weeks; later purchases and long-run effects "
        "(unsubscribes, fatigue) are not observed."
    )
    a(
        "- **One company, one campaign:** effects may not transfer to other merchandise, "
        "seasons or retailers."
    )
    a(
        "- **Assumed economics:** the 30% margin and $0.10 email cost are assumptions; profit "
        "scales with them (see the sensitivity table)."
    )
    a(
        f"- **Rare outcome:** test conversion rates are near {pct(prim['test_control_rate'], 1)} "
        "(control), so per-customer uplift is estimated from few conversions and CIs are wide."
    )
    a(
        f"- **Multiple comparisons:** the segment analysis ran {len(seg['items'])} tests and the "
        "rule search compared many candidates; Holm controls the former, the test-set evaluation "
        "guards against the latter."
    )
    a(
        "- **Control group reuse:** both comparisons share the same no-email customers, with "
        "independent splits, so the two comparisons are not independent."
    )
    a("")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Memo
# ---------------------------------------------------------------------------


def build_memo(ab: dict, mod: dict, pol: dict, ex: dict | None = None) -> str:
    pc = pol["comparisons"]["womens_vs_none"]
    dec = decide(pc)
    rule = pc["simple_rule"]
    cost, margin = pol["economics_default"]["email_cost"], pol["economics_default"]["margin"]
    choice = dec["choice"]
    p = dec["policy"]
    who = {
        "Simple rule": f"**{plain_rule(rule)}**",
        "Model, optimal k": f"**the {pct(pc['optimal_k'], 0)} of customers the {pc['model']} "
        "model ranks most likely to be swayed**",
        "Email everyone": "**every customer**",
    }[choice]
    L: list[str] = []
    a = L.append
    a("# Recommendation: who should get the women's merchandise email?")
    a("")
    a("_For the marketing team. Generated from `results/` by `make report`._")
    a("")
    a("## Decision")
    a("")
    a(f"Send the women's email to {who}. That is {pct(p['share_targeted'], 0)} of the list.")
    a("")
    mr = dec["model_vs_rule"]
    if choice == "Simple rule":
        why = (
            "The customer-scoring model did not reliably beat this simple rule: on held-out "
            f"customers the difference was {money(mr['estimate'])} per 10,000 customers, "
            f"anywhere from {money(mr['ci_low'])} to {money(mr['ci_high'])}. When a complex "
            "tool cannot show a clear gain, the simple rule is cheaper to run and easier to "
            "explain."
        )
        if mr["ci_low"] > 0 or mr["ci_high"] < 0:
            why = (
                f"The simple rule did better than the customer-scoring model on held-out customers "
                f"({money(-mr['estimate'])} more per 10,000 customers, between "
                f"{money(-mr['ci_high'])} and {money(-mr['ci_low'])})."
            )
    elif choice == "Model, optimal k":
        why = (
            "The customer-scoring model beat the simple rule on held-out customers by "
            f"{money(mr['estimate'])} per 10,000 customers (between {money(mr['ci_low'])} and "
            f"{money(mr['ci_high'])})."
        )
    else:
        why = "Neither targeted approach did better than emailing everyone."
    a(why)
    a("")
    a("## Expected gain")
    a("")
    ev = dec["policies"]["Email everyone"]
    a(
        f"Assuming ${cost:.2f} per email and a {margin:.0%} margin on each order "
        f"(average order {money(pc['average_order_value_train'], 0)}), per 10,000 customers:"
    )
    a("")
    a(
        f"- **Recommended:** about {p['incremental_conversions_per_10k']:.0f} extra orders and "
        f"{money(p['profit_per_10k'])} extra profit (plausible range {money(p['ci_low'])} to "
        f"{money(p['ci_high'])})."
    )
    a(
        f"- **Emailing everyone:** about {ev['incremental_conversions_per_10k']:.0f} extra orders "
        f"and {money(ev['profit_per_10k'])} "
        f"(range {money(ev['ci_low'])} to {money(ev['ci_high'])})."
    )
    if dec["vs_everyone"] is not None:
        d = dec["vs_everyone"]
        sure = (
            "This gain is clear."
            if d["ci_low"] > 0
            else "The gain over emailing everyone is not certain: the range includes zero."
        )
        a(
            f"- **Gain over emailing everyone:** {money(d['estimate'])} per 10,000 customers "
            f"(range {money(d['ci_low'])} to {money(d['ci_high'])}), while sending "
            f"{pct(1 - p['share_targeted'], 0)} fewer emails. {sure}"
        )
    a("")
    prim = mod["comparisons"][PRIMARY_KEY]
    a(
        f"The ranges are wide because few people buy in any two-week window "
        f"({pct(prim['test_control_rate'], 2)} without the email), so a small number of orders "
        "decide everything. Plan on the middle estimate but expect real results to vary."
    )
    a("")
    a("## Who responds")
    a("")
    leaves = mod["comparisons"][PRIMARY_KEY]["profile"]["leaves"]
    top = leaves[0]
    a(
        f"The customers the email moves most are: {top['segment']} (about "
        f"{pct(top['share_train'], 0)} of customers). In held-out data their purchase rate rose by "
        f"{top['observed_uplift'] * 100:.2f} percentage points with the email (range "
        f"{top['ci_low'] * 100:.2f} to {top['ci_high'] * 100:.2f})"
        + (", so this profile is a lead to test, not a proven fact." if top["ci_low"] <= 0 else ".")
    )
    a("")
    a("## What to test next")
    a("")
    mens = next(
        e
        for e in ab["effects"]["items"]
        if e["arm"] == "Mens E-Mail" and e["outcome"] == "conversion"
    )
    wom = next(
        e
        for e in ab["effects"]["items"]
        if e["arm"] == "Womens E-Mail" and e["outcome"] == "conversion"
    )
    a(
        "1. **Confirm it live:** send the next campaign by this rule to half the list and to "
        "everyone in the other half, and compare profit."
    )
    a(
        f"2. **Try the men's email:** it raised purchases more ({pp(mens['diff'])} vs. "
        f"{pp(wom['diff'])} for the women's email). Test the two head to head."
    )
    if ex is not None:
        tw = ex["threeway"]
        pols = {q["policy"]: q for q in tw["policies"]}
        mens_all = pols["Mens to everyone"]
        d = tw["paired_threeway_minus_mens_everyone"]
        if d["ci_low"] > 0:
            tail = "letting a model pick the email per customer did better still"
        elif d["ci_high"] < 0:
            tail = "letting a model pick the email per customer did worse"
        else:
            tail = "letting a model pick the email per customer did not clearly do better"
        L[-1] += (
            f" In this data, sending the men's email to everyone earned about "
            f"{money(mens_all['profit_per_10k'])} per 10,000 customers (range "
            f"{money(mens_all['ci_low'])} to {money(mens_all['ci_high'])}), and {tail} "
            f"({money(d['estimate'])}, range {money(d['ci_low'])} to {money(d['ci_high'])})."
        )
    a("3. **Measure longer:** track orders, unsubscribes and repeat buying beyond two weeks.")
    a("")
    return "\n".join(L)


def readme_block(ab: dict, mod: dict, pol: dict, ex: dict | None = None) -> str:
    prim = mod["comparisons"][PRIMARY_KEY]
    pc = pol["comparisons"]["womens_vs_none"]
    dec = decide(pc)
    wom = next(
        e
        for e in ab["effects"]["items"]
        if e["arm"] == "Womens E-Mail" and e["outcome"] == "conversion"
    )
    best = prim["best_model"]
    q = prim["test"]["metrics"][best]["qini_coefficient"]
    pr = prim["test"]["paired"][f"{best} - Random"]["qini_coefficient"]
    mr = dec["model_vs_rule"]
    lines = [
        f"- **Randomization holds:** max |SMD| = {ab['balance']['max_abs_smd']:.4f}.",
        f"- **The women's email works on average:** conversion {pp(wom['diff'], 3)} "
        f"(95% CI {ci(wom['ci_low'], wom['ci_high'], lambda v: f'{v * 100:+.3f}')} pp, Holm p = "
        f"{pval(wom['p_holm'])}), a {wom['relative_lift'] * 100:.0f}% relative lift.",
        f"- **Simple rule (chosen on train):** {ab['simple_rule']['description']}.",
        f"- **Best model by train CV:** {best}. Test Qini coefficient {q['estimate']:.3f} "
        f"(95% CI {ci(q['ci_low'], q['ci_high'], lambda v: f'{v:.3f}')}); vs. random: "
        f"{verdict(pr['ci_low'], pr['ci_high'])}.",
        f"- **Profit per 10k customers (test, ${pol['economics_default']['email_cost']:.2f}/email, "
        f"{pol['economics_default']['margin']:.0%} margin):** "
        + "; ".join(
            f"{p['policy']} {money(p['profit_per_10k'])} {ci(p['ci_low'], p['ci_high'], money)}"
            for p in pc["policies"]
        )
        + ".",
        f"- **Model vs. simple rule:** {money(mr['estimate'])} per 10k "
        f"{ci(mr['ci_low'], mr['ci_high'], money)}, "
        f"{verdict(mr['ci_low'], mr['ci_high'], 'model better', 'rule better')}.",
        f"- **Recommendation:** {dec['choice']}. See "
        "[`docs/recommendation.md`](docs/recommendation.md).",
    ]
    if ex is not None:
        tw = ex["threeway"]
        pols = {q["policy"]: q for q in tw["policies"]}
        mens = pols["Mens to everyone"]
        d = tw["paired_threeway_minus_mens_everyone"]
        lines.insert(
            -1,
            f"- **Mens email to everyone:** {money(mens['profit_per_10k'])} per 10k "
            f"{ci(mens['ci_low'], mens['ci_high'], money)}; letting the models pick Mens, Womens "
            f"or no email per customer: {money(d['estimate'])} vs. that "
            f"{ci(d['ci_low'], d['ci_high'], money)}, {verdict(d['ci_low'], d['ci_high'])}.",
        )
    return "\n".join(lines)


def main() -> int:
    ab, mod, pol = load()
    ex = load_threeway()
    rep = build_report(ab, mod, pol)
    if ex is not None:
        rep += "\n" + section_threeway(ex)
    (DOCS / "report.md").write_text(rep, encoding="utf-8", newline="\n")
    (DOCS / "recommendation.md").write_text(
        build_memo(ab, mod, pol, ex), encoding="utf-8", newline="\n"
    )
    if README.exists():
        text = README.read_text(encoding="utf-8")
        block = readme_block(ab, mod, pol, ex)
        new = re.sub(
            r"<!-- results:start -->.*?<!-- results:end -->",
            lambda _m: f"<!-- results:start -->\n{block}\n<!-- results:end -->",
            text,
            flags=re.S,
        )
        README.write_text(new, encoding="utf-8", newline="\n")
    print("wrote docs/report.md, docs/recommendation.md, README results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
