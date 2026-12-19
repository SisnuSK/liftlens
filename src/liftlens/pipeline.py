"""Command-line entry point: ``python -m liftlens.pipeline {abtest,models,policy,threeway}``.

Writes ``results/*.json`` (+ per-customer CSVs) and figures under ``docs/figures/``.
The core functions ``run_models`` and ``run_policy`` do no file I/O except figures, so
tests can run them on small data.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from liftlens import abtest, data, learners, metrics, plots, policy, profile, synthetic, threeway

RESULTS_DIR = data.PROJECT_ROOT / "results"
FIGURES_DIR = data.PROJECT_ROOT / "docs" / "figures"

COSTS = [0.05, 0.10, 0.20, 0.50]
MARGINS = [0.20, 0.30, 0.40, 0.50]


@dataclass
class Config:
    """Run settings. Defaults are the full analysis; tests shrink them."""

    n_boot: int = 500
    n_splits: int = 5
    seed: int = 42
    comparisons: tuple[data.Comparison, ...] = (data.PRIMARY, data.SECONDARY)
    outcomes: tuple[str, ...] = ("conversion", "visit")
    model_names: tuple[str, ...] = tuple(learners.MODEL_NAMES)
    grids: dict[str, list[dict]] = field(default_factory=dict)  # override param_grid
    synthetic_n: int | None = 50_000  # None skips synthetic validation


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------


def to_jsonable(obj: Any) -> Any:
    """Recursively convert DataFrames and NumPy scalars to plain JSON types (NaN -> None)."""
    if isinstance(obj, pd.DataFrame):
        return [to_jsonable(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    return obj


def write_json(obj: Any, path: Path) -> None:
    """Write ``obj`` as indented JSON (after to_jsonable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the earlier pipeline stages first.")
    return json.loads(path.read_text(encoding="utf-8"))


def key(comp: data.Comparison, outcome: str) -> str:
    return f"{comp.name}/{outcome}"


def fig_suffix(comp: data.Comparison, outcome: str) -> str:
    """Primary comparison + conversion use the unsuffixed figure names."""
    return "" if (comp == data.PRIMARY and outcome == "conversion") else f"_{comp.name}_{outcome}"


def slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def run_models(
    df: pd.DataFrame, cfg: Config, figures_dir: Path | None = None
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """CV-tune every model on train, evaluate once on test, bootstrap, profile.

    Returns (JSON-able results, per-customer tables keyed by file stem).
    """
    results: dict[str, Any] = {
        "config": {
            "n_boot": cfg.n_boot,
            "n_splits": cfg.n_splits,
            "seed": cfg.seed,
            "metric_definitions": metrics.__doc__,
        }
    }
    tables: dict[str, pd.DataFrame] = {}
    if cfg.synthetic_n:
        syn = synthetic.validate(n=cfg.synthetic_n, seed=cfg.seed)
        results["synthetic"] = {**syn.attrs, "table": syn}

    results["comparisons"] = {}
    for comp in cfg.comparisons:
        train, test = data.comparison_split(df, comp)  # stratified by t x conversion
        xtr, xte = data.build_features(train), data.build_features(test)
        ttr, tte = train["t"].to_numpy(), test["t"].to_numpy()
        for outcome in cfg.outcomes:
            t0 = time.time()
            ytr, yte = train[outcome].to_numpy(), test[outcome].to_numpy()
            tuning, preds = {}, {}
            for name in cfg.model_names:
                grid = cfg.grids.get(name)
                tuning[name] = learners.cv_tune(name, xtr, ttr, ytr, grid, cfg.n_splits, cfg.seed)
                model = learners.make_model(name, tuning[name]["best_params"], cfg.seed)
                preds[name] = model.fit(xtr, ttr, ytr).predict_uplift(xte)
            candidates = [m for m in cfg.model_names if m != "Random"]
            best = max(candidates, key=lambda m: tuning[m]["best_score"])

            pairs = [(m, "Random") for m in candidates]
            pairs += [(best, m) for m in candidates if m != best]
            boot = metrics.bootstrap(preds, tte, yte, cfg.n_boot, cfg.seed, pairs)
            curves = {
                "qini": {
                    m: metrics.downsample_curve(*metrics.qini_curve(p, tte, yte))
                    for m, p in preds.items()
                },
                "uplift": {
                    m: metrics.downsample_curve(*metrics.uplift_curve(p, tte, yte))
                    for m, p in preds.items()
                },
            }
            deciles = {m: metrics.decile_table(p, tte, yte) for m, p in preds.items()}

            oof, fold = learners.oof_predict(
                best, tuning[best]["best_params"], xtr, ttr, ytr, cfg.n_splits, cfg.seed
            )
            tree, prof = profile.fit_profile(xtr, oof, xte, tte, yte)

            k = key(comp, outcome)
            stem = f"{comp.name}_{outcome}"
            tables[f"scores_test_{stem}"] = pd.DataFrame(
                {
                    "customer_id": test["customer_id"],
                    "t": tte,
                    "y": yte,
                    "conversion": test["conversion"],
                    "spend": test["spend"],
                    **{m: p for m, p in preds.items()},
                }
            )
            tables[f"oof_train_{stem}"] = pd.DataFrame(
                {
                    "customer_id": train["customer_id"],
                    "t": ttr,
                    "y": ytr,
                    "conversion": train["conversion"],
                    "spend": train["spend"],
                    "fold": fold,
                    "oof_uplift": oof,
                }
            )
            results["comparisons"][k] = {
                "comparison": comp.name,
                "treatment": comp.treatment,
                "outcome": outcome,
                "n_train": len(train),
                "n_test": len(test),
                "test_treated_rate": float(yte[tte == 1].mean()),
                "test_control_rate": float(yte[tte == 0].mean()),
                "best_model": best,
                "best_model_rule": "highest mean 5-fold CV Qini coefficient on train",
                "tuning": tuning,
                "test": boot,
                "curves": curves,
                "deciles": deciles,
                "profile": {
                    "target": f"out-of-fold predicted uplift of {best} (train)",
                    "max_depth": profile.MAX_DEPTH,
                    "leaves": prof,
                },
                "seconds": round(time.time() - t0, 1),
            }
            if figures_dir is not None:
                figures_dir.mkdir(parents=True, exist_ok=True)
                sfx = fig_suffix(comp, outcome)
                label = f"{comp.treatment} vs. no e-mail, {outcome} (test set, n={len(test):,})"
                plots.plot_curves(
                    curves["qini"],
                    "qini",
                    f"Qini curves: {label}",
                    figures_dir / f"qini_curves{sfx}.png",
                    best,
                )
                plots.plot_curves(
                    curves["uplift"],
                    "uplift",
                    f"Uplift curves: {label}",
                    figures_dir / f"uplift_curves{sfx}.png",
                    best,
                )
                plots.plot_deciles(
                    deciles[best],
                    f"{best}: observed uplift by decile\n{label}",
                    figures_dir / f"deciles_{slug(best)}{sfx}.png",
                )
                profile.plot_profile_tree(
                    tree, list(xtr.columns), figures_dir / f"persuadable_tree{sfx}.png"
                )
            print(f"[models] {k}: best={best} ({results['comparisons'][k]['seconds']}s)")
    return results, tables


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


def simple_rule_for(df: pd.DataFrame, comp: data.Comparison, abtest_json: dict | None) -> dict:
    """The train-chosen rule: from abtest.json for the primary comparison, else the same
    procedure (abtest.choose_simple_rule) on this comparison's train split."""
    if comp == data.PRIMARY and abtest_json is not None:
        return abtest_json["simple_rule"]
    train, _ = data.comparison_split(df, comp)
    con = data.connect(df)
    seg = abtest.segment_effects(con, train)
    rule, _ = abtest.choose_simple_rule(train, seg)
    return rule


def _select_reps(reps: dict, names: list[str], keep: list[str]) -> dict:
    """Bootstrap replicate columns for the policies in ``keep`` (in that order)."""
    idx = [names.index(n) for n in keep]
    return {"inc_per_10k": reps["inc_per_10k"][:, idx], "share": reps["share"][:, idx]}


def run_policy(
    df: pd.DataFrame,
    models_json: dict,
    tables: dict[str, pd.DataFrame],
    cfg: Config,
    abtest_json: dict | None = None,
    figures_dir: Path | None = None,
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Profit of each targeting policy on test (conversion outcome), with bootstrap CIs."""
    out: dict[str, Any] = {
        "economics_default": {"email_cost": policy.EMAIL_COST, "margin": policy.MARGIN},
        "ks": policy.KS,
        "comparisons": {},
    }
    boot_tables: dict[str, pd.DataFrame] = {}
    for comp in cfg.comparisons:
        k = key(comp, "conversion")
        best = models_json["comparisons"][k]["best_model"]
        stem = f"{comp.name}_conversion"
        sc, oof = tables[f"scores_test_{stem}"], tables[f"oof_train_{stem}"]
        train, test = data.comparison_split(df, comp)
        assert np.array_equal(test["customer_id"].to_numpy(), sc["customer_id"].to_numpy())

        aov = policy.value_per_conversion(train["t"], train["conversion"], train["spend"], 1.0)
        vpc = aov * policy.MARGIN
        folds = [
            (g["oof_uplift"].to_numpy(), g["t"].to_numpy(), g["y"].to_numpy())
            for _, g in oof.groupby("fold")
        ]
        k_star, cv_curve = policy.choose_optimal_k(folds, vpc, policy.EMAIL_COST)

        t, y, s = test["t"].to_numpy(), test["conversion"].to_numpy(), sc[best].to_numpy()
        rule = simple_rule_for(df, comp, abtest_json)
        masks = {
            "Email everyone": np.ones(len(test), bool),
            "Email no one": np.zeros(len(test), bool),
            "Simple rule": abtest.rule_mask(test, rule),
            "Model, optimal k": policy.top_k_mask(s, k_star),
        }
        for kk in policy.KS:
            masks[f"Model top {round(kk * 100)}%"] = policy.top_k_mask(s, kk)
        reps = policy.bootstrap_policies(masks, t, y, cfg.n_boot, cfg.seed)
        pairs = [
            ("Model, optimal k", "Simple rule"),
            ("Model, optimal k", "Email everyone"),
            ("Simple rule", "Email everyone"),
        ]
        summ = policy.summarize_policies(masks, t, y, reps, vpc, policy.EMAIL_COST, pairs)
        tab = summ["policies"]
        main = tab[~tab["policy"].str.startswith("Model top")].reset_index(drop=True)
        curve = tab[tab["policy"].str.startswith("Model top")].reset_index(drop=True)
        curve.insert(0, "k", policy.KS)

        # Sensitivity: k re-chosen on train CV for every (cost, margin); evaluated on test.
        sens = []
        for cost in COSTS:
            for margin in MARGINS:
                v = aov * margin
                ks_, _ = policy.choose_optimal_k(folds, v, cost)
                top = f"Model top {round(ks_ * 100)}%"
                mk = {
                    "Model, optimal k": masks[top],
                    "Simple rule": masks["Simple rule"],
                    "Email everyone": masks["Email everyone"],
                }
                sub_reps = _select_reps(reps, list(masks), [top, "Simple rule", "Email everyone"])
                ss = policy.summarize_policies(mk, t, y, sub_reps, v, cost, pairs[:1])
                p = ss["policies"].set_index("policy")
                d = ss["paired"].iloc[0]
                sens.append(
                    {
                        "email_cost": cost,
                        "margin": margin,
                        "value_per_conversion": v,
                        "optimal_k": ks_,
                        "model_profit_per_10k": p.loc["Model, optimal k", "profit_per_10k"],
                        "model_ci_low": p.loc["Model, optimal k", "ci_low"],
                        "model_ci_high": p.loc["Model, optimal k", "ci_high"],
                        "rule_profit_per_10k": p.loc["Simple rule", "profit_per_10k"],
                        "everyone_profit_per_10k": p.loc["Email everyone", "profit_per_10k"],
                        "model_minus_rule": d["estimate"],
                        "model_minus_rule_ci_low": d["ci_low"],
                        "model_minus_rule_ci_high": d["ci_high"],
                    }
                )
        out["comparisons"][comp.name] = {
            "treatment": comp.treatment,
            "outcome": "conversion",
            "model": best,
            "n_test": len(test),
            "average_order_value_train": aov,
            "value_per_conversion": vpc,
            "optimal_k": k_star,
            "optimal_k_rule": "argmax of train 5-fold CV profit curve (out-of-fold scores)",
            "simple_rule": rule,
            "cv_curve": cv_curve,
            "policies": main,
            "paired": summ["paired"],
            "test_curve": curve,
            "sensitivity": pd.DataFrame(sens),
            "n_boot": cfg.n_boot,
        }
        boot_tables[f"policy_boot_{comp.name}"] = pd.concat(
            [
                pd.DataFrame(reps["inc_per_10k"], columns=[f"inc|{m}" for m in masks]),
                pd.DataFrame(reps["share"], columns=[f"share|{m}" for m in masks]),
            ],
            axis=1,
        )
        if figures_dir is not None:
            m = main.set_index("policy")
            refs = {
                n: (m.loc[n, "profit_per_10k"], m.loc[n, "ci_low"], m.loc[n, "ci_high"])
                for n in ("Email everyone", "Simple rule")
            }
            sfx = "" if comp == data.PRIMARY else f"_{comp.name}"
            plots.plot_profit_curve(
                curve,
                cv_curve,
                refs,
                k_star,
                f"{comp.treatment} targeting by {best}: profit vs. depth "
                f"(${policy.EMAIL_COST:.2f}/email, {policy.MARGIN:.0%} margin)",
                figures_dir / f"profit_curve{sfx}.png",
            )
        print(f"[policy] {comp.name}: k*={k_star:.0%}")
    return out, boot_tables


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def stage_abtest() -> None:
    """SQL and statistics -> results/abtest.json, ate_forest.png, segment_effects.png."""
    df = data.load_raw()
    out = abtest.run(df, figures_dir=FIGURES_DIR)
    write_json(out, RESULTS_DIR / "abtest.json")
    eff = out["effects"]["items"]
    print(eff[["arm", "outcome", "diff", "ci_low", "ci_high", "p_value", "p_holm"]].to_string())
    print(
        f"max |SMD| = {out['balance']['max_abs_smd']:.4f}, flagged = {out['balance']['n_flagged']}"
    )
    print(f"simple rule (train): {out['simple_rule']['description']}")
    print(f"wrote {RESULTS_DIR / 'abtest.json'}")


def stage_models() -> None:
    """Models: synthetic check + CV tuning + test evaluation -> results/uplift_models.json."""
    df = data.load_raw()
    res, tables = run_models(df, Config(), FIGURES_DIR)
    write_json(res, RESULTS_DIR / "uplift_models.json")
    for stem, tab in tables.items():
        tab.to_csv(RESULTS_DIR / f"{stem}.csv", index=False)
    print(f"wrote {RESULTS_DIR / 'uplift_models.json'}")


def stage_policy() -> None:
    """Policy comparison -> results/policy.json + profit_curve.png."""
    df = data.load_raw()
    models_json = read_json(RESULTS_DIR / "uplift_models.json")
    abtest_json = read_json(RESULTS_DIR / "abtest.json")
    cfg = Config()
    tables = {}
    for comp in cfg.comparisons:
        stem = f"{comp.name}_conversion"
        for kind in ("scores_test", "oof_train"):
            tables[f"{kind}_{stem}"] = pd.read_csv(RESULTS_DIR / f"{kind}_{stem}.csv")
    out, boot = run_policy(df, models_json, tables, cfg, abtest_json, FIGURES_DIR)
    write_json(out, RESULTS_DIR / "policy.json")
    for stem, tab in boot.items():
        tab.to_csv(RESULTS_DIR / f"{stem}.csv", index=False)
    print(f"wrote {RESULTS_DIR / 'policy.json'}")


def stage_threeway() -> None:
    """Three-way (Mens / Womens / none) policy -> results/threeway.json."""
    df = data.load_raw()
    out = threeway.run(df)
    out.pop("test_ids")
    out.pop("train_ids")
    write_json({"threeway": out}, RESULTS_DIR / "threeway.json")
    print(out["policies"][["policy", "profit_per_10k", "ci_low", "ci_high"]].to_string())
    print(f"wrote {RESULTS_DIR / 'threeway.json'}")


STAGES = {
    "abtest": stage_abtest,
    "models": stage_models,
    "policy": stage_policy,
    "threeway": stage_threeway,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=sorted(STAGES))
    args = parser.parse_args(argv)
    STAGES[args.stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
