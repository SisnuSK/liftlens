# LiftLens: uplift modeling for email campaign targeting

**Question:** who should get a promotional email so that it actually *changes* what they do?

A response model predicts "will this customer buy?". But some customers buy whether or not they get an email, and emailing them wastes money. **Uplift modeling** estimates how much the email itself changes each customer's chance of buying, so only the customers it moves are targeted.

The data is Kevin Hillstrom's MineThatData E-Mail Analytics Challenge (2008). 64,000 recent customers were split at random into three equal groups: a men's merchandise email, a women's merchandise email, or no email. Visits, purchases and spend were tracked for two weeks.

## Results

<!-- results:start -->
- **Randomization holds:** max |SMD| = 0.0137.
- **The women's email works on average:** conversion +0.311 pp (95% CI [+0.150, +0.472] pp, Holm p = 0.00031), a 54% relative lift.
- **Simple rule (chosen on train):** newbie = 1 only.
- **Best model by train CV:** Class transformation. Test Qini coefficient 0.082 (95% CI [-0.041, 0.202]); vs. random: not distinguishable.
- **Profit per 10k customers (test, $0.10/email, 30% margin):** Email everyone $70 [-$1,091, $1,177]; Email no one $0 [$0, $0]; Simple rule $375 [-$315, $1,100]; Model, optimal k $346 [-$400, $1,167].
- **Model vs. simple rule:** -$29 per 10k [-$786, $734], not distinguishable.
- **Mens email to everyone:** $1,355 per 10k [$231, $2,560]; letting the models pick Mens, Womens or no email per customer: -$334 vs. that [-$1,111, $463], not distinguishable.
- **Recommendation:** Simple rule. See [`docs/recommendation.md`](docs/recommendation.md).
<!-- results:end -->

The full write-up is [`docs/report.md`](docs/report.md). The one-page recommendation for a marketing manager is [`docs/recommendation.md`](docs/recommendation.md). Both are generated from `results/*.json` by `make report`, and so is the block above.

## Approach

1. **A/B analysis (DuckDB SQL plus statistics).**
   - Check that randomization worked: standardized mean differences and chi-square tests.
   - Estimate each email's average effect on visits, purchases and spend, with 95% CIs and Holm correction across the six tests.
   - An exploratory segment analysis on the train split picks one simple targeting rule.
2. **Uplift models.** S-learner, T-learner, X-learner, class transformation, a causal forest (EconML) and a random baseline.
   - Learners and metrics are implemented from scratch on LightGBM; only the causal forest comes from a library.
   - Each learner is first checked on synthetic data with a known true uplift.
   - Hyperparameters are tuned by 5-fold CV Qini on train.
   - Models are evaluated once on a 30% held-out test set with Qini and uplift curves, decile tables, and 500-resample bootstrap CIs, including paired differences between models.
3. **Targeting policy and profit.** Four policies are compared on test:
   - email everyone
   - email no one
   - the simple rule
   - the best model's top k%, with k chosen by CV on train

   A sensitivity table re-chooses k across email costs and margins. A three-way policy lets the models pick the Mens email, the Womens email or no email for each customer.
4. **Report and app.** The documents above are generated from results. A Streamlit app shows the results with live cost and margin sliders.

## Architecture

```
data/raw/hillstrom.csv
  -> data.py        download, SHA-256 check, schema validation, features, stratified split
  -> sql/*.sql      overview, balance, effects, segment counts (DuckDB)
  -> abtest.py      statistics on top of the SQL         -> results/abtest.json
  -> learners.py    + metrics.py + synthetic.py          -> results/uplift_models.json, scores CSVs
  -> policy.py      + profile.py                          -> results/policy.json, bootstrap CSVs
  -> threeway.py                                          -> results/threeway.json
  -> report.py      docs/report.md, docs/recommendation.md, README results
  -> app/streamlit_app.py   reads results/ only; never trains
```

`pipeline.py` is the command-line entry point for each stage, and `plots.py` draws the figures in `docs/figures/`.

```
sql/                 01_overview, 02_balance, 03_effects, 04_segments
src/liftlens/
  data.py            download, checksum, schema validation, DuckDB, features, split
  abtest.py          SMD, two-proportion and Welch effects, Holm, segment effects, simple rule
  learners.py        Random, S/T/X learners, class transformation, causal forest, CV tuning
  metrics.py         Qini/uplift curves, Qini coefficient, AUUC, uplift@k, deciles, bootstrap
  synthetic.py       data with a known uplift, for validating the learners
  policy.py          profit model, optimal depth by CV, policy bootstrap
  profile.py         surrogate tree describing who responds
  threeway.py        per-customer choice of Mens / Womens / no email
  plots.py           figures
  pipeline.py        CLI for the abtest / models / policy / threeway stages
  report.py          report.md, recommendation.md, README results from results/*.json
app/streamlit_app.py
docs/                report.md, recommendation.md, figures/
tests/
```

## Design notes

- **The test set is used once.** Hyperparameters, the best model, the simple rule and the targeting depth are all chosen on the train split. The best model is picked by mean 5-fold CV Qini, not by test score.
- **Comparisons are only called different when a paired CI excludes zero.** Otherwise the report says "not distinguishable". All CIs are 95%.
- **The segment analysis uses the train split only.** It feeds the simple-rule choice, so running it on all data would let the test set influence the rule. It is labeled exploratory and uses Holm-adjusted p-values.
- **Heavy regularization.** Purchases are rare (see the conversion rates in the report), so the LightGBM grids are small and strongly regularized, with a low learning rate.
- **Known propensity in the causal forest.** Treatment was randomized, so the causal forest uses a constant propensity for its treatment model instead of a fitted one.
- **Shared control group.** Both comparisons use the same no-email customers, each with its own 70/30 split. The leakage test checks one comparison at a time, and the three-way policy uses its own split of all customers.
- **Order-independent curves.** Tied scores are grouped, so Qini and uplift curves don't depend on row order. The Qini coefficient is normalized by the perfect ranking of observed outcomes: treated buyers first, control buyers last.
- **Conclusions come from code.** Every number in the generated documents comes from `results/*.json`, and sentences that state a conclusion are chosen by code from the CIs.

## How to run

Requires [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python 3.12.

```bash
make setup     # uv sync
make data      # download + SHA-256 check + schema validation -> data/raw/hillstrom.csv
make abtest    # SQL + statistics -> results/abtest.json, ate_forest.png, segment_effects.png
make models    # synthetic check + CV tuning + test evaluation -> results/uplift_models.json (slowest stage)
make policy    # profit and policy comparison -> results/policy.json, profit_curve.png
make threeway  # Mens / Womens / none per customer -> results/threeway.json
make report    # docs/report.md, docs/recommendation.md and this README's results
make all       # data -> abtest -> models -> policy -> threeway -> report
make app       # Streamlit on http://localhost:8501 (after make all)
```

If the download fails, `make data` prints instructions for downloading the CSV by hand and saving it as `data/raw/hillstrom.csv`.

## Testing

```bash
make test                      # full suite
uv run pytest -m "not slow"    # skip the synthetic-recovery test
make lint                      # ruff check + ruff format --check
```

What the suite checks:
- Statistics and metrics against hand-computed values: SMD, two-proportion and Welch intervals, Holm, Qini and uplift curves, profit.
- Every SQL query against an independent pandas computation.
- Schema validation failures.
- Determinism of every learner.
- Recovery of a known uplift on synthetic data.
- That no test-set customer reaches a `fit` call or the choice of targeting depth.
- The rule that turns CIs into the memo's recommendation.

Real-data tests are skipped when `data/raw/hillstrom.csv` is absent, as in CI (GitHub Actions: `uv sync`, ruff, pytest).

## App

| Experiment | Models |
|---|---|
| ![Experiment tab](docs/figures/app_experiment.jpg) | ![Models tab](docs/figures/app_models.jpg) |
| **Targeting** | **Persuadables** |
| ![Targeting tab](docs/figures/app_targeting.jpg) | ![Persuadables tab](docs/figures/app_persuadables.jpg) |
