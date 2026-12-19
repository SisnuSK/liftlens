"""Each SQL query is cross-checked against an independent pandas computation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liftlens import abtest, data


def _check_overview(df: pd.DataFrame) -> None:
    sql = data.run_sql(data.connect(df), "01_overview.sql").set_index("segment")
    g = df.groupby("segment")
    pd.testing.assert_series_equal(sql["n"], g.size(), check_names=False, check_dtype=False)
    for col, ref in [
        ("visit_rate", g["visit"].mean()),
        ("conversion_rate", g["conversion"].mean()),
        ("mean_spend", g["spend"].mean()),
        ("mean_spend_converters", df[df.conversion == 1].groupby("segment")["spend"].mean()),
    ]:
        np.testing.assert_allclose(sql[col].to_numpy(), ref.reindex(sql.index).to_numpy())


def _check_balance(df: pd.DataFrame) -> None:
    sql = data.run_sql(data.connect(df), "02_balance.sql")
    x = data.build_features(df)
    x["segment"] = df["segment"].to_numpy()
    long = x.melt(id_vars="segment", var_name="covariate")
    ref = long.groupby(["segment", "covariate"])["value"].agg(["mean", "var", "size"])
    sql = sql.set_index(["segment", "covariate"]).sort_index()
    ref = ref.reindex(sql.index)
    assert len(sql) == 3 * len(data.FEATURE_COLUMNS)
    np.testing.assert_allclose(sql["mean"], ref["mean"])
    np.testing.assert_allclose(sql["var"], ref["var"])
    np.testing.assert_array_equal(sql["n"], ref["size"])


def _check_effects(df: pd.DataFrame) -> None:
    sql = data.run_sql(data.connect(df), "03_effects.sql").set_index(["arm", "outcome"])
    assert len(sql) == 6
    for (arm, outcome), r in sql.iterrows():
        tr = df.loc[df.segment == arm, outcome]
        ct = df.loc[df.segment == data.CONTROL, outcome]
        assert r.n_treated == len(tr) and r.n_control == len(ct)
        assert r.mean_treated == pytest.approx(tr.mean())
        assert r.var_treated == pytest.approx(tr.var())
        assert r["diff"] == pytest.approx(tr.mean() - ct.mean())
        assert r.relative_lift == pytest.approx((tr.mean() - ct.mean()) / ct.mean())


def _check_segments(df: pd.DataFrame) -> None:
    train, _ = data.comparison_split(df, data.PRIMARY)
    con = data.connect(df)
    cols = ["t", "conversion", "newbie", "zip_code", "channel", "recency", "history"]
    con.register("segment_input", train[cols])
    sql = data.run_sql(con, "04_segments.sql").set_index(["dimension", "level"])
    q1, q2, q3 = abtest.history_cuts(train["history"].to_numpy())
    lab = pd.DataFrame(
        {
            "newbie": train["newbie"].astype(str),
            "zip_code": train["zip_code"],
            "channel": train["channel"],
            "recency_bucket": pd.cut(
                train["recency"], [0, 3, 6, 9, 12], labels=["01-03", "04-06", "07-09", "10-12"]
            ).astype(str),
            "history_quartile": pd.cut(
                train["history"], [-np.inf, q1, q2, q3, np.inf], labels=["Q1", "Q2", "Q3", "Q4"]
            ).astype(str),
        }
    )
    for dim in lab.columns:
        for level, idx in lab.groupby(dim).groups.items():
            sub = train.loc[idx]
            r = sql.loc[(dim, level)]
            assert r.n_treated == (sub.t == 1).sum()
            assert r.n_control == (sub.t == 0).sum()
            assert r.conv_treated == sub.loc[sub.t == 1, "conversion"].sum()
            assert r.conv_control == sub.loc[sub.t == 0, "conversion"].sum()
    assert sql["n_treated"].sum() + sql["n_control"].sum() == 5 * len(train)


@pytest.mark.parametrize(
    "check", [_check_overview, _check_balance, _check_effects, _check_segments]
)
def test_sql_matches_pandas_fixture(small: pd.DataFrame, check) -> None:
    check(small)


@pytest.mark.realdata
@pytest.mark.parametrize(
    "check", [_check_overview, _check_balance, _check_effects, _check_segments]
)
def test_sql_matches_pandas_real(real: pd.DataFrame, check) -> None:
    check(real)
