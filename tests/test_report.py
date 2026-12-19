"""The memo's recommendation must follow mechanically from the paired CIs."""

from __future__ import annotations

from liftlens import report


def _pc(m_r: tuple[float, float], r_e: tuple[float, float]) -> dict:
    def pair(name, lohi):
        return {"pair": name, "estimate": sum(lohi) / 2, "ci_low": lohi[0], "ci_high": lohi[1]}

    return {
        "paired": [
            pair("Model, optimal k - Simple rule", m_r),
            pair("Simple rule - Email everyone", r_e),
            pair("Model, optimal k - Email everyone", (0.0, 1.0)),
        ],
        "policies": [
            {"policy": p}
            for p in ("Email everyone", "Email no one", "Simple rule", "Model, optimal k")
        ],
    }


def test_model_recommended_only_when_it_clearly_beats_rule() -> None:
    assert report.decide(_pc((5, 50), (-10, 10)))["choice"] == "Model, optimal k"


def test_overlapping_ci_recommends_rule() -> None:
    assert report.decide(_pc((-5, 50), (-10, 10)))["choice"] == "Simple rule"
    assert report.decide(_pc((-50, -5), (1, 10)))["choice"] == "Simple rule"


def test_rule_clearly_worse_than_everyone() -> None:
    assert report.decide(_pc((-5, 5), (-30, -1)))["choice"] == "Email everyone"


def test_verdict_and_plain_rule() -> None:
    assert report.verdict(0.1, 0.2) == "better"
    assert report.verdict(-0.2, -0.1) == "worse"
    assert report.verdict(-0.1, 0.2) == "not distinguishable"
    rule = {
        "condition": {"column": "newbie", "op": "eq", "value": 1},
        "mode": "include",
        "description": "newbie = 1 only",
    }
    assert "new customers" in report.plain_rule(rule)
    hist = {
        "condition": {"column": "history", "op": "gt_le", "low": None, "high": 64.69},
        "mode": "exclude",
        "description": "x",
    }
    assert report.plain_rule(hist) == "everyone except customers who spent up to $65 last year"
