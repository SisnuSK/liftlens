"""Command-line entry point: ``python -m liftlens.pipeline <stage>``.

Writes ``results/<stage>.json`` and figures under ``docs/figures/``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from liftlens import abtest, data

RESULTS_DIR = data.PROJECT_ROOT / "results"
FIGURES_DIR = data.PROJECT_ROOT / "docs" / "figures"


def to_jsonable(obj: Any) -> Any:
    """Recursively convert DataFrames and NumPy scalars to plain JSON types (NaN -> None)."""
    if isinstance(obj, pd.DataFrame):
        return [to_jsonable(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        f = float(obj)
        return None if math.isnan(f) else f
    return obj


def write_json(obj: Any, path: Path) -> None:
    """Write ``obj`` as indented JSON (after to_jsonable)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2), encoding="utf-8")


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


STAGES = {"abtest": stage_abtest}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=sorted(STAGES))
    args = parser.parse_args(argv)
    STAGES[args.stage]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
