"""Uplift learners with a shared interface.

Every model has ``name``, ``fit(X, t, y)`` and ``predict_uplift(X)``, which estimates
P(y=1 | x, treated) - P(y=1 | x, control). S/T/X learners and the class transformation
are implemented here on LightGBM; only the causal forest comes from EconML.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any, Protocol

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier

SEED = 42

# Fixed LightGBM settings. A low learning rate suits the very sparse outcome
# (about 130 conversions per arm in the primary train split).
LGBM_FIXED: dict[str, Any] = {
    "learning_rate": 0.02,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 1,
    "verbose": -1,
}
LGBM_DEFAULT = {"num_leaves": 15, "min_child_samples": 100, "n_estimators": 300}
LGBM_GRID: dict[str, list] = {
    "num_leaves": [7, 15],
    "min_child_samples": [100, 400],
    "n_estimators": [100, 300],
}
CF_DEFAULT = {"min_samples_leaf": 50, "max_depth": None}
CF_GRID: dict[str, list] = {"min_samples_leaf": [50, 200], "max_depth": [None, 6]}
CF_TREES = 400


class UpliftModel(Protocol):
    """Shared interface for all uplift models."""

    name: str

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> UpliftModel: ...

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray: ...


def _clf(params: dict, seed: int) -> LGBMClassifier:
    return LGBMClassifier(**LGBM_FIXED, **params, random_state=seed)


def _reg(params: dict, seed: int) -> LGBMRegressor:
    return LGBMRegressor(**LGBM_FIXED, **params, random_state=seed)


def _arrays(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(t).astype(int), np.asarray(y).astype(int)


class RandomModel:
    """Random scores: the baseline every model must beat."""

    name = "Random"

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed
        self.params: dict = {}

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> RandomModel:
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Uniform(0, 1) noise from a fixed seed."""
        return np.random.default_rng(self.seed).uniform(size=len(X))


class SLearner:
    """One classifier f(x, t); uplift = f(x, 1) - f(x, 0)."""

    name = "S-learner"

    def __init__(self, params: dict | None = None, seed: int = SEED) -> None:
        self.params = dict(params or LGBM_DEFAULT)
        self.seed = seed

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> SLearner:
        t, y = _arrays(t, y)
        self.model_ = _clf(self.params, self.seed).fit(X.assign(t=t), y)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        p1 = self.model_.predict_proba(X.assign(t=1))[:, 1]
        p0 = self.model_.predict_proba(X.assign(t=0))[:, 1]
        return p1 - p0


class TLearner:
    """Separate classifiers mu_1 (treated) and mu_0 (control); uplift = mu_1(x) - mu_0(x)."""

    name = "T-learner"

    def __init__(self, params: dict | None = None, seed: int = SEED) -> None:
        self.params = dict(params or LGBM_DEFAULT)
        self.seed = seed

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> TLearner:
        t, y = _arrays(t, y)
        self.mu1_ = _clf(self.params, self.seed).fit(X[t == 1], y[t == 1])
        self.mu0_ = _clf(self.params, self.seed).fit(X[t == 0], y[t == 0])
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return self.mu1_.predict_proba(X)[:, 1] - self.mu0_.predict_proba(X)[:, 1]


class XLearner:
    """X-learner (Kunzel et al. 2019).

    Stage 1: T-learner outcome models mu_1, mu_0.
    Imputed effects: D_1 = y - mu_0(x) for treated, D_0 = mu_1(x) - y for control.
    Stage 2: regressors tau_1 on (X_treated, D_1) and tau_0 on (X_control, D_0).
    Combine: tau(x) = e * tau_0(x) + (1 - e) * tau_1(x), with e = share treated
    (randomized experiment, so the propensity is constant).
    """

    name = "X-learner"

    def __init__(self, params: dict | None = None, seed: int = SEED) -> None:
        self.params = dict(params or LGBM_DEFAULT)
        self.seed = seed

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> XLearner:
        t, y = _arrays(t, y)
        x1, x0, y1, y0 = X[t == 1], X[t == 0], y[t == 1], y[t == 0]
        mu1 = _clf(self.params, self.seed).fit(x1, y1)
        mu0 = _clf(self.params, self.seed).fit(x0, y0)
        d1 = y1 - mu0.predict_proba(x1)[:, 1]
        d0 = mu1.predict_proba(x0)[:, 1] - y0
        self.tau1_ = _reg(self.params, self.seed).fit(x1, d1)
        self.tau0_ = _reg(self.params, self.seed).fit(x0, d0)
        self.e_ = float(t.mean())
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return self.e_ * self.tau0_.predict(X) + (1 - self.e_) * self.tau1_.predict(X)


class ClassTransformation:
    """Class transformation (Jaskowski & Jaroszewicz 2012).

    z = y*t + (1-y)*(1-t). With treatment share e, rows are weighted 0.5/e (treated) and
    0.5/(1-e) (control), which makes the weighted arms exactly 50/50, the condition under
    which 2 * P(z=1 | x) - 1 = P(y=1 | x, t=1) - P(y=1 | x, t=0). With e = 0.5 all weights
    are 1 and this is the textbook method.
    """

    name = "Class transformation"

    def __init__(self, params: dict | None = None, seed: int = SEED) -> None:
        self.params = dict(params or LGBM_DEFAULT)
        self.seed = seed

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> ClassTransformation:
        t, y = _arrays(t, y)
        e = t.mean()
        z = y * t + (1 - y) * (1 - t)
        w = np.where(t == 1, 0.5 / e, 0.5 / (1 - e))
        self.model_ = _clf(self.params, self.seed).fit(X, z, sample_weight=w)
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return 2 * self.model_.predict_proba(X)[:, 1] - 1


class CausalForest:
    """EconML CausalForestDML with a discrete treatment; uplift = effect(X).

    Outcome nuisance model: LightGBM classifier. Treatment nuisance model: a constant
    propensity (DummyClassifier with the arm shares), because treatment was randomized
    and the propensity is known; a fitted model would only add noise.
    """

    name = "Causal forest"

    def __init__(self, params: dict | None = None, seed: int = SEED) -> None:
        self.params = dict(params or CF_DEFAULT)
        self.seed = seed

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> CausalForest:
        from econml.dml import CausalForestDML

        t, y = _arrays(t, y)
        self.model_ = CausalForestDML(
            model_y=_clf(LGBM_DEFAULT, self.seed),
            model_t=DummyClassifier(strategy="prior"),
            discrete_treatment=True,
            discrete_outcome=True,
            cv=3,
            n_estimators=CF_TREES,
            min_samples_leaf=self.params["min_samples_leaf"],
            max_depth=self.params["max_depth"],
            inference=False,
            n_jobs=-1,
            random_state=self.seed,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_.fit(y, t, X=X.to_numpy())
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.effect(X.to_numpy())).ravel()


MODEL_CLASSES: dict[str, type] = {
    "Random": RandomModel,
    "S-learner": SLearner,
    "T-learner": TLearner,
    "X-learner": XLearner,
    "Class transformation": ClassTransformation,
    "Causal forest": CausalForest,
}
MODEL_NAMES = list(MODEL_CLASSES)


def make_model(name: str, params: dict | None = None, seed: int = SEED) -> UpliftModel:
    """Instantiate a model by name with optional hyperparameters."""
    cls = MODEL_CLASSES[name]
    if cls is RandomModel:
        return RandomModel(seed=seed)
    return cls(params=params, seed=seed)


def param_grid(name: str) -> list[dict]:
    """All hyperparameter combinations searched for ``name`` (one empty dict for Random)."""
    if name == "Random":
        return [{}]
    grid = CF_GRID if name == "Causal forest" else LGBM_GRID
    keys = list(grid)
    return [dict(zip(keys, v, strict=True)) for v in itertools.product(*grid.values())]


# ---------------------------------------------------------------------------
# Cross-validated tuning (train split only)
# ---------------------------------------------------------------------------


def cv_folds(
    t: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified (treatment x outcome) K-fold positional indices."""
    from sklearn.model_selection import StratifiedKFold

    strata = np.asarray(t).astype(int) * 2 + np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(strata)), strata))


def cv_tune(
    name: str,
    X: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    grid: list[dict] | None = None,
    n_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Choose hyperparameters by mean validation-fold Qini coefficient (train data only).

    Returns {"best_params", "best_score", "results": [{"params", "mean", "sd", "folds"}]}.
    Ties keep the first grid entry. NaN fold scores (no conversions) are ignored.
    """
    from liftlens.metrics import qini_coefficient

    t, y = np.asarray(t), np.asarray(y)
    folds = cv_folds(t, y, n_splits, seed)
    results = []
    for params in grid if grid is not None else param_grid(name):
        scores = []
        for tr, va in folds:
            m = make_model(name, params, seed).fit(X.iloc[tr], t[tr], y[tr])
            scores.append(qini_coefficient(m.predict_uplift(X.iloc[va]), t[va], y[va]))
        arr = np.asarray(scores, dtype=float)
        results.append(
            {
                "params": params,
                "mean": float(np.nanmean(arr)),
                "sd": float(np.nanstd(arr, ddof=1)),
                "folds": arr.tolist(),
            }
        )
    best = max(results, key=lambda r: (r["mean"], -results.index(r)))
    return {"best_params": best["params"], "best_score": best["mean"], "results": results}


def oof_predict(
    name: str,
    params: dict,
    X: pd.DataFrame,
    t: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold uplift predictions on the train split, and each row's fold number."""
    t, y = np.asarray(t), np.asarray(y)
    pred = np.empty(len(t))
    fold_id = np.empty(len(t), dtype=int)
    for f, (tr, va) in enumerate(cv_folds(t, y, n_splits, seed)):
        m = make_model(name, params, seed).fit(X.iloc[tr], t[tr], y[tr])
        pred[va] = m.predict_uplift(X.iloc[va])
        fold_id[va] = f
    return pred, fold_id
