"""X314 draws and public fits, shared by the pilot and the registered study.

Fit one replication at a time in each worker process. Observers of the reduction
designs and the report before qualification are installed only during that fit.
"""

from __future__ import annotations

import json
import warnings
from functools import cache
from itertools import combinations
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

from cleverly.estimators import DRTMLE, TMLE, reduced
from tests.studies import cluster_mass_concentration_laws as c1
from tests.studies import drtmle_one_wrong as wrong
from tests.studies import sparse_arm_support_laws as sparse

TABLES = ("SW", "D", "Dprimary", "Dnegative", "DA", "W")


def _scale(n: int) -> dict[str, Any]:
    if n not in (4000, 8000, 16000):
        raise ValueError(f"undeclared S rung {n}")
    return {"type": "mix", "J": n // 20, "M": 20, "k": 3 * n // 200, "hi": 0.9, "lo": 0.0065}


def scale_truths(nodes: int) -> dict[str, float]:
    """Collapse the Gaussian linear combination before integrating at either order."""
    x, weights = np.polynomial.hermite_e.hermegauss(nodes)

    def mean(a: int) -> float:
        sd = np.sqrt(0.8**2 + 0.5**2 + (0.4 * a) ** 2)
        return float(weights @ expit(-0.4 + 0.7 * a + x * sd) / np.sqrt(2 * np.pi))

    return {"EY1": mean(1), "ATE": mean(1) - mean(0)}


@cache
def _integrate(setting: str) -> dict[str, float]:
    if setting in TABLES:
        return {"EY1": 0.38, "ATE": 0.0}
    if setting == "S":
        result = scale_truths(120)
        for name, high in scale_truths(180).items():
            np.testing.assert_allclose(result[name], high, atol=1e-12, rtol=0)
        return result
    if setting == "L":
        values = wrong.truth()
        return {"EY1": values["ey1"], "ATE": values["ate"]}
    raise ValueError(f"unknown X314 setting {setting}")


def truths(setting: str) -> dict[str, float]:
    return _integrate(setting).copy()


def draw(setting: str, n: int, draw_seed: int) -> tuple[pd.DataFrame, list[str]]:
    if setting == "L" and n == 4000:
        return wrong.draw_law_l(n, draw_seed), wrong.COVARIATES
    rng = np.random.default_rng(draw_seed)
    if setting == "S":
        return sparse.draw(_scale(n), rng)
    if setting not in TABLES or n != 8000:
        raise ValueError(f"undeclared X314 setting {setting}, n={n}")
    if setting == "SW":
        v = np.repeat(rng.permutation(400) < 120, 20).astype(float)
        p = np.where(v, 0.9, 0.0065)
    else:
        v = rng.binomial(1, 0.3, size=n).astype(float)
        p = np.where(v, 0.75, 0.25)
    a = rng.binomial(1, p)
    y = rng.binomial(1, np.where(v, 0.8, 0.2))
    return pd.DataFrame({"v": v, "A": a, "Y": y.astype(float)}), ["v"]


class _EmptyCell(UserWarning):
    """One fallback, with role and bin, in the sequence of fits."""


class _Means(BaseEstimator):
    cleverly_learner_family = "donsker"

    def __init__(self, role: str):
        self.role = role

    def _key(self, design: Any) -> np.ndarray:
        x = np.asarray(design, float).reshape(len(design), -1)
        if self.role == "q":
            a, v = x.T
            return 2 * (a >= 0.5).astype(int) + (v >= 0.5)
        if x.shape[1] != 1:
            raise ValueError("expected one index")
        return (x[:, 0] >= 0.5).astype(int)

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> _Means:
        key = self._key(design)
        y = np.asarray(target, float)
        weights = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight)
        size = 4 if self.role == "q" else 2
        mass = np.bincount(key, weights=weights, minlength=size)
        total = np.bincount(key, weights=weights * y, minlength=size)
        for missing in np.flatnonzero(mass == 0):
            warnings.warn(
                f"{self.role} cell {missing}, training n={len(key)}", _EmptyCell, stacklevel=2
            )
        self.values_ = np.divide(
            total, mass, where=mass > 0, out=np.full(size, np.average(y, weights=weights))
        )
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, design: Any) -> np.ndarray:
        p = self.values_[self._key(design)]
        if self.role == "SW":
            return 0.9 * p + 0.05
        if self.role == "W":
            return np.clip(0.5 + 1.4 * (p - 0.5), 0.05, 0.95)
        return p


class Table(ClassifierMixin, _Means):
    def predict_proba(self, design: Any) -> np.ndarray:
        p = self.predict(design)
        return np.column_stack([1 - p, p])


class SignedMeans(RegressorMixin, _Means):
    """A fresh split of the current index at each signed regression."""


def estimator(setting: str, n: int, fold_seed: int) -> DRTMLE:
    common: dict[str, Any] = {
        "estimands": ("ate", "ey1"),
        "cross_fit": True,
        "random_state": fold_seed,
        "reduced_crossfit": "foldwise",
        "reduction": "univariate",
    }
    if setting == "S":
        q, g = c1.learners()
        return DRTMLE(
            **common,
            outcome_learner=q,
            treatment_learner=g,
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
        )
    if setting == "L":
        law = wrong.SETTINGS["q_slow_g_wrong"]
        common.update(
            cross_fit=False, estimands=wrong.ESTIMANDS, simultaneous=False, g_bounds=wrong.G_BOUNDS
        )
        return DRTMLE(
            **common,
            outcome_learner=wrong.outcome_learner(law, n),
            treatment_learner=wrong.mechanism_learner(law, n),
            reduced_outcome_learner=wrong.CubicLeastSquares(),
            reduced_mechanism_residual_learner=wrong.CubicLeastSquares(),
            reduced_treatment_learner=wrong.CubicLogistic(),
        )
    if setting not in TABLES:
        raise ValueError(setting)
    q, g = Table("q"), Table(setting)
    if setting == "DA":
        q = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=1)
        g = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=2)
    if setting in ("SW", "W"):
        common["guard"] = ("g",)
    return DRTMLE(
        **common,
        outcome_learner=q,
        treatment_learner=g,
        reduced_outcome_learner=SignedMeans("qr"),
        reduced_mechanism_residual_learner=SignedMeans("gr2"),
        reduced_treatment_learner=Table("gr1"),
    )


def _splits(frame: pd.DataFrame, nuisance: Any) -> dict[str, Any]:
    """Counts in (v,A) order 00,01,10,11. Pairs use lexicographic fold order."""
    key = (2 * frame.v + frame.A).to_numpy(dtype=int)
    assignment = np.asarray(nuisance.folds.assignment)
    if nuisance.folds.n_folds != 10:
        raise AssertionError("expected the shipped ten folds")
    total = np.bincount(key, minlength=4)
    held = [np.bincount(key[assignment == i], minlength=4) for i in range(10)]
    return {
        "full": total.tolist(),
        "outer": [(total - x).tolist() for x in held],
        "inner": [(total - x - y).tolist() for x, y in combinations(held, 2)],
    }


def _errors(frame: pd.DataFrame, nuisance: Any) -> dict[str, float]:
    v = frame.v.to_numpy()
    errors = {"g": nuisance.propensity.arm(1.0) - np.where(v, 0.75, 0.25)}
    for arm in (0, 1):
        errors[f"q{arm}"] = nuisance.outcome.arms[arm] - np.where(v, 0.8, 0.2)
    return {name: float(np.sqrt(np.mean(error**2))) for name, error in errors.items()}


def _fit(
    setting: str, frame: pd.DataFrame, cov: list[str], seed: int, *, bypass: bool
) -> tuple[Any, Any, dict[str, Any]]:
    """Observe the unmodified TMLE return before DR qualification on this same fit."""
    ordinary = TMLE._leveraged
    roles = reduced._roles
    reports = []
    crossings = []
    designs = 0

    def capture(*args: Any, **kwargs: Any) -> Any:
        report = ordinary(*args, **kwargs)
        reports.append(report.copy())
        return report

    def indices(nuisance: Any, arm: float, **kwargs: Any) -> Any:
        nonlocal designs
        result = roles(nuisance, arm, **kwargs)
        if setting in TABLES:
            # The v labels are diagnostics only. Inspect the actual production and
            # leave-two-out designs at every alternation before the bin regression.
            designs += 1
            fold = kwargs.get("fold", -1)
            v = frame.v.to_numpy(dtype=bool)
            rows = np.asarray(nuisance.folds.assignment) != fold
            for role, high in (("gr1", v), ("qr", v if arm else ~v)):
                crossed = rows & ((result[role][0] >= 0.5) != high)
                if crossed.any():
                    crossings.append([designs, int(arm), fold, role, int(crossed.sum())])
        return result

    with (
        warnings.catch_warnings(record=True) as caught,
        patch.object(TMLE, "_leveraged", capture),
        patch.object(DRTMLE, "_leveraged", capture if bypass else DRTMLE._leveraged),
        patch.object(reduced, "_roles", indices),
    ):
        warnings.simplefilter("always")
        result = (
            estimator(setting, len(frame), seed)
            .fit(frame, treatment="A", outcome="Y", covariates=cov)
            .single()
        )
    if len(reports) != 1 or (setting in TABLES and not designs):
        raise AssertionError("missing or ambiguous observation of the ordinary report or designs")
    mean = result.repeats[0].fluctuations["mean"]
    record = mean.reduction
    diagnostics: dict[str, Any] = {
        "warnings": [f"{w.category.__name__}: {w.message}" for w in caught],
        "fallbacks": [str(w.message) for w in caught if w.category is _EmptyCell],
        "crossings": crossings,
        "designs": designs,
        "converged": bool(record.converged),
        "rounds": int(record.n_outer),
        "exit_reason": str(record.exit_reason),
        "scores": {
            name: np.asarray(item.score, dtype=float).tolist()
            for name, item in (("mean", mean), ("reduction", record), ("mechanism", mean.mechanism))
            if item is not None
        },
    }
    if setting != "L":
        diagnostics["splits"] = _splits(frame, result.nuisance)
    if setting == "DA":
        diagnostics["rmse"] = _errors(frame, result.nuisance)
    return result, reports[0], diagnostics


def fit_sample(
    setting: str, sample: tuple[pd.DataFrame, list[str]], fold_seed: int, *, check_bypass: bool
) -> dict[str, Any]:
    """Use the same supplied sample for the public fit and any bypass witness."""
    from tests.studies.drtmle_sparse_support_readings import compare_fits, readings

    frame, cov = sample
    result, before, diagnostics = _fit(setting, frame, cov, fold_seed, bypass=False)
    if check_bypass:
        baseline, _, _ = _fit(setting, frame, cov, fold_seed, bypass=True)
        compare_fits(result, baseline, before)
    targets = readings(setting, frame, result, before, truths(setting))
    diagnostics.update(bypass=check_bypass, rule_agreement=True, numerical_identity=True)
    output = {**targets, "diagnostics": diagnostics}
    json.dumps(output, allow_nan=False)
    return output
