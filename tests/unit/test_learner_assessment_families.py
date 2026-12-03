"""``learners()`` on the families and point mechanisms of X130 Part D.

The numbers refer to the tests of the X130 Part D plan (``rows/X130/plan-D.md`` rev D3,
section 4). The library never reports that a learner passed: a check is flagged, unflagged
(``False``), or carries no flag rule (``None``).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.validation import _learner_families as families
from cleverly.validation._learner_assessment import learner_assessment

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


# ---------------------------------------------------------------------- point fits (1.2.9)


def _g(w: np.ndarray) -> np.ndarray:
    """The true propensity of :func:`_frame`: it needs ``W2**2``, which a GLM cannot fit."""
    return expit(-0.5 + 0.7 * w[:, 0] + 0.8 * w[:, 1] ** 2)


def _frame(n: int, seed: int = 0, *, missing: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = (rng.random(n) < _g(w)).astype(int)
    y = 1.0 + a + w[:, 0] + rng.normal(size=n)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    if missing:
        observed = rng.random(n) < expit(1.5 - 0.5 * w[:, 0] + 0.3 * a)
        frame["Y"] = np.where(observed, y, np.nan)
        frame["D"] = observed.astype(int)
    return frame


class _OracleG(ClassifierMixin, BaseEstimator):
    """A classifier whose ``predict_proba`` returns :func:`_g` at the rows it predicts."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _OracleG:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p = _g(np.asarray(X, dtype=float))
        return np.column_stack([1.0 - p, p])


def _fit(
    frame: pd.DataFrame,
    treatment: Any = None,
    *,
    roles: dict[str, Any] | None = None,
    **options: Any,
) -> Any:
    roles = dict(roles or {})
    if "D" in frame:
        roles["missingness"] = "D"
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), **roles)
    options.setdefault("random_state", 1)
    options.setdefault("q_bounds", (-30.0, 30.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression() if treatment is None else treatment,
                **options,
            )
        )


def test_t4a_point_propensity_reads_the_stored_unbounded_array_and_its_window() -> None:
    frame = _frame(600)
    fit = _fit(frame)
    models = {model.name: model for model in families.point_mechanisms(fit)}
    propensity = models["propensity"]
    assert propensity.omission is None
    # The stored out-of-fold array, both arms, before any bound.
    np.testing.assert_array_equal(propensity.probabilities, fit.nuisance.propensity.values)
    np.testing.assert_array_equal(propensity.labels, frame["A"].to_numpy())
    np.testing.assert_array_equal(propensity.x, fit.data.mechanism_covariates)


def test_t4b_an_oracle_propensity_hands_the_test_the_true_probabilities() -> None:
    # The exact null holds through the extraction: the arrays the test reads are the truth.
    frame = _frame(500, seed=3)
    fit = _fit(frame, treatment=_OracleG())
    model = {m.name: m for m in families.point_mechanisms(fit)}["propensity"]
    truth = _g(frame[["W1", "W2"]].to_numpy())
    np.testing.assert_allclose(model.probabilities[:, 1], truth, rtol=0, atol=1e-12)
    # Mutations: the other level column, or the bounded probability, is not the truth.
    assert np.max(np.abs(model.probabilities[:, 0] - truth)) > 0.1
    bounded = np.clip(truth, 0.1, 0.9)
    assert np.max(np.abs(bounded - truth)) > 0.01


def test_t4a_a_declared_treatment_covariate_subset_is_the_propensity_window() -> None:
    frame = _frame(500, seed=4)
    fit = _fit(frame, roles={"treatment_adjustment": ("W1",)})
    model = {m.name: m for m in families.point_mechanisms(fit)}["propensity"]
    assert model.x is not None and model.x.shape[1] == 1
    np.testing.assert_array_equal(model.x[:, 0], frame["W1"].to_numpy())


def test_t4d_point_witness_flags_a_propensity_missing_a_square() -> None:
    # Nonzero witness: the GLM misses W2**2, which the slope cannot see and the basis of
    # (W1, W2) can. The oracle propensity at the same seeds stays mostly unflagged.
    seeds = range(12)
    flagged = 0
    oracle = 0
    for seed in seeds:
        frame = _frame(1000, seed=100 + seed)
        flagged += bool(learner_assessment(_fit(frame), checks=("history",))["history"].flagged)
        check = learner_assessment(_fit(frame, treatment=_OracleG()), checks=("history",))
        oracle += bool(check["history"].flagged)
    assert flagged >= 11
    assert oracle <= 3


def test_t1_point_history_joins_the_defaults_and_names_its_remainder() -> None:
    fit = _fit(_frame(400, seed=5))
    report = learner_assessment(fit, plan_only=True)
    assert "history" in [check.name for check in report.checks]
    ran = learner_assessment(fit, checks=("history",))["history"]
    assert ran.status == "ran" and ran.flagged in (True, False)
    assert families.POINT_HISTORY_REMAINDER in ran.reading
    for word in ("pass", "adequate", "valid"):
        assert word not in ran.reading.lower()
    assert "go unflagged" in ran.cannot_show


def test_t1_point_history_reads_missingness_on_a_and_w() -> None:
    frame = _frame(800, seed=6, missing=True)
    fit = _fit(frame)
    models = {m.name: m for m in families.point_mechanisms(fit)}
    missing = models["missingness"]
    assert missing.omission is None
    np.testing.assert_array_equal(missing.labels, np.isfinite(frame["Y"]).astype(int))
    assert missing.x is not None and missing.x.shape[1] == 3  # (A, W1, W2)
    # The probability at each row's own arm, not one column for every row.
    arm = frame["A"].to_numpy()
    stored = np.asarray(fit.nuisance.missingness)
    np.testing.assert_array_equal(missing.probabilities[:, 1], stored[np.arange(arm.size), arm])
    check = learner_assessment(fit, checks=("history",))["history"]
    assert "Bonferroni over 2 mechanism(s)" in check.reading


def test_r_d12_an_in_sample_point_fit_omits_the_history_test() -> None:
    fit = _fit(_frame(300, seed=7), cross_fit=False)
    assert not families.point_history_applies(fit)
    check = learner_assessment(fit, checks=("history",))["history"]
    assert check.status == "refused" and check.reading == families.IN_SAMPLE_HISTORY


def test_r_d10_a_weighted_point_fit_refuses_the_history_test() -> None:
    frame = _frame(300, seed=8)
    frame["wt"] = np.random.default_rng(0).uniform(0.5, 2.0, size=len(frame))
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), weights="wt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                q_bounds=(-30.0, 30.0),
                random_state=1,
            )
        )
    assert not families.point_history_applies(fit)
    check = learner_assessment(fit, checks=("history",))["history"]
    assert check.status == "refused" and check.reading == families.WEIGHTED_DESIGN_HISTORY


def test_point_history_basis_full_is_refused_on_a_point_fit() -> None:
    fit = _fit(_frame(300, seed=9))
    with pytest.raises(ValueError, match="history_basis='full'"):
        learner_assessment(fit, checks=("history",), history_basis="full")


def _ctmle(frame: pd.DataFrame, **settings: Any) -> Any:
    from cleverly import CollaborativeTMLEMethod, ModelSpec, Targeting

    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    models = ModelSpec(outcome_learner=LinearRegression(), treatment_learner=LogisticRegression())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                method=CollaborativeTMLEMethod(
                    models=models, targeting=Targeting(q_bounds=(-30.0, 30.0)), **settings
                ),
                random_state=1,
            )
        )


def test_t4f_ctmle_selected_propensity_is_read_with_numbers_only() -> None:
    frame = _frame(1000, seed=10)
    fit = _ctmle(frame, strategy="greedy")
    check = learner_assessment(fit, checks=("history",))["history"]
    assert check.status == "ran"
    assert families.CTMLE_HISTORY_LINE in check.reading
    # No flag rule holds for it: flagged is None, and no adjusted p-value is reported.
    assert check.flagged is None
    assert "history_adjusted[propensity]" not in check.values
    assert "history_null_mean[propensity]" in check.values
    # Mutation control: read as an ordinary mechanism, the same arrays would flag on this law
    # (the selection's working model misses W2**2), so dropping the rule changes the reading.
    models = families.point_mechanisms(fit)
    ordinary = families.run_history(
        models,
        cluster=None,
        seed=0,
        plan_only=False,
        basis=None,
        measured="",
        would_show="",
        cannot_show="",
        unit="mechanism",
    )
    assert ordinary.flagged is True
