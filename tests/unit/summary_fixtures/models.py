"""Outcome and treatment model checks whose summaries the contract test checks (X89 T3).

One fixture per table, reading and note the model check can print, so each of its note
codes fires on at least one fixture. Fits are compact (400 rows) with logistic and linear
learners. Findings a correct compact fit does not give (separation, a mean-only library, a
planted calibration slope) are built from real checks with ``dataclasses.replace``.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import replace
from typing import Any

from scipy.stats import chi2
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._summary._estimates import without_roadmap
from cleverly.datasets import make_binary_outcome, make_linear_ate
from cleverly.estimators import CTMLE, TMLE
from cleverly.validation.nuisance import NUISANCE_CLASSIFIER_RATIO, NuisanceDiagnostics

from . import Case
from ._check_fidelity import read_models

__all__ = ["FIXTURES", "planted_weight_finding"]


def _logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=1000)


@functools.cache
def _binary() -> Any:
    return make_binary_outcome(n=400, seed=1)[0]


def _fit(estimator: Any, frame: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(frame, outcome="Y", treatment="A").single()


@functools.cache
def cross_fitted() -> NuisanceDiagnostics:
    """A cross-fitted fit of a binary outcome: two probability models, tested slopes."""
    fit = _fit(
        TMLE(outcome_learner=_logistic(), treatment_learner=_logistic(), n_folds=3, random_state=0),
        _binary(),
    )
    return fit.diagnostics.nuisance_models()


@functools.cache
def in_sample() -> NuisanceDiagnostics:
    """An in-sample fit of a continuous outcome: a probability model and a mean model."""
    fit = _fit(
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=_logistic(),
            cross_fit=False,
            random_state=0,
        ),
        make_linear_ate(n=400, seed=1)[0],
    )
    return fit.diagnostics.nuisance_models()


@functools.cache
def repeated() -> NuisanceDiagnostics:
    """A fit repeated over three splits, which prints the spread between them."""
    fit = _fit(
        TMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            repeats=3,
            simultaneous=False,
            estimands=("ate", "rr"),
            random_state=0,
        ),
        _binary(),
    )
    return fit.diagnostics.nuisance_models()


@functools.cache
def collaborative() -> NuisanceDiagnostics:
    """A collaborative fit: a working treatment model, its selection and no interval."""
    fit = _fit(
        CTMLE(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            n_folds=3,
            random_state=0,
            strategy="greedy",
            estimands=("ate",),
        ),
        _binary(),
    )
    return fit.diagnostics.nuisance_models()


def _with(check: NuisanceDiagnostics, name: str, **changes: Any) -> NuisanceDiagnostics:
    models = tuple(
        replace(model, **changes) if model.name == name else model for model in check.models
    )
    return replace(check, models=models)


def planted_weight_finding(check: NuisanceDiagnostics) -> NuisanceDiagnostics:
    """``check`` with its first tested inverse-weight member made a finding (X132).

    The statistic is raised to 40 on the member's own degrees of freedom and the p-value is
    the chi-square tail there, so every printed number stays the member's.
    """
    reading = check.weight_calibration
    assert reading is not None
    first = reading.tested[0]
    planted = replace(first, statistic=40.0, p_value=float(chi2.sf(40.0, first.df)), finding=True)
    tests = tuple(planted if test is first else test for test in reading.tests)
    return replace(check, weight_calibration=replace(reading, tests=tests))


def findings() -> NuisanceDiagnostics:
    """A check with separation, a mean-only library, a planted calibration slope and a planted
    inverse-weight finding."""
    check = cross_fitted()
    propensity = check["propensity"]
    outcome = check["outcome"]
    check = _with(
        check,
        "propensity",
        metrics={**propensity.metrics, "auc": 0.95},
        learner_weights={"mean": 0.9, "glm": 0.1},
    )
    return planted_weight_finding(
        _with(
            check,
            "outcome",
            metrics={**outcome.metrics, "calibration_slope": 0.4, "calibration_slope_se": 0.05},
        )
    )


def weak_outcome() -> NuisanceDiagnostics:
    """A mean model that explains little of the outcome."""
    check = in_sample()
    outcome = check["outcome"]
    return _with(check, "outcome", metrics={**outcome.metrics, "r2": 0.01})


def weak_treatment() -> NuisanceDiagnostics:
    """A treatment model barely better than chance, read as a property of overlap."""
    check = in_sample()
    propensity = check["propensity"]
    return _with(check, "propensity", metrics={**propensity.metrics, "auc": 0.52})


def recording() -> NuisanceDiagnostics:
    """A recording model that predicts almost perfectly, so some weights are extreme."""
    check = cross_fitted()
    recorded = replace(
        check["propensity"],
        name="missingness",
        metrics={**check["propensity"].metrics, "auc": 0.97},
    )
    return replace(check, models=(*check.models, recorded))


def declared() -> NuisanceDiagnostics:
    """A declared treatment law, which the treatment rows compare with the data."""
    return replace(in_sample(), treatment_role="declared_treatment_law")


def classifier_ratio() -> NuisanceDiagnostics:
    """A policy fit on the classifier route with missing outcomes: it fits the outcome and
    missingness models and no treatment model."""
    check = cross_fitted()
    missingness = replace(check["propensity"], name="missingness")
    return replace(
        check,
        treatment_role=None,
        treatment_omission=NUISANCE_CLASSIFIER_RATIO,
        models=(check["outcome"], missingness),
    )


def missing_parts() -> NuisanceDiagnostics:
    """A collaborative check whose selection is missing and whose outcome was not fitted."""
    check = collaborative()
    return replace(
        check,
        selection=None,
        selection_omission="the fitted result retains no ctmle method artifact",
        outcome_omission="this estimator fits no outcome regression",
        models=tuple(model for model in check.models if model.name != "outcome"),
    )


def none() -> NuisanceDiagnostics:
    """A check with no model, which a check built by hand can be."""
    return replace(in_sample(), models=(), weight_calibration=None)


@functools.cache
def riesz_direct() -> NuisanceDiagnostics:
    """A direct Riesz fit: an outcome model, no treatment model, and the representer rows."""
    from tests.unit import _riesz_kinds

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _riesz_kinds.fit_direct_ate().diagnostics.nuisance_models()


def riesz_flagged() -> NuisanceDiagnostics:
    """The direct Riesz check with one stage's tail check flagged, as a heavy tail would."""
    check = riesz_direct()
    first, *rest = check.representers
    return replace(check, representers=(replace(first, extreme=True), *rest))


def read_riesz_models(check: NuisanceDiagnostics, text: str) -> None:
    """The model tables as :func:`read_models` reads them, and the representer note's numbers."""
    read_models(check, text)
    largest = max(row.max_abs for row in check.representers)
    share = min(row.ess_share for row in check.representers)
    flat = " ".join(text.split())
    assert f"its largest weight is {largest:.3g}" in flat, flat
    assert f"effective sample share {share:.2f}" in flat, flat


def _quoted_refusal(check: NuisanceDiagnostics) -> tuple[str, ...]:
    """The refusal of the inverse-weight reading, which the full detail quotes as raised."""
    reason = check.weight_calibration_omission
    return () if reason is None else (without_roadmap(reason),)


def _models(build: Any) -> Case:
    return Case(build, fidelity=read_models)


FIXTURES = {
    "models_cross_fitted": _models(cross_fitted),
    "models_in_sample": _models(in_sample),
    "models_repeated": _models(repeated),
    "models_collaborative": _models(collaborative),
    "models_findings": _models(findings),
    "models_weak_outcome": _models(weak_outcome),
    "models_weak_treatment": _models(weak_treatment),
    "models_recording": _models(recording),
    "models_declared": _models(declared),
    "models_classifier_ratio": _models(classifier_ratio),
    "models_missing_parts": _models(missing_parts),
    "models_none": _models(none),
    "models_riesz_direct": Case(riesz_direct, fidelity=read_riesz_models, quoted=_quoted_refusal),
    "models_riesz_flagged": Case(riesz_flagged, fidelity=read_riesz_models, quoted=_quoted_refusal),
}
