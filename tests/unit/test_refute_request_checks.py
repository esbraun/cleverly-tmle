"""Malformed refute() requests, families without refutation, and the refits' warnings.

Each malformed argument is refused with a message that names it before any refit; a family whose
``refute`` capability row is unavailable is refused with that row's sentence on the function path
as on the facade; the refits' repeated warnings are shown once per category and kept on the
report; the measurement-error rule's tail probability reaches the summary.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import (
    ATE,
    CausalStudy,
    InterventionalMediation,
    MediatedTreatment,
    PointTreatment,
)
from cleverly.exceptions import CapabilityError, DataError, PositivityWarning
from cleverly.validation import (
    BootstrapMeasurementError,
    EmpiricalInclusionRule,
    planned_refits,
    refute,
)
from cleverly.validation.refute import refute_refusal


class _CountingLearner(LinearRegression):
    fits = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).fits += 1
        return super().fit(X, y, sample_weight=sample_weight)


def _frame(n: int = 400, seed: int = 0, p_treat: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 3))
    if p_treat is None:
        a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.5 * w[:, 0])))
    else:
        a = rng.binomial(1, p_treat, size=n)
    y = a + w[:, 0] + rng.normal(size=n)
    return pd.DataFrame(w, columns=["W1", "W2", "W3"]).assign(A=a, Y=y)


def _fit(frame: pd.DataFrame, learner: Any = None) -> Any:
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).estimate(
            ATE(),
            outcome_learner=learner if learner is not None else LinearRegression(),
            treatment_learner=LogisticRegression(),
            cross_fit=False,
            random_state=1,
        )


@pytest.fixture(scope="module")
def fit() -> Any:
    _CountingLearner.fits = 0
    result = _fit(_frame(), _CountingLearner())
    return result


def _key(result: Any) -> str:
    return str(next(iter(result.estimates)))


@pytest.mark.parametrize(
    ("request_kw", "message"),
    [
        ({"tests": "placebo"}, r"not one string; pass tests=\('placebo',\)"),
        ({"tests": ("placebo", "subset", "placebo")}, "'placebo' is named twice"),
        ({"random_state": -1}, "random_state must be None or a non-negative integer"),
        ({"random_state": np.random.default_rng(0)}, "random_state must be None"),
        ({"random_state": True}, "random_state must be None"),
    ],
    ids=["bare_string", "repeated", "negative_seed", "generator_seed", "bool_seed"],
)
def test_a_malformed_request_is_refused_before_any_refit(
    fit: Any, request_kw: dict[str, Any], message: str
) -> None:
    before = _CountingLearner.fits
    with pytest.raises(ValueError, match=message):
        refute(fit, estimand=_key(fit), n_replicates=2, **request_kw)
    with pytest.raises(ValueError, match=message):
        fit.diagnostics.refute(estimand=_key(fit), n_replicates=2, **request_kw)
    with pytest.raises(ValueError, match=message):
        planned_refits(fit, estimand=_key(fit), n_replicates=2, **request_kw)
    assert _CountingLearner.fits == before
    tests = request_kw.get("tests", ("placebo",))
    if "tests" in request_kw:
        assert refute_refusal(fit, estimand=_key(fit), tests=tests) is None


def test_a_numpy_integer_seed_is_accepted(fit: Any) -> None:
    report = refute(
        fit, estimand=_key(fit), tests=("placebo",), n_replicates=2, random_state=np.int64(3)
    )
    assert report.random_state == 3


def test_an_infinite_control_is_named_as_infinite(fit: Any) -> None:
    control = np.zeros(fit.data.n) + np.random.default_rng(0).normal(size=fit.data.n)
    control[3] = np.inf
    with pytest.raises(DataError, match="1 infinite value"):
        refute(
            fit,
            estimand=_key(fit),
            tests=("negative_control_outcome",),
            negative_control_outcome=control,
        )


def test_a_missing_control_on_a_fit_without_missing_outcomes_names_the_fit(fit: Any) -> None:
    control = np.random.default_rng(0).normal(size=fit.data.n)
    control[3] = np.nan
    with pytest.raises(DataError, match="every outcome of the fit is observed"):
        refute(
            fit,
            estimand=_key(fit),
            tests=("negative_control_outcome",),
            negative_control_outcome=control,
        )


@pytest.fixture(scope="module")
def mediation() -> Any:
    rng = np.random.default_rng(0)
    n = 600
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.4 * w1)))
    z = rng.binomial(1, 1.0 / (1.0 + np.exp(0.4 - a)))
    m = 0.5 * a + 0.6 * z + rng.normal(size=n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(0.8 - 0.5 * a - 0.5 * m)))
    frame = pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Z": z, "M": m, "Y": y})
    design = MediatedTreatment(
        outcome="Y",
        treatment="A",
        mediators=("M",),
        adjustment=("W1", "W2"),
        intermediate_confounder="Z",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalStudy(frame, design=design).estimate(
            InterventionalMediation(),
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            intermediate_learner=LogisticRegression(),
            pseudo_learner=LinearRegression(),
            random_state=0,
        )


@pytest.mark.parametrize(
    "tests", [None, ("random_common_cause",), ("subset",)], ids=["default", "noise", "subset"]
)
def test_a_mediation_fit_is_refused_with_the_facade_sentence(mediation: Any, tests: Any) -> None:
    request = {} if tests is None else {"tests": tests}
    with pytest.raises(CapabilityError) as facade:
        mediation.diagnostics.refute(estimand="ide", **request)
    with pytest.raises(CapabilityError) as function:
        refute(mediation, estimand="ide", **request)
    assert str(function.value) in str(facade.value)
    refusal = refute_refusal(mediation, estimand="ide", tests=tests or ("placebo",))
    assert refusal is not None
    assert refusal.message() in str(facade.value)


def test_a_dose_response_family_is_refused_not_an_attribute_error() -> None:
    curve = SimpleNamespace(assessment_family="dose_response")
    with pytest.raises(CapabilityError, match="kernel-smoothed dose-response curve"):
        refute(curve, estimand="curve")
    assert refute_refusal(curve, estimand="curve", tests=("placebo",)) is not None


def test_a_result_without_its_estimator_is_refused(fit: Any) -> None:
    with pytest.raises(CapabilityError, match="needs the fitted estimator"):
        refute(replace(fit, estimator=None), estimand=_key(fit))
    # A result class without the attribute hears the same words.
    bare = SimpleNamespace(assessment_family="point", estimates=fit.estimates)
    refusal = refute_refusal(bare, estimand=_key(fit), tests=("placebo",))
    assert refusal is not None and "needs the fitted estimator" in refusal.condition


def test_the_refits_warnings_are_shown_once_per_category_and_kept() -> None:
    sparse = _fit(_frame(n=2000, p_treat=0.01))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        report = refute(sparse, estimand=_key(sparse), n_replicates=5, random_state=2)
    positivity = [item for item in caught if issubclass(item.category, PositivityWarning)]
    assert report.refit_warnings, "the sparse law should make the refits warn"
    categories = {record.category for record in report.refit_warnings}
    assert "PositivityWarning" in categories
    assert len(positivity) == 1
    total = sum(r.count for r in report.refit_warnings if r.category == "PositivityWarning")
    assert f"PositivityWarning {total} time(s)" in str(positivity[0].message)


def test_the_measurement_error_tail_probability_is_printed() -> None:
    result = _fit(_frame(n=300))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result,
            estimand=_key(result),
            tests=("bootstrap_measurement_error",),
            bootstrap_measurement_error=BootstrapMeasurementError(variables=("W1",)),
            measurement_error_rule=EmpiricalInclusionRule(),
            n_replicates=40,
            random_state=0,
        )
    test = report["bootstrap_measurement_error"]
    assert test.empirical_pvalue is not None
    text = str(report.summary())
    assert "original estimate, ranked among the draws" in text


@pytest.mark.parametrize(
    "request_kw",
    [{"tests": "placebo"}, {"tests": ("plaecbo",)}, {"n_replicates": 0}],
    ids=["bare_string", "misspelled", "zero_replicates"],
)
def test_a_malformed_request_on_a_mediation_fit_hears_the_argument_error_first(
    mediation: Any, request_kw: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        refute(mediation, estimand="ide", **request_kw)
    with pytest.raises(ValueError):
        mediation.diagnostics.refute(estimand="ide", **request_kw)
    tests = request_kw.get("tests", ("placebo",))
    assert (
        refute_refusal(
            mediation, estimand="ide", tests=tests, n_replicates=request_kw.get("n_replicates")
        )
        is None
    )


def test_a_longitudinal_refits_warnings_reach_the_report(monkeypatch: pytest.MonkeyPatch) -> None:
    """A panel refit runs a decorated fit, whose own recorder must not hide its warnings."""
    from cleverly._warnings import records_fit
    from cleverly._warnings import warn as package_warn
    from cleverly.datasets import make_longitudinal
    from cleverly.longitudinal import LTMLE

    frame = make_longitudinal(n=240, seed=4)[0]
    columns: dict[str, Any] = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], ["L2"]],
        "censoring": ["C1", "C2"],
    }
    estimator = LTMLE(
        {"always": 1, "never": 0},
        n_folds=2,
        random_state=3,
        simultaneous=False,
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = estimator.fit(frame, **columns)
    inner = LTMLE.fit.__wrapped__  # type: ignore[attr-defined]
    calls = []

    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        package_warn(f"witness {len(calls)}", PositivityWarning)
        return inner(self, *args, **kwargs)

    monkeypatch.setattr(LTMLE, "fit", records_fit(fit))
    key = next(name for name in fitted.estimates if name.startswith("ate"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = refute(fitted, estimand=key, tests=("placebo",), n_replicates=3, random_state=0)
    witnesses = [r for r in report.refit_warnings if r.message.startswith("witness")]
    assert len(witnesses) == len(calls) >= 3
    shown = [item for item in caught if issubclass(item.category, PositivityWarning)]
    assert len(shown) == 1
    assert "witness" in str(shown[0].message)
