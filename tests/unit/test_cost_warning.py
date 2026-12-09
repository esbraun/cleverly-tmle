"""The default learner library's cost, stated before the fit (X138 part A, X163-F10).

A fit that resolves a learner to the default library prices that library's planned fits and
raises :class:`cleverly.CostWarning` before its first learner when the best-case wall time
passes :data:`cleverly._cost_check.LINE_HOURS`.  These tests replace the calibrated cost model
with a fake one, so they hold whatever its constants are.  Most routes turn the warning into
an error, which stops the fit at the warning: that both proves the warning comes before any
learner and keeps the default library from ever fitting here.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
import cleverly.datasets
from cleverly import _cost_check
from cleverly.learners import _cost, _fitting
from cleverly.learners._cost import MemberCost


def _fake_costs(log_c: float) -> dict[tuple[str, str], MemberCost]:
    model = MemberCost(log_c=log_c, a=1.0, b=1.0)
    return {(m, t): model for m in _cost.DEFAULT_MEMBERS for t in ("classification", "regression")}


@pytest.fixture
def expensive(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every default-library fit costs ``rows * width`` seconds: far over the line."""
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(0.0))


@pytest.fixture
def learner_fits(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Counts learner fits as the fitting layer notes them."""
    seen: list[int] = []
    original = _fitting.note_learner_fit

    def noted() -> None:
        seen.append(1)
        original()

    monkeypatch.setattr(_fitting, "note_learner_fit", noted)
    return seen


@pytest.fixture
def stop_at_warning() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        yield


# ----------------------------------------------------------------- routes with default learners


def _point_frame() -> pd.DataFrame:
    frame, _ = cleverly.datasets.make_linear_ate(n=300, seed=1)
    return frame


def _point_study() -> Any:
    from cleverly import ATE, CausalStudy, PointTreatment

    study = CausalStudy(
        _point_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    return study.estimate(ATE(), random_state=0, q_bounds=(-20.0, 20.0))


def _point_direct() -> Any:
    from cleverly.estimators import TMLE

    return TMLE(random_state=0, q_bounds=(-20.0, 20.0)).fit(
        _point_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "W3"]
    )


LONGITUDINAL = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
}


def _ltmle() -> Any:
    from cleverly.longitudinal import LTMLE

    frame, _ = cleverly.datasets.make_longitudinal(n=300, seed=2)
    return LTMLE({"always": 1, "never": 0}, reference="never", random_state=0).fit(
        frame, censoring=["C1", "C2"], **LONGITUDINAL
    )


def _ipsi() -> Any:
    from cleverly.interventions import Incremental
    from cleverly.longitudinal import IPSI

    frame, _ = cleverly.datasets.make_longitudinal(n=300, seed=2)
    return IPSI([Incremental(1.0), Incremental(2.0)], random_state=0).fit(
        frame, censoring=["C1", "C2"], **LONGITUDINAL
    )


def _blip() -> Any:
    from cleverly.longitudinal import BlipProjection

    frame, _ = cleverly.datasets.make_longitudinal(n=300, seed=0, censoring=False)
    return BlipProjection(features={2: ["L2"]}, random_state=0).fit(frame, **LONGITUDINAL)


def _structural() -> Any:
    from cleverly.longitudinal import StructuralNestedMean

    frame, _ = cleverly.datasets.make_longitudinal(n=300, seed=0, censoring=False)
    return StructuralNestedMean({"always": 1, "never": 0}, random_state=0).fit(
        frame, **LONGITUDINAL
    )


def _survival() -> Any:
    rng = np.random.default_rng(0)
    n = 300
    frame = pd.DataFrame(rng.normal(size=(n, 3)), columns=["W1", "W2", "W3"])
    frame["A"] = rng.binomial(1, 0.5, n)
    frame["T"] = rng.integers(1, 6, n)
    frame["E"] = rng.binomial(1, 0.7, n)
    design = cleverly.TimeToEvent(
        time="T", event="E", treatment="A", baseline=("W1", "W2", "W3"), grid=(1, 2, 3, 4, 5)
    )
    estimand = cleverly.RegimeContrast({"a1": 1, "a0": 0}, reference="a0", horizons=(3, 5))
    return cleverly.CausalStudy(frame, design=design).estimate(estimand, random_state=0)


def _mediation() -> Any:
    from cleverly import CausalStudy, InterventionalMediation, MediatedTreatment

    rng = np.random.default_rng(0)
    n = 300
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(0.3 * w))
    z = rng.binomial(1, expit(0.5 * a))
    m = rng.binomial(1, expit(-0.2 + 0.6 * a + 0.3 * z))
    y = rng.binomial(1, expit(-0.5 + 0.5 * a + 0.7 * m + 0.2 * w))
    study = CausalStudy(
        pd.DataFrame({"W": w, "A": a, "Z": z, "M": m, "Y": y}),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M",),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
    )
    return study.identify(InterventionalMediation()).estimate(n_folds=2, random_state=0)


def _dose_response() -> Any:
    from cleverly import CausalStudy, DoseResponseCurve, PointTreatment
    from cleverly.dose_response import DoseResponse

    rng = np.random.default_rng(0)
    n = 300
    w = rng.normal(size=n)
    dose = rng.normal(2.5 + 0.6 * w, 1.2)
    y = rng.binomial(1, expit(-1 + 0.5 * dose - 0.08 * dose * dose + 0.4 * w))
    study = CausalStudy(
        pd.DataFrame({"Y": y, "A": dose, "W": w}),
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), treatment_kind="continuous"
        ),
    )
    return study.identify(
        DoseResponseCurve(DoseResponse.spanning((1.0, 4.0), 3, fractions=(0.25,)))
    ).estimate(random_state=0, n_folds=2)


def _ep() -> Any:
    from cleverly import CausalStudy, ConditionalContrast, EPMethod, PointTreatment
    from cleverly.bases import Cosine, Modifiers, Sieve

    rng = np.random.default_rng(0)
    w = rng.uniform(0.0, 1.0, 300)
    a = rng.binomial(1, 0.5, 300)
    y = rng.binomial(1, 0.3 + 0.3 * a * w)
    study = CausalStudy(
        pd.DataFrame({"W": w, "A": a, "Y": y}),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",)),
    )
    effect = study.identify(ConditionalContrast(Modifiers(["W"], domains={"W": (0.0, 1.0)})))
    method = EPMethod(sieve=Sieve(Cosine(["W"], size=3), size=2)).with_overrides(random_state=0)
    return effect.estimate(method)


ROUTES: dict[str, Callable[[], Any]] = {
    "point_study": _point_study,
    "point_direct": _point_direct,
    "ltmle": _ltmle,
    "ipsi": _ipsi,
    "blip": _blip,
    "structural": _structural,
    "discrete_survival": _survival,
    "mediation": _mediation,
    "dose_response": _dose_response,
    "ep": _ep,
}


@pytest.mark.usefixtures("expensive", "stop_at_warning")
@pytest.mark.parametrize("name", sorted(ROUTES))
def test_each_engine_warns_before_its_first_learner(name: str, learner_fits: list[int]) -> None:
    with pytest.raises(cleverly.CostWarning, match="default learner library") as raised:
        ROUTES[name]()
    assert learner_fits == []
    message = str(raised.value)
    assert "core-hours" in message
    assert "threads_per_fit" in message
    assert "planned_fits()" in message


@pytest.mark.usefixtures("expensive")
def test_the_record_states_the_cost() -> None:
    from cleverly import ATE, CausalStudy, PointTreatment

    study = CausalStudy(
        _point_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    plan = study.planned_fits(ATE(), random_state=0, q_bounds=(-20.0, 20.0))
    text = str(plan.summary())
    assert "Default learners' CPU" in text
    assert "What the time estimate covers" in text
    frame = plan.to_frame()
    assert (frame["core_seconds_low"] < frame["core_seconds"]).all()
    assert plan.member_core_hours[0][1] > 0.0


# ----------------------------------------------------------------- when it stays silent


def test_a_fit_under_the_line_is_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(-40.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        _point_study()


@pytest.mark.usefixtures("expensive")
def test_explicit_learners_skip_the_plan_step(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators import TMLE

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("planned with every learner given")

    monkeypatch.setattr(TMLE, "_planned_fits", refuse)
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
            q_bounds=(-20.0, 20.0),
        ).fit(_point_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "W3"])


@pytest.mark.usefixtures("expensive")
def test_a_plan_step_that_raises_leaves_the_fit_to_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cleverly.estimators import TMLE

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("plan only")

    monkeypatch.setattr(TMLE, "_planned_fits", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        assert _cost_check.check(TMLE(), lambda: TMLE()._planned_fits(None)) is None


def test_the_cores_follow_the_thread_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.utils import parallel

    monkeypatch.setattr(parallel, "available_cpus", lambda: 8)

    class Engine:
        def __init__(self, threads: int | None, jobs: int | None) -> None:
            self.threads_per_fit = threads
            self.n_jobs = jobs

    assert _cost_check.fit_cores(Engine(None, None)) == 8
    assert _cost_check.fit_cores(Engine(2, None)) == 2
    assert _cost_check.fit_cores(Engine(2, 3)) == 6
    assert _cost_check.fit_cores(Engine(4, -1)) == 8


# ----------------------------------------------------------------- nested fits warn once


def _cheap_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default fits warn at any price, and the default library is a fast one-member stack."""
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(-40.0))
    monkeypatch.setattr(_cost_check, "LINE_HOURS", 0.0)


def _cost_warnings(caught: list[warnings.WarningMessage]) -> int:
    return sum(1 for item in caught if item.category is cleverly.CostWarning)


def test_a_bootstrap_in_workers_warns_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _cheap_line(monkeypatch)
    from cleverly.estimators import TMLE

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TMLE(
            treatment_learner=LogisticRegression(),
            random_state=0,
            q_bounds=(-20.0, 20.0),
            n_folds=2,
            n_bootstrap=2,
            n_jobs=2,
        ).fit(_point_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "W3"])
    assert _cost_warnings(caught) == 1


def test_a_refutation_warns_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _cheap_line(monkeypatch)
    from cleverly import ATE, CausalStudy, PointTreatment

    study = CausalStudy(
        _point_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = study.estimate(
            ATE(),
            treatment_learner=LogisticRegression(),
            random_state=0,
            q_bounds=(-20.0, 20.0),
            n_folds=2,
        )
    assert _cost_warnings(caught) == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result.diagnostics.refute(tests=("placebo",), n_replicates=2)
    assert _cost_warnings(caught) == 0


# ----------------------------------------------------------------- the check changes no number


def test_the_check_changes_no_number(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators import TMLE

    def fit() -> tuple[Any, Any]:
        np.random.seed(5)  # noqa: NPY002 - the legacy global state the check must keep
        result = TMLE(
            treatment_learner=LogisticRegression(),
            q_bounds=(-20.0, 20.0),
            n_folds=2,
            random_state=0,
        ).fit(_point_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "W3"])
        return result.single(), np.random.get_state()[1].copy()  # noqa: NPY002

    monkeypatch.setattr(_cost, "COSTS", {})
    monkeypatch.setattr(_cost_check, "may_use_default", lambda estimator: False)
    plain, plain_state = fit()
    monkeypatch.undo()
    _cheap_line(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        checked, checked_state = fit()
    assert _cost_warnings(caught) == 1  # the check ran
    assert checked.estimates.keys() == plain.estimates.keys()
    for name, estimate in plain.estimates.items():
        assert checked.estimates[name].psi == estimate.psi
        np.testing.assert_array_equal(
            checked.estimates[name].influence_curve, estimate.influence_curve
        )
    assert [w.message for w in checked.fit_warnings] == [w.message for w in plain.fit_warnings]
    np.testing.assert_array_equal(checked_state, plain_state)
