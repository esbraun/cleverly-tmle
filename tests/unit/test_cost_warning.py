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
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
import cleverly.datasets
from cleverly import _cost_check
from cleverly._summary.vocabulary import PLANNED_COST, SECTION_PLANNED_COST
from cleverly.learners import _cost, _fitting
from cleverly.learners._cost import Boosting, MemberCost


def _fake_costs(log_c: float) -> dict[tuple[str, str], MemberCost]:
    per_cell = float(np.exp(log_c))
    model = MemberCost(cpu=Boosting(f0=0.0, f1=0.0, a=(0.0,) * 4, b=(per_cell,) * 4))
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
def fast_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default library as one fast member under a priced name, so default fits are quick."""
    from cleverly.learners import library

    def one(task: str, *, random_state: int | None = None) -> list[tuple[str, Any]]:
        if task == "regression":
            return [("lasso", LinearRegression())]
        return [("lasso", LogisticRegression(max_iter=500))]

    monkeypatch.setattr(library, "default_library", one)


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


def _ep_final_given() -> Any:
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
    method = EPMethod(
        sieve=Sieve(Cosine(["W"], size=3), size=2), final_learner=LinearRegression()
    ).with_overrides(random_state=0)
    return effect.estimate(method)


def _trial() -> Any:
    from cleverly import CausalStudy, TrialATE, TrialWithExternalData

    rng = np.random.default_rng(0)
    n = 300
    s = rng.binomial(1, 0.5, n)
    w = rng.normal(size=n)
    a = rng.integers(0, 2, n)
    y = rng.binomial(1, expit(-0.3 + a + 0.5 * w + 0.3 * (1 - s)))
    study = CausalStudy(
        pd.DataFrame({"Y": y, "A": a, "W": w, "S": s}),
        design=TrialWithExternalData(outcome="Y", treatment="A", adjustment=("W",), source="S"),
    )
    return study.identify(TrialATE("trial")).estimate("atmle", random_state=0)


def _rank() -> Any:
    rng = np.random.default_rng(0)
    n = 300
    w = rng.normal(size=n)
    frame = pd.DataFrame({"W": w, "E1": rng.binomial(1, 0.5, n), "E2": rng.binomial(1, 0.5, n)})
    frame["Y"] = rng.binomial(1, expit(-0.5 + frame["E1"].to_numpy() + 0.5 * w))
    return cleverly.rank_exposures(frame, outcome="Y", candidates=["E1", "E2"], covariates=["W"])


ROUTES: dict[str, Callable[[], Any]] = {
    "ep_final_learner_given": _ep_final_given,
    "trial_atmle": _trial,
    "rank_exposures": _rank,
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
    assert f"{PLANNED_COST}:" in text
    assert SECTION_PLANNED_COST in text
    frame = plan.to_frame()
    assert (frame["core_seconds_low"] < frame["core_seconds"]).all()
    assert plan.member_core_hours[0][1] > 0.0


# ----------------------------------------------------------------- when it stays silent


@pytest.mark.usefixtures("fast_library")
def test_a_fit_under_the_line_is_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(-40.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        _point_study()


@pytest.mark.usefixtures("expensive")
def test_explicit_learners_price_nothing_and_stay_silent() -> None:
    from cleverly.estimators import TMLE

    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        random_state=0,
        q_bounds=(-20.0, 20.0),
    )
    kwargs: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2", "W3"]}
    record = _cost_check.check(estimator, lambda: estimator._planned_fits(_point_frame(), **kwargs))
    assert record is not None and record.default_core_hours is None
    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        estimator.fit(_point_frame(), **kwargs)


def test_the_screen_finds_the_default_library_inside_wrappers() -> None:
    from cleverly.learners import SuperLearner
    from cleverly.learners.screeners import ScreenedLearner

    class Engine:
        def __init__(self, **slots: Any) -> None:
            self.__dict__.update(slots)

    given = LinearRegression()
    assert not _cost_check.may_use_default(Engine(outcome_learner=given, final_learner=given))
    assert _cost_check.may_use_default(
        Engine(outcome_learner=given, tmle_kwargs={"treatment_learner": None})
    )
    screened = ScreenedLearner.__new__(ScreenedLearner)
    screened.learner = SuperLearner()
    assert _cost_check.may_use_default(Engine(outcome_learner=screened))


class _Engine:
    """An engine with one learner slot left to the default library."""

    def __init__(self) -> None:
        self.outcome_learner = None


@pytest.mark.usefixtures("expensive")
@pytest.mark.parametrize("package", ["catboost.core", "xgboost", "lightgbm_custom"])
def test_a_module_name_cannot_enable_the_check(package: str) -> None:
    """The screen must refuse a user class even under a package name."""
    from cleverly.estimators import TMLE

    learner = type("Booster", (LogisticRegression,), {"__module__": package})()
    learner._handle = object()  # a compiled model, which the screen cannot look into
    engine = TMLE(treatment_learner=learner, random_state=0, q_bounds=(-20.0, 20.0))
    kwargs: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2", "W3"]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _cost_check.check(engine, lambda: engine._planned_fits(_point_frame(), **kwargs))
    assert not any(item.category is cleverly.CostWarning for item in caught)


@pytest.mark.parametrize(
    ("package", "name"),
    [("catboost", "CatBoostRegressor"), ("lightgbm", "LGBMRegressor"), ("xgboost", "XGBRegressor")],
)
def test_booster_storage(package: str, name: str) -> None:
    cls = getattr(pytest.importorskip(package), name)
    assert _cost_check._safe_inputs(cls())
    assert not _cost_check._safe_inputs(cls(random_state=np.random.default_rng(1)))
    learner = cls()
    learner.hook = lambda: None
    assert not _cost_check._safe_inputs(learner)


@pytest.mark.usefixtures("expensive")
def test_a_plan_step_refusal_leaves_the_fit_to_raise() -> None:
    def refused() -> Any:
        raise cleverly.DataError("plan only")

    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        assert _cost_check.check(_Engine(), refused) is None


@pytest.mark.usefixtures("expensive")
def test_a_fault_in_the_count_is_not_hidden() -> None:
    def broken() -> Any:
        raise RuntimeError("a fault in the count")

    with pytest.raises(RuntimeError, match="fault"):
        _cost_check.check(_Engine(), broken)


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
    assert _cost_check.fit_cores(Engine(1, -2)) == 7


def test_the_best_wall_follows_the_priced_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each member's wall runs as many fits at once as n_jobs starts and the cores hold."""
    from cleverly._planned_fits import MemberPrice

    class Engine:
        threads_per_fit = None
        n_jobs = 2

    record: Any = SimpleNamespace(
        member_hours=(
            ("hist_gradient_boosting", MemberPrice(8.0, 0.8, 24.0, 2.0, 0.2)),
            ("random_forest", MemberPrice(4.0, 2.0, 12.0, 4.0, 2.0)),
        ),
        threads=(("hist_gradient_boosting", 4), ("random_forest", 1)),
        serial_core_hours=None,
        serial_wall_hours=None,
    )
    best = _cost_check.best_wall_hours
    # Boosting on 4 threads: 2 fits at once fill 8 cores; the forest: 2 fits (n_jobs).
    assert best(record, Engine(), 8) == pytest.approx(2.0 / 2 + 4.0 / 2)
    assert best(record, Engine(), 8, end="low") == pytest.approx(0.2 / 2 + 2.0 / 2)
    # Four cores hold one 4-thread boosting fit at a time.
    assert best(record, Engine(), 4) == pytest.approx(2.0 / 1 + 4.0 / 2)
    Engine.n_jobs = -2  # joblib: all cores but one
    assert best(record, Engine(), 8) == pytest.approx(2.0 / 2 + 4.0 / 7)


def test_the_fit_threads_follow_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.utils import parallel

    monkeypatch.setattr(parallel, "available_cpus", lambda: 8)

    class Engine:
        def __init__(self, threads: int | None, jobs: int | None) -> None:
            self.threads_per_fit = threads
            self.n_jobs = jobs

    assert set(_cost_check.fit_threads(Engine(3, None)).values()) == {3}
    monkeypatch.setattr(_cost_check, "_openmp_threads", lambda cores: cores)
    threads = _cost_check.fit_threads(Engine(None, 2))
    assert threads["hist_gradient_boosting"] == 4
    assert threads["random_forest"] == threads["lasso"] == 1
    monkeypatch.setattr(_cost_check, "_openmp_threads", lambda cores: 2)
    assert _cost_check.fit_threads(Engine(None, None))["hist_gradient_boosting"] == 2


def _serial_record(**fields: Any) -> cleverly.PlannedFits:
    from cleverly._planned_fits import SerialWork

    work = SerialWork(
        name="the greedy candidate selection",
        core_seconds=(3 * 3600.0, 2 * 3600.0, 6 * 3600.0),
        why="It counts one fit per candidate step.",
    )
    return cleverly.PlannedFits(rows=(), serial_work=(work,), **fields)


def test_serial_work_is_priced_on_one_core() -> None:
    """Serial work adds its hours undivided, at the same end as the learner fits (X169-F1)."""
    record = _serial_record()
    assert record.serial_core_hours == pytest.approx((3.0, 2.0, 6.0))
    assert cleverly.PlannedFits(rows=()).serial_core_hours is None

    class Engine:
        threads_per_fit = None
        n_jobs = None

    best = _cost_check.best_wall_hours
    assert best(record, Engine(), 64) == pytest.approx(3.0)
    assert best(record, Engine(), 64, end="low") == pytest.approx(2.0)
    assert best(record, Engine(), 64, serial=False) == 0.0


def test_serial_work_with_a_speedup_is_priced_at_its_wall_time() -> None:
    """Work that the fit's workers share in part adds its CPU over its speedup (X171-F5)."""
    from cleverly._planned_fits import SerialWork
    from cleverly.learners._cost import serial_lines, warning_text

    work = SerialWork(
        name="the targeting walk",
        core_seconds=(3 * 3600.0, 2 * 3600.0, 6 * 3600.0),
        why="It counts the walk's cells.",
        speedup=1.5,
        options="A coarser grid shortens it.",
    )
    record = cleverly.PlannedFits(rows=(), serial_work=(work,))
    assert record.serial_core_hours == pytest.approx((3.0, 2.0, 6.0))
    assert record.serial_wall_hours == pytest.approx((2.0, 2.0 / 1.5, 4.0))

    class Engine:
        threads_per_fit = None
        n_jobs = 4

    assert _cost_check.best_wall_hours(record, Engine(), 8) == pytest.approx(2.0)
    text = warning_text(record, 8)
    assert "1.5 times faster" in text and "A coarser grid shortens it." in text
    assert "A coarser grid shortens it." in serial_lines(record)[1][0]


@pytest.mark.usefixtures("expensive")
def test_serial_work_warns_whatever_the_slots_hold() -> None:
    """An engine marked ``_cost_serial_work`` is planned with explicit learners and warns."""

    class Engine:
        _cost_serial_work = True
        outcome_learner = LinearRegression()
        threads_per_fit = None
        n_jobs = None

    assert not _cost_check.may_use_default(Engine())
    with pytest.warns(cleverly.CostWarning) as caught:
        record = _cost_check.check(Engine(), _serial_record)
    assert record is not None
    text = str(caught[0].message)
    assert text.startswith("The greedy candidate selection is estimated at")
    assert "on one core whatever the fit has" in text
    assert text.endswith("Price a change with planned_fits() before fitting.")

    class Unmarked(Engine):
        _cost_serial_work = False

    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        assert _cost_check.check(Unmarked(), _serial_record) is None


@pytest.mark.usefixtures("expensive")
def test_short_serial_work_is_silent() -> None:
    from cleverly._planned_fits import SerialWork

    class Engine:
        _cost_serial_work = True
        outcome_learner = LinearRegression()

    def short() -> cleverly.PlannedFits:
        work = SerialWork("the search", (600.0, 300.0, 1200.0), "One fit per step.")
        return cleverly.PlannedFits(rows=(), serial_work=(work,))

    with warnings.catch_warnings():
        warnings.simplefilter("error", cleverly.CostWarning)
        assert _cost_check.check(Engine(), short) is not None


def test_serial_work_appears_in_the_record_summary() -> None:
    from cleverly._summary.vocabulary import PLANNED_SERIAL

    text = str(_serial_record().summary())
    assert PLANNED_SERIAL in text
    assert "more cores do not shorten it" in text


def test_the_wall_time_spans_the_cpu_range() -> None:
    """The stated wall time runs from the range's low end on busy cores to its high end."""
    from cleverly.learners._cost import cost_lines, duration_text

    plan: Any = SimpleNamespace(
        default_core_hours=(3.0, 1.0, 9.0),
        member_core_hours=(),
        extrapolated=False,
        beyond_threads=False,
        shape_unknown=False,
        unpriced_fits=0,
        unpriced_members=(),
        total_suppressed=False,
    )
    _, wall, _ = cost_lines(plan, 4, best=0.5)
    assert wall == f"{duration_text(0.5)} to {duration_text(9.0)}"
    _, wall, _ = cost_lines(plan, 4)
    assert wall == f"{duration_text(0.25)} to {duration_text(9.0)}"
    assert duration_text(0.0) == "under 1 minute"


def test_the_openmp_limit_is_read_from_the_runtime() -> None:
    import sklearn.ensemble  # noqa: F401  (loads the OpenMP runtime)
    from threadpoolctl import threadpool_info, threadpool_limits

    if not any(pool.get("user_api") == "openmp" for pool in threadpool_info()):
        pytest.skip("no OpenMP runtime loaded")
    with threadpool_limits(limits=1, user_api="openmp"):
        assert _cost_check._openmp_threads(8) == 1


# ----------------------------------------------------------------- nested fits warn once


@pytest.fixture
def warn_always(monkeypatch: pytest.MonkeyPatch, fast_library: None) -> None:
    """Default fits warn at any price, on the fast one-member library."""
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(-40.0))
    monkeypatch.setattr(_cost_check, "LINE_HOURS", 0.0)


def _cost_warnings(run: Callable[[], Any]) -> tuple[Any, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = run()
    return value, [item for item in caught if item.category is cleverly.CostWarning]


NESTING_ROUTES: dict[str, Callable[[], Any]] = {
    "ipsi_super_fit": _ipsi,
    "ep_inner_tmle": _ep,
    "rank_exposures_candidates": _rank,
}


@pytest.mark.usefixtures("warn_always")
@pytest.mark.parametrize("name", sorted(NESTING_ROUTES))
def test_a_fit_with_nested_fits_warns_once(name: str) -> None:
    _, caught = _cost_warnings(NESTING_ROUTES[name])
    assert len(caught) == 1


@pytest.mark.usefixtures("warn_always")
def test_without_the_mark_a_nested_fit_warns_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control: with nesting ignored, IPSI's ``super().fit`` warns a second time."""
    monkeypatch.setattr(_cost_check, "in_fit", lambda: False)
    _, caught = _cost_warnings(_ipsi)
    assert len(caught) == 2


@pytest.mark.usefixtures("warn_always")
def test_a_bootstrap_in_workers_warns_once() -> None:
    from cleverly.estimators import TMLE

    def run() -> Any:
        return TMLE(random_state=0, q_bounds=(-20.0, 20.0), n_folds=5, n_bootstrap=2, n_jobs=2).fit(
            _point_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "W3"]
        )

    _, caught = _cost_warnings(run)
    assert len(caught) == 1


def _worker_in_fit(_: int) -> bool:
    return _cost_check.in_fit()


def test_map_parallel_carries_the_mark_into_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.utils.parallel import map_parallel

    assert map_parallel(_worker_in_fit, [0, 1], n_jobs=2) == [False, False]
    with _cost_check.marked():
        assert map_parallel(_worker_in_fit, [0, 1], n_jobs=2) == [True, True]
        monkeypatch.setattr(_cost_check, "carry_mark", lambda func: func)
        assert map_parallel(_worker_in_fit, [0, 1], n_jobs=2) == [False, False]


@pytest.mark.usefixtures("warn_always")
def test_refits_of_a_fitted_result_do_not_warn() -> None:
    from cleverly.longitudinal import LTMLE

    frame, _ = cleverly.datasets.make_longitudinal(n=300, seed=2)
    result, caught = _cost_warnings(
        lambda: LTMLE({"always": 1, "never": 0}, reference="never", random_state=0).fit(
            frame, censoring=["C1", "C2"], **LONGITUDINAL
        )
    )
    assert len(caught) == 1
    _, caught = _cost_warnings(
        lambda: result.diagnostics.refute(
            estimand="ate_regimen[always vs never]", tests=("placebo",), n_replicates=2
        )
    )
    assert caught == []


@pytest.mark.usefixtures("warn_always")
def test_the_warning_points_at_the_callers_line() -> None:
    from cleverly.estimators import TMLE

    def run() -> Any:
        return TMLE(random_state=0, q_bounds=(-20.0, 20.0), n_folds=2).fit(
            _point_frame(), outcome="Y", treatment="A", covariates=["W1", "W2", "W3"]
        )

    _, caught = _cost_warnings(run)
    assert len(caught) == 1
    assert caught[0].filename == __file__


def test_every_checked_fit_takes_its_plans_arguments() -> None:
    """A ``fit`` whose arguments its plan step does not take would silently never warn."""
    import inspect

    from cleverly.estimators import TMLE, DoseResponseTMLE, MediationTMLE
    from cleverly.estimators.ep import EPEstimator
    from cleverly.longitudinal import IPSI, BlipProjection, StructuralNestedMean
    from cleverly.longitudinal.estimator import _SequentialEstimator

    pairs: list[tuple[Callable[..., Any], Callable[..., Any]]] = [
        (TMLE.fit, TMLE._planned_fits),
        (TMLE._fit_levels, TMLE._planned_fit_levels),
        (EPEstimator.fit, EPEstimator._planned_fits),
        (MediationTMLE.fit, MediationTMLE._planned_fits),
        (DoseResponseTMLE.fit, DoseResponseTMLE._planned_fits),
        (_SequentialEstimator.fit, _SequentialEstimator._planned_fits),
        (IPSI.fit, IPSI._planned_fits),
        (BlipProjection.fit, BlipProjection._planned_fits),
        (StructuralNestedMean.fit, StructuralNestedMean._planned_fits),
    ]
    for fit, plan in pairs:
        taken = inspect.signature(plan).parameters
        unwrapped: Callable[..., Any] = inspect.unwrap(fit)
        for name, parameter in inspect.signature(unwrapped).parameters.items():
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                continue
            assert name in taken or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in taken.values()
            ), (fit.__qualname__, name)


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
    plain, plain_state = fit()
    monkeypatch.setattr(_cost, "COSTS", _fake_costs(-40.0))
    monkeypatch.setattr(_cost_check, "LINE_HOURS", 0.0)
    (checked, checked_state), caught = _cost_warnings(fit)
    assert len(caught) == 1  # the check ran
    assert checked.estimates.keys() == plain.estimates.keys()
    for name, estimate in plain.estimates.items():
        assert checked.estimates[name].psi == estimate.psi
        np.testing.assert_array_equal(
            checked.estimates[name].influence_curve, estimate.influence_curve
        )
    assert [w.message for w in checked.fit_warnings] == [w.message for w in plain.fit_warnings]
    np.testing.assert_array_equal(checked_state, plain_state)


def test_unpriced_longitudinal_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    from cleverly.longitudinal import LTMLE
    from tests.unit.test_planned_fits_longitudinal import _two_node

    class Stop(Exception):
        pass

    def stop(*args: Any, **kwargs: Any) -> None:
        raise Stop

    monkeypatch.setattr(LTMLE, "_fit_preflighted", stop)
    guide = (Path(__file__).parents[2] / "docs/user-guide/longitudinal-estimators.md").read_text(
        encoding="utf8"
    )
    study = _two_node()
    target = cleverly.RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0")
    reduced: dict[str, Any] = {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
        "pseudo_learner": LinearRegression(),
    }
    partial = study.planned_fits(target, random_state=0, threads_per_fit=4)
    assert partial.default_core_hours is not None and partial.beyond_threads
    assert 0 < partial.priced_fits < partial.total_candidate_fits
    assert partial.priced_fits + partial.unpriced_fits == partial.total_candidate_fits
    assert any(item.member == "random_forest" for item in partial.unpriced_members)
    for options in ({}, reduced):
        with monkeypatch.context() as patch:
            patch.setattr(_cost, "COSTS", {})
            plan = study.planned_fits(target, random_state=0, **options)
        assert plan.default_core_hours is None
        status = guide.split("`plan.default_core_hours`", 1)[-1].split(".", 1)[0]
        assert f"`{plan.default_core_hours}`" in status
        assert plan.unpriced_fits == (0 if options else plan.total_candidate_fits)
        with warnings.catch_warnings(), pytest.raises(Stop):
            warnings.simplefilter("error", cleverly.CostWarning)
            study.estimate(target, random_state=0, **options)
