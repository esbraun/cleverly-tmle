"""A price table must not change a fit's conversation with user code."""

from __future__ import annotations

import hashlib
import random
import warnings
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression

import cleverly
from cleverly.data import CausalData
from cleverly.datasets import make_cde, make_longitudinal
from cleverly.estimators import TMLE, DoseResponseTMLE, MediationTMLE
from cleverly.learners import _cost
from cleverly.learners._sklearn_logistic import logistic_regression
from cleverly.longitudinal import IPSI, LTMLE, SDR, BlipProjection, StructuralNestedMean
from tests.unit import test_planned_fits as point
from tests.unit import test_rank_exposures_plan as ranking


class _Hook(ClassifierMixin, BaseEstimator):
    """Even inspecting this learner affects its next prediction, across clones."""

    calls: ClassVar[list[Any]] = []

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        self.calls.append(("parameters", deep))
        return {}

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        self.calls.append(("fit", _signature(X, y, sample_weight)))
        self.model = logistic_regression(C=1.0 + len(self.calls) / 100).fit(
            X, y, sample_weight=sample_weight
        )
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X: Any) -> Any:
        self.calls.append(("predict", _signature(X)))
        return self.model.predict_proba(X)

    def predict(self, X: Any) -> Any:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def _signature(*values: Any) -> Any:
    return tuple(
        (a.shape, a.dtype.str, hashlib.sha256(a.tobytes()).digest())
        for x in values
        if x is not None
        for a in [np.asarray(x)]
    )


def _fit(name: str) -> Any:
    common: dict[str, Any] = {"treatment_learner": _Hook(), "random_state": 0, "n_folds": 5}
    linear = dict(**common, outcome_learner=LinearRegression(), q_bounds=point.BOUNDS)
    if name in ("ctmle_greedy", "drtmle_foldwise", "iptw_cross_fit"):
        variant, options, sample, columns, _ = point.VARIANT_ROUTES[name]
        return variant(**{**options(), **common}).fit(sample(), **columns)
    if name in ("riesz", "riesz_panel"):
        from tests.unit import test_riesz_memory_guard as riesz

        target = riesz._point(300) if name == "riesz" else riesz._regimen(300)
        return target.estimate(
            cleverly.RieszTMLEMethod().with_overrides(
                outcome_learner=_Hook(),
                random_state=0,
                n_folds=5,
                **({} if name == "riesz" else {"pseudo_learner": LinearRegression()}),
            )
        )
    if name in ("survival_ctmle", "survival_drtmle", "gcomp", "ipw", "parametric_gformula"):
        from tests.unit import test_planned_fits_longitudinal as long

        study, estimand, chosen, build = long.STUDY_ROUTES[name]
        kwargs = build()
        if kwargs["n_folds"] > 1:
            kwargs["n_folds"] = 5
        kwargs["treatment_learner" if name == "ipw" else "outcome_learner"] = _Hook()
        return study().identify(estimand).estimate(chosen, **kwargs)
    if name == "point":
        return TMLE(**linear).fit(point._linear_frame(), **point.COLUMNS)
    if name == "levels":
        data = CausalData.from_frame(
            make_cde(n=200, seed=3)[0], outcome="Y", treatment="A", intermediate="Z"
        )
        return TMLE(**linear, intermediate_learner=logistic_regression())._fit_levels(
            data, (0.0, 1.0)
        )
    if name == "rank":
        return cleverly.rank_exposures(
            ranking._frame(),
            outcome="Y",
            candidates=["X1", "X2"],
            covariates=["W"],
            estimator=TMLE(**linear),
        )
    if name == "ep":
        factory, method, settings = point.STUDY_ROUTES["ep_fixed"]
        return factory().estimate(method, **{**settings(), **linear})
    if name == "trial":
        method = cleverly.AdaptiveTMLEMethod(source_learner=logistic_regression()).with_overrides(
            **common, outcome_learner=LinearRegression()
        )
        return point._trial_effect(point._trial_frame()).estimate(method)
    if name == "dose":
        from tests.unit import test_dose_response_study as dose

        return DoseResponseTMLE(dose._curve(), outcome_learner=logistic_regression(), **common).fit(
            dose._frame(), **dose.COLUMNS
        )
    if name == "mediation":
        from cleverly.data.mediation_data import MediationData
        from tests.unit._capability_sweep_support import _mediation_frame

        data_m = MediationData.from_design(
            _mediation_frame(),
            outcome="Y",
            treatment="A",
            covariates=["W"],
            mediators=["M1", "M2"],
            confounder="Z",
        )
        return MediationTMLE(
            outcome_learner=logistic_regression(),
            intermediate_learner=logistic_regression(),
            pseudo_learner=LinearRegression(),
            **common,
        ).fit(data_m)
    if name.startswith("clock"):
        from cleverly.survival import ContinuousLongitudinalTMLE, ContinuousSurvivalTMLE
        from tests.unit import test_continuous_survival_cost as clock
        from tests.unit.test_continuous_longitudinal_memory import (
            COX,
            CT_COLUMNS,
            REGIMES,
            simulate_ct,
        )

        common["cross_fit"] = True
        if "panel" in name:
            from cleverly.survival.longitudinal import ContinuousLongitudinalData

            model = ContinuousLongitudinalTMLE(
                [10.0, 20.0], regimens=REGIMES, reference="never", **COX, **common
            )
            frame = simulate_ct(100, 5)
            if name.endswith("data"):
                return model.fit_data(ContinuousLongitudinalData.from_frame(frame, **CT_COLUMNS))
            return model.fit(frame, **CT_COLUMNS)
        engine = ContinuousSurvivalTMLE((0.5, 1.0), **common)
        frame = clock._frame(n=200, causes=1)
        if name.endswith("data"):
            return engine.fit_data(engine._container(frame, **clock.COLUMNS))
        return engine.fit(frame, **clock.COLUMNS)
    panel, _ = make_longitudinal(n=300, seed=2, censoring=False)
    reg = {"always": 1, "never": 0}
    common.update(outcome_learner=logistic_regression())
    if name == "structural":
        estimator: Any = StructuralNestedMean(reg, **common)
    else:
        common.update(pseudo_learner=LinearRegression())
        if name == "blip":
            estimator = BlipProjection(features={2: ["L2"]}, **common)
        elif name == "ipsi":
            from cleverly.interventions import Incremental

            estimator = IPSI([Incremental(1.0), Incremental(2.0)], **common)
        else:
            estimator = (LTMLE if name == "ltmle" else SDR)(reg, **common)
    return estimator.fit(
        panel, outcome="Y", treatment=["A1", "A2"], baseline=["W1", "W2"], time_varying=[[], ["L2"]]
    )


@pytest.mark.parametrize(
    "name",
    [
        "point",
        "ctmle_greedy",
        "drtmle_foldwise",
        "iptw_cross_fit",
        "riesz",
        "riesz_panel",
        "survival_ctmle",
        "survival_drtmle",
        "gcomp",
        "ipw",
        "parametric_gformula",
        "levels",
        "rank",
        "ep",
        "trial",
        "dose",
        "mediation",
        "clock",
        "clock_data",
        "clock_panel",
        "clock_panel_data",
        "structural",
        "blip",
        "ipsi",
        "ltmle",
        "sdr",
    ],
)
def test_learner_calls_and_results(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly import _cost_check

    check = _cost_check.check
    extra = []

    def spy(*args, **kwargs):
        before = len(_Hook.calls)
        record = check(*args, **kwargs)
        extra.extend(_Hook.calls[before:])
        return record

    monkeypatch.setattr(_cost_check, "check", spy)

    def run() -> Any:
        _Hook.calls.clear()
        with warnings.catch_warnings(record=True) as emitted:
            warnings.simplefilter("always")
            result = _fit(name)
        assert any(event[0] == "fit" for event in _Hook.calls)
        return (
            pd.concat([part.to_frame() for part in result.values()])
            if name == "levels"
            else result.to_frame(),
            list(_Hook.calls),
            [(w.category, str(w.message)) for w in emitted],
            getattr(result, "fit_warnings", ()),
            random.getstate(),
            np.random.get_state(),  # noqa: NPY002
        )

    with monkeypatch.context() as patch:
        patch.setattr(_cost, "COSTS", {})
        plain = run()
    checked = run()
    assert not extra
    assert plain[1:5] == checked[1:5]
    np.testing.assert_equal(plain[5], checked[5])
    pd.testing.assert_frame_equal(plain[0], checked[0], check_exact=True)


@pytest.mark.parametrize("route", ["density", "rule", "weight", "design", "ltmle", "sdr", "blip"])
def test_stateful_declarations(route: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.interventions import Rule, Stochastic
    from cleverly.longitudinal import DynamicRegimen
    from cleverly.msm import MSM
    from tests.unit.test_msm_deferred_arrays import _frame

    def run() -> Any:
        calls = []

        def assignment(frame: Any) -> Any:
            w = np.asarray(frame["W1"], dtype=float)
            calls.append(_signature(w))
            if route == "density":
                p = 0.4 + 0.01 * (len(calls) % 10)
                return np.tile([1 - p, p], (len(w), 1))
            return (w > 0.01 * len(calls)).astype(int)

        def working(dose: Any, frame: Any) -> Any:
            w = np.asarray(frame["W1"], dtype=float)
            calls.append(_signature(dose, w))
            if route in ("weight", "blip"):
                return 1 + 0.01 * len(calls) * abs(w)
            return np.column_stack(
                [np.ones(len(w)), np.broadcast_to(dose, w.shape), w * (1 + 0.01 * len(calls))]
            )

        settings: dict[str, Any] = {
            "treatment_learner": logistic_regression(),
            "random_state": 0,
            "n_folds": 5,
        }
        if route in ("ltmle", "sdr", "blip"):
            panel, _ = make_longitudinal(n=300, seed=2, censoring=False)
            rule = DynamicRegimen("rule", (1, assignment), rule_kind="known")
            settings.update(
                outcome_learner=logistic_regression(), pseudo_learner=LinearRegression()
            )
            if route == "blip":
                estimator: Any = BlipProjection(
                    features={2: ["L2"]}, weights=working, weights_kind="known", **settings
                )
            else:
                estimator = (LTMLE if route == "ltmle" else SDR)(
                    {"rule": rule, "never": 0}, **settings
                )
            result = estimator.fit(
                panel,
                outcome="Y",
                treatment=["A1", "A2"],
                baseline=["W1", "W2"],
                time_varying=[[], ["L2"]],
            )
        else:
            settings.update(outcome_learner=LinearRegression(), q_bounds=point.BOUNDS)
            if route in ("weight", "design"):
                model = (
                    MSM.linear(doses=(-1.0, 1.0), weights=working, weights_kind="known")
                    if route == "weight"
                    else MSM(
                        design=working,
                        design_kind="known",
                        terms=("one", "dose", "W1"),
                        doses=(-1.0, 1.0),
                    )
                )
                result = (
                    TMLE(msm=model, **settings)
                    .fit(
                        _frame(),
                        outcome="Y",
                        treatment="A",
                        treatment_kind="continuous",
                        covariates=["W0", "W1", "W2"],
                    )
                    .single()
                )
            else:
                policy = (
                    Rule(assignment, "rule", rule_kind="known")
                    if route == "rule"
                    else Stochastic(assignment, "density", density_kind="known")
                )
                result = (
                    TMLE(interventions=[policy], **settings)
                    .fit(point._linear_frame(), **point.COLUMNS)
                    .single()
                )
        assert calls
        return calls, result.to_frame(), result.fit_warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with monkeypatch.context() as patch:
            patch.setattr(_cost, "COSTS", {})
            plain = run()
        before = [(w.category, str(w.message)) for w in caught]
        caught.clear()
        checked = run()
        assert before == [(w.category, str(w.message)) for w in caught]
    assert plain[0] == checked[0]
    assert plain[2] == checked[2]
    pd.testing.assert_frame_equal(plain[1], checked[1], check_exact=True)


def test_preview_and_fit_read_the_same_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly import _planned_fits
    from cleverly.estimators import _memory

    counts = []
    predict = _memory.predict

    def spy(value: Any) -> Any:
        counts.append(value)
        return predict(value)

    monkeypatch.setattr(_memory, "predict", spy)
    monkeypatch.setattr(_planned_fits, "_TAKES_CV", {})
    TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=logistic_regression(),
        random_state=0,
        n_folds=5,
        q_bounds=point.BOUNDS,
    ).fit(point._linear_frame(), **point.COLUMNS)
    preview, fit = counts
    assert preview == fit
    assert not _planned_fits._TAKES_CV


def test_preview_and_fit_read_the_same_riesz_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.bases import Linear
    from cleverly.riesz import DirectRiesz
    from cleverly.riesz import _memory as memory
    from tests.unit.test_riesz_memory_guard import _point

    counts = []
    phase = memory.largest_phase

    def spy(stage: Any, dictionaries: Any) -> float:
        counts.append(stage)
        return phase(stage, dictionaries)

    monkeypatch.setattr(memory, "largest_phase", spy)
    method = cleverly.RieszTMLEMethod(
        representer=DirectRiesz(dictionary=Linear(["x0", "x1", "x2"]), penalty=0.01)
    ).with_overrides(
        outcome_learner=logistic_regression(),
        random_state=0,
        n_folds=5,
        max_memory_bytes=200_000_000,
    )
    _point(300).estimate(method)
    preview, fit = counts
    assert preview == fit


def test_storage_only() -> None:
    from dataclasses import dataclass, field
    from types import MappingProxyType

    from cleverly._cost_check import _safe_inputs, cost_checked

    calls = []

    class Meta(type):
        def __eq__(self, other):
            calls.append("comparison")
            return False

    class Unknown(metaclass=Meta):
        pass

    class Lazy(dict):
        def items(self):
            calls.append("items")
            return super().items()

    @dataclass
    class Missing:
        __module__ = "cleverly.data"
        value: int = field(init=False)

    class Deferred(Missing):
        __module__ = "cleverly.data"
        value = property(lambda self: calls.append("property"))

    deep: Any = []
    for _ in range(2000):
        deep = [deep]
    cycle = []
    cycle.append(cycle)
    for item in (
        MappingProxyType(Lazy()),
        Unknown(),
        Deferred(),
        Missing(),
        deep,
        cycle,
        np.array([object()], dtype=object),
        pd.DataFrame({"x": [object()]}),
    ):
        assert not _safe_inputs(item)
    stream = iter([1])
    identity = cost_checked()(lambda engine, data: data)
    assert identity(TMLE(treatment_learner=logistic_regression()), stream) is stream
    assert not calls


def test_preview_fault_is_local(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def broken(self, *args, **kwargs):
        self.preview_only = True
        seen.append(True)
        raise RuntimeError("preview")

    monkeypatch.setattr(TMLE, "_planned_fits", broken)
    result = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=logistic_regression(),
        n_folds=5,
        random_state=0,
        q_bounds=point.BOUNDS,
    ).fit(point._linear_frame(), **point.COLUMNS)
    assert seen
    assert not hasattr(result.single().estimator, "preview_only")


def test_frame_metadata_is_not_copied_by_preview() -> None:
    from cleverly._cost_check import _safe_inputs

    frame = point._linear_frame()
    frame.attrs["hook"] = _Hook()
    assert not _safe_inputs(frame)


def test_one_pass_columns() -> None:
    from cleverly._cost_check import marked

    engine = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=logistic_regression(),
        random_state=0,
        n_folds=5,
        q_bounds=point.BOUNDS,
    )
    columns = dict(point.COLUMNS, covariates=iter(point.COVARIATES))
    with marked():
        plain = engine.fit(point._linear_frame(), **columns)
    checked = engine.fit(point._linear_frame(), **point.COLUMNS)
    pd.testing.assert_frame_equal(plain.to_frame(), checked.to_frame(), check_exact=True)


def _string_frames() -> dict[str, Any]:
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0], "s": ["x", "y", "z"]})
    frames: dict[str, Any] = {
        "strings": frame,
        "filtered": frame[frame["a"] > 1],
        "categorical": frame.astype({"s": "category"}),
        "object": frame.astype({"s": object}),
        "nullable": frame.astype({"a": "Float64", "s": "string"}),
        "dates": frame.assign(d=pd.date_range("2020", periods=3)),
        "string index": frame.set_index("s"),
    }
    return frames


@pytest.mark.parametrize("name", sorted(_string_frames()))
def test_plain_frames_keep_the_preview(name: str) -> None:
    from cleverly._cost_check import _safe_inputs

    assert _safe_inputs(_string_frames()[name])


def test_a_polars_frame_keeps_the_preview_unless_it_holds_objects() -> None:
    from cleverly._cost_check import _safe_inputs

    pl = pytest.importorskip("polars")
    assert _safe_inputs(pl.DataFrame({"a": [1.0, None], "s": ["x", "y"], "b": [True, False]}))
    held = pl.Series([object()], dtype=pl.Object)
    assert not _safe_inputs(pl.DataFrame({"a": held}))


def test_user_objects_inside_a_frame_stop_the_preview() -> None:
    from cleverly._cost_check import _safe_inputs

    frame = pd.DataFrame({"a": [1.0]})
    assert not _safe_inputs(pd.DataFrame({"a": pd.Categorical([object()])}))
    assert not _safe_inputs(frame.set_index(pd.Index([object()])))

    class Text(str):
        __slots__ = ()

    cells = np.empty(1, dtype=object)
    cells[0] = Text("x")
    assert not _safe_inputs(cells)
