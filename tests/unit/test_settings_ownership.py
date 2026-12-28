"""A result owns its settings: no change to a learner, a setting or the question reaches it (X346).

A result used to keep the caller's own estimator or learners, so ``learner.set_params`` after
a fit changed what the result said of the fit and what every refit gave, and an edited regimen
changed the next estimate of the same effect. Each fit now runs on a copy of its estimator,
and ``estimate`` copies the declared question with it (``cleverly.learners._settled``).
"""

from __future__ import annotations

import contextvars
import functools
import sys
import warnings
from array import array
from collections import OrderedDict, defaultdict, deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cleverly.learners._settled as settled_module
import cleverly.study as study_module
import cleverly.survival.cox as cox_module
from cleverly import (
    ATE,
    CausalStudy,
    LearnedRuleValue,
    LongitudinalTreatment,
    ModifiedTreatmentPolicy,
    PointTreatment,
    RegimeMean,
    TMLEMethod,
)
from cleverly.datasets import make_linear_ate, make_longitudinal, make_shift_dose
from cleverly.estimators import TMLE
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, MethodConfigurationError
from cleverly.interventions import Incremental, LearnedRule, Shift, SupportBoundary
from cleverly.learners._settled import already_settled, own_copy, settled
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import IPSI, LTMLE
from cleverly.sensitivity import ConfounderStrengthGrid, simulated_confounding
from cleverly.survival import ContinuousSurvivalTMLE
from cleverly.survival.cox import CoxHazard
from cleverly.survival.data import ContinuousSurvivalData
from cleverly.validation import refute
from tests.unit import _capability_sweep_support as sweep
from tests.unit import _learned_rule_support as rules
from tests.unit._capability_sweep_support import KINDS, sweep_arguments
from tests.unit._settings_ownership_support import (
    HandedIn,
    fit_entries,
    share_as_before,
    walk,
)

# --------------------------------------------------------------------------- the sweep

#: One kind per result class whose result keeps a setting of the caller's under the mutation.
CONTROLS = {
    "TMLEResult": "ordinary",
    "LongitudinalResult": "replicate_ltmle_refit",
    "ContinuousSurvivalResult": "continuous_survival",
    "AdaptiveTMLEResult": "atmle",
    "ContinuousLongitudinalResult": "continuous_longitudinal",
    "EffectCurveResult": "curve_projection_crr",
    "BlipProjectionResult": "blip_projection",
    "DoseResponseResult": "dose_response_study",
    "MediationResult": "mediation_interventional",
    "ExposureRankingResult": "exposure_ranking",
    "RieszResult": "riesz:direct-rr",
    "StructuralNestedMeanResult": "snmm",
}


def _clear_test_caches() -> None:
    """Empty the ``functools`` caches of the test modules, which keep fits between tests."""
    for name, module in list(sys.modules.items()):
        if name.startswith("tests."):
            for value in list(vars(module).values()):
                if isinstance(value, functools._lru_cache_wrapper):
                    value.cache_clear()


def _shared(kind: str, *, mutate: bool = False) -> tuple[Any, dict[str, str]]:
    """Fit ``kind``, and return its result with what it shares with the caller."""
    given = HandedIn()
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # The sweep's own cache of whole kinds is large, so it is passed by and kept.
        patch.setattr(sweep, "_fitted", sweep._fitted.__wrapped__)
        if mutate:
            share_as_before(patch)
        given.watch(patch)
        result = KINDS[kind].fit()
        if not given.objects:  # another test cached this fit, so it handed nothing in
            _clear_test_caches()
            result = KINDS[kind].fit()
    assert given.objects  # the witness: the fit was handed something it could share
    return result, given.reached_from(result)


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_result_shares_nothing_the_caller_can_change(kind: str) -> None:
    result, shared = _shared(kind)
    assert shared == {}
    assert type(result).__name__ in CONTROLS


@pytest.mark.parametrize(("name", "kind"), list(CONTROLS.items()))
def test_the_sweep_sees_a_fit_that_keeps_the_callers_settings(name: str, kind: str) -> None:
    """The control: without the copy, each class of result reaches an object of the caller's."""
    result, shared = _shared(kind, mutate=True)
    assert type(result).__name__ == name
    assert shared


@pytest.mark.parametrize(
    ("owner", "name"), fit_entries(), ids=[f"{o.__name__}.{n}" for o, n in fit_entries()]
)
def test_every_fit_entry_copies_its_estimator(
    owner: type, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new engine cannot forget the copy: each entry makes it first, or calls ``fit``."""

    class Copied(Exception):
        pass

    def stop(estimator: Any, memo: Any) -> Any:
        raise Copied

    monkeypatch.setattr(settled_module, "settled", stop)
    outermost = vars(owner)[name].__code__.co_qualname
    if name == "refit" and not outermost.startswith("fits_a_copy."):
        # The refits that pass through ``fit``, and the one that refuses.
        called = _called_names(vars(owner)[name])
        assert "fit" in called or "replay_refusal" in called
        return
    # Outermost, so the cost check, the kept learners and the fit see one object.
    assert outermost.startswith("fits_a_copy.")
    with pytest.raises(Copied):
        vars(owner)[name](object.__new__(owner), None)


def _called_names(function: Any) -> set[str]:
    while hasattr(function, "__wrapped__"):
        function = function.__wrapped__
    return set(function.__code__.co_names)


# ------------------------------------------------------------------- what a user sees

W = ("W1", "W2", "W3", "W4")
FRAME, _ = make_linear_ate(n=300, seed=3)
ROLES = {"outcome": "Y", "treatment": "A", "covariates": list(W)}
POINT = PointTreatment(outcome="Y", treatment="A", adjustment=W)
PANEL, _ = make_longitudinal(n=300, seed=12)
NODES: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}


def _point_settings(**changed: Any) -> dict[str, Any]:
    return {
        "outcome_learner": Ridge(),
        "treatment_learner": LogisticRegression(),
        "cross_fit": False,
        "q_bounds": (-40.0, 40.0),
        "random_state": 0,
    } | changed


def _panel_settings(**changed: Any) -> dict[str, Any]:
    return {
        "outcome_learner": LogisticRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "censoring_learner": LogisticRegression(),
        "random_state": 5,
        "n_folds": 2,
        "simultaneous": False,
    } | changed


def _point_fit(**changed: Any) -> tuple[TMLE, Any]:
    estimator = TMLE(estimands=("ate",), **_point_settings(**changed))
    return estimator, estimator.fit(FRAME, **ROLES).single()


def _numbers(result: Any) -> dict[Any, float]:
    return {key: float(value.psi) for key, value in result.estimates.items()}


def _refitted(result: Any) -> dict[Any, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        seed = result.estimator.random_state
        return _numbers(result.estimator.refit(result.data, random_state=seed))


def _longitudinal_fit(**changed: Any) -> Any:
    regimens = {"always": [1, 1], "never": [0, 0]}
    return LTMLE(regimens, **_panel_settings(**changed)).fit(PANEL, **NODES)


def _survival_data() -> ContinuousSurvivalData:
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"W": rng.normal(size=300), "A": rng.integers(0, 2, 300)})
    frame["time"] = np.ceil(rng.exponential(np.exp(-0.5 * frame["W"])) * 20) / 20
    frame["event"] = rng.choice([0, 1, 2], size=300, p=[0.2, 0.5, 0.3])
    return ContinuousSurvivalData.from_frame(
        frame, time="time", event="event", treatment="A", baseline=["W"]
    )


def _survival_estimator(library: list[Any]) -> ContinuousSurvivalTMLE:
    return ContinuousSurvivalTMLE(
        [0.5, 1.0],
        hazard_library=library,
        censoring_library=[CoxHazard("main")],
        cross_fit=False,
        random_state=0,
    )


@dataclass(frozen=True)
class OwnMethod(TMLEMethod):
    """A user's subclass of the library's method."""


class Delegating:
    """A user's class that implements the method protocol and derives from nothing."""

    name = "tmle"

    def __init__(self, inner: TMLEMethod) -> None:
        self.inner = inner

    def with_overrides(self, **overrides: Any) -> Delegating:
        return Delegating(self.inner.with_overrides(**overrides))

    def estimator_kwargs(self, **settings: Any) -> Any:
        return self.inner.estimator_kwargs(**settings)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)


def _by_method(method: Any) -> tuple[Any, Any]:
    learner = Ridge()
    declared = method.with_overrides(**_point_settings(outcome_learner=learner))
    result = CausalStudy(FRAME, design=POINT).identify(ATE()).estimate(declared)
    return result, lambda: learner.set_params(alpha=1e5)


def _point_case() -> tuple[Any, Any]:
    estimator, result = _point_fit(outcome_learner=RandomForestRegressor(5, random_state=1))

    def change() -> None:
        estimator.outcome_learner = LinearRegression()
        estimator.cross_fit = True
        estimator.g_bounds = (0.4, 0.6)

    return result, change


def _in_place_case() -> tuple[Any, Any]:
    learner = Ridge()
    return _point_fit(outcome_learner=learner)[1], lambda: learner.set_params(alpha=1e5)


def _longitudinal_case() -> tuple[Any, Any]:
    learner = LogisticRegression()
    return _longitudinal_fit(outcome_learner=learner), lambda: learner.set_params(C=1e-5)


def _fit_data_case() -> tuple[Any, Any]:
    learner = CoxHazard("main")
    result = _survival_estimator([learner]).fit_data(_survival_data())
    return result, lambda: setattr(learner, "terms", "treatment")


#: One kept result per route, and a later change by the caller that would move its refit.
CHANGED = {
    "settings replaced on a point estimator": _point_case,
    "point learner in place": _in_place_case,
    "longitudinal learner in place": _longitudinal_case,
    "hazard learner in place, after fit_data": _fit_data_case,
    "a user's subclass of a method": lambda: _by_method(OwnMethod()),
    "a user's own method class": lambda: _by_method(Delegating(TMLEMethod())),
}


@pytest.mark.parametrize("saved", [False, True], ids=["kept", "saved"])
@pytest.mark.parametrize("case", list(CHANGED))
def test_no_later_change_moves_a_refit(case: str, saved: bool) -> None:
    result, change = CHANGED[case]()
    if saved:
        result = loads(dumps(result))
    before = _refitted(result)
    change()
    assert _refitted(result) == before == _numbers(result)


@pytest.mark.parametrize("case", list(CHANGED))
def test_each_change_would_move_a_refit_that_shares(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: with the caller's objects shared, the same change moves the refit."""
    share_as_before(monkeypatch)
    monkeypatch.setattr(settled_module, "settled", lambda estimator, memo: estimator)
    result, change = CHANGED[case]()
    before = _refitted(result)
    change()
    assert _refitted(result) != before


def test_fold_labels_edited_after_a_refit_move_no_later_refit() -> None:
    labels = np.arange(len(FRAME)) % 2
    forest = RandomForestRegressor(5, random_state=0)
    _, first = _point_fit(outcome_learner=forest, cross_fit=True, n_folds=2)
    kept = first.estimator.refit(first.data, frozen_folds=[Folds(labels, 2)])
    before = _refitted(kept)
    data = _survival_data()
    survival = _survival_estimator([CoxHazard("main")])
    survival.cross_fit, survival.n_folds = True, 2
    codes = np.arange(data.n) % 2
    exact = survival.fit_data(data).estimator.refit(data, random_state=0, _frozen_folds=codes)
    exact_before = _refitted(exact)
    np.random.default_rng(4).shuffle(labels)
    np.random.default_rng(4).shuffle(codes)
    assert _refitted(kept) == before
    assert _refitted(exact) == exact_before


# ------------------------------------------------------------------ the declared question


def _regimens(kind: str) -> tuple[dict[str, Any], Any]:
    """Two regimens and an in-place edit of the first, by how its nodes are given."""
    make: Any = {
        "list": list,
        "array": np.array,
        "series": pd.Series,
        "read-only": np.array,
        "extension": pd.array,
        "buffer": lambda values: array("q", values),
    }[kind]
    always = make([1, 1])
    regimens = {"always": always, "never": make([0, 0])}
    target = always.view() if kind == "read-only" else always
    if kind == "read-only":
        always.flags.writeable = False

    def edit() -> None:
        if kind == "series":
            target.iloc[1] = 0
        else:
            target[1] = 0

    return regimens, edit


@pytest.mark.parametrize("kind", ["list", "array", "series", "read-only", "extension", "buffer"])
def test_an_edited_regimen_moves_no_estimate_and_no_refit(kind: str) -> None:
    regimens, edit = _regimens(kind)
    design = LongitudinalTreatment(**NODES)
    effect = CausalStudy(PANEL, design=design).identify(RegimeMean(regimens))
    first = effect.estimate(**_panel_settings())
    before = _numbers(first)
    edit()
    regimens["never"] = [0, 1]
    assert _numbers(effect.estimate(**_panel_settings())) == before
    again = _refitted(first)
    assert before == {key: again[key] for key in before}


def _rule_question(learner: Any) -> tuple[CausalStudy, Any, dict[str, Any]]:
    study = CausalStudy(
        rules.law_frame(n=403),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=rules.COVARIATES),
    )
    settings = {
        "outcome_learner": rules.outcome_learner(),
        "treatment_learner": rules.treatment_learner(),
        "n_folds": 5,
        "cv_evaluation": True,
        "simultaneous": False,
        "random_state": 0,
    }
    return study, LearnedRuleValue(LearnedRule(loss="blip", learner=learner)), settings


def test_the_learner_of_a_learned_rule_is_each_results_own() -> None:
    learner = RandomForestRegressor(10, min_samples_leaf=20, random_state=0)
    study, question, settings = _rule_question(learner)
    effect = study.identify(question)
    first = effect.estimate(**settings)
    learner.set_params(max_depth=1, min_samples_leaf=150)
    second = effect.estimate(**settings)
    assert _numbers(second) == _numbers(first)
    used = [result.estimator.learned_rule.learner for result in (first, second)]
    asked = [result.identified_effect.estimand for result in (first, second)]
    assert used[0] is not used[1]
    # One result holds one copy, whichever way it is reached: the later operations compare them.
    for result, own, estimand in zip((first, second), used, asked, strict=True):
        assert result.identified_effect.functional.interventions[0].learner is own
        assert estimand.name == question.name
        assert own.get_params()["min_samples_leaf"] == 20


def test_a_design_edited_after_the_study_is_built_leaves_the_study_alone() -> None:
    rng = np.random.default_rng(0)
    first = rng.binomial(1, 0.1, 100)
    frame = pd.DataFrame(
        {
            "W1": rng.normal(size=100),
            "A1": rng.integers(0, 2, 100),
            "E1": first,
            "A2": np.where(first == 1, np.nan, rng.integers(0, 2, 100)),
            "E2": np.where(first == 1, 1, rng.binomial(1, 0.3, 100)),
        }
    )
    outcomes = ["E1", "E2"]
    design = LongitudinalTreatment(
        outcome=outcomes, treatment=["A1", "A2"], baseline=["W1"], time_varying=[[], []]
    )
    study = CausalStudy(frame, design=design)
    outcomes.pop()
    assert list(study.design.outcome) == ["E1", "E2"]


# ------------------------------------------------------------- operations after the fit

GRID = ConfounderStrengthGrid(treatment=(0.0, 0.2), outcome=(0.0, 0.2))


def _rule_fit() -> Any:
    forest = RandomForestRegressor(10, min_samples_leaf=20, random_state=0)
    study, question, settings = _rule_question(forest)
    return study.identify(question).estimate(**settings)


def _tuned_fit() -> Any:
    frame, _ = make_shift_dose(n=240, seed=7)
    frame["Y"] = (frame["Y"] > frame["Y"].median()).astype(float)
    boosting = GradientBoostingRegressor(loss="quantile", alpha=0.9, n_estimators=10)
    cap = SupportBoundary(boosting.set_params(random_state=0), 0.9, features=("W1", "W2"))
    design = PointTreatment(
        outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"), treatment_kind="continuous"
    )
    question = ModifiedTreatmentPolicy([Shift(0.5, cap=cap, target="fold_average", name="tuned")])
    return (
        CausalStudy(frame, design=design)
        .identify(question)
        .estimate(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            n_folds=3,
            random_state=0,
            simultaneous=False,
        )
    )


def _operations(result: Any) -> list[str]:
    """What each operation answers on ``result``, and its simulated confounding cells."""
    arguments = sweep_arguments(result)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = result.assess(
            include_refits=True, include_retargets=True, arguments=arguments, random_state=0
        )
        alias = next(iter(result.estimates))
        cells = simulated_confounding(result, estimand=alias, grid=GRID, random_state=3).cells
    items = (*report.validation.items, *report.diagnostics.items, *report.sensitivity.items)
    answers = [f"{item.name}: {item.status} {item.detail}" for item in items]
    return [*answers, str(report), *map(repr, cells)]


@pytest.mark.parametrize("fit", [_rule_fit, _tuned_fit])
def test_an_operation_on_a_question_that_holds_a_learner_answers_as_before(fit: Any) -> None:
    """Some operations refuse a fit whose estimator and declared question differ."""
    result = fit()
    answers = _operations(result)
    with pytest.MonkeyPatch.context() as patch:
        share_as_before(patch)
        assert answers == _operations(fit())
    assert _operations(loads(dumps(fit()))) == answers


def test_a_second_copy_inside_the_fit_would_refuse_the_simulated_confounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: ``estimate`` must hand its copies on to the fit."""
    monkeypatch.setattr(study_module, "already_settled", lambda memo: nullcontext())
    result = _rule_fit()
    with pytest.raises(CapabilityError):
        simulated_confounding(
            result, estimand=next(iter(result.estimates)), grid=GRID, random_state=3
        )


def test_refute_reports_the_same_with_one_copy_as_with_one_per_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = RandomForestRegressor(5, random_state=np.random.RandomState(4))
    _, result = _point_fit(outcome_learner=learner)
    copies: list[Any] = []
    clone = cox_module._clone
    monkeypatch.setattr(cox_module, "_clone", lambda value: copies.append(value) or clone(value))

    def report() -> tuple[Any, int]:
        copies.clear()
        answer = refute(result, estimand="ate", n_replicates=3, random_state=2)
        return answer.tests, len(copies)

    shared, once = report()
    monkeypatch.setattr(settled_module, "already_settled", lambda memo: nullcontext())
    each, many = report()
    assert [len(test.values) for test in shared] == [3, 3, 3]
    assert shared == each  # every field: the draws, their errors, seeds and failures
    assert once == 2  # the outcome and the treatment learner
    assert many > once


def test_a_loop_keeps_no_fold_labels_of_its_refits() -> None:
    """A refit reads the shared copies and adds nothing to them."""
    result = _longitudinal_fit()
    folds = [Folds(np.arange(len(PANEL)) % 2, 2)]
    memo: dict[int, Any] = {}
    settled(result.estimator, memo)
    held = len(memo)
    with already_settled(memo):
        result.estimator.refit(result.data, random_state=1, frozen_folds=folds)
    assert len(memo) == held


# ------------------------------------------------------------------------- the copy

Pair = namedtuple("Pair", "first second")


def test_a_fit_leaves_the_callers_estimator_alone_and_keeps_shared_roles_shared() -> None:
    forest = RandomForestClassifier(5, min_samples_leaf=20, random_state=0)
    estimator = TMLE(
        estimands=("ate",),
        **_point_settings(treatment_learner=forest, missingness_learner=forest),
    )
    before = dict(vars(estimator))
    result = estimator.fit(FRAME, **ROLES).single()
    assert vars(estimator).keys() == before.keys()
    assert all(vars(estimator)[name] is value for name, value in before.items())
    assert result.estimator.treatment_learner is result.estimator.missingness_learner
    assert result.estimator.treatment_learner is not forest


def test_a_random_state_that_the_caller_draws_from_later_moves_no_refit() -> None:
    state = np.random.RandomState(7)
    _, result = _point_fit(outcome_learner=RandomForestRegressor(5, random_state=state))
    state.rand(100)
    assert _refitted(result) == _numbers(result)


class ByName(BaseEstimator, RegressorMixin):
    """The average of a dict of learners."""

    def __init__(self, members: Any) -> None:
        self.members = members

    def fit(self, X: Any, y: Any) -> ByName:
        self.fitted_ = [clone(member).fit(X, y) for member in self.members.values()]
        return self

    def predict(self, X: Any) -> Any:
        return np.mean([member.predict(X) for member in self.fitted_], axis=0)


class Prefitted(BaseEstimator, RegressorMixin):
    """A user's wrapper that answers ``clone`` with itself, by scikit-learn's own hook."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def __sklearn_clone__(self) -> Prefitted:
        return self

    def fit(self, X: Any, y: Any) -> Prefitted:
        return self

    def predict(self, X: Any) -> Any:
        return self.model.predict(X)


@pytest.mark.parametrize(
    "wrap",
    [
        FrozenEstimator,
        lambda model: make_pipeline(StandardScaler(), FrozenEstimator(model)),
        lambda model: ByName({"prior": FrozenEstimator(model), "ridge": Ridge()}),
        Prefitted,
    ],
    ids=["frozen", "in a pipeline", "in a dict", "a user's prefitted learner"],
)
def test_a_prefitted_model_fitted_again_moves_no_refit(wrap: Any) -> None:
    design = np.column_stack([FRAME["A"], FRAME[list(W)]])
    model = LinearRegression().fit(design, FRAME["Y"])
    _, result = _point_fit(outcome_learner=wrap(model))
    model.fit(design[:60], 2 * FRAME["Y"][:60])
    assert _refitted(result) == _numbers(result)


def test_a_prefitted_model_that_cannot_be_copied_is_the_only_part_shared() -> None:
    design = np.column_stack([FRAME["A"], FRAME[list(W)]])
    model = LinearRegression().fit(design, FRAME["Y"])
    model.lock_ = Lock()
    ridge = Ridge()
    learner = ByName({"prior": FrozenEstimator(model), "ridge": ridge})
    _, result = _point_fit(outcome_learner=learner)
    ridge.set_params(alpha=1e5)
    assert _refitted(result) == _numbers(result)
    kept = result.estimator.outcome_learner.members
    assert kept["ridge"] is not ridge
    assert kept["prior"] is learner.members["prior"]


def _learners_in(value: Any) -> list[Any]:
    return [item for _, item in walk(value).values() if isinstance(item, Ridge)]


@pytest.mark.parametrize(
    "hold",
    [
        lambda ridge: OrderedDict(a=ridge, b=1),
        lambda ridge: defaultdict(list, a=[ridge]),
        lambda ridge: MappingProxyType({"a": ridge}),
        lambda ridge: Pair(1, ridge),
        lambda ridge: ("a", [ridge]),
        lambda ridge: deque([ridge], maxlen=3),
        lambda ridge: {ridge},
        lambda ridge: frozenset({ridge}),
        lambda ridge: LearnedRule(loss="blip", learner=ridge),
    ],
)
def test_a_collection_is_copied_by_its_kind_with_the_learner_in_it(hold: Any) -> None:
    ridge = Ridge(alpha=3.0)
    value = hold(ridge)
    copied = own_copy(value, {})
    assert type(copied) is type(value)
    (inner,) = _learners_in(copied)
    assert inner is not ridge
    assert inner.alpha == 3.0
    assert _learners_in(value) == [ridge]
    if isinstance(value, defaultdict):
        assert copied.default_factory is list
    if isinstance(value, deque):
        assert copied.maxlen == 3


def test_a_list_that_holds_itself_is_copied_once() -> None:
    value: list[Any] = [Ridge()]
    value.append(value)
    copied = own_copy(value, {})
    assert copied is not value
    assert copied[1] is copied
    assert copied[0] is not value[0]


@dataclass(frozen=True)
class SelfReferring(TMLEMethod):
    """A settings object that can hold itself."""

    me: Any = None


def test_a_settings_object_that_holds_itself_is_copied_once() -> None:
    value = SelfReferring()
    object.__setattr__(value, "me", value)
    copied = own_copy(value, {})
    assert copied is not value
    assert copied.me is copied


class TwoArguments(tuple):
    """A tuple whose class cannot rebuild it from its items."""

    def __new__(cls, first: Any, second: Any) -> TwoArguments:
        return super().__new__(cls, (first, second))


def test_a_collection_that_cannot_be_rebuilt_is_kept() -> None:
    value = TwoArguments([1], 2)
    assert own_copy(value, {}) is value


def test_the_items_of_an_object_array_are_copied() -> None:
    ridge = Ridge()
    value = np.array([ridge, "a"], dtype=object)
    copied = own_copy(value, {})
    assert copied[0] is not ridge
    assert copied[1] == "a"
    assert value[0] is ridge
    assert not copied.flags.writeable


def test_a_value_with_nothing_to_change_is_returned_whole() -> None:
    labels = tuple(range(1000))
    for value in (None, 1.5, "a", labels, frozenset({"a"}), LearnedRule()):
        assert own_copy(value, {}) is value


def test_copying_twice_under_one_memo_changes_nothing() -> None:
    memo: dict[int, Any] = {}
    value = {"a": Ridge(), "b": np.arange(3), "c": pd.Series([1, 2])}
    once = own_copy(value, memo)
    assert own_copy(once, memo) is once
    assert own_copy(value, memo) is once


@pytest.mark.parametrize(
    "make",
    [
        lambda values: pd.Series(values, name="r", copy=False),
        lambda values: pl.Series("r", values),
        lambda values: pa.chunked_array([pa.array(values)]),
        lambda values: pd.DataFrame({"r": values}, copy=False),
        lambda values: pl.DataFrame({"r": values}),
        lambda values: pa.table({"r": values}),
    ],
    ids=["pandas", "polars", "arrow", "pandas-frame", "polars-frame", "arrow-frame"],
)
def test_a_series_or_a_frame_is_copied_in_its_own_backend(make: Any) -> None:
    values = np.arange(4.0)
    given = make(values)
    copied = own_copy(given, {})
    assert type(copied) is type(given)
    values[:] = 9.0
    if isinstance(given, (pd.Series, pd.DataFrame)):
        given.iloc[:] = 9.0
    held = copied["r"] if hasattr(copied, "columns") else copied
    assert np.asarray(held).tolist() == [0.0, 1.0, 2.0, 3.0]
    assert getattr(held, "name", "r") == "r"


class _Uncloneable(BaseEstimator, RegressorMixin):
    """Its constructor refuses the value that the caller stored on it afterwards."""

    def __init__(self, alpha: Any = 1.0) -> None:
        if isinstance(alpha, str):
            raise ValueError("alpha must be a number")
        self.alpha = alpha

    def fit(self, X: Any, y: Any) -> _Uncloneable:
        return self

    def predict(self, X: Any) -> Any:
        return np.zeros(len(X))


class _NoParams:
    """A learner without ``get_params``."""

    def fit(self, X: Any, y: Any) -> _NoParams:
        return self

    def predict(self, X: Any) -> Any:
        return np.zeros(len(X))


def test_a_learner_that_cannot_be_cloned_is_refused_only_where_it_is_used() -> None:
    learner = _Uncloneable()
    learner.alpha = "one"
    _, unused = _point_fit(missingness_learner=learner)
    assert _numbers(unused) == _numbers(_point_fit()[1])
    with pytest.raises(MethodConfigurationError, match="_Uncloneable cannot be cloned"):
        _point_fit(outcome_learner=learner)


def test_a_learner_without_parameters_is_refused_as_before() -> None:
    learner = _NoParams()
    messages = []
    for shares in (False, True):
        with pytest.MonkeyPatch.context() as patch:
            if shares:
                share_as_before(patch)
            _point_fit(missingness_learner=learner)  # never used, so it has no effect
            with pytest.raises(MethodConfigurationError) as refused:
                _point_fit(outcome_learner=learner)
        messages.append(str(refused.value))
    assert messages[0] == messages[1]


def test_a_thread_reads_the_librarys_copy_or_makes_its_own() -> None:
    learner = Ridge()
    estimator = TMLE(estimands=("ate",), **_point_settings(outcome_learner=learner))
    memo: dict[int, Any] = {}
    held = settled(estimator, memo).outcome_learner

    def used() -> Any:
        return estimator.fit(FRAME, **ROLES).single().estimator.outcome_learner

    with already_settled(memo), ThreadPoolExecutor(1) as pool:
        plain = pool.submit(used).result()
        carried = pool.submit(contextvars.copy_context().run, used).result()
    assert carried is held
    assert plain is not held
    assert learner not in (plain, carried)


def test_fits_inside_a_fit_share_no_copy() -> None:
    """The copies handed to a fit are not those of the fits that one of its learners starts."""
    inner = Ridge()
    kept: list[Any] = []

    class Nested(LinearRegression):
        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
            kept.append(_point_fit(outcome_learner=inner)[1].estimator.outcome_learner)
            return super().fit(X, y, sample_weight)

    # ``inner`` is a setting of the outer fit too, so ``estimate`` hands its copy to that fit.
    settings = _point_settings(
        outcome_learner=Nested(), missingness_learner=inner, cross_fit=True, n_folds=2
    )
    CausalStudy(FRAME, design=POINT).identify(ATE()).estimate(**settings)
    assert len(kept) > 1
    assert len({id(item) for item in (inner, *kept)}) == len(kept) + 1


def test_refits_that_a_progress_callback_keeps_share_no_copy() -> None:
    _, result = _point_fit()
    kept: list[Any] = []

    def progress(record: Any) -> None:
        kept.append(result.estimator.refit(result.data).estimator.outcome_learner)

    refute(
        result,
        estimand="ate",
        tests=("placebo",),
        n_replicates=3,
        random_state=1,
        progress=progress,
    )
    assert len(kept) > 1
    assert len({id(item) for item in kept}) == len(kept)


def test_a_series_is_copied_without_its_metadata() -> None:
    given = pd.Series([1, 0], index=["a", "b"], name="r")
    given.attrs["lock"] = Lock()
    copied = own_copy(given, {})
    assert copied is not given
    pd.testing.assert_series_equal(copied, given, check_flags=False)


@pytest.mark.parametrize("family", ["point", "longitudinal"])
def test_the_bootstrap_of_a_fit_copies_each_learner_once(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Any] = []
    copy_learner = cox_module._clone
    monkeypatch.setattr(
        cox_module, "_clone", lambda value: made.append(value) or copy_learner(value)
    )
    forest = RandomForestRegressor(3, random_state=0)  # its refits run on the drawn rows
    if family == "point":
        _point_fit(outcome_learner=forest, n_bootstrap=3)
        assert len(made) == 2
    else:
        _longitudinal_fit(pseudo_learner=forest, n_bootstrap=3)
        assert len(made) == 4


def test_a_fit_that_calls_its_base_class_copies_once(monkeypatch: pytest.MonkeyPatch) -> None:
    made: list[Any] = []
    copy_settings = settled_module.settled

    def counted(estimator: Any, memo: Any) -> Any:
        made.append(estimator)
        return copy_settings(estimator, memo)

    monkeypatch.setattr(settled_module, "settled", counted)
    IPSI([Incremental(2.0)], **_panel_settings()).fit(PANEL, **NODES)
    assert len(made) == 1
