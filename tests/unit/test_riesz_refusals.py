"""T-REF and T-REF-ALL: the catalog of ``method="riesz_tmle"`` and every refusal it raises.

T-REF-ALL builds every estimand class exported from :mod:`cleverly.study` on each design of a
fixture table, and checks that the ``riesz_tmle`` record is the record of the catalog row the
case was written for. The expected records are pinned by their reason code, roadmap item and a
phrase of their condition, read from the plan rather than from the catalog, so a case that
lands on the wrong row fails. T-REF checks the refusals of the method object, the representers
and the contracts, each raised before any learner.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import (
    ATC,
    ATE,
    ATT,
    CausalStudy,
    ConditionalContrast,
    ControlledDirectEffect,
    CounterfactualMean,
    DoseResponseCurve,
    IncrementalEffect,
    IncrementalMean,
    IncrementalMediation,
    InterventionalMediation,
    LearnedRuleContrast,
    LearnedRuleValue,
    LongitudinalTreatment,
    MediatedTreatment,
    ModifiedTreatmentPolicy,
    ModifiedTreatmentPolicyEffect,
    MSMProjection,
    NaturalCourseMean,
    NaturalMediation,
    OddsRatio,
    OptimalRuleContrast,
    OptimalRuleValue,
    PointTreatment,
    PopulationAttributableFraction,
    PopulationAttributableRisk,
    RegimeContrast,
    RegimeMean,
    Repeated,
    RieszTargeting,
    RieszTMLEMethod,
    RiskRatio,
    SplitPlan,
    Targeting,
    TimeToEvent,
    TrialATE,
    TrialWithExternalData,
)
from cleverly._refusal import Refusal, RefusalReason
from cleverly.bases import Modifiers
from cleverly.datasets import make_longitudinal, make_longitudinal_repeated, make_point_survival
from cleverly.dose_response import DoseResponse
from cleverly.exceptions import CapabilityError, DataError, MethodConfigurationError
from cleverly.interventions import (
    DoseQuantile,
    FittedPolicy,
    Incremental,
    JointPolicy,
    ModifiedPolicy,
    Piece,
    Piecewise,
    Randomizer,
    Rule,
    Scale,
    Shift,
    Static,
    Stochastic,
    Support,
)
from cleverly.learners import random_partition
from cleverly.longitudinal import DynamicRegimen, LearnedRegimen, Separable
from cleverly.msm import MSM
from cleverly.riesz import (
    AnalyticRepresenter,
    DirectRiesz,
    Evaluation,
    FunctionalStage,
    NestedFunctional,
    ProvidedRepresenter,
    adapters,
)
from cleverly.riesz import _refusals as records
from cleverly.riesz.contracts import FunctionalStack
from cleverly.study import PointEstimand
from tests.discrete_law_point_survival import survival_law

INF = float("inf")

#: Each catalog id's record as the plan states it: reason code, roadmap item, and a phrase of
#: its condition. The shipping rows refuse with the R1 record until their adapter is built, and
#: a built row refuses a representer strategy it does not fit yet with the "strategy" record.
EXPECTED: dict[str, tuple[RefusalReason, str | None, str]] = {
    "trial": (RefusalReason.DIFFERENT_ESTIMAND, None, "a trial pooled with external data"),
    "R-X5": (RefusalReason.IMPLEMENTATION_GAP, "R2", "kernel-smoothed dose-response curve"),
    "continuous-survival": (
        RefusalReason.IMPLEMENTATION_GAP,
        "X6",
        "only the one-step TMLE has a continuous-time form",
    ),
    "effect-modification": (RefusalReason.API_REDIRECTION, None, "riesz_tmle"),
    "R-X2": (RefusalReason.IMPLEMENTATION_GAP, "R2", "controlled direct effect"),
    "R-G7": (RefusalReason.IMPLEMENTATION_GAP, "R2", "a rule learned from the data"),
    "R-X1": (RefusalReason.API_REDIRECTION, None, "depends on the treatment mechanism"),
    "R-G4": (RefusalReason.IMPLEMENTATION_GAP, "R2", "marginal structural model"),
    "R-X4": (RefusalReason.IMPLEMENTATION_GAP, "R2", "survival, competing-risk, horizon"),
    "R-G1": (RefusalReason.IMPLEMENTATION_GAP, "R2", "the ATT and ATC divide"),
    "R-G2": (RefusalReason.IMPLEMENTATION_GAP, "R2", "natural-course or attributable"),
    "R-G3": (RefusalReason.IMPLEMENTATION_GAP, "R2", "stochastic regime's representer"),
    "R-G5": (RefusalReason.IMPLEMENTATION_GAP, "R2", "a regime on a point treatment"),
    "R-G6": (RefusalReason.IMPLEMENTATION_GAP, "R2", "outside the Riesz engine's initial"),
    "R-G8": (RefusalReason.IMPLEMENTATION_GAP, "R2", "a treatment recorded on some rows"),
    "R-G0": (RefusalReason.IMPLEMENTATION_GAP, "R2", "the Riesz engine has no adapter for"),
    "pending": (RefusalReason.IMPLEMENTATION_GAP, "R2", "Riesz adapter of this catalog cell"),
    "strategy": (RefusalReason.IMPLEMENTATION_GAP, "R2", "representer of the Riesz engine"),
}

#: The shipping rows of plan section 1.2.
SHIPPING = frozenset(
    {"point-arm", "point-arm-mar", "point-mtp", "point-mtp-mar", "longitudinal-regimen"}
)

#: The classes :mod:`cleverly.study` exports that are not estimands.
NOT_ESTIMANDS = frozenset(
    {
        "BackdoorMeanContrast",
        "CausalResult",
        "CausalStudy",
        "Estimand",
        "ExplicitAdjustmentProvider",
        "IdentificationProvider",
        "IdentifiedEffect",
        "LongPanel",
        "LongitudinalTreatment",
        "MediatedTreatment",
        "ParameterKey",
        "PointTreatment",
        "TimeToEvent",
        "TrialWithExternalData",
    }
)


def _assert_record(refusal: Refusal | None, expected_id: str) -> None:
    reason, roadmap, phrase = EXPECTED[expected_id]
    assert refusal is not None, expected_id
    assert refusal.reason is reason, (expected_id, refusal)
    assert refusal.roadmap == roadmap, (expected_id, refusal)
    assert phrase in refusal.condition, (expected_id, refusal.condition)


# ------------------------------------------------------------------ the designs


@cache
def _point_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 300
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    a = (rng.uniform(size=n) < 0.5).astype(float)
    y = (rng.uniform(size=n) < 0.5).astype(float)
    observed = (rng.uniform(size=n) < 0.8).astype(float)
    recorded = (rng.uniform(size=n) < 0.8).astype(float)
    return pd.DataFrame(
        {
            "W1": w1,
            "W2": w2,
            "A": a,
            "A3": rng.integers(0, 3, size=n).astype(float),
            "D": rng.uniform(0, 4, size=n),
            "D2": rng.uniform(0, 4, size=n),
            "Y": y,
            "R": observed,
            "Ym": np.where(observed == 1, y, np.nan),
            "RA": recorded,
            "Am": np.where(recorded == 1, a, np.nan),
            "Z": (rng.uniform(size=n) < 0.5).astype(float),
            "S": rng.integers(0, 2, size=n).astype(float),
            "G": np.repeat(np.arange(n // 3), 3).astype(float),
        }
    )


def _point(**declaration: Any) -> CausalStudy:
    fields = {"outcome": "Y", "treatment": "A", "adjustment": ("W1", "W2")} | declaration
    return CausalStudy(_point_frame(), design=PointTreatment(**fields))


def _dose(**declaration: Any) -> CausalStudy:
    fields = {
        "treatment": "D",
        "treatment_kind": "continuous",
        "treatment_support": Support(0.0, 4.0),
    } | declaration
    return _point(**fields)


@cache
def _longitudinal() -> CausalStudy:
    frame = make_longitudinal(n=200, seed=33)[0]
    return CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1", "W2"),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
        ),
    )


@cache
def _continuous_longitudinal() -> CausalStudy:
    rng = np.random.default_rng(1)
    n = 200
    frame = pd.DataFrame(
        {
            "W": rng.normal(size=n),
            "A1": rng.uniform(0, 4, n),
            "A2": rng.uniform(0, 4, n),
            "Y": rng.normal(size=n),
        }
    )
    return CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W",),
            continuous_treatment=("A1", "A2"),
        ),
    )


@cache
def _separable() -> CausalStudy:
    law = survival_law(causes=2)
    frame = law.frame().sample(n=300, random_state=3).reset_index(drop=True)
    return CausalStudy(frame, design=LongitudinalTreatment(**law.fit_columns()))


@cache
def _repeated() -> CausalStudy:
    frame, _ = make_longitudinal_repeated(n=200, seed=7, backend="pandas")
    return CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome=Repeated(["Y1", "Y2", "Y3"]),
            treatment=["A1", "A2", "A3"],
            baseline=["W"],
            time_varying=[[], ["L2"], ["L3"]],
            censoring=["C1", "C2", "C3"],
        ),
    )


@cache
def _binned_survival() -> CausalStudy:
    frame = make_point_survival(n=200, seed=3, n_times=4)[0]
    return CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )


@cache
def _event_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-w)))
    t, c = rng.exponential(1, n), rng.exponential(5, n)
    return pd.DataFrame(
        {
            "time": np.minimum(t, c),
            "event": (t <= c).astype(int),
            "A": a,
            "W": w,
            "Y": rng.normal(size=n),
            "S": rng.binomial(1, 0.5, n),
        }
    )


def _continuous_survival() -> CausalStudy:
    return CausalStudy(
        _event_frame(),
        design=TimeToEvent(
            time="time", event="event", treatment="A", baseline=["W"], grid="continuous"
        ),
    )


def _trial() -> CausalStudy:
    return CausalStudy(
        _event_frame(),
        design=TrialWithExternalData(outcome="Y", treatment="A", adjustment=("W",), source="S"),
    )


# ------------------------------------------------------------------ the policies and regimes


def _mapped(lower: Any = -INF, upper: Any = INF) -> Piece:
    return Piece(lower, upper, lambda a, h: 0.9 * a, lambda b, h: b / 0.9, lambda b, h: 1 / 0.9)


def _pieces(*pieces: Piece) -> ModifiedPolicy:
    return ModifiedPolicy("pieces", pieces=pieces, policy_kind="known")


def _half(frame: Any) -> np.ndarray:
    return np.column_stack([np.full(len(frame), 0.5)] * 2)


POLICIES: dict[str, Callable[[], Any]] = {
    "shift uncapped": lambda: Shift(0.5, cap=None),
    "shift capped": lambda: Shift(0.5, cap=4.0),
    "scale uncapped": lambda: Scale(0.9, cap=None),
    "scale capped": lambda: Scale(1.1, cap=4.0),
    "piecewise": lambda: Piecewise(
        pieces=((-INF, 2.0, Shift(0.5, cap=None)), (2.0, INF, Shift(-0.5, cap=None)))
    ),
    "one mapped piece": lambda: _pieces(_mapped()),
    "identity and mapped": lambda: _pieces(Piece(-INF, 2.0), _mapped(2.0, INF)),
}

UNCATALOGUED: dict[str, Callable[[], Any]] = {
    "tuned cap": lambda: Shift(0.5, cap=DoseQuantile(0.9), target="population"),
    "to_atom": lambda: _pieces(Piece(-INF, 2.0), Piece(2.0, 3.0, to_atom=3.0), Piece(3.0, INF)),
    "randomizer": lambda: ModifiedPolicy(
        "random",
        pieces={"up": (_mapped(),), "stay": (Piece(-INF, INF),)},
        randomizer=Randomizer(("up", "stay"), (0.25, 0.75)),
        policy_kind="known",
    ),
}


# ------------------------------------------------------------------ the fixture table

Case = tuple[str, Callable[[], CausalStudy], Callable[[], Any], str]


def _mediated(confounder: bool = True) -> CausalStudy:
    """A mediated point treatment; the Riesz catalog has no mediation row (default deny)."""
    from tests.unit._capability_sweep_support import _mediation_frame

    return CausalStudy(
        _mediation_frame(confounder=confounder),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z" if confounder else None,
        ),
    )


def _cases() -> list[Case]:
    regimes = {"always": 1, "never": 0}
    cases: list[Case] = [
        ("bin ate", _point, ATE, "point-arm"),
        ("bin mean", _point, CounterfactualMean, "point-arm"),
        ("bin rr", _point, RiskRatio, "point-arm"),
        ("bin or", _point, OddsRatio, "point-arm"),
        ("bin att", _point, ATT, "R-G1"),
        ("bin atc", _point, ATC, "R-G1"),
        ("bin natural course", _point, NaturalCourseMean, "R-G2"),
        ("bin par", _point, PopulationAttributableRisk, "R-G2"),
        ("bin paf", _point, PopulationAttributableFraction, "R-G2"),
        ("bin static regimes", _point, lambda: RegimeMean((Static(1), Static(0))), "R-G5"),
        (
            "bin regime contrast",
            _point,
            lambda: RegimeContrast(
                (Static(1, name="one"), Static(0, name="zero")), reference="zero"
            ),
            "R-G5",
        ),
        (
            "bin rule",
            _point,
            lambda: RegimeMean(
                (Rule(lambda w: (w["W1"] > 0).astype(float), "pos", rule_kind="known"),)
            ),
            "R-G5",
        ),
        (
            "bin stochastic",
            _point,
            lambda: RegimeMean(
                (Static(1), Stochastic(_half, "half", density_kind="known")),
            ),
            "R-G3",
        ),
        ("bin learned value", _point, LearnedRuleValue, "R-G7"),
        ("bin optimal value", _point, OptimalRuleValue, "R-G7"),
        ("bin learned contrast", _point, lambda: LearnedRuleContrast(against=[Static(0)]), "R-G7"),
        ("bin optimal contrast", _point, lambda: OptimalRuleContrast(against=[Static(0)]), "R-G7"),
        ("bin incremental", _point, lambda: IncrementalMean([Incremental(2.0)]), "R-X1"),
        (
            "bin incremental effect",
            _point,
            lambda: IncrementalEffect([Incremental(2.0), Incremental(1.0)]),
            "R-X1",
        ),
        ("bin msm", _point, lambda: MSMProjection(MSM.linear()), "R-G4"),
        (
            "bin conditional contrast",
            _point,
            lambda: ConditionalContrast(Modifiers(["W1"], domains={"W1": (-3.0, 3.0)})),
            "effect-modification",
        ),
        ("cluster ate", lambda: _point(cluster="G"), ATE, "point-arm"),
        ("strata ate", lambda: _point(adjustment=("W1", "W2", "S"), strata=("S",)), ATE, "R-G0"),
        (
            "intermediate cde",
            lambda: _point(adjustment=("W1",), intermediate="Z"),
            lambda: ControlledDirectEffect(intermediate=0.0),
            "R-X2",
        ),
        ("categorical ate", lambda: _point(treatment="A3"), ATE, "point-arm"),
        ("categorical mean", lambda: _point(treatment="A3"), CounterfactualMean, "point-arm"),
        (
            "categorical label map",
            lambda: _point(treatment="A3"),
            lambda: ModifiedTreatmentPolicy(
                [ModifiedPolicy("up", apply=lambda a, h: np.minimum(a + 1, 2), policy_kind="known")]
            ),
            "R-G6",
        ),
        (
            "missing outcome ate",
            lambda: _point(outcome="Ym", missingness="R"),
            ATE,
            "point-arm-mar",
        ),
        (
            "recorded treatment ate",
            lambda: _point(treatment="Am", treatment_missingness="RA"),
            ATE,
            "R-G8",
        ),
        ("dose msm", _dose, lambda: MSMProjection(MSM.linear()), "R-G4"),
        (
            "dose curve",
            _dose,
            lambda: DoseResponseCurve(DoseResponse.spanning((1.0, 3.0), 3, fractions=(0.25,))),
            "R-X5",
        ),
        (
            "dose effect",
            _dose,
            lambda: ModifiedTreatmentPolicyEffect([Shift(0.5, cap=None), Shift(0.0, cap=None)]),
            "point-mtp",
        ),
        (
            "dose missing outcome",
            lambda: _dose(outcome="Ym", missingness="R"),
            lambda: ModifiedTreatmentPolicy([Shift(0.5, cap=None)]),
            "point-mtp-mar",
        ),
        (
            "dose atoms",
            lambda: _dose(dose_atoms=(0.0,)),
            lambda: ModifiedTreatmentPolicy([Shift(0.5, cap=None)]),
            "R-G0",
        ),
        (
            "vector joint policy",
            lambda: _point(treatment=("A", "D"), continuous_treatment=("D",)),
            lambda: ModifiedTreatmentPolicy(
                [JointPolicy("up", components={"D": Shift(0.5, cap=None)}, policy_kind="known")]
            ),
            "R-G6",
        ),
        ("long static", _longitudinal, lambda: RegimeMean(regimes), "longitudinal-regimen"),
        (
            "long contrast",
            _longitudinal,
            lambda: RegimeContrast(regimes, reference="never"),
            "longitudinal-regimen",
        ),
        (
            "long dynamic",
            _longitudinal,
            lambda: RegimeMean(
                {
                    "dyn": DynamicRegimen(
                        "dyn", (1, lambda h: (h["L2"] > 0).astype(float)), rule_kind="known"
                    ),
                    "never": 0,
                }
            ),
            "longitudinal-regimen",
        ),
        (
            "long stochastic node",
            _longitudinal,
            lambda: RegimeMean(
                {
                    "mix": DynamicRegimen(
                        "mix", (Stochastic(_half, "half", density_kind="known"), 1)
                    ),
                    "never": 0,
                }
            ),
            "R-G3",
        ),
        ("long learned", _longitudinal, lambda: RegimeMean({"learned": LearnedRegimen()}), "R-G7"),
        ("long horizons", _longitudinal, lambda: RegimeMean(regimes, horizons=(2,)), "R-X4"),
        (
            "long msm",
            _longitudinal,
            lambda: MSMProjection(MSM.linear(), regimens=regimes),
            "R-G4",
        ),
        ("long incremental", _longitudinal, lambda: IncrementalMean([Incremental(2.0)]), "R-X1"),
        (
            "long continuous policy",
            _continuous_longitudinal,
            lambda: RegimeMean({"up": DynamicRegimen("up", (Shift(0.5, cap=None),) * 2)}),
            "R-G6",
        ),
        (
            "long separable",
            _separable,
            lambda: RegimeMean(
                {"a0": 0, "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")}
            ),
            "R-X4",
        ),
        ("long repeated", _repeated, lambda: RegimeMean(regimes), "R-X4"),
        (
            "binned survival",
            _binned_survival,
            lambda: RegimeMean({"one": 1, "zero": 0}),
            "R-X4",
        ),
        (
            "continuous survival",
            _continuous_survival,
            lambda: RegimeMean({"a1": 1, "a0": 0}, horizons=(0.5,)),
            "continuous-survival",
        ),
        ("trial", _trial, lambda: TrialATE(population="trial"), "trial"),
        ("mediation interventional", _mediated, InterventionalMediation, "R-G0"),
        ("mediation natural", lambda: _mediated(confounder=False), NaturalMediation, "R-G0"),
        (
            "mediation incremental",
            _mediated,
            lambda: IncrementalMediation([Incremental(2.0)]),
            "R-G0",
        ),
    ]
    for label, policy in POLICIES.items():
        cases.append(
            (f"dose {label}", _dose, lambda p=policy: ModifiedTreatmentPolicy([p()]), "point-mtp")
        )
    for label, policy in UNCATALOGUED.items():
        cases.append(
            (f"dose {label}", _dose, lambda p=policy: ModifiedTreatmentPolicy([p()]), "R-G6")
        )
    return cases


CASES = _cases()


@cache
def _effect(label: str) -> Any:
    _, study, estimand, _ = next(case for case in CASES if case[0] == label)
    return study().identify(estimand())


def _riesz_record(effect: Any) -> Any:
    return {record.name: record for record in effect.available_methods()}["riesz_tmle"]


# ------------------------------------------------------------------ T-REF-ALL


@pytest.mark.parametrize(("label", "expected"), [(case[0], case[3]) for case in CASES])
def test_each_case_lands_on_its_catalog_row(label: str, expected: str) -> None:
    effect = _effect(label)
    row = adapters.catalog_row(effect)
    assert (None if row is None else row.id) == (None if expected == "R-G0" else expected)
    record = _riesz_record(effect)
    assert record == adapters.availability(effect)
    if expected in adapters.BUILT:
        assert record.available and record.refusal is None
        return
    assert not record.available
    _assert_record(record.refusal, "pending" if expected in SHIPPING else expected)


def test_the_built_rows_are_shipping_rows() -> None:
    assert adapters.BUILT <= SHIPPING
    assert adapters.BUILT == SHIPPING
    assert {"analytic", "direct"} == adapters.BUILT_STRATEGIES


def _provided(n: int) -> tuple[ProvidedRepresenter, SplitPlan]:
    plan = SplitPlan.from_folds([random_partition(n, 2, seed=0)])
    provided = ProvidedRepresenter(
        alpha=[np.ones(n)],
        alpha_star=[np.ones(n)],
        folds=plan,
        row_index=np.arange(n),
        provenance="out of fold",
    )
    return provided, plan


@pytest.mark.parametrize("label", ["bin ate", "dose effect"])
def test_a_built_row_refuses_a_strategy_it_does_not_fit_before_any_engine(
    label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MustNotConstruct:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("an engine was constructed")

    monkeypatch.setattr("cleverly.riesz.engine.RieszTMLE", MustNotConstruct)
    effect = _effect(label)
    provided, plan = _provided(effect._study.data.n)
    with pytest.raises(MethodConfigurationError) as raised:
        effect.estimate(method="riesz_tmle", representer=provided, split_plan=plan)
    _assert_record(raised.value.refusal, "strategy")
    assert "provided representer" in raised.value.refusal.condition
    for representer in (AnalyticRepresenter(), DirectRiesz()):
        method = RieszTMLEMethod(representer=representer)
        assert adapters.configuration_refusal(method, effect) is None


def test_the_engine_refuses_a_representer_it_does_not_build() -> None:
    """The engine's own record, for a caller that reaches it without the catalog."""
    from cleverly.riesz.engine import RieszTMLE

    provided, _ = _provided(4)
    with pytest.raises(CapabilityError) as raised:
        RieszTMLE(representer=provided)
    assert raised.value.refusal == records.strategy_pending_refusal("provided")
    for representer in (AnalyticRepresenter(), DirectRiesz()):
        assert RieszTMLE(representer=representer).representer is representer


@pytest.mark.parametrize(("label", "expected"), [(case[0], case[3]) for case in CASES])
def test_a_built_shipping_row_is_available_and_nothing_else_is(
    label: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adapters, "BUILT", SHIPPING)
    assert _riesz_record(_effect(label)).available is (expected in SHIPPING)


def test_the_table_covers_every_exported_estimand_and_every_row() -> None:
    exported = {
        name
        for name in cleverly.__all__
        if isinstance(getattr(cleverly, name), type)
        and getattr(cleverly, name).__module__ == "cleverly.study"
    }
    estimands = {cls.__name__ for cls in typing.get_args(PointEstimand)}
    assert exported - NOT_ESTIMANDS == estimands
    covered = {type(_effect(case[0]).estimand).__name__ for case in CASES}
    assert estimands <= covered, sorted(estimands - covered)
    hit = {case[3] for case in CASES}
    assert {row.id for row in adapters.CATALOG} | {adapters.DEFAULT_DENY} == hit
    assert {row.id for row in adapters.CATALOG if row.ships} == SHIPPING
    assert adapters.DEFAULT_DENY not in {row.id for row in adapters.CATALOG}


def test_a_functional_no_row_matches_is_refused_by_default() -> None:
    effect = _effect("bin ate")

    class NovelEstimand:
        pass

    novel = types.SimpleNamespace(
        estimand=NovelEstimand(),
        functional=dataclasses.replace(effect.functional, axis="novel"),
        _study=effect._study,
    )
    assert adapters.catalog_row(novel) is None
    record = adapters.availability(novel)
    assert not record.available
    _assert_record(record.refusal, "R-G0")
    assert "NovelEstimand" in record.refusal.condition


@pytest.mark.parametrize("row_id", sorted({case[3] for case in CASES} - SHIPPING - {"R-G0"}))
def test_dropping_a_refused_row_never_makes_its_cases_available(
    row_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every shipping predicate excludes what the refused rows refuse, on its own."""
    monkeypatch.setattr(adapters, "BUILT", SHIPPING)
    monkeypatch.setattr(
        adapters, "CATALOG", tuple(row for row in adapters.CATALOG if row.id != row_id)
    )
    for label, _, _, expected in CASES:
        if expected == row_id:
            assert not adapters.availability(_effect(label)).available, label


@pytest.mark.parametrize(
    ("label", "expected"),
    [("bin att", "R-G1"), ("long horizons", "R-X4"), ("long static", "pending")],
)
def test_estimate_refuses_before_any_engine(
    label: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MustNotConstruct:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("an engine was constructed")

    for engine in ("TMLE", "LTMLE"):
        monkeypatch.setattr(f"cleverly.study.{engine}", MustNotConstruct)
    if expected == "pending":
        # Every shipping row is built; an unbuilt one would refuse with the pending record.
        monkeypatch.setattr(adapters, "BUILT", adapters.BUILT - {"longitudinal-regimen"})
    effect = _effect(label)
    with pytest.raises(CapabilityError) as raised:
        effect.estimate(method="riesz_tmle")
    _assert_record(raised.value.refusal, expected)
    name = type(effect.estimand).__name__
    assert raised.value.refusal.condition.startswith(
        f"method 'riesz_tmle' cannot estimate {name}: "
    )
    with pytest.raises(CapabilityError):
        effect.estimate(method=RieszTMLEMethod())


# ------------------------------------------------------------------ T-REF: the study's design


def test_a_single_fold_longitudinal_fit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapters, "BUILT", SHIPPING)
    effect = _effect("long static")
    with pytest.raises(MethodConfigurationError) as raised:
        effect.estimate(method="riesz_tmle", representer=AnalyticRepresenter(), cross_fit=False)
    assert raised.value.refusal == records.R_L1
    analytic = RieszTMLEMethod(representer=AnalyticRepresenter())
    assert adapters.configuration_refusal(analytic, effect) is None


def test_a_weighted_submodel_beside_several_policies_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(adapters, "BUILT", SHIPPING)
    effect = _effect("dose effect")
    with pytest.raises(MethodConfigurationError) as raised:
        effect.estimate(method="riesz_tmle", submodel="weighted")
    assert raised.value.refusal == records.R_O4
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    weighted = RieszTMLEMethod(
        targeting=RieszTargeting(submodel="weighted"), representer=AnalyticRepresenter()
    )
    assert adapters.configuration_refusal(weighted, _effect("dose shift uncapped")) is None
    assert adapters.configuration_refusal(weighted, _effect("bin ate")) is None


# ------------------------------------------------------------------ T-REF: the method object


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        ({"n_bootstrap": 200}, records.R_O1),
        ({"cv_evaluation": True}, records.R_O2),
        ({"targeting_scheme": "fold"}, records.R_O2),
        ({"cross_fit": False}, records.R_D1),
        ({"treatment_learner": LogisticRegression()}, records.R_D3),
        ({"ratio": "classifier"}, records.R_D3),
    ],
)
def test_the_method_refuses_each_setting_without_an_implementation(
    overrides: dict[str, Any], refusal: Refusal
) -> None:
    with pytest.raises(MethodConfigurationError) as raised:
        RieszTMLEMethod().with_overrides(**overrides)
    assert raised.value.refusal == refusal


def test_the_mechanism_refusal_names_the_representer_that_ignores_it() -> None:
    plan = SplitPlan.from_folds([random_partition(4, 2, seed=0)])
    provided = ProvidedRepresenter(
        alpha=[[2.0, 0.0, 2.0, 0.0]],
        alpha_star=[[2.0, 2.0, 2.0, 2.0]],
        folds=plan,
        row_index=[0, 1, 2, 3],
        provenance="out of fold",
    )
    with pytest.raises(MethodConfigurationError) as raised:
        RieszTMLEMethod().with_overrides(
            representer=provided, split_plan=plan, treatment_learner=LogisticRegression()
        )
    assert raised.value.refusal == records.mechanism_learner_refusal("provided")
    assert "a provided representer" in raised.value.refusal.condition
    analytic = RieszTMLEMethod().with_overrides(
        representer=AnalyticRepresenter(), treatment_learner=LogisticRegression(), cross_fit=False
    )
    assert analytic.representer.kind == "analytic"


def test_provided_arrays_need_the_fit_to_declare_their_folds() -> None:
    plan = SplitPlan.from_folds([random_partition(4, 2, seed=0)])
    other = SplitPlan.from_folds([random_partition(4, 2, seed=5)])
    assert plan.assignments != other.assignments
    provided = ProvidedRepresenter(
        alpha=[[2.0, 0.0, 2.0, 0.0]],
        alpha_star=[[2.0, 2.0, 2.0, 2.0]],
        folds=plan,
        row_index=[0, 1, 2, 3],
        provenance="out of fold",
    )
    for split in (None, other):
        with pytest.raises(MethodConfigurationError) as raised:
            RieszTMLEMethod().with_overrides(representer=provided, split_plan=split)
        assert raised.value.refusal == records.R_O3
    method = RieszTMLEMethod().with_overrides(representer=provided, split_plan=plan)
    assert method.estimator_kwargs()["representer"] is provided


@pytest.mark.parametrize("alpha_star", [None, [], [[2.0, 2.0, 2.0, 2.0], None], np.ones((1, 4))])
def test_a_provided_representer_needs_alpha_star_for_every_stage(alpha_star: Any) -> None:
    alpha = [[2.0, 0.0, 2.0, 0.0]]
    if isinstance(alpha_star, list) and len(alpha_star) == 2:
        alpha = [*alpha, [1.0, 1.0, 1.0, 1.0]]
    with pytest.raises(MethodConfigurationError) as raised:
        ProvidedRepresenter(
            alpha=alpha,
            alpha_star=alpha_star,
            folds=SplitPlan.from_folds([random_partition(4, 2, seed=0)]),
            row_index=[0, 1, 2, 3],
            provenance="out of fold",
        )
    assert raised.value.refusal == records.R_P1


def test_learning_the_cumulative_representer_is_refused() -> None:
    with pytest.raises(MethodConfigurationError) as raised:
        DirectRiesz(target="cumulative")  # type: ignore[arg-type]
    assert raised.value.refusal == records.R_D2
    assert raised.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP


@pytest.mark.parametrize(
    "settings",
    [
        {"c3": 0.2},
        {"max_iter": 3},
        {"penalty": 0.0},
        {"penalty": True},
        {"c2": 1.0},
        {"inner_folds": 1},
        {"tuning": "lasso"},
    ],
)
def test_a_direct_setting_out_of_range_is_refused(settings: dict[str, Any]) -> None:
    with pytest.raises(MethodConfigurationError):
        DirectRiesz(**settings)


def test_the_appendix_tuning_reads_its_own_settings() -> None:
    direct = DirectRiesz(tuning="appendix", c3=0.2, max_iter=3, penalty=0.5)
    assert (direct.kind, direct.c3, direct.max_iter) == ("direct", 0.2, 3)


@pytest.mark.parametrize("name", ["targeting", "g_bounds", "step_bound"])
def test_a_shipped_fluctuation_keyword_is_refused(name: str) -> None:
    with pytest.raises(MethodConfigurationError, match=f"{name}= configures the fluctuation"):
        RieszTMLEMethod().with_overrides(**{name: None})


@pytest.mark.parametrize(
    "overrides", [{"intermediate_learner": LogisticRegression()}, {"variance": "policy_weighted"}]
)
def test_a_setting_the_engine_never_reads_is_refused(overrides: dict[str, Any]) -> None:
    with pytest.raises(MethodConfigurationError, match="would be ignored") as raised:
        RieszTMLEMethod().with_overrides(**overrides)
    assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION


def test_riesz_requires_its_own_targeting_group_at_construction() -> None:
    with pytest.raises(MethodConfigurationError, match=r"targeting.*RieszTargeting.*got Targeting"):
        RieszTMLEMethod(targeting=Targeting(max_iter=23))


@pytest.mark.parametrize("entry", ["planned_fits", "estimate"])
def test_riesz_targeting_group_and_keyword_on_the_same_ate(entry: str) -> None:
    effect = _point().identify(ATE(reference=0))
    run = getattr(effect, entry)
    options = {"outcome_learner": LogisticRegression(max_iter=1000), "random_state": 0}
    method = RieszTMLEMethod(targeting=RieszTargeting(max_iter=23))
    grouped = run(method=method, **options)
    flat = run(method="riesz_tmle", max_iter=23, **options)
    if entry == "planned_fits":
        assert grouped.rows == flat.rows
        assert grouped.total_fits == flat.total_fits
        assert grouped.total_candidate_fits == flat.total_candidate_fits
    else:
        left, right = grouped.estimates["ate"], flat.estimates["ate"]
        assert left.psi == pytest.approx(right.psi)
        assert left.ci == pytest.approx(right.ci)
        assert left.support == right.support

    with pytest.raises(MethodConfigurationError, match=r"targeting.*RieszTargeting.*got Targeting"):
        run(method=RieszTMLEMethod(targeting=Targeting(max_iter=23)), **options)


def test_the_flat_shortcuts_route_into_the_riesz_groups() -> None:
    method = RieszTMLEMethod().with_overrides(
        submodel="weighted", fluctuation="linear", submodel_alpha=0.99, n_folds=4
    )
    assert method.targeting == RieszTargeting(
        submodel="weighted", kind="linear", submodel_alpha=0.99
    )
    assert method.cross_fitting.n_folds == 4
    with pytest.raises(MethodConfigurationError, match="unsupported riesz_tmle option"):
        RieszTMLEMethod().with_overrides(representers=DirectRiesz())


def test_the_dictionary_size_refusal_starts_above_the_limit() -> None:
    limit = records.DICTIONARY_LIMIT
    assert limit == 4096
    assert records.dictionary_size_refusal("outcome", limit) is None
    refusal = records.dictionary_size_refusal("outcome", limit + 1)
    assert refusal is not None
    assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP and refusal.roadmap == "R2"
    assert "stage outcome has 4097 columns" in refusal.condition
    # A declared dictionary has the same limit and its own text (X155-F2).
    assert records.dictionary_size_refusal("outcome", limit, default=False) is None
    declared = records.dictionary_size_refusal("outcome", limit + 1, default=False)
    assert declared is not None
    assert declared.reason is RefusalReason.IMPLEMENTATION_GAP and declared.roadmap == "R2"
    assert "declared dictionary for stage outcome has 4097 columns" in declared.condition
    assert "AnalyticRepresenter()" in declared.alternative


# ------------------------------------------------------------------ T-REF: the contracts


def _stage(**fields: Any) -> FunctionalStage:
    declared: dict[str, Any] = {
        "name": "outcome",
        "regressors": ("A", "W"),
        "plugin_map": (Evaluation(lambda frame: frame.assign(A=1.0)),),
        "moment_rows": lambda frame: np.ones(len(frame), dtype=bool),
        "residual_rows": lambda frame: np.ones(len(frame), dtype=bool),
        "residual_source": "outcome",
        "outcome": "Y",
    }
    return FunctionalStage(**(declared | fields))


def test_a_nonlinear_stage_map_is_refused() -> None:
    for plugin_map in (lambda q: q**2, ("not an evaluation",), ()):
        with pytest.raises(CapabilityError) as raised:
            _stage(plugin_map=plugin_map)
        assert raised.value.refusal == records.R_X6
    for weight in ("two", None):
        with pytest.raises(CapabilityError) as raised:
            Evaluation(lambda frame: frame, weight=weight)
        assert raised.value.refusal == records.R_X6


def test_the_row_sets_are_checked_on_the_frame() -> None:
    frame = pd.DataFrame({"A": [0.0, 1.0, 1.0], "W": [0.1, 0.2, 0.3], "Y": [1.0, 0.0, 1.0]})
    rows = _stage(residual_rows=lambda f: f["A"].to_numpy() == 1).rows(frame)
    assert rows.moment.tolist() == [True, True, True]
    assert rows.residual.tolist() == [False, True, True]
    assert not rows.residual.flags.writeable
    outside = _stage(
        moment_rows=lambda f: f["A"].to_numpy() == 1,
        residual_rows=lambda f: np.ones(len(f), dtype=bool),
    )
    with pytest.raises(DataError, match="outside the moment rows"):
        outside.rows(frame)
    with pytest.raises(DataError, match="hold no row"):
        _stage(moment_rows=lambda f: np.zeros(len(f), dtype=bool)).rows(frame)
    with pytest.raises(DataError, match="boolean mask"):
        _stage(moment_rows=lambda f: np.ones(len(f))).rows(frame)
    with pytest.raises(DataError, match="without the regressor"):
        _stage(plugin_map=(Evaluation(lambda f: f[["A"]]),)).check_states(frame)


def test_a_nested_functional_is_stored_innermost_first() -> None:
    later = _stage(name="earlier node", residual_source="previous_stage", outcome=None)
    functional = NestedFunctional("two stages", (_stage(), later))
    assert functional.storage == "innermost_first"
    assert functional.paper_index == (2, 1)
    assert functional.parameter_key == "two stages"
    with pytest.raises(DataError, match="the innermost, regresses the outcome"):
        NestedFunctional("reversed", (later, _stage()))
    with pytest.raises(DataError, match="stage names repeat"):
        NestedFunctional("repeat", (_stage(), _stage()))
    stack = FunctionalStack(
        (functional, NestedFunctional("other", (_stage(), later), parameter_key="b"))
    )
    assert stack.n_groups == 2
    assert [stage.name for stage in stack.group(1)] == ["earlier node", "earlier node"]
    with pytest.raises(DataError, match="same number of stages"):
        FunctionalStack((functional, NestedFunctional("one", (_stage(),))))


@pytest.mark.parametrize("longitudinal", [False, True])
def test_keep_learners_is_refused_on_a_riesz_fit(longitudinal: bool) -> None:
    """``keep_learners=True`` reaches the engine, which refuses it before any learner."""
    from cleverly.learners._keeping import LATER_RELEASE_REFUSAL
    from cleverly.riesz import DirectRiesz
    from cleverly.riesz.engine import RieszTMLE
    from cleverly.riesz.longitudinal import RieszLTMLE

    method = cleverly.RieszTMLEMethod(runtime=cleverly.Runtime(keep_learners=True))
    kwargs = method.estimator_kwargs(longitudinal=longitudinal)
    assert kwargs["keep_learners"] is True
    with pytest.raises(MethodConfigurationError) as raised:
        if longitudinal:
            RieszLTMLE({"always": (1, 1)}, keep_learners=True)
        else:
            RieszTMLE(representer=DirectRiesz(), keep_learners=True)
    assert str(raised.value).startswith(LATER_RELEASE_REFUSAL.format(cls="riesz_tmle")[:40])


class _NoFit(LinearRegression):
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        pytest.fail("a learner ran before the regimen refusal")


class _NoFitTreatment(LogisticRegression):
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        pytest.fail("a treatment learner ran before the regimen refusal")


_HALF = Stochastic(_half, "half", density_kind="known")
_RAISE = ModifiedPolicy("raise", apply=lambda a, h: np.maximum(a, 1), policy_kind="known")


@pytest.mark.parametrize(
    "representer", [DirectRiesz(), AnalyticRepresenter()], ids=["direct", "analytic"]
)
@pytest.mark.parametrize(
    ("regimens", "record"),
    [
        pytest.param({"always": 1, "never": 0}, records.R_G4, id="msm"),
        pytest.param({"learned": LearnedRegimen()}, records.R_G7, id="learned"),
        pytest.param(
            {"x": DynamicRegimen("x", (Incremental(2.0),) * 2)}, records.R_X1, id="declared-tilt"
        ),
        pytest.param({"x": DynamicRegimen("x", (1, _RAISE))}, records.R_G6, id="modified"),
        pytest.param({"x": DynamicRegimen("x", (_HALF, 1))}, records.R_G3, id="first"),
        pytest.param({"x": DynamicRegimen("x", (1, _HALF))}, records.R_G3, id="last"),
        pytest.param({"x": DynamicRegimen("x", (_HALF, _HALF))}, records.R_G3, id="both"),
        # The study route names R-G3 for this plan (``CATALOG`` order).
        pytest.param({"x": DynamicRegimen("x", (_HALF, _RAISE))}, records.R_G3, id="mixed"),
    ],
)
def test_riesz_regimen_refused_before_learning(
    representer: Any, regimens: Any, record: Refusal
) -> None:
    from cleverly.riesz.longitudinal import RieszLTMLE

    frame = make_longitudinal(n=200, seed=33, censoring=False)[0]
    estimator = RieszLTMLE(
        regimens,
        representer=representer,
        msm=MSM(
            design=lambda label, horizon, w: pytest.fail("the design ran before the refusal"),
            terms=("intercept", "always"),
            design_kind="known",
        )
        if record is records.R_G4
        else None,
        n_folds=2,
        random_state=0,
        simultaneous=False,
        outcome_learner=_NoFit(),
        treatment_learner=_NoFitTreatment(),
    )
    with pytest.raises(CapabilityError) as raised:
        estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            treatment_probabilities=_half(frame) if record is records.R_X1 else None,
        )
    assert raised.value.refusal == record
    assert str(raised.value) == record.message()


def test_standalone_riesz_regimen_refused_before_learning() -> None:
    from cleverly.learners.crossfit import make_folds
    from cleverly.longitudinal.data import LongitudinalData
    from cleverly.longitudinal.estimator import _unavailable_mechanism
    from cleverly.longitudinal.regimen import resolve_plans
    from cleverly.riesz.longitudinal import fit_regimen_riesz
    from cleverly.utils.bounds import OutcomeScaler

    data = LongitudinalData.from_frame(
        make_longitudinal(n=200, seed=33, censoring=False)[0],
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W1", "W2"],
        time_varying=[[], ["L2"]],
    )
    (plan,) = resolve_plans([DynamicRegimen("x", (1, _HALF))], data)
    with pytest.raises(CapabilityError) as raised:
        fit_regimen_riesz(
            data,
            plan,
            _unavailable_mechanism(data, [plan]),
            outcome_learner=_NoFit(),
            pseudo_learner=_NoFit(),
            folds=make_folds(data.n, 2, random_state=0),
            scaler=OutcomeScaler(0, 1),
            g_bounds=(0.01, 1.0),
            horizon=2,
            strategy=DirectRiesz(),
            form="weighted",
            kind="logistic",
            alpha=0.001,
            max_iter=100,
            tol=1e-6,
            n_jobs=1,
            seed=0,
        )
    assert raised.value.refusal == records.R_G3
    assert str(raised.value) == records.R_G3.message()


@pytest.mark.parametrize(
    "representer", [DirectRiesz(), AnalyticRepresenter()], ids=["direct", "analytic"]
)
def test_fitted_riesz_regimen_refused_before_learning(representer: Any) -> None:
    from cleverly.riesz.longitudinal import RieszLTMLE

    def fail_fit(frame: Any) -> Any:
        pytest.fail("the policy was fitted before the regimen refusal")

    policy = FittedPolicy("fitted", fit=fail_fit, target="fold_average")
    regimen = DynamicRegimen("x", (policy, Shift(0.0, cap=None)))
    estimator = RieszLTMLE(
        regimen, representer=representer, n_folds=2, random_state=0, q_bounds=(-10, 10)
    )
    with pytest.raises(CapabilityError) as raised:
        estimator.fit(_continuous_longitudinal().data)
    assert raised.value.refusal == records.R_G6
    assert str(raised.value) == records.R_G6.message()
