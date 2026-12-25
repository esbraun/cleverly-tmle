"""A longitudinal verdict speaks only for the fits its study measured (X320).

The placebo rows of ``refuter-calibration-longitudinal`` and the time-to-event E-value row of
``evalue-limit-coverage`` each measured one survival model, one treatment design, one time, one
kind of regimen and one setting of the method. Each fit in :data:`PLACEBO` and :data:`EVALUE`
differs from a measured fit on the conditions beside it. It keeps its numbers, prints no
verdict and names those conditions. Before X320 every one of them read the measured verdict.
"""

from __future__ import annotations

import copy
import functools
import math
import warnings
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.datasets import make_longitudinal_competing, make_point_survival
from cleverly.exceptions import CapabilityError
from cleverly.interventions import Incremental, Shift, Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    LongitudinalData,
    ParametricGFormula,
    Regimen,
    Repeated,
    SequentialIPW,
    StructuralNestedMean,
)
from cleverly.msm import MSM
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.validation import refute
from cleverly.validation._fit_record import regimen_kinds
from cleverly.validation._interpretation import (
    PATH_PIT_INSTRUMENT,
    VERDICT_EVIDENCE,
    FitConfiguration,
    VerdictEvidence,
    _longitudinal_procedure,
    fit_configuration,
    path_calibration_configuration,
    plain_mismatches,
    resolve,
)
from tests.studies import canonical_point_survival_hazard as hazard_study
from tests.studies import evalue_limit_coverage as evalue_study
from tests.studies import longitudinal_calibration as path_study
from tests.studies import refuter_calibration_band as band_study
from tests.studies import refuter_calibration_longitudinal as study

STATIC = {"always": 1, "never": 0}
END = "ate_regimen[always vs never]"
AT_1 = "ate_regimen[always vs never @ t=1]"
AT_2 = "ate_regimen[always vs never @ t=2]"
N = 1_000


def quietly(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def run(*args: Any, **kwargs: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return function(*args, **kwargs)

    return run


# ---- the fits -----------------------------------------------------------------------------


def _weights(n: int) -> np.ndarray:
    return np.random.default_rng(1).uniform(0.5, 1.5, n)


@functools.cache
@quietly
def survival(
    *,
    regimens: Any = None,
    weighted: bool = False,
    declared: float | None = None,
    n: int = N,
    settings: tuple[tuple[str, Any], ...] = (),
) -> Any:
    """L1's fit on its law, with the named changes."""
    frame = study.draw_survival(n, 7)
    columns: dict[str, Any] = dict(study.COLUMNS["survival"])
    if weighted:
        frame["w"] = _weights(n)
        columns["weights"] = "w"
    if declared is not None:
        for node in (1, 2):
            frame[f"r{node}"] = declared
        columns["censoring_probabilities"] = {"C1": "r1", "C2": "r2"}
    keywords: dict[str, Any] = {
        "outcome_learner": GLM(),
        "pseudo_learner": GLM(),
        "treatment_learner": GLM(),
        "censoring_learner": GLM(),
        "n_folds": 5,
        "simultaneous": False,
        "random_state": 3,
        **dict(settings),
    }
    if keywords.get("survival_model") == "hazard":
        del keywords["pseudo_learner"]
    plans = STATIC if regimens is None else list(regimens)
    return LTMLE(plans, reference="never", **keywords).fit(frame, **columns)


@functools.cache
@quietly
def held_survival(model: str) -> Any:
    """An ``LTMLE`` fit of one baseline treatment held over two visits."""
    frame, _ = make_point_survival(2_000, seed=11, n_times=2)
    data = LongitudinalData.from_time_to_event(
        frame, time="time", event="event", treatment="A", baseline=["W1", "W2"]
    )
    extra: dict[str, Any] = {} if model == "hazard" else {"pseudo_learner": GLM()}
    return LTMLE(
        STATIC,
        reference="never",
        survival_model=model,
        outcome_learner=GLM(),
        treatment_learner=GLM(),
        censoring_learner=GLM(),
        n_folds=5,
        simultaneous=False,
        random_state=3,
        **extra,
    ).fit(data)


_GAUSSIAN = GLM(family="gaussian")
_SEQUENTIAL: dict[str, Any] = {
    "outcome_learner": _GAUSSIAN,
    "pseudo_learner": _GAUSSIAN,
    "treatment_learner": GLM(),
    "n_folds": 5,
    "q_bounds": study.Q_BOUNDS,
    "simultaneous": False,
    "random_state": 3,
}


@quietly
def end_of_study(estimator: Any, *, held: bool = False, weighted: bool = False) -> Any:
    """``estimator`` on the study's law E, or with its first treatment held."""
    frame = study.draw_end_of_study(N, 7)
    columns: dict[str, Any] = dict(study.COLUMNS["end_of_study"])
    if held:
        columns["treatment"] = "A1"
    if weighted:
        frame["w"] = _weights(N)
        columns["weights"] = "w"
    return estimator.fit(frame, **columns)


def structural(**settings: Any) -> StructuralNestedMean:
    return StructuralNestedMean(
        STATIC,
        reference="never",
        outcome_learner=_GAUSSIAN,
        treatment_learner=GLM(),
        n_folds=5,
        simultaneous=False,
        random_state=3,
        **settings,
    )


def ipsi(delta: float) -> Any:
    plans = [Incremental(delta, name="up"), Incremental(1.0, name="natural course")]
    return end_of_study(IPSI(plans, reference="natural course", **_SEQUENTIAL))


def gformula(draws: int, **settings: Any) -> Any:
    return end_of_study(
        ParametricGFormula(
            STATIC,
            reference="never",
            n_draws=draws,
            covariate_types={"L2": "normal"},
            covariate_learner=GLM(),
            outcome_learner=_GAUSSIAN,
            treatment_learner=GLM(),
            simultaneous=False,
            random_state=3,
            **settings,
        )
    )


_SURVIVAL_GLMS: dict[str, Any] = {
    "outcome_learner": GLM(),
    "pseudo_learner": GLM(),
    "treatment_learner": GLM(),
    "censoring_learner": GLM(),
    "n_folds": 5,
    "simultaneous": False,
    "random_state": 3,
}


@quietly
def eliminated() -> Any:
    """L1's fit of a risk under a prevented competing event: one more mechanism, another risk."""
    frame, _ = make_longitudinal_competing(2_000, seed=11)
    columns = study.COLUMNS["survival"] | {
        "outcome": {"relapse": ["R1", "R2"], "death": ["D1", "D2"]}
    }
    return LTMLE(STATIC, reference="never", competing_learner=GLM(), **_SURVIVAL_GLMS).fit(
        frame, **columns, eliminate=["death"]
    )


@quietly
def markov() -> Any:
    """L1's fit with each model restricted to the current visit's covariates."""
    data = LongitudinalData.from_frame(study.draw_survival(N, 7), **study.COLUMNS["survival"])
    return LTMLE(STATIC, reference="never", **_SURVIVAL_GLMS).fit(data.with_markov_order(0))


@functools.cache
@quietly
def dose_panel(repeats: int) -> Any:
    """LJ1's fit, the band study's three-node dose panel, on ``repeats`` splits."""
    frame = band_study.draw_law(band_study.CELLS["LJ1"].law, 2_000, 5)
    estimator = band_study.estimator(band_study.CELLS["LJ1"], 3)
    estimator.repeats = repeats
    return estimator.fit(
        frame, continuous_treatment=band_study.PANEL_SUPPORTS, **band_study.PANEL_COLUMNS
    )


def _never_first(history: Any) -> np.ndarray:
    return (np.asarray(history["W1"], dtype=float) > 0.0).astype(float)


def _coin(history: Any) -> np.ndarray:
    return np.full((len(history), 2), 0.5)


NEVER = Regimen("never", (0, 0))
RULE = DynamicRegimen("plan", (_never_first, 1), rule_kind="known")
COIN = Stochastic(_coin, "coin", density_kind="known")
DRAWN = DynamicRegimen("plan", (COIN, COIN))

FIVE = "cross-fitting 'folds=5,repeats=3'"

#: Each placebo that borrowed a verdict: its fit, its estimand and what sets it apart.
PLACEBO: dict[str, tuple[Callable[[], Any], str, list[str]]] = {
    "held_hazard": (
        lambda: held_survival("hazard"),
        AT_2,
        [
            "treatment decision count 1",
            "survival model 'hazard'",
            "procedure 'hazards by node'",
            "targeting scheme 'iterative'",
        ],
    ),
    "held_iterated_mean": (
        lambda: held_survival("iterated_mean"),
        AT_2,
        ["treatment decision count 1"],
    ),
    "one_step_hazard": (
        lambda: survival(settings=(("survival_model", "hazard"), ("targeting", "one_step"))),
        AT_2,
        [
            "survival model 'hazard'",
            "procedure 'hazards by node'",
            "targeting scheme 'one_step'",
        ],
    ),
    "earlier_time": (survival, AT_1, ["horizon 1"]),
    "weighted": (lambda: survival(weighted=True), AT_2, ["weighted True"]),
    "declared_censoring": (lambda: survival(declared=0.9), AT_2, ["known mechanism True"]),
    # A retention of one at nodes that do censor rows drops a factor the study estimated.
    "declared_no_censoring": (
        lambda: survival(declared=1.0),
        AT_2,
        ["known mechanism True"],
    ),
    "repeated_ltmle": (lambda: survival(settings=(("repeats", 3),)), AT_2, [FIVE]),
    "dynamic": (
        lambda: survival(regimens=(RULE, NEVER)),
        "ate_regimen[plan vs never @ t=2]",
        ["regimen kinds 'dynamic and static'", "declared target 'unnamed'"],
    ),
    "stochastic": (
        lambda: survival(regimens=(DRAWN, NEVER)),
        "ate_regimen[plan vs never @ t=2]",
        ["regimen kinds 'static and stochastic'", "declared target 'unnamed'"],
    ),
    "isotonic": (
        lambda: survival(settings=(("isotonic", True),)),
        AT_2,
        ["procedure 'isotonic'"],
    ),
    "prediction_bounds": (
        lambda: survival(settings=(("alpha", 0.9),)),
        AT_2,
        ["procedure 'prediction bounds'"],
    ),
    "looser_tolerance": (
        lambda: survival(settings=(("tol", 0.1),)),
        AT_2,
        ["procedure 'looser targeting'"],
    ),
    "fewer_iterations": (
        lambda: survival(settings=(("max_iter", 1),)),
        AT_2,
        ["procedure 'looser targeting'"],
    ),
    "unconverged_step_bound": (
        lambda: survival(settings=(("step_bound", 1e-3),)),
        AT_2,
        ["procedure 'looser targeting'"],
    ),
    "stopping_rule": (
        lambda: survival(settings=(("stopping", "sample_size"),)),
        AT_2,
        ["procedure 'looser targeting'"],
    ),
    "eliminated_event": (
        lambda: eliminated(),
        AT_2,
        ["procedure 'eliminated event'"],
    ),
    "markov_order": (
        lambda: markov(),
        AT_2,
        ["procedure 'markov order 0'"],
    ),
    "declared_ipw_bounds": (
        lambda: end_of_study(
            SequentialIPW(
                STATIC,
                reference="never",
                treatment_learner=GLM(),
                g_bounds=(0.2, 1.0),
                simultaneous=False,
            )
        ),
        END,
        ["procedure 'hajek, propensity bounds (0.2, 1)'"],
    ),
    "fewer_derivative_draws": (
        lambda: gformula(10, n_derivative_draws=2),
        END,
        ["procedure 'draws=10, derivative draws=2'"],
    ),
    "held_sdr": (
        lambda: end_of_study(SDR(STATIC, reference="never", **_SEQUENTIAL), held=True),
        END,
        ["treatment decision count 1"],
    ),
    "held_ipw": (
        lambda: end_of_study(
            SequentialIPW(STATIC, reference="never", treatment_learner=GLM(), simultaneous=False),
            held=True,
        ),
        END,
        ["treatment decision count 1"],
    ),
    "repeated_sdr": (
        lambda: end_of_study(SDR(STATIC, reference="never", repeats=3, **_SEQUENTIAL)),
        END,
        [FIVE],
    ),
    "larger_tilt": (
        lambda: ipsi(5.0),
        "ate_regimen[up vs natural course]",
        [
            "regimen kinds 'incremental x1 and incremental x5'",
            "declared target 'incremental x1 and incremental x5'",
        ],
    ),
    "horvitz_thompson": (
        lambda: end_of_study(
            SequentialIPW(
                STATIC,
                reference="never",
                treatment_learner=GLM(),
                normalization="horvitz_thompson",
                simultaneous=False,
            )
        ),
        END,
        ["procedure 'horvitz_thompson'"],
    ),
    "fewer_draws": (lambda: gformula(2), END, ["procedure 'draws=2'"]),
    "covariate_blips": (
        lambda: end_of_study(structural(blip_features={1: ["W1"], 2: ["W1"]})),
        END,
        ["procedure 'feature blips'"],
    ),
    "weighted_blips": (
        lambda: end_of_study(structural(), weighted=True),
        END,
        ["weighted True"],
    ),
}


def node_bounds(upper: float) -> Any:
    return survival(settings=(("node_bounds", _Bounds({1: (0.0, upper), 2: (0.0, upper)})),))


class _Bounds(dict):  # type: ignore[type-arg]
    """A declaration of node bounds that :func:`functools.cache` can hold as a key."""

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(tuple(self.items()))


PLACEBO["node_bounds"] = (lambda: node_bounds(0.9), AT_2, ["procedure 'node bounds'"])


@quietly
def placebo(result: Any, estimand: str, **settings: Any) -> Any:
    return refute(
        result,
        estimand=estimand,
        tests=("placebo",),
        n_replicates=20,
        random_state=11,
        **settings,
    )


def _joined(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


@pytest.mark.parametrize("name", PLACEBO)
def test_an_unmeasured_placebo_prints_no_verdict(name: str) -> None:
    build, estimand, conditions = PLACEBO[name]
    report = placebo(build(), estimand)
    test = report["placebo"]
    assert test.rung == "L0" and test.passed is None
    with pytest.raises(TypeError):
        bool(report)
    assert math.isfinite(test.statistic) and math.isfinite(test.statistic_pvalue)
    assert test.scope_sentence.endswith(f"This fit differs on {_joined(conditions)}.")


# ---- the E-value limit ----------------------------------------------------------------------


@functools.cache
@quietly
def time_to_event(*, declared: bool = False, regimens: Any = None, **settings: Any) -> Any:
    """E4's fit with the named changes."""
    frame, _ = evalue_study.draw_from_seed("E4", 2_000, 5)
    if declared:
        frame = frame.assign(r=0.95)
        # The last visit's censoring cannot move an estimate, so it declares nothing.
        data = LongitudinalData.from_time_to_event(
            frame,
            time="time",
            event="event",
            treatment="A",
            baseline=["W1", "W2"],
            censoring_probabilities={float(k): "r" for k in range(1, 5)},
        )
    else:
        data = hazard_study.SCENARIOS[evalue_study.SURVIVAL_SCENARIO].container(frame)
    keywords: dict[str, Any] = {
        "survival_model": "hazard",
        "n_folds": 1,
        "simultaneous": False,
        "random_state": 0,
        "max_iter": hazard_study.MAX_ITER,
        **hazard_study.primary_learners(),
        **settings,
    }
    plans = hazard_study.REGIMENS if regimens is None else list(regimens)
    reference = hazard_study.REFERENCE
    return LTMLE(plans, reference=reference, **keywords).fit(data)


ITERATED = [
    "survival model 'iterated_mean'",
    "procedure None",
    "targeting scheme None",
]
EVALUE: dict[str, tuple[Callable[[], Any], int, list[str]]] = {
    "iterated_mean": (
        lambda: time_to_event(survival_model="iterated_mean", pseudo_learner=GLM()),
        5,
        ITERATED,
    ),
    "one_step": (
        lambda: time_to_event(targeting="one_step"),
        5,
        ["targeting scheme 'one_step'"],
    ),
    "earlier_time": (time_to_event, 1, ["horizon 1"]),
    "pooled": (
        lambda: time_to_event(hazard_pooling="pooled"),
        5,
        ["procedure 'pooled hazards'"],
    ),
    "prediction_bounds": (
        lambda: time_to_event(alpha=0.9),
        5,
        ["procedure 'hazards by node, prediction bounds'"],
    ),
    "declared_censoring": (
        lambda: time_to_event(declared=True),
        5,
        ["known mechanism True"],
    ),
    "isotonic": (
        lambda: time_to_event(isotonic=True),
        5,
        ["procedure 'hazards by node, isotonic'"],
    ),
    "node_bounds": (
        lambda: time_to_event(node_bounds=_Bounds({float(k): (0.0, 0.9) for k in range(1, 6)})),
        5,
        ["procedure 'hazards by node, node bounds'"],
    ),
}


def evalue(result: Any, time: int) -> Any:
    pair = (evalue_study.NUMERATOR, evalue_study.DENOMINATOR)
    return result.sensitivity.evalue(tuple(name.replace("t=5", f"t={time}") for name in pair))


@pytest.mark.parametrize("name", EVALUE)
def test_an_unmeasured_limit_is_descriptive(name: str) -> None:
    build, time, conditions = EVALUE[name]
    report = evalue(build(), time)
    reading = report.limit_reading
    assert report.limit_descriptive and reading.rung == "L0"
    assert math.isfinite(report.limit) and report.limit >= 1.0
    assert reading.sentence.endswith(f"This fit differs on {_joined(conditions)}.")


def test_the_measured_limit_keeps_its_verdict() -> None:
    report = evalue(time_to_event(), 5)
    assert not report.limit_descriptive and report.limit_reading.rung == "L2"


def test_a_limit_cannot_reach_a_regimen_that_is_not_static() -> None:
    """Why the limit reads the numerator's kind alone: a pair of two static arms is required."""
    rule = DynamicRegimen("rule", (_never_first,), rule_kind="known")
    arm = Regimen("arm1", (1,))
    result = time_to_event(regimens=(arm, Regimen("arm0", (0,)), rule))
    for pair in (("arm1", "rule"), ("rule", "arm0")):
        names = tuple(f"risk_regimen[{label} @ t=5]" for label in pair)
        with pytest.raises(CapabilityError, match="not static arms"):
            result.sensitivity.evalue(names)


# ---- the measured fits ----------------------------------------------------------------------


@functools.cache
def measured(cell: str) -> Any:
    return study.fit_cell(cell, study.draw_law(study.CELLS[cell].law, N, 7), 3)


@pytest.mark.parametrize("cell", study.CELLS)
def test_a_measured_fit_keeps_its_verdicts(cell: str) -> None:
    declared = study.CELLS[cell]
    test = placebo(measured(cell), declared.estimand)["placebo"]
    assert test.rung == "L2" and isinstance(test.passed, bool)
    if "negative_control" in declared.readings:
        frame = study.draw_law(declared.law, N, 7)
        control = quietly(refute)(
            measured(cell),
            estimand=declared.estimand,
            tests=("negative_control_outcome",),
            negative_control_outcome=frame["NC"].to_numpy(dtype=float),
            random_state=11,
        )["negative_control_outcome"]
        assert control.rung == "L2" and isinstance(control.passed, bool)


def test_a_constant_dynamic_regimen_is_a_static_one() -> None:
    always = DynamicRegimen("always", (1, 1))
    test = placebo(survival(regimens=(always, NEVER)), AT_2)["placebo"]
    same = placebo(survival(), AT_2)["placebo"]
    assert test.rung == "L2" and test.passed is same.passed
    assert test.statistic_pvalue == pytest.approx(same.statistic_pvalue, rel=1e-9)


def test_a_tighter_or_steadier_solver_keeps_the_verdict() -> None:
    """These settings reach the solution of the same equations, so they withdraw nothing."""
    settings = (("max_iter", 100), ("tol", 1e-12), ("step_bound", 0.5))
    result = survival(settings=settings)
    assert result[AT_2].psi == pytest.approx(survival()[AT_2].psi, rel=1e-6)
    assert placebo(result, AT_2)["placebo"].rung == "L2"


def test_a_joint_network_is_another_procedure() -> None:
    """Read from a stand-in, because the network needs the optional ``torch``."""
    result = survival()
    joint = copy.copy(result.estimator)
    joint.joint_learner = GLM()
    stand_in = SimpleNamespace(estimator=joint, config=result.config, data=result.data)
    assert _longitudinal_procedure(stand_in) == ["joint network"]


def test_node_bounds_at_the_full_range_change_nothing() -> None:
    result = node_bounds(1.0)
    assert result.config.node_bounds
    assert result[AT_2].psi == pytest.approx(survival()[AT_2].psi, rel=1e-12)
    assert placebo(result, AT_2)["placebo"].rung == "L2"


def test_a_contrast_keeps_its_verdict_when_the_reference_is_swapped() -> None:
    """The estimate and every refit change sign, so the two-sided p-value does not move."""
    plans = [Incremental(2.0, name="up"), Incremental(1.0, name="natural course")]
    forward, backward = (
        placebo(
            end_of_study(IPSI(plans, reference=reference, **_SEQUENTIAL)),
            f"ate_regimen[{other} vs {reference}]",
        )["placebo"]
        for reference, other in (("natural course", "up"), ("up", "natural course"))
    )
    assert forward.rung == backward.rung == "L2"
    assert forward.statistic == pytest.approx(-backward.statistic, rel=1e-9)
    assert forward.statistic_pvalue == pytest.approx(backward.statistic_pvalue, rel=1e-9)
    # ``IPSI`` with no reference reports one of the two directions.
    unset = end_of_study(IPSI(plans, **_SEQUENTIAL))
    (contrast,) = [name for name in unset.estimates if name.startswith("ate_regimen")]
    test = placebo(unset, contrast)["placebo"]
    assert test.rung == "L2"
    assert test.statistic_pvalue == pytest.approx(forward.statistic_pvalue, rel=1e-9)


def test_a_repeated_path_fit_reads_its_first_split() -> None:
    cell = path_study.CELLS["LF1"]
    drawn = path_study.draw(cell.law, cell.n, 5)
    configurations = []
    for repeats in (1, 2):
        estimator = path_study.ltmle(cell, 3)
        estimator.repeats = repeats
        result = quietly(estimator.fit)(drawn.frame, **drawn.columns)
        assert result.config.repeats == repeats
        clock = survival_diagnostics._path_clocks(result)["survival"]
        configurations.append(path_calibration_configuration(result, clock, step=False))
    single, repeated = configurations
    assert single == repeated
    assert resolve(PATH_PIT_INSTRUMENT, "survival", repeated).licensed


# ---- the band row ---------------------------------------------------------------------------


def test_repeated_splits_do_not_borrow_the_dose_panel_row() -> None:
    """The band row names cross-fitting already, so recording the splits closes it.

    Read from the configuration: twenty refits of three splits each take most of a minute, and
    ``test_an_unmeasured_placebo_prints_no_verdict`` covers the printed form.
    """
    cell = band_study.CELLS["LJ1"]
    readings = []
    for repeats in (1, 3):
        fit = replace(
            fit_configuration(dose_panel(repeats), cell.estimand),
            replicates=20,
            placebo_draw=cell.placebo_draw,
        )
        readings.append(resolve("placebo", "t", fit))
    assert readings[0].licensed and not readings[1].licensed
    assert readings[1].sentence.endswith(f"This fit differs on {FIVE}.")


def test_no_longitudinal_row_escapes_the_design_axes() -> None:
    """Every longitudinal row that is not exact names its design, its weights and its plans."""
    rows = [
        row
        for row in VERDICT_EVIDENCE
        if not row.exact and any(value is not None for value in row.scope.nodes or ())
    ]
    assert {row.study_ids[0] for row in rows} == {
        study.STUDY.slug,
        evalue_study.STUDY.slug,
        path_study.STUDY.slug,
        band_study.STUDY.slug,
    }
    for row in rows:
        for field in ("decisions", "horizons", "survival_models", "regimens", "procedures"):
            assert getattr(row.scope, field) is not None, (row.cells[0], field)
        assert row.scope.weighted == {False} and row.scope.targets is not None, row.cells[0]


def test_a_held_dose_has_no_placebo() -> None:
    """``refute`` refuses a placebo on a dose whose support moves with the covariates."""
    frame = band_study.draw_law(band_study.CELLS["LJ1"].law, 2_000, 5)
    columns = {**band_study.PANEL_COLUMNS, "treatment": "A1"}
    held = [DynamicRegimen(plan.label, plan.plan[:1]) for plan in band_study.REGIMENS.values()]
    result = quietly(
        LTMLE(
            held,
            reference=band_study.REFERENCE,
            ratio="classifier",
            outcome_learner=GLM(),
            pseudo_learner=GLM(),
            treatment_learner=LogisticRegression(max_iter=2_000),
            n_folds=5,
            simultaneous=False,
            random_state=3,
        ).fit
    )(frame, continuous_treatment={"A1": band_study.PANEL_SUPPORTS["A1"]}, **columns)
    with pytest.raises(CapabilityError, match="held node 'A1'"):
        placebo(result, band_study.CELLS["LJ1"].estimand)


# ---- one axis at a time ---------------------------------------------------------------------

#: One unmeasured value of each axis a longitudinal row restricts.
OTHER: dict[str, tuple[str, Any]] = {
    "decisions": ("treatment decision count", 1),
    "horizon": ("horizon", 1),
    "survival_model": ("survival model", "another"),
    "regimens": ("regimen kinds", "dynamic and static"),
    "procedure": ("procedure", "another"),
    "targeting": ("targeting scheme", "one_step"),
    "weighted": ("weighted", True),
    "target": ("declared target", "another"),
}


def _licensed_fits() -> list[tuple[VerdictEvidence, FitConfiguration]]:
    """Each longitudinal row of the three studies, with the configuration of its measured fit."""
    out = []
    for row in VERDICT_EVIDENCE:
        if study.STUDY.slug in row.study_ids:
            cell = row.cells[0].split("/")[1].split("__")[0]
            fit = fit_configuration(measured(cell), study.CELLS[cell].estimand)
            if row.instrument == "placebo":
                fit = replace(fit, replicates=20, placebo_draw="markov")
            else:
                fit = replace(fit, replicates=1)
            out.append((row, fit))
        elif evalue_study.STUDY.slug in row.study_ids and row.rule == "time_to_event":
            fit = fit_configuration(time_to_event(), evalue_study.NUMERATOR)
            out.append((row, replace(fit, level=0.95)))
        elif row.cells[:1] == ("refuter_size/LJ1__placebo",):
            cell = band_study.CELLS["LJ1"]
            fit = fit_configuration(dose_panel(1), cell.estimand)
            out.append((row, replace(fit, replicates=20, placebo_draw=cell.placebo_draw)))
    return out


def test_changing_one_axis_withdraws_the_licence_and_names_it() -> None:
    fits = _licensed_fits()
    assert len(fits) == 15
    for row, fit in fits:
        assert row.scope.mismatches(fit) == []
        for field, (axis, value) in OTHER.items():
            if field == "decisions" and fit.decisions == value:
                value = 2
            changed = replace(fit, **{field: value})
            assert row.scope.mismatches(changed) == [f"{axis} {value!r}"], (row.studies, field)
            assert len(plain_mismatches(row.scope, changed)) == 1
            assert not resolve(row.instrument, row.rule, changed).licensed


def test_an_unrelated_fit_is_compared_with_its_own_kind_of_study() -> None:
    """A survival fit that differs on many axes is still nearest to the survival row."""
    frame, _ = make_point_survival(9_000, seed=11, n_times=3)
    frame["w"] = _weights(len(frame))
    data = LongitudinalData.from_time_to_event(
        frame, time="time", event="event", treatment="A", baseline=["W1", "W2"], weights="w"
    )
    result = quietly(
        LTMLE(
            STATIC,
            reference="never",
            survival_model="hazard",
            targeting="one_step",
            outcome_learner=GLM(),
            treatment_learner=GLM(),
            censoring_learner=GLM(),
            n_folds=5,
            simultaneous=False,
            random_state=3,
        ).fit
    )(data)
    fit = replace(
        fit_configuration(result, "ate_regimen[always vs never @ t=3]"),
        replicates=20,
        placebo_draw="markov",
    )
    reading = resolve("placebo", "t", fit)
    assert not reading.licensed
    assert "outcome families ['survival']" in reading.sentence
    assert "a survival outcome, a discrete treatment, 2 time points" in reading.plain


def test_a_fit_is_compared_with_a_study_of_its_own_method() -> None:
    """An in-sample structural nested fit differs from two rows on as many axes.

    The count of the axes alone would name the earlier row, which studied sequential
    G-computation.
    """
    estimator = structural(blip_features={1: ["W1"], 2: ["W1"]})
    estimator.n_folds = 1
    fit = replace(
        fit_configuration(end_of_study(estimator), END), replicates=20, placebo_draw="markov"
    )
    rows = [row for row in VERDICT_EVIDENCE if (row.instrument, row.rule) == ("placebo", "t")]
    other, own = (
        next(row for row in rows if row.cells[:1] == (f"refuter_size/{cell}__placebo",))
        for cell in ("B1", "SN1")
    )
    assert rows.index(other) < rows.index(own)
    assert len(other.scope.mismatches(fit)) == len(own.scope.mismatches(fit)) == 2
    assert all(len(row.scope.mismatches(fit)) >= 2 for row in rows)
    reading = resolve("placebo", "t", fit)
    assert not reading.licensed
    assert reading.sentence.endswith(
        "This fit differs on cross-fitting 'off' and procedure 'feature blips'."
    )


# ---- the records ----------------------------------------------------------------------------


def test_regimens_are_matched_by_label_and_never_split() -> None:
    kinds = {
        "a vs b": Regimen("a vs b", (1, 1)),
        "c": DynamicRegimen("c", (_never_first, 1), rule_kind="known"),
    }
    assert regimen_kinds(kinds.values(), "a vs b") == "static"
    assert regimen_kinds(kinds.values(), "c vs a vs b") == "dynamic and static"
    assert regimen_kinds(kinds.values(), "a vs b vs c") == "dynamic and static"
    assert regimen_kinds(kinds.values(), "a") is None
    # Two readings of one label: none is chosen.
    both = (Regimen("a", (1, 1)), Regimen("b", (0, 0)), Regimen("a vs b", (1, 0)))
    assert regimen_kinds(both, "a vs b") is None


@pytest.mark.parametrize(
    ("plan", "kind"),
    [
        ((1, 0), "static"),
        ((_never_first, 1), "dynamic"),
        ((COIN, 1), "stochastic"),
        ((Shift(0.5, cap=1.0), 1), "policy"),
        ((COIN, _never_first), "mixed"),
        ((Incremental(2), Incremental(2.0)), "incremental x2"),
        ((Incremental(2.0000001),) * 2, "incremental x2.0000001"),
        ((Incremental(0.1),) * 2, "incremental x0.1"),
        ((Incremental(1.0),) * 2, "incremental x1"),
        ((Incremental(2.0), Incremental(3.0)), "mixed"),
        ((Incremental(2.0), 1), "mixed"),
        ((Incremental({1: 2.0}),) * 2, "mixed"),
    ],
)
def test_the_kind_of_a_regimen(plan: Any, kind: str) -> None:
    assert regimen_kinds([DynamicRegimen("plan", plan, rule_kind="known")], "plan") == kind


def test_an_unknown_class_of_regimen_is_mixed() -> None:
    from cleverly.longitudinal import LearnedRegimen

    learned = LearnedRegimen()
    assert regimen_kinds([learned], learned.label) == "mixed"


def test_both_builders_record_the_weights() -> None:
    assert fit_configuration(survival(weighted=True), AT_2).weighted is True
    assert fit_configuration(survival(), AT_2).weighted is False
    blips = end_of_study(structural(), weighted=True)
    assert fit_configuration(blips, END).weighted is True
    assert fit_configuration(measured("SN1"), END).weighted is False


def test_an_estimand_with_no_regimen_or_time_records_none() -> None:
    blip = next(name for name in measured("SN1").estimates if name.startswith("blip["))
    assert fit_configuration(measured("SN1"), blip).regimens is None

    def duration(label: Any, horizon: int, frame: Any) -> np.ndarray:
        del horizon
        return np.column_stack(
            [np.ones(len(frame)), np.full(len(frame), 2.0 * (label == "always"))]
        )

    line = MSM(design=duration, terms=("(intercept)", "duration"), design_kind="known")
    result = end_of_study(
        LTMLE(STATIC, msm=line, **{**_SEQUENTIAL, "n_folds": 1}),
    )
    assert result.parameter_index is None
    fit = fit_configuration(result, "msm_regimen[duration]")
    assert (fit.horizon, fit.regimens, fit.decisions) == (None, None, 2)


@quietly
def test_a_repeated_outcome_records_the_node_it_reads() -> None:
    frame = study.draw_end_of_study(N, 7)
    frame["Y1"] = frame["Y"] - frame["A2"]
    columns = {**study.COLUMNS["end_of_study"], "outcome": Repeated(("Y1", "Y"))}
    result = LTMLE(STATIC, reference="never", **{**_SEQUENTIAL, "n_folds": 1}).fit(frame, **columns)
    fit = fit_configuration(result, AT_1)
    assert (fit.horizon, fit.regimens, fit.survival_model) == (1, "static and static", None)
