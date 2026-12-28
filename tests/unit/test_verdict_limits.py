"""A verdict speaks only for the weights, declared targets and settings its study ran (X322).

Each fit in :data:`BORROWED` differs from a measured fit on the conditions beside it. It keeps
its numbers, prints no verdict, and names those conditions in the full and the plain text.
Before X322 every one of them read the measured verdict.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from cleverly.interventions import ModifiedPolicy, Shift, Static, Stochastic, Support
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, SDR, DynamicRegimen
from cleverly.msm import MSM
from cleverly.sensitivity.omitted_variable import omitted_variable_bounds
from cleverly.survival import ContinuousSurvivalTMLE
from cleverly.validation import refute
from cleverly.validation._interpretation import FitConfiguration, fit_configuration, resolve
from tests.studies import missingness_tilt_inference as tilt_study
from tests.studies import ovb_limit_coverage as ovb_study
from tests.studies import refuter_calibration_band as band_study
from tests.studies import refuter_calibration_continuous_survival as survival_study
from tests.studies import refuter_calibration_longitudinal as longitudinal_study
from tests.studies import refuter_calibration_point as point_study
from tests.studies import refuter_calibration_point_properties as point_properties

N = 2_000


def quietly(function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def run(*args: Any, **kwargs: Any) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return function(*args, **kwargs)

    return run


def _weights(n: int) -> np.ndarray:
    return np.random.default_rng(1).uniform(0.2, 3.0, n)


def _set(estimator: Any, settings: dict[str, Any]) -> Any:
    for name, value in settings.items():
        assert hasattr(estimator, name), name
        setattr(estimator, name, value)
    return estimator


# ---- the fits -----------------------------------------------------------------------------


@quietly
def point(
    cell: str,
    *,
    weights: Any = None,
    columns: dict[str, Any] | None = None,
    frame: Any = None,
    **settings: Any,
) -> Any:
    """Cell ``cell`` of the point study, with the named changes to its estimator."""
    frame = point_properties._draw(cell, 0) if frame is None else frame
    keywords: dict[str, Any] = {
        "outcome": "Y",
        "treatment": "A",
        "covariates": list(point_study.COVARIATES),
        **(columns or {}),
    }
    if weights is not None:
        frame = frame.assign(w=weights)
        keywords["weights"] = "w"
    if cell == "D1":
        keywords["treatment_probabilities"] = {0.0: "p0", 1.0: "p1"}
    estimator = _set(point_study.estimator(point_study.CELLS[cell], 3), settings)
    return estimator.fit(frame, **keywords)


def placebo_of(result: Any, estimand: str = "ate", draw: str = "permute") -> FitConfiguration:
    return replace(fit_configuration(result, estimand), replicates=20, placebo_draw=draw)


def control_of(result: Any) -> FitConfiguration:
    return replace(fit_configuration(result, "ate"), replicates=1)


@quietly
def dose(policy: Any = None, weights: Any = None) -> Any:
    """PJ1's fit, with another policy named ``up`` or with weights."""
    frame = band_study.draw_point(N + 400, 5)
    columns: dict[str, Any] = {}
    if weights:
        frame["w"] = _weights(len(frame))
        columns["weights"] = "w"
    estimator = band_study.estimator(band_study.CELLS["PJ1"], 3)
    if policy is not None:
        estimator.policies = (band_study.NATURAL, policy)
    support = Support(band_study.point_lower, band_study.point_upper)
    return estimator.fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W1", "W2"],
        treatment_support=support,
        **columns,
    ).single()


@quietly
def panel(plan: Any = None, weights: Any = None) -> Any:
    """LJ1's fit, with another regimen named ``up`` or with weights."""
    frame = band_study.draw_panel(N, 5)
    columns = dict(band_study.PANEL_COLUMNS)
    if weights:
        frame["w"] = _weights(len(frame))
        columns["weights"] = "w"
    plans = dict(band_study.REGIMENS)
    if plan is not None:
        plans["up"] = DynamicRegimen("up", plan)
    return LTMLE(
        plans,
        reference=band_study.REFERENCE,
        ratio="classifier",
        outcome_learner=GLM(),
        pseudo_learner=GLM(),
        treatment_learner=band_study.QuadraticLogistic("panel"),
        n_folds=5,
        simultaneous=False,
        random_state=3,
    ).fit(frame, continuous_treatment=band_study.PANEL_SUPPORTS, **columns)


def larger_shift() -> ModifiedPolicy:
    """A +1.5 shift under the name of the measured one."""
    pieces = band_study._shift_pieces(1.5, band_study.point_upper)
    return ModifiedPolicy("up", pieces=pieces, policy_kind="known")


def larger_node_shifts() -> tuple[ModifiedPolicy, ...]:
    return tuple(
        ModifiedPolicy(
            f"up at {node}",
            pieces=band_study._shift_pieces(
                1.0, functools.partial(lambda h, t: band_study.panel_upper(h, t), t=node)
            ),
            policy_kind="known",
        )
        for node in (1, 2, 3)
    )


_COMMON = {"outcome": "Y", "treatment": "A", "covariates": ["W1", "W2"]}


@quietly
def ovb(cell: str, label: str, *, weights: bool = False, **settings: Any) -> tuple[Any, str]:
    """A cell of the omitted-variable study, with the named changes to its estimator."""
    frame, _ = ovb_study.draw_from_seed(cell, 2_600, 5)
    columns: dict[str, Any] = {}
    if weights:
        frame["w"] = _weights(len(frame))
        columns["weights"] = "w"
    if not settings:
        fitted = ovb_study.fit(cell, frame, **columns)
        return ovb_study.parameter_result(cell, fitted, label)
    law = ovb_study.shift_law
    extra: dict[str, Any] = {
        "O1": {"delta": "D"},
        "O2": {"intermediate": "Z"},
        "O5": {"dose_atoms": law.DOSES},
    }.get(cell, {})
    declared: dict[str, Any] = {"O1": {"estimands": ("ey1", "ate")}, "O2": {}}.get(cell, {})
    if cell == "O5" and "policies" not in settings:
        declared = {
            "policies": [
                Shift(0.0, cap=law.CAP, name="natural course"),
                Shift(law.DELTA, cap=law.CAP, name="+1"),
            ]
        }
    if cell == "O5" and "ratio" not in settings:
        declared["density_bins"] = len(law.DOSES)
    estimator = _set(ovb_study._estimator(**declared, **_declared(settings)), _changed(settings))
    fitted = estimator.fit(frame, **_COMMON, **extra, **columns)
    if cell != "O2":
        fitted = fitted.single()
    return ovb_study.parameter_result(cell, fitted, label)


#: Settings that ``_estimator`` takes as keywords; the others replace one it sets itself.
_DECLARATIONS = ("policies", "interventions", "msm", "density_bins", "ratio")


def _declared(settings: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in settings.items() if name in _DECLARATIONS}


def _changed(settings: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in settings.items() if name not in _DECLARATIONS}


def limit_of(cell: str, fitted: tuple[Any, str]) -> FitConfiguration:
    strength = ovb_study.CELLS[cell].strength
    return replace(fit_configuration(*fitted), strength=strength, level=0.975)


def other_coin() -> list[Any]:
    """The regimes of O3, with another density under the name of the measured one."""

    def heavy(w: Any) -> np.ndarray:
        return np.tile([0.9, 0.1], (len(w), 1))

    return [Static(0, name="always"), Stochastic(heavy, name="coin", density_kind="known")]


@quietly
def structural_plans(plans: dict[str, Any], reference: str) -> Any:
    """S1's fit of two other static plans."""
    gaussian = GLM(family="gaussian")
    return SDR(
        plans,
        reference=reference,
        outcome_learner=gaussian,
        pseudo_learner=gaussian,
        treatment_learner=GLM(),
        n_folds=5,
        q_bounds=longitudinal_study.Q_BOUNDS,
        simultaneous=False,
        random_state=3,
    ).fit(
        longitudinal_study.draw_end_of_study(1_000, 7),
        **longitudinal_study.COLUMNS["end_of_study"],
    )


@functools.cache
@quietly
def survival(**settings: Any) -> Any:
    """The continuous-time study's fit, with the named changes."""
    frame = survival_study.draw_law("size", survival_study.N, 5)
    estimator = survival_study.estimator(3)
    if "horizons" in settings:
        assert isinstance(estimator, ContinuousSurvivalTMLE)
        law = survival_study.law
        estimator = ContinuousSurvivalTMLE(
            settings.pop("horizons"),
            arms=law.ARMS,
            reference=law.REFERENCE,
            causes=law.CAUSES,
            cross_fit=True,
            n_folds=survival_study.N_FOLDS,
            learner_folds=survival_study.LEARNER_FOLDS,
            simultaneous=False,
            random_state=3,
        )
    return _set(estimator, settings).fit(
        frame,
        time="time",
        event="event",
        treatment="Z",
        baseline=list(survival_study.law.BASELINE),
    )


SURVIVAL_ESTIMAND = survival_study.ESTIMANDS["c1_t1.12"]


@quietly
def tilt(**changes: Any) -> Any:
    """The weighted tilt fit, with its weights declared estimated."""
    frame = tilt_study.draw_scenario(tilt_study.WEIGHTED, 4_000, 0)[0]
    return (
        tilt_study.estimator(tilt_study.WEIGHTED)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
            weights="wt",
            **changes,
        )
        .single()
    )


@quietly
def flattened(**settings: Any) -> Any:
    """T1 on a law where a bound clips only the calibrated propensity (plan review 4).

    The treatment follows a strongly shrunken model, so no fitted value leaves (0.15, 0.85)
    while the calibrated propensity does.
    """
    from sklearn.linear_model import LogisticRegression

    frame = point_properties._draw("T1", 0).copy()
    rng = np.random.default_rng(6)
    sparse = frame["W1"].to_numpy() > 1.0
    effect = frame["Y"].to_numpy() - frame["A"].to_numpy()
    frame["A"] = (rng.random(len(frame)) < np.where(sparse, 0.03, 0.45)).astype(float)
    frame["Y"] = effect + frame["A"]
    return point(
        "T1",
        frame=frame,
        treatment_learner=LogisticRegression(C=0.001, max_iter=2_000),
        **settings,
    ).single()


# ---- T1: the borrowed verdicts ------------------------------------------------------------

WEIGHTED = (["weighted True"], ["weighted rows"])


def setting(text: str) -> tuple[list[str], list[str]]:
    return [f"procedure {text!r}"], [f"another setting ({text})"]


def target(text: str) -> tuple[list[str], list[str]]:
    return (
        [f"declared target {text!r}"],
        [f"another policy, plan or working model ({text})"],
    )


UNNAMED = (
    ["declared target 'unnamed'"],
    ["a policy, plan or working model cleverly cannot describe"],
)

DRTMLE = "univariate reduction, pooled reduced regressions"
O5_NATURAL = Shift(0.0, cap=ovb_study.shift_law.CAP, name="natural course")
O5_LARGER = Shift(2 * ovb_study.shift_law.DELTA, cap=ovb_study.shift_law.CAP, name="+1")

#: Each fit that borrowed a verdict: instrument, rule, its configuration, and what sets it
#: apart from the nearest study, in the full and in the plain text.
BORROWED: dict[
    str, tuple[str, str, Callable[[], FitConfiguration], tuple[list[str], list[str]]]
] = {
    # Finding 1: weights.
    **{
        f"weighted_{cell}": (
            "placebo",
            "t",
            functools.partial(
                lambda cell: placebo_of(point(cell, weights=_weights(N)).single()), cell
            ),
            WEIGHTED,
        )
        for cell in ("T1", "T2", "C1", "D2")
    },
    **{
        f"weighted_control_{cell}": (
            "negative_control_outcome",
            "z",
            functools.partial(
                lambda cell: control_of(point(cell, weights=_weights(N)).single()), cell
            ),
            WEIGHTED,
        )
        for cell in ("T1", "T2")
    },
    **{
        f"weighted_{cell}_{label}": (
            "ovb_limit",
            ovb_study.CELLS[cell].rule,
            functools.partial(
                lambda cell, label: limit_of(cell, ovb(cell, label, weights=True)), cell, label
            ),
            WEIGHTED,
        )
        for cell, spec in ovb_study.CELLS.items()
        for label in spec.parameters
        # O2 at Z = 1 has too few events in one arm, so main withholds it already.
        if (cell, label) != ("O2", "cde_z1")
    },
    # Finding 2: other shifts of the dose panel.
    "panel_larger_shift": (
        "placebo",
        "t",
        lambda: placebo_of(
            panel(larger_node_shifts()), band_study.CELLS["LJ1"].estimand, "band_markov"
        ),
        target("band-capped shift +1 at every node and natural course"),
    ),
    "panel_first_node_only": (
        "placebo",
        "t",
        lambda: placebo_of(
            panel((band_study.REGIMENS["up"].plan[0], band_study.NATURAL, band_study.NATURAL)),
            band_study.CELLS["LJ1"].estimand,
            "band_markov",
        ),
        UNNAMED,
    ),
    # Finding 3: another shift under a measured name.
    "dose_larger_shift": (
        "placebo",
        "t",
        lambda: placebo_of(dose(larger_shift()), band_study.CELLS["PJ1"].estimand, "band_permute"),
        target("band-capped shift +1.5 and natural course"),
    ),
    # Finding 4: another density, model and shift under a measured name.
    "regime_other_coin": (
        "ovb_limit",
        "regime",
        lambda: limit_of("O3", ovb("O3", "coin", interventions=other_coin())),
        target("density (0.9, 0.1)"),
    ),
    "regime_other_reference": (
        "ovb_limit",
        "regime",
        lambda: limit_of("O3", ovb("O3", "coin_vs_always", interventions=other_coin())),
        target("density (0.9, 0.1) and density (1, 0)"),
    ),
    "model_with_another_modifier": (
        "ovb_limit",
        "msm",
        lambda: limit_of("O4", ovb("O4", "w2", msm=MSM.linear(modifiers=("W1", "W2")))),
        target("linear model, 2 modifiers, interactions, identity link, no projection weights"),
    ),
    "larger_atom_shift": (
        "ovb_limit",
        "shift",
        lambda: limit_of("O5", ovb("O5", "plus1", policies=[O5_NATURAL, O5_LARGER])),
        target("shift +2 capped at 3"),
    ),
    # Finding 5: other static plans.
    "plans_that_differ_once": (
        "placebo",
        "t",
        lambda: placebo_of(
            structural_plans({"first": (1, 0), "never": (0, 0)}, "never"),
            "ate_regimen[first vs never]",
            "markov",
        ),
        target("static plans that differ at 1 of 2 decisions"),
    ),
    "plans_that_differ_at_the_end": (
        "placebo",
        "t",
        lambda: placebo_of(
            structural_plans({"always": (1, 1), "first": (1, 0)}, "first"),
            "ate_regimen[always vs first]",
            "markov",
        ),
        target("static plans that differ at 1 of 2 decisions"),
    ),
    # Finding 6: another density ratio method. The columns of its classifier are not counted.
    "classifier_ratio": (
        "ovb_limit",
        "shift",
        lambda: limit_of("O5", ovb("O5", "plus1", ratio="classifier")),
        (
            ["density ratio method 'classifier'", "squared fitted columns per row inf"],
            [
                "a classifier density ratio",
                "a model whose columns for this number of rows cleverly cannot count",
            ],
        ),
    ),
    # Finding 7: the settings of a point fit.
    "limit_one_step": (
        "ovb_limit",
        "response",
        lambda: limit_of("O1", ovb("O1", "ate", targeting="one_step")),
        setting("one-step targeting, propensity bounds (0.01, 0.99)"),
    ),
    "limit_linear": (
        "ovb_limit",
        "response",
        lambda: limit_of("O1", ovb("O1", "ate", fluctuation="linear")),
        setting("linear fluctuation, propensity bounds (0.01, 0.99)"),
    ),
    "limit_target_weights": (
        "ovb_limit",
        "response",
        lambda: limit_of("O1", ovb("O1", "ate", target_weights=True)),
        setting("target weights, propensity bounds (0.01, 0.99)"),
    ),
    "fold_scheme": (
        "placebo",
        "t",
        lambda: placebo_of(point("T1", targeting_scheme="fold").single()),
        (["targeting scheme 'fold'"], ["another targeting scheme (fold)"]),
    ),
    "cv_evaluation": (
        "placebo",
        "t",
        lambda: placebo_of(point("T1", cv_evaluation=True).single()),
        setting("cv evaluation"),
    ),
    "repeats": (
        "placebo",
        "t",
        lambda: placebo_of(point("T1", repeats=3).single()),
        (
            ["cross-fitting 'folds=5,repeats=3'"],
            ["out-of-fold predictions in 5 folds, repeated 3 times"],
        ),
    ),
    "outcome_by_arm": (
        "placebo",
        "t",
        lambda: placebo_of(point("T1", outcome_by_arm=True).single()),
        setting("outcome by arm"),
    ),
    "unconverged": (
        "placebo",
        "t",
        lambda: placebo_of(point("T1", step_bound=1e-6).single()),
        setting("looser targeting"),
    ),
    "one_guard": (
        "placebo",
        "t",
        lambda: placebo_of(point("D2", guard=("Q",)).single()),
        setting(f"guard Q, {DRTMLE}"),
    ),
    "foldwise_reductions": (
        "placebo",
        "t",
        lambda: placebo_of(point("D2", reduced_crossfit="foldwise").single()),
        setting("guard Q and g, univariate reduction, foldwise reduced regressions"),
    ),
    "survival_one_iteration": (
        "placebo",
        "t",
        lambda: placebo_of(survival(max_iter=1), SURVIVAL_ESTIMAND),
        setting("looser targeting, 3 target times"),
    ),
    # Finding 9: a declared bound.
    "propensity_bounds": (
        "placebo",
        "t",
        lambda: placebo_of(point("T2", g_bounds=(0.3, 0.7)).single()),
        setting("propensity bounds (0.3, 0.7)"),
    ),
    "calibrated_propensity_bounds": (
        "placebo",
        "t",
        lambda: placebo_of(flattened(g_bounds=(0.15, 0.85))),
        setting("propensity bounds (0.15, 0.85)"),
    ),
    "survival_bound": (
        "subset",
        "rho",
        lambda: replace(
            fit_configuration(survival(g_bounds=0.2), SURVIVAL_ESTIMAND), replicates=20
        ),
        setting("propensity bound 0.2, 3 target times"),
    ),
    "nuisance_bound": (
        "ovb_limit",
        "intermediate",
        lambda: limit_of("O2", ovb("O2", "cde_z1", nuisance_bound=0.45)),
        setting("propensity bounds (0.01, 0.99), nuisance bound 0.45, intermediate held"),
    ),
    # Finding 10: arguments of ``fit``.
    "intermediate": (
        "placebo",
        "t",
        lambda: placebo_of(_controlled()),
        setting("intermediate held"),
    ),
    "strata": (
        "placebo",
        "t",
        lambda: placebo_of(_stratified()),
        setting("baseline strata"),
    ),
    "estimated_weights": (
        "missingness_tilt_interval",
        "contrast+weighted",
        lambda: replace(
            fit_configuration(tilt(weights_estimated=True), "ate"), tilt=1.0, level=0.95
        ),
        setting("estimated weights"),
    ),
    # Finding 11: how many times a continuous-time fit targets.
    "one_target_time": (
        "placebo",
        "t",
        lambda: placebo_of(survival(horizons=(1.12,)), SURVIVAL_ESTIMAND),
        setting("1 target time"),
    ),
}


def _halves(frame: Any) -> Any:
    return frame.assign(Z=np.random.default_rng(2).integers(0, 2, len(frame)).astype(float))


def _controlled() -> Any:
    frame = _halves(point_properties._draw("T2", 0))
    return point("T2", frame=frame, columns={"intermediate": "Z"})[1.0]


def _stratified() -> Any:
    frame = _halves(point_properties._draw("T2", 0))
    covariates = [*point_study.COVARIATES[:-1], "Z"]
    return point("T2", frame=frame, columns={"covariates": covariates, "strata": ["Z"]}).single()


@pytest.mark.parametrize("name", BORROWED)
def test_an_unmeasured_fit_borrows_no_verdict(name: str) -> None:
    instrument, rule, build, (conditions, plain) = BORROWED[name]
    reading = resolve(instrument, rule, build())
    assert reading.rung == "L0" and not reading.licensed
    assert reading.sentence.endswith(f"This fit differs on {_joined(conditions)}.")
    assert reading.plain.endswith(f"it has {_joined(plain)}.")


def _joined(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


@pytest.mark.parametrize(
    ("build", "estimand", "conditions"),
    [
        (lambda: point("T1", weights=_weights(N)).single(), "ate", WEIGHTED),
        (lambda: dose(weights=True), band_study.CELLS["PJ1"].estimand, WEIGHTED),
        (
            lambda: dose(larger_shift()),
            band_study.CELLS["PJ1"].estimand,
            target("band-capped shift +1.5 and natural course"),
        ),
        (lambda: panel(weights=True), band_study.CELLS["LJ1"].estimand, WEIGHTED),
    ],
    ids=["T1-weighted", "PJ1-weighted", "PJ1-larger-shift", "LJ1-weighted"],
)
def test_a_placebo_outside_its_study_keeps_its_numbers(
    build: Callable[[], Any], estimand: str, conditions: tuple[list[str], list[str]]
) -> None:
    report = quietly(refute)(
        build(), estimand=estimand, tests=("placebo",), n_replicates=20, random_state=11
    )
    test = report["placebo"]
    assert test.rung == "L0" and test.passed is None
    with pytest.raises(TypeError):
        bool(report)
    assert math.isfinite(test.statistic) and math.isfinite(test.statistic_pvalue)
    assert f"This fit differs on {conditions[0][0]}." in test.scope_sentence


@pytest.mark.parametrize(
    ("cell", "label", "settings"),
    [
        ("O1", "ate", {"weights": True}),
        ("O1", "ate", {"targeting": "one_step"}),
        ("O2", "cde_z1", {"nuisance_bound": 0.45}),
        ("O5", "plus1", {"weights": True}),
        ("O5", "plus1", {"policies": [O5_NATURAL, O5_LARGER]}),
    ],
    ids=["O1-weighted", "O1-one-step", "O2-nuisance-bound", "O5-weighted", "O5-larger-shift"],
)
def test_a_limit_outside_its_study_is_descriptive(
    cell: str, label: str, settings: dict[str, Any]
) -> None:
    result, name = ovb(cell, label, **settings)
    bounds = omitted_variable_bounds(result, name, cf_y=0.3, cf_d=0.2, rho=1.0)
    assert bounds.limit_descriptive
    assert bounds.limit_reading is not None and bounds.limit_reading.rung == "L0"
    assert math.isfinite(bounds.lower) and math.isfinite(bounds.upper)
