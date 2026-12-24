"""Every setting of a fit that a calibrated row covers has a home (X322).

A row covers a fit by the axes of :class:`~cleverly.validation._interpretation.CalibrationScope`.
A setting that no axis holds could change the statistic a verdict reads and still borrow the
verdict. So :data:`HOMES` lists each constructor parameter and each argument of ``fit`` of every
class that a row names, with what holds it:

* an axis of the scope;
* the learners, which are no axis because the rows rest on a rate condition;
* the status of the interval, which the rows restrict;
* a refusal by the class;
* nothing, because the setting does not reach the statistic.

A new parameter fails the first test until it is listed. An entry that is not an axis or a
learner carries a :class:`Witness`, a real fit with a value that binds, unless the setting only
sets a seed, a record, a band or a resource.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any, Final

import numpy as np
import pandas as pd
import pytest

from cleverly import CaseControl
from cleverly.data import CausalData, ReplicateDesign
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.interventions import Support
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    ParametricGFormula,
    SequentialGComputation,
    SequentialIPW,
    StructuralNestedMean,
    SurvivalDRTMLE,
)
from cleverly.survival import ContinuousLongitudinalTMLE, ContinuousSurvivalTMLE
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    CalibrationScope,
    fit_configuration,
)
from tests.studies import canonical_point_survival_hazard as hazard_study
from tests.studies import longitudinal_calibration as path_study
from tests.studies import missingness_tilt_inference as tilt_study
from tests.studies import refuter_calibration_band as band_study
from tests.studies import refuter_calibration_continuous_survival as survival_study
from tests.studies import refuter_calibration_longitudinal as panel_study
from tests.studies import refuter_calibration_point as point_study

pytestmark = pytest.mark.xdist_group("verdict_setting_homes")


# ---- the measured fits, with named changes --------------------------------------------------


def parameters(cls: type, method: str = "__init__") -> dict[str, Any]:
    """The parameters of ``cls``, with those of its bases where it forwards ``**kwargs``.

    ``**refused`` collects the keywords that a class names only to refuse, so it is no
    parameter.
    """
    found: dict[str, Any] = {}
    for base in cls.__mro__:
        if method not in vars(base):
            continue
        declared = inspect.signature(vars(base)[method]).parameters
        for name, item in declared.items():
            if name != "self" and item.kind not in (item.VAR_KEYWORD, item.VAR_POSITIONAL):
                found.setdefault(name, item.default)
        if "kwargs" not in declared:
            break
    return found


#: A keyword that the constructor of a cell's class refuses, though the instance holds it.
_UNSET: Final[Mapping[str, tuple[str, ...]]] = {"B2": ("outcome_learner", "pseudo_learner")}


def rebuilt(estimator: Any, cell: str, settings: Mapping[str, Any]) -> Any:
    """A new estimator with the settings of ``estimator`` and the named changes.

    Built through the constructor, so a value that the class refuses is refused here.
    """
    keywords: dict[str, Any] = {}
    for name, default in parameters(type(estimator)).items():
        if name in _UNSET.get(cell, ()) or not hasattr(estimator, name):
            continue
        value = getattr(estimator, name)
        plain = isinstance(value, (bool, int, float, str, tuple, type(None)))
        if not (value is default or (plain and value == default)):
            keywords[name] = value
    return type(estimator)(**{**keywords, **settings})


def _cell(cell: str, n: int | None) -> tuple[Any, pd.DataFrame, dict[str, Any], str]:
    """The estimator, the draw, the arguments of ``fit`` and the estimand of one study cell."""
    if cell in point_study.CELLS:
        spec = point_study.CELLS[cell]
        columns: dict[str, Any] = {
            "outcome": "Y",
            "treatment": "A",
            "covariates": list(point_study.COVARIATES),
        }
        if cell == "D1":
            columns["treatment_probabilities"] = {0.0: "p0", 1.0: "p1"}
        frame = point_study.draw_law(spec.family, n or point_study.N, 7)
        return point_study.estimator(spec, 8), frame, columns, "ate"
    if cell == "PJ1":
        columns = {
            "outcome": "Y",
            "treatment": "A",
            "covariates": ["W1", "W2"],
            "treatment_support": Support(band_study.point_lower, band_study.point_upper),
        }
        spec_ = band_study.CELLS[cell]
        return (
            band_study.estimator(spec_, 3),
            band_study.draw_point(2_000, 5),
            columns,
            (spec_.estimand),
        )
    if cell == "LJ1":
        columns = {
            "continuous_treatment": band_study.PANEL_SUPPORTS,
            **band_study.PANEL_COLUMNS,
        }
        spec_ = band_study.CELLS[cell]
        return (
            band_study.estimator(spec_, 3),
            band_study.draw_panel(2_000, 5),
            columns,
            (spec_.estimand),
        )
    if cell in panel_study.CELLS:
        declared = panel_study.CELLS[cell]
        frame = panel_study.draw_law(declared.law, panel_study.N, 7)
        columns = dict(panel_study.COLUMNS[declared.law])
        return panel_study.estimator(declared, 3), frame, columns, declared.estimand
    if cell == "TILT":
        frame = tilt_study.draw_scenario(tilt_study.WEIGHTED, 4_000, 0)[0]
        columns = {
            "outcome": "Y",
            "treatment": "A",
            "covariates": ["W1", "W2"],
            "delta": "Delta",
            "weights": "wt",
        }
        return tilt_study.estimator(tilt_study.WEIGHTED), frame, columns, "ate"
    if cell == "SD":
        scenario = next(iter(hazard_study.SCENARIOS))
        law = hazard_study.SCENARIOS[scenario]
        drawn = law.container(hazard_study.draw_from_seed(scenario, 600, 5)[0])
        guarded = SurvivalDRTMLE(
            hazard_study.REGIMENS,
            reference=hazard_study.REFERENCE,
            guard=(),
            n_folds=1,
            random_state=0,
            **hazard_study.primary_learners(),
        )
        return guarded, drawn, {}, hazard_study.ESTIMANDS[scenario][-1]
    assert cell == "CS"
    columns = {
        "time": "time",
        "event": "event",
        "treatment": "Z",
        "baseline": list(survival_study.law.BASELINE),
    }
    frame = survival_study.draw_law("size", survival_study.N, 7)
    return survival_study.estimator(3), frame, columns, survival_study.ESTIMANDS["c1_t1.12"]


def _run(estimator: Any, frame: Any, columns: Mapping[str, Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(frame, **columns)
    return result.single() if hasattr(result, "single") else result


@functools.cache
def _measured(cell: str, n: int | None) -> tuple[Any, str]:
    estimator, frame, columns, estimand = _cell(cell, n)
    return _run(estimator, frame, columns), estimand


@dataclass(frozen=True)
class Witness:
    """A fit of one study cell with a value of the setting that binds.

    Parameters
    ----------
    cell : str
        The study cell.
    settings, columns : mapping
        The changes to the constructor and to the arguments of ``fit``.
    n : int or None
        The rows of the draw, when fewer than the study's show the same thing.
    prepare : callable or None
        Changes the frame before the fit.
    """

    cell: str
    settings: Mapping[str, Any] = field(default_factory=dict)
    columns: Mapping[str, Any] = field(default_factory=dict)
    n: int | None = None
    prepare: Callable[[pd.DataFrame], pd.DataFrame] | None = None

    def fit(self) -> tuple[Any, Any, str]:
        """The measured fit, the changed one and the estimand both report."""
        result, estimand = _measured(self.cell, self.n)
        estimator, frame, columns, _ = _cell(self.cell, self.n)
        if self.prepare is not None:
            frame = self.prepare(frame)
        changed = rebuilt(estimator, self.cell, self.settings)
        return result, _run(changed, frame, {**columns, **self.columns}), estimand


# ---- the homes ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Home:
    """What holds one setting.

    Parameters
    ----------
    kind : str
        ``"axis"``, ``"reading"``, ``"learner"``, ``"status"``, ``"refused"``, ``"none"``,
        ``"computing"`` or ``"data"``.
    reason : str
        The scope field of an axis, or of a value that the reading passes. Otherwise why the setting needs none.
    witness : Witness or None
        The fit that shows it.
    tolerance : float
        How far a ``"none"`` may move the estimate, in standard errors, and the standard
        error, relative to itself.
    """

    kind: str
    reason: str
    witness: Witness | None = None
    tolerance: float = 1e-6


def axis(name: str, witness: Witness | None = None) -> Home:
    return Home("axis", name, witness)


def status(reason: str, witness: Witness) -> Home:
    return Home("status", reason, witness)


def refused(reason: str, witness: Witness) -> Home:
    return Home("refused", reason, witness)


def nothing(reason: str, witness: Witness, tolerance: float = 1e-6) -> Home:
    return Home("none", reason, witness, tolerance)


def computing(reason: str) -> Home:
    return Home("computing", reason)


def data(reason: str) -> Home:
    return Home("data", reason)


LEARNER = Home("learner", "a learner, which the rows leave open under the rate condition")
SEED = computing("a seed, whose draws the size cells average over")
RECORD = computing("a label or a kept object")
RESOURCE = computing("time and memory")
BAND = computing("the simultaneous band and the bootstrap summary, which no reading takes")

#: The only settings that may say ``computing``, so that a setting of the estimate cannot.
COMPUTING: Final = frozenset(
    {
        "random_state",
        "run_id",
        "keep_learners",
        "n_jobs",
        "threads_per_fit",
        "max_memory_bytes",
        "simultaneous",
        "n_multiplier",
        "multiplier_kind",
        "band_scale",
        "band_reference",
        "n_bootstrap",
        "bootstrap_resampling",
        "bootstrap_interval",
    }
)
SHARED: Final[dict[str, Home]] = {
    "random_state": SEED,
    "run_id": RECORD,
    "keep_learners": RECORD,
    "n_jobs": RESOURCE,
    "threads_per_fit": RESOURCE,
    "max_memory_bytes": RESOURCE,
    "simultaneous": BAND,
    "n_multiplier": BAND,
    "multiplier_kind": BAND,
    "band_scale": BAND,
    "band_reference": BAND,
    "n_bootstrap": BAND,
    "bootstrap_resampling": BAND,
    "bootstrap_interval": BAND,
}


def W(cell: str, n: int | None = None, **settings: Any) -> Witness:
    return Witness(cell, settings, n=n)


def C(cell: str, **columns: Any) -> Witness:
    return Witness(cell, columns=columns)


PHASES = Witness(
    "TILT",
    columns={"phase_two": "S", "sampling_probability": "p"},
    prepare=lambda frame: frame.assign(
        p=0.8, S=(np.random.default_rng(1).random(len(frame)) < 0.8).astype(float)
    ),
)
TWO_PHASE = refused(
    "a tilt of a two-phase sample is refused, and every other row is unweighted", PHASES
)
CLUSTERS = refused(
    "it needs id=, and no row of the class covers a clustered fit",
    W("T1", cluster_variance="jackknife"),
)

LEVEL = "the level of the intervals, and no reading of the class is of an interval"
#: An ``evalue_limit`` row reads the end of the fit's interval, so the reading passes the fit's
#: level and the ``levels`` axis restricts it. ``ovb_limit`` and ``msm_bound_limit`` read the
#: ``level=`` of the call, which is no setting of the fit.
#: ``tests/unit/test_sensitivity_limit_causes.py`` holds the witnesses.
LIMIT_LEVEL = Home("reading", "levels")

POINT: Final[dict[str, Home]] = SHARED | {
    "outcome_learner": LEARNER,
    "treatment_learner": LEARNER,
    "missingness_learner": LEARNER,
    "intermediate_learner": LEARNER,
    "learner_folds": LEARNER,
    "family": axis("outcome_families"),
    "fluctuation": axis("procedures", W("T1", fluctuation="linear")),
    "targeting": axis("procedures", W("T1", targeting="one_step")),
    "alpha": axis("procedures", W("T1", alpha=0.99)),
    "target_weights": axis("procedures", W("T1", target_weights=True)),
    "tol": axis("procedures", W("T1", tol=0.1)),
    "max_iter": axis("procedures", W("T1", max_iter=1)),
    "stopping": axis("procedures", W("T1", stopping="sample_size")),
    "step_bound": nothing(
        "a converged walk solves the same equation; one that did not reads looser targeting",
        W("T1", step_bound=0.01),
    ),
    "step_search": axis("procedures", W("T1", step_bound=0.5, step_search=False)),
    "iterate": nothing("a converged walk ends at its best iterate", W("T1", iterate="best")),
    "step_size": nothing("only one-step targeting reads it", W("T1", step_size=0.1)),
    "cross_fit": axis("cross_fitting"),
    "n_folds": axis("cross_fitting", W("T1", n_folds=3)),
    "repeats": axis("cross_fitting", W("T1", repeats=2)),
    "targeting_scheme": axis("targeting_schemes", W("T1", targeting_scheme="fold")),
    "cv_evaluation": axis("procedures", W("T1", cv_evaluation=True)),
    "outcome_by_arm": axis("procedures", W("T1", outcome_by_arm=True)),
    "stratify_folds": refused("a split takes no other value", W("T1", stratify_folds="treatment")),
    "split_plan": nothing(
        "a fit takes only a plan that the random partition drew",
        Witness("T1", {"split_plan": "own"}),
    ),
    "g_bounds": axis("procedures", W("T1", g_bounds=(0.4, 0.6))),
    "calibrate_propensity": axis("procedures", W("T1", calibrate_propensity=False)),
    "nuisance_bound": axis("procedures", W("TILT", nuisance_bound=0.45)),
    "screen_treatment": axis("procedures", W("T1", screen_treatment=True)),
    "min_retain": nothing("only the treatment screen reads it", W("T1", min_retain=5)),
    "q_bounds": nothing(
        "the declared range of the outcome is part of the law",
        W("T1", q_bounds=(-60.0, 60.0)),
        1e-3,
    ),
    "conditional_form": refused(
        "it needs a declared mechanism, and every ATT row has an estimated one",
        W("T1", conditional_form="known_score"),
    ),
    "estimands": axis("estimand_kinds"),
    "interventions": axis("targets"),
    "policies": axis("targets"),
    "msm": axis("targets"),
    "reference": axis("targets"),
    "incremental": axis("estimand_kinds"),
    "effect_modification": axis("estimand_kinds"),
    "learned_rule": axis("rule_learners"),
    "density_bins": refused(
        "the classifier route refuses it, and a declared atom is its own bin on the density "
        "route (test_the_bins_of_declared_atoms_change_nothing)",
        W("PJ1", density_bins=5),
    ),
    "ratio": axis("ratio_routes"),
    "alpha_sig": LIMIT_LEVEL,
    "cluster_variance": CLUSTERS,
    "replicate_variance": refused(
        "it needs replicate weights, whose groups are clusters, and no row of the class covers "
        "a clustered fit (test_a_replicate_design_is_a_clustered_fit)",
        W("TILT", replicate_variance="refit"),
    ),
    "sampling_learner": TWO_PHASE,
    "phase_one_learner": TWO_PHASE,
    "sampling_bounds": TWO_PHASE,
}

POINT_FIT: Final[dict[str, Home]] = {
    "data": data("the rows"),
    "outcome": data("a column"),
    "treatment": data("a column"),
    "covariates": data("columns; the rows restrict their number"),
    "delta": axis("coarsened"),
    "treatment_delta": axis("coarsened"),
    "weights": axis("weighted"),
    "weights_type": refused(
        "only probability weights are taken", C("T1", weights_type="frequency")
    ),
    "weights_estimated": axis("procedures", C("TILT", weights_estimated=True)),
    "id": axis("clusters_min"),
    "intermediate": axis("procedures"),
    "strata": axis("procedures"),
    "treatment_kind": axis("treatment_kinds"),
    "treatment_probabilities": axis("known_mechanism"),
    "mechanism_law": axis("known_mechanism"),
    "treatment_covariates": Home(
        "learner", "the same as a treatment learner that drops the other columns"
    ),
    "continuous_treatment": axis("treatment_kinds"),
    "dose_atoms": data("the point masses of the law"),
    "treatment_support": axis("targets"),
    "phase_two": TWO_PHASE,
    "phase_one": TWO_PHASE,
    "sampling_probability": TWO_PHASE,
    "certain": TWO_PHASE,
    "case_control": axis("weighted", C("T2", case_control=CaseControl(0.2))),
}

COLLABORATIVE: Final[dict[str, Home]] = POINT | {
    "strategy": axis("methods"),
    "oat_design": refused("only the oat strategy takes it", W("C1", oat_design="shared")),
    "preorder": refused(
        "only the ordered strategy takes it", W("C1", preorder="partial_correlation")
    ),
    "ordering": refused("only the ordered strategy takes it", W("C1", ordering="logistic")),
    "candidates": refused("only the discrete strategy takes it", W("C1", candidates=(("W1",),))),
    "lambdas": refused("only two other strategies take it", W("C1", lambdas=(0.1,))),
    "treatment_candidates": refused(
        "only two other strategies take it", W("C1", treatment_candidates=(1,))
    ),
    "loss": axis("procedures", W("C1", 500, loss="squared")),
    "penalty": axis("procedures", W("C1", 500, penalty=False)),
    "selection_folds": axis("procedures", W("C1", 500, selection_folds=3)),
    "selection_inner_folds": axis("procedures", W("C1", 500, selection_inner_folds=3)),
    "selection_estimand": axis(
        "procedures", W("C1", 500, selection_estimand="ey", estimands=("ate", "ey"))
    ),
    "patience": axis("procedures", W("C1", 500, patience=1)),
    "selection_split": axis("procedures", W("C1", 500, selection_split=np.arange(500) % 5)),
    "calibrate_propensity": nothing(
        "the class does not calibrate", W("C1", 500, calibrate_propensity=False)
    ),
}

DOUBLY_ROBUST: Final[dict[str, Home]] = POINT | {
    "guard": axis("procedures", W("D2", guard=("Q",))),
    "reduction": axis("procedures", W("D2", reduction="bivariate")),
    "reduced_crossfit": axis("procedures", W("D2", reduced_crossfit="foldwise")),
    "reduced_outcome_learner": LEARNER,
    "reduced_treatment_learner": LEARNER,
    "reduced_mechanism_residual_learner": LEARNER,
    "update_order": axis("procedures", W("D2", update_order="benkeser")),
    "max_outer": axis("procedures", W("D2", max_outer=1)),
    "evaluation": nothing(
        "a companion sample that enters no fit",
        W("D2", evaluation=point_study.draw_law("binomial", 200, 99)),
    ),
    "randomized": nothing("only a fit with missing outcomes reads it", W("D2", randomized=True)),
    "calibrate_propensity": nothing(
        "the class does not calibrate", W("D2", calibrate_propensity=False)
    ),
}

LONGITUDINAL: Final[dict[str, Home]] = SHARED | {
    "regimens": axis("targets"),
    "reference": axis("targets"),
    "horizons": nothing("each node's walk is its own", W("L1", horizons=[2])),
    "restricted_horizons": nothing(
        "a restricted mean beside a risk is another estimand",
        W("L1", restricted_horizons=(2,)),
    ),
    "msm": axis("estimand_kinds"),
    "outcome_learner": LEARNER,
    "pseudo_learner": LEARNER,
    "treatment_learner": LEARNER,
    "censoring_learner": LEARNER,
    "competing_learner": LEARNER,
    "learner_folds": LEARNER,
    "joint_learner": axis("procedures"),
    "joint_initial": refused("only a joint learner takes it", W("L1", joint_initial="stack")),
    "n_folds": axis("cross_fitting", W("L1", n_folds=3)),
    "repeats": axis("cross_fitting", W("L1", repeats=2)),
    "g_bounds": axis("procedures", W("L1", g_bounds=(0.4, 1.0))),
    "q_bounds": nothing(
        "the declared range of the outcome is part of the law", W("S1", q_bounds=(-60.0, 60.0))
    ),
    "alpha": axis("procedures", W("L1", alpha=0.9)),
    "tol": axis("procedures", W("L1", tol=0.1)),
    "max_iter": axis("procedures", W("L1", max_iter=1)),
    "stopping": axis("procedures", W("L1", stopping="sample_size")),
    "step_bound": nothing(
        "a converged walk solves the same equation; one that did not reads looser targeting",
        W("L1", step_bound=0.5),
    ),
    "step_search": axis("procedures", W("L1", step_bound=0.5, step_search=False)),
    "iterate": nothing("a converged walk ends at its best iterate", W("L1", iterate="best")),
    "step_size": nothing("only one-step hazard targeting reads it", W("L1", step_size=0.1)),
    "survival_model": axis("survival_models"),
    "targeting": axis("targeting_schemes"),
    "isotonic": axis("procedures", W("L1", isotonic=True)),
    "hazard_pooling": axis("procedures"),
    "node_bounds": axis("procedures", W("L1", node_bounds={1: (0.0, 0.9)})),
    "density_bins": refused("the classifier route refuses it", W("LJ1", density_bins=5)),
    "ratio": axis("ratio_routes"),
    "ratio_trim": status("a trimmed ratio has its own status", W("LJ1", ratio_trim=0.9)),
    "variance": refused(
        "a cross-fitted fit and a survival fit refuse the policy-weighted variance",
        W("L1", variance="policy_weighted"),
    ),
    "cluster_variance": refused(
        "it needs id=, and no row covers a clustered longitudinal fit",
        W("L1", cluster_variance="jackknife"),
    ),
    "replicate_variance": refused(
        "it needs replicate weights, and every longitudinal row is unweighted",
        W("L1", replicate_variance="refit"),
    ),
    "alpha_sig": LIMIT_LEVEL,
}

LONGITUDINAL_FIT: Final[dict[str, Home]] = {
    "data": data("the rows"),
    "outcome": data("columns"),
    "treatment": axis("decisions"),
    "baseline": data("columns; the rows restrict their number"),
    "time_varying": data("columns; the rows restrict their number"),
    "censoring": axis("coarsened"),
    "id": axis("clusters_min"),
    "weights": axis("weighted"),
    "weights_type": refused(
        "only probability weights are taken", C("L1", weights_type="frequency")
    ),
    "weights_estimated": nothing(
        "it qualifies weights, and every longitudinal row is unweighted",
        C("L1", weights_estimated=True),
    ),
    "family": axis("outcome_families"),
    "continuous_treatment": axis("treatment_kinds"),
    "treatment_probabilities": axis("known_mechanism"),
    "censoring_probabilities": axis("known_mechanism"),
    "mechanism_law": axis("known_mechanism"),
    "dose_atoms": data("the point masses of the law"),
    "eliminate": axis("procedures"),
}


def _for(cell: str, homes: Mapping[str, Home], names: tuple[str, ...]) -> dict[str, Home]:
    """The homes of ``names`` with their witnesses moved to a cell of another class."""
    out = {}
    for name in names:
        witness = homes[name].witness
        assert witness is not None
        out[name] = replace(homes[name], witness=replace(witness, cell=cell))
    return out


SEQUENTIAL_DR: Final = LONGITUDINAL | {
    "horizons": refused("the end-of-study outcome has one time", W("S1", horizons=[2])),
    "ratio": nothing("a discrete node has no ratio to estimate", W("S1", ratio="classifier")),
    "density_bins": nothing("a discrete node has no density to bin", W("S1", density_bins=5)),
    "ratio_trim": refused(
        "a static plan leaves zero ratios, which a trim refuses", W("S1", ratio_trim=0.5)
    ),
    **_for("S1", LONGITUDINAL, ("g_bounds", "n_folds", "repeats", "variance")),
    "alpha_sig": nothing(LEVEL, W("S1", alpha_sig=0.2)),
}
INCREMENTAL: Final = LONGITUDINAL | {
    "horizons": refused("the end-of-study outcome has one time", W("I1", horizons=[2])),
    **_for("I1", LONGITUDINAL, ("g_bounds", "q_bounds", "n_folds", "repeats", "variance")),
    "alpha_sig": nothing(LEVEL, W("I1", alpha_sig=0.2)),
}


def _baseline(cell: str) -> dict[str, Home]:
    """The settings of an in-sample baseline, which targets nothing and draws no split."""
    in_sample = {
        name: refused("the class fits in sample", W(cell, **{name: value}))
        for name, value in {"n_folds": 5, "repeats": 3}.items()
    }
    untargeted = {
        name: refused("the class fits no fluctuation", W(cell, **{name: value}))
        for name, value in {
            "alpha": 0.9,
            "tol": 0.1,
            "max_iter": 1,
            "stopping": "sample_size",
            "step_bound": 0.1,
            "step_search": False,
            "iterate": "best",
            "node_bounds": {1: (0.0, 0.9)},
            "ratio_trim": 0.5,
            "variance": "policy_weighted",
        }.items()
    }
    return (
        LONGITUDINAL
        | in_sample
        | untargeted
        | {
            "horizons": refused("the end-of-study outcome has one time", W(cell, horizons=[2])),
            "ratio": nothing("a discrete node has no ratio", W(cell, ratio="classifier")),
            "density_bins": nothing("a discrete node has no density", W(cell, density_bins=5)),
            **_for(cell, LONGITUDINAL, ("g_bounds", "q_bounds")),
            "alpha_sig": nothing(LEVEL, W(cell, alpha_sig=0.2)),
        }
    )


_WEIGHTING: Final = _baseline("B2") | {
    "normalization": axis("procedures", W("B2", normalization="horvitz_thompson")),
    "ratio": refused("the class estimates no ratio", W("B2", ratio="classifier")),
    "density_bins": refused("the class estimates no density", W("B2", density_bins=5)),
}
STRUCTURAL: Final[dict[str, Home]] = SHARED | {
    "regimens": axis("targets"),
    "reference": axis("targets"),
    "blip_features": axis("procedures", W("SN1", blip_features={1: ["W1"], 2: ["W1"]})),
    "outcome_learner": LEARNER,
    "treatment_learner": LEARNER,
    "regression_learner": LEARNER,
    "learner_folds": LEARNER,
    "n_folds": axis("cross_fitting", W("SN1", n_folds=10, repeats=5)),
    "repeats": axis("cross_fitting", W("SN1", n_folds=10, repeats=5)),
    "positivity_margin": nothing("it sets a warning", W("SN1", positivity_margin=0.3)),
    "min_eigenvalue": refused("it sets a refusal", W("SN1", min_eigenvalue=5.0)),
    "alpha_sig": nothing(LEVEL, W("SN1", alpha_sig=0.2)),
    **{
        name: refused("the class has no use for it", W("SN1", **{name: value}))
        for name, value in {
            "msm": 1,
            "pseudo_learner": 1,
            "censoring_learner": 1,
            "horizons": [1],
        }.items()
    },
}

SURVIVAL: Final[dict[str, Home]] = SHARED | {
    "horizons": axis("procedures"),
    "restricted_horizons": axis("procedures", W("CS", restricted_horizons=(1.12,))),
    "arms": data("the labels of the two arms"),
    "reference": data("the arm a contrast subtracts, which sets the sign"),
    "causes": axis("causes"),
    "cross_fit": axis("cross_fitting"),
    "n_folds": axis("cross_fitting"),
    "learner_folds": LEARNER,
    "hazard_library": LEARNER,
    "censoring_library": LEARNER,
    "treatment_learner": LEARNER,
    "norm": axis("procedures", W("CS", norm="euclidean")),
    "step_size": axis("procedures", W("CS", step_size=0.05)),
    "tilt": axis("procedures", W("CS", tilt="factual")),
    "tol": axis("procedures", W("CS", tol=0.5)),
    "max_iter": axis("procedures", W("CS", max_iter=1)),
    "g_bounds": axis("procedures", W("CS", g_bounds=0.2)),
    "variance": axis("variances"),
    "alpha": nothing("the level of the intervals", W("CS", alpha=0.2)),
}
SURVIVAL_FIT: Final[dict[str, Home]] = {
    name: data("the rows and their columns")
    for name in ("data", "time", "event", "treatment", "baseline")
}

#: No setting of the targeting reaches a path reading: the clocks hold the initial intensities.
#: ``test_the_path_clocks_read_no_targeting_setting`` is the witness of every entry.
CLOCKS = data("the clocks are read before any targeting")
PATHS: Final[dict[str, Home]] = SHARED | {
    "horizons": axis("observed_share_range"),
    "regimens": data("they set the visit cap, and every cell ran always and never"),
    "reference": data("the plan a contrast subtracts, which no clock reads"),
    "causes": axis("causes"),
    "cross_fit": axis("cross_fitting"),
    "n_folds": axis("cross_fitting"),
    "hazard_library": LEARNER,
    "visit_library": LEARNER,
    "censoring_library": LEARNER,
    "learner_folds": LEARNER,
    "treatment_learner": LEARNER,
    "continuation_learner": LEARNER,
    **dict.fromkeys(("norm", "g_bounds", "max_iter", "step_size", "tol", "alpha"), CLOCKS),
}
PATHS_FIT: Final[dict[str, Home]] = {
    name: data("the rows and their columns")
    for name in (
        "data",
        "id",
        "start",
        "stop",
        "event",
        "treatment",
        "baseline",
        "time_varying",
        "decision",
        "resolution",
        "strict",
    )
}
#: ``SurvivalDRTMLE`` reads a row only with no guard, when it is ``LTMLE``.
GUARDED: Final[dict[str, Home]] = LONGITUDINAL | {
    "guard": axis("methods"),
    **{
        name: refused("a setting of the point DRTMLE", W("SD", **{name: value}))
        for name, value in {
            "reduction": "bivariate",
            "reduced_outcome_learner": 1,
            "reduced_treatment_learner": 1,
            "reduced_mechanism_residual_learner": 1,
            "reduced_crossfit": "pooled",
            "update_order": "benkeser",
            "evaluation": 1,
            "randomized": True,
        }.items()
    },
}

HOMES: Final[dict[type, tuple[dict[str, Home], dict[str, Home]]]] = {
    TMLE: (POINT, POINT_FIT),
    CTMLE: (COLLABORATIVE, POINT_FIT),
    DRTMLE: (DOUBLY_ROBUST, POINT_FIT),
    LTMLE: (LONGITUDINAL, LONGITUDINAL_FIT),
    SDR: (SEQUENTIAL_DR, LONGITUDINAL_FIT),
    IPSI: (INCREMENTAL, LONGITUDINAL_FIT),
    SequentialGComputation: (_baseline("B1"), LONGITUDINAL_FIT),
    SequentialIPW: (_WEIGHTING, LONGITUDINAL_FIT),
    ParametricGFormula: (
        _baseline("B3")
        | {
            "n_draws": axis("procedures", W("B3", n_draws=2)),
            "n_derivative_draws": axis("procedures", W("B3", n_derivative_draws=2)),
            "covariate_types": LEARNER,
            "covariate_learner": LEARNER,
            "hazard_learner": LEARNER,
        },
        LONGITUDINAL_FIT,
    ),
    StructuralNestedMean: (
        STRUCTURAL,
        LONGITUDINAL_FIT
        | {
            "weights_estimated": status(
                "estimated weights have their own status", C("SN1", weights_estimated=True)
            )
        },
    ),
    SurvivalDRTMLE: (GUARDED, LONGITUDINAL_FIT),
    ContinuousSurvivalTMLE: (SURVIVAL, SURVIVAL_FIT),
    ContinuousLongitudinalTMLE: (PATHS, PATHS_FIT),
}


def unlisted(cls: type, homes: tuple[Mapping[str, Home], Mapping[str, Home]]) -> list[str]:
    """The parameters of ``cls`` and of its ``fit`` that have no home."""
    settings, columns = homes
    return [
        *(name for name in parameters(cls) if name not in settings),
        *(f"fit({name}=)" for name in parameters(cls, "fit") if name not in columns),
    ]


# ---- the list -------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", HOMES, ids=lambda cls: cls.__name__)
def test_every_setting_has_a_home(cls: type) -> None:
    assert unlisted(cls, HOMES[cls]) == []


def test_a_new_or_unlisted_setting_is_caught() -> None:
    class Later(TMLE):
        def __init__(self, *, shrinkage: float = 0.0, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.shrinkage = shrinkage

        def fit(self, data: Any, *, offset: Any = None, **kwargs: Any) -> Any:
            return super().fit(data, **kwargs)

    assert unlisted(Later, HOMES[TMLE]) == ["shrinkage", "fit(offset=)"]
    settings, columns = HOMES[TMLE]
    without = {name: home for name, home in settings.items() if name != "alpha"}
    assert unlisted(TMLE, (without, columns)) == ["alpha"]


def test_the_list_covers_every_class_that_a_row_names() -> None:
    named = {
        method.split("[")[0]
        for row in VERDICT_EVIDENCE
        if not row.exact
        for method in row.scope.methods or ()
    }
    assert named | {"SurvivalDRTMLE"} == {cls.__name__ for cls in HOMES}


def _entries() -> list[tuple[str, Home]]:
    out = []
    for cls, groups in HOMES.items():
        for group, method in zip(groups, ("__init__", "fit"), strict=True):
            for name in parameters(cls, method):
                out.append((f"{cls.__name__}.{name}", group[name]))
    return out


#: The procedure settings whose binding fit is a case of another module. The case of
#: ``joint_learner`` is a stand-in, because the network needs ``torch``.
RECORDED_ELSEWHERE: Final = {
    "intermediate": "test_verdict_limits",
    "strata": "test_verdict_limits",
    "horizons": "test_verdict_limits",
    "joint_learner": "test_longitudinal_verdict_scope",
    "hazard_pooling": "test_longitudinal_verdict_scope",
    "eliminate": "test_longitudinal_verdict_scope",
}


def test_every_limit_row_restricts_its_level() -> None:
    rows = [row for row in VERDICT_EVIDENCE if row.instrument.endswith(("_limit", "_interval"))]
    assert {row.instrument for row in rows} >= {"evalue_limit", "ovb_limit", "msm_bound_limit"}
    assert not [(row.instrument, row.rule) for row in rows if row.scope.levels is None]


def test_every_entry_is_an_axis_or_says_why_not() -> None:
    fields_ = {item.name for item in fields(CalibrationScope)}
    for label, home in _entries():
        name = label.split(".")[1]
        if home.kind == "axis":
            assert home.reason in fields_, label
            # Every setting that a procedure text holds has a fit that moves the text, here or in
            # the named module.
            if home.reason == "procedures" and home.witness is None:
                assert name in RECORDED_ELSEWHERE, label
        elif home.kind == "reading":
            assert home.reason in fields_ and home is LIMIT_LEVEL and name == "alpha_sig", label
        elif home.kind == "computing":
            assert name in COMPUTING, label
        elif home.kind in ("status", "refused", "none"):
            assert home.reason and home.witness is not None, label
        else:
            assert home.kind in ("learner", "data") and home.reason, label


# ---- the witnesses --------------------------------------------------------------------------


def holds(home: Home) -> bool:
    """Whether the fit of a home's witness shows what the home says."""
    witness = home.witness
    assert witness is not None
    if witness.settings.get("split_plan") == "own":
        plan = _measured(witness.cell, witness.n)[0].split_plan
        assert plan is not None
        witness = replace(witness, settings={"split_plan": plan})
    try:
        before, after, estimand = witness.fit()
    except (ValueError, TypeError, NotImplementedError):
        # Every refusal of the library is one of these: its own errors derive from them.
        return home.kind == "refused"
    one, other = fit_configuration(before, estimand), fit_configuration(after, estimand)
    if home.kind == "status":
        return one.inference != other.inference
    if home.kind == "axis":
        singular = _RECORDED[home.reason]
        return bool(getattr(one, singular) != getattr(other, singular))
    if home.kind != "none":
        return False
    first, second = before.estimates[estimand], after.estimates[estimand]
    scale = first.plugin_std_error
    same_record = replace(one, learners=()) == replace(other, learners=())
    return bool(
        same_record
        and abs(second.psi - first.psi) <= home.tolerance * scale
        and abs(second.plugin_std_error - scale) <= home.tolerance * scale
    )


#: The record of a fit that each scope field with a witness restricts.
_RECORDED: Final = {
    "procedures": "procedure",
    "cross_fitting": "cross_fitting",
    "targeting_schemes": "targeting",
    "ratio_routes": "ratio_route",
    "weighted": "weighted",
}


def _witnessed() -> dict[str, Home]:
    """One entry for each distinct witness."""
    seen: list[Home] = []
    out = {}
    for label, home in _entries():
        if home.witness is not None and home not in seen:
            seen.append(home)
            out[label] = home
    return out


@pytest.mark.parametrize("label", list(_witnessed()))
def test_the_witness_of_an_entry_shows_what_it_says(label: str) -> None:
    assert holds(_witnessed()[label])


def test_a_wrong_home_fails_on_its_witness() -> None:
    """Mutation controls: the settings below relabelled as harmless or as held elsewhere."""
    bounds = POINT["g_bounds"]
    assert bounds.witness is not None and holds(bounds)
    for kind in ("status", "none", "refused"):
        assert not holds(replace(bounds, kind=kind))
    assert not holds(replace(POINT["step_bound"], kind="status"))
    assert not holds(replace(POINT["conditional_form"], kind="none"))


def test_the_bins_of_declared_atoms_change_nothing() -> None:
    """O5's cells: each declared atom is a bin of its own, however many bins are asked for."""
    from tests.studies import ovb_limit_coverage as ovb_study

    law = ovb_study.shift_law
    frame = ovb_study.draw_from_seed("O5", 2_000, 5)[0]
    measured, name = ovb_study.parameter_result("O5", ovb_study.fit("O5", frame), "plus1")
    for bins in (3, 20):
        estimator = ovb_study._estimator(policies=measured.estimator.policies, density_bins=bins)
        result = _run(
            estimator,
            frame,
            {
                "outcome": "Y",
                "treatment": "A",
                "covariates": list(ovb_study.COVARIATES),
                "dose_atoms": law.DOSES,
            },
        )
        assert result[name].psi == pytest.approx(measured[name].psi, rel=1e-9)
        assert result[name].std_error == pytest.approx(measured[name].std_error, rel=1e-9)


def test_a_replicate_design_is_a_clustered_fit() -> None:
    """Replicate weights carry their own variance, even over constant base weights."""
    frame = point_study.draw_law("gaussian", 2_000, 7)
    group = np.arange(len(frame)) % 40
    names = [f"r{index}" for index in range(40)]
    columns = {name: np.where(group == index, 0.0, 40.0 / 39.0) for index, name in enumerate(names)}
    frame = pd.concat([frame.assign(w=1.0), pd.DataFrame(columns, index=frame.index)], axis=1)
    data_ = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=tuple(point_study.COVARIATES),
        weights="w",
        replicates=ReplicateDesign(columns=tuple(names), type="JK1"),
    )
    result = _run(point_study.estimator(point_study.CELLS["T1"], 8), data_, {})
    fit = fit_configuration(result, "ate")
    rows = [
        row
        for row in VERDICT_EVIDENCE
        if (row.instrument, row.rule) == ("placebo", "t") and not row.exact
    ]
    fit = replace(fit, replicates=20, placebo_draw="permute")
    assert not fit.weighted and fit.clusters
    assert rows and all(not row.scope.covers(fit) for row in rows)


def test_the_path_clocks_read_no_targeting_setting() -> None:
    from cleverly.survival.diagnostics import censored_pit

    cell = path_study.CELLS["CF1"]
    frame = path_study.draw(cell.law, 400, 5).frame
    changes = {
        "norm": "euclidean",
        "g_bounds": 0.2,
        "max_iter": 2,
        "step_size": 0.05,
        "tol": 0.5,
        "alpha": 0.2,
    }
    assert {name for name, home in PATHS.items() if home is CLOCKS} == set(changes)
    default = path_study.ct_estimator(cell, 3)
    changed = rebuilt(default, "CF1", changes)
    fits = [_run(item, frame, path_study.laws.CT_COLUMNS) for item in (default, changed)]
    # The settings reach the estimate, and leave every clock alone.
    first, second = (next(iter(result.estimates.values())).psi for result in fits)
    assert first != second
    one, two = (censored_pit(result) for result in fits)
    assert {name: item.p_value for name, item in one.items()} == {
        name: item.p_value for name, item in two.items()
    }
