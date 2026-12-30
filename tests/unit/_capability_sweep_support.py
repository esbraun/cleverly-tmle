"""Builders for the kinds of fit whose capability rows RM23 checks against their calls.

A capability row reads ``available`` before any call. RM23 found rows that read
``available`` while their call then refused, and each such row was a kind of fit that
nobody had asked the row about. :data:`KINDS` names one builder per kind, so every test
that asks a row about a kind asks it about the same fit.

Each builder fits in sample with the explicit linear learners of
:func:`tests.conftest.linear_in_sample`, unless its docstring says otherwise.
:meth:`Kind.build` fits each kind once per process and returns a fresh copy of the
result, so no test reads a facade or a cached report that another test filled.

:func:`problems` is the sweep's instrument, and :data:`MUTATIONS` holds the monkeypatched
defects it must see. Each mutation restores one pre-RM23 answer at the seam its fix added.
"""

from __future__ import annotations

import dataclasses
import functools
import re
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly import (
    CausalStudy,
    IncrementalEffect,
    LearnedRuleValue,
    LongitudinalTreatment,
    MSMProjection,
    ParametricGFormulaMethod,
    PointTreatment,
    RegimeContrast,
    RegimeMean,
    ReplicateDesign,
    SplitPlan,
    TimeToEvent,
    assessment,
)
from cleverly import _exposure_ranking_assessment as ranking_assessment
from cleverly.assessment import (
    CURVE_OPERATIONS,
    AssessmentStatus,
    DiagnosticsFacade,
    Replayability,
    SensitivityFacade,
)
from cleverly.data import CausalData
from cleverly.datasets import (
    make_binary_outcome,
    make_clustered,
    make_instrument,
    make_linear_ate,
    make_longitudinal,
    make_longitudinal_survival,
    make_missing_outcome,
    make_missing_outcome_binary,
    make_multi_arm,
    make_point_survival,
    make_shift_dose,
)
from cleverly.estimators import CTMLE, DRTMLE, TMLE, AdaptiveIPTW
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, InSampleLearnerWarning, Refusal
from cleverly.interventions import Incremental, ModifiedPolicy, Shift, Static
from cleverly.learners import GLM, make_folds
from cleverly.longitudinal import LTMLE, LongitudinalData
from cleverly.msm import MSM
from cleverly.sensitivity import ConfounderStrengthGrid, omitted_variable
from tests import discrete_law, discrete_law_composite, discrete_law_mar, regimes
from tests.conftest import (
    IN_SAMPLE,
    SELECTOR_CONFIGS,
    linear_ctmle,
    linear_drtmle,
    linear_in_sample,
    mean_one_weights,
)
from tests.unit import _known_mechanism_support as known_mechanism
from tests.unit import _learned_rule_support as learned_rule_support
from tests.unit import _mtp_route_kinds as mtp_route_kinds
from tests.unit import _riesz_kinds as riesz_kinds
from tests.unit import _tuned_sweep_kinds as tuned_kinds
from tests.unit._direct_effect_support import COVARIATES as CDE_COVARIATES
from tests.unit._direct_effect_support import cde_frame
from tests.unit._simulated_confounding_support import (
    _GRID,
    _fit_attributable,
    _fit_shift_policies,
)

#: What the combined report writes when an operation it ran raised ``CapabilityError``
#: under a row that said the operation was available.
DECLINED = "the operation declined this request"


def _missing_frame() -> Any:
    """The missing-outcome law the RM23 probes fitted, ``make_missing_outcome(400, 4)``."""
    frame, _ = make_missing_outcome(n=400, seed=4)
    return frame


def _linear_frame() -> Any:
    """The complete-outcome law the RM23 probes fitted, ``make_linear_ate(400, 2)``."""
    frame, _ = make_linear_ate(n=400, seed=2)
    return frame


def fit_ordinary() -> Any:
    """A binary-treatment ATE fit with complete outcomes."""
    return TMLE(**linear_in_sample()).fit(_linear_frame(), outcome="Y", treatment="A").single()


def fit_binary() -> Any:
    """A binary-outcome fit, ``make_binary_outcome(400, 17)``."""
    frame, _ = make_binary_outcome(n=400, seed=17)
    return TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A").single()


def fit_constant_arm_cell() -> Any:
    """A binary fit whose treated arm shows one outcome value, so its estimates withhold.

    Every treated row of ``make_binary_outcome(400, 17)`` takes ``Y = 1``. Each estimate that
    reads the treated arm carries ``"constant_arm_cell_plugin"``, which reports no interval
    and no p-value, and ``ey0`` keeps its range-logit interval.
    """
    frame, _ = make_binary_outcome(n=400, seed=17)
    frame.loc[frame["A"] == 1, "Y"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A").single()


def fit_missing() -> Any:
    """A binary-treatment fit with missing outcomes, which both tilt rows admit."""
    return (
        TMLE(**linear_in_sample())
        .fit(_missing_frame(), outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def _single_estimand(name: str, frame: Any) -> Any:
    return (
        TMLE(**linear_in_sample(estimands=(name,))).fit(frame, outcome="Y", treatment="A").single()
    )


def fit_att() -> Any:
    """A fit that reports the ATT alone (Fix-15: a bare marginal bound reads ``att``)."""
    return _single_estimand("att", _linear_frame())


def fit_atc() -> Any:
    """A fit that reports the ATC alone."""
    return _single_estimand("atc", _linear_frame())


def fit_rr() -> Any:
    """A binary-outcome fit that reports the risk ratio alone, ``make_binary_outcome(400, 17)``."""
    frame, _ = make_binary_outcome(n=400, seed=17)
    return _single_estimand("rr", frame)


def fit_or() -> Any:
    """A binary-outcome fit that reports the odds ratio alone."""
    frame, _ = make_binary_outcome(n=400, seed=17)
    return _single_estimand("or", frame)


def _survival_study_fit(method: Any, n: int = 600, *, mechanisms: bool = True) -> Any:
    from cleverly import RegimeContrast
    from tests.unit.test_survival_drtmle import sample_frame

    study = CausalStudy(
        sample_frame(n, 21, n_times=3),
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )
    effect = study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0"))
    settings: dict[str, Any] = {"outcome_learner": LogisticRegression(max_iter=1000)}
    if mechanisms:
        settings["treatment_learner"] = LogisticRegression(max_iter=1000)
        settings["censoring_learner"] = LogisticRegression(max_iter=1000)
    return effect.estimate(method=method, cross_fit=False, random_state=0, **settings)


def fit_survival_drtmle() -> Any:
    """A drift-corrected survival TMLE (``SurvivalDRTMLE``) through the study layer.

    Its truncation curve and simulated confounding refuse (X62), and the rows say so.
    """
    from cleverly.methods import DRTMLEMethod

    return _survival_study_fit(DRTMLEMethod())


def fit_survival_ctmle() -> Any:
    """A collaborative survival TMLE (``SurvivalCTMLE``) through the study layer."""
    from cleverly.methods import CollaborativeTMLEMethod

    return _survival_study_fit(CollaborativeTMLEMethod(selection_folds=2), n=300, mechanisms=False)


def dose_frame() -> Any:
    """The continuous-dose law of ``make_shift_dose(300, 0)``."""
    frame, _ = make_shift_dose(n=300, seed=0)
    return frame


def outcome_bounds(frame: Any) -> tuple[float, float]:
    """A declared outcome support one unit wider than the observed range of ``frame``."""
    return (float(frame["Y"].min()) - 1.0, float(frame["Y"].max()) + 1.0)


def fit_shift(frame: Any = None, **overrides: Any) -> Any:
    """A capped shift of the continuous dose, in sample unless ``overrides`` say otherwise.

    ``frame`` defaults to :func:`dose_frame`.
    """
    frame = dose_frame() if frame is None else frame
    return (
        TMLE(**linear_in_sample(policies=[Shift(0.5, cap=5.0)], **overrides))
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


def fit_cde() -> Any:
    """The controlled direct effect of :func:`tests.unit._direct_effect_support.cde_frame`.

    The fit reports one result per level of ``Z``, and this is the one at ``Z = 0``.
    """
    return TMLE(**linear_in_sample()).fit(
        cde_frame(),
        outcome="Y",
        treatment="A",
        covariates=CDE_COVARIATES,
        intermediate="Z",
    )[0.0]


def fit_multi_arm() -> Any:
    """A three-arm fit, ``make_multi_arm(600, 0)``."""
    frame, _ = make_multi_arm(n=600, seed=0)
    return TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A").single()


def fit_ctmle_oat() -> Any:
    """A per-arm outcome-adaptive collaborative fit on ``make_instrument(500, 44)``.

    The per-arm design reports no inference (the declared revert of ``ctmle-oat-per-arm``),
    so its rows are the shared design's.
    """
    frame, _ = make_instrument(n=500, seed=44)
    estimator = linear_ctmle("oat", estimands=("ate",))
    return estimator.fit(frame, outcome="Y", treatment="A").single()


def fit_ctmle_oat_shared() -> Any:
    """The shared outcome-adaptive fit on the same frame, which reports no inference."""
    frame, _ = make_instrument(n=500, seed=44)
    estimator = linear_ctmle("oat", estimands=("ate",), oat_design="shared")
    return estimator.fit(frame, outcome="Y", treatment="A").single()


def fit_ctmle_oat_missing() -> Any:
    """A per-arm outcome-adaptive fit with missing outcomes, ``make_missing_outcome(400, 4)``.

    It reports points only, and the missingness tilt reads its full-covariate response
    model, so its rows are the shared design's and both tilt rows.
    """
    estimator = linear_ctmle("oat", estimands=("ate",))
    return estimator.fit(_missing_frame(), outcome="Y", treatment="A", delta="Delta").single()


def fit_msm() -> Any:
    """A linear working-model fit with complete outcomes."""
    return (
        TMLE(**linear_in_sample(msm=MSM.linear()))
        .fit(_linear_frame(), outcome="Y", treatment="A")
        .single()
    )


def fit_regime() -> Any:
    """The three regimes of :mod:`tests.regimes` on the discrete law."""
    return (
        TMLE(**linear_in_sample(interventions=regimes.interventions()))
        .fit(discrete_law.frame(), outcome="Y", treatment="A", covariates=("W",))
        .single()
    )


def fit_learned_rule() -> Any:
    """The fold-evaluated learned-rule fit of :mod:`tests.unit._learned_rule_support`.

    The fit cross-fits in five folds, the fold-evaluated report that the registered
    learned-rule studies measure.  The point rows of the omitted-variable bound run on the
    fit's fold rules, held fixed (X11 part (n)).  The default rule reads every covariate, so
    ``benchmark`` reads unavailable (refusal 2 of X11 (n2)), and the E-value and the
    missingness tilt do too (F27 in ``docs/roadmap.md``).  ``refute`` asks for an explicit estimand, and this direct fit
    records no identification for ``simulated_confounding``, so both read unavailable here.
    The summarize rows and ``truncation_curve`` run.
    """
    return learned_rule_support.fit()


def _projection(scale: str = "difference") -> Any:
    from cleverly.bases import Linear, Modifiers
    from cleverly.effect_modification import EffectModification

    return EffectModification(Linear(["W1"]), Modifiers(["W1"]), scale)  # type: ignore[arg-type]


def _projection_binary_frame() -> Any:
    """``make_binary_outcome(400, 17)`` with a baseline stratum ``V`` and a recording flag."""
    frame, _ = make_binary_outcome(n=400, seed=17)
    rng = np.random.default_rng(3)
    recorded = rng.uniform(size=len(frame)) < 0.75 + 0.15 * np.tanh(frame["W2"].to_numpy())
    return frame.assign(
        V=(frame["W3"] > 0).astype(float),
        DeltaA=recorded.astype(float),
        A=frame["A"].where(recorded),
    )


def fit_projection() -> Any:
    """The projection of the CATE on ``Linear(["W1"])``, in sample (P1 part (a))."""
    return (
        TMLE(**linear_in_sample(), effect_modification=_projection())
        .fit(_linear_frame(), outcome="Y", treatment="A")
        .single()
    )


def fit_projection_missing_treatment() -> Any:
    """The projection with a missing treatment, through the composite indicator (P1 PR 1)."""
    frame = _projection_binary_frame()
    return (
        TMLE(
            **linear_in_sample(),
            missingness_learner=LogisticRegression(max_iter=1000),
            effect_modification=_projection(),
        )
        .fit(frame.drop(columns=["V"]), outcome="Y", treatment="A", treatment_delta="DeltaA")
        .single()
    )


def fit_learned_rule_estimated_weights() -> Any:
    """The fold-evaluated learned-rule fit with nonconstant weights declared estimated.

    X11 part (k2) reads estimated weights conditionally: the point, the interval and the
    fold rules equal the fit with the weights declared known. The weighting axis of the
    support key reads ``estimated``, which no row covers, so the fit reads experimental.
    Its rows are the learned-rule fit's.
    """
    frame = learned_rule_support.law_frame(300, 3).assign(w=lambda f: 1.0 + 1.5 * (f["W1"] > 0))
    return (
        learned_rule_support.learned_tmle()
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=learned_rule_support.COVARIATES,
            weights="w",
            weights_estimated=True,
        )
        .single()
    )


def _projection_strata(scale: str) -> Any:
    frame = _projection_binary_frame().drop(columns=["DeltaA"])
    frame["A"] = make_binary_outcome(n=400, seed=17)[0]["A"]
    return (
        TMLE(**linear_in_sample(), effect_modification=_projection(scale))
        .fit(frame, outcome="Y", treatment="A", strata=["V"])
        .single()
    )


def fit_projection_strata() -> Any:
    """The projection with ``strata=``: marginal and stratum coefficients (P1 PR 1)."""
    return _projection_strata("difference")


def fit_projection_strata_crr() -> Any:
    """The log-ratio projection with ``strata=``: two fluctuation groups (P1 PR 1)."""
    return _projection_strata("log_ratio")


def fit_projection_repeated() -> Any:
    """The cross-fitted projection with ``repeats=3``, the median rule (P1 PR 1)."""
    settings = {**linear_in_sample(), "cross_fit": True, "n_folds": 3, "repeats": 3}
    settings["outcome_learner"] = LogisticRegression(max_iter=1000)
    frame, _ = make_binary_outcome(n=400, seed=17)
    return (
        TMLE(**settings, effect_modification=_projection())
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


def _ep_rule(**keywords: Any) -> Any:
    from cleverly.bases import Modifiers
    from cleverly.interventions import LearnedRule

    modifiers = Modifiers(["W1", "W2"], domains={"W1": (-1.0, 1.0)}, levels={"W2": (0.0, 1.0)})
    return LearnedRule(loss="ep", modifiers=modifiers, **keywords)


def fit_learned_rule_ep_sieve() -> Any:
    """The EP rule with a declared fixed-size B-spline sieve (P1 PR 1, part (v))."""
    from cleverly.bases import Additive, BSpline, Indicators, Sieve

    sieve = Sieve(Additive(BSpline(["W1"], 4), Indicators("W2")), size=3)
    return learned_rule_support.fit(learned_rule=_ep_rule(sieve=sieve))


def fit_learned_rule_ep_learner() -> Any:
    """The EP rule with a declared final learner and a fixed-size default sieve (P1 PR 1)."""
    from cleverly.bases import Modifiers, Sieve

    modifiers = Modifiers(["W1", "W2"], domains={"W1": (-1.0, 1.0)}, levels={"W2": (0.0, 1.0)})
    sieve = Sieve.default(modifiers, max_size=3, size=2)
    return learned_rule_support.fit(learned_rule=_ep_rule(sieve=sieve, learner=LinearRegression()))


def fit_learned_rule_ep_benchmark() -> Any:
    """The EP rule on the modifier ``W2`` alone, so the sweep's benchmark of ``W1`` runs.

    The refit holds every fold rule fixed, and no rule reads ``W1`` (X11 (n2)).
    """
    from cleverly.bases import Modifiers
    from cleverly.interventions import LearnedRule

    modifiers = Modifiers(["W2"], levels={"W2": (0.0, 1.0)})
    return learned_rule_support.fit(learned_rule=LearnedRule(loss="ep", modifiers=modifiers))


def _projection_intermediate(scale: str) -> Any:
    from tests.unit._direct_effect_support import binary_cde_frame

    return TMLE(**linear_in_sample(), effect_modification=_projection(scale)).fit(
        binary_cde_frame(),
        outcome="Y",
        treatment="A",
        covariates=CDE_COVARIATES,
        intermediate="Z",
    )[0.0]


def fit_projection_intermediate() -> Any:
    """The projection of the controlled direct effect at ``Z = 0``, in sample (P1 PR 2)."""
    return _projection_intermediate("difference")


def fit_projection_intermediate_crr() -> Any:
    """The log-ratio projection of the controlled direct effect at ``Z = 0`` (P1 PR 2)."""
    return _projection_intermediate("log_ratio")


def _projection_ctmle_oat(scale: str) -> Any:
    frame, _ = make_binary_outcome(n=400, seed=17)
    return (
        CTMLE(
            strategy="oat",
            oat_design="per_arm",
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            simultaneous=False,
            random_state=0,
            effect_modification=_projection(scale),
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


def fit_projection_ctmle_oat() -> Any:
    """The per-arm outcome-adaptive C-TMLE projection, points only (P1 PR 3)."""
    return _projection_ctmle_oat("difference")


def fit_projection_ctmle_oat_crr() -> Any:
    """The per-arm outcome-adaptive C-TMLE log-ratio projection, points only (P1 PR 3)."""
    return _projection_ctmle_oat("log_ratio")


def fit_curve_projection_ctmle_oat() -> Any:
    """The curve of :func:`fit_projection_ctmle_oat`: the five held-out rows refuse."""
    return fit_projection_ctmle_oat().effect_curve()


def fit_projection_drtmle() -> Any:
    """The DR-TMLE projection with an estimated mechanism, points only (P1 PR 3).

    The guarded fit reports ``reduced_regression_plugin``, which withholds the interval.
    """
    frame, _ = make_binary_outcome(n=240, seed=11)
    return (
        DRTMLE(**linear_drtmle(n_folds=3), effect_modification=_projection())
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


def fit_projection_drtmle_known() -> Any:
    """The DR-TMLE projection with a declared mechanism, which keeps its interval (P1 PR 3)."""
    frame = known_mechanism.point_frame()
    return (
        DRTMLE(**linear_drtmle(n_folds=3), effect_modification=_projection())
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_probabilities=frame[["p0", "p1"]].to_numpy(dtype=float),
        )
        .single()
    )


def fit_curve_projection_drtmle() -> Any:
    """The curve of :func:`fit_projection_drtmle`: the five held-out rows refuse."""
    return fit_projection_drtmle().effect_curve()


def fit_projection_bootstrap() -> Any:
    """The in-sample projection with the full-refit bootstrap (P1 PR 1)."""
    return (
        TMLE(**linear_in_sample(), n_bootstrap=10, effect_modification=_projection())
        .fit(_linear_frame(), outcome="Y", treatment="A")
        .single()
    )


def fit_learned_rule_level() -> Any:
    """The learned-rule value with the intermediate held at ``Z = 0``, by its study spelling.

    ``LearnedRuleValue(intermediate=0.0)`` on a design that declares ``Z`` fits the engine's
    learned-rule fit at that level (X11 part (j3)). ``simulated_confounding`` replays the
    frozen rules at the level (X11 (j4)), and the placebo reads against the estimated value of
    every rule at the level.
    """
    return _level_study(LearnedRuleValue(intermediate=0.0))


def fit_optimal_rule_level_study() -> Any:
    """``OptimalRuleValue(intermediate=0.0)`` on the design of :func:`fit_learned_rule_level`.

    ``simulated_confounding`` relearns the rule in each cell at the level (X11 (j4)).
    """
    from cleverly import OptimalRuleValue

    return _level_study(OptimalRuleValue(intermediate=0.0))


def _level_study(estimand: Any) -> Any:
    """A level estimand of the learned-rule support law with an intermediate ``Z``."""
    frame = learned_rule_support.law_frame(400, 5)
    rng = np.random.default_rng(5)
    frame["Z"] = rng.binomial(
        1, 1.0 / (1.0 + np.exp(-(0.2 + 0.6 * frame["A"] - 0.4 * frame["W1"])))
    )
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=learned_rule_support.COVARIATES,
            intermediate="Z",
        ),
    )
    interactions = Pipeline(
        [
            ("poly", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
            ("fit", LogisticRegression(max_iter=5000)),
        ]
    )
    return study.identify(estimand).estimate(
        outcome_learner=interactions,
        treatment_learner=LogisticRegression(max_iter=1000),
        intermediate_learner=LogisticRegression(max_iter=1000),
        n_folds=5,
        cv_evaluation=True,
        simultaneous=False,
        random_state=0,
    )


def _optimal_rule(
    frame: pd.DataFrame | None = None, fit: dict[str, Any] | None = None, **overrides: Any
) -> Any:
    """The fit of the value of the optimal rule (X11 (f), (f3)) on the learned-rule law.

    Every optimal-value kind answers the read rows, ``refute`` and ``truncation_curve``,
    and the point rows of the asymmetric omitted-variable bound (X11 (f3), (n2)).
    ``benchmark`` runs, with uniform gains, on every kind whose mechanism is estimated, and
    keeps the known-treatment refusal on :func:`fit_optimal_rule` (X11 (n2)).
    """
    frame = learned_rule_support.law_frame() if frame is None else frame
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InSampleLearnerWarning)
        return (
            learned_rule_support.learned_tmle(estimands=["ey_optimal_rule"], **overrides)
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=learned_rule_support.COVARIATES,
                **({} if fit is None else fit),
            )
            .single()
        )


def fit_optimal_rule() -> Any:
    """The base optimal-value fit, with the law's treatment probabilities supplied."""
    frame = learned_rule_support.law_frame()
    g1 = expit(0.3 * frame["W1"].to_numpy() - 0.2 * frame["W2"].to_numpy())
    return _optimal_rule(frame, {"treatment_probabilities": np.column_stack([1.0 - g1, g1])})


def fit_optimal_rule_weights() -> Any:
    """The weighted optimal-value fit, with a weight in the covariates alone."""
    frame = learned_rule_support.law_frame().assign(w=lambda f: 1.0 + 1.5 * (f["W1"] > 0))
    return _optimal_rule(frame, {"weights": "w"})


def fit_optimal_rule_strata() -> Any:
    """The optimal-value fit stratified on the baseline covariate ``W2``."""
    return _optimal_rule(fit={"strata": ["W2"]})


def fit_optimal_rule_known_regimes() -> Any:
    """The optimal value beside the known regimes ``Static(1)`` and ``Static(0)``."""
    return _optimal_rule(interventions=[Static(1), Static(0)])


def fit_optimal_rule_in_sample() -> Any:
    """The in-sample optimal-value fit (``cross_fit=False``, condition C5a)."""
    return _optimal_rule(cross_fit=False, cv_evaluation=False)


def fit_optimal_rule_intermediate() -> Any:
    """The optimal value with the intermediate held at ``Z = 0`` (X11 (j), (f3))."""
    from tests.unit.test_learned_rule_intermediate import fit_cde as fit_learned_cde

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InSampleLearnerWarning)
        return fit_learned_cde(estimands=["ey_optimal_rule"])[0.0]


def fit_learned_rule_stacked() -> Any:
    """The stacked learned-rule report (``cv_evaluation=False``, X11 (e))."""
    return learned_rule_support.fit(cv_evaluation=False)


def fit_learned_rule_repeats() -> Any:
    """The learned-rule fit that reports the mean over two splits (``repeats=2``)."""
    return learned_rule_support.fit(repeats=2)


def fit_learned_rule_strata() -> Any:
    """The learned-rule fit stratified on the baseline covariate ``W2``."""
    return (
        learned_rule_support.learned_tmle()
        .fit(
            learned_rule_support.law_frame(),
            outcome="Y",
            treatment="A",
            covariates=learned_rule_support.COVARIATES,
            strata=["W2"],
        )
        .single()
    )


def fit_learned_rule_arms3(**overrides: Any) -> Any:
    """The three-arm learned-rule fit of ``tests/unit/test_learned_rule_arms.py`` (X11 (d))."""
    from tests.unit.test_learned_rule_arms import fit as fit_arms

    return fit_arms(**overrides)


def fit_optimal_rule_ep_sieve() -> Any:
    """The optimal value with an EP rule that declares a sieve (PR 3 review, M2).

    The benchmark's short refit gives the remaining modifiers the default sieve, so the row
    and the call agree.
    """
    from cleverly.bases import Additive, BSpline, Indicators, Sieve

    sieve = Sieve(Additive(BSpline(["W1"], 4), Indicators("W2")), size=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InSampleLearnerWarning)
        return learned_rule_support.fit(
            learned_rule=_ep_rule(sieve=sieve), estimands=["ey_optimal_rule"]
        )


def fit_optimal_rule_repeats() -> Any:
    """The optimal-value fit over two splits (``repeats=2``)."""
    return _optimal_rule(repeats=2)


def fit_optimal_rule_stacked() -> Any:
    """The optimal-value fit under the stacked report (``cv_evaluation=False``)."""
    return _optimal_rule(cv_evaluation=False)


def fit_optimal_rule_arms3() -> Any:
    """The optimal-value fit over three arms."""
    return fit_learned_rule_arms3(estimands=["ey_optimal_rule"])


def fit_weighted() -> Any:
    """``make_linear_ate(400, 2)`` with nonconstant observation weights of mean one."""
    frame = _linear_frame()
    frame = frame.assign(weight=mean_one_weights(len(frame)))
    return (
        TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A", weights="weight").single()
    )


def fit_stratified() -> Any:
    """``make_linear_ate(400, 2)`` with a baseline stratum ``V`` that is also a covariate."""
    frame = _linear_frame()
    frame["V"] = np.where(frame["W1"] >= frame["W1"].median(), "high", "low")
    return (
        TMLE(**linear_in_sample())
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=("W1", "W2", "W3", "W4", "V"),
            strata=("V",),
        )
        .single()
    )


def fit_clustered() -> Any:
    """``make_clustered(400, cluster_size=10, seed=7)``, 40 clusters of ten rows."""
    frame, _ = make_clustered(n=400, cluster_size=10, seed=7)
    return TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A", id="cluster").single()


def fit_clustered_adaptive() -> Any:
    """A binary ``make_clustered(200, cluster_size=10)`` fit with a classification tree outcome.

    20 clusters put the fit on the ``t`` tier, where row ``T11.in_sample`` covers it, and the
    tree is a data-adaptive nuisance learner, so its key carries ``adaptive_nuisance`` (X54
    part (h)). The qualifier moves only the support label
    (:func:`cleverly._support.adaptive_nuisance_shortfall`), so every row that the 40-cluster
    linear fit answers runs here.
    """
    from sklearn.tree import DecisionTreeClassifier

    frame, _ = make_clustered(n=200, cluster_size=10, seed=7, family="binomial")
    settings = linear_in_sample(
        outcome_learner=DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=0),
        estimands=("ey1", "ey0", "ate"),
    )
    return TMLE(**settings).fit(frame, outcome="Y", treatment="A", id="cluster").single()


def fit_clustered_ltmle_adaptive() -> Any:
    """A cross-fitted clustered ``LTMLE`` at 20 clusters with a regression tree outcome.

    ``make_longitudinal(600, 12)`` in 20 clusters of 30 rows, five outer folds. 20 clusters put
    the fit on the ``t`` tier, where row ``G07`` covers it, and the tree makes its key carry
    ``adaptive_nuisance`` (X54 part (h)). A tree is outside the measured ground, so the label is
    experimental (:data:`cleverly._support.ADAPTIVE_UNMEASURED_REASON`). The qualifier moves only
    the support label, so every row that the in-sample ``ltmle`` kind answers runs here.
    """
    from sklearn.tree import DecisionTreeRegressor

    frame, _ = make_longitudinal(n=600, seed=12)
    frame["cluster"] = np.arange(len(frame)) // 30
    estimator = LTMLE(
        {"always": 1, "never": 0},
        reference="never",
        outcome_learner=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=0),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=5,
        learner_folds=2,
        random_state=5,
        simultaneous=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            id="cluster",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def fit_incremental() -> Any:
    """An incremental fit with complete outcomes, whose estimand contains the propensity."""
    return (
        TMLE(**linear_in_sample(incremental=[Incremental(2.0)]))
        .fit(_linear_frame(), outcome="Y", treatment="A")
        .single()
    )


def fit_shift_missing() -> Any:
    """A shift fit with missing outcomes. The dose is the arm plus standard normal noise."""
    frame = _missing_frame()
    noise = np.random.default_rng(0).standard_normal(len(frame))
    dose = frame.assign(A=frame["A"] + noise)
    return (
        TMLE(**linear_in_sample(policies=[Shift(0.5, cap=None)]))
        .fit(dose, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_incremental_missing() -> Any:
    """An incremental fit with missing outcomes, which has both truncation axes."""
    return (
        TMLE(**linear_in_sample(incremental=[Incremental(2.0)]))
        .fit(_missing_frame(), outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_regime_missing() -> Any:
    """The three regimes of :mod:`tests.regimes` on the missing-outcome discrete law."""
    return (
        TMLE(**linear_in_sample(interventions=regimes.interventions()))
        .fit(
            discrete_law_mar.frame(),
            outcome="Y",
            treatment="A",
            covariates=("W",),
            delta="Delta",
        )
        .single()
    )


def _iptw(**overrides: Any) -> AdaptiveIPTW:
    """An in-sample AdaptiveIPTW, whose reduced regression is the linear outcome learner."""
    return AdaptiveIPTW(
        **linear_in_sample(
            missingness_learner=LogisticRegression(max_iter=1000),
            **overrides,
        )
    )


def fit_iptw() -> Any:
    """An AdaptiveIPTW arm fit with complete outcomes and an estimated mechanism.

    It reports `estimated_mechanism_plugin`: the point estimates stand and the interval
    rows refuse by name. It fits no outcome regression, so the outcome-bound rows refuse.
    """
    return _iptw().fit(_linear_frame(), outcome="Y", treatment="A").single()


def fit_iptw_known() -> Any:
    """An AdaptiveIPTW arm fit with a declared mechanism (H2), which reports `influence_curve`."""
    frame = known_mechanism.point_frame()
    return (
        _iptw()
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_probabilities=frame[["p0", "p1"]].to_numpy(dtype=float),
        )
        .single()
    )


def fit_iptw_repeats_known() -> Any:
    """The declared-mechanism arm fit, cross-fitted on three folds over three draws (X81 (a)).

    Each estimate is the median of the draws, with its Wald interval (H2). A band over the
    three estimates is refused under repeats, so the fit asks for none.
    """
    frame = known_mechanism.point_frame()
    return (
        _iptw(cross_fit=True, n_folds=3, repeats=3, simultaneous=False)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_probabilities=frame[["p0", "p1"]].to_numpy(dtype=float),
        )
        .single()
    )


def fit_iptw_repeats() -> Any:
    """The estimated-mechanism arm fit over three cross-fitting draws: medians of points."""
    return (
        _iptw(cross_fit=True, n_folds=3, repeats=3)
        .fit(_linear_frame(), outcome="Y", treatment="A")
        .single()
    )


def fit_tmle_known_sample_weights() -> Any:
    """A weighted TMLE whose declared mechanism is read in the sample (Fix-16).

    The weight reads the treatment, so the fit estimates the tilted law's mechanism as
    ``g0 r / sum g0 r`` from the declaration and a weighted classifier.
    """
    frame = known_mechanism.point_frame()
    frame["w"] = frame["wt"] * (1.0 + frame["A"])
    return (
        TMLE(**linear_in_sample())
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            weights="w",
            treatment_probabilities={0.0: "p0", 1.0: "p1"},
            mechanism_law="sample",
        )
        .single()
    )


def fit_tmle_two_phase() -> Any:
    """An augmented two-phase TMLE on an outcome-dependent subsample (X7 part A)."""
    from tests.unit import _two_phase_support as two_phase_law

    return (
        TMLE(
            **linear_in_sample(
                outcome_learner=LogisticRegression(max_iter=1000),
                # Explicit single-fit design learners, as for the outcome and treatment, so
                # the refit plan prices one candidate per fit.
                sampling_learner=LogisticRegression(max_iter=1000),
                phase_one_learner=LinearRegression(),
            )
        )
        .fit(
            two_phase_law.cohort(600, 5),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
        )
        .single()
    )


def fit_tmle_case_control() -> Any:
    """A design I case-control TMLE with a known prevalence (X7 part B)."""
    from cleverly import CaseControl
    from tests.unit import _two_phase_support as two_phase_law

    return (
        TMLE(**linear_in_sample(outcome_learner=LogisticRegression(max_iter=1000)))
        .fit(
            two_phase_law.case_control_sample(200, 300, 2),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            case_control=CaseControl(prevalence=two_phase_law.prevalence()),
        )
        .single()
    )


def fit_known_score() -> Any:
    """A TMLE fit with a declared mechanism and the known-score ATT and ATC (X35).

    The ATT and ATC rows weight by the declared probability, so every row that recomputes
    them as an arm mean (the tilt and bound rows) must refuse them or skip them, and the
    ATE rows answer as on any declared-mechanism fit.
    """
    frame = known_mechanism.point_frame()
    return (
        TMLE(**linear_in_sample(estimands=("ate", "att", "atc"), conditional_form="known_score"))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            treatment_probabilities=frame[["p0", "p1"]].to_numpy(dtype=float),
        )
        .single()
    )


def fit_iptw_regime() -> Any:
    """A deterministic regime pair, a static and a rule, on the discrete law."""
    return (
        _iptw(interventions=regimes.interventions()[:2])
        .fit(discrete_law.frame(), outcome="Y", treatment="A", covariates=("W",))
        .single()
    )


def fit_iptw_stochastic() -> Any:
    """The three regimes of :mod:`tests.regimes`, one of them a known stochastic regime."""
    return (
        _iptw(interventions=regimes.interventions())
        .fit(discrete_law.frame(), outcome="Y", treatment="A", covariates=("W",))
        .single()
    )


def fit_iptw_natural_course() -> Any:
    """The missing-outcome natural-course mean, which fits no treatment mechanism."""
    return (
        _iptw(estimands=("ey_obs",))
        .fit(_missing_frame(), outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_iptw_missing() -> Any:
    """An AdaptiveIPTW composite fit with a missing outcome."""
    return _iptw().fit(_missing_frame(), outcome="Y", treatment="A", delta="Delta").single()


def fit_iptw_missing_treatment() -> Any:
    """An AdaptiveIPTW composite fit with a missing treatment, fitted in sample."""
    return (
        _iptw()
        .fit(
            _with_missing_treatment(_linear_frame()),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3", "W4"],
            treatment_delta="DeltaA",
        )
        .single()
    )


def fit_iptw_missing_treatment_crossfit() -> Any:
    """An AdaptiveIPTW composite fit with a missing treatment, cross-fitted."""
    return (
        _iptw(cross_fit=True, n_folds=3)
        .fit(
            _with_missing_treatment(_linear_frame()),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3", "W4"],
            treatment_delta="DeltaA",
        )
        .single()
    )


def fit_iptw_regime_missing() -> Any:
    """A regime fit with missing outcomes, fitted in sample."""
    return (
        _iptw(interventions=regimes.interventions())
        .fit(
            discrete_law_mar.frame(),
            outcome="Y",
            treatment="A",
            covariates=("W",),
            delta="Delta",
        )
        .single()
    )


def fit_iptw_regime_missing_crossfit(n_folds: int = 3) -> Any:
    """The regime fit with missing outcomes, cross-fitted on ``n_folds`` folds (X81 (b))."""
    return (
        _iptw(interventions=regimes.interventions(), cross_fit=True, n_folds=n_folds)
        .fit(
            discrete_law_mar.frame(),
            outcome="Y",
            treatment="A",
            covariates=("W",),
            delta="Delta",
        )
        .single()
    )


def fit_iptw_regime_missing_treatment_crossfit() -> Any:
    """The regimes with a missing treatment and a missing outcome, cross-fitted (X81 (b))."""
    return (
        _iptw(interventions=regimes.interventions(), cross_fit=True, n_folds=3)
        .fit(
            discrete_law_composite.TWO.frame(),
            outcome="Y",
            treatment="A",
            covariates=("W",),
            delta="Delta",
            treatment_delta="DeltaA",
        )
        .single()
    )


def fit_msm_missing() -> Any:
    """A linear working-model fit with missing outcomes, which reports coefficients only."""
    return (
        TMLE(**linear_in_sample(msm=MSM.linear()))
        .fit(_missing_frame(), outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_rr_missing() -> Any:
    """A risk-ratio-only fit with missing binary outcomes."""
    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    return (
        TMLE(**linear_in_sample(estimands=("rr",)))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_attributable_missing() -> Any:
    """PAR and PAF alone with missing binary outcomes: no arm mean for the tilt to re-mix."""
    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    return (
        TMLE(**linear_in_sample(estimands=("par", "paf")))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_joint_natural_course() -> Any:
    """The natural-course mean, one arm mean, PAR and PAF on one stack, with missing outcomes."""
    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    return (
        TMLE(**linear_in_sample(estimands=("ey_obs", "ey0", "par", "paf")))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_natural_course() -> Any:
    """The missing-outcome natural-course mean, which fits no treatment mechanism.

    The outcome is binary, because this target refuses a continuous outcome without
    declared ``q_bounds``.
    """
    frame, _ = make_missing_outcome_binary(n=400, seed=4)
    return (
        TMLE(**linear_in_sample(estimands=("ey_obs",)))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


def fit_split_plan() -> Any:
    """A cross-fitted fit on the discrete law, given the split plan of a first fit.

    Two folds and a binary outcome, so no outcome support has to be declared. The plan
    labels the rows it was realised on, so ``refute`` refuses ``subset`` here.
    """
    frame = discrete_law.frame()
    folds = {"cross_fit": True, "n_folds": 2}
    first = TMLE(**linear_in_sample(**folds)).fit(frame, outcome="Y", treatment="A").single()
    supplied = TMLE(**linear_in_sample(**folds, split_plan=first.split_plan))
    return supplied.fit(frame, outcome="Y", treatment="A").single()


#: The covariate order :func:`fit_ctmle_ordered` declares, as ``make_instrument`` names it.
INSTRUMENT_ORDERING = ("W1", "W2", "W3")


def ctmle_ordered(ordering: tuple[str, ...] = INSTRUMENT_ORDERING) -> Any:
    """The ordered collaborative estimator of :func:`fit_ctmle_ordered`, at ``ordering``."""
    return linear_ctmle(
        "ordered",
        ordering=ordering,
        selection_folds=SELECTOR_CONFIGS["ordered"]["selection_folds"],
        estimands=("ate",),
    )


def fit_ctmle_ordered() -> Any:
    """An ordered collaborative fit with an explicit ordering, on ``make_instrument(500, 44)``."""
    frame, _ = make_instrument(n=500, seed=44)
    return ctmle_ordered().fit(frame, outcome="Y", treatment="A").single()


def drtmle_companion_frame() -> Any:
    """The ``evaluation=`` companion of :func:`fit_drtmle`, an independent draw of its law."""
    frame, _ = make_binary_outcome(n=80, seed=12)
    return frame


def fit_drtmle(evaluation: Any = None) -> Any:
    """A three-fold DR-TMLE fit of a binary outcome, ``make_binary_outcome(240, 11)``.

    The outcome is binary, so the cross-fitted fit needs no declared ``q_bounds``.
    ``evaluation`` is the companion the estimator declares, or ``None``. Three folds is the
    fewest the default foldwise reduced regressions accept.
    """
    frame, _ = make_binary_outcome(n=240, seed=11)
    estimator = DRTMLE(**linear_drtmle(n_folds=3, estimands=("ate",)), evaluation=evaluation)
    return estimator.fit(frame, outcome="Y", treatment="A").single()


def fit_drtmle_companion() -> Any:
    """:func:`fit_drtmle` with the frame of :func:`drtmle_companion_frame` as its companion."""
    return fit_drtmle(drtmle_companion_frame())


def _replicate_frame(
    frame: Any, kind: str, *, strata: str | None = None, n_strata: int = 16
) -> tuple[Any, ReplicateDesign]:
    """``frame`` with survey weights ``wt`` and replicate columns over ``2 n_strata`` PSUs (X2).

    Rows are dealt to the PSUs in turn, two PSUs per design stratum ``st``.  ``"BRR"`` and
    ``"Fay"`` (rho 0.5) read columns 2 to ``n_strata + 1`` of a Hadamard matrix, and ``"JKn"``
    deletes each PSU once.  Sixteen strata give 16 degrees of freedom, at or above the
    refit route's floor.
    """
    from scipy.linalg import hadamard

    frame = frame.copy()
    n = len(frame)
    psu = np.arange(n) % (2 * n_strata)
    stratum = psu // 2
    weights = np.random.default_rng(0).uniform(1.0, 2.0, n)
    frame["wt"] = weights
    frame["st"] = stratum
    if kind == "JK1":
        J = 2 * n_strata
        multipliers = np.column_stack([np.where(psu == g, 0.0, J / (J - 1)) for g in range(J)])
    elif kind == "JKn":
        multipliers = np.column_stack(
            [
                np.where(psu == g, 0.0, np.where(stratum == g // 2, 2.0, 1.0))
                for g in range(2 * n_strata)
            ]
        )
    else:
        size = 1
        while size < n_strata + 1:
            size *= 2
        signs = hadamard(size)[:, 1 : n_strata + 1][:, stratum].T > 0
        low = 0.5 if kind == "Fay" else 0.0
        multipliers = np.where((psu % 2 == 0)[:, None] == signs, 2.0 - low, low)
    names = tuple(f"rep{r}" for r in range(multipliers.shape[1]))
    for name, column in zip(names, multipliers.T, strict=True):
        frame[name] = weights * column
    design = ReplicateDesign(
        columns=names, type=kind, rho=0.5 if kind == "Fay" else None, strata=strata
    )
    return frame, design


def _replicate_fit(
    estimator: Any, frame: Any, kind: str, *, strata: str | None = None, **columns: Any
) -> Any:
    """``estimator`` fitted on ``frame`` under a replicate design of ``kind`` (X2)."""
    frame, design = _replicate_frame(frame, kind, strata=strata)
    columns.setdefault("covariates", [c for c in ("W1", "W2", "W3", "W4") if c in frame])
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", weights="wt", replicates=design, **columns
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data).single()


def fit_replicate_brr(**settings: Any) -> Any:
    """An in-sample ATE fit under 16 BRR half-samples (X2), linearized unless ``settings`` say."""
    return _replicate_fit(
        TMLE(**linear_in_sample(estimands=("ate",), **settings)), _linear_frame(), "BRR"
    )


def fit_replicate_brr_refit() -> Any:
    """:func:`fit_replicate_brr` with the replicate refit, one refit per half-sample."""
    return fit_replicate_brr(replicate_variance="refit")


def fit_replicate_fay_crossfit() -> Any:
    """A two-fold cross-fitted ATE fit under Fay's BRR, its groups read from the pattern."""
    estimator = TMLE(**linear_in_sample(cross_fit=True, n_folds=2, estimands=("ate",)))
    return _replicate_fit(estimator, make_binary_outcome(n=400, seed=17)[0], "Fay", strata="st")


def fit_replicate_jkn_missing() -> Any:
    """A missing-outcome fit under the stratified jackknife (JKn) with its design strata."""
    return _replicate_fit(
        TMLE(**linear_in_sample(missingness_learner=LogisticRegression(max_iter=1000))),
        _missing_frame(),
        "JKn",
        strata="st",
        delta="Delta",
    )


def fit_replicate_brr_repeats() -> Any:
    """A BRR fit cross-fitted on two folds over two splits: the median rule carries the record."""
    estimator = TMLE(**linear_in_sample(cross_fit=True, n_folds=2, repeats=2))
    return _replicate_fit(estimator, make_binary_outcome(n=400, seed=17)[0], "BRR", strata="st")


def _replicate_longitudinal(estimator: Any, kind: str, *, strata: str | None = None) -> Any:
    """``estimator`` on ``make_longitudinal(400, 12)`` under a replicate design of ``kind`` (X2)."""
    frame, _ = make_longitudinal(n=400, seed=12)
    frame, design = _replicate_frame(frame, kind, strata=strata)
    data = LongitudinalData.from_frame(
        frame, weights="wt", replicates=design, **LONGITUDINAL_COLUMNS
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data)


def fit_replicate_ltmle_jk1() -> Any:
    """The in-sample two-node regime fit under 32 JK1 deletions, linearized (X2 PR 2)."""
    return _replicate_longitudinal(
        LTMLE({"always": 1, "never": 0}, **_longitudinal_settings()), "JK1"
    )


def fit_replicate_ltmle_refit() -> Any:
    """The same fit under 16 BRR half-samples with the replicate refit, one refit per column."""
    estimator = LTMLE(
        {"always": 1, "never": 0}, replicate_variance="refit", **_longitudinal_settings()
    )
    return _replicate_longitudinal(estimator, "BRR")


def fit_replicate_sdr_brr() -> Any:
    """SDR of two static regimens under BRR with its design strata, two PSU-balanced folds."""
    from cleverly.longitudinal import SDR

    settings = _longitudinal_settings(n_folds=2, outcome_learner=LinearRegression())
    return _replicate_longitudinal(
        SDR({"always": 1, "never": 0}, reference="never", **settings), "BRR", strata="st"
    )


def fit_replicate_ipsi_brr() -> Any:
    """IPSI of two odds tilts under BRR, in sample."""
    from cleverly.longitudinal import IPSI

    settings = _longitudinal_settings(outcome_learner=LinearRegression())
    return _replicate_longitudinal(IPSI([Incremental(1.0), Incremental(2.0)], **settings), "BRR")


def fit_replicate_survival_brr() -> Any:
    """The two-arm binned survival curve of ``make_point_survival(600, 3)`` under BRR."""
    frame, _ = make_point_survival(n=600, seed=3, n_times=4)
    frame, design = _replicate_frame(frame, "BRR")
    study = CausalStudy(
        frame,
        design=TimeToEvent(
            time="time",
            event="event",
            treatment="A",
            baseline=["W1", "W2"],
            weights="wt",
            replicates=design,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0")).estimate(
            outcome_learner=GLM(family="binomial"),
            treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
            censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
            random_state=5,
            simultaneous=False,
            **IN_SAMPLE,
        )


def fit_replicate_drtmle_known() -> Any:
    """A DR-TMLE fit with a declared mechanism under BRR, which keeps its interval (X2, 2.5)."""
    frame = known_mechanism.point_frame().drop(columns="wt").iloc[::6].reset_index(drop=True)
    estimator = DRTMLE(**linear_drtmle(n_folds=3, estimands=("ate",)))
    return _replicate_fit(
        estimator,
        frame,
        # No design strata: PSU-balanced folds would cap the split at the two PSUs of a
        # stratum, and the foldwise reduced regressions need three folds.
        "BRR",
        covariates=["W1", "W2"],
        treatment_probabilities={0.0: "p0", 1.0: "p1"},
        mechanism_law="target",
    )


def _missing_drtmle(frame: Any) -> Any:
    """A randomized in-sample missing-outcome DR-TMLE fit, which refits its own mechanism."""
    estimator = DRTMLE(
        **linear_in_sample(
            missingness_learner=LogisticRegression(max_iter=1000),
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(max_iter=1000),
        ),
        randomized=True,
        max_outer=10,
        estimands=("ate", "ey"),
    )
    return estimator.fit(
        frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3"], delta="Delta"
    ).single()


def fit_drtmle_missing() -> Any:
    """Missing-outcome DR-TMLE at two arms, on the law of :func:`fit_missing`."""
    return _missing_drtmle(_missing_frame())


def three_arm_missing_frame() -> Any:
    """A randomized three-arm trial with MAR outcomes, 450 rows."""
    rng = np.random.default_rng(23)
    n = 450
    w = rng.normal(size=(n, 3))
    code = rng.integers(0, 3, size=n)
    observed = rng.random(n) < 1.0 / (1.0 + np.exp(-(0.4 + 0.3 * code - 0.5 * w[:, 0])))
    y = 0.5 * code + w[:, 0] - 0.4 * w[:, 1] + rng.normal(scale=0.7, size=n)
    return pd.DataFrame(
        {
            "W1": w[:, 0],
            "W2": w[:, 1],
            "W3": w[:, 2],
            "A": np.array(["low", "medium", "high"], dtype=object)[code],
            "Delta": observed.astype(float),
            "Y": np.where(observed, y, np.nan),
        }
    )


def fit_drtmle_missing_multi_arm() -> Any:
    """Missing-outcome DR-TMLE at three arms, with each arm's mechanism tilted alone."""
    return _missing_drtmle(three_arm_missing_frame())


def _with_missing_treatment(frame: Any, *, seed: int = 31) -> Any:
    """``frame`` with the treatment missing at random on about a fifth of its rows."""
    rng = np.random.default_rng(seed)
    w = frame["W1"].to_numpy(dtype=float)
    recorded = rng.random(len(frame)) < 1.0 / (1.0 + np.exp(-(1.5 + 0.4 * w)))
    labels = frame["A"].to_numpy()
    missing: Any = np.nan if labels.dtype.kind in "fiu" else None
    return frame.assign(
        A=np.where(recorded, labels, missing),
        DeltaA=recorded.astype(float),
        cluster=np.arange(len(frame)) // 4,
        weight=mean_one_weights(len(frame)),
    )


def _composite_drtmle(**settings: Any) -> DRTMLE:
    """An observational in-sample DR-TMLE, which the composite route fits."""
    return DRTMLE(
        **linear_in_sample(
            missingness_learner=LogisticRegression(max_iter=1000),
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(max_iter=1000),
        ),
        max_outer=10,
        **settings,
    )


def fit_drtmle_composite() -> Any:
    """An observational missing-outcome DR-TMLE at two arms: the composite route."""
    return (
        _composite_drtmle(estimands=("ate", "ey0", "ey1"))
        .fit(
            _missing_frame(),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3"],
            delta="Delta",
        )
        .single()
    )


def fit_missing_treatment() -> Any:
    """A composite TMLE at two arms with a missing treatment and complete outcomes."""
    frame = _with_missing_treatment(_linear_frame())
    return (
        TMLE(**linear_in_sample(missingness_learner=LogisticRegression(max_iter=1000)))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3", "W4"],
            treatment_delta="DeltaA",
        )
        .single()
    )


def fit_tmle_missing_treatment_weights() -> Any:
    """A weighted composite TMLE with a missing outcome and a missing treatment."""
    frame = _with_missing_treatment(_missing_frame())
    return (
        TMLE(**linear_in_sample(missingness_learner=LogisticRegression(max_iter=1000)))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3"],
            delta="Delta",
            treatment_delta="DeltaA",
            weights="weight",
        )
        .single()
    )


def fit_drtmle_missing_treatment_multi_arm() -> Any:
    """A composite DR-TMLE at three arms with a missing outcome and a missing treatment."""
    frame = _with_missing_treatment(three_arm_missing_frame())
    return (
        _composite_drtmle(estimands=("ate", "ey"))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3"],
            delta="Delta",
            treatment_delta="DeltaA",
        )
        .single()
    )


def fit_drtmle_missing_treatment_clustered() -> Any:
    """A clustered composite DR-TMLE at two arms with both indicators."""
    frame = _with_missing_treatment(_missing_frame())
    return (
        _composite_drtmle(estimands=("ate", "ey0", "ey1"))
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", "W3"],
            delta="Delta",
            treatment_delta="DeltaA",
            id="cluster",
        )
        .single()
    )


def _ctmle_selector(strategy: Any, **settings: Any) -> Any:
    """An in-sample collaborative fit of the ATE on ``make_instrument(250, 44)``."""
    frame, _ = make_instrument(n=250, seed=44)
    estimator = linear_ctmle(strategy, estimands=("ate",), **settings)
    return estimator.fit(frame, outcome="Y", treatment="A").single()


def fit_ctmle_greedy() -> Any:
    """A greedy collaborative fit, which reports a point and no interval (F18)."""
    return _ctmle_selector("greedy", **SELECTOR_CONFIGS["greedy"])


def fit_ctmle_discrete() -> Any:
    """A discrete collaborative fit over two candidate adjustment sets."""
    return _ctmle_selector("discrete", **SELECTOR_CONFIGS["discrete"])


def fit_ctmle_lasso() -> Any:
    """A lasso collaborative fit on a three-step penalty path."""
    return _ctmle_selector("lasso", **SELECTOR_CONFIGS["lasso"])


def fit_ctmle_learners() -> Any:
    """A collaborative fit that selects among declared treatment learners."""
    return _ctmle_selector("learners", **SELECTOR_CONFIGS["learners"])


def fit_ctmle_derivative() -> Any:
    """C-TMLE0, the derivative strategy, which supplies an interval, on a two-step path."""
    return _ctmle_selector("derivative", lambdas=(0.01, 0.03))


def fit_ctmle_oat_stack() -> Any:
    """A per-arm outcome-adaptive fit of unpenalized GLMs, whose stacked curve supplies an interval.

    The outcome is binary, ``make_binary_outcome(400, 17)``, so the stack needs no declared
    ``q_bounds`` (X58).
    """
    from cleverly.learners import ParametricMechanism, ParametricOutcome

    frame, _ = make_binary_outcome(n=400, seed=17)
    estimator = CTMLE(
        strategy="oat",
        oat_design="per_arm",
        estimands=("ate",),
        **linear_in_sample(
            outcome_learner=ParametricOutcome(), treatment_learner=ParametricMechanism()
        ),
    )
    return estimator.fit(frame, outcome="Y", treatment="A").single()


def fit_rr_tilt() -> Any:
    """Two risk-ratio tilts of a binary treatment, the natural course and ``delta = 0.5``.

    The fit reports each tilt's mean ``ey_rr_tilt`` and their contrast ``ate_rr_tilt``, on
    ``make_binary_outcome(400, 17)``.
    """
    from cleverly.interventions import RiskRatioTilt

    frame, _ = make_binary_outcome(n=400, seed=17)
    policies = [RiskRatioTilt(1.0), RiskRatioTilt(0.5)]
    return (
        TMLE(**linear_in_sample(policies=policies)).fit(frame, outcome="Y", treatment="A").single()
    )


def fit_learned_rule_known() -> Any:
    """The fold-evaluated learned rule beside the known regime ``Static(1)`` (X11 (c)).

    It reports the rule's value, ``ey_known_regime`` and their contrast ``ate_learned_rule``.
    """
    from cleverly.interventions import Static

    return learned_rule_support.fit(interventions=[Static(1)])


def _learned_contrast_study(estimand: Any) -> Any:
    """A typed learned-rule contrast on the learned-rule support law, fold-evaluated."""
    from cleverly import CrossFitting, PointTreatment, TMLEMethod

    study = CausalStudy(
        learned_rule_support.law_frame(),
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=learned_rule_support.COVARIATES
        ),
    )
    method = TMLEMethod(cross_fitting=CrossFitting(n_folds=5, fold_evaluation=True))
    return study.identify(estimand).estimate(
        method,
        outcome_learner=learned_rule_support.outcome_learner(),
        treatment_learner=learned_rule_support.treatment_learner(),
        simultaneous=False,
        random_state=0,
    )


def fit_learned_rule_contrast_study() -> Any:
    """``LearnedRuleContrast(against=(Static(0), offer))``, a fixed and a random plan."""
    from cleverly import LearnedRuleContrast
    from cleverly.interventions import Static, Stochastic

    def offer(w: Any) -> Any:
        p = 0.5 * (np.asarray(w["W1"]) > 0)
        return np.column_stack([1.0 - p, p])

    plan = Stochastic(offer, name="offer", density_kind="known")
    return _learned_contrast_study(LearnedRuleContrast(against=(Static(0), plan)))


def fit_learned_rule_natural_course() -> Any:
    """``LearnedRuleContrast(against=(NaturalCourse(),))``, the rule against current practice."""
    from cleverly import LearnedRuleContrast
    from cleverly.interventions import NaturalCourse

    return _learned_contrast_study(LearnedRuleContrast(against=(NaturalCourse(),)))


def fit_optimal_rule_contrast_study() -> Any:
    """``OptimalRuleContrast(against=(Static(0),))`` with g estimated (X11 (f3))."""
    from cleverly import OptimalRuleContrast
    from cleverly.interventions import Static

    return _learned_contrast_study(OptimalRuleContrast(against=(Static(0),)))


def fit_optimal_rule_natural_course_study() -> Any:
    """``OptimalRuleContrast(against=(NaturalCourse(),))``, the optimal rule against practice."""
    from cleverly import OptimalRuleContrast
    from cleverly.interventions import NaturalCourse

    return _learned_contrast_study(OptimalRuleContrast(against=(NaturalCourse(),)))


def fit_optimal_rule_strata_study() -> Any:
    """``OptimalRuleValue()`` on a design stratified on ``W2`` (X11 (f4))."""
    from cleverly import CrossFitting, OptimalRuleValue, PointTreatment, TMLEMethod

    study = CausalStudy(
        learned_rule_support.law_frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=learned_rule_support.COVARIATES,
            strata=("W2",),
        ),
    )
    method = TMLEMethod(cross_fitting=CrossFitting(n_folds=5, fold_evaluation=False))
    return study.identify(OptimalRuleValue()).estimate(
        method,
        outcome_learner=learned_rule_support.outcome_learner(),
        treatment_learner=learned_rule_support.treatment_learner(),
        simultaneous=False,
        random_state=0,
    )


def fit_optimal_rule_estimated_g() -> Any:
    """The fold-evaluated value of the optimal rule with g estimated (X11 (f), family P12)."""
    return learned_rule_support.fit(estimands=["ey_optimal_rule"])


def _modifier_frame(n: int = 400, seed: int = 5) -> Any:
    """A binary outcome whose effect moves with ``W1``, as ``test_curve_assessment`` draws it."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, (n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-0.5 * w[:, 0])))
    y = rng.binomial(1, 0.3 + 0.1 * w[:, 1] + a * (0.15 + 0.1 * w[:, 0]))
    return pd.DataFrame({"Y": y, "A": a, "W1": w[:, 0], "W2": w[:, 1]})


def _conditional_contrast(scale: str = "difference") -> Any:
    """The linear projection of the conditional contrast on ``W1`` and ``W2``, identified."""
    from cleverly import ConditionalContrast, PointTreatment
    from cleverly.bases import Linear, Modifiers

    study = CausalStudy(
        _modifier_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
    )
    contrast = ConditionalContrast(
        Modifiers(["W1", "W2"]),
        scale=scale,  # type: ignore[arg-type]
        model=Linear(["W1", "W2"]),
    )
    return study.identify(contrast)


def _logistic_two_fold() -> dict[str, Any]:
    return {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "n_folds": 2,
        "random_state": 0,
        "simultaneous": False,
    }


def fit_cate_projection() -> Any:
    """The stacked two-fold TMLE of the CATE projection (family P13)."""
    return _conditional_contrast().estimate(**_logistic_two_fold())


def fit_log_crr_projection() -> Any:
    """The stacked two-fold TMLE of the log conditional risk ratio projection (family P14)."""
    return _conditional_contrast("log_ratio").estimate(**_logistic_two_fold())


def _curve(identified: Any, **settings: Any) -> Any:
    """The effect curve of a two-fold logistic TMLE fit of ``identified``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return identified.estimate(**_logistic_two_fold(), **settings).effect_curve()


def fit_curve_projection() -> Any:
    """The CATE curve of :func:`fit_cate_projection`: two modifiers, one split (P1 3.5)."""
    return _curve(_conditional_contrast())


def fit_curve_projection_crr() -> Any:
    """The log conditional risk ratio curve of :func:`fit_log_crr_projection`."""
    return _curve(_conditional_contrast("log_ratio"))


def fit_curve_projection_one_modifier() -> Any:
    """The CATE curve on ``Linear(["W1"])``: no modifier can be dropped from its basis."""
    from cleverly import ConditionalContrast
    from cleverly.bases import Linear, Modifiers

    study = CausalStudy(
        _modifier_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
    )
    return _curve(study.identify(ConditionalContrast(Modifiers(["W1"]), model=Linear(["W1"]))))


def fit_curve_projection_repeated() -> Any:
    """The CATE curve of a fit that repeats its split: no targeting curve is derived for it."""
    return _curve(_conditional_contrast(), repeats=2)


def fit_curve_ep() -> Any:
    """The EP curve of ``W1`` on a declared cosine sieve of size 2 (P1 PR 1).

    One modifier, so ``modifier_stability`` refuses, and the matched B-spline family holds
    fewer terms than the sieve declares, so ``stability`` refuses too.
    """
    from cleverly import ConditionalContrast
    from cleverly.bases import Cosine, Modifiers, Sieve
    from cleverly.methods import EPMethod

    study = CausalStudy(
        _modifier_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2")),
    )
    method = EPMethod(sieve=Sieve(Cosine(["W1"], size=3), size=2)).with_overrides(
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        random_state=0,
    )
    contrast = ConditionalContrast(Modifiers(["W1"], domains={"W1": (-1, 1)}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(contrast).estimate(method)


def fit_curve_without_fit() -> Any:
    """:func:`fit_curve_projection` without its producing fit: the replay gate refuses all."""
    return dataclasses.replace(_fitted(fit_curve_projection), fit=None)


def fit_snmm() -> Any:
    """A two-node structural nested mean model of ``make_longitudinal(300, 0)``, five folds."""
    from cleverly.learners import GLM
    from cleverly.longitudinal import StructuralNestedMean

    frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return StructuralNestedMean(
            {"always": 1, "never": 0},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=5,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )


def fit_blip_projection() -> Any:
    """A two-node blip projection of ``make_longitudinal(300, 0)``, two folds."""
    from cleverly.learners import GLM
    from cleverly.longitudinal import BlipProjection

    frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BlipProjection(
            features={2: ["L2"]},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            n_folds=2,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )


def fit_blip_projection_censored() -> Any:
    """:func:`fit_blip_projection` with censoring, so node 2 runs its pre-node stage."""
    from cleverly.learners import GLM
    from cleverly.longitudinal import BlipProjection

    frame, _ = make_longitudinal(n=300, seed=0, censoring=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BlipProjection(
            features={2: ["L2"]},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=GLM(family="binomial"),
            pseudo_learner=GLM(family="gaussian"),
            n_folds=2,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def fit_dose_response() -> Any:
    """A two-fold kernel-smoothed dose-response curve of a binary outcome, three doses."""
    from cleverly.estimators.dose_response import DoseResponse, DoseResponseTMLE

    rng = np.random.default_rng(0)
    n = 500
    w = rng.normal(size=n)
    dose = rng.normal(2.5 + 0.6 * w, 1.2)
    y = rng.binomial(1, expit(-1 + 0.5 * dose - 0.08 * dose * dose + 0.4 * w))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DoseResponseTMLE(
            DoseResponse.spanning((1.0, 4.0), 3, fractions=(0.25,)),
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=2,
        ).fit(
            pd.DataFrame({"Y": y, "A": dose, "W": w}), outcome="Y", treatment="A", covariates=["W"]
        )


def _mediation_frame(*, arms: int = 2, confounder: bool = True, continuous: bool = False) -> Any:
    """A 400-row mediation draw: W, A, a binary Z, a binary and a continuous mediator, Y."""
    rng = np.random.default_rng(0)
    n = 400
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(0.3 * w)) if arms == 2 else rng.integers(0, arms, size=n)
    z = rng.binomial(1, expit(-0.2 + 0.6 * a + 0.3 * w)) if confounder else np.zeros(n)
    m1 = rng.binomial(1, expit(-0.3 + 0.7 * a + 0.6 * z - 0.4 * w))
    m2 = rng.normal(0.4 * a + 0.5 * z + 0.3 * m1 + 0.2 * w)
    eta = -0.5 + 0.4 * a + 0.5 * z + 0.5 * m1 + 0.3 * m2 + 0.3 * w
    y = np.clip(rng.normal(eta, 0.5), -3.0, 3.0) if continuous else rng.binomial(1, expit(eta))
    frame = pd.DataFrame({"Y": y, "A": a, "M1": m1, "M2": m2, "W": w})
    if confounder:
        frame["Z"] = z
    return frame


def _mediation_learners() -> dict[str, Any]:
    return {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "intermediate_learner": LogisticRegression(max_iter=1000),
        "pseudo_learner": LinearRegression(),
    }


def fit_mediation_interventional() -> Any:
    """Interventional mediation effects with a binary confounder, through ``CausalStudy``."""
    from cleverly import CausalStudy, InterventionalMediation, MediatedTreatment

    study = CausalStudy(
        _mediation_frame(),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
    )
    return study.identify(InterventionalMediation()).estimate(
        **_mediation_learners(), n_folds=10, random_state=0
    )


def fit_mediation_natural(*, functional: str = "natural", scale: str = "ratio") -> Any:
    """Natural mediation effects on the ratio scale, no confounder, fitted by the engine.

    ``functional="interventional"`` fits the interventional effects of the same draw.
    """
    from cleverly.data.mediation_data import MediationData
    from cleverly.estimators import MediationTMLE

    data = MediationData.from_design(
        _mediation_frame(confounder=False),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder=None,
    )
    return MediationTMLE(
        functional=functional, scale=scale, n_folds=10, random_state=0, **_mediation_learners()
    ).fit(data)


def fit_mediation_three_arm() -> Any:
    """Interventional effects of arm 2 against arm 0 of a three-arm treatment."""
    from cleverly import CausalStudy, InterventionalMediation, MediatedTreatment

    study = CausalStudy(
        _mediation_frame(arms=3),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
    )
    return study.identify(InterventionalMediation(treated=2, control=0)).estimate(
        **_mediation_learners(), n_folds=2, random_state=0
    )


def fit_mediation_continuous_outcome(*, confounder: bool = True) -> Any:
    """Interventional effects of a bounded continuous outcome, declared by ``q_bounds``."""
    from cleverly import CausalStudy, InterventionalMediation, MediatedTreatment

    study = CausalStudy(
        _mediation_frame(continuous=True, confounder=confounder),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z" if confounder else None,
        ),
    )
    learners = {**_mediation_learners(), "outcome_learner": LinearRegression()}
    return study.identify(InterventionalMediation()).estimate(
        **learners, n_folds=10, random_state=0, q_bounds=(-3.0, 3.0)
    )


def fit_dose_response_study() -> Any:
    """The curve of :func:`fit_dose_response`, fitted through ``CausalStudy``."""
    from cleverly import CausalStudy, DoseResponseCurve, PointTreatment
    from cleverly.dose_response import DoseResponse

    rng = np.random.default_rng(0)
    n = 500
    w = rng.normal(size=n)
    dose = rng.normal(2.5 + 0.6 * w, 1.2)
    y = rng.binomial(1, expit(-1 + 0.5 * dose - 0.08 * dose * dose + 0.4 * w))
    study = CausalStudy(
        pd.DataFrame({"Y": y, "A": dose, "W": w}),
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), treatment_kind="continuous"
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(
            DoseResponseCurve(DoseResponse.spanning((1.0, 4.0), 3, fractions=(0.25,)))
        ).estimate(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            random_state=0,
            n_folds=2,
        )


def _exposure_ranking_frame() -> Any:
    """Two binary candidate exposures and one covariate; the outcome is binary."""
    rng = np.random.default_rng(0)
    n = 300
    w = rng.normal(size=n)
    x1 = rng.binomial(1, expit(w))
    x2 = rng.binomial(1, 0.5, size=n)
    y = rng.binomial(1, expit(-0.5 + x1 + 0.5 * w))
    return pd.DataFrame({"Y": y, "X1": x1, "X2": x2, "W": w})


def _exposure_ranking(estimator: Any, **settings: Any) -> Any:
    from cleverly import rank_exposures

    options: dict[str, Any] = {"covariates": ("W",), **settings}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rank_exposures(
            _exposure_ranking_frame(),
            outcome="Y",
            candidates=("X1", "X2"),
            estimator=estimator,
            **options,
        )


def fit_exposure_ranking() -> Any:
    """Two candidates, each adjusting for ``W`` and the other candidate, by TMLE in sample."""
    return _exposure_ranking(TMLE(**linear_in_sample()))


def fit_exposure_ranking_drtmle() -> Any:
    """:func:`fit_exposure_ranking` by a three-fold DR-TMLE."""
    return _exposure_ranking(DRTMLE(**linear_drtmle(n_folds=3)))


def fit_exposure_ranking_ctmle() -> Any:
    """:func:`fit_exposure_ranking` by C-TMLE0, the derivative strategy, which has inference."""
    return _exposure_ranking(linear_ctmle("derivative", lambdas=(0.01, 0.03)))


def fit_exposure_ranking_mixed() -> Any:
    """``X2`` adjusts for ``W`` alone, so its benchmark refuses while ``X1``'s runs (M2)."""
    return _exposure_ranking(
        TMLE(**linear_in_sample()), covariates=("W", "X2"), adjust_for_other_candidates=False
    )


def fit_exposure_ranking_no_fits() -> Any:
    """:func:`fit_exposure_ranking` with ``keep_fits=False``: every row refuses (K7)."""
    return _exposure_ranking(TMLE(**linear_in_sample()), keep_fits=False)


def fit_four_arm() -> Any:
    """An ATE fit at a randomized four-arm treatment, 600 rows (the ``arms4`` key)."""
    rng = np.random.default_rng(3)
    n = 600
    w = rng.normal(size=(n, 2))
    arm = rng.integers(0, 4, size=n)
    y = 0.3 * arm + w[:, 0] - 0.5 * w[:, 1] + rng.normal(scale=0.8, size=n)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": arm.astype(float), "Y": y})
    return TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A").single()


def fit_vector_policy() -> Any:
    """A joint policy at a vector treatment, a flag ``F`` and a continuous dose ``D``.

    The natural course and a half-unit dose shift, by the stacked classifier ratio, on 400
    rows with a binary outcome (the ``vector`` key, family P7).
    """
    from cleverly.interventions import JointPolicy

    rng = np.random.default_rng(9)
    n = 400
    w = rng.normal(size=n)
    flag = rng.binomial(1, 1 / (1 + np.exp(-0.4 * w)))
    dose = 1.0 + 0.5 * flag + 0.3 * w + rng.normal(scale=0.7, size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-0.3 + 0.4 * flag + 0.3 * dose + 0.5 * w))))
    frame = pd.DataFrame({"W": w, "F": flag.astype(float), "D": dose, "Y": y.astype(float)})
    policies = [
        JointPolicy("natural", components={}, policy_kind="known"),
        JointPolicy("dose up", components={"D": Shift(0.5, cap=None)}, policy_kind="known"),
    ]
    data = CausalData.from_frame(
        frame, outcome="Y", treatment=["F", "D"], covariates=["W"], continuous_treatment=["D"]
    )
    return TMLE(**linear_in_sample(policies=policies, ratio="classifier")).fit(data).single()


def fit_atmle() -> Any:
    """The adaptive TMLE of a trial ATE augmented by external controls and treated rows.

    A pooled-form fit with cross-fitting off on 300 rows of a trial and an external source,
    which ``test_atmle_workflow`` draws. Every bound row refuses the adaptive working-model
    fit by name.
    """
    from cleverly import (
        AdaptiveTMLEMethod,
        CrossFitting,
        ModelSpec,
        TrialATE,
        TrialWithExternalData,
    )

    rng = np.random.default_rng(0)
    n = 300
    s = rng.binomial(1, 0.5, n)
    w = rng.normal(size=n)
    a = np.where(s == 1, rng.binomial(1, 0.5, n), rng.binomial(1, 0.3, n))
    y = 1.0 + a + w + 0.5 * (1 - s) * (1 + a) + rng.normal(size=n)
    frame = pd.DataFrame({"Y": y, "A": a, "W": w, "S": s})
    method = AdaptiveTMLEMethod(
        form="pooled",
        models=ModelSpec(
            outcome_learner=LinearRegression(), treatment_learner=LogisticRegression()
        ),
        cross_fitting=CrossFitting(enabled=False, learner_folds=3),
    ).with_overrides(random_state=7)
    design = TrialWithExternalData(outcome="Y", treatment="A", adjustment=("W",), source="S")
    effect = CausalStudy(frame, design=design).identify(TrialATE(population="trial"))
    return effect.estimate(method=method)


def fit_few_clusters() -> Any:
    """``make_clustered(200, cluster_size=10, seed=7)``: 20 clusters, the ``t`` reference tier."""
    frame, _ = make_clustered(n=200, cluster_size=10, seed=7)
    return TMLE(**linear_in_sample()).fit(frame, outcome="Y", treatment="A", id="cluster").single()


def fit_floor_mixed_tmle() -> Any:
    """In-sample TMLE at its family's floor, 9 clusters: mixed estimate statuses (X54 B1).

    The ATE reads the family floor (9 since S-l1, X54 (l)) and keeps ``"influence_curve"``; the
    arm means read their floor of 15 and take ``"few_cluster_estimand_plugin"``.
    """
    frame, _ = make_clustered(n=9 * 30, cluster_size=30, seed=7)
    return (
        TMLE(**linear_in_sample(estimands=("ate", "ey1", "ey0")))
        .fit(frame, outcome="Y", treatment="A", id="cluster")
        .single()
    )


def fit_floor_mixed_ltmle() -> Any:
    """In-sample LTMLE at its family's floor on its measured design: one binary node, no
    censoring, 6 clusters. The always-versus-never contrast keeps ``"influence_curve"``; the
    two means take ``"few_cluster_estimand_plugin"`` (X54 B1)."""
    rng = np.random.default_rng(11)
    n = 240
    w1 = rng.standard_normal(n)
    a = (rng.random(n) < 1.0 / (1.0 + np.exp(-0.4 * w1))).astype(float)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-(0.3 * w1 + 0.5 * a)))).astype(float)
    frame = pd.DataFrame({"W1": w1, "A": a, "Y": y, "site": np.arange(n) * 6 // n})
    estimator = LTMLE(
        {"always": 1, "never": 0},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=1,
        random_state=5,
        simultaneous=False,
    )
    return estimator.fit(frame, outcome="Y", treatment=["A"], baseline=["W1"], id="site")


def _fit_ltmle_jackknife(n_folds: int) -> Any:
    """The two-node regime fit of ``make_longitudinal(400, 12)`` in 20 clusters of 20 units."""
    frame, _ = make_longitudinal(n=400, seed=12)
    frame["site"] = np.arange(len(frame)) // 20
    estimator = LTMLE(
        {"always": 1, "never": 0},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=n_folds,
        random_state=5,
        simultaneous=False,
        cluster_variance="jackknife",
    )
    return estimator.fit(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W1", "W2"],
        time_varying=[[], ["L2"]],
        censoring=["C1", "C2"],
        id="site",
    )


def fit_tmle_stacked_jackknife() -> Any:
    """Stacked two-fold TMLE with the cluster jackknife on 20 clusters of 20 rows (X54 (j)).

    A binary ``make_clustered(400, cluster_size=20, seed=7)``. ``few-cluster-floor-stacked`` admits the
    stacked jackknife from :data:`cleverly.inference.cluster_jackknife.STACKED_JACKKNIFE_CLUSTERS`
    clusters, so the fit reports its jackknife intervals.
    """
    frame, _ = make_clustered(n=400, cluster_size=20, seed=7, family="binomial")
    settings = linear_in_sample(
        outcome_learner=LogisticRegression(max_iter=1000),
        cross_fit=True,
        n_folds=2,
        cluster_variance="jackknife",
    )
    return TMLE(**settings).fit(frame, outcome="Y", treatment="A", id="cluster").single()


def fit_ltmle_jackknife() -> Any:
    """The in-sample clustered LTMLE fit with the cluster jackknife variance."""
    return _fit_ltmle_jackknife(1)


def fit_ltmle_jackknife_cross_fitted() -> Any:
    """The clustered LTMLE fit cross-fitted over 5 folds, with the cluster jackknife."""
    return _fit_ltmle_jackknife(5)


def fit_ltmle_jackknife_refit_withheld() -> Any:
    """Twelve clusters where only cluster 0 treats at the first node, with the jackknife.

    The refit without cluster 0 has no unit that follows ``always`` and raises, so every
    estimate takes ``"jackknife_refit_plugin"``: the point is kept, the interval withheld
    (X54 (c), the reachable state of ``TestAWithheldRefit``).
    """
    frame, _ = make_longitudinal(n=400, seed=12)
    frame = frame.loc[frame["Y"].notna()].drop(columns=["C1", "C2"]).reset_index(drop=True)
    frame = frame.iloc[:240].assign(site=np.arange(240) // 20)
    frame.loc[frame["site"] != 0, "A1"] = 0.0
    estimator = LTMLE(
        {"always": 1, "never": 0},
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=1,
        random_state=5,
        simultaneous=False,
        cluster_variance="jackknife",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            id="site",
        )


def fit_fold_targeted_repeated() -> Any:
    """A fold-targeted, fold-evaluated two-fold fit repeated over two draws.

    The outcome is binary, ``make_binary_outcome(400, 17)``, so the cross-fitted fit needs
    no declared outcome support.
    """
    frame, _ = make_binary_outcome(n=400, seed=17)
    estimator = TMLE(
        **linear_in_sample(
            outcome_learner=LogisticRegression(max_iter=1000),
            cross_fit=True,
            n_folds=2,
            repeats=2,
            cv_evaluation=True,
            targeting_scheme="fold",
            estimands=("ate",),
        )
    )
    return estimator.fit(frame, outcome="Y", treatment="A").single()


def fit_policy_means() -> Any:
    """A study fit of two policy means of a continuous dose, one of them zero-delta.

    A kind fitted by an estimator directly records no identification, so
    ``simulated_confounding`` refuses it for the whole fit. A study records the
    identification, so this kind's ``simulated_confounding`` row resolves each request.
    The first reported mean is the zero-delta one, which the call refuses, so the
    estimand the sweep supplies is a refused value.
    """
    return _fit_shift_policies(means=True)


def fit_natural_course_study() -> Any:
    """A study fit of the complete-outcome natural-course mean, which reports ``ey_obs`` alone.

    The mean reads the observed law alone, so the fit runs no learner (X152-F1): the rows that
    read a nuisance are not applicable, and ``marginal_bounds`` is unavailable because no
    treatment mechanism was fitted. The fit is arm-indexed, and it reports no arm-indexed mean
    and no linear contrast, so the ``bound_parameters`` rule is the first omitted-variable rule
    that refuses it. The
    ``natural_course`` kind has missing outcomes, so the response rule refuses it first.
    Given the estimand, its ``refute`` row defers on ``tests=`` as that kind's does. The bare
    ``simulated_confounding`` row reads unavailable, because no reported name runs. The
    builder is cached, so each call returns a copy with an empty report cache.
    """
    return dataclasses.replace(_fit_attributable("ey_obs", family="gaussian", strata=False))


# ------------------------------------------------------------------ reconfigured results


def discrete_fit(**overrides: Any) -> Any:
    """A fit of the discrete law with the linear learners, in sample unless overridden."""
    estimator = TMLE(**linear_in_sample(**overrides))
    return estimator.fit(discrete_law.frame(), outcome="Y", treatment="A").single()


def cross_fitted() -> Any:
    """A cross-fitted fit of the discrete law in two folds."""
    return discrete_fit(cross_fit=True, n_folds=2)


def reconfigured(result: Any, **configuration: Any) -> Any:
    """A copy of ``result`` whose estimator is given ``configuration`` after construction.

    ``__init__`` refuses each configuration the tests use, so only a copied or modified
    estimator can carry one.
    """
    old = loads(dumps(result))
    vars(old.estimator).update(configuration)
    return loads(dumps(old))


def without_provenance() -> Any:
    """A supplied-plan fit given a plan that records no generator."""
    result = fit_split_plan()
    return reconfigured(result, split_plan=SplitPlan(result.estimator.split_plan.assignments))


def ctmle_stratified() -> Any:
    """An in-sample greedy collaborative fit given a stratified fold policy."""
    estimator = linear_ctmle("greedy", **SELECTOR_CONFIGS["greedy"], estimands=("ate",))
    result = estimator.fit(discrete_law.frame(), outcome="Y", treatment="A").single()
    return reconfigured(result, stratify_folds="treatment")


def unbounded_scale_ate(engine: type[TMLE] = TMLE, **settings: Any) -> Any:
    """A cross-fitted binary-treatment fit with declared bounds, given none after the fit.

    A copied estimator can carry this shape. ``engine`` is :class:`TMLE` or
    :class:`DRTMLE`, and ``settings`` extend its linear learners. The fit reports ``ate``
    among its estimands, so the replay slots read it with that estimand.
    """
    frame = _linear_frame()
    bounds = outcome_bounds(frame)
    if engine is DRTMLE:
        estimator: TMLE = DRTMLE(**linear_drtmle(n_folds=3, q_bounds=bounds, **settings))
    else:
        estimator = TMLE(**linear_in_sample(cross_fit=True, n_folds=2, q_bounds=bounds, **settings))
    return reconfigured(estimator.fit(frame, outcome="Y", treatment="A").single(), q_bounds=None)


def unbounded_scale() -> Any:
    """A cross-fitted continuous-dose fit with declared bounds, given none after the fit.

    It keeps ``stratify_folds="none"``, so its refit meets the scale refusal.
    ``reconfigured_stratified`` holds the fold policy.
    """
    frame = dose_frame()
    result = fit_shift(frame, cross_fit=True, n_folds=2, q_bounds=outcome_bounds(frame))
    return reconfigured(result, q_bounds=None)


def reconfigured_ctmle_clustered() -> Any:
    """An in-sample outcome-adaptive collaborative fit, given clustered data after the fit.

    This version refuses C-TMLE on clustered data in the collaborative override of the
    refit preflight alone. The outcome-adaptive strategy meets no fold-policy refusal
    first. The fit adjusts for ``W1`` and ``W2``, and the copy carries the same rows with
    ``cluster`` as their id.
    """
    frame, _ = make_clustered(n=400, cluster_size=10, seed=7)
    estimator = linear_ctmle("oat", estimands=("ate",))
    fitted = estimator.fit(frame, outcome="Y", treatment="A", covariates=("W1", "W2")).single()
    clustered = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=("W1", "W2"), id="cluster"
    )
    return loads(dumps(dataclasses.replace(fitted, data=clustered)))


def reconfigured_stratified() -> Any:
    """The two-fold cross-fitted fit given ``stratify_folds="treatment"`` after the fit."""
    return reconfigured(cross_fitted(), stratify_folds="treatment")


# ----------------------------------------------------------------------- longitudinal


def fit_ltmle(n: int = 400) -> Any:
    """The in-sample two-node regime fit of ``make_longitudinal(n, 12)``."""
    frame, _ = make_longitudinal(n=n, seed=12)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    return study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=3,
        learner_folds=2,
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def _fit_mtp_censored(estimator: str) -> Any:
    """A three-node continuous-treatment policy fit with dropout after each node, five folds.

    Law P-C of ``mtp-pricing-censored`` at 600 rows: a modified policy on a continuous
    treatment, the learned classifier ratio and a logistic censoring factor, cross-fitted as the
    supported rows ``G39.<engine>.tau3_cross_fitted_censored`` are (X77).
    """
    from tests.studies import canonical_mtp_pricing_censored as censored
    from tests.studies import mtp_pricing_censored_common as law_pc

    return censored.fit(
        law_pc.sample(600, 3),
        estimator=estimator,
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=5,
    )


def fit_ltmle_mtp_censored() -> Any:
    return _fit_mtp_censored("ltmle")


def fit_sdr_mtp_censored() -> Any:
    return _fit_mtp_censored("sdr")


def _fit_point_survival(**settings: Any) -> Any:
    """A two-arm survival curve fit on ``make_point_survival(600, 3)``, in sample."""
    frame, _ = make_point_survival(n=600, seed=3, n_times=4)
    study = CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )
    return study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0")).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
        **settings,
    )


def fit_ltmle_known_sample_weights() -> Any:
    """A weighted LTMLE whose declared node factors are read in the sample (Fix-16).

    The censored SMART law with a weight that reads ``L0``, ``A1`` and ``C1``: the first
    treatment and retention nodes are estimated tilts, and the second retention, one for every
    unit still observed, is divided by.
    """
    frame = known_mechanism.smart_frame(censoring=True)
    frame["w"] = (1.0 + frame["L0"]) * (1.0 + 2.0 * frame["A1"]) * (1.0 + frame["C1"])
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["L0"],
            time_varying=[[], ["L1"]],
            censoring=["C1", "C2"],
            weights="w",
            treatment_probabilities=known_mechanism.SMART_TREATMENT,
            censoring_probabilities=known_mechanism.SMART_CENSORING,
            mechanism_law="sample",
        ),
    )
    return study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
        outcome_learner=LogisticRegression(max_iter=1000),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def fit_hazard() -> Any:
    """The per-horizon hazard fit of the X14 survival curve."""
    return _fit_point_survival(survival_model="hazard")


def fit_ltmle_boundary_node() -> Any:
    """The per-horizon hazard fit with no event in arm ``a1`` at node 2.

    The arm's hazard regression at node 2 holds one value, so the estimates at horizons 2 to
    4 add the boundary-node supplement to their influence-curve variance
    (:mod:`cleverly.inference.node_variance`), while horizon 1 reads the curve alone.
    """
    frame, _ = make_point_survival(n=600, seed=3, n_times=4)
    frame.loc[(frame["A"] == 1) & (frame["time"] == 2), "event"] = 0
    study = CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )
    return study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0")).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        survival_model="hazard",
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def fit_ltmle_boundary_node_iterated() -> Any:
    """The clustered iterated-mean fit with no event in arm ``a1`` at node 2.

    Law A's path of ``boundary-node-ltmle``: the arm's node-2 regression holds one value, so
    the estimates at horizons 2 to 4 add the supplement summed within clusters of ten.
    """
    frame, _ = make_point_survival(n=600, seed=3, n_times=4)
    frame.loc[(frame["A"] == 1) & (frame["time"] == 2), "event"] = 0
    frame["site"] = np.arange(len(frame)) // 10
    study = CausalStudy(
        frame,
        design=TimeToEvent(
            time="time", event="event", treatment="A", baseline=["W1", "W2"], cluster="site"
        ),
    )
    return study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0")).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def fit_hazard_one_step() -> Any:
    """The one-step whole-curve hazard fit."""
    return _fit_point_survival(survival_model="hazard", targeting="one_step")


def fit_hazard_ratio_trim() -> Any:
    """The iterative hazard curve with a binding ``ratio_trim=0.5`` (X80).

    The trimmed status supplies no inference, so every row that needs an interval refuses.
    """
    return _fit_point_survival(survival_model="hazard", targeting="iterative", ratio_trim=0.5)


def _hazard_msm_design(label: Any, horizon: int, frame: Any) -> Any:
    """The working model ``logit m = b0 + b1 a + b2 t`` over the two arms' horizon cells."""
    n = len(frame)
    arm = 1.0 if str(label) == "a1" else 0.0
    return np.column_stack([np.ones(n), np.full(n, arm), np.full(n, float(horizon))])


def fit_hazard_msm() -> Any:
    """The one-step hazard fit projected onto a working model over its cells (X70 (d))."""
    frame, _ = make_point_survival(n=600, seed=3, n_times=4)
    study = CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )
    model = MSM(design=_hazard_msm_design, terms=("1", "a", "t"), design_kind="known", link="logit")
    return study.identify(MSMProjection(model, regimens={"a1": 1, "a0": 0})).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        survival_model="hazard",
        targeting="one_step",
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def _one_level_up(a: Any, history: Any) -> Any:
    """``d(a) = min(a + 1, 2)`` on the three arms."""
    return np.minimum(np.asarray(a, dtype=float) + 1.0, 2.0)


def fit_hazard_mtp() -> Any:
    """A modified treatment policy on three arms against arm 0, on the hazard path (X70 (c))."""
    frame, _ = make_point_survival(n=600, seed=3, n_times=4, arms=3)
    study = CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )
    up = ModifiedPolicy("up", apply=_one_level_up, policy_kind="known")
    return study.identify(RegimeContrast(regimens={"up": up, "a0": 0}, reference="a0")).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        survival_model="hazard",
        targeting="one_step",
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def fit_hazard_time_varying() -> Any:
    """The one-step hazard fit of a held design with a covariate after baseline (X70 (b1))."""
    frame, _ = make_point_survival(n=600, seed=3, n_times=3, layout="wide", time_varying=True)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome=["Y1", "Y2", "Y3"],
            treatment="A",
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"], ["L3"]],
            censoring=["C1", "C2", "C3"],
        ),
    )
    return study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0")).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        pseudo_learner=LinearRegression(),
        survival_model="hazard",
        targeting="one_step",
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def fit_hazard_multinode(**options: Any) -> Any:
    """The iterative hazard fit of a treatment at two nodes with baseline covariates (X70 (a)).

    In sample unless ``options`` say otherwise; they override the estimate's settings.
    """
    frame, _ = make_longitudinal_survival(n=600, seed=12)
    study = CausalStudy(
        frame.drop(columns=["L2"]),
        design=LongitudinalTreatment(
            outcome=["Y1", "Y2"],
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            censoring=["C1", "C2"],
        ),
    )
    return study.identify(RegimeContrast(regimens={"a1": 1, "a0": 0}, reference="a0")).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        survival_model="hazard",
        targeting="iterative",
        random_state=5,
        simultaneous=False,
        **{**IN_SAMPLE, **options},
    )


def _multinode_policy(frame: Any) -> Any:
    """A known policy at both nodes: treat with 0.3 at node 1, after it 0.2 plus 0.4 when L2 > 0."""
    if "L2" in frame.columns:
        p = 0.2 + 0.4 * (np.asarray(frame["L2"], dtype=float) > 0.0)
    else:
        p = np.full(len(frame), 0.3)
    return np.column_stack([1.0 - p, p])


def fit_hazard_time_varying_multinode() -> Any:
    """The one-step hazard fit of a treatment at two nodes and a covariate after baseline.

    X70 part (b2): the backward pass with the multi-node slot rule, under static arms and a
    known policy at both nodes.
    """
    from cleverly.interventions import Stochastic
    from cleverly.longitudinal import DynamicRegimen

    frame, _ = make_longitudinal_survival(n=600, seed=12)
    node = Stochastic(_multinode_policy, "policy", density_kind="known")
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome=["Y1", "Y2"],
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    regimens = {"a1": 1, "a0": 0, "policy": DynamicRegimen("policy", (node, node))}
    return study.identify(RegimeContrast(regimens=regimens, reference="a0")).estimate(
        outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
        treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
        censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
        pseudo_learner=LinearRegression(),
        survival_model="hazard",
        targeting="one_step",
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def fit_isotonic() -> Any:
    """The iterated-mean fit with its curve projected."""
    return _fit_point_survival(isotonic=True, pseudo_learner=LinearRegression())


def fit_ipsi() -> Any:
    """The in-sample two-node odds-tilt fit of ``make_longitudinal(400, 12)``, by IPSI."""
    frame, _ = make_longitudinal(n=400, seed=12)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    return study.identify(IncrementalEffect([Incremental(1.0), Incremental(2.0)])).estimate(
        method="ipsi",
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        learner_folds=2,
        random_state=5,
        simultaneous=False,
        **IN_SAMPLE,
    )


def _fit_baseline(method: str) -> Any:
    """The in-sample two-node regime fit of ``make_longitudinal(400, 12)`` by a baseline."""
    frame, _ = make_longitudinal(n=400, seed=12)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    return study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
        method=method, random_state=5, simultaneous=False
    )


def fit_gcomp() -> Any:
    """The two-node regime fit of ``make_longitudinal(400, 12)``, by g-computation."""
    return _fit_baseline("gcomp")


def fit_ipw() -> Any:
    """The two-node regime fit of ``make_longitudinal(400, 12)``, by IPW."""
    return _fit_baseline("ipw")


def fit_gformula(rule: bool = False) -> Any:
    """The two-node regime fit of ``make_longitudinal(400, 12)``, by the parametric g-formula.

    With ``rule``, a known rule that reads the simulated ``L2`` joins the plans: the g-formula
    evaluates it on simulated histories, so its support kind is ``rule``.
    """
    from cleverly.longitudinal import DynamicRegimen

    plans: dict[str, Any] = {"always": 1, "never": 0}
    if rule:
        plans["rule"] = DynamicRegimen(
            "rule",
            (1, lambda history: (np.asarray(history["L2"], dtype=float) > 0).astype(int)),
            rule_kind="known",
        )
    frame, _ = make_longitudinal(n=400, seed=12)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    # The rule's contrast with ``never`` has the fixed null 0 the placebo refits read.
    estimand = RegimeContrast(plans, reference="never") if rule else RegimeMean(plans)
    return study.identify(estimand).estimate(
        method=ParametricGFormulaMethod(covariate_types={"L2": "normal"}),
        random_state=5,
        simultaneous=False,
    )


def _constant_outcome_frame(n: int, seed: int) -> Any:
    """``make_binary_outcome(n, seed)`` and the three-fold split a fit with ``random_state=0`` draws.

    The split reads no outcome, so a frame can be shaped against it before the fit.
    """
    frame, _ = make_binary_outcome(n=n, seed=seed)
    return frame, np.asarray(make_folds(n, 3, random_state=0).assignment)


def fit_per_arm_constant_fold() -> Any:
    """A cross-fitted per-arm fit whose arm-1 training rows of one fold hold ``Y = 0`` only.

    Arm 1 keeps its events in fold 1 alone, so the fold that holds them out predicts 0 for arm
    1 (the constant-target rule) while the other folds fit the learner.
    """
    frame, folds = _constant_outcome_frame(400, 17)
    frame.loc[(frame["A"] == 1) & (folds != 0), "Y"] = 0
    estimator = TMLE(
        **linear_in_sample(
            outcome_learner=LogisticRegression(max_iter=1000),
            cross_fit=True,
            n_folds=3,
            outcome_by_arm=True,
        )
    )
    result = estimator.fit(frame, outcome="Y", treatment="A").single()
    assert result.nuisance.outcome_constant_folds == (1,)
    return result


def _pooled_constant_fold(**options: Any) -> Any:
    """A cross-fitted pooled fit whose events all sit in fold 1, so fold 1's complement has none.

    The plain TMLE's pooled outcome regression predicts 0 in that fold (the constant-target
    rule, X54 part (e)) where the preflight used to refuse the draw.
    """
    frame, folds = _constant_outcome_frame(400, 17)
    frame.loc[folds != 0, "Y"] = 0
    estimator = TMLE(
        **linear_in_sample(
            outcome_learner=LogisticRegression(max_iter=1000), cross_fit=True, n_folds=3, **options
        )
    )
    result = estimator.fit(frame, outcome="Y", treatment="A").single()
    assert result.nuisance.outcome_constant_folds == (1,)
    assert np.all(result.nuisance.outcome.observed[folds == 0] == 0.0)
    return result


def fit_pooled_constant_fold() -> Any:
    """The stacked form of :func:`_pooled_constant_fold`."""
    return _pooled_constant_fold()


def fit_cv_evaluation_constant_fold() -> Any:
    """The fold-evaluated form of :func:`_pooled_constant_fold` (``rr`` and ``or`` refuse there)."""
    return _pooled_constant_fold(cv_evaluation=True, estimands=("ate", "ey1", "ey0"))


def fit_per_arm_constant_arm() -> Any:
    """An in-sample per-arm fit whose arm 1 holds ``Y = 0`` only: its estimates withhold."""
    frame, _ = make_binary_outcome(n=400, seed=17)
    frame.loc[frame["A"] == 1, "Y"] = 0
    estimator = TMLE(
        **linear_in_sample(outcome_learner=LogisticRegression(max_iter=1000), outcome_by_arm=True)
    )
    result = estimator.fit(frame, outcome="Y", treatment="A").single()
    assert result["ate"].inference == "constant_arm_cell_plugin"
    return result


def fit_drtmle_constant_pair() -> Any:
    """A foldwise DR-TMLE fit whose rows outside folds 1 and 2 hold ``Y = 1`` only."""
    frame, folds = _constant_outcome_frame(240, 11)
    frame.loc[folds == 2, "Y"] = 1
    estimator = DRTMLE(
        **linear_drtmle(
            outcome_learner=LogisticRegression(max_iter=1000), n_folds=3, estimands=("ate",)
        )
    )
    result = estimator.fit(frame, outcome="Y", treatment="A").single()
    inner = result.nuisance.inner
    assert inner is not None and np.all(inner.outcome[0].observed[folds == 1] == 1.0)
    return result


#: The roles of ``make_longitudinal``: two binary nodes, censored after each.
LONGITUDINAL_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}


def _longitudinal_settings(**overrides: Any) -> dict[str, Any]:
    """Logistic and linear learners, in sample (one fold), with no simultaneous band."""
    return {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
        "learner_folds": 2,
        "random_state": 5,
        "simultaneous": False,
        "n_folds": 1,
        **overrides,
    }


def fit_sdr() -> Any:
    """The sequentially doubly robust estimator of two static regimens, two-fold cross-fitted.

    ``make_longitudinal(400, 12)``. The fit is the ``sdr`` engine and the longitudinal
    ``cross_fitted`` scheme.
    """
    from cleverly.longitudinal import SDR

    frame, _ = make_longitudinal(n=400, seed=12)
    settings = _longitudinal_settings(n_folds=2)
    return SDR({"always": 1, "never": 0}, reference="never", **settings).fit(
        frame, **LONGITUDINAL_COLUMNS
    )


def fit_learned_regimen() -> Any:
    """A learned two-node rule pair, ``LTMLE(LearnedRegimen())`` (family learned).

    The panel and settings of :mod:`tests.unit.test_longitudinal_learned_regimen`. Its
    truncation and refutation rows refuse with the F27 record, since each runs the fit again
    and relearns the rules.
    """
    from tests.unit import test_longitudinal_learned_regimen as learned_regimen

    return learned_regimen.fit()


def fit_learned_regimen_three_node() -> Any:
    """A learned regimen at three nodes, ``LTMLE(LearnedRegimen())`` (family learned, X11 (b2)).

    The panel and settings of :mod:`tests.unit.test_longitudinal_learned_regimen_k`. Every
    surface answers as the two-node kind does: the truncation and refutation rows refuse with
    the F27 record.
    """
    from tests.unit import test_longitudinal_learned_regimen_k as learned_regimen_k

    return learned_regimen_k.fit()


#: The treated nodes of each regimen of :func:`fit_longitudinal_msm`.
_DURATION = {"always": 2.0, "never": 0.0}


def _duration_design(label: Any, horizon: int, rows: Any) -> Any:
    """An intercept and the regimen's treated nodes, the working model's design."""
    del horizon
    return np.column_stack([np.ones(len(rows)), np.full(len(rows), _DURATION[str(label)])])


def fit_longitudinal_msm() -> Any:
    """An LTMLE working model, an intercept and a duration, over always and never (family msm)."""
    from cleverly.longitudinal import LTMLE

    frame, _ = make_longitudinal(n=400, seed=12)
    msm = MSM(design=_duration_design, terms=("(intercept)", "duration"), design_kind="known")
    return LTMLE({"always": 1, "never": 0}, msm=msm, **_longitudinal_settings()).fit(
        frame, **LONGITUDINAL_COLUMNS
    )


def fit_competing() -> Any:
    """The cause-specific risks of relapse and death under always and never (family competing).

    ``make_longitudinal_competing(400, 5)``, two nodes, censored after each.
    """
    from cleverly.datasets import make_longitudinal_competing
    from cleverly.longitudinal import LTMLE

    frame, _ = make_longitudinal_competing(n=400, seed=5)
    columns = {**LONGITUDINAL_COLUMNS, "outcome": {"relapse": ("R1", "R2"), "death": ("D1", "D2")}}
    return LTMLE({"always": 1, "never": 0}, reference="never", **_longitudinal_settings()).fit(
        frame, **columns
    )


def fit_repeated() -> Any:
    """Always and never on a non-absorbing outcome measured at three nodes (family repeated).

    ``make_longitudinal_repeated(400, 7)``.
    """
    from cleverly.datasets import make_longitudinal_repeated
    from cleverly.longitudinal import LTMLE, Repeated

    frame, _ = make_longitudinal_repeated(n=400, seed=7, backend="pandas")
    return LTMLE({"always": 1, "never": 0}, reference="never", **_longitudinal_settings()).fit(
        frame,
        outcome=Repeated(["Y1", "Y2", "Y3"]),
        treatment=["A1", "A2", "A3"],
        baseline=["W"],
        time_varying=[[], ["L2"], ["L3"]],
        censoring=["C1", "C2", "C3"],
    )


def _categorical_frame(levels: int, n: int = 400, seed: int = 8) -> Any:
    """Two randomized nodes of ``levels`` integer arms, a binary covariate between them.

    ``W`` is standard normal and ``Y`` binary. No row is censored.
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a1 = rng.integers(0, levels, size=n)
    l2 = rng.binomial(1, 1 / (1 + np.exp(-(0.3 * w + 0.2 * a1))))
    a2 = rng.integers(0, levels, size=n)
    logit = -0.5 + 0.2 * a1 + 0.2 * a2 + 0.3 * w + 0.3 * l2
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return pd.DataFrame(
        {"W": w, "A1": a1.astype(float), "L2": l2.astype(float), "A2": a2.astype(float), "Y": y}
    )


#: The roles of :func:`_categorical_frame`.
CATEGORICAL_COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "time_varying": [[], ["L2"]],
}


def _tilted_density(rows: Any) -> Any:
    """A known stochastic node over three arms, the same on every row."""
    return np.tile([0.2, 0.3, 0.5], (len(rows), 1))


def fit_stochastic_categorical() -> Any:
    """A static plan and a known stochastic plan of a three-arm treatment at two nodes.

    The ``3`` treatment key and the ``stochastic`` regimen family, on
    :func:`_categorical_frame` at three arms.
    """
    from cleverly.interventions import Stochastic
    from cleverly.longitudinal import LTMLE, DynamicRegimen

    node = Stochastic(_tilted_density, "tilted", density_kind="known")
    regimens = {"low": 0.0, "tilted": DynamicRegimen("tilted", (node, node))}
    settings = _longitudinal_settings()
    settings.pop("censoring_learner")
    return LTMLE(regimens, reference="low", **settings).fit(
        _categorical_frame(3), **CATEGORICAL_COLUMNS
    )


def _minus_one(a: Any, h: Any) -> Any:
    """Each arm above the first moves down one arm."""
    values = np.asarray(a, dtype=float)
    return np.where(values >= 1, values - 1, values)


def fit_categorical_mtp() -> Any:
    """A modified treatment policy of a six-arm treatment at two nodes (the ``6`` key).

    The natural course and ``minus one`` on :func:`_categorical_frame` at six arms.
    """
    from cleverly.interventions import ModifiedPolicy
    from cleverly.longitudinal import LTMLE

    regimens = {
        "natural": Shift(0.0, cap=None),
        "minus one": ModifiedPolicy("minus one", apply=_minus_one, policy_kind="known"),
    }
    settings = _longitudinal_settings()
    settings.pop("censoring_learner")
    return LTMLE(regimens, reference="natural", **settings).fit(
        _categorical_frame(6), **CATEGORICAL_COLUMNS
    )


def fit_mixed_mtp() -> Any:
    """A joint policy at a mixed node, a flag and a continuous dose, at two nodes.

    The natural course and a half-unit dose shift at each node, by the classifier ratio, on
    400 rows (the ``mixed`` treatment key, family mtp).
    """
    from cleverly.interventions import JointPolicy
    from cleverly.longitudinal import LTMLE, DynamicRegimen

    rng = np.random.default_rng(10)
    n = 400
    w = rng.normal(size=n)
    f1 = rng.binomial(1, 1 / (1 + np.exp(-0.3 * w)))
    d1 = 1.0 + 0.5 * f1 + 0.3 * w + rng.normal(scale=0.7, size=n)
    l2 = rng.binomial(1, 1 / (1 + np.exp(-(0.2 * d1 - 0.2))))
    f2 = rng.binomial(1, 1 / (1 + np.exp(-(0.3 * l2 - 0.1))))
    d2 = 1.0 + 0.5 * f2 + 0.2 * d1 + rng.normal(scale=0.7, size=n)
    y = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 0.3 * d2 + 0.3 * w + 0.2 * f2))))
    frame = pd.DataFrame({"W": w, "F1": f1, "D1": d1, "L2": l2, "F2": f2, "D2": d2, "Y": y}).astype(
        float
    )

    def plan(label: str, components: Callable[[int], dict[str, Any]]) -> Any:
        nodes = tuple(
            JointPolicy(label, components=components(t), policy_kind="known") for t in (1, 2)
        )
        return DynamicRegimen(label, nodes)

    regimens = {
        "natural": plan("natural", lambda t: {}),
        "dose up": plan("dose up", lambda t: {f"D{t}": Shift(0.5, cap=None)}),
    }
    settings = _longitudinal_settings(ratio="classifier")
    settings.pop("censoring_learner")
    return LTMLE(regimens, reference="natural", **settings).fit(
        frame,
        outcome="Y",
        treatment=[["F1", "D1"], ["F2", "D2"]],
        baseline=["W"],
        time_varying=[[], ["L2"]],
        continuous_treatment=["D1", "D2"],
    )


def fit_eliminated() -> Any:
    """The risk of relapse under always and never with death eliminated (``eliminated`` key).

    ``make_longitudinal_competing(400, 5)``. The E-value refuses a fit that eliminates a
    cause, because its identification also needs no unmeasured common cause of the
    prevented events and the outcome (F16).
    """
    from cleverly.datasets import make_longitudinal_competing
    from cleverly.longitudinal import LTMLE

    frame, _ = make_longitudinal_competing(n=400, seed=5)
    columns = {**LONGITUDINAL_COLUMNS, "outcome": {"relapse": ("R1", "R2"), "death": ("D1", "D2")}}
    return LTMLE({"always": 1, "never": 0}, reference="never", **_longitudinal_settings()).fit(
        frame, eliminate=["death"], **columns
    )


def fit_separable() -> Any:
    """A separable effect beside two static arms of a held treatment (family separable).

    300 rows drawn from the exact two-cause survival law of
    :mod:`tests.discrete_law_point_survival`, whose frame realises the law by equally weighted
    rows, fitted by the one-step hazard fit that ``Separable`` needs with logistic learners.
    """
    from cleverly.longitudinal import LTMLE, Separable
    from tests.discrete_law_point_survival import survival_law

    law = survival_law(causes=2)
    frame = law.frame().sample(n=300, random_state=3).reset_index(drop=True)
    regimens = {"a0": 0, "a1": 1, "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")}
    settings = _longitudinal_settings(survival_model="hazard", targeting="one_step")
    settings.pop("pseudo_learner")
    return LTMLE(regimens, **settings).fit(frame, **law.fit_columns())


def _continuous_frame() -> pd.DataFrame:
    """Two causes with exact event and censoring times, n = 300."""
    rng = np.random.default_rng(0)
    n = 300
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-w)))
    h1 = np.exp(-1.5 + 0.5 * w - a)
    h2 = np.exp(-2.0 - 0.5 * w - 0.5 * a)
    t = rng.exponential(1 / (h1 + h2))
    cause = np.where(rng.uniform(size=n) < h1 / (h1 + h2), 1, 2)
    c = rng.exponential(1 / 0.15, n)
    return pd.DataFrame(
        {"time": np.minimum(t, c), "event": np.where(t <= c, cause, 0), "A": a, "W": w}
    )


def fit_study_continuous_survival_restricted() -> Any:
    """The study twin of :func:`fit_continuous_survival_restricted` (X123 part (g)).

    ``RegimeMean(restricted_horizons=(1.0,))`` on ``TimeToEvent(grid="continuous")`` with the
    same frame and settings, so the walk targets the same restricted means.
    """
    from cleverly.survival import CoxHazard

    design = TimeToEvent(
        time="time", event="event", treatment="A", baseline=["W"], grid="continuous"
    )
    effect = CausalStudy(_continuous_frame(), design=design).identify(
        RegimeMean(
            {"a1": 1, "a0": 0}, reference="a0", horizons=(0.5, 1.0), restricted_horizons=(1.0,)
        )
    )
    return effect.estimate(
        random_state=0,
        cross_fit=False,
        hazard_library=(CoxHazard("main"),),
        censoring_library=(CoxHazard("main"),),
    )


def _restricted_survival_study() -> CausalStudy:
    """``make_point_survival(600, 3)`` on its unit grid of four times (X123 part (g))."""
    frame, _ = make_point_survival(n=600, seed=3, n_times=4)
    return CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )


def fit_ltmle_restricted() -> Any:
    """LTMLE with ``restricted_horizons=(4,)``: the risks and each arm's restricted means.

    The engine twin of the binned restricted-mean study kinds, on the same prepared data.
    """
    from cleverly.longitudinal import LTMLE

    return LTMLE(
        {"a1": 1, "a0": 0}, reference="a0", restricted_horizons=(4,), **_longitudinal_settings()
    ).fit(_restricted_survival_study().data)


def _fit_restricted_study(estimand: Any) -> Any:
    return (
        _restricted_survival_study()
        .identify(estimand)
        .estimate(
            outcome_learner=LogisticRegression(max_iter=1000),
            pseudo_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            random_state=5,
            simultaneous=False,
            **IN_SAMPLE,
        )
    )


def fit_study_time_to_event_restricted() -> Any:
    """``RegimeMean(restricted_horizons=(4,))`` on the binned grid: risks and restricted means."""
    return _fit_restricted_study(
        RegimeMean({"a1": 1, "a0": 0}, reference="a0", restricted_horizons=(4,))
    )


def fit_study_time_to_event_restricted_contrast() -> Any:
    """``RegimeContrast(restricted_horizons=(4,))``: risk and restricted-mean differences."""
    return _fit_restricted_study(
        RegimeContrast({"a1": 1, "a0": 0}, reference="a0", restricted_horizons=(4,))
    )


def fit_continuous_survival(
    restricted_horizons: tuple[float, ...] = (),
    variance: str = "switched",
    n_bootstrap: int = 0,
    simultaneous: bool = False,
    horizons: tuple[float, ...] = (0.5, 1.0),
) -> Any:
    """The in-sample continuous-time survival TMLE of two causes at two times, n = 300.

    One main-terms Cox model for each hazard and the default treatment selection, so the fit
    selects nothing by cross-validated partial likelihood and runs in well under a second.
    ``variance`` is the fit's variance option, the default switched variance unless a kind
    names another. ``n_bootstrap`` and ``simultaneous`` add the full-refit bootstrap and the
    bands.
    """
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard

    frame = _continuous_frame()
    return ContinuousSurvivalTMLE(
        list(horizons),
        restricted_horizons=restricted_horizons,
        variance=variance,
        cross_fit=False,
        n_bootstrap=n_bootstrap,
        simultaneous=simultaneous,
        hazard_library=[CoxHazard("main")],
        censoring_library=[CoxHazard("main")],
        random_state=0,
    ).fit(frame, time="time", event="event", treatment="A", baseline=["W"])


def fit_continuous_survival_restricted() -> Any:
    """The continuous-time fit above with a restricted horizon at its last target time.

    The walk also targets each arm's restricted mean time lost to each cause, so the fit
    reports restricted means and their influence curves beside the risks.
    """
    return fit_continuous_survival(restricted_horizons=(1.0,))


def fit_continuous_survival_influence_curve() -> Any:
    """The continuous-time fit above under ``variance="influence_curve"``.

    The other continuous-time kinds read the default switched variance, so this kind asks
    every row of a fit whose estimates carry the influence-curve variance alone and no
    predictable-variation covariance.
    """
    return fit_continuous_survival(variance="influence_curve")


def fit_continuous_survival_bootstrap() -> Any:
    """The continuous-time fit above with 20 full-refit bootstrap replicates and both bands.

    Each estimate carries its percentile interval and the fit holds the studentized bootstrap
    band beside the multiplier band (X6 part (d)). Its target times are 1 and 1.5, where every
    resample keeps an event of each cause in each arm, so no refit fails and the bootstrap
    is not withheld.
    """
    return fit_continuous_survival(n_bootstrap=20, simultaneous=True, horizons=(1.0, 1.5))


def fit_continuous_longitudinal() -> Any:
    """The in-sample continuous-time longitudinal TMLE (X6 part (e)) of two causes, n = 300.

    A draw of law CT (``tests.unit._continuous_longitudinal_support.simulate_ct``) to day 20,
    the regimes "always" and "never" at days 8 and 16, one main-terms Cox model for each
    intensity and the default treatment selection. Its diagnostics read the record; the
    refutation, the truncation curve and every sensitivity row refuse.
    """
    from cleverly.survival import ContinuousLongitudinalTMLE, CoxHazard
    from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct

    cox = [CoxHazard("main")]
    with warnings.catch_warnings():
        # Warning W1: few units follow "never" to day 16 in a draw this small.
        warnings.simplefilter("ignore")
        return ContinuousLongitudinalTMLE(
            [8.0, 16.0],
            regimens={"always": 1, "never": 0},
            reference="never",
            cross_fit=False,
            hazard_library=cox,
            visit_library=cox,
            censoring_library=cox,
            random_state=0,
        ).fit(simulate_ct(300, 3, end=20.0), **CT_COLUMNS)


# ------------------------------------------- engine options declared on the study route


def _ltmle_study(**overrides: Any) -> Any:
    """``make_longitudinal(400, 12)`` fitted in sample through the study, with ``overrides``."""
    frame, _ = make_longitudinal(n=400, seed=12)
    roles = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], ["L2"]],
        "censoring": ["C1", "C2"],
    }
    if "cluster_variance" in overrides:
        frame = frame.assign(site=np.arange(len(frame)) // 20)
        roles["cluster"] = "site"
    study = CausalStudy(frame, design=LongitudinalTreatment(**roles))
    return study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        cross_fit=False,
        random_state=5,
        simultaneous=False,
        **overrides,
    )


def fit_study_ltmle_bca() -> Any:
    """The in-sample regime fit with 19 bootstrap replicates and BCa intervals, by the study."""
    return _ltmle_study(n_bootstrap=19, bootstrap_interval="bca")


def fit_ltmle_bca() -> Any:
    """The engine twin of :func:`fit_study_ltmle_bca`."""
    frame, _ = make_longitudinal(n=400, seed=12)
    return LTMLE(
        {"always": 1, "never": 0},
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=1,
        random_state=5,
        simultaneous=False,
        n_bootstrap=19,
        bootstrap_interval="bca",
    ).fit(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W1", "W2"],
        time_varying=[[], ["L2"]],
        censoring=["C1", "C2"],
    )


def fit_study_ltmle_jackknife() -> Any:
    """The in-sample regime fit on sites of 20 rows with the cluster jackknife, by the study."""
    return _ltmle_study(cluster_variance="jackknife")


def _policy_weighted_settings() -> dict[str, Any]:
    """The pricing law's learners, with a logistic ratio classifier the refits can refit."""
    from tests.studies import canonical_mtp_pricing as pricing
    from tests.studies.fractional_glm import QuasiBinomialGLM

    return {
        "outcome_learner": QuasiBinomialGLM(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "g_bounds": pricing.G_BOUNDS,
        "ratio": "classifier",
        "random_state": 0,
    }


def fit_study_ltmle_policy_weighted() -> Any:
    """Two pricing policies at two nodes, n = 600, with the policy-weighted variance, by the study.

    The fit is in sample, because the policy-weighted variance refuses fold-wise regressions.
    """
    from tests.studies import canonical_mtp_pricing as pricing
    from tests.studies import mtp_pricing_common as common

    frame = common.sample(600, 11, 2)
    study = CausalStudy(frame, design=LongitudinalTreatment(outcome="Y", **pricing.roles(2)))
    effect = study.identify(
        RegimeContrast(common.regimens(pricing.LABELS, 2), reference="natural_prices")
    )
    return effect.estimate(
        cross_fit=False, variance="policy_weighted", **_policy_weighted_settings()
    )


def fit_ltmle_policy_weighted() -> Any:
    """The engine twin of :func:`fit_study_ltmle_policy_weighted`."""
    from tests.studies import canonical_mtp_pricing as pricing
    from tests.studies import mtp_pricing_common as common

    frame = common.sample(600, 11, 2)
    return LTMLE(
        common.regimens(pricing.LABELS, 2),
        reference="natural_prices",
        n_folds=1,
        simultaneous=False,
        variance="policy_weighted",
        **_policy_weighted_settings(),
    ).fit(frame, outcome="Y", **pricing.roles(2))


def fit_study_continuous_survival_settings() -> Any:
    """The continuous-time study fit with every routed setting declared, n = 300.

    The libraries, the norm, the influence-curve variance, 20 full-refit bootstrap replicates
    with the BCa interval, and a memory budget, all through ``estimate()``.
    """
    from cleverly.survival import CoxHazard
    from tests.unit.test_continuous_survival_memory import _law

    t, d, a, w = _law(300, 1)
    frame = pd.DataFrame({"time": t, "event": d, "Z": a, "W": w[:, 0]})
    design = TimeToEvent(
        time="time", event="event", treatment="Z", baseline=["W"], grid="continuous"
    )
    effect = CausalStudy(frame, design=design).identify(
        RegimeContrast({"t": 1, "c": 0}, reference="c", horizons=[0.2, 1.0])
    )
    return effect.estimate(
        random_state=0,
        cross_fit=False,
        n_multiplier=500,
        hazard_library=(CoxHazard("main"),),
        censoring_library=(CoxHazard("treatment"),),
        norm="euclidean",
        variance="influence_curve",
        n_bootstrap=20,
        bootstrap_interval="bca",
        max_memory_bytes=2**33,
    )


def fit_study_ipsi_bca() -> Any:
    """The in-sample odds-tilt fit with 19 bootstrap replicates and BCa intervals, by the study."""
    frame, _ = make_longitudinal(n=400, seed=12)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    return study.identify(IncrementalEffect([Incremental(1.0), Incremental(2.0)])).estimate(
        method="ipsi",
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        cross_fit=False,
        random_state=5,
        simultaneous=False,
        n_bootstrap=19,
        bootstrap_interval="bca",
    )


# ------------------------------------------------------------------------- the kinds


@functools.cache
def _fitted(fit: Callable[[], Any]) -> Any:
    """``fit()``, run once per process. Only :meth:`Kind.build` reads it, and it copies.

    The fit runs without the X151-F5 sparse-arm label (its floors set to zero; the arm leverage
    stays), whichever test builds it first: the sweep's small fits sit below the arm floors,
    whose label withholds rows each kind must run, and a cache filled under one test's
    monkeypatch must not decide another's. tests/unit/test_arm_leverage.py tests the label.
    """
    from cleverly.estimators import _arm_leverage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 0.0)
        patch.setattr(_arm_leverage, "ATT_ARM_FLOOR", 0.0)
        return fit()


@dataclass(frozen=True)
class Kind:
    """One kind of fit the sweep asks every row about.

    Parameters
    ----------
    fit : callable
        Fits a result of this kind. :meth:`build` calls it once per process.
    must_run : frozenset of str
        Rows whose operation must answer in the sweep's report. This is the nonzero
        witness: a row refused by mistake passes the no-decline check and fails here.
        Each kind names every row it answered when the snapshot was measured.
    refits : bool
        Whether ``refit()`` runs on the result's own data, so ``refit_nuisances`` reads
        true. Every fit in this version refits, and a reconfigured kind is one it refuses.
    arguments : mapping of str to mapping
        Per operation, the arguments the sweep passes on top of :func:`sweep_arguments`'
        own: a curve's refits take two folds or two seeds, so they stay cheap.
    """

    fit: Callable[[], Any]
    must_run: frozenset[str]
    refits: bool = True
    arguments: Mapping[str, Mapping[str, Any]] = dataclasses.field(default_factory=dict)

    def build(self) -> Any:
        """A fresh copy of this kind's result, which shares the fit and nothing it reported.

        :func:`dataclasses.replace` gives the copy an empty ``assessment_cache`` and no
        memoized facade, so no report or row computed on another copy can answer for it.
        A curve's producing fit (with an EP fit's nuisance fit) and an exposure-ranking
        run's candidate fits are copied the same way, since their facades read and fill those fits' own caches. The
        estimator, the data and the nuisances are shared, and no call the tests make
        writes to them. The fit runs on the first call, so a test that builds before it
        applies a mutation fits without the mutation.
        """
        result = dataclasses.replace(_fitted(self.fit))
        if getattr(result, "fit", None) is not None and dataclasses.is_dataclass(result.fit):
            fit = dataclasses.replace(result.fit)
            if getattr(fit, "nuisance_fit", None) is not None:
                # An EP fit's facade is its nuisance fit's, which holds the cache it fills.
                fit = dataclasses.replace(fit, nuisance_fit=dataclasses.replace(fit.nuisance_fit))
            result = dataclasses.replace(result, fit=fit)
        if getattr(result, "kept_fits", None):
            fits = {name: dataclasses.replace(fit) for name, fit in result.kept_fits.items()}
            result = dataclasses.replace(result, kept_fits=fits)
        return result


def _kind(
    fit: Callable[[], Any],
    *must_run: str,
    refits: bool = True,
    arguments: Mapping[str, Mapping[str, Any]] | None = None,
) -> Kind:
    return Kind(fit, frozenset(must_run), refits, dict(arguments or {}))


#: The cheapest request of each curve refit: two folds, two seeds, or 20 half-samples.
_CURVE_ARGUMENTS: dict[str, dict[str, Any]] = {
    "calibration": {"n_folds": 2},
    "risk_comparison": {"n_folds": 2},
    "stability": {"n_seeds": 2},
    "modifier_stability": {"n_folds": 2},
    "targeting_curve": {"n_half_samples": 20},
}


#: The grid of a level of the intermediate: the treatment held, the intermediate moved (F15).
_LEVEL_GRID: dict[str, dict[str, Any]] = {
    "simulated_confounding": {
        "grid": ConfounderStrengthGrid(
            treatment=(0.0,), intermediate=(0.0, 0.2), outcome=(0.0, 0.17)
        )
    }
}


#: The rows that read a fit's own nuisances and scores.
_READ = ("nuisance_models", "score_equations", "support")
#: The two point rows that run a new computation: a refit and a truncation sweep.
_POINT = ("refute", "truncation_curve")
#: Every point row of a fit that admits the default truncation axis.
_LIVE = (*_READ, *_POINT)
#: The tilt rows, which a binary-treatment fit with missing outcomes answers.
_TILT = ("missingness", "tipping_gamma")
#: The bound rows that read the fit alone and answer without an interval. A fit that
#: reports no inference answers these rows and not the E-value, which needs its interval.
_PLUGIN_BOUND = ("contour", "elements", "omitted_confounding", "robustness_value")
#: The benchmark of the value of the optimal rule regresses the long per-arm second moment on
#: the remaining covariates; a linear regression keeps it off the default library (X11 (n2)).
_UNIFORM: dict[str, dict[str, Any]] = {"benchmark": {"nu_regressor": LinearRegression()}}
#: The bound rows that read the fit alone. ``benchmark`` refits, so it is listed apart.
_BOUND = (*_PLUGIN_BOUND, "evalue")
#: Every row of an arm-indexed ATE fit with complete outcomes and two or more covariates.
_ARM = (*_LIVE, *_BOUND, "benchmark")

#: The rows each riesz_tmle kind answers. The ATE's E-value needs a derived risk ratio, which
#: no Riesz fit reports, and a ratio fit's bound rows refuse as a TMLE ratio fit's do. A
#: declared dictionary reads the covariates benchmark drops, so benchmark refuses it.
_RIESZ_ANALYTIC_ATE = (*_READ, "refute", *_PLUGIN_BOUND, "benchmark")
_RIESZ_DIRECT_ATE = ("nuisance_models", "score_equations", "refute", *_PLUGIN_BOUND, "benchmark")
_RIESZ_DECLARED = ("nuisance_models", "score_equations", "refute", *_PLUGIN_BOUND)
_RIESZ_RATIO = ("nuisance_models", "score_equations", "refute", "evalue")
_RIESZ_ANALYTIC_READ = (*_READ, "refute")
_RIESZ_DIRECT_READ = ("nuisance_models", "score_equations", "refute")
_RIESZ_ROWS: dict[str, tuple[str, ...]] = {
    "analytic-ate": _RIESZ_ANALYTIC_ATE,
    "analytic-ate-weighted": _RIESZ_ANALYTIC_ATE,
    "direct-ate": _RIESZ_DIRECT_ATE,
    "direct-rr": _RIESZ_RATIO,
    "direct-or": _RIESZ_RATIO,
    "analytic-mar": _RIESZ_ANALYTIC_ATE,
    "direct-mar": _RIESZ_DIRECT_ATE,
    "analytic-mtp": _RIESZ_ANALYTIC_READ,
    "direct-mtp": _RIESZ_DIRECT_READ,
    "direct-saturated": _RIESZ_DECLARED,
    "direct-fixed-dictionary": _RIESZ_DECLARED,
    "direct-appendix-tuning": _RIESZ_DIRECT_ATE,
    "direct-repeats": _RIESZ_DIRECT_ATE,
    "analytic-clustered-point": _RIESZ_ANALYTIC_ATE,
    "analytic-regimen": _RIESZ_ANALYTIC_READ,
    "analytic-regimen-weighted": _RIESZ_ANALYTIC_READ,
    "direct-regimen-dynamic": _RIESZ_DIRECT_READ,
    "direct-contrast": _RIESZ_DIRECT_READ,
    "analytic-regimen-repeats": _RIESZ_ANALYTIC_READ,
    "analytic-clustered-regimen": _RIESZ_ANALYTIC_READ,
}

#: Each study-route kind of X123 and the engine kind whose rows it must answer alike.
STUDY_TWINS: dict[str, str] = {
    "study_ltmle_bca": "ltmle_bca",
    "study_ltmle_policy_weighted": "ltmle_policy_weighted",
    "study_ltmle_jackknife": "ltmle_jackknife",
    "study_ipsi_bca": "ipsi",
    "study_continuous_survival_settings": "continuous_survival+bootstrap",
    # Part (g): restricted means declared on the estimand.
    "study_time_to_event_restricted": "ltmle_restricted",
    "study_time_to_event_restricted_contrast": "ltmle_restricted",
    "study_continuous_survival_restricted": "continuous_survival+restricted",
}

#: The rows each modified-treatment-policy shape answers, on every route.
_MTP_ROWS: dict[str, tuple[str, ...]] = {
    "shift": (*_READ, "refute"),
    "band": (*_READ, "refute"),
    "panel": (*_READ, *_POINT),
    "atoms": (*_READ, "refute", *_PLUGIN_BOUND),
}

#: One kind of fit per name: live point fits, two study fits, reconfigured results whose
#: refit this version refuses, and one longitudinal fit. Each kind's rows are the snapshot of the
#: rows it answered, so a row that starts to refuse by mistake fails its kind.
KINDS: dict[str, Kind] = {
    "ordinary": _kind(fit_ordinary, "marginal_bounds", *_ARM),
    "tmle_known_sample_weights": _kind(fit_tmle_known_sample_weights, *_LIVE, *_BOUND),
    # X2: replicate-weight designs. Each reads the replicate variance where a row reads one.
    "replicate_brr": _kind(fit_replicate_brr, "marginal_bounds", *_ARM),
    "replicate_brr_refit": _kind(fit_replicate_brr_refit, *_READ, "refute", "evalue"),
    "replicate_fay_crossfit": _kind(fit_replicate_fay_crossfit, "marginal_bounds", *_ARM),
    "replicate_jkn_missing": _kind(
        fit_replicate_jkn_missing, "marginal_bounds", *_LIVE, *_TILT, *_BOUND
    ),
    "replicate_brr_repeats": _kind(fit_replicate_brr_repeats, *_READ),
    "replicate_ltmle_jk1": _kind(fit_replicate_ltmle_jk1, *_READ, *_POINT),
    "replicate_ltmle_refit": _kind(fit_replicate_ltmle_refit, *_READ, "refute"),
    "replicate_sdr_brr": _kind(fit_replicate_sdr_brr, "nuisance_models", "support", *_POINT),
    "replicate_ipsi_brr": _kind(fit_replicate_ipsi_brr, "nuisance_models", "support", *_POINT),
    "replicate_survival_brr": _kind(fit_replicate_survival_brr, *_READ, *_POINT),
    "replicate_drtmle_known": _kind(
        fit_replicate_drtmle_known, "marginal_bounds", *_LIVE, "corrections"
    ),
    # The sampling designs (X7) answer the rows that read their curves; the omitted-variable
    # and marginal bounds refuse with the X7 bound refusal.
    "tmle_two_phase": _kind(fit_tmle_two_phase, *_LIVE, "evalue"),
    "tmle_case_control": _kind(fit_tmle_case_control, *_LIVE, "evalue"),
    # AdaptiveIPTW fits no outcome regression: the bound and tilt rows refuse it by name, and
    # the rows that read the treatment mechanism run. Refute refits the estimator on every
    # kind (X82 part I). The truncation curve retargets, refitting the reduced regressions at
    # each bound. The E-value runs on the fit whose mechanism is declared, because it needs an
    # interval.
    "iptw": _kind(fit_iptw, *_READ, *_POINT),
    "iptw_known": _kind(fit_iptw_known, *_READ, *_POINT, "evalue"),
    "iptw_regime": _kind(fit_iptw_regime, *_READ, *_POINT),
    "iptw_stochastic": _kind(fit_iptw_stochastic, *_READ, *_POINT),
    # The natural course fits no treatment mechanism, so its curve sweeps the response bound.
    "iptw_natural_course": _kind(
        fit_iptw_natural_course, "nuisance_models", "score_equations", *_POINT
    ),
    "iptw_missing": _kind(fit_iptw_missing, *_READ, *_POINT),
    "iptw_missing_treatment": _kind(fit_iptw_missing_treatment, *_READ, *_POINT),
    "iptw_missing_treatment_crossfit": _kind(fit_iptw_missing_treatment_crossfit, *_READ, *_POINT),
    "iptw_regime_missing": _kind(fit_iptw_regime_missing, *_READ, *_POINT),
    "iptw_regime_missing_crossfit": _kind(fit_iptw_regime_missing_crossfit, *_READ, *_POINT),
    "iptw_regime_missing_treatment_crossfit": _kind(
        fit_iptw_regime_missing_treatment_crossfit, *_READ, *_POINT
    ),
    # Repeated splits: the rows read draw 0's nuisances, refute refits every draw, the
    # truncation curve takes the median of every draw's retarget, and the E-value reads the
    # median estimate and interval of the declared mechanism.
    "iptw_repeats_known": _kind(fit_iptw_repeats_known, *_READ, *_POINT, "evalue"),
    "iptw_repeats": _kind(fit_iptw_repeats, *_READ, *_POINT),
    "binary": _kind(fit_binary, "marginal_bounds", *_ARM),
    # A withheld interval (Fix-3 PR 3): the E-value, which needs an interval, refuses by the
    # status; the plug-in bound rows and the benchmark answer.
    "constant_arm_cell": _kind(fit_constant_arm_cell, *_LIVE, *_PLUGIN_BOUND, "benchmark"),
    # A declared mechanism leaves no omitted confounder of the treatment, so benchmark
    # refuses it, as on every declared-mechanism fit. The bound rows answer the ATE; their
    # ATT and ATC requests refuse (tests/unit/test_known_score_att.py::TestReaders).
    "known_score": _kind(fit_known_score, *_LIVE, *_BOUND),
    "missing": _kind(fit_missing, "marginal_bounds", *_LIVE, *_TILT),
    # A point policy fit on a dose has no bound on its density ratio, so the g(W) axis of
    # the truncation curve is refused (the policy_ratio rule).
    "shift": _kind(fit_shift, *_READ, "refute"),
    "cde": _kind(fit_cde, *_LIVE),
    "multi_arm": _kind(fit_multi_arm, "marginal_bounds", *_ARM),
    "ctmle_oat": _kind(fit_ctmle_oat, *_LIVE),
    "ctmle_oat_shared": _kind(fit_ctmle_oat_shared, "marginal_bounds", *_LIVE),
    "ctmle_oat+missing": _kind(fit_ctmle_oat_missing, *_LIVE, *_TILT),
    "msm": _kind(fit_msm, *_LIVE),
    "regime": _kind(fit_regime, *_LIVE),
    # The point bound holds the fold rules fixed (X11 part (n)). The benchmark holds them
    # fixed too, and refuses here because the rules read the covariate it drops (X11 (n2));
    # the E-value reads no regime contrast.
    "learned_rule": _kind(fit_learned_rule, *_READ, "truncation_curve", *_PLUGIN_BOUND),
    # The projection of a conditional contrast and its P1 PR 1 compositions. The summarize
    # rows, the truncation curve and refute run (refute with no verdict, P1 PR 3). The
    # omitted-variable rows answer on the difference scale without strata; the E-value and
    # the other sensitivity rows refuse a working-model coefficient by name.
    "projection": _kind(fit_projection, *_READ, *_POINT, *_PLUGIN_BOUND),
    "projection+missing_treatment": _kind(
        fit_projection_missing_treatment, *_READ, *_POINT, *_PLUGIN_BOUND
    ),
    "projection+strata": _kind(fit_projection_strata, *_READ, *_POINT),
    "projection+strata+log_ratio": _kind(fit_projection_strata_crr, *_READ, *_POINT),
    "projection+repeats": _kind(fit_projection_repeated, *_READ, *_POINT, *_PLUGIN_BOUND),
    "projection+bootstrap": _kind(fit_projection_bootstrap, *_READ, *_POINT, *_PLUGIN_BOUND),
    # The CDE projection (P1 PR 2) answers as the projection does; its pseudo-outcome tools
    # (curve diagnostics, assess_score, targeting_curve) refuse with CDE_CURVE_TOOLS_REFUSAL,
    # which tests/unit/test_projection_composition_operations.py pins.
    "projection+intermediate": _kind(fit_projection_intermediate, *_READ, *_POINT, *_PLUGIN_BOUND),
    "projection+intermediate+log_ratio": _kind(fit_projection_intermediate_crr, *_READ, *_POINT),
    # The per-arm outcome-adaptive C-TMLE projection (P1 PR 3) reports points only: refute and
    # the truncation curve run, and the omitted-variable rows keep the bound's premise
    # refusal of a selecting C-TMLE fit.
    "projection+ctmle_oat": _kind(fit_projection_ctmle_oat, *_READ, *_POINT),
    "projection+ctmle_oat+log_ratio": _kind(fit_projection_ctmle_oat_crr, *_READ, *_POINT),
    # The DR-TMLE projection (P1 PR 3) reads its correction scores; the estimated mechanism
    # withholds the interval under reduced_regression_plugin, and the declared one keeps it.
    "projection+drtmle": _kind(fit_projection_drtmle, *_READ, *_POINT, "corrections"),
    "projection+drtmle_known": _kind(fit_projection_drtmle_known, *_READ, *_POINT, "corrections"),
    "learned_rule_ep_sieve": _kind(
        fit_learned_rule_ep_sieve, *_READ, "truncation_curve", *_PLUGIN_BOUND
    ),
    "learned_rule_ep_learner": _kind(
        fit_learned_rule_ep_learner, *_READ, "truncation_curve", *_PLUGIN_BOUND
    ),
    # An EP rule whose modifiers exclude W1 benchmarks W1 with its fold rules frozen (X11 (n2)).
    "learned_rule_ep_benchmark": _kind(
        fit_learned_rule_ep_benchmark, *_READ, "truncation_curve", *_PLUGIN_BOUND, "benchmark"
    ),
    # Estimated weights change no number under the conditional reading (X11 (k2)).
    "learned_rule+estimated_weights": _kind(
        fit_learned_rule_estimated_weights, *_READ, "truncation_curve", *_PLUGIN_BOUND
    ),
    # At a level of the intermediate the omitted-variable rows run (X11 (n2)), and
    # simulated_confounding replays the level (X11 (j4)). A treatment strength keeps the F15
    # refusal, so the grid moves the intermediate.
    "learned_rule+level": _kind(
        fit_learned_rule_level,
        *_LIVE,
        *_PLUGIN_BOUND,
        "simulated_confounding",
        arguments=_LEVEL_GRID,
    ),
    "optimal_rule_level_study": _kind(
        fit_optimal_rule_level_study,
        *_LIVE,
        *_PLUGIN_BOUND,
        "simulated_confounding",
        "benchmark",
        arguments={**_LEVEL_GRID, **_UNIFORM},
    ),
    # Every setting of X11 (n2): the stacked report, the mean over splits, strata and three
    # arms each answer the bound rows.
    "learned_rule+stacked": _kind(
        fit_learned_rule_stacked, *_READ, "truncation_curve", *_PLUGIN_BOUND
    ),
    # Over several splits the support, truncation and refute rows decline, since each reads
    # the rules of one split.
    "learned_rule+repeats": _kind(
        fit_learned_rule_repeats, "nuisance_models", "score_equations", *_PLUGIN_BOUND
    ),
    "learned_rule+strata": _kind(
        fit_learned_rule_strata, *_READ, "truncation_curve", *_PLUGIN_BOUND
    ),
    "learned_rule+arms3": _kind(fit_learned_rule_arms3, *_READ, *_PLUGIN_BOUND),
    # The value of the optimal rule and its compositions (X11 (f), (f3)). The asymmetric
    # point bound runs in every setting of the learned-rule bound (X11 (n2)). The benchmark
    # runs with uniform gains wherever the mechanism is estimated; the base kind supplies the
    # law's treatment probabilities, so it keeps the known-treatment refusal.
    "optimal_rule": _kind(fit_optimal_rule, *_LIVE, *_PLUGIN_BOUND),
    "optimal_rule+weights": _kind(
        fit_optimal_rule_weights, *_LIVE, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "optimal_rule+strata": _kind(
        fit_optimal_rule_strata, *_LIVE, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "optimal_rule+known_regimes": _kind(
        fit_optimal_rule_known_regimes, *_LIVE, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "optimal_rule+in_sample": _kind(
        fit_optimal_rule_in_sample, *_LIVE, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "optimal_rule+intermediate": _kind(
        fit_optimal_rule_intermediate, *_LIVE, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "optimal_rule+repeats": _kind(
        fit_optimal_rule_repeats,
        "nuisance_models",
        "score_equations",
        *_PLUGIN_BOUND,
        "benchmark",
        arguments=_UNIFORM,
    ),
    "optimal_rule+stacked": _kind(
        fit_optimal_rule_stacked, *_LIVE, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "optimal_rule+arms3": _kind(
        fit_optimal_rule_arms3, *_READ, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "optimal_rule+ep_sieve": _kind(
        fit_optimal_rule_ep_sieve, *_READ, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    "weighted": _kind(fit_weighted, "marginal_bounds", *_ARM),
    "stratified": _kind(fit_stratified, "marginal_bounds", *_ARM),
    "clustered": _kind(fit_clustered, "marginal_bounds", *_ARM),
    # The t tier with an adaptive outcome learner: the adaptive_nuisance qualifier changes the
    # support label alone, so every row of the clustered fit answers (X54 part (h)).
    "clustered+adaptive_nuisance": _kind(fit_clustered_adaptive, "marginal_bounds", *_ARM),
    "drtmle": _kind(fit_drtmle, "marginal_bounds", *_LIVE, "corrections"),
    # Both refit the treatment mechanism on their own rows, because randomized=True.
    "drtmle+missing": _kind(fit_drtmle_missing, "marginal_bounds", *_LIVE, *_TILT, "corrections"),
    "drtmle+missing+multi_arm": _kind(
        fit_drtmle_missing_multi_arm, "marginal_bounds", *_LIVE, *_TILT, "corrections"
    ),
    # The composite construction: an observational delta= and a declared missing
    # treatment. The omitted-variable rows refuse a missing treatment by name.
    "drtmle+composite": _kind(
        fit_drtmle_composite, "marginal_bounds", *_LIVE, *_TILT, "corrections"
    ),
    "missing_treatment": _kind(fit_missing_treatment, *_LIVE, "evalue"),
    "tmle+missing_treatment+weights": _kind(fit_tmle_missing_treatment_weights, *_LIVE, *_TILT),
    "drtmle+missing_treatment+multi_arm": _kind(
        fit_drtmle_missing_treatment_multi_arm, *_LIVE, *_TILT, "corrections"
    ),
    "drtmle+missing_treatment+id": _kind(
        fit_drtmle_missing_treatment_clustered, *_LIVE, *_TILT, "corrections"
    ),
    "ctmle_ordered": _kind(fit_ctmle_ordered, "marginal_bounds", *_LIVE),
    # The default axis refuses as on "shift"; the row defers on mechanism=True, which runs.
    "shift+missing": _kind(fit_shift_missing, *_LIVE),
    "incremental": _kind(fit_incremental, *_READ, "refute"),
    "incremental+missing": _kind(fit_incremental_missing, *_LIVE),
    # Three regime parameters, so a bare tipping_gamma() defers on the estimand.
    "regime+missing": _kind(fit_regime_missing, *_LIVE, "missingness"),
    # Two coefficients, so a bare tipping_gamma() defers on the estimand.
    "msm+missing": _kind(fit_msm_missing, *_LIVE, "missingness"),
    "rr+missing": _kind(fit_rr_missing, "marginal_bounds", *_LIVE, *_TILT, "evalue"),
    # PAR and PAF, so a bare tipping_gamma() defers on the estimand.
    "par+missing": _kind(fit_attributable_missing, "marginal_bounds", *_LIVE, "missingness"),
    # Four tiltable parameters, so a bare tipping_gamma() defers on the estimand.
    "joint+missing": _kind(fit_joint_natural_course, "marginal_bounds", *_LIVE, "missingness"),
    # No treatment mechanism is fitted, so no support row answers.
    "natural_course": _kind(
        fit_natural_course, "nuisance_models", "score_equations", *_POINT, *_TILT
    ),
    # One covariate, which benchmark cannot drop.
    "split_plan": _kind(fit_split_plan, "marginal_bounds", *_LIVE, *_BOUND),
    "drtmle_companion": _kind(fit_drtmle_companion, "marginal_bounds", *_LIVE, "corrections"),
    # The constant-target rule (X54): a per-arm training fold of one outcome value predicts it.
    "per_arm+constant_fold": _kind(fit_per_arm_constant_fold, *_ARM, "marginal_bounds"),
    # The same rule on a plain TMLE's pooled outcome regression, stacked and fold-evaluated,
    # where the training-support preflight refused the draw before X54 part (e).
    "constant_fold": _kind(fit_pooled_constant_fold, *_ARM, "marginal_bounds"),
    "cv_evaluation+constant_fold": _kind(fit_cv_evaluation_constant_fold, *_ARM, "marginal_bounds"),
    # An in-sample per-arm fit of a constant arm: the estimates that read it withhold their
    # interval, so the E-value and the marginal bounds of the default ATE refuse with the
    # constant-cell reason and the plug-in bound rows answer.
    "per_arm+constant_arm": _kind(fit_per_arm_constant_arm, *_LIVE, *_PLUGIN_BOUND, "benchmark"),
    # A foldwise DR-TMLE whose leave-two-out complement holds one outcome value.
    "drtmle+constant_pair": _kind(
        fit_drtmle_constant_pair, *_LIVE, "corrections", "evalue", "marginal_bounds"
    ),
    # Two policy means of a dose: the g(W) truncation axis is refused (policy_ratio).
    "policy_means": _kind(fit_policy_means, *_READ, "refute"),
    # The learner-free natural-course mean (X152-F1): it fits no nuisance, so the rows that
    # read a propensity, a regression or a truncation bound are refused; its score and refit
    # rows run.
    "natural_course_study": _kind(fit_natural_course_study, "score_equations", "refute"),
    # Each reconfigured estimator keeps its cached nuisances, so every row but a refit runs.
    "reconfigured_stratified": _kind(
        reconfigured_stratified,
        "marginal_bounds",
        *_READ,
        "truncation_curve",
        *_BOUND,
        refits=False,
    ),
    # A shift fit answers no bound row, and its g(W) truncation axis is refused.
    "reconfigured_unbounded_scale": _kind(unbounded_scale, *_READ, refits=False),
    "reconfigured_unbounded_scale_ate": _kind(
        unbounded_scale_ate, "marginal_bounds", *_READ, "truncation_curve", *_BOUND, refits=False
    ),
    "reconfigured_ctmle_clustered": _kind(
        reconfigured_ctmle_clustered, *_READ, "truncation_curve", refits=False
    ),
    "ltmle": _kind(fit_ltmle, *_READ, *_POINT),
    # The t tier with an adaptive outcome learner on a cross-fitted clustered fit: the
    # qualifier changes the support label alone (X54 part (h)).
    "ltmle+adaptive_nuisance": _kind(fit_clustered_ltmle_adaptive, *_READ, *_POINT),
    # The declared mechanism read in the weighted sample: an estimated tilt, so the rows of
    # an estimated mechanism run. The benchmark refuses (its refit would divide by g0).
    "ltmle_known_sample_weights": _kind(fit_ltmle_known_sample_weights, *_READ, *_POINT),
    "ltmle_hazard": _kind(fit_hazard, *_READ, *_POINT),
    # Horizons 2 to 4 carry the boundary-node supplement; every row the hazard fit answers runs.
    "ltmle_boundary_node": _kind(fit_ltmle_boundary_node, *_READ, *_POINT),
    # The iterated-mean path, clustered: the same rows run on the supplemented horizons.
    "ltmle_boundary_node_iterated": _kind(fit_ltmle_boundary_node_iterated, *_READ, *_POINT),
    # X54 (c): the clustered LTMLE fit with the cluster jackknife variance. The truncation
    # replay reads the influence-curve variance at each bound, so its row refuses by name.
    "ltmle_jackknife": _kind(fit_ltmle_jackknife, *_READ, "refute"),
    "ltmle_jackknife_cross_fitted": _kind(fit_ltmle_jackknife_cross_fitted, *_READ, "refute"),
    # A refit that raises makes the jackknife undefined: every estimate withholds its interval.
    "ltmle_jackknife_refit_withheld": _kind(fit_ltmle_jackknife_refit_withheld, *_READ, "refute"),
    # The in-sample point-TMLE jackknife is refused by the registered measurement
    # (few-cluster-floor-tmle); the stacked one is an option from 10 clusters
    # (few-cluster-floor-stacked).
    # The truncation replay reads the influence-curve variance at each bound, so it refuses.
    "tmle_stacked_jackknife": _kind(
        fit_tmle_stacked_jackknife, *_READ, "refute", *_BOUND, "benchmark"
    ),
    # X123: the engine options a study declares on the method object. Each study kind
    # answers the rows its engine twin answers (STUDY_TWINS, checked in
    # test_capability_row_sweep.py); TestParity in test_method_engine_options.py compares
    # the results themselves.
    "ltmle_bca": _kind(fit_ltmle_bca, *_READ, *_POINT),
    "study_ltmle_bca": _kind(fit_study_ltmle_bca, *_READ, *_POINT),
    "ltmle_policy_weighted": _kind(fit_ltmle_policy_weighted, *_READ, *_POINT),
    "study_ltmle_policy_weighted": _kind(fit_study_ltmle_policy_weighted, *_READ, *_POINT),
    "study_ltmle_jackknife": _kind(fit_study_ltmle_jackknife, *_READ, "refute"),
    "study_ipsi_bca": _kind(fit_study_ipsi_bca, "nuisance_models", "support", *_POINT),
    "study_continuous_survival_settings": _kind(
        fit_study_continuous_survival_settings, *_READ, *_POINT, "evalue"
    ),
    "ltmle_hazard_one_step": _kind(fit_hazard_one_step, *_READ, *_POINT),
    "ltmle_hazard_msm": _kind(fit_hazard_msm, *_READ, *_POINT),
    # A trimmed hazard curve on a baseline design (X80): its truncation replay sweeps
    # g_bounds= at the fitted trim, and its refits repeat the trim.
    "ltmle_hazard_ratio_trim": _kind(fit_hazard_ratio_trim, *_READ, *_POINT),
    # Each policy is targeted by its own weighted walk, which no truncation replay
    # rebuilds (H25), so the truncation row reads unavailable.
    "ltmle_hazard_mtp": _kind(fit_hazard_mtp, *_READ, "refute"),
    # The regressions of the future read targeted later hazards, which no truncation replay
    # rebuilds (H31), so the truncation row reads unavailable.
    "ltmle_hazard_time_varying": _kind(fit_hazard_time_varying, *_READ, "refute"),
    # A treatment at several nodes with a covariate after baseline runs the same backward pass
    # (X70 (b2)), so the truncation row reads unavailable (H31) as well.
    "ltmle_hazard_time_varying_multinode": _kind(
        fit_hazard_time_varying_multinode, *_READ, "refute"
    ),
    # A treatment at several nodes with baseline covariates walks every regimen path, and its
    # truncation replay rebuilds the walk, so every point row runs.
    "ltmle_hazard_multinode": _kind(fit_hazard_multinode, *_READ, *_POINT),
    "ltmle_isotonic": _kind(fit_isotonic, *_READ, *_POINT),
    # A modified policy on a continuous treatment with dropout (X77). Every sensitivity row
    # refuses a longitudinal fit by name; SDR solves no score equation.
    "ltmle_mtp_censored": _kind(fit_ltmle_mtp_censored, *_READ, *_POINT),
    "sdr_mtp_censored": _kind(fit_sdr_mtp_censored, "nuisance_models", "support", *_POINT),
    # IPSI averages the influence function and solves no score equation.
    "ipsi": _kind(fit_ipsi, "nuisance_models", "support", *_POINT),
    # The baselines fit no fluctuation, so no score equation. A g-computation estimate reads
    # no treatment mechanism, so its bounds move nothing and no truncation curve exists.
    "gcomp": _kind(fit_gcomp, "nuisance_models", "support", "refute"),
    "ipw": _kind(fit_ipw, "nuisance_models", "support", *_POINT),
    # The parametric g-formula divides by no mechanism, so it answers the rows g-computation does.
    "gformula": _kind(fit_gformula, "nuisance_models", "support", "refute"),
    # A known rule read on simulated covariates is its own regimen kind on the g-formula.
    "gformula_rule": _kind(
        functools.partial(fit_gformula, rule=True), "nuisance_models", "support", "refute"
    ),
    # A direct fit records no identification, so simulated confounding reads unavailable.
    "att": _kind(fit_att, *_LIVE, *_BOUND, "benchmark", "marginal_bounds"),
    "atc": _kind(fit_atc, *_LIVE, *_BOUND, "benchmark", "marginal_bounds"),
    # The omitted-variable bound covers linear functionals; a ratio refuses it.
    "rr": _kind(fit_rr, *_LIVE, "evalue", "marginal_bounds"),
    "or": _kind(fit_or, *_LIVE, "evalue", "marginal_bounds"),
    # No truncation curve and no replay (X62), so only the reading rows and refute run.
    "survival_drtmle": _kind(fit_survival_drtmle, *_READ, "refute"),
    "survival_ctmle": _kind(fit_survival_ctmle, *_READ, "refute"),
    # Fix-15: the selector paths report a point and no interval (F18), so the bound rows
    # and the E-value refuse them; C-TMLE0 and the stacked per-arm curve supply one.
    "ctmle_greedy": _kind(fit_ctmle_greedy, "marginal_bounds", *_LIVE),
    "ctmle_discrete": _kind(fit_ctmle_discrete, "marginal_bounds", *_LIVE),
    "ctmle_lasso": _kind(fit_ctmle_lasso, "marginal_bounds", *_LIVE),
    "ctmle_learners": _kind(fit_ctmle_learners, "marginal_bounds", *_LIVE),
    "ctmle_derivative": _kind(fit_ctmle_derivative, "marginal_bounds", *_ARM),
    # The stack's interval reads unpenalized GLMs; the omitted-variable rows refuse it.
    "ctmle_oat_stack": _kind(fit_ctmle_oat_stack, *_LIVE, "evalue"),
    # A tilt reports its own estimands, which no bound row covers.
    "rr_tilt": _kind(fit_rr_tilt, *_LIVE),
    # The point bound and the benchmark hold the fold rules fixed, and the benchmark refuses
    # because the rules read the covariate it drops (X11 (n2)).
    "learned_rule_known": _kind(fit_learned_rule_known, *_LIVE, *_PLUGIN_BOUND),
    "optimal_rule+estimated_g": _kind(
        fit_optimal_rule_estimated_g, *_LIVE, *_PLUGIN_BOUND, "benchmark", arguments=_UNIFORM
    ),
    # Beside comparators the frozen rule replays with the comparators frozen (X11 (f4c)).
    "learned_rule_contrast_study": _kind(
        fit_learned_rule_contrast_study, *_LIVE, *_PLUGIN_BOUND, "simulated_confounding"
    ),
    "learned_rule_natural_course": _kind(
        fit_learned_rule_natural_course, *_LIVE, *_PLUGIN_BOUND, "simulated_confounding"
    ),
    # Beside comparators and with strata the value of the optimal rule benchmarks with
    # uniform gains and its plug-in bound rows answer (X11 (n2)), and simulated_confounding
    # relearns the rule in each cell beside the frozen comparators (X11 (f4)).
    "optimal_rule_contrast_study": _kind(
        fit_optimal_rule_contrast_study,
        *_LIVE,
        *_PLUGIN_BOUND,
        "simulated_confounding",
        "benchmark",
        arguments=_UNIFORM,
    ),
    "optimal_rule_natural_course_study": _kind(
        fit_optimal_rule_natural_course_study,
        *_LIVE,
        *_PLUGIN_BOUND,
        "simulated_confounding",
        "benchmark",
        arguments=_UNIFORM,
    ),
    "optimal_rule_strata_study": _kind(
        fit_optimal_rule_strata_study,
        *_LIVE,
        *_PLUGIN_BOUND,
        "simulated_confounding",
        "benchmark",
        arguments=_UNIFORM,
    ),
    # A projection coefficient runs refute with no verdict, and the omitted-variable rows
    # bound a difference-scale coefficient (P1 PR 3).
    "cate_projection": _kind(fit_cate_projection, *_READ, *_POINT, *_PLUGIN_BOUND),
    "log_crr_projection": _kind(fit_log_crr_projection, *_READ, *_POINT),
    "four_arm": _kind(fit_four_arm, "marginal_bounds", *_ARM),
    "few_clusters": _kind(fit_few_clusters, "marginal_bounds", *_ARM),
    # X54 B1: a fit at its family's floor with mixed estimate statuses. The ATE reads the
    # family floor and the arm means take few_cluster_estimand_plugin; the sweep's default
    # marginal request reads the ATE, and a request for an arm mean refuses
    # (test_capability_row_sweep.py::test_a_floor_fit_bounds_the_ate_and_refuses_an_arm_mean).
    "floor_mixed_tmle": _kind(fit_floor_mixed_tmle, "marginal_bounds", *_ARM),
    "floor_mixed_ltmle": _kind(fit_floor_mixed_ltmle, *_LIVE),
    # The fold-evaluated report averages over folds, so the E-value reads no ratio interval.
    "fold_targeted_repeated": _kind(
        fit_fold_targeted_repeated, "marginal_bounds", *_LIVE, *_PLUGIN_BOUND, "benchmark"
    ),
    # On the classifier route the ratio is the only treatment weight of a dose shift, so a
    # g(W) bound moves nothing and the truncation row refuses it.
    "vector_policy": _kind(fit_vector_policy, *_READ, "refute"),
    # Every bound and refutation row refuses the adaptive working-model fit by name.
    "atmle": _kind(fit_atmle, "corrections", "nuisance_models", "score_equations", "support"),
    # SDR fits no fluctuation, so it solves no score equation.
    "sdr": _kind(fit_sdr, "nuisance_models", "support", *_POINT),
    "longitudinal_msm": _kind(fit_longitudinal_msm, *_READ, *_POINT),
    "competing": _kind(fit_competing, *_READ, *_POINT),
    "repeated": _kind(fit_repeated, *_READ, *_POINT),
    "stochastic_categorical": _kind(fit_stochastic_categorical, *_READ, *_POINT),
    "categorical_mtp": _kind(fit_categorical_mtp, *_READ, *_POINT),
    "mixed_mtp": _kind(fit_mixed_mtp, *_READ, *_POINT),
    "eliminated": _kind(fit_eliminated, *_READ, *_POINT),
    "separable": _kind(fit_separable, *_READ, *_POINT),
    "learned_regimen": _kind(fit_learned_regimen, *_READ),
    "learned_regimen_three_node": _kind(fit_learned_regimen_three_node, *_READ),
    # The stored estimator refits on the stored data (X101): refute answers through the first
    # reported estimate, an arm risk, so it runs the noise test. The E-value reads the risk
    # ratio of the pair of risks the sweep names. The simulated common cause replays event and
    # censoring times and refits in each cell (X101 part (b)).
    "continuous_survival": _kind(
        fit_continuous_survival, *_READ, *_POINT, "evalue", "simulated_confounding"
    ),
    "continuous_survival+restricted": _kind(
        fit_continuous_survival_restricted, *_READ, *_POINT, "evalue", "simulated_confounding"
    ),
    "study_continuous_survival_restricted": _kind(
        fit_study_continuous_survival_restricted,
        *_READ,
        *_POINT,
        "evalue",
        "simulated_confounding",
    ),
    # Part (g): the binned restricted means, stored beside the risks of the same fit.
    "ltmle_restricted": _kind(fit_ltmle_restricted, *_READ, *_POINT),
    "study_time_to_event_restricted": _kind(fit_study_time_to_event_restricted, *_READ, *_POINT),
    "study_time_to_event_restricted_contrast": _kind(
        fit_study_time_to_event_restricted_contrast, *_READ, *_POINT
    ),
    # The modified treatment policy fits of each shape on each density-ratio route
    # (tests.unit._mtp_route_kinds). A point fit's g(W) truncation axis is refused; the
    # longitudinal curve sweeps ratio_trim=; the omitted-variable rows answer on the dose
    # whose declared atoms hold every observed and shifted dose.
    **{
        name: _kind(fit, *_MTP_ROWS[name.split("/")[1]])
        for name, fit in mtp_route_kinds.FITS.items()
    },
    # X75: the compositions of data-tuned caps and fitted policies
    # (tests.unit._tuned_sweep_kinds). A point fit on a dose refuses the g(W) truncation axis
    # unless an outcome is missing, where the curve reads the response mechanism.
    "shift+tuned": _kind(tuned_kinds.fit_shift_tuned, *_READ, "refute"),
    "shift+tuned+strata": _kind(tuned_kinds.fit_shift_tuned_strata, *_READ, "refute"),
    "shift+tuned+missing": _kind(tuned_kinds.fit_shift_tuned_missing, *_READ, *_POINT),
    "cde+tuned": _kind(tuned_kinds.fit_cde_tuned, *_READ, *_POINT),
    "shift+tuned+atoms": _kind(tuned_kinds.fit_shift_tuned_atoms, *_READ, "refute"),
    "shift+fitted": _kind(tuned_kinds.fit_shift_fitted, *_READ, "refute"),
    # The held atom keeps no policy mass below the cap, so 8% of the per-node ratios are
    # zero and the curve trims above that share.
    "ltmle_tuned_atoms": _kind(
        tuned_kinds.fit_ltmle_tuned_atoms,
        *_READ,
        *_POINT,
        arguments={"truncation_curve": {"bounds": (0.2, None)}},
    ),
    "ltmle_fitted": _kind(tuned_kinds.fit_ltmle_fitted, *_READ, *_POINT),
    "ltmle_fold_average_stopping": _kind(
        tuned_kinds.fit_ltmle_fold_average_stopping, *_READ, *_POINT
    ),
    "ltmle_tuned_repeats": _kind(tuned_kinds.fit_ltmle_tuned_repeats, *_READ, *_POINT),
    "continuous_survival+influence_curve": _kind(
        fit_continuous_survival_influence_curve, *_READ, *_POINT, "evalue"
    ),
    # X6 (d): the full-refit bootstrap and both bands. Every refit that reads estimates only
    # (refute, the truncation sweep) refits without the bootstrap.
    "continuous_survival+bootstrap": _kind(
        fit_continuous_survival_bootstrap, *_READ, *_POINT, "evalue"
    ),
    # X6 part (e): the continuous-time longitudinal TMLE. The three summaries read its record;
    # no adapter replays a node pass, so refute and the truncation curve refuse (X105 part
    # (d)), and every sensitivity row refuses with an inference gap. Nothing refits.
    "continuous_longitudinal": _kind(fit_continuous_longitudinal, *_READ, refits=False),
    # X104: the effect curves. The summaries read the producing fit, and the five curve
    # operations refit its estimator on two folds or seeds. The truncation curve reads the
    # producing fit's (P1 PR 3); refute redirects to that fit and every sensitivity row
    # refuses a curve. Each witness kind loses the rows its fit-wide rule refuses.
    "curve_projection": _kind(
        fit_curve_projection,
        *_READ,
        "truncation_curve",
        *CURVE_OPERATIONS,
        arguments=_CURVE_ARGUMENTS,
    ),
    "curve_projection_crr": _kind(
        fit_curve_projection_crr,
        *_READ,
        "truncation_curve",
        *CURVE_OPERATIONS,
        arguments=_CURVE_ARGUMENTS,
    ),
    # One modifier: none can be dropped from the basis.
    "curve_projection_one_modifier": _kind(
        fit_curve_projection_one_modifier,
        *_READ,
        "truncation_curve",
        *(name for name in CURVE_OPERATIONS if name != "modifier_stability"),
        arguments=_CURVE_ARGUMENTS,
    ),
    # A repeated split: no targeting curve is derived for it.
    "curve_projection_repeated": _kind(
        fit_curve_projection_repeated,
        *_READ,
        "truncation_curve",
        *(name for name in CURVE_OPERATIONS if name != "targeting_curve"),
        arguments=_CURVE_ARGUMENTS,
    ),
    # One modifier, and a sieve larger than the matched B-spline family holds.
    "curve_ep": _kind(
        fit_curve_ep,
        *_READ,
        "calibration",
        "risk_comparison",
        "targeting_curve",
        arguments=_CURVE_ARGUMENTS,
    ),
    # A per-arm C-TMLE projection's curve (P1 PR 3): the rows that read the producing fit
    # answer, and the five held-out rows refuse with CTMLE_CURVE_TOOLS_REFUSAL.
    "curve_projection+ctmle_oat": _kind(
        fit_curve_projection_ctmle_oat,
        *_READ,
        "truncation_curve",
        arguments=_CURVE_ARGUMENTS,
    ),
    # A DR-TMLE projection's curve (P1 PR 3): the corrections and truncation rows route to
    # the producing fit, and the five held-out rows refuse with DRTMLE_CURVE_TOOLS_REFUSAL.
    "curve_projection+drtmle": _kind(
        fit_curve_projection_drtmle,
        *_READ,
        "truncation_curve",
        "corrections",
        arguments=_CURVE_ARGUMENTS,
    ),
    # No producing fit: the replay gate refuses every row.
    "curve_without_fit": _kind(fit_curve_without_fit, arguments=_CURVE_ARGUMENTS),
    # The structural rows redirect to the fit-time record; refute reruns the estimator.
    "snmm": _kind(fit_snmm, "refute"),
    # Each node's working-model fit answers the read rows; the curve refits every node at a
    # bound. Refutation and sensitivity are refused (X82 part M).
    "blip_projection": _kind(
        fit_blip_projection,
        *_READ,
        "truncation_curve",
        arguments={"truncation_curve": {"bounds": (0.02,)}},
    ),
    # The same rows with a pre-node stage at node 2.
    "blip_projection_censored": _kind(
        fit_blip_projection_censored,
        *_READ,
        "truncation_curve",
        arguments={"truncation_curve": {"bounds": (0.02,)}},
    ),
    # No refutation or sensitivity analysis is implemented for a dose-response curve.
    "dose_response": _kind(fit_dose_response, *_READ),
    "dose_response_study": _kind(fit_dose_response_study, *_READ),
    # No refutation, truncation curve or sensitivity analysis is built for mediation (X5).
    "mediation_interventional": _kind(fit_mediation_interventional, *_READ),
    "mediation_natural": _kind(fit_mediation_natural, *_READ),
    "mediation_three_arm": _kind(fit_mediation_three_arm, *_READ),
    "mediation_continuous_outcome": _kind(fit_mediation_continuous_outcome, *_READ),
    # Exposure ranking: each row runs on every candidate's own fit, so a run answers the
    # rows its candidates' point fits answer.
    "exposure_ranking": _kind(fit_exposure_ranking, "marginal_bounds", *_ARM),
    "exposure_ranking_drtmle": _kind(
        fit_exposure_ranking_drtmle, "corrections", "evalue", "marginal_bounds", *_LIVE
    ),
    "exposure_ranking_ctmle": _kind(fit_exposure_ranking_ctmle, "marginal_bounds", *_ARM),
    # X2 adjusts for one covariate, so its benchmark refuses and so does the run's row.
    "exposure_ranking_mixed": _kind(fit_exposure_ranking_mixed, "marginal_bounds", *_LIVE, *_BOUND),
    # keep_fits=False keeps no fit, so every row refuses with KEEP_FITS_REFUSAL.
    "exposure_ranking_no_fits": _kind(fit_exposure_ranking_no_fits),
    # R1 (plan 6.2): riesz_tmle fits. An analytic fit reads its mechanism, so support runs;
    # a direct fit fits none, so support redirects to the representer report. Truncation,
    # simulated confounding, the tilt and the marginal bounds are refused on every Riesz
    # fit (R2, or no mechanism under direct). The bound rows read the stored representer.
    **{
        f"riesz:{name}": _kind(fit, *_RIESZ_ROWS[name])
        for name, fit in {**riesz_kinds.POINT, **riesz_kinds.REGIMEN}.items()
    },
}


# ------------------------------------------------------------------------- the sweep

#: A kind with no arguments of its own.
_NO_KIND_ARGUMENTS: Mapping[str, Mapping[str, Any]] = MappingProxyType({})


def _first_estimand(result: Any) -> Any:
    """The first estimate's name, or a continuous-time fit's first pair of the arms' risks.

    The E-value of a continuous-time fit reads the ratio of two arms' risks at one cause and
    time, so it names the pair rather than one estimate. An exposure-ranking run names
    the alias its candidates share, which its first entry carries.
    """
    if getattr(result, "assessment_family", None) == "exposure_ranking":
        return result.entries[0].parameter
    if getattr(result, "assessment_family", None) == "continuous_survival":
        index = result._risk_index()
        first, (arm, *place) = next(iter(index.items()))
        other = next(
            name for name, key in index.items() if key[0] != arm and list(key[1:]) == place
        )
        return (first, other)
    return next(iter(result.estimates))


def _benchmark_covariate(result: Any) -> list[str]:
    """One covariate to benchmark: on an exposure-ranking run, one every candidate adjusts for.

    A curve, a dose-response fit and a structural fit declare no row that defers on
    ``covariates``, so only the point and exposure-ranking fits reach this filler.
    """
    if getattr(result, "assessment_family", None) == "exposure_ranking":
        sets = [set(entry.adjustment_set) for entry in result.entries]
        first = result.entries[0].adjustment_set
        return [next(name for name in first if all(name in other for other in sets))]
    return list(omitted_variable._benchmark_covariates(result.data)[:1])


def _fillers(result: Any) -> dict[str, Callable[[], Any]]:
    """The value the sweep supplies for each argument a row can defer on."""
    return {
        "estimand": lambda: _first_estimand(result),
        "covariates": lambda: _benchmark_covariate(result),
        "grid": lambda: _GRID,
        "bounds": lambda: (0.05,),
        "mechanism": lambda: True,
        "tests": lambda: ("random_common_cause",),
        # The elements describe one draw, so a fit with several draws names the first.
        "repeat": lambda: 0,
        # A level has no null of its own, so the tipping search is given a threshold.
        "null_hypothesis": lambda: 0.5,
    }


def _facades(result: Any) -> tuple[Any, Any]:
    return result.diagnostics, result.sensitivity


def _estimand_choice(result: Any, facade: Any, operation: str) -> Any:
    """The estimand the sweep supplies: the deferred row's own first candidate.

    A row that defers on its estimand names the candidates it chooses between, and the
    first reported estimate need not be one of them: a PAR fit reports ``par``, which the
    marginal bound cannot take, so it offers every arm parameter instead (Fix-15). With no
    candidates the filler answers: the first estimate, or a continuous-time fit's pair.
    """
    candidates = facade._estimand_candidates(operation)
    if candidates:
        return str(candidates[0])
    return _first_estimand(result)


def fill_deferred(result: Any, arguments: dict[str, dict[str, Any]]) -> bool:
    """Supply one value for every argument a row of ``result`` still waits on.

    A row waits on an argument when it defers on it, or when it runs and declares it
    required. Rows refused for the whole fit are left alone, because no argument lifts
    them. Returns whether anything was filled, since a filled argument can resolve a row
    to a new deferral.
    """
    fillers = _fillers(result)
    filled = False
    for facade in _facades(result):
        for declared in facade.capabilities:
            request = arguments.get(declared.operation, {})
            row = facade._capability_for_arguments(declared.operation, request)
            if not (row.available or row.status is AssessmentStatus.DEFERRED):
                continue
            for name in row.requires_arguments:
                if name not in request:
                    value = (
                        _estimand_choice(result, facade, declared.operation)
                        if name == "estimand"
                        else fillers[name]()
                    )
                    request = {**request, name: value}
                    filled = True
            if request:
                arguments[declared.operation] = request
    return filled


def sweep_arguments(
    result: Any, kind_arguments: Mapping[str, Mapping[str, Any]] = _NO_KIND_ARGUMENTS
) -> dict[str, dict[str, Any]]:
    """The arguments that leave no row of ``result`` waiting on the caller.

    One replicate per refutation keeps the refits cheap. So does one bound for a
    point-treatment curve that refits at each bound, which a guarded DR-TMLE fit declares,
    on a point fit or on an exposure-ranking run's candidates. The bound grid decides no
    refusal: the rows and the calls resolve the axis alone. ``kind_arguments`` is the
    kind's own (:attr:`Kind.arguments`), laid over these.
    """
    # The learner checks run in their cheapest form, the calibration check, which reads the
    # fit and refits nothing, so the sweep's group stays within its CI budget (X130 test 18).
    arguments: dict[str, dict[str, Any]] = {
        "refute": {"n_replicates": 1},
        "learners": {"checks": ("calibration",)},
    }
    curve = result.diagnostics.capability("truncation_curve")
    if curve.result_family in ("point", "exposure_ranking") and curve.execution == "refit":
        arguments["truncation_curve"] = {"bounds": (0.05,)}
    for operation, values in kind_arguments.items():
        arguments[operation] = {**arguments.get(operation, {}), **values}
    while fill_deferred(result, arguments):
        pass
    return arguments


def problems(result: Any, arguments: dict[str, dict[str, Any]]) -> list[str]:
    """Every way a row of ``result`` and its call disagree under ``arguments``.

    Four checks. ``assess`` with every cost paid must return a report: any exception is a
    problem, because a combined report exists to name refusals rather than to raise them.
    No item may carry :data:`DECLINED`, which marks a row that said available and a call
    that refused. No item may stay deferred, since ``arguments`` supplies every argument a
    row named. And every row that the request resolves as available must run as a direct
    call with the same arguments. An empty list is agreement.
    """
    try:
        report = result.assess(
            include_refits=True, include_retargets=True, arguments=arguments, random_state=0
        )
    except Exception as error:
        return [f"assess raised {type(error).__name__}: {error}"]
    found = []
    items = (*report.validation.items, *report.diagnostics.items, *report.sensitivity.items)
    for item in items:
        if DECLINED in (item.detail or ""):
            found.append(f"{item.name} declined: {item.detail}")
        if item.status is AssessmentStatus.DEFERRED:
            found.append(f"{item.name} is still deferred: {item.detail}")
    for facade in _facades(result):
        for declared in facade.capabilities:
            request = dict(arguments.get(declared.operation, {}))
            if declared.accepts_random_state:
                request["random_state"] = 0
            row = facade._capability_for_arguments(declared.operation, request)
            if not row.available or not set(row.requires_arguments) <= set(request):
                # A row still waiting on an argument is reported as deferred above.
                continue
            try:
                getattr(facade, declared.operation)(**request)
            except CapabilityError as error:
                found.append(f"{declared.operation} reads available, and its call raised {error}")
    return found


#: The statuses of an item whose operation did not answer.
_OMITTED = frozenset(
    {AssessmentStatus.DEFERRED, AssessmentStatus.UNAVAILABLE, AssessmentStatus.NOT_APPLICABLE}
)


def sweep(
    result: Any, kind_arguments: Mapping[str, Mapping[str, Any]] = _NO_KIND_ARGUMENTS
) -> list[str]:
    """:func:`problems` under :func:`sweep_arguments`, for a result nobody has asked yet.

    Reading the rows to fill their arguments is part of the sweep, so an exception there
    is a problem too.
    """
    try:
        arguments = sweep_arguments(result, kind_arguments)
    except Exception as error:
        return [f"reading the rows raised {type(error).__name__}: {error}"]
    return problems(result, arguments)


def ran(result: Any, arguments: dict[str, dict[str, Any]]) -> frozenset[str]:
    """The operations that answered in the sweep's report of ``result``.

    ``tipping_gamma`` can answer ``None``, a tilt that never reaches the null, so an
    answer is read from the status rather than from a retained report.
    """
    report = result.assess(
        include_refits=True, include_retargets=True, arguments=arguments, random_state=0
    )
    items = (*report.validation.items, *report.diagnostics.items, *report.sensitivity.items)
    return frozenset(item.name for item in items if item.status not in _OMITTED)


# ------------------------------------------------------------------------ mutations

_TILT_RULE = SensitivityFacade._tilt_rule

#: The tilt rules the rows read before RM23: the longitudinal literal and the
#: missing-outcome flag. Every later rule was the call's alone. The natural-course rule
#: the rows also read then no longer exists, because the tilt covers that mean now.
_PRE_RM23_TILT_RULES = ("longitudinal", "missing_outcome")


def _pre_rm23_tilt_rule(self: SensitivityFacade) -> tuple[str, Refusal] | None:
    """The tilt rows as they were: available on every other fit with missing outcomes."""
    rule = _TILT_RULE(self)
    return rule if rule is not None and rule[0] in _PRE_RM23_TILT_RULES else None


#: Each seam an RM23 fix added, as its owner and attribute name. Every seam is a function
#: but the omitted-variable rule table, which the rows and the calls read at call time.
SEAMS: tuple[tuple[Any, str], ...] = (
    (SensitivityFacade, "_tilt_rule"),
    (DiagnosticsFacade, "_truncation_gated"),
    (DiagnosticsFacade, "_refute_gated"),
    (SensitivityFacade, "_benchmark_gated"),
    (SensitivityFacade, "_simulated_confounding_gated"),
    (omitted_variable, "_FIT_WIDE_BOUND_RULES"),
    (CTMLE, "_configured_for_refit"),
    (DRTMLE, "_configured_for_refit"),
    (TMLE, "_refit_configuration_refusal"),
    # X104: the curve's replay record and the step that applies its fit-wide rules to the
    # rows, and the exposure-ranking composition and its keep_fits=False rows.
    (assessment, "_curve_replayability"),
    (assessment, "_curve_fit_wide_rules"),
    (ranking_assessment, "compose_rows"),
    (ranking_assessment._CandidateFacade, "_without_fits"),
)


def _passthrough(patch: pytest.MonkeyPatch) -> None:
    """Replace every seam with a wrapper that returns what the seam returns.

    The rule table is replaced by an equal copy, so a reader that holds the original
    object and a reader of the module attribute see the same rules.
    """
    for owner, name in SEAMS:
        original = vars(owner)[name]
        if callable(original):
            wrapper = functools.wraps(original)(lambda *a, _f=original, **k: _f(*a, **k))
            patch.setattr(owner, name, wrapper)
        else:
            patch.setattr(owner, name, tuple(original))


def _without_bound_parameters(patch: pytest.MonkeyPatch) -> None:
    """The omitted-variable rule table as it was, without its ``bound_parameters`` rule.

    The rows and the entry points read the one table, so both lose the rule.
    :func:`~cleverly.sensitivity.omitted_variable.resolve_parameter` still refuses the fit,
    and the call raises what the row no longer declares.
    """
    rules = tuple(
        (name, rule)
        for name, rule in omitted_variable._FIT_WIDE_BOUND_RULES
        if name != "bound_parameters"
    )
    patch.setattr(omitted_variable, "_FIT_WIDE_BOUND_RULES", rules)


def _identity_gate(self: Any, capability: Any, arguments: Any) -> Any:
    return capability


def _curve_fit_kept(curve: Any) -> Replayability:
    """The replay record of a curve that keeps its producing fit and estimator."""
    return Replayability(True, False, False, True, False, rerun_configuration=True)


def _rules_unapplied(result: Any, rows: Any) -> Any:
    """The curve rows as declared, with no fit-wide rule applied; the calls still refuse."""
    return rows


_COMPOSE_ROWS = ranking_assessment.compose_rows


def _first_candidate_row(operation: str, rows: Any) -> Any:
    """The composition as a first-candidate shortcut: the other candidates' rows unread."""
    return _COMPOSE_ROWS(operation, dict(list(rows.items())[:1]))


def _fits_assumed_kept(self: Any, operation: str) -> Any:
    """A keep_fits=False row that reads as if the fits were kept: available and cheap."""
    return assessment._capability(
        operation, "exposure_ranking", artifacts=(), interpretation=operation
    )


def _unconfigured(self: Any, data: Any) -> Any:
    return self


@dataclass(frozen=True)
class Mutation:
    """One monkeypatched defect, and the kinds of :data:`KINDS` whose sweep must fail.

    Parameters
    ----------
    describe : str
        What the mutation restores.
    apply : callable
        Applies the mutation to a ``pytest.MonkeyPatch``.
    fails_on : frozenset of str
        The kinds whose :func:`sweep` must report a problem under the mutation. Every
        other kind must report none.
    signature : str
        A regular expression that one problem of each kind in ``fails_on`` must match.
        It names the row and the refusal the mutated component lets through, so an
        unrelated failure, such as a ``TypeError`` from a stale seam, does not count as
        detection. M0 detects nothing, so its signature is empty.
    """

    describe: str
    apply: Callable[[pytest.MonkeyPatch], None]
    fails_on: frozenset[str]
    signature: str


#: The point policy fits on a dose, whose g(W) truncation axis the policy_ratio rule refuses.
_POINT_POLICY_KINDS = (
    "shift",
    "shift+missing",
    "policy_means",
    "vector_policy",
    *(name for name in mtp_route_kinds.FITS if not name.startswith("mtp/panel/")),
    "shift+tuned",
    "shift+tuned+strata",
    "shift+tuned+missing",
    "cde+tuned",
    "shift+tuned+atoms",
    "shift+fitted",
)

#: The kinds whose tilt rows read ``available`` before RM23 while both tilt calls refuse.
#: The regime, MSM, ratio and attributable kinds left this list when X82 part G gave
#: them a tilt.
DECLINED_TILT_KINDS = ("shift+missing", "incremental+missing", "shift+tuned+missing")

#: The kinds of the value of the optimal rule (X11 (f), (f3)).
OPTIMAL_RULE_KINDS = tuple(kind for kind in KINDS if kind.startswith("optimal_rule"))

#: What the sweep reports for a row that reads available while its call refuses.
_RAISED = "{} reads available, and its call raised "

#: M0 to M6 of the RM23 plan, M8 for the benchmark row the sweep found, M9 for the
#: simulated-confounding row, and M10 for the five omitted-variable rows. M0 wraps every
#: seam and changes nothing, so a failure there is the wrapping and not a defect.
#: The Riesz kinds M1 reaches: a missing outcome or a regimen, whose tilt refuses through a
#: Riesz record.
RIESZ_TILT_KINDS = (
    "riesz:analytic-mar",
    "riesz:direct-mar",
    "riesz:analytic-regimen",
    "riesz:analytic-regimen-weighted",
    "riesz:analytic-regimen-repeats",
    "riesz:analytic-clustered-regimen",
    "riesz:direct-regimen-dynamic",
    "riesz:direct-contrast",
)
#: The Riesz kinds M3 reaches: each reports a policy or regimen mean first.
RIESZ_PLACEBO_KINDS = (
    "riesz:analytic-mtp",
    "riesz:direct-mtp",
    "riesz:analytic-regimen",
    "riesz:analytic-regimen-weighted",
    "riesz:analytic-regimen-repeats",
    "riesz:direct-regimen-dynamic",
)

MUTATIONS: dict[str, Mutation] = {
    "M0": Mutation("every seam wrapped and unchanged", _passthrough, frozenset(), ""),
    "M1": Mutation(
        "the tilt rows ignore every rule the rows did not read before RM23",
        lambda patch: patch.setattr(SensitivityFacade, "_tilt_rule", _pre_rm23_tilt_rule),
        # The learned-rule kinds came after RM23. Their tilt rule is one the pre-RM23 rows did
        # not read, so M1 makes their tilt rows read available while both calls refuse. The EP
        # rule kinds with a declared sieve, a learner or one modifier are learned-rule fits too.
        frozenset(
            (
                *DECLINED_TILT_KINDS,
                "learned_rule",
                "learned_rule_ep_sieve",
                "learned_rule_ep_learner",
                "learned_rule_ep_benchmark",
                "learned_rule+estimated_weights",
                "learned_rule+level",
                "learned_rule+stacked",
                "learned_rule+repeats",
                "learned_rule+strata",
                "learned_rule+arms3",
                "learned_rule_known",
                "learned_rule_contrast_study",
                "learned_rule_natural_course",
                # The refit replicate rule (F28) came after RM23 too.
                "replicate_brr_refit",
                *OPTIMAL_RULE_KINDS,
                # The Riesz kinds with a missingness model or a regimen: the tilt refuses
                # them through the Riesz records, which the pre-RM23 rule does not read.
                *RIESZ_TILT_KINDS,
            )
        ),
        _RAISED.format("missingness")
        + "(missingness_tilt |the tilt retargets|this fit reports the refitted replicate "
        + "variance)",
    ),
    "M2": Mutation(
        "the truncation row ignores the predicate",
        lambda patch: patch.setattr(DiagnosticsFacade, "_truncation_gated", _identity_gate),
        # A policy fit whose ratio reads no bound would return a curve that repeats the
        # fit. With missing outcomes the default axis still refuses; only mechanism=True runs.
        frozenset(
            {
                "incremental",
                "incremental+missing",
                "reconfigured_unbounded_scale",
                # The stacked jackknife fit: without the gate the operation's own refusal
                # names the influence-curve variance the curve replays.
                "tmle_stacked_jackknife",
                *_POINT_POLICY_KINDS,
                # Over several splits the curve would read the rules of one split (X11).
                "learned_rule+repeats",
                "optimal_rule+repeats",
                # A refit replicate fit has no linearized limit to retarget the curve on (F28).
                "replicate_brr_refit",
            }
        ),
        "("
        + _RAISED.format("truncation_curve")
        + r"(the propensity g is \*inside\* the estimand|"
        + r"the truncation curve re-targets the fitted nuisances"
        + "|this fit's policies divide by a density ratio that no g\\(W\\) bound reaches"
        + "|this fit reports the refitted replicate variance)"
        + "|truncation_curve declined: .*which reads the rules of its one split)",
    ),
    "M3": Mutation(
        "the refute row ignores the predicate",
        lambda patch: patch.setattr(DiagnosticsFacade, "_refute_gated", _identity_gate),
        frozenset(
            {
                "natural_course",
                # The default refute request on a joint fit reads ey_obs, whose placebo has
                # no fixed null, so the row defers and the identity gate would not.
                "joint+missing",
                "natural_course_study",
                "shift",
                "regime",
                "shift+missing",
                "regime+missing",
                "incremental",
                "policy_means",
                "incremental+missing",
                # A longitudinal regimen fit reports its regimen means first, and a mean
                # has no fixed null (X82 part C).
                "ltmle",
                "ltmle+adaptive_nuisance",
                "ltmle_jackknife",
                "ltmle_jackknife_cross_fitted",
                "ltmle_jackknife_refit_withheld",
                # The longitudinal replicate fits report their regimen means first (X2).
                "replicate_ltmle_jk1",
                "replicate_ltmle_refit",
                "replicate_sdr_brr",
                "replicate_ipsi_brr",
                "ltmle_bca",
                "study_ltmle_bca",
                "study_ltmle_jackknife",
                # The engine reports the policy means first; the study reports the contrast.
                "ltmle_policy_weighted",
                "floor_mixed_ltmle",
                "ltmle_known_sample_weights",
                "ltmle_mtp_censored",
                "sdr_mtp_censored",
                "gcomp",
                "ipw",
                "gformula",
                # Fix-15: a tilt, policy or longitudinal regimen mean reported first.
                "rr_tilt",
                "vector_policy",
                "sdr",
                "competing",
                "repeated",
                "stochastic_categorical",
                "categorical_mtp",
                "mixed_mtp",
                "eliminated",
                "separable",
                # Every policy fit reports its policy means first (X82 part C).
                *mtp_route_kinds.FITS,
                # The Riesz policy and regimen kinds report a mean first, with no fixed null.
                *RIESZ_PLACEBO_KINDS,
                "shift+tuned",
                "shift+tuned+strata",
                "shift+tuned+missing",
                "cde+tuned",
                "shift+tuned+atoms",
                "shift+fitted",
                "ltmle_tuned_atoms",
                "ltmle_fitted",
                "ltmle_fold_average_stopping",
                "ltmle_tuned_repeats",
                # The default continuous-time request reads cif_regimen, a risk with no
                # fixed null, so the placebo declines there (X101).
                "continuous_survival",
                # AdaptiveIPTW fits that report a regime, natural-course or policy mean
                # first: the mean has no fixed null, so the placebo declines there.
                "iptw_stochastic",
                "iptw_regime",
                "iptw_natural_course",
                "iptw_regime_missing",
                "iptw_regime_missing_crossfit",
                "iptw_regime_missing_treatment_crossfit",
                "continuous_survival+restricted",
                "continuous_survival+influence_curve",
                "continuous_survival+bootstrap",
                "study_continuous_survival_settings",
                "study_continuous_survival_restricted",
                # Part (g): a risk is reported first; the contrast kind reads a difference.
                "ltmle_restricted",
                "study_time_to_event_restricted",
                # Over several splits the refits would read the rules of one split (X11).
                "learned_rule+repeats",
                "optimal_rule+repeats",
            }
        ),
        # Means lose the fixed-null rule, including its natural-course placebo sentence. A
        # supplied plan no longer meets a default refusal, because ``subset`` keeps the
        # original fold labels, and an MSM coefficient has a placebo reference (X82 A2).
        _RAISED.format("refute")
        + r"(the placebo refutation|the placebo has no (exact|fixed) null|"
        + r"refutation test\(s\) \['placebo'\] require a fixed no-effect value|"
        # A mixed node's placebo meets its missing Markov kernel first (X82).
        + r"the longitudinal placebo has no Markov kernel)"
        + "|refute declined: .*which reads the rules of its one split",
    ),
    "M4": Mutation(
        "CTMLE ignores a covariate the refit adds",
        lambda patch: patch.setattr(CTMLE, "_configured_for_refit", _unconfigured),
        frozenset({"ctmle_ordered"}),
        r"ValueError: ordering must cover every covariate; missing \['_noise_0'\]",
    ),
    "M5": Mutation(
        "DRTMLE keeps a companion that lacks a refit covariate",
        lambda patch: patch.setattr(DRTMLE, "_configured_for_refit", _unconfigured),
        frozenset({"drtmle_companion"}),
        r"DataError: covariate columns not found: \['_noise_0'\]",
    ),
    "M6": Mutation(
        "the refit slot ignores the refit preflight",
        lambda patch: patch.setattr(TMLE, "_refit_configuration_refusal", lambda self, data: None),
        frozenset(
            {
                "reconfigured_stratified",
                "reconfigured_unbounded_scale",
                "reconfigured_unbounded_scale_ate",
                "reconfigured_ctmle_clustered",
            }
        ),
        # The fold policy, the outcome scale, and the collaborative clustered refusal.
        _RAISED.format("refute")
        + "(stratify_folds='treatment' requests stratification|a cross-fitted fit of a continuous outcome"
        + "|"
        + re.escape(
            "C-TMLE with strategy='oat' has no clustered result. No reviewed result covers "
            "clustered inference for the outcome-adaptive mechanism. docs/roadmap.md X51 tracks "
            "the point estimate with a cluster as the unit, and docs/roadmap.md F22 the clustered interval. "
            "Keep the clusters. Use ordinary TMLE (method='tmle') with settings that fit this design. "
            "For C-TMLE, check method=CollaborativeTMLEMethod(strategy='derivative') "
            "in the methods list for any additional settings."
        )
        + r"\Z)",
    ),
    "M8": Mutation(
        "the benchmark row ignores the predicate",
        lambda patch: patch.setattr(SensitivityFacade, "_benchmark_gated", _identity_gate),
        # A regime fit reports several parameters, and the benchmark refits it (X82 G2c).
        # A learned-rule fit whose rules read the dropped covariate refuses the benchmark
        # (refusal 2 of X11 (n2)); so does the optimal value with a declared mechanism.
        # A declared mechanism read in the weighted sample refuses it too (Fix-16): the
        # refit would still divide by the declaration.
        # A TMLE fit with a declared mechanism has an outcome regression, so only the
        # predicate's known-mechanism rule refuses its benchmark (X35).
        # The atoms kind adjusts for one covariate, which the benchmark cannot drop.
        frozenset(
            {
                "split_plan",
                "regime",
                "regime+missing",
                "learned_rule",
                "learned_rule_ep_sieve",
                "learned_rule_ep_learner",
                "learned_rule+estimated_weights",
                "learned_rule+level",
                "learned_rule+stacked",
                "learned_rule+repeats",
                "learned_rule+strata",
                "learned_rule+arms3",
                *(name for name in mtp_route_kinds.FITS if name.startswith("mtp/atoms/")),
                # The value of the optimal rule benchmarks wherever its mechanism is
                # estimated (X11 (n2)); this kind declares it.
                "optimal_rule",
                "tmle_known_sample_weights",
                "known_score",
                "learned_rule_known",
                "learned_rule_contrast_study",
                "learned_rule_natural_course",
                # C6: the sweep drops W1, which a declared Riesz dictionary reads by name.
                "riesz:direct-fixed-dictionary",
                "riesz:direct-saturated",
                # X104: candidate X2 adjusts for one covariate, so its benchmark row reads
                # available and its call refuses; the run's call refuses with it.
                "exposure_ranking_mixed",
                # P1 PR 3: the sweep's benchmark drops the modifier W1, which the basis
                # reads, so the short model would project onto another basis.
                "projection",
                "projection+missing_treatment",
                "projection+repeats",
                "projection+bootstrap",
                "projection+intermediate",
                "cate_projection",
            }
        ),
        "("
        + _RAISED.format("benchmark")
        + "(candidate X2: )?benchmark cannot drop every covariate"
        + "|benchmark declined: .*this fit's learned rules read"
        + "|benchmark declined: .*would still divide by the declared mechanism"
        + "|benchmark declined: .*this fit's data declares the mechanism known"
        + "|benchmark declined: .*the declared basis of the modifiers reads them"
        + "|benchmark declined: .*the declared Riesz dictionary reads them)",
    ),
    "M9": Mutation(
        "the simulated-confounding row ignores the predicate",
        lambda patch: patch.setattr(
            SensitivityFacade, "_simulated_confounding_gated", _identity_gate
        ),
        frozenset({"policy_means", "natural_course_study"}),
        _RAISED.format("simulated_confounding") + "(continuous )?simulated_confounding refuses",
    ),
    "M10": Mutation(
        "the omitted-variable rows ignore a fit that reports no parameter to bound",
        _without_bound_parameters,
        # Part G2a moved these kinds past the earlier rules, so this rule alone refuses them.
        # The single-ratio kinds of Fix-15 report only a risk or odds ratio, so this rule
        # alone refuses them too.
        frozenset(
            {
                "natural_course_study",
                "natural_course",
                "rr+missing",
                "par+missing",
                "rr",
                "or",
                "riesz:direct-rr",
                "riesz:direct-or",
            }
        ),
        _RAISED.format("omitted_confounding") + "the omitted-variable bound applies",
    ),
    "M-curve-replay": Mutation(
        "the curve replay record reads the producing fit as kept",
        lambda patch: patch.setattr(assessment, "_curve_replayability", _curve_fit_kept),
        frozenset({"curve_without_fit"}),
        # The validation battery invokes the summary rows it reads as available, and their
        # calls raise the replay record, so assess() raises it.
        r"assess raised CapabilityError: summarizing the stored artifacts is unavailable",
    ),
    "M-curve-rules": Mutation(
        "the curve rows skip the fit-wide rules, which the calls still apply",
        lambda patch: patch.setattr(assessment, "_curve_fit_wide_rules", _rules_unapplied),
        frozenset(
            {
                "curve_ep",
                "curve_projection_one_modifier",
                "curve_projection_repeated",
                "curve_projection+ctmle_oat",
                "curve_projection+drtmle",
            }
        ),
        r"(calibration|risk_comparison|modifier_stability|stability|targeting_curve) declined: ",
    ),
    "M-vi-compose": Mutation(
        "the exposure-ranking rows read only the first candidate's row",
        lambda patch: patch.setattr(ranking_assessment, "compose_rows", _first_candidate_row),
        frozenset({"exposure_ranking_mixed"}),
        r"benchmark declined: .*candidate X2: ",
    ),
    "M-vi-keep-fits": Mutation(
        "the exposure-ranking rows ignore keep_fits=False",
        lambda patch: patch.setattr(
            ranking_assessment._CandidateFacade, "_without_fits", _fits_assumed_kept
        ),
        frozenset({"exposure_ranking_no_fits"}),
        # The validation battery invokes the rows it reads as available, so assess() raises.
        r"assess raised CapabilityError: This exposure-ranking run used keep_fits=False",
    ),
}
