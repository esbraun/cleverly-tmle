"""Every plot on one small fit of every result family: it draws, or it refuses with a reason.

A plot that meets a result it does not draw must say so: a ``CapabilityError`` (with the
roadmap item that tracks a missing view), or a ``ValueError`` or ``TypeError`` naming what it
takes. An ``AttributeError``, ``KeyError`` or ``IndexError`` from inside a plot is a crash, and
fails here with the cell that raised it.

``EXPECTED`` pins each cell: ``"draws"``, ``"refuses"`` (a refusal with no roadmap item, such
as a fit with no bootstrap replicates) or the roadmap id the refusal names. A cell that moves
from drawing to refusing, or to another item, fails.

To add a result family, add a fitting function to ``FAMILIES`` and one entry per plot to
``EXPECTED``. To add a plot, add it to ``PLOTS`` (or to ``OTHER_INPUTS`` when it takes an object
that is not a fitted result) and pin it for every family. The meta tests fail when
``cleverly.plotting.__all__`` or ``FAMILIES`` outgrows the matrix.
"""

from __future__ import annotations

import importlib
import inspect
import linecache
import pkgutil
import re
import traceback
import warnings
from collections.abc import Callable
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
import cleverly.plotting as plotting
from cleverly import (
    ATE,
    AdaptiveTMLEMethod,
    CausalStudy,
    CollaborativeTMLEMethod,
    ConditionalContrast,
    DRTMLEMethod,
    ModelSpec,
    PointTreatment,
    RegimeContrast,
    RegimeMean,
    Runtime,
    TimeToEvent,
    TrialATE,
    TrialWithExternalData,
)
from cleverly.bases import Linear, Modifiers
from cleverly.datasets import (
    make_linear_ate,
    make_longitudinal,
    make_longitudinal_survival,
    make_point_survival,
)
from cleverly.estimators import TMLEResult
from cleverly.estimators.dose_response import DoseResponse, DoseResponseTMLE
from cleverly.exceptions import CapabilityError
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, BlipProjection, StructuralNestedMean
from cleverly.plotting import _core
from cleverly.sensitivity.positivity import positivity_report
from tests.unit import _capability_sweep_support as sweep
from tests.unit import _mtp_route_kinds as mtp_route_kinds
from tests.unit import _riesz_kinds as riesz_kinds
from tests.unit import _tuned_sweep_kinds as tuned_kinds
from tests.unit.test_plotting_core import assert_short_title

#: The tests that share the module's fits run on one worker, which fits each family once.
_SHARED = pytest.mark.xdist_group("plotting_result_matrix")

#: Plots that take a fitted result.
PLOTS = (
    "forest",
    "curve",
    "influence",
    "overlap",
    "weights",
    "balance",
    "learners",
    "calibration",
    "repeats",
    "bootstrap",
)
#: Public names of ``cleverly.plotting`` that take another object, or are not plots.
OTHER_INPUTS = {
    "PALETTE": "the palette, not a plot",
    "notes": "reads a figure",
    "style": "a style context, not a plot",
    "sensitivity": "takes a sensitivity analysis or a truncation curve",
    "confounding": "takes an omitted-variable contour, a simulated-confounding surface or an E-value",
    "targeting": "takes a targeting curve",
    "zipper": "takes a simulation study",
}


def _logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=1000)


def _point_tmle() -> Any:
    frame, _ = make_linear_ate(n=300, seed=0)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4"))
    return (
        CausalStudy(frame, design=design)
        .identify(ATE())
        .estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=_logistic(),
            n_folds=3,
            repeats=2,
            q_bounds=(-10.0, 10.0),
            random_state=0,
        )
    )


def _ltmle_repeats() -> Any:
    frame, _ = make_longitudinal_survival(n=400, seed=0)
    return LTMLE(
        {"always": 1, "never": 0},
        n_folds=2,
        repeats=3,
        outcome_learner=LinearRegression(),
        treatment_learner=_logistic(),
        censoring_learner=_logistic(),
    ).fit(
        frame,
        outcome=["Y1", "Y2"],
        treatment=["A1", "A2"],
        baseline=["W1", "W2"],
        time_varying=[[], ["L2"]],
        censoring=["C1", "C2"],
    )


def _point_bootstrap() -> Any:
    frame, _ = make_linear_ate(n=200, seed=0)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4"))
    return (
        CausalStudy(frame, design=design)
        .identify(ATE())
        .estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=_logistic(),
            cross_fit=False,
            n_bootstrap=20,
            q_bounds=(-10.0, 10.0),
            random_state=0,
        )
    )


def _point_survival() -> tuple[pd.DataFrame, TimeToEvent]:
    frame, _ = make_point_survival(n=600, seed=4, n_times=4)
    design = TimeToEvent(
        time="time", event="event", treatment="A", baseline=("W1", "W2"), grid=(1, 2, 3, 4)
    )
    return frame, design


def _time_to_event() -> Any:
    frame, design = _point_survival()
    return CausalStudy(frame, design=design).estimate(
        RegimeMean({"arm1": 1, "arm0": 0}, horizons=(1, 2, 3, 4)),
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=_logistic(),
        cross_fit=False,
    )


def _boundary_node() -> Any:
    """The hazard curve fit with no event in ``arm1`` at node 2, which adds the supplement."""
    frame, design = _point_survival()
    frame.loc[(frame["A"] == 1) & (frame["time"] == 2), "event"] = 0
    return CausalStudy(frame, design=design).estimate(
        RegimeMean({"arm1": 1, "arm0": 0}, horizons=(1, 2, 3, 4)),
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        survival_model="hazard",
        cross_fit=False,
    )


def _boundary_node_iterated() -> Any:
    """The clustered iterated-mean curve fit with no event in ``arm1`` at node 2."""
    frame, _ = _point_survival()
    frame.loc[(frame["A"] == 1) & (frame["time"] == 2), "event"] = 0
    frame["site"] = np.arange(len(frame)) // 10
    design = TimeToEvent(
        time="time",
        event="event",
        treatment="A",
        baseline=("W1", "W2"),
        grid=(1, 2, 3, 4),
        cluster="site",
    )
    return CausalStudy(frame, design=design).estimate(
        RegimeMean({"arm1": 1, "arm0": 0}, horizons=(1, 2, 3, 4)),
        outcome_learner=_logistic(),
        pseudo_learner=LinearRegression(),
        treatment_learner=_logistic(),
        cross_fit=False,
    )


def _boundary_node_bootstrap() -> Any:
    """The supplemented hazard curve fit with a full-refit bootstrap."""
    frame, design = _point_survival()
    frame.loc[(frame["A"] == 1) & (frame["time"] == 2), "event"] = 0
    return CausalStudy(frame, design=design).estimate(
        RegimeMean({"arm1": 1, "arm0": 0}, horizons=(1, 2, 3, 4)),
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        survival_model="hazard",
        cross_fit=False,
        n_bootstrap=19,
        random_state=0,
    )


def _survival_method(method: Any) -> Callable[[], Any]:
    def fit() -> Any:
        frame, design = _point_survival()
        return CausalStudy(frame, design=design).estimate(
            RegimeMean({"arm1": 1, "arm0": 0}, horizons=(2, 4)),
            method=method,
            outcome_learner=_logistic(),
            cross_fit=False,
        )

    return fit


def _continuous_survival() -> Any:
    rng = np.random.default_rng(0)
    n = 500
    x = rng.normal(size=n)
    treated = rng.binomial(1, 1 / (1 + np.exp(-x)))
    relapse = np.exp(-1.5 + 0.5 * x - treated)
    death = np.exp(-2.0 - 0.5 * x - 0.5 * treated)
    event_time = rng.exponential(1 / (relapse + death))
    cause = np.where(rng.uniform(size=n) < relapse / (relapse + death), 1, 2)
    dropout = rng.exponential(1 / 0.15, size=n)
    frame = pd.DataFrame(
        {
            "time": np.minimum(event_time, dropout),
            "event": np.where(event_time <= dropout, cause, 0),
            "treated": treated,
            "x": x,
        }
    )
    design = TimeToEvent(
        time="time",
        event="event",
        treatment="treated",
        baseline=("x",),
        grid="continuous",
        causes={1: "relapse", 2: "death"},
    )
    return CausalStudy(frame, design=design).estimate(
        RegimeContrast({"treated": 1, "control": 0}, reference="control", horizons=(1, 2)),
        random_state=0,
    )


def _adaptive() -> Any:
    rng = np.random.default_rng(1)
    n = 500
    w = rng.normal(size=n)
    trial = rng.binomial(1, 0.4, size=n)
    treated = np.where(
        trial == 1, rng.binomial(1, 0.5, size=n), rng.binomial(1, 1 / (1 + np.exp(-w)), size=n)
    )
    y = w + 0.5 * treated + rng.normal(size=n)
    frame = pd.DataFrame({"score": y, "program": treated, "risk": w, "in_trial": trial})
    design = TrialWithExternalData(
        outcome="score", treatment="program", adjustment=("risk",), source="in_trial"
    )
    models = ModelSpec(outcome_learner=LinearRegression(), treatment_learner=_logistic())
    return (
        CausalStudy(frame, design=design)
        .identify(TrialATE(population="trial"))
        .estimate(method=AdaptiveTMLEMethod(models=models, runtime=Runtime(random_state=1)))
    )


def _effect_curve() -> Any:
    rng = np.random.default_rng(0)
    n = 500
    w, z = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    treated = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.3 + 0.2 * treated * (w > 0) + 0.05 * z)
    frame = pd.DataFrame({"Y": y, "A": treated, "W": w, "Z": z})
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W", "Z"))
    question = ConditionalContrast(Modifiers(["W"], domains={"W": (-1, 1)}), model=Linear(["W"]))
    fit = (
        CausalStudy(frame, design=design)
        .identify(question)
        .estimate(
            outcome_learner=_logistic(),
            treatment_learner=_logistic(),
            cross_fit=False,
            random_state=0,
        )
    )
    return fit.effect_curve()


def _ep_curve_log_ratio_learner() -> Any:
    """The EP log-ratio curve with a declared classifier as its final learner (P1 PR 2)."""
    from cleverly import EPMethod
    from cleverly.bases import Sieve

    rng = np.random.default_rng(0)
    n = 500
    w = rng.uniform(-1, 1, n)
    treated = rng.binomial(1, 0.5, n)
    y = rng.binomial(1, 0.3 + 0.2 * treated * (w > 0))
    frame = pd.DataFrame({"Y": y, "A": treated, "W": w})
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    question = ConditionalContrast(Modifiers(["W"], domains={"W": (-1, 1)}), scale="log_ratio")
    method = EPMethod(sieve=Sieve(Linear(["W"]), size=1), final_learner=_logistic())
    return (
        CausalStudy(frame, design=design)
        .identify(question)
        .estimate(
            method.with_overrides(
                outcome_learner=_logistic(), treatment_learner=_logistic(), random_state=0
            )
        )
    )


def _dose_response() -> Any:
    rng = np.random.default_rng(0)
    n = 500
    w = rng.normal(size=n)
    dose = rng.normal(2.5 + 0.6 * w, 1.2)
    y = rng.binomial(1, expit(-1 + 0.5 * dose - 0.08 * dose * dose + 0.4 * w))
    return DoseResponseTMLE(
        DoseResponse.spanning((1.0, 4.0), 3, fractions=(0.25,)),
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        random_state=0,
        n_folds=2,
    ).fit(pd.DataFrame({"Y": y, "A": dose, "W": w}), outcome="Y", treatment="A", covariates=["W"])


def _blip_projection() -> Any:
    frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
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


def _structural_nested_mean() -> Any:
    frame, _ = make_longitudinal(n=300, seed=0, censoring=False)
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


def _point_binary() -> Any:
    """Asymmetric intervals: range-logit arm means and a MOVER difference (Fix-3 PR 3)."""
    return sweep.fit_binary()


def _point_withheld() -> Any:
    """Withheld intervals: the treated arm shows one outcome value (constant_arm_cell_plugin)."""
    return sweep.fit_constant_arm_cell()


def _effect_curve_continuous() -> Any:
    """Skew-widened t rows: an effect curve of a continuous, right-skewed outcome."""
    rng = np.random.default_rng(0)
    n = 500
    w, z = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    treated = rng.binomial(1, 0.5, n)
    y = treated * (w > 0) + 0.2 * z + rng.lognormal(0.0, 1.0, n)
    frame = pd.DataFrame({"Y": y, "A": treated, "W": w, "Z": z})
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W", "Z"))
    question = ConditionalContrast(Modifiers(["W"], domains={"W": (-1, 1)}), model=Linear(["W"]))
    fit = (
        CausalStudy(frame, design=design)
        .identify(question)
        .estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=_logistic(),
            cross_fit=False,
            random_state=0,
        )
    )
    return fit.effect_curve()


def _mtp_censored(estimator: str) -> Callable[[], Any]:
    """A continuous-treatment modified policy with dropout after each node (X77)."""

    def build() -> Any:
        from tests.unit import _capability_sweep_support as sweep

        return sweep._fit_mtp_censored(estimator)

    return build


#: One small fit per result family.
FAMILIES: dict[str, Callable[[], Any]] = {
    "point_tmle_repeats": _point_tmle,
    "point_tmle_bootstrap": _point_bootstrap,
    # The known-score ATT and ATC on a declared mechanism (X35): the same result class, whose
    # ATT and ATC carry a different plug-in and influence curve.
    "point_tmle_known_score": sweep.fit_known_score,
    # The sampling designs (X7): a cohort with a phase-two subsample, and a case-control sample.
    "point_tmle_two_phase": sweep.fit_tmle_two_phase,
    "point_tmle_case_control": sweep.fit_tmle_case_control,
    # X54 part (h): a t-tier clustered fit with an adaptive outcome learner, whose key carries
    # adaptive_nuisance. The qualifier moves the support label alone, so every plot of a point
    # fit draws or refuses as it does without it.
    "point_tmle_adaptive_nuisance": sweep.fit_clustered_adaptive,
    # X2: a replicate-weight design, under the linearized and the refitted replicate variance.
    # The interval plots read the replicate interval; the nuisance plots are unchanged.
    "point_tmle_replicate": sweep.fit_replicate_brr,
    "point_tmle_replicate_refit": sweep.fit_replicate_brr_refit,
    # The same qualifier on a cross-fitted clustered LTMLE at 20 clusters (row G07).
    "ltmle_adaptive_nuisance": sweep.fit_clustered_ltmle_adaptive,
    "ltmle_repeats": _ltmle_repeats,
    "time_to_event_ltmle": _time_to_event,
    "time_to_event_boundary_node": _boundary_node,
    "time_to_event_boundary_node_iterated": _boundary_node_iterated,
    "time_to_event_boundary_node_bootstrap": _boundary_node_bootstrap,
    "time_to_event_ctmle": _survival_method(CollaborativeTMLEMethod()),
    "time_to_event_drtmle": _survival_method(DRTMLEMethod()),
    "continuous_survival": _continuous_survival,
    # X6 (c): restricted_horizons= adds restricted means, in time units, beside the risks.
    "continuous_survival_restricted": sweep.fit_continuous_survival_restricted,
    # X123 (g): the same restricted means declared on the estimand.
    "continuous_survival_restricted_study": sweep.fit_study_continuous_survival_restricted,
    # X123 (g): binned restricted means stored beside the risks, engine and study routes.
    "ltmle_restricted": sweep.fit_ltmle_restricted,
    "time_to_event_restricted_study": sweep.fit_study_time_to_event_restricted,
    "time_to_event_restricted_contrast_study": sweep.fit_study_time_to_event_restricted_contrast,
    # X6 (d): the full-refit bootstrap, with the multiplier and the bootstrap band.
    "continuous_survival_bootstrap": sweep.fit_continuous_survival_bootstrap,
    # X6 (e): the continuous-time longitudinal TMLE, one arm per regime.
    "continuous_longitudinal": sweep.fit_continuous_longitudinal,
    "adaptive_tmle": _adaptive,
    "effect_curve": _effect_curve,
    "effect_curve_continuous": _effect_curve_continuous,
    "point_tmle_binary": _point_binary,
    "point_tmle_withheld": _point_withheld,
    "dose_response": _dose_response,
    # X123 (b): the same curve fitted through CausalStudy, which draws as a direct fit does.
    "dose_response_study": sweep.fit_dose_response_study,
    # X5: the static interventional mediation effects, fitted through CausalStudy.
    "mediation_interventional": sweep.fit_mediation_interventional,
    "structural_nested_mean": _structural_nested_mean,
    "blip_projection": _blip_projection,
    # The P1 PR 1 compositions of the conditional-contrast projection, and the EP rule with a
    # declared sieve or final learner: the capability sweep's own fits.
    "projection_missing_treatment": sweep.fit_projection_missing_treatment,
    "projection_strata": sweep.fit_projection_strata,
    "projection_strata_log_ratio": sweep.fit_projection_strata_crr,
    "projection_repeats": sweep.fit_projection_repeated,
    "projection_bootstrap": sweep.fit_projection_bootstrap,
    "learned_rule_ep_sieve": sweep.fit_learned_rule_ep_sieve,
    "learned_rule_ep_learner": sweep.fit_learned_rule_ep_learner,
    # X123 (d): the typed learned-rule contrast beside a fixed and a random plan, and beside
    # the natural course.
    "learned_rule_contrast_study": sweep.fit_learned_rule_contrast_study,
    "learned_rule_natural_course": sweep.fit_learned_rule_natural_course,
    # P1 PR 2: the projection of a controlled direct effect on both scales, and the EP
    # log-ratio curve with a declared classifier.
    "projection_intermediate": sweep.fit_projection_intermediate,
    "projection_intermediate_log_ratio": sweep.fit_projection_intermediate_crr,
    "ep_curve_log_ratio_learner": _ep_curve_log_ratio_learner,
    # P1 PR 3: the per-arm outcome-adaptive C-TMLE projection, points only.
    "projection_ctmle_oat": sweep.fit_projection_ctmle_oat,
    # P1 PR 3: the DR-TMLE projection, with an estimated and with a declared mechanism.
    "projection_drtmle": sweep.fit_projection_drtmle,
    "projection_drtmle_known": sweep.fit_projection_drtmle_known,
    # A declared mechanism read in the weighted sample (Fix-16): an estimated tilt, so each
    # plot answers as it does on an estimated-mechanism fit of the same kind.
    "point_tmle_known_sample": sweep.fit_tmle_known_sample_weights,
    "ltmle_known_sample": sweep.fit_ltmle_known_sample_weights,
    "ltmle_mtp_censored": _mtp_censored("ltmle"),
    "sdr_mtp_censored": _mtp_censored("sdr"),
    # X70 (d) and (c): the hazard working model and the hazard modified treatment policy.
    "hazard_msm": sweep.fit_hazard_msm,
    "hazard_mtp": sweep.fit_hazard_mtp,
    # X80: the hazard curve with a binding ratio_trim=, whose status supplies no inference.
    "hazard_ratio_trim": sweep.fit_hazard_ratio_trim,
    # X70 (b1): the hazard path on a held design with covariates after baseline.
    "hazard_time_varying": sweep.fit_hazard_time_varying,
    # X70 (b2): the same backward pass with a treatment at several nodes.
    "hazard_time_varying_multinode": sweep.fit_hazard_time_varying_multinode,
    # X70 (a): the hazard path with a treatment at several nodes and baseline covariates.
    "hazard_multinode": sweep.fit_hazard_multinode,
    # A fit that estimates no treatment mechanism: no plot may promise its weights.
    "sequential_gcomp": sweep.fit_gcomp,
    # The modified-treatment-policy fits of each shape on each density-ratio route.
    **mtp_route_kinds.FITS,
    # X75: data-tuned caps and fitted policies in each composition the row ships.
    **tuned_kinds.FITS,
    # X54 (c): the delete-one-cluster jackknife variance, which ships for LTMLE only (the
    # registered measurement refuses it for point TMLE). The interval plots read the jackknife
    # interval, and influence() says its curve is not the reported variance.
    "ltmle_jackknife": sweep.fit_ltmle_jackknife_cross_fitted,
    # A leave-one-cluster-out refit raises, so the jackknife reports no interval: the
    # interval plots read the withheld status, and influence() refuses.
    "ltmle_jackknife_withheld": sweep.fit_ltmle_jackknife_refit_withheld,
    # X123: engine options declared on a study's method object. Each result is the engine
    # route's result, so each plot draws or refuses as it does on the engine twin.
    "ltmle_bca_study": sweep.fit_study_ltmle_bca,
    "ltmle_policy_weighted_study": sweep.fit_study_ltmle_policy_weighted,
    "continuous_survival_settings_study": sweep.fit_study_continuous_survival_settings,
    "ipsi_bca_study": sweep.fit_study_ipsi_bca,
    # X54 B1: fits at their family's floor with mixed estimate statuses. The measured contrast
    # keeps the ordinary status and every other estimate shows its interval under
    # few_cluster_estimand_plugin; each plot draws or refuses as on an ordinary fit.
    "point_tmle_floor_mixed": sweep.fit_floor_mixed_tmle,
    "ltmle_floor_mixed": sweep.fit_floor_mixed_ltmle,
    # R1 (plan 6.3): riesz_tmle fits. weights() draws the representer stage by stage; a
    # direct fit has no propensity, so overlap() refuses it, and balance() reads the learned
    # representer at a point and refuses a regimen (R2). The bootstrap is refused (R-O1).
    "riesz_point_analytic": riesz_kinds.fit_analytic_ate,
    "riesz_point_direct": riesz_kinds.fit_direct_ate,
    "riesz_point_withheld": riesz_kinds.fit_direct_fixed_dictionary,
    "riesz_point_repeats": riesz_kinds.fit_direct_repeats,
    "riesz_mar_analytic": riesz_kinds.fit_analytic_mar,
    "riesz_mar_direct": riesz_kinds.fit_direct_mar,
    "riesz_mtp_analytic": riesz_kinds.fit_analytic_mtp,
    "riesz_mtp_direct": riesz_kinds.fit_direct_mtp,
    "riesz_regimen_analytic": riesz_kinds.fit_analytic_regimen,
    "riesz_regimen_direct": riesz_kinds.fit_direct_contrast,
    # X81 (a): a declared-mechanism AdaptiveIPTW fit over three cross-fitting draws. Each
    # estimate is the median of the draws; the other plots read draw 0's nuisances.
    "adaptive_iptw_repeats": sweep.fit_iptw_repeats_known,
}

#: Public result classes that are not fits of one estimand, with the plot or fit that covers
#: them. Every other public ``*Result`` class must be the type of a ``FAMILIES`` fit.
NOT_FITS = {
    "BenchmarkResult": "an omitted-variable benchmark; confounding() draws it",
    "BootstrapResult": "a fit's replicates; bootstrap() reads it through its fit",
    "CausalResult": "a protocol, not a class with instances",
    "RefutationResult": "a refutation report of a fit",
    "SimulatedConfoundingResult": "a simulated-confounding report; confounding() draws it",
    "StudyResult": "a simulation study; zipper() draws it",
    "ExposureRankingResult": (
        "one TMLEResult per candidate, each covered as a point fit; a keep_fits=False "
        "result keeps no fit to plot"
    ),
    "TMLEResultSet": "one TMLEResult per level, each covered as a point fit",
}

#: Each modified-treatment-policy shape's cells, the same on every density-ratio route.
_MTP_EXPECTED: dict[str, dict[str, str]] = {
    "shift": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "DataError: A is continuous, so there",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "DataError: A is continuous, so there",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "CapabilityError: no probability model with a",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    # The banded fit's outcome is binary, so its outcome model has a calibration plot.
    "band": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "DataError: A is continuous, so there",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "DataError: A is continuous, so there",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "atoms": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "DataError: A is continuous, so there",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "DataError: A is continuous, so there",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "CapabilityError: no probability model with a",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "panel": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws the probability of",
        "weights": "draws",
        "balance": "DataError: A1 is a continuous treatment,",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
}

#: The plots of a two-phase or case-control fit (X7), which the two design families share.
#: Both sweep fits pass explicit single-fit learners in every slot, the design learners
#: included, so no nuisance model holds learner risks.
_DESIGN_EXPECTED: dict[str, str] = {
    "forest": "draws",
    "curve": "draws",
    "influence": "draws",
    "overlap": "draws",
    "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
    "balance": "draws",
    "learners": "ValueError: no nuisance model here was",
    "calibration": "draws",
    "repeats": "ValueError: this fit has one cross-fitting",
    "bootstrap": "ValueError: this fit holds no bootstrap",
}

#: The X75 kinds: a point fit reads as the shift shape, and its response or intermediate
#: classifier has a calibration plot; a panel fit's linear learners report no probability, and
#: the repeated fit has a repeats plot.
_TUNED_PANEL = {
    **_MTP_EXPECTED["panel"],
    "calibration": "CapabilityError: no nuisance model here reports",
}
_TUNED_EXPECTED: dict[str, dict[str, str]] = {
    **dict.fromkeys(
        ("shift+tuned", "shift+tuned+strata", "shift+tuned+atoms", "shift+fitted"),
        _MTP_EXPECTED["shift"],
    ),
    **{
        key: {**_MTP_EXPECTED["shift"], "calibration": "draws"}
        for key in ("shift+tuned+missing", "cde+tuned")
    },
    **dict.fromkeys(
        ("ltmle_tuned_atoms", "ltmle_fitted", "ltmle_fold_average_stopping"), _TUNED_PANEL
    ),
    "ltmle_tuned_repeats": {**_TUNED_PANEL, "repeats": "draws"},
}

#: The outcomes of an ordinary point TMLE fit, shared by the families that plot as one.
_POINT_OUTCOMES: dict[str, str] = {
    "forest": "draws",
    "curve": "draws",
    "influence": "draws",
    "overlap": "draws",
    "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
    "balance": "draws",
    "learners": "ValueError: no nuisance model here was",
    "calibration": "draws",
    "repeats": "ValueError: this fit has one cross-fitting",
    "bootstrap": "ValueError: this fit holds no bootstrap",
}

#: The pinned outcome of each plot on each family: "draws", the roadmap id a refusal
#: names, or the refusal's class and first five words.
EXPECTED: dict[str, dict[str, str]] = {
    "riesz_point_analytic": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_point_direct": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "CapabilityError: a direct fit has no",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_point_withheld": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "ValueError: ate: this estimate's interval is",
        "overlap": "CapabilityError: a direct fit has no",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_point_repeats": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "CapabilityError: a direct fit has no",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "draws",
        "bootstrap": "R2",
    },
    "riesz_mar_analytic": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_mar_direct": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "CapabilityError: a direct fit has no",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_mtp_analytic": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "DataError: D is continuous, so there",
        "weights": "draws",
        "balance": "DataError: D is continuous, so there",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_mtp_direct": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "CapabilityError: a direct fit has no",
        "weights": "draws",
        "balance": "DataError: D is continuous, so there",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_regimen_analytic": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "riesz_regimen_direct": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "CapabilityError: a direct fit has no",
        "weights": "draws",
        "balance": "R2",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "R2",
    },
    "point_tmle_two_phase": _DESIGN_EXPECTED,
    "point_tmle_case_control": _DESIGN_EXPECTED,
    "point_tmle_floor_mixed": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    # X2: forest and curve draw the replicate interval; every other plot reads the nuisance
    # fits or the full-sample weights, so both routes draw or refuse as an ordinary point fit.
    "point_tmle_replicate": _POINT_OUTCOMES,
    "point_tmle_replicate_refit": _POINT_OUTCOMES,
    "ltmle_floor_mixed": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ltmle_jackknife": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ltmle_bca_study": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "draws",
    },
    "ltmle_policy_weighted_study": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws the probability of",
        "weights": "draws",
        "balance": "DataError: A1 is a continuous treatment,",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ipsi_bca_study": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws the probability of",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "draws",
    },
    "continuous_survival_settings_study": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "draws",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "draws",
    },
    "ltmle_jackknife_withheld": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "ValueError: ey_regimen[always]: this estimate's interval is",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ltmle_mtp_censored": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws the probability of",
        "weights": "draws",
        "balance": "DataError: A1 is a continuous treatment,",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "sdr_mtp_censored": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws the probability of",
        "weights": "draws",
        "balance": "DataError: A1 is a continuous treatment,",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "point_tmle_repeats": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "draws",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "point_tmle_bootstrap": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "draws",
    },
    "point_tmle_adaptive_nuisance": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "point_tmle_known_score": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ltmle_adaptive_nuisance": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ltmle_repeats": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "draws",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "time_to_event_ltmle": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "time_to_event_boundary_node": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "time_to_event_boundary_node_iterated": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "time_to_event_boundary_node_bootstrap": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "draws",
    },
    "time_to_event_ctmle": {
        "forest": "draws",
        "curve": "draws",
        "influence": "ValueError: risk_regimen[arm1 @ t=2]: this estimate's",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "draws",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "time_to_event_drtmle": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "draws",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "continuous_survival": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "draws",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "continuous_longitudinal": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        # The record keeps no per-row probabilities, so the overlap, weight and balance
        # views refuse; the learner selections draw, the visit intensity among them.
        "overlap": "CapabilityError: overlap() draws a point-treatment fit's",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "draws",
        "calibration": "ValueError: calibration() draws the point-treatment nuisance",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "continuous_survival_bootstrap": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "draws",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "draws",
    },
    "continuous_survival_restricted": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "draws",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "continuous_survival_restricted_study": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "draws",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ltmle_restricted": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "time_to_event_restricted_study": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "time_to_event_restricted_contrast_study": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "adaptive_tmle": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance: this report reads a",
        "learners": "CapabilityError: learners() reads a nuisance report's",
        "calibration": "CapabilityError: calibration() reads a nuisance report's",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "effect_curve": {
        "forest": "TypeError: forest() takes fitted results, result",
        "curve": "draws",
        "influence": "TypeError: influence() takes a ParameterEstimate or",
        "overlap": "CapabilityError: overlap() draws a point-treatment fit's",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "TypeError: bootstrap() takes a fitted result",
    },
    "effect_curve_continuous": {
        "forest": "TypeError: forest() takes fitted results, result",
        "curve": "draws",
        "influence": "TypeError: influence() takes a ParameterEstimate or",
        "overlap": "CapabilityError: overlap() draws a point-treatment fit's",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "TypeError: bootstrap() takes a fitted result",
    },
    "point_tmle_binary": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "point_tmle_withheld": {
        "forest": "draws",
        "curve": "draws",
        "influence": "ValueError: ate: this estimate's interval is",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "dose_response": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws a point-treatment fit's",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "dose_response_study": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws a point-treatment fit's",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "mediation_interventional": {
        "forest": "draws",
        "curve": "CapabilityError: curve() draws a mean outcome",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "structural_nested_mean": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "CapabilityError: diagnostic 'nuisance_models' is unavailable: a",
        "calibration": "CapabilityError: diagnostic 'nuisance_models' is unavailable: a",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "blip_projection": {
        "forest": "draws",
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws the predicted probability",
        "weights": "CapabilityError: weights() draws each time point's",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "CapabilityError: learners() draws the nuisance learner",
        "calibration": "CapabilityError: calibration() draws the nuisance model",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_missing_treatment": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_strata": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_strata_log_ratio": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_repeats": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "draws",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_bootstrap": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "draws",
    },
    "learned_rule_contrast_study": {
        # The estimates, each curve and the overlap of the density array draw.
        "forest": "draws",
        # A learned-rule axis is neither per-level means nor a policy family.
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        # A point-treatment fit has no cumulative weights.
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        # Balance reads an arm estimand, and a learned-rule fit reports none.
        "balance": "CapabilityError: the fit reports no estimand",
        # The explicit learners record no learner library.
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        # repeats=1 and no bootstrap.
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "learned_rule_natural_course": {
        # The estimates and curves draw; the overlap reads the density array, which holds
        # the learned column alone, since the natural course has no density.
        "forest": "draws",
        # A learned-rule axis is neither per-level means nor a policy family.
        "curve": "TypeError: curve() draws a longitudinal fit,",
        "influence": "draws",
        "overlap": "draws",
        # A point-treatment fit has no cumulative weights.
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        # Balance reads an arm estimand, and a learned-rule fit reports none.
        "balance": "CapabilityError: the fit reports no estimand",
        # The explicit learners record no learner library.
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        # repeats=1 and no bootstrap.
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "learned_rule_ep_sieve": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "learned_rule_ep_learner": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_intermediate": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_intermediate_log_ratio": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    # The interval is withheld (generated_design_plugin): forest and curve draw the points,
    # and influence names the withheld interval.
    "projection_ctmle_oat": {
        "forest": "draws",
        "curve": "draws",
        "influence": "ValueError: cate_projection[(intercept)]: this estimate's interval is",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    # The estimated mechanism withholds the interval (reduced_regression_plugin), and the
    # declared one keeps it.
    "projection_drtmle": {
        "forest": "draws",
        "curve": "draws",
        "influence": "ValueError: cate_projection[(intercept)]: this estimate's interval is",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "projection_drtmle_known": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: the fit reports no estimand",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ep_curve_log_ratio_learner": {
        "forest": "TypeError: forest() takes fitted results, result",
        "curve": "draws",
        "influence": "TypeError: influence() takes a ParameterEstimate or",
        "overlap": "CapabilityError: overlap() draws a point-treatment fit's",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "CapabilityError: repeats() draws the estimate of",
        "bootstrap": "TypeError: bootstrap() takes a fitted result",
    },
    "point_tmle_known_sample": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "ltmle_known_sample": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    # The coefficients have no horizon, so the curve refuses and forest draws them.
    "hazard_msm": {
        "forest": "draws",
        "curve": "CapabilityError: this fit reports the coefficients",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "hazard_mtp": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    # The points draw; influence() refuses, because the trimmed status withholds the interval.
    "hazard_ratio_trim": {
        "forest": "draws",
        "curve": "draws",
        "influence": "ValueError: ate_regimen[a1 vs a0 @ t=1]:",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "hazard_time_varying": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "hazard_time_varying_multinode": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        # The known policy at both nodes is a ratio of probabilities, not one probability.
        "overlap": "CapabilityError: overlap() draws the probability of",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "hazard_multinode": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "draws",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "sequential_gcomp": {
        "forest": "draws",
        "curve": "CapabilityError: this fit has one end-of-study",
        "influence": "draws",
        "overlap": "CapabilityError: overlap() draws a point-treatment fit's",
        "weights": "CapabilityError: a g-computation or parametric g-formula",
        "balance": "CapabilityError: covariate_balance weighs the covariates by",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "ValueError: this fit has one cross-fitting",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    "adaptive_iptw_repeats": {
        "forest": "draws",
        "curve": "draws",
        "influence": "draws",
        "overlap": "draws",
        "weights": "CapabilityError: weights() draws the cumulative inverse-probability",
        "balance": "draws",
        "learners": "ValueError: no nuisance model here was",
        "calibration": "draws",
        "repeats": "draws",
        "bootstrap": "ValueError: this fit holds no bootstrap",
    },
    **{name: _MTP_EXPECTED[name.split("/")[1]] for name in mtp_route_kinds.FITS},
    **{name: _TUNED_EXPECTED[name] for name in tuned_kinds.FITS},
}


@pytest.fixture(scope="module")
def fits() -> dict[str, Any]:
    cache: dict[str, Any] = {}

    def get(family: str) -> Any:
        if family not in cache:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cache[family] = FAMILIES[family]()
        return cache[family]

    return get  # type: ignore[return-value]


def _raised_by_cleverly(error: BaseException) -> bool:
    """Whether a ``raise`` statement in ``cleverly``'s own source raised the error."""
    frame = traceback.extract_tb(error.__traceback__)[-1]
    in_package = "/src/cleverly/" in frame.filename.replace("\\", "/")
    line = linecache.getline(frame.filename, frame.lineno or 0).strip()
    return in_package and line.startswith("raise")


def outcome(plot: str, result: Any, **options: Any) -> str:
    """``"draws"``, the roadmap id a refusal names, or the refusal's class and first words.

    An exception that a ``raise`` statement of ``cleverly`` did not raise, or that is not a
    ``ValueError`` or ``TypeError`` (``CapabilityError`` is one), is a crash and propagates.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig = getattr(plotting, plot)(result, **options)
    except (ValueError, TypeError) as error:
        if not _raised_by_cleverly(error):
            raise
        if isinstance(error, CapabilityError) and error.refusal.roadmap:
            return str(error.refusal.roadmap)
        return f"{type(error).__name__}: " + " ".join(str(error).split()[:5])
    assert isinstance(fig, Figure)
    assert_short_title(fig)
    plt.close(fig)
    return "draws"


@_SHARED
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("plot", PLOTS)
def test_each_plot_draws_or_refuses_each_family(fits: Any, family: str, plot: str) -> None:
    assert outcome(plot, fits(family)) == EXPECTED[family][plot]


#: Each display limit, the call that sets it small, and the note a limit that reduces adds.
#: A limit changes only what is drawn: the figure's numbers and refusals stay as they are.
LIMITED: dict[str, tuple[dict[str, Any], str]] = {
    "influence": ({"max_points": 16}, "Line drawn through"),
    "curve": ({"max_rug_points": 3}, "Rug: at most 3"),
    "balance": ({"max_covariates": 1, "page": 1}, "Page 1 of"),
}


def _drawn_arrays(fig: Figure) -> list[Any]:
    """Every line's and collection's drawn coordinates, panel by panel."""
    arrays: list[Any] = []
    for axis in fig.axes:
        arrays.extend(np.asarray(line.get_xydata()).tolist() for line in axis.lines)
        for item in axis.collections:
            segments = getattr(item, "get_segments", None)
            drawn = segments() if segments is not None else item.get_offsets()
            arrays.append([np.asarray(piece).tolist() for piece in drawn])
        arrays.append([label.get_text() for label in axis.get_yticklabels()])
    return arrays


def _limited_count(plot: str, fig: Figure) -> list[int]:
    """What each display limit bounds, per panel: line points, rug ticks or covariate rows."""
    counts = []
    for axis in fig.axes:
        if plot == "influence":
            counts.extend(
                len(line.get_xdata())
                for line in axis.lines
                if line.get_gid() == "cleverly-influence-curve"
            )
        elif plot == "curve":
            counts.extend(
                len(item.get_segments())
                for item in axis.collections
                if item.get_gid() == "cleverly-rug"
            )
        elif any(item.get_gid() == "cleverly-balance-after" for item in axis.collections):
            counts.append(len([t for t in axis.get_yticklabels() if t.get_text()]))
    return counts


def _quiet_plot(plot: str, result: Any, **options: Any) -> Figure:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(plotting, plot)(result, **options)


@_SHARED
@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("plot", list(LIMITED))
def test_a_display_limit_bounds_the_drawing_and_nothing_else(
    fits: Any, family: str, plot: str
) -> None:
    """Where the plot refuses, the limited call refuses alike; where it draws, the limit holds.

    A limit that reduces leaves at most its count drawn and says so in the notes. Where it
    has nothing to reduce (a ``curve`` view with no rug, a short influence line), the figure
    is the plain one, so a limit that is ignored, or that changes another figure, fails.
    """
    options, note = LIMITED[plot]
    result = fits(family)
    plain = EXPECTED[family][plot]
    assert outcome(plot, result, **options) == plain
    if plain != "draws":
        return
    bound = next(iter(value for key, value in options.items() if key != "page"))
    before = _quiet_plot(plot, result)
    after = _quiet_plot(plot, result, **options)
    reduces = any(count > bound for count in _limited_count(plot, before))
    if plot == "balance" or reduces:
        assert all(count <= bound for count in _limited_count(plot, after))
        assert any(line.startswith(note) for line in plotting.notes(after)), plotting.notes(after)
    else:
        assert _drawn_arrays(after) == _drawn_arrays(before)
        assert plotting.notes(after) == plotting.notes(before)
    plt.close(before)
    plt.close(after)


def test_every_public_plot_is_in_the_matrix() -> None:
    assert set(plotting.__all__) == set(PLOTS) | set(OTHER_INPUTS)


def test_every_family_pins_every_plot() -> None:
    assert set(EXPECTED) == set(FAMILIES)
    for family, cells in EXPECTED.items():
        assert set(cells) == set(PLOTS), family


def test_a_crash_is_not_a_refusal() -> None:
    """Mutation control: an exception no ``raise`` of cleverly made propagates."""

    class Broken:
        estimates: dict[str, Any] = {"psi": 0.0}  # noqa: RUF012
        repeats = (object(), object())

    with pytest.raises(AttributeError):
        outcome("repeats", Broken())


@_SHARED
@pytest.mark.parametrize(
    "crash",
    [lambda: tuple(None), lambda: float("not a number")],  # type: ignore[arg-type]
    ids=["TypeError", "ValueError"],
)
def test_a_builtin_error_inside_a_plot_is_a_crash(
    fits: Any, monkeypatch: pytest.MonkeyPatch, crash: Callable[[], Any]
) -> None:
    """Mutation control: a built-in TypeError or ValueError from inside a plot fails the cell."""
    from cleverly.plotting import _diagnostics

    def broken(result: Any, name: str | None) -> Any:
        return crash()

    monkeypatch.setattr(_diagnostics, "_estimate_of", broken)
    with pytest.raises((TypeError, ValueError)):
        outcome("repeats", fits("point_tmle_repeats"))


def _public_result_classes() -> dict[str, type]:
    found: dict[str, type] = {}
    for module in pkgutil.walk_packages(cleverly.__path__, "cleverly."):
        if any(part.startswith("_") for part in module.name.split(".")[1:]):
            continue
        loaded = importlib.import_module(module.name)
        for name in getattr(loaded, "__all__", ()):
            value = getattr(loaded, name, None)
            if inspect.isclass(value) and name.endswith(("Result", "ResultSet")):
                found[name] = value
    return found


@_SHARED
def test_every_public_result_class_has_a_family_or_a_reason(fits: Any) -> None:
    covered = {type(fits(family)).__name__ for family in FAMILIES}
    shipped = set(_public_result_classes())
    assert shipped - covered - set(NOT_FITS) == set()
    assert set(NOT_FITS) <= shipped, "a NOT_FITS entry names no shipped class"
    assert not covered & set(NOT_FITS)


def _assert_overlap_refuses_with_the_report(result: Any) -> None:
    """Where ``positivity_report`` refuses a point fit, ``overlap`` refuses with its words.

    ``overlap`` runs the report's refusals without building the report, so a refusal that only
    one of the two lost shows here. ``test_overlap_raises_the_support_reports_refusal`` catches
    one that both lost.
    """
    if not isinstance(result, TMLEResult):
        return
    try:
        positivity_report(result)
    except (ValueError, TypeError) as refused:
        with pytest.raises(type(refused)) as raised:
            plotting.overlap(result)
        assert str(raised.value) == str(refused)


def test_an_overlap_that_loses_a_refusal_of_the_report_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation control: an ``overlap`` that skips the report's check draws a dose."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sweep.fit_shift()
    _assert_overlap_refuses_with_the_report(result)
    monkeypatch.setattr(plotting, "overlap", lambda fitted: None)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        _assert_overlap_refuses_with_the_report(result)


@pytest.mark.parametrize("kind", list(sweep.KINDS))
def test_no_plot_crashes_on_a_capability_sweep_kind(kind: str) -> None:
    """Every fit kind of the capability sweep: each plot draws or refuses, never crashes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sweep.KINDS[kind].build()
        _assert_overlap_refuses_with_the_report(result)
    for plot in PLOTS:
        outcome(plot, result)


#: The capability-sweep kinds whose E-value row must run.
_EVALUE_KINDS = [kind for kind in sweep.KINDS if "evalue" in sweep.KINDS[kind].must_run]


def _assert_evalue_figure(value: Any) -> None:
    from cleverly.plotting._evalue import GID_EVALUE_LIMIT

    fig = plotting.confounding(value)
    assert isinstance(fig, Figure)
    drawn = any(line.get_gid() == GID_EVALUE_LIMIT for line in fig.axes[0].lines)
    assert drawn is (value.limit > 1.0), "a limit curve is drawn when the limit E-value exceeds 1"
    plt.close(fig)


@pytest.mark.parametrize("kind", _EVALUE_KINDS)
def test_the_evalue_figure_draws_on_every_kind_that_reports_one(kind: str) -> None:
    """Every kind whose E-value row runs: its E-value draws, or a run redirects to a candidate."""
    from cleverly.assessment import CandidateReports
    from cleverly.exceptions import RefusalReason

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sweep.KINDS[kind].build()
        arguments = sweep.sweep_arguments(result, sweep.KINDS[kind].arguments)
        value = result.sensitivity.evalue(**arguments.get("evalue", {}))
        if isinstance(value, CandidateReports):
            assert kind.startswith("exposure_ranking")
            with pytest.raises(CapabilityError) as caught:
                plotting.confounding(value)
            assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION
            assert "confounding(reports[candidate])" in caught.value.refusal.alternative
            for candidate in value:
                _assert_evalue_figure(value[candidate])
        else:
            from cleverly.sensitivity import EValue

            assert isinstance(value, EValue)
            if kind == "constant_fold":
                # Nonzero witness: a real fit whose interval reaches the null draws no limit.
                assert value.limit == 1.0
            if kind == "drtmle+constant_pair":
                # The linear-remainder sentence the short summary omits reaches the notes.
                fig = plotting.confounding(value)
                assert any("linear in the mechanism error" in line for line in plotting.notes(fig))
                plt.close(fig)
            _assert_evalue_figure(value)


def test_the_evalue_kinds_reach_a_limit_at_the_null_and_a_run() -> None:
    """The sweep keeps a kind whose limit E-value is 1 and an exposure-ranking run."""
    assert {"constant_fold", "exposure_ranking"} <= set(_EVALUE_KINDS)


@pytest.mark.parametrize("kind", ["exposure_ranking", "exposure_ranking_no_fits"])
@pytest.mark.parametrize("plot", ["calibration", "learners"])
def test_an_exposure_ranking_run_redirects_its_nuisance_plots(kind: str, plot: str) -> None:
    """X104: ``result.diagnostics`` now exists on a run, and these plots would read it.

    Each candidate is a point fit, so the plot refuses the run with a redirect to one
    candidate's fit rather than drawing a report of several fits. A run that kept no fits has
    no candidate fit to plot, so it raises the keep-fits record instead.
    """
    from cleverly.exceptions import RefusalReason
    from cleverly.exposure_ranking import KEEP_FITS_REFUSAL

    result = sweep.KINDS[kind].build()
    with pytest.raises(CapabilityError) as caught:
        getattr(plotting, plot)(result)
    assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION
    if kind == "exposure_ranking_no_fits":
        assert caught.value.refusal == KEEP_FITS_REFUSAL
    else:
        assert "result.fits[candidate]" in caught.value.refusal.alternative
    if kind == "exposure_ranking":
        with pytest.raises(CapabilityError) as caught:
            getattr(plotting, plot)(result.diagnostics.nuisance_models())
        assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION


def test_the_module_table_lists_every_plot() -> None:
    listed = set(re.findall(r"^:func:`(\w+)`", plotting.__doc__ or "", flags=re.M))
    assert listed == set(PLOTS) | {"sensitivity", "confounding", "targeting", "zipper"}


@_SHARED
def test_repeats_draws_each_longitudinal_draw(fits: Any) -> None:
    result = fits("ltmle_repeats")
    name = next(iter(result.estimates))
    wanted = [float(draw.estimates[name].psi) for draw in result.repeats]
    # The draws differ, so a reader that repeats one draw cannot pass.
    assert len(set(wanted)) == len(wanted)
    fig = plotting.repeats(result, name=name)
    drawn = [line for line in fig.axes[0].get_lines() if line.get_marker() == "o"]
    assert np.asarray(drawn[0].get_xdata(), dtype=float).tolist() == pytest.approx(wanted)
    # The reported estimate of a repeated fit is the median of its draws, drawn as a line.
    reported = float(result.estimates[name].psi)
    assert reported == pytest.approx(float(np.median(wanted)))
    flat = [
        float(np.asarray(line.get_xdata(), dtype=float)[0])
        for line in fig.axes[0].get_lines()
        if np.ptp(np.asarray(line.get_xdata(), dtype=float)) == 0
    ]
    assert any(value == pytest.approx(reported) for value in flat)
    plt.close(fig)


@_SHARED
def test_repeats_draws_each_adaptive_iptw_draw(fits: Any) -> None:
    """X81 (a): one point per draw and the median line, on the median's own scale."""
    result = fits("adaptive_iptw_repeats")
    for name in ("ate", "ey1"):
        wanted = [float(draw.psi[name]) for draw in result.repeats]
        # The draws differ, so a reader that repeats one draw cannot pass.
        assert len(set(wanted)) == len(wanted) == 3
        fig = plotting.repeats(result, name=name)
        drawn = [line for line in fig.axes[0].get_lines() if line.get_marker() == "o"]
        assert np.asarray(drawn[0].get_xdata(), dtype=float).tolist() == pytest.approx(wanted)
        reported = float(result.estimates[name].psi)
        assert reported == float(np.median(wanted))
        flat = [
            float(np.asarray(line.get_xdata(), dtype=float)[0])
            for line in fig.axes[0].get_lines()
            if np.ptp(np.asarray(line.get_xdata(), dtype=float)) == 0
        ]
        assert any(value == pytest.approx(reported) for value in flat)
        plt.close(fig)


@_SHARED
def test_calibration_draws_a_continuous_survival_fits_censored_pit(fits: Any) -> None:
    """One PIT panel per fitted curve, each with its test (or why it is withheld) above."""
    fig = plotting.calibration(fits("continuous_survival"))
    titles = [axis.get_title(loc="left") for axis in fig.axes]
    assert titles == ["All-cause survival curve", "Censoring curve"]
    subtitle = [t.get_text() for t in fig.findobj(Text) if t.get_gid() == _core.GID_SUBTITLE]
    assert subtitle[0].startswith("All-cause survival curve: ")
    assert "; Censoring curve: " in subtitle[0]
    plt.close(fig)


@_SHARED
def test_the_interval_families_carry_their_intervals(fits: Any) -> None:
    """Nonzero witnesses that the Fix-3 PR 3 families hold the intervals they stand for."""
    binary = fits("point_tmle_binary")
    assert binary["ate"].interval_scale == "mover"
    assert binary["ey1"].interval_scale == "range_logit"
    withheld = fits("point_tmle_withheld")
    assert withheld["ate"].inference == "constant_arm_cell_plugin"
    assert not withheld["ate"].supplies_inference
    curve = fits("effect_curve_continuous")
    assert curve.model.skew_widened()
    table = curve.predict({"W": np.linspace(-1.0, 1.0, 5)}, interval=True)
    estimate = np.asarray(table["estimate"], dtype=float)
    below = estimate - np.asarray(table["ci_lower"], dtype=float)
    above = np.asarray(table["ci_upper"], dtype=float) - estimate
    assert np.max(np.abs(above - below)) > 1e-3 * float(np.max(above + below))


@_SHARED
def test_the_curve_draws_a_supplemented_interval_and_names_the_band_gap(fits: Any) -> None:
    """A boundary-node estimate: the curve draws its own interval and says the band skips it."""
    result = fits("time_to_event_boundary_node")
    name = "risk_regimen[arm1 @ t=2]"
    estimate = result.estimates[name]
    assert estimate.node is not None
    # The supplement widens the interval past the curve's own, so a plot that redrew the
    # interval from the influence curve alone would miss these limits.
    assert estimate.variance > float(np.var(estimate.influence_curve)) / estimate.n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = plotting.curve(result)
    drawn = [
        vertex
        for collection in fig.axes[0].collections
        if collection.get_gid() == "cleverly-interval"
        for path in collection.get_paths()
        for vertex in path.vertices
        if 2.0 <= vertex[0] < 3.0
    ]
    heights = {round(float(y), 9) for _, y in drawn}
    low, high = estimate.ci
    assert round(float(low), 9) in heights
    assert round(float(high), 9) in heights
    gap = [note for note in plotting.notes(fig) if "boundary-node variance" in note]
    assert len(gap) == 1
    assert name in gap[0]
    assert "risk_regimen[arm1 @ t=1]" not in gap[0]
    plt.close(fig)


@_SHARED
def test_a_trimmed_hazard_curve_draws_its_points_and_refuses_its_interval(fits: Any) -> None:
    """X80: the trimmed status withholds every interval, so the plots draw points only."""
    result = fits("hazard_ratio_trim")
    assert result.inference_status == "trimmed_ratio_plugin"
    assert all(not e.supplies_inference for e in result.estimates.values())
    assert outcome("forest", result) == "draws"
    assert outcome("curve", result) == "draws"
    with (
        pytest.raises(
            ValueError,
            match=r"Trimming the density ratios \(ratio_trim=\) leaves a bias of the size of the "
            r"error of the outcome regressions, or of the hazard models on a hazard fit",
        ),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        plotting.influence(result)
    with pytest.raises(ValueError, match="this fit holds no multiplier band"):
        plotting.curve(result, band="multiplier")


@_SHARED
def test_a_hazard_working_model_draws_its_coefficients_not_curves(fits: Any) -> None:
    """X70 (d): the plot of a hazard MSM fit is the forest of its terms, never a curve."""
    result = fits("hazard_msm")
    with pytest.raises(CapabilityError, match="coefficients of a working model"):
        plotting.curve(result)
    fig = result.plot()
    labels = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    assert len(fig.axes) == 1
    assert sorted(labels) == sorted(result.estimates)
    plt.close(fig)


@_SHARED
def test_influence_says_the_curve_is_not_a_supplemented_variance(fits: Any) -> None:
    result = fits("time_to_event_boundary_node")
    phrase = "so this curve is not the reported variance"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        supplemented = plotting.influence(result, name="risk_regimen[arm1 @ t=2]")
        plain = plotting.influence(result, name="risk_regimen[arm1 @ t=1]")
    assert any(
        "node with no event" in note and phrase in note for note in plotting.notes(supplemented)
    )
    assert not any(phrase in note for note in plotting.notes(plain))
    plt.close(supplemented)
    plt.close(plain)


@_SHARED
@pytest.mark.parametrize("family", ["ltmle_jackknife"])
def test_influence_says_the_curve_is_not_the_jackknife_variance(fits: Any, family: str) -> None:
    result = fits(family)
    estimates = getattr(result, "estimates", result)
    name = next(iter(estimates))
    assert estimates[name].variance_source == "jackknife"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        figure = plotting.influence(result, name=name)
    assert any(
        "delete-one-cluster jackknife" in note and "not the reported variance" in note
        for note in plotting.notes(figure)
    )
    plt.close(figure)


@_SHARED
@pytest.mark.parametrize(
    ("family", "reason"),
    [
        ("continuous_survival", "the switched variance"),
        ("point_tmle_replicate", "the variance across its replicate weights"),
        ("ltmle_policy_weighted_study", "the policy-weighted variance"),
        ("adaptive_tmle", "the mean of its validation folds' variances"),
    ],
)
def test_influence_names_a_reported_variance_that_is_not_the_curves(
    fits: Any, family: str, reason: str
) -> None:
    """X181-F1: the four rules whose reported variance is not the stored curve's."""
    from cleverly.inference.cluster import influence_variance

    result = fits(family)
    estimates = getattr(result, "estimates", result)
    phrase = "so this curve is not the reported variance"
    seen = []
    for name in estimates:
        estimate = estimates[name]
        if not estimate.supplies_inference:
            continue
        cluster = None if estimate.n_clusters == estimate.n else result.data.cluster
        gap = not np.isclose(
            influence_variance(estimate.influence_curve, cluster), estimate.variance, rtol=1e-6
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            figure = plotting.influence(result, name=name)
        said = [note for note in plotting.notes(figure) if phrase in note]
        plt.close(figure)
        # exactly the estimates with a gap carry the note, each naming its rule
        assert bool(said) == gap, (name, said)
        if gap:
            assert reason in said[0]
            seen.append(name)
    assert seen  # the family has at least one estimate whose variance is not the curve's


@_SHARED
def test_the_bootstrap_of_a_supplemented_estimate_draws_as_a_named_diagnostic(fits: Any) -> None:
    """A row resample keeps the flagged node's one value: the plot and the band say so."""
    result = fits("time_to_event_boundary_node_bootstrap")
    reason = "every resample of rows keeps the flagged node's one value"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        supplemented = plotting.bootstrap(result, name="risk_regimen[arm1 @ t=2]")
        plain = plotting.bootstrap(result, name="risk_regimen[arm1 @ t=1]")
        curve = plotting.curve(result, band="bootstrap")
    assert any(reason in note for note in plotting.notes(supplemented))
    assert not any(reason in note for note in plotting.notes(plain))
    assert "risk_regimen[arm1 @ t=2]" not in result.bootstrap_band.bands
    assert any(
        "nor a row resample carries" in note and "risk_regimen[arm1 @ t=2]" in note
        for note in plotting.notes(curve)
    )
    for fig in (supplemented, plain, curve):
        plt.close(fig)


@_SHARED
def test_a_hazard_policy_names_its_shifted_weights(fits: Any) -> None:
    """X70 (c): the later nodes of a held policy are drawn as held, under the policy's note."""
    from cleverly.longitudinal import node_weights

    result = fits("hazard_mtp")
    kinds = node_weights(result, regimen="up", horizon=4).node_kinds
    assert kinds == ("mtp", "held", "held", "held")
    fig = plotting.weights(result, regimens=["up"])
    text = " ".join(plotting.notes(fig))
    assert "modified treatment policy" in text
    assert "held" not in text
    plt.close(fig)


@_SHARED
def test_a_static_arm_of_a_multinode_hazard_fit_draws_its_overlap(fits: Any) -> None:
    """X70 (b2): overlap of every regimen refuses on the known policy, so one static arm is
    drawn on its own, by the same path as the held designs."""
    result = fits("hazard_time_varying_multinode")
    fig = plotting.overlap(result, regimen="a1")
    assert fig.axes
    plt.close(fig)


def test_a_held_rule_is_capped_at_its_last_node() -> None:
    """A one-node known rule on a held design: later nodes are held, and the limit caps them.

    A held node repeats the baseline decision and adds no treatment factor, so the weight at
    the last node is still the data's weight over the bounded cumulative probability.
    """
    from cleverly.longitudinal import DynamicRegimen, node_weights
    from cleverly.plotting._weights import _capped

    frame, _ = make_point_survival(n=600, seed=3, n_times=4)
    rule = DynamicRegimen(
        "rule", (lambda h: np.asarray(h["W1"] > 0, dtype=int),), rule_kind="known"
    )
    study = CausalStudy(
        frame,
        design=TimeToEvent(time="time", event="event", treatment="A", baseline=["W1", "W2"]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = study.identify(
            RegimeContrast(regimens={"rule": rule, "a0": 0}, reference="a0")
        ).estimate(
            outcome_learner=LogisticRegression(max_iter=1000, random_state=0),
            treatment_learner=LogisticRegression(max_iter=1000, random_state=0),
            censoring_learner=LogisticRegression(max_iter=1000, random_state=0),
            survival_model="hazard",
            targeting="one_step",
            random_state=5,
            simultaneous=False,
            **sweep.IN_SAMPLE,
        )
    kinds = node_weights(result, regimen="rule", horizon=4).node_kinds
    assert kinds == ("rule", "held", "held", "held")
    assert _capped(kinds, len(kinds) - 1)
    # A static arm reports label at every node.
    assert node_weights(result, regimen="a0", horizon=4).node_kinds == ("label",) * 4
    fig = plotting.weights(result, regimens=["rule"])
    assert "held" not in " ".join(plotting.notes(fig))
    plt.close(fig)


@pytest.mark.parametrize("route", ["point", "mediation", "trial"])
def test_a_constant_cost_leaves_points_in_the_forest(route: str) -> None:
    from tests.unit.test_constant_arm_any_outcome import frame, held, mediation, point, trial

    data = frame(5.0)
    if route == "trial":
        result = trial(data.assign(S=data.V))
    elif route == "mediation":
        result = mediation(data)
    else:
        result = point(data)
    assert held(result)
    assert outcome("forest", result) == "draws"
    assert result.summary() is not None
    assert len(result.to_frame()) >= len(held(result))


def test_a_constant_treatment_level_keeps_the_forest_point() -> None:
    from tests.unit.test_constant_level import fit, held, panel

    result = fit(panel())
    assert held(result) == {"ey_regimen[r]", "ate_regimen[never vs r]"}
    assert outcome("forest", result) == "draws"
    assert result.summary() is not None
    assert len(result.to_frame()) == len(result.estimates)


@pytest.mark.parametrize("declared", [True, False])
def test_flexible_drtmle_displays_the_fitted_curve_and_limits(declared):
    from tests.unit.test_drtmle_flexible import data, estimator

    result = estimator(estimands=("ate",)).fit(data(declared)).single()
    estimate = result.estimates["ate"]
    assert estimate.support.label == ("supported" if declared else "experimental")
    assert estimate.interval_scale == "mover"
    fig = plotting.influence(result, name="ate")
    curve = next(line for line in fig.axes[0].lines if line.get_gid() == "cleverly-influence-curve")
    values = estimate.influence_curve
    squares = np.sort((values - values.mean()) ** 2)[::-1]
    np.testing.assert_allclose(
        curve.get_ydata(), np.r_[0, np.cumsum(squares) / squares.sum()], atol=1e-12, rtol=1e-10
    )
    plt.close(fig)
    fig = plotting.forest(result)
    limits = next(c for c in fig.axes[0].collections if c.get_gid() == "cleverly-interval")
    np.testing.assert_array_equal(limits.get_segments()[0][:, 0], estimate.ci)
    plt.close(fig)
    assert not sweep.sweep(result)
