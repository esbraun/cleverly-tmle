r"""Longitudinal TMLE: the mean outcome under a treatment regimen.

:class:`LTMLE` estimates :math:`E[Y_{\bar a}]` -- what the mean outcome would have been
had every unit followed the plan :math:`\bar a = (a_1, \ldots, a_T)` and stayed under
observation -- for each regimen the caller declares, plus the contrast of each against a
reference.  The estimator is the sequential-regression TMLE of van der Laan & Gruber
(2012); :mod:`cleverly.longitudinal.sequential` states the recursion, the submodel and
the influence function it solves.

What this buys over the point-treatment estimator is the whole reason the module exists:
a covariate measured between the two treatment decisions is a *confounder of the second
and a consequence of the first*, and no single adjustment set handles both roles.
Conditioning on it blocks the effect of :math:`A_1` that runs through it; leaving it out
confounds :math:`A_2`.  The sequential regression conditions on it at the node where it
is a confounder and integrates it out at the node where it is a mediator, which is what
the recursion is for.

The identification assumptions are the sequential versions of the familiar three, and
they are strictly stronger than at one time point:

* **sequential exchangeability** -- at every node, treatment is independent of the
  counterfactual outcome given the recorded history to that point.  Censoring is
  assumed non-informative on the same terms;
* **sequential positivity** -- every unit has a positive probability of the regimen's
  arm at every node given its history, and of remaining under observation.  The clever
  covariate divides by a *product* of :math:`2T` probabilities, so this is the
  assumption that bites first: :meth:`LongitudinalResult.diagnostics` reports the
  cumulative weight it produced;
* **consistency**, and no interference.

With a **survival** outcome -- one absorbing event indicator per node, declared by passing
``outcome=[...]`` rather than a single name -- the parameter is instead the cumulative
risk curve :math:`F_{\bar a}(t) = P(\text{event by } t)` at every horizon, reported with
the joint influence-curve matrix that makes a simultaneous band over the curve the natural
object.  It is the same recursion and the same clever covariate; what moves is which rows
each node's regression is fitted on.

``weights=`` names a column of observation weights and means what it means on a
point-treatment fit: the parameter is the declared one in the tilted population
:math:`dP_w = w\,dP/E[w]`, every node's nuisance is fitted by weighted loss, every node's
score equation is weighted, and the reported curve is :math:`(w/E[w])\,D^*(P_w)`.  See
:mod:`cleverly.data.weighting` for the statement and its limits, and
:mod:`cleverly.longitudinal.sequential` for what a weight is *not* -- a factor in the
clever covariate.

What is refused rather than approximated is listed in
``docs/technical-reference/longitudinal-tmle.md``, under *Variations*; the short version is
that this estimator answers for a regimen -- static or dynamic -- over a binary or categorical
treatment at every node, for one end-of-study outcome or one absorbing event per cause, with
monotone censoring.  Every point-treatment keyword it does not take is accepted and
rejected with what the derivation would need, rather than arriving as an ``unexpected
keyword argument``; :data:`_REFUSED` is that table.

``msm=`` declares a **working model over the regimens** and makes the report its
coefficients rather than a mean per plan -- the answer to the :math:`2^T` problem, and
what the applied literature reports for a grid of dynamic rules.  It is a projection and
not an assumption; :mod:`cleverly.longitudinal.msm` states it, and says why its
fluctuation is pooled across the regimens where the point-treatment one is not.
"""

from __future__ import annotations

import copy
import functools
import math
import numbers
import warnings
from abc import ABCMeta, abstractmethod
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, fields, is_dataclass, replace
from decimal import ROUND_FLOOR, Decimal
from itertools import pairwise
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    NoReturn,
    TypeAlias,
    cast,
    overload,
)

import numpy as np
from sklearn.base import clone

from .. import _cautions as ca
from .._assessment_cache import AssessmentCache, result_cache_token
from .._cautions import REFIT, _Reading, variance_refit
from .._cost_check import cost_checked, fit_threads, in_fit, nested
from .._design_width import G14Scope, RegressionWidth, longitudinal_advice, node_columns
from .._inference_status import (
    ADAPTIVE_BASELINE_STATUS,
    BOUNDARY_NODE_OUT_OF_REACH,
    CONSTANT_NODE_STATUS,
    DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
    KIND_RANGES,
    PARAMETER_STATUSES,
    SEPARATED_SCORE_STATUS,
    SPARSE_ARM_STATUS,
    TRIMMED_RATIO_STATUS,
    TRUNCATED_CUMULATIVE_STATUS,
    UNSEEN_HISTORY_STATUS,
    InferenceStatus,
    cluster_interval_floor,
    display_status,
    estimand_interval_floor,
    is_labelled,
    longitudinal_floor_family,
    precedent_status,
    status_record,
    supplies_inference,
)
from .._interval import IntervalCheckMixin
from .._planned_fits import (
    Count,
    FitCounter,
    PlanBuilder,
    PlannedFits,
    count_learner,
    history_shapes,
)
from .._ratio_route import (
    REQUESTED,
    RatioRoute,
    check_ratio,
    refuse_classifier_settings,
    resolve_ratio,
    warn_isolated_clusters,
)
from .._summary._learners import learner_name
from .._support import (
    UNCLASSIFIED,
    Classification,
    Kind,
    Support,
    SupportKey,
    Target,
    TargetInterval,
    TargetStatistic,
    band_shape,
    band_support,
    classify_longitudinal_fit,
    declares_targets,
    experimental_for,
    few_event_reason,
    floor_reason,
    for_estimate,
    kept_conditions,
    longitudinal_bound_reason,
    longitudinal_score_reason,
    qualify_target,
    record_fit,
    regimen_kinds,
    regimen_tilt_measures,
    replay_support,
    resolved_fold_covariance,
    support_for,
    under_width,
    with_floor_condition,
    with_policy_tie,
    with_score_condition,
    with_separation_condition,
    with_width,
    without_policy_tie,
    without_width,
)
from .._support_rows import DESIGN_WIDTH_LIMIT
from .._typing import (
    BoolArray,
    CumulativeGBounds,
    FloatArray,
    IntArray,
    IterateChoice,
    Learner,
    StoppingRule,
)
from .._warnings import FitWarning, records_fit
from .._warnings import suppressed as _suppressed
from .._warnings import warn as _warn
from ..data.known_mechanism import (
    MechanismLaw,
    divided_censoring_at,
    divided_treatment_at,
    refuse_ambiguous_node_declaration,
    tilted_censoring_at,
    tilted_treatment_at,
    unweighted_tilt_refusal,
)
from ..data.weighting import positive_rows
from ..estimators import _arm_leverage
from ..estimators._arm_leverage import (
    label_sparse_arms,
    label_sparse_rows,
    sparse_rows_note,
    uncorrected_arm_note,
    with_sparse_note,
)
from ..exceptions import (
    CapabilityError,
    CleverlyError,
    DataError,
    DataWarning,
    LongitudinalError,
    MethodConfigurationError,
    MonteCarloWarning,
    ParameterSpaceWarning,
    PositivityWarning,
    Refusal,
    RefusalReason,
)
from ..fluctuation._score import (
    StopContext,
    check_iterate,
    check_rule_bootstrap,
    check_step_bound,
    check_stopping_rule,
)
from ..inference._projection_leverage import Corrected
from ..inference.bootstrap import (
    BootstrapBand,
    BootstrapInterval,
    BootstrapResult,
    Resampling,
    bootstrap_band,
    run_bootstrap,
    run_index_bootstrap,
)
from ..inference.cluster import (
    EffectiveClusters,
    cluster_inference_status,
    cluster_reference_df,
    cluster_sums,
    effective_clusters,
    influence_variance,
    unmeasured_estimand_status,
)
from ..inference.cluster_jackknife import (
    CLUSTER_VARIANCES,
    IPSI_JACKKNIFE_CONSTRUCTION,
    JACKKNIFE_TRUNCATION_REFUSAL,
    ONE_SPLIT,
    REPEATED_SPLIT,
    SDR_JACKKNIFE_CONSTRUCTION,
    RefitRoute,
    jackknife_estimates,
    jackknife_fit,
    jackknife_fold_refusal,
    jackknife_learner,
    jackknife_learner_refusal,
    leave_one_cluster_out,
    positive_mass_clusters,
    reads_refits,
    refit_folds,
)
from ..inference.delta import Transform
from ..inference.influence import (
    ArmsRead,
    ClusterReference,
    ParameterEstimate,
    Scale,
    _EventHit,
    _flag_band,
    bars_default_band,
    bound_hides,
    bounded_status,
    carry_support,
    combined_omission,
    family_of,
    has_t_reference,
    make_estimate,
    median_estimates,
    omission_reach,
    omitted_ratio,
    parameter_bounds,
    restamp_cluster_reference,
    spread_name,
    with_components,
    with_precedent_status,
)
from ..inference.multiplier import (
    DEFAULT_BAND_REFERENCE,
    DEFAULT_BAND_SCALE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
    SimultaneousBands,
    band_columns,
    band_member,
    check_band_draws,
    check_band_reference,
    constant_arm_members,
    median_bands,
    out_of_range,
    simultaneous_bands,
)
from ..inference.node_variance import analytic_decision_variance
from ..inference.policy import PolicyCovariance
from ..inference.replicate import BOOTSTRAP_REFUSAL as REPLICATE_BOOTSTRAP_REFUSAL
from ..inference.replicate import (
    CROSS_FIT_REFIT_REFUSAL,
    REFIT_LIMIT_REFUSAL,
    REFIT_SPLIT_ALTERNATIVE,
    REFIT_WITHOUT_REPLICATES_REFUSAL,
    REPLICATE_VARIANCES,
    baseline_refusal,
    centring_message,
    jackknife_beside_replicates,
    linearized_variance,
    refit_estimates,
    refit_fit,
    replicate_estimates,
    uncentred_estimates,
)
from ..inference.replicate import POLICY_WEIGHTED_REFUSAL as REPLICATE_POLICY_WEIGHTED_REFUSAL
from ..inference.results import (
    _DEFAULT_DIFFERENCE,
    RatioKind,
    SplitPoint,
    _named_draw,
    as_reported,
    attach_bootstrap,
    check_transform_scale,
    estimand_floor_reasons,
    estimand_floors,
    estimate_covariance,
    estimate_curves,
    linear_function,
    linear_functional,
    median_covariance,
    median_derived,
    ratio_contrast,
    ratio_function,
    refuse_odds_ratio,
    repeat_spread,
    reported_status,
    select_estimates,
    smooth_contrast,
    sole_estimate,
    split_points,
    with_derived_bootstrap,
)
from ..inference.sparse import (
    SPARSE_INFLUENCE_THRESHOLD,
    influence_report,
    influence_row,
    warn_sparse_influence,
)
from ..inference.unseen_history import UnseenShift, UnseenShifts, with_status_of, with_unseen
from ..interventions import RiskRatioTilt
from ..learners._settled import fits_a_copy
from ..utils.memory import check_max_memory_bytes
from ..utils.random import note_fresh_entropy
from . import _baseline_memory, _memory_guard

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..assessment import AssessmentReport
    from ..learners.kept import FittedLearners
    from .collaborative import SurvivalSelection
    from .drift import DriftRecord
from .._model_scope import _loadings
from .._summary import Detail, Summary, check_detail
from ..inference._incidence import Leaf, loaded
from ..inference._incidence import Path as IncidencePath
from ..interventions.learned import _unweighted_member
from ..interventions.policy import Support as DeclaredSupport
from ..interventions.policy import declares_fitted, tuned_maps
from ..learners._fitting import (
    only_classifies,
    refuse_classifier_outcome,
    seed_unset,
    supports_sample_weight,
)
from ..learners._keeping import (
    DrawHandle,
    KeepingError,
    check_keep_learners,
    continued_by,
    keeps_learners,
    not_kept,
    reopened,
)
from ..learners._keeping import draw as keeping_draw
from ..learners._threads import carries_threads, check_threads_per_fit
from ..learners.crossfit import (
    CrossFitPlan,
    Folds,
    SplitPlan,
    _FitSplits,
    _fresh_seed,
    check_integrity,
    psu_balanced_folds,
    random_partition,
    refuse_few_folds,
    refuse_repeated_seeds,
)
from ..learners.glm import GLM
from ..learners.library import _validate_learner
from ..learners.super_learner import SuperLearner, resolve_learner
from ..methods import (
    BASELINE_BCA_REFUSAL,
    BASELINE_HAZARD_POOLING_REFUSAL,
    BASELINE_POLICY_VARIANCE_REFUSAL,
    BASELINE_RATIO_TRIM_REFUSAL,
    IPSI_NO_FLUCTUATION,
    IPSI_POINT_REFUSAL,
    IPSI_POLICY_VARIANCE_REFUSAL,
    IPSI_RATIO_TRIM_REFUSAL,
    LTMLE_TILT_REFUSAL,
    NODE_BOUNDS_MSM_REFUSAL,
    REPEATED_OUTCOME_REFUSAL,
    SDR_TILT_REFUSAL,
    baseline_no_fluctuation_refusal,
    node_bounds_refusal,
    sdr_no_fluctuation_refusal,
)
from ..msm import MSM, refuse_msm_functions
from ..provenance import Provenance, design_fingerprint, fingerprint_array, fold_fingerprint
from ..provenance import build as provenance_build
from ..targets.base import _check_parameter_names, parameter_name
from ..utils.bounds import (
    CUMULATIVE_BOUND_CAP,
    OutcomeFloor,
    OutcomeScaler,
    policy_scale_refusal,
    resolve_cumulative_g_bounds,
)
from ..utils.frames import columns_of
from ..utils.parallel import map_parallel
from ..utils.phases import PhaseProfile, phase, profile_phases
from ._estimand_kinds import (
    FloorScope,
    cells_read,
    contrast_kind,
    level_kind,
    measured_cumulative_bounds,
    panel_design,
)
from ._fit_cache import in_fit_cache
from ._node_widths import NodeWidths, WidthLog, logging_widths
from ._omission import with_omission_errors
from ._target_descriptors import _regimen_roles, fit_descriptors, reported_targets
from .baselines import (
    IPW_NORMALIZATIONS,
    fit_gcomp_cell,
    fit_ipw_cell,
    mechanism_factors,
    mechanism_reads_parametric,
)
from .data import LongitudinalData, Repeated, assignment_matrix
from .frequency import FrequencyReplicate, ReportedName, frequency_exact
from .gformula import (
    GFormulaReport,
    GFormulaSettings,
    declared_natural,
    has_set_dose,
    monte_carlo_share,
    normal_learner_refusal,
    plan_models,
    plan_node,
    resolve_covariates,
    run_gformula,
    tilted_natural,
)
from .hazard import (
    HazardAlgorithm,
    InitialHazards,
    check_hazard_node_bounds,
    fit_hazards,
    hazard_bounds,
    hazard_mtp_replay_refusal,
    is_multinode,
    level_plans,
    mtp_inputs,
    mtp_slots,
    path_slots,
    plan_hazards,
    project_curves,
    refuse_hazard_design,
    refuse_hazard_settings,
    refuse_separable_mtp,
    target_hazard_msm,
    target_mtp,
    target_regimens,
    trimmed_weights,
)
from .hazard_backward import (
    hazard_replay_refusal,
    later_covariates,
    plan_time_varying,
    target_time_varying,
)
from .ipsi import IPSICell, fit_cells_ipsi, tilted_plans
from .joint import (
    JointFit,
    StackSpec,
    joint_fold_fits,
    joint_learner_refusal,
    refuse_joint_data,
    refuse_joint_plans,
    refuse_joint_settings,
)
from .learned import (
    LearnedRegimen,
    LearnedRegimenRecord,
    LearnedRules,
    branch_plans,
    fit_learned_regimen,
    learn_fold_rules,
    learned_plan,
    learned_regimen_in,
    learned_regimen_record,
    refuse_learned_regimen_data,
    refuse_learned_regimen_result,
    refuse_learned_regimen_settings,
)
from .msm import (
    MSMRegimenFit,
    RegimenMSM,
    coefficient_omission,
    evaluate_regimen_msm,
    fit_regimens_msm,
    project_sdr_cells,
    refuse_evaluated_msm_functions,
)
from .policy_variance import natural_levels, policy_weighted_variance
from .pooled_hazards import check_hazard_pooling, refuse_pooled_designs
from .ratio_trim import check_ratio_trim, trim_ratios
from .regimen import (
    DynamicRegimen,
    Plan,
    Regimen,
    RegimenSpec,
    _check_report_names,
    _check_tuned_declarations,
    _tuned_tilt_refusal,
    attach_policy_numerators,
    declares_data_dependent,
    declares_fold_average,
    plan_fitted_nodes,
    plan_tuned_fits,
    refuse_regimen_rules,
    resolve_plans,
    resolve_regimens,
    resolve_tuned_plans,
    tilt_mix_refusal,
)
from .sdr import FoldMechanism, SDRCell, fit_cells_sdr, fit_fold_mechanisms
from .separable import (
    SEPARABLE_COMBINATION_REFUSAL,
    SEPARABLE_ENGINE_REFUSAL,
    SEPARABLE_RATIO_TRIM_REFUSAL,
    SeparablePlan,
    refuse_separable_companions,
    resolve_separable,
    separable_data_refusal,
    split_separable,
    target_separable,
)
from .sequential import (
    Mechanism,
    NodeBound,
    RegimenFit,
    ScoredNode,
    SequentialStep,
    StitchedInitial,
    SuppliedFactors,
    _constant_endpoints,
    _filled_matrix,
    _level_rows,
    _level_scale,
    at_risk_lower,
    at_risk_positivity,
    at_risk_threshold,
    boundary_cells,
    boundary_coefficient,
    boundary_loadings,
    constant_last_outcome,
    constant_levels,
    constant_nodes,
    fit_mechanism,
    fit_regimen,
    known_product_refusal,
    node_ratios,
    plan_mechanism,
    plan_recursion,
    preflight_declared_doses,
    preflight_known_mechanisms,
    preflight_mechanism_support,
    preflight_terminal_outcomes,
)
from .unseen_history import UnseenHistory, with_unseen_histories

__all__ = [
    "IPSI",
    "LTMLE",
    "SDR",
    "LongitudinalConfig",
    "LongitudinalResult",
    "ParametricGFormula",
    "SequentialGComputation",
    "SequentialIPW",
    "boundary_node_parameters",
    "constant_node_parameters",
    "gcomp",
    "gformula",
    "ipsi",
    "ipw",
    "ltmle",
    "sdr",
]


#: Stable replayability omission codes.  These values are persisted and exposed through
#: ``Replayability.unreconstructible``, so callers can branch on them without parsing prose.
LONGITUDINAL_REPLAY_LEARNER_UNCLONABLE = "longitudinal_replay_learner_unclonable"
LONGITUDINAL_REPLAY_RANDOM_STATE_UNSEEDED = "longitudinal_replay_random_state_unseeded"
LONGITUDINAL_REPLAY_RANDOM_STATE_NON_INTEGER = "longitudinal_replay_random_state_non_integer"
LONGITUDINAL_REPLAY_FITTED_BOUND_MISMATCH = "longitudinal_replay_fitted_bound_mismatch"
LONGITUDINAL_REPLAY_REGIMEN_DECLARATION = "longitudinal_replay_regimen_declaration"
LONGITUDINAL_REPLAY_MSM_DECLARATION = "longitudinal_replay_msm_declaration"

#: The line a summary prints when a repeated fit with ``isotonic=True`` builds no band.
NO_ISOTONIC_REPEAT_BANDS = (
    "No simultaneous bands: each draw projects its levels onto a non-decreasing curve, and no "
    "source gives the projection of the limits of a median band, so the fit reports pointwise "
    "intervals only."
)

#: The engines that read a replicate design (X2); the sequential baselines are redirected.
_REPLICATE_ENGINES: Final[frozenset[str]] = frozenset({"tmle", "sdr", "ipsi"})


def _baseline_replicate_refusal(data: LongitudinalData, engine: str, label: str) -> Refusal | None:
    if data.replicates is not None and engine not in _REPLICATE_ENGINES:
        return baseline_refusal(label)
    return None


#: The :class:`LTMLE` settings that :class:`SDR` refuses, through
#: :func:`~cleverly.methods.sdr_no_fluctuation_refusal`.
SDR_REFUSED_SETTINGS: tuple[str, ...] = (
    "alpha",
    "max_iter",
    "tol",
    "stopping",
    "step_bound",
    "step_search",
    "iterate",
)

#: Why IPSI refuses a design that holds one baseline decision over every node (a
#: ``TimeToEvent`` design); :meth:`IdentifiedEffect.available_methods` lists it with this.
IPSI_HELD_TREATMENT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "IPSI fits one treatment decision per node, and this design holds one baseline decision "
    "over every node.",
    alternative="For one decision fit TMLE(incremental=[...]) on the baseline row.",
)

#: Why a baseline estimator refuses cross-fitting.  ``{estimator}`` is the class name, which
#: :func:`baseline_cross_fit_refusal` fills in.
_BASELINE_CROSS_FIT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "{estimator} fits in sample. Its interval is the stacked estimating equation of in-sample "
    "parametric fits. With a data-adaptive learner neither baseline has a root-n result, in "
    "sample or cross-fitted, and cross-fitting does not remove the first-order bias of a "
    "plug-in or IPW estimate.",
    alternative="Pass n_folds=1, or for a cross-fitted analysis fit LTMLE or SDR.",
)
#: Why a baseline estimator refuses repeated cross-fitting.  ``{estimator}`` is the class
#: name, which :func:`baseline_repeats_refusal` fills in.
_BASELINE_REPEATS_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "{estimator} fits in sample, so repeats above 1 has no split to draw again. Its interval "
    "is the stacked estimating equation of one in-sample parametric fit, and no source gives "
    "the split-adjusted median variance of Chernozhukov et al. (2018, Definition 3.3) for it.",
    alternative="Pass repeats=1, or for a repeated cross-fit fit LTMLE or SDR.",
)
#: Why a baseline estimator refuses a working model over regimens.
BASELINE_MSM_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "sequential g-computation, IPW and the parametric g-formula report regimen levels and "
    "contrasts only.",
    alternative="A working model over regimens is fitted by LTMLE(msm=...) or SDR(msm=...).",
)
#: Why a baseline estimator refuses an odds tilt whose mechanism is estimated.
BASELINE_TILT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "an incremental policy depends on the observed treatment law, so its estimator needs a "
    "mechanism term at every tilt node (Kennedy 2019, Theorem 2).",
    alternative=(
        "Fit IPSI(regimens=[...]). With a known treatment mechanism the tilt is a known "
        "stochastic policy, which both baselines fit."
    ),
)
#: Why IPW refuses a modified treatment policy.
IPW_MTP_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "IPW of a modified treatment policy needs the density ratio of the shifted law at each "
    "node, which SequentialIPW does not estimate.",
    alternative="Fit SequentialGComputation, LTMLE or SDR.",
)
#: Why IPW refuses a density setting.  ``{name}`` is the setting.
IPW_DENSITY_REFUSAL = (
    "SequentialIPW estimates no density ratio, so {name}= has nothing to set. It applies to "
    "a modified treatment policy, which SequentialGComputation, LTMLE and SDR fit."
)
#: Why IPW refuses an outcome learner.  ``{name}`` is the setting.
IPW_OUTCOME_LEARNER_REFUSAL = (
    "SequentialIPW fits no outcome regression, so {name}= has nothing to fit. The estimate "
    "reads the treatment and censoring mechanisms only."
)
#: Why g-computation refuses a binomial GLM on a continuous outcome with no declared scale.
GCOMP_SCALE_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "the quasi-binomial GLM fits a continuous outcome on a scale taken from the observed "
    "range, so its estimate moves with the sample extremes and has no fixed limit for an "
    "unbounded outcome.",
    alternative="Declare q_bounds= at the outcome's known support, or pass GLM(family='gaussian').",
)
#: Why a truncation curve refuses a g-computation result.
GCOMP_TRUNCATION_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a g-computation estimate reads no treatment mechanism, so g_bounds does not move it and "
    "no truncation curve exists.",
    alternative="Fit SequentialIPW or LTMLE for a truncation curve.",
)


#: The alternative every refusal of ``variance="policy_weighted"`` names.
_POLICY_VARIANCE_ALTERNATIVE = (
    "Fit with variance='influence_curve', the default, for the influence-curve interval."
)


def _policy_variance_refusal(condition: str) -> Refusal:
    """A refusal of ``variance="policy_weighted"``: an inference gap, with the default as fix."""
    return Refusal(
        RefusalReason.INFERENCE_GAP,
        f"variance='policy_weighted' is refused here: {condition}",
        alternative=_POLICY_VARIANCE_ALTERNATIVE,
    )


def _policy_variance_design_conflicts(
    data: LongitudinalData, *, learned: bool, separable: bool, tuned: bool
) -> tuple[str, ...]:
    """The names of :data:`POLICY_VARIANCE_REFUSALS` that a prepared design hits."""
    refused = (
        ("learned", learned),
        ("separable", separable),
        ("tuned", tuned),
        ("cluster", data.cluster is not None),
        ("survival", data.is_survival),
        ("repeated", data.is_repeated),
        ("censoring", bool(data.censoring_names)),
        ("weights", data.is_weighted),
        ("held", data.treatment_held),
        (
            "mixed",
            any(data.node_kind(time) == "mixed" for time in range(1, data.n_times + 1)),
        ),
    )
    return tuple(name for name, applies in refused if applies)


#: Why ``variance="policy_weighted"`` refuses each setting or design, by its name.  Each
#: refusal is raised before any learner fits.
POLICY_VARIANCE_REFUSALS: Mapping[str, Refusal] = MappingProxyType(
    {
        "n_folds": _policy_variance_refusal(
            "the policy-weighted variance needs fold-wise variance regressions, which no "
            "registered study measures. Pass n_folds=1."
        ),
        "repeats": _policy_variance_refusal(
            "repeats above 1 needs a cross-fitted fit, and the policy-weighted variance is "
            "defined for one in-sample fit."
        ),
        "cluster": _policy_variance_refusal(
            "a cluster-level policy-weighted variance is not derived."
        ),
        "survival": _policy_variance_refusal(
            "a survival curve, from a survival panel or the hazard recursion, has no "
            "policy-weighted variance here. It applies to an end-of-study outcome."
        ),
        "repeated": _policy_variance_refusal(
            "a repeated-outcome curve has no policy-weighted variance here. It applies to "
            "an end-of-study outcome."
        ),
        "simultaneous": _policy_variance_refusal(
            "a band needs a joint covariance matrix, and the option defines variances of "
            "linear functionals, not a matrix. Pass simultaneous=False."
        ),
        "n_bootstrap": _policy_variance_refusal(
            "the bootstrap interval does not read the variance option."
        ),
        "ratio_trim": _policy_variance_refusal(
            "a trimmed ratio changes the estimand the variance is read for."
        ),
        "msm": _policy_variance_refusal(
            "the option's variance is defined for the regimen levels and their linear "
            "functionals, not for the working-model coefficients of msm=."
        ),
        "censoring": _policy_variance_refusal(
            "with right-censoring the change of measure needs each censoring factor at the "
            "policy dose, which the fit does not evaluate."
        ),
        "weights": _policy_variance_refusal(
            "the policy-weighted variance is derived for unweighted rows."
        ),
        "mixed": _policy_variance_refusal(
            "a node that holds a vector of treatments has no ratio at the policy dose here."
        ),
        "held": _policy_variance_refusal(
            "a treatment held from baseline has no per-node change of measure here."
        ),
        "tuned": _policy_variance_refusal(
            "a data-tuned policy cap adds a term to the influence curve that the "
            "policy-weighted variance does not read."
        ),
        "learned": _policy_variance_refusal(
            "a learned regimen's value is not a fixed plan, so no intervened law is declared."
        ),
        "separable": _policy_variance_refusal(
            "a separable-effects regimen has no policy-weighted variance here."
        ),
    }
)


def baseline_repeats_refusal(estimator: str) -> Refusal:
    """The refusal of repeated cross-fitting by a sequential baseline estimator.

    Parameters
    ----------
    estimator : str
        The class name of the refusing estimator.

    Returns
    -------
    Refusal
        An :attr:`~cleverly.exceptions.RefusalReason.API_REDIRECTION` record that names LTMLE
        and SDR.
    """
    return replace(
        _BASELINE_REPEATS_REFUSAL,
        condition=_BASELINE_REPEATS_REFUSAL.condition.format(estimator=estimator),
    )


#: Why the parametric g-formula refuses a Markov order.
GFORMULA_MARKOV_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the parametric g-formula simulates each covariate and outcome from a model of the full "
    "history, and it does not restrict those models to a Markov window.",
    alternative=(
        "Omit markov_order=, or fit LTMLE, SDR, SequentialGComputation or SequentialIPW, "
        "whose node models read the window."
    ),
)


#: Why a parametric g-formula fit refuses a pseudo-outcome learner.
GFORMULA_PSEUDO_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "the parametric g-formula fits no sequential pseudo-outcome regression, so pseudo_learner= "
    "has nothing to fit. The estimate reads the covariate, outcome (or hazard) and "
    "natural-treatment models.",
    alternative="Pass covariate_learner=, outcome_learner= or hazard_learner= instead.",
)
#: Why a parametric g-formula fit refuses a risk-ratio tilt.
GFORMULA_RR_TILT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the parametric g-formula simulates an odds tilt only (Kennedy 2019). It draws the tilted "
    "treatment from the odds-tilted law, and it has no draw for a risk-ratio tilt.",
    alternative=(
        "Declare the tilt as Incremental(delta), whose draw is validated, or fit LTMLE or SDR "
        "for a risk-ratio tilt."
    ),
)
#: Why a parametric g-formula fit refuses an odds tilt at a node with other than two levels.
GFORMULA_CATEGORICAL_TILT_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the parametric g-formula simulates an odds tilt of a node with two levels only. Its "
    "draw and its score term are those of a binary natural-treatment model, and it has no "
    "draw for a categorical odds tilt.",
    alternative="Fit IPSI, which reads an Incremental with one factor per level of a node.",
)
#: Why the parametric g-formula refuses a vector treatment node with a dose component.
GFORMULA_MIXED_NODE_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "the parametric g-formula has no joint model of a vector treatment node with a dose "
    "component. It draws one natural treatment column per node.",
    alternative="Fit LTMLE or SDR, which read a mixed node through its joint policy.",
)
#: Why a truncation curve refuses a parametric g-formula result.
GFORMULA_TRUNCATION_REFUSAL = Refusal(
    RefusalReason.API_REDIRECTION,
    "a parametric g-formula estimate divides by no treatment mechanism, so g_bounds does not "
    "move it and no truncation curve exists.",
    alternative="Fit SequentialIPW or LTMLE for a truncation curve.",
)


def _check_gformula_plans(data: LongitudinalData, plans: Sequence[Any]) -> None:
    """Refuse the designs and plans that no setting of the parametric g-formula can fit.

    Each item of ``plans`` holds its resolved regimen as ``regimen``, and no rule is evaluated,
    so :meth:`IdentifiedEffect.available_methods` asks the same question as the fit.
    """
    if data.markov_order is not None:
        raise CapabilityError(refusal=GFORMULA_MARKOV_REFUSAL)
    declared_natural(data, plans)
    tilted_natural(data, plans)
    for plan in plans:
        for node in range(1, data.n_times + 1):
            # A held node repeats the baseline treatment: the plan declares node 1 only.
            if data.is_held_node(node):
                continue
            kind, spec = plan_node(plan.regimen, node)
            if kind == "mtp" and isinstance(spec, RiskRatioTilt):
                raise CapabilityError(refusal=GFORMULA_RR_TILT_REFUSAL)
            if kind == "tilt" and len(data.treatment_levels[node - 1]) != 2:
                raise CapabilityError(refusal=GFORMULA_CATEGORICAL_TILT_REFUSAL)


def baseline_cross_fit_refusal(estimator: str) -> Refusal:
    """The refusal of cross-fitting by a sequential baseline estimator.

    Parameters
    ----------
    estimator : str
        The class name of the refusing estimator.

    Returns
    -------
    Refusal
        An :attr:`~cleverly.exceptions.RefusalReason.API_REDIRECTION` record that names LTMLE
        and SDR.
    """
    return replace(
        _BASELINE_CROSS_FIT_REFUSAL,
        condition=_BASELINE_CROSS_FIT_REFUSAL.condition.format(estimator=estimator),
    )


#: The warning when the diagnostic mechanism of a g-computation fit does not fit.  The
#: estimate reads only the outcome regressions, which need not be GLMs, and the fit reports
#: an interval only when every regression is one, so the text conditions on both.
GCOMP_MECHANISM_WARNING = (
    "the diagnostic treatment and censoring mechanism of this g-computation fit did not fit "
    "({error}). The g-computation estimate does not read it, so the fit continues. Where no "
    "unit follows the regimen, the outcome regressions extrapolate, and an interval, where "
    "the fit reports one, holds only if they are correct there. The positivity diagnostics "
    "and the diagnostic curve read the mechanism, so they are unavailable (nan).{remedy}"
)

#: The remedy :data:`GCOMP_MECHANISM_WARNING` adds on the classifier route.  A policy that
#: never assigns some recorded doses, such as a shift held inside a declared band, gives
#: the stacked rows of those doses one label, and the policy's step columns then separate
#: the two classes: the true ratio there is exactly zero, a limit an unpenalized GLM cannot
#: reach.
GCOMP_CLASSIFIER_REMEDY = (
    " On the classifier route, a policy that never assigns some recorded doses, such as one "
    "held inside a declared band, can separate the stacked observed and policy rows, and an "
    "unpenalized GLM, the default treatment learner, cannot fit a separated design. Pass a "
    "penalized classifier as treatment_learner, such as scikit-learn's LogisticRegression, "
    "to compute the diagnostics"
)


#: Why a one-step level can leave the outcome range, by estimator.
_RANGE_CAUSE: dict[str, str] = {
    "sdr": (
        "An SDR estimate is an average of transformed outcomes and can leave the outcome "
        "range (Díaz et al. 2023, Section 5.3)"
    ),
    "ipsi": (
        "Kennedy's estimator averages influence-function values and can leave the outcome "
        "range (Kennedy 2019, Section 4.1)"
    ),
    "ipw": (
        "A Horvitz-Thompson IPW estimate divides by n rather than by the sum of its weights, "
        "and can leave the outcome range"
    ),
}


def refuse_sdr_scale(
    name: str,
    value: float,
    scale: str,
    *,
    estimator: str = "sdr",
    draw: tuple[int, int] | None = None,
) -> None:
    """Refuse a log or odds functional of a one-step level outside that scale's domain.

    Parameters
    ----------
    name : str
        The level's parameter name.
    value : float
        The level on the scale the functional reads.
    scale : {"log", "odds", "logit"}
        The scale of the functional.
    estimator : {"sdr", "ipsi"}
        The estimator of the level, which the message names.
    draw : tuple of int or None, default=None
        ``(r, R)`` when ``value`` is draw ``r`` of a fit that combines ``R`` draws of the
        cross-fitting split.  The message then names the draw.

    Raises
    ------
    CapabilityError
        When ``value`` is at or below 0 on the log scale, or outside ``(0, 1)`` on the
        odds or logit scale.
    """
    cause = _RANGE_CAUSE[estimator] + "; "
    where = "" if draw is None else f" in draw {draw[0]} of {draw[1]}"
    every = (
        ""
        if draw is None
        else " in every draw, because a repeated fit combines each draw on the "
        f"{'log' if scale == 'log' else scale} scale"
    )
    if scale == "log":
        if value > 0.0:
            return
        raise CapabilityError(
            f"{name} is {value:.4g}{where}, at or below 0. {cause}the log scale needs a "
            f"positive level{every}.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Report the difference scale.",
        )
    if 0.0 < value < 1.0:
        return
    raise CapabilityError(
        f"{name} is {value:.4g}{where}, outside (0, 1). {cause}the {scale} scale needs a "
        f"level in (0, 1){every}.",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative="Report the difference scale.",
    )


def _level_range(
    data: LongitudinalData,
    scaler: OutcomeScaler,
    q_bounds: tuple[float, float] | None,
    horizon: int,
) -> tuple[float, float]:
    """The range of the outcome that a level at ``horizon`` averages.

    A binary or survival outcome lives on ``[0, 1]``.  An end-of-study continuous outcome has
    the range of ``scaler``.  A continuous repeated outcome has the range of its own horizon:
    ``q_bounds`` when declared, else the observed range of ``Y_h`` on the rows uncensored
    through ``h``, padded as the derived scaler pads.  The scaler pools every node (W14), so
    its range would hide a level that leaves the range of ``Y_h`` and stays inside another
    node's.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    scaler : OutcomeScaler
        The scaler of the fit.
    q_bounds : tuple of float, optional
        The declared outcome bounds.
    horizon : int
        The horizon of the level.

    Returns
    -------
    tuple of float
        The lower and upper end of the range.
    """
    if data.family == "binomial":
        return 0.0, 1.0
    if not data.is_repeated:
        return scaler.lower, scaler.upper
    observed = data.outcome_at(horizon)[data.uncensored_through(horizon)]
    derived = OutcomeScaler.from_outcome(observed, q_bounds)
    return derived.lower, derived.upper


def _warn_parameter_space(
    estimates: Mapping[str, ParameterEstimate],
    ranges: Mapping[str, tuple[float, float]],
    *,
    estimator: str = "sdr",
) -> None:
    """Warn once when a one-step level leaves the range of the outcome it averages.

    Parameters
    ----------
    estimates : Mapping[str, ParameterEstimate]
        The reported estimates.  Only a level is checked.
    ranges : Mapping[str, tuple of float]
        The range of the outcome behind each level, by parameter name (:func:`_level_range`).
        The message names the range of each level that leaves its own.
    estimator : str
        The estimator kind, for the cause that the message gives.
    """
    outside: dict[tuple[float, float], list[str]] = {}
    for name, estimate in estimates.items():
        if estimate.scale != "level":
            continue
        low, high = ranges[name]
        if not low <= estimate.psi <= high:
            outside.setdefault((low, high), []).append(f"{name} = {estimate.psi:.4g}")
    if not outside:
        return
    described = "; ".join(
        f"{'; '.join(items)}: outside the outcome range [{low:.4g}, {high:.4g}]"
        for (low, high), items in outside.items()
    )
    _warn(
        f"{described}. {_RANGE_CAUSE[estimator]}. It is reported as computed, with no "
        "truncation. A ratio or odds functional of such a level is refused",
        ParameterSpaceWarning,
        stacklevel=3,
    )


#: The estimators that fit no targeting step and read parametric nuisances for an interval.
_BASELINES: frozenset[str] = frozenset({"gcomp", "ipw", "parametric_gformula"})

#: Separates the simulation seed of the parametric g-formula from every other stream that
#: ``random_state`` seeds.
_SIMULATION_SEED_TAG = 0x47464D31

#: The share of a parametric g-formula curve's variance above which the fit warns that the
#: simulation error is large.
MONTE_CARLO_WARN_SHARE = 0.10

#: Match the point-treatment estimator's warning threshold.  The exact share remains
#: available in ``diagnostics()`` below this value; the warning is only the interruption.
_TRUNCATION_WARN_FRACTION = 0.05
#: The estimators whose parameters take
#: :data:`~cleverly._inference_status.TRUNCATED_CUMULATIVE_STATUS`: the two whose targeting
#: divides by the bounded cumulative mechanism and whose default bound is ``"auto"`` studied
#: for it (X164-F5).
_TRUNCATION_ESTIMATORS = frozenset({"tmle", "sdr"})


def _arm_phrase(value: object) -> str:
    """`` under its arm A=<label>`` for a warning, a numeric label written as a number.

    A NumPy integer is not an ``int``, so ``isinstance(value, int)`` alone would send it to
    the text branch; the abstract number types take every integer and real alike.
    """
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return f" under its arm A={int(value)}"
    if isinstance(value, numbers.Real):
        return f" under its arm A={float(value):g}"
    return f" under its arm A={value}"


#: What each point-treatment keyword would need before this estimator could take it.
#: The module docstring and ``docs/technical-reference/longitudinal-tmle.md`` both say these
#: are refused *by name*;
#: without
#: this table they were refused by absence, which is a ``TypeError`` naming no reason.
#: Each entry is a :class:`~cleverly._refusal.Refusal`, raised as a ``CapabilityError``.
_REFUSED: dict[str, Refusal] = {
    # Kept as a key rather than deleted now that observation weights are supported, for the
    # reason ``event`` and ``competing`` are: a weight is a *column of the data*, so it is
    # declared where the columns are read, and falling through to "unexpected keyword
    # argument" here would read as a misspelling rather than as a pointer to the call that
    # takes it.  The refusal this replaced said weights put "a further per-unit factor in
    # the clever covariate's denominator at every node", which was simply wrong: a weight
    # tilts the population, and the denominator is the 2T mechanism factors and nothing
    # else.
    "weights": Refusal(
        RefusalReason.API_REDIRECTION,
        "observation weights are a column of the data rather than a setting on the estimator.",
        alternative=(
            "Declare them where the columns are read: LTMLE(...).fit(frame, weights='w', ...), "
            "or LongitudinalData.from_frame(frame, weights='w', ...)."
        ),
    ),
    "intermediate": Refusal(
        RefusalReason.DIFFERENT_ESTIMAND,
        "a controlled direct effect fixes a mediator at one time point. Over a sequence of "
        "nodes that is a different parameter with a different identification, not a further "
        "column.",
        alternative=(
            "TMLE(..., intermediate=) estimates a controlled direct effect at one decision."
        ),
    ),
    # Kept as a key rather than deleted now that a working model over regimens is
    # supported, for the reason ``weights``, ``event`` and ``competing`` are: it is
    # declared on the *estimator* and not where the columns are read, so falling through
    # to "unexpected keyword argument" at ``.fit()`` would read as a misspelling rather
    # than as a pointer to the call that takes it.
    "msm": Refusal(
        RefusalReason.API_REDIRECTION,
        "a working model is a setting on the estimator rather than a column of the data. Its "
        "design is handed (regimen_label, horizon, baseline_frame).",
        alternative="Declare it where the regimens are: LTMLE(regimens, msm=MSM(...)).",
    ),
    "interventions": Refusal(
        RefusalReason.API_REDIRECTION,
        "a regime is a density over the arms at one node, and a regimen is a plan across "
        "nodes. So the longitudinal analogue of a rule d(W) is a regimen whose nodes are "
        "rules, not a further parameter axis.",
        alternative=(
            "Declare it in regimens=, for example regimens=[DynamicRegimen('treat once L2 "
            "rises', (0, lambda h: h['L2'] > 0), rule_kind='known')], with DynamicRegimen "
            "from cleverly.longitudinal. A node that draws its arm from a known distribution "
            "is a Stochastic node in that plan: DynamicRegimen('mix', (Stochastic(q1, 'q1', "
            "density_kind='known'), 'low'))."
        ),
    ),
    "policies": Refusal(
        RefusalReason.API_REDIRECTION,
        "a modified treatment policy is a node of a regimen rather than a parameter axis.",
        alternative=(
            "Pass regimens={'+0.5': DynamicRegimen('+0.5', (Shift(0.5, cap=4.0),) * 2)}, or a "
            "mapping value Shift(0.5, cap=4.0) for every node. Declare continuous nodes with "
            "LTMLE.fit(..., continuous_treatment=[...]) or "
            "LongitudinalData.from_frame(..., continuous_treatment=[...])."
        ),
    ),
    "incremental": LTMLE_TILT_REFUSAL,
    "delta": Refusal(
        RefusalReason.API_REDIRECTION,
        "an outcome missing for a reason other than censoring is a further node in the "
        "likelihood. Its probability must be estimated and enter the cumulative product, "
        "not be assumed one.",
        alternative="Encode it as a final censoring column.",
    ),
    # Kept as a key rather than deleted now that a survival outcome is supported:
    # dropping it would fall through to "unexpected keyword argument", which reads as a
    # misspelling rather than as a pointer to the keyword that does this.
    "event": Refusal(
        RefusalReason.API_REDIRECTION,
        "a survival outcome is declared by the outcome columns themselves, not beside them.",
        alternative=(
            "Pass one event indicator per time point, outcome=['Y1', 'Y2', ...], in the same "
            "order as treatment=. The fit then reports a cumulative risk at every horizon "
            "rather than one number."
        ),
    ),
    # Kept as a key now that competing risks are supported, for the reason ``event`` is:
    # dropping it would fall through to "unexpected keyword argument", which reads as a
    # misspelling rather than as a pointer to the keyword that does this.
    "competing": Refusal(
        RefusalReason.API_REDIRECTION,
        "competing risks are declared by the outcome columns themselves, not beside them.",
        alternative=(
            "Pass a mapping of cause to its indicator column per time point, "
            "outcome={'relapse': ['R1', 'R2'], 'death': ['D1', 'D2']}. The fit then reports "
            "a cumulative incidence per cause at every horizon."
        ),
    ),
    # A key for the reason ``competing`` is: the estimand is declared where the data are
    # read, and a constructor keyword would otherwise read as a misspelling.
    "eliminate": Refusal(
        RefusalReason.API_REDIRECTION,
        "the competing causes to prevent are declared with the data, not on the "
        "estimator, because they change which events count and what the censoring factor "
        "is.",
        alternative=(
            "Pass eliminate=['death'] to fit(), to LongitudinalData.from_frame, or to the "
            "design (TimeToEvent, LongitudinalTreatment, LongPanel). The fit then reports "
            "the risk of each remaining cause had the named causes been prevented."
        ),
    ),
    "cross_fit": Refusal(
        RefusalReason.API_REDIRECTION,
        "the fold count is the only control over cross-fitting here, and the config says "
        "which of the two a fit used.",
        alternative="Pass n_folds=1 for in-sample nuisance fits.",
    ),
}


#: What separates a regimen from the horizon it is reported at, inside the brackets of a
#: parameter name and in the key of :attr:`LongitudinalResult.fits`.  Both are *composed*
#: from ``(label, horizon)`` rather than parsed back out of each other, so the two can
#: never drift; this constant exists so that a regimen label containing it can be refused
#: rather than producing a name nobody can read either way.
HORIZON_INFIX = " @ t="

#: What separates a regimen from the cause whose incidence is reported, on a fit that
#: declared competing risks.  Beside :data:`HORIZON_INFIX` and used the same way: composed
#: into a name, never parsed back out of one, and refused inside a label so that two
#: parameters cannot end up sharing a name.
CAUSE_INFIX = ", "


#: The parameter an outcome declaration makes a fit answer; see
#: :attr:`LongitudinalConfig.outcome_kind`.
OutcomeKind: TypeAlias = Literal["end_of_study", "survival", "competing", "repeated"]


def outcome_kind(data: LongitudinalData) -> OutcomeKind:
    """The parameter ``data``'s outcome declaration makes a fit answer.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Returns
    -------
    str
        ``"competing"``, ``"survival"``, ``"repeated"`` or ``"end_of_study"``.
    """
    if data.is_competing:
        return "competing"
    if data.is_survival:
        return "survival"
    if data.is_repeated:
        return "repeated"
    return "end_of_study"


def _index(label: str, cause: str | None, horizon: int, curve: bool) -> str:
    """What goes inside the brackets of a parameter name.

    ``curve`` is :attr:`~cleverly.longitudinal.LongitudinalData.reports_curve`: a survival
    or a repeated outcome reports one parameter per horizon, and the horizon is in the name.
    """
    if not curve:
        return label
    stem = label if cause is None else f"{label}{CAUSE_INFIX}{cause}"
    return f"{stem}{HORIZON_INFIX}{horizon}"


#: Why a fit with two or more causes has no survival view.  One text for
#: :meth:`LongitudinalResult.curve` and :meth:`LongitudinalResult.ratio`.
SURVIVAL_VIEW_COMPETING_REFUSAL = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "a competing-risk fit reports one cumulative incidence per cause, and 1 - one cause's "
    "incidence is not all-cause survival. Event-free survival is 1 - the sum of the "
    "cause-specific incidences.",
    alternative="Use incidence_total() to inspect that sum.",
)

#: What a repeated-outcome fit reports, in the refusals of the survival-curve functionals.
REPEATED_NOT_A_RISK = (
    "the mean of a repeated outcome at each horizon, not a cumulative risk: a repeated "
    "outcome can return to zero, so neither a survival complement, a restricted mean "
    "survival time nor an incidence total is defined on it."
)
#: What a caller can do instead, in the same refusals.
REPEATED_ALTERNATIVE = "Use contrast() for a linear functional of the means."


#: What one stored restricted mean is: ``(regimen, versus, cause, node, measure)``, with
#: ``versus`` the second regimen of a difference (``None`` for a level), ``cause`` the cause
#: of an RMTL (``None`` for an RMST and for the one event of a survival fit), ``node`` the
#: node index :math:`m` of the restriction time :math:`\tau = g_m`, and ``measure``
#: ``"rmst"`` or ``"rmtl"``.
RestrictedKey = tuple[str, str | None, str | None, int, str]


def refuse_curve_functional(
    data: LongitudinalData, *, msm: bool, what: str, subject: str = "this fit"
) -> None:
    """Refuse a functional of the survival curve on a fit that reports no curve.

    One text for :meth:`LongitudinalResult.rmst`, :meth:`LongitudinalResult.rmtl` and the
    ``restricted_horizons=`` field of a study estimand, which reads the held data before any
    fit.

    Parameters
    ----------
    data : LongitudinalData
        The prepared data of the fit.
    msm : bool
        Whether the fit projects onto a working model.
    what : str
        The functional, as the condition names it, such as ``"RMST"``.
    subject : str, default="this fit"
        What reports the outcome: the fit, or the design on the study route.

    Raises
    ------
    CapabilityError
        Code ``different_estimand``, when the fit reports no risk curve.
    """
    if msm:
        reported = "the coefficients of a working model"
    elif data.is_repeated:
        raise CapabilityError(
            f"{what} sums a survival curve, and {subject} reports {REPEATED_NOT_A_RISK}",
            reason=RefusalReason.DIFFERENT_ESTIMAND,
            alternative=REPEATED_ALTERNATIVE,
        )
    elif not data.is_survival:
        reported = f"one end-of-study mean of {data.outcome_name!r}"
    else:
        return
    raise CapabilityError(
        f"{what} sums a survival curve, and {subject} reports {reported}.",
        reason=RefusalReason.DIFFERENT_ESTIMAND,
        alternative="Declare an outcome sequence to estimate a curve.",
    )


def restriction(
    horizon: Any, n_times: int, grid: tuple[float, ...] | None, what: str
) -> tuple[int, tuple[float, ...]]:
    r"""The node index :math:`m` of a restriction time, and the grid spacings below it.

    On the wide path, and on a unit grid, the time is the node index ``m`` from 2 to
    ``n_times + 1`` and every spacing is one.  On any other grid the time is a grid value
    :math:`g_m` with :math:`2 \le m \le K`, and the spacings are :math:`g_k - g_{k-1}` for
    :math:`k = 2, \ldots, m`.  :meth:`LongitudinalResult.rmst`, the fit's
    ``restricted_horizons=`` and the study's identify step all read it.

    Parameters
    ----------
    horizon : int or float
        The restriction time :math:`\tau`.
    n_times : int
        The number of nodes :math:`K`.
    grid : tuple of float or None
        The fit's time grid, ``None`` on the wide path.
    what : str
        The functional, as the message names it, such as ``"RMST"``.

    Returns
    -------
    tuple
        The node index and the spacings :math:`g_{k+1} - g_k`, :math:`k = 1, \ldots, m-1`.

    Raises
    ------
    DataError
        When the time is not a node index from 2 to ``n_times + 1`` (wide or unit grid) or
        not a grid time from the second to the last.
    """
    if grid is None or grid == tuple(float(k) for k in range(1, n_times + 1)):
        if (
            isinstance(horizon, bool)
            or not isinstance(
                horizon, (int, np.integer) if grid is None else (int, float, np.number)
            )
            or not np.isfinite(float(horizon))
            or float(horizon) != int(horizon)
            or not 2 <= int(horizon) <= n_times + 1
        ):
            raise DataError(
                f"restricted horizon must be an integer from 2 to {n_times + 1}; {what} up to "
                "t=1 is the constant 1"
            )
        return int(horizon), (1.0,) * (int(horizon) - 1)
    values = np.asarray(grid, dtype=float)
    matches = (
        np.flatnonzero(values == float(horizon))
        if isinstance(horizon, (int, float, np.number)) and not isinstance(horizon, bool)
        else np.array([], dtype=int)
    )
    if matches.size != 1 or int(matches[0]) == 0:
        shown = ", ".join(f"{g:g}" for g in grid[1:])
        raise DataError(
            f"restricted horizon {horizon!r} is not a reported grid time; this fit's grid is "
            f"{', '.join(f'{g:g}' for g in grid)}. {what} takes a grid time from the second "
            f"to the last, {shown}: up to the first grid time it is that time times one"
        )
    m = int(matches[0]) + 1
    return m, tuple(float(values[k] - values[k - 1]) for k in range(1, m))


def _restricted_times(times: Any) -> tuple[float, ...]:
    """``restricted_horizons=`` as a tuple, each time a number, strictly increasing.

    An integer stays an integer, because on the wide layout a restriction time is a node
    index.  The grid checks wait for the data (:func:`restriction`).
    """
    if isinstance(times, (str, bytes)) or not isinstance(times, Iterable):
        raise DataError(
            f"restricted_horizons is a sequence of restriction times; got {type(times).__name__}"
        )
    values = tuple(times)
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise DataError(
                f"restricted_horizons are numbers, the restriction times; got {value!r}"
            )
    if any(not np.isfinite(float(t)) or float(t) <= 0 for t in values):
        raise DataError("restricted_horizons are positive finite restriction times")
    if any(float(b) <= float(a) for a, b in pairwise(values)):
        raise DataError("restricted_horizons are strictly increasing")
    return tuple(int(t) if isinstance(t, (int, np.integer)) else float(t) for t in values)


def _restricted_estimates(
    result: LongitudinalResult, estimates: Mapping[str, ParameterEstimate]
) -> dict[str, ParameterEstimate]:
    """Each stored restricted mean of ``result``, rebuilt from the risks in ``estimates``.

    The single-draw sum of :meth:`LongitudinalResult.rmst`, with the weights the fit
    recorded (:attr:`LongitudinalResult.restricted_weights`).  A repeated fit's draws and a
    truncation replay read it, so a replay at the fitted bound reproduces the stored value.
    """
    rebuilt: dict[str, ParameterEstimate] = {}
    for name, (constant, weights) in result.restricted_weights.items():
        key = result.restricted_index[name]
        estimate = linear_functional(
            estimates,
            weights,
            constant=constant,
            n=result.n,
            cluster=result.data.cluster,
            alpha=result.config.alpha_sig,
            name=name,
            scale="level" if key[1] is None else "difference",
            support_kind="restricted_mean" if key[1] is None else "restricted_mean_difference",
            own_target=True,
        )
        rebuilt[name] = result._qualify_restricted(estimate, key, weights)
    return rebuilt


#: The head name of a *contrast* between two regimens, whatever the outcome is.  A
#: difference of risks and a difference of survivals are the same number up to a sign, so
#: the view does not rename it.
CONTRAST_HEAD = "ate_regimen"


def _level_head(*, survival: bool, competing: bool, complement: bool) -> str:
    """The head name of one regimen's level parameter.

    The one place the level vocabulary lives.  Two callers need it: :meth:`_estimates`,
    which composes the name a fit reports, and :meth:`LongitudinalResult.curve`, which
    composes the name the survival view reports.  Written twice it is two chances for the
    report and its view to disagree about what a parameter is called, and the second
    caller would have to recover the first's answer by matching a prefix -- which is the
    parsing this module refuses everywhere else.

    Parameters
    ----------
    survival : bool
        Whether the outcome is an event indicator at every node.
    competing : bool
        Whether the fit declared its causes, which makes the level a cause-specific
        cumulative incidence rather than a single-event risk.
    complement : bool
        Whether the reported quantity is the complement :math:`S = 1 - F` rather than the
        risk itself.  A complement is event-free survival and names itself as such.

    Returns
    -------
    str
        The head name, without the bracketed index.

    Raises
    ------
    CapabilityError
        When a complement is asked of a fit that is not a survival fit.  There is no
        cumulative risk to take the complement of, so every name this function could
        return would be the name of a different quantity.  :meth:`LongitudinalResult.curve`
        refuses that request earlier and with the fit's own outcome column in the sentence;
        this is the vocabulary itself declining to answer, so a second caller cannot get a
        risk name back for a survival request.
    """
    if not survival:
        if complement:
            raise CapabilityError(
                "a fit with one end-of-study outcome estimates a mean and not a "
                "cumulative risk, so it has no complement to name. S = 1 - F is a map "
                "on a risk curve.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "Pass one outcome column per time point to estimate a cumulative risk "
                    "at every horizon."
                ),
            )
        return "ey_regimen"
    if complement:
        return "survival_regimen"
    return "cif_regimen" if competing else "risk_regimen"


def _fit_key(label: str, cause: str | None, horizon: int, curve: bool) -> str:
    """The key one regimen's fit at one cause and horizon is filed under.

    The same string :func:`_index` builds, and deliberately so: a terminal fit is keyed
    by its regimen label exactly as it always was, and a survival fit by the tuple that
    indexes its parameter.
    """
    return _index(label, cause, horizon, curve)


#: The estimator kinds that fit a repeated outcome.  A kind belongs here once each horizon of
#: its fit is the end-of-study fit of the panel truncated after it, and its evidence exists.
REPEATED_OUTCOME_KINDS: frozenset[str] = frozenset({"tmle", "sdr", "ipsi"})

#: How the refusal names each estimator kind.
_REPEATED_OUTCOME_NAMES: dict[str, str] = {
    "tmle": "LTMLE",
    "sdr": "SDR",
    "ipsi": "IPSI",
    "gcomp": "SequentialGComputation",
    "ipw": "SequentialIPW",
    "parametric_gformula": "ParametricGFormula",
}


def repeated_outcome_refusal(name: str) -> Refusal:
    """The refusal of a repeated outcome by ``name``, naming the kinds that fit one.

    Parameters
    ----------
    name : str
        The class or method name of the refusing estimator.

    Returns
    -------
    Refusal
        ``REPEATED_OUTCOME_REFUSAL`` filled from ``REPEATED_OUTCOME_KINDS``.
    """
    kinds = sorted(_REPEATED_OUTCOME_NAMES.get(kind, kind) for kind in REPEATED_OUTCOME_KINDS)
    listed = kinds[0] if len(kinds) == 1 else f"{', '.join(kinds[:-1])} and {kinds[-1]}"
    verb = "s" if len(kinds) == 1 else ""
    return replace(
        REPEATED_OUTCOME_REFUSAL,
        condition=REPEATED_OUTCOME_REFUSAL.condition.format(name=name),
        alternative=str(REPEATED_OUTCOME_REFUSAL.alternative).format(kinds=listed, verb=verb),
    )


def refuse_repeated_outcome(estimator: str, name: str) -> None:
    """Refuse a repeated outcome on a longitudinal estimator that has no per-horizon reduction.

    A kind in ``REPEATED_OUTCOME_KINDS`` fits a repeated outcome by one backward pass per
    horizon, each the end-of-study fit of the panel truncated after it.  A kind outside the
    set, such as :class:`SequentialIPW`, fits nothing until its own reduction and evidence exist,
    so it refuses here, before any learner, rather than fitting by inheritance.
    ``tests/unit/test_repeated_outcome_subclasses.py`` fits every concrete subclass of
    ``_SequentialEstimator`` on a repeated outcome and requires either this refusal or,
    for a kind in the set, an estimate and influence curve at each horizon equal to the
    end-of-study fit of the truncated panel.

    Parameters
    ----------
    estimator : str
        The estimator kind, ``"tmle"`` for :class:`LTMLE` itself.
    name : str
        The class name, for the message.

    Raises
    ------
    CapabilityError
        For every kind outside ``REPEATED_OUTCOME_KINDS``.
    """
    if estimator in REPEATED_OUTCOME_KINDS:
        return
    raise CapabilityError.from_refusal(repeated_outcome_refusal(name))


def _validate_joint_learner(
    joint_learner: Any,
    outcome_learner: Any,
    pseudo_learner: Any,
    joint_initial: str = "network",
    n_folds: int = 2,
) -> None:
    """Accept only a :class:`~cleverly.learners.torch.TDTransformer` itself in ``joint_learner=``.

    A subclass is refused as any other object is: it could keep ``fit_panel`` and
    ``predict_panel`` and override what they call (the causality probe, the training, the head
    reading), and ``sklearn.clone`` keeps the subclass.  A user network enters through
    ``TDTransformer(module=...)``.  A live torch module, optimizer or scheduler in a hook
    parameter is refused here, before any fit, as is ``outcome_learner`` or ``pseudo_learner``
    beside the joint learner.

    Parameters
    ----------
    joint_learner : object
        What ``joint_learner=`` received.
    outcome_learner : object
        What ``outcome_learner=`` received.
    pseudo_learner : object
        What ``pseudo_learner=`` received.
    joint_initial : {"network", "stack"}
        What ``joint_initial=`` received.  Under ``"stack"`` the two learners are accepted:
        they fit the recursion the network's sequential means are stacked with.
    n_folds : int
        The outer folds; the stack needs at least two.

    Raises
    ------
    TypeError
        For any object that is not a ``TDTransformer`` itself, or a live torch object in a
        hook.
    MethodConfigurationError
        For ``outcome_learner`` or ``pseudo_learner`` beside it under ``"network"``, or
        ``joint_initial="stack"`` without a joint learner.
    CapabilityError
        For ``joint_initial="stack"`` on one fold.
    ValueError
        For hooks that cannot be combined.
    """
    if joint_initial not in ("network", "stack"):
        raise ValueError(f"joint_initial must be 'network' or 'stack'; got {joint_initial!r}")
    if joint_learner is None:
        if joint_initial == "stack":
            raise MethodConfigurationError(
                "`joint_initial` combines the joint learner's sequential means with "
                "`outcome_learner`'s, and no `joint_learner` is set.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        return
    from ..learners.torch.transformer import TDTransformer, check_joint_hooks

    if type(joint_learner) is not TDTransformer:
        raise TypeError(
            "`joint_learner` takes a `TDTransformer`: the joint path needs the package's own "
            "training, head reading and causality probe. To use your own network, pass it as "
            "`TDTransformer(module=...)`."
        )
    if joint_initial == "network" and (outcome_learner is not None or pseudo_learner is not None):
        raise MethodConfigurationError(
            "`joint_learner` fits every node's sequential mean, so `outcome_learner` and "
            "`pseudo_learner` have nothing to fit. Pass one or the other.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if joint_initial == "stack" and int(n_folds) < 2:
        raise CapabilityError.from_refusal(
            Refusal(
                RefusalReason.INVALID_DECLARATION,
                '`joint_initial="stack"` chooses between candidates on their out-of-fold '
                "predictions, and a one-fold fit has none: both candidates would be scored in "
                'sample. Use n_folds >= 5, or joint_initial="network".',
            )
        )
    check_joint_hooks(joint_learner)


def refuse_unsupported(passed: Mapping[str, Any], *, where: str = "LTMLE") -> None:
    """Refuse a point-treatment keyword by name, saying what it would take to support it."""
    for name in passed:
        refusal = _REFUSED.get(name)
        if refusal is None:
            raise TypeError(
                f"{where} got an unexpected keyword argument {name!r}; see "
                "docs/user-guide/longitudinal.md for what a longitudinal fit supports"
            )
        condition = f"{name}= is not supported by a longitudinal fit: {refusal.condition}"
        raise CapabilityError.from_refusal(replace(refusal, condition=condition))


#: The one sentence a refused replay opens with.  It is a documented contract string --
#: ``docs/technical-reference/scope-and-refusals.md`` quotes it -- so it is written once
#: here and every refusal appends its stable codes to it.
_REPLAY_REFUSAL = "longitudinal truncation replay is unavailable: "


def _caught_refusal(prefix: str, error: Exception) -> Refusal:
    """The refusal of a wrapper that re-raises a caught error under a sentence of its own.

    Parameters
    ----------
    prefix : str
        The wrapper's sentence, which opens the condition.
    error : Exception
        The caught error. A cleverly error passes its reason code, alternative and roadmap
        item on, so the wrapper does not hide a code.

    Returns
    -------
    Refusal
        The inner record under the wrapper's sentence, or an
        ``INVALID_DECLARATION`` record when the caught error is not a cleverly error.
    """
    if isinstance(error, CleverlyError):
        inner = error.refusal
        return replace(inner, condition=prefix + inner.condition)
    text = str(error.args[0]) if error.args else str(error)
    return Refusal(RefusalReason.INVALID_DECLARATION, prefix + text)


def _refuse_replay(*codes: str, reason: RefusalReason) -> NoReturn:
    """Refuse a replay request, naming the stable omission codes that prevent it.

    Parameters
    ----------
    *codes : str
        Stable omission codes, in the order they are reported.
    reason : RefusalReason
        The reason code of the refusal. Every replay omission code is an
        ``INVALID_DECLARATION``.

    Raises
    ------
    CapabilityError
        Always. The prefix is the contract string documented under *Scope and refusals*.
    """
    raise CapabilityError(_REPLAY_REFUSAL + ", ".join(codes), reason=reason)


def _frozen_plans(plans: Sequence[Plan]) -> tuple[Plan, ...]:
    """Copy resolved plans so the recipe owns read-only arms nobody else can write.

    One implementation for the two moments a recipe takes ownership of its plans: when a
    fit builds it, and when a pickle restores it.  Written twice, the stored recipe and the
    fresh one differ in whether the arms a replay divides by can still be mutated in place.
    """
    retained: list[Plan] = []
    for plan in plans:
        values = plan.values
        if values.flags.writeable or not values.flags.owndata:
            # Arms a resolver made read-only and owns outright are kept as they are: no
            # cleverly code writes to them, so a copy would only hold them twice.
            values = np.array(values, copy=True)
            values.setflags(write=False)
        policy = tuple(None if entry is None else _frozen(entry) for entry in plan.policy)
        numerators = tuple(
            None if entry is None else _frozen(entry) for entry in plan.mtp_numerators
        )
        retained.append(replace(plan, values=values, policy=policy, mtp_numerators=numerators))
    return tuple(retained)


def _component_fingerprint(data: LongitudinalData) -> tuple[FloatArray, ...]:
    """The arrays a mixed node adds to the data fingerprint, and none without one.

    A mixed node's slot in :attr:`~cleverly.longitudinal.LongitudinalData.treatment` holds its
    presence only, so its component values and labels are digested here.
    """
    if not data.has_mixed_node:
        return ()
    values = tuple(block for block in data.component_values if block is not None)
    labels = np.asarray([repr(levels) for levels in data.component_levels], dtype=str)
    return (*values, labels)


def _frozen(array: FloatArray) -> FloatArray:
    """A read-only copy of ``array``."""
    copied = np.array(array, copy=True)
    copied.setflags(write=False)
    return copied


def _plan_fingerprint(plan: Plan) -> str:
    """Digest the arms a plan assigned this sample, and its policy densities when it has any.

    A plan without a policy node digests ``values`` alone, exactly as before policies
    existed, and so does a plan whose every policy node collapsed to a rule.  A policy
    plan's ``values`` hold the observed codes, so two policies with the same support would
    otherwise share a digest.  Each policy entry is digested in node order, and
    :func:`~cleverly.provenance.fingerprint_array` hashes a ``None`` entry as a marker, so
    moving a policy to another node changes the digest.
    """
    if not plan.has_policy:
        return fingerprint_array(plan.values)
    if not plan.has_mtp:
        return fingerprint_array(plan.values, *plan.policy)
    # A modified treatment policy's carry weights do not tell two policies apart -- every
    # deterministic policy at a continuous node carries a column of ones -- so its assigned
    # doses and level maps are digested too.
    targets = [dose for doses in plan.policy_targets if doses is not None for dose in doses]
    maps = [
        codes.astype(float)
        for branches in plan.mtp_assignments
        if branches is not None
        for _, codes in branches
    ]
    return fingerprint_array(plan.values, *plan.policy, *targets, *maps)


def _truncated_cells(unbounded: FloatArray, bounded: FloatArray) -> BoolArray:
    """Which cumulative cells a bound replaced, over whatever shape the caller hands in.

    The one expression every truncation diagnostic agrees on: a cell is truncated when the
    bounded cumulative probability differs from the raw product that produced it.
    :func:`_clipped_prefix` hands in one node's column, and :func:`_consumed_prefixes` hands
    in a whole ``(n, T)`` matrix.

    Parameters
    ----------
    unbounded : FloatArray
        Raw cumulative probabilities, before ``g_bounds``.
    bounded : FloatArray
        Cumulative probabilities after ``g_bounds``, of the same shape.

    Returns
    -------
    BoolArray
        One flag per cell, true where the bound replaced the raw product.
    """
    return np.asarray(unbounded != bounded)


def _clipped_prefix(
    unbounded: FloatArray, bounded: FloatArray, time: int, rows: BoolArray
) -> BoolArray:
    """Which of ``rows`` had node ``time``'s cumulative prefix replaced by a bound.

    One comparison, in :func:`_truncated_cells`, and three diagnostics that select different
    cells from it.  :meth:`LongitudinalResult._max_truncated` and
    :meth:`LTMLE._warn_on_truncation` pass the pair the fit retained.
    :func:`_score_cell_truncation_counts` rebuilds the same out-of-fold pair at each
    requested bound.  It is the one mechanism a per-regimen recursion divides by, on a
    cross-fitted fit and a single-fold one alike.

    Parameters
    ----------
    unbounded : FloatArray
        ``(n, T)`` raw cumulative probabilities, before ``g_bounds``.
    bounded : FloatArray
        ``(n, T)`` cumulative probabilities after ``g_bounds``.
    time : int
        One-based node index.
    rows : BoolArray
        The rows to report on.

    Returns
    -------
    BoolArray
        One flag per selected row, true where the bound replaced the raw prefix.
    """
    return _truncated_cells(unbounded[:, time - 1], bounded[:, time - 1])[rows]


@dataclass(frozen=True)
class _HazardReplay:
    """The settings a hazard replay re-targets the retained initial hazards with."""

    levels: tuple[Plan, ...]
    algorithm: HazardAlgorithm
    step_size: float
    #: The ``alpha`` of the fit, a number or ``"auto"``, resolved again at each replay.
    alpha: float | str
    max_iter: int
    tol: float
    #: The separable interventions of the fit, empty on a fit without one.
    separable: tuple[SeparablePlan, ...] = ()


@dataclass(frozen=True)
class _LongitudinalReplayRecipe:
    """Unfitted state required to repeat the bound-dependent recursion."""

    plans: tuple[Plan, ...]
    outcome_learner: Learner | None
    pseudo_learner: Learner | None
    #: The targeting settings of a TMLE fit.  ``None`` on an SDR fit, which fits no
    #: fluctuation.  ``alpha`` is a number or ``"auto"``, which a replay resolves again.
    alpha: float | str | None
    max_iter: int | None
    tol: float | None
    n_jobs: int
    prefix_pair: tuple[FloatArray, FloatArray] | None = None
    omissions: tuple[str, ...] = ()
    #: Whether the fit projected each curve with ``isotonic=True``.
    isotonic: bool = False
    #: The hazard targeting settings, ``None`` on an iterated-mean fit.  A hazard replay
    #: re-targets the retained initial hazards and refits no learner.
    hazard: _HazardReplay | None = None
    #: ``"tmle"``, ``"sdr"``, ``"ipsi"``, ``"gcomp"`` or ``"ipw"``: which recursion a replay
    #: repeats.
    estimator: str = "tmle"
    #: The stopping rule of a TMLE fit's node solves, ``"relative"`` unless the fit declared one.
    stopping: str = "relative"
    #: The step bound of a TMLE fit's node solves, ``None`` unless the fit declared one.
    step_bound: float | None = None
    #: Whether a bounded step searches its length.
    step_search: bool = True
    #: Which iterate of each node's walk a TMLE fit reports: ``"last"``, or ``"best"``.
    iterate: str = "last"
    #: The IPW normalization, ``None`` on every other estimator.
    normalization: str | None = None
    #: Whether every regression a baseline estimator reads is a GLM, which decides its
    #: status.  Always ``True`` on a targeted fit, which does not read it.
    parametric: bool = True
    #: The resolved node bounds of a TMLE fit by cause, ``None`` unless the fit declared any.
    #: A replay refits the bounded nodes with the same bounds.
    node_bounds: dict[str | None, dict[int, NodeBound]] | None = None
    #: ``None`` when a constant node takes the boundary-node supplement, else the key of
    #: :data:`~cleverly._inference_status.BOUNDARY_NODE_OUT_OF_REACH` that keeps the
    #: constant-node status (:meth:`_SequentialEstimator._boundary_reach`). A replay reads it,
    #: so it stamps what the fit stamped.
    boundary_reach: str | None = None

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a persisted recipe, then retake ownership of its plan matrices.

        Pickle restores each plan matrix as a fresh writeable array, so the recipe freezes
        them again, as it does at construction.

        Parameters
        ----------
        state : dict of str to Any
            The instance dictionary the pickle carries.
        """
        self.__dict__.update(state)
        object.__setattr__(self, "plans", _frozen_plans(self.plans))
        if self.hazard is not None:
            object.__setattr__(
                self, "hazard", replace(self.hazard, levels=_frozen_plans(self.hazard.levels))
            )


def _replay_random_state_omissions(learners: Sequence[Learner]) -> tuple[str, ...]:
    """Return stable reasons the recursive learner templates cannot replay exactly.

    A :class:`SuperLearner` seeds its library at fit with
    :func:`~cleverly.learners._fitting.seed_unset` and its own ``random_state``, so the audit
    reads each library member as that function returns it: the audit accepts exactly the
    ``None`` seeds the fit replaces, and refuses one it does not reach (a ``None`` held in a
    list or dict parameter, which ``get_params(deep=True)`` does not expand).
    """

    omissions: list[str] = []

    def classify(value: Any) -> None:
        if value is None:
            omissions.append(LONGITUDINAL_REPLAY_RANDOM_STATE_UNSEEDED)
        elif isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            omissions.append(LONGITUDINAL_REPLAY_RANDOM_STATE_NON_INTEGER)

    seen: set[int] = set()

    def as_fitted(entry: Any, seed: Any) -> Any:
        """A library entry as the ensemble's fit seeds it; the name of a pair is dropped."""
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
            entry = entry[1]
        return seed_unset(entry, seed)

    def visit(value: Any) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, Mapping):
            for item in value.values():
                visit(item)
            return
        if isinstance(value, (tuple, list)):
            for item in value:
                # Named Super Learner candidates are ``(name, estimator)`` pairs; the
                # string is harmless and the estimator is reached on the next item.
                visit(item)
            return
        get_params = getattr(value, "get_params", None)
        if not callable(get_params):
            return
        params = get_params(deep=False)
        for name, item in params.items():
            if name == "random_state":
                classify(item)
            elif isinstance(value, SuperLearner) and name == "library" and item is not None:
                visit([as_fitted(entry, params.get("random_state")) for entry in item])
            else:
                visit(item)

    for learner in learners:
        visit(learner)
    return tuple(dict.fromkeys(omissions))


def _replay_recipe(
    plans: Sequence[Plan],
    outcome_learner: Learner,
    pseudo_learner: Learner,
    *,
    alpha: float | str | None,
    max_iter: int | None,
    tol: float | None,
    n_jobs: int,
    estimator: str = "tmle",
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    normalization: str | None = None,
    node_bounds: dict[str | None, dict[int, NodeBound]] | None = None,
) -> _LongitudinalReplayRecipe:
    """Freeze resolved plans and clone the unfitted recursive learner specifications.

    No ``random_state``: the recursion takes none.  What makes a replay deterministic is
    the cloned learner templates, which :func:`_replay_random_state_omissions` audits, and
    the fit's own seed is already recorded on
    :attr:`LongitudinalConfig.random_state` for the reader who wants it.
    """

    learners: list[Learner | None] = []
    omissions: list[str] = []
    for learner in (outcome_learner, pseudo_learner):
        try:
            learners.append(clone(learner))
        except Exception:
            learners.append(None)
            omissions.append(LONGITUDINAL_REPLAY_LEARNER_UNCLONABLE)
    omissions.extend(
        _replay_random_state_omissions([item for item in learners if item is not None])
    )
    return _LongitudinalReplayRecipe(
        plans=_frozen_plans(plans),
        outcome_learner=learners[0],
        pseudo_learner=learners[1],
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        n_jobs=n_jobs,
        omissions=tuple(dict.fromkeys(omissions)),
        estimator=estimator,
        stopping=stopping,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
        normalization=normalization,
        node_bounds=node_bounds,
    )


def _known_declarations(data: LongitudinalData) -> tuple[tuple[str, int, str], ...]:
    """The ``(role, node, column)`` of each factor whose declared value the fit divides by.

    ``role`` is ``"treatment"`` or ``"censoring"`` and ``node`` the 1-based node index. A
    declaration read in the sample beside weights that tilt the law is not one: its factor is
    estimated from it (:func:`~cleverly.data.known_mechanism.tilted_treatment_at`).
    """
    if data.known_mechanisms is None:
        return ()
    declared: list[tuple[str, int, str]] = []
    for time in range(1, data.n_times + 1):
        if not data.is_held_node(time) and divided_treatment_at(data, time) is not None:
            declared.append(("treatment", time, data.decision_name(time)))
        if data.censoring_names and divided_censoring_at(data, time) is not None:
            declared.append(("censoring", time, data.censoring_names[time - 1]))
    return tuple(declared)


def _known_factors(data: LongitudinalData) -> tuple[str, ...]:
    """The treatment and censoring columns whose declared factor the fit divides by."""
    return tuple(column for _, _, column in _known_declarations(data))


def _known_nodes(data: LongitudinalData) -> tuple[str, ...]:
    """The support qualifiers of the declared factors: ``known_<role>@<node>``.

    The support key holds the role and node index, never the column name, so a fit's label
    does not depend on what the user called the columns. The node is the loop index, not a
    value parsed from a generated name such as ``time>=g``, whose ``g`` is a grid value.
    """
    return tuple(f"known_{role}@{node}" for role, node, _ in _known_declarations(data))


#: A count of :func:`~cleverly._design_width.node_columns`, or ``"unread"``.
_Columns = float | Literal["unread"] | None


@dataclass(frozen=True)
class LongitudinalConfig:
    """A snapshot of the settings a longitudinal fit actually used."""

    family: str
    n_times: int
    #: The outcome column(s): one name for an end-of-study outcome, one per node for a
    #: survival one.  Which it is decides what the fit reports, so it belongs in the
    #: record of what the fit did rather than being recoverable only from the names.
    outcome_names: tuple[str, ...]
    #: The horizons reported, ``(T,)`` on an end-of-study fit.
    horizons: tuple[int, ...]
    #: The absorbing causes reported, empty unless the fit declared competing risks.
    #: Beside :attr:`outcome_names` for the same reason: which of the three parameters a
    #: fit answers is a statement it made, and belongs in the record of what it did.
    causes: tuple[str, ...]
    regimens: tuple[RegimenSpec, ...]
    reference: str
    n_folds: int
    #: The cumulative bound pair the fit ran at: ``g_bounds_spec`` resolved at the panel's
    #: effective size, or the pair a parent fit froze.
    g_bounds: tuple[float, float]
    #: ``"auto"`` when the fit was asked for the sample-size rule, else :attr:`g_bounds`.
    g_bounds_spec: Literal["auto"] | tuple[float, float]
    q_bounds: tuple[float, float] | None
    alpha_sig: float
    random_state: int | None = None
    #: The separable interventions reported beside :attr:`regimens`, empty on a fit
    #: without one.
    separable: tuple[SeparablePlan, ...] = ()
    #: ``(label, digest)`` per regimen, digesting the ``(n, T)`` arms it assigned *this*
    #: sample.  A static plan is already stated in full by its ``1/0``; a rule is not, and
    #: two different rules would otherwise report identically and carry an identical
    #: provenance record -- ``1{L2 > 0}`` and ``1{L2 > 5}`` are different parameters.
    #: Digesting the resolved matrix rather than the callable is what makes this possible
    #: at all: a closure has no stable fingerprint, and the arms are what the fit used.
    plan_fingerprints: tuple[tuple[str, str], ...] = ()
    #: The working model's terms and link, ``None`` on a fit that declared none.
    msm_terms: tuple[str, ...] | None = None
    msm_link: str | None = None
    #: A digest of the *evaluated* design and weights.  A design is a closure and has no
    #: stable fingerprint; the arrays are what the fit was handed, which is the same
    #: reasoning :attr:`plan_fingerprints` rests on.
    msm_fingerprint: str | None = None
    #: ``(label, nodes)`` per regimen with a policy node whose density was one-hot on every
    #: reachable row.  Such a node was resolved as the rule it equals, and the fit ran that
    #: rule's code.  Empty when no policy node collapsed.
    policy_point_mass_nodes: tuple[tuple[str, tuple[int, ...]], ...] = ()
    #: The column of the one baseline decision a held design carries over every node, and
    #: ``None`` on a design with one decision per node.
    held_treatment: str | None = None
    #: The grid times of a container built from a time and an event column, else ``None``.
    time_grid: tuple[float, ...] | None = None
    #: The settings line of a container built from a long panel
    #: (:meth:`~cleverly.longitudinal.PanelLayout.describe`), else ``None``.
    panel: str | None = None
    #: The treatment and censoring columns whose factor the data declares known
    #: (:attr:`~cleverly.longitudinal.LongitudinalData.known_mechanisms`), in node order.
    #: Each fits no learner and is not truncated.  Empty on a fit that declares none.
    known_factors: tuple[str, ...] = ()
    #: How a survival curve is modelled: ``"iterated_mean"`` (one backward recursion per
    #: horizon) or ``"hazard"`` (targeted cause-specific hazards).
    survival_model: str = "iterated_mean"
    #: The hazard targeting algorithm: ``"iterative"`` (per horizon) or ``"one_step"``.
    targeting: str = "iterative"
    #: The first step of a one-step walk.  Recorded, and unused, under ``"iterative"``.
    step_size: float = 1e-3
    #: Whether each curve's reported levels and band limits were projected onto
    #: non-decreasing curves.
    isotonic: bool = False
    #: The declared node bounds on the reported outcome scale, as
    #: ``(cause, grid time, lower, upper)`` in declaration order.  ``cause`` is ``None`` unless
    #: the fit declared competing risks.  Empty on a fit that declared none.
    node_bounds: tuple[tuple[str | None, float, float, float], ...] = ()
    #: ``"tmle"`` for :class:`LTMLE`, ``"sdr"`` for :class:`SDR`, ``"ipsi"`` for
    #: :class:`IPSI`, ``"gcomp"`` for :class:`SequentialGComputation`, ``"ipw"`` for
    #: :class:`SequentialIPW` and ``"parametric_gformula"`` for :class:`ParametricGFormula`.
    estimator: str = "tmle"
    #: How many independent draws of the cross-fitting split the fit combined by their
    #: median.  ``1`` is an ordinary fit.
    repeats: int = 1
    #: The seed of every multiplier draw behind the simultaneous band.  ``random_state``
    #: when that is an integer, a fresh seed recorded here when ``random_state=None`` and
    #: ``repeats > 1``, and ``None`` otherwise.
    multiplier_seed: int | None = None
    #: The IPW normalization, ``"hajek"`` or ``"horvitz_thompson"``, and ``None`` on every
    #: other estimator.
    normalization: str | None = None
    #: The most columns beside the treatment's that a node hazard and a censoring node fit
    #: (:func:`~cleverly._design_width.node_columns`), counted when the fit ran. ``None`` where
    #: every learner is known to build none, infinite where they cannot be read, and
    #: ``"unread"`` on a fit without a hazard model.
    hazard_columns: _Columns = "unread"
    censoring_columns: _Columns = "unread"

    #: Which parameter the outcome declaration made the fit answer: ``"end_of_study"`` (a
    #: mean), ``"survival"`` (a risk curve), ``"competing"`` (an incidence curve per cause)
    #: or ``"repeated"`` (a curve of means).  The report reads this rather than counting
    #: :attr:`outcome_names`, because a survival and a repeated outcome both name a column
    #: per node.
    outcome_kind: OutcomeKind = "end_of_study"

    #: The support key the fit was classified under, read before any learner ran.
    support_key: SupportKey | None = None
    #: The variance of the reported intervals: ``"influence_curve"``, or
    #: ``"policy_weighted"`` for the larger of that and the policy-weighted variance.
    variance: str = "influence_curve"
    #: The route each continuous node's policy ratio was estimated by, and the rule that
    #: chose it; ``None`` on a fit with no continuous or vector node.
    ratio_route: RatioRoute | None = None


@dataclass(frozen=True)
class LongitudinalRepeat:
    """One draw of the cross-fitting split of a longitudinal fit, and what it produced.

    A fit of one split holds it in :attr:`LongitudinalResult.repeats`. A fit with ``repeats=R``
    above 1 keeps ``R`` of these for its own calculations, and the attribute gives each split's
    points and fitted objects without an interval, test or caution.
    Read the cautions on the combined estimates.
    Each is the complete single-draw fit at its own fold assignment and seed, so draw ``r``
    equals the single split that ``repeats=1`` draws at ``random_state=seed`` in every number and
    status, also at two to four folds, where a fit of one split is refused. On a refit with
    ``frozen_folds`` the seed does not draw the split, which :attr:`folds` holds.

    Parameters
    ----------
    folds : Folds
        The realized outer-fold assignment of the draw.
    seed : int or None
        The seed of the draw's split.  On a fit with ``repeats > 1`` every learner of the
        draw receives it too.  ``None`` only on an in-sample fit.
    fits : dict of str to RegimenFit
        The draw's sequential fits by regimen, cause and horizon.
    mechanism : Mechanism
        The draw's fitted treatment and observation mechanisms.
    estimates : dict of str to ParameterEstimate
        Every estimate the draw reports, with its influence curve and its own status. It is an
        input of the combination and not a result to report: its interval reads one split, and
        its label follows the combined fit, which is what the studies measured.
    replay_recipe : object
        The draw's unfitted learner templates and resolved plans, for a truncation replay.
    msm_fits : tuple of MSMRegimenFit
        The draw's projection fits by cause, empty without a working model.
    fold_mechanisms : tuple of FoldMechanism
        The draw's per-fold mechanisms on a cross-fitted SDR or IPSI fit, empty otherwise.
    isotonic_moves : tuple of tuple
        The levels an ``isotonic=True`` projection moved, as
        ``(regimen, cause, horizon, before, after)``.
    initial_hazards : InitialHazards or None
        The initial cause-specific hazards of a ``survival_model="hazard"`` fit.
    learned_regimen : LearnedRegimenRecord or None
        The fold rules of a :class:`~cleverly.longitudinal.LearnedRegimen` fit, and ``None``
        on every other fit.
    joint : JointFit or None
        On a ``joint_learner=`` fit, the stitched untargeted initial fit of every regimen and
        horizon and each fold's network training record
        (:mod:`cleverly.longitudinal.joint`); the head-supplied factors live in ``mechanism``.
        The fitted networks are kept only under ``keep_learners=True``, in
        ``fitted_learners``.  ``None`` on every other fit.
    fitted_learners : FittedLearners or None
        The draw's fitted fold learners under ``keep_learners=True``
        (:class:`~cleverly.learners.kept.FittedLearners`), and ``None`` when nothing was kept.
    at_risk_mechanism : Mechanism or None
        On a collaborative survival fit, the full-set candidate mechanism, which the at-risk
        positivity check reads in place of the selected :attr:`mechanism`
        (:func:`~cleverly.longitudinal.collaborative.full_set_mechanism`).  ``None`` on
        every other fit, whose check reads :attr:`mechanism`.
    replaced_components : dict of (str, int) to Support
        Original support of each contrast component changed to follow its draw's level,
        keyed by contrast name and position.
    replaced_support : dict of str to Support
        The draw's original record for an estimate updated by the report
        (:func:`~cleverly.inference.influence.carry_support`). A truncation replay starts from
        it, because each bound has its own sparse-history counts.
    """

    folds: Folds
    seed: int | None
    fits: dict[str, RegimenFit]
    mechanism: Mechanism
    estimates: dict[str, ParameterEstimate]
    replay_recipe: _LongitudinalReplayRecipe
    msm_fits: tuple[MSMRegimenFit, ...] = ()
    fold_mechanisms: tuple[FoldMechanism, ...] = ()
    isotonic_moves: tuple[tuple[str, str | None, int, float, float], ...] = ()
    initial_hazards: InitialHazards | None = None
    learned_regimen: LearnedRegimenRecord | None = None
    joint: JointFit | None = None
    fitted_learners: FittedLearners | None = field(default=None, repr=False, compare=False)
    at_risk_mechanism: Mechanism | None = None
    replaced_support: dict[str, Support] = field(default_factory=dict)
    replaced_components: dict[tuple[str, int], Support] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LongitudinalSplit:
    """Descriptive results and fitted objects from one split."""

    folds: Folds
    seed: int | None
    fits: dict[str, RegimenFit]
    mechanism: Mechanism
    estimates: dict[str, SplitPoint]
    msm_fits: tuple[MSMRegimenFit, ...] = ()
    fold_mechanisms: tuple[FoldMechanism, ...] = ()
    isotonic_moves: tuple[tuple[str, str | None, int, float, float], ...] = ()
    initial_hazards: InitialHazards | None = None
    learned_regimen: LearnedRegimenRecord | None = None
    joint: JointFit | None = None
    fitted_learners: FittedLearners | None = field(default=None, repr=False, compare=False)
    at_risk_mechanism: Mechanism | None = None
    context: str = field(default="one split", init=False)


def _component_support(
    before: Mapping[str, ParameterEstimate],
    after: dict[str, ParameterEstimate],
    counts: Mapping[str, float],
) -> dict[tuple[str, int], Support]:
    """Update only the support of named copies and return the records needed to undo it."""
    originals: dict[tuple[str, int], Support] = {}

    def updated(part: ParameterEstimate, index: int) -> ParameterEstimate:
        prior = before.get(part.name)
        if prior is None or prior.support._ordinary == after[part.name].support._ordinary:
            return part
        support = after[part.name].support._ordinary
        if part.support._ordinary != prior.support._ordinary:
            # An independent reason on this copy survives the history check.
            count = counts.get(part.name)
            if count is None:
                return part
            note = uncorrected_arm_note(
                count,
                _arm_leverage.ARM_SUPPORT_FLOOR,
                _HISTORY_ROWS,
                corrected=bool(prior.deciding),
            )
            if note is None:
                return part
            support = with_sparse_note(part, note, counted=not math.isnan(count)).support._ordinary
        originals[name, index] = part.support._ordinary
        return replace(part, support=support)

    for name, estimate in after.items():
        if estimate.components is not None:
            left, right = estimate.components
            parts = updated(left, 0), updated(right, 1)
            if parts[0] is not left or parts[1] is not right:
                after[name] = replace(estimate, components=parts)
    return originals


def _following_report(
    draw: LongitudinalRepeat, reported: Mapping[str, ParameterEstimate]
) -> LongitudinalRepeat:
    """``draw`` with no supported estimate where the report's is experimental."""
    carried = carry_support(draw.estimates, reported)
    return replace(
        draw,
        estimates=carried,
        replaced_components=_component_support(draw.estimates, carried, {}),
        replaced_support={
            name: estimate.support._ordinary
            for name, estimate in draw.estimates.items()
            if carried[name].support._ordinary != estimate.support._ordinary
        },
    )


def _own_estimates(draw: LongitudinalRepeat) -> dict[str, ParameterEstimate]:
    """The estimates of ``draw`` with the support records it had before the report's."""
    own = {
        name: replace(estimate, support=draw.replaced_support.get(name, estimate.support._ordinary))
        for name, estimate in draw.estimates.items()
    }
    for (name, index), support in draw.replaced_components.items():
        parts = own[name].components
        assert parts is not None
        restored = replace(parts[index], support=support)
        pair = (parts[0], restored) if index else (restored, parts[1])
        own[name] = replace(own[name], components=pair)
    return own


@contextmanager
def _draw_frame(
    handle: DrawHandle | None, folds: Folds, owner: object
) -> Iterator[DrawHandle | None]:
    """The keeping frame of one draw: the one its tuners opened, else a new one."""
    if handle is not None:
        with reopened(handle):
            yield handle
        return
    with keeping_draw(folds, owner) as kept:
        yield kept


class _DrawOutcome(NamedTuple):
    """What :meth:`_SequentialEstimator._fit_draw` hands back to :meth:`fit`."""

    draw: LongitudinalRepeat
    #: The parameter index of the draw, ``None`` when the fit has no such index.
    parameter_index: dict[str, tuple[str, str | None, int]] | None
    #: The plans with any policy numerator attached.
    plans: tuple[Plan, ...]
    #: The fit status the draw stamped on its estimates.
    status: InferenceStatus
    #: The estimates before an isotonic projection moved a level, ``None`` when none moved.
    unprojected: dict[str, ParameterEstimate] | None
    #: The names, estimates and contributing fits of the draw.
    reported: _Reported
    #: The outcome, pseudo-outcome, treatment and censoring learners the draw resolved.
    learners: tuple[Learner, Learner, Learner, Learner]
    #: Whether the draw fitted the hazard model.
    hazard: bool


class _HazardBlock(NamedTuple):
    """What :meth:`_SequentialEstimator._hazard_block` hands back to :meth:`_fit_draw`."""

    #: The mechanism the result reports and the diagnostics read.
    mechanism: Mechanism
    #: The targeted fits, keyed by :func:`_fit_key`.
    fits: dict[str, RegimenFit]
    #: The initial cause-specific hazards.
    initial: InitialHazards
    #: The replay recipe, with the hazard replay attached.
    replay_recipe: _LongitudinalReplayRecipe
    #: The plans, with any policy numerator attached.
    plans: tuple[Plan, ...]
    #: What :meth:`_SequentialEstimator._parametric` answered.
    parametric: bool
    #: One projection per cause of a working-model fit, empty without one.
    msm_fits: tuple[MSMRegimenFit, ...] = ()
    #: The mechanism the at-risk positivity check reads in place of :attr:`mechanism`: a
    #: collaborative fit's full-set candidate, ``None`` on every other fit.
    at_risk_mechanism: Mechanism | None = None


def _tuned_regimen(regimen: Any) -> bool:
    """Whether ``regimen`` holds a data-tuned cap or a fitted policy."""
    return declares_data_dependent((regimen,))


@dataclass(frozen=True)
class _UnresolvedPlan:
    """A tuned regimen in a preview, which resolves no plan because it fits no tuner."""

    label: str


def _tuner_label(regimens: Sequence[Any]) -> str:
    """The first learner-backed boundary's learner, named as a summary names it."""
    from ..interventions.policy import tuned_maps
    from ..interventions.tuning import SupportBoundary

    for regimen in regimens:
        for node in getattr(regimen, "plan", ()):
            for _, tuned, _ in tuned_maps(node):
                cap = tuned.cap
                if isinstance(cap, SupportBoundary) and not cap.finite_dimensional:
                    return learner_name(cap.learner)
    return learner_name(None)


#: What a memory guard of this module predicts, by the guard that ran.
_MemoryPrediction: TypeAlias = (
    _memory_guard.Prediction
    | _memory_guard.SelectionPrediction
    | _baseline_memory.BaselinePrediction
)


def _memory_note(prediction: _MemoryPrediction) -> str:
    """The planned-fit preview's note on the prediction its memory guard checks."""
    if isinstance(prediction, _baseline_memory.BaselinePrediction):
        return _baseline_memory.baseline_note(prediction)
    if isinstance(prediction, _memory_guard.SelectionPrediction):
        return _memory_guard.selection_note(prediction)
    return _memory_guard.preview_note(prediction)


class _Preflight(NamedTuple):
    """What :meth:`_SequentialEstimator._preflight` resolves before the first learner."""

    prepared: LongitudinalData
    #: The learned regimen, ``None`` without one.
    learned: Any
    separable: tuple[SeparablePlan, ...]
    regimens: tuple[Any, ...]
    reference: RegimenSpec
    #: The resolved plans; ``None`` in a preview of a tuned cap, which fits no tuner.
    plans: tuple[Plan, ...] | None
    tuned_folds: Folds | None
    draws: list[tuple[Folds, int | None]]
    policy_available: bool
    multiplier_seed: int | None
    scaler: OutcomeScaler
    bounds: tuple[float, float]
    resolved_bounds: dict[str | None, dict[int, NodeBound]] | None
    declared_bounds: Any
    horizons: tuple[int, ...]
    #: The estimator that ran the checks: a copy with ``ratio`` resolved where it was ``None``.
    estimator: Any
    #: The memory guard's prediction the call was admitted with (X106 J2d); ``None`` for an
    #: estimator or a bootstrap replicate the guard does not check.
    memory: _MemoryPrediction | None = None
    #: The keeping draw the first draw's tuned caps were fitted in, under
    #: ``keep_learners=True``; the draw's fit files into it too.
    first_draw: DrawHandle | None = None


@dataclass(frozen=True)
class LongitudinalResult(IntervalCheckMixin, Mapping[str, ParameterEstimate]):
    """Store estimates and fitted artifacts for longitudinal regimens.

    Behaves as a mapping from parameter name to
    :class:`~cleverly.inference.ParameterEstimate`, so ``result["ey_regimen[always]"]``
    and ``for name in result`` both work.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        Estimates keyed by stable parameter alias. Each declares the fit status, which
        :attr:`inference_status` returns, or a parameter status such as
        ``"constant_node_plugin"``.
    data : LongitudinalData
        Validated time-ordered study data.
    config : LongitudinalConfig
        Normalized sequential-estimator configuration.
    scaler : OutcomeScaler
        Transformation between observed and targeting scales.
    provenance : Provenance
        Runtime, dependency, and data fingerprints.  The fold fingerprint covers every
        draw of the split, in order.
    simultaneous : SimultaneousBands or None
        Joint confidence bands. ``None`` on a fit whose status supplies no inference.
    parameter_index : dict or None
        Structured regimen, cause, and horizon index.
    msm : RegimenMSM or None
        Evaluated working model. Its ``functions_kind`` records whether the source design
        and projection weights passed their declaration checks.
    identified_effect : IdentifiedEffect or None
        Causal question and identifying assumptions.
    method : EstimationMethod or None
        Typed public method configuration.
    parameter_keys : dict of str to ParameterKey
        Structured identities for reported aliases.
    fitted_method : str
        Method identity stamped by the estimator.
    bootstrap : BootstrapResult or None
        The full-refit bootstrap draws, when ``n_bootstrap > 0`` was requested.
    _repeats : tuple of LongitudinalRepeat
        One complete fit per draw of the cross-fitting split, in fit order.  One draw on
        an ordinary fit.  With two or more, :attr:`estimates` holds their median, and
        :meth:`contrast`, :meth:`ratio`, :meth:`rmst`, :meth:`rmtl`,
        :meth:`incidence_total` and :meth:`covariance` compute in every draw and combine.
    bootstrap_band : BootstrapBand or None
        The studentized bootstrap sup-t band over the estimates that supply inference.
        ``None`` without a bootstrap, with ``simultaneous=False``, or with fewer than two
        such estimates.
    simulation : GFormulaReport or None
        On a :class:`ParametricGFormula` fit, what the forward simulation drew: the draws, the
        models, the Monte Carlo share of each parameter and the fixed-dose model reliance.
        ``None`` on every other fit.  Keyword-only.
    selection : dict of tuple to SurvivalSelection or None
        On a :class:`~cleverly.longitudinal.collaborative.SurvivalCTMLE` fit, the
        collaborative selection of each ``(arm label, horizon)``: its path, its
        cross-validated risk and the move count it chose.  ``None`` on every other fit.
        Keyword-only.
    drift : dict of tuple to DriftRecord or None
        On a :class:`~cleverly.longitudinal.drift.SurvivalDRTMLE` fit, the drift correction
        of each ``(arm label, horizon)``: its loop, its held factors and its regressions.
        ``None`` on every other fit.  Keyword-only.
    estimator : object or None
        The estimator settings the fit ran under, with no bootstrap and no simultaneous
        band, which a refutation refits.  ``None`` on a result built by hand.  Keyword-only.
    fit_warnings : tuple of FitWarning
        The package warnings the fit raised, in first-seen order. Set by the fit entry
        point.  Keyword-only.
    restricted_horizons : tuple of float
        The restriction times of the fit's ``restricted_horizons=``, as given.
        Empty on a fit that declared none.  Keyword-only.
    restricted_index : dict of str to tuple
        ``name -> (regimen, versus, cause, node, measure)`` for every stored restricted
        mean: the regimen, the second regimen of a difference or ``None``, the cause of an
        RMTL or ``None``, the node index ``m`` of the restriction time ``g_m``, and ``"rmst"`` or
        ``"rmtl"``.  :meth:`rmst` and :meth:`rmtl` look a stored estimate up by this key.
        Keyword-only.
    restricted_weights : dict of str to tuple
        ``name -> (constant, weights)`` for every stored restricted mean: the constant and
        the weight of each reported risk in its sum.  Keyword-only.

    Attributes
    ----------
    assessment_cache : AssessmentCache
        Saved diagnostic and sensitivity outputs. Not a constructor argument, so every
        constructed result owns its own cache. Persistence restores the mapping without
        the constructor.
    inference_status : str
    fits : dict of str to RegimenFit
    mechanism : Mechanism
    folds : Folds
    msm_fits : tuple of MSMRegimenFit
    fold_mechanisms : tuple of FoldMechanism
    replay_recipe : object
    isotonic_moves : tuple of tuple
    initial_hazards : InitialHazards or None
    n_repeats : int
    split_plan : SplitPlan

    See Also
    --------
    cleverly.estimators.TMLEResult : The same contract for a point-treatment fit.
    cleverly.RegimeContrast : The estimand a study declares to get this contrast.
    cleverly.LongitudinalTreatment : The design that names these nodes.
    LongitudinalResult.ratio : The risk ratio or odds ratio of two regimens.
    LongitudinalResult.rmst : The restricted mean survival time of a regimen.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.longitudinal import LTMLE
    >>> frame, _ = make_longitudinal(n=200, seed=0)
    >>> result = LTMLE(
    ...     {"always": 1, "never": 0},
    ...     n_folds=5,
    ...     random_state=0,
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     censoring_learner=LogisticRegression(max_iter=1000),
    ... ).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )

    The regimen means and their contrast are keyed by the labels the regimens were
    declared under:

    >>> sorted(result.estimates)
    ['ate_regimen[never vs always]', 'ey_regimen[always]', 'ey_regimen[never]']
    >>> low, high = result["ey_regimen[always]"].ci
    >>> low < high
    True
    """

    estimates: dict[str, ParameterEstimate]
    data: LongitudinalData
    config: LongitudinalConfig
    scaler: OutcomeScaler
    provenance: Provenance
    simultaneous: SimultaneousBands | None = None
    #: ``name -> (regimen, cause, horizon)`` for every reported parameter, composed when
    #: the name was built.  Empty on an end-of-study fit, which has neither index.
    #: ``None`` on a working-model fit, whose parameters are indexed by *term*.
    parameter_index: dict[str, tuple[str, str | None, int]] | None = None
    #: The working model this fit projected onto, ``None`` if it declared none.
    msm: RegimenMSM | None = None
    #: Causal-workflow metadata, present on every result created through CausalStudy.
    identified_effect: Any = None
    method: Any = None
    parameter_keys: dict[str, Any] = field(default_factory=dict)
    fitted_method: str = "tmle"
    #: Assessment results keyed by operation and normalized arguments. Persistence writes
    #: this alongside the sequential artifacts it was computed from.
    #:
    #: ``init=False`` for the reason :attr:`cleverly.estimators.TMLEResult
    #: .assessment_cache` gives: the key names the operation and its arguments and not
    #: the result, so a mapping handed to the constructor by ``dataclasses.replace``
    #: would answer for a fit that never produced it.
    assessment_cache: AssessmentCache = field(default_factory=AssessmentCache, init=False)
    #: The full-refit bootstrap draws, ``None`` unless ``n_bootstrap > 0``.  A replayed
    #: fit never reruns the bootstrap.
    bootstrap: BootstrapResult | None = None
    #: On a :class:`ParametricGFormula` fit, what the forward simulation drew: the draws, the
    #: models, the Monte Carlo share of each parameter and the fixed-dose model reliance.
    #: ``None`` on every other fit.
    simulation: GFormulaReport | None = field(default=None, kw_only=True)
    #: On a :class:`~cleverly.longitudinal.collaborative.SurvivalCTMLE` fit, the selection
    #: record of each ``(arm label, horizon)``.  ``None`` on every other fit.
    selection: dict[tuple[str, int], SurvivalSelection] | None = field(default=None, kw_only=True)
    #: On a :class:`~cleverly.longitudinal.drift.SurvivalDRTMLE` fit, the drift record of
    #: each ``(arm label, horizon)``.  ``None`` on every other fit.
    drift: dict[tuple[str, int], DriftRecord] | None = field(default=None, kw_only=True)
    #: The estimator settings the fit ran under, which :meth:`_SequentialEstimator.refit`
    #: runs again on a changed container.  ``None`` on a result built by hand.
    estimator: Any = field(default=None, kw_only=True, compare=False, repr=False)
    #: The warnings the fit raised (:mod:`cleverly._warnings`), so a summary printed later
    #: still names them.
    fit_warnings: tuple[FitWarning, ...] = field(default=(), kw_only=True)
    #: The restriction times of ``restricted_horizons=``, as the fit was given them.
    restricted_horizons: tuple[float, ...] = field(default=(), kw_only=True)
    #: ``name -> (regimen, versus, cause, node, measure)`` for every stored restricted mean,
    #: composed when the name was built (:data:`RestrictedKey`).
    restricted_index: dict[str, RestrictedKey] = field(default_factory=dict, kw_only=True)
    #: ``name -> (constant, {risk name: weight})`` of every stored restricted mean: the
    #: linear combination of the reported risks it is, which a truncation replay rebuilds.
    restricted_weights: dict[str, tuple[float, dict[str, float]]] = field(
        default_factory=dict, kw_only=True
    )
    #: One complete single-draw fit per draw of the cross-fitting split.
    _node_inference: InferenceStatus | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _repeats: tuple[LongitudinalRepeat, ...] = field(kw_only=True, repr=False)
    #: The studentized bootstrap sup-t band over the estimates that supply inference, when
    #: ``n_bootstrap > 0`` and ``simultaneous=True`` and two or more estimates supply it.
    #: Its ``support`` says whether a registered row lists the ``bootstrap_band`` kind.
    bootstrap_band: BootstrapBand | None = None
    #: Which family of assessment declarations applies to this result.  See
    #: :attr:`~cleverly.estimators.TMLEResult.assessment_family`; the method identity is
    #: :attr:`fitted_method`.
    assessment_family: ClassVar[str] = "longitudinal"

    # --------------------------------------------------------------- repeats

    @property
    def repeats(self) -> tuple[LongitudinalRepeat, ...] | tuple[LongitudinalSplit, ...]:
        """One raw draw for a solo fit, otherwise diagnostics without split intervals."""
        if len(self._repeats) < 2:
            return self._repeats
        return tuple(
            LongitudinalSplit(
                folds=draw.folds,
                seed=draw.seed,
                fits=draw.fits,
                mechanism=draw.mechanism,
                estimates=split_points(draw.estimates),
                msm_fits=draw.msm_fits,
                fold_mechanisms=draw.fold_mechanisms,
                isotonic_moves=draw.isotonic_moves,
                initial_hazards=draw.initial_hazards,
                learned_regimen=draw.learned_regimen,
                joint=draw.joint,
                fitted_learners=draw.fitted_learners,
                at_risk_mechanism=draw.at_risk_mechanism,
            )
            for draw in self._repeats
        )

    @property
    def estimand_floors(self) -> dict[str, int]:
        """Each estimate's own few-cluster floor, keyed by name.

        The cluster count below which the estimate reads its few-cluster label: the measured
        floor of its kind, or 40 when no study sets it (X54 (l)). Empty for an unclustered
        fit. :attr:`estimand_floor_reasons` says why an estimate reads 40.
        """
        return estimand_floors(self.estimates)

    @property
    def estimand_floor_reasons(self) -> dict[str, str]:
        """Why each estimate without a measured floor reads 40, keyed by name.

        One of :data:`~cleverly._inference_status.UNMEASURED_REASONS` per such estimate.
        """
        return estimand_floor_reasons(self.estimates)

    @property
    def fitted_learners(self) -> FittedLearners | None:
        """The first draw's fitted fold learners under ``keep_learners=True``, else ``None``.

        Each draw's are on :attr:`repeats` (``result.repeats[r].fitted_learners``); see
        :mod:`cleverly.learners.kept`.
        """
        return self._repeats[0].fitted_learners

    @property
    def fits(self) -> dict[str, RegimenFit]:
        """The first draw's sequential fits by regimen, cause, and horizon.

        On a repeated fit this is draw 1 of ``R`` and nothing else: it describes one fitted
        recursion, and no reported number is computed from it alone.  :attr:`repeats`
        holds every draw.
        """
        return self._repeats[0].fits

    @property
    def mechanism(self) -> Mechanism:
        """The first draw's fitted treatment and observation mechanisms."""
        return self._repeats[0].mechanism

    @property
    def folds(self) -> Folds:
        """The first draw's realized outer-fold assignment."""
        return self._repeats[0].folds

    @property
    def msm_fits(self) -> tuple[MSMRegimenFit, ...]:
        """The first draw's projection fits by cause, empty without a working model."""
        return self._repeats[0].msm_fits

    @property
    def fold_mechanisms(self) -> tuple[FoldMechanism, ...]:
        """The first draw's per-fold mechanisms on a cross-fitted SDR or IPSI fit."""
        return self._repeats[0].fold_mechanisms

    @property
    def replay_recipe(self) -> _LongitudinalReplayRecipe:
        """The first draw's unfitted templates and resolved plans."""
        return self._repeats[0].replay_recipe

    @property
    def isotonic_moves(self) -> tuple[tuple[str, str | None, int, float, float], ...]:
        """The levels the isotonic projection moved, empty when it moved none."""
        return self._repeats[0].isotonic_moves

    @property
    def initial_hazards(self) -> InitialHazards | None:
        """The initial hazards of a ``survival_model="hazard"`` fit, else ``None``."""
        return self._repeats[0].initial_hazards

    @property
    def learned_regimen(self) -> LearnedRegimenRecord | None:
        """The fold rules of a :class:`~cleverly.longitudinal.LearnedRegimen` fit, or ``None``."""
        return self._repeats[0].learned_regimen

    @property
    def n_repeats(self) -> int:
        """How many draws of the cross-fitting split this fit combined."""
        return len(self._repeats)

    @property
    def split_plan(self) -> SplitPlan:
        """The fold assignment of every draw, bound to the rows that produced it.

        Its :attr:`~cleverly.SplitPlan.fingerprint` equals
        ``provenance.fold_fingerprint``.  A longitudinal fit records the plan and accepts
        none back.
        """
        return SplitPlan.from_folds(
            (repeat.folds for repeat in self._repeats),
            source_fingerprint=self.provenance.data_fingerprint,
        )

    def repeat_spread(self) -> dict[str, float]:
        """Split spread of each estimate across the cross-fitting draws.

        A diagnostic and not a standard error, read as
        :meth:`cleverly.estimators.TMLEResult.repeat_spread` is read: the standard deviation
        of the draws' estimates on the inference scale, the log scale for a ratio.  A draw
        that is not finite, or a ratio draw that is not positive, gives ``nan``.

        Returns
        -------
        dict of str to float
            The standard deviation across the draws, per reported estimand.

        Raises
        ------
        ValueError
            On a fit with one draw.
        """
        return repeat_spread(
            self.estimates,
            [
                {name: estimate.psi for name, estimate in repeat.estimates.items()}
                for repeat in self._repeats
            ],
        )

    def _draw_estimates(self) -> list[dict[str, ParameterEstimate]]:
        """Each draw's estimates of the names this result reports, as the median reads them.

        A stored draw keeps its own status.  A derived estimate reads every draw under the
        reported estimate's status and support record, the precedent of the draws, so its
        draws carry one record and the median can combine them.
        """
        return [
            {name: as_reported(repeat.estimates[name], self.estimates[name]) for name in self}
            for repeat in self._repeats
        ]

    # ------------------------------------------------------------- mapping API

    def __getitem__(self, name: str) -> ParameterEstimate:
        try:
            return self.estimates[name]
        except KeyError:
            raise KeyError(
                f"{name!r} was not estimated; this fit reports {list(self.estimates)}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    def _cache_token(self) -> dict[str, Any]:
        """The content an assessment cache key reads when this result is an argument."""
        return result_cache_token(self, config=repr(self.config))

    # -------------------------------------------------------------- inference

    @property
    def estimate(self) -> ParameterEstimate:
        """The sole estimate, refusing ambiguity on a multi-parameter result."""
        return sole_estimate(self.estimates)

    @property
    def inference_status(self) -> InferenceStatus:
        """The inference status of the fit.

        ``LTMLE.fit`` stamps one fit status on every estimate, and a parameter status
        (:data:`~cleverly._inference_status.PARAMETER_STATUSES`) on the parameters it
        applies to.  This property is the fit status, through
        :func:`~cleverly.inference.results.reported_status`, which leaves the parameter
        statuses out unless every estimate carries one.  So it does not say whether one
        estimate supplies inference: read that estimate's ``supplies_inference``.
        ``"influence_curve"`` when the fit reports no estimate, because such a fit refuses
        nothing.  A clustered fit with few clusters takes ``"few_cluster_plugin"``, as a
        point-treatment fit does.
        """
        return reported_status(self.estimates)

    @property
    def n(self) -> int:
        """Return the number of observations."""
        return self.data.n

    def psi(self, name: str | None = None) -> float:
        """Return a point estimate by parameter alias.

        Parameters
        ----------
        name : str or None
            Parameter alias. ``None`` is allowed only when the fit reported one.

        Returns
        -------
        float
            The point estimate for that parameter.
        """
        return self.estimate.psi if name is None else self[name].psi

    @property
    def influence_curves(self) -> dict[str, FloatArray]:
        """Return influence curves by parameter alias.

        The curves of :attr:`estimates`.  On a fit with ``repeats > 1`` each is the curve of
        the draw at the median point, or the mean of the two central draws' curves at an
        even draw count.  It serves marginal diagnostics.  The reported variance is the
        split-adjusted median rule and is not that curve's empirical variance.  On a fit
        with ``variance="policy_weighted"`` the curves do not carry that variance: an
        estimate whose ``variance_source`` is ``"policy_weighted"`` reports a variance larger
        than its curve's, which its ``policy`` record holds.
        """
        return estimate_curves(self.estimates)

    def covariance(self, names: Sequence[str] | None = None) -> FloatArray:
        """Return joint covariance for selected estimates.

        On a fit with one draw it is the covariance of the reported curves.  On a fit with
        ``repeats > 1`` it is the matrix rule of Chernozhukov et al. (2018, equation 3.14)
        for the selected vector, on the estimates' inference scales: each draw's covariance
        plus the outer product of its displacement from the coordinatewise median, and the
        draw whose matrix has the median operator norm.  At an even draw count it is the
        mean of the two matrices with the central operator norms.  That matrix depends on
        the selection, so an entry can differ between two selections and from the reported
        variance.  A one-name selection is the reported variance exactly.  The reported
        intervals, contrasts and bands read the per-name rule, not this matrix.

        Parameters
        ----------
        names : sequence of str or None
            Aliases in output order. ``None`` selects all estimates.

        Returns
        -------
        ndarray
            Covariance matrix at the independent observation or cluster level. On a fit
            whose status supplies no inference, or a selection with a name that supplies
            none, it is a diagnostic: the plug-in covariance of the reported curves on a
            single-draw fit, and the matrix rule over the per-draw plug-in candidates on a
            repeated fit.

        Raises
        ------
        CapabilityError
            On a fit with ``variance="policy_weighted"``, which defines the variance of each
            linear functional as the larger of two variances, and that is not a covariance
            matrix.  :meth:`contrast` reads the variance of a function of the estimates.
        """
        if self.n_repeats > 1:
            chosen = select_estimates(self.estimates, names)
            return median_covariance(self._draw_estimates(), chosen, cluster=self.data.cluster)
        return estimate_covariance(self.estimates, names, cluster=self.data.cluster)

    def contrast(
        self,
        function: Callable[[FloatArray], float],
        names: Sequence[str],
        *,
        name: str | None = None,
        scale: Scale = _DEFAULT_DIFFERENCE,
        gradient: Callable[[FloatArray], FloatArray] | None = None,
        transform: Transform | None = None,
    ) -> ParameterEstimate:
        """Return a smooth contrast with joint delta-method inference.

        A combination of competing incidences can take ``constant_node_plugin`` even
        when each cause supplies inference. When the check on the observed range
        withholds inference, interpret it as follows.

        Every observed follower still at risk had an event by the final visit.
        The spread of this combination can miss variation from people who would
        remain event-free. Read the point estimate only. An earlier horizon may
        have survivors.

        Parameters
        ----------
        function : callable
            Smooth scalar function of the selected estimates.
        names : sequence of str
            Aliases passed to ``function`` in order.
        name : str or None
            Alias for the derived estimate.
        scale : str
            Reported scale of the derived estimate. With ``transform=`` it must be
            ``"level"`` or ``"difference"``.
            Omitting the scale uses difference inference. Forest plots then say
            "Contrast" unless the estimate records the two means it subtracts.
        gradient : callable or None
            Analytic gradient. ``None`` uses central differences.
        transform : Transform or None
            The map the interval and the test are computed on, as for
            :meth:`cleverly.estimators.TMLEResult.contrast`.

        Returns
        -------
        ParameterEstimate
            Derived estimate. It inherits the inference status of the selected
            estimates, so on a fit that supplies no inference it reports the same
            diagnostic and no interval.  On a fit with ``repeats > 1`` it is computed in
            every draw from that draw's estimates and combined by the median rule on its
            inference scale (the transform's scale with ``transform=``), with the status
            the draws' precedence gives.  It is not the function of the median estimates.

        Raises
        ------
        ValueError
            When a draw's value has no finite value or slope under ``transform``, or the
            delta method refuses in a draw.  The message names the draw.
        """
        if self.n_repeats > 1:
            check_transform_scale(scale, transform)
            select_estimates(self.estimates, names)

            def per_draw(estimates: Mapping[str, ParameterEstimate]) -> ParameterEstimate:
                return smooth_contrast(
                    estimates,
                    function,
                    names,
                    n=self.n,
                    cluster=self.data.cluster,
                    alpha=self.config.alpha_sig,
                    name=name,
                    scale=scale,
                    gradient=gradient,
                    own_target=False,
                )

            return with_target_check(
                median_derived(
                    self._draw_estimates(),
                    per_draw,
                    reported_inputs={key: self.estimates[key] for key in names},
                    counted={key: self.estimates[key] for key in names},
                    transform=transform,
                    cluster=self.data.cluster,
                ),
                None,
            )
        derived = smooth_contrast(
            self.estimates,
            function,
            names,
            n=self.n,
            cluster=self.data.cluster,
            alpha=self.config.alpha_sig,
            name=name,
            scale=scale,
            gradient=gradient,
            transform=transform,
            own_target=False,
        )
        # No study scored an arbitrary function of the estimates, so on a row that declares its
        # targets the contrast is experimental even when each input is measured.
        return with_target_check(
            with_derived_bootstrap(
                derived,
                self.estimates,
                self.bootstrap,
                names,
                function,
                cluster=self.data.cluster,
            ),
            None,
        )

    def _levels(self) -> dict[tuple[str, str | None, int], str]:
        """``(regimen, cause, horizon) -> name`` of every reported level.

        Read from the index composed when each name was built, never parsed.
        """
        index = self.parameter_index or {}
        return {
            key: name
            for name, key in index.items()
            if name in self.estimates and self.estimates[name].scale == "level"
        }

    def _refuse_curve_functional(self, what: str) -> None:
        """Refuse a functional of the survival curve on a fit that reports no curve."""
        refuse_curve_functional(self.data, msm=self.msm is not None, what=what)

    def ratio(
        self,
        numerator: str,
        denominator: str,
        *,
        kind: RatioKind = "rr",
        view: Literal["risk", "survival"] = "risk",
        name: str | None = None,
    ) -> ParameterEstimate:
        """The risk ratio or odds ratio of two regimen levels, with log-scale inference.

        Policies that share rows use a skew-widened t on the log scale when the
        fit has no separate reference. For two static arms the log Wald interval
        can cover too rarely when risk is close to one.

        The ratio of two ``ey_regimen`` means, of two ``risk_regimen`` risks at one
        horizon, or of two ``cif_regimen`` incidences at one cause and horizon. The
        interval is computed on the log scale and exponentiated, as
        ``lmtp_contrast(type = "rr")`` and ``type = "or"`` in R ``lmtp`` 1.5.4 compute
        it. ``view="survival"`` takes the ratio of :math:`1 - F` instead of :math:`F`.
        The ratio inherits the inference status of its inputs.

        Parameters
        ----------
        numerator : str
            The name of the level in the numerator.
        denominator : str
            The name of the level in the denominator.
        kind : {"rr", "or"}, default="rr"
            A ratio of the levels, or a ratio of their odds. On an end-of-study fit
            ``"or"`` needs a binary outcome.
        view : {"risk", "survival"}, default="risk"
            Whether to take the ratio of the risks or of the survival probabilities.
        name : str or None, default=None
            The name of the derived estimate. ``None`` composes
            ``rr_regimen[a vs b @ t=h]`` from the parameter index when both inputs are
            levels at one cause and horizon, and ``rr[<numerator> vs <denominator>]``
            otherwise.

        Returns
        -------
        ParameterEstimate
            The ratio, on the ``"ratio"`` scale.

        Raises
        ------
        CapabilityError
            When ``kind="or"`` and an end-of-study outcome is not binary.
        ValueError
            When an input is not a level, when ``view="survival"`` is requested of an
            end-of-study fit or of a fit with two or more causes, or when this fit
            reports the coefficients of a working model.

        See Also
        --------
        cleverly.inference.ParameterEstimate.wald_test : Test the ratio at a null.

        Examples
        --------
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly.datasets import make_longitudinal
        >>> from cleverly.longitudinal import LTMLE
        >>> frame, _ = make_longitudinal(n=200, seed=0)
        >>> result = LTMLE(
        ...     {"always": 1, "never": 0},
        ...     n_folds=1,
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     censoring_learner=LogisticRegression(max_iter=1000),
        ... ).fit(
        ...     frame,
        ...     outcome="Y",
        ...     treatment=["A1", "A2"],
        ...     baseline=["W1", "W2"],
        ...     time_varying=[[], ["L2"]],
        ...     censoring=["C1", "C2"],
        ... )
        >>> rr = result.ratio("ey_regimen[always]", "ey_regimen[never]")
        >>> rr.name, rr.scale
        ('rr_regimen[always vs never]', 'ratio')
        """
        if view not in ("risk", "survival"):
            raise ValueError(f"view must be 'risk' or 'survival'; got {view!r}")
        if self.msm is not None:
            raise CapabilityError(
                "this fit reports the coefficients of a working model, and a ratio of two "
                "coefficients is not a ratio of two regimen means.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative="Use result.contrast() for a function of the coefficients.",
            )
        survival = self.data.is_survival
        if view == "survival":
            if self.data.is_repeated:
                raise CapabilityError(
                    f"this fit reports {REPEATED_NOT_A_RISK}",
                    reason=RefusalReason.DIFFERENT_ESTIMAND,
                    alternative=f"Drop view=. {REPEATED_ALTERNATIVE}",
                )
            if not survival:
                raise CapabilityError(
                    "an end-of-study fit reports means, not a survival curve.",
                    reason=RefusalReason.DIFFERENT_ESTIMAND,
                    alternative="Drop view=.",
                )
            if len(self.config.causes) > 1:
                raise CapabilityError.from_refusal(SURVIVAL_VIEW_COMPETING_REFUSAL)
        if kind == "or" and not survival:
            refuse_odds_ratio(self.config.family)
        if self.config.estimator in _RANGE_CAUSE:
            # Each draw's level on a repeated fit, because the ratio is formed per draw:
            # a positive median says nothing about the draw whose level is not.
            for index, repeat in enumerate(self._repeats, start=1):
                for level in (numerator, denominator):
                    value = (self if self.n_repeats == 1 else repeat.estimates)[level].psi
                    refuse_sdr_scale(
                        level,
                        1.0 - value if view == "survival" else value,
                        "odds" if kind == "or" else "log",
                        estimator=self.config.estimator,
                        draw=None if self.n_repeats == 1 else (index, self.n_repeats),
                    )
        label = name or self._ratio_name(numerator, denominator, kind, view)
        target = self._ratio_target(numerator, denominator, kind, view)
        if self.n_repeats > 1:
            select_estimates(self.estimates, (numerator, denominator))

            def per_draw(estimates: Mapping[str, ParameterEstimate]) -> ParameterEstimate:
                return ratio_contrast(
                    estimates,
                    numerator,
                    denominator,
                    kind=kind,
                    complement=view == "survival",
                    n=self.n,
                    cluster=self.data.cluster,
                    alpha=self.config.alpha_sig,
                    name=label,
                    own_target=True,
                )

            return with_target_check(
                median_derived(
                    self._draw_estimates(),
                    per_draw,
                    counted={key: self.estimates[key] for key in (numerator, denominator)},
                    cluster=self.data.cluster,
                ),
                target,
            )
        derived = ratio_contrast(
            self.estimates,
            numerator,
            denominator,
            kind=kind,
            complement=view == "survival",
            n=self.n,
            cluster=self.data.cluster,
            alpha=self.config.alpha_sig,
            name=label,
            own_target=True,
        )
        return with_target_check(
            with_derived_bootstrap(
                derived,
                self.estimates,
                self.bootstrap,
                (numerator, denominator),
                ratio_function(kind, complement=view == "survival"),
                cluster=self.data.cluster,
                own_target=True,
            ),
            target,
        )

    def _targets(self) -> dict[str, Target]:
        """What each reported risk, mean and difference estimates, for the support check.

        Empty unless the row of the fit declares its targets, since nothing else reads them.
        """
        if not any(
            declares_targets(estimate.support._ordinary) for estimate in self.estimates.values()
        ):
            return {}
        plans = self._repeats[0].replay_recipe.plans
        return reported_targets(self.estimates, self.parameter_index, plans, self.config, self.data)

    def _ratio_target(
        self, numerator: str, denominator: str, kind: str, view: str
    ) -> Target | None:
        """The target of a ratio of two levels at one cause and visit, else ``None``."""
        targets = self._targets()
        top, bottom = targets.get(numerator), targets.get(denominator)
        if top is None or bottom is None or (top.cause, top.visit) != (bottom.cause, bottom.visit):
            return None
        statistic: TargetStatistic = (
            "odds_ratio"
            if kind == "or"
            else "survival_ratio"
            if view == "survival"
            else "risk_ratio"
        )
        return Target(statistic, (*top.regimens, *bottom.regimens), top.visit, top.cause)

    def _ratio_name(self, numerator: str, denominator: str, kind: str, view: str) -> str:
        """The structured name of a regimen ratio, composed forward from the index."""
        prefix = "survival_" if view == "survival" else ""
        index = self.parameter_index or {}
        top, bottom = index.get(numerator), index.get(denominator)
        levels = set(self._levels().values())
        if (
            top is not None
            and bottom is not None
            and numerator in levels
            and denominator in levels
            and top[1:] == bottom[1:]
        ):
            label = f"{top[0]} vs {bottom[0]}"
            arm = _index(label, top[1], top[2], self.data.reports_curve)
            return parameter_name(f"{prefix}{kind}_regimen", arm=arm)
        return f"{prefix}{kind}[{numerator} vs {denominator}]"

    def _restriction(self, horizon: float, what: str) -> tuple[int, tuple[float, ...]]:
        """The node index of a restriction time and the spacings below it (:func:`restriction`)."""
        return restriction(horizon, self.data.n_times, self.data.time_grid, what)

    def _restriction_time(self, node: int) -> float:
        """The restriction time of node ``node``: its grid time, or the index itself."""
        grid = self.data.time_grid
        if grid is None or grid == tuple(float(k) for k in range(1, self.data.n_times + 1)):
            return float(node)
        return float(grid[node - 1])

    def _risk_names(
        self,
        regimen: str,
        horizon: int,
        causes: Sequence[str | None],
        what: str,
        *,
        versus: str | None = None,
    ) -> list[str]:
        """The names of the levels at nodes ``1`` to ``horizon - 1``, one per cause.

        ``horizon`` is the node index :math:`m` that :meth:`_restriction` returns, and
        ``versus`` the comparison regimen of the read, which only the refusal names.
        """
        levels = self._levels()
        regimens = sorted({key[0] for key in levels})
        if regimen not in regimens:
            reference = self.config.reference
            roles = _regimen_roles(
                (plan.label for plan in (*self.config.regimens, *self.config.separable)), reference
            )
            sides = {
                side
                for name, (label, _, _) in (self.parameter_index or {}).items()
                if name in self.estimates and self.estimates[name].scale == "difference"
                for side in roles["difference", label]
            }
            if regimen in sides:
                # A contrast study result holds the risk differences only (R-g8), so no
                # regimen on either side of a contrast, the reference included, has a curve.
                if versus is None:
                    alternative = (
                        f"Read result.rmst(regimen, tau, versus={reference!r}) from "
                        "RegimeContrast(..., restricted_horizons=(tau,)), or declare "
                        "RegimeMean(..., restricted_horizons=(tau,)) for each regimen's own "
                        "restricted mean."
                    )
                elif regimen == reference:
                    tau = f"{self._restriction_time(horizon):g}"
                    alternative = (
                        f"Read result.rmst({versus!r}, {tau}, versus={reference!r}), declared "
                        f"with RegimeContrast(..., restricted_horizons=({tau},)), and negate it."
                    )
                else:
                    tau = f"{self._restriction_time(horizon):g}"
                    alternative = (
                        f"Declare RegimeContrast(..., restricted_horizons=({tau},)) to store "
                        f"this difference against {reference!r}, or declare "
                        f"RegimeMean(..., restricted_horizons=({tau},)) for each regimen's own "
                        "restricted mean."
                    )
                raise CapabilityError(
                    f"this result reports contrasts against {reference!r} only, so it holds "
                    f"no risk curve of {regimen!r} to sum.",
                    reason=RefusalReason.API_REDIRECTION,
                    alternative=alternative,
                )
            raise KeyError(f"unknown regimen {regimen!r}; this fit reports {regimens}")
        reported = sorted({key[2] for key in levels if key[0] == regimen})
        missing = [t for t in range(1, int(horizon)) if t not in reported]
        if missing:
            raise ValueError(
                f"{what} up to t={horizon} needs the risk at every horizon 1 to "
                f"{horizon - 1}, and this fit reports {reported}. Refit with horizons=None "
                f"or include {missing}, or declare restricted_horizons=(tau,) on the estimand"
            )
        return [levels[(regimen, cause, t)] for t in range(1, int(horizon)) for cause in causes]

    def rmst(
        self,
        regimen: str,
        horizon: int,
        *,
        versus: str | None = None,
        name: str | None = None,
    ) -> ParameterEstimate:
        r"""The restricted mean survival time of a regimen up to a horizon.

        With :math:`T` the node of the first event and :math:`F(t)` the reported risk,

        .. math::

            \mathrm{RMST}(\tau) = E[\min(T, \tau)]
            = \tau - \sum_{t=1}^{\tau - 1} F(t),

        with the curve :math:`-\sum_{t=1}^{\tau-1} IC_{F(t)}`. The unit is the node
        index. For nodes spaced :math:`\Delta` apart, the RMST in calendar time is
        :math:`\Delta \times \mathrm{RMST}`. On a time grid :math:`\tau` is a grid time
        :math:`g_m` and each risk :math:`F(g_k)` is weighted by the gap
        :math:`g_{k+1} - g_k`. On a competing-risk fit, :math:`F` is the sum of the
        cause-specific incidences. The estimate inherits the inference status of the risks
        it sums. Support also requires calibration of the requested arms, time grid,
        restriction time and interval. On the unit grid at visit 5 the held binary study
        measured the Wald difference between static arms. The four-decision studies
        measured that difference and the level under always assigning arm 1. Only that
        level without cross-fitting has percentile calibration.

        A combination of competing incidences can take ``constant_node_plugin`` even
        when each cause supplies inference. When the check on the observed range
        withholds inference, interpret it as follows.

        Every observed follower still at risk had an event by the final visit.
        The spread of this combination can miss variation from people who would
        remain event-free. Read the point estimate only. An earlier horizon may
        have survivors.

        When the fit stored this restricted mean (``restricted_horizons=`` on the fit or on
        the study estimand), it returns the stored estimate, which is the same sum: the
        restriction time is first read as its node index, so ``7``, ``7.0`` and, on a unit
        grid, the node itself find one entry.

        Parameters
        ----------
        regimen : str
            The regimen label.
        horizon : int
            The restriction time :math:`\tau`: an integer from 2 to ``n_times + 1`` on the
            wide layout or a unit grid, a grid time from the second to the last otherwise.
        versus : str or None, default=None
            A second regimen. The result is then the difference of the two RMSTs.
            With one risk per regimen, an eligible difference uses the risk interval
            for the second risk minus the first, scaled by the grid spacing.
        name : str or None, default=None
            The name of the derived estimate. ``None`` gives
            ``rmst_regimen[a @ t=tau]`` or ``rmst_regimen[a vs b @ t=tau]``.

        Returns
        -------
        ParameterEstimate
            A ``"level"`` estimate, or a ``"difference"`` estimate with ``versus=``.

        Raises
        ------
        CapabilityError
            When the fit reports no survival curve, or when a contrast result holds no risk
            curve of ``regimen`` (read ``versus=`` instead).
        DataError
            When the restriction time is not one this grid can take.
        ValueError
            When the fit omits a horizon below the restriction time.

        Examples
        --------
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly.datasets import make_longitudinal_survival
        >>> from cleverly.longitudinal import LTMLE
        >>> frame, _ = make_longitudinal_survival(n=300, seed=0)
        >>> result = LTMLE(
        ...     {"always": 1, "never": 0},
        ...     n_folds=1,
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     censoring_learner=LogisticRegression(max_iter=1000),
        ... ).fit(
        ...     frame,
        ...     outcome=["Y1", "Y2"],
        ...     treatment=["A1", "A2"],
        ...     baseline=["W1", "W2"],
        ...     time_varying=[[], ["L2"]],
        ...     censoring=["C1", "C2"],
        ... )
        >>> rmst = result.rmst("always", 3, versus="never")
        >>> rmst.name, rmst.scale
        ('rmst_regimen[always vs never @ t=3]', 'difference')
        """
        self._refuse_curve_functional("RMST")
        if self.drift is not None:
            from .drift import RMST_REFUSAL

            raise CapabilityError(refusal=RMST_REFUSAL)
        node, spacings = self._restriction(horizon, "RMST")
        return self._restricted((regimen, versus, None, node, "rmst"), spacings, name)

    def _stored_restricted(self, key: RestrictedKey) -> str | None:
        """The name of the stored restricted mean filed under ``key``, if the fit holds one."""
        for stored, entry in self.restricted_index.items():
            if entry == key and stored in self.estimates:
                return stored
        return None

    def _restricted(
        self, key: RestrictedKey, spacings: Sequence[float], name: str | None
    ) -> ParameterEstimate:
        """The stored restricted mean filed under ``key``, or its sum of the reported risks."""
        stored = self._stored_restricted(key)
        if stored is not None:
            estimate = self.estimates[stored]
            return estimate if name is None or name == stored else replace(estimate, name=name)
        label, weights, constant, scale = self._restricted_weights(key, spacings)
        estimate = self._linear(
            weights,
            constant=constant,
            name=name or label,
            scale=scale,
            support_kind="restricted_mean" if key[1] is None else "restricted_mean_difference",
            own_target=True,
        )
        return self._qualify_restricted(estimate, key, weights)

    def _static_arm(self, label: str) -> int | None:
        """The common binary code across decisions, without evaluating a rule."""
        plan = next((p for p in self.config.regimens if p.label == label), None)
        if not isinstance(plan, Regimen) or plan.n_times != self.data.n_decisions:
            return None
        levels = self.data.treatment_levels[: plan.n_times]
        if len(levels) != plan.n_times or any(len(pair) != 2 for pair in levels):
            return None
        for code in (0, 1):
            if all(value == pair[code] for value, pair in zip(plan.values, levels, strict=True)):
                return code
        return None

    def _qualify_restricted(
        self, estimate: ParameterEstimate, key: RestrictedKey, weights: Mapping[str, float]
    ) -> ParameterEstimate:
        """Check the actual sum against each interval's evidence after combining its inputs."""
        from .._support import registered_rows
        from .._support_rows import RESTRICTED_CALIBRATIONS

        bootstrap = estimate.bootstrap
        # Beneath the width of its regressions: a sum that only the width made experimental
        # still needs evidence of its own.
        if without_width(estimate.support._ordinary).label != "supported" and (
            bootstrap is None
            or bootstrap.interval != "percentile"
            or without_width(bootstrap.support).label != "supported"
        ):
            return estimate

        regimen, versus, cause, node, measure = key
        statistic = "level" if versus is None else "difference"
        labels = (regimen,) if versus is None else (regimen, versus)
        arms = tuple(self._static_arm(label) for label in labels)
        grid = self.data.time_grid
        if grid is None:
            grid = tuple(range(1, self.data.n_times + 1))
        tau = self._restriction_time(node)
        # The recorded coefficients include the spacings in order, first for the
        # requested arm and then with opposite sign for the reference. Single-event
        # time lost reflects survival time, as swapping arms reflects a difference.
        sign = -1.0 if measure == "rmst" else 1.0
        unit = (sign,) * (node - 1)
        coefficients = unit if versus is None else unit + (-sign,) * (node - 1)

        @under_width
        def qualify(record: Support, interval: str) -> Support:
            if record.label != "supported":
                return record
            row = next((r for r in registered_rows() if r.id == record.row), None)
            row_id = record.row or ""
            cell = RESTRICTED_CALIBRATIONS.get((row_id, interval, statistic))
            kind = "restricted_mean" if versus is None else "restricted_mean_difference"
            if (
                row is not None
                and kind in row.kinds
                and cell is not None
                and cell.evidence in row.evidence
                and cell.cell in row.cells
                and not self.data.is_competing
                and cause is None
                and node == tau == cell.horizon
                and grid == cell.grid
                and tuple(weights.values()) == coefficients
                and arms in (cell.arms, cell.arms[::-1])
            ):
                return record
            prefix = "percentile " if interval == "percentile" else ""
            reason = (
                f"Row {row_id} has no calibration for this {prefix}restricted mean "
                f"{statistic} at visit {tau:g}."
            )
            measured = cell or RESTRICTED_CALIBRATIONS.get((row_id, interval, "level"))
            if measured is not None:
                target = (
                    "the difference between the two static arms"
                    if len(measured.arms) == 2
                    else f"the level of static arm {measured.arms[0]}"
                )
                reason += f" It measured {target} at visit {measured.horizon} on the unit grid."
            return Support(
                "experimental",
                " ".join([reason, *kept_conditions(record)]),
                limits=record.limits,
            )

        if bootstrap is not None and bootstrap.interval == "percentile":
            bootstrap = replace(bootstrap, support=qualify(bootstrap.support, "percentile"))
        return replace(
            estimate, support=qualify(estimate.support._ordinary, "wald"), bootstrap=bootstrap
        )

    def _restricted_weights(
        self, key: RestrictedKey, spacings: Sequence[float]
    ) -> tuple[str, dict[str, float], float, Scale]:
        r"""The name, the weights on the reported risks, the constant and the scale of one
        restricted mean.

        The RMST of regimen :math:`d` up to :math:`\tau = g_m` is
        :math:`\tau - \sum_{k=1}^{m-1} (g_{k+1} - g_k) F_d(g_k)`, with :math:`F` the sum of
        the cause-specific incidences, and the RMTL to cause :math:`j` is
        :math:`\sum_{k=1}^{m-1} (g_{k+1} - g_k) F_{d,j}(g_k)`.  A difference against
        ``versus`` subtracts the second regimen's sum.
        """
        regimen, versus, cause, node, measure = key
        causes: tuple[str | None, ...] = (
            (self.data.cause_labels or (None,)) if measure == "rmst" else (cause,)
        )
        what = measure.upper()
        sign = -1.0 if measure == "rmst" else 1.0
        names = self._risk_names(regimen, node, causes, what, versus=versus)
        per_name = [spacing for spacing in spacings for _ in causes]
        weights: dict[str, float] = {}
        for risk, spacing in zip(names, per_name, strict=True):
            weights[risk] = weights.get(risk, 0.0) + sign * spacing
        constant = self._restriction_time(node) if measure == "rmst" else 0.0
        label = regimen
        scale: Scale = "level"
        if versus is not None:
            others = self._risk_names(versus, node, causes, what, versus=regimen)
            for other, spacing in zip(others, per_name, strict=True):
                weights[other] = weights.get(other, 0.0) - sign * spacing
            constant = 0.0
            label = f"{regimen} vs {versus}"
            scale = "difference"
        head = "rmst_regimen" if measure == "rmst" else "rmtl_regimen"
        return (
            parameter_name(head, arm=_index(label, cause, node, True)),
            weights,
            constant,
            scale,
        )

    def _linear(
        self,
        weights: Mapping[str, float],
        *,
        constant: float = 0.0,
        name: str,
        scale: Scale,
        support_kind: Kind = "derived",
        own_target: bool = False,
    ) -> ParameterEstimate:
        """A constant plus a weighted sum of the estimates, per draw on a repeated fit.

        ``own_target`` says that the caller checks the target of the sum next
        (:func:`~cleverly.inference.results.smooth_contrast`).
        """
        if self.n_repeats > 1:

            def per_draw(estimates: Mapping[str, ParameterEstimate]) -> ParameterEstimate:
                return linear_functional(
                    estimates,
                    weights,
                    constant=constant,
                    n=self.n,
                    cluster=self.data.cluster,
                    alpha=self.config.alpha_sig,
                    name=name,
                    scale=scale,
                    support_kind=support_kind,
                    own_target=own_target,
                )

            return median_derived(
                self._draw_estimates(),
                per_draw,
                counted={key: self.estimates[key] for key in weights},
                cluster=self.data.cluster,
            )
        derived = linear_functional(
            self.estimates,
            weights,
            constant=constant,
            n=self.n,
            cluster=self.data.cluster,
            alpha=self.config.alpha_sig,
            name=name,
            scale=scale,
            support_kind=support_kind,
            own_target=own_target,
        )
        return with_derived_bootstrap(
            derived,
            self.estimates,
            self.bootstrap,
            tuple(weights),
            linear_function(tuple(weights.values()), constant),
            cluster=self.data.cluster,
            own_target=own_target,
            support_kind=support_kind,
        )

    def rmtl(
        self,
        regimen: str,
        horizon: int,
        cause: str | None = None,
        *,
        versus: str | None = None,
        name: str | None = None,
    ) -> ParameterEstimate:
        r"""The restricted mean time lost to one cause, up to a horizon.

        With :math:`J` the cause of the first event and :math:`F_j(t)` its reported
        cumulative incidence,

        .. math::

            \mathrm{RMTL}_j(\tau) = E[(\tau - \min(T, \tau)) 1\{J = j\}]
            = \sum_{t=1}^{\tau - 1} F_j(t),

        with the curve :math:`\sum_{t=1}^{\tau-1} IC_{F_j(t)}`. On a one-event fit it
        is :math:`\tau - \mathrm{RMST}(\tau)`. The unit is the node index, or the time
        of a grid. A stored restricted mean is returned as :meth:`rmst` returns one.
        With one spacing, an eligible difference uses the interval for the first
        cause-specific risk minus the second, multiplied by that spacing.

        Parameters
        ----------
        regimen : str
            The regimen label.
        horizon : int
            The restriction time :math:`\tau`, as for :meth:`rmst`.
        cause : str or None, default=None
            The cause. Required on a fit with two or more causes.
        versus : str or None, default=None
            A second regimen. The result is then the difference of the two RMTLs.
        name : str or None, default=None
            The name of the derived estimate. ``None`` gives
            ``rmtl_regimen[a, cause @ t=tau]``, or ``rmtl_regimen[a @ t=tau]`` on a
            one-event fit.

        Returns
        -------
        ParameterEstimate
            A ``"level"`` estimate, or a ``"difference"`` estimate with ``versus=``.

        Raises
        ------
        CapabilityError
            When the fit reports no survival curve, or when a contrast result holds no risk
            curve of ``regimen``.
        DataError
            When the restriction time is not one this grid can take.
        ValueError
            When the fit omits a horizon below the restriction time, or when the cause is
            missing or unknown.

        Examples
        --------
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly.datasets import make_longitudinal_survival
        >>> from cleverly.longitudinal import LTMLE
        >>> frame, _ = make_longitudinal_survival(n=300, seed=0)
        >>> result = LTMLE(
        ...     {"always": 1, "never": 0},
        ...     n_folds=1,
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     censoring_learner=LogisticRegression(max_iter=1000),
        ... ).fit(
        ...     frame,
        ...     outcome=["Y1", "Y2"],
        ...     treatment=["A1", "A2"],
        ...     baseline=["W1", "W2"],
        ...     time_varying=[[], ["L2"]],
        ...     censoring=["C1", "C2"],
        ... )
        >>> lost = result.rmtl("always", 3)
        >>> rmst = result.rmst("always", 3)
        >>> round(lost.psi + rmst.psi, 12)
        3.0
        """
        self._refuse_curve_functional("RMTL")
        if self.drift is not None:
            from .drift import RMST_REFUSAL

            raise CapabilityError(refusal=RMST_REFUSAL)
        chosen = self._rmtl_cause(cause)
        node, spacings = self._restriction(horizon, "RMTL")
        return self._restricted((regimen, versus, chosen, node, "rmtl"), spacings, name)

    def _rmtl_cause(self, cause: str | None) -> str | None:
        """The cause an RMTL reads: the named one, or the one event of the fit."""
        declared = self.data.cause_labels
        if cause is None:
            if len(declared) > 1:
                raise ValueError(
                    f"this fit declares the causes {list(declared)}; name one with cause="
                )
            return declared[0] if declared else None
        if cause not in declared:
            raise ValueError(
                f"unknown cause {cause!r}; this fit declares {list(declared)}"
                if declared
                else "this fit declares no causes; leave cause=None for its one event"
            )
        return cause

    def _names(self, names: Sequence[str] | None) -> tuple[str, ...]:
        return select_estimates(self.estimates, names)

    # ------------------------------------------------------------ diagnostics

    @property
    def converged(self) -> bool:
        """Whether every node's targeting step reached its tolerance, in every draw."""
        return all(fit.converged for repeat in self._repeats for fit in repeat.fits.values())

    @property
    def diagnostics(self) -> Any:
        """Unified support, nuisance, score, and refutation diagnostics."""
        from ..assessment import DiagnosticsFacade

        return DiagnosticsFacade(self)

    def validate(self) -> Any:
        """Run the inexpensive default battery without refitting.

        Returns
        -------
        ValidationReport
            One item per validated check, read off stored artifacts.
        """
        from ..assessment import validate_result

        return validate_result(self)

    def assess(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> AssessmentReport:
        """Run the applicable post-fit assessment battery.

        Parameters
        ----------
        include_refits : bool
            Run requested operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets; cheap E-value retargets run by default.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        cleverly.AssessmentReport
            Validation, diagnostics, and sensitivity in one report.

        See Also
        --------
        LongitudinalResult.validate : Run stored-artifact validation.
        cleverly.assessment.DiagnosticsFacade.run_all : Run diagnostics alone.
        """
        from ..assessment import assess_result

        return assess_result(
            self,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

    @property
    def replayability(self) -> Any:
        """Which assessment operations survive from the stored sequential artifacts."""
        from ..assessment import replayability

        return replayability(self)

    def incidence_total(self) -> Any:
        """Per regimen and horizon, the incidences summed over the causes.

        A unit leaves the risk set through exactly one cause or not at all, so the
        cumulative incidences and the event-free probability exhaust the mass:
        :math:`\\sum_j F_j(k) + S(k) = 1`.  That identity holds of the *parameters*.  It
        does **not** hold of these estimates, and the difference is not a bug to fix.
        Each cause is a separate backward pass -- its own regressions, its own
        fluctuation -- so nothing constrains the sum, and a total above one is possible.

        It is reported rather than removed, on the same reasoning as
        :attr:`~cleverly.sensitivity.positivity.PositivityReport.simplex_deviation`, where
        a multi-arm mechanism's row is deliberately not rescaled back onto the simplex.
        Renormalising would buy a coherent-looking table by moving every cause's estimate
        away from the one its own score equation solved, and would hide the thing worth
        seeing: a total far from one says the causes disagree about how much risk there
        was, which is a statement about the nuisance fits and not about the parameter.

        A combination of competing incidences can take ``constant_node_plugin`` even
        when each cause supplies inference. When the check on the observed range
        withholds inference, interpret it as follows.

        Every observed follower still at risk had an event by the final visit.
        The spread of this combination can miss variation from people who would
        remain event-free. Read the point estimate only. An earlier horizon may
        have survivors.

        The total's influence curve sums the causes' curves. A mixed table shows
        ``std_err`` on rows that supply inference. A withheld row has NaN there,
        its diagnostic spread under ``plugin_std_err`` and its status under
        ``inference``. An entirely diagnostic fit shows only the diagnostic spread.

        Returns
        -------
        dataframe
            One row per regimen and horizon, with the incidences summed over causes. The
            ``cautions``,
            ``caution_counts`` and ``assumptions`` columns describe the combined incidences.
            A fit with an inference status adds the ``inference`` column.
        """
        if not self.data.is_competing:
            if self.data.is_repeated:
                raise CapabilityError(
                    f"this fit reports {REPEATED_NOT_A_RISK}",
                    reason=RefusalReason.DIFFERENT_ESTIMAND,
                    alternative=REPEATED_ALTERNATIVE,
                )
            raise CapabilityError(
                "this fit reports one parameter per regimen per horizon, so there is "
                "nothing to sum over.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Declare competing risks, outcome={cause: [...]}, to estimate a "
                    "cumulative incidence per cause."
                ),
            )
        # Renamed in place, as the point-treatment sweeps rename their spread columns:
        # the number is the same plug-in standard error under either status.  Each total
        # takes the status of the incidences it sums (:func:`inference_status`), so a sum
        # that reads a constant-node incidence is a diagnostic, as ``rmst()`` of one is.
        status = self.inference_status
        column = spread_name("std_err", status)
        totals: list[tuple[str, float, float, float, InferenceStatus, ParameterEstimate]] = []
        for regimen in (*self.config.regimens, *self.config.separable):
            for horizon in self.config.horizons:
                names = [
                    f"cif_regimen[{_index(regimen.label, cause, horizon, True)}]"
                    for cause in self.config.causes
                ]
                # A derived estimate, so the total reads its own omitted curve: two incidences
                # that keep their interval can have a sum that does not.  With repeated folds
                # the sum is taken in every draw and combined by the median rule, because the
                # total of the median incidences is not a median of anything.  A replicate
                # design's total reads the replicate records, or the refit stack, never the
                # PSU cluster variance (X2).
                combined = self._linear(
                    dict.fromkeys(names, 1.0), name="incidence_total", scale="level"
                )
                totals.append(
                    (
                        regimen.label,
                        self._time_of(int(horizon)),
                        combined.psi,
                        combined.plugin_std_error,
                        combined.inference,
                        combined,
                    )
                )
        flagged = [row[4] for row in totals if not supplies_inference(row[4])]
        mixed = bool(flagged) and (supplies_inference(status) or len(flagged) < len(totals))
        if mixed or not flagged:
            column = "std_err"
        plugin = spread_name("std_err", flagged[0]) if mixed else None
        rows: dict[str, list[Any]] = {
            "regimen": [row[0] for row in totals],
            "time": [row[1] for row in totals],
            "total": [row[2] for row in totals],
            **ca.columns(row[5] for row in totals),
            **(
                {"inference": [display_status(row[4]) for row in totals]}
                if mixed or any(is_labelled(row[4]) for row in totals)
                else {}
            ),
            column: [
                np.nan if mixed and not supplies_inference(row[4]) else row[3] for row in totals
            ],
            **(
                {plugin: [row[3] if not supplies_inference(row[4]) else np.nan for row in totals]}
                if plugin
                else {}
            ),
            "excess": [max(0.0, row[2] - 1.0) for row in totals],
        }
        return self.data.frame_like(rows)

    # ------------------------------------------------- what this fit cannot do

    @property
    def sensitivity(self) -> Any:
        """Return the sensitivity-analysis facade."""
        from ..assessment import SensitivityFacade

        return SensitivityFacade(self)

    def save(self, path: Any) -> Any:
        """Persist the complete fitted result to a trusted joblib artifact.

        The artifact records :data:`cleverly.__version__`. A load by a different version
        warns with :class:`~cleverly.exceptions.VersionMismatchWarning` and does not
        migrate the result.

        Parameters
        ----------
        path : path-like
            Destination file.

        Returns
        -------
        Path
            The destination path, as given.
        """
        from ..estimators.serialize import save as _save

        return _save(self, path)

    # ---------------------------------------------------------------- reports

    def curve(self, scale: str | None = None) -> Any:
        """The report as a curve: a row per parameter per horizon.

        On a repeated outcome (:class:`~cleverly.longitudinal.Repeated`) the only scale is
        ``"mean"``: the mean :math:`E[Y_t^d]` of each regimen and the difference between
        regimens at each horizon.  A repeated outcome can return to zero, so it has no
        survival complement.  The rest of this description is about a survival fit.

        ``scale="risk"`` reports what the fit estimated, the cumulative risk
        :math:`F(t)` and the risk difference between regimens at each horizon.
        ``scale="survival"`` reports :math:`S(t) = 1 - F(t)` instead.  The ``view``
        column names the requested view; the ``scale`` column keeps the vocabulary
        :meth:`to_frame` reports, ``"level"`` or ``"difference"``, which is what
        separates a level row from a contrast row without reading any name.

        A fit that declared **two or more** causes refuses the survival view, because
        event-free survival is the complement of the *sum* of the cause-specific
        incidences and not the complement of one of them.  With a single declared cause
        that sum is that one incidence, so the complement is event-free survival and the
        view is reported.

        The map from one to the other is **not** one rule.  For a level,
        :math:`S = 1 - F`: the estimate is mirrored about a half and so is its interval.
        For a *contrast* it is :math:`S_a - S_b = -(F_a - F_b)`: the estimate is negated
        and the interval negated and swapped.  Applying ``1 - x`` to a risk difference
        would report ``1 - RD``, which is not a quantity, with an interval that would
        look perfectly reasonable -- so this branches on
        :attr:`~cleverly.inference.ParameterEstimate.scale` rather than on the caller
        getting it right.  The standard error is the same either way, both maps being
        linear with slope of modulus one.

        The ``time`` column lives here rather than on :meth:`to_frame`, which keeps the
        column names a point-treatment fit reports.

        A restricted mean that ``restricted_horizons=`` stored sums the curve, so it has no
        row here; :meth:`to_frame` lists it.

        On ``scale="survival"`` a level row's ``estimand`` is **not** a key of this
        result: the complement of ``risk_regimen[always @ t=2]`` is reported as
        ``survival_regimen[always @ t=2]``, which the fit never estimated under that
        name.  A contrast row keeps its ``ate_regimen[...]`` name, which is a key, the
        difference being the same parameter up to a sign.  The ``parameter`` column
        carries the key either way, so ``result[row.parameter]`` is defined for every row
        of every view and ``result[row.estimand]`` is not.

        Parameters
        ----------
        scale : {"risk", "survival", "mean"} or None
            Outcome scale for levels and contrasts.  ``None`` reads ``"risk"`` on a survival
            fit and ``"mean"`` on a repeated outcome.

        Returns
        -------
        dataframe
            One row per regimen, cause, and horizon in the input backend, with these
            columns.

            ``estimand``
                The name of the quantity the row reports, under the requested view.
            ``parameter``
                The key of the estimate the row was derived from, always in
                ``result.estimates``.
            ``regimen``
                The regimen of a level, or the ``"a vs b"`` contrast string of a
                difference.
            ``cause``
                The absorbing cause, on a fit that declared its causes only.
            ``time``
                The horizon, as an integer node index, or as the grid time :math:`g_k` on a
                fit with a time grid.
            ``cautions``, ``assumptions``
                Findings for the estimate on this row.
            ``inference``
                The inference status of each row, on a fit with a labelled status, shown or
                withheld, or with a parameter that carries one.
            ``psi``, ``std_err``, ``ci_lower``, ``ci_upper``
                The estimate, its standard error, and its confidence interval, under
                the requested view.  On a fit whose status supplies no inference the
                three spread columns are ``plugin_std_err``, ``plugin_interval_lower``
                and ``plugin_interval_upper``, a diagnostic, as :meth:`to_frame` names
                them.  On a fit that supplies inference, a row with a parameter status
                has NaN in the three inferential columns and its diagnostic in the three
                plug-in columns, which the frame then adds.
            ``scale``
                ``"level"`` or ``"difference"``, as :meth:`to_frame` reports it.
            ``view``
                ``"risk"``, ``"survival"`` or ``"mean"``, the view the caller requested.
            ``band_lower``, ``band_upper``
                The simultaneous band under the requested view, on a fit that holds one. Null
                on a row the band leaves out.
            ``band_cautions``, ``band_assumptions``
                The findings for the band as a whole. Both are null for a nonmember.
        """
        repeated = self.data.is_repeated
        if scale is None:
            scale = "mean" if repeated else "risk"
        if scale not in ("risk", "survival", "mean"):
            raise ValueError(f"scale must be 'risk', 'survival' or 'mean'; got {scale!r}")
        if repeated and scale != "mean":
            raise CapabilityError(
                f"this fit reports {REPEATED_NOT_A_RISK}",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=f"Use scale='mean'. {REPEATED_ALTERNATIVE}",
            )
        if self.msm is not None:
            raise CapabilityError(
                "this fit reports the coefficients of a working model, and a coefficient "
                "has no horizon to index a curve by: the horizon is inside the design, "
                "which is what lets a coefficient be a trend across horizons rather than "
                "one number per horizon. S = 1 - F is not a map on a coefficient either.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "result.to_frame() is the report for this fit, and result.coefficients() "
                    "the view that names what each one is."
                ),
            )
        if not self.data.reports_curve:
            # A riesz_tmle fit refuses a panel of outcome columns (R-X4), so it is not offered.
            riesz = self.fitted_method == "riesz_tmle"
            raise CapabilityError(
                f"this fit has one end-of-study outcome ({self.data.outcome_name!r}), so "
                "its report is a number and not a curve.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "result.to_frame() is the report for this fit."
                    if riesz
                    else "Pass one outcome column per time point, outcome=[...], to estimate a "
                    "cumulative risk at every horizon. result.to_frame() is the report for "
                    "this fit."
                ),
            )
        if not repeated and scale == "mean":
            raise ValueError(
                "scale='mean' is the view of a repeated outcome; this fit reports a "
                "cumulative risk at every horizon. Use scale='risk' or scale='survival'"
            )
        # Gated on how many causes the fit *declared*, not on whether it declared any.
        # ``outcome={"death": [...]}`` is a competing-risks declaration with one cause,
        # and ``test_one_cause_reproduces_the_single_event_fit`` pins that fit as bit for
        # bit the ``outcome=[...]`` one.  With one cause the causes' sum is that cause's
        # own incidence, so its complement *is* event-free survival: refusing it would
        # refuse a supported composition, and would make two declarations of the same
        # data disagree about what can be reported from an identical fit.
        if scale == "survival" and len(self.config.causes) > 1:
            raise CapabilityError.from_refusal(SURVIVAL_VIEW_COMPETING_REFUSAL)
        competing = self.data.is_competing
        # The names ``to_frame`` publishes for the same numbers, through the same table.
        status = self.inference_status
        # A parameter status, such as a constant-node risk, on a fit that supplies inference
        # adds the ``inference`` column and the plug-in columns, as ``to_frame`` does: that
        # row's inferential columns hold NaN and its plug-in columns hold the diagnostic.
        flagged = [e.inference for e in self.estimates.values() if not e.supplies_inference]
        mixed = supplies_inference(status) and bool(flagged)
        diagnostic = (
            not supplies_inference(status)
            or mixed
            or any(is_labelled(e.inference) for e in self.estimates.values())
        )
        std_name, low_name, high_name = (
            spread_name(name, status) for name in ("std_err", "ci_lower", "ci_upper")
        )
        plugin_names = (
            tuple(spread_name(name, flagged[0]) for name in ("std_err", "ci_lower", "ci_upper"))
            if mixed
            else ()
        )
        rows: dict[str, list[Any]] = {
            "estimand": [],
            "parameter": [],
            "regimen": [],
            **({"cause": []} if competing else {}),
            "time": [],
            "psi": [],
            "cautions": [],
            "caution_counts": [],
            "assumptions": [],
            **({"inference": []} if diagnostic else {}),
            std_name: [],
            low_name: [],
            high_name: [],
            **({column: [] for column in plugin_names} if mixed else {}),
            "scale": [],
            "view": [],
        }
        # Read from the index composed when the name was built, never split back out of
        # it.  With a cause beside the horizon inside one pair of brackets there is no
        # split that is right in general: a regimen legitimately called ``"a, b"`` would
        # send ``rpartition`` to the wrong comma, and the row would be filed under a
        # regimen that does not exist rather than failing.
        index_of = self.parameter_index or {}
        for name, estimate in self.estimates.items():
            if name in self.restricted_index:
                # A stored restricted mean is a sum over the curve, not a point on it.
                continue
            label, cause, horizon = index_of[name]
            # The plug-in bodies, which ``ci`` and ``std_error`` also read, so an ordinary
            # fit's numbers are unchanged and a diagnostic fit's are the same arithmetic.
            low, high = estimate.plugin_interval
            if scale in ("risk", "mean"):
                psi, low, high = estimate.psi, low, high
            elif estimate.scale == "level":
                psi, low, high = 1.0 - estimate.psi, 1.0 - high, 1.0 - low
            else:
                psi, low, high = -estimate.psi, -high, -low
            # Composed forward from the same index, through the same two functions that
            # built ``name`` in the first place.  Recovering the head by matching a
            # prefix would be the parsing the comment above refuses, one step later.
            head = (
                _level_head(
                    survival=not repeated, competing=competing, complement=scale == "survival"
                )
                if estimate.scale == "level"
                else CONTRAST_HEAD
            )
            reported_name = parameter_name(head, arm=_index(label, cause, horizon, True))
            rows["estimand"].append(reported_name)
            rows["parameter"].append(name)
            rows["regimen"].append(label)
            if competing:
                rows["cause"].append(cause)
            rows["time"].append(self._time_of(int(horizon)))
            rows["psi"].append(float(psi))
            for key, value in ca.export(estimate).items():
                rows[key].append(value)
            if diagnostic:
                rows["inference"].append(display_status(estimate.inference))
            withheld = mixed and not estimate.supplies_inference
            spread = (estimate.plugin_std_error, float(low), float(high))
            for column, number in zip((std_name, low_name, high_name), spread, strict=True):
                rows[column].append(np.nan if withheld else number)
            if mixed:
                for column, number in zip(plugin_names, spread, strict=True):
                    rows[column].append(number if withheld else np.nan)
            rows["scale"].append(estimate.scale)
            rows["view"].append(scale)
        if self.simultaneous is not None:
            shown = dict(self.simultaneous.bands)
            if scale == "survival":
                # The same two maps the intervals take: a level's complement, a contrast's sign.
                shown = {
                    name: (1.0 - high, 1.0 - low)
                    if self.estimates[name].scale == "level"
                    else (-high, -low)
                    for name, (low, high) in shown.items()
                }
            rows.update(band_columns(self.simultaneous, rows["parameter"], "band", shown))
        return self.data.frame_like(rows)

    def _time_of(self, horizon: int) -> int | float:
        """The reported time of node ``horizon``: its grid time, or the index itself."""
        grid = self.data.time_grid
        return int(horizon) if grid is None else float(grid[horizon - 1])

    def coefficients(self, scale: str = "link") -> Any:
        """A working model's coefficients, on the link scale or exponentiated.

        The same view :meth:`cleverly.estimators.base.TMLEResult.coefficients` is at one
        time point, and it means the same things.  ``scale="link"`` reports
        :math:`\\hat\\beta` with a Wald interval on the scale the model is linear on;
        ``scale="ratio"`` reports :math:`e^{\\hat\\beta}` with the interval exponentiated
        from that scale.  **What the exponential is depends on the link** -- a risk ratio
        under ``"log"`` and an *odds* ratio under ``"logit"`` -- and the intercept is a
        third thing again, a baseline mean or a baseline odds rather than a ratio of
        anything, so the ``scale`` column names which each row is.  An intercept is found
        by its column being constant one, not by its name.

        Refused on an identity-link fit, where :math:`e^\\beta` of a risk difference is
        not a quantity, and on a fit with no working model.  Nothing is re-estimated.

        Parameters
        ----------
        scale : {"link", "ratio"}
            Coefficient scale to report.

        Returns
        -------
        dataframe
            One row per working-model coefficient in the input backend. On either scale,
            ``event_free_visits`` identifies visits at which an SDR or IPSI survival
            regression used only zeros or only ones, when any coefficient reads one.
        """
        if scale not in ("link", "ratio"):
            raise ValueError(f"scale must be 'link' or 'ratio'; got {scale!r}")
        if self.msm is None:
            raise CapabilityError(
                "this fit has no working model, so it reports a mean per regimen rather "
                "than coefficients.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "result.to_frame() is its report. Declare msm= to project those means "
                    "onto a model whose coefficients are the parameters."
                ),
            )
        if scale == "ratio" and self.msm.link == "identity":
            raise CapabilityError(
                "an identity-link working model's coefficients are risk differences, and "
                "exp() of a difference is not a quantity anybody reports.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "Declare link='log' for coefficients that are log risk ratios, or "
                    "link='logit' for log odds ratios, and this view exponentiates those."
                ),
            )
        ratio = "risk ratio" if self.msm.link == "log" else "odds ratio"
        rows: list[dict[str, Any]] = []
        for msm_fit in self.msm_fits:
            for column, term in enumerate(self.msm.terms):
                inside = term if msm_fit.cause is None else f"{term}{CAUSE_INFIX}{msm_fit.cause}"
                estimate = self.estimates[f"msm_regimen[{inside}]"]
                if scale == "link":
                    rows.append(estimate.to_dict())
                    continue
                exponentiated = replace(
                    estimate, psi=float(np.exp(estimate.psi)), log_psi=estimate.psi, scale="ratio"
                )
                row = exponentiated.to_dict()
                row["scale"] = (
                    "baseline" if bool(np.all(self.msm.design[:, :, column] == 1.0)) else ratio
                )
                rows.append(row)
        return self.data.frame_like(columns_of(rows))

    def plot(self, **kwargs: Any) -> Any:
        """Plot the fit: its curve over time, or its estimates when it has no curve.

        A fit with a report at each time point draws the survival, risk or mean-outcome
        curve of each regimen, the difference between regimens below it, and the number of
        units still following each regimen. A fit with one end-of-study outcome, or one that
        reports the coefficients of a working model, has no curve and draws the forest plot
        of its estimates.

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.curve` (``scale=``, ``measure=``, ``band=``,
            ``cause=``, ``regimens=``, ``labels=``, ``units=``, ``time_label=`` and
            ``title=``), or to :func:`cleverly.plotting.forest` when the fit has no curve
            (``labels=``, ``title=``, ``subtitle=``, ``outcome_label=``, ``units=``,
            ``truth=``, ``include_null=`` and ``ax=``).

        Returns
        -------
        Figure
            The curve in two or three panels, or the forest plot.

        Raises
        ------
        CapabilityError
            When the fit refuses the requested view, with the fit's own reason.
        ValueError
            When a fit without a curve is given an option that only a curve takes.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly.datasets import make_longitudinal_survival
        >>> from cleverly.longitudinal import LTMLE
        >>> frame, _ = make_longitudinal_survival(n=300, seed=0)
        >>> result = LTMLE(
        ...     {"always": 1, "never": 0},
        ...     n_folds=1,
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     censoring_learner=LogisticRegression(max_iter=1000),
        ... ).fit(
        ...     frame,
        ...     outcome=["Y1", "Y2"],
        ...     treatment=["A1", "A2"],
        ...     baseline=["W1", "W2"],
        ...     time_varying=[[], ["L2"]],
        ...     censoring=["C1", "C2"],
        ... )
        >>> fig = result.plot()
        >>> fig.axes[0].get_title(loc="left")
        'Risk over time'
        >>> plt.close(fig)
        """
        from ..plotting import curve, forest

        if self.data.reports_curve and self.msm is None:
            return curve(self, **kwargs)
        only_curve = sorted(
            set(kwargs) & {"scale", "measure", "band", "cause", "regimens", "time_label"}
        )
        if only_curve:
            reported = (
                "the coefficients of a working model"
                if self.msm is not None
                else f"one end-of-study mean of {self.data.outcome_name!r}"
            )
            from .._refusal import RefusalReason
            from ..exceptions import CapabilityError

            raise CapabilityError(
                f"{', '.join(only_curve)} draw a curve over time, and this fit reports "
                f"{reported}, so it has no curve",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "plot() draws its estimates as a forest plot, which takes labels=, "
                    "title=, subtitle=, units= and ax="
                ),
            )
        return forest(self, **kwargs)

    def to_frame(self) -> Any:
        """One row per reported parameter, in the backend the data came from.

        Built from :meth:`~cleverly.inference.ParameterEstimate.to_dict`, so the columns
        are the ones a point-treatment fit reports under the same names.  Two result
        objects in one library disagreeing on the name of every column is a worse cost
        than the one this saved.

        Returns
        -------
        dataframe
            One row per reported parameter, in the backend the data arrived in.  A fit with
            a time grid adds a ``time`` column, the grid time of each parameter's horizon.
            The optional ``event_free_visits`` column explains which visits withhold
            an SDR or IPSI coefficient interval, including visits where the regression
            used only ones.
            A fit with a simultaneous band adds ``simultaneous_lower``, ``simultaneous_upper``
            and the band's ``simultaneous_cautions``,
            ``simultaneous_caution_counts`` and ``simultaneous_assumptions``.
            These are null on a row the band leaves out.
            ``result.bootstrap_band`` holds the bootstrap band, which these columns do not show.
        """
        rows = [estimate.to_dict() for estimate in self.estimates.values()]
        # A parameter status, such as a constant-node risk, gives its row the plug-in column
        # names and an ``inference`` column, so the frame holds the union of the columns and
        # every row names its status.
        keys = list(dict.fromkeys(key for row in rows for key in row))
        for row, estimate in zip(rows, self.estimates.values(), strict=True):
            if "inference" in keys:
                row.setdefault("inference", display_status(estimate.inference))
        payload = columns_of(rows)
        if self.data.time_grid is not None and (self.parameter_index or self.restricted_index):
            # A fit with a time grid reports each horizon's grid time beside its name, which
            # carries the node index; a stored restricted mean reports its restriction time.
            index = self.parameter_index or {}
            payload["time"] = [
                self._time_of(index[name][2])
                if name in index
                else self._restriction_time(self.restricted_index[name][3])
                if name in self.restricted_index
                else None
                for name in self.estimates
            ]
        payload.update(band_columns(self.simultaneous, list(self.estimates), "simultaneous"))
        return self.data.frame_like(payload)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the fit, laid out like a statsmodels summary.

        The header names the question, the data and the models; the tables give each
        estimate with its standard error, interval and p-value, what each row estimates,
        and what each plan assigns and how many units followed it; numbered notes say what
        changes how to read a number on this fit only.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"short"`` prints the analysis. ``"full"`` adds the assumptions behind a
            causal reading, the settings that bounded the fit, the method's own details and
            the study description.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``header``, ``tables``,
            ``notes`` and ``sections`` hold the same content as data, and ``as_html()``
            renders it for a notebook.
        """
        from ._summary import longitudinal_summary

        return longitudinal_summary(self, check_detail(detail))

    def _declared_rule(self) -> str:
        """The stopping rule the fit declared, ``"relative"`` when it declared none."""
        for fit in self.fits.values():
            if fit.hazard is not None and fit.hazard.stopping != "relative":
                return fit.hazard.stopping
            for step in fit.steps:
                if step.fluctuation is not None and step.fluctuation.stopping != "relative":
                    return step.fluctuation.stopping
        return "relative"

    def __repr__(self) -> str:
        from ._summary import longitudinal_repr

        return longitudinal_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    @staticmethod
    def _max_truncated(fit: RegimenFit) -> tuple[float, int]:
        """Largest on-score truncation share and its earliest node.

        Of the out-of-fold mechanism the fit retained, which is the one its targeting
        divided by.
        """
        shares = []
        for node in fit.scored_nodes:
            clipped = _clipped_prefix(
                fit.cumulative_unbounded, fit.cumulative, node.time, node.trained_on
            )
            shares.append((float(np.mean(clipped)) if clipped.size else 0.0, node.time))
        return max(shares, key=lambda item: (item[0], -item[1]))


def _run_recursion(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    *,
    msm: RegimenMSM | None,
    horizons: Sequence[int],
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    alpha: float | str | None,
    max_iter: int | None,
    tol: float | None,
    n_jobs: int,
    estimator: str = "tmle",
    fold_mechanisms: Sequence[FoldMechanism] = (),
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    normalization: str | None = None,
    parametric: bool = True,
    gformula: GFormulaSettings | None = None,
    node_bounds: dict[str | None, dict[int, NodeBound]] | None = None,
    fold_first: bool = False,
    joint: Mapping[tuple[str, int], StitchedInitial] | None = None,
) -> tuple[dict[str, RegimenFit], tuple[MSMRegimenFit, ...]]:
    """Run the backward recursion over every reported cell, and file the fits by key.

    The one driver :meth:`LTMLE.fit` and :func:`_refit_bound` share.  The statistically
    dangerous arithmetic was never duplicated -- both paths call the same
    :func:`~cleverly.longitudinal.sequential.fit_regimen` and
    :func:`~cleverly.longitudinal.msm.fit_regimens_msm` -- but the *driver* was: the same
    nine solver settings and the same plan, cause and horizon ordering, written twice.  One
    driver is what makes a divergence between the two unrepresentable: a setting reaches the
    recursion once, so neither path can pass it differently from the other.

    Note what one driver does not protect.  Those functions default every solver argument,
    and the settings below reach them as a splatted dict.  So dropping one leaves *both*
    paths on that function's default in silence, and no signature here turns that into a
    ``TypeError``.  That would need the defaults removed in
    :mod:`cleverly.longitudinal.sequential` and :mod:`cleverly.longitudinal.msm`, where the
    nine arguments are declared.

    Parameters
    ----------
    data : LongitudinalData
        Validated time-ordered study data.
    plans : sequence of Plan
        Resolved regimens, each with the arms it assigned this sample.
    mechanism : Mechanism
        The fitted treatment and observation mechanisms.
    msm : RegimenMSM or None
        The *evaluated* working model, or ``None`` for a mean per regimen.
    horizons : sequence of int
        The nodes a parameter is reported at.
    outcome_learner : object
        Learner for the regression at the reported horizon.
    pseudo_learner : object
        Learner for the intermediate pseudo-outcome regressions.
    folds : Folds
        Realized outer-fold assignment.
    scaler : OutcomeScaler
        Transformation between observed and targeting scales.
    g_bounds : tuple of float
        Truncation applied to each cumulative mechanism probability.
    alpha : float or None
        Probability shrink applied before the logit.  ``None`` on an SDR fit.
    max_iter : int or None
        Maximum targeting iterations per node.  ``None`` on an SDR fit.
    tol : float or None
        Targeting tolerance per node.  ``None`` on an SDR fit.
    n_jobs : int
        Worker count for the parallel fan-out.
    estimator : {"tmle", "sdr", "ipsi", "gcomp", "ipw", "parametric_gformula"}
        Which recursion runs.
    fold_mechanisms : sequence of FoldMechanism
        Each outer fold's own mechanism, on a cross-fitted SDR or IPSI fit.
    stopping : {"relative", "scaled_var", "sample_size"}
        The rule that decides each node's score equation is solved.  Only a TMLE fit reads it.
    step_bound : float or None
        The longest step of one iteration of a node's targeting.  ``None`` takes the full Newton
        step.  Only a TMLE fit reads it.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate of each node's walk is reported.  Only a TMLE fit reads it.
    normalization : str or None
        The IPW normalization, on an IPW fit.
    parametric : bool
        On a g-computation or IPW fit, whether the curve is the stacked one.  The status reads
        the same flag, so the two agree.
    gformula : GFormulaSettings or None
        On a parametric g-formula fit, the simulation settings.
    node_bounds : dict or None
        On a TMLE fit, the resolved bound of each bounded node, by cause (``None`` is the
        one cause of a fit without competing risks) and one-based node.  Only a TMLE fit
        reads it.
    fold_first : bool
        On a cross-fitted working-model fit, keep each fold's untargeted first-node values
        (:attr:`~cleverly.longitudinal.msm.MSMRegimenFit.fold_first`).
    joint : mapping or None
        On a ``joint_learner=`` fit, the stitched initial fit of each ``(regimen label,
        horizon)``, which the pooled fluctuation targets in place of the fold recursions.

    Returns
    -------
    tuple
        The fits keyed by :func:`_fit_key`, and the projection fits, empty without a
        working model.
    """
    if estimator == "parametric_gformula":
        assert msm is None and gformula is not None
        return _run_gformula(
            data,
            plans,
            mechanism,
            settings=gformula,
            scaler=scaler,
            g_bounds=g_bounds,
            horizons=horizons,
        ), ()
    if estimator in _BASELINES:
        assert msm is None
        return _run_baseline(
            data,
            plans,
            mechanism,
            horizons=horizons,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            scaler=scaler,
            g_bounds=g_bounds,
            estimator=estimator,
            normalization=normalization,
            parametric=parametric,
        ), ()
    if estimator == "ipsi":
        return _run_ipsi(
            data,
            plans,
            mechanism,
            msm=msm,
            horizons=horizons,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            folds=folds,
            scaler=scaler,
            g_bounds=g_bounds,
            fold_mechanisms=fold_mechanisms,
            n_jobs=n_jobs,
        )
    if estimator == "sdr":
        return _run_sdr(
            data,
            plans,
            mechanism,
            msm=msm,
            horizons=horizons,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            folds=folds,
            scaler=scaler,
            g_bounds=g_bounds,
            fold_mechanisms=fold_mechanisms,
            n_jobs=n_jobs,
        )
    assert alpha is not None and max_iter is not None and tol is not None
    recursion = {
        "outcome_learner": outcome_learner,
        "pseudo_learner": pseudo_learner,
        "folds": folds,
        "scaler": scaler,
        "g_bounds": g_bounds,
        "alpha": alpha,
        "max_iter": max_iter,
        "tol": tol,
        "n_jobs": n_jobs,
        "stopping": stopping,
        "step_bound": step_bound,
        "step_search": step_search,
        "iterate": iterate,
    }
    # ``None`` on a single-event or end-of-study fit, so the comprehension below is one
    # loop deeper for every fit and a second code path for none.
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    ratios = {plan.label: node_ratios(data, plan, mechanism) for plan in plans}
    if msm is None:
        return {
            _fit_key(plan.label, cause, horizon, data.reports_curve): _with_node_ratio(
                fit_regimen(
                    data,
                    plan,
                    mechanism,
                    horizon=horizon,
                    cause=cause,
                    node_bounds=None if node_bounds is None else node_bounds.get(cause),
                    stitched=None if joint is None else joint[(plan.label, horizon)],
                    **recursion,
                ),
                ratios[plan.label],
                mechanism,
            )
            # Regimen-outer, then cause, then horizon, so the report reads down one curve
            # at a time rather than across the regimens at each time.
            for plan in plans
            for cause in causes
            for horizon in horizons
        }, ()
    # The per-cell fits come back so that ``diagnostics()`` can report the leverage and
    # risk sets, which are questions about a regimen and are the same questions whether or
    # not a working model summarises it.
    msm_fits = tuple(
        fit_regimens_msm(
            data, plans, mechanism, msm, cause=cause, keep_first=fold_first, **recursion
        )
        for cause in causes
    )
    return {
        _fit_key(fit.regimen.label, fit.cause, fit.horizon, data.reports_curve): _with_node_ratio(
            fit, ratios[fit.regimen.label], mechanism
        )
        for msm_fit in msm_fits
        for fit in msm_fit.fits
    }, msm_fits


def _observed_cumulative(
    data: LongitudinalData, mechanism: Mechanism, g_bounds: tuple[float, float]
) -> tuple[FloatArray, FloatArray]:
    """The raw and bounded ``(n, T)`` cumulative mechanism at each unit's observed history.

    The diagnostics of a hazard fit with a treatment at several nodes, which reads its
    weights along the treatment paths of its regimens.  Each node's treatment factor is the
    out-of-fold probability of the observed arm, and its retention factor the out-of-fold
    retention at the observed history.  A row with no treatment at a node reads code zero
    there, which no diagnostic reads.
    """
    lower, upper = g_bounds
    rows = np.arange(data.n)
    running = np.ones(data.n)
    raw_columns = []
    for time in range(1, data.n_times + 1):
        codes = np.asarray(np.nan_to_num(data.treatment[:, time - 1], nan=0.0), dtype=np.int64)
        running = running * np.asarray(mechanism.treatment_observed[time - 1])[rows, codes]
        if data.censoring_names:
            running = running * np.asarray(mechanism.censoring_observed[time - 1], dtype=float)
        raw_columns.append(running)
    raw = np.column_stack(raw_columns)
    return raw, np.clip(raw, lower, upper)


def _run_hazard(
    data: LongitudinalData,
    plans: Sequence[Plan],
    levels: Sequence[Plan],
    mechanism: Mechanism,
    initial: InitialHazards,
    *,
    horizons: Sequence[int],
    g_bounds: tuple[float, float],
    alpha: float | str,
    algorithm: HazardAlgorithm,
    max_iter: int,
    tol: float,
    step_size: float,
    node_bounds: dict[str | None, dict[int, NodeBound]] | None = None,
    stopping: str = "relative",
    step_bound: float | None = None,
    step_search: bool = True,
    iterate: str = "last",
    separable: Sequence[SeparablePlan] = (),
    msm: RegimenMSM | None = None,
    cross_fitted: bool = False,
) -> tuple[dict[str, RegimenFit], tuple[MSMRegimenFit, ...]]:
    """Target the initial hazards, and file the fits and any working-model projections.

    The one driver :meth:`LTMLE.fit` and :func:`_refit_bound` share on a hazard fit.

    Parameters
    ----------
    data : LongitudinalData
        A survival panel of a held design.
    plans : sequence of Plan
        The regimens' plans.
    levels : sequence of Plan
        One static plan per treatment level, from
        :func:`~cleverly.longitudinal.hazard.level_plans`.
    mechanism : Mechanism
        The mechanism, evaluated at every regimen and every level.
    initial : InitialHazards
        The initial hazards.
    horizons : sequence of int
        The reported horizons.
    g_bounds : tuple of float
        Truncation applied to each cumulative mechanism probability.
    alpha : float or "auto"
        The probability bound of every hazard.
    algorithm : {"per_horizon", "one_step"}
        The targeting algorithm.
    max_iter : int
        Outer iterations per horizon of a per-horizon fit.
    tol : float
        Relative-score tolerance.
    step_size : float
        The first step of a one-step walk.
    node_bounds : dict or None
        The resolved hazard-scale bounds by cause and one-based node, ``None`` when no node
        is bounded.
    stopping : {"relative", "scaled_var", "sample_size"}
        The stopping rule of the targeting.  A declared rule reads the data's clusters as
        its units, with a span of one, since a hazard lies on the ``[0, 1]`` scale.
    step_bound : float or None
        The longest per-horizon step in ``epsilon``.
    step_search : bool
        Whether a bounded step searches its length.
    iterate : {"last", "best"}
        Which iterate the targeting reports.
    separable : sequence of SeparablePlan
        The separable interventions.  When there is one, every regimen is targeted by
        :func:`~cleverly.longitudinal.separable.target_separable`, on initial hazards
        fitted in the declared order.
    msm : RegimenMSM or None, default None
        The evaluated working model.  With one, the walk targets its coefficient scores
        (:func:`~cleverly.longitudinal.hazard.target_hazard_msm`).
    cross_fitted : bool, default False
        Whether the initial hazards are out of fold.  Read only beside ``msm``.

    Returns
    -------
    tuple
        The fits keyed by :func:`_fit_key`, and one projection per cause of a working-model
        fit, empty without one.  On a fit with ``ratio_trim=`` every fit carries its plan's
        trim, whichever engine targeted it.  When the trim moves a weight, each regimen of a
        fit without ``msm=`` is targeted by its own walk, so its fit equals the fit of that
        regimen alone.
    """
    if (
        len(plans) > 1
        and mechanism.ratio_trims
        and not separable
        and msm is None
        and not any(plan.has_mtp for plan in plans)
    ):
        # Under a binding trim the remainder does not vanish, so a regimen's limit would
        # depend on which other scores one set of hazards solves, and the trimmed static and
        # policy targets are nearly collinear, which stalls a joint one-step walk.  Each
        # regimen is then targeted by its own walk on its own copy of the initial hazards, as
        # each modified treatment policy is below, so its fit is its fit alone.  A trim that
        # moves no weight keeps the shared walk, bit for bit.
        owner = path_slots(data, plans, capped=False).owner if is_multinode(data) else None
        own = [_own_slots(levels, owner, r) for r in range(len(plans))]
        if any(
            trimmed_weights(data, [plan], slots, mechanism, g_bounds) is not None
            for plan, slots in zip(plans, own, strict=True)
        ):
            apart: dict[str, RegimenFit] = {}
            for r, (plan, slots) in enumerate(zip(plans, own, strict=True)):
                alone, _ = _run_hazard(
                    data,
                    [plan],
                    slots,
                    mechanism,
                    _own_hazards(initial, owner, r),
                    horizons=horizons,
                    g_bounds=g_bounds,
                    alpha=alpha,
                    algorithm=algorithm,
                    max_iter=max_iter,
                    tol=tol,
                    step_size=step_size,
                    node_bounds=node_bounds,
                    stopping=stopping,
                    step_bound=step_bound,
                    step_search=step_search,
                    iterate=iterate,
                )
                apart.update(alone)
            return apart, ()
    pairs = [mechanism.cumulative_with_unbounded(data, level, g_bounds) for level in levels]
    node_scale = hazard_bounds(node_bounds, data.n_times, data.cause_labels or (None,))
    stop = (
        None
        if stopping == "relative"
        else StopContext(data.cluster, 1.0, positive_rows(data.weights))
    )
    walked = [plan for plan in plans if plan.has_mtp]
    if walked:
        # Each modified treatment policy is targeted by its own weighted walk (X70 part
        # (c)), and the other regimens by the shared walk.  The separable and working-model
        # refusals (H20, H19) keep a policy away from those two branches.
        assert not separable and msm is None
        shared = [plan for plan in plans if not plan.has_mtp]
        by_label: dict[str, dict[str, RegimenFit]] = {}
        if shared:
            shared_fits, _ = _run_hazard(
                data,
                shared,
                levels,
                mechanism,
                initial,
                horizons=horizons,
                g_bounds=g_bounds,
                alpha=alpha,
                algorithm=algorithm,
                max_iter=max_iter,
                tol=tol,
                step_size=step_size,
                node_bounds=node_bounds,
                stopping=stopping,
                step_bound=step_bound,
                step_search=step_search,
                iterate=iterate,
            )
            for key, fit in shared_fits.items():
                by_label.setdefault(fit.regimen.label, {})[key] = fit
        for plan in walked:
            cumulative = mechanism.cumulative_with_unbounded(data, plan, g_bounds)
            inputs = mtp_inputs(
                data,
                plan,
                mtp_slots(data, plan),
                cumulative[1],
                [pair[1] for pair in pairs],
                alpha=alpha,
                node_bounds=node_scale,
            )
            walk = target_mtp(
                data,
                plan,
                initial,
                inputs,
                cumulative,
                node_ratio=node_ratios(data, plan, mechanism),
                horizons=horizons,
                alpha=alpha,
                algorithm=algorithm,
                max_iter=max_iter,
                tol=tol,
                step_size=step_size,
                stopping=stopping,
                stop=stop,
                step_bound=step_bound,
                step_search=step_search,
                iterate=iterate,
            )
            by_label[plan.label] = {
                _fit_key(label, cause, horizon, True): fit
                for (label, cause, horizon), fit in walk.items()
            }
        # Report order: regimen-outer, as the shared walk files its fits.
        ordered = {key: fit for plan in plans for key, fit in by_label[plan.label].items()}
        return _with_trims(ordered, mechanism), ()
    if is_multinode(data):
        unbounded, bounded = _observed_cumulative(data, mechanism, g_bounds)
    else:
        rows = np.arange(data.n)
        observed = np.asarray(np.nan_to_num(data.treatment[:, 0], nan=0.0), dtype=np.int64)
        unbounded = np.stack([pair[0] for pair in pairs], axis=2)[rows, :, observed]
        bounded = np.stack([pair[1] for pair in pairs], axis=2)[rows, :, observed]
    # Separable regimens refuse ratio_trim=, so only the shared walk and msm= read the trim.
    trimmed = None if separable else trimmed_weights(data, plans, levels, mechanism, g_bounds)
    if separable:
        # The separable refusals refuse msm= beside a Separable regimen.
        assert msm is None
        targeted = target_separable(
            data,
            plans,
            separable,
            initial.hazards,
            [pair[1] for pair in pairs],
            [pair[0] for pair in pairs],
            (unbounded, bounded),
            horizons=horizons,
            alpha=alpha,
            tol=tol,
            step_size=step_size,
        )
        return {
            _fit_key(label, cause, horizon, True): fit
            for (label, cause, horizon), fit in targeted.items()
        }, ()
    if msm is not None:
        # R-i3 refuses node_bounds= beside msm= at construction.
        assert node_scale is None
        cells, msm_fits = target_hazard_msm(
            data,
            plans,
            initial,
            [pair[1] for pair in pairs],
            (unbounded, bounded),
            msm,
            horizons=horizons,
            alpha=alpha,
            tol=tol,
            step_size=step_size,
            stopping=stopping,
            stop=stop,
            iterate=iterate,
            trimmed=trimmed,
            cross_fitted=cross_fitted,
        )
        keyed = {
            _fit_key(label, cause, horizon, True): fit
            for (label, cause, horizon), fit in cells.items()
        }
        return _with_trims(keyed, mechanism), msm_fits
    # The shared walk is the last reader of the per-level columns: they are handed over in a
    # list ``target_regimens`` empties once its inputs hold the reciprocals (X137 part 2c).
    columns = [pair[1] for pair in pairs]
    unbounded_columns = [pair[0] for pair in pairs]
    del pairs
    fits = target_regimens(
        data,
        plans,
        initial,
        columns,
        (unbounded, bounded),
        horizons=horizons,
        algorithm=algorithm,
        alpha=alpha,
        max_iter=max_iter,
        tol=tol,
        step_size=step_size,
        node_bounds=node_scale,
        stopping=stopping,
        stop=stop,
        step_bound=step_bound,
        step_search=step_search,
        iterate=iterate,
        trimmed=trimmed,
        unbounded=unbounded_columns,
    )
    keyed = {
        _fit_key(label, cause, horizon, True): fit for (label, cause, horizon), fit in fits.items()
    }
    return _with_trims(keyed, mechanism), ()


def _own_slots(levels: Sequence[Plan], owner: IntArray | None, regimen: int) -> list[Plan]:
    """The level plans, or on a design with several treatment nodes the regimen's own path slots.

    ``owner`` is :attr:`~cleverly.longitudinal.hazard.PathSlots.owner`, ``None`` on a held
    design, whose regimens all read every level.
    """
    if owner is None:
        return list(levels)
    return [levels[int(u)] for u in np.flatnonzero(owner == regimen)]


def _own_hazards(initial: InitialHazards, owner: IntArray | None, regimen: int) -> InitialHazards:
    """The initial hazards at the regimen's own path slots, or all of them on a held design.

    A regimen's slots come from regressions fitted on the observed rows, so they hold the
    values a fit of that regimen alone predicts.
    """
    if owner is None:
        return initial
    slots = np.flatnonzero(owner == regimen)
    return replace(initial, hazards=np.asarray(initial.hazards[:, :, slots, :], dtype=float))


def _with_trims(fits: dict[str, RegimenFit], mechanism: Mechanism) -> dict[str, RegimenFit]:
    """The hazard fits, each with its plan's trim on a fit with ``ratio_trim=``.

    Every other field is kept, so the ``node_ratio`` that a modified treatment policy's walk
    and the backward pass file stays.
    """
    if not mechanism.ratio_trims:
        return fits
    return {
        key: replace(fit, ratio_trim=mechanism.ratio_trims.get(fit.regimen.label))
        for key, fit in fits.items()
    }


def _project_fits(
    fits: Mapping[str, RegimenFit],
) -> tuple[dict[str, RegimenFit], tuple[tuple[str, str | None, int, float, float], ...]]:
    """Project each regimen's and cause's levels onto a non-decreasing curve.

    Unit-weight isotonic regression over the reported horizons, in horizon order
    (Westling, van der Laan and Carone 2020, Section 2.1).  Only the level moves: the
    influence curve, and so every standard error, is the fit's own.  A pooled level is the
    average of its horizons' levels, so its possible shift from unseen treatment histories is
    the average of theirs. An excluded hazard limit leaves the projection and can only
    be raised to the largest preceding risk.

    Parameters
    ----------
    fits : mapping of str to RegimenFit
        The fits keyed by :func:`_fit_key`.

    Returns
    -------
    tuple
        The fits with projected levels, and ``(regimen, cause, horizon, before, after)`` of
        every level the projection moved.
    """
    curves: dict[tuple[str, str | None], list[str]] = {}
    for key, fit in fits.items():
        curves.setdefault((fit.regimen.label, fit.cause), []).append(key)
    out = dict(fits)
    moves: list[tuple[str, str | None, int, float, float]] = []
    for (label, cause), keys in curves.items():
        keys = sorted(keys, key=lambda key: fits[key].horizon)
        values = np.array([fits[key].psi_scaled for key in keys])
        ordinary = np.array([not fits[key].hazard_limit_excluded for key in keys])
        if ordinary.all():
            projected = project_curves(values[None, :])[0]
        else:
            projected = values.copy()
            if ordinary.any():
                projected[ordinary] = project_curves(values[None, ordinary])[0]
            projected[~ordinary] = np.maximum.accumulate(projected)[~ordinary]
        for key, before, after in zip(keys, values, projected, strict=True):
            if after != before:
                out[key] = replace(fits[key], psi_scaled=float(after))
                moves.append((label, cause, fits[key].horizon, float(before), float(after)))
        for level in np.unique(projected[ordinary & (projected != values)]):
            block = [
                key
                for key, after in zip(keys, projected, strict=True)
                if after == level and not fits[key].hazard_limit_excluded
            ]
            hits = tuple(hit for key in block for hit in fits[key]._level_hits)
            if hits:
                for key in block:
                    out[key] = replace(out[key], _level_hits=hits)
            records = [fits[key].unseen_history for key in block]
            shift = float(np.mean([0.0 if item is None else item.shift for item in records]))
            for key, record in zip(block, records, strict=True):
                if record is not None:
                    out[key] = replace(
                        out[key], unseen_history=replace(record, shift=shift, last=None)
                    )
    return out, tuple(moves)


def _project_bands(
    bands: SimultaneousBands | None,
    index: Mapping[str, tuple[str, str | None, int]] | None,
) -> SimultaneousBands | None:
    """Project the band limits of every level curve, and keep every contrast's band.

    Each curve's lower limits and upper limits are projected by the same unit-weight
    isotonic regression as its levels (Westling et al. 2020, Section 2.1 and Theorem 1
    (iv)-(v)): the projected band covers whenever the band it came from covers, and is no
    wider on average or at its maximum.  A contrast keeps its band as built.

    Parameters
    ----------
    bands : SimultaneousBands or None
        The band built at the unprojected levels.
    index : mapping or None
        ``name -> (regimen, cause, horizon)`` of every reported name.

    Returns
    -------
    SimultaneousBands or None
        The band with projected level limits.
    """
    if bands is None or index is None:
        return bands
    curves: dict[tuple[str, str | None], list[tuple[int, str]]] = {}
    for name in bands.bands:
        if name.startswith(CONTRAST_HEAD) or name not in index:
            continue
        label, cause, horizon = index[name]
        curves.setdefault((label, cause), []).append((horizon, name))
    limits = dict(bands.bands)
    for members in curves.values():
        names = [name for _, name in sorted(members)]
        lower = project_curves(np.array([[bands.bands[name][0] for name in names]]))[0]
        upper = project_curves(np.array([[bands.bands[name][1] for name in names]]))[0]
        for name, low, high in zip(names, lower, upper, strict=True):
            limits[name] = (float(low), float(high))
    return replace(bands, bands=limits)


def _run_baseline(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    *,
    horizons: Sequence[int],
    outcome_learner: Learner,
    pseudo_learner: Learner,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    estimator: str,
    normalization: str | None,
    parametric: bool,
) -> dict[str, RegimenFit]:
    """The g-computation and IPW branch of :func:`_run_recursion`, in the same cell order.

    Each cell is fitted in sample and alone: neither estimator pools a step across cells.
    """
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    ratios = {plan.label: node_ratios(data, plan, mechanism) for plan in plans}
    factors = mechanism_factors(data, mechanism) if estimator == "ipw" and parametric else None
    fits: dict[str, RegimenFit] = {}
    for plan in plans:
        for cause in causes:
            for horizon in horizons:
                if estimator == "gcomp":
                    fit = fit_gcomp_cell(
                        data,
                        plan,
                        mechanism,
                        scaler=scaler,
                        g_bounds=g_bounds,
                        horizon=horizon,
                        cause=cause,
                        outcome_learner=outcome_learner,
                        pseudo_learner=pseudo_learner,
                        stacked=parametric,
                    )
                else:
                    assert normalization is not None
                    fit = fit_ipw_cell(
                        data,
                        plan,
                        mechanism,
                        scaler=scaler,
                        g_bounds=g_bounds,
                        horizon=horizon,
                        cause=cause,
                        normalization=normalization,
                        factors=factors,
                    )
                key = _fit_key(plan.label, cause, horizon, data.reports_curve)
                fits[key] = _with_node_ratio(fit, ratios[plan.label], mechanism)
    return fits


def _run_gformula(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    *,
    settings: GFormulaSettings,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    horizons: Sequence[int],
) -> dict[str, RegimenFit]:
    """The parametric g-formula branch of :func:`_run_recursion`, in the same cell order.

    The models are fitted once and every plan reads the same uniforms, so a contrast is the
    difference of two cells that share their simulation error.
    """
    # Diagnostics need the tilted laws on observed histories. Keep the tilt
    # factors for draws on simulated histories.
    plans = tilted_plans(data, plans, mechanism)
    fits, _ = run_gformula(
        data,
        plans,
        mechanism,
        settings=settings,
        scaler=scaler,
        g_bounds=g_bounds,
        horizons=horizons,
    )
    ratios = {plan.label: node_ratios(data, plan, mechanism) for plan in plans}
    return {
        _fit_key(label, cause, horizon, data.reports_curve): _with_node_ratio(
            fit, ratios[label], mechanism
        )
        for (label, cause, horizon), fit in fits.items()
    }


def _run_sdr(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    *,
    msm: RegimenMSM | None,
    horizons: Sequence[int],
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    fold_mechanisms: Sequence[FoldMechanism],
    n_jobs: int,
) -> tuple[dict[str, RegimenFit], tuple[MSMRegimenFit, ...]]:
    """The SDR branch of :func:`_run_recursion`, in the same cell order.

    Every cell runs in one call, so a cross-fitted fit has one job per outer fold.  With a
    working model, each cause's cells are projected by
    :func:`~cleverly.longitudinal.msm.project_sdr_cells`.
    """
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    ratios = {plan.label: node_ratios(data, plan, mechanism) for plan in plans}
    cells = [
        SDRCell(plan.label, cause, horizon)
        for plan in plans
        for cause in causes
        for horizon in horizons
    ]
    fitted = fit_cells_sdr(
        data,
        plans,
        mechanism,
        cells,
        outcome_learner=outcome_learner,
        pseudo_learner=pseudo_learner,
        folds=folds,
        scaler=scaler,
        g_bounds=g_bounds,
        fold_mechanisms=fold_mechanisms,
        n_jobs=n_jobs,
    )
    fits = {
        _fit_key(cell.label, cell.cause, cell.horizon, data.reports_curve): _with_node_ratio(
            fit, ratios[cell.label], mechanism
        )
        for cell, fit in zip(cells, fitted, strict=True)
    }
    if msm is None:
        return fits, ()
    # The projection reads the cells in the working model's own order, which is
    # horizon-outer, not the regimen-outer order of the report.
    by_cell = {
        (cell.label, cell.cause, cell.horizon): fit for cell, fit in zip(cells, fitted, strict=True)
    }
    msm_fits = tuple(
        project_sdr_cells(
            data,
            msm,
            [by_cell[(cell.label, cause, cell.horizon)] for cell in msm.cells],
            scaler,
            cause=cause,
            cross_fitted=not folds.is_single,
        )
        for cause in causes
    )
    return fits, msm_fits


def _run_ipsi(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    *,
    msm: RegimenMSM | None,
    horizons: Sequence[int],
    outcome_learner: Learner,
    pseudo_learner: Learner,
    folds: Folds,
    scaler: OutcomeScaler,
    g_bounds: tuple[float, float],
    fold_mechanisms: Sequence[FoldMechanism],
    n_jobs: int,
) -> tuple[dict[str, RegimenFit], tuple[MSMRegimenFit, ...]]:
    """The IPSI branch of :func:`_run_recursion`, in the same cell order.

    Every cell runs in one call, so a cross-fitted fit has one job per outer fold.  With a
    working model, each cause's cells are projected by
    :func:`~cleverly.longitudinal.msm.project_sdr_cells`, which reads each cell's
    :math:`\\varphi` as it reads an SDR transform.
    """
    causes: tuple[str | None, ...] = data.cause_labels or (None,)
    cells = [
        IPSICell(plan.label, cause, horizon)
        for plan in plans
        for cause in causes
        for horizon in horizons
    ]
    fitted = fit_cells_ipsi(
        data,
        plans,
        mechanism,
        cells,
        outcome_learner=outcome_learner,
        pseudo_learner=pseudo_learner,
        folds=folds,
        scaler=scaler,
        g_bounds=g_bounds,
        fold_mechanisms=fold_mechanisms,
        n_jobs=n_jobs,
    )
    fits = {
        _fit_key(cell.label, cell.cause, cell.horizon, data.reports_curve): fit
        for cell, fit in zip(cells, fitted, strict=True)
    }
    if msm is None:
        return fits, ()
    by_cell = {
        (cell.label, cell.cause, cell.horizon): fit for cell, fit in zip(cells, fitted, strict=True)
    }
    msm_fits = tuple(
        project_sdr_cells(
            data,
            msm,
            [by_cell[(cell.label, cause, cell.horizon)] for cell in msm.cells],
            scaler,
            cause=cause,
            estimator="ipsi",
            cross_fitted=not folds.is_single,
        )
        for cause in causes
    )
    return fits, msm_fits


def _with_node_ratio(fit: RegimenFit, ratio: FloatArray | None, mechanism: Mechanism) -> RegimenFit:
    """The fit with its plan's raw per-node ratio and, under ``ratio_trim=``, its trim."""
    trim = mechanism.ratio_trims.get(fit.regimen.label)
    if ratio is None and trim is None:
        return fit
    return replace(fit, node_ratio=ratio, ratio_trim=trim)


def _declared_nodes(data: LongitudinalData, horizons: Sequence[float]) -> set[int]:
    """The node indices of declared ``horizons=``: grid times on a grid, nodes otherwise.

    Parameters
    ----------
    data : LongitudinalData
        The fitted container, whose time grid maps a grid time to its node.
    horizons : sequence of float
        The declared horizons.

    Returns
    -------
    set of int
        The one-based node index of each horizon.
    """
    grid = data.time_grid
    if grid is None:
        return {int(horizon) for horizon in horizons}
    values = np.asarray(grid, dtype=float)
    return {int(np.flatnonzero(values == float(horizon))[0]) + 1 for horizon in horizons}


@dataclass(frozen=True)
class _ReportedRows:
    """The rows of a longitudinal fit that a study keeps in its result.

    A :class:`~cleverly.CausalEffect` fits an engine that builds every level and contrast of
    its regimens, then keeps the rows of the quantity it identified. The engine reads this
    rule only to say, in a sparse-influence warning, which flagged rows the result does not
    report; the study narrows its result by the same rule, so the two cannot disagree.

    Parameters
    ----------
    prefixes : tuple of str
        The name prefixes of the identified quantity, such as ``("ate_regimen[",)``.
    horizons : tuple of float or None, default=None
        The declared horizons, when the fit also added grid times for restricted means
        only. The risks at those added times are then not reported. ``None`` keeps every
        horizon the prefixes match.
    """

    prefixes: tuple[str, ...]
    horizons: tuple[float, ...] | None = None

    def select(
        self,
        names: Iterable[str],
        parameter_index: Mapping[str, tuple[Any, ...]] | None,
        data: LongitudinalData,
    ) -> list[str]:
        """The reported names among ``names``, in their order.

        Parameters
        ----------
        names : iterable of str
            The names the fit built.
        parameter_index : mapping of str to tuple, or None
            ``name -> (regimen, cause, horizon node)`` of the fit, or ``None`` on a
            working-model fit.
        data : LongitudinalData
            The fitted container, which maps the declared horizons to nodes.

        Returns
        -------
        list of str
            Each name the result reports.
        """
        kept = [name for name in names if name.startswith(self.prefixes)]
        if self.horizons is None or parameter_index is None:
            return kept
        declared = _declared_nodes(data, self.horizons)
        return [name for name in kept if parameter_index[name][2] in declared]


def _unreported_readers(
    rule: _ReportedRows | None,
    estimates: Mapping[str, ParameterEstimate],
    parameter_index: Mapping[str, tuple[Any, ...]] | None,
    data: LongitudinalData,
) -> dict[str, tuple[str, ...]] | None:
    """Each built row a study does not report, and the reported rows whose interval reads it.

    A reported bounded contrast reads its two levels' intervals by correlated MOVER, which
    :func:`~cleverly.inference.with_components` records as its ``components``; that is the
    only way a reported interval reads another row. A contrast without components (an
    unbounded outcome, or a working-model fit) reads its own curve, so it names no row.

    Parameters
    ----------
    rule : _ReportedRows or None
        The study's rule, or ``None`` when the caller sees every row.
    estimates : mapping of str to ParameterEstimate
        The built estimates.
    parameter_index : mapping of str to tuple, or None
        The fit's parameter index.
    data : LongitudinalData
        The fitted container.

    Returns
    -------
    dict of str to tuple of str, or None
        ``None`` without a rule; otherwise each unreported name and its readers.
    """
    if rule is None:
        return None
    shown = rule.select(estimates, parameter_index, data)
    readers: dict[str, list[str]] = {name: [] for name in estimates if name not in shown}
    for name in shown:
        components = getattr(estimates[name], "components", None) or ()
        for component in components:
            if component.name in readers:
                readers[component.name].append(name)
    return {name: tuple(values) for name, values in readers.items()}


#: The engines whose estimate divides by the cumulative treatment mechanism through a sequential
#: recursion (a fluctuation for LTMLE, a transform for SDR, the incremental weights for IPSI), and
#: so take the sparse-history label (:func:`sparse_history_labels`).
_SPARSE_HISTORY_ENGINES = frozenset({"tmle", "sdr", "ipsi"})


#: What :func:`_history_count` counts, for the reason text of the label.
_HISTORY_ROWS = "rows that follow a treatment history it reads, weighted by w / prod g"


def _history_count(fits: Iterable[RegimenFit]) -> float | None:
    """The smallest history count of ``fits``, ``nan`` when one is undefined, ``None`` for none."""
    # A history no row follows reads 0, below the floor; an undefined count (nan) reads as
    # no count, which is labelled too.
    counts = [max(float(fit.effective_n), 0.0) for fit in fits]
    if not counts:
        return None
    return math.nan if any(math.isnan(count) for count in counts) else min(counts)


def sparse_history_labels(
    estimates: Mapping[str, ParameterEstimate],
    contributors: Sequence[Mapping[str, tuple[RegimenFit, ...]]],
    classification: Classification | None,
) -> dict[str, ParameterEstimate]:
    """``estimates`` with the sparse-arm label where a history they read is followed by few rows.

    The count of a regimen is the Kish count of its final node's weighted clever covariate
    (:attr:`~cleverly.longitudinal.sequential.RegimenFit.effective_n`): the rows that follow the
    arm or regime history through every time, weighted by ``w / prod g``. An estimate reads the
    smallest count over the regimens behind it and every draw. Below
    :data:`~cleverly._inference_status.ARM_SUPPORT_FLOOR` it takes
    :data:`~cleverly._inference_status.SPARSE_ARM_STATUS`, without a correction: the arm leverage
    correction is not derived for a sequential recursion (X151-F5 0.2.12 plan, section 2.1).
    Copies inside contrasts follow their own levels. Only their support records change.
    A well-supported fit is unchanged.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report.
    contributors : sequence of mapping
        Each draw's fits behind each reported name.
    classification : Classification or None
        The fit's classification, which the support of a labelled estimate reads.

    Returns
    -------
    dict of str to ParameterEstimate
        The report, labelled where the count is under the floor.
    """
    out = dict(estimates)
    counts = {}
    for name in estimates:
        count = _history_count(fit for draw in contributors for fit in draw.get(name, ()))
        if count is None:
            continue
        counts[name] = count
        out = label_sparse_arms(
            out,
            (name,),
            count,
            # Read at call time, as the cross-sectional floor is, so a test can lift it.
            _arm_leverage.ARM_SUPPORT_FLOOR,
            classification,
            what=_HISTORY_ROWS,
        )
    _component_support(estimates, out, counts)
    return out


def pooled_reads(
    contributors: Mapping[str, tuple[RegimenFit, ...]],
    fits: Iterable[RegimenFit],
    moves: Iterable[tuple[str, str | None, int, float, float]],
) -> dict[str, tuple[RegimenFit, ...]]:
    """``contributors`` with every horizon that an isotonic projection pooled into a level.

    A pooled level is the average of the levels in its block (:func:`_project_fits`), so an early
    risk can read a later horizon. The fits of one regimen and cause that share a projected level
    are its block, when the projection moved one of them. An excluded hazard limit raised to a
    pooled level reads that block too.

    Parameters
    ----------
    contributors : mapping of str to tuple of RegimenFit
        The projected fits behind each name.
    fits : iterable of RegimenFit
        Every projected fit.
    moves : iterable of tuple
        The levels that the projection moved, as :func:`_project_fits` returns them.

    Returns
    -------
    dict of str to tuple of RegimenFit
        The fits that each estimate reads, itself unchanged where no level moved.
    """
    moved = {(label, cause, after) for label, cause, _, _, after in moves}
    if not moved:
        return dict(contributors)
    blocks: dict[tuple[str, str | None, float], list[RegimenFit]] = {}
    for fit in fits:
        blocks.setdefault((fit.regimen.label, fit.cause, fit.psi_scaled), []).append(fit)

    def read(fit: RegimenFit) -> list[RegimenFit]:
        block = (fit.regimen.label, fit.cause, fit.psi_scaled)
        return blocks[block] if block in moved else [fit]

    return {
        name: tuple(other for fit in own for other in read(fit))
        for name, own in contributors.items()
    }


def policy_tie_labels(
    estimates: Mapping[str, ParameterEstimate],
    contributors: Mapping[str, tuple[RegimenFit, ...]],
    plans: Sequence[Plan],
    data: LongitudinalData,
) -> dict[str, ParameterEstimate]:
    """``estimates`` with the limit near a tie stated where one reads a fitted policy.

    A :class:`~cleverly.interventions.FittedPolicy` at a visit with categories can switch between
    policies that are about equally good, so the folds' choices need not settle and the interval
    can cover less than its level (:data:`~cleverly._support.POLICY_TIE`). The step is a
    callable, so no check sees whether it does. The sentence qualifies the interval and never
    sets the label. An estimate has it when one of the fits it reads takes such a policy at a
    visit up to the fit's horizon. A fixed plan of the same fit, a contrast of two fixed plans,
    and a risk before the first fitted visit stay without it. The copy of a level inside a
    contrast follows its own interval, which a failed refit leaves in place. An estimate that
    shows no interval loses the sentence, which a truncation replay can have taken from its fit.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report, or one draw's estimates.
    contributors : mapping of str to tuple of RegimenFit
        The fits that each name reads (:func:`pooled_reads`).
    plans : sequence of Plan
        The resolved plans, whose regimens keep their declared nodes.
    data : LongitudinalData
        The prepared data, for the kind of each visit.

    Returns
    -------
    dict of str to ParameterEstimate
        The estimates in the same order. Only support records change.
    """
    out = dict(estimates)
    first: dict[str, int] = {}
    for plan in plans:
        for time, node in enumerate(getattr(plan.regimen, "plan", ()), start=1):
            if data.node_kind(time) != "continuous" and declares_fitted((node,)):
                first.setdefault(plan.regimen.label, time)
    if not first:
        return out

    def stated(estimate: ParameterEstimate) -> ParameterEstimate:
        reads = any(
            first.get(fit.regimen.label, math.inf) <= fit.horizon
            for fit in contributors.get(estimate.name, ())
        )
        change = with_policy_tie if reads and estimate.supplies_inference else without_policy_tie
        return replace(estimate, support=change(estimate.support))

    for name, estimate in estimates.items():
        labelled = stated(estimate)
        if estimate.components is not None:
            left, right = estimate.components
            labelled = replace(labelled, components=(stated(left), stated(right)))
        out[name] = labelled
    return out


def with_target_check(estimate: ParameterEstimate, target: Target | None) -> ParameterEstimate:
    """Record whether the study measured ``target`` for this estimate.

    The Wald record, the bootstrap record and nothing else are read
    (:func:`~cleverly._support.qualify_target`). A withheld interval leaves the point estimate,
    which a check of any interval scored.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate, after every other step that stamps its label.
    target : Target or None
        What it estimates, or ``None`` for a quantity no row can declare.

    Returns
    -------
    ParameterEstimate
        The estimate with its number, curve and intervals unchanged.
    """
    _, interval = _shown_kind(estimate)
    if interval == "policy" and target is not None and target.regimens == ("natural",):
        # The option leaves the variance of the natural level at the influence curve's.
        interval = "wald"
    checked = replace(
        estimate, support=qualify_target(estimate.support._ordinary, target, interval)
    )
    return with_bootstrap_target_check(checked, target)


def _shown_kind(estimate: ParameterEstimate) -> tuple[Kind, TargetInterval]:
    """The kind of evidence a reported estimate needs, and the interval it shows."""
    if not estimate.supplies_inference:
        return "point", "point"
    if estimate.covariance_rule == "policy_weighted":
        return "wald_policy", "policy"
    return ("wald" if estimate.reference_df is None else "wald_t"), "wald"


@dataclass(frozen=True)
class _FitWidths:
    """The width of an in-sample fit's regressions, for the label of each estimate.

    Parameters
    ----------
    widths : NodeWidths
        What the fit functions reported.
    contributors : mapping of str to tuple of RegimenFit
        The fits behind each reported name.
    row : str or None
        The support row of the fit.
    refits : bool
        Whether the variance of the fit comes from refits.
    advice : str
        What to do about a wide regression.
    targets : mapping
        The target of each estimate, by name.
    descriptors : mapping
        The fitted plan through each visit, by plan label.
    """

    widths: NodeWidths
    contributors: Mapping[str, tuple[RegimenFit, ...]]
    row: str | None
    refits: bool
    advice: str
    targets: Mapping[str, Target] = field(default_factory=dict)
    descriptors: Mapping[str, tuple[str | tuple[str, ...], ...]] = field(default_factory=dict)

    def scope(self, name: str) -> G14Scope | None:
        """Check both arms before filtering out ratios within the ordinary limit."""
        target = self.targets.get(name)
        if self.row != "G14.three_arm" or target is None or target.visit != 3:
            return None
        fits = self.contributors.get(name, ())
        labels = tuple(f.regimen.label for f in fits)
        if len(set(labels)) != 2 or any(len(self.descriptors.get(k, ())) < 3 for k in labels):
            return None
        plans = tuple(self.descriptors[k][2] for k in labels)
        complete = True
        for fit in fits:
            label = fit.regimen.label
            terminal = [
                node
                for node in self.widths.read((label,), (fit.cause,), fit.horizon)
                if node.visit == 3 and node.role == "outcome"
            ]
            # The stored mate check pins both nodes to fitted horizon 3 before replay
            # sees only the contributing horizon on each past-limit ratio.
            complete &= (
                fit.horizon == 3
                and fit.cause is None
                and sorted(n.ratio.unit for n in terminal) == ["events", "plan_rows"]
                and len({n.ratio.columns for n in terminal}) == 1
                and all(
                    n.plan == label
                    and n.horizon == 3
                    and n.cause is None
                    and not n.lower_bound
                    and np.isfinite(n.ratio.units)
                    for n in terminal
                )
            )
        return G14Scope(target, plans, labels, bool(complete))

    def ratios(self, name: str) -> tuple[RegressionWidth, ...]:
        """Every ratio past its limit that the estimate ``name`` reads."""
        fits = self.contributors.get(name, ())
        found = [
            RegressionWidth(
                role=item.role,
                plan=item.plan,
                cause=item.cause,
                visit=item.visit,
                horizon=fit.horizon,
                shared=item.horizon is None,
                columns=item.ratio.columns,
                units=item.ratio.units,
                unit=item.ratio.unit,
                limit=item.ratio.limit,
                lower_bound=item.lower_bound,
                row=self.row,
                refits=self.refits,
                advice=self.advice,
            )
            for fit in fits
            for item in self.widths.of((fit.regimen.label,), (fit.cause,), fit.horizon)
        ]
        if self.widths.unread is not None:
            found.append(
                RegressionWidth(
                    role=None,
                    plan=None,
                    cause=None,
                    visit=None,
                    horizon=0,
                    shared=True,
                    columns=0,
                    units=0.0,
                    unit="plan_rows",
                    limit=DESIGN_WIDTH_LIMIT,
                    lower_bound=False,
                    row=self.row,
                    refits=self.refits,
                    advice=self.advice,
                    unread=self.widths.unread,
                )
            )
        return tuple(dict.fromkeys(found))

    def label(self, estimates: Mapping[str, ParameterEstimate]) -> dict[str, ParameterEstimate]:
        """``estimates`` with the width of what each reads, the last step of every label.

        The levels that a contrast records as its components take their own.
        """

        def labelled(estimate: ParameterEstimate) -> ParameterEstimate:
            scope = self.scope(estimate.name)
            ratios = self.ratios(estimate.name)
            if not ratios:
                return estimate
            from .._cautions import Caution
            from ..inference._readings import annotate

            estimate = annotate(
                estimate,
                (
                    Caution(
                        "fit_setting",
                        "same_rows",
                        None if ratio.unread else ratio.excess * ratio.limit,
                        ratio.limit,
                        f"{ratio.plan or estimate.name}, {ratio.role or 'design'}, "
                        f"visit {ratio.visit}, {ratio.unit}",
                    )
                    for ratio in ratios
                ),
            )
            summary = estimate.bootstrap
            if summary is not None:
                kind: Kind = "bootstrap_bca" if summary.interval == "bca" else "bootstrap"
                support = with_width(summary.support, ratios, kind, summary.interval)
                estimate = replace(estimate, bootstrap=replace(summary, support=support))
            return replace(
                estimate,
                support=with_width(
                    estimate.support._ordinary, ratios, *_shown_kind(estimate), scope=scope
                ),
            )

        out = {}
        for name, estimate in estimates.items():
            estimate = labelled(estimate)
            if estimate.components is not None:
                first, second = estimate.components
                estimate = replace(estimate, components=(labelled(first), labelled(second)))
            out[name] = estimate
        return out


def with_bootstrap_target_check(
    estimate: ParameterEstimate, target: Target | None
) -> ParameterEstimate:
    """``estimate`` with the target check applied to its bootstrap record alone.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate.
    target : Target or None
        What it estimates.

    Returns
    -------
    ParameterEstimate
        The estimate, unchanged without a bootstrap summary.
    """
    summary = estimate.bootstrap
    if summary is None:
        return estimate
    support = qualify_target(summary.support, target, summary.interval)
    return replace(estimate, bootstrap=replace(summary, support=support))


#: The studies that counted a fit with a boundary node as a lost draw, so that their rows hold no
#: evidence for an interval with the node supplement.
_WITHOUT_BOUNDARY_NODES: Final[frozenset[str]] = frozenset(
    {
        "hazard-multinode",
        "hazard-time-varying",
        "hazard-time-varying-multinode",
        "survival-node-bounds",
    }
)

_BOUNDARY_NODE_UNMEASURED: Final[str] = (
    "The estimate reads a visit where a treatment group has no event, or nothing but events. The "
    "study behind this row left such estimates out, so no study measured this interval."
)


def _boundary_node_labels(
    estimates: Mapping[str, ParameterEstimate],
) -> dict[str, ParameterEstimate]:
    """``estimates`` with every one that carries a node supplement experimental, components too."""

    def labelled(estimate: ParameterEstimate) -> ParameterEstimate:
        if estimate.node is None:
            return estimate
        support = experimental_for(estimate.support._ordinary, _BOUNDARY_NODE_UNMEASURED)
        summary = estimate.bootstrap
        if summary is not None:
            record = experimental_for(summary.support, _BOUNDARY_NODE_UNMEASURED)
            estimate = replace(estimate, bootstrap=replace(summary, support=record))
        return replace(estimate, support=support)

    out = {}
    for name, estimate in estimates.items():
        estimate = labelled(estimate)
        if estimate.components is not None:
            first, second = estimate.components
            estimate = replace(estimate, components=(labelled(first), labelled(second)))
        out[name] = estimate
    return out


def _checked_targets(
    estimates: Mapping[str, ParameterEstimate], targets: Mapping[str, Target]
) -> dict[str, ParameterEstimate]:
    """The target check of a report, with the levels each contrast records as its components."""
    out = {}
    for name, estimate in estimates.items():
        checked = with_target_check(estimate, targets.get(name))
        if checked.components is not None:
            first, second = checked.components
            checked = replace(
                checked,
                components=(
                    with_target_check(first, targets.get(first.name)),
                    with_target_check(second, targets.get(second.name)),
                ),
            )
        out[name] = checked
    return out


@dataclass(frozen=True)
class _Reported:
    """What one recursion reports: the names, their index, and the fits behind each.

    ``contributors`` is the reason this is an object rather than a pair.  The fits behind a
    reported name are known *where the name is composed* and nowhere else: a level is one
    fit, a contrast is its two, and a working model's coefficient is every cell of its
    cause.  Recovering that association afterwards means matching a composed name against
    a second composition of the same vocabulary, which is the parsing this module refuses
    -- and which fails for every estimand at once the day the emitter gains an alias.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        Estimates keyed by the reported name, in report order.
    index : dict or None
        ``name -> (regimen, cause, horizon)``, ``None`` on a working-model fit whose
        parameters are indexed by term.
    contributors : dict of str to tuple of RegimenFit
        The fits that produced each reported name.
    """

    estimates: dict[str, ParameterEstimate]
    index: dict[str, tuple[str, str | None, int]] | None
    contributors: dict[str, tuple[RegimenFit, ...]]
    level_details: tuple[str, ...] = ()
    refit_columns: dict[str, ParameterEstimate] | None = None


def _incidence_path(
    data: LongitudinalData,
    label: str,
    horizon: int,
    nodes: Iterable[ScoredNode],
) -> tuple[IncidencePath, BoolArray]:
    """Pool scored rows by visit across causes before counting first events."""
    masks = {t: np.zeros(len(data.weights), bool) for t in range(1, horizon + 1)}
    for node in nodes:
        t = node.time
        rows = (
            node.trained_on & (node.clever != 0) & (data.weights > 0) & data.uncensored_through(t)
        )
        if t > 1:
            rows &= data.event_by(t - 1) == 0
        masks[t] |= rows
    seen = tuple(
        (c, t)
        for c in data.cause_labels
        for t, mask in masks.items()
        if np.any(data.event_by(t, c)[mask] == 1)
    )
    last = masks[horizon]
    survivor = bool(np.any(data.event_by(horizon)[last] == 0))
    return IncidencePath(label, horizon, seen, survivor, bool(last.any() and not survivor)), last


def _covered_terminal(data: LongitudinalData, fit: RegimenFit, terminal: BoolArray) -> bool:
    """All followers must belong to mass-bearing all-event cells of this level."""
    if fit.hazard_clever is None or not isinstance(fit.regimen, Regimen):
        return False
    covered = np.zeros_like(terminal)
    events = data.event_by(fit.horizon)
    for cell in boundary_cells(fit):
        if cell.time == fit.horizon and cell.mass is not None:
            rows = cell.rows & (data.weights > 0)
            if rows.any() and np.all(events[rows] == 1):
                covered |= rows
    return bool(covered[terminal].all())


def _incidence_loadings(fit: MSMRegimenFit, w: FloatArray) -> FloatArray:
    """Derivative in every projection input, in the emitted coefficient's units."""
    model = fit.model
    d, h = model.design, model.weights
    if model.link == "identity":
        scale = np.maximum(np.abs(d[w > 0]).max(axis=(0, 1)), np.finfo(float).tiny)
        scaled = np.where(w[:, None, None] > 0, d, 0.0) / scale
        gram = np.einsum("ic,icp,icq->pq", w[:, None] * h, scaled, scaled, optimize=True)
        singular = np.linalg.svd(gram, compute_uv=False)
        if singular[-1] > 1e-15 * singular[0]:
            return _loadings(d, h, w) / scale
    # The solver's Jacobian includes the inverse-link derivative and is
    # normalised by the observation mass. The right hand side is not a
    # derivative in the linear predictor, so has no link factor.
    rhs = d * (w[:, None] * h / w.sum())[:, :, None]
    return np.asarray(
        np.linalg.solve(fit.projection.jacobian, rhs.reshape(-1, d.shape[-1]).T).T.reshape(d.shape),
        dtype=float,
    )


def _with_incidence(
    data: LongitudinalData, report: _Reported, msm_fits: Sequence[MSMRegimenFit]
) -> _Reported:
    """Attach draw-local event support to levels, differences and projections."""
    if len(data.cause_labels) < 2:
        return report
    by_plan: dict[str, dict[int, RegimenFit]] = {}
    levels = {}
    for name, parts in report.contributors.items():
        for fit in parts:
            if fit.simulation is None and fit.at_risk_levels is None:
                by_plan.setdefault(fit.regimen.label, {})[id(fit)] = fit
                if not msm_fits and len(parts) == 1:
                    levels[id(fit)] = name
    paths = {}
    for label, fits in by_plan.items():
        horizon = max(f.horizon for f in fits.values())
        final = [f for f in fits.values() if f.horizon == horizon]
        path, last = _incidence_path(
            data, label, horizon, (node for f in final for node in f.scored_nodes)
        )
        observed = {c for c, _ in path.seen}
        if (
            path.full
            and not msm_fits
            and observed
            and observed <= {f.cause for f in final}
            and all(
                id(f) in levels
                and loaded(report.estimates[levels[id(f)]], levels[id(f)], horizon, unit=True)
                and _covered_terminal(data, f, last)
                for f in final
                if f.cause in observed
            )
        ):
            path = replace(path, supplemented=True)
        paths[label] = path
    if not any(p.full for p in paths.values()):
        return report

    def leaf(f: RegimenFit, value: float) -> Leaf:
        assert f.cause is not None
        return Leaf(paths[f.regimen.label], f.cause, f.horizon, value, levels.get(id(f), ""))

    estimates = dict(report.estimates)
    if msm_fits:
        for model in msm_fits:
            loads = _incidence_loadings(model, data.weights)
            for k, term in enumerate(model.model.terms):
                name = f"msm_regimen[{term}{CAUSE_INFIX}{model.cause}]"
                leaves = tuple(
                    leaf(f, float(v))
                    for f, u in zip(model.fits, loads[:, :, k].T, strict=True)
                    if f.regimen.label in paths
                    for v in (u[u > 0].sum(dtype=float), u[u < 0].sum(dtype=float))
                    if v != 0
                )
                estimates[name] = replace(estimates[name], _incidence=leaves)
    else:
        for name, parts in report.contributors.items():
            leaves = tuple(
                leaf(f, 1.0 if k == 0 else -1.0)
                for k, f in enumerate(parts)
                if f.regimen.label in paths
            )
            if leaves:
                estimates[name] = replace(estimates[name], _incidence=leaves)
    return replace(report, estimates=estimates)


def _inference_status(
    data: LongitudinalData,
    folds: Folds,
    *,
    estimator: str = "tmle",
    parametric: bool = True,
    repeated: bool = False,
) -> InferenceStatus:
    """The fit status that every estimate of a longitudinal fit starts from.

    :func:`_parameter_status` may replace it on a parameter whose recursion read a constant
    node regression; every other estimate keeps it.

    The point-treatment cluster rule applies to the prepared cluster labels and, on a weighted fit,
    to the unit weights. It reads nothing fitted. ``LongitudinalData`` carries no baseline strata,
    so the count is the number of clusters with positive weight mass in the whole fit. The
    threshold is the floor of the fit's floor family
    (:func:`~cleverly._inference_status.longitudinal_floor_family`): ``LTMLE`` in sample and
    cross-fitted each have their own, and SDR, IPSI, the baselines and a repeated split keep
    :data:`~cleverly._inference_status.DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS`.

    The targeting pools every follower, so the curve is centred at the pooled estimate and
    the folds do not enter the status or the degrees of freedom.  This status can be
    ``"few_cluster_plugin"`` only, and :func:`_trimmed_status` adds the trimmed-ratio status
    of a ``ratio_trim=`` fit. ``LTMLE.fit`` and the
    truncation-curve replay ``_refit_bound`` pass the status to :func:`_estimates` or
    :func:`_msm_estimates`, which also set the Student t reference of an inferential fit
    with fewer than :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` clusters.

    A g-computation or IPW fit adds two statuses.  It takes ``"adaptive_baseline_plugin"``
    when a regression it reads is not a :class:`~cleverly.learners.GLM`, and
    ``"estimated_weight_plugin"`` with weights declared estimated, because its stacked curve
    conditions on the weights.  :func:`~cleverly._inference_status.precedent_status` orders
    them.

    Parameters
    ----------
    data : LongitudinalData
        The prepared data of the fit.
    folds : Folds
        The outer fold assignment of the fit.
    estimator : str
        The recursion the fit ran.
    parametric : bool
        On a g-computation or IPW fit, whether every regression it reads is a GLM.
    repeated : bool
        Whether the fit combines several fold draws (``repeats`` above 1).

    Returns
    -------
    str
        One of :data:`~cleverly.inference.influence.InferenceStatus`.
        ``"influence_curve"`` on an unclustered fit.
    """
    family = longitudinal_floor_family(
        estimator, cross_fitted=not folds.is_single, repeated=repeated
    )
    cluster = cluster_inference_status(
        _effective(data),
        minimum=cluster_interval_floor(family, longitudinal=True),
    )
    if estimator not in _BASELINES:
        return cluster
    return precedent_status(
        (
            cluster,
            "influence_curve" if parametric else ADAPTIVE_BASELINE_STATUS,
            "estimated_weight_plugin" if data.weight_spec.estimated else "influence_curve",
        )
    )


def _trimmed_status(inference: InferenceStatus, mechanism: Mechanism) -> InferenceStatus:
    """The fit status after a ratio trim: the trimmed-ratio status when the trim bound.

    A fit with ``ratio_trim=`` whose trim moved a positive per-node ratio of any plan takes
    :data:`~cleverly._inference_status.TRIMMED_RATIO_STATUS`, unless an earlier status in the
    table applies.  The trimmed share is the one fitted quantity a fit status reads.
    ``LTMLE.fit`` and the truncation-curve replay both apply it, to the same mechanism.

    Parameters
    ----------
    inference : str
        The status of :func:`_inference_status`.
    mechanism : Mechanism
        The fitted mechanism, with its trims attached.

    Returns
    -------
    str
        ``inference``, or the trimmed-ratio status by precedence.
    """
    if any(trim.trimmed_share > 0.0 for trim in mechanism.ratio_trims.values()):
        return precedent_status((inference, TRIMMED_RATIO_STATUS))
    return inference


def _plan_arms(data: LongitudinalData, fit: RegimenFit) -> tuple[BoolArray, ...]:
    """Cumulative support through each visit, omitted for an unrestricted plan."""
    regimen = fit.regimen
    assignment = assignment_matrix(fit.assignment, data.n, data.n_times)
    restricted = False
    following = np.ones(data.n, dtype=bool)
    prefixes = []
    for time in range(1, fit.horizon + 1):
        j = time - 1
        present = data.node_present(time) & data.uncensored_through(j)
        following &= present
        # Identity nodes, shifts and tilts use the natural treatment. Neither a
        # branch weight nor a residual ratio says whether that treatment enters.
        natural = data.is_held_node(time) or (
            isinstance(regimen, DynamicRegimen) and (regimen.is_mtp(time) or regimen.is_tilt(time))
        )
        if not natural:
            policy = fit.policy[j] if fit.policy else None
            if policy is None:
                restricted = True
                following &= data.node_codes(time) == assignment[:, j]
            else:
                rows = np.flatnonzero(present)
                restricted |= bool(np.any(policy[rows] == 0))
                codes = data.node_codes(time)[rows].astype(int)
                following[rows] &= policy[rows, codes] > 0
        prefixes.append(following.copy())
    return tuple(prefixes) if restricted else ()


def _follow_arms(data: LongitudinalData, fits: Sequence[RegimenFit]) -> tuple[BoolArray, ...]:
    """Pool all restricted contributors for the joint cluster heterogeneity test."""
    if data.cluster is None:
        return ()
    return tuple(arm for fit in fits for arm in _plan_arms(data, fit))


def _effective(
    data: LongitudinalData, arms: tuple[BoolArray, ...] = ()
) -> EffectiveClusters | None:
    """The effective cluster count of a longitudinal fit, ``None`` unclustered.

    Subject weights are the centring mass. ``arms`` are the follow indicators of the regimens
    an estimate reads (:func:`_follow_arms`); the fit's own status reads none, the count of
    the design alone.
    """
    if data.cluster is None:
        return None
    return effective_clusters(
        data.cluster, weights=data.weights if data.is_weighted else None, arms=arms or None
    )


def _arms_read(
    data: LongitudinalData, contributors: Mapping[str, Sequence[RegimenFit]]
) -> dict[str, ArmsRead]:
    """The clusters that could have shown a kind of cluster to each estimate, by its regimens.

    A deterministic regimen reads the rows that follow it to an observed outcome
    (:func:`_outcome_shown`). A policy plan over continuous nodes has no arms by design, so it
    reads every row with an observed outcome. A policy over a categorical node weights several
    arms and has no follow indicator, so its estimates are left out and read no count.
    """
    out: dict[str, ArmsRead] = {}
    for name, fits in contributors.items():
        # Sampled clusters describe observed outcomes, independently of prefix support.
        followed = [
            fit.node_ratio is None and all(node is None for node in fit.policy) for fit in fits
        ]
        if any(
            not own and data.node_kind(time) != "continuous"
            for fit, own in zip(fits, followed, strict=True)
            for time in range(1, fit.horizon + 1)
        ):
            continue
        out[name] = (
            "regimen" if any(followed) else "all",
            tuple(
                _outcome_shown(data, fit, followed=own)
                for fit, own in zip(fits, followed, strict=True)
            ),
        )
    return out


def _outcome_shown(data: LongitudinalData, fit: RegimenFit, *, followed: bool) -> BoolArray:
    """The rows whose outcome under ``fit`` is observed at its horizon.

    A row still under observation after the horizon shows it, and so does a row that had the
    event earlier, whatever is recorded after. ``followed`` keeps the rows that also took the
    regimen's treatments up to that point.
    """
    shown = np.zeros(data.n, dtype=bool)
    for time in range(1, fit.horizon + 1):
        reached = data.uncensored_through(time)
        if followed:
            reached = reached & data.followed_through(fit.assignment, time)
        if time == fit.horizon:
            shown |= reached
        elif data.event is not None:
            shown |= reached & data.event[:, time - 1]
    return shown


def _cluster_reference(
    data: LongitudinalData,
    arms_of: Mapping[str, tuple[BoolArray, ...]] | None = None,
    contributors: Mapping[str, Sequence[RegimenFit]] | None = None,
) -> ClusterReference | None:
    """The clustered reference every estimate of a longitudinal fit reads, ``None`` unclustered.

    ``arms_of`` holds each estimate's follow indicators (:func:`_follow_arms`), keyed by name,
    and sets its degrees of freedom. ``contributors`` holds the regimen fits each estimate
    reads, which only its count of sampled clusters takes (:func:`_arms_read`).
    """
    if data.cluster is None:
        return None
    return ClusterReference(
        data.cluster,
        weights=data.weights if data.is_weighted else None,
        arms_of=MappingProxyType(dict(arms_of or {})),
        reads=MappingProxyType(_arms_read(data, contributors or {})),
    )


def _reference_df(data: LongitudinalData, inference: InferenceStatus) -> float | None:
    """The design-only Student t degrees of freedom of the estimates of a longitudinal fit.

    ``LongitudinalData`` carries no baseline strata, so every estimate reads every unit.
    ``None`` on an unclustered fit, on a fit whose status supplies no inference, and at
    :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` effective clusters or more.
    :func:`~cleverly.inference.influence.restamp_cluster_reference` then lowers each
    estimate's df where its curve is correlated within clusters.

    Parameters
    ----------
    data : LongitudinalData
        The prepared data of the fit.
    inference : str
        The status the fit stamps on its estimates.

    Returns
    -------
    float or None
        :func:`~cleverly.inference.cluster.cluster_reference_df` of the fit, or ``None``.
    """
    effective = _effective(data)
    if effective is None or not supplies_inference(inference):
        return None
    return cluster_reference_df(effective)


def _admits_small(fit: RegimenFit) -> bool:
    """Whether a regimen's bound admits a scored cumulative probability below 0.01.

    A per-regimen input of :data:`~cleverly._inference_status.TRUNCATED_CUMULATIVE_STATUS`,
    read on the scored rows of the out-of-fold mechanism the fit retained, the one its
    targeting divided by.

    Parameters
    ----------
    fit : RegimenFit
        One regimen's fit at its resolved bound.

    Returns
    -------
    bool
        Whether a scored row keeps a bounded cumulative probability below
        :data:`~cleverly.utils.bounds.CUMULATIVE_BOUND_CAP`, a weight the studied bound
        ``(0.01, 1)`` would have clipped.
    """
    for node in fit.scored_nodes:
        bounded = fit.cumulative[:, node.time - 1][node.trained_on & (fit.obs_weights > 0)]
        if bounded.size and float(np.min(bounded)) < CUMULATIVE_BOUND_CAP:
            return True
    return False


def _omission_text(estimate: ParameterEstimate) -> str:
    """The two numbers of the bound's rule for the warning, the second where it is defined.

    Both are rounded down, so that a printed number lies on the side of its cut that the rule read.
    """

    def down(value: float) -> str:
        # Of the shortest decimal of the float: 100 * 0.57 is a little under 57.
        return str(Decimal(repr(float(value))).quantize(Decimal("0.01"), ROUND_FLOOR))

    assert estimate.bound_ratio is not None
    text = f"bound_ratio {down(estimate.bound_ratio)}"
    reach = estimate.omission_reach
    return text if reach is None or np.isinf(reach) else f"{text}, omission_reach {down(reach)}"


def _omitted_of(
    scaler: OutcomeScaler, fit: RegimenFit, base: RegimenFit | None = None
) -> FloatArray | None:
    """The omitted curve of a level, or of the contrast ``fit - base``, on the outcome scale.

    ``None`` when the bound clips no scored row of a fit it reads.

    Raises
    ------
    AssertionError
        When a fit clips a scored row and files no omitted curve, or files no omission error.
    """
    curves = []
    for read in (fit,) if base is None else (fit, base):
        curve = read.omitted_curve_scaled
        if curve is None and any(
            _clipped_prefix(
                read.cumulative_unbounded, read.cumulative, node.time, node.trained_on
            ).any()
            for node in read.scored_nodes
        ):
            raise AssertionError(
                f"the bound clips a scored row of regimen {read.regimen.label!r} "
                f"({'hazard' if read.hazard is not None else 'iterated-mean'} fit), and the "
                "engine filed no omitted curve"
            )
        if read.omission_error_scaled is None:
            raise AssertionError(
                f"with_omission_errors did not run on the fit of regimen {read.regimen.label!r}"
            )
        curves.append(curve)
    signed = [
        sign * curve for sign, curve in zip((1.0, -1.0), curves, strict=False) if curve is not None
    ]
    omitted = combined_omission(signed)
    return None if omitted is None else scaler.unscale_influence(omitted)


def _truncation_status(
    status: InferenceStatus,
    curve: FloatArray,
    omission: _Omission,
    admits: Sequence[bool],
    *,
    truncation: str,
    name: str,
    cluster: IntArray | None,
) -> InferenceStatus:
    """``status``, or :data:`~cleverly._inference_status.TRUNCATED_CUMULATIVE_STATUS`.

    The status takes the parameter when it meets T1,
    :func:`~cleverly.inference.influence.bound_hides` under any bound source, or under
    ``truncation="auto"`` T2: a regimen it reads admits a scored cumulative probability below
    0.01 and the estimate's influence curve has ``variance_rel_sd`` above
    :data:`~cleverly.inference.sparse.SPARSE_INFLUENCE_THRESHOLD`.  T2 reads only the
    rate-based default, the one configuration that admits weights the shipped ``(0.01, 1)``
    clipped; a bound the user set below 0.01 keeps the status it had.  A status that withholds
    inference already comes first in the table and so stays
    (:func:`~cleverly._inference_status.precedent_status`).

    Parameters
    ----------
    status : str
        The parameter's status before this check.
    curve : FloatArray
        ``(n,)`` influence curve of the estimate.
    omission : _Omission
        What the bound leaves out of the estimate (:func:`_omission`).
    admits : sequence of bool
        :func:`_admits_small` of each regimen the parameter reads.
    truncation : {"off", "fixed", "auto"}
        ``"off"`` outside LTMLE and SDR, ``"fixed"`` under a numeric bound, ``"auto"``
        under ``g_bounds="auto"``.
    name : str
        The parameter's name, for :func:`~cleverly.inference.sparse.influence_row`.
    cluster : IntArray or None
        Cluster codes, so T2 reads the cluster sums of the curve.

    Returns
    -------
    str
        The parameter's status.
    """
    if truncation == "off":
        return status
    assert omission.bound_ratio is not None and omission.omission_reach is not None
    flagged = bound_hides(omission.bound_ratio, omission.omission_reach)
    if not flagged and truncation == "auto" and any(admits):
        row = influence_row(name, np.asarray(curve, dtype=float), cluster=cluster)
        flagged = bool(row.variance_rel_sd > SPARSE_INFLUENCE_THRESHOLD)
    if not flagged:
        return status
    return precedent_status((status, TRUNCATED_CUMULATIVE_STATUS))


@dataclass
class _RecordCache:
    """A node belongs to the panel and an order to a plan, across horizons and causes."""

    nodes: list[Any] = field(default_factory=list)
    identities: dict[int, FloatArray] = field(default_factory=dict)
    designs: dict[tuple[str, int], Any] = field(default_factory=dict)
    fold_scales: dict[str, FloatArray] = field(default_factory=dict)
    targets: dict[tuple[int, str | None], Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _StepResiduals(Sequence[FloatArray]):
    """Read one residual at a time from the fitted steps."""

    steps: tuple[SequentialStep, ...]

    def __len__(self) -> int:
        return len(self.steps)

    @overload
    def __getitem__(self, index: int) -> FloatArray: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[FloatArray]: ...

    def __getitem__(self, index: int | slice) -> FloatArray | Sequence[FloatArray]:
        if isinstance(index, slice):
            return _StepResiduals(self.steps[index])
        step = self.steps[index]
        return np.where(step.trained_on, step.pseudo_outcome - step.targeted, 0.0)


def _regimen_record(
    data: LongitudinalData,
    fit: RegimenFit,
    scaler: OutcomeScaler,
    mechanism: Mechanism | None,
    bounds: tuple[float, float] | None,
    populations: _RecordCache,
    plans: Sequence[Plan],
) -> Any:
    """Use ratios of bounded prefixes so the carried residuals use the fit's weights."""
    from ..inference._hidden import Node, PolicyRecord, Population
    from ..utils.bounds import bound

    if (
        mechanism is None
        or bounds is None
        or not (fit.steps or fit._hazard_predictions)
        or not mechanism.treatment_observed
    ):
        return None
    plan = next((p for p in plans if p.label == fit.regimen.label), None)
    horizon = fit.horizon
    nodes = populations.nodes
    chances, predictions, orders = [], [], []
    prefix = np.broadcast_to(1.0, (data.n,))
    previous = prefix
    for k in range(horizon):
        key = (fit.regimen.label, k)
        if key in populations.designs:
            chance, order_pair = populations.designs[key]
            chances.append(chance)
            orders.append(order_pair)
            if k + 1 < horizon and (fit.regimen.label, horizon - 1) not in populations.designs:
                old = nodes[k]
                prefix = prefix * old.raw[np.arange(data.n), old.taken]
                previous = bound(prefix, *bounds)
            continue
        policy = fit.policy[k] if fit.policy else None
        g = mechanism.treatment_observed[k]
        node = nodes[k] if k < len(nodes) else None
        active = node.active if node else data.uncensored_through(k) & data.event_free_through(k)
        continuous = data.node_kind(k + 1) != "categorical"
        if data.is_held_node(k + 1):
            if k not in populations.identities:
                populations.identities[k] = np.broadcast_to(1.0, (data.n, 1))
            g = chance = populations.identities[k]
            taken = node.taken if node else np.broadcast_to(np.int64(0), (data.n,))
        elif continuous:
            if fit.node_ratio is None:
                return None
            g = np.broadcast_to(1.0, (data.n, 1))
            taken = np.broadcast_to(np.int64(0), (data.n,))
            chance = fit.node_ratio[:, k : k + 1]
        else:
            taken = (
                node.taken
                if node
                else np.where(active, data.node_codes(k + 1), 0).astype(np.int64, copy=False)
            )
            if policy is None:
                arm = fit.assignment[:, k : k + 1]
                if np.all(arm == arm[0]):
                    arm = arm[:1]
                chance = np.broadcast_to((arm == np.arange(g.shape[1])).astype(float), g.shape)
            else:
                chance = policy
        if plan is not None and plan.is_mtp_node(k + 1) and not continuous:
            from ..interventions.policy import induced_probabilities

            branches = plan.mtp_assignments[k]
            if branches is not None:
                policy = np.zeros_like(g)
                for probability, level_map in branches:
                    # A fold average holds one probability per row.
                    mass = np.asarray(probability).reshape(-1, 1)
                    policy += mass * induced_probabilities(level_map, g)
                chance = policy
        if fit._factor_levels and k == 0:
            chance = np.broadcast_to(
                np.isin(np.arange(g.shape[1]), fit._factor_levels).astype(float), g.shape
            )
        if node is None:
            raw = g
            if mechanism.censoring_observed:
                retention = mechanism.censoring_observed[k][:, None]
                if data.is_held_node(k + 1) or continuous:
                    raw = retention
                elif not np.all(retention == 1.0):
                    raw = g * retention
            cumulative = prefix[:, None] * raw
            bounded = bound(cumulative, *bounds)
            factor = bounded / previous[:, None]
            node = Node(
                taken,
                raw if np.array_equal(raw, factor) else factor,
                raw,
                active,
                continuous,
                held=data.is_held_node(k + 1),
            )
            nodes.append(node)
        # The order cannot use a patient's realized arm to predict retention.
        time = k + 1
        complete = (not data.censoring_names or time in mechanism.no_censoring_nodes) and (
            not data.eliminated or time in mechanism.no_competing_nodes
        )
        omitted = not complete and (
            policy is not None
            or continuous
            or time in mechanism.known_censoring_nodes
            or (
                bool(data.censoring_names) and data.censoring_names[k] in mechanism.tilt_effective_n
            )
        )
        order = g
        if not complete and not omitted:
            from .hazard import level_label

            by_plan = mechanism.censoring[k]
            label = fit.regimen.label
            if label in by_plan:
                chance_observed = by_plan[label][:, None]
                order = (
                    chance_observed
                    if data.is_held_node(time) or continuous
                    else g * chance_observed
                )
            elif all(level_label(j) in by_plan for j in range(g.shape[1])):
                order = (
                    by_plan[level_label(0)][:, None]
                    if data.is_held_node(time)
                    else g * np.column_stack([by_plan[level_label(j)] for j in range(g.shape[1])])
                )
            else:
                omitted = True
        if np.array_equal(order, node.raw):
            order, limited = node.raw, node.bounded
        else:
            limited = bound(prefix[:, None] * order, *bounds) / previous[:, None]
            if np.array_equal(order, limited):
                limited = order
        order_pair = (limited, order, omitted)
        if k == 0 and plan is not None and plan.fold_average:
            assert plan.folds is not None
            owner = np.asarray(plan.folds.assignment)
            w = fit.obs_weights
            masses = np.array([w[owner == j].sum() for j in range(plan.folds.n_folds)])
            scale = w.sum() / (plan.folds.n_folds * masses[owner])
            populations.fold_scales[plan.label] = scale
            chance = chance * scale[:, None]
        populations.designs[key] = chance, order_pair
        chances.append(chance)
        orders.append(order_pair)
        if k + 1 < horizon:
            prefix = prefix * node.raw[np.arange(data.n), taken]
            previous = bound(prefix, *bounds)
    for k in range(horizon):
        shape = nodes[k].raw.shape
        if fit._hazard_predictions:
            predictions.append(np.broadcast_to(fit._hazard_predictions[k], shape))
        else:
            step = fit.steps[k]
            initial = step.initial_by_arm
            predictions.append(
                np.broadcast_to(step.initial[:, None], shape) if initial is None else initial
            )
    target = (horizon, fit.cause)
    if target not in populations.targets:
        y = (
            data.event_by(horizon, fit.cause)
            if data.is_survival
            else scaler.scale(data.outcome_at(horizon))
        )
        known = data.uncensored_through(horizon)
        if data.event is not None:
            known = known | data.event[:, horizon - 1]
        rows = (
            next(iter(populations.targets.values())).rows
            if populations.targets
            else np.arange(data.n)
        )
        populations.targets[target] = Population(
            rows, fit.obs_weights, np.where(known, y, np.nan), target, tuple(nodes[:horizon])
        )
    return PolicyRecord(
        populations.targets[target],
        tuple(chances),
        tuple(predictions),
        fit._hazard_residuals if fit._hazard_predictions else _StepResiduals(fit.steps),
        tuple(orders),
        factor_levels=fit._factor_levels,
        factors=fit._factors,
        fold_scale=populations.fold_scales.get(fit.regimen.label),
    )


def clips_materially(result: LongitudinalResult) -> bool:
    """Whether the bound clips more than 5% of a scored node's rows, or T2 holds, in a fit.

    The condition under which the structural model check
    (:meth:`~cleverly.longitudinal.StructuralNestedMeanResult.check_model`) was measured.  The
    check reads the curves of an LTMLE fit and not its intervals, so a bound ratio below its cut
    does not stop it.  Its fit files no such status, and this function reads the bound itself.

    Parameters
    ----------
    result : LongitudinalResult
        An unrepeated LTMLE fit of regimen means and their contrasts with the reference.

    Returns
    -------
    bool
        Whether any regimen or contrast of the fit meets the condition.
    """
    fits = list(result.fits.values())
    if any(result._max_truncated(fit)[0] > _TRUNCATION_WARN_FRACTION for fit in fits):
        return True
    if not isinstance(result.config.g_bounds_spec, str):
        return False
    admits = {fit.regimen.label: _admits_small(fit) for fit in fits}
    if not any(admits.values()):
        return False
    base = result.config.reference
    reads: list[tuple[str, ...]] = [(fit.regimen.label,) for fit in fits]
    reads += [(fit.regimen.label, base) for fit in fits if fit.regimen.label != base]
    return any(
        any(admits[label] for label in labels)
        and influence_row(
            name, np.asarray(estimate.influence_curve, dtype=float), cluster=result.data.cluster
        ).variance_rel_sd
        > SPARSE_INFLUENCE_THRESHOLD
        for labels, (name, estimate) in zip(reads, result.estimates.items(), strict=True)
    )


class _Omission(NamedTuple):
    """What the cumulative bound leaves out of an estimate, as ``make_estimate`` files it."""

    omitted_curve: FloatArray | None
    bound_ratio: float | None
    omission_error: float | None
    omission_reach: float | None


def _omission(
    data: LongitudinalData,
    scaler: OutcomeScaler,
    truncation: str,
    curve: FloatArray,
    fit: RegimenFit,
    base: RegimenFit | None = None,
) -> _Omission:
    """The omission of a level, or of the contrast ``fit - base``, with the influence ``curve``.

    Every entry is ``None`` where the rule does not run (``truncation="off"``).
    """
    if truncation == "off":
        return _Omission(None, None, None, None)
    centring = data.weights if data.is_weighted else None
    omitted = _omitted_of(scaler, fit, base)
    errors = [
        read.omission_error_scaled
        for read in (fit, base)
        if read is not None and read.omission_error_scaled is not None
    ]
    # `_omitted_of` refuses a fit without one, so a contrast adds the errors of both levels.
    error = float(sum(errors)) * float(scaler.range)
    return _Omission(
        omitted,
        omitted_ratio(curve, omitted, data.cluster, centring, int(np.count_nonzero(data.weights))),
        error,
        omission_reach(error, curve, data.cluster, centring, int(np.count_nonzero(data.weights))),
    )


def _covered_levels(data: LongitudinalData, fit: RegimenFit, mean: ParameterEstimate) -> bool:
    """Check every hit against this risk's final zero-event cells and loadings."""
    node = mean.node
    h = fit.horizon
    if (
        fit.hazard_clever is None
        or not mean.supplies_inference
        or node is None
        or mean.name not in node.loadings.levels
        or h not in node.loadings.times
    ):
        return False
    loads = node.loadings
    column = loads.levels.index(mean.name)
    if node.gradient[column] != 1 or np.count_nonzero(node.gradient) != 1:
        return False
    paid = np.zeros(data.n, dtype=bool)
    for cell in boundary_cells(fit):
        if cell.time == h and cell.value == 0 and cell.order is not None and cell.mass is not None:
            paid |= cell.rows
    # At a fixed visit the received prefixes partition the rows. An earlier
    # contribution or another plan's loading cannot pay for this residual.
    own = loads.loadings[:, column, loads.times.index(h)]
    paid &= (own > 0) & np.isfinite(own)
    carries = boundary_coefficient(fit, h) != 0
    hits = _level_rows(data, fit)
    return bool(hits) and all(
        value == 0 and np.all(paid[rows & carries]) for _, _, value, rows in hits
    )


def _estimates(
    data: LongitudinalData,
    fits: Mapping[str, RegimenFit],
    scaler: OutcomeScaler,
    reference: RegimenSpec,
    *,
    alpha_sig: float,
    record_fits: Mapping[str, RegimenFit] | None = None,
    inference: InferenceStatus,
    classification: Classification | None = None,
    policy: _PolicyMatrix | None = None,
    boundary_reach: str | None = None,
    plans: Sequence[Plan] = (),
    mechanism: Mechanism | None = None,
    bounds: tuple[float, float] | None = None,
    scope: FloorScope = FloorScope(),
    truncation: str = "off",
    screen_levels: bool = False,
    unpooled_hazard: bool = False,
) -> _Reported:
    """Compose every reported name, its estimate, its index and its fits, in one pass.

    Parameters
    ----------
    data : LongitudinalData
        Validated time-ordered study data.
    fits : mapping of str to RegimenFit
        The fits this recursion produced, keyed by :func:`_fit_key`.
    record_fits : mapping of str to RegimenFit or None, default None
        Fits with observed policy densities for the variance record. Defaults to ``fits``.
    scaler : OutcomeScaler
        Transformation between observed and targeting scales.
    reference : RegimenSpec
        The regimen every contrast is taken against.
    alpha_sig : float
        Significance level of the reported intervals.
    inference : str
        The inference status every estimate declares, from :func:`_inference_status`.
        Stamped here rather than after the call, because the fit and the truncation-curve
        replay both build their estimates here, and the replay must equal the fit field
        for field.
    classification : Classification or None, default None
        The fit's classification, from which each estimate's support is read.
    policy : _PolicyMatrix or None, default None
        Under ``variance="policy_weighted"``, the ``(k, k)`` policy-weighted covariance of
        the fits in the order of ``fits``, on the targeting scale
        (:func:`_policy_matrix`).  Every estimate then reads the larger of its
        influence-curve variance and its gradient's quadratic form in this matrix.
    boundary_reach : str or None, default None
        ``None`` when a parameter whose recursion read a constant node takes the
        boundary-node supplement (:func:`~cleverly.longitudinal.sequential.boundary_loadings`),
        else the key of :data:`~cleverly._inference_status.BOUNDARY_NODE_OUT_OF_REACH` under
        which it keeps the constant-node status.  Under ``policy`` it is
        ``"policy_weighted"``.
    scope : FloorScope, default FloorScope()
        The fit's floor family, panel design, policy-ratio route and curve recursion
        (:class:`~cleverly.longitudinal._estimand_kinds.FloorScope`). Each estimate reads its
        kind's floor on the design in the family's table
        (:data:`~cleverly._inference_status.LONGITUDINAL_ESTIMAND_FLOORS`).
    truncation : {"off", "fixed", "auto"}, default "off"
        Whether, and under which triggers, an estimate that reads a regimen whose cumulative
        bound binds takes :data:`~cleverly._inference_status.TRUNCATED_CUMULATIVE_STATUS`
        (:func:`_truncation_status`).  LTMLE and SDR pass ``"auto"`` under
        ``g_bounds="auto"`` and ``"fixed"`` otherwise; every other estimator passes ``"off"``.
    screen_levels : bool, default False
        Whether to assess a direct binary difference with the level hits removed.
    unpooled_hazard : bool, default False
        Check whether the boundary supplement covers a constant level at this horizon.

    Returns
    -------
    object
        The estimates, the parameter index, and the fits behind each name.
    """
    # The fit's status at its family floor stands for the always-treat versus never-treat
    # contrast of the measured design; every other estimate reads its kind's floor on the
    # fit's design, or 40 when no study sets it (estimand_interval_floor, X54 (l)).
    family = scope.family
    cluster = data.cluster
    effective = _effective(data)
    floor_records: dict[str, tuple[int | None, str | None]] = {}
    # Each estimate's effective count reads the follow indicators of the regimens it reads.
    arms_of: dict[str, tuple[BoolArray, ...]] = {}
    effective_of: dict[str, EffectiveClusters | None] = {}

    def floor_status(
        kind: str | None,
        reason: str | None,
        follow: float | None,
        own_effective: EffectiveClusters | None,
    ) -> tuple[InferenceStatus, int, str | None]:
        floor, below, why = estimand_interval_floor(
            family, kind, longitudinal=True, design=scope.design, follow=follow, reason=reason
        )
        own = unmeasured_estimand_status(
            inference,
            own_effective,
            longitudinal=True,
            floor=floor,
            below=below,
        )
        return own, floor, why

    if policy is not None:
        general = unmeasured_estimand_status(inference, effective, longitudinal=True)
        return _policy_estimates(
            data,
            fits,
            scaler,
            reference,
            alpha_sig=alpha_sig,
            inference=general,
            plans=plans,
            mechanism=mechanism,
            bounds=bounds,
            classification=classification,
            policy=policy,
            truncation=truncation,
        )
    survival = data.is_survival
    curve = data.reports_curve
    # ``ey_regimen`` is a mean of the outcome (at each horizon, on a repeated outcome),
    # ``risk_regimen`` a probability of an event by a horizon, and ``cif_regimen`` the
    # probability of leaving through one particular cause by then.  E[Y_k] *is* the second, and
    # with a single cause the
    # second *is* the third -- so one name would not be wrong anywhere.  But the three
    # come from different derivations, and a saved frame or a coverage study's truth
    # dict keyed by name is where that would stop being a distinction without a
    # difference.
    head = _level_head(survival=survival, competing=data.is_competing, complement=False)
    reference_df = _reference_df(data, inference)
    estimates: dict[str, ParameterEstimate] = {}
    # ``name -> (regimen, cause, horizon)``, composed forward here and never parsed
    # back out of the name.  ``curve()`` reads it: with a cause beside the horizon
    # inside one pair of brackets, recovering either by splitting the string would be
    # guessing where a label ends, and a regimen called "a, b" would decide it wrongly.
    index: dict[str, tuple[str, str | None, int]] = {}
    contributors: dict[str, tuple[RegimenFit, ...]] = {}
    mechanism_bounds = bounds
    populations = _RecordCache()
    level_of: dict[int, ParameterEstimate] = {}
    level_name = {
        id(fit): parameter_name(head, arm=_index(fit.regimen.label, fit.cause, fit.horizon, curve))
        for fit in fits.values()
    }
    supplemented = boundary_reach is None
    node = (
        boundary_loadings(
            [(level_name[id(fit)], fit) for fit in fits.values()],
            weights=np.asarray(data.weights, dtype=float),
            cluster=data.cluster,
            alpha=alpha_sig,
            scale=float(scaler.range),
        )
        if supplemented
        else None
    )

    def node_carried(*weights: tuple[RegimenFit, float]) -> dict[str, Any]:
        """The ``make_estimate`` arguments of the node supplement, for a gradient over levels."""
        if node is None:
            return {}
        positions = {name: position for position, name in enumerate(node.levels)}
        gradient = np.zeros(len(node.levels))
        reads = False
        for fit, weight in weights:
            position = positions.get(level_name[id(fit)])
            if position is not None:
                gradient[position] += weight
                reads = True
        return {"node": node, "node_gradient": gradient} if reads else {}

    # Each regimen's admitted-weight flag, read once and shared by its level and every
    # contrast that reads it.
    admits = {id(fit): truncation != "off" and _admits_small(fit) for fit in fits.values()}
    positive_count = int(np.count_nonzero(data.weights))
    # Available estimates are restamped below. Withheld diagnostics need the same mass.
    withheld_mass = data.weights if data.is_weighted else None
    for key, fit in fits.items():
        name = level_name[id(fit)]
        index[name] = (fit.regimen.label, fit.cause, fit.horizon)
        contributors[name] = (fit,)
        level = scaler.unscale_level(fit.psi_scaled)
        bounds = parameter_bounds("mean", data.family)
        arms_of[name] = _follow_arms(data, (fit,))
        effective_of[name] = _effective(data, arms_of[name])
        kind, reason, follow = level_kind(fit.regimen, scope.design, data, fit)
        kind, reason = scope.read(kind, reason, data, fit.regimen)
        own_level, floor, why = floor_status(kind, reason, follow, effective_of[name])
        floor_records[name] = (floor, why)
        level_curve = scaler.unscale_influence(fit.influence_curve_scaled)
        omission = _omission(data, scaler, truncation, level_curve, fit)
        status = _truncation_status(
            bounded_status(
                _parameter_status(data, own_level, fit, supplemented=supplemented), level, bounds
            ),
            level_curve,
            omission,
            (admits[id(fit)],),
            truncation=truncation,
            name=name,
            cluster=cluster,
        )
        estimates[name] = make_estimate(
            name,
            level,
            level_curve,
            **node_carried((fit, 1.0)),
            n=data.n,
            positive_count=positive_count,
            cluster=data.cluster,
            centring=withheld_mass if not supplies_inference(status) else None,
            scale="level",
            alpha=alpha_sig,
            inference=status,
            reference_df=reference_df,
            support=_support_of(classification, status, reference_df),
            bounds=bounds,
            outcome_family=family_of(data),
            rule_widened=_rule_widened(fit),
            folds=None if fit.folds is None else fit.folds.scaled(scaler.range),
            **omission._asdict(),
        )
        if estimates[name].bounds == (0.0, 1.0):
            record_fit = fit if record_fits is None else record_fits[key]
            estimates[name] = replace(
                estimates[name],
                _record=_regimen_record(
                    data, record_fit, scaler, mechanism, mechanism_bounds, populations, plans
                ),
            )
        estimates[name] = _level_findings(
            estimates[name],
            data,
            fit,
            scaler,
            mechanism,
            mechanism_bounds,
            populations,
            plans,
            classification,
        )
        level_of[id(fit)] = estimates[name]
    for fit in fits.values():
        if fit.regimen.label == reference.label:
            continue
        # The contrast is between the same two regimens at the same cause *and* the
        # same horizon; a difference of incidences across either is not a treatment
        # effect, and with two indexes there are now two ways to pair the wrong ones.
        base = fits[_fit_key(reference.label, fit.cause, fit.horizon, curve)]
        contrast = f"{fit.regimen.label} vs {reference.label}"
        name = parameter_name(CONTRAST_HEAD, arm=_index(contrast, fit.cause, fit.horizon, curve))
        index[name] = (contrast, fit.cause, fit.horizon)
        contributors[name] = (fit, base)
        difference = scaler.unscale_difference(fit.psi_scaled - base.psi_scaled)
        bounds = parameter_bounds("difference", data.family)
        # A contrast reads both levels and keeps their statuses other than a floor label, an
        # estimate on its bound included, before its own range check. A contrast with a kind
        # reads its levels at its own floor, which can lie below theirs where a cluster effect
        # cancels in the difference; one without a kind is unmeasured.
        kind, reason, follow = contrast_kind(
            fit.regimen, base.regimen, scope.design, data, (fit, base)
        )
        kind, reason = scope.read(kind, reason, data, fit.regimen, base.regimen)
        arms_of[name] = _follow_arms(data, (fit, base))
        effective_of[name] = _effective(data, arms_of[name])
        own, floor, why = floor_status(kind, reason, follow, effective_of[name])
        floor_records[name] = (floor, why)
        mean_bounds = parameter_bounds("mean", data.family)
        # A level that takes the truncation status passes it to the contrast through
        # ``levels``; the contrast's own curve then reads T2 for the admitted weights.
        levels = tuple(
            bounded_status(
                _parameter_status(data, inference, read, supplemented=supplemented),
                level_of[id(read)].psi,
                mean_bounds,
            )
            if level_of[id(read)].inference != TRUNCATED_CUMULATIVE_STATUS
            else TRUNCATED_CUMULATIVE_STATUS
            for read in (fit, base)
        )
        contrast_curve = scaler.unscale_influence(
            fit.influence_curve_scaled - base.influence_curve_scaled
        )
        omission = _omission(data, scaler, truncation, contrast_curve, fit, base)
        status = _truncation_status(
            bounded_status(
                precedent_status(
                    (
                        _parameter_status(data, own, fit, base, supplemented=supplemented),
                        *levels,
                    )
                ),
                difference,
                bounds,
            ),
            contrast_curve,
            omission,
            (admits[id(fit)], admits[id(base)]),
            truncation=truncation,
            name=name,
            cluster=cluster,
        )
        estimates[name] = make_estimate(
            name,
            difference,
            contrast_curve,
            **node_carried((fit, 1.0), (base, -1.0)),
            n=data.n,
            positive_count=positive_count,
            cluster=data.cluster,
            centring=withheld_mass if not supplies_inference(status) else None,
            scale="difference",
            alpha=alpha_sig,
            inference=status,
            reference_df=reference_df,
            support=_support_of(classification, status, reference_df),
            bounds=bounds,
            outcome_family=family_of(data),
            rule_widened=_rule_widened(fit) or _rule_widened(base),
            **omission._asdict(),
        )
        # A bounded contrast is the difference of the two levels in its estimate and its
        # curve, so its interval reads them (correlated MOVER on their logit intervals).
        estimates[name] = _with_level_findings(
            estimates[name], level_of[id(fit)], level_of[id(base)]
        )
    # Each estimate reads its own arms, so its count can fall below the design count the fit's
    # status read: below three it is withheld, below its floor labelled.
    estimates = restamp_cluster_reference(
        estimates,
        _cluster_reference(data, arms_of, contributors),
        lambda status, df: _support_of(classification, status, df),
        minimum=cluster_interval_floor(family, longitudinal=True),
        floors={name: floor for name, (floor, _) in floor_records.items()},
    )
    reported = _Reported(
        estimates=_judge_unseen_means(
            data,
            _with_floors(estimates, family, data, floor_records, effective_of),
            contributors,
            lambda status: _support_of(classification, status, None),
            scaler,
        ),
        index=index,
        contributors=contributors,
    )

    if (
        screen_levels
        and data.family == "binomial"
        and not data.is_competing
        and not data.is_repeated
        and cluster is None
        and data.replicates is None
        and any(f._level_hits for f in fits.values())
    ):
        from ..inference.influence import _level_difference

        # Run exactly the ordinary assembly, including truncation and unseen histories.
        # A refusal hidden by the level's precedence must still veto the exception.
        before = _estimates(
            data,
            {k: replace(f, _level_hits=()) for k, f in fits.items()},
            scaler,
            reference,
            alpha_sig=alpha_sig,
            inference=inference,
            classification=classification,
            plans=plans,
            mechanism=mechanism,
            bounds=mechanism_bounds,
            boundary_reach=boundary_reach,
            scope=scope,
            truncation=truncation,
        ).estimates
        public = reported.estimates
        for name, read in contributors.items():
            if len(read) == 1:
                from .sequential import boundary_coefficient, scored_rows

                fit = read[0]
                hits = fit._level_hits
                rec = before[name]._record
                if rec is not None and (fit.steps or fit.hazard_clever is not None):
                    plan = next((p for p in plans if p.label == fit.regimen.label), None)
                    route = ""
                    if (
                        plan is not None
                        and not plan.has_policy
                        and not plan.has_mtp
                        and not plan.has_tilt
                        and not plan.fold_average
                        and fit.hazard_clever is None
                        and fit.horizon in (1, 2)
                        and np.all(data.weights == 1)
                        and all(
                            not node.held and node.bounded.shape[1] == 2
                            for node in rec.population.nodes
                        )
                    ):
                        route = "long"
                    score = boundary_coefficient(fit, fit.horizon)
                    if rec.fold_scale is not None:
                        score = score * rec.fold_scale
                    rec = replace(
                        rec,
                        final_score=np.where(scored_rows(data, fit), score, 0.0),
                        natural=plan is None or _observed_course(data, plan, fit.horizon),
                        ratio_route=route,
                    )
                    before[name] = replace(before[name], _record=rec)
                public[name] = replace(
                    public[name],
                    _record=before[name]._record,
                    _level_records=(before[name]._record,),
                    _before_level=before[name] if hits else None,
                    _level_hits=hits,
                )
                ordinary = before[name]
                if (
                    hits
                    and unpooled_hazard
                    and supplemented
                    and public[name].inference == CONSTANT_NODE_STATUS
                    and _covered_levels(data, read[0], ordinary)
                ):
                    support = replace(
                        ordinary.support,
                        reason=(
                            f"{ordinary.support.reason} A treatment level had 0 events. "
                            "The interval accounts for that level, but sparse events can make "
                            "it too narrow. Check the follower counts at this visit."
                        ),
                    )
                    public[name] = replace(
                        ordinary,
                        support=support,
                        _level_hits=hits,
                        _before_level=ordinary,
                        _level_records=(ordinary._record,),
                    )
        for name, item in before.items():
            if (
                item.components
                and public[name].inference == CONSTANT_NODE_STATUS
                and item.supplies_inference
            ):
                left, right = item.components
                arms = (public[left.name], public[right.name])
                if any(a._level_hits and a.supplies_inference for a in arms):
                    public[name] = replace(public[name], components=arms)
                if any(a._level_hits for a in arms):
                    candidate = _level_difference(item, arms, CONSTANT_NODE_STATUS)
                    if candidate.supplies_inference:
                        public[name] = candidate
        if not data.is_survival and not data.weight_spec.estimated and policy is None:
            for name, read in contributors.items():
                if (
                    len(read) != 1
                    or public[name].inference != CONSTANT_NODE_STATUS
                    or not public[name]._level_hits
                ):
                    continue
                fit = read[0]
                plan = next((p for p in plans if p.label == fit.regimen.label), None)
                if (
                    plan is None
                    or plan.has_policy
                    or plan.has_mtp
                    or plan.has_tilt
                    or plan.point_mass_nodes
                    or plan.fold_average
                    or fit.hazard_clever is not None
                    or fit.horizon not in (1, 2)
                    or not fit.steps
                    or (
                        isinstance(plan.regimen, DynamicRegimen)
                        and plan.regimen.rule_kind != "known"
                    )
                ):
                    continue
                prefix = b""
                if fit.horizon == 2:
                    steps = {s.time: s for s in fit.steps}
                    prefix = (
                        np.where(steps[2].at_risk, steps[1].clever, 0.0)
                        .astype(np.float64)
                        .tobytes()
                    )
                public[name] = public[name]._restore_mean(prefix)
    return reported


def _judge_unseen(
    data: LongitudinalData,
    estimates: Mapping[str, ParameterEstimate],
    record: UnseenShifts,
    gradients: Mapping[str, Mapping[int, float]],
    support_of: Callable[[InferenceStatus], Support],
) -> dict[str, ParameterEstimate]:
    """Each finished estimate with its shift from unseen treatment histories, withheld if large.

    Every estimate is judged by its own shift and its own standard error, so a contrast can keep
    its interval when a mean it reads does not, and the other way around.  It runs last, on the
    variance and the reference that the cluster count left: a contrast then still reads the status
    its levels had before this test, a truncated bound included.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel, whose replicate design gives the analytic variance when it has one.
    estimates : mapping of str to ParameterEstimate
        The report of one draw.
    record : UnseenShifts
        The shift of each mean, or each coefficient, of the draw.
    gradients : mapping of str to mapping of int to float
        Each estimate's nonzero gradient entries over the names of ``record``.
    support_of : callable
        The support record of an estimate at a withheld status.

    Returns
    -------
    dict of str to ParameterEstimate
        The report.  It is unchanged when every shift is zero.
    """
    if not np.any(record.shifts > 0.0):
        return dict(estimates)
    out = {}
    for name, estimate in estimates.items():
        gradient = np.zeros(len(record.names))
        for position, entry in gradients[name].items():
            gradient[position] = entry
        if data.replicates is None:
            variance = analytic_decision_variance(estimate.variance, estimate.node)
        else:
            variance = linearized_variance(estimate, data.replicates)
            if estimate.node is not None:
                variance += estimate.node.decision_variance
        out[name] = with_unseen(estimate, UnseenShift(record, gradient), variance, support_of)
    # A contrast recorded its two means before the rule, and a reader can open their intervals.
    return {
        name: estimate
        if estimate.components is None
        else replace(
            estimate, components=tuple(with_status_of(p, out[p.name]) for p in estimate.components)
        )
        for name, estimate in out.items()
    }


def _judge_unseen_means(
    data: LongitudinalData,
    estimates: Mapping[str, ParameterEstimate],
    contributors: Mapping[str, tuple[RegimenFit, ...]],
    support_of: Callable[[InferenceStatus], Support],
    scaler: OutcomeScaler,
) -> dict[str, ParameterEstimate]:
    """:func:`_judge_unseen` of a report of means and their contrasts."""
    levels = {name: read[0] for name, read in contributors.items() if len(read) == 1}
    positions = {id(fit): position for position, fit in enumerate(levels.values())}
    shifts = [
        0.0 if fit.unseen_history is None else fit.unseen_history.shift for fit in levels.values()
    ]
    return _judge_unseen(
        data,
        estimates,
        UnseenShifts(
            tuple(levels),
            np.array(shifts, dtype=float),
            tuple(
                None if fit.unseen_history is None else fit.unseen_history.last_on(scaler.range)
                for fit in levels.values()
            ),
            tuple((fit.cause, fit.horizon) for fit in levels.values()),
        ),
        {
            name: {positions[id(fit)]: sign for fit, sign in zip(read, (1.0, -1.0), strict=False)}
            for name, read in contributors.items()
        },
        support_of,
    )


def _with_floors(
    estimates: Mapping[str, ParameterEstimate],
    family: str | None,
    data: LongitudinalData,
    floors: Mapping[str, tuple[int | None, str | None]],
    effective_of: Mapping[str, EffectiveClusters | None] | None = None,
) -> dict[str, ParameterEstimate]:
    """Each estimate with its floor family, the count its status compared, its floor and reason.

    ``effective_of`` holds the count an estimate's status compared where it is its own (its
    regimens' follow indicators, :func:`_follow_arms`); every other estimate records the fit's.
    """
    effective = _effective(data)
    from ..inference._readings import design

    if effective is None:
        return {
            name: design(
                item, None, data.family == "binomial" or data.is_survival, longitudinal=True
            )
            for name, item in estimates.items()
        }
    out = {}
    for name, estimate in estimates.items():
        floor, reason = floors.get(name, (None, None))
        own = (effective_of or {}).get(name) or effective
        out[name] = replace(
            estimate,
            floor_family=family,
            effective_clusters=own.effective,
            estimand_floor=floor if family is not None else None,
            floor_reason=reason,
        )
        out[name] = design(
            out[name],
            data.cluster,
            data.family == "binomial" or data.is_survival,
            longitudinal=True,
        )
    return out


def _policy_estimates(
    data: LongitudinalData,
    fits: Mapping[str, RegimenFit],
    scaler: OutcomeScaler,
    reference: RegimenSpec,
    *,
    alpha_sig: float,
    inference: InferenceStatus,
    classification: Classification | None,
    policy: _PolicyMatrix,
    plans: Sequence[Plan] = (),
    mechanism: Mechanism | None = None,
    bounds: tuple[float, float] | None = None,
    truncation: str = "off",
) -> _Reported:
    """:func:`_estimates` under ``variance="policy_weighted"``.

    The same names, index and fits, and every estimate also reads the policy-weighted
    covariance ``policy`` of the fits (:func:`_policy_matrix`, on the targeting scale) through
    its gradient over the levels.  :func:`_estimates` keeps its own body, so the default fit
    runs the shipped code.

    The matrix is carried to the outcome scale by ``scaler.range**2``.  A natural level's
    diagonal entry is then rewritten as :func:`~cleverly.inference.influence_variance` of the
    unscaled curve, the same call on the same array as the level's own influence-curve
    variance.  Rescaling the targeting-scale entry would differ from it in the last bit, and
    the natural level would then read ``variance_source == "policy_weighted"`` with no
    change of measure behind it.  ``truncation`` is :func:`_estimates`'s, and the T2 check
    reads each estimate's influence curve, as there.
    """
    survival = data.is_survival
    curve = data.reports_curve
    # ``ey_regimen`` is a mean of the outcome (at each horizon, on a repeated outcome),
    # ``risk_regimen`` a probability of an event by a horizon, and ``cif_regimen`` the
    # probability of leaving through one particular cause by then.  E[Y_k] *is* the second, and
    # with a single cause the
    # second *is* the third -- so one name would not be wrong anywhere.  But the three
    # come from different derivations, and a saved frame or a coverage study's truth
    # dict keyed by name is where that would stop being a distinction without a
    # difference.
    head = _level_head(survival=survival, competing=data.is_competing, complement=False)
    reference_df = _reference_df(data, inference)
    estimates: dict[str, ParameterEstimate] = {}
    # ``name -> (regimen, cause, horizon)``, composed forward here and never parsed
    # back out of the name.  ``curve()`` reads it: with a cause beside the horizon
    # inside one pair of brackets, recovering either by splitting the string would be
    # guessing where a label ends, and a regimen called "a, b" would decide it wrongly.
    index: dict[str, tuple[str, str | None, int]] = {}
    contributors: dict[str, tuple[RegimenFit, ...]] = {}
    ordered = list(fits.values())
    level_names = [
        parameter_name(head, arm=_index(fit.regimen.label, fit.cause, fit.horizon, curve))
        for fit in ordered
    ]
    matrix = scaler.range**2 * np.asarray(policy.matrix, dtype=float)
    for position, (fit, natural) in enumerate(zip(ordered, policy.natural, strict=True)):
        if natural:
            matrix[position, position] = influence_variance(
                np.asarray(scaler.unscale_influence(fit.influence_curve_scaled), dtype=float),
                None,
            )
    covariance = PolicyCovariance(tuple(level_names), matrix)

    def carried(*weights: tuple[int, float]) -> dict[str, Any]:
        """The ``make_estimate`` arguments of the policy-weighted rule, for a gradient."""
        gradient = np.zeros(len(ordered))
        for position, weight in weights:
            gradient[position] += weight
        return {"covariance_rule": "policy_weighted", "policy": covariance, "gradient": gradient}

    positions = {id(fit): position for position, fit in enumerate(ordered)}
    mechanism_bounds = bounds
    populations = _RecordCache()
    level_of: dict[int, ParameterEstimate] = {}
    admits = {id(fit): truncation != "off" and _admits_small(fit) for fit in ordered}
    for fit, name in zip(ordered, level_names, strict=True):
        index[name] = (fit.regimen.label, fit.cause, fit.horizon)
        contributors[name] = (fit,)
        level = scaler.unscale_level(fit.psi_scaled)
        bounds = parameter_bounds("mean", data.family)
        level_curve = scaler.unscale_influence(fit.influence_curve_scaled)
        omission = _omission(data, scaler, truncation, level_curve, fit)
        status = _truncation_status(
            bounded_status(_parameter_status(data, inference, fit), level, bounds),
            level_curve,
            omission,
            (admits[id(fit)],),
            truncation=truncation,
            name=name,
            cluster=data.cluster,
        )
        estimates[name] = make_estimate(
            name,
            level,
            level_curve,
            **carried((positions[id(fit)], 1.0)),
            n=data.n,
            positive_count=int(np.count_nonzero(data.weights)),
            cluster=data.cluster,
            scale="level",
            alpha=alpha_sig,
            inference=status,
            reference_df=reference_df,
            support=_support_of(classification, status, reference_df, policy=True),
            bounds=bounds,
            outcome_family=family_of(data),
            rule_widened=_rule_widened(fit),
            **omission._asdict(),
        )
        if estimates[name].bounds == (0.0, 1.0):
            estimates[name] = replace(
                estimates[name],
                _record=_regimen_record(
                    data, fit, scaler, mechanism, mechanism_bounds, populations, plans
                ),
            )
        estimates[name] = _level_findings(
            estimates[name],
            data,
            fit,
            scaler,
            mechanism,
            mechanism_bounds,
            populations,
            plans,
            classification,
        )
        level_of[id(fit)] = estimates[name]
    for fit in fits.values():
        if fit.regimen.label == reference.label:
            continue
        # The contrast is between the same two regimens at the same cause *and* the
        # same horizon; a difference of incidences across either is not a treatment
        # effect, and with two indexes there are now two ways to pair the wrong ones.
        base = fits[_fit_key(reference.label, fit.cause, fit.horizon, curve)]
        contrast = f"{fit.regimen.label} vs {reference.label}"
        name = parameter_name(CONTRAST_HEAD, arm=_index(contrast, fit.cause, fit.horizon, curve))
        index[name] = (contrast, fit.cause, fit.horizon)
        contributors[name] = (fit, base)
        difference = scaler.unscale_difference(fit.psi_scaled - base.psi_scaled)
        bounds = parameter_bounds("difference", data.family)
        # A contrast reads both levels and takes the status of either, as in _estimates.
        contrast_curve = scaler.unscale_influence(
            fit.influence_curve_scaled - base.influence_curve_scaled
        )
        omission = _omission(data, scaler, truncation, contrast_curve, fit, base)
        status = _truncation_status(
            bounded_status(
                precedent_status(
                    (
                        _parameter_status(data, inference, fit, base),
                        level_of[id(fit)].inference,
                        level_of[id(base)].inference,
                    )
                ),
                difference,
                bounds,
            ),
            contrast_curve,
            omission,
            (admits[id(fit)], admits[id(base)]),
            truncation=truncation,
            name=name,
            cluster=data.cluster,
        )
        estimates[name] = make_estimate(
            name,
            difference,
            contrast_curve,
            **carried((positions[id(fit)], 1.0), (positions[id(base)], -1.0)),
            n=data.n,
            positive_count=int(np.count_nonzero(data.weights)),
            cluster=data.cluster,
            scale="difference",
            alpha=alpha_sig,
            inference=status,
            reference_df=reference_df,
            support=_support_of(classification, status, reference_df, policy=True),
            bounds=bounds,
            outcome_family=family_of(data),
            rule_widened=_rule_widened(fit) or _rule_widened(base),
            **omission._asdict(),
        )
        # As in _estimates: the contrast's interval reads its two levels by MOVER, on their
        # influence-curve spreads, joined with the normal interval at its policy-weighted SE.
        estimates[name] = _with_level_findings(
            estimates[name], level_of[id(fit)], level_of[id(base)]
        )
    estimates = restamp_cluster_reference(
        estimates,
        _cluster_reference(data, contributors=contributors),
        lambda status, df: _support_of(classification, status, df, policy=True),
        minimum=DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
    )
    estimates = _judge_unseen_means(
        data,
        estimates,
        contributors,
        lambda status: _support_of(classification, status, None, policy=True),
        scaler,
    )
    return _Reported(estimates=estimates, index=index, contributors=contributors)


def _rule_widened(fit: RegimenFit) -> bool:
    """Whether a regimen's fit ran under a declared stopping rule.

    The hazard model or any node's fluctuation that declares a rule other than
    ``"relative"`` stops before its score is solved, so the estimate's interval adds the
    remaining score (:attr:`~cleverly.inference.ParameterEstimate.rule_widened`).
    """
    if fit.hazard is not None and fit.hazard.stopping != "relative":
        return True
    return any(
        step.fluctuation is not None and step.fluctuation.stopping != "relative"
        for step in fit.steps
    )


def _support_of(
    classification: Classification | None,
    status: InferenceStatus,
    reference_df: float | None,
    *,
    policy: bool = False,
    name: str | None = None,
) -> Support:
    """The support of one estimate: the default without a classification, else the computed one.

    ``name`` is the estimate's reported name. Without it the estimate takes a few-events
    condition that any solve of the fit raised (:func:`~cleverly._support.for_estimate`).

    ``policy`` says the estimate reads ``variance="policy_weighted"``, so a row must license
    the ``wald_policy`` kind for its interval.
    """
    if classification is None:
        return UNCLASSIFIED
    return support_for(for_estimate(classification, name), status, reference_df, policy=policy)


def _solve_floors(fits: Iterable[RegimenFit]) -> list[OutcomeFloor]:
    """The outcome floor of every solve of ``fits`` that has one."""
    return [
        record.outcome_floor
        for fit in fits
        for record in (fit.hazard, *(step.fluctuation for step in fit.steps))
        if record is not None and record.outcome_floor is not None
    ]


def _with_enough_events(
    rows: Iterable[Any], contributors: Sequence[Mapping[str, tuple[RegimenFit, ...]]]
) -> frozenset[str]:
    """The estimates that read no solve with few events in any draw.

    None is named when a score row has few events and belongs to no fit in ``contributors``,
    because the estimates that read that solve are then unknown.
    """
    if not contributors:
        return frozenset()
    known = {
        id(floor)
        for draw in contributors
        for fits in draw.values()
        for floor in _solve_floors(fits)
    }
    floors = (getattr(row, "outcome_floor", None) for row in rows)
    if any(floor is not None and floor.few_events and id(floor) not in known for floor in floors):
        return frozenset()
    return frozenset(
        name
        for name in set.intersection(*map(set, contributors))
        if not any(floor.few_events for draw in contributors for floor in _solve_floors(draw[name]))
    )


def _label_reads(
    contributors: Mapping[str, tuple[RegimenFit, ...]],
    fits: Iterable[RegimenFit],
    *,
    model: bool,
    isotonic: bool,
) -> dict[str, tuple[RegimenFit, ...]]:
    """The fits whose few events label each estimate, from the fits that build it.

    A working model takes one label over all its causes. The hazard walk solves the causes
    together. The backward recursion projects each cause by itself, so one label can hold back
    a coefficient there that reads no solve with few events. An isotonic projection averages the
    horizons of one regimen and cause, so a projected level reads all of them. Any other estimate
    reads the fits that build it.
    """
    fits = tuple(fits)
    if model:
        return dict.fromkeys(contributors, fits)
    if not isotonic:
        return dict(contributors)
    curves: dict[tuple[str, str | None], list[RegimenFit]] = {}
    for fit in fits:
        curves.setdefault((fit.regimen.label, fit.cause), []).append(fit)
    return {
        name: tuple(other for fit in read for other in curves[fit.regimen.label, fit.cause])
        for name, read in contributors.items()
    }


def _with_score_verdict(
    classification: Classification | None,
    estimator: str,
    data: LongitudinalData,
    scaler: Any,
    model: Any,
    repeats: tuple[LongitudinalRepeat, ...],
    unprojected: dict[str, ParameterEstimate] | None,
    *,
    policy: bool,
    contributors: Sequence[Mapping[str, tuple[RegimenFit, ...]]] = (),
) -> tuple[
    Classification | None,
    tuple[LongitudinalRepeat, ...],
    dict[str, ParameterEstimate] | None,
]:
    """The classification and the draws' estimates with the score condition of the fit.

    A fit with an unsolved score row in any draw (:func:`~cleverly._support._unsolved_row`: a
    relative score above the report's tolerance, or under a declared rule a rule ratio above one)
    reads experimental and names the unsolved nodes (X182-F10, the longitudinal analogue of
    X150-F6). So does an estimate with few events behind the predictions near an end of the outcome
    range (:func:`~cleverly._support.floor_reason`), read from the solves of its own regimens,
    cause and horizon in every draw. The score label reads the score alone, not the row's
    ``passed``, which also asks the node to have converged. One verdict over every draw labels the
    fit, as the report reads every draw, so the median over draws carries it. Each draw's estimates
    and the unprojected levels are stamped again from the new classification, so every record equals
    what a later :func:`~cleverly._support.support_for` call builds, and the band, the bootstrap,
    the replicate variance and :func:`~cleverly._support.record_fit` read it. The report is the one
    ``diagnostics.score_equations()`` builds, so a fit whose report cannot be built raises here
    rather than keeping a label nothing checked.

    Parameters
    ----------
    classification : Classification or None
        The fit's classification.
    estimator : str
        The fitted method. Only ``"tmle"`` fits a fluctuation at its nodes: SDR, IPSI and the
        baselines have no score rows.
    data : LongitudinalData
        The analysis panel.
    scaler : OutcomeScaler
        The fit's outcome scaler.
    model : EvaluatedMSM or None
        The fit's working model.
    repeats : tuple of LongitudinalRepeat
        The fit's draws.
    unprojected : mapping of str to ParameterEstimate or None
        The first draw's levels before the isotonic projection.
    policy : bool
        Whether the draws' estimates read ``variance="policy_weighted"``.
    contributors : sequence of mapping, default ()
        Each draw's fits behind each reported name. An estimate that is not named takes the
        few-events label of any solve of the fit.

    Returns
    -------
    tuple
        The classification, draws and unprojected levels with any score or
        missing fold covariance condition applied.
    """
    if classification is None or estimator != "tmle":
        return classification, repeats, unprojected
    from ..validation.longitudinal import _fitted_scores
    from ..validation.score import DEFAULT_TOLERANCE

    check = _fitted_scores(data, scaler, model, repeats, tolerance=DEFAULT_TOLERANCE)
    few = floor_reason(check)
    enough = frozenset() if few is None else _with_enough_events(check.rows, contributors)
    updated = with_floor_condition(classification, few, enough)
    # A regimen's node has one coefficient, so its status covers it.  A working model can keep
    # a coefficient beside one that has no solution.
    updated = with_separation_condition(
        updated,
        any(
            node.separation is not None and not np.all(node.separation.columns)
            for repeat in repeats
            for fit in repeat.msm_fits
            for node in fit.nodes
        ),
    )
    updated = with_score_condition(updated, longitudinal_score_reason(check))
    from .._cautions import Caution, merge, worst_score
    from .._support import _unsolved_row
    from ..validation._longitudinal_summary import _score_node

    unsolved = []
    thin = []
    for row in check.rows:
        if _unsolved_row(row, float(check.tolerance)):
            ratio = getattr(row, "rule_ratio", None)
            amount = abs(float(row.relative_score)) if ratio is None else float(ratio)
            unsolved.append(
                Caution(
                    "not_solved",
                    "not_solved",
                    amount,
                    float(check.tolerance) if ratio is None else 1.0,
                    _score_node(row),
                )
            )
        floor = getattr(row, "outcome_floor", None)
        if floor is not None and floor.few_events:
            thin.append(Caution("thin_data", "few_events", floor.events, 10, _score_node(row)))
    unsolved = worst_score(unsolved)
    if repeats and repeats[0].learned_regimen is not None:
        resolved = resolved_fold_covariance(updated, repeats[0].fits.values())
        assert resolved is not None
        updated = resolved
    if updated == classification:
        return classification, repeats, unprojected

    def restamped(estimate: ParameterEstimate, *, policy: bool) -> ParameterEstimate:
        # A contrast's components carry their own labels, which the report reads too.
        components = estimate.components
        if components is not None:
            components = (
                restamped(components[0], policy=policy),
                restamped(components[1], policy=policy),
            )
        return replace(
            estimate,
            cautions=merge(
                (*estimate.cautions, *unsolved, *(thin if estimate.name not in enough else ()))
            ),
            support=_support_of(
                updated,
                estimate.inference,
                estimate.stamped_df,
                policy=policy,
                name=estimate.name,
            ),
            components=components,
        )

    def stamp(
        items: Mapping[str, ParameterEstimate], *, policy: bool
    ) -> dict[str, ParameterEstimate]:
        return {name: restamped(estimate, policy=policy) for name, estimate in items.items()}

    repeats = tuple(
        replace(repeat, estimates=stamp(repeat.estimates, policy=policy)) for repeat in repeats
    )
    if unprojected is not None:
        unprojected = stamp(unprojected, policy=False)
    return updated, repeats, unprojected


@dataclass(frozen=True)
class _PolicyMatrix:
    """The policy-weighted covariance of a fit's levels, and which levels are natural.

    Parameters
    ----------
    matrix : ndarray
        ``(k, k)`` the covariance of the fits in their order, on the targeting scale.
    natural : tuple of bool
        By fit, whether its plan moves no dose (:func:`natural_levels`).  Such a level's
        diagonal entry is its influence-curve variance, and :func:`_policy_estimates`
        writes it from the same curve as the estimate's own, so the two are equal to the
        last bit.
    """

    matrix: FloatArray
    natural: tuple[bool, ...]


def _policy_matrix(
    data: LongitudinalData,
    fits: Mapping[str, RegimenFit],
    plans: Sequence[Plan],
    mechanism: Mechanism,
    *,
    seed: int | None,
) -> _PolicyMatrix:
    """The policy-weighted covariance of ``fits``, in their order, on the targeting scale."""
    by_label = {plan.label: plan for plan in plans}
    with phase("policy_variance"):
        matrix = policy_weighted_variance(
            data,
            list(fits.values()),
            by_label,
            mechanism,
            seed=seed,
        )
    return _PolicyMatrix(matrix, natural_levels(data, list(fits.values()), by_label))


def _observed_course(data: LongitudinalData, plan: Plan, horizon: int) -> bool:
    """Test the plan up to this horizon, including histories missing a later outcome."""
    from functools import partial

    from ..interventions.policy import _identity_joint, _identity_maps, policy_moves_dose

    for t in range(1, horizon + 1):
        if data.is_held_node(t):
            continue
        if plan.is_tilt_node(t):
            if np.ptp(plan.tilt_factors(t)) != 0:
                return False
        elif plan.is_mtp_node(t):
            rows = (
                (data.weights > 0) & data.uncensored_through(t - 1) & data.event_free_through(t - 1)
            )
            if data.node_kind(t) == "categorical":
                maps = plan.mtp_assignments[t - 1]
                if maps is None or not _identity_maps(maps, rows):
                    return False
            else:
                # A fitted policy is resolved on each fold, so the fold plans hold the policies.
                for k, part in enumerate(plan.fold_plans or (plan,)):
                    policy = cast(Any, part.regimen).plan[t - 1]
                    if data.node_kind(t) == "mixed":
                        active = rows
                        if plan.fold_average and plan.folds is not None:
                            active = rows & (np.asarray(plan.folds.assignment) == k)
                        if not _identity_joint(
                            policy,
                            data.node_components(t),
                            np.nan_to_num(data.node_values(t)),
                            partial(data.policy_frame, t),
                            active,
                        ):
                            return False
                    elif policy_moves_dose(policy):
                        return False
        else:
            return False
    return True


def _level_details(
    data: LongitudinalData,
    fit: RegimenFit,
    support: BoolArray | None = None,
    scale: float | None = None,
) -> tuple[str, ...]:
    return tuple(
        f"{fit.regimen.label} at horizon {fit.horizon}, visit {visit}, level {level}, "
        f"value {value:g} ({units} units)"
        for visit, level, value, units in constant_levels(data, fit, support=support, scale=scale)
    )


def _with_levels(
    data: LongitudinalData, fits: Mapping[str, RegimenFit], plans: Sequence[Plan]
) -> dict[str, RegimenFit]:
    by_label = {plan.label: plan for plan in plans}
    out = dict(fits)
    for key, fit in fits.items():
        if fit.simulation is not None or fit.at_risk_levels is not None:
            continue
        plan = by_label.get(fit.regimen.label)
        if plan is not None and _observed_course(data, plan, fit.horizon):
            continue
        hits = _level_details(data, fit)
        if hits:
            out[key] = replace(fit, _level_hits=hits)
    return out


def _parameter_status(
    data: LongitudinalData,
    inference: InferenceStatus,
    *read: RegimenFit,
    supplemented: bool = False,
) -> InferenceStatus:
    """The status of a parameter that reads ``read``: the fit's, or the constant-node one.

    A fit with a node regression read as a constant 0 or 1 (:func:`constant_nodes`) has an
    identically zero curve term at that node, so its plug-in standard error leaves that
    node's variance out.  Inside the reach of the boundary-node supplement
    (``supplemented``), the estimate adds a bound on that variance
    (:func:`~cleverly.longitudinal.sequential.boundary_loadings`) and keeps the fit status.
    Outside it, the parameter, and a contrast that reads it, take
    :data:`~cleverly._inference_status.CONSTANT_NODE_STATUS`.  A fit status that withholds
    inference already, such as ``"few_cluster_plugin"``, comes first in the table and so
    stays.  A node whose targeting has no finite solution gives
    :data:`~cleverly._inference_status.SEPARATED_SCORE_STATUS`. For a cost, a constant
    observed outcome among followers at the horizon also takes the constant-node status.
    """
    if any(constant_nodes(fit) for fit in read) and not supplemented:
        return precedent_status((inference, CONSTANT_NODE_STATUS))
    if any(fit._level_hits or constant_last_outcome(data, fit) for fit in read):
        inference = precedent_status((inference, CONSTANT_NODE_STATUS))
    if any(_separated(fit) for fit in read):
        return precedent_status((inference, SEPARATED_SCORE_STATUS))
    return inference


def _separated(fit: RegimenFit) -> bool:
    """Whether a node of ``fit`` was targeted by a score equation without a finite solution.

    A bound excluding a follower limit also withholds inference here. Constant nodes
    have their own status and supplement.
    """
    if fit.hazard_limit_excluded:
        return True
    constant = set(constant_nodes(fit))
    return any(
        step.fluctuation is not None and not step.fluctuation.rooted and step.time not in constant
        for step in fit.steps
    )


def _unsolved_terms(fit: MSMRegimenFit) -> BoolArray:
    """The coefficients of a working model that some node leaves without a finite solution.

    The pooled fluctuation of a node has one column per term, so a coefficient whose column
    the separated rows leave open takes the status
    (:func:`~cleverly.fluctuation._score.separated_columns`).
    """
    unsolved = np.zeros(len(fit.model.terms), dtype=bool)
    for node in fit.nodes:
        if node.separation is not None:
            unsolved |= node.separation.columns
    return unsolved


#: The most parameter names a constant-node warning lists.  A default day-level grid can flag
#: thousands; :func:`constant_node_parameters` returns every one.
_WARNED_NAMES = 10


#: Relative size, against the curve's largest entry, below which an exactly centred curve's
#: mean counts as zero: a sum of n floating-point terms (X2, plan-pr2 2.8).
_EXACT_CENTRING: Final[float] = 1e-10


def _longitudinal_centring_warning(result: LongitudinalResult) -> str | None:
    r"""The fit warning of a longitudinal replicate fit whose stamped curve is not the estimate's.

    The replicate operator reads each curve uncentred, so its mean :math:`t_0` must be the
    score the targeting left. On an iterated-mean targeted fit the regimen curve is
    :math:`w(\hat Q_1-\hat\psi)+w\sum_t H_t(Z_t-\hat Q^*_t)`, whose plug-in part averages
    to zero, so :math:`t_0=\sum_t\bar\epsilon_t`, the sum of the node scores. Under the
    shipped relative rule a converged node has :math:`|\bar\epsilon_t|\le\mathrm{tol}\,s_t`
    with :math:`s_t` its score scale, on the targeting scale, so the regimen bound is the
    outcome range times :math:`\sum_t\mathrm{tol}\,s_t`. A contrast or any other estimate
    whose curve is an exact linear combination of the regimen curves takes the bound its
    combination implies (:func:`~cleverly.inference.replicate.uncentred_estimates`).

    Left unchecked: the refit route (``replicate_variance="refit"``, whose variance reads the
    refitted estimates and no curve), a repeated fit, a declared stopping rule, a node that
    did not converge, the hazard path, a fold-average plan (its curve sums per-fold
    Hájek-centred terms), a population-target tuned cap (its tuning term has no node
    threshold), and the coefficients of a regimen working model (``msm=``), which have no
    regimen index to map them to their fits. A sequentially doubly
    robust or incremental fit solves no fluctuation, and its curves are centred exactly by
    construction, so each is checked against zero.

    Parameters
    ----------
    result : LongitudinalResult
        A fit with ``replicates=``.

    Returns
    -------
    str or None
        The message naming each estimate over its bound.
    """
    if result.data.replicates is None or result.n_repeats != 1:
        return None
    if getattr(result.estimator, "replicate_variance", None) == "refit":
        return None
    if result.fitted_method in ("sdr", "ipsi"):
        flagged = [
            name
            for name, estimate in result.estimates.items()
            if estimate.influence_curve is not None
            and np.all(np.isfinite(estimate.influence_curve))
            and abs(float(np.mean(estimate.influence_curve)) - estimate.score_offset)
            > _EXACT_CENTRING * max(float(np.max(np.abs(estimate.influence_curve))), 1e-300)
        ]
        return centring_message(flagged)
    tol = getattr(result.estimator, "tol", None)
    if tol is None:
        return None
    span = float(result.scaler.range)
    levels = result._levels()
    gradients: dict[str, Mapping[int, float]] = {}
    thresholds: list[float] = []
    for fit in result._repeats[0].fits.values():
        steps = fit.steps
        if (
            fit.hazard is not None
            or fit.tuning_term is not None
            or not steps
            or any(
                step.fluctuation is None
                or step.fold_epsilon
                or not step.fluctuation.converged
                or step.fluctuation.stopping != "relative"
                or step.fluctuation.score_scale is None
                for step in steps
            )
        ):
            continue
        # The reported estimate of this regimen, horizon and cause: its curve is the
        # regimen curve on the outcome's scale, so its mean is that curve's t0.
        name = levels.get((fit.regimen.label, fit.cause, fit.horizon))
        if name is None:
            continue
        bound = span * sum(
            float(tol) * float(np.sum(np.asarray(step.fluctuation.score_scale, dtype=float)))
            for step in steps
            if step.fluctuation is not None and step.fluctuation.score_scale is not None
        )
        gradients[name] = {len(thresholds): 1.0}
        thresholds.append(bound)
    if not gradients:
        return None
    curves = {
        name: estimate.influence_curve
        for name, estimate in result.estimates.items()
        if estimate.influence_curve is not None
    }
    flagged = list(uncentred_estimates(curves, gradients, np.asarray(thresholds, dtype=float)))
    return centring_message(flagged)


def _unseen_sentences(fits: Iterable[RegimenFit]) -> str:
    """The share and the largest unseen history of each regimen and horizon, for the warning."""
    read: dict[tuple[str, int], UnseenHistory] = {}
    for fit in fits:
        # A tilt whose learner stops early leaves a share of rounding size.
        if fit.unseen_history is not None and not fit.unseen_history.share <= 1e-7:
            read.setdefault((fit.regimen.label, fit.horizon), fit.unseen_history)
    # A share that is not known comes first.
    listed = sorted(read.items(), key=lambda item: -np.nan_to_num(item[1].share, nan=np.inf))
    sentences = [
        f"Regimen {label!r} at horizon {horizon}: it uses treatment histories that no unit "
        "following it has, and how much is not known, because the treatment or censoring model "
        "gave a probability that is zero or not finite."
        if np.isnan(record.share)
        else f"Regimen {label!r} at horizon {horizon}: it uses treatment histories that no unit "
        "following it has, and an error of the outcome model there moves its estimate by "
        f"{100.0 * record.share:.3g}% of the error. The largest is {record.largest.describe()}."
        for (label, horizon), record in listed[:_WARNED_NAMES]
    ]
    if len(listed) > _WARNED_NAMES:
        sentences.append(f"There are {len(listed) - _WARNED_NAMES} more.")
    return " ".join(sentences)


def _limit_sentences(fits: Iterable[RegimenFit]) -> str:
    """The hazard risks at a follower limit and the horizon to try, for the warning."""
    listed = []
    for fit in fits:
        if fit.hazard is None:
            continue
        key = (fit.regimen.label, fit.cause, fit.horizon)
        value = next((entry[3] for entry in fit.hazard.limit_targets if entry[:3] == key), None)
        if value is None:
            continue
        event = "the event" if fit.cause is None else f"the event of cause {fit.cause!r}"
        # Nobody is left at risk after a full node, so only an earlier horizon can help there.
        listed.append(
            f"Regimen {fit.regimen.label!r} at horizon {fit.horizon}: all its followers at risk "
            f"had {event} at one node. An earlier horizon may give an interval."
            if (value if isinstance(value, int) else value.limit)
            else f"Regimen {fit.regimen.label!r} at horizon {fit.horizon}: none of its followers "
            f"had {event}. A later horizon may give an interval."
        )
    if not listed:
        return ""
    more = [f"There are {len(listed) - _WARNED_NAMES} more."] if len(listed) > _WARNED_NAMES else []
    return " ".join(
        [f"{len(listed)} hazard risk(s) have no interval.", *listed[:_WARNED_NAMES], *more]
    )


def _event_warning(estimates: Mapping[str, ParameterEstimate]) -> str:
    visits = [
        f"{name}. {hit.sentence()}" for name, item in estimates.items() for hit in item._event_hits
    ]
    event_note = " ".join(visits[:_WARNED_NAMES])
    if len(visits) > _WARNED_NAMES:
        event_note += f" And {len(visits) - _WARNED_NAMES} more."
    return event_note


def _warn_parameter_statuses(
    estimates: Mapping[str, ParameterEstimate],
    boundary_reach: str | None = None,
    *,
    fits: Iterable[RegimenFit] = (),
    level_details: Sequence[str] = (),
    data: LongitudinalData | None = None,
) -> None:
    r"""Warn once per parameter status of the fit, with a count and the first names.

    The text after the names is the status record's reason, as ``summary()`` prints it.  A
    constant-node warning names the kind of fit that keeps the status (``boundary_reach``), a
    truncation warning gives each estimate's bound ratio, and the warning on unseen treatment
    histories the largest one of each regimen of ``fits``.
    Estimates with the boundary-node supplement get one warning of their own, with each flagged
    node's unit count :math:`m_t` and hazard bound :math:`\hat h_U`.
    """
    _warn_boundary_nodes(estimates)
    from ..inference.influence import _LEVEL_WARNING

    for name, item in estimates.items():
        if item._level_source is not None:
            _warn(f"{name}, {item._level_hits[0]}. " + _LEVEL_WARNING, DataWarning, stacklevel=3)
    event_note = _event_warning(estimates)
    if event_note and not any(
        item.inference == CONSTANT_NODE_STATUS for item in estimates.values()
    ):
        _warn(event_note, DataWarning, stacklevel=3)
    fits = tuple(fits)
    limits = _limit_sentences(fits)
    if limits:
        _warn(limits, DataWarning, stacklevel=3)
    for status in sorted(PARAMETER_STATUSES):
        if status_record(status).interval == "shown":
            # A shown parameter status labels its interval, as a fit-level cluster status does,
            # and the summary says so; it is not a lost interval to warn about.
            continue
        names = [name for name, estimate in estimates.items() if estimate.inference == status]
        if not names:
            continue
        shown = ", ".join(names[:_WARNED_NAMES])
        if status == TRUNCATED_CUMULATIVE_STATUS:
            shown = ", ".join(
                f"{name} ({_omission_text(estimates[name])})"
                if estimates[name].bound_ratio is not None
                else name
                for name in names[:_WARNED_NAMES]
            )
        more = f", and {len(names) - _WARNED_NAMES} more" if len(names) > _WARNED_NAMES else ""
        if status != CONSTANT_NODE_STATUS:
            # Something other than the data's outcome values withholds this interval, so the
            # warning ends with the record's own alternative.
            unseen = status == UNSEEN_HISTORY_STATUS
            _warn(
                f"{len(names)} reported parameter(s) take the {status!r} status: "
                f"{shown}{more}. "
                + (_unseen_sentences(fits) + " " if unseen else "")
                + status_record(status).reason
                + " "
                + status_record(status).alternative,
                PositivityWarning
                if unseen or status == TRUNCATED_CUMULATIVE_STATUS
                else DataWarning,
                stacklevel=3,
            )
            continue
        advice = ""
        if event_note:
            advice = ""
        elif data is not None and data.is_survival:
            advice = (
                " Report horizons at which the followers of every regimen hold both "
                "outcome values, or declare a coarser grid, for intervals there."
            )
        elif data is not None:
            labels = sorted(
                {
                    fit.regimen.label
                    for fit in fits
                    if constant_nodes(fit) or constant_last_outcome(data, fit)
                }
            )
            if labels:
                advice = " Regimens with a constant outcome: " + ", ".join(labels) + "."
        kind = ""
        details = list(
            dict.fromkeys([*level_details, *(hit for fit in fits for hit in fit._level_hits)])
        )
        if details:
            advice = (
                " "
                + ". ".join(details[:_WARNED_NAMES])
                + (
                    ". Treat a value fixed by design as known. Otherwise check whether outcomes "
                    "vary within levels under another regimen or at a longer horizon."
                )
            )
            if any(" at horizon " in detail for detail in details):
                boundary_reach = "level"
        if boundary_reach is not None and boundary_reach in BOUNDARY_NODE_OUT_OF_REACH:
            what, why = BOUNDARY_NODE_OUT_OF_REACH[boundary_reach]
            kind = f" This fit is {what}: {why}."
        _warn(
            f"{len(names)} reported parameter(s) take the {status!r} status: {shown}{more} "
            "(constant_node_parameters(result) lists them). "
            + (status_record(status).plain_reason if event_note else status_record(status).reason)
            + kind
            + advice
            + (" " + event_note if event_note else ""),
            DataWarning,
            stacklevel=3,
        )


def _warn_boundary_nodes(estimates: Mapping[str, ParameterEstimate]) -> None:
    """Warn once when estimates add the boundary-node supplement, naming the flagged nodes."""
    names = [name for name, estimate in estimates.items() if estimate.node is not None]
    if not names:
        return
    shown = ", ".join(names[:_WARNED_NAMES])
    more = f", and {len(names) - _WARNED_NAMES} more" if len(names) > _WARNED_NAMES else ""
    seen: list[Any] = []
    for name in names:
        record = estimates[name].node
        assert record is not None
        if not any(record.loadings is other for other in seen):
            seen.append(record.loadings)
    nodes = [node for loadings in seen for node in loadings.nodes]
    listed = "; ".join(
        f"{node.level} node {node.node} (held {node.value:g}): {node.units} units, hazard bound "
        f"{node.bound:.3g}" + ("" if node.reach is None else f", hidden error {node.reach:.3g}")
        for node in nodes[:_WARNED_NAMES]
    )
    extra = f"; and {len(nodes) - _WARNED_NAMES} more" if len(nodes) > _WARNED_NAMES else ""
    _warn(
        f"{len(names)} reported parameter(s) read a node regression that held one value, 0 or "
        f"1, on its fitted rows: {shown}{more} (boundary_node_parameters(result) lists "
        f"them). Their variance bounds the error that the node can hide, at the exact "
        f"one-sided binomial bound of its hazard over the units that carry the regimen's "
        f"weight there, so their intervals are wider and can be conservative. Flagged nodes: "
        f"{listed}{extra}. The simultaneous band leaves these parameters out",
        DataWarning,
        stacklevel=4,
    )


def boundary_node_parameters(result: LongitudinalResult) -> tuple[str, ...]:
    """The reported parameters whose variance adds the boundary-node supplement.

    A parameter of an ``LTMLE`` iterated-mean or hazard fit whose recursion read a node
    regression as a constant 0 or 1 keeps the fit's status and adds a variance that bounds the
    error the node can hide (:mod:`cleverly.inference.node_variance`).  Its ``node`` record holds
    the supplement and the fit's per-unit loadings.

    Parameters
    ----------
    result : LongitudinalResult
        A fitted longitudinal result.

    Returns
    -------
    tuple of str
        The parameter names, in report order.
    """
    return tuple(name for name, estimate in result.estimates.items() if estimate.node is not None)


def constant_node_parameters(result: LongitudinalResult) -> tuple[str, ...]:
    """The reported parameters that take the constant-node status.

    The status is :data:`~cleverly._inference_status.CONSTANT_NODE_STATUS`: the parameter's
    recursion read a constant node or treatment level, or a coefficient had unresolved
    row support. It reports no interval.

    Parameters
    ----------
    result : LongitudinalResult
        A fitted longitudinal result.

    Returns
    -------
    tuple of str
        The parameter names, in report order.
    """
    return tuple(
        name
        for name, estimate in result.estimates.items()
        if estimate.inference == CONSTANT_NODE_STATUS
    )


def _coefficient_reading(
    data: LongitudinalData, curve: FloatArray, reading: tuple[FloatArray | None, float]
) -> _Omission:
    """Use the sampled population even for a projection onto a small stratum."""
    mass = data.weights if data.is_weighted and data.cluster is not None else None
    if data.n < 2:
        return _Omission(None, None, None, None)
    if data.cluster is not None:
        shares = cluster_sums(data.weights, data.cluster)
        if np.count_nonzero(shares) < 2 or shares.max() >= shares.sum():
            return _Omission(None, None, None, None)
    omitted, error = reading
    with np.errstate(over="raise", invalid="raise"):
        try:
            ratio = omitted_ratio(
                curve, omitted, data.cluster, mass, int(np.count_nonzero(data.weights))
            )
            reach = omission_reach(
                error, curve, data.cluster, mass, int(np.count_nonzero(data.weights))
            )
        except (OverflowError, FloatingPointError):
            return _Omission(np.full(data.n, np.inf), 0.0, np.inf, np.inf)
        if not np.isfinite(ratio) or not error >= 0:
            return _Omission(np.full(data.n, np.inf), 0.0, np.inf, np.inf)
        return _Omission(omitted, ratio, error, reach)


def _coefficient_status(
    status: InferenceStatus,
    curve: FloatArray,
    reading: _Omission,
    name: str,
    data: LongitudinalData,
) -> InferenceStatus:
    if reading.bound_ratio is None:
        return status
    return _truncation_status(
        status, curve, reading, (), truncation="fixed", name=name, cluster=data.cluster
    )


def _finish_inner(
    estimates: Mapping[str, ParameterEstimate], data: LongitudinalData
) -> dict[str, ParameterEstimate]:
    """Apply the inner decision after the node has given its original status."""
    result = dict(estimates)
    for name, item in estimates.items():
        if item.first_order_curve is None:
            continue
        reading = _Omission(
            item.omitted_curve, item.bound_ratio, item.omission_error, item.omission_reach
        )
        unseen = item.inference == UNSEEN_HISTORY_STATUS
        previous = item.design_status if unseen and item.design_status else item.inference
        status = _coefficient_status(previous, item.first_order_curve, reading, name, data)
        if status == TRUNCATED_CUMULATIVE_STATUS:
            result[name] = replace(
                item,
                inference=item.inference if unseen else status,
                design_status=status if unseen else None,
                reference_df=None,
                deciding_df=None,
                design_df=None,
            )
    return result


def _msm_event_hits(
    data: LongitudinalData, model: MSMRegimenFit, engine: str
) -> list[tuple[int, _EventHit]]:
    """Candidates before restricting to the cells each coefficient reads."""
    if engine not in ("sdr", "ipsi") or not data.is_survival:
        return []
    return [
        (
            k,
            _EventHit(f.regimen.label, model.cause, f.horizon, t, False, value == 1),
        )
        for k, f in enumerate(model.fits)
        for t, value in sorted(_constant_endpoints(f))
    ]


def _withhold_visits(
    estimates: dict[str, ParameterEstimate], classification: Classification | None
) -> dict[str, ParameterEstimate]:
    """Apply the visit veto after the design sets the variance and diagnostic reference."""
    for name, item in estimates.items():
        if item._event_hits:
            status = precedent_status((item.inference, CONSTANT_NODE_STATUS))
            if status != item.inference:
                estimates[name] = replace(
                    item,
                    inference=status,
                    reference_df=None,
                    deciding_df=None,
                    _event_df=item._test_df(),
                    support=_support_of(classification, status, None),
                )
    return estimates


def _msm_estimates(
    data: LongitudinalData,
    msm_fits: Sequence[MSMRegimenFit],
    *,
    engine: str,
    alpha_sig: float,
    inference: InferenceStatus,
    classification: Classification | None = None,
    scope: FloorScope = FloorScope(),
    corrected: bool = True,
    level_plans: Sequence[Plan] = (),
    diagnostic: tuple[
        OutcomeScaler,
        Sequence[Plan],
        Mechanism,
        tuple[float, float],
        tuple[FloatArray, FloatArray] | None,
    ]
    | None = None,
) -> _Reported:
    """One estimate per working-model term per cause, and no contrasts.

    **Not** unscaled.  ``beta`` and its curve come off the projection already on the
    outcome's own scale, because a coefficient vector has no single
    :class:`~cleverly.inference.Scale` to map back with -- the reason
    :meth:`cleverly.targets.TargetContext.finish_unscaled` exists at one time point.
    Putting them through :meth:`OutcomeScaler.unscale_level` here would apply the map
    twice, and on a binary outcome, where the scaler is the identity, would look
    perfectly fine while doing it.

    No contrasts: a working model reports coefficients, and a difference of two of
    them is ``result.contrast()`` rather than a row nobody asked for.

    Parameters
    ----------
    data : LongitudinalData
        Validated time-ordered study data.
    msm_fits : sequence of MSMRegimenFit
        One projection per cause, in the order the causes are reported.
    engine : str
        The estimator used for this draw.
    alpha_sig : float
        Significance level of the reported intervals.
    inference : str
        The inference status every coefficient declares, for the reason
        :func:`_estimates` gives.
    classification : Classification or None, default None
        The fit's classification, as in :func:`_estimates`.
    scope : FloorScope, default FloorScope()
        The fit's floor scope, as in :func:`_estimates`. A coefficient reads
        ``msm_<link>`` when the working model has the measured term count on the design
        (:data:`~cleverly._inference_status.KIND_RANGES`) and the floor study covers its plans,
        terms and weights
        (:meth:`~cleverly.longitudinal._estimand_kinds.FloorScope.read_model`), and no kind
        otherwise. Independently of the coefficient decision, a term whose
        cells clip more than 5% of a node's scored rows, or that meets T2 of
        :func:`_truncation_status` under any bound, reads no kind either.
    diagnostic : tuple or None
        The scaler, plans, mechanism, bounds and optional prefix products for this draw.
    corrected : bool, default True
        Whether the coefficients take the curve with the leverage correction
        (:mod:`cleverly.inference._projection_leverage`).  ``False`` under a cluster jackknife and
        a replicate refit, whose variance holds the leverage already.  Their coefficients keep the
        first-order curve and take what decides them, as every other fit's do.  A cluster count
        that withholds inference switches both off, except on a replicate design, whose variance
        does not read it.

    Returns
    -------
    object
        The coefficient estimates and the cells behind each, with no parameter index: a
        coefficient is indexed by term rather than by regimen, cause and horizon.
    """
    estimates: dict[str, ParameterEstimate] = {}
    contributors: dict[str, tuple[RegimenFit, ...]] = {}
    reference_df = _reference_df(data, inference)
    fit_status = inference
    family, design = scope.family, scope.design
    effective_of: dict[str, EffectiveClusters | None] = {}
    fit_effective = _effective(data)
    follow_bound = cast(float, KIND_RANGES["msm_curve_follower_share"])
    floor_records: dict[str, tuple[int | None, str | None]] = {}
    decides = data.replicates is not None or supplies_inference(fit_status)
    kept: dict[int, Corrected] = {}
    details: list[str] = []
    by_label = {plan.label: plan for plan in level_plans}
    for msm_fit in msm_fits:
        terms = len(msm_fit.model.terms)
        measured_terms = KIND_RANGES[
            "end_msm_terms" if design is None or design.outcome == "end" else "curve_msm_terms"
        ]
        record = msm_fit.corrected if decides else None
        if record is not None and not corrected:
            # One record spans the coefficients of every cause, so a contrast of two reads it.
            if id(record) not in kept:
                own = np.array(record.curve)
                for other in msm_fits:
                    if other.corrected is record:
                        first = other.corrected_from
                        own[:, first : first + len(other.model.terms)] = other.influence_curves
                kept[id(record)] = record.keeping(own, data.replicates)
            record = kept[id(record)]
        outside: tuple[str | None, str | None] = (None, "outside the measured magnitudes")
        kinds = [outside] * terms
        if terms == measured_terms:
            kinds = scope.read_model(f"msm_{msm_fit.model.link}", msm_fit.model, msm_fit.fits, data)
        checked = [
            (i, f)
            for i, f in enumerate(msm_fit.fits)
            if level_plans
            and f.at_risk_levels is None
            and not _observed_course(data, by_label[f.regimen.label], f.horizon)
            and any(data.node_kind(t) == "categorical" for t in range(1, f.horizon + 1))
        ]
        candidates = _msm_event_hits(data, msm_fit, engine)
        if checked or candidates:
            from .._model_scope import _row_support
            from ..msm import link_for

            x = np.asarray(msm_fit.model.design)
            link = link_for(msm_fit.model.link)
            eta = np.einsum("ijp,p->ij", x, msm_fit.projection.beta)
            slope = np.broadcast_to(link.slope(link.inverse(eta)), x.shape[:2])
            groups, loaded, failed = _row_support(x, data.weights, msm_fit.model.weights, slope)
        constant = [constant_last_outcome(data, fit) for fit in msm_fit.fits]
        if terms == measured_terms or any(constant):
            reads = cells_read(msm_fit.model, data)
        # The floor study's cells clipped no row, so a cell past the line that the positivity
        # warning uses is outside it.
        clipped = any(
            LongitudinalResult._max_truncated(fit)[0] > _TRUNCATION_WARN_FRACTION
            for fit in msm_fit.fits
        )
        past_line = (
            _Omission(None, 0.0, float("inf"), float("inf"))
            if clipped
            else _Omission(None, 1.0, 0.0, 0.0)
        )
        admits = [_admits_small(fit) for fit in msm_fit.fits]
        unsolved = _unsolved_terms(msm_fit)
        for column, term in enumerate(msm_fit.model.terms):
            first_order = msm_fit.influence_curves[:, column]
            # Keep the measured floor exclusion independent of the coefficient decision.
            truncated = _truncation_status(
                "influence_curve",
                first_order,
                past_line,
                admits,
                truncation="auto",
                name=term,
                cluster=data.cluster,
            )
            kind, reason = kinds[column] if truncated == "influence_curve" else outside
            effective = fit_effective
            if kind is not None and design is not None and fit_effective is not None:
                # The clusters that follow the plans the coefficient reads. At the end of study
                # they are the count the label compares, as for the plans' own means. On a curve
                # they fall with the events, which the study's draws did too, so there only a
                # share below the study's takes the coefficient off its entry. The degrees of
                # freedom read the deciding units instead.
                arms = tuple(
                    arm
                    for fit, read in zip(msm_fit.fits, reads[:, column], strict=True)
                    if read
                    for arm in _follow_arms(data, (fit,))
                )
                followed = cast(EffectiveClusters, _effective(data, arms))
                if design.outcome == "end":
                    effective = followed
                elif followed.effective < follow_bound * fit_effective.effective:
                    kind, reason = outside
            floor, below, why = estimand_interval_floor(
                family, kind, longitudinal=True, design=design, reason=reason
            )
            inference = unmeasured_estimand_status(
                fit_status,
                effective,
                longitudinal=True,
                floor=floor,
                below=below,
            )
            if any(constant) and np.any(reads[:, column] & constant):
                inference = precedent_status((inference, CONSTANT_NODE_STATUS))
            if checked:
                if failed[column]:
                    details.append(
                        f"{term}. Could not determine which rows this coefficient reads."
                    )
                    inference = precedent_status((inference, CONSTANT_NODE_STATUS))
                else:
                    for cell, fit in checked:
                        rows = loaded[:, cell, column]
                        scale = _level_scale(data, fit, rows)
                        blocks = groups[:, cell]
                        for block in [None, *np.unique(blocks[rows])]:
                            mask = rows if block is None else rows & (blocks == block)
                            hits = _level_details(data, fit, mask, scale)
                            if hits:
                                group = (
                                    "pooled" if block is None else "one separate part of the model"
                                )
                                details.extend(f"{term} ({group}), {hit}" for hit in hits)
                                inference = precedent_status((inference, CONSTANT_NODE_STATUS))
                                if block is None:
                                    break
            events = tuple(
                hit._replace(unresolved=bool(failed[column]))
                for cell, hit in candidates
                if failed[column] or loaded[:, cell, column].any()
            )
            # Composed forward, as every other name here is: a term may contain a
            # bracket, and a cause may contain the separator.
            inside = term if msm_fit.cause is None else f"{term}{CAUSE_INFIX}{msm_fit.cause}"
            name = f"msm_regimen[{inside}]"
            floor_records[name] = (floor, why)
            effective_of[name] = effective
            # Every cell of this cause, because the projection is pooled across them: no
            # coefficient is a statement about one regimen or one horizon alone.
            contributors[name] = tuple(msm_fit.fits)
            position = msm_fit.corrected_from + column
            reading = _Omission(None, None, None, None)
            term_status = (
                precedent_status((inference, SEPARATED_SCORE_STATUS))
                if unsolved[column]
                else inference
            )
            if diagnostic is not None:
                reading = _coefficient_reading(
                    data, first_order, coefficient_omission(data, msm_fit, column, *diagnostic)
                )
                if diagnostic[-1] is None:
                    term_status = _coefficient_status(term_status, first_order, reading, name, data)
            df = None if term_status == TRUNCATED_CUMULATIVE_STATUS else reference_df
            estimate = make_estimate(
                name,
                float(msm_fit.beta[column]),
                first_order if record is None else np.ascontiguousarray(record.curve[:, position]),
                n=data.n,
                positive_count=int(np.count_nonzero(data.weights)),
                cluster=data.cluster,
                scale="level",
                alpha=alpha_sig,
                inference=term_status,
                reference_df=df,
                support=_support_of(
                    classification,
                    term_status if term_status == TRUNCATED_CUMULATIVE_STATUS else inference,
                    df,
                ),
                first_order_curve=first_order if reading.bound_ratio is not None else None,
                omission_centring=data.weights
                if reading.bound_ratio is not None and data.is_weighted and data.cluster is not None
                else None,
                **reading._asdict(),
                outcome_family=family_of(data),
                rule_widened=any(_rule_widened(fit) for fit in msm_fit.fits),
            )
            estimates[name] = (
                estimate
                if record is None
                else replace(estimate, **record.coefficient(position, first_order))
            )
            if events:
                estimates[name] = replace(estimates[name], _event_hits=events)
    estimates = restamp_cluster_reference(
        estimates,
        _cluster_reference(data, contributors=contributors),
        lambda status, df: _support_of(classification, status, df),
        minimum=cluster_interval_floor(family, longitudinal=True),
        floors={name: floor for name, (floor, _) in floor_records.items()},
    )
    # Linearized surveys still need their replicate variance and reference.
    if data.replicates is None:
        estimates = _withhold_visits(estimates, classification)
    shifts = np.concatenate(
        [
            np.zeros(len(msm_fit.model.terms))
            if msm_fit.unseen_shifts is None
            else msm_fit.unseen_shifts
            for msm_fit in msm_fits
        ]
    )
    return _Reported(
        estimates=_judge_unseen(
            data,
            _with_floors(estimates, family, data, floor_records, effective_of),
            UnseenShifts(tuple(estimates), shifts),
            {name: {position: 1.0} for position, name in enumerate(estimates)},
            lambda status: _support_of(classification, status, None),
        ),
        index=None,
        contributors=contributors,
        level_details=tuple(details),
    )


#: Only joint targeting updates both separable hazard factors.
_SEPARABLE_TARGETING = "one_step"


def _needs_outcome_bounds(data: LongitudinalData, bounds: object) -> bool:
    """Whether a recursion requiring a fixed scale lacks that scale."""
    return data.family != "binomial" and bounds is None


def _needs_hazard(method: str, model: object) -> bool:
    """Refuse separable interventions outside the TMLE hazard engine."""
    return method != "tmle" or model != "hazard"


_VarianceRefit = tuple[tuple[int, dict[str, ParameterEstimate] | None, str], str | None]


def _bound_refit_witness(result: LongitudinalResult) -> str | None:
    """Describe the first bounded solve that stopped short in this returned refit."""
    grid = result.data.time_grid

    def horizon(node: int) -> float:
        """The horizon as ``horizons=`` declares it, a grid time on a fit with a grid."""
        return node if grid is None else float(grid[node - 1])

    for draw in result._repeats:
        bounds = draw.replay_recipe.node_bounds
        if not bounds:
            continue
        for fit in draw.fits.values():
            hazard = fit.hazard
            if hazard is None:
                nodes = bounds.get(fit.cause, {})
                for step in fit.steps:
                    solve = step.fluctuation
                    if step.time in nodes and solve is not None and not solve.converged:
                        bound = nodes[step.time]
                        return (
                            f"Regimen {fit.regimen.label!r}, cause {fit.cause!r}, "
                            f"horizon {horizon(fit.horizon)!r}, node {step.time} "
                            f"(grid time {float(bound.time)!r}, outcome bounds {bound.reported!r})."
                        )
            elif not hazard.converged:
                # A joint walk cannot locate the failure in one arm, cause or node.
                applicable = [
                    f"cause {cause!r}, node {time} (grid time {float(bound.time)!r}, "
                    f"bounds {bound.reported!r})"
                    for cause, nodes in bounds.items()
                    for time, bound in nodes.items()
                    if time <= fit.horizon
                ]
                if applicable:
                    labels = tuple(dict.fromkeys(target[0] for target in hazard.targets))
                    horizons = tuple(
                        dict.fromkeys(
                            horizon(target[2]) for target in hazard.targets if len(target) >= 3
                        )
                    )
                    more = (
                        f" Not listed: {len(applicable) - _WARNED_NAMES} more."
                        if len(applicable) > _WARNED_NAMES
                        else ""
                    )
                    return (
                        f"Hazard targeting for regimens {labels!r}, horizons {horizons!r}. "
                        f"Declared hazard bounds by node: {', '.join(applicable[:_WARNED_NAMES])}."
                        f"{more}"
                    )
    return None


def _bound_refit_message(
    matches: list[tuple[int, str]], columns: Sequence[str] | None = None
) -> str:
    """Count tasks once and identify the first in input order."""
    code, detail = matches[0]
    if columns is None:
        route = "cluster jackknife"
        first = f"omitted internal cluster code {code}"
    else:
        route = "positive-scale replicate"
        first = f"used column {columns[code]!r}"
    return (
        f"Targeting did not converge in {len(matches)} returned {route} refit(s) "
        f"with node_bounds. The first {first}. {detail} "
        "Standard errors can be too small. Fit again without node_bounds and compare."
    )


class _SequentialEstimator:
    """The machinery :class:`LTMLE` and :class:`SDR` share.

    Data preparation, plans, the mechanism, the outer split, reporting, the truncation
    replay and the bootstrap.  A subclass names its recursion in :attr:`_estimator` and
    says which targeting settings it holds.  The constructor below takes every shared
    setting.  :class:`LTMLE` adds ``alpha``, ``max_iter`` and ``tol``.
    """

    #: ``"tmle"``, ``"sdr"`` or ``"ipsi"``: the recursion :func:`_run_recursion` runs.
    _estimator: ClassVar[str]
    #: The key of :data:`~cleverly._inference_status.BOUNDARY_NODE_OUT_OF_REACH` a subclass of
    #: :class:`LTMLE` whose curve is not the plain LTMLE curve declares, or ``None``. Every
    #: other estimator is keyed by :attr:`_estimator` (:meth:`_boundary_reach`).
    _boundary_kind: ClassVar[str | None] = None
    #: A subclass that refuses data-dependent policies checks their inputs without fitting.
    _fits_tuned_policies: ClassVar[bool] = True
    #: The survival model, the hazard targeting algorithm, its first step and the isotonic
    #: projection.  Only :class:`LTMLE` takes them, so every other estimator keeps the
    #: iterated-mean recursion and reports its curve unprojected.
    survival_model: str = "iterated_mean"
    targeting: str = "iterative"
    step_size: float = 1e-3
    _check_levels = True
    isotonic: bool = False
    #: The declared node bounds.  Only :class:`LTMLE` takes them.
    node_bounds: Mapping[Any, Any] | None = None
    #: The Deep LTMLE joint learner.  Only :class:`LTMLE` takes it.
    joint_learner: Any = None
    #: Where the joint fit's initial sequential means come from.  Only :class:`LTMLE` takes it.
    joint_initial: str = "network"
    #: The variance of a clustered fit, ``"influence_curve"`` or ``"jackknife"``. Only
    #: :class:`LTMLE` takes it.
    cluster_variance: str = "influence_curve"
    #: The variance of a fit on data with a replicate design, ``"linearized"`` or ``"refit"``
    #: (:mod:`cleverly.inference.replicate`). :class:`LTMLE`, :class:`SDR` and :class:`IPSI`
    #: take it; only :class:`LTMLE` takes ``"refit"``.
    replicate_variance: str = "linearized"
    #: Per regimen and outer fold, the nodes of the plan that the full fit resolved, which a
    #: cluster-jackknife refit reads in place of a fitted policy's ``fit``. Only the private
    #: copy of :meth:`_jackknife` sets it, and it is no setting: no parameter list, support key
    #: or fingerprint reads it.
    _held_policies: tuple[tuple[tuple[Any, ...], ...], ...] | None = None
    #: The memory budget of the J2d guard and the traced-memory limit of a multi-node hazard
    #: path fit, ``None`` for the memory available and the fixed limit.  :class:`LTMLE`,
    #: :class:`SDR` and :class:`IPSI` take it.
    max_memory_bytes: int | None = None

    #: Whether a fixed dose, or a known rule that sets a dose, at a continuous node is a
    #: regimen this estimator fits.  Only a model-based estimator accepts one.
    _allow_set_dose: ClassVar[bool] = False
    #: Whether the fit evaluates a known rule on simulated histories, which gives the rule its
    #: own support kind (:func:`~cleverly._support.regimen_kinds`).
    _simulated_rules: ClassVar[bool] = False
    #: Whether the fit reads a density ratio at a continuous node, which R-b4 of X40 guards.
    _reads_density_ratio: ClassVar[bool] = True
    #: Why ``ratio=None`` resolves to the density route on this estimator whatever the data,
    #: as the result records it; ``None`` where the default can be the classifier.
    _density_only_ratio: ClassVar[str | None] = None
    #: The rule that chose ``ratio`` on a resolved copy; a set ``ratio`` was requested.
    _resolved_reason: str = REQUESTED

    #: The restriction times whose restricted means the fit stores (``restricted_horizons=``).
    #: Only :class:`LTMLE`, :class:`SDR` and the classes built on them take the parameter.
    restricted_horizons: tuple[float, ...] = ()
    #: Whether a fit classifies itself for the support record. A bootstrap replicate sets it off.
    _record_support: bool = True
    #: Whether ``q_bounds`` holds the observed range and no declaration, as a blip projection
    #: hands it to its node fits. Only the summary's cross-fitting advice reads it.
    _q_bounds_observed: bool = False
    #: The rows a study keeps from this fit (``_ReportedRows``); ``None`` keeps every row.
    #: Only the sparse-influence warning reads it, to name a flagged row the result drops.
    _reported_rows: _ReportedRows | None = None
    #: Whether this class runs the memory guard of :func:`_memory_guard.check_fit` (X106 J2d):
    #: ``LTMLE``, ``SDR``, ``IPSI`` and ``SurvivalDRTMLE``.  ``SurvivalCTMLE`` overrides
    #: :meth:`_memory_check` with its own prediction instead (X169-F2), and so do the baselines
    #: (:mod:`._baseline_memory`).
    _retention_guard: ClassVar[bool] = False
    #: Whether this fit runs it.  A bootstrap replicate does not: the call that runs the
    #: replicates counted them before its first learner.
    _check_memory: bool = True
    #: Whether a fit on one split of two to four folds runs
    #: (:func:`~cleverly.learners.crossfit.refuse_few_folds`, X310).  Only a copy that refits a
    #: fit's own split, or a blip projection's inner fit, sets it.
    _exempt_fold_floor: bool = False
    #: One outer split per draw that a refit uses instead of drawing its own (:meth:`refit`).
    _frozen_folds: tuple[Folds, ...] | None = None
    #: On the template of a result, whether the fit ran on splits given to it
    #: (:func:`~cleverly.learners.crossfit.given_splits`).
    _ran_given_folds: bool = False
    #: One seed per draw that a refit uses instead of the seeds of ``random_state``.
    _frozen_seeds: tuple[int, ...] | None = None
    #: The cumulative bound a parent fit resolved ``g_bounds="auto"`` to.  A bootstrap
    #: replicate, a refit and a replay use it instead of resolving at their own effective
    #: size, so a resample with a different Kish size estimates the same parameter.
    _prefix_pair: tuple[FloatArray, FloatArray] | None = None
    _defer_inner_warning = False
    _frozen_g_bounds: tuple[float, float] | None = None
    #: Whether :meth:`fit` keeps :attr:`_frozen_g_bounds`.  Only the copies that
    #: :meth:`refit`, a bootstrap replicate and a blip projection's inner fit run set it, so
    #: ``result.estimator.fit(other_data)`` resolves ``"auto"`` at ``other_data``'s size.
    _keeps_frozen_g_bounds: bool = False
    #: Whether a cross-fitted working-model fit keeps each fold's untargeted first-node
    #: values (:attr:`~cleverly.longitudinal.msm.MSMRegimenFit.fold_first`), which
    #: :class:`~cleverly.longitudinal.BlipProjection` regresses further back.
    _fold_first: bool = False

    def __init__(
        self,
        regimens: Any,
        *,
        reference: str | None = None,
        horizons: Sequence[int] | None = None,
        msm: MSM | None = None,
        outcome_learner: Learner | None = None,
        pseudo_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        censoring_learner: Learner | None = None,
        competing_learner: Learner | None = None,
        n_folds: int = 10,
        learner_folds: int = 5,
        g_bounds: CumulativeGBounds = "auto",
        q_bounds: tuple[float, float] | None = None,
        alpha_sig: float = 0.05,
        simultaneous: bool = True,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        n_bootstrap: int = 0,
        bootstrap_resampling: Resampling = "auto",
        bootstrap_interval: BootstrapInterval = "percentile",
        density_bins: int | None = None,
        ratio: str | None = None,
        ratio_trim: float | None = None,
        hazard_pooling: str = "node",
        repeats: int = 1,
        variance: str = "influence_curve",
        keep_learners: bool = False,
        **refused: Any,
    ) -> None:
        self.keep_learners = check_keep_learners(keep_learners)
        _validate_learner(outcome_learner, "outcome_learner")
        _validate_learner(pseudo_learner, "pseudo_learner")
        _validate_learner(treatment_learner, "treatment_learner")
        _validate_learner(censoring_learner, "censoring_learner")
        _validate_learner(competing_learner, "competing_learner")
        self.regimens = regimens
        self.reference = reference
        self.horizons = horizons
        self.msm = msm
        self.outcome_learner = outcome_learner
        self.pseudo_learner = pseudo_learner
        self.treatment_learner = treatment_learner
        self.censoring_learner = censoring_learner
        self.competing_learner = competing_learner
        self.n_folds = n_folds
        self.learner_folds = learner_folds
        self.g_bounds = g_bounds
        self.q_bounds = q_bounds
        self.alpha_sig = alpha_sig
        self.simultaneous = simultaneous
        self.n_multiplier = n_multiplier
        self.multiplier_kind = multiplier_kind
        self.band_scale = band_scale
        self.band_reference = band_reference
        check_band_reference(band_reference)
        self.random_state = random_state
        self.run_id = run_id
        self.n_jobs = n_jobs
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        self.n_bootstrap = n_bootstrap
        self.bootstrap_resampling = bootstrap_resampling
        self.bootstrap_interval = bootstrap_interval
        self.density_bins = density_bins
        self.ratio = ratio
        self.ratio_trim = ratio_trim
        self.hazard_pooling = hazard_pooling
        self.repeats = repeats
        self.variance = variance
        refuse_unsupported(refused, where=type(self).__name__)
        self._validate_settings()

    def _validate_settings(self) -> None:
        """Refuse settings that would otherwise produce a report meaning something else.

        ``alpha_sig`` is the one worth spelling out: on :class:`LTMLE` it and ``alpha`` are
        a hair apart in name and nowhere near in meaning, so a value that belongs to one and
        is passed as the other has to be refused rather than believed.
        """
        # Stricter than ``TMLE``, which takes the whole of (0, 1), and deliberately: the
        # half this refuses is empty of anything a caller means and is exactly where the
        # shrink lives, so refusing it turns the one swap that has no other symptom into
        # a message.  An interval covering less than half the time is not one either.
        if not 0.0 < self.alpha_sig < 0.5:
            raise ValueError(
                f"alpha_sig must lie in (0, 0.5); got {self.alpha_sig}. It is the "
                "significance level of the reported intervals; alpha= is the "
                "probability bound of the targeting, and defaults to 'auto'"
            )
        check_band_draws(self.n_multiplier, self.alpha_sig, draws="n_multiplier", level="alpha_sig")
        self._validate_targeting()
        if self.n_folds < 1:
            raise ValueError(f"n_folds must be at least 1; got {self.n_folds}")
        if self.n_bootstrap and self.n_bootstrap < 2:
            raise ValueError(f"n_bootstrap must be 0 or at least 2; got {self.n_bootstrap}")
        check_rule_bootstrap(getattr(self, "stopping", "relative"), self.n_bootstrap)
        if (
            isinstance(self.repeats, bool)
            or not isinstance(self.repeats, (int, np.integer))
            or self.repeats < 1
        ):
            raise ValueError(
                f"repeats must be an integer of at least 1; got {self.repeats!r}. It is how "
                "many independent draws of the cross-fitting split the fit combines by their "
                "median."
            )
        if self.repeats > 1 and self.n_folds <= 1:
            raise MethodConfigurationError(
                "repeats above 1 needs n_folds of 2 or more. One fold fits every nuisance on "
                "every row, so there is no split to draw again. Set n_folds to 2 or more, or "
                "set repeats=1.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.repeats > 1 and self.n_bootstrap:
            raise MethodConfigurationError(
                "n_bootstrap is not combined with repeats above 1. No registered study "
                "measures a bootstrap of the median over fold draws, and each replicate would "
                "refit R complete draws.",
                reason=RefusalReason.INFERENCE_GAP,
                alternative=(
                    "Fit with repeats=1 for the bootstrap, or with n_bootstrap=0 for the "
                    "split-adjusted median interval."
                ),
            )
        if self.bootstrap_resampling not in ("auto", "iid", "cluster"):
            raise ValueError("resampling must be 'auto', 'iid', or 'cluster'")
        if self.bootstrap_interval not in ("percentile", "bca"):
            raise ValueError(
                f"bootstrap_interval must be 'percentile' or 'bca'; got {self.bootstrap_interval!r}"
            )
        if self.bootstrap_interval != "percentile" and not self.n_bootstrap:
            raise ValueError(
                f"bootstrap_interval={self.bootstrap_interval!r} names an interval of the "
                "full-refit bootstrap, and n_bootstrap=0 runs none. Pass n_bootstrap= too, "
                "such as n_bootstrap=199"
            )
        check_ratio(self.ratio)
        refuse_classifier_settings(self.ratio, self.density_bins, self.treatment_learner)
        check_ratio_trim(self.ratio_trim)
        check_hazard_pooling(self.hazard_pooling)
        if self.density_bins is not None and self.density_bins < 3:
            raise ValueError(f"density_bins must be at least 3; got {self.density_bins}")
        if self.msm is not None and not isinstance(self.msm, MSM):
            raise TypeError(
                f"msm= must be a cleverly.msm.MSM; got {type(self.msm).__name__}. A "
                "working model over regimens is declared with the same class a working "
                "model over arms is, and its design is handed "
                "(regimen_label, horizon, baseline_frame)"
            )
        refuse_hazard_settings(
            survival_model=self.survival_model,
            targeting=self.targeting,
            step_size=self.step_size,
            isotonic=self.isotonic,
            msm=self.msm is not None,
            step_bound=getattr(self, "step_bound", None),
        )
        if self.cluster_variance not in CLUSTER_VARIANCES:
            raise ValueError(
                f"cluster_variance must be one of {list(CLUSTER_VARIANCES)}; got "
                f"{self.cluster_variance!r}"
            )
        if self.replicate_variance not in REPLICATE_VARIANCES:
            raise ValueError(
                f"replicate_variance must be one of {list(REPLICATE_VARIANCES)}; got "
                f"{self.replicate_variance!r}"
            )
        # Before the policy-weighted refusals: two variances for one interval is the first
        # thing wrong with that request. The replicate rows own the settings a refit route
        # shares with them, so they run first (X2, plan 1.1 "Order").
        refusal = self._replicate_configuration_refusal() or self._jackknife_configuration_refusal(
            self._refit_route()
        )
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        self._validate_variance()
        if self.msm is not None and self.reference is not None:
            raise ValueError(
                "msm= and reference= cannot be combined. reference= names the regimen "
                "every contrast is taken against, and a working model reports "
                "coefficients rather than contrasts; which regimen is the baseline is "
                "decided by the design you gave msm=, and an intercept is whatever that "
                "design makes it. A difference of two coefficients comes from "
                "result.contrast()."
            )

    def _refit_route(self) -> RefitRoute | None:
        """The refit variance this configuration asks for, which the route checks speak for.

        ``"jackknife"`` under ``cluster_variance="jackknife"``, ``"refit"`` under
        ``replicate_variance="refit"``, and ``None`` otherwise.
        """
        if self.cluster_variance == "jackknife":
            return "jackknife"
        if self.replicate_variance == "refit":
            return "refit"
        return None

    def _refuse_refit_splits(self, draws: Sequence[tuple[Folds, int | None]]) -> None:
        """Refuse the realized splits that no refit variance covers, before any fitting step.

        The configuration checks read ``repeats`` and ``n_folds``. Splits given to ``refit``
        replace both: several are repeats that ``repeats=`` does not count, and one can
        cross-fit an estimator that declares ``n_folds=1``. Both refit variances read one split,
        and the replicate refit reads an in-sample fit alone.

        Parameters
        ----------
        draws : sequence of tuple of Folds and int or None
            Every realized split and its seed.

        Raises
        ------
        CapabilityError
            If a refit variance would read several splits, or a replicate refit a cross-fitted one.
        """
        route = self._refit_route()
        if route is None:
            return
        if len(draws) > 1:
            raise CapabilityError.from_refusal(
                replace(jackknife_learner_refusal(REPEATED_SPLIT, route), alternative=ONE_SPLIT)
            )
        if route == "refit" and not draws[0][0].is_single:
            raise CapabilityError.from_refusal(
                replace(CROSS_FIT_REFIT_REFUSAL, alternative=REFIT_SPLIT_ALTERNATIVE)
            )

    def _replicate_configuration_refusal(self, replicates: bool = False) -> Refusal | None:
        """The refusals a replicate design or its refit meets at construction, before the route.

        A second refit variance, ``n_bootstrap``, ``variance="policy_weighted"``, a refit on
        an engine other than LTMLE, and a cross-fitted refit each own a row of the replicate
        refusal table, checked in that order before the route checks, so the route's own
        two-variance check is not reached under ``"refit"``. With ``replicates`` (the
        preflight, on data with a replicate design) the linearized route meets the same rows,
        except the two refit rows.

        Parameters
        ----------
        replicates : bool, default=False
            Whether the data declare a replicate design; at construction they are unknown.

        Returns
        -------
        Refusal or None
            The refusal, or ``None``.
        """
        refit = self.replicate_variance == "refit"
        if not (refit or replicates):
            return None
        if self.cluster_variance == "jackknife":
            return jackknife_beside_replicates()
        if self.n_bootstrap:
            return REPLICATE_BOOTSTRAP_REFUSAL
        if self.variance == "policy_weighted":
            return REPLICATE_POLICY_WEIGHTED_REFUSAL
        if refit and getattr(self, "_support_engine", (self._estimator,))[0] != "tmle":
            # The engine refusal does not depend on any setting, so it comes before the
            # cross-fit row: setting n_folds=1 would only meet it next.
            return self._jackknife_configuration_refusal("refit")
        if refit and self.n_folds > 1:
            return CROSS_FIT_REFIT_REFUSAL
        return None

    def _jackknife_configuration_refusal(self, route: RefitRoute | None) -> Refusal | None:
        """The R5 refusal a refit variance meets in the configuration alone.

        Both routes read the same construction checks, each text naming its own keyword. The
        jackknife route also reads its two-variance check; under ``"refit"`` the replicate
        rows (:meth:`_replicate_configuration_refusal`) own those settings.

        Parameters
        ----------
        route : {"jackknife", "refit"} or None
            The refit variance asked for (:meth:`_refit_route`).

        Returns
        -------
        Refusal or None
            The refusal, or ``None`` without a refit variance and for a configuration the
            refit covers.
        """
        if route is None:
            return None
        engine = getattr(self, "_support_engine", (self._estimator,))[0]
        if engine != "tmle":
            names = {"sdr": SDR_JACKKNIFE_CONSTRUCTION, "ipsi": IPSI_JACKKNIFE_CONSTRUCTION}
            return jackknife_learner_refusal(names.get(engine, f"the {engine} construction"), route)
        if self.repeats != 1:
            return jackknife_learner_refusal(REPEATED_SPLIT, route)
        if route == "refit":
            return None
        if self.variance != "influence_curve" or self.n_bootstrap:
            other = "n_bootstrap" if self.n_bootstrap else f"variance={self.variance!r}"
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                f"cluster_variance='jackknife' and {other} both replace the influence-curve "
                "variance, so the fit would report two variances for one interval.",
                alternative=(
                    "Choose one variance: the default variance= and n_bootstrap=0, or "
                    "cluster_variance='influence_curve'."
                ),
            )
        return None

    def _jackknife_data_refusal(
        self, data: LongitudinalData, learned: object, route: RefitRoute | None = None
    ) -> Refusal | None:
        """The R5 refusal a refit variance meets on ``data``, before any learner.

        Parameters
        ----------
        data : LongitudinalData
            The prepared data.
        learned : object
            The learned regimen, or ``None``.
        route : {"jackknife", "refit"} or None, default=None
            The refit variance asked for (:meth:`_refit_route`).

        Returns
        -------
        Refusal or None
            The refusal, or ``None`` when the refit covers the fit.
        """
        if route is None:
            return None
        if route == "jackknife" and data.cluster is None:
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                "cluster_variance='jackknife' leaves out one cluster at a time, and the data "
                "declare no clusters.",
                alternative="Pass id= to the fit, or use the default cluster variance.",
            )
        if route == "refit" and data.replicates is None:
            return REFIT_WITHOUT_REPLICATES_REFUSAL
        if self.joint_learner is not None:
            refusal = jackknife_learner_refusal("the Deep LTMLE joint learner's network", route)
            if route == "jackknife":
                return replace(
                    refusal,
                    alternative=(
                        "Use the default cluster variance (cluster_variance='influence_curve')."
                    ),
                )
            return refusal
        if learned is not None:
            return jackknife_learner_refusal(
                "a learned regimen, which every refit would learn again", route
            )
        if data.has_continuous_node:
            return jackknife_learner_refusal(
                "a continuous treatment node, whose density-ratio nuisance is not a GLM", route
            )
        known = set(_known_factors(data))
        decisions = [
            data.decision_name(time)
            for time in range(1, data.n_times + 1)
            if not data.is_held_node(time)
        ]
        roles: list[tuple[str, Any]] = [("outcome", self.outcome_learner)]
        pseudo = getattr(self, "pseudo_learner", None)
        if pseudo is not None:
            # Every node before the horizon fits the pseudo learner (_pseudo_learner).
            roles.append(("pseudo-outcome", pseudo))
        if any(name not in known for name in decisions):
            roles.append(("treatment", self.treatment_learner))
        if data.censoring_names and any(name not in known for name in data.censoring_names):
            roles.append(("censoring", self.censoring_learner))
        if data.is_competing:
            roles.append(("competing", self.competing_learner))
        for role, learner in roles:
            if not jackknife_learner(learner):
                name = "the default library" if learner is None else type(learner).__name__
                return jackknife_learner_refusal(f"the {role} learner {name}", route)
        return None

    @carries_threads
    def _replicate_refit(
        self,
        data: LongitudinalData,
        estimates: dict[str, ParameterEstimate],
        draw: tuple[Folds, int | None],
        classification: Classification | None,
        fits: Mapping[str, RegimenFit] | None = None,
        columns: dict[str, ParameterEstimate] | None = None,
    ) -> dict[str, ParameterEstimate]:
        """The estimates with the refitted replicate variance (``replicate_variance="refit"``).

        Refits the whole estimator once per replicate weight column, on every unit under that
        column's weights (:meth:`LongitudinalData.with_replicate_weights
        <cleverly.longitudinal.LongitudinalData.with_replicate_weights>`), on the full fit's
        split and seed. A refit that raises is recorded with its error, never ignored, and a
        :class:`~cleverly.exceptions.DataWarning` names the columns whose refit failed. No
        replicate is dropped, and no df floor applies: the longitudinal jackknife ships, and
        only the point TMLE's measured family refusal sets one (X2, plan 1.1).

        Parameters
        ----------
        data : LongitudinalData
            The prepared data of the full fit, with ``replicates``.
        estimates : dict of str to ParameterEstimate
            The full fit's estimates.
        draw : tuple of Folds and int or None
            The full fit's split and seed.
        classification : Classification or None
            The fit's support classification.
        fits : Mapping of str to RegimenFit or None, default=None
            The full fit's regimen fits, whose node followers each refit must weight.
        columns : dict or None
            Extra columns to retain only in the joint covariance calculation.

        Returns
        -------
        dict of str to ParameterEstimate
            :func:`~cleverly.inference.replicate.refit_estimates` of the refits.
        """
        rw = data.replicates
        assert rw is not None
        folds, seed = draw
        refitter = copy.copy(self)
        refitter.keep_learners = False
        refitter._check_levels = False
        refitter.replicate_variance = "linearized"
        refitter._exempt_fold_floor = True  # one split of a fit that passed the floor
        refitter.simultaneous = False
        refitter.n_jobs = 1

        # Each node's followers in the full fit.  A replicate that gives none of them weight
        # leaves that node's regression with no data under the regimen, and the GLM would
        # extrapolate to the regimen arm and return a finite value: that refit fails instead.
        followers = [
            (label, step.time, step.trained_on)
            for label, fit in (fits or {}).items()
            for step in fit.steps
        ]

        def one(r: int) -> _VarianceRefit:
            mass = rw.multipliers[:, r] * data.weights
            for label, time, rows in followers:
                if rows.any() and not np.any(mass[rows] > 0):
                    return (
                        r,
                        None,
                        f"no follower of {label!r} has replicate weight at node {time}",
                    ), None
            try:
                with _suppressed(), not_kept("replicate refit"), variance_refit():
                    result = refitter.refit(
                        data.with_replicate_weights(r),
                        frozen_folds=(folds,),
                        frozen_seeds=(seed,),
                    )
            except KeepingError:
                raise  # a defect in cleverly, never a failed refit
            except Exception as error:  # recorded on the estimate, never ignored
                return (r, None, f"{type(error).__name__}: {str(error)[:80]}"), None
            witness = _bound_refit_witness(result) if rw.rscales[r] > 0 else None
            return (r, dict(result.estimates), ""), witness

        tasks = map_parallel(one, list(range(rw.n_replicates)), n_jobs=self.n_jobs)
        refits = [refit for refit, _ in tasks]

        def stamp(items: dict[str, ParameterEstimate]) -> dict[str, ParameterEstimate]:
            return refit_estimates(
                items,
                refits,
                rw,
                support_of=lambda name, status, df: _support_of(
                    classification, cast(InferenceStatus, status), df, name=name
                ),
                floor=None,
                weights=np.asarray(data.weights, dtype=float),
                psu_floor=DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
            )

        out = stamp(estimates if not columns else estimates | columns)
        if columns:
            # A withheld parameter itself keeps the linearized variance.
            out.update(stamp({key: estimates[key] for key in columns}))
        failed = sorted(
            {
                code
                for item in out.values()
                if item.replicate is not None
                for code in item.replicate.failed_replicates
            }
        )
        if failed:
            _warn(
                "replicate_variance='refit': the refit under replicate column(s) "
                f"{[rw.columns[code] for code in failed]} raised or withheld an estimate, so the "
                "estimates that read it withhold their interval (status "
                "'replicate_refit_plugin'). result[name].replicate.failures says what happened.",
                DataWarning,
                stacklevel=3,
            )
        matches = [(refit[0], detail) for refit, detail in tasks if detail is not None]
        if matches:
            _warn(_bound_refit_message(matches, rw.columns), DataWarning, stacklevel=3)
        return out

    def _replicate_data_refusal(self, data: LongitudinalData) -> Refusal | None:
        """The refusals a replicate design meets on ``data``, before any learner.

        Parameters
        ----------
        data : LongitudinalData
            The prepared data.

        Returns
        -------
        Refusal or None
            The redirection of a sequential baseline, which is no TMLE estimator, or a
            replicate row of :meth:`_replicate_configuration_refusal`; ``None`` without a
            replicate design.
        """
        if data.replicates is None:
            return None
        if refusal := _baseline_replicate_refusal(data, self._estimator, type(self).__name__):
            return refusal
        return self._replicate_configuration_refusal(replicates=True)

    @carries_threads
    def _jackknife(
        self,
        data: LongitudinalData,
        estimates: dict[str, ParameterEstimate],
        draw: tuple[Folds, int | None],
        classification: Classification | None,
        plans: Sequence[Plan],
    ) -> dict[str, ParameterEstimate]:
        """The estimates with the delete-one-cluster jackknife variance.

        Refits once per positive-mass cluster with that cluster's units removed, on the
        drawn split less those units and with the same seed, so no split is redrawn. A refit
        that raises is recorded with its error, never ignored, and a
        :class:`~cleverly.exceptions.DataWarning` names the clusters whose refit failed.

        Each refit keeps the policy that a :class:`~cleverly.interventions.FittedPolicy`
        returned on each fold of the full fit, and evaluates it on the kept rows. The target is
        the average over folds at those policies, so a refit that fitted another policy would
        estimate another target.

        Parameters
        ----------
        data : LongitudinalData
            The prepared data of the full fit.
        estimates : dict of str to ParameterEstimate
            The full fit's estimates.
        draw : tuple of Folds and int or None
            The full fit's split and seed.
        classification : Classification or None
            The fit's support classification, read for an estimate a failed refit withholds.
        plans : sequence of Plan
            The full fit's resolved plans, in the order of the regimens.

        Returns
        -------
        dict of str to ParameterEstimate
            :func:`~cleverly.inference.cluster_jackknife.jackknife_estimates` of the refits.
        """
        assert data.cluster is not None
        weights = data.weights if data.is_weighted else None
        codes = positive_mass_clusters(data.cluster, weights)
        if codes.size < 2 or not any(reads_refits(item) for item in estimates.values()):
            return estimates
        folds, seed = draw
        refitter = copy.copy(self)
        refitter.keep_learners = False
        refitter._check_levels = False
        refitter.cluster_variance = "influence_curve"
        # The nodes alone: a plan's arrays have the full fit's rows.
        refitter._held_policies = tuple(
            tuple(cast(DynamicRegimen, part.regimen).plan for part in plan.fold_plans)
            for plan in plans
        )
        refitter.n_jobs = 1
        cluster = data.cluster

        def one(code: int) -> _VarianceRefit:
            keep = leave_one_cluster_out(cluster, code)
            try:
                with _suppressed(), not_kept("cluster jackknife refit"), variance_refit():
                    result = refitter.refit(
                        data.subset(keep),
                        frozen_folds=(refit_folds(folds, keep),),
                        frozen_seeds=(seed,),
                    )
            except KeepingError:
                raise  # a defect in cleverly, never a failed refit
            except Exception as error:  # recorded on the estimate, never ignored
                return (code, None, f"{type(error).__name__}: {str(error)[:80]}"), None
            witness = _bound_refit_witness(result)
            return (code, dict(result.estimates), ""), witness

        tasks = map_parallel(one, [int(code) for code in codes], n_jobs=self.n_jobs)
        out = jackknife_estimates(
            estimates,
            [refit for refit, _ in tasks],
            support_of=lambda name, status: _support_of(
                classification, cast(InferenceStatus, status), None, name=name
            ),
        )
        failed = sorted(
            {
                code
                for item in out.values()
                if item.jackknife is not None
                for code in item.jackknife.failed_refits
            }
        )
        if failed:
            _warn(
                f"cluster_variance='jackknife': the refit without cluster(s) {failed} raised "
                "or withheld an estimate, so the estimates that read it withhold their "
                "interval (status 'jackknife_refit_plugin'). result[name].jackknife.failures "
                "says what happened.",
                DataWarning,
                stacklevel=3,
            )
        matches = [(refit[0], detail) for refit, detail in tasks if detail is not None]
        if matches:
            _warn(_bound_refit_message(matches), DataWarning, stacklevel=3)
        return out

    def _validate_variance(self) -> None:
        """Refuse an unknown ``variance=`` and each setting the policy-weighted variance refuses."""
        if self.variance not in ("influence_curve", "policy_weighted"):
            raise ValueError(
                "variance must be 'influence_curve' or 'policy_weighted'; got "
                f"{self.variance!r}. It names the variance of the reported intervals"
            )
        if self.variance == "influence_curve":
            return
        for name in self._policy_variance_setting_conflicts():
            raise CapabilityError.from_refusal(POLICY_VARIANCE_REFUSALS[name])

    def _policy_variance_setting_conflicts(self) -> tuple[str, ...]:
        """The names of :data:`POLICY_VARIANCE_REFUSALS` that this estimator's settings hit."""
        refused = (
            ("msm", self.msm is not None),
            ("repeats", self.repeats != 1),
            ("n_folds", self.n_folds != 1),
            ("simultaneous", bool(self.simultaneous)),
            ("n_bootstrap", bool(self.n_bootstrap)),
            ("ratio_trim", self.ratio_trim is not None),
            ("survival", self.survival_model != "iterated_mean"),
        )
        return tuple(name for name, applies in refused if applies)

    def _refuse_policy_variance(
        self,
        data: LongitudinalData,
        *,
        learned: bool,
        separable: bool,
        tuned: bool,
    ) -> None:
        """Refuse a design the policy-weighted variance does not cover, before any learner.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        learned : bool
            Whether the fit holds a learned regimen.
        separable : bool
            Whether the fit holds a separable-effects regimen.
        tuned : bool
            Whether a plan has a data-tuned cap.
        """
        if self.variance != "policy_weighted":
            return
        conflicts = _policy_variance_design_conflicts(
            data, learned=learned, separable=separable, tuned=tuned
        )
        for name in conflicts:
            raise CapabilityError.from_refusal(POLICY_VARIANCE_REFUSALS[name])

    def _validate_targeting(self) -> None:
        """Refuse an invalid targeting setting.  A recursion without a fluctuation has none."""

    def _resolve_tilts(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> tuple[Plan, ...]:
        """The plans this estimator fits, given their odds tilt nodes.

        A targeted fit translates a plan whose every tilt node has a declared treatment
        mechanism into a known stochastic policy: :math:`q_t` is then a fixed function of
        the history (Kennedy 2019, Section 3.3), so the plan is an F1 policy plan.  A tilt
        node with an estimated mechanism is refused, and so is a node whose declaration is
        read in the sample when weighting requires estimating its tilted mechanism.
        With fold-specific policies, every training plan uses the same declared tilt
        density as the parent, evaluated on the full panel of the current fit.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Returns
        -------
        tuple of Plan
            The plans, with each tilt node read as a known policy.

        Raises
        ------
        CapabilityError
            When a tilt node's treatment mechanism is estimated.
        """
        out = []
        for plan in plans:
            if not plan.has_tilt:
                out.append(plan)
                continue
            nodes = [time for time in range(1, data.n_times + 1) if plan.is_tilt_node(time)]
            declared = {time: divided_treatment_at(data, time) for time in nodes}
            if any(values is None for values in declared.values()):
                raise CapabilityError.from_refusal(LTMLE_TILT_REFUSAL)
            propensity = {time: _filled_matrix(values) for time, values in declared.items()}
            resolved = plan.with_tilts(propensity)
            if plan.fold_plans:
                out.append(resolved._with_fold_tilts(data, nodes))
            else:
                out.append(replace(resolved, node_factors=()))
        return tuple(out)

    def _targeting(self) -> dict[str, Any]:
        """The fluctuation settings the recursion and the replay recipe take."""
        return {
            "alpha": None,
            "max_iter": None,
            "tol": None,
            "stopping": "relative",
            "step_bound": None,
            "step_search": True,
            "iterate": "last",
            "node_bounds": None,
        }

    def _normalization(self) -> str | None:
        """The IPW normalization, ``None`` on every other estimator."""
        return None

    def _refuse_separable(self, data: LongitudinalData, learned: object) -> None:
        """Refuse a fit with a ``Separable`` regimen that the factor engine does not cover.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        learned : object
            The learned regimen, ``None`` when the fit declares none.

        Raises
        ------
        CapabilityError
            On an estimator, a targeting algorithm or an option the separable engine does
            not implement.
        """

        def refuse(text: str, alternative: str, *, reason: RefusalReason) -> None:
            raise CapabilityError(text, reason=reason, roadmap="X91", alternative=alternative)

        gap = RefusalReason.IMPLEMENTATION_GAP
        if _needs_hazard(self._estimator, getattr(self, "survival_model", None)):
            raise CapabilityError.from_refusal(SEPARABLE_ENGINE_REFUSAL)
        if getattr(self, "targeting", None) != _SEPARABLE_TARGETING:
            refuse(
                "a Separable regimen targets the two hazard factors at every horizon at "
                "once, in the separable engine behind targeting='one_step'; the per-horizon "
                "algorithm restarts at each horizon and does not target the factors apart.",
                "Set targeting='one_step'.",
                reason=RefusalReason.API_REDIRECTION,
            )
        if learned is not None or self.msm is not None:
            raise CapabilityError.from_refusal(SEPARABLE_COMBINATION_REFUSAL)
        refusal = separable_data_refusal(data)
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        settings = (
            (getattr(self, "node_bounds", None) is not None, "node_bounds="),
            (getattr(self, "stopping", "relative") != "relative", "stopping="),
            (getattr(self, "iterate", "last") != "last", "iterate='best'"),
            (bool(self.n_bootstrap), "n_bootstrap="),
        )
        for declared, name in settings:
            if declared:
                refuse(
                    f"{name} is not built for a fit with a Separable regimen: the factor-wise "
                    "targeting has no form of it yet.",
                    f"Fit without {name}.",
                    reason=gap,
                )

    def _refuse_unweighted_tilt(self, data: LongitudinalData) -> None:
        """Refuse a tilt classifier whose fit would drop its weights, before any learner.

        Under ``mechanism_law="sample"`` beside weights, a declared node's classifier is
        fitted with weights ``w`` over the declared probability, and without them it returns
        the declaration itself, so the fit would divide by its square.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.

        Raises
        ------
        MethodConfigurationError
            For a treatment or censoring learner, or a member of its library, whose fit
            takes no ``sample_weight``, at a node that needs it.
        """
        nodes = range(1, data.n_times + 1)
        roles = []
        if any(
            not data.is_held_node(time) and tilted_treatment_at(data, time) is not None
            for time in nodes
        ):
            roles.append(self.treatment_learner)
        if data.censoring_names and any(
            tilted_censoring_at(data, time) is not None for time in nodes
        ):
            roles.append(
                self.treatment_learner if self.censoring_learner is None else self.censoring_learner
            )
        for learner in roles:
            if learner is None:
                # The default library and the GLM default both take weights.
                continue
            member = _unweighted_member(
                resolve_learner(learner, task="classification", n_folds=self.learner_folds)
            )
            if member is not None:
                raise MethodConfigurationError.from_refusal(unweighted_tilt_refusal(member))

    def _curve_columns(self, data: LongitudinalData) -> tuple[_Columns, _Columns]:
        """The columns that the node hazards and the censoring nodes of a hazard fit read.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.

        Returns
        -------
        tuple
            :func:`~cleverly._design_width.node_columns` of the learner of each. Infinite for a
            joint network, whose heads share one fit.
        """
        if self.joint_learner is not None:
            return math.inf, math.inf
        censoring = (
            self.treatment_learner if self.censoring_learner is None else self.censoring_learner
        )
        pooled = self.hazard_pooling == "pooled"
        return (
            node_columns(self.outcome_learner, data, pooled=pooled),
            node_columns(censoring, data, pooled=pooled),
        )

    def _refuse_prepared(self, data: LongitudinalData) -> None:
        """Refuse a prepared panel this estimator cannot fit, before any regimen is resolved.

        :meth:`fit` calls it once the columns are read and any eliminated cause applied, so
        an estimator's own design refusals come before the shared ones.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        """

    def _refuse_design(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> None:
        """Refuse a design this estimator cannot fit, before any learner runs.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans, with their tilt nodes read.
        """
        if self.joint_learner is not None:
            refuse_joint_plans(plans)

    def _recursion(
        self,
        data: LongitudinalData,
        plans: Sequence[Plan],
        mechanism: Mechanism,
        **settings: Any,
    ) -> tuple[dict[str, RegimenFit], tuple[MSMRegimenFit, ...]]:
        """One draw's backward recursion over every reported cell: :func:`_run_recursion`.

        The Riesz engine's longitudinal adapter replaces it with its own targeting of the same
        untargeted recursion (:mod:`cleverly.riesz.longitudinal`).

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : sequence of Plan
            The resolved plans.
        mechanism : Mechanism
            The draw's fitted mechanism.
        **settings : Any
            The keyword arguments of :func:`_run_recursion`.

        Returns
        -------
        tuple of dict and tuple
            The fits by key, and the working-model fits.
        """
        return _run_recursion(data, plans, mechanism, **settings)

    def _fit_mechanism(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        *,
        treatment_learner: Learner,
        censoring_learner: Learner,
        competing_learner: Learner | None = None,
        folds: Folds,
        supplied: SuppliedFactors | None = None,
    ) -> Mechanism:
        """Fit the out-of-fold treatment and censoring mechanism.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        treatment_learner : Learner
            The treatment mechanism learner.
        censoring_learner : Learner
            The censoring mechanism learner.
        competing_learner : Learner or None
            The learner of an eliminated competing event; ``None`` uses the censoring learner.
        folds : Folds
            The realized outer split.
        supplied : SuppliedFactors or None
            Factors the joint learner's heads supply, which fit no learner.

        Returns
        -------
        Mechanism
            The fitted mechanism.
        """
        return fit_mechanism(
            data,
            plans,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            folds=folds,
            n_jobs=self.n_jobs,
            density_bins=self.density_bins,
            ratio=self._route,
            hazard_pooling=self.hazard_pooling,
            shifted_ratios=self.variance == "policy_weighted",
            supplied=supplied,
            arm_retention=self._truncation_mode() != "off",
        )

    def _parametric(
        self,
        outcome_learner: Learner,
        pseudo_learner: Learner,
        mechanism: Mechanism,
        horizons: Sequence[int],
        plans: Sequence[Plan],
    ) -> bool:
        """Whether every regression the estimator reads is a GLM.

        A targeted fit's status does not read it, so the base answer is ``True``.

        Parameters
        ----------
        outcome_learner : Learner
            The resolved outcome learner.
        pseudo_learner : Learner
            The resolved pseudo-outcome learner.
        mechanism : Mechanism
            The fitted mechanism.
        horizons : sequence of int
            The reported horizons.
        plans : sequence of Plan
            The resolved plans.

        Returns
        -------
        bool
            ``True`` here.
        """
        return True

    #: Whether a fit regresses a pseudo-outcome before the horizon at all.
    _regresses_pseudo: ClassVar[bool] = True

    def _refuse_classifier_outcome(self, data: LongitudinalData) -> None:
        """Refuse, before any learner, a classifier as the regression of a non-binary outcome.

        The last node regresses the outcome itself with ``outcome_learner``.  On an outcome
        that is not binomial that is a conditional mean, and a classifier's ``predict`` returns
        a class label, one per distinct outcome value: scikit-learn's classifiers fail on the
        scaled outcome, and one that takes float labels (CatBoost's) fits a step function
        without a word.  The parametric g-formula reads the same learner as its outcome model.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.

        Raises
        ------
        CapabilityError
            When ``outcome_learner`` only classifies and the outcome family is not binomial.
        """
        refuse_classifier_outcome(self.outcome_learner, data.family)

    def _refuse_classifier_pseudo(self, data: LongitudinalData) -> None:
        """Refuse, before any learner, a classifier left to regress the pseudo-outcomes.

        With ``pseudo_learner=None`` every node before the horizon regresses its pseudo-outcome
        with ``outcome_learner``.  That target is a predicted probability, not a label, so a
        classifier there (a scikit-learn classifier, or a :class:`SuperLearner` declared
        ``task="classification"``) can only fail inside scikit-learn, naming neither argument.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.

        Raises
        ------
        MethodConfigurationError
            When the pseudo regression would fall back to a classifier ``outcome_learner``.
        """
        learner = self.outcome_learner
        if (
            not self._regresses_pseudo
            or self.pseudo_learner is not None
            or getattr(self, "joint_learner", None) is not None
            or learner is None
            or not only_classifies(learner)
            or not self._fits_pseudo_regression(data)
            # A pseudo-outcome is regressed at every node before the last one reported.
            or max(self._horizons(data)) < 2
        ):
            return
        raise MethodConfigurationError(
            f"outcome_learner {type(learner).__name__} is a classifier, and with "
            "pseudo_learner=None it would also regress the pseudo-outcome of every node "
            "before the last, a predicted probability in [0, 1] rather than a 0/1 label. "
            "Pass a regressor as pseudo_learner=, such as LinearRegression() or "
            "SuperLearner(task='regression'), or a regression learner as outcome_learner=."
        )

    def _fits_pseudo_regression(self, data: LongitudinalData) -> bool:
        """Whether a fit of ``data`` regresses a pseudo-outcome before the horizon.

        The predicate :func:`~cleverly.longitudinal.hazard.refuse_hazard_design` reads (H6): a
        ``survival_model="hazard"`` fit of a design without covariates measured after baseline
        regresses only the event indicator at each node, so it fits no pseudo regression and
        refuses an explicit ``pseudo_learner``. Every other fit regresses one.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.

        Returns
        -------
        bool
            Whether the pseudo learner is fitted.
        """
        if getattr(self, "survival_model", None) != "hazard":
            return True
        from .hazard_backward import later_covariates

        return bool(later_covariates(data))

    def _pseudo_learner(self, seed: int | None) -> Learner:
        """The learner of every node before the horizon, resolved at ``seed``."""
        return resolve_learner(
            self.pseudo_learner,
            task="regression",
            n_folds=self.learner_folds,
            random_state=seed,
            fallback=self.outcome_learner,
        )

    def _check_grid_names(
        self,
        prepared: LongitudinalData,
        regimens: Sequence[RegimenSpec],
        labels: Sequence[str],
        separable: Sequence[SeparablePlan] = (),
    ) -> None:
        """Check the final labels before resolving plans or fitting a policy."""
        names = [*labels, *(plan.label for plan in separable)]
        _check_parameter_names((name, f"regimen {i} ({name!r})") for i, name in enumerate(names, 1))
        _check_parameter_names(
            (cause, f"cause {i} ({cause!r})") for i, cause in enumerate(prepared.cause_labels, 1)
        )
        if not self.restricted_horizons:
            return
        # A fold-average reference has its final name at the same declared position.
        reference = self._reference(regimens)
        ref = next(label for plan, label in zip(regimens, labels, strict=True) if plan is reference)
        # Every restriction and cause has the same level and difference labels. One
        # RMST node therefore witnesses every possible overlap of these two sets.
        levels = set(names)
        for name in names:
            pair = f"{name} vs {ref}"
            if name != ref and pair in levels:
                node, _ = restriction(
                    self.restricted_horizons[0], prepared.n_times, prepared.time_grid, "RMST"
                )
                key = parameter_name("rmst_regimen", arm=_index(pair, None, node, True))
                _check_parameter_names(
                    ((key, f"level {pair!r}"), (key, f"difference {name!r} against {ref!r}"))
                )

    def _preflight_policies(self, prepared: LongitudinalData) -> None:
        """Run the declared-dose and plan checks of :meth:`fit` on ``prepared``, fitting nothing.

        The band-rank placebo of :func:`cleverly.validation.refute` calls this on each placebo
        panel before any refit, so a placebo history that a policy cannot meet stops the call
        before the first learner. The checks are those :meth:`fit` runs in the same order:
        :func:`preflight_declared_doses`, then the resolution of every plan, which runs each
        policy's support, partition, monotonicity, collapse, tie and atom-image checks. A
        tuned cap is fitted on the outer split the refit would draw. For a fold-average
        target, validation weight and report names are checked before resolution.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.

        Raises
        ------
        DataError
            If a declaration contradicts ``prepared``.
        CapabilityError
            If a policy has no density ratio on ``prepared``.
        """
        regimens = resolve_regimens(
            self.regimens,
            prepared.n_decisions,
            held_nodes=prepared.n_times if prepared.treatment_held else None,
        )
        preflight_declared_doses(
            prepared,
            regimens,
            ratio=self.ratio_route(prepared).route,
            density_bins=self.density_bins,
            undeclared_atoms=self._reads_density_ratio,
        )
        if declares_data_dependent(regimens):
            folds = self._draws(prepared)[0][0]
            fold_average, labels = _check_tuned_declarations(regimens, prepared, folds)
            if fold_average:
                folds._check_validation_mass(prepared.weights)
            _check_report_names(regimens, labels)
            self._check_grid_names(prepared, regimens, labels)
            if isinstance(self, LTMLE) and self._fits_tuned_policies:
                refusal = _tuned_tilt_refusal(regimens, prepared)
                if refusal is not None:
                    raise CapabilityError.from_refusal(refusal)
            resolve_tuned_plans(regimens, prepared, folds)
        else:
            self._check_grid_names(prepared, regimens, [plan.label for plan in regimens])
            resolve_plans(regimens, prepared, allow_set_dose=self._allow_set_dose)

    def _memory_check(
        self, prepared: LongitudinalData, *, resolved: tuple[Plan, ...] | None = None, **counts: Any
    ) -> _MemoryPrediction | None:
        """The memory guard's check of the whole call, before any learner (X106 J2d).

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        resolved : tuple of Plan or None
            The resolved plans, or ``None`` when a fitted tuner sets them; the baselines read them.
        **counts : Any
            The keyword arguments of :func:`_memory_guard.fit_counts` after ``data``.

        Returns
        -------
        Prediction or SelectionPrediction or None
            The prediction the call was admitted with, or ``None`` for a class the guard does
            not check.

        Raises
        ------
        LongitudinalMemoryError
            When the prediction exceeds the budget.
        """
        if not self._retention_guard:
            return None
        return _memory_guard.check_fit(self, prepared, resolved=resolved, **counts)

    def _preflight_followers(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        horizons: Sequence[int],
        folds: Folds,
    ) -> None:
        """Refuse a regimen, horizon or training fold with no follower, before any learner.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        horizons : sequence of int
            The reported horizons.
        folds : Folds
            The realized outer split.
        """
        preflight_terminal_outcomes(data, plans, horizons, folds)

    def _gformula_settings(self, data: LongitudinalData) -> GFormulaSettings | None:
        """The simulation settings of a parametric g-formula fit, ``None`` on every other."""
        return None

    def _simulated_parametric(self, parametric: bool, fits: Mapping[str, RegimenFit]) -> bool:
        """Whether the status may report an interval, once the recursion has run.

        Parameters
        ----------
        parametric : bool
            The value :meth:`_parametric` gave before the recursion.
        fits : mapping of str to RegimenFit
            The fits of the recursion.

        Returns
        -------
        bool
            ``parametric`` here.
        """
        return parametric

    def _finish(
        self,
        result: LongitudinalResult,
        reported: _Reported,
        fits: Mapping[str, RegimenFit],
    ) -> LongitudinalResult:
        """Add what only this estimator reports to a built result.

        Parameters
        ----------
        result : LongitudinalResult
            The result before any bootstrap.
        reported : _Reported
            The names, estimates and contributing fits.
        fits : mapping of str to RegimenFit
            The fits of the recursion.

        Returns
        -------
        LongitudinalResult
            The result, unchanged here.
        """
        return result

    @staticmethod
    def profile_phases() -> AbstractContextManager[PhaseProfile]:
        """Collect wall-clock timings of a fit's phases, for a benchmark or a profile.

        .. code-block:: python

            with LTMLE.profile_phases() as profile:
                estimator.fit(data)
            print(profile.summary())

        A diagnostic, not part of a result: the shares depend on the box, the learner
        library and the node count, so recording one on a fitted object would invite it
        being compared across runs that are not comparable.  The phases are
        ``mechanism_fit``, ``mask_construction``, ``pseudo_outcome``,
        ``outcome_learner_fit``, ``clever_covariate``, ``fluctuation``,
        ``influence_curve`` and ``inference``.

        Off unless this is entered, and cheap when off -- see
        :mod:`cleverly.utils.phases`.  It is a static method because it installs a
        thread-global collector rather than instrumenting one estimator.
        """
        return profile_phases()

    @fits_a_copy
    @records_fit
    @keeps_learners
    @carries_threads
    @cost_checked()
    def fit(
        self,
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None = None,
        treatment: str | Sequence[str] | None = None,
        baseline: Sequence[str] | None = None,
        time_varying: Sequence[Sequence[str]] | None = None,
        censoring: Sequence[str] | None = None,
        id: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        family: str = "auto",
        continuous_treatment: Sequence[str] | Mapping[str, DeclaredSupport | None] = (),
        treatment_probabilities: Any = None,
        censoring_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        dose_atoms: Mapping[str, Sequence[float]] | None = None,
        eliminate: Sequence[str] = (),
        **refused: Any,
    ) -> LongitudinalResult:
        """Fit on a wide dataframe, or on an already-built :class:`LongitudinalData`.

        ``weights=`` names a column of observation weights, read exactly as
        :meth:`cleverly.TMLE.fit` reads them: the estimand becomes the declared parameter
        in the tilted population ``dP_w = w dP / E[w]``, every node's nuisance is fitted by
        weighted loss, every node's score equation is weighted, and the reported curve is
        ``(w / E[w]) D*(P_w)``.  See :mod:`cleverly.data.weighting`.

        ``id=`` names a cluster column, and the variance is then cluster robust.  A fit
        with fewer clusters with positive weight mass than its interval floor
        (:data:`~cleverly._inference_status.CLUSTER_INTERVAL_FLOORS` for ``LTMLE`` in sample
        and cross-fitted, else
        :data:`~cleverly._inference_status.DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS`) shows
        an interval with a caution about the cluster count. From that count up to
        :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` it reports Student t
        intervals with ``J - 2`` degrees of freedom, in sample and cross-fitted.
        The point estimate stands.  The inference reference, section *Clusters*, gives
        the reason.  Under cross-fitting the outer split is drawn whole-cluster and the
        Super Learner folds inside each regression are grouped on the same labels.

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            One wide frame, a row per unit and a column per node, or a container that
            has already read the columns.  A container takes none of the column
            keywords below.
        outcome : str, sequence of str, mapping, Repeated, or None
            One column for an end-of-study outcome, one column per node for a survival
            outcome, a mapping of cause to one column per node for competing risks, or a
            :class:`~cleverly.longitudinal.Repeated` of one non-absorbing outcome per node,
            as for :meth:`LongitudinalData.from_frame`.
        treatment : str, sequence of str, or None
            The treatment column of each node, in time order.  Its length declares ``T``.
            One column name declares one baseline decision held over every node, as for
            :meth:`LongitudinalData.from_frame`.
        baseline : sequence of str or None
            The covariates measured before any treatment.
        time_varying : sequence of sequence of str or None
            One list of covariate columns per node, measured before that node's
            treatment.  ``None`` means that there are none.
        censoring : sequence of str or None
            One column per node, ``1`` where the unit is still under observation after
            that node.  ``None`` means that nobody was censored.
        id : str or None
            A cluster column, read as described above.
        weights : str or None
            A column of observation weights, read as described above. Each binned
            treatment density uses positive-weight rows at risk before the decision.
            Folds share the grid and predictions retain the original row order.
        weights_type : str
            How to read ``weights``, as for :meth:`LongitudinalData.from_frame`.
        weights_estimated : bool
            Declare that the weights came out of a fitted model.  It changes no number.
        family : {"auto", "binomial", "gaussian"}
            The outcome family.  ``"auto"`` infers it from the outcome.
        continuous_treatment : sequence of str or mapping
            The treatment columns that hold a continuous dose, as for
            :meth:`LongitudinalData.from_frame`.  Each such node takes a modified treatment
            policy.  The mapping form ``{name: Support(lower, upper) or None}`` also
            declares each dose's conditional support, which the fit checks before any
            learner.
        treatment_probabilities : array-like, mapping, or None
            The known treatment mechanism of a sequentially randomized design, as for
            :meth:`LongitudinalData.from_frame`.  A declared node fits no treatment learner,
            and its factor is the declared probability of the arm each row is assigned.
            With every factor known, the remainder is zero and the curve is
            ``D*(Q_inf, g0)`` for any outcome learner (van der Laan and Gruber 2012).  The
            fit refuses, before any learner, a declared cumulative probability that
            ``g_bounds`` would move.  Beside a container the array forms are attached with
            :meth:`LongitudinalData.with_known_mechanisms`.
        censoring_probabilities : array-like, mapping, or None
            The known retention probabilities, as for
            :meth:`LongitudinalData.from_frame`.  A declared node fits no censoring learner.
            Beside non-constant ``weights`` either declaration needs ``mechanism_law``,
            unless its every value is 0 or 1.
        mechanism_law : {"target", "sample"} or None
            How the declarations are read beside non-constant ``weights``, where they are
            required, since a weighted fit divides by the treatment and retention
            probabilities of the weight-tilted population.  ``"target"``: the declared
            probabilities hold in that population (randomization before sampling, or
            weights that read the baseline covariates only), and the fit divides by them as
            above.  ``"sample"``: they hold in the rows as drawn and the weights may read the
            treatment or later data.  At each declared node the fit then divides by the
            declaration times a classification of the node by ``treatment_learner`` or
            ``censoring_learner``, fitted on the rows at risk with weights ``w`` over the
            declared probability of what each row did, normalised over the levels.  Such a
            node counts as estimated: the interval needs the outcome regressions and those
            classifiers consistent at a product rate, an odds tilt at the node is refused
            here (``IPSI`` fits it), and the classifiers must take ``sample_weight``.  See
            :mod:`cleverly.data.known_mechanism`.
        dose_atoms : mapping of str to sequence of float, or None
            The declared atoms of each continuous dose, as for
            :meth:`LongitudinalData.from_frame`: the doses with a recorded point mass.
        eliminate : sequence of str
            The competing causes to prevent, by label.  The fit then reports the risk of
            each remaining cause had the named causes been prevented, and fits a factor for
            the prevented causes beside the censoring factor
            (:meth:`LongitudinalData.eliminating`).  It applies to a container too.
        **refused : Any
            A point-treatment keyword.  Each one raises :class:`CapabilityError` with the
            reason that a longitudinal fit does not support it.

        Returns
        -------
        LongitudinalResult
            The regimen estimates, their contrasts or working-model coefficients, and
            the fits behind them.
        """
        refuse_unsupported(refused, where=f"{type(self).__name__}.fit")
        state = self._preflight(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
            treatment_probabilities=treatment_probabilities,
            censoring_probabilities=censoring_probabilities,
            mechanism_law=mechanism_law,
            dose_atoms=dose_atoms,
            eliminate=eliminate,
        )
        # ``ratio=None`` resolved in the preflight; the resolved copy fits, so the result it
        # keeps reads the same route on a refit.
        with continued_by(state.estimator):
            return state.estimator._fit_preflighted(state)

    def _fit_preflighted(self, state: _Preflight) -> LongitudinalResult:
        """:meth:`fit` after :meth:`_preflight`, by the estimator whose ``ratio`` it resolved."""
        prepared, learned, separable = state.prepared, state.learned, state.separable
        regimens, reference, plans = state.regimens, state.reference, state.plans
        tuned_folds, draws, policy_available = (
            state.tuned_folds,
            state.draws,
            state.policy_available,
        )
        multiplier_seed, scaler, bounds = state.multiplier_seed, state.scaler, state.bounds
        resolved_bounds, declared_bounds = state.resolved_bounds, state.declared_bounds
        horizons = state.horizons
        assert plans is not None
        # A bootstrap replicate carries its fit's label and never classifies.  The key reads
        # the realized draws, so a repeated fit matches no row of a single-draw study.
        tilt_measures = regimen_tilt_measures(regimens, prepared)
        classification = (
            classify_longitudinal_fit(
                self,
                prepared,
                source=f"{type(self).__name__}.fit",
                outcome_kind=outcome_kind(prepared),
                outer_folds=min(folds.n_folds for folds, _ in draws),
                repeats=len(draws),
                known_factors=_known_factors(prepared),
                known_nodes=_known_nodes(prepared),
                has_msm=self.msm is not None,
                regimen_kinds=(
                    regimen_kinds(plans, simulated_rules=self._simulated_rules)
                    | ({"separable"} if separable else set())
                ),
                # A fitted-only regimen tunes no cap: the key reads each kind apart.
                tuned_cap=any(plan.tuning for plan in plans),
                tuned_atoms=any(tuning.atoms for plan in plans for tuning in plan.tuning),
                fitted_policy=declares_fitted(
                    node for regimen in regimens for node in getattr(regimen, "plan", ())
                ),
                # Every plan of one fit shares its first cause (``resolve_separable``).
                separable_first=separable[0].first + 1 if separable else None,
                tilt_ratio=tilt_measures[0],
                rr_delta=tilt_measures[1],
                plans=plans,
            )
            if self._record_support
            else None
        )
        # One projection per cause -- a cause is a different estimand, not a further column
        # of the design -- over a grid whose cells cross the regimens with the horizons.
        # Evaluated here because the design is a closure and the driver takes arrays.  It
        # reads the plans' labels and the horizons only, so one evaluation serves every draw.
        model = (
            None if self.msm is None else evaluate_regimen_msm(self.msm, prepared, plans, horizons)
        )
        repeated = len(draws) > 1
        # A tuned plan holds the maps of its split's folds (the classifier route stacks the
        # map at each fold's tuner), so each further draw resolves its own (X75 part (g)).
        # Under ``keep_learners=True`` each draw's tuners and fits file into the draw's frame;
        # at the default every handle is ``None``.
        handles: list[DrawHandle | None] = [state.first_draw]
        draw_plans = [plans]
        for folds, _ in draws[1:]:
            if tuned_folds is None:
                handles.append(None)
                draw_plans.append(plans)
                continue
            with keeping_draw(folds, self) as handle:
                draw_plans.append(
                    self._resolve_tilts(prepared, resolve_tuned_plans(regimens, prepared, folds))
                )
            handles.append(handle)
        outcomes = []
        # Only a fit that records its support reads the width of its regressions, and only one
        # that evaluates them on the rows that fitted them has any to read.
        widths = (
            WidthLog(prepared, plans, transformed=self._estimator == "sdr")
            if classification is not None and draws[0][0].is_single
            else None
        )
        for index, (folds, seed) in enumerate(draws):
            with _draw_frame(handles[index], folds, self) as kept, logging_widths(widths):
                outcome = self._fit_draw(
                    prepared,
                    draw_plans[index],
                    folds,
                    seed,
                    # At one draw the learners keep ``random_state``, unchanged.  Each draw of
                    # a repeated fit hands its own seed to every learner, so a Super
                    # Learner's inner folds redraw with the outer split.
                    learner_seed=seed if repeated else self.random_state,
                    scaler=scaler,
                    bounds=bounds,
                    horizons=horizons,
                    model=model,
                    reference=reference,
                    classification=classification,
                    node_bounds=resolved_bounds,
                    separable=separable,
                    boundary_reach=self._boundary_reach(
                        prepared,
                        plans,
                        repeated=repeated,
                        learned=learned is not None,
                        separable=bool(separable),
                    ),
                )
            if kept is not None:
                outcome = outcome._replace(
                    draw=replace(outcome.draw, fitted_learners=kept.learners)
                )
            outcomes.append(outcome)
        repeats = tuple(outcome.draw for outcome in outcomes)
        parameter_index = outcomes[0].parameter_index
        plans = outcomes[0].plans
        status = outcomes[0].status
        unprojected = outcomes[0].unprojected
        moves = repeats[0].isotonic_moves
        # Before every reader of the classification: an unsolved node makes the fit
        # experimental (X182-F10).
        classification, repeats, unprojected = _with_score_verdict(
            classification,
            self._estimator,
            prepared,
            scaler,
            model,
            repeats,
            unprojected,
            policy=self.variance == "policy_weighted" and model is None,
            contributors=[
                _label_reads(
                    outcome.reported.contributors,
                    outcome.draw.fits.values(),
                    model=model is not None,
                    isotonic=self.isotonic,
                )
                for outcome in outcomes
            ],
        )

        if self._estimator not in ("gcomp", "parametric_gformula"):
            # A g-computation estimate divides by no mechanism, so a bound moves none of it.
            self._warn_on_truncation([repeat.fits for repeat in repeats])
        # Not a bound but the data: a g-computation estimate extrapolates for those units too.
        g_bounds_spec: Literal["auto"] | tuple[float, float] = (
            "auto" if self.g_bounds == "auto" else bounds
        )
        self._warn_on_at_risk_positivity(
            repeats,
            at_risk_threshold(at_risk_lower(bounds, g_bounds_spec), prepared.effective_n),
            prepared,
            bool(prepared.eliminated),
        )

        hazard_width, censoring_width = (
            self._curve_columns(prepared)
            if self.survival_model == "hazard"
            else ("unread", "unread")
        )
        config = LongitudinalConfig(
            family=prepared.family,
            n_times=prepared.n_times,
            outcome_names=(
                prepared.event_names or prepared.repeated_names or (prepared.outcome_name,)
            ),
            outcome_kind=outcome_kind(prepared),
            horizons=horizons,
            causes=prepared.cause_labels,
            regimens=regimens,
            reference=reference.label,
            separable=separable,
            n_folds=repeats[0].folds.n_folds,
            g_bounds=bounds,
            g_bounds_spec=g_bounds_spec,
            q_bounds=self.q_bounds,
            alpha_sig=self.alpha_sig,
            random_state=self.random_state,
            # From the matrix ``resolve_plans`` already built, so this is the assignment
            # the fit ran on rather than a second evaluation of the rules.  The dense
            # codes and not the raw labels: the codes are what every fit actually divides
            # and regresses on, and the levels they index are folded into
            # ``data_fingerprint`` -- so two plans that differ in the arm they assign
            # differ here, and two datasets whose labels differ differ there, without
            # ``repr()``-ing one string per unit per node per regimen to say so.  That
            # also keeps the digest stable across numpy versions, which disagree on
            # ``repr(numpy.str_(...))``.
            plan_fingerprints=tuple((plan.label, _plan_fingerprint(plan)) for plan in plans),
            policy_point_mass_nodes=tuple(
                (plan.label, plan.point_mass_nodes) for plan in plans if plan.point_mass_nodes
            ),
            held_treatment=prepared.treatment_names[0] if prepared.treatment_held else None,
            panel=None if prepared.panel is None else prepared.panel.describe(),
            time_grid=prepared.time_grid,
            known_factors=_known_factors(prepared),
            support_key=None if classification is None else classification.key,
            estimator=self._estimator,
            normalization=self._normalization(),
            ratio_route=(
                self._route_record()
                if any(
                    prepared.node_kind(time) in ("continuous", "mixed")
                    for time in range(1, prepared.n_decisions + 1)
                )
                else None
            ),
            msm_terms=None if model is None else model.terms,
            msm_link=None if model is None else str(model.link),
            # The evaluated arrays rather than the design, for the reason the plans are
            # fingerprinted from their resolved matrix: a closure has no stable digest,
            # and what the fit used is what it was handed.
            msm_fingerprint=(
                None if model is None else fingerprint_array(model.design, model.weights)
            ),
            repeats=len(repeats),
            multiplier_seed=multiplier_seed,
            survival_model=self.survival_model,
            targeting=self.targeting,
            step_size=float(self.step_size),
            isotonic=self.isotonic,
            node_bounds=declared_bounds,
            variance=self.variance,
            hazard_columns=hazard_width,
            censoring_columns=censoring_width,
        )
        rw = prepared.replicates
        if rw is not None and self.replicate_variance == "linearized":
            # Each draw's estimates read the replicate variance before the median, so the
            # median over splits reads each split's own, and the band reads the stamped
            # curves (X2).
            def stamp(items: Mapping[str, ParameterEstimate]) -> dict[str, ParameterEstimate]:
                stamped = replicate_estimates(
                    items,
                    rw,
                    support_of=lambda name, status, df: _support_of(
                        classification, cast(InferenceStatus, status), df, name=name
                    ),
                    weights=np.asarray(prepared.weights, dtype=float),
                    psu_floor=DEFAULT_LONGITUDINAL_INTERVAL_CLUSTERS,
                )

                return _withhold_visits(stamped, classification)

            repeats = tuple(
                replace(repeat, estimates=stamp(repeat.estimates)) for repeat in repeats
            )
            if unprojected is not None:
                unprojected = stamp(unprojected)
        # Each parameter takes the precedent of its draws' statuses before the median, so
        # a parameter that withholds inference in any draw withholds it in the report.  The
        # stored draws keep their own statuses.
        estimates = (
            repeats[0].estimates
            if not repeated
            else median_estimates(with_precedent_status([r.estimates for r in repeats]))
        )
        if rw is not None and self.replicate_variance == "refit":
            estimates = self._replicate_refit(
                prepared,
                dict(estimates),
                draws[0],
                classification,
                repeats[0].fits,
                outcomes[0].reported.refit_columns,
            )
        # After the replicate variance, so no warning reads a status the PSU groups gave the
        # cluster rule (X2).
        _warn_parameter_statuses(
            estimates,
            repeats[0].replay_recipe.boundary_reach,
            data=prepared,
            fits=[fit for repeat in repeats for fit in repeat.fits.values()],
            level_details=[item for outcome in outcomes for item in outcome.reported.level_details],
        )
        if self.cluster_variance == "jackknife" and prepared.cluster is not None:
            columns = outcomes[0].reported.refit_columns or {}
            withheld = {key: estimates[key] for key in columns}
            estimates = self._jackknife(
                prepared, dict(estimates) | columns, draws[0], classification, plans
            )
            estimates.update(withheld)
        if self._estimator in _SPARSE_HISTORY_ENGINES:
            # The arm leverage correction is not derived for a sequential fluctuation, so a
            # sparse history is labelled, not corrected.
            estimates = sparse_history_labels(
                estimates,
                [outcome.reported.contributors for outcome in outcomes],
                classification,
            )
        if declares_fitted(node for plan in plans for node in getattr(plan.regimen, "plan", ())):
            # The one draw too: a truncation replay starts from the draw's own labels.
            read = pooled_reads(outcomes[0].reported.contributors, repeats[0].fits.values(), moves)
            estimates = policy_tie_labels(estimates, read, plans, prepared)
            if unprojected is not None:
                # The band is built from these records, and its limits are pooled as the levels.
                unprojected = policy_tie_labels(unprojected, read, plans, prepared)
            drawn = policy_tie_labels(repeats[0].estimates, read, plans, prepared)
            repeats = (replace(repeats[0], estimates=drawn),)
        # After the last step that stamps a label, and before the bands combine the labels.
        row = None if classification is None else classification.row
        targets: dict[str, Target] = {}
        if row is not None and row.targets is not None:
            targets = reported_targets(estimates, parameter_index, plans, config, prepared)
            estimates = _checked_targets(estimates, targets)
            repeats = tuple(
                replace(repeat, estimates=_checked_targets(repeat.estimates, targets))
                for repeat in repeats
            )
            if unprojected is not None:
                unprojected = _checked_targets(unprojected, targets)
        fit_widths = None
        if widths is not None:
            fit_widths = _FitWidths(
                widths.widths,
                outcomes[0].reported.contributors,
                targets=targets,
                descriptors=fit_descriptors(plans, config.separable, prepared)
                if row is not None and row.id == "G14.three_arm"
                else {},
                row=None if row is None else row.id,
                refits=(rw is not None and self.replicate_variance == "refit")
                or (self.cluster_variance == "jackknife" and prepared.cluster is not None),
                advice=longitudinal_advice(
                    self._estimator,
                    needs_bounds=prepared.family != "binomial"
                    and (self.q_bounds is None or self._q_bounds_observed),
                ),
            )
            estimates = fit_widths.label(estimates)
            repeats = tuple(
                replace(repeat, estimates=fit_widths.label(repeat.estimates)) for repeat in repeats
            )
            if unprojected is not None:
                unprojected = fit_widths.label(unprojected)
        if row is not None and _WITHOUT_BOUNDARY_NODES.issuperset(row.evidence):
            estimates = _boundary_node_labels(estimates)
            repeats = tuple(
                replace(repeat, estimates=_boundary_node_labels(repeat.estimates))
                for repeat in repeats
            )
            if unprojected is not None:
                unprojected = _boundary_node_labels(unprojected)
        # The sparse-history label and the replicate and jackknife variances reach the report
        # alone, so no draw keeps a label the report lost.
        repeats = tuple(_following_report(repeat, estimates) for repeat in repeats)
        if self._estimator in _RANGE_CAUSE and parameter_index is not None:
            # Without a working model every draw files each name under the same
            # (regimen, cause, horizon) index, so draw 0's index gives each level's horizon.
            ranges = {
                name: _level_range(prepared, scaler, self.q_bounds, parameter_index[name][2])
                for name in estimates
            }
            _warn_parameter_space(estimates, ranges, estimator=self._estimator)
        with phase("inference"):
            if any(estimate.jackknife is not None for estimate in estimates.values()):
                # The multiplier draws read the influence curves, which do not carry the
                # jackknife variance, so no band matches the pointwise intervals.
                bands = None
            elif (
                moves
                and unprojected is not None
                and rw is not None
                and (self.replicate_variance == "refit")
            ):
                # The refit covariance holds the reported (projected) levels only, so no
                # band is built at the unprojected ones (X2).
                bands = None
            elif repeated and self.isotonic:
                # Each draw projects its levels, and the median of non-decreasing curves is
                # non-decreasing.  The limits of a median band have no projection rule: the
                # rule of Westling et al. (2020, Theorem 1 (iv)) is for one estimator, and
                # no source combines it with the median of Chernozhukov et al. (2018).
                bands = None
            elif moves and unprojected is not None:
                # The band is built at the unprojected levels, and each curve's limits are
                # then projected (Westling et al. 2020, Theorem 1 (iv)).  The critical value
                # reads the influence curves only, so it is the same either way.  An estimate
                # that the report withholds stays out: a level can be withheld once pooled
                # with a horizon with a constant level or an unseen treatment history.
                bands = _project_bands(
                    self._bands(
                        {
                            name: item
                            for name, item in unprojected.items()
                            if estimates[name].supplies_inference or not item.supplies_inference
                        },
                        prepared,
                        status,
                        classification=classification,
                        targets=targets,
                    ),
                    parameter_index,
                )
            else:
                bands = self._bands(
                    estimates, prepared, status, repeats, multiplier_seed, classification, targets
                )
        result = LongitudinalResult(
            estimates=estimates,
            data=prepared,
            config=config,
            scaler=scaler,
            provenance=self._provenance(prepared, [repeat.folds for repeat in repeats]),
            simultaneous=bands,
            parameter_index=parameter_index,
            msm=model,
            fitted_method=self._estimator,
            _repeats=repeats,
            estimator=self._frozen_template(bounds),
        )
        if self._prefix_pair is not None:
            from .blip import _node_status

            incoming = _node_status(result)
            estimates = _finish_inner(estimates, prepared)
            updated = replace(repeats[0], estimates=_finish_inner(repeats[0].estimates, prepared))
            result = replace(result, estimates=estimates, _repeats=(updated,))
            object.__setattr__(result, "_node_inference", incoming)
            if not self._defer_inner_warning:
                _warn_parameter_statuses(
                    {
                        name: item
                        for name, item in estimates.items()
                        if item.inference == TRUNCATED_CUMULATIVE_STATUS
                    }
                )
        centring = _longitudinal_centring_warning(result)
        if centring is not None:
            _warn(centring, UserWarning, stacklevel=3)
        first = outcomes[0]
        if (
            not repeated
            and self._estimator in ("tmle", "sdr")
            and not (self.n_bootstrap and self.bootstrap_interval == "bca")
            and prepared.cluster is None
            and model is None
        ):
            # A Wald fit of an estimate read from few rows: the variance estimate is noisy
            # and the skew moves the coverage (``cleverly.inference.sparse``). A percentile
            # bootstrap keeps the skew shortfall and its first interval is still the Wald one,
            # so it warns too, with advice for the BCa interval.
            warn_sparse_influence(
                influence_report(
                    {name: e for name, e in estimates.items() if e.supplies_inference},
                    alpha=self.alpha_sig,
                ),
                cross_fitted=not repeats[0].folds.is_single,
                bootstrap_measured=not first.hazard and not self.isotonic,
                percentile_bootstrap=bool(self.n_bootstrap),
                policy_variance=self.variance == "policy_weighted",
                policy_available=policy_available and self._estimator in ("tmle", "sdr"),
                unreported=_unreported_readers(
                    self._reported_rows, estimates, parameter_index, prepared
                ),
            )
        result = self._finish(result, first.reported, repeats[0].fits)
        if self.n_bootstrap:
            result = self._attach_bootstrap(
                result,
                prepared,
                repeats[0].folds,
                plans,
                model=model,
                hazard=first.hazard,
                contributors=first.reported.contributors,
                learners=first.learners,
                g_bounds=bounds,
                classification=classification,
                status=status,
                widths=fit_widths,
            )
        result = self._with_restricted(result)
        record_fit(classification, result, source=f"{type(self).__name__}.fit")
        return result

    def _preflight(
        self,
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None,
        treatment: str | Sequence[str] | None,
        baseline: Sequence[str] | None,
        time_varying: Sequence[Sequence[str]] | None,
        censoring: Sequence[str] | None,
        id: str | None,
        weights: str | None,
        weights_type: str,
        weights_estimated: bool,
        family: str,
        continuous_treatment: Sequence[str] | Mapping[str, DeclaredSupport | None],
        treatment_probabilities: Any,
        censoring_probabilities: Any,
        mechanism_law: MechanismLaw | None,
        dose_atoms: Mapping[str, Sequence[float]] | None,
        eliminate: Sequence[str],
        preview: bool = False,
    ) -> _Preflight:
        """Every check :meth:`fit` runs before its first learner, and what they resolve.

        The fit checks report names before resolving data-dependent plans. The preview
        draws the split but leaves resolution and checks that need the fitted plans to
        the fit. It runs its remaining design checks before checking report names.

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            As :meth:`fit`.
        outcome : str, sequence of str, mapping, Repeated, or None
            As :meth:`fit`.
        treatment : str, sequence of str, or None
            As :meth:`fit`.
        baseline : sequence of str or None
            As :meth:`fit`.
        time_varying : sequence of sequence of str or None
            As :meth:`fit`.
        censoring : sequence of str or None
            As :meth:`fit`.
        id : str or None
            As :meth:`fit`.
        weights : str or None
            As :meth:`fit`.
        weights_type : str
            As :meth:`fit`.
        weights_estimated : bool
            As :meth:`fit`.
        family : {"auto", "binomial", "gaussian"}
            As :meth:`fit`.
        continuous_treatment : sequence of str or mapping
            As :meth:`fit`.
        treatment_probabilities : array-like, mapping, or None
            As :meth:`fit`.
        censoring_probabilities : array-like, mapping, or None
            As :meth:`fit`.
        mechanism_law : {"target", "sample"} or None
            As :meth:`fit`.
        dose_atoms : mapping of str to sequence of float, or None
            As :meth:`fit`.
        eliminate : sequence of str
            As :meth:`fit`.
        preview : bool
            Stop before a tuned cap's fit, as described above.

        Returns
        -------
        _Preflight
            The prepared data, the plans and draws, and the settings the fit reads.
        """
        # A learned regimen (X11 (b)) refuses every setting it does not support before the
        # data are read, so that its refusals come before those of the data or the design.
        if self.joint_learner is not None:
            # Again at the fit: an attribute set after construction skips `__init__`.
            if type(self) is not LTMLE:
                raise joint_learner_refusal(type(self).__name__, subclass=True)
            _validate_joint_learner(
                self.joint_learner,
                self.outcome_learner,
                self.pseudo_learner,
                self.joint_initial,
                self.n_folds,
            )
            refuse_joint_settings(self)
        elif self.joint_initial != "network":
            _validate_joint_learner(None, None, None, self.joint_initial)
        learned = learned_regimen_in(self.regimens)
        if learned is not None:
            refuse_learned_regimen_settings(self)
        if self.msm is not None:
            # Checked again here, before any learner, because ``MSM`` checks its design and
            # weight declarations only when it is declared, and a modified model can carry
            # one this version refuses.
            refuse_msm_functions(self.msm)
        # The raw ``regimens=``, before ``_prepare`` and any learner: an inline callable
        # carries no declaration, and a modified regimen can carry one this version
        # refuses.  Its refusal comes before any refusal of the data or the design.
        if learned is None:
            refuse_regimen_rules(self.regimens)
        prepared = self._prepare(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
            treatment_probabilities=treatment_probabilities,
            censoring_probabilities=censoring_probabilities,
            mechanism_law=mechanism_law,
            dose_atoms=dose_atoms,
        ).eliminating(eliminate)
        # A container built by hand can carry node declarations beside weights with no
        # reading, and a tilted node's classifier is defined by its weights.
        refuse_ambiguous_node_declaration(prepared.known_mechanisms, prepared.weights)
        self._refuse_unweighted_tilt(prepared)
        self._refuse_prepared(prepared)
        if self.joint_learner is not None:
            refuse_joint_data(
                prepared,
                learned=learned is not None,
                separable=bool(split_separable(self.regimens)[1]),
            )
        if self.ratio is None:
            # ``ratio=None`` resolves once, on the prepared data, before any check reads it:
            # the resolved copy runs every check and returns itself as ``estimator``.
            resolved = self._resolved(prepared)
            with continued_by(resolved):
                return resolved._preflight(
                    prepared,
                    outcome=None,
                    treatment=None,
                    baseline=None,
                    time_varying=None,
                    censoring=None,
                    id=None,
                    weights=None,
                    weights_type="probability",
                    weights_estimated=False,
                    family="auto",
                    continuous_treatment=(),
                    treatment_probabilities=None,
                    censoring_probabilities=None,
                    mechanism_law=None,
                    dose_atoms=None,
                    eliminate=(),
                    preview=preview,
                )
        if self.ratio == "classifier" and not preview:
            self._warn_dose_clusters(prepared)
        refusal = self._replicate_data_refusal(prepared) or self._jackknife_data_refusal(
            prepared, learned, self._refit_route()
        )
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        if learned is not None:
            refuse_learned_regimen_data(prepared)
        if prepared.is_repeated:
            refuse_repeated_outcome(getattr(self, "_estimator", "tmle"), type(self).__name__)
        declared, separable_specs = split_separable(self.regimens)
        separable: tuple[SeparablePlan, ...] = ()
        if separable_specs:
            self._refuse_separable(prepared, learned)
            if self.ratio_trim is not None:
                raise CapabilityError.from_refusal(SEPARABLE_RATIO_TRIM_REFUSAL)
            separable = resolve_separable(prepared, separable_specs)
        regimens: tuple[Any, ...] = (
            (learned,)
            if learned is not None
            else resolve_regimens(
                declared,
                prepared.n_decisions,
                held_nodes=prepared.n_times if prepared.treatment_held else None,
            )
        )
        if separable:
            # A modified treatment policy meets the hazard refusal that names its own walk
            # (H20) before the companion check.
            refuse_separable_mtp(regimens)
            refuse_separable_companions(regimens)
        if prepared.reports_curve:
            infixes = (HORIZON_INFIX,) + ((CAUSE_INFIX,) if prepared.is_competing else ())
            for infix in infixes:
                clashing = sorted(r.label for r in (*regimens, *separable) if infix in r.label)
                if clashing:
                    raise ValueError(
                        f"regimen label(s) {clashing} contain {infix!r}, which is what "
                        "separates a regimen from the cause and horizon it is reported at. "
                        "Two parameters would then share a name; rename the regimen"
                    )
                bad_causes = sorted(c for c in prepared.cause_labels if infix in c)
                if bad_causes:
                    raise ValueError(
                        f"cause label(s) {bad_causes} contain {infix!r}, which is what "
                        "separates a cause from the regimen and horizon it is reported at. "
                        "Two parameters would then share a name; rename the cause"
                    )
        # Before any rule is evaluated and before any learner: a hazard fit and a projection
        # read only the design and the regimen declarations to refuse.
        refuse_hazard_design(
            prepared,
            regimens,
            survival_model=self.survival_model,
            isotonic=self.isotonic,
            msm=self.msm is not None,
            targeting=self.targeting,
            stopping=getattr(self, "stopping", "relative"),
            pseudo_learner=self.pseudo_learner is not None,
        )
        self._refuse_classifier_outcome(prepared)
        self._refuse_classifier_pseudo(prepared)
        reference = self._reference(regimens)
        data_dependent = declares_data_dependent(regimens)
        if not data_dependent:
            self._check_grid_names(prepared, regimens, [r.label for r in regimens], separable)
        # The declared support and the declared atoms of each continuous dose, and the
        # undeclared-atom check, before any plan or learner (X40 parts (a) and (b)).
        preflight_declared_doses(
            prepared,
            regimens,
            ratio=self._route,
            density_bins=self.density_bins,
            undeclared_atoms=self._reads_density_ratio,
        )
        # Every rule is called here and nowhere else, so a mask and the design the
        # mechanism was evaluated at cannot disagree about what the regimen assigned.
        tuned_folds: Folds | None = None
        draws: list[tuple[Folds, int | None]] | None = None
        first_draw: DrawHandle | None = None
        if learned is not None:
            # The plan holds no rule until each training fold learns one, so the preflights
            # below read the four static plans whose followers the fold regressions need.
            plans: tuple[Plan, ...] | None = (learned_plan(learned, prepared),)
        elif data_dependent:
            has_tuned_cap = any(
                tuned_maps(node) for regimen in regimens for node in getattr(regimen, "plan", ())
            )
            if self.repeats > 1 and declares_fold_average(regimens):
                # R75-4: the population target is one parameter, which each split estimates
                # (X75 part (g)); a fold-average target is a parameter of its split.
                raise CapabilityError(
                    "repeats above 1 is not combined with target='fold_average': each split "
                    "defines its own fold-average parameter, so a median over splits "
                    "estimates none of them.",
                    reason=RefusalReason.DIFFERENT_ESTIMAND,
                    alternative=(
                        "Set repeats=1, or declare target='population' with a "
                        "finite-dimensional tuner."
                        if has_tuned_cap
                        else "Set repeats=1: a fitted policy has the fold-average target only."
                    ),
                )
            # A tuned cap is fitted before any learner, on each outer fold's training rows as
            # well as on every row at risk, so the split is drawn first (X40 part (e)).
            draws = self._draws(prepared)
            if len(draws) > 1 and declares_fold_average(regimens):
                # ``refit`` takes several splits without ``repeats=``, and they are repeats.
                raise CapabilityError(
                    f"{len(draws)} supplied splits are not combined with target='fold_average': "
                    "each split defines its own fold-average parameter, so a median over splits "
                    "estimates none of them.",
                    reason=RefusalReason.DIFFERENT_ESTIMAND,
                    alternative="Pass one split.",
                )
            self._refuse_refit_splits(draws)
            tuned_folds = draws[0][0]
            fold_average, labels = _check_tuned_declarations(regimens, prepared, tuned_folds)
            if fold_average:
                self._refuse_fold_average_compositions(tuned=has_tuned_cap)
                tuned_folds._check_validation_mass(prepared.weights)
            if not preview:
                _check_report_names(regimens, labels)
            # A suffix duplicate in preview still belongs to the existing check
            # after the design checks. There is no unique reference to use yet.
            if not preview or len(set(labels)) == len(labels):
                self._check_grid_names(prepared, regimens, labels, separable)
            if isinstance(self, LTMLE) and self._fits_tuned_policies:
                refusal = _tuned_tilt_refusal(regimens, prepared)
                if refusal is not None:
                    raise CapabilityError.from_refusal(refusal)
            if not self._fits_tuned_policies:
                plan_tuned_fits(regimens, prepared, tuned_folds)
                plans = None
            elif preview:
                # The preview fits no tuner, so it stops before the checks that read the
                # tuned plans; :meth:`_planned_fits` names them in ``unpreviewed``.
                plans = None
            else:
                # The first draw's tuners are its learners: the draw opens here, and its
                # fit files into it (:meth:`_fit_preflighted`).
                with keeping_draw(tuned_folds, self) as first_draw:
                    plans = resolve_tuned_plans(
                        regimens, prepared, tuned_folds, self._held_policies
                    )
                # A fold-average plan reports under its own label; a reference that is one
                # is read under that label too.
                for declared, plan in zip(regimens, plans, strict=True):
                    if plan.fold_average and declared.label == reference.label:
                        reference = plan.regimen
                regimens = tuple(
                    plan.regimen if plan.fold_average else declared
                    for declared, plan in zip(regimens, plans, strict=True)
                )
        else:
            plans = resolve_plans(regimens, prepared, allow_set_dose=self._allow_set_dose)
        # An odds tilt node reads the mechanism, so each estimator decides here, before any
        # learner, whether it fits one.
        if plans is not None:
            plans = self._resolve_tilts(prepared, plans)
            self._refuse_design(prepared, plans)
        self._refuse_policy_variance(
            prepared,
            learned=learned is not None,
            separable=bool(separable),
            tuned=tuned_folds is not None,
        )
        # Whether the sparse-influence advice may name ``variance="policy_weighted"``: a
        # default-variance fit of a modified treatment policy that the option would accept.
        policy_available = (
            plans is not None
            and self.variance == "influence_curve"
            and any(plan.has_mtp for plan in plans)
            # ``simultaneous=True`` is the default and the advice names ``False``.
            and not set(self._policy_variance_setting_conflicts()) - {"simultaneous"}
            and not _policy_variance_design_conflicts(
                prepared,
                learned=learned is not None,
                separable=bool(separable),
                tuned=tuned_folds is not None,
            )
        )
        checked: tuple[Plan, ...] | None = None
        policy_paths: int | None = None
        if plans is not None:
            if (
                getattr(self, "survival_model", None) == "hazard"
                and is_multinode(prepared)
                and not later_covariates(prepared)
            ):
                # The treatment paths of every regimen, with each policy evaluated at every
                # counterfactual prefix, before any learner: the cap (H17) and every density
                # check are raised here (X70 part (a)).  With covariates after baseline the
                # backward pass evaluates every node at the observed history and builds no path
                # (part (b2)).
                slots = path_slots(
                    prepared,
                    plans,
                    max_memory_bytes=self.max_memory_bytes,
                    trimmed=self.ratio_trim is not None,
                )
                if any(slots.draws):
                    policy_paths = slots.n_slots
            checked = branch_plans(plans[0]) if learned is not None else plans
            # Every declared factor is checked against the bounds before any learner.
            preflight_known_mechanisms(prepared, checked, self._cumulative_bounds(prepared))

            self._refuse_undeclared_policy_scale(prepared, plans)
        self._refuse_unbounded_cross_fitted_scale(prepared)
        if self.n_bootstrap and self.bootstrap_resampling == "cluster" and prepared.cluster is None:
            # The refusal ``run_bootstrap`` would raise after the fit, raised before any
            # learner.
            raise ValueError("resampling='cluster' requires the data to carry cluster ids")
        if draws is None:
            draws = self._draws(prepared)
        self._refuse_refit_splits(draws)
        if self.cluster_variance == "jackknife" and prepared.cluster is not None:
            # The jackknife holds the drawn split fixed, after the fold count was reduced to
            # the cluster count, so every fold must keep a positive-mass cluster after any one
            # removal. The check reads the drawn labels, before any learner.
            for folds, _ in draws:
                if folds.is_single:
                    continue
                refusal = jackknife_fold_refusal(
                    prepared.cluster,
                    prepared.weights if prepared.is_weighted else None,
                    folds.assignment,
                    folds.n_folds,
                )
                if refusal is not None:
                    raise CapabilityError.from_refusal(refusal)
        # One seed for every multiplier draw, fixed before any fold draw.
        multiplier_seed = self._multiplier_seed()
        scaler = self._scaler(prepared)
        # Before any learner: a bound the data cannot hold is a declaration error.
        resolved_bounds, declared_bounds = self._resolve_node_bounds(prepared, scaler)
        # A cumulative path probability is not a point-treatment propensity: "auto" is the
        # point-treatment rate capped at 0.01, R ``ltmle``'s fixed ``gbounds`` lower value,
        # and equals that default only at an effective size up to 3,702.  A cross-fitted
        # fit resolves at the full size, not a fold's.
        bounds = self._cumulative_bounds(prepared)
        horizons = self._horizons(prepared)
        if self.restricted_horizons:
            self._refuse_restricted(prepared, horizons)
        if self.hazard_pooling == "pooled" and (
            plans is not None or self.survival_model != "hazard"
        ):
            refuse_pooled_designs(
                prepared,
                mtp=(
                    [plan.label for plan in plans if plan.has_mtp]
                    if plans is not None and self.survival_model == "hazard"
                    else ()
                ),
            )
        # Every draw is realized and preflighted before the first learner of any draw, so a
        # split that cannot be fitted is refused before any fitting time is spent.
        masks = prepared.regimen_masks(prepared.treatment)
        for index, (folds, _) in enumerate(draws, start=1):
            try:
                preflight_mechanism_support(prepared, masks, folds, ratio=self._route)
                if checked is not None:
                    self._preflight_followers(prepared, checked, horizons, folds)
            except Exception as error:
                if len(draws) == 1:
                    raise
                raise _named_draw(error, index, len(draws)) from error
        memory: _MemoryPrediction | None = None
        # The cost check's silent preview leaves the memory guard to the fit it precedes.
        if self._check_memory and not (preview and in_fit()):
            # Before any learner, and after every other preflight: the predicted peak of the
            # whole call against the budget (X106 J2d).
            memory = self._memory_check(
                prepared,
                plans=(len(regimens) if checked is None else len(checked) + len(separable)),
                horizons=horizons,
                folds=draws[0][0].n_folds,
                repeats=len(draws),
                paths=policy_paths,
                multinode=is_multinode(prepared),
                later=bool(later_covariates(prepared)),
                separable=len(separable) if separable else 0,
                learned_nodes=int(prepared.n_times) if learned is not None else 0,
                resolved=checked,
            )
        if preview and tuned_folds is not None:
            _check_report_names(regimens, labels)
        return _Preflight(
            prepared=prepared,
            learned=learned,
            separable=separable,
            regimens=regimens,
            reference=reference,
            plans=plans,
            tuned_folds=tuned_folds,
            draws=draws,
            policy_available=bool(policy_available),
            multiplier_seed=multiplier_seed,
            scaler=scaler,
            bounds=bounds,
            resolved_bounds=resolved_bounds,
            declared_bounds=declared_bounds,
            horizons=horizons,
            estimator=self,
            memory=memory,
            first_draw=first_draw,
        )

    def _planned_fits(
        self,
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None = None,
        treatment: str | Sequence[str] | None = None,
        baseline: Sequence[str] | None = None,
        time_varying: Sequence[Sequence[str]] | None = None,
        censoring: Sequence[str] | None = None,
        id: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        family: str = "auto",
        continuous_treatment: Sequence[str] | Mapping[str, DeclaredSupport | None] = (),
        treatment_probabilities: Any = None,
        censoring_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        dose_atoms: Mapping[str, Sequence[float]] | None = None,
        eliminate: Sequence[str] = (),
        nominal: bool = False,
        **refused: Any,
    ) -> PlannedFits:
        """The learner fits :meth:`fit` would make on the same arguments, counted unfitted.

        Takes :meth:`fit`'s arguments.  It runs the same checks before the first learner
        (:meth:`_preflight`), draws the outer splits as the fit draws them, and counts every
        nuisance of every draw: the mechanism node by node, the training-fold mechanisms of a
        cross-fitted SDR or IPSI fit, and the regressions of every regimen, cause and
        horizon.  A tuner whose boundary is a learner is counted, not fitted, and the checks
        that read the tuned plans are left to the fit and named in
        :attr:`~cleverly.PlannedFits.unpreviewed`.  ``nominal`` counts every draw at the
        learners' nominal counts with no constant-fold skip, as a bootstrap replicate is
        counted, so the record bounds a fit of any panel drawn like ``data`` (X106 part G2).
        """
        refuse_unsupported(refused, where=f"{type(self).__name__}.fit")
        state = self._preflight(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
            treatment_probabilities=treatment_probabilities,
            censoring_probabilities=censoring_probabilities,
            mechanism_law=mechanism_law,
            dose_atoms=dose_atoms,
            eliminate=eliminate,
            preview=True,
        )
        return state.estimator._plan_state(state, nominal=nominal)

    def _plan_fold_state(self) -> Literal["realized", "outer realized", "one draw"]:
        """What the counted folds describe: see :attr:`~cleverly.PlannedFits.folds`."""
        if self.random_state is not None or self._frozen_seeds is not None:
            return "realized"
        if self._frozen_folds is not None:
            return "outer realized"
        return "realized" if self.n_folds <= 1 else "one draw"

    def _plan_roles(self) -> dict[str, tuple[str, str]]:
        """Each learner's role and printed name, by its key in :meth:`_plan_learners`."""
        pseudo = self.pseudo_learner if self.pseudo_learner is not None else self.outcome_learner
        censoring = (
            self.censoring_learner if self.censoring_learner is not None else self.treatment_learner
        )
        competing = self.competing_learner if self.competing_learner is not None else censoring
        roles = {
            "outcome": ("outcome_learner", learner_name(self.outcome_learner)),
            "pseudo": ("pseudo_learner", learner_name(pseudo)),
            "treatment": ("treatment_learner", learner_name(self.treatment_learner)),
            "censoring": ("censoring_learner", learner_name(censoring)),
            "competing": ("competing_learner", learner_name(competing)),
        }
        if self.joint_learner is not None:
            roles["joint"] = ("joint_learner", learner_name(self.joint_learner))
        return roles

    def _plan_learners(self, prepared: LongitudinalData, seed: int | None) -> dict[str, Any]:
        """The learners :meth:`_fit_draw` resolves at ``seed``."""
        if self.joint_learner is not None:
            # The joint network fits every sequential mean, and its heads supply each mechanism
            # factor whose learner is unset; only the set learners are resolved.
            unset = None
            stacked = self.joint_initial == "stack"
            outcome_task = "classification" if prepared.family == "binomial" else "regression"
            return {
                "joint": self.joint_learner,
                # The stacked initial's recursion fits the outcome and pseudo-outcome learners.
                "outcome": (
                    resolve_learner(
                        self.outcome_learner,
                        task=outcome_task,  # type: ignore[arg-type]
                        n_folds=self.learner_folds,
                        random_state=seed,
                    )
                    if stacked
                    else unset
                ),
                "pseudo": self._pseudo_learner(seed) if stacked else unset,
                "treatment": (
                    unset
                    if self.treatment_learner is None
                    else resolve_learner(
                        self.treatment_learner,
                        task="classification",
                        n_folds=self.learner_folds,
                        random_state=seed,
                    )
                ),
                "censoring": (
                    unset
                    if self.censoring_learner is None
                    else resolve_learner(
                        self.censoring_learner,
                        task="classification",
                        n_folds=self.learner_folds,
                        random_state=seed,
                    )
                ),
                "competing": None,
            }
        outcome_task = "classification" if prepared.family == "binomial" else "regression"
        return {
            "outcome": resolve_learner(
                self.outcome_learner,
                task=outcome_task,  # type: ignore[arg-type]
                n_folds=self.learner_folds,
                random_state=seed,
            ),
            "pseudo": self._pseudo_learner(seed),
            "treatment": resolve_learner(
                self.treatment_learner,
                task="classification",
                n_folds=self.learner_folds,
                random_state=seed,
            ),
            "censoring": resolve_learner(
                self.censoring_learner,
                task="classification",
                n_folds=self.learner_folds,
                random_state=seed,
                fallback=self.treatment_learner,
            ),
            "competing": (
                None
                if self.competing_learner is None
                else resolve_learner(
                    self.competing_learner,
                    task="classification",
                    n_folds=self.learner_folds,
                    random_state=seed,
                )
            ),
        }

    def _unpreviewed_checks(
        self, prepared: LongitudinalData, *, fitted: bool = False, tuned: Sequence[Any] = ()
    ) -> tuple[str, ...]:
        """The checks a preview of a fitted policy or tuned cap leaves to the fit.

        :meth:`_preflight` with ``preview=True`` stops before the tuner's fit.  The fit then
        runs, before its first nuisance learner, the tuner fits and every check that can
        refuse the tuned plans: the policies built from the tuned values,
        the tilts, a subclass's design refusal, the declared factors against
        the bounds, the policy scale, and the followers of each draw.  The list is the one
        the profiler witness of ``tests/unit/test_planned_fits_parity.py`` finds, with the
        hazard paths and the pooled designs added where the fit reaches them.

        A :class:`~cleverly.interventions.FittedPolicy` node adds the per-fold call of its
        ``fit`` with R75-6, and the policy frame of each fold's training rows, which a preview
        never builds; the tuner fits and the policies built from the tuned values are listed
        only when a regimen has a tuned node.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        fitted : bool
            Whether a regimen holds a fitted node.
        tuned : sequence
            The tuned maps, including finite-dimensional caps.

        Returns
        -------
        tuple of str
            The qualified names, for :attr:`~cleverly.PlannedFits.unpreviewed`.
        """
        from .._planned_fits import qualified_names
        from ..interventions import tuning
        from ..interventions.fitted import fit_policy
        from ..interventions.policy import (
            ModifiedPolicy,
            Piece,
            _check_monotone,
            _check_partition,
            _check_pieces,
            _per_row,
        )
        from .data import LongitudinalData as Panel
        from .sequential import _check_policy_arm_support, _require_regimen_followers

        cls = type(self)
        tuner_checks: list[Any] = [tuning.fit_tuner]
        # A scalar quantile resolves a numeric cap on the original map. Only a
        # conditional boundary builds a new piecewise policy.
        if any(isinstance(policy.cap, tuning.SupportBoundary) for policy in tuned):
            tuner_checks.extend(
                (
                    Piece.__post_init__,
                    ModifiedPolicy.__post_init__,
                    _check_pieces,
                    _check_partition,
                    _check_monotone,
                    _per_row,
                )
            )
        for policy in tuned:
            cap = policy.cap
            if isinstance(cap, tuning.DoseQuantile):
                tuner_checks.append(Panel.policy_frame)
            elif cap.finite_dimensional:
                tuner_checks.append(tuning._linear_quantile)
                if policy.target == "population":
                    tuner_checks.append(tuning.powell_jacobian)
                    if any(prepared.dose_atoms):
                        tuner_checks.append(tuning._refuse_index_atom)
            if policy.target == "population":
                tuner_checks.extend((tuning.tuner_influence, tuning.kernel_bandwidth))
        checks: list[Any] = [
            *(tuner_checks if tuned else ()),
            cls._resolve_tilts,
            preflight_known_mechanisms,
            cls._refuse_undeclared_policy_scale,
            _check_policy_arm_support,
            _require_regimen_followers,
        ]
        if cls._refuse_design is not _SequentialEstimator._refuse_design:
            # A subclass's design refusal reads the resolved plans, which the preview does
            # not resolve under a learner-backed cap; the base check refuses nothing.
            checks.append(cls._refuse_design)
        if fitted:
            # A fitted node's per-fold call of its fit and R75-6 (X75 part (e)).
            checks.extend((fit_policy, Panel.policy_frame))
        if self.survival_model == "hazard" and is_multinode(prepared):
            checks.append(path_slots)
        if self.survival_model == "hazard" and self.hazard_pooling == "pooled":
            checks.append(refuse_pooled_designs)
        return qualified_names(*checks)

    def _plan_state(self, state: _Preflight, *, nominal: bool = False) -> PlannedFits:
        """The record of :meth:`_planned_fits` from the resolved preflight."""
        prepared = state.prepared
        if state.learned is not None:
            # CausalStudy.identify declares no learned regimen, so no estimate call reaches
            # one, and its inner rule folds have no count here.
            raise CapabilityError(
                "The planned-fit preview does not count a LearnedRegimen fit: "
                "CausalStudy.identify does not declare a learned regimen (X11 (b2) "
                "in docs/roadmap.md), so no estimate call fits one.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "Fit LTMLE(regimens=LearnedRegimen()) without a preview, or preview "
                    "DynamicRegimen(..., rule_kind='known') through CausalStudy.planned_fits."
                ),
                roadmap="X11",
            )
        builder = PlanBuilder()
        fold_state = self._plan_fold_state()
        seed_fixed = fold_state == "realized"
        plans: tuple[Any, ...]
        unresolved: tuple[Any, ...] = ()
        if state.plans is None:
            nodes = [node for r in state.regimens for node in getattr(r, "plan", ())]
            builder.defer(
                *self._unpreviewed_checks(
                    prepared,
                    fitted=declares_fitted(nodes),
                    tuned=[policy for node in nodes for _, policy, _ in tuned_maps(node)],
                )
            )
            declared = tuple(r for r in state.regimens if not _tuned_regimen(r))
            plans = tuple(resolve_plans(declared, prepared, allow_set_dose=self._allow_set_dose))
            unresolved = tuple(
                _UnresolvedPlan(r.label) for r in state.regimens if _tuned_regimen(r)
            )
        else:
            plans = state.plans
        draws = state.draws
        builder.multiply("repeats", len(draws))
        if self.n_bootstrap:
            builder.multiply("bootstrap replicates", int(self.n_bootstrap))
        repeated = len(draws) > 1
        for folds, seed in draws:
            counter = FitCounter(
                weights=prepared.weights,
                groups=prepared.cluster,
                seed_fixed=seed_fixed and not nominal,
                nominal=nominal,
            )
            self._plan_draw(
                state,
                plans,
                unresolved,
                folds,
                self._plan_learners(prepared, seed if repeated else self.random_state),
                counter,
                builder,
                replicates=int(nominal),
                label="drawn-data refit",
            )
        if state.tuned_folds is not None and nominal:
            folds = state.tuned_folds
            per = 0 if folds.is_single else folds.n_folds
            builder.add(
                "tuner",
                "tuned cap fitted on every row at risk and per fold, per drawn-data refit",
                _tuner_label(state.regimens),
                plan_tuned_fits(state.regimens, prepared, folds, nominal_folds=per),
                upper="drawn-data refits are counted at their nominal folds",
                min_fits=0,
            )
        elif state.tuned_folds is not None:
            count = plan_tuned_fits(state.regimens, prepared, state.tuned_folds)
            builder.add(
                "tuner",
                "tuned cap fitted on every row at risk and per fold",
                _tuner_label(state.regimens),
                count,
            )
        if state.tuned_folds is not None and not nominal:
            # A preview never calls a fitted node's fit; it counts the calls (X75 part (e)).
            calls = plan_fitted_nodes(state.regimens, state.tuned_folds)
            builder.add(
                "fitted policy",
                "fit called per fold at each fitted node",
                "fitted policy",
                Count(fits=calls),
            )
        if self.n_bootstrap:
            self._plan_bootstrap(state, plans, unresolved, builder)
        if self.replicate_variance == "refit" and prepared.replicates is not None:
            self._plan_replicate_refit(state, plans, unresolved, builder)
        if self.cluster_variance == "jackknife" and prepared.cluster is not None:
            self._plan_jackknife(state, plans, unresolved, builder)
        if state.memory is not None:
            builder.note(_memory_note(state.memory))
        return builder.build(fold_state, shape=history_shapes(prepared), threads=fit_threads(self))

    def _plan_replicate_refit(
        self,
        state: _Preflight,
        plans: tuple[Any, ...],
        unresolved: tuple[Any, ...],
        builder: PlanBuilder,
    ) -> None:
        """The fits of :meth:`_replicate_refit`, one refit per replicate column, as an upper bound.

        Each refit fits the first draw again on every unit under one column's weights, on the
        full fit's split and seed. It is counted at the full fit's outer folds, the learners'
        nominal inner folds and no constant-fold skip, and its minimum is zero because a refit
        whose node has no follower under the column's weights fails before any learner (X2).
        """
        prepared = state.prepared
        rw = prepared.replicates
        assert rw is not None
        refits = int(rw.n_replicates)
        folds = state.draws[0][0]
        learners = self._plan_learners(prepared, self.random_state)
        nominal = FitCounter(
            weights=prepared.weights, groups=prepared.cluster, seed_fixed=False, nominal=True
        )
        self._plan_draw(
            state,
            plans,
            unresolved,
            folds,
            learners,
            nominal,
            builder,
            replicates=refits,
            label="replicate-weight refit",
        )
        if state.tuned_folds is not None:
            per = 0 if folds.is_single else folds.n_folds
            count = plan_tuned_fits(state.regimens, prepared, folds, nominal_folds=per)
            builder.add(
                "tuner",
                "tuned cap fitted on every row at risk and per fold, per replicate-weight refit",
                _tuner_label(state.regimens),
                count.scaled(refits),
                upper="replicate-weight refits are counted at their nominal folds",
                min_fits=0,
            )

    def _plan_jackknife(
        self,
        state: _Preflight,
        plans: tuple[Any, ...],
        unresolved: tuple[Any, ...],
        builder: PlanBuilder,
    ) -> None:
        """The fits of :meth:`_jackknife`, one refit per positive-mass cluster, as an upper bound.

        Each refit leaves one cluster out and refits the whole draw on the full fit's folds
        restricted to the kept rows. It is counted at the full fit's outer folds, the
        learners' nominal inner folds and no constant-fold skip, and its minimum is zero
        because no refit runs when no estimate shows an interval.
        """
        prepared = state.prepared
        assert prepared.cluster is not None
        weights = prepared.weights if prepared.is_weighted else None
        clusters = int(positive_mass_clusters(prepared.cluster, weights).size)
        if clusters < 2:
            return
        builder.multiply("left-out clusters", clusters)
        folds = state.draws[0][0]
        learners = self._plan_learners(prepared, self.random_state)
        nominal = FitCounter(
            weights=prepared.weights, groups=prepared.cluster, seed_fixed=False, nominal=True
        )
        self._plan_draw(
            state,
            plans,
            unresolved,
            folds,
            learners,
            nominal,
            builder,
            replicates=clusters,
            jackknife=True,
        )
        if state.tuned_folds is not None:
            per = 0 if folds.is_single else folds.n_folds
            count = plan_tuned_fits(state.regimens, prepared, folds, nominal_folds=per)
            builder.add(
                "tuner",
                "tuned cap fitted on every row at risk and per fold, per left-out cluster",
                _tuner_label(state.regimens),
                count.scaled(clusters),
                upper="cluster-jackknife refits are counted at their nominal folds",
                min_fits=0,
            )

    def _plan_draw(
        self,
        state: _Preflight,
        plans: tuple[Any, ...],
        unresolved: tuple[Any, ...],
        folds: Folds,
        learners: dict[str, Any],
        counter: FitCounter,
        builder: PlanBuilder,
        *,
        replicates: int = 0,
        label: str = "bootstrap replicate",
        jackknife: bool = False,
    ) -> None:
        """The fits of one draw of :meth:`_fit_draw`, or of ``replicates`` resampled draws.

        ``label`` names what each of ``replicates`` counted draws is. With ``jackknife=True``
        the replicates are the leave-one-cluster-out refits of :meth:`_jackknife`.
        """
        prepared = state.prepared
        roles = self._plan_roles()
        if jackknife:
            suffix = "per left-out cluster, fold and repeat"
            why = (
                "cluster-jackknife refits are counted at their nominal folds, with no fold of a "
                "binary target fitted as a constant, and none runs when no estimate shows an "
                "interval"
            )
        else:
            suffix = f"per {label}, fold and repeat" if replicates else "per fold and repeat"
            why = (
                f"{label}s are counted at their nominal folds, with no fold of a binary "
                "target fitted as a constant and no replicate dropped"
            )

        def add(
            key: str,
            what: str,
            count: Any,
            *,
            exact: bool = True,
            reason: str = "",
            named: tuple[str, str] | None = None,
        ) -> None:
            role, label = roles[key] if named is None else named
            if replicates:
                builder.add(
                    role,
                    f"{what}, {suffix}",
                    label,
                    count.scaled(replicates),
                    upper=why,
                    min_fits=0,
                )
            else:
                builder.add(
                    role,
                    f"{what}, {suffix}",
                    label,
                    count,
                    upper=None if exact else reason,
                    min_fits=None if exact else 0,
                )

        hazard = self.survival_model == "hazard"
        levels: tuple[Plan, ...] = ()
        if (
            hazard
            and is_multinode(prepared)
            and not later_covariates(prepared)
            and state.plans is not None
        ):
            levels = path_slots(
                prepared,
                state.plans,
                max_memory_bytes=self.max_memory_bytes,
                trimmed=self.ratio_trim is not None,
            ).plans
        elif hazard and prepared.node_kind(1) == "categorical" and not is_multinode(prepared):
            levels = level_plans(prepared)
        if hazard:
            self._plan_hazard_block(
                state, (*plans, *levels), plans, levels, folds, learners, counter, add, builder
            )
            return
        if self._plan_fits_mechanism(prepared, plans):
            self._plan_mechanism(
                prepared, (*plans, *levels), len(unresolved), folds, learners, counter, add
            )
        if self._estimator in ("sdr", "ipsi") and not folds.is_single:
            single = Folds.single(prepared.n)
            for train, _ in folds:
                rows = np.zeros(prepared.n, dtype=bool)
                rows[train] = True
                self._plan_mechanism(
                    prepared,
                    plans,
                    len(unresolved),
                    single,
                    learners,
                    counter,
                    add,
                    fit_rows=rows,
                    scope="training-fold ",
                )
        self._plan_outcomes(state, plans, unresolved, folds, learners, counter, add)

    def _plan_fits_mechanism(self, prepared: LongitudinalData, plans: Sequence[Plan]) -> bool:
        """Whether :meth:`_fit_mechanism` fits the mechanism on these plans."""
        return True

    def _plan_mechanism(
        self,
        prepared: LongitudinalData,
        plans: Sequence[Plan],
        unresolved: int,
        folds: Folds,
        learners: dict[str, Any],
        counter: FitCounter,
        add: Callable[..., None],
        *,
        fit_rows: BoolArray | None = None,
        scope: str = "",
    ) -> None:
        """The fits of one :func:`fit_mechanism` call, by factor.

        On a joint fit the heads supply the factors whose learner is unset, which fit nothing.
        """
        for factor, what, count in plan_mechanism(
            prepared,
            plans,
            treatment_learner=learners["treatment"],
            censoring_learner=learners["censoring"],
            competing_learner=learners["competing"],
            folds=folds,
            counter=counter,
            density_bins=self.density_bins,
            ratio=self._route,
            fit_rows=fit_rows,
            hazard_pooling=self.hazard_pooling,
            unresolved=unresolved,
            n_jobs=self.n_jobs,
        ):
            if learners.get("joint") is not None and learners.get(factor) is None:
                continue
            add(factor, f"{scope}{what}", count)

    def _plan_outcomes(
        self,
        state: _Preflight,
        plans: tuple[Any, ...],
        unresolved: tuple[Any, ...],
        folds: Folds,
        learners: dict[str, Any],
        counter: FitCounter,
        add: Callable[..., None],
    ) -> None:
        """The regressions of every regimen, cause and horizon, in each outer fold."""
        prepared = state.prepared
        if self._estimator == "ipw":
            return
        if self._estimator == "parametric_gformula":
            # The refusal of :meth:`ParametricGFormula._preflight_followers`, which a preview of
            # a tuned cap defers: ``plan_models`` reads each node as one column.
            for time in range(1, prepared.n_times + 1):
                if prepared.node_kind(time) == "mixed":
                    raise CapabilityError.from_refusal(GFORMULA_MIXED_NODE_REFUSAL)
            settings = self._gformula_settings(prepared)
            assert settings is not None
            for role, label, count in plan_models(
                prepared, plans, settings, nominal=counter.nominal
            ):
                add(role, f"{role} model", count, named=(f"{role}_learner", label))
            return
        if learners.get("joint") is not None:
            # One network (``n_networks`` members) per outer fold fits every regimen's and
            # horizon's sequential mean. Under ``joint_initial="stack"`` the recursion below
            # also fits its own candidate on each fold.
            networks = (1 if folds.is_single else folds.n_folds) * int(
                getattr(learners["joint"], "n_networks", 1)
            )
            add("joint", "joint network", count_learner(learners["joint"], None).scaled(networks))
            if self.joint_initial != "stack":
                return
        trains: list[BoolArray | None] = []
        if folds.is_single:
            trains.append(None)
        else:
            for train, _ in folds:
                rows = np.zeros(prepared.n, dtype=bool)
                rows[train] = True
                trains.append(rows)
        causes: tuple[str | None, ...] = prepared.cause_labels or (None,)
        node_bounds = state.resolved_bounds if self._estimator == "tmle" else None
        constant = (
            "a node below the horizon fits nothing when the later node's predictions make its "
            "target one value"
        )
        followers = "a tuned regimen's followers are counted as every row at risk"
        cells = [(plan, plan.masks(prepared), False) for plan in plans] + [
            (plan, prepared.regimen_masks(prepared.treatment), True) for plan in unresolved
        ]
        for fit_rows in trains:
            for _, masks, tuned in cells:
                for cause in causes:
                    for horizon in state.horizons:
                        for key, exact, count in plan_recursion(
                            prepared,
                            masks,
                            horizon=horizon,
                            cause=cause,
                            scaler=state.scaler,
                            outcome_learner=learners["outcome"],
                            pseudo_learner=learners["pseudo"],
                            counter=counter,
                            fit_rows=fit_rows,
                            bounds=None if node_bounds is None else node_bounds.get(cause),
                        ):
                            what = (
                                "outcome regression at the horizon"
                                if key == "outcome"
                                else "pseudo-outcome regression"
                            )
                            add(
                                key,
                                what,
                                count,
                                exact=exact and not tuned,
                                reason=followers if tuned and exact else constant,
                            )

    def _plan_hazard_block(
        self,
        state: _Preflight,
        mechanism_plans: tuple[Any, ...],
        plans: tuple[Any, ...],
        levels: tuple[Plan, ...],
        folds: Folds,
        learners: dict[str, Any],
        counter: FitCounter,
        add: Callable[..., None],
        builder: PlanBuilder,
    ) -> None:
        """The fits of :meth:`_hazard_block`: the mechanism and the initial hazards.

        ``builder`` takes a search that fits no learner; this block runs none.
        """
        prepared = state.prepared
        self._plan_mechanism(prepared, mechanism_plans, 0, folds, learners, counter, add)
        if later_covariates(prepared):
            hazards, continuations = plan_time_varying(
                prepared,
                plans,
                outcome_learner=learners["outcome"],
                pseudo_learner=learners["pseudo"],
                folds=folds,
                horizons=state.horizons,
                counter=counter,
                bounded=bool(state.resolved_bounds),
            )
            add("outcome", "initial hazard by node and cause", hazards)
            add(
                "pseudo",
                "continuation regression by regimen, node and cause",
                continuations,
                exact=False,
                reason=(
                    "a continuation fits nothing when the next node's pseudo-outcome is all "
                    "zero or all one, and its inner folds are counted as declared"
                ),
            )
            return
        separable = state.separable
        add(
            "outcome",
            "initial hazard by node and cause",
            plan_hazards(
                prepared,
                learner=learners["outcome"],
                folds=folds,
                counter=counter,
                hazard_pooling=self.hazard_pooling,
                cause_order=(
                    None if not separable else (separable[0].first, 1 - separable[0].first)
                ),
            ),
        )

    def _plan_bootstrap(
        self,
        state: _Preflight,
        plans: tuple[Any, ...],
        unresolved: tuple[Any, ...],
        builder: PlanBuilder,
    ) -> None:
        """The fits of :meth:`_attach_bootstrap` over every replicate, as an upper bound.

        The frequency-weighted replicate refits the regressions of the one horizon only.
        Every other replicate refits the whole fit, counted at the realized outer fold count,
        the learners' nominal inner folds and no constant-fold skip.
        """
        prepared = state.prepared
        folds = state.draws[0][0]
        replicates = int(self.n_bootstrap)
        learners = self._plan_learners(prepared, self.random_state)
        nominal = FitCounter(
            weights=prepared.weights, groups=prepared.cluster, seed_fixed=False, nominal=True
        )
        if state.plans is not None and self._frequency_eligible(
            prepared,
            folds,
            state.plans,
            model=self.msm,
            hazard=self.survival_model == "hazard",
            outcome_learner=learners["outcome"],
            pseudo_learner=learners["pseudo"],
        ):
            roles = self._plan_roles()
            horizon = state.horizons[-1]
            for plan in state.plans:
                for key, _, count in plan_recursion(
                    prepared,
                    plan.masks(prepared),
                    horizon=horizon,
                    cause=None,
                    scaler=state.scaler,
                    outcome_learner=learners["outcome"],
                    pseudo_learner=learners["pseudo"],
                    counter=nominal,
                ):
                    role, label = roles[key]
                    builder.add(
                        role,
                        "frequency-weighted regression, per bootstrap replicate and the "
                        "identity check",
                        label,
                        # The identity resample's replicate checks the fast path first.
                        count.scaled(replicates + 1),
                        upper=(
                            "a frequency-weighted replicate's regression fits nothing when its "
                            "target is one value on the rows the resample holds"
                        ),
                        min_fits=0,
                    )
            return
        draws = len(state.draws)
        for _ in range(draws):
            self._plan_draw(
                state,
                plans,
                unresolved,
                folds,
                learners,
                nominal,
                builder,
                replicates=replicates,
            )
        if state.tuned_folds is not None:
            per = 0 if folds.is_single else folds.n_folds
            count = plan_tuned_fits(state.regimens, prepared, folds, nominal_folds=per)
            builder.add(
                "tuner",
                "tuned cap fitted on every row at risk and per fold, per bootstrap replicate",
                _tuner_label(state.regimens),
                count.scaled(replicates),
                upper="bootstrap replicates are counted at their nominal folds",
                min_fits=0,
            )

    def _hazard_block(
        self,
        prepared: LongitudinalData,
        plans: tuple[Plan, ...],
        levels: tuple[Plan, ...],
        folds: Folds,
        *,
        learners: tuple[Learner, Learner, Learner, Learner, Learner | None],
        horizons: tuple[int, ...],
        bounds: tuple[float, float],
        targeting: dict[str, Any],
        replay_recipe: _LongitudinalReplayRecipe,
        node_bounds: dict[str | None, dict[int, NodeBound]] | None,
        separable: tuple[SeparablePlan, ...],
        msm: RegimenMSM | None = None,
    ) -> _HazardBlock:
        """Fit the mechanism and the initial hazards of one draw, and target the hazards.

        The block of a ``survival_model="hazard"`` draw, from the mechanism fit through
        :func:`_run_hazard`.  :class:`~cleverly.longitudinal.collaborative.SurvivalCTMLE`
        replaces it with its collaborative selection.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        levels : tuple of Plan
            One static plan per treatment level.
        folds : Folds
            The realized outer split.
        learners : tuple
            The resolved outcome, pseudo-outcome, treatment, censoring and competing learners.
        horizons : tuple of int
            The reported horizons.
        bounds : tuple of float
            The cumulative mechanism bounds.
        targeting : dict
            The fluctuation settings of :meth:`_targeting`, with the node bounds.
        replay_recipe : _LongitudinalReplayRecipe
            The draw's replay recipe before the mechanism fit.
        node_bounds : dict or None
            The resolved hazard-scale node bounds.
        separable : tuple of SeparablePlan
            The separable interventions.
        msm : RegimenMSM or None, default None
            The evaluated working model, ``None`` without one.

        Returns
        -------
        _HazardBlock
            The mechanism, the fits, the initial hazards, the recipe, the plans, the
            parametric flag and any working-model projections.
        """
        outcome_learner, pseudo_learner, treatment_learner, censoring_learner, competing = learners
        mechanism = self._fit_mechanism(
            prepared,
            (*plans, *levels),
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing,
            folds=folds,
        )
        parametric = self._parametric(outcome_learner, pseudo_learner, mechanism, horizons, plans)
        replay_recipe = replace(replay_recipe, parametric=parametric)
        # A modified treatment policy's ratio numerator reads the fitted mechanism, so it is
        # attached to its plan here, once per draw, from that draw's out-of-fold fit.  The
        # replay recipe holds the attached plans, because a truncation replay reuses this
        # mechanism.
        plans = attach_policy_numerators(plans, mechanism.policy_numerators)
        if any(plan.has_mtp for plan in plans):
            replay_recipe = replace(replay_recipe, plans=_frozen_plans(plans))
        if self.ratio_trim is not None:
            # One trim per plan over the pooled out-of-fold ratios, attached to the mechanism
            # so that every reader of the cumulative product, a truncation replay included,
            # divides by the same trimmed ratio.
            mechanism = replace(
                mechanism, ratio_trims=trim_ratios(prepared, plans, mechanism, self.ratio_trim)
            )
        algorithm: HazardAlgorithm = "one_step" if self.targeting == "one_step" else "per_horizon"
        if later_covariates(prepared):
            # Covariates after baseline: one backward pass per regimen, on a held design (X70
            # part (b1)) or a treatment at several nodes (part (b2)).  The
            # refusals H28-H31 keep the per-horizon algorithm, msm=, a declared stopping rule
            # and every replay away from it, and the separable refusal keeps a separable regimen.
            if msm is not None or separable:
                raise RuntimeError(
                    "a hazard fit with covariates after baseline reached the backward pass "
                    "with msm= or a separable regimen, which its refusals keep away"
                )
            initial, walked = target_time_varying(
                prepared,
                plans,
                levels,
                mechanism,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                folds=folds,
                horizons=horizons,
                g_bounds=bounds,
                alpha=targeting["alpha"],
                tol=targeting["tol"],
                step_size=self.step_size,
                iterate=targeting["iterate"],
                node_bounds=hazard_bounds(
                    node_bounds, prepared.n_times, prepared.cause_labels or (None,)
                ),
                n_jobs=self.n_jobs,
            )
            replay_recipe = replace(
                replay_recipe,
                omissions=(),
                hazard=_HazardReplay(
                    _frozen_plans(levels),
                    algorithm,
                    float(self.step_size),
                    targeting["alpha"],
                    targeting["max_iter"],
                    targeting["tol"],
                ),
            )
            fits = _with_trims(
                {
                    _fit_key(label, cause, horizon, True): fit
                    for (label, cause, horizon), fit in walked.items()
                },
                mechanism,
            )
            return _HazardBlock(mechanism, fits, initial, replay_recipe, plans, parametric, ())
        initial = fit_hazards(
            prepared,
            levels,
            learner=outcome_learner,
            folds=folds,
            n_jobs=self.n_jobs,
            hazard_pooling=self.hazard_pooling,
            # A separable fit fits its declared first cause first, so the second cause's
            # pseudo-hazard is its hazard among those free of the first.
            cause_order=(None if not separable else (separable[0].first, 1 - separable[0].first)),
            slots=tuple(
                slots for plan in plans if (slots := mtp_slots(prepared, plan)) is not None
            ),
        )
        # A hazard replay refits no learner, so the learner audit does not apply to it.
        replay_recipe = replace(
            replay_recipe,
            omissions=(),
            hazard=_HazardReplay(
                _frozen_plans(levels),
                algorithm,
                float(self.step_size),
                targeting["alpha"],
                targeting["max_iter"],
                targeting["tol"],
                separable,
            ),
        )
        fits, msm_fits = _run_hazard(
            prepared,
            plans,
            levels,
            mechanism,
            initial,
            horizons=horizons,
            g_bounds=bounds,
            alpha=targeting["alpha"],
            algorithm=algorithm,
            max_iter=targeting["max_iter"],
            tol=targeting["tol"],
            step_size=self.step_size,
            node_bounds=node_bounds,
            stopping=targeting["stopping"],
            step_bound=targeting["step_bound"],
            step_search=targeting["step_search"],
            iterate=targeting["iterate"],
            separable=separable,
            msm=msm,
            cross_fitted=not folds.is_single,
        )
        return _HazardBlock(mechanism, fits, initial, replay_recipe, plans, parametric, msm_fits)

    def _draw_status(
        self,
        prepared: LongitudinalData,
        folds: Folds,
        parametric: bool,
        mechanism: Mechanism,
    ) -> InferenceStatus:
        """The fit status every estimate of one draw starts from.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        folds : Folds
            The realized outer split.
        parametric : bool
            Whether every regression the estimator reads is a GLM.
        mechanism : Mechanism
            The draw's mechanism, with any ratio trim attached.

        Returns
        -------
        str
            :func:`_inference_status`, then :func:`_trimmed_status`.
        """
        return _trimmed_status(
            _inference_status(
                prepared,
                folds,
                estimator=self._estimator,
                parametric=parametric,
                repeated=getattr(self, "repeats", 1) != 1,
            ),
            mechanism,
        )

    @in_fit_cache
    def _fit_draw(
        self,
        prepared: LongitudinalData,
        plans: tuple[Plan, ...],
        folds: Folds,
        seed: int | None,
        *,
        learner_seed: int | None,
        scaler: OutcomeScaler,
        bounds: tuple[float, float],
        horizons: tuple[int, ...],
        model: RegimenMSM | None,
        reference: RegimenSpec,
        classification: Classification | None = None,
        node_bounds: dict[str | None, dict[int, NodeBound]] | None = None,
        separable: tuple[SeparablePlan, ...] = (),
        boundary_reach: str | None = None,
    ) -> _DrawOutcome:
        """One complete single-draw fit at one fold assignment.

        Every learner is resolved at ``learner_seed``.  The draw fits its own mechanism, its
        own training-fold mechanisms on a cross-fitted SDR or IPSI fit, its own recursion or
        hazard targeting, and its own estimates, so each in-fit contrast is formed inside the
        draw.

        Returns
        -------
        _DrawOutcome
            The draw, the parameter index, the plans with any policy numerator attached, the
            draw's fit status, and the estimates before an isotonic projection.
        """
        outcome_task = "classification" if prepared.family == "binomial" else "regression"
        outcome_learner = resolve_learner(
            self.outcome_learner,
            task=outcome_task,  # type: ignore[arg-type]
            n_folds=self.learner_folds,
            random_state=learner_seed,
        )
        pseudo_learner = self._pseudo_learner(learner_seed)
        # A learned regimen learns each fold's rule sequence before the mechanism is fitted, because
        # the mechanism is evaluated at each row's own learned rule (X11 (b)).
        rules: LearnedRules | None = None
        learned_record: LearnedRegimenRecord | None = None
        if any(isinstance(plan.regimen, LearnedRegimen) for plan in plans):
            (plan,) = plans
            rules = learn_fold_rules(
                prepared,
                plan,
                folds=folds,
                scaler=scaler,
                outcome_learner=outcome_learner,
                pseudo_learner=pseudo_learner,
                n_jobs=self.n_jobs,
                bounds=None if node_bounds is None else node_bounds.get(None),
            )
            plans = (plan.with_assignment(rules.stitched()),)
            # The record reads only the panel, the plan's label and masks, and the rules, none of
            # which the rest of the fit changes, so it is built here; the recursion then carries
            # only the codes and the split, not every fold's blips.
            learned_record = learned_regimen_record(prepared, plans[0], rules, seed=seed)
            rules = rules.codes_only()
        # Build this record before the first backward pass. It holds only cloneable
        # unfitted templates and the already-resolved plan matrices, never a fitted Q.
        targeting = self._targeting()
        targeting["node_bounds"] = node_bounds
        replay_recipe = replace(
            _replay_recipe(
                plans,
                outcome_learner,
                pseudo_learner,
                **targeting,
                n_jobs=self.n_jobs,
                estimator=self._estimator,
                normalization=self._normalization(),
            ),
            boundary_reach=boundary_reach,
        )
        hazard = self.survival_model == "hazard"
        # A hazard fit reads the censoring factors at every level of the baseline treatment,
        # so the shared mechanism fit is evaluated at one static plan per level as well.  A
        # continuous or mixed baseline node has no levels: its regimens are modified
        # treatment policies, each weighted at its own plan.
        levels: tuple[Plan, ...] = ()
        if hazard and is_multinode(prepared) and not later_covariates(prepared):
            # A design with a treatment at several nodes: one internal static plan per
            # treatment path of every regimen (X70 part (a)), at which the mechanism and the
            # hazards are evaluated.
            levels = path_slots(
                prepared,
                plans,
                max_memory_bytes=self.max_memory_bytes,
                trimmed=self.ratio_trim is not None,
            ).plans
        elif hazard and prepared.node_kind(1) == "categorical" and not is_multinode(prepared):
            levels = level_plans(prepared)
        # A multi-node design with covariates after baseline keeps no level plan: its backward
        # pass reads the mechanism at the regimens' plans only, and the hazards at each node's
        # own levels given the observed earlier treatments (X70 part (b2)).
        treatment_learner = resolve_learner(
            self.treatment_learner,
            task="classification",
            n_folds=self.learner_folds,
            random_state=learner_seed,
        )
        censoring_learner = resolve_learner(
            self.censoring_learner,
            task="classification",
            n_folds=self.learner_folds,
            random_state=learner_seed,
            fallback=self.treatment_learner,
        )
        competing_learner = (
            None
            if self.competing_learner is None
            else resolve_learner(
                self.competing_learner,
                task="classification",
                n_folds=self.learner_folds,
                random_state=learner_seed,
            )
        )
        initial: InitialHazards | None = None
        joint: JointFit | None = None
        msm_fits: tuple[MSMRegimenFit, ...]
        fold_mechanisms: tuple[FoldMechanism, ...] = ()
        at_risk_mechanism: Mechanism | None = None
        if hazard and rules is None:
            # The mechanism fit, the initial hazards and the targeting of a hazard fit, as one
            # block that a collaborative survival fit replaces (X91 part (b)).
            block = self._hazard_block(
                prepared,
                plans,
                levels,
                folds,
                learners=(
                    outcome_learner,
                    pseudo_learner,
                    treatment_learner,
                    censoring_learner,
                    competing_learner,
                ),
                horizons=horizons,
                bounds=bounds,
                targeting=targeting,
                replay_recipe=replay_recipe,
                node_bounds=node_bounds,
                separable=separable,
                msm=model,
            )
            mechanism, fits, initial = block.mechanism, block.fits, block.initial
            replay_recipe, plans, parametric = block.replay_recipe, block.plans, block.parametric
            msm_fits = block.msm_fits
            at_risk_mechanism = block.at_risk_mechanism
        else:
            supplied: dict[str, Any] = {}
            if self.joint_learner is not None:
                # One network per outer fold gives every cell's untargeted initial fit and the
                # mechanism factors no explicit learner fits (:mod:`cleverly.longitudinal.joint`).
                joint = joint_fold_fits(
                    prepared,
                    plans,
                    horizons,
                    folds=folds,
                    learner=self.joint_learner,
                    scaler=scaler,
                    learner_seed=learner_seed,
                    n_jobs=self.n_jobs,
                    supply_treatment=self.treatment_learner is None,
                    supply_censoring=self.censoring_learner is None,
                    stack=(
                        StackSpec(
                            outcome_learner,
                            pseudo_learner,
                            # Only LTMLE reaches the stack, and it carries ``alpha``.
                            cast(Any, self).alpha,
                        )
                        if self.joint_initial == "stack"
                        else None
                    ),
                )
                supplied["supplied"] = joint.supplied
                # A truncation replay re-targets the draw's retained stitched initials
                # (`LongitudinalRepeat.joint`) and fits no network, as on the hazard path.
                replay_recipe = replace(replay_recipe, omissions=())
            mechanism = self._fit_mechanism(
                prepared,
                (*plans, *levels),
                treatment_learner=treatment_learner,
                censoring_learner=censoring_learner,
                competing_learner=competing_learner,
                folds=folds,
                **supplied,
            )
            parametric = self._parametric(
                outcome_learner, pseudo_learner, mechanism, horizons, plans
            )
            replay_recipe = replace(replay_recipe, parametric=parametric)
            # A modified treatment policy's ratio numerator reads the fitted mechanism, so it is
            # attached to its plan here, once per draw, from that draw's out-of-fold fit.  The
            # replay recipe holds the attached plans, because a truncation replay reuses this
            # mechanism.
            resolved = plans
            plans = attach_policy_numerators(plans, mechanism.policy_numerators)
            if any(plan.has_mtp for plan in plans):
                replay_recipe = replace(replay_recipe, plans=_frozen_plans(plans))
            # A cross-fitted SDR fold reads its own mechanism at its training rows, so each
            # fold fits one on those rows alone (the training-fold recursion).  The out-of-fold
            # mechanism above is what the result reports and what a held-out row divides by.
            if self._estimator in ("sdr", "ipsi") and not folds.is_single:
                fold_mechanisms = fit_fold_mechanisms(
                    prepared,
                    resolved,
                    treatment_learner=treatment_learner,
                    censoring_learner=censoring_learner,
                    competing_learner=competing_learner,
                    folds=folds,
                    density_bins=self.density_bins,
                    ratio=self._route,
                    hazard_pooling=self.hazard_pooling,
                    n_jobs=self.n_jobs,
                )
            if self.ratio_trim is not None:
                # One trim per plan over the pooled out-of-fold ratios, attached to the mechanism
                # so that every reader of the cumulative product, a truncation replay included,
                # divides by the same trimmed ratio.
                mechanism = replace(
                    mechanism, ratio_trims=trim_ratios(prepared, plans, mechanism, self.ratio_trim)
                )
            if rules is not None:
                (plan,) = plans
                fits = {
                    _fit_key(plan.label, None, plan.values.shape[1], False): _with_node_ratio(
                        fit_learned_regimen(
                            prepared,
                            plan,
                            mechanism,
                            rules,
                            treatment_learner=treatment_learner,
                            censoring_learner=censoring_learner,
                            outcome_learner=outcome_learner,
                            pseudo_learner=pseudo_learner,
                            scaler=scaler,
                            g_bounds=bounds,
                            alpha=targeting["alpha"],
                            max_iter=targeting["max_iter"],
                            tol=targeting["tol"],
                            n_jobs=self.n_jobs,
                            stopping=targeting["stopping"],
                            step_bound=targeting["step_bound"],
                            step_search=targeting["step_search"],
                            iterate=targeting["iterate"],
                            node_bounds=None if node_bounds is None else node_bounds.get(None),
                        ),
                        None,
                        mechanism,
                    )
                }
                msm_fits = ()
            else:
                fits, msm_fits = self._recursion(
                    prepared,
                    plans,
                    mechanism,
                    msm=model,
                    horizons=horizons,
                    outcome_learner=outcome_learner,
                    pseudo_learner=pseudo_learner,
                    folds=folds,
                    scaler=scaler,
                    g_bounds=bounds,
                    **targeting,
                    n_jobs=self.n_jobs,
                    estimator=self._estimator,
                    fold_mechanisms=fold_mechanisms,
                    normalization=self._normalization(),
                    parametric=parametric,
                    gformula=self._gformula_settings(prepared),
                    fold_first=self._fold_first,
                    joint=None if joint is None else joint.stitched,
                )
        if rules is None and self._estimator != "parametric_gformula":
            fits, msm_fits = with_unseen_histories(
                prepared,
                plans,
                mechanism,
                fits,
                msm_fits,
                regressions=self._estimator != "ipw",
                initial=initial,
                node_bounds=hazard_bounds(
                    node_bounds, prepared.n_times, prepared.cause_labels or (None,)
                )
                if hazard
                else None,
            )
        parametric = self._simulated_parametric(parametric, fits)
        status = self._draw_status(prepared, folds, parametric, mechanism)
        floor_family = longitudinal_floor_family(
            self._estimator,
            cross_fitted=not folds.is_single,
            repeated=getattr(self, "repeats", 1) != 1,
        )
        scope = FloorScope(
            family=floor_family,
            design=panel_design(prepared),
            policy_route=self.ratio_route(prepared).route,
            measured_curve=self.survival_model == "iterated_mean" and not self.isotonic,
            measured_bounds=measured_cumulative_bounds(prepared, bounds),
        )
        if self._prefix_pair is not None:
            replay_recipe = replace(replay_recipe, prefix_pair=self._prefix_pair)
        truncation = self._truncation_mode()
        if model is None and truncation != "off":
            fits = with_omission_errors(prepared, fits, plans, mechanism, bounds)
        if self._check_levels and model is None:
            fits = _with_levels(prepared, fits, plans)
        unprojected_fits = fits
        moves: tuple[tuple[str, str | None, int, float, float], ...] = ()
        if self.isotonic:
            replay_recipe = replace(replay_recipe, isotonic=True)
            fits, moves = _project_fits(fits)
        policy = (
            _policy_matrix(prepared, fits, plans, mechanism, seed=learner_seed)
            if self.variance == "policy_weighted"
            else None
        )
        with phase("influence_curve"):

            def report(columns: Mapping[str, RegimenFit], levels: bool) -> _Reported:
                # Compare the actual policies, including tilted draws. Only a declared
                # policy removes the fixed arms from the g-formula cluster count.
                record_fits = columns
                if self._estimator == "parametric_gformula":
                    policies = {plan.label for plan in plans if plan.has_policy}
                    columns = {
                        key: fit if fit.regimen.label in policies else replace(fit, policy=())
                        for key, fit in columns.items()
                    }
                return (
                    _estimates(
                        prepared,
                        columns,
                        scaler,
                        reference,
                        record_fits=record_fits,
                        alpha_sig=self.alpha_sig,
                        inference=status,
                        classification=classification,
                        policy=policy,
                        unpooled_hazard=self.hazard_pooling == "node",
                        screen_levels=(
                            type(self) is LTMLE
                            and replay_recipe.estimator == "tmle"
                            and not self.isotonic
                            and learned_record is None
                            and getattr(self, "repeats", 1) == 1
                        ),
                        plans=plans,
                        mechanism=mechanism,
                        bounds=bounds,
                        boundary_reach=boundary_reach,
                        scope=scope,
                        truncation=truncation,
                    )
                    if model is None
                    else _msm_estimates(
                        prepared,
                        msm_fits,
                        engine=self._estimator,
                        level_plans=plans if levels else (),
                        diagnostic=None
                        if truncation == "off"
                        else (scaler, plans, mechanism, bounds, self._prefix_pair),
                        alpha_sig=self.alpha_sig,
                        inference=status,
                        classification=classification,
                        scope=scope,
                        corrected=self.cluster_variance != "jackknife"
                        and self.replicate_variance != "refit",
                    )
                )

            reported = report(fits, self._check_levels)
            if self._refit_route() and (
                reported.level_details or any(f._level_hits for f in fits.values())
            ):
                # Keep the original columns of the refit cross-product. Even dropping
                # a single column can change BLAS rounding on another diagonal.
                before = report({key: replace(f, _level_hits=()) for key, f in fits.items()}, False)
                columns = {
                    key: item
                    for key, item in before.estimates.items()
                    if reads_refits(item) and not reads_refits(reported.estimates[key])
                }
                if columns:
                    reported = replace(reported, refit_columns=columns)
            # The band is built at the unprojected levels, and each curve's limits are then
            # projected (Westling et al. 2020, Theorem 1 (iv)).
            unprojected = (
                _estimates(
                    prepared,
                    unprojected_fits,
                    scaler,
                    reference,
                    plans=plans,
                    mechanism=mechanism,
                    bounds=bounds,
                    alpha_sig=self.alpha_sig,
                    inference=status,
                    classification=classification,
                    boundary_reach=boundary_reach,
                    scope=scope,
                    truncation=truncation,
                ).estimates
                if moves
                else None
            )
        reported = _with_incidence(prepared, reported, msm_fits)
        draw = LongitudinalRepeat(
            folds=folds,
            seed=seed,
            fits=fits,
            mechanism=mechanism,
            estimates=reported.estimates,
            replay_recipe=replay_recipe,
            msm_fits=msm_fits,
            fold_mechanisms=fold_mechanisms,
            isotonic_moves=moves,
            initial_hazards=initial,
            learned_regimen=learned_record,
            joint=None if joint is None else replace(joint, supplied=None),
            at_risk_mechanism=at_risk_mechanism,
        )
        return _DrawOutcome(
            draw,
            reported.index,
            plans,
            status,
            unprojected,
            reported,
            (outcome_learner, pseudo_learner, treatment_learner, censoring_learner),
            hazard,
        )

    @carries_threads
    def _attach_bootstrap(
        self,
        result: LongitudinalResult,
        prepared: LongitudinalData,
        folds: Folds,
        plans: Sequence[Plan],
        *,
        model: Any,
        hazard: bool,
        contributors: Mapping[str, tuple[RegimenFit, ...]],
        learners: tuple[Learner, Learner, Learner, Learner],
        g_bounds: tuple[float, float],
        classification: Classification | None,
        status: InferenceStatus,
        widths: _FitWidths | None,
    ) -> LongitudinalResult:
        """Run the full-refit bootstrap and attach its intervals and band to ``result``.

        The replicates take the frequency-weighted fast path
        (:class:`~cleverly.longitudinal.frequency.FrequencyReplicate`) when the fit is
        eligible for it, and a materialized refit otherwise.  Both read the same row index
        per replicate, so the choice moves no draw beyond rounding.
        """
        fast = self._frequency_replicate(
            prepared,
            folds,
            plans,
            model=model,
            hazard=hazard,
            contributors=contributors,
            learners=learners,
            g_bounds=g_bounds,
            names=tuple(result.estimates),
        )
        if fast is not None and not _replicates_the_fit(fast, result, prepared.n):
            # A setting the count-weighted replicate does not reproduce: refit instead.
            fast = None
        # Spawned from ``random_state`` inside the run, so the stream draws nothing the fit
        # used: its split and its multiplier band are unchanged.
        if fast is not None:
            bootstrap = run_index_bootstrap(
                prepared,
                fast,
                n_replicates=self.n_bootstrap,
                _targets=tuple(result.estimates)
                if self.bootstrap_interval == "percentile"
                else None,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        else:
            bootstrap = run_bootstrap(
                prepared,
                functools.partial(self._bootstrap_estimates, g_bounds=g_bounds),
                n_replicates=self.n_bootstrap,
                _targets=tuple(result.estimates)
                if self.bootstrap_interval == "percentile"
                else None,
                resampling=self.bootstrap_resampling,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
        # Percentile eligibility depends on each target's finite draws. Keep
        # the original first-success candidates for the separate band below.
        result = attach_bootstrap(
            result,
            bootstrap,
            classification=classification,
            interval=self.bootstrap_interval,
        )
        targets = result._targets()
        result = replace(
            result,
            estimates={
                name: with_bootstrap_target_check(estimate, targets.get(name))
                for name, estimate in result.estimates.items()
            },
        )
        if widths is not None:
            # The regressions of the fit itself: no replicate reads a width.
            result = replace(result, estimates=widths.label(result.estimates))
        # An estimate that adds the boundary-node supplement stays out of the bootstrap band:
        # every resample keeps its flagged node's one value, as for the multiplier band.
        banded = {
            name: estimate
            for name, estimate in result.estimates.items()
            if estimate.supplies_inference
            and not estimate._restored
            and estimate.node is None
            and name in bootstrap.std_errors
            and (bootstrap._first_success is None or name in bootstrap._first_success)
        }
        # As for the multiplier band, no source gives a t-calibrated joint band, and a family
        # with a constant arm cell builds none.
        if (
            not self.simultaneous
            or len(banded) < 2
            or has_t_reference(banded)
            or constant_arm_members(result.estimates)
        ):
            return result
        band = bootstrap_band(
            result.bootstrap if result.bootstrap is not None else bootstrap,
            {name: estimate.psi for name, estimate in banded.items()},
            {name: estimate.plugin_std_error for name, estimate in banded.items()},
            alpha=self.alpha_sig,
            support=_flag_band(
                band_support(
                    classification,
                    status,
                    (estimate.support._ordinary for estimate in banded.values()),
                    kind="bootstrap_band",
                    targets=(targets.get(name) for name in banded),
                ),
                banded.values(),
            ),
        )
        return replace(result, bootstrap_band=band)

    def _frequency_eligible(
        self,
        prepared: LongitudinalData,
        folds: Folds,
        plans: Sequence[Plan],
        *,
        model: Any,
        hazard: bool,
        outcome_learner: Learner,
        pseudo_learner: Learner,
    ) -> bool:
        """Whether the bootstrap replicates may take the frequency-weighted fast path.

        :meth:`_frequency_replicate` and :meth:`_plan_bootstrap` read it.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        folds : Folds
            The realized outer split.
        plans : sequence of Plan
            The resolved plans.
        model : object
            The working model, ``None`` without one.
        hazard : bool
            Whether the fit is a hazard fit.
        outcome_learner : Learner
            The resolved outcome learner.
        pseudo_learner : Learner
            The resolved pseudo-outcome learner.

        Returns
        -------
        bool
            Whether every condition of the fast path holds.
        """
        return bool(
            self._estimator in ("tmle", "sdr")
            and not hazard
            and not self.isotonic
            and self.node_bounds is None
            # The trim threshold is a quantile of each replicate's own ratios, which the
            # count-weighted replicate does not recompute (X164-F1).
            and self.ratio_trim is None
            # Another stopping rule reads a stop context of the replicate's own rows.
            and self._targeting().get("stopping", "relative") == "relative"
            and model is None
            and folds.is_single
            and prepared.cluster is None
            and self.bootstrap_resampling in ("auto", "iid")
            and not prepared.is_weighted
            and not prepared.reports_curve
            and not prepared.is_survival
            and not prepared.is_repeated
            and not prepared.is_competing
            and not prepared.treatment_held
            and all(
                prepared.node_kind(time) == "categorical" for time in range(1, prepared.n_times + 1)
            )
            and _mechanism_declared(prepared)
            and not any(plan.has_tilt or plan.has_mtp for plan in plans)
            and all(
                frequency_exact(learner) and supports_sample_weight(learner)
                for learner in (outcome_learner, pseudo_learner)
            )
        )

    def _frequency_replicate(
        self,
        prepared: LongitudinalData,
        folds: Folds,
        plans: Sequence[Plan],
        *,
        model: Any,
        hazard: bool,
        contributors: Mapping[str, tuple[RegimenFit, ...]],
        learners: tuple[Learner, Learner, Learner, Learner],
        g_bounds: tuple[float, float],
        names: tuple[str, ...],
    ) -> FrequencyReplicate | None:
        """The frequency-weighted replicate of this fit, or ``None`` when it is not exact.

        The fast path covers an unclustered, unweighted, in-sample iterated-mean ``LTMLE``
        or ``SDR`` fit of one end-of-study horizon, with every treatment and censoring
        factor declared known, categorical treatment nodes, no tilt or modified treatment
        policy, and outcome and pseudo-outcome learners declared exact under frequency
        weights (:func:`~cleverly.longitudinal.frequency.frequency_exact`) that accept
        ``sample_weight``.  Every other fit takes the materialized refit.
        """
        outcome_learner, pseudo_learner, treatment_learner, censoring_learner = learners
        eligible = self._frequency_eligible(
            prepared,
            folds,
            plans,
            model=model,
            hazard=hazard,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
        )
        if not eligible:
            return None
        reported = []
        horizons: set[int] = set()
        for name, fits in contributors.items():
            horizons.update(fit.horizon for fit in fits)
            reference = fits[1].regimen.label if len(fits) > 1 else None
            reported.append(ReportedName(name, fits[0].regimen.label, reference))
        produced = tuple(item.name for item in reported)
        # The same names in another order would drop the fast path without a trace, so fail
        # loudly under ``python`` without ``-O``.
        assert produced == names or sorted(produced) != sorted(names), (
            "the contributors and the result list the same estimates in a different order"
        )
        if produced != names or len(horizons) != 1:
            return None
        regimens = tuple(plan.regimen for plan in plans)

        def resolve(data: LongitudinalData) -> tuple[tuple[Plan, ...], Mechanism]:
            resolved = resolve_plans(regimens, data)
            mechanism = fit_mechanism(
                data,
                resolved,
                treatment_learner=treatment_learner,
                censoring_learner=censoring_learner,
                folds=Folds.single(data.n),
                density_bins=self.density_bins,
                ratio=self._route,
            )
            return tuple(resolved), mechanism

        return FrequencyReplicate.build(
            prepared,
            resolve=resolve,
            names=reported,
            estimator=self._estimator,
            horizon=horizons.pop(),
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            g_bounds=g_bounds,
            q_bounds=self.q_bounds,
            targeting=self._targeting(),
        )

    def _replicate_estimator(self) -> _SequentialEstimator:
        """This estimator's settings for one bootstrap replicate.

        The same regimens, reference, horizons, working model, bounds and learner
        specifications, with no bootstrap, no simultaneous band and one worker.  Every
        learner is resolved and cloned again inside :meth:`fit`, so a replicate refits
        everything.
        """
        replicate = copy.copy(self)
        replicate.keep_learners = False
        replicate._record_support = False
        replicate._check_memory = False
        replicate.n_bootstrap = 0
        replicate.simultaneous = False
        replicate.n_jobs = 1
        # The fit adds each restricted mean's draws as its combination of the risks' draws.
        replicate.restricted_horizons = ()
        return replicate

    def ratio_route(self, data: LongitudinalData) -> RatioRoute:
        """The route this estimator estimates a policy ratio by on ``data``, and why.

        ``ratio=None`` resolves to the classifier when a node holds a continuous dose or a
        vector with one, and to the binned density otherwise, and in these cases even with
        such a node: ``density_bins`` set, a treatment learner that declares ``bin_design``,
        and an estimator that reads the density only.

        Parameters
        ----------
        data : LongitudinalData
            The prepared container.

        Returns
        -------
        RatioRoute
            The route and the rule that chose it.
        """
        if self.ratio is not None and self._resolved_reason != REQUESTED:
            # A resolved copy, as a result records it: the rule that chose its route.
            return RatioRoute(str(self.ratio), self._resolved_reason)
        dose = any(
            data.node_kind(time) in ("continuous", "mixed")
            for time in range(1, data.n_decisions + 1)
        )
        return resolve_ratio(
            self.ratio,
            policy_dose=dose,
            density_bins=self.density_bins,
            learner=self.treatment_learner,
            density_only=self._density_only_ratio,
        )

    def _resolved(self, data: LongitudinalData) -> _SequentialEstimator:
        """A copy of this estimator with ``ratio`` resolved on ``data``, so this instance
        keeps ``ratio=None`` and the result records the copy."""
        route = self.ratio_route(data)
        resolved = copy.copy(self)
        resolved.ratio = route.route
        resolved._resolved_reason = route.reason
        return resolved

    def _route_record(self) -> RatioRoute | None:
        """The resolved route this estimator fits by, or ``None`` before resolution."""
        if self.ratio is None:
            return None
        return RatioRoute(str(self.ratio), self._resolved_reason)

    @property
    def _route(self) -> str:
        """The resolved ``ratio``; a fit reads it only after :meth:`_resolved`."""
        return "density" if self.ratio is None else str(self.ratio)

    def _warn_dose_clusters(self, data: LongitudinalData) -> None:
        """Warn of isolated clusters among each continuous node's doses at risk.

        The rows at risk of node ``t`` are uncensored and event-free through ``t - 1`` and
        hold a treatment at ``t``; a row not at risk holds no dose, and its filler is never
        read.
        """
        doses: dict[str, FloatArray] = {}
        for time in range(1, data.n_decisions + 1):
            kind = data.node_kind(time)
            if kind not in ("continuous", "mixed"):
                continue
            rows = (
                data.node_present(time)
                & data.uncensored_through(time - 1)
                & data.event_free_through(time - 1)
            )
            if kind == "continuous":
                doses[data.decision_name(time)] = data.node_codes(time)[rows]
                continue
            values = data.node_values(time)
            for index, component in enumerate(data.node_components(time)):
                if not component.levels:
                    doses[f"{component.name} at node {time}"] = values[rows, index]
        warn_isolated_clusters(doses)

    def _refuse_restricted(self, prepared: LongitudinalData, horizons: Sequence[int]) -> None:
        """Refuse ``restricted_horizons=`` that this fit cannot sum, before any learner.

        The fit must report a risk curve, and every node below each restriction time must be
        one of its horizons.
        """
        refuse_curve_functional(prepared, msm=self.msm is not None, what="restricted_horizons=")
        for tau in self.restricted_horizons:
            node, _ = restriction(tau, prepared.n_times, prepared.time_grid, "RMST")
            missing = [t for t in range(1, node) if t not in horizons]
            if missing:
                shown = [
                    t if prepared.time_grid is None else prepared.time_grid[t - 1] for t in missing
                ]
                raise MethodConfigurationError(
                    f"restricted_horizons=({tau!r},) sums the risk at every grid time below "
                    f"it, and horizons= omits {shown}.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=f"Pass horizons=None, or add {shown} to horizons=.",
                )

    def _with_restricted(self, result: LongitudinalResult) -> LongitudinalResult:
        """``result`` with the restricted means of ``restricted_horizons=`` stored.

        Each is the existing sum of the reported risks (:meth:`LongitudinalResult.rmst`,
        :meth:`LongitudinalResult.rmtl`): the median over draws on a repeated fit, and the
        derived percentile interval on a bootstrapped one.  Every draw stores its own, and the
        bootstrap draws gain each one's linear combination of the risks' draws.  The names
        stay out of :attr:`LongitudinalResult.parameter_index`, which lists risks.
        """
        if not self.restricted_horizons:
            return result
        reference = result.config.reference
        labels = [plan.label for plan in result.config.regimens]
        labels += [plan.label for plan in result.config.separable]
        reported = {key[0] for key in result._levels()}
        labels = [label for label in dict.fromkeys(labels) if label in reported]
        causes: tuple[str | None, ...] = result.data.cause_labels or (None,)
        keys: list[tuple[RestrictedKey, tuple[float, ...]]] = []
        for tau in self.restricted_horizons:
            node, spacings = result._restriction(tau, "RMST")
            for versus in (None, reference):
                for label in labels:
                    if versus is not None and label == versus:
                        continue
                    keys.append(((label, versus, None, node, "rmst"), spacings))
                    for cause in causes:
                        keys.append(((label, versus, cause, node, "rmtl"), spacings))
        index: dict[str, RestrictedKey] = {}
        weights: dict[str, tuple[float, dict[str, float]]] = {}
        built: dict[str, ParameterEstimate] = {}
        for key, spacings in keys:
            name, combination, constant, scale = result._restricted_weights(key, spacings)
            estimate = result._linear(
                combination,
                constant=constant,
                name=name,
                scale=scale,
                support_kind="restricted_mean" if key[1] is None else "restricted_mean_difference",
                own_target=True,
            )
            built[name] = result._qualify_restricted(estimate, key, combination)
            index[name] = key
            weights[name] = (constant, combination)
        stored = replace(
            result,
            restricted_horizons=self.restricted_horizons,
            restricted_index=index,
            restricted_weights=weights,
        )
        estimates = {**result.estimates, **built}

        def with_restricted(draw: LongitudinalRepeat) -> LongitudinalRepeat:
            single = result.n_repeats == 1
            source = result.estimates if single else draw.estimates
            own = _own_estimates(draw)
            # A mean over a risk whose label the report replaced has a record of its own too.
            moved = {
                risk
                for risk in own
                if own[risk].support._ordinary != source[risk].support._ordinary
            }
            supports = {
                name: estimate.support._ordinary
                for name, estimate in (_restricted_estimates(stored, own) if moved else {}).items()
                if not moved.isdisjoint(weights[name][1])
            }
            estimates = {
                **draw.estimates,
                **(built if single else _restricted_estimates(stored, draw.estimates)),
            }
            replaced = {**draw.replaced_support, **supports}
            components = dict(draw.replaced_components)
            for name in built:
                parts = estimates[name].components
                if parts is None:
                    continue
                # A level copied into the contrast reads as the draw's own level does, and a
                # replay starts from the record that level had before the report's.
                copies = []
                for index, part in enumerate(parts):
                    if part.name in source and part.support == source[part.name].support:
                        support = draw.estimates[part.name].support
                        original = replaced.get(part.name, support)
                        if original != support:
                            components[name, index] = original
                        part = replace(part, support=support)
                    copies.append(part)
                estimates[name] = replace(estimates[name], components=(copies[0], copies[1]))
            return replace(
                draw,
                estimates=estimates,
                replaced_support=replaced,
                replaced_components=components,
            )

        repeats = tuple(with_restricted(draw) for draw in result._repeats)
        bootstrap = result.bootstrap
        if bootstrap is not None:
            draws = dict(bootstrap.draws)
            for name, (constant, combination) in weights.items():
                matrix = np.column_stack(
                    [np.asarray(draws[risk], dtype=float) for risk in combination]
                )
                draws[name] = constant + matrix @ np.asarray(list(combination.values()))
            bootstrap = replace(bootstrap, draws=draws)._with_marks(
                {name: estimate.bootstrap for name, estimate in built.items()}
            )
        return replace(stored, estimates=estimates, _repeats=repeats, bootstrap=bootstrap)

    def _refit_template(self) -> _SequentialEstimator:
        """The configuration a result keeps, so that a refutation can refit it.

        A copy, so a later change to this instance does not change what the result says it
        was fitted with. It runs no bootstrap and builds no simultaneous band, so a refit
        costs one fit, and it records no support classification. It holds no frozen split,
        and no study's reported rows, since a refit returns every row it builds.
        """
        template = copy.copy(self)
        # A refit is not the reported fit: it keeps no learners.
        template._defer_inner_warning = False
        template.keep_learners = False
        template._record_support = False
        template._reported_rows = None
        template.n_bootstrap = 0
        template.simultaneous = False
        # A refit under the fit's seeds draws its splits again, unless a caller gave them.
        template._ran_given_folds = self._frozen_folds is not None
        template._frozen_folds = None
        template._frozen_seeds = None
        return template

    def _frozen_template(self, bounds: tuple[float, float]) -> _SequentialEstimator:
        """:meth:`_refit_template` holding the cumulative bound this fit resolved.

        ``g_bounds`` keeps the user's value, so the repr and ``get_params`` still say
        ``"auto"``; a refit, a truncation-curve replay or a derived contrast reads the pair.
        """
        template = self._refit_template()
        template._frozen_g_bounds = bounds
        template._keeps_frozen_g_bounds = False
        # An internal fit lifts the fold floor on its own copy. A user's refit meets it again.
        vars(template).pop("_exempt_fold_floor", None)
        return template

    def _cumulative_bounds(self, data: LongitudinalData) -> tuple[float, float]:
        """The cumulative ``(lower, upper)`` bound this estimator fits ``data`` with.

        ``"auto"`` resolves at the Kish effective size of ``data``, unless a parent fit froze
        its resolved pair (:attr:`_frozen_g_bounds`) on a copy that keeps it
        (:attr:`_keeps_frozen_g_bounds`); an explicit bound is validated as given.  The
        template a result stores holds the pair without keeping it, so a fresh :meth:`fit` of
        ``result.estimator`` resolves again while the template itself stays unchanged.
        """
        if (
            self._keeps_frozen_g_bounds
            and self._frozen_g_bounds is not None
            and isinstance(self.g_bounds, str)
        ):
            return self._frozen_g_bounds
        return resolve_cumulative_g_bounds(self.g_bounds, data.effective_n)

    def _truncation_mode(self) -> str:
        """The ``truncation`` mode of :func:`_estimates` for this estimator's fits.

        ``"auto"`` for LTMLE and SDR under ``g_bounds="auto"``, ``"fixed"`` for them under a
        numeric bound, and ``"off"`` for every other estimator.  ``SurvivalCTMLE`` and a
        ``SurvivalDRTMLE`` that runs its drift correction keep ``_estimator = "tmle"`` for the
        hazard machinery but read their own support engine, so they take ``"off"``: no study
        measured the status there.  ``SurvivalDRTMLE(guard=())`` runs hazard ``LTMLE`` and
        overrides this method to read the status as ``LTMLE`` does.
        """
        engine = getattr(self, "_support_engine", (self._estimator,))[0]
        if engine not in _TRUNCATION_ESTIMATORS:
            return "off"
        return "auto" if isinstance(self.g_bounds, str) else "fixed"

    @carries_threads
    @nested
    def refit(
        self,
        data: LongitudinalData,
        *,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int | None] | None = None,
    ) -> LongitudinalResult:
        """Run the whole fit again, nuisances included, on a prepared container.

        :func:`cleverly.validation.refute` calls this on a longitudinal result. It changes a
        column, draws units, or appends a covariate, and then refits. The estimator is not
        modified: every setting applies to a copy.

        Parameters
        ----------
        data : LongitudinalData
            The prepared container to fit, usually ``result.data`` with one array changed.
        random_state : int or None
            Seed of the refit. ``None`` keeps this estimator's own.
        frozen_folds : sequence of Folds or None
            One realized outer split per draw, for the rows of ``data``. The refit uses
            these labels instead of drawing a split. ``None`` draws the split as usual.
        frozen_seeds : sequence of int or None
            One seed per draw, replacing the seeds the fit would take from
            ``random_state``. A refit given the original draws' seeds and data with the same
            row count draws the original folds.

        Returns
        -------
        LongitudinalResult
            The result of the whole fit on ``data``.
        """
        estimator = self._refit_estimator(
            random_state=random_state, frozen_folds=frozen_folds, frozen_seeds=frozen_seeds
        )
        return estimator.fit(data)

    @carries_threads
    def _planned_refit(
        self,
        data: LongitudinalData,
        *,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int | None] | None = None,
        nominal: bool = False,
    ) -> PlannedFits:
        """The learner fits :meth:`refit` would make on the same arguments, counted unfitted.

        :func:`cleverly._planned_fits.refit_plan` reads it.  It refuses what :meth:`refit`
        refuses and previews the fit of the same configured copy.  ``nominal`` counts at the
        learners' nominal counts, as :meth:`_planned_fits` does.
        """
        estimator = self._refit_estimator(
            random_state=random_state, frozen_folds=frozen_folds, frozen_seeds=frozen_seeds
        )
        return estimator._planned_fits(data, nominal=nominal)

    @carries_threads
    def _refit_estimator(
        self,
        *,
        random_state: int | None,
        frozen_folds: Sequence[Folds] | None,
        frozen_seeds: Sequence[int | None] | None,
    ) -> _SequentialEstimator:
        """The configured copy :meth:`refit` fits, after the learned-regimen refusal."""
        refuse_learned_regimen_result(self, "a refit")
        estimator = self._refit_template()
        if random_state is not None:
            estimator.random_state = random_state
        if frozen_folds is not None:
            estimator._frozen_folds = tuple(frozen_folds)
            estimator._exempt_fold_floor |= isinstance(frozen_folds, _FitSplits)
        if frozen_seeds is not None:
            if frozen_folds is None:
                refuse_repeated_seeds(tuple(frozen_seeds))
            estimator._frozen_seeds = tuple(frozen_seeds)  # type: ignore[arg-type]
        # A refit of a result keeps the pair its parent resolved (:meth:`_frozen_template`).
        estimator._keeps_frozen_g_bounds = True
        return estimator

    def _bootstrap_estimates(
        self, data: LongitudinalData, *, g_bounds: tuple[float, float] | None = None
    ) -> dict[str, tuple[float, float]]:
        """One bootstrap replicate: a full refit on the resample.

        Runs the same path as :meth:`fit`, not :func:`_refit_bound`, which holds the
        mechanism and the folds fixed.

        Parameters
        ----------
        data : LongitudinalData
            The resampled container.
        g_bounds : tuple of float, optional
            The cumulative bound the parent fit resolved. The replicate fits at it, so a
            resample whose effective size differs does not resolve ``"auto"`` again.

        Returns
        -------
        dict of str to tuple of float
            The point estimate and the influence-curve standard error of every reported
            parameter.
        """
        replicate = self._replicate_estimator()
        if g_bounds is not None:
            replicate._frozen_g_bounds = g_bounds
            replicate._keeps_frozen_g_bounds = True
        with variance_refit():
            refit = replicate.fit(data)
        # The frequency fast path reads the curve alone.
        return {
            name: (estimate.psi, estimate._bootstrap_std_error())
            for name, estimate in refit.estimates.items()
        }

    # ------------------------------------------------------------- internals

    @staticmethod
    def _prepare(
        data: Any,
        *,
        outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated | None,
        treatment: str | Sequence[str] | None,
        baseline: Sequence[str] | None,
        time_varying: Sequence[Sequence[str]] | None,
        censoring: Sequence[str] | None,
        id: str | None,
        weights: str | None,
        weights_type: str,
        weights_estimated: bool,
        family: str,
        continuous_treatment: Sequence[str] | Mapping[str, Any] = (),
        treatment_probabilities: Any = None,
        censoring_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        dose_atoms: Mapping[str, Sequence[float]] | None = None,
    ) -> LongitudinalData:
        if isinstance(data, LongitudinalData):
            declared = {
                "outcome": outcome,
                "treatment": treatment,
                "baseline": baseline,
                "time_varying": time_varying,
                "censoring": censoring,
                "id": id,
                "weights": weights,
            }
            named = sorted(key for key, value in declared.items() if value is not None)
            if family != "auto":
                named.append("family")
            # The two that are not column names, and so cannot be caught by the ``is not
            # None`` sweep above: they say how a weight column is to be *read*, and a
            # container has already read it.
            if weights_type != "probability":
                named.append("weights_type")
            if weights_estimated:
                named.append("weights_estimated")
            if continuous_treatment:
                named.append("continuous_treatment")
            if dose_atoms:
                named.append("dose_atoms")
            if named:
                raise ValueError(
                    f"{named} cannot be combined with a LongitudinalData input; the node "
                    "ordering and the outcome family are already fixed by the container, "
                    "and passing them again cannot change them. Pass them to "
                    "LongitudinalData.from_frame, which is where the columns are read"
                )
            if treatment_probabilities is not None or censoring_probabilities is not None:
                return data.with_known_mechanisms(
                    treatment_probabilities=treatment_probabilities,
                    censoring_probabilities=censoring_probabilities,
                    mechanism_law=mechanism_law,
                )
            if mechanism_law is not None:
                raise ValueError(
                    "mechanism_law= at fit reads the treatment_probabilities= or "
                    "censoring_probabilities= passed beside it, and this call passes neither. "
                    "A declaration on the LongitudinalData carries its own mechanism_law."
                )
            return data
        if outcome is None or treatment is None or baseline is None:
            raise TypeError(
                "fitting from a dataframe needs outcome=, treatment= and baseline=; "
                "pass a LongitudinalData to supply them once"
            )
        return LongitudinalData.from_frame(
            data,
            outcome=outcome,
            treatment=treatment,
            baseline=baseline,
            time_varying=time_varying,
            censoring=censoring,
            id=id,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            family=family,
            continuous_treatment=continuous_treatment,
            treatment_probabilities=treatment_probabilities,
            censoring_probabilities=censoring_probabilities,
            mechanism_law=mechanism_law,
            dose_atoms=dose_atoms,
        )

    def _horizons(self, data: LongitudinalData) -> tuple[int, ...]:
        """Which nodes the fit reports a parameter at."""
        if not data.reports_curve:
            if self.horizons is not None:
                raise MethodConfigurationError(
                    "horizons= applies to a survival or a repeated outcome, and this fit has "
                    f"one end-of-study outcome ({data.outcome_name!r}), whose only horizon is "
                    "the end of the study.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=(
                        "Pass one event column per time point, outcome=[...], or a repeated "
                        "outcome, outcome=Repeated([...]), to report a curve."
                    ),
                )
            return (data.n_times,)
        if self.horizons is None:
            return tuple(range(1, data.n_times + 1))
        if data.time_grid is not None:
            return self._grid_horizons(data.time_grid)
        wanted = tuple(int(horizon) for horizon in self.horizons)
        if not wanted:
            raise ValueError("horizons= is empty; a fit reporting no parameter is not one")
        outside = sorted({h for h in wanted if not 1 <= h <= data.n_times})
        if outside:
            raise ValueError(
                f"horizons= names {outside}, which is outside 1..{data.n_times}; a "
                "horizon is one of the fit's own time points"
            )
        if len(set(wanted)) != len(wanted):
            raise ValueError(f"horizons= repeats a time point: {list(wanted)}")
        return tuple(sorted(wanted))

    def _grid_horizons(self, grid: tuple[float, ...]) -> tuple[int, ...]:
        """The node indices of ``horizons=`` on a fit with a time grid, which names grid times."""
        assert self.horizons is not None
        values = np.asarray(grid, dtype=float)
        wanted: list[int] = []
        for horizon in self.horizons:
            matches = np.flatnonzero(values == float(horizon))
            if isinstance(horizon, bool) or matches.size != 1:
                raise ValueError(
                    f"horizon {horizon!r} is not a reported grid time; this fit's grid is "
                    f"{', '.join(f'{g:g}' for g in grid)}"
                )
            wanted.append(int(matches[0]) + 1)
        if not wanted:
            raise ValueError("horizons= is empty; a fit reporting no parameter is not one")
        if len(set(wanted)) != len(wanted):
            raise ValueError(f"horizons= repeats a time point: {list(self.horizons)}")
        return tuple(sorted(wanted))

    @staticmethod
    def _warn_on_truncation(
        draws: Sequence[Mapping[str, RegimenFit]],
    ) -> None:
        """Warn once with every regimen/node whose scored rows are materially clipped.

        Of the out-of-fold mechanism, for the reason
        :meth:`LongitudinalResult._max_truncated` gives: this says how much of the mechanism
        the fit divided by the bounds moved.  On a repeated fit the share is the largest
        over the draws, and the warning names the draws that exceeded it.  The share decides no
        interval: the warning of the status names the estimates that lose theirs.
        """
        found: dict[tuple[str, int], tuple[float, bool]] = {}
        exceeded: dict[tuple[str, int], set[int]] = {}
        for index, fits in enumerate(draws, start=1):
            for fit in fits.values():
                for step in fit.scored_nodes:
                    bounded = fit.cumulative[:, step.time - 1][step.trained_on]
                    clipped = _clipped_prefix(
                        fit.cumulative_unbounded, fit.cumulative, step.time, step.trained_on
                    )
                    if not clipped.size:
                        continue
                    share = float(np.mean(clipped))
                    constant = bool(share == 1.0 and np.unique(bounded).size == 1)
                    key = (fit.regimen.label, step.time)
                    previous = found.get(key, (0.0, False))
                    found[key] = max(previous[0], share), previous[1] or constant
                    if share > _TRUNCATION_WARN_FRACTION:
                        exceeded.setdefault(key, set()).add(index)

        affected = [
            (label, time, share, constant)
            for (label, time), (share, constant) in sorted(found.items())
            if share > _TRUNCATION_WARN_FRACTION
        ]
        if not affected:
            return
        total = len(draws)

        def where(label: str, time: int) -> str:
            if total == 1:
                return ""
            listed = ", ".join(str(index) for index in sorted(exceeded[(label, time)]))
            return f" in draw(s) {listed} of {total}"

        details = "; ".join(
            f"{label} at t={time}: {share:.1%}"
            + where(label, time)
            + (
                " (the bounded cumulative probability, and hence the clever covariate, "
                "is constant on scored rows)"
                if constant
                else ""
            )
            for label, time, share, constant in affected
        )
        _warn(
            "Cumulative mechanism truncation exceeded 5% of scored rows: "
            f"{details}. The fit divides by the truncated weights; "
            "material truncation can trade reduced weight extremes for truncation bias and "
            "can make plug-in "
            "influence-curve inference unreliable."
            " Inspect "
            "res.diagnostics.support().to_frame(), report "
            "the configured bounds, and refit the full backward recursion under "
            "substantively justified alternatives.",
            PositivityWarning,
            stacklevel=3,
        )

    @staticmethod
    def _warn_on_at_risk_positivity(
        draws: Sequence[LongitudinalRepeat],
        lower: float,
        data: LongitudinalData,
        eliminated: bool = False,
    ) -> None:
        """Warn once for each plan node where many units at risk could not follow the plan.

        :meth:`_warn_on_truncation` reads the followers, who took an arm they were likely to
        take.  This reads every unit at risk at the node (:func:`at_risk_positivity`), as
        the point family's positivity warning reads every unit: a node where more than 5% of
        them have a probability of the plan's treatment, or of staying uncensored, below
        ``lower`` (:func:`~cleverly.longitudinal.sequential.at_risk_threshold`) is a node
        where the data hold almost no followers like them.  On a
        repeated fit the share is the largest over the draws.  A hazard fit reads its rows
        from ``data``, a policy node counts each level by the probability the plan gives it, a
        separable run names the level whose static arm a record reads, and
        a collaborative survival fit reads its draw's full-set candidate
        (:attr:`LongitudinalRepeat.at_risk_mechanism`).
        """
        found: dict[tuple[str, int, int, str], tuple[float, bool]] = {}
        drawn: set[tuple[str, int, int, str]] = set()
        exceeded: dict[tuple[str, int, int, str], set[int]] = {}
        memo: dict[Any, Any] = {}
        for index, draw in enumerate(draws, start=1):
            mechanism = draw.mechanism if draw.at_risk_mechanism is None else draw.at_risk_mechanism
            for fit in draw.fits.values():
                records = at_risk_positivity(fit, mechanism, lower, data, memo=memo)
                for record in records or ():
                    for part, share, known in (
                        ("treatment", record.treatment, record.treatment_known),
                        ("censoring", record.censoring, record.censoring_known),
                    ):
                        level = -1 if record.level is None else record.level
                        key = (fit.regimen.label, record.time, level, part)
                        found[key] = (max(found.get(key, (0.0, known))[0], share), known)
                        if record.drawn and part == "treatment":
                            drawn.add(key)
                        if share > _TRUNCATION_WARN_FRACTION:
                            exceeded.setdefault(key, set()).add(index)
        if not exceeded:
            return
        total = len(draws)
        details = []
        for label, time, level, part in sorted(exceeded):
            share, known = found[(label, time, level, part)]
            source = "a known" if known else "an estimated"
            what = (
                "the plan's treatment"
                if part == "treatment"
                else "staying uncensored and free of the eliminated events"
                if eliminated
                else "staying uncensored"
            )
            where = (
                ""
                if total == 1
                else " in draw(s) "
                + ", ".join(str(i) for i in sorted(exceeded[(label, time, level, part)]))
                + f" of {total}"
            )
            # A separable record's level is a code of the first node's levels, which only a
            # categorical node holds; any other node prints no arm rather than read them.
            arm = (
                _arm_phrase(data.treatment_levels[0][level])
                if level >= 0 and data.node_kind(1) == "categorical"
                else ""
            )
            details.append(
                f"plan {label!r} at t={time}{arm}: "
                + (
                    f"{share:.1%} of the treatments it gives there have {source} probability"
                    if (label, time, level, part) in drawn
                    else f"{share:.1%} have {source} probability of {what}"
                )
                + f" below {lower:.3g}{where}"
            )
        _warn(
            (
                "At some nodes the data hold almost no counterpart to a part of what a plan does "
                "there: "
                if drawn & exceeded.keys()
                else "Of the units still following a plan at a node, many have almost no chance of "
                "doing what the plan asks there: "
            )
            + "; ".join(details)
            + ". The data hold almost no followers like them, so the estimate rests on the "
            "outcome model's extrapolation for them, and its interval does not show that. "
            "Inspect res.diagnostics.support().to_frame(), column "
            "share_at_risk_below_bound, and consider a plan the data can support.",
            PositivityWarning,
            stacklevel=3,
        )

    def _bands(
        self,
        estimates: Mapping[str, ParameterEstimate],
        data: LongitudinalData,
        status: InferenceStatus,
        repeats: Sequence[LongitudinalRepeat] = (),
        multiplier_seed: int | None = None,
        classification: Classification | None = None,
        targets: Mapping[str, Target] = MappingProxyType({}),
    ) -> SimultaneousBands | None:
        """Joint bands over the reported parameters, when there is more than one.

        A fit declaring ``R`` regimens reports ``R`` means and ``R - 1`` contrasts, all
        correlated through the same influence curves -- which is the situation the bands
        exist for, and the reason they are on by default here as they are on a
        point-treatment fit.  One regimen reports one parameter, and a band over one
        estimand is its pointwise interval.

        A band is a joint confidence statement, so a fit that supplies no inference builds
        none, as :meth:`cleverly.TMLE.fit` builds none.  It is skipped rather than raised,
        because ``simultaneous`` defaults to ``True``: a raise would stop every default fit
        with few clusters.  :meth:`LongitudinalResult.summary` states the omission.
        ``status`` is the one the fit stamped on ``estimates``. ``classification`` gives the band
        its support: the row must license a ``band`` kind, and every estimate must be supported
        or the row must have measured the band over exactly these ``targets``.

        On a repeated fit the band is :func:`~cleverly.inference.multiplier.median_bands`:
        the median of the draws' critical values around the split-adjusted estimates, with
        the one ``multiplier_seed`` in every draw.
        """
        if not supplies_inference(status):
            return None
        # A parameter whose status withholds its interval, such as a constant-node risk, stays
        # out of the band, which is then a joint statement over the others. A parameter that
        # shows a labelled interval stays in, and its experimental label reaches the band.
        # The two exceptions of ``TMLE.fit`` hold here too: a constant arm cell skips the
        # band, and an estimate on or outside its range stays a member.
        if constant_arm_members(estimates):
            return None
        estimates = {
            name: estimate for name, estimate in estimates.items() if band_member(estimate)
        }
        if not self.simultaneous or len(estimates) < 2:
            return None
        # No source gives a t-calibrated joint band, so a fit whose estimates carry a
        # Student t reference builds none either, and the summary says so.
        if bars_default_band(estimates, self.band_reference):
            return None
        # A logit band needs every bounded estimate strictly inside its range; the summary
        # names the ones that are not.
        if out_of_range(estimates, self.band_scale):
            return None
        if len(repeats) > 1:
            bands = median_bands(
                [repeat.estimates for repeat in repeats],
                estimates,
                alpha=self.alpha_sig,
                n_replicates=self.n_multiplier,
                kind=self.multiplier_kind,  # type: ignore[arg-type]
                random_state=multiplier_seed,
                cluster=data.cluster,
                band_scale=self.band_scale,  # type: ignore[arg-type]
                band_reference=self.band_reference,  # type: ignore[arg-type]
            )
        else:
            bands = simultaneous_bands(
                estimates,
                alpha=self.alpha_sig,
                n_replicates=self.n_multiplier,
                kind=self.multiplier_kind,  # type: ignore[arg-type]
                random_state=self.random_state,
                cluster=data.cluster,
                band_scale=self.band_scale,  # type: ignore[arg-type]
                band_reference=self.band_reference,  # type: ignore[arg-type]
            )
        return replace(
            bands,
            support=_flag_band(
                band_support(
                    classification,
                    status,
                    (estimate.support._ordinary for estimate in estimates.values()),
                    options=(self.multiplier_kind, self.band_scale, self.band_reference),
                    draws=int(self.n_multiplier),
                    shape=band_shape(
                        weighted=data.is_weighted, repeated=len(repeats) > 1, cluster=data.cluster
                    ),
                    targets=(targets.get(name) for name in estimates),
                ),
                estimates.values(),
            ),
        )

    def _resolve_node_bounds(
        self, data: LongitudinalData, scaler: OutcomeScaler
    ) -> tuple[
        dict[str | None, dict[int, NodeBound]] | None,
        tuple[tuple[str | None, float, float, float], ...],
    ]:
        """Check the declared node bounds against the fit, before any learner.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel, whose grid and causes the keys must name.
        scaler : OutcomeScaler
            The outcome transformation, whose range the bounds must lie in.

        Returns
        -------
        resolved : dict or None
            The bound of each bounded node on the ``[0, 1]`` scale, by cause (``None`` for a
            fit without competing risks) and one-based node.  ``None`` when no node is bounded.
            A node whose bounds equal the outcome range is the shipped node and is left out.
            On a fit with ``survival_model="hazard"`` the bounds are on the hazard scale, and
            the range they must lie in is ``[0, 1]``.
        declared : tuple
            ``(cause, grid time, lower, upper)`` on the reported scale, in declaration order.

        Raises
        ------
        ValueError
            When a key is not a grid time or a declared cause, when ``lower >= upper``, or when
            a bound lies outside the outcome range.
        CapabilityError
            On a hazard fit, when a node bounds some causes and not others (R-i6), or when the
            upper bounds of a node sum to more than one (R-i2).
        """
        if self.node_bounds is None:
            return None, ()
        grid = (
            tuple(data.time_grid)
            if data.time_grid is not None
            else tuple(range(1, data.n_times + 1))
        )
        causes = tuple(data.cause_labels)
        if causes:
            entries: list[tuple[str | None, Any, Any]] = []
            for cause, mapping in self.node_bounds.items():
                if cause not in causes:
                    raise ValueError(
                        f"node_bounds names cause {cause!r}; this fit declared {list(causes)}"
                    )
                if not isinstance(mapping, Mapping):
                    raise ValueError(
                        f"node_bounds for cause {cause!r} must map grid times to (lower, upper) "
                        f"pairs; got {type(mapping).__name__}"
                    )
                entries.extend((cause, key, value) for key, value in mapping.items())
        else:
            entries = [(None, key, value) for key, value in self.node_bounds.items()]
        hazard = self.survival_model == "hazard"
        # A hazard is a probability, so a hazard fit reads its bounds on [0, 1] whatever the
        # outcome transformation is.
        low, high = (0.0, 1.0) if hazard else (float(scaler.lower), float(scaler.upper))
        resolved: dict[str | None, dict[int, NodeBound]] = {}
        declared: list[tuple[str | None, float, float, float]] = []
        by_node: dict[int, dict[str | None, tuple[float, float]]] = {}
        for cause, key, value in entries:
            node = next(
                (
                    index
                    for index, point in enumerate(grid, start=1)
                    if isinstance(key, (int, float, np.number)) and float(key) == float(point)
                ),
                None,
            )
            if node is None:
                raise ValueError(
                    f"node_bounds names grid time {key!r}, which is not a node of this fit; "
                    f"its grid is {list(grid)}"
                )
            try:
                lower, upper = (float(bound) for bound in value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"node_bounds at {key!r} must be a (lower, upper) pair of numbers; "
                    f"got {value!r}"
                ) from None
            if not lower < upper:
                raise ValueError(
                    f"node_bounds at {key!r} needs lower < upper; got ({lower!r}, {upper!r})"
                )
            if lower < low or upper > high:
                raise ValueError(
                    f"node_bounds at {key!r} lies outside the "
                    f"{'hazard' if hazard else 'outcome'} range [{low:g}, {high:g}]"
                )
            declared.append((cause, float(grid[node - 1]), lower, upper))
            by_node.setdefault(node, {})[cause] = (lower, upper)
            scaled = (
                (lower, upper)
                if hazard
                else (
                    float((lower - scaler.lower) / scaler.range),
                    float((upper - scaler.lower) / scaler.range),
                )
            )
            if scaled == (0.0, 1.0):
                continue
            resolved.setdefault(cause, {})[node] = NodeBound(
                lower=scaled[0],
                upper=scaled[1],
                time=key,
                reported=(lower, upper),
                outcome=scaler,
            )
        if hazard:
            check_hazard_node_bounds(by_node, grid, causes or (None,))
        return (resolved or None), tuple(declared)

    def _scaler(self, data: LongitudinalData) -> OutcomeScaler:
        """The outcome transformation, refusing a bound that cannot apply.

        The same rule as :meth:`cleverly.TMLE._scaler`: a binary outcome is already on
        the ``[0, 1]`` scale the recursion works in, so ``q_bounds=`` would have nothing
        to do -- and a setting with nothing to do is refused rather than dropped, since
        the caller who passed it believes it took effect.  ``family`` may have been
        inferred, so this can only be checked once the data is built.
        """
        if data.family == "binomial":
            if self.q_bounds is not None:
                raise ValueError("q_bounds does not apply to a binary outcome")
            return OutcomeScaler.identity()
        # Every horizon's observed values on a repeated outcome: one scale for the curve.
        return OutcomeScaler.from_outcome(data.observed_outcomes(), self.q_bounds)

    def _provenance(self, data: LongitudinalData, folds: Sequence[Folds]) -> Provenance:
        """The same record a point-treatment fit carries, over the longitudinal nodes.

        The data fingerprint covers every node rather than three arrays, so two fits
        that differ only in a covariate measured at the second time point have
        different fingerprints -- which is the property the record exists for.  That is
        the whole of the difference from :func:`cleverly.provenance.record`; the
        environment half is built by :func:`cleverly.provenance.build` so that the
        package versions and ``run_id`` this record is *for* cannot go missing here.

        What the *regimens* were is not in here but on
        :attr:`LongitudinalConfig.plan_fingerprints`, deliberately:
        :func:`cleverly.provenance.build` is shared with the point-treatment path, and a
        field only one estimator can fill would make the shared record answer a question
        half its callers have no answer to.
        """
        return provenance_build(
            n=data.n,
            n_covariates=len(data.baseline_names)
            + sum(len(names) for names in data.time_varying_names),
            n_clusters=None if data.cluster is None else data.n_clusters,
            data_fingerprint=fingerprint_array(
                data.outcome,
                data.treatment,
                data.uncensored.astype(float),
                data.baseline,
                data.weights,
                *data.time_varying,
                *(() if data.retained is None else (data.retained.astype(float),)),
                *(
                    ()
                    if not data.eliminated
                    else (np.asarray([repr(cause) for cause in data.eliminated], dtype=str),)
                ),
                np.asarray(
                    [
                        repr(level)
                        for time, levels in enumerate(data.treatment_levels, start=1)
                        # A mixed node has no levels; _component_fingerprint digests its
                        # components' labels.
                        if data.node_kind(time) != "mixed"
                        for level in levels
                    ],
                    dtype=str,
                ),
                *_component_fingerprint(data),
                # Which cause fired is in no other array: ``outcome`` and the ``nan``
                # pattern of the later nodes are all-cause.  A repeated outcome's last
                # node is ``outcome``, and its earlier nodes may be screened out of the
                # covariate blocks.  Each is fingerprinted when the fit has it.
                *(
                    ()
                    if data.cause_event is None
                    else (np.asarray(data.cause_event, dtype=float).reshape(data.n, -1),)
                ),
                *(() if data.repeated is None else (data.repeated,)),
            ),
            # Every draw in fit order.  One ``int64`` draw digests as
            # ``fingerprint_array(folds.assignment)`` did.
            fold_fingerprint=fold_fingerprint(draw.assignment for draw in folds),
            design_fingerprint=design_fingerprint(data),
            learners=(self,),
            random_state=self.random_state,
            run_id=self.run_id,
        )

    def _reference(self, regimens: Sequence[RegimenSpec]) -> RegimenSpec:
        if self.reference is None:
            return regimens[0]
        for regimen in regimens:
            if regimen.label == self.reference:
                return regimen
        raise KeyError(
            f"reference={self.reference!r} is not one of the declared regimens "
            f"{[regimen.label for regimen in regimens]}"
        )

    def _boundary_reach(
        self,
        data: LongitudinalData,
        plans: Sequence[Plan],
        *,
        repeated: bool,
        learned: bool,
        separable: bool,
    ) -> str | None:
        """Whether a constant node of this fit takes the boundary-node supplement.

        ``None`` on an ``LTMLE`` iterated-mean or hazard fit of a binary outcome or event with
        one draw, static, dynamic, known stochastic or modified-treatment-policy regimens and
        the default variance, and, on a hazard fit, no covariates measured after baseline.
        Otherwise the key of :data:`~cleverly._inference_status.BOUNDARY_NODE_OUT_OF_REACH`
        that keeps the constant-node status, which the fit's warning reads (X54 part (i)).

        Parameters
        ----------
        data : LongitudinalData
            The prepared data of the fit.
        plans : sequence of Plan
            The resolved plans.
        repeated : bool
            Whether the fit combines several fold draws.
        learned : bool
            Whether the fit learns its regimen.
        separable : bool
            Whether the fit reports separable interventions.

        Returns
        -------
        str or None
            The out-of-reach key, or ``None``.
        """
        if self._boundary_kind is not None:
            return self._boundary_kind
        if self._estimator != "tmle":
            return self._estimator
        checks = (
            ("repeats", repeated),
            ("policy_weighted", self.variance == "policy_weighted"),
            ("separable", separable),
            ("learned_rule", learned),
            ("fold_average", any(plan.fold_average for plan in plans)),
            ("isotonic", bool(self.isotonic)),
            ("continuous", data.family != "binomial"),
            (
                "hazard_later_covariates",
                getattr(self, "survival_model", None) == "hazard" and bool(later_covariates(data)),
            ),
        )
        return next((key for key, applies in checks if applies), None)

    def _refuse_fold_average_compositions(self, *, tuned: bool) -> None:
        """Refuse a fold-average target with a working model or the bootstrap.

        Each outer fold's map is fitted on that fold's training rows, so the target depends
        on the split.  A working model would project
        split-dependent targets, and each bootstrap resample refits every fold's map.  A
        declared stopping rule, step bound and iterate apply to each fold's own walk (X75
        part (f), :func:`~cleverly.longitudinal.sequential._fold_fluctuations`).
        """
        if self.msm is not None:
            raise CapabilityError(
                "target='fold_average' is not combined with msm=: each fold's map is fitted "
                "on that fold's training rows, so a working model would project targets that "
                "depend on the split.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "Fit the fold-average target without msm=, or tune the map with a "
                    "finite-dimensional tuner and declare target='population'."
                    if tuned
                    else "Fit the fitted policy without msm=: it has the fold-average target only."
                ),
            )
        if self.n_bootstrap:
            raise CapabilityError(
                f"target='fold_average' refuses the full-refit bootstrap "
                f"(n_bootstrap={self.n_bootstrap}). Each "
                "resample refits every fold's map, so each draw has a different target.",
                reason=RefusalReason.INFERENCE_GAP,
                alternative=(
                    "The fit reports the fold-average variance of Hubbard, Kherad-Pajouh and "
                    "van der Laan (2016), Theorem 1."
                ),
            )

    def _refuse_undeclared_policy_scale(
        self, data: LongitudinalData, plans: Sequence[Plan]
    ) -> None:
        """Refuse a continuous outcome under a modified treatment policy with no ``q_bounds``.

        R-f1 of X40, in sample as well as cross-fitted.  It runs before the cross-fitted
        scale refusal, so a policy fit reads the reason that applies to it.  A static or
        dynamic regimen with no policy node keeps the padded in-sample scale.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : sequence of Plan
            The resolved plans.

        Raises
        ------
        LongitudinalError
            If some plan holds a modified treatment policy, the outcome is not binary and
            ``q_bounds`` is ``None``.
        """
        if not _needs_outcome_bounds(data, self.q_bounds):
            return
        if any(plan.has_mtp for plan in plans):
            raise LongitudinalError(policy_scale_refusal(str(data.outcome_name)))

    def _refuse_unbounded_cross_fitted_scale(self, data: LongitudinalData) -> None:
        """Refuse a cross-fitted continuous outcome without a declared ``q_bounds``.

        The family is a fact about the data rather than the declaration, so it cannot be
        asked at construction: ``family`` may be inferred from the outcome. It is asked
        before the split is drawn, so a refused design pays for no fold generation and no
        learner.

        A single-fold fit is left alone. It trains on every row, so there is no held-out
        row whose outcome sets the scale it is scored on.
        """
        if self.n_folds <= 1:
            return
        if _needs_outcome_bounds(data, self.q_bounds):
            raise LongitudinalError(
                f"a cross-fitted longitudinal fit of a continuous outcome "
                f"(family={data.family!r}) needs a declared q_bounds. With q_bounds=None "
                "the outcome scale is taken from every observed outcome, held-out rows "
                "included, so each fold's recursion is fitted on a scale the rows it "
                "predicts helped set, and no shipped result covers that scale "
                "(docs/technical-reference/cv-tmle.md, fold and outcome-scale "
                "rules). Declare the known outcome support "
                "(Targeting(q_bounds=(lower, upper))), or fit in sample "
                "(CrossFitting(enabled=False), or n_folds=1 on the engine)."
            )

    def _multiplier_seed(self) -> int | None:
        """The seed of every multiplier draw of the fit.

        ``random_state`` when it is an integer.  A repeated fit under
        ``random_state=None`` draws one fresh seed here, before any fold draw, and records
        it on :attr:`LongitudinalConfig.multiplier_seed`, so every draw's critical value and
        a narrowed band read the same multipliers.  ``None`` at one draw, unchanged.
        """
        if self.random_state is not None:
            return int(self.random_state)
        return _fresh_seed() if self.repeats > 1 else None

    def _draws(self, data: LongitudinalData) -> list[tuple[Folds, int | None]]:
        """Every draw of the outer split and its seed, or the refusal of a few-fold split.

        One split of two to four folds is refused (X310), also where the strata of a replicate
        design cap the count: no study measured a longitudinal fit there.
        """
        draws = self._drawn(data)
        if not self._exempt_fold_floor:
            refuse_few_folds(
                [folds for folds, _ in draws],
                estimator=type(self).__name__,
                in_sample="n_folds=1 to fit in sample",
            )
        return draws

    def _drawn(self, data: LongitudinalData) -> list[tuple[Folds, int | None]]:
        """Every draw of the outer split and its seed, each checked for cluster integrity.

        One draw takes ``random_state``, or a fresh seed under ``None``, as an ordinary fit
        always has.  ``repeats=R`` takes the seeds of
        ``CrossFitPlan(random_state=..., repeats=R).seeds()``, spawned from
        ``random_state``, and replaces each ``None`` with a fresh seed.  The integrity
        check is made here rather than inside :meth:`_folds`, so that a subclass that draws
        its own split is held to the same rule: a cluster split across folds puts a unit's
        own cluster in the training fold of the rows it predicts.  A no-op without
        clusters.
        """
        if self._frozen_folds is not None:
            frozen = self._frozen_folds
            seeds_given = self._frozen_seeds
            if seeds_given is not None and len(seeds_given) != len(frozen):
                raise ValueError(
                    "frozen_seeds must hold one seed per frozen split; "
                    f"got {len(seeds_given)} for {len(frozen)} split(s)"
                )
            given: list[tuple[Folds, int | None]] = []
            for index, folds in enumerate(frozen):
                if folds.n != data.n:
                    raise ValueError(
                        f"a frozen split labels {folds.n} rows and the refit has {data.n}"
                    )
                check_integrity(folds, cluster=data.cluster)
                chosen = None if seeds_given is None else seeds_given[index]
                seed = None if chosen is None else int(chosen)
                if seed is None and not folds.is_single:
                    seed = _fresh_seed() if self.random_state is None else int(self.random_state)
                given.append((folds, seed))
            return given
        if self.n_folds <= 1:
            single = Folds.single(data.n)
            check_integrity(single, cluster=data.cluster)
            return [(single, None)]
        if self._frozen_seeds is not None:
            draws_by_seed: list[tuple[Folds, int | None]] = []
            for seed in self._frozen_seeds:
                if seed is None:
                    raise ValueError("frozen_seeds holds no seed for a cross-fitted draw")
                folds = self._folds(data, int(seed))
                check_integrity(folds, cluster=data.cluster)
                draws_by_seed.append((folds, int(seed)))
            return draws_by_seed
        if self.repeats == 1:
            seeds: list[int] = [
                _fresh_seed() if self.random_state is None else int(self.random_state)
            ]
        else:
            planned = CrossFitPlan(
                n_folds=self.n_folds,
                learner_folds=self.learner_folds,
                random_state=self.random_state,
                repeats=self.repeats,
            ).seeds()
            seeds = [_fresh_seed() if seed is None else int(seed) for seed in planned]
        draws: list[tuple[Folds, int | None]] = []
        for seed in seeds:
            folds = self._folds(data, seed)
            check_integrity(folds, cluster=data.cluster)
            draws.append((folds, seed))
        return draws

    def _folds(self, data: LongitudinalData, seed: int | None = None) -> Folds:
        """One unstratified draw of the outer split at ``seed``, or the in-sample single fold.

        The split reads ``n``, the seed and, with ``id=``, the cluster labels, and nothing
        else.  On a replicate design with design strata, whole PSU groups are dealt within
        strata (:func:`~cleverly.learners.crossfit.psu_balanced_folds`).  With ``id=`` the draw
        is grouped: every cluster lands whole in one fold, so a validation fold shares no
        cluster with its training complement.  It used to be stratified on the first
        treatment node, which made the assignment a function of the treatment
        the fit then conditions on; what that stratification bought -- every training
        complement carrying every first-node arm -- is now *checked* on the realized draw
        by :func:`~cleverly.longitudinal.sequential.preflight_mechanism_support`, before
        the first learner runs.
        """
        if self.n_folds <= 1:
            return Folds.single(data.n)
        rw = data.replicates
        if rw is not None and rw.strata is not None:
            # Whole PSU groups dealt within design strata, V = min(n_folds, min_h n_h), which
            # meets Karim's (C2) balance (X2), as on the point fit.
            assert data.cluster is not None
            return psu_balanced_folds(
                data.cluster,
                rw.strata,
                self.n_folds,
                _fresh_seed() if seed is None else int(seed),
                positive=rw.positive,
            )
        return random_partition(
            data.n,
            self.n_folds,
            cluster=data.cluster,
            seed=_fresh_seed() if seed is None else seed,
        )


class LTMLE(_SequentialEstimator):
    """Sequential-regression TMLE for a treatment regimen over time.

    Parameters
    ----------
    regimens : mapping, Regimen, DynamicRegimen, or sequence of regimens
        Mapping from label to plan: a sequence of ``T`` arms, or a single arm meaning
        that arm at every node.  ``{"always": 1, "never": 0}`` is the usual pair.  A plan
        with a rule node is a :class:`~cleverly.longitudinal.DynamicRegimen` declared
        ``rule_kind="known"``, as a mapping value or an item of a sequence.  A callable
        written inline in a mapping carries no declaration, and :meth:`fit` refuses it
        before any learner.  A node that draws its arm from a known policy is a
        :class:`~cleverly.interventions.Stochastic` node declared ``density_kind="known"``,
        inside a :class:`~cleverly.longitudinal.DynamicRegimen` or as a mapping value.
        A plan combining an odds tilt with a fitted policy or tuned cap needs known
        treatment probabilities in the target population at each tilted visit. Each
        fold uses those probabilities with its own fitted policy or cap.
    reference : str or None
        Which regimen contrasts are taken against; the first declared by default.
        Part of the estimand rather than a display setting -- ``ate_regimen[a vs b]``
        and ``ate_regimen[a vs c]`` are different parameters.  Refused with ``msm=``.
    horizons : sequence of int or None
        Which time points a **survival** fit reports the cumulative risk at.  ``None``
        reports all of them, which is the curve.  Each horizon is its own backward pass
        -- the pseudo-outcome carried back differs at every node, so nothing is shared
        between them but the mechanism -- and the cost is therefore ``T(T+1)/2``
        regressions per regimen rather than ``T``.  At two or three nodes that is not
        worth a keyword; over a monthly panel it is the difference between a fit and an
        afternoon, so name the horizons you will report.  Refused on a fit with one
        end-of-study outcome, where the only horizon is the end of the study.
    msm : MSM or None
        A working model over the regimen and horizon cells, which reports coefficients
        and no contrasts.  Above one fold, each fold runs the untargeted recursion of
        every cell, and one stacked fluctuation per node pools the update over every
        follower of every cell.
    outcome_learner : object or None
        Learner specification for the regression at the reported horizon, as for
        :class:`~cleverly.TMLE`.
    pseudo_learner : object or None
        Learner specification for the intermediate regressions, whose outcome is a
        ``[0, 1]``-valued prediction rather than the outcome itself.  It defaults to
        ``outcome_learner``'s library read as a regression.  A hazard fit uses it only on a
        design with covariates measured after baseline, and refuses it otherwise. A classifier
        ``outcome_learner`` cannot stand in: a fit reported beyond its first node then needs an
        explicit ``pseudo_learner``, and without one it raises
        :class:`~cleverly.exceptions.MethodConfigurationError` before any learner.
    treatment_learner : object or None
        Learner specification for the treatment mechanism at each node, as for
        :class:`~cleverly.TMLE`.
    censoring_learner : object or None
        Learner specification for the censoring mechanism at each node, as for
        :class:`~cleverly.TMLE`.
    competing_learner : object or None
        The learner of each eliminated competing event (``eliminate=`` on the data), fit on
        the rows that passed censoring at the node.  ``None`` uses the censoring learner.
    joint_learner : TDTransformer or None
        The Deep LTMLE joint learner (:class:`~cleverly.learners.torch.TDTransformer`), which
        replaces the untargeted fold recursions: one network per outer fold gives every node's
        sequential mean under every regimen and horizon, and the treatment and censoring
        factors that ``treatment_learner`` and ``censoring_learner`` leave unset.  The shipped
        pooled per-node fluctuation then targets its predictions
        (:mod:`cleverly.longitudinal.joint`).
        It takes only a ``TDTransformer`` itself, and refuses ``outcome_learner`` and
        ``pseudo_learner`` beside it unless ``joint_initial="stack"``.  ``None`` fits the
        shipped recursion.
    joint_initial : {"network", "stack"}
        Where a joint fit's untargeted sequential means come from.  ``"network"`` reads the
        network's heads, as the source does.  ``"stack"`` also runs the shipped cross-fitted
        recursion with ``outcome_learner`` and ``pseudo_learner`` (the default library when
        they are ``None``) and gives each node the convex combination of the two candidates'
        logits whose held-out risk against the common sequential target is smallest
        (:func:`~cleverly.longitudinal.joint.stack_cell`).  The targeting and the influence
        curve are unchanged.  The stack needs at least two folds.
    n_folds : int
        Outer cross-fitting folds; one split serves every node and every regimen, so a unit
        is out of fold in all of them at once.  Above one fold the fit follows the
        cross-fitted construction of Díaz, Williams, Hoffman and Schenck (2023, *JASA*
        118(542), Section 5.2, Steps 1-4).  Each fold fits the mechanism and runs an
        *untargeted* backward regression sequence on its training rows, and the held-out
        predictions are stitched into one out-of-fold initial estimate per node.  One pooled
        fluctuation per node then targets those predictions over every follower, with the
        out-of-fold mechanism in its loss weight, so every node's score equation is solved
        as on a single-fold fit.  The fit divides by the out-of-fold mechanism alone.
        One split needs at least five realized folds; two to four are refused.
        With ``msm=``, the fold recursions run for every regimen and horizon cell, and the
        pooled fluctuation at each node is one stacked solve over every live cell.
    learner_folds : int
        The inner folds of the default :class:`~cleverly.learners.SuperLearner` that a
        learner slot left at ``None`` builds.
    g_bounds : "auto", float or tuple of float, default="auto"
        Truncation applied to each cumulative treatment-and-censoring probability, after
        multiplying the raw node factors.  ``"auto"`` resolves once per fit to
        ``(min(0.01, 5 / (sqrt(n) log n)), 1.0)`` with ``n`` the Kish effective sample size
        (:func:`~cleverly.utils.bounds.resolve_cumulative_g_bounds`).  That is R ``ltmle``'s
        fixed ``gbounds = c(0.01, 1)`` up to 3,702 effective units, and a lower bound that
        shrinks with ``n`` above, so the bound stops binding where the data hold the weights.
        The rate is the point-treatment rule of Gruber et al. (2022, *Am J Epidemiol*
        191(9):1640-1651, p. 1642), carried to the cumulative product as an extrapolation that
        no published rule or theorem covers; it depends on neither the follow-up depth nor the
        fitted probabilities, and no doubly robust property is claimed where it binds.  The
        paper reads the plain sample size; resolving at the Kish size of the observation
        weights is this package's extension, and a censored panel resolves at all its units
        rather than at its observed outcomes.  A bootstrap replicate, a refit,
        a truncation-curve replay and a derived contrast keep the resolved pair.  A scalar
        ``b`` means ``(b, 1)``, and a pair is used as given.  An estimate takes
        the ``"truncated_cumulative_plugin"`` status, with no interval, when its
        :attr:`~cleverly.inference.ParameterEstimate.bound_ratio` is below 0.95 and its
        :attr:`~cleverly.inference.ParameterEstimate.omission_reach` at least 0.65: the bound then
        leaves too much out of its standard error or its value. Under ``"auto"`` a plan
        alone also takes it when a regimen it reads admits a cumulative probability below
        0.01 and its curve is sparse. A coefficient uses the joint rule at either bound. A function
        inherits the refusal from any named input.
    q_bounds : tuple of float or None
        The bounds that map a continuous outcome onto the ``[0, 1]`` scale of the
        recursion.  ``None`` widens the observed range by 10 % on each side.  Above one fold, a
        continuous outcome must declare them, and a binary outcome refuses them.
    alpha : float or "auto"
        The bound on the predictions the targeting starts from, as for
        :class:`~cleverly.TMLE`.  ``"auto"`` resolves one interval per node from the node's
        outcome, or one per horizon on a hazard fit.  A number gives the fixed interval
        ``[1 - alpha, alpha]``.
    alpha_sig : float
        Significance level for confidence intervals, as for :class:`~cleverly.TMLE`.
        The two ``alpha``\\ s mean what they mean there and not the other way round: this
        pair used to be spelled ``alpha`` / ``alpha_shrink`` here, which made
        ``LTMLE(alpha=0.9995)`` a silent 0.05 %-level interval.
    simultaneous : bool
        Whether to report simultaneous confidence bands across the reported parameters,
        via the multiplier bootstrap.  A fit with several regimens reports several
        correlated parameters, which is what the bands are for; see
        :mod:`cleverly.inference.multiplier`.  A fit whose inference status supplies no
        inference builds no band, and :meth:`LongitudinalResult.summary` says so.
    n_multiplier : int, default=10_000
        The number of multiplier draws behind each band.
    multiplier_kind : {"rademacher", "mammen", "normal"}, default="mammen"
        The distribution of the multiplier draws.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a probability or a difference of two probabilities:
        ``"logit"`` builds it on the logit of the estimate's position in its range
        (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : {"normal", "t"}, default="normal"
        ``"t"`` bands each estimate at the critical value's tail on its own Student t
        reference, with degrees of freedom from its influence curve
        (:func:`~cleverly.inference.simultaneous_bands`).
    max_iter : int
        Maximum targeting iterations per node.
    tol : float
        Targeting tolerance per node.  It is the bar of ``stopping="relative"``.
    stopping : {"relative", "scaled_var", "sample_size"}
        The rule that decides each node's score equation is solved.  ``"relative"`` is the
        shipped test, ``tol`` on the score relative to its largest possible magnitude.
        ``"sample_size"`` stops a node when its score, in the outcome's units, is at most
        ``1 / n_u``, and ``"scaled_var"`` when it is at most ``sd / (sqrt(n_u) * min(log n_u,
        10))``, as ``tmle3`` does.  Here ``n_u`` is the number of distinct units, clusters
        when the data declare ``id=``, among the rows of the panel, and ``sd`` is the sample
        standard deviation of the node's per-unit score contribution.  A node stops at the
        first Newton iterate that meets the rule, so a declared rule changes ``converged``,
        ``n_iter`` and the warning, and it moves the estimate by the part of the last Newton
        step it skips.  Under ``survival_model="hazard"`` the rule judges the score vector of
        each horizon (``targeting="iterative"``) or of every target (``"one_step"``), with
        each target's influence curve as its contribution.  Under ``msm=`` a rule is asked of
        every combination of the coefficients' scores at once.
    step_bound : float or None
        The longest step of one iteration of a node's targeting, in the units of the
        fluctuation coefficient.  ``None`` takes the full Newton step.  A positive number takes
        the ``tmle3`` constrained step: the node's single coefficient moves by ``sign(s)`` times
        a length in ``(0, step_bound]``, where ``s`` is the node's score.  A bounded node may
        stop short of ``tol``, and then it warns and reports ``converged=False``.  Under
        ``msm=`` the direction and the length are measured in the design's own scale.  Under
        ``survival_model="hazard"`` and ``targeting="iterative"`` each horizon steps along
        ``s / ||s||``, with ``s`` its score vector.  The one-step hazard walk takes its steps
        in ``step_size``, so a step bound beside it raises
        :class:`~cleverly.exceptions.MethodConfigurationError`.
    step_search : bool
        With ``step_bound``, ``True`` takes the length that minimises the node's weighted mean
        quasi-loss over ``(0, step_bound]``, and ``False`` takes the whole bound.  It needs
        ``step_bound``.
    iterate : {"last", "best"}
        Which iterate of a node's targeting walk is reported.  ``"last"`` reports the iterate at
        which the walk stopped.  ``"best"`` reports the iterate ``k >= 1`` whose score has the
        smallest 2-norm, the first of any tie, and judges the node's ``converged`` there.
        For an iterated-mean MSM the norm uses the design's information. With ``step_bound``,
        each such node keeps the step that meets the stopping rule if one does.
        The one-step hazard walk ranks its steps by the norm it walks on and takes the
        last of any tie, so ``"best"`` there reports the last accepted step.
    random_state : int or None
        The seed of the outer split.  Every learner ``random_state`` that is ``None``,
        including those of a :class:`~cleverly.learners.SuperLearner`'s candidates, inherits
        it.  ``None`` draws a fresh seed for the split.
    run_id : str or None
        An identifier of your own, recorded on :attr:`LongitudinalResult.provenance`.
    n_jobs : int
        Worker count for the parallel fan-out of the recursion.  With ``n_bootstrap > 0``
        the replicates run in parallel and each replicate fit runs with one worker, so
        there is one parallel layer.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    keep_learners : bool
        Keep each fold's fitted learner of every nuisance, in every draw, on the result as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    n_bootstrap : int
        Full-refit bootstrap replicates, ``0`` for none.  Otherwise at least 2.  Each
        replicate resamples whole rows of the wide table, or whole clusters, and refits
        everything: the outer split, the treatment and censoring mechanisms, every
        backward regression and fluctuation, and the working-model projection.  A failed
        replicate is dropped and counted, never redrawn.  The bootstrap stream is spawned
        from ``random_state`` and draws nothing the fit itself uses, so the fit's own
        numbers do not move. A truncation-curve replay does not rerun it. The study
        measured the percentile interval at 95% confidence with 200 requested refits
        that all returned finite estimates for the target.
        A fit that withholds its interval, or that has fewer clusters than the
        floor, prints ``bootstrap sd`` and a percentile range.  The registered study measures
        it with correctly specified cell-mean nuisances on finite binary laws, at
        ``n = 1000``.  Each replicate also records its own influence-curve standard error,
        which the studentized sup-t band (:attr:`LongitudinalResult.bootstrap_band`) divides
        by.  An in-sample fit with declared mechanisms and frequency-exact learners computes
        each replicate as a frequency-weighted fit on the distinct rows
        (:class:`~cleverly.longitudinal.frequency.FrequencyReplicate`), which equals the
        materialized refit to rounding.
    bootstrap_resampling : {"auto", "iid", "cluster"}
        ``"auto"`` resamples clusters when ``id=`` is declared, and rows otherwise.
    repeats : int
        How many independent draws of the outer split the fit combines, at least 1.  Each
        draw is a complete fit at its own fold assignment and seed, spawned from
        ``random_state`` as :meth:`cleverly.learners.CrossFitPlan.seeds` spawns them, and
        every learner of that draw takes that seed.  The report is the median of the draws
        on each estimate's inference scale, with the split-adjusted variance of
        Chernozhukov et al. (2018, Definition 3.3 and equation 3.14), and
        :attr:`LongitudinalResult.repeats` holds every draw.  Above 1 it needs
        ``n_folds`` of 2 or more and ``n_bootstrap=0``.  At 1 the fit is unchanged, and
        the learners keep ``random_state``.
    bootstrap_interval : {"percentile", "bca"}, default="percentile"
        The pointwise bootstrap interval.  ``"bca"`` is the bias-corrected and accelerated
        interval, with the acceleration from each estimate's own influence curve (summed within
        clusters when clusters are resampled).  It needs ``n_bootstrap``; 199 replicates is
        the X39 study setting.
    survival_model : {"iterated_mean", "hazard"}
        How a survival curve is modelled.  ``"iterated_mean"`` runs one backward
        recursion per horizon, and its curve can decrease.  ``"hazard"`` fits the
        cause-specific hazard at every node and targets it (Moore and van der Laan 2009;
        Cai and van der Laan 2020).  It needs one baseline treatment held over every node;
        other designs are refused before any learner.  The outcome learner is then the
        hazard learner.  With covariates measured after baseline it needs
        ``targeting="one_step"``, and ``pseudo_learner`` fits each node's regression of the
        future (Rytgaard, Gerds and van der Laan 2022).
    targeting : {"iterative", "one_step"}
        The hazard targeting algorithm.  ``"iterative"`` targets each horizon on its own,
        restarting from the initial hazards.  ``"one_step"`` walks one set of hazards until
        every horizon's score is solved, so every curve is non-decreasing.  It requires
        ``survival_model="hazard"``.
    step_size : float
        The first step of the one-step walk, halved after any step that raises the score
        norm.  Accepted and unused under ``targeting="iterative"``.
    isotonic : bool
        Whether to project each regimen's and cause's reported levels, and the limits of
        its simultaneous band, onto a non-decreasing curve over the reported horizons by
        unit-weight isotonic regression (Westling, van der Laan and Carone 2020).  Every
        influence curve, standard error and critical value is unchanged.  A curve with no
        violation is returned bit for bit.
    density_bins : int or None
        The core bin count of a continuous node's conditional density; its wide outer bins
        are refined (:func:`~cleverly.learners.bin_edges`).  Setting it makes ``ratio=None``
        resolve to the density route.
    ratio : {"density", "classifier"} or None
        How a continuous node's policy ratio is estimated: a binned conditional density, or
        a stacked classification (Diaz et al. 2023, Section 5.4).  ``None`` chooses per
        fit: the classifier where a node holds a continuous dose or a vector with one, and
        the density otherwise, or when ``density_bins`` is set or the treatment learner
        declares ``bin_design``.  ``"classifier"`` with either of those is refused.  The
        result records the route and the rule that chose it.
    ratio_trim : float or None
        A quantile in ``(0, 1)`` at which every per-node density ratio is trimmed, as
        ``lmtp``'s ``.trim`` does (:mod:`cleverly.longitudinal.ratio_trim`).  A fit whose
        trim moves a ratio reports no interval.  ``None`` trims nothing.  On a trimmed
        row of a plan with a policy node only the lower limit of ``g_bounds`` applies, so
        the trim reaches a continuous node's ratio.
        With ``survival_model="hazard"`` the same threshold caps every per-node factor of the
        hazard clever covariate, at the observed arm and at the regimen's other arms or
        paths (:func:`~cleverly.longitudinal.ratio_trim.trimmed_level_weights`).  A
        :class:`~cleverly.longitudinal.Separable` regimen refuses it with
        :class:`~cleverly.exceptions.CapabilityError`: its weight has no single matrix of
        per-node density ratios.
    hazard_pooling : {"node", "pooled"}
        ``"pooled"`` fits one censoring model over every node's at-risk rows, with the node
        time as a column (:mod:`cleverly.longitudinal.pooled_hazards`).  Under
        ``survival_model="hazard"`` it also fits each cause's hazard once over the eligible
        rows of every node.
    node_bounds : mapping or None
        A declared outcome range for chosen nodes of an iterated-mean fit.  The keys are grid
        times, the values are ``(lower, upper)`` pairs on the reported outcome scale, and a
        competing-risk fit takes one such mapping for each cause name.  A named node regresses
        ``(Y - lower) / (upper - lower)`` with the pseudo-outcome learner, clips the prediction
        to ``[0, 1]`` and maps it back into the bounds.  It fluctuates along the logit of the
        rescaled prediction (Gruber and van der Laan 2010), so its targeted prediction stays
        inside the bounds.  A node with no entry, and ``None``, give the shipped fit bit for
        bit, and so does a node whose bounds equal the outcome range.  The score equation of
        a bounded node has a root only when the weighted mean outcome of the node's followers
        lies strictly inside the bounds.  Otherwise the node runs no Newton step, the fit warns
        with :class:`~cleverly.exceptions.ConvergenceWarning`, and the node reports
        ``failure="bound_excludes_data"`` and ``converged=False``.  A grid time that is not a
        node, a cause the fit did not declare, ``lower >= upper`` and bounds outside the outcome
        range raise ``ValueError`` before any learner.  ``msm=`` raises
        :class:`~cleverly.exceptions.CapabilityError`.  Under ``survival_model="hazard"`` the
        bounds are on the cause-specific hazard, inside ``[0, 1]``, and a named node bounds
        every cause.  Cause :math:`j` there fluctuates along
        :math:`\\operatorname{logit}((\\lambda_j - l_j) / (u_j - l_j))`, the initial hazards
        are clipped into the bounds, and the record holds the clipped share.  A node that
        bounds some causes and not others, or whose upper bounds sum to more than one, raises
        :class:`~cleverly.exceptions.CapabilityError` before any learner.
        In jackknife and positive-scale replicate refits, failure to converge at a bounded
        node or in a hazard walk with an applicable bound triggers one
        :class:`~cleverly.exceptions.DataWarning` per variance calculation. It gives the first
        match's bounds in outcome or hazard units. A joint walk identifies the target set only.
        See
        "Checking node bounds in variance refits" in the
        :doc:`inference reference </technical-reference/inference>` for the sensitivity check.
    variance : {"influence_curve", "policy_weighted"}
        The variance of every reported interval.  ``"influence_curve"`` reads it from the
        influence curve of the fitted rows.  ``"policy_weighted"`` also computes the
        change-of-measure sequential plug-in of that variance, which reads every node's
        residual through the ratio at each row's policy dose
        (:mod:`cleverly.longitudinal.policy_variance`), and reports the larger of the two
        for every level and contrast.  The estimate does not change, and the interval
        contains the default one in every sample.  Each estimate's ``variance_source``
        says which variance it reports, and its ``policy`` record keeps both.  The option
        needs an in-sample (``n_folds=1``), unclustered, unweighted and uncensored fit of an
        end-of-study outcome with ``simultaneous=False``, ``repeats=1`` and no ``msm=``,
        ``n_bootstrap`` or ``ratio_trim``, with no node that holds a vector of treatments,
        no treatment held from baseline, no data-tuned policy cap and no learned or
        separable-effects regimen.  Any other setting or design raises
        :class:`~cleverly.exceptions.CapabilityError` before any learner.  Its coverage claim
        needs an exact or known ratio, or, with a learned ratio, a consistent outcome model.
        The registered study ``mtp-policy-variance`` measures this variance.
    cluster_variance : {"influence_curve", "jackknife"}
        The variance of a clustered fit's estimates. ``"influence_curve"`` (default) is the
        cluster-robust variance of the influence curve. ``"jackknife"`` refits the whole
        estimator once per cluster with that cluster's rows removed, every node's nuisances
        refitted and the targeting redone, on the drawn split less those rows, and reports the
        delete-one-cluster jackknife variance with the same Student t reference
        (:mod:`cleverly.inference.cluster_jackknife`). A
        :class:`~cleverly.interventions.FittedPolicy` stays as each fold of the full fit got it, and
        its ``fit`` is not called again. A boundary-node supplement is added to
        it. It needs ``id=``, GLM nuisances (``LogisticRegression``, ``LinearRegression``,
        :class:`~cleverly.learners.GLM`, a Super Learner of those, or a declared mechanism),
        ``repeats=1``, no bootstrap, the default ``variance``, no learned regimen and no
        continuous node, and, when cross-fitted, a split whose every fold holds two clusters
        after the fold count is reduced to the cluster count. Anything else raises
        :class:`~cleverly.exceptions.CapabilityError` before any learner. The fit costs one
        refit per cluster and builds no simultaneous band.
    replicate_variance : {"linearized", "refit"}, default="linearized"
        The variance on data with a replicate design (``replicates=`` on the container,
        :mod:`cleverly.data.replicates`). ``"linearized"`` replicates each estimate's influence
        curve under every replicate weight column and reads it with a Student t reference on
        the design df (:mod:`cleverly.inference.replicate`). ``"refit"`` refits the whole
        estimator once per column and reads the replicate variance of the refits; it needs
        ``n_folds=1``, GLM nuisances or a declared mechanism, ``repeats=1``, the default
        ``variance``, no bootstrap, no learned regimen and no continuous node, and anything
        else raises :class:`~cleverly.exceptions.CapabilityError` before any learner. Data
        without replicates read neither.
    max_memory_bytes : int or None
        The memory budget, in bytes, that two guards read before any learner.  The memory
        guard of ``LTMLE``, ``SDR`` and ``IPSI`` predicts the peak of the whole call from the
        units, nodes, regimens, horizons, causes, folds, design columns, density bins,
        repeats, bootstrap replicates and workers, and raises ``LongitudinalMemoryError``, a
        :class:`~cleverly.exceptions.MethodConfigurationError`, when the prediction exceeds
        the budget.  With ``None`` it reads the memory available when the fit starts
        (:func:`~cleverly.utils.memory.available_memory`), and checks nothing where the
        platform does not report it, as on macOS.  The prediction counts the arrays the
        estimator holds, calibrated with logistic and linear learners and a GLM outcome, plus an
        allowance for the default learner library or a ``GLM`` as treatment learner on the
        binned density route.
        Other learners' own memory is not counted, so a fit with heavier learners can pass the
        check and still run out of memory.  Outside the calibrated ranges, which the "Memory"
        section of ``docs/technical-reference/longitudinal-tmle.md`` lists, the prediction is
        an extrapolation and the refusal says so.  Its worker constants assume workers that
        start cold, so a repeated call with ``n_jobs > 1`` can be over-counted by about
        ``n_jobs`` times 324 MiB.  The second guard is the traced-memory limit of a
        ``survival_model="hazard"`` fit with a treatment decision at several nodes, no
        covariate after baseline and a regimen that draws from a known policy, which holds the
        hazards of every treatment path for every unit
        (:func:`~cleverly.longitudinal.hazard.path_peak`); it raises
        :class:`~cleverly.exceptions.CapabilityError`, and with ``None`` keeps its fixed
        limit of 2 GiB (:data:`~cleverly.longitudinal.hazard.PATH_PEAK_LIMIT`).  A positive
        integer replaces both, higher or lower.  The binned density's own refusal during the
        fit reads the available memory only, and this setting does not override it.
    restricted_horizons : sequence of float, default=()
        Restriction times :math:`\tau`, given as grid times (node indices on the wide
        layout or a unit grid).  Each adds every regimen's restricted mean survival time
        and its restricted mean time lost to each cause, and their differences against the
        reference, to :attr:`~LongitudinalResult.estimates`: ``rmst_regimen[d @ t=m]``,
        ``rmtl_regimen[d, cause @ t=m]`` (``rmtl_regimen[d @ t=m]`` with one event) and
        ``rmst_regimen[d vs ref @ t=m]``, with ``m`` the node index of :math:`\tau`.  Each
        is read from the targeted risks at the grid times below :math:`\tau` by the
        arithmetic of :meth:`LongitudinalResult.rmst`, which by linearity is the TMLE of the
        restricted mean. Support requires matching calibration for each stored level or
        difference, as for :meth:`LongitudinalResult.rmst`. On the iterated mean, the
        iterative hazard walk and :class:`SDR` the extra times change no declared risk.
        On the one-step hazard walk
        (``survival_model="hazard", targeting="one_step"``) they join the walk and move the
        declared risks slightly.  The fit refuses a :math:`\tau` whose lower grid times are
        not in ``horizons=``, and a fit that reports no risk curve. With restriction
        times, no regimen label may equal a stored difference label ``d vs ref``.
    **refused : Any
        A point-treatment keyword.  Each one raises :class:`CapabilityError` with the
        reason that a longitudinal fit does not support it.
    """

    _estimator: ClassVar[str] = "tmle"
    _retention_guard: ClassVar[bool] = True

    def __init__(
        self,
        regimens: Any,
        *,
        reference: str | None = None,
        horizons: Sequence[int] | None = None,
        msm: MSM | None = None,
        outcome_learner: Learner | None = None,
        pseudo_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        censoring_learner: Learner | None = None,
        competing_learner: Learner | None = None,
        joint_learner: Any = None,
        joint_initial: str = "network",
        n_folds: int = 10,
        learner_folds: int = 5,
        g_bounds: CumulativeGBounds = "auto",
        q_bounds: tuple[float, float] | None = None,
        alpha: float | str = "auto",
        alpha_sig: float = 0.05,
        simultaneous: bool = True,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        max_iter: int = 20,
        tol: float = 1e-10,
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        keep_learners: bool = False,
        n_bootstrap: int = 0,
        bootstrap_resampling: Resampling = "auto",
        bootstrap_interval: BootstrapInterval = "percentile",
        density_bins: int | None = None,
        ratio: str | None = None,
        repeats: int = 1,
        stopping: StoppingRule = "relative",
        step_bound: float | None = None,
        step_search: bool = True,
        iterate: IterateChoice = "last",
        survival_model: str = "iterated_mean",
        targeting: str = "iterative",
        step_size: float = 1e-3,
        isotonic: bool = False,
        ratio_trim: float | None = None,
        hazard_pooling: str = "node",
        node_bounds: Mapping[Any, Any] | None = None,
        variance: str = "influence_curve",
        cluster_variance: str = "influence_curve",
        replicate_variance: str = "linearized",
        max_memory_bytes: int | None = None,
        restricted_horizons: Sequence[float] = (),
        **refused: Any,
    ) -> None:
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)
        self.restricted_horizons = _restricted_times(restricted_horizons)
        if joint_learner is not None and type(self) is not LTMLE:
            raise joint_learner_refusal(type(self).__name__, subclass=True)
        _validate_joint_learner(
            joint_learner, outcome_learner, pseudo_learner, joint_initial, n_folds
        )
        self.joint_learner = joint_learner
        self.joint_initial = joint_initial
        self.node_bounds = node_bounds
        self.cluster_variance = cluster_variance
        self.replicate_variance = replicate_variance
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.stopping = stopping
        self.step_bound = step_bound
        self.step_search = step_search
        self.iterate = iterate
        self.survival_model = survival_model
        self.targeting = targeting
        self.step_size = step_size
        self.isotonic = isotonic
        super().__init__(
            regimens,
            reference=reference,
            horizons=horizons,
            msm=msm,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            n_folds=n_folds,
            learner_folds=learner_folds,
            g_bounds=g_bounds,
            q_bounds=q_bounds,
            alpha_sig=alpha_sig,
            simultaneous=simultaneous,
            n_multiplier=n_multiplier,
            multiplier_kind=multiplier_kind,
            band_scale=band_scale,
            band_reference=band_reference,
            random_state=random_state,
            run_id=run_id,
            n_jobs=n_jobs,
            threads_per_fit=threads_per_fit,
            keep_learners=keep_learners,
            n_bootstrap=n_bootstrap,
            bootstrap_resampling=bootstrap_resampling,
            bootstrap_interval=bootstrap_interval,
            density_bins=density_bins,
            ratio=ratio,
            ratio_trim=ratio_trim,
            hazard_pooling=hazard_pooling,
            repeats=repeats,
            variance=variance,
            **refused,
        )

    def _validate_targeting(self) -> None:
        """Refuse a shrink outside ``(0.5, 1)`` and an iteration limit below one."""
        if self.alpha != "auto" and not (
            isinstance(self.alpha, numbers.Real) and 0.5 < float(self.alpha) < 1.0
        ):
            raise ValueError(
                f"alpha must be 'auto' or lie in (0.5, 1); got {self.alpha!r}. A number bounds "
                "predicted probabilities into [1 - alpha, alpha]; alpha_sig= is the significance "
                "level, and defaults to 0.05"
            )
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be at least 1; got {self.max_iter}")
        check_iterate(self.iterate, "logistic")
        check_stopping_rule(self.stopping, "logistic")
        check_step_bound(self.step_bound, self.step_search, "logistic")
        if self.node_bounds is not None:
            if not isinstance(self.node_bounds, Mapping):
                raise ValueError(
                    "node_bounds must map grid times to (lower, upper) pairs, or one such "
                    f"mapping to each cause; got {type(self.node_bounds).__name__}"
                )
            if self.msm is not None:
                raise CapabilityError(refusal=NODE_BOUNDS_MSM_REFUSAL)

    def _targeting(self) -> dict[str, Any]:
        """The logistic shrink, the iteration limit, the score tolerance and the step rules."""
        return {
            "alpha": self.alpha,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "stopping": self.stopping,
            "step_bound": self.step_bound,
            "step_search": self.step_search,
            "iterate": self.iterate,
            "node_bounds": None,
        }


class SDR(_SequentialEstimator):
    r"""Sequentially doubly robust estimation of a treatment regimen over time.

    The estimator of Díaz, Williams, Hoffman and Schenck (2023, *JASA* 118(542), Section
    5.3).  It runs the backward sequential regression of :class:`LTMLE` and fits no
    fluctuation.  Instead, the regression at each node is fitted to the transformed outcome
    of the paper's Equation (4), which adds every later node's weighted residual to the
    carried prediction.  The estimate is the weighted mean of the first node's transform,
    and the influence curve is that transform minus the estimate.  The estimate stays
    consistent when, at each node, either the outcome regression or the treatment and
    censoring mechanism is correct (the paper's Lemma 4).  An interval needs the rate
    conditions of the paper's Theorem 4.  See
    :mod:`cleverly.longitudinal.sdr` for the recursion.

    **A repeated outcome.**  With ``outcome=Repeated([...])`` the fit reports one mean per
    plan and horizon.  Each horizon is the end-of-study fit of the panel truncated after it,
    with :math:`Y_h` as the outcome and each earlier :math:`Y_s` as a covariate.  Equation
    (4), Lemmas 3 and 4 and Theorem 4 of the paper apply to each horizon on its prefix.  So
    the estimate of horizon :math:`h` is consistent when, at each node :math:`t \le h`, the
    ratio or the sequential regression is consistent.  The band of ``simultaneous=True``
    covers every plan and horizon jointly, from the stacked influence curves.

    A transform can leave ``[0, 1]``, so the default pseudo learner is a regression
    :class:`~cleverly.learners.SuperLearner` with no clip, as ``lmtp`` fits it.  A pseudo
    learner that clips is accepted, and it moves the estimate away from ``lmtp_sdr``.  A
    learner that reads its target as a probability raises its own error on a target outside
    ``[0, 1]``.

    Parameters
    ----------
    regimens : mapping, Regimen, DynamicRegimen, or sequence of regimens
        The regimens, as for :class:`LTMLE`.
    reference : str or None
        The regimen every contrast is taken against, as for :class:`LTMLE`.
    horizons : sequence of int or None
        The horizons of a survival or repeated outcome, as for :class:`LTMLE`.  ``None``
        reports every node.  A repeated outcome reports one mean per plan and horizon, each
        from the truncated end-of-study fit.  Refused on a fit with one end-of-study outcome.
    msm : MSM or None
        A working model over the regimen and horizon cells.  Each cell's first-node
        transform is projected onto it.  The identity link is supported.  A logit or log
        projection that does not converge is refused.
    outcome_learner : object or None
        The regression at the reported horizon, as for :class:`LTMLE`.
    pseudo_learner : object or None
        The regression of every earlier node, on a real-valued target.  It defaults to
        ``outcome_learner``, and otherwise to a regression
        :class:`~cleverly.learners.SuperLearner` with ``clip=None``. A classifier
        ``outcome_learner`` cannot stand in: a fit reported beyond its first node then needs an
        explicit ``pseudo_learner``, and without one it raises
        :class:`~cleverly.exceptions.MethodConfigurationError` before any learner.
    treatment_learner : object or None
        The treatment mechanism at each node, as for :class:`LTMLE`.
    censoring_learner : object or None
        The censoring mechanism at each node, as for :class:`LTMLE`.
    competing_learner : object or None
        The learner of each eliminated competing event (``eliminate=`` on the data), fit on
        the rows that passed censoring at the node.  ``None`` uses the censoring learner.
    n_folds : int
        Outer cross-fitting folds.  Above one fold, each fold fits the mechanism and the
        backward recursion on its training rows alone, with its own mechanism in every
        training row's transform.  Its held-out rows take the first-node transform from
        that fold's models, and the estimate pools every row.  One split needs at least five
        realized folds; two to four are refused.
    learner_folds : int
        The inner folds of a default :class:`~cleverly.learners.SuperLearner`.
    g_bounds : "auto", float or tuple of float, default="auto"
        The bound pair applied to each partial path probability
        :math:`\prod_{k=t}^{s} p_k`.  At :math:`t = 1` it is the cumulative bound of
        :class:`LTMLE`, and ``"auto"`` resolves as there, as does the
        ``"truncated_cumulative_plugin"`` status. Working-model coefficients use only the
        joint ratio and reach decision, including under automatic bounds.
    q_bounds : tuple of float or None
        The bounds of a continuous outcome, as for :class:`LTMLE`.
    alpha_sig : float
        Significance level for confidence intervals.
    simultaneous : bool
        Whether to report simultaneous confidence bands, as for :class:`LTMLE`.
    n_multiplier : int, default=10_000
        The number of multiplier draws behind each band.
    multiplier_kind : {"rademacher", "mammen", "normal"}, default="mammen"
        The distribution of the multiplier draws.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a probability or a difference of two probabilities:
        ``"logit"`` builds it on the logit of the estimate's position in its range
        (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : {"normal", "t"}, default="normal"
        ``"t"`` bands each estimate at the critical value's tail on its own Student t
        reference, with degrees of freedom from its influence curve
        (:func:`~cleverly.inference.simultaneous_bands`).
    random_state : int or None
        The seed of the outer split, inherited by every learner ``random_state`` that is
        ``None``, including a Super Learner's candidates.
    run_id : str or None
        An identifier of your own, recorded on :attr:`LongitudinalResult.provenance`.
    n_jobs : int
        Worker count for the parallel fan-out.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    keep_learners : bool
        Keep each fold's fitted learner of every nuisance, in every draw, on the result as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    n_bootstrap : int
        Full-refit bootstrap replicates, ``0`` for none, computed as for :class:`LTMLE`.
        A cross-fitted bootstrap interval is experimental.
    bootstrap_resampling : {"auto", "iid", "cluster"}
        ``"auto"`` resamples clusters when ``id=`` is declared, and rows otherwise.
    bootstrap_interval : {"percentile", "bca"}, default="percentile"
        The pointwise bootstrap interval, as for :class:`LTMLE`.
    density_bins : int or None
        The bin count of a continuous node's conditional density, as for :class:`LTMLE`.
    ratio : {"density", "classifier"} or None
        How a continuous node's policy ratio is estimated, as for :class:`LTMLE`.  ``None``
        chooses per fit.
    ratio_trim : float or None
        The per-node ratio trim, as for :class:`LTMLE`.  Each partial weight
        :math:`W_{t,s}` is then the product of the trimmed ratios, as in ``lmtp``
        (:func:`~cleverly.longitudinal.sdr.trimmed_factors`).
    hazard_pooling : {"node", "pooled"}
        The pooling, as for :class:`LTMLE`.  Each cross-fitted fold pools its own censoring
        model.
    repeats : int
        How many independent draws of the outer split the fit combines by their median,
        as for :class:`LTMLE`.
    variance : {"influence_curve", "policy_weighted"}
        The variance of every reported interval, as for :class:`LTMLE`.
    max_memory_bytes : int or None
        The budget of the memory guard, as for :class:`LTMLE`: the fit predicts the peak of
        the whole call before any learner and raises ``LongitudinalMemoryError``, a
        :class:`~cleverly.exceptions.MethodConfigurationError`, when the prediction exceeds
        the budget.  ``None`` reads the memory available when the fit starts and checks
        nothing where the platform does not report it.  The prediction counts the arrays the
        estimator holds, calibrated with logistic and linear learners and a GLM outcome, plus
        an allowance for the default learner library or a ``GLM`` as treatment learner on the
        binned density route; other learners' own memory is not counted.  Outside the
        calibrated ranges, which the "Memory" section of
        ``docs/technical-reference/longitudinal-tmle.md`` lists, it is an extrapolation.  The
        hazard path limit that :class:`LTMLE` also applies does not arise here.
    restricted_horizons : sequence of float, default=()
        Restriction times :math:`\tau`, as for :class:`LTMLE`.  Each adds every regimen's
        restricted means and their differences, read from the SDR risks at the grid times
        below :math:`\tau`, which by linearity is the SDR estimate of the restricted mean.
        With restriction times, no regimen label may equal a stored difference
        label ``d vs ref``.
    replicate_variance : {"linearized", "refit"}, default="linearized"
        The variance on data with a replicate design (:mod:`cleverly.data.replicates`).
        ``"linearized"`` replicates each estimate's influence curve under every replicate
        weight column (:mod:`cleverly.inference.replicate`). ``"refit"`` is refused: the
        recursion has no stacked estimating equations to refit.
    **refused : Any
        ``alpha``, ``max_iter``, ``tol``, ``stopping``, ``step_bound``, ``step_search`` and
        ``iterate``, which raise :class:`MethodConfigurationError` because the estimator fits no
        fluctuation, and each point-treatment keyword that :class:`LTMLE` refuses.

    See Also
    --------
    LTMLE : The targeted estimator of the same parameters.
    sdr : The one-call form of this estimator.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.longitudinal import SDR
    >>> frame, _ = make_longitudinal(n=200, seed=0)
    >>> result = SDR(
    ...     {"always": 1, "never": 0},
    ...     n_folds=1,
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     censoring_learner=LogisticRegression(max_iter=1000),
    ... ).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )
    >>> sorted(result.estimates)
    ['ate_regimen[never vs always]', 'ey_regimen[always]', 'ey_regimen[never]']
    >>> result.config.estimator
    'sdr'
    """

    _estimator: ClassVar[str] = "sdr"
    _retention_guard: ClassVar[bool] = True

    def __init__(
        self,
        regimens: Any,
        *,
        reference: str | None = None,
        horizons: Sequence[int] | None = None,
        msm: MSM | None = None,
        outcome_learner: Learner | None = None,
        pseudo_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        censoring_learner: Learner | None = None,
        competing_learner: Learner | None = None,
        n_folds: int = 10,
        learner_folds: int = 5,
        g_bounds: CumulativeGBounds = "auto",
        q_bounds: tuple[float, float] | None = None,
        alpha_sig: float = 0.05,
        simultaneous: bool = True,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        keep_learners: bool = False,
        n_bootstrap: int = 0,
        bootstrap_resampling: Resampling = "auto",
        bootstrap_interval: BootstrapInterval = "percentile",
        density_bins: int | None = None,
        ratio: str | None = None,
        ratio_trim: float | None = None,
        hazard_pooling: str = "node",
        repeats: int = 1,
        variance: str = "influence_curve",
        max_memory_bytes: int | None = None,
        restricted_horizons: Sequence[float] = (),
        replicate_variance: str = "linearized",
        **refused: Any,
    ) -> None:
        self.replicate_variance = replicate_variance
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)
        self.restricted_horizons = _restricted_times(restricted_horizons)
        if "joint_learner" in refused or "joint_initial" in refused:
            raise joint_learner_refusal("SDR")
        if "node_bounds" in refused:
            raise MethodConfigurationError.from_refusal(node_bounds_refusal("the SDR estimator"))
        named = [name for name in SDR_REFUSED_SETTINGS if name in refused]
        if named:
            raise MethodConfigurationError.from_refusal(sdr_no_fluctuation_refusal(named[0]))
        super().__init__(
            regimens,
            reference=reference,
            horizons=horizons,
            msm=msm,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            n_folds=n_folds,
            learner_folds=learner_folds,
            g_bounds=g_bounds,
            q_bounds=q_bounds,
            alpha_sig=alpha_sig,
            simultaneous=simultaneous,
            n_multiplier=n_multiplier,
            multiplier_kind=multiplier_kind,
            band_scale=band_scale,
            band_reference=band_reference,
            random_state=random_state,
            run_id=run_id,
            n_jobs=n_jobs,
            threads_per_fit=threads_per_fit,
            keep_learners=keep_learners,
            n_bootstrap=n_bootstrap,
            bootstrap_resampling=bootstrap_resampling,
            bootstrap_interval=bootstrap_interval,
            density_bins=density_bins,
            ratio=ratio,
            ratio_trim=ratio_trim,
            hazard_pooling=hazard_pooling,
            repeats=repeats,
            variance=variance,
            **refused,
        )

    def _resolve_tilts(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> tuple[Plan, ...]:
        """Refuse an odds tilt node: an SDR fit needs a policy that does not read the law.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Returns
        -------
        tuple of Plan
            The plans, unchanged.

        Raises
        ------
        CapabilityError
            When a plan holds a tilt node.
        """
        if any(plan.has_tilt for plan in plans):
            raise CapabilityError.from_refusal(SDR_TILT_REFUSAL)
        return plans

    def _pseudo_learner(self, seed: int | None) -> Learner:
        """The learner of every node before the horizon, unclipped by default.

        A transform leaves ``[0, 1]``, and ``lmtp`` regresses it as it is.  So the default
        is the regression :class:`~cleverly.learners.SuperLearner` without the clip that
        :func:`~cleverly.learners.super_learner.resolve_learner` puts on its default.
        """
        if self.pseudo_learner is None and self.outcome_learner is None:
            return SuperLearner(
                task="regression",
                n_folds=self.learner_folds,
                clip=None,
                random_state=seed,
                n_jobs=1,
            )
        return super()._pseudo_learner(seed)


#: The settings :class:`IPSI` refuses with :data:`~cleverly.methods.IPSI_NO_FLUCTUATION`.
IPSI_REFUSED_SETTINGS: tuple[str, ...] = (
    "alpha",
    "max_iter",
    "tol",
    "stopping",
    "step_bound",
    "step_search",
    "iterate",
    "targeting",
    "fluctuation",
)


class IPSI(_SequentialEstimator):
    r"""Incremental propensity-score interventions over time, by Kennedy's estimator.

    An odds tilt multiplies each unit's odds of treatment at a node by :math:`\delta_t`
    (Kennedy 2019, Equation (1)).  A node with three or more levels takes one factor per
    level, :math:`q_t(a \mid H_t) \propto \delta_{t,a}\pi_t(a \mid H_t)`, declared as
    ``Incremental({level: factor})``.  The plan is identified without treatment positivity
    at its tilt nodes (Theorem 1).  The estimator is Algorithm 1 of Kennedy (2019), with the
    dropout weights of Kim, Kennedy and Naimi (2021, Algorithm 1): the mean of the efficient
    influence function at nuisances fitted by the training-fold recursion.  It fits no
    fluctuation.  The influence function has a mechanism term at each tilt node, so the
    estimator is not doubly robust: the treatment mechanism must be consistent at every
    tilt node (Kennedy 2019, Section 3.3).  See :mod:`cleverly.longitudinal.ipsi` for the
    recursion.

    ``IPSI`` is Kennedy's odds tilt.  ``lmtp::ipsi`` is the risk-ratio tilt of Díaz et al.
    (2023), which this package fits as :class:`~cleverly.interventions.RiskRatioTilt` with
    :class:`LTMLE` or :class:`SDR`.

    **A repeated outcome.**  With ``outcome=Repeated([...])`` the fit reports one mean per
    horizon.  Each horizon is the end-of-study fit of the panel truncated after it, with
    :math:`Y_h` as the outcome and each earlier :math:`Y_s` as a covariate.  The functional at
    horizon :math:`h` is Theorem 3.1 of Kim, Kennedy and Naimi (2021) at :math:`t = h`.  The
    influence function is their Theorem 4.1 on the prefix.  The band of ``simultaneous=True``
    covers the declared tilts and horizons jointly, which is their Theorem 5.1 restricted to
    the declared finite grid of :math:`\delta`.  It does not cover the values of :math:`\delta`
    between the declared ones.  The estimator is singly robust: a wrong treatment mechanism
    leaves a bias that a correct outcome regression does not remove.

    Parameters
    ----------
    regimens : mapping, sequence of Incremental, or sequence of regimens
        The plans.  A sequence of :class:`~cleverly.interventions.Incremental` objects is
        shorthand: each one tilts every node, and its ``name`` is the label.  One
        ``Incremental`` applies to every node, so a scalar needs two levels at each node and
        a mapping key must be a level of each node.  A mapping
        value ``Incremental(2.0)`` tilts every node.  A
        :class:`~cleverly.longitudinal.DynamicRegimen` can hold a different tilt per node,
        and label, rule and known-policy nodes beside the tilts.  A plan with no tilt node
        is accepted, so a tilt can be contrasted with a static plan on one fit.
    reference : str or None
        The regimen every contrast is taken against, the first declared by default.  It
        must be one of ``regimens``: list ``Incremental(1.0)`` to contrast with the natural
        course.  Under dropout, :math:`\psi(1)` is the mean with dropout prevented, not the
        observed mean.
    horizons : sequence of int or None
        The horizons of a survival or repeated outcome, as for :class:`LTMLE`.  ``None``
        reports every node.  A repeated outcome reports one mean per horizon, each from the
        truncated end-of-study fit.  Refused on a fit with one end-of-study outcome.
    msm : MSM or None
        A working model over the regimen and horizon cells.  Each cell's influence-function
        values are projected onto it.  The identity link is supported.  A logit or log
        projection that does not converge is refused.
    outcome_learner : object or None
        The regression at the reported horizon, as for :class:`LTMLE`.
    pseudo_learner : object or None
        The regression of every earlier node.  It defaults to ``outcome_learner``, and
        otherwise to a regression :class:`~cleverly.learners.SuperLearner` with no clip,
        as ``npcausal::ipsi`` fits it.
    treatment_learner : object or None
        The treatment mechanism at each node.  At a tilt node it is part of the estimand.
    censoring_learner : object or None
        The censoring mechanism at each node.
    competing_learner : object or None
        The learner of each eliminated competing event (``eliminate=`` on the data), fit on
        the rows that passed censoring at the node.  ``None`` uses the censoring learner.
    n_folds : int
        Outer cross-fitting folds.  Above one fold, each fold fits every nuisance on its
        training rows alone, and its held-out rows take the influence function from that
        fold's models (Kennedy 2019, Algorithm 1).  One split needs at least five realized
        folds; two to four are refused.  One fold is Kennedy's Algorithm 2, which
        needs Donsker-type conditions.
    learner_folds : int
        The inner folds of a default :class:`~cleverly.learners.SuperLearner`.
    g_bounds : "auto", float or tuple of float, default="auto"
        The bound pair of the cumulative censoring, label, rule and policy factors.  The
        tilt factor is never bounded.  ``"auto"`` resolves at the Kish effective size as on
        :class:`LTMLE`; the truncation status of LTMLE and SDR does not apply here.
    q_bounds : tuple of float or None
        The bounds of a continuous outcome, as for :class:`LTMLE`.
    alpha_sig : float
        Significance level for confidence intervals.
    simultaneous : bool
        Whether to report simultaneous confidence bands over the plans and horizons.  The
        band covers the declared plans only, not a continuum of :math:`\delta`.
    n_multiplier : int, default=10_000
        The number of multiplier draws behind each band.
    multiplier_kind : {"rademacher", "mammen", "normal"}, default="mammen"
        The distribution of the multiplier draws.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a probability or a difference of two probabilities:
        ``"logit"`` builds it on the logit of the estimate's position in its range
        (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : {"normal", "t"}, default="normal"
        ``"t"`` bands each estimate at the critical value's tail on its own Student t
        reference, with degrees of freedom from its influence curve
        (:func:`~cleverly.inference.simultaneous_bands`).
    random_state : int or None
        The seed of the outer split, inherited by every learner ``random_state`` that is
        ``None``, including a Super Learner's candidates.
    run_id : str or None
        An identifier of your own, recorded on :attr:`LongitudinalResult.provenance`.
    n_jobs : int
        Worker count for the parallel fan-out.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` keeps the setting in force:
        :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    keep_learners : bool
        Keep each fold's fitted learner of every nuisance, in every draw, on the result as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    n_bootstrap : int
        Full-refit bootstrap replicates, ``0`` for none.  The bootstrap publishes the
        interval that ``bootstrap_interval`` names and a sup-t band beside the fit's own
        interval.
    bootstrap_resampling : {"auto", "iid", "cluster"}
        ``"auto"`` resamples clusters when ``id=`` is declared, and rows otherwise.
    bootstrap_interval : {"percentile", "bca"}
        The bootstrap interval, as for :class:`LTMLE`.  ``"bca"`` needs ``n_bootstrap``.
    hazard_pooling : {"node", "pooled"}
        The pooling, as for :class:`LTMLE`.
    repeats : int
        How many independent draws of the outer split the fit combines by their median,
        as for :class:`LTMLE`.
    variance : {"influence_curve"}
        The variance of the reported intervals.  ``"policy_weighted"`` raises
        :class:`~cleverly.exceptions.CapabilityError`
        (:data:`~cleverly.methods.IPSI_POLICY_VARIANCE_REFUSAL`): that variance reads node
        residuals only, and IPSI's influence function adds a term for the estimated treatment
        mechanism.
    max_memory_bytes : int or None
        The budget of the memory guard, as for :class:`SDR`.
    replicate_variance : {"linearized", "refit"}, default="linearized"
        The variance on data with a replicate design (:mod:`cleverly.data.replicates`).
        ``"linearized"`` replicates each estimate's influence curve under every replicate
        weight column (:mod:`cleverly.inference.replicate`). ``"refit"`` is refused: the
        recursion has no stacked estimating equations to refit.
    **refused : Any
        ``alpha``, ``max_iter``, ``tol``, ``stopping``, ``step_bound``, ``step_search``,
        ``iterate``, ``targeting`` and ``fluctuation``, which raise
        :class:`MethodConfigurationError` because the estimator fits no fluctuation, and each
        point-treatment keyword that :class:`LTMLE` refuses.  ``ratio_trim`` other than
        ``None`` raises :class:`~cleverly.exceptions.CapabilityError`
        (:data:`~cleverly.methods.IPSI_RATIO_TRIM_REFUSAL`).

    See Also
    --------
    LTMLE : The targeted estimator of static, dynamic and known-policy plans.
    ipsi : The one-call form of this estimator.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.interventions import Incremental
    >>> from cleverly.longitudinal import IPSI
    >>> frame, _ = make_longitudinal(n=200, seed=0)
    >>> result = IPSI(
    ...     [Incremental(1.0), Incremental(2.0)],
    ...     n_folds=1,
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     censoring_learner=LogisticRegression(max_iter=1000),
    ... ).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )
    >>> sorted(result.estimates)
    ['ate_regimen[odds x2 vs natural course]', 'ey_regimen[natural course]', 'ey_regimen[odds x2]']
    >>> result.config.estimator
    'ipsi'
    """

    _estimator: ClassVar[str] = "ipsi"
    _retention_guard: ClassVar[bool] = True
    _density_only_ratio: ClassVar[str | None] = "this estimator reads the density route only"

    def __init__(
        self,
        regimens: Any,
        *,
        reference: str | None = None,
        horizons: Sequence[int] | None = None,
        msm: MSM | None = None,
        outcome_learner: Learner | None = None,
        pseudo_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        censoring_learner: Learner | None = None,
        competing_learner: Learner | None = None,
        n_folds: int = 10,
        learner_folds: int = 5,
        g_bounds: CumulativeGBounds = "auto",
        q_bounds: tuple[float, float] | None = None,
        alpha_sig: float = 0.05,
        simultaneous: bool = True,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        keep_learners: bool = False,
        n_bootstrap: int = 0,
        bootstrap_resampling: Resampling = "auto",
        bootstrap_interval: BootstrapInterval = "percentile",
        hazard_pooling: str = "node",
        repeats: int = 1,
        variance: str = "influence_curve",
        max_memory_bytes: int | None = None,
        replicate_variance: str = "linearized",
        **refused: Any,
    ) -> None:
        self.replicate_variance = replicate_variance
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)
        if variance == "policy_weighted":
            raise CapabilityError.from_refusal(IPSI_POLICY_VARIANCE_REFUSAL)
        if "joint_learner" in refused or "joint_initial" in refused:
            raise joint_learner_refusal("IPSI")
        if "node_bounds" in refused:
            raise MethodConfigurationError.from_refusal(node_bounds_refusal("IPSI"))
        if any(name in refused for name in IPSI_REFUSED_SETTINGS):
            raise MethodConfigurationError.from_refusal(IPSI_NO_FLUCTUATION)
        if refused.pop("ratio_trim", None) is not None:
            raise CapabilityError.from_refusal(IPSI_RATIO_TRIM_REFUSAL)
        super().__init__(
            _tilt_shorthand(regimens),
            reference=reference,
            horizons=horizons,
            msm=msm,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            n_folds=n_folds,
            learner_folds=learner_folds,
            g_bounds=g_bounds,
            q_bounds=q_bounds,
            alpha_sig=alpha_sig,
            simultaneous=simultaneous,
            n_multiplier=n_multiplier,
            multiplier_kind=multiplier_kind,
            band_scale=band_scale,
            band_reference=band_reference,
            random_state=random_state,
            run_id=run_id,
            n_jobs=n_jobs,
            threads_per_fit=threads_per_fit,
            keep_learners=keep_learners,
            n_bootstrap=n_bootstrap,
            bootstrap_resampling=bootstrap_resampling,
            bootstrap_interval=bootstrap_interval,
            hazard_pooling=hazard_pooling,
            repeats=repeats,
            variance=variance,
            **refused,
        )

    @fits_a_copy
    @records_fit
    @carries_threads
    @cost_checked()
    def fit(self, data: Any, **kwargs: Any) -> LongitudinalResult:
        """Fit on a wide dataframe, or on an already-built :class:`LongitudinalData`.

        The keywords are those of :meth:`LTMLE.fit`.  A declared treatment mechanism at a
        tilt node removes that node's mechanism term from the influence function, because
        the tilt is then a known policy (Kennedy 2019, Section 3.3).

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            One wide frame, a row per unit and a column per node, or a container.
        **kwargs : Any
            The column and declaration keywords of :meth:`LTMLE.fit`.

        Returns
        -------
        LongitudinalResult
            The plan estimates, their contrasts or working-model coefficients, and the fits
            behind them.

        Raises
        ------
        MethodConfigurationError
            When ``data`` is a point-treatment :class:`~cleverly.CausalData`.
        """
        from ..data.causal_data import CausalData

        if isinstance(data, CausalData):
            raise MethodConfigurationError.from_refusal(IPSI_POINT_REFUSAL)
        return super().fit(data, **kwargs)

    def _planned_fits(self, data: Any, **kwargs: Any) -> PlannedFits:
        """The learner fits :meth:`fit` would make on the same arguments, counted unfitted.

        Parameters
        ----------
        data : DataFrame or LongitudinalData
            As :meth:`fit`.
        **kwargs : Any
            As :meth:`fit`.

        Returns
        -------
        PlannedFits
            The record.

        Raises
        ------
        MethodConfigurationError
            When ``data`` is a point-treatment :class:`~cleverly.CausalData`.
        """
        from ..data.causal_data import CausalData

        if isinstance(data, CausalData):
            raise MethodConfigurationError.from_refusal(IPSI_POINT_REFUSAL)
        return super()._planned_fits(data, **kwargs)

    def _resolve_tilts(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> tuple[Plan, ...]:
        """Refuse a plan node this estimator has no ratio for, before any learner.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Returns
        -------
        tuple of Plan
            The plans, unchanged.

        Raises
        ------
        CapabilityError
            When a plan sets a node by a modified treatment policy or a risk-ratio tilt, or
            when the design holds one baseline decision over every node.
        """
        if data.treatment_held:
            raise CapabilityError.from_refusal(IPSI_HELD_TREATMENT_REFUSAL)
        for plan in plans:
            for time in plan.mtp_nodes:
                node = plan.regimen.plan[time - 1]  # type: ignore[union-attr]
                kind = type(node).__name__
                raise CapabilityError.from_refusal(
                    tilt_mix_refusal(
                        plan.label,
                        data.treatment_names[time - 1],
                        "a risk-ratio tilt"
                        if kind == "RiskRatioTilt"
                        else f"a modified treatment policy ({kind})",
                    )
                )
        return plans

    def _pseudo_learner(self, seed: int | None) -> Learner:
        """The learner of every node before the horizon, unclipped by default."""
        if self.pseudo_learner is None and self.outcome_learner is None:
            return SuperLearner(
                task="regression",
                n_folds=self.learner_folds,
                clip=None,
                random_state=seed,
                n_jobs=1,
            )
        return super()._pseudo_learner(seed)


class _Baseline(_SequentialEstimator, metaclass=ABCMeta):
    """The settings the two baseline estimators share and refuse.

    Both fit in sample with no fluctuation and no working model, and every learner defaults to
    a main-terms :class:`~cleverly.learners.GLM`, as R ``ltmle``'s ``SL.library="glm"``.  The
    class is abstract: each baseline names the regressions its status reads.
    """

    def _fit_diagnostic_mechanism(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        *,
        treatment_learner: Learner,
        censoring_learner: Learner,
        competing_learner: Learner | None = None,
        folds: Folds,
    ) -> Mechanism:
        """Fit the diagnostic mechanism, and degrade the diagnostics when it cannot fit.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        treatment_learner : Learner
            The treatment mechanism learner.
        censoring_learner : Learner
            The censoring mechanism learner.
        competing_learner : Learner or None
            The learner of an eliminated competing event; ``None`` uses the censoring learner.
        folds : Folds
            The single in-sample fold.

        Returns
        -------
        Mechanism
            The fitted mechanism, or one that holds ``nan`` everywhere.

        Warns
        -----
        PositivityWarning
            When the mechanism cannot fit.
        """
        try:
            return fit_mechanism(
                data,
                plans,
                treatment_learner=treatment_learner,
                censoring_learner=censoring_learner,
                competing_learner=competing_learner,
                folds=folds,
                n_jobs=self.n_jobs,
                density_bins=self.density_bins,
                ratio=self._route,
            )
        except DataError as error:
            remedy = GCOMP_CLASSIFIER_REMEDY if self._route == "classifier" else ""
            _warn(
                GCOMP_MECHANISM_WARNING.format(error=error, remedy=remedy),
                PositivityWarning,
                stacklevel=5,
            )
            return _unavailable_mechanism(data, plans)

    @abstractmethod
    def _parametric(
        self,
        outcome_learner: Learner,
        pseudo_learner: Learner,
        mechanism: Mechanism,
        horizons: Sequence[int],
        plans: Sequence[Plan],
    ) -> bool:
        """Whether every regression the estimator reads is a GLM.

        Parameters
        ----------
        outcome_learner : Learner
            The resolved outcome learner.
        pseudo_learner : Learner
            The resolved pseudo-outcome learner.
        mechanism : Mechanism
            The fitted mechanism.
        horizons : sequence of int
            The reported horizons.
        plans : sequence of Plan
            The resolved plans.

        Returns
        -------
        bool
            Whether the status may report an interval.
        """

    def __init__(
        self,
        regimens: Any,
        *,
        reference: str | None = None,
        horizons: Sequence[int] | None = None,
        outcome_learner: Learner | None = None,
        pseudo_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        censoring_learner: Learner | None = None,
        competing_learner: Learner | None = None,
        n_folds: int = 1,
        g_bounds: CumulativeGBounds = "auto",
        q_bounds: tuple[float, float] | None = None,
        alpha_sig: float = 0.05,
        simultaneous: bool = True,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: str = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        keep_learners: bool = False,
        n_bootstrap: int = 0,
        bootstrap_resampling: Resampling = "auto",
        density_bins: int | None = None,
        ratio: str | None = None,
        msm: MSM | None = None,
        max_memory_bytes: int | None = None,
        **refused: Any,
    ) -> None:
        if "joint_learner" in refused or "joint_initial" in refused:
            raise joint_learner_refusal(type(self).__name__)
        if "node_bounds" in refused:
            raise MethodConfigurationError.from_refusal(node_bounds_refusal(type(self).__name__))
        named = [name for name in SDR_REFUSED_SETTINGS if name in refused]
        if named:
            raise MethodConfigurationError.from_refusal(
                baseline_no_fluctuation_refusal(named[0], type(self).__name__)
            )
        if msm is not None:
            raise CapabilityError(refusal=BASELINE_MSM_REFUSAL)
        if refused.get("ratio_trim") is not None:
            raise CapabilityError(refusal=BASELINE_RATIO_TRIM_REFUSAL)
        if refused.get("hazard_pooling", "node") != "node":
            raise CapabilityError(refusal=BASELINE_HAZARD_POOLING_REFUSAL)
        # Both leak through ``**refused`` to the shared constructor, which would accept and
        # ignore the first and publish an interval no baseline offers for the second.
        if refused.get("variance", "influence_curve") == "policy_weighted":
            raise CapabilityError(refusal=BASELINE_POLICY_VARIANCE_REFUSAL)
        if refused.get("bootstrap_interval", "percentile") != "percentile":
            raise CapabilityError(refusal=BASELINE_BCA_REFUSAL)
        super().__init__(
            regimens,
            reference=reference,
            horizons=horizons,
            outcome_learner=outcome_learner,
            pseudo_learner=pseudo_learner,
            treatment_learner=GLM() if treatment_learner is None else treatment_learner,
            censoring_learner=GLM() if censoring_learner is None else censoring_learner,
            competing_learner=competing_learner,
            n_folds=n_folds,
            g_bounds=g_bounds,
            q_bounds=q_bounds,
            alpha_sig=alpha_sig,
            simultaneous=simultaneous,
            n_multiplier=n_multiplier,
            multiplier_kind=multiplier_kind,
            band_scale=band_scale,
            band_reference=band_reference,
            random_state=random_state,
            run_id=run_id,
            n_jobs=n_jobs,
            threads_per_fit=threads_per_fit,
            keep_learners=keep_learners,
            n_bootstrap=n_bootstrap,
            bootstrap_resampling=bootstrap_resampling,
            density_bins=density_bins,
            ratio=ratio,
            **refused,
        )
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)

    def _memory_check(
        self, prepared: LongitudinalData, *, resolved: tuple[Plan, ...] | None = None, **counts: Any
    ) -> _baseline_memory.BaselinePrediction:
        """The baselines' memory guard, before any learner (X137).

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        resolved : tuple of Plan or None
            The resolved plans, or ``None`` when a fitted tuner sets them.
        **counts : Any
            The counts of the call, of which the baselines read ``plans`` and ``horizons``.

        Returns
        -------
        BaselinePrediction
            The prediction the call was admitted with.

        Raises
        ------
        LongitudinalMemoryError
            When the prediction exceeds the budget.
        """
        return _baseline_memory.check_baseline(
            self.max_memory_bytes,
            _baseline_memory.baseline_counts(
                self,
                prepared,
                plans=resolved,
                regimens=counts["plans"],
                horizons=counts["horizons"],
            ),
        )

    def _validate_settings(self) -> None:
        """Refuse cross-fitting before any other setting is read."""
        if isinstance(self.repeats, (int, np.integer)) and self.repeats > 1:
            raise CapabilityError(refusal=baseline_repeats_refusal(type(self).__name__))
        if self.n_folds > 1:
            raise CapabilityError(refusal=baseline_cross_fit_refusal(type(self).__name__))
        super()._validate_settings()

    def _resolve_tilts(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> tuple[Plan, ...]:
        """Read a tilt with a known mechanism as a known policy, and refuse the rest.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Returns
        -------
        tuple of Plan
            The plans, with each tilt node read as a known policy.

        Raises
        ------
        CapabilityError
            When a tilt node's treatment mechanism is estimated.
        """
        try:
            return super()._resolve_tilts(data, plans)
        except CapabilityError as error:
            raise CapabilityError(refusal=BASELINE_TILT_REFUSAL) from error


class SequentialGComputation(_Baseline):  # numpydoc ignore=PR01,PR02
    r"""Sequential g-computation of a treatment regimen over time.

    The iterated conditional expectation form of the longitudinal g-formula (Bang and Robins
    2005, Section 4).  It runs the backward sequential regression of :class:`LTMLE` with no
    fluctuation, and the estimate is the weighted mean of the first node's prediction.  See
    :mod:`cleverly.longitudinal.baselines`.

    The estimate is consistent only when every outcome regression is correctly specified.
    With every regression a :class:`~cleverly.learners.GLM`, the interval is the stacked
    estimating equation of the GLM fits and the estimate (Stefanski and Boos 2002, Section 2).
    That interval is valid for the target only when every GLM is correctly specified.  Under
    misspecification it covers the limit of the misspecified fit.  With another learner the
    fit takes the ``"adaptive_baseline_plugin"`` status: the point estimate stands, and the
    diagnostic curve is the efficient influence curve at the untargeted fits.

    The treatment and censoring mechanisms are fitted for the positivity diagnostics only.
    The estimate does not read them, and ``g_bounds`` moves only those diagnostics.

    Parameters
    ----------
    regimens : mapping, Regimen, DynamicRegimen, or sequence of regimens
        The regimens, as for :class:`LTMLE`.  Modified treatment policies are accepted: the
        recursion predicts each node regression at the policy's dose.
    reference : str or None
        The regimen every contrast is taken against, as for :class:`LTMLE`.
    horizons : sequence of int or None
        The survival horizons, as for :class:`LTMLE`.
    outcome_learner : object or None
        The regression at the reported horizon.  The default is a main-terms
        :class:`~cleverly.learners.GLM`.
    pseudo_learner : object or None
        The regression of every earlier node.  It defaults to ``outcome_learner``.
    treatment_learner : object or None
        The treatment mechanism of the diagnostics.  The default is a
        :class:`~cleverly.learners.GLM`.
    censoring_learner : object or None
        The censoring mechanism of the diagnostics.  The default is a
        :class:`~cleverly.learners.GLM`.
    competing_learner : object or None
        The learner of each eliminated competing event (``eliminate=`` on the data), fit on
        the rows that passed censoring at the node.  ``None`` uses the censoring learner.
    n_folds : int
        Must be ``1``.  The estimator fits in sample.
    g_bounds : "auto", float or tuple of float, default="auto"
        The cumulative bound of the diagnostic clever covariate.  ``"auto"`` resolves at the
        Kish effective size as on :class:`LTMLE`.
    q_bounds : tuple of float or None
        The known support of a continuous outcome.  A binomial-family GLM on a continuous
        outcome needs it.
    alpha_sig : float
        Significance level for confidence intervals.
    simultaneous : bool
        Whether to report simultaneous confidence bands, as for :class:`LTMLE`.
    n_multiplier : int, default=10_000
        The number of multiplier draws behind each band.
    multiplier_kind : {"rademacher", "mammen", "normal"}, default="mammen"
        The distribution of the multiplier draws.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a probability or a difference of two probabilities:
        ``"logit"`` builds it on the logit of the estimate's position in its range
        (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : {"normal", "t"}, default="normal"
        ``"t"`` bands each estimate at the critical value's tail on its own Student t
        reference, with degrees of freedom from its influence curve
        (:func:`~cleverly.inference.simultaneous_bands`).
    random_state : int or None
        The seed inherited by every learner ``random_state`` that is ``None``, including a
        Super Learner's candidates.
    run_id : str or None
        An identifier of your own, recorded on :attr:`LongitudinalResult.provenance`.
    n_jobs : int
        Worker count for the parallel fan-out.
    max_memory_bytes : int or None
        The budget, in bytes, of the memory guard, which predicts the peak of the whole call
        before any learner and raises ``LongitudinalMemoryError``, a
        :class:`~cleverly.exceptions.MethodConfigurationError`, above it.  ``None`` reads the
        memory available when the fit starts
        (:func:`~cleverly.utils.memory.available_memory`), and checks nothing where the platform
        does not report it.  The prediction counts the arrays the estimator holds, measured with
        ``GLM`` learners; another learner's own working memory is not counted, nor is the import
        of the dataframe libraries by a process's first rule or policy, about 20 MB.  The budget
        changes no reported number.
    keep_learners : bool
        Keep each fold's fitted learner of every nuisance, in every draw, on the result as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    n_bootstrap : int
        Full-refit bootstrap replicates, ``0`` for none.  When the fit publishes its interval
        (every model a :class:`~cleverly.learners.GLM`), the bootstrap publishes a
        percentile interval and a sup-t band. When the fit withholds its interval
        (``"adaptive_baseline_plugin"``), the bootstrap sd and percentile range are reported
        as diagnostics only.
    bootstrap_resampling : {"auto", "iid", "cluster"}
        ``"auto"`` resamples clusters when ``id=`` is declared, and rows otherwise.
    bootstrap_interval : {"percentile"}, default="percentile"
        The bootstrap interval.  The baselines report the percentile interval only;
        ``"bca"`` raises :class:`~cleverly.exceptions.CapabilityError`
        (:data:`~cleverly.methods.BASELINE_BCA_REFUSAL`): fit :class:`LTMLE` or :class:`SDR`
        for the BCa interval.
    density_bins : int or None
        The bin count of a continuous node's diagnostic density.  Setting it makes
        ``ratio=None`` resolve to the density route.
    ratio : {"density", "classifier"} or None
        How a continuous node's diagnostic policy ratio is estimated.  ``None`` chooses
        per fit, as for :class:`LTMLE`.
    msm : None
        Refused: a working model over regimens is fitted by :class:`LTMLE` or :class:`SDR`.
    **refused : Any
        ``alpha``, ``max_iter`` and ``tol``, which raise :class:`TypeError` because the
        estimator fits no fluctuation, and each point-treatment keyword that :class:`LTMLE`
        refuses.  ``ratio_trim`` other than ``None`` and ``hazard_pooling`` other than
        ``"node"`` raise :class:`CapabilityError`.

    See Also
    --------
    SequentialIPW : The inverse probability weighted estimator of the same parameters.
    LTMLE : The targeted estimator of the same parameters.
    gcomp : The one-call form of this estimator.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.longitudinal import SequentialGComputation
    >>> frame, _ = make_longitudinal(n=300, seed=0)
    >>> result = SequentialGComputation({"always": 1, "never": 0}).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )
    >>> sorted(result.estimates)
    ['ate_regimen[never vs always]', 'ey_regimen[always]', 'ey_regimen[never]']
    >>> result.inference_status
    'influence_curve'
    """

    _estimator: ClassVar[str] = "gcomp"

    def __init__(
        self,
        regimens: Any,
        *,
        outcome_learner: Learner | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            regimens,
            outcome_learner=GLM() if outcome_learner is None else outcome_learner,
            **kwargs,
        )

    def _refuse_design(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> None:
        """Refuse a binomial GLM on a continuous outcome with no declared scale.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Raises
        ------
        CapabilityError
            When the outcome is continuous, ``q_bounds`` is ``None`` and a read GLM is not
            Gaussian.
        """
        if not _needs_outcome_bounds(data, self.q_bounds):
            return
        pseudo = self.outcome_learner if self.pseudo_learner is None else self.pseudo_learner
        if any(
            isinstance(learner, GLM) and learner.family != "gaussian"
            for learner in (self.outcome_learner, pseudo)
        ):
            raise CapabilityError(refusal=GCOMP_SCALE_REFUSAL)

    def _fit_mechanism(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        *,
        treatment_learner: Learner,
        censoring_learner: Learner,
        competing_learner: Learner | None = None,
        folds: Folds,
        supplied: SuppliedFactors | None = None,
    ) -> Mechanism:
        """Fit the diagnostic mechanism, and degrade the diagnostics when it cannot fit.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        treatment_learner : Learner
            The treatment mechanism learner.
        censoring_learner : Learner
            The censoring mechanism learner.
        competing_learner : Learner or None
            The learner of an eliminated competing event; ``None`` uses the censoring learner.
        folds : Folds
            The single in-sample fold.
        supplied : SuppliedFactors or None
            Factors a joint learner supplies; only :class:`LTMLE` has one, so ``None``.

        Returns
        -------
        Mechanism
            The fitted mechanism, or one that holds ``nan`` everywhere.
        """
        return self._fit_diagnostic_mechanism(
            data,
            plans,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            folds=folds,
        )

    def _parametric(
        self,
        outcome_learner: Learner,
        pseudo_learner: Learner,
        mechanism: Mechanism,
        horizons: Sequence[int],
        plans: Sequence[Plan],
    ) -> bool:
        """Whether every outcome regression is a GLM.

        Parameters
        ----------
        outcome_learner : Learner
            The resolved outcome learner.
        pseudo_learner : Learner
            The resolved pseudo-outcome learner.
        mechanism : Mechanism
            The diagnostic mechanism, which the estimate does not read.
        horizons : sequence of int
            The reported horizons.
        plans : sequence of Plan
            The resolved plans.

        Returns
        -------
        bool
            ``True`` when the outcome learner, and the pseudo-outcome learner of a fit with a
            node before its last horizon, are GLMs.
        """
        if not isinstance(outcome_learner, GLM):
            return False
        return max(horizons) == 1 or isinstance(pseudo_learner, GLM)


class SequentialIPW(_Baseline):  # numpydoc ignore=PR01,PR02
    r"""Inverse probability weighting of a treatment regimen over time.

    The estimate reweights the units that follow a regimen by the cumulative ratio of the
    intervention density to the treatment and censoring mechanism, the clever covariate of
    :class:`LTMLE`.  ``normalization="hajek"`` divides the weighted outcome sum by the weight
    sum, as R ``ltmle``'s ``CalcIPTW`` does.  ``"horvitz_thompson"`` divides by ``n``.  A
    survival risk under Hajek is the product of the IPW discrete hazards, and a competing
    cause's incidence is their Aalen-Johansen sum.  See :mod:`cleverly.longitudinal.baselines`.

    The estimate is consistent only when every treatment and censoring model is correctly
    specified.  With every model a :class:`~cleverly.learners.GLM`, the interval is the
    stacked estimating equation of the mechanism fits and the estimate, which adds the
    projection term of each mechanism score (Lunceford and Davidian 2004, Section 3.1).  That
    interval is valid for the target only when every GLM is correctly specified.  With
    another learner the fit takes the ``"adaptive_baseline_plugin"`` status, and the
    diagnostic curve is the fixed-mechanism curve.

    Parameters
    ----------
    regimens : mapping, Regimen, DynamicRegimen, or sequence of regimens
        The regimens, as for :class:`LTMLE`.  A modified treatment policy is refused.
    normalization : {"hajek", "horvitz_thompson"}
        How the weighted outcome sum is normalized.
    reference : str or None
        The regimen every contrast is taken against, as for :class:`LTMLE`.
    horizons : sequence of int or None
        The survival horizons, as for :class:`LTMLE`.
    treatment_learner : object or None
        The treatment mechanism at each node.  The default is a
        :class:`~cleverly.learners.GLM`.
    censoring_learner : object or None
        The censoring mechanism at each node.  The default is a
        :class:`~cleverly.learners.GLM`.
    competing_learner : object or None
        The learner of each eliminated competing event (``eliminate=`` on the data), fit on
        the rows that passed censoring at the node.  ``None`` uses the censoring learner.
    n_folds : int
        Must be ``1``.  The estimator fits in sample.
    g_bounds : "auto", float or tuple of float, default="auto"
        The bound pair applied to each cumulative mechanism probability.  ``"auto"``
        resolves at the Kish effective size as on :class:`LTMLE`; the truncation status of
        LTMLE and SDR does not apply here.  A bound that binds changes the estimator, and
        :func:`~cleverly.longitudinal.estimator.longitudinal_truncation_curve` replays it.
    q_bounds : tuple of float or None
        The bounds of a continuous outcome, as for :class:`LTMLE`.
    alpha_sig : float
        Significance level for confidence intervals.
    simultaneous : bool
        Whether to report simultaneous confidence bands, as for :class:`LTMLE`.
    n_multiplier : int, default=10_000
        The number of multiplier draws behind each band.
    multiplier_kind : {"rademacher", "mammen", "normal"}, default="mammen"
        The distribution of the multiplier draws.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a probability or a difference of two probabilities:
        ``"logit"`` builds it on the logit of the estimate's position in its range
        (:func:`~cleverly.inference.simultaneous_bands`).
    band_reference : {"normal", "t"}, default="normal"
        ``"t"`` bands each estimate at the critical value's tail on its own Student t
        reference, with degrees of freedom from its influence curve
        (:func:`~cleverly.inference.simultaneous_bands`).
    random_state : int or None
        The seed inherited by every learner ``random_state`` that is ``None``, including a
        Super Learner's candidates.
    run_id : str or None
        An identifier of your own, recorded on :attr:`LongitudinalResult.provenance`.
    n_jobs : int
        Worker count for the parallel fan-out.
    max_memory_bytes : int or None
        The budget, in bytes, of the memory guard, which predicts the peak of the whole call
        before any learner and raises ``LongitudinalMemoryError``, a
        :class:`~cleverly.exceptions.MethodConfigurationError`, above it.  ``None`` reads the
        memory available when the fit starts
        (:func:`~cleverly.utils.memory.available_memory`), and checks nothing where the platform
        does not report it.  The prediction counts the arrays the estimator holds, measured with
        ``GLM`` learners; another learner's own working memory is not counted, nor is the import
        of the dataframe libraries by a process's first rule or policy, about 20 MB.  The budget
        changes no reported number.
    keep_learners : bool
        Keep each fold's fitted learner of every nuisance, in every draw, on the result as
        ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        Keeping changes no reported number.
    n_bootstrap : int
        Full-refit bootstrap replicates, ``0`` for none.  When the fit publishes its interval
        (every model a :class:`~cleverly.learners.GLM`), the bootstrap publishes a
        percentile interval and a sup-t band. When the fit withholds its interval
        (``"adaptive_baseline_plugin"``), the bootstrap sd and percentile range are reported
        as diagnostics only.
    bootstrap_resampling : {"auto", "iid", "cluster"}
        ``"auto"`` resamples clusters when ``id=`` is declared, and rows otherwise.
    bootstrap_interval : {"percentile"}, default="percentile"
        The bootstrap interval.  The baselines report the percentile interval only;
        ``"bca"`` raises :class:`~cleverly.exceptions.CapabilityError`
        (:data:`~cleverly.methods.BASELINE_BCA_REFUSAL`): fit :class:`LTMLE` or :class:`SDR`
        for the BCa interval.
    **refused : Any
        ``outcome_learner``, ``pseudo_learner``, ``density_bins``, ``ratio`` and ``msm``,
        which raise because the estimator fits no outcome regression and no density ratio;
        ``alpha``, ``max_iter`` and ``tol``, which raise :class:`TypeError`; and each
        point-treatment keyword that :class:`LTMLE` refuses.  ``ratio_trim`` other than
        ``None`` and ``hazard_pooling`` other than ``"node"`` raise
        :class:`CapabilityError`.

    See Also
    --------
    SequentialGComputation : The sequential regression estimator of the same parameters.
    LTMLE : The targeted estimator of the same parameters.
    ipw : The one-call form of this estimator.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.longitudinal import SequentialIPW
    >>> frame, _ = make_longitudinal(n=300, seed=0)
    >>> result = SequentialIPW({"always": 1, "never": 0}).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )
    >>> sorted(result.estimates)
    ['ate_regimen[never vs always]', 'ey_regimen[always]', 'ey_regimen[never]']
    >>> result.config.normalization
    'hajek'
    """

    _estimator: ClassVar[str] = "ipw"
    _density_only_ratio: ClassVar[str | None] = "this estimator reads the density route only"

    def __init__(
        self,
        regimens: Any,
        *,
        normalization: str = "hajek",
        **kwargs: Any,
    ) -> None:
        for name in ("outcome_learner", "pseudo_learner"):
            if kwargs.pop(name, None) is not None:
                raise CapabilityError(
                    IPW_OUTCOME_LEARNER_REFUSAL.format(name=name),
                    reason=RefusalReason.INVALID_DECLARATION,
                )
        if kwargs.get("density_bins") is not None:
            raise CapabilityError(
                IPW_DENSITY_REFUSAL.format(name="density_bins"),
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if kwargs.get("ratio") not in (None, "density"):
            raise CapabilityError(
                IPW_DENSITY_REFUSAL.format(name="ratio"),
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if normalization not in IPW_NORMALIZATIONS:
            raise ValueError(
                f"normalization must be one of {list(IPW_NORMALIZATIONS)}; got "
                f"{normalization!r}. 'hajek' divides the weighted outcome sum by the weight "
                "sum, and 'horvitz_thompson' divides it by n"
            )
        self.normalization = normalization
        # IPW fits no outcome regression.  The template is a GLM rather than ``None`` so the
        # replay recipe clones a learner with no seed to audit, as it does for the mechanism.
        super().__init__(regimens, outcome_learner=GLM(), **kwargs)

    def _normalization(self) -> str | None:
        """The declared normalization."""
        return self.normalization

    def _refuse_design(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> None:
        """Refuse a modified treatment policy.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Raises
        ------
        CapabilityError
            When a plan holds a modified treatment policy node.
        """
        if any(plan.has_mtp for plan in plans):
            raise CapabilityError(refusal=IPW_MTP_REFUSAL)

    def _fit_mechanism(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        *,
        treatment_learner: Learner,
        censoring_learner: Learner,
        competing_learner: Learner | None = None,
        folds: Folds,
        supplied: SuppliedFactors | None = None,
    ) -> Mechanism:
        """Fit the mechanism and keep each node's model for the stacked curve.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        treatment_learner : Learner
            The treatment mechanism learner.
        censoring_learner : Learner
            The censoring mechanism learner.
        competing_learner : Learner or None
            The learner of an eliminated competing event; ``None`` uses the censoring learner.
        folds : Folds
            The single in-sample fold.
        supplied : SuppliedFactors or None
            Factors a joint learner supplies; only :class:`LTMLE` has one, so ``None``.

        Returns
        -------
        Mechanism
            The fitted mechanism with its models.
        """
        return fit_mechanism(
            data,
            plans,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            folds=folds,
            n_jobs=self.n_jobs,
            keep_models=True,
        )

    def _parametric(
        self,
        outcome_learner: Learner,
        pseudo_learner: Learner,
        mechanism: Mechanism,
        horizons: Sequence[int],
        plans: Sequence[Plan],
    ) -> bool:
        """Whether every fitted treatment and censoring model is a GLM.

        Parameters
        ----------
        outcome_learner : Learner
            Unused: IPW fits no outcome regression.
        pseudo_learner : Learner
            Unused.
        mechanism : Mechanism
            The fitted mechanism with its models.
        horizons : sequence of int
            The reported horizons.
        plans : sequence of Plan
            Unused.

        Returns
        -------
        bool
            ``True`` when every kept model is a GLM.
        """
        return mechanism_reads_parametric(mechanism)


def _unavailable_mechanism(data: LongitudinalData, plans: Sequence[Plan]) -> Mechanism:
    """A mechanism that holds ``nan`` at every factor, for a diagnostic fit that failed."""
    missing = np.full(data.n, np.nan)
    by_plan = {plan.label: missing for plan in plans}
    levels = [len(level) for level in data.treatment_levels]
    return Mechanism(
        treatment=tuple(dict(by_plan) for _ in range(data.n_times)),
        censoring=tuple(dict(by_plan) for _ in range(data.n_times)),
        treatment_observed=tuple(np.full((data.n, k), np.nan) for k in levels),
        censoring_observed=tuple(missing for _ in data.censoring_names),
        policy_numerators={
            plan.label: {
                time: missing for time in range(1, data.n_times + 1) if plan.is_mtp_node(time)
            }
            for plan in plans
            if plan.has_mtp
        },
    )


def _tilt_shorthand(regimens: Any) -> Any:
    """Read a sequence of :class:`~cleverly.interventions.Incremental` as one plan each.

    Each tilt broadcasts to every node, under its own ``name``.  Any other argument passes
    through, and :func:`~cleverly.longitudinal.regimen.resolve_regimens` reads it.
    """
    from ..interventions.incremental import Incremental

    if (
        isinstance(regimens, Sequence)
        and not isinstance(regimens, (str, bytes))
        and regimens
        and all(isinstance(entry, Incremental) for entry in regimens)
    ):
        names = [entry.name for entry in regimens]
        if len(set(names)) != len(names):
            raise DataError(
                f"two tilts share the name {sorted(n for n in names if names.count(n) > 1)[0]!r}; "
                "a name labels a parameter, so give each Incremental its own name="
            )
        return {entry.name: entry for entry in regimens}
    return regimens


class ParametricGFormula(_Baseline):
    r"""The parametric g-formula of a treatment regimen over time, by forward simulation.

    The estimator fits a conditional model for every time-varying covariate at nodes ``2..T``,
    for the outcome (or the discrete hazards of a survival outcome), and for the natural
    treatment where a plan reads it.  It then simulates each unit's history forward under each
    regimen and averages the simulated outcomes (Robins 1986; Taubman et al. 2009; McGrath
    et al. 2020).  The estimate is consistent only when every fitted law is correctly
    specified, and the draw order within a node defines non-nested models.  See
    :mod:`cleverly.longitudinal.gformula`.

    With every model a :class:`~cleverly.learners.GLM`, the interval stacks the estimating
    equations of the models and the estimate (Stefanski and Boos 2002, Section 2).  The
    simulation error is part of that interval, and ``result.simulation`` reports its share of
    the variance.  Any other learner gives the ``"adaptive_baseline_plugin"`` status: the point
    estimate stands, the interval is withheld, and a diagnostic curve stays under
    ``plugin_std_error``.

    Parameters
    ----------
    regimens : mapping, Regimen, DynamicRegimen, or sequence of regimens
        The regimens, as for :class:`LTMLE`.  Static, dynamic, known stochastic and modified
        treatment policies are accepted, and so is an odds tilt.  A tilt, and a modified
        treatment policy at a node ``t >= 2``, draw the natural treatment from a fitted model,
        or from the declared mechanism (``treatment_probabilities=``) of a node that has one.
        A fixed number at a continuous treatment node is a fixed dose, and a known rule
        (``rule_kind="known"``) there sets the dose from the simulated history.  Either reads
        the model of the dose and reports a support diagnostic.
    n_draws : int
        The simulated histories per unit behind the estimate.
    n_derivative_draws : int or None
        The simulated histories per unit behind the parameter derivatives, at least two.
        ``None`` takes the larger of ``n_draws`` and ten.
    covariate_types : mapping or None
        The type of each time-varying column at nodes ``2..T``, as ``"binary"``,
        ``"categorical"`` or ``"normal"``.  A tuple of one-hot columns is one categorical
        variable.  A column with values in ``{0, 1}`` is binary without a declaration, and
        any other undeclared column is refused.
    covariate_learner : object or None
        The template of every covariate model.  The default is a main-terms
        :class:`~cleverly.learners.GLM`.  A Gaussian covariate needs a GLM.
    outcome_learner : object or None
        The outcome model of an end-of-study outcome.  The default is a main-terms
        :class:`~cleverly.learners.GLM` of the outcome's family.
    hazard_learner : object or None
        The template of every hazard model of a survival outcome.  The default is a GLM.
    pseudo_learner : object or None
        Refused when given: the estimator fits no sequential pseudo-outcome regression.
    **kwargs : Any
        The settings of :class:`SequentialGComputation` that apply: ``reference``,
        ``horizons``, ``treatment_learner`` (the natural-treatment models and the diagnostic
        mechanism), ``censoring_learner``, ``competing_learner``, ``g_bounds``, ``q_bounds``,
        ``alpha_sig``, ``simultaneous``, ``n_multiplier``, ``multiplier_kind``, ``band_scale``,
        ``band_reference``, ``random_state``, ``run_id``, ``n_jobs``, ``max_memory_bytes``,
        ``n_bootstrap``, ``bootstrap_resampling``, ``bootstrap_interval``, ``density_bins`` and
        ``ratio``.
        ``n_folds`` must be ``1``.  ``msm``, ``alpha``, ``max_iter`` and ``tol`` are refused.
        The bootstrap behaves as for :class:`SequentialGComputation`: a percentile interval
        and a sup-t band when the fit publishes its
        interval, and diagnostics only when it withholds it.

    See Also
    --------
    SequentialGComputation : The iterated conditional expectation form of the same parameter.
    LTMLE : The targeted estimator of the same parameter.
    gformula : The one-call form of this estimator.

    Notes
    -----
    A repeated outcome is refused; LTMLE, SDR and IPSI fit one.  The simulation draws come from a
    counter-based Philox generator keyed by ``random_state``, so a fit repeats exactly.

    A declared treatment mechanism at a tilt node, or at a modified-treatment-policy node
    ``t >= 2``, replaces the natural-treatment model.  The simulation reads the declared
    probabilities of each unit as that unit's natural law at every simulated history, so the
    draw is the declared law only when the declaration does not depend on a covariate that the
    simulation redraws.  That node has no learner and no score term.  A unit with no declared
    value at such a node is refused.

    A fit with a fixed dose or a rule-set dose reports no mechanism diagnostics for any regimen
    of the fit, because a dose has no density ratio.  Fit the other regimens in a separate call to
    read their diagnostics.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.longitudinal import ParametricGFormula
    >>> frame, _ = make_longitudinal(n=300, seed=0)
    >>> result = ParametricGFormula(
    ...     {"always": 1, "never": 0}, covariate_types={"L2": "normal"}, random_state=0
    ... ).fit(
    ...     frame,
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ... )
    >>> sorted(result.estimates)
    ['ate_regimen[never vs always]', 'ey_regimen[always]', 'ey_regimen[never]']
    >>> result.inference_status
    'influence_curve'
    """

    _estimator: ClassVar[str] = "parametric_gformula"
    #: Forward simulation fits no sequential pseudo-outcome regression.
    _regresses_pseudo: ClassVar[bool] = False
    _allow_set_dose: ClassVar[bool] = True
    _simulated_rules: ClassVar[bool] = True
    #: The simulation draws the natural dose from its fitted law and reads no ratio.
    _reads_density_ratio: ClassVar[bool] = False
    _density_only_ratio: ClassVar[str | None] = "this estimator reads the density route only"

    def __init__(
        self,
        regimens: Any,
        *,
        n_draws: int = 10,
        n_derivative_draws: int | None = None,
        covariate_types: Mapping[Any, str] | None = None,
        covariate_learner: Learner | None = None,
        outcome_learner: Learner | None = None,
        hazard_learner: Learner | None = None,
        pseudo_learner: Learner | None = None,
        **kwargs: Any,
    ) -> None:
        if pseudo_learner is not None:
            raise CapabilityError(refusal=GFORMULA_PSEUDO_REFUSAL)
        _validate_learner(covariate_learner, "covariate_learner")
        _validate_learner(hazard_learner, "hazard_learner")
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
            raise ValueError(f"n_draws must be a positive integer; got {n_draws!r}")
        if n_derivative_draws is not None and (
            isinstance(n_derivative_draws, bool)
            or not isinstance(n_derivative_draws, (int, np.integer))
            or n_derivative_draws < 2
        ):
            raise ValueError(
                "n_derivative_draws must be an integer of at least 2, or None; got "
                f"{n_derivative_draws!r}. The leave-one-copy-out baseline of the score-function "
                "derivative needs a second copy"
            )
        self.n_draws = int(n_draws)
        self.n_derivative_draws = (
            max(self.n_draws, 10) if n_derivative_draws is None else int(n_derivative_draws)
        )
        self.covariate_types = covariate_types
        self.covariate_learner = covariate_learner
        self.hazard_learner = hazard_learner
        #: The outcome learner as the caller declared it: ``None`` is a GLM of the data's family.
        self._declared_outcome = outcome_learner
        #: A test hook, not API, that replaces the simulation with exact terms.
        self._exact: Callable[..., Any] | None = None
        super().__init__(
            _tilt_shorthand(regimens),
            outcome_learner=GLM() if outcome_learner is None else outcome_learner,
            **kwargs,
        )

    def _resolve_tilts(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> tuple[Plan, ...]:
        """Keep an odds tilt as it is: the simulation draws the tilted treatment itself.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Returns
        -------
        tuple of Plan
            The plans, unchanged.
        """
        return plans

    def _refuse_design(self, data: LongitudinalData, plans: tuple[Plan, ...]) -> None:
        """Refuse a setting or a covariate that the simulation cannot fit, before any learner.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.

        Raises
        ------
        CapabilityError
            When the data declare a Markov order, a plan holds a risk-ratio tilt or an odds
            tilt at a node with other than two levels, a covariate is untyped, a learner is declared
            that nothing reads, a learner carries a family the fit overrides, a Gaussian
            covariate has a learner that is not a GLM, a binomial GLM meets a continuous
            outcome with no declared scale, or a declared treatment mechanism is missing for a
            unit at a node whose natural treatment the simulation draws.
        """
        _check_gformula_plans(data, plans)
        variables = resolve_covariates(data, self.covariate_types)
        for argument, learner in (
            ("covariate_learner", self.covariate_learner),
            ("hazard_learner", self.hazard_learner),
            ("treatment_learner", self.treatment_learner),
        ):
            if isinstance(learner, GLM) and learner.family != "auto":
                raise CapabilityError(
                    f"{argument}=GLM(family={learner.family!r}) names a family, and the fit "
                    "chooses the family of each model from its response: binomial for a "
                    "binary one, multinomial for a categorical one, Gaussian for a normal one.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=f"Pass {argument}=GLM() with the default family.",
                )
        if data.is_survival and self._declared_outcome is not None:
            raise CapabilityError(
                "outcome_learner= has nothing to fit on a survival outcome: the outcome law is "
                "the discrete hazard at each node.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass hazard_learner= instead.",
            )
        if not data.is_survival and self.hazard_learner is not None:
            raise CapabilityError(
                "hazard_learner= has nothing to fit on an end-of-study outcome.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass outcome_learner= instead.",
            )
        normal = [
            variable
            for node in variables
            for variable in node
            if variable.modelled and variable.kind == "normal"
        ]
        if normal and not (
            self.covariate_learner is None or isinstance(self.covariate_learner, GLM)
        ):
            raise normal_learner_refusal("covariate_learner", normal[0].name)
        if (
            data.family != "binomial"
            and self.q_bounds is None
            and isinstance(self._declared_outcome, GLM)
            and self._declared_outcome.family != "gaussian"
        ):
            raise CapabilityError(refusal=GCOMP_SCALE_REFUSAL)

    def _refuse_undeclared_policy_scale(
        self, data: LongitudinalData, plans: Sequence[Plan]
    ) -> None:
        """Keep a continuous outcome under a modified treatment policy without ``q_bounds``.

        R-f1 of X40 protects the [0, 1] outcome map of the sequential regressions.  The
        simulation fits the outcome law on its own scale and maps nothing, so the refusal
        does not apply here; :meth:`_refuse_design` keeps the scale refusal that does.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : sequence of Plan
            The resolved plans.
        """

    def _fit_mechanism(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        *,
        treatment_learner: Learner,
        censoring_learner: Learner,
        competing_learner: Learner | None = None,
        folds: Folds,
        supplied: SuppliedFactors | None = None,
    ) -> Mechanism:
        """Fit the diagnostic mechanism, and degrade the diagnostics when it cannot fit.

        A fixed dose or a rule-set dose has no density ratio, so a fit with one reports no
        mechanism diagnostics and reads the support diagnostic of ``result.simulation``
        instead.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        treatment_learner : Learner
            The treatment mechanism learner.
        censoring_learner : Learner
            The censoring mechanism learner.
        competing_learner : Learner or None
            The learner of an eliminated competing event; ``None`` uses the censoring learner.
        folds : Folds
            The single in-sample fold.
        supplied : SuppliedFactors or None
            Factors a joint learner supplies; only :class:`LTMLE` has one, so ``None``.

        Returns
        -------
        Mechanism
            The fitted mechanism, or one that holds ``nan`` everywhere.
        """
        if has_set_dose(data, plans):
            return _unavailable_mechanism(data, plans)
        return self._fit_diagnostic_mechanism(
            data,
            plans,
            treatment_learner=treatment_learner,
            censoring_learner=censoring_learner,
            competing_learner=competing_learner,
            folds=folds,
        )

    def _plan_fits_mechanism(self, prepared: LongitudinalData, plans: Sequence[Plan]) -> bool:
        """Whether the diagnostic mechanism is fitted: not beside a set dose.

        Parameters
        ----------
        prepared : LongitudinalData
            The prepared panel.
        plans : sequence of Plan
            The resolved plans.

        Returns
        -------
        bool
            As :meth:`_fit_mechanism` decides.
        """
        return not has_set_dose(prepared, plans)

    def _parametric(
        self,
        outcome_learner: Learner,
        pseudo_learner: Learner,
        mechanism: Mechanism,
        horizons: Sequence[int],
        plans: Sequence[Plan],
    ) -> bool:
        """The placeholder: the fitted models decide, in :meth:`_simulated_parametric`.

        Parameters
        ----------
        outcome_learner : Learner
            The resolved outcome learner.
        pseudo_learner : Learner
            The resolved pseudo-outcome learner.
        mechanism : Mechanism
            The diagnostic mechanism.
        horizons : sequence of int
            The reported horizons.
        plans : sequence of Plan
            The resolved plans.

        Returns
        -------
        bool
            ``True`` here.
        """
        return True

    def _simulated_parametric(self, parametric: bool, fits: Mapping[str, RegimenFit]) -> bool:
        """Whether every model the estimate read is a GLM, from the fit's own report.

        Parameters
        ----------
        parametric : bool
            The value before the fit.
        fits : mapping of str to RegimenFit
            The fits of the recursion.

        Returns
        -------
        bool
            The report's flag.
        """
        for fit in fits.values():
            if fit.simulation is not None and fit.simulation.report is not None:
                return bool(fit.simulation.report.parametric)
        return parametric

    def _preflight_followers(
        self,
        data: LongitudinalData,
        plans: tuple[Plan, ...],
        horizons: Sequence[int],
        folds: Folds,
    ) -> None:
        """Skip the follower check: a regimen with no follower is extrapolation by the model.

        The aliased-design refusal of the simulation covers the cases the model cannot
        extrapolate.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel.
        plans : tuple of Plan
            The resolved plans.
        horizons : sequence of int
            The reported horizons.
        folds : Folds
            The realized outer split.

        Raises
        ------
        CapabilityError
            When a treatment node is a vector with a dose component.
        """
        for time in range(1, data.n_times + 1):
            if data.node_kind(time) == "mixed":
                raise CapabilityError.from_refusal(GFORMULA_MIXED_NODE_REFUSAL)

    def _gformula_settings(self, data: LongitudinalData) -> GFormulaSettings | None:
        """The simulation settings: draws, learners and a seed drawn from ``random_state``.

        Parameters
        ----------
        data : LongitudinalData
            The prepared panel, which the settings do not read.

        Returns
        -------
        GFormulaSettings
            The settings the simulation reads.
        """
        # A sequence of its own, so the seed shares nothing with the bootstrap's spawned children
        # or with any other consumer of ``random_state``.
        if self.random_state is None:
            note_fresh_entropy()
        entropy = np.random.SeedSequence(self.random_state).entropy
        assert isinstance(entropy, int)
        child = np.random.SeedSequence([entropy, _SIMULATION_SEED_TAG])
        seed = int(child.generate_state(1, dtype=np.uint64)[0]) >> 2
        return GFormulaSettings(
            n_draws=self.n_draws,
            n_derivative_draws=self.n_derivative_draws,
            covariate_types=self.covariate_types,
            # A declared learner with no seed of its own takes the fit's, as resolve_learner
            # gives it on every other estimator, so a seeded fit repeats exactly.
            covariate_learner=seed_unset(self.covariate_learner, self.random_state),
            outcome_learner=seed_unset(self._declared_outcome, self.random_state),
            hazard_learner=seed_unset(self.hazard_learner, self.random_state),
            treatment_learner=seed_unset(self.treatment_learner, self.random_state),
            seed=seed,
            exact=self._exact,
            reference=self.reference,
        )

    def _finish(
        self,
        result: LongitudinalResult,
        reported: _Reported,
        fits: Mapping[str, RegimenFit],
    ) -> LongitudinalResult:
        """Attach the simulation report, with the Monte Carlo share of every parameter.

        Parameters
        ----------
        result : LongitudinalResult
            The result before any bootstrap.
        reported : _Reported
            The names, estimates and contributing fits.
        fits : mapping of str to RegimenFit
            The fits of the recursion.

        Returns
        -------
        LongitudinalResult
            The result, with ``simulation`` set.

        Warns
        -----
        MonteCarloWarning
            When the simulation is more than 10% of a parameter's variance.
        """
        shares: dict[str, float] = {}
        for name, contributors in reported.contributors.items():
            curve = contributors[0].influence_curve_scaled
            if len(contributors) == 2:
                curve = curve - contributors[1].influence_curve_scaled
            shares[name] = monte_carlo_share(result.data, contributors, curve)
        first = next(iter(fits.values()))
        assert first.simulation is not None
        report = replace(first.simulation.report, monte_carlo_share=shares)
        over = {
            name: share
            for name, share in shares.items()
            if np.isfinite(share) and share > MONTE_CARLO_WARN_SHARE
        }
        if over:
            worst = max(over, key=lambda name: over[name])
            _warn(
                f"the simulation is {over[worst]:.0%} of the variance of {worst!r}"
                + (f" and of {len(over) - 1} other parameter(s)" if len(over) > 1 else "")
                + f", above {MONTE_CARLO_WARN_SHARE:.0%}. The interval includes it. "
                f"Raise n_draws= (now {self.n_draws}) to lower it.",
                MonteCarloWarning,
                stacklevel=4,
            )
        return replace(result, simulation=report)


@dataclass(frozen=True)
class _BoundReplay:
    """One bound's complete replay of the bound-dependent recursion.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        The replayed estimates, in the fit's own report order.
    fits : dict of str to RegimenFit
        The replayed fits, keyed by :func:`_fit_key`.
    msm_fits : tuple of MSMRegimenFit
        The replayed projections, empty without a working model.
    contributors : dict of str to tuple of RegimenFit
        The replayed fits behind each reported name, composed where the name was.
    """

    estimates: dict[str, ParameterEstimate]
    fits: dict[str, RegimenFit]
    msm_fits: tuple[MSMRegimenFit, ...]
    contributors: dict[str, tuple[RegimenFit, ...]]


def _replicates_the_fit(replicate: FrequencyReplicate, result: LongitudinalResult, n: int) -> bool:
    """Whether the fast replicate of the identity resample returns the fit's own estimates.

    The identity resample holds every row once, so the count-weighted replicate must return
    every reported estimate of the fit.  A fit setting that the replicate does not reproduce
    fails this check, and the bootstrap then refits each resample (X164-F1, X164-F3).  So
    does a replicate that raises here, since the refit path drops and counts a failed
    replicate.  ``planned_fits()`` prices the fast path; after a fallback the refits it runs
    are not in that count.

    Parameters
    ----------
    replicate : FrequencyReplicate
        The fast replicate of the fit.
    result : LongitudinalResult
        The fit.
    n : int
        The number of rows of the prepared panel.

    Returns
    -------
    bool
        ``True`` when every estimate agrees to rounding.
    """
    # The check is no draw of the fit: keep no learner, as for every bootstrap replicate.
    with warnings.catch_warnings(), not_kept("bootstrap identity check"):
        warnings.simplefilter("ignore")
        try:
            identity = replicate(np.arange(n))
        except KeepingError:
            raise  # a defect in cleverly, never a failed replicate
        except Exception:  # A replicate that fails here takes the refit.
            return False
    for name, (value, _) in identity.items():
        reported = result.estimates[name].psi
        if not np.isclose(value, reported, rtol=1e-9, atol=1e-12):
            return False
    return True


def _mechanism_declared(data: LongitudinalData) -> bool:
    """Whether the fit divides by a declared factor at every treatment and censoring node."""
    if data.known_mechanisms is None:
        return False
    nodes = range(1, data.n_times + 1)
    if not all(divided_treatment_at(data, time) is not None for time in nodes):
        return False
    return not data.censoring_names or all(
        divided_censoring_at(data, time) is not None for time in nodes
    )


def _replay_truncation_mode(
    result: LongitudinalResult, estimator: str, bounds: tuple[float, float]
) -> str:
    """The ``truncation`` mode of :func:`_estimates` for a replay at ``bounds``.

    A replay reads the truncation status as the fit did
    (:meth:`_SequentialEstimator._truncation_mode`).  The sparse-weight condition reads
    only the pair ``g_bounds="auto"`` resolved to, so a replay of an ``"auto"`` fit takes
    ``"auto"`` at the fitted bound, where it then equals the fit field for field, and
    ``"fixed"`` at every other bound of the grid.
    """
    template = result.estimator
    if template is None:
        mode = "fixed" if estimator in _TRUNCATION_ESTIMATORS else "off"
    else:
        mode = template._truncation_mode()
    if mode == "auto" and tuple(bounds) != tuple(result.config.g_bounds):
        return "fixed"
    return mode


def _refit_bound(
    result: LongitudinalResult,
    draw: LongitudinalRepeat,
    bounds: tuple[float, float],
) -> _BoundReplay:
    """Repeat every bound-dependent regression and targeting update of one draw.

    A hazard fit re-targets its retained initial hazards at ``bounds`` and refits no
    learner, because the bounds enter the targeting and not the hazard regressions.

    Parameters
    ----------
    result : LongitudinalResult
        The fit being replayed. Its prepared data and scaler are reused.
    draw : LongitudinalRepeat
        The draw being replayed. Its mechanism, folds, fold mechanisms and replay recipe
        are reused.
    bounds : tuple of float
        The cumulative bound pair this replay runs under.

    Returns
    -------
    object
        The replayed estimates in the fit's own report order, the per-cell fits, the
        projection fits, and the fits behind each reported name.

    Raises
    ------
    CapabilityError
        When the retained learner templates could not be cloned.
    RuntimeError
        When the replay did not report a parameter the fit reports.
    """

    refuse_learned_regimen_result(result, "a truncation replay")
    refuse_regimen_rules(result.config.regimens)
    refuse_evaluated_msm_functions(result.msm)
    recipe = draw.replay_recipe
    refusal = _hazard_replay_check(recipe, result.data)
    if refusal is not None:
        # Before any targeting: the regressions of the future read targeted later hazards
        # (H31), or each policy had its own weighted walk (H25).
        raise CapabilityError.from_refusal(refusal)
    fits: dict[str, RegimenFit]
    msm_fits: tuple[MSMRegimenFit, ...]
    if recipe.hazard is not None and draw.initial_hazards is not None:
        fits, msm_fits = _run_hazard(
            result.data,
            recipe.plans,
            recipe.hazard.levels,
            draw.mechanism,
            draw.initial_hazards,
            horizons=result.config.horizons,
            g_bounds=bounds,
            alpha=recipe.hazard.alpha,
            algorithm=recipe.hazard.algorithm,
            max_iter=recipe.hazard.max_iter,
            tol=recipe.hazard.tol,
            step_size=recipe.hazard.step_size,
            node_bounds=recipe.node_bounds,
            stopping=recipe.stopping,
            step_bound=recipe.step_bound,
            step_search=recipe.step_search,
            iterate=recipe.iterate,
            separable=recipe.hazard.separable,
            msm=result.msm,
            cross_fitted=not draw.folds.is_single,
        )
    else:
        if recipe.outcome_learner is None or recipe.pseudo_learner is None:
            _refuse_replay(
                LONGITUDINAL_REPLAY_LEARNER_UNCLONABLE, reason=RefusalReason.INVALID_DECLARATION
            )
        fits, msm_fits = _run_recursion(
            result.data,
            recipe.plans,
            draw.mechanism,
            msm=result.msm,
            fold_first=recipe.prefix_pair is not None,
            horizons=result.config.horizons,
            outcome_learner=clone(recipe.outcome_learner),
            pseudo_learner=clone(recipe.pseudo_learner),
            folds=draw.folds,
            scaler=result.scaler,
            g_bounds=bounds,
            alpha=recipe.alpha,
            max_iter=recipe.max_iter,
            tol=recipe.tol,
            n_jobs=recipe.n_jobs,
            estimator=recipe.estimator,
            fold_mechanisms=draw.fold_mechanisms,
            stopping=recipe.stopping,
            step_bound=recipe.step_bound,
            step_search=recipe.step_search,
            iterate=recipe.iterate,
            normalization=recipe.normalization,
            parametric=recipe.parametric,
            node_bounds=recipe.node_bounds,
            joint=None if draw.joint is None else draw.joint.stitched,
        )
    if recipe.estimator != "parametric_gformula":
        fits, msm_fits = with_unseen_histories(
            result.data,
            recipe.plans,
            draw.mechanism,
            fits,
            msm_fits,
            regressions=recipe.estimator != "ipw",
            initial=draw.initial_hazards,
            node_bounds=hazard_bounds(
                recipe.node_bounds, result.data.n_times, result.data.cause_labels or (None,)
            )
            if recipe.hazard is not None
            else None,
        )
    # The fit reports the projected levels, so the replay projects them too.
    if result.msm is None:
        fits = _with_levels(result.data, fits, recipe.plans)
    moves: tuple[tuple[str, str | None, int, float, float], ...] = ()
    if recipe.isotonic:
        fits, moves = _project_fits(fits)
    replay_family = longitudinal_floor_family(
        recipe.estimator,
        cross_fitted=not draw.folds.is_single,
        repeated=result.config.repeats != 1,
    )
    route = result.config.ratio_route
    truncation = _replay_truncation_mode(result, recipe.estimator, bounds)
    replay_scope = FloorScope(
        family=replay_family,
        design=panel_design(result.data),
        policy_route=None if route is None else route.route,
        measured_curve=(
            result.config.survival_model == "iterated_mean" and not result.config.isotonic
        ),
        measured_bounds=measured_cumulative_bounds(result.data, bounds),
    )
    # The status the fit stamped, recomputed from the same data and folds, so the replay at
    # the fitted bound equals the fit in every field ``_fitted_replay_matches`` compares.
    status = _trimmed_status(
        _inference_status(
            result.data,
            draw.folds,
            estimator=recipe.estimator,
            parametric=recipe.parametric,
            repeated=result.config.repeats != 1,
        ),
        draw.mechanism,
    )
    if result.msm is None:
        reference = next(
            plan.regimen for plan in recipe.plans if plan.label == result.config.reference
        )
        if truncation != "off":
            fits = with_omission_errors(result.data, fits, recipe.plans, draw.mechanism, bounds)
        reported = _estimates(
            result.data,
            fits,
            result.scaler,
            reference,
            alpha_sig=result.config.alpha_sig,
            inference=status,
            boundary_reach=recipe.boundary_reach,
            plans=recipe.plans,
            mechanism=draw.mechanism,
            bounds=bounds,
            scope=replay_scope,
            unpooled_hazard=result.estimator.hazard_pooling == "node",
            screen_levels=type(result.estimator) is LTMLE
            and recipe.estimator == "tmle"
            and not recipe.isotonic
            and result.n_repeats == 1,
            truncation=truncation,
            policy=(
                _policy_matrix(
                    result.data,
                    fits,
                    recipe.plans,
                    draw.mechanism,
                    seed=result.config.random_state,
                )
                if result.config.variance == "policy_weighted"
                else None
            ),
        )
    else:
        reported = _msm_estimates(
            result.data,
            msm_fits,
            engine=recipe.estimator,
            level_plans=recipe.plans,
            diagnostic=None
            if truncation == "off"
            else (result.scaler, recipe.plans, draw.mechanism, bounds, recipe.prefix_pair),
            alpha_sig=result.config.alpha_sig,
            inference=status,
            scope=replay_scope,
            corrected=all(item.jackknife is None for item in result.estimates.values()),
        )
    reported = _with_incidence(result.data, reported, msm_fits)
    replayed = dict(reported.estimates)
    contributors = dict(reported.contributors)
    if result.restricted_weights and all(
        risk in replayed for _, weights in result.restricted_weights.values() for risk in weights
    ):
        # A stored restricted mean is a sum of the replayed risks, rebuilt as the fit built
        # it, so each bound's row carries it and the fitted bound reproduces it.
        replayed.update(_restricted_estimates(result, replayed))
        for name, (_, weights) in result.restricted_weights.items():
            contributors[name] = tuple(
                {id(fit): fit for risk in weights for fit in contributors[risk]}.values()
            )
    missing = [name for name in result.estimates if name not in replayed]
    if missing:
        raise RuntimeError(
            f"longitudinal replay at bounds {bounds} omitted reported parameters {missing}"
        )
    # The draw's records are the fit's before the sparse-history label, which the row counts of
    # this replay decide below.
    own = _own_estimates(draw)
    fitted = {name: own.get(name, result.estimates[name]) for name in result.estimates}
    # A report of contrasts alone drops the levels its contrasts hold. The replay labels each
    # one from the record its copy has, then drops it again.
    held = {
        part.name: part
        for estimate in fitted.values()
        for part in estimate.components or ()
        if part.name not in fitted and part.name in contributors
    }
    levels = {
        part.name: part
        for name in result.estimates
        for part in replayed[name].components or ()
        if part.name in held
    }
    if result.data.replicates is not None:
        # Each re-targeted point reads the linearized replicate variance of its own curve, as
        # the fit's estimates do (X2); the refit route refuses the curve before any replay.
        replayed = replicate_estimates(
            {name: replayed[name] for name in result.estimates}, result.data.replicates
        )
        replayed = _withhold_visits(replayed, None)
    reasons = {
        row: _replay_truncation(result, recipe.estimator, bounds, row)
        for row in {
            record.support._ordinary.row
            for estimate in fitted.values()
            for record in (estimate, *(estimate.components or ()))
        }
    }
    # Each estimate reads the floors of its own solves, as the fit's label does.
    read = _label_reads(
        contributors,
        fits.values(),
        model=result.msm is not None,
        isotonic=result.config.isotonic,
    )
    few = {name: few_event_reason(_solve_floors(own)) for name, own in read.items()}
    estimates = {
        name: _with_support_of(
            replayed[name],
            source,
            reasons,
            result.restricted_weights,
            few=few,
        )
        for name, source in fitted.items()
    }
    estimates.update(
        {
            name: _with_support_of(level, held[name], reasons, few=few)
            for name, level in levels.items()
        }
    )
    if result.n_repeats == 1:
        labelled = _replayed_history_labels(estimates, [contributors], recipe.estimator)
        if bounds == result.config.g_bounds and any(draw is kept for kept in result._repeats):
            # The fit wrote its label's reason from its classification, which the result does
            # not keep, so the fitted bound takes the fit's text. ``_fitted_replay_matches``
            # compares the status and the counts behind it.
            shown = {
                part.name: part
                for estimate in result.estimates.values()
                for part in estimate.components or ()
            } | dict(result.estimates)
            labelled = {
                name: replace(estimate, support=shown[name].support._ordinary)
                if estimate is not estimates[name]
                else estimate
                for name, estimate in labelled.items()
            }
        _component_support(
            estimates,
            labelled,
            {
                name: count
                for name, fits_read in contributors.items()
                if (count := _history_count(fits_read)) is not None
            },
        )
        estimates = labelled
    if recipe.prefix_pair is not None:
        estimates = _finish_inner(estimates, result.data)
    # The replayed bound decides which intervals show, and with them which state the limit.
    pooled = pooled_reads(contributors, fits.values(), moves)
    estimates = policy_tie_labels(estimates, pooled, recipe.plans, result.data)
    return _BoundReplay(
        estimates={name: estimates[name] for name in result.estimates},
        fits=fits,
        msm_fits=msm_fits,
        contributors={name: contributors[name] for name in result.estimates},
    )


def _replayed_history_labels(
    estimates: Mapping[str, ParameterEstimate],
    contributors: Sequence[Mapping[str, tuple[RegimenFit, ...]]],
    engine: str,
) -> dict[str, ParameterEstimate]:
    """:func:`sparse_history_labels` of a replay, from the row counts of the replayed fits.

    The label of a curve point is its own bound's: a bound that moves a history's count, or the
    rows that decide a coefficient, across the floor adds or removes the label.
    A single draw passes the completed support to contrast components after the fitted
    bound has taken its original reason. A median has no components.
    """
    out = dict(estimates)
    if engine not in _SPARSE_HISTORY_ENGINES:
        return out
    for name, estimate in estimates.items():
        count = _history_count(fit for draw in contributors for fit in draw.get(name, ()))
        if count is None:
            continue
        note = uncorrected_arm_note(
            count,
            _arm_leverage.ARM_SUPPORT_FLOOR,
            _HISTORY_ROWS,
            corrected=bool(estimate.deciding),
        )
        if not supplies_inference(estimate.inference):
            if estimate.design_status is not None and note is not None:
                before = precedent_status([estimate.design_status, SPARSE_ARM_STATUS])
                out[name] = replace(estimate, design_status=before)
        elif note is not None:
            rows = sparse_rows_note(estimate.deciding)
            joined = " ".join(filter(None, (note, rows)))
            out[name] = with_sparse_note(estimate, joined, counted=not math.isnan(count))
        else:
            out[name] = label_sparse_rows({name: estimate})[name]
    return out


def _curve_estimates(
    result: LongitudinalResult, replays: Sequence[_BoundReplay]
) -> dict[str, ParameterEstimate]:
    """One curve point's estimates: the replay, or the labelled median over the draws' replays."""
    if len(replays) == 1:
        return replays[0].estimates
    return _replayed_history_labels(
        median_estimates(with_precedent_status([replay.estimates for replay in replays])),
        [replay.contributors for replay in replays],
        result._repeats[0].replay_recipe.estimator,
    )


def _replay_truncation(
    result: LongitudinalResult, engine: str, bounds: tuple[float, float], row: str | None
) -> str | None:
    """The truncation sentence of a replay at ``bounds``, or ``None`` (X182-F5).

    The fit's key holds its declared factors and its ratio route; a fit that matched no row
    reads experimental already.
    """
    key = result.config.support_key
    if key is None or row is None or key.engine == ("riesz_tmle",):
        return None
    ratio = str(dict(key.options).get("ratio") or "density")
    return longitudinal_bound_reason(engine, result.data, key.qualifiers, ratio, bounds, row)


def _with_support_of(
    replayed: ParameterEstimate,
    fitted: ParameterEstimate,
    truncation: Mapping[str | None, str | None],
    restricted: Container[str] = (),
    *,
    few: Mapping[str, str | None],
) -> ParameterEstimate:
    """``replayed`` under ``fitted``'s support record, and its components under theirs.

    A replay is built outside the classified fit, so its estimates and the levels a contrast
    records as :attr:`~ParameterEstimate.components` carry no classification until they take
    the fitted estimate's, with the truncation sentence of the replayed bound
    (:func:`~cleverly._support.replay_support`), which ``truncation`` holds by support row, and
    the few-events sentence of its own solves, which ``few`` holds by name. ``restricted``
    names the restricted means.
    """

    def taken(own: ParameterEstimate, source: ParameterEstimate) -> ParameterEstimate:
        # A component without an entry takes the sentence of the contrast that reads it.
        support = replay_support(
            source.support._ordinary,
            truncation[source.support._ordinary.row],
            few.get(own.name, few[replayed.name]),
        )
        if support.width is not None:
            # A replay can show an interval that the fit withheld, so the width is read for the
            # interval of the replay. A restricted mean keeps its kind, which the interval does
            # not show.
            kind, interval = _shown_kind(own)
            if source.name in restricted:
                kind = support.width.kind
            support = with_width(support, support.width.ratios, kind, interval, support.width.scope)
        return replace(own, support=support)

    components = replayed.components
    if components is not None and fitted.components is not None:
        components = (
            taken(components[0], fitted.components[0]),
            taken(components[1], fitted.components[1]),
        )
    return replace(taken(replayed, fitted), components=components)


def _exact_replay_equal(left: Any, right: Any) -> bool:
    """Recursively compare retained numerical fit artifacts without a tolerance."""

    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        return bool(np.array_equal(left, right, equal_nan=True))
    if is_dataclass(left) and not isinstance(left, type):
        return all(
            _exact_replay_equal(getattr(left, item.name), getattr(right, item.name))
            for item in fields(left)
            if not item.metadata.get("interval_annotation")
        )
    if isinstance(left, Mapping):
        return tuple(left) == tuple(right) and all(
            _exact_replay_equal(left[key], right[key]) for key in left
        )
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(
            _exact_replay_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, float) and np.isnan(left):
        return bool(np.isnan(right))
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return left is right


def _fitted_replay_matches(
    result: LongitudinalResult, draw: LongitudinalRepeat, replay: _BoundReplay
) -> bool:
    """Whether replay reproduced every retained bound-dependent fitted artifact of a draw.

    Parameters
    ----------
    result : LongitudinalResult
        The fit being replayed.
    draw : LongitudinalRepeat
        The draw the replay ran.
    replay : object
        The replay run at the fit's own bounds.

    Returns
    -------
    bool
        Whether the estimates, the per-cell fits and the projections all match exactly.
    """

    # A replay never reruns the bootstrap, so the summaries are stripped on both sides.
    # ``_exact_replay_equal`` recurses into every dataclass field and would otherwise
    # refuse every bootstrapped fit.  A contrast's ``components`` are its two levels, whose
    # numbers build the contrast. They are stripped too, and the label and evidence of each
    # are compared by themselves.  The draw's own estimates of the reported names: on a
    # one-draw fit they are the reported estimates.
    reported = result.estimates if result.n_repeats == 1 else _own_estimates(draw)
    fitted = {
        name: replace(reported[name], bootstrap=None, components=None) for name in result.estimates
    }
    replayed = {
        name: replace(e, bootstrap=None, components=None) for name, e in replay.estimates.items()
    }

    def copies(estimates: Mapping[str, ParameterEstimate]) -> dict[str, list[Any]]:
        return {
            name: [
                (part.name, part.support.label, part.support.evidence)
                for part in estimates[name].components or ()
            ]
            for name in result.estimates
        }

    return (
        _exact_replay_equal(fitted, replayed)
        and copies(reported) == copies(replay.estimates)
        and _exact_replay_equal(draw.fits, replay.fits)
        and _exact_replay_equal(draw.msm_fits, replay.msm_fits)
    )


def _consumed_prefixes(
    data: LongitudinalData,
    mechanism: Mechanism,
    plans: Sequence[Plan],
    bounds: tuple[float, float],
) -> dict[str, BoolArray]:
    """Per regimen, which cumulative cells a bound replaced in the mechanism the fit read.

    A recursion divides by one mechanism at any fold count, per regimen or over a working
    model's cells: the out-of-fold pair from
    :meth:`~cleverly.longitudinal.sequential.Mechanism.cumulative_with_unbounded`.  A
    single-fold fit reads it in its one pass.  A cross-fitted fit runs untargeted fold
    recursions, which read no mechanism, and then one pooled fluctuation per node, which
    reads this pair.

    Parameters
    ----------
    data : LongitudinalData
        The prepared data the fit ran on.
    mechanism : Mechanism
        The fitted mechanism.
    plans : sequence of Plan
        The resolved regimens the replay ran.
    bounds : tuple of float
        The cumulative bound pair this replay ran under.

    Returns
    -------
    dict
        Regimen label to one ``(n, T)`` truncation mask.
    """
    return {
        plan.label: _truncated_cells(*mechanism.cumulative_with_unbounded(data, plan, bounds))
        for plan in plans
    }


def _score_cell_truncation_counts(
    fits: Sequence[RegimenFit],
    consumed: Mapping[str, BoolArray],
) -> tuple[int, int]:
    """Count the truncated mechanism cells the reported recursion consumed.

    A *cell* is one ``(node, row)`` cumulative probability the targeting read, and a node's
    cells are its ``trained_on`` rows: the rows whose clever covariate is nonzero, and so
    the rows that node's score is summed over.  That holds at every fold count, because a
    cross-fitted fit solves one pooled fluctuation per node over every follower with the
    out-of-fold mechanism.  The published count therefore has one denominator for a
    single-fold fit and a cross-fitted one.

    Parameters
    ----------
    fits : sequence of RegimenFit
        The fits behind one reported name.
    consumed : mapping
        Regimen label to its truncation mask, from :func:`_consumed_prefixes`.

    Returns
    -------
    tuple of int
        The truncated and the evaluated cell counts.
    """

    truncated = 0
    evaluated = 0
    for fit in fits:
        # A hazard fit divides by the mechanism at each unit's observed level, which its
        # own cumulative arrays hold, rather than by the regimen's.
        mask = (
            consumed[fit.regimen.label]
            if fit.hazard is None
            else _truncated_cells(fit.cumulative_unbounded, fit.cumulative)
        )
        for step in fit.scored_nodes:
            clipped = mask[:, step.time - 1][step.trained_on]
            truncated += int(np.count_nonzero(clipped))
            evaluated += int(clipped.size)
    return truncated, evaluated


def longitudinal_truncation_refusal(result: Any) -> Refusal | None:
    """Why the fitted method of ``result`` has no truncation curve, or ``None``.

    The capability row of ``truncation_curve`` and :func:`longitudinal_truncation_curve`
    both read this, so the row cannot read available while the call refuses.

    Parameters
    ----------
    result : LongitudinalResult
        The fit asked for a curve.

    Returns
    -------
    Refusal or None
        The refusal of a collaborative (``SurvivalCTMLE``) or drift-corrected
        (``SurvivalDRTMLE``) fit, whose replay would rerun a step no study measures, or of
        a g-computation or g-formula fit, which reads no treatment mechanism. ``None``
        when the method admits a curve. A ``riesz_tmle`` fit carries the Riesz record
        (plan 6.2): its replay would rerun the shipped recursion, not its own targeting.
    """
    if getattr(result, "fitted_method", None) == "riesz_tmle":
        from ..riesz.assessment import truncation_refusal

        return truncation_refusal(result)
    if getattr(result, "selection", None) is not None:
        from .collaborative import TRUNCATION_REFUSAL

        return TRUNCATION_REFUSAL
    if getattr(result, "drift", None) is not None:
        from .drift import TRUNCATION_REFUSAL as DRIFT_TRUNCATION_REFUSAL

        return DRIFT_TRUNCATION_REFUSAL
    estimator = getattr(result.config, "estimator", None)
    if jackknife_fit(result):
        return JACKKNIFE_TRUNCATION_REFUSAL
    if refit_fit(result):
        # The refitted replicate variance holds the fitted bounds only (X2, F28).
        return REFIT_LIMIT_REFUSAL
    if estimator == "gcomp":
        return GCOMP_TRUNCATION_REFUSAL
    if estimator == "parametric_gformula":
        return GFORMULA_TRUNCATION_REFUSAL
    return None


def _hazard_replay_check(recipe: Any, data: LongitudinalData) -> Refusal | None:
    """The refusal of a truncation replay of one hazard draw, or ``None``.

    A hazard fit with covariates after baseline refuses first (H31): its regressions of the
    future were fitted on outcomes built from targeted later hazards. Otherwise a hazard plan
    with its own weighted walk refuses (H25).
    """
    if recipe.hazard is None:
        return None
    if later_covariates(data):
        return hazard_replay_refusal()
    walked = [plan.label for plan in recipe.plans if plan.has_mtp]
    return hazard_mtp_replay_refusal(walked[0]) if walked else None


def hazard_replay(result: LongitudinalResult) -> Refusal | None:
    """Why no truncation replay of a hazard fit runs (H31, H25), or ``None``.

    The capability row of ``truncation_curve`` reads this before any call, and the replay
    raises the same record, so the row never reads available while the call refuses.

    Parameters
    ----------
    result : LongitudinalResult
        The fit whose draws are read.

    Returns
    -------
    Refusal or None
        :func:`~cleverly.longitudinal.hazard_backward.hazard_replay_refusal` when a hazard
        draw's design has covariates after baseline; otherwise the record of the first
        modified treatment policy regimen of a hazard draw; ``None`` when neither holds.
    """
    for draw in result._repeats:
        refusal = _hazard_replay_check(draw.replay_recipe, result.data)
        if refusal is not None:
            return refusal
    return None


def _fitted_ratio_trim(result: LongitudinalResult) -> float | None:
    """The ``ratio_trim=`` quantile a fit used, or ``None`` when it trimmed nothing."""
    for trim in result._repeats[0].mechanism.ratio_trims.values():
        return float(trim.quantile)
    return None


def _bound_reaches_a_factor(result: LongitudinalResult) -> bool:
    """Whether the cumulative bound reaches a factor of the fit's mechanism.

    It does on a censored panel, whose censoring factor it bounds; at a categorical node;
    and at a mixed node on the density route, whose categorical factor it bounds.  At a
    continuous node, and at a mixed node on the classifier route, the policy's ratio sits in
    the numerator and no bound reaches it.
    """
    data = result.data
    if data.has_censoring:
        return True
    route = result.config.ratio_route
    density = route is not None and route.route == "density"
    for time in range(1, data.n_decisions + 1):
        kind = data.node_kind(time)
        if kind not in ("continuous", "mixed") or (kind == "mixed" and density):
            return True
    return False


def _ratio_trim_curve(
    result: LongitudinalResult,
    bounds: Sequence[Any],
    estimands: Sequence[str] | None,
) -> Any:
    """:func:`longitudinal_truncation_curve` of a fit with a modified treatment policy.

    Each entry of ``bounds`` is a ``ratio_trim=`` quantile in ``(0, 1)``, or ``None`` for no
    trim.  Each draw is replayed on its stored mechanism with every plan's per-node ratios
    trimmed at that quantile and the targeting run again, at the fit's own cumulative
    bounds and with no nuisance refit.  The replay at the fit's own quantile must reproduce
    the fit.  A row reports the largest trimmed share of the plans behind its estimand and
    the inference status a fit with that trim takes.
    """
    estimator = result.config.estimator
    if estimator in ("gcomp", "parametric_gformula", "ipw"):
        raise CapabilityError(refusal=BASELINE_RATIO_TRIM_REFUSAL)
    if estimator == "ipsi":
        raise CapabilityError.from_refusal(IPSI_RATIO_TRIM_REFUSAL)
    omissions = tuple(
        dict.fromkeys(item for draw in result._repeats for item in draw.replay_recipe.omissions)
    )
    if omissions:
        _refuse_replay(*omissions, reason=RefusalReason.INVALID_DECLARATION)
    try:
        quantiles = tuple(dict.fromkeys(None if q is None else float(q) for q in bounds))
        for quantile in quantiles:
            check_ratio_trim(quantile)
    except (TypeError, ValueError) as error:
        raise CapabilityError.from_refusal(
            _caught_refusal(
                "a longitudinal truncation curve of a modified treatment policy sweeps "
                "ratio_trim=, so its bounds are quantiles in (0, 1), or None for no trim: ",
                error,
            )
        ) from error
    if not quantiles:
        raise CapabilityError(
            "a longitudinal truncation curve needs at least one ratio_trim quantile; the "
            "requested grid is empty.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    try:
        reported = select_estimates(result.estimates, estimands)
    except (KeyError, TypeError, ValueError) as error:
        raise CapabilityError.from_refusal(
            _caught_refusal(
                "a longitudinal truncation curve cannot report the requested estimands: ",
                error,
            )
        ) from error
    fitted_quantile = _fitted_ratio_trim(result)
    fitted_bounds = result.config.g_bounds
    fitted_replays = []
    for draw in result._repeats:
        replay = _refit_bound(result, draw, fitted_bounds)
        if not _fitted_replay_matches(result, draw, replay):
            _refuse_replay(
                LONGITUDINAL_REPLAY_FITTED_BOUND_MISMATCH,
                reason=RefusalReason.INVALID_DECLARATION,
            )
        fitted_replays.append(replay)
    rows: list[dict[str, Any]] = []
    for quantile in quantiles:
        if quantile == fitted_quantile:
            draws = list(result._repeats)
            replays = fitted_replays
        else:
            draws = []
            for draw in result._repeats:
                untrimmed = replace(draw.mechanism, ratio_trims={})
                trims = (
                    {} if quantile is None else _quantile_trims(result, draw, untrimmed, quantile)
                )
                draws.append(replace(draw, mechanism=replace(untrimmed, ratio_trims=trims)))
            replays = [_refit_bound(result, draw, fitted_bounds) for draw in draws]
        estimates = _curve_estimates(result, replays)
        for name in reported:
            shares = [
                draw.mechanism.ratio_trims[fit.regimen.label].trimmed_share
                for draw, replay in zip(draws, replays, strict=True)
                for fit in replay.contributors[name]
                if fit.regimen.label in draw.mechanism.ratio_trims
            ]
            fitted = float(result.estimates[name].psi)
            estimate = float(estimates[name].psi)
            rows.append(
                {
                    "ratio_trim": quantile,
                    "estimand": name,
                    "psi": estimate,
                    "is_fitted_bound": quantile == fitted_quantile,
                    "fitted_ratio_trim": fitted_quantile,
                    "fitted_psi": fitted,
                    "delta_from_fitted": estimate - fitted,
                    "trimmed_share": max(shares, default=0.0),
                    "inference_status": str(display_status(estimates[name].inference)),
                }
            )
    return result.data.frame_like({name: [row[name] for row in rows] for name in rows[0]})


def _quantile_trims(
    result: LongitudinalResult,
    draw: LongitudinalRepeat,
    mechanism: Mechanism,
    quantile: float,
) -> dict[str, Any]:
    """Every plan's trim at ``quantile`` on one draw's untrimmed mechanism, refused as a fit
    would refuse it."""
    try:
        return trim_ratios(result.data, draw.replay_recipe.plans, mechanism, quantile)
    except DataError as error:
        raise CapabilityError.from_refusal(
            _caught_refusal("a longitudinal truncation curve cannot trim at this quantile: ", error)
        ) from error


def longitudinal_truncation_curve(
    result: LongitudinalResult,
    bounds: Sequence[CumulativeGBounds],
    *,
    estimands: Sequence[str] | None = None,
) -> Any:
    """Refit the complete longitudinal recursion at explicit cumulative bounds.

    On a fit with a modified treatment policy whose cumulative bound reaches no factor of
    the mechanism (every node continuous, or mixed on the classifier route), the curve
    sweeps ``ratio_trim=`` instead: each entry of ``bounds`` is a
    quantile in ``(0, 1)``, or ``None`` for no trim, and each row reports the estimate with
    every plan's per-node ratios trimmed there, its trimmed share and the inference status
    a fit with that trim takes.  An engine that refuses ``ratio_trim=`` refuses this curve
    with the same reason.

    Parameters
    ----------
    result : LongitudinalResult
        The fit to replay.
    bounds : sequence
        The cumulative bound grid. A scalar ``b`` means ``(b, 1)``, and a pair is kept
        exactly.  ``"auto"`` is the pair an ``"auto"`` fit ran at, including the parent's pair
        that a refit kept, and on any other fit resolves at the fitted data's effective size.
        Repeated entries are replayed once and reported once.  On a fit that sweeps
        ``ratio_trim=``, the quantiles.
    estimands : sequence of str or None
        Reported estimands to include. All of them are the default.

    Returns
    -------
    dataframe
        One row per distinct bound pair per requested estimand.

    Raises
    ------
    CapabilityError
        When a regimen of the result has a rule node that is not declared
        ``rule_kind="known"``, when the grid is empty or holds a bound this package cannot
        resolve, when it names an estimand this fit does not report, when a pair truncates
        the declared factors' cumulative product that the fit refuses to truncate, or when
        the stored artifacts cannot replay the recursion.
    DataError
        When a regimen of the result carries a ``rule_kind`` outside the three states.

    Notes
    -----
    A replay does not rerun the full-refit bootstrap.  The curve reports point estimates
    only, and the replay comparison at the fitted bound ignores the bootstrap summaries.

    It runs :func:`~cleverly.longitudinal.regimen.refuse_regimen_rules` on
    ``result.config.regimens`` first.  A regimen changed with ``object.__setattr__`` can
    carry a declaration this version refuses, and the replay would report a
    recomputation for it.  A :class:`~cleverly.longitudinal.LearnedRegimen` fit refuses, because a
    replay refits the recursion of rules that a refit would relearn (F27).
    """
    refuse_learned_regimen_result(result, "the truncation curve")
    refuse_regimen_rules(result.config.regimens)
    refuse_evaluated_msm_functions(result.msm)
    refusal = longitudinal_truncation_refusal(result)
    if refusal is not None:
        raise CapabilityError(refusal=refusal)
    refusal = hazard_replay(result)
    if refusal is not None:
        # After the method's own refusal, as the capability row reads them (H31, H25).
        raise CapabilityError.from_refusal(refusal)
    if any(
        plan.has_mtp for draw in result._repeats for plan in draw.replay_recipe.plans
    ) and not _bound_reaches_a_factor(result):
        # A cumulative bound acts on no continuous node's ratio, so a curve of a modified
        # treatment policy sweeps the one ratio truncation the engines have, ratio_trim=.
        return _ratio_trim_curve(result, bounds, estimands)
    omissions = tuple(
        dict.fromkeys(item for draw in result._repeats for item in draw.replay_recipe.omissions)
    )
    if omissions:
        _refuse_replay(*omissions, reason=RefusalReason.INVALID_DECLARATION)
    # Resolved first and deduplicated after, so that ``0.2`` and ``(0.2, 1.0)`` are the one
    # bound pair they denote rather than two replays of it.  A replay is a complete backward
    # recursion per regimen, cause and horizon, so a duplicate entry is minutes of work for
    # a row the frame already carries.
    #
    # Every shape of a bad grid is a caller-input refusal rather than a ``ValueError``,
    # because this function is reached through ``run_all(arguments=...)``, which catches a
    # capability refusal per row and lets every other operation report.  A bare exception
    # there aborts the whole battery over one grid typo.  The resolver reports a bad pair, a
    # bad scalar and an unknown string with a bare ``ValueError``, and a bare ``0.2`` written
    # for ``[0.2]`` raises ``TypeError`` from the iteration itself.  The ``try`` covers the
    # resolution alone, so a defect in the replay below still surfaces as the defect it is.
    # ``"auto"`` on an "auto" fit is the pair that fit ran at.  A refit or a bootstrap-derived
    # result froze its parent's pair, which its own data's effective size need not resolve
    # to, so the grid entry reads the fitted pair rather than resolving again.
    n = result.data.effective_n
    fitted_auto = result.config.g_bounds if result.config.g_bounds_spec == "auto" else None

    def resolve(bound: Any) -> tuple[float, float]:
        if fitted_auto is not None and isinstance(bound, str) and bound == "auto":
            return fitted_auto
        return resolve_cumulative_g_bounds(bound, n)

    try:
        grid = tuple(dict.fromkeys(resolve(bound) for bound in bounds))
    except (TypeError, ValueError) as error:
        # The resolver's own sentence is reused, because it names the offending value and the
        # condition it failed.
        raise CapabilityError.from_refusal(
            _caught_refusal(
                "a longitudinal truncation curve cannot resolve the requested cumulative "
                "bound grid, which is a sequence of scalars or of (lower, upper) pairs: ",
                error,
            )
        ) from error
    if not grid:
        raise CapabilityError(
            "a longitudinal truncation curve needs at least one cumulative bound pair; "
            "the requested grid is empty.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    # A pair the fit refuses on its declared factors is refused here too, before any replay.
    # Such a pair truncates a known product, so its row would report a movement that no
    # admitted fit can show and that reflects no variance trade.
    for pair in grid:
        refusal = known_product_refusal(result.data, result._repeats[0].replay_recipe.plans, pair)
        if refusal is not None:
            raise CapabilityError.from_refusal(
                replace(
                    refusal,
                    condition=(
                        "a longitudinal truncation curve replays only the bound pairs that a "
                        "fit admits, and a fit refuses this one: " + refusal.condition
                    ),
                    alternative=(
                        "Remove the pair from the bounds grid. A pair (lower, 1) with lower "
                        "below the smallest declared cumulative probability is admitted."
                    ),
                )
            )
    try:
        reported = select_estimates(result.estimates, estimands)
    except (KeyError, TypeError, ValueError) as error:
        # Same reasoning as the empty grid: an estimand this fit does not report is a
        # caller-input refusal, not a defect in the battery that asked for it.  The
        # selector's own sentence is reused, and ``args[0]`` rather than ``str`` because a
        # ``KeyError`` renders its message in quotes.
        raise CapabilityError.from_refusal(
            _caught_refusal(
                "a longitudinal truncation curve cannot report the requested estimands: ",
                error,
            )
        ) from error
    fitted_bounds = result.config.g_bounds
    # A point estimate can agree while a stochastic Q recursion differs underneath it.
    # Prove the retained recipe reconstructs the fit before reporting *any* requested
    # bound, including grids that deliberately omit the fitted pair.  On a repeated fit
    # every draw is replayed and checked, and each bound reports the median of the draws.
    fitted_replays = []
    for draw in result._repeats:
        replay = _refit_bound(result, draw, fitted_bounds)
        if not _fitted_replay_matches(result, draw, replay):
            _refuse_replay(
                LONGITUDINAL_REPLAY_FITTED_BOUND_MISMATCH,
                reason=RefusalReason.INVALID_DECLARATION,
            )
        fitted_replays.append(replay)
    rows: list[dict[str, Any]] = []
    for lower, upper in grid:
        replays = (
            fitted_replays
            if (lower, upper) == fitted_bounds
            else [_refit_bound(result, draw, (lower, upper)) for draw in result._repeats]
        )
        estimates = _curve_estimates(result, replays)
        counts: dict[str, tuple[int, int]] = dict.fromkeys(reported, (0, 0))
        for draw, replay in zip(result._repeats, replays, strict=True):
            # Once per bound and draw rather than once per estimand: the masks are a
            # property of the draw's mechanism and the bound, and every estimand at this
            # bound reads the same ones.
            consumed = _consumed_prefixes(
                result.data, draw.mechanism, draw.replay_recipe.plans, (lower, upper)
            )
            for name in reported:
                truncated, evaluated = _score_cell_truncation_counts(
                    replay.contributors[name], consumed
                )
                previous = counts[name]
                counts[name] = (previous[0] + truncated, previous[1] + evaluated)
        for name in reported:
            truncated, evaluated = counts[name]
            fitted = float(result.estimates[name].psi)
            estimate = float(estimates[name].psi)
            rows.append(
                {
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "estimand": name,
                    "psi": estimate,
                    "is_fitted_bound": (lower, upper) == fitted_bounds,
                    "fitted_lower_bound": fitted_bounds[0],
                    "fitted_upper_bound": fitted_bounds[1],
                    "fitted_psi": fitted,
                    "delta_from_fitted": estimate - fitted,
                    "truncated_score_cells": truncated,
                    "evaluated_score_cells": evaluated,
                }
            )
    return result.data.frame_like({name: [row[name] for row in rows] for name in rows[0]})


def ltmle(
    data: Any,
    *,
    regimens: Any,
    outcome: str | Sequence[str] | Mapping[str, Sequence[str]] | Repeated,
    treatment: Sequence[str],
    baseline: Sequence[str],
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    family: str = "auto",
    **kwargs: Any,
) -> LongitudinalResult:
    """One-call longitudinal TMLE, mirroring :func:`cleverly.tmle`."""
    return LTMLE(regimens, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        family=family,
    )


def sdr(
    data: Any,
    *,
    regimens: Any,
    outcome: str | Sequence[str] | Mapping[str, Sequence[str]],
    treatment: Sequence[str],
    baseline: Sequence[str],
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    family: str = "auto",
    **kwargs: Any,
) -> LongitudinalResult:
    """One-call sequentially doubly robust estimation, mirroring :func:`ltmle`."""
    return SDR(regimens, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        family=family,
    )


def ipsi(
    data: Any,
    *,
    regimens: Any,
    outcome: str | Sequence[str] | Mapping[str, Sequence[str]],
    treatment: Sequence[str],
    baseline: Sequence[str],
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    family: str = "auto",
    **kwargs: Any,
) -> LongitudinalResult:
    """One-call incremental propensity-score estimation over time, mirroring :func:`ltmle`."""
    return IPSI(regimens, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        family=family,
    )


def gcomp(
    data: Any,
    *,
    regimens: Any,
    outcome: str | Sequence[str] | Mapping[str, Sequence[str]],
    treatment: Sequence[str],
    baseline: Sequence[str],
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    family: str = "auto",
    **kwargs: Any,
) -> LongitudinalResult:
    """One-call sequential g-computation, mirroring :func:`ltmle`."""
    return SequentialGComputation(regimens, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        family=family,
    )


def ipw(
    data: Any,
    *,
    regimens: Any,
    outcome: str | Sequence[str] | Mapping[str, Sequence[str]],
    treatment: Sequence[str],
    baseline: Sequence[str],
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    family: str = "auto",
    **kwargs: Any,
) -> LongitudinalResult:
    """One-call inverse probability weighting over time, mirroring :func:`ltmle`."""
    return SequentialIPW(regimens, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        family=family,
    )


def gformula(
    data: Any,
    *,
    regimens: Any,
    outcome: str | Sequence[str] | Mapping[str, Sequence[str]],
    treatment: Sequence[str],
    baseline: Sequence[str],
    time_varying: Sequence[Sequence[str]] | None = None,
    censoring: Sequence[str] | None = None,
    id: str | None = None,
    weights: str | None = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    family: str = "auto",
    continuous_treatment: Sequence[str] = (),
    **kwargs: Any,
) -> LongitudinalResult:
    """One-call parametric g-formula, mirroring :func:`ltmle`.

    Parameters
    ----------
    data : DataFrame or LongitudinalData
        One wide frame, or a container that has already read the columns.
    regimens : mapping, Regimen, DynamicRegimen, or sequence of regimens
        The regimens, as for :class:`ParametricGFormula`.
    outcome : str, sequence of str, or mapping
        The outcome columns, as for :meth:`ParametricGFormula.fit`.
    treatment : sequence of str
        The treatment column of each node.
    baseline : sequence of str
        The covariates measured before any treatment.
    time_varying : sequence of sequence of str or None
        One list of covariate columns per node.
    censoring : sequence of str or None
        One column per node, ``1`` where the unit is still observed.
    id : str or None
        A cluster column.
    weights : str or None
        A column of observation weights.
    weights_type : str
        How to read ``weights``.
    weights_estimated : bool
        Declare that the weights came out of a fitted model.
    family : {"auto", "binomial", "gaussian"}
        The outcome family.
    continuous_treatment : sequence of str
        The treatment columns that hold a continuous dose.
    **kwargs : Any
        The settings of :class:`ParametricGFormula`.

    Returns
    -------
    LongitudinalResult
        The regimen estimates and contrasts.

    See Also
    --------
    ParametricGFormula : The estimator this function builds.
    gcomp : The iterated conditional expectation form of the same parameter.

    Examples
    --------
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.longitudinal import gformula
    >>> frame, _ = make_longitudinal(n=300, seed=0)
    >>> result = gformula(
    ...     frame,
    ...     regimens={"always": 1, "never": 0},
    ...     outcome="Y",
    ...     treatment=["A1", "A2"],
    ...     baseline=["W1", "W2"],
    ...     time_varying=[[], ["L2"]],
    ...     censoring=["C1", "C2"],
    ...     covariate_types={"L2": "normal"},
    ...     random_state=0,
    ... )
    >>> sorted(result.estimates)
    ['ate_regimen[never vs always]', 'ey_regimen[always]', 'ey_regimen[never]']
    """
    return ParametricGFormula(regimens, **kwargs).fit(
        data,
        outcome=outcome,
        treatment=treatment,
        baseline=baseline,
        time_varying=time_varying,
        censoring=censoring,
        id=id,
        weights=weights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        family=family,
        continuous_treatment=continuous_treatment,
    )


def _retention_record(
    record: Any,
    data: LongitudinalData,
    fit: RegimenFit,
    plan: Plan,
    mechanism: Mechanism,
    bounds: tuple[float, float],
) -> Any:
    """Read retention under the plan without changing the shared variance population."""
    raw, limited = (
        (fit.cumulative_unbounded, fit.cumulative)
        if fit.hazard is None
        else mechanism.cumulative_with_unbounded(data, plan, bounds)
    )
    previous = before = np.ones(data.n)
    nodes = []
    for k, node in enumerate(record.population.nodes):
        if node.continuous:
            return record
        if not node.held and (
            (fit.policy and fit.policy[k] is not None)
            or plan.is_policy_node(k + 1)
            or plan.is_mtp_node(k + 1)
        ):
            retention = mechanism.retention_by_arm[k] if mechanism.retention_by_arm else None
            if retention is None:
                if k + 1 not in mechanism.no_censoring_nodes:
                    return None
                retention = np.ones_like(node.raw)
            g = mechanism.treatment_observed[k] * retention
            bounded = np.clip(before[:, None] * g, *bounds) / previous[:, None]
        else:
            ratio = np.divide(raw[:, k], before, out=np.zeros_like(before), where=before > 0)
            g = np.broadcast_to(ratio[:, None], node.raw.shape)
            bounded = np.broadcast_to((limited[:, k] / previous)[:, None], node.raw.shape)
        nodes.append(replace(node, raw=g, bounded=bounded))
        before, previous = raw[:, k], limited[:, k]
    return replace(record, population=replace(record.population, nodes=tuple(nodes)))


def _level_findings(
    estimate: ParameterEstimate,
    data: LongitudinalData,
    fit: RegimenFit,
    scaler: OutcomeScaler,
    mechanism: Mechanism | None,
    bounds: tuple[float, float] | None,
    populations: _RecordCache,
    plans: Sequence[Plan],
    classification: Classification | None,
) -> ParameterEstimate:
    """Read follower weights at the horizon of this regimen."""
    from .._cautions import Caution
    from ..inference._readings import annotate, read_record
    from ..inference.thin_data import unseen_error
    from ._omission import clipped_mass

    if REFIT.get():
        return estimate
    from .._support import BINARY_ASSUMPTION, RATE_CONDITION_SENTENCE, support_conditions

    conditions = [v for v in support_conditions(estimate.support.reason) if v != BINARY_ASSUMPTION]
    if classification is not None and classification.key.engine == ("gcomp",):
        return annotate(estimate, notes=(*conditions, RATE_CONDITION_SENTENCE))
    if RATE_CONDITION_SENTENCE in estimate.support.reason:
        conditions.append(RATE_CONDITION_SENTENCE)
    estimate = annotate(estimate, notes=conditions)
    where = f"plan {fit.regimen.label}"
    if hasattr(fit, "stages"):
        # Only the analytic representer divides by a bounded cumulative mechanism.
        if getattr(fit, "strategy", None) == "analytic":
            plan = next((p for p in plans if p.label == fit.regimen.label), None)
            masses = None
            if plan is not None and mechanism is not None and bounds is not None:
                masses = clipped_mass(data, fit, plan, mechanism, bounds)
            observed = data.outcome[np.isfinite(data.outcome)]
            span = unseen_error(observed, binary=data.family == "binomial" or data.is_survival)
            bias = None if masses is None or span is None else float(masses.sum() * span)
            reading = _Reading(where, None, None, 0.0, bias, where, check_overlap=False)
            estimate = replace(estimate, _readings=(reading,))
        return annotate(
            estimate, notes=(f"poor_overlap not checked for {where}. No expected count exists.",)
        )
    record = estimate._record
    if record is None:
        record = _regimen_record(data, fit, scaler, mechanism, bounds, populations, plans)
    if record is None:
        return annotate(
            estimate,
            notes=(
                f"poor_overlap not checked for {where}.",
                f"limits_bind not checked for {where}.",
            ),
        )
    plan = next((p for p in plans if p.label == fit.regimen.label), None)
    clipped = None
    if plan is not None and mechanism is not None and bounds is not None:
        clipped = clipped_mass(data, fit, plan, mechanism, bounds)
        if data.censoring_names:
            record = _retention_record(record, data, fit, plan, mechanism, bounds)
            if record is None:
                return annotate(
                    estimate,
                    notes=(
                        f"poor_overlap and limits_bind not checked for {where}."
                        " No retention by level.",
                    ),
                )
    y = record.population.outcome
    binary = data.family == "binomial" or data.is_survival
    error = unseen_error(scaler.unscale_levels(y[np.isfinite(y)]), binary=binary)
    if error is None:
        return annotate(
            estimate,
            notes=(
                f"poor_overlap not checked for {where}.",
                f"limits_bind not checked for {where}.",
            ),
        )
    retained: list[_Reading] = []
    items, notes = read_record(
        record,
        where,
        estimate.plugin_std_error,
        error,
        binary,
        data.cluster,
        longitudinal=True,
        clipped=clipped,
        retain=retained,
        overlap_se=estimate._overlap_se,
    )
    estimate = replace(estimate, _readings=tuple(retained))
    if fit.folds is not None:
        items.append(Caution("experimental", "experimental", None, None, where))
    return annotate(estimate, items, notes)


def _with_level_findings(
    estimate: ParameterEstimate, one: ParameterEstimate, zero: ParameterEstimate
) -> ParameterEstimate:
    """Carry both levels even when the scale precludes storing bounded components."""
    from .._cautions import findings, notes
    from ..inference._readings import annotate

    parts = (one, zero)
    combined = replace(
        with_components(estimate, one, zero), _readings=(*one._readings, *zero._readings)
    )
    return annotate(combined, findings(parts), notes(parts))
