r"""Classic point-treatment TMLE.

Estimates the effect of a binary treatment ``A`` on an outcome ``Y``, adjusting for
baseline covariates ``W``, under the usual identification assumptions
(consistency, no interference, no unmeasured confounding given ``W``, positivity).

The procedure:

1. **Initial fits.** Estimate ``g(W) = P(A = 1 | W)`` and
   ``Qbar(A, W) = E[Y | A, W]`` -- by default with a
   :class:`~cleverly.learners.SuperLearner`, cross-fitted so no observation is
   predicted by a model that saw it.
2. **Targeting.** Fluctuate ``Qbar`` along a submodel whose score is the efficient
   influence function of the target parameter, and solve for the fluctuation
   coefficient.  This makes the estimator solve the estimated efficient score
   equation ``P_n D*(hat P) = 0``.
3. **Plug in.** Average the targeted predictions to get the estimate, and use the
   influence curve for inference.

Solving that equation is what the guarantees are *built on*, but it does not by itself
supply them, and it is worth separating the two conditions that get conflated:

* **Double robustness** -- consistency if *either* ``g`` or ``Qbar`` is consistent --
  comes from the second-order remainder of the von Mises expansion carrying *both*
  nuisance errors, so that either one being zero kills it.  It needs identification and
  positivity, and it needs no rate on either nuisance.
  ``tests/unit/test_remainder.py`` checks that remainder against its closed form.
* **Asymptotic linearity, valid Wald intervals and efficiency** need more: both
  nuisances consistent at rates whose *product* is ``o(n^{-1/2})``, the score solved to
  ``o_P(n^{-1/2})``, the estimated influence curve converging in ``L_2(P_0)``, and
  control of the empirical-process term (which cross-fitting supplies).  See
  ``targeting_scheme`` below for the full statement.

The practical asymmetry that follows is worth knowing: in the doubly-robust-but-not-
efficient case, where one nuisance is inconsistent, the point estimate is still
consistent but the influence-curve standard error generally is *not*.

Because the targeting step solves an estimating equation rather than optimising a
prediction loss, the resulting estimate is not shrunk toward the null by
regularisation in the nuisance models -- which is what separates TMLE from
plugging machine-learning predictions into a G-computation formula.

Two arguments to :meth:`TMLE.fit` change the *estimand* rather than the estimator, and
both add a factor to the mechanism half of the double-robustness statement above.
``delta=`` puts ``P(Delta = 1 | A, W)`` in the clever covariate's denominator, so the
guarantee becomes "``Qbar`` right, or the product ``g * pi`` right"
(:mod:`cleverly.fluctuation.submodel`).  ``intermediate=`` targets a *controlled direct
effect* -- the effect of ``A`` holding a post-treatment variable ``Z`` fixed at a level
``z`` -- which is a different parameter for each ``z``, so the
:class:`~cleverly.estimators.base.TMLEResultSet` that ``fit`` returns holds one result per
level of ``Z`` instead of the single one an ordinary fit produces.  That path rests on an
identification assumption the average treatment effect does not need, and it is not a
general longitudinal estimator; :mod:`cleverly.estimators.direct_effect` writes the
parameter down, derives its influence function, and says where the boundary is.

``fit`` returns that set in *both* cases.  An ordinary fit is the single-entry one, keyed
``None``, and :meth:`~cleverly.estimators.base.TMLEResultSet.single` is how to reach it.
The alternative -- returning a bare result when there is one and a set when there are two
-- made the return type depend on an argument, which every caller then had to branch on.

Example
-------
>>> from cleverly.estimators import TMLE
>>> from cleverly.datasets import make_nonlinear_bounded
>>> from sklearn.linear_model import LinearRegression, LogisticRegression
>>> frame, _ = make_nonlinear_bounded(n=200, seed=0)
>>> res = TMLE(
...     outcome_learner=LinearRegression(),
...     treatment_learner=LogisticRegression(max_iter=1000),
...     q_bounds=(0.0, 1.0),
...     n_folds=5,
...     random_state=0,
... ).fit(frame, outcome="Y", treatment="A").single()
>>> sorted(res.estimates)
['atc', 'ate', 'att', 'ey0', 'ey1']

``Y`` is a proportion here, so ``q_bounds=(0.0, 1.0)`` states its support rather than
assuming one.  A cross-fitted fit needs that: with ``q_bounds=None`` the outcome scale
comes from every observed outcome, held-out rows included, and each fold's nuisance would
be fitted on a scale the rows it predicts helped set.  A continuous outcome with no known
support is fitted in sample instead, with ``cross_fit=False``.
"""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, cast, get_args

import numpy as np
from joblib import effective_n_jobs

from .._cautions import REFIT, _Reading, variance_refit
from .._cost_check import cost_checked, fit_threads, nested
from .._design_width import model_columns
from .._inference_status import (
    CONSTANT_ARM_CELL_STATUS,
    COUNTED_RULE_ROWS,
    HELD_OUT_SCALE,
    MEASURED_POINT_ESTIMAND,
    MINIMUM_FOLD_TRAINING_CLUSTERS,
    OUT_OF_RANGE_STATUS,
    PROPENSITY_CALIBRATION_MIN_TREATED,
    REPLICATE_DF_FLOOR,
    SEPARATED_SCORE_STATUS,
    InferenceStatus,
    cluster_interval_floor,
    estimand_interval_floor,
    precedent_status,
    supplies_inference,
)
from .._planned_fits import Count, FitCounter, PlanBuilder, PlanItem, PlannedFits, point_shapes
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
    RULE_ONE_TREATMENT,
    RULE_SELECTION,
    Classification,
    Preflight,
    band_shape,
    band_support,
    classify_point_fit,
    density_learner_kind,
    experimental_for,
    floor_reason,
    point_fit_floor_family,
    point_interval_floor,
    point_splitting,
    record_fit,
    record_refusal_site,
    resolved_fold_covariance,
    resolved_policy_maps,
    score_reason,
    support_for,
    with_floor_condition,
    with_rule_condition,
    with_score_condition,
    with_separation_condition,
    without_truncation,
)
from .._typing import (
    BoolArray,
    ConditionalForm,
    EstimandName,
    Family,
    FloatArray,
    FluctuationKind,
    FoldStrata,
    GBounds,
    IntArray,
    IterateChoice,
    Learner,
    ParameterAxis,
    StoppingRule,
    TargetingMethod,
    TargetingScheme,
)
from .._warnings import records_fit
from .._warnings import suppressed as _suppressed
from .._warnings import warn as _warn
from ..data.causal_data import CausalData, TreatmentKind, _level_repr, arm_share
from ..data.known_mechanism import (
    KNOWN_CTMLE_REFUSAL,
    KNOWN_POLICY_CLASSIFIER_REFUSAL,
    KNOWN_SCORE_ESTIMATED_REFUSAL,
    KNOWN_SCORE_NO_TARGET_REFUSAL,
    KNOWN_SCREEN_REFUSAL,
    MechanismLaw,
    divides_by_declaration,
    moved_known_values_refusal,
    refuse_ambiguous_weighted_declaration,
    unweighted_tilt_refusal,
)
from ..data.treatment_covariates import known_and_restricted
from ..data.validate import MISSING_OUTCOME_DECLARATION
from ..data.weighting import positive_rows
from ..effect_modification import (
    EffectModification,
    EffectModificationSet,
    _resolve_pair,
    effect_modification_data_refusal,
    log_ratio_scale_refusal,
)
from ..exceptions import (
    CapabilityError,
    CleverlyError,
    ConvergenceWarning,
    DataError,
    DataWarning,
    InSampleLearnerWarning,
    MethodConfigurationError,
    PositivityWarning,
    Refusal,
    RefusalReason,
    WeightingWarning,
    _WeightlessArmError,
    _WeightlessFoldError,
    refuse_after_repeats,
)
from ..fluctuation._score import (
    StopContext,
    check_iterate,
    check_rule_bootstrap,
    check_step_bound,
    check_stopping_rule,
    relative_score,
    score_columns,
    score_scale,
    separated_columns,
)
from ..fluctuation.iterative import (
    Fluctuation,
    FoldFluctuation,
    InitialFit,
    dominant_failure,
    joined_floor,
    joined_separation,
)
from ..fluctuation.mechanism import mechanism_covariate, needs_mechanism
from ..fluctuation.node_arms import is_lazy, stitch_lazy
from ..fluctuation.submodel import (
    Submodel,
    TargetGroup,
    restrict,
    stitch,
    stratify,
    stratify_columns,
)
from ..inference._projection_leverage import PointLeverage, distinct_rows
from ..inference.bootstrap import Resampling, run_bootstrap
from ..inference.cluster import (
    EffectiveClusters,
    FoldPartition,
    cluster_inference_status,
    cross_validated_variance,
    fewest_clusters,
    fold_cluster_terms,
    influence_variance,
    smallest_training_clusters,
    unequal_positive_cluster_mass,
    unmeasured_estimand_status,
)
from ..inference.cluster_jackknife import (
    CLUSTER_VARIANCES,
    REPEATED_SPLIT,
    ClusterVariance,
    RefitRoute,
    jackknife_count_refusal,
    jackknife_estimates,
    jackknife_family_refusal,
    jackknife_fold_refusal,
    jackknife_learner,
    jackknife_learner_refusal,
    leave_one_cluster_out,
    positive_mass_clusters,
    reads_refits,
    refit_folds,
)
from ..inference.fold_covariance import FoldTransfer, PairFitError, fold_transfer
from ..inference.influence import (
    ArmMean,
    ClusterReference,
    CorrectionParts,
    OutcomeFamily,
    ParameterEstimate,
    PropensityCalibration,
    _declared_complete,
    _ratio_probabilities,
    bars_default_band,
    bounded_status,
    carry_support,
    constant_outcome_cells,
    make_estimate,
    median_estimates,
    missing_outcome_correction_parts,
    natural_course_mean,
    one_value,
    outside_bounds,
    parameter_bounds,
    reduced_correction_parts,
    scored_outcome_scale,
    stamp_inference,
    unscale,
    with_components,
)
from ..inference.multiplier import (
    DEFAULT_BAND_REFERENCE,
    DEFAULT_BAND_SCALE,
    DEFAULT_KIND,
    DEFAULT_N_REPLICATES,
    MultiplierKind,
    band_member,
    check_band_draws,
    check_band_reference,
    constant_arm_members,
    known_regime_estimates,
    median_bands,
    out_of_range,
    simultaneous_bands,
)
from ..inference.regret import mean_regret
from ..inference.replicate import BOOTSTRAP_REFUSAL as REPLICATE_BOOTSTRAP_REFUSAL
from ..inference.replicate import (
    CROSS_FIT_REFIT_REFUSAL,
    REFIT_SPLIT_ALTERNATIVE,
    REFIT_WITHOUT_REPLICATES_REFUSAL,
    REPLICATE_VARIANCES,
    ReplicateRoute,
    baseline_refusal,
    estimate_df,
    jackknife_beside_replicates,
    refit_estimates,
    refit_floor_refusal,
    replicate_centring_warning,
    replicate_estimates,
)
from ..inference.replicate import FOLD_EVALUATION_REFUSAL as REPLICATE_FOLD_EVALUATION_REFUSAL
from ..inference.results import attach_bootstrap
from ..interventions import (
    FittedPolicy,
    Incremental,
    IPSISet,
    Policy,
    PolicySet,
    RegimeSet,
    RiskRatioTilt,
    Support,
    as_interventions,
)
from ..interventions.base import (
    refuse_mixed_interventions,
    refuse_natural_course,
    refuse_regime_densities,
    split_natural_course,
)
from ..interventions.incremental import (
    DEGENERATE_WARN_SHARE,
    _degenerate_share,
    refuse_continuous_tilt,
)
from ..interventions.learned import (
    LEARNED_RULE_ARM_REMEDY,
    LEARNED_RULE_REMEDY,
    OPTIMAL_RULE_TARGET,
    FrozenLearnedRule,
    LearnedRule,
    _learned_rule_regimes,
    _unweighted_member,
    check_fold_rules,
    frozen_level_refusal,
    in_sample_learner_condition,
    learned_rule_configuration_refusal,
    learned_rule_estimands,
    learned_rule_pairs,
    learned_rule_record,
    learned_rule_retarget_refusal,
    learned_rule_scheme_refusal,
    learned_rule_split,
    learned_rule_treat,
    mean_over_splits,
    natural_course_of,
    optimal_rule_requested,
    pair_rules,
    realized_arms,
    refuse_learned_rule_composition,
    stacked_fold_estimates,
    whole_pair_rules,
)
from ..interventions.policy import (
    JointPolicy,
    _policy_records,
    classifier_step_counts,
    declares_fitted,
    discrete_policy_reads,
    policy_branches,
    preflight_discrete_policies,
    preflight_point_policies,
    preflight_vector_policies,
    refuse_policy_declarations,
    tuned_maps,
    vector_msm_refusal,
    vector_route_refusal,
    whole_vector_refusal,
)
from ..learners._fitting import Task, infer_task, refuse_classifier_outcome
from ..learners._keeping import (
    DrawHandle,
    check_keep_learners,
    continued_by,
    keeps_learners,
    not_kept,
    reopened,
)
from ..learners._keeping import draw as keeping_draw
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit
from ..learners.crossfit import (
    _IN_SAMPLE_REMEDY,
    _POST_DRAW_REMEDY,
    LEARNED_RULE_IN_SAMPLE,
    MIN_SINGLE_SPLIT_FOLDS,
    CrossFitPlan,
    Folds,
    SplitPlan,
    _cross_fit_policy_refusal,
    _FitSplits,
    _fresh_seed,
    make_folds,
    missing_training_support,
    psu_balanced_folds,
    psu_fold_count,
    random_partition,
    refuse_few_folds,
    refuse_repeated_seeds,
    resolve_n_folds,
    row_partition,
)
from ..learners.library import _validate_learner
from ..learners.parametric import parametric_outcomes
from ..learners.super_learner import SuperLearner, resolve_learner, validate_weighted_fit
from ..msm import (
    MSM,
    QUADRATURE_SHIFT_LIMIT,
    MSMSet,
    check_density_breaks,
    continuous_msm_term,
    quadrature_shift,
    refuse_continuous_msm_mechanisms,
    refuse_msm_functions,
)
from ..provenance import data_fingerprint
from ..provenance import record as provenance_record
from ..targets import (
    TARGETS,
    TargetContext,
    _off_axis_reason,
    groups_for,
    parameter_stem,
    targets_for,
)
from ..targets.base import READS_SINK, arm_alias, parameter_name, stratum_alias
from ..targets.builtin import BUILTIN_TARGETS, LEARNED_RULE_CODE
from ..targets.population_intervention import (
    NATURAL_COURSE_TARGET,
    POPULATION_INTERVENTION_TARGETS,
)
from ..utils.bounds import (
    CONDITIONAL_GROUPS,
    OutcomeFloor,
    OutcomeScaler,
    auto_g_bounds_saturated,
    g_bounds_for,
    resolve_g_bounds,
)
from ..utils.frames import as_frame, is_dataframe
from ..utils.memory import check_max_memory_bytes
from ..utils.parallel import map_parallel, resolve_n_jobs
from . import _memory as point_memory
from ._arm_leverage import (
    ArmCount,
    arm_counts,
    composition_count,
    estimate_scopes,
    label_sparse_arms,
    regime_counts,
    sparse_arm_floor,
    with_arm_leverage,
)
from ._estimand_kinds import (
    PointModelScope,
    _check_point_names,
    point_arms_read,
    point_estimand_kind,
    point_model_scope,
)
from ._nuisance import (
    DrawInference,
    KnownPropensity,
    NuisanceEstimates,
    Propensity,
    RepeatFit,
    _refuse_by_arm_dose,
    check_pair_support,
    classifier_branches,
    design_row_units,
    fit_nuisances,
    fit_pair_rules,
    plan_nuisances,
    screened_learner,
)
from ._option_support import point_option_conditions
from ._outcome_floor import constant_arm_rows, floor_source
from ._projection_rank import (
    ProjectionRows,
    dependent_columns,
    folds_without_projection,
    projection_rows,
    refuse_unidentified_projection,
)
from ._propensity_calibration import VarianceMechanism, variance_mechanism
from ._strata import (
    absent_arm_error,
    absent_intermediate_cell,
    check_stratified_projection_rank,
    check_stratified_targets,
    embed_stratum_curve,
    fold_evaluated_strata_refusal,
    fold_evaluated_stratum_weights,
    refuse_empty_stratum_folds,
    stratum_mixture,
    stratum_probabilities,
    unscale_block,
)
from ._tuned_policies import (
    PointTunedPolicies,
    _check_policy_names,
    check_point_tunings,
    declares_data_dependent,
    declares_tuned,
    expanded_branches,
    in_sample_policies,
    learner_backed_tuners,
    plan_fitted_policies,
    plan_tuner_fits,
    refuse_tuned_compositions,
    resolve_point_policies,
)
from .base import (
    CONDITIONAL_FORMS,
    CVTargeting,
    TMLEConfig,
    TMLEResult,
    TMLEResultSet,
    conditional_mass,
    fit_effective_clusters,
    resolve_estimands,
    treatment_arms,
)
from .composite import (
    composite_state,
    missing_data_route,
    missing_treatment_refusal,
    unidentified_targets,
)
from .direct_effect import check_level, targeted_rows
from .targeting import (
    DEFAULT_MAX_OUTER,
    REPORTED_GROUP,
    STRATIFIED_RATIO_GROUP,
    CarryItem,
    ProjectionFluctuation,
    ReductionFluctuation,
    ReductionSpec,
    TargetingSpec,
    _Companion,
    _projection_submodel,
    build_submodel,
    needs_projection,
    needs_reduction,
    reported_beta,
    solve_projection_once,
    solve_submodel,
    solve_with_mechanism,
    solve_with_projection,
    solve_with_reduction,
    stratum_blocks,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import SummaryFacts

__all__ = ["TMLE", "tmle"]

#: Lower bound applied to the missingness and intermediate mechanisms.  These enter
#: the clever covariate as a denominator just as ``g`` does, so they need the same
#: protection against near-zero values.
DEFAULT_NUISANCE_BOUND = 0.01

#: Warn when this fraction of the sample has a propensity outside the truncation
#: bounds -- at that point the estimate rests on extrapolation, not on data.
_TRUNCATION_WARN_FRACTION = 0.05

#: The remedy a stacked natural-course refusal names when the in-sample estimator can run.
#: The in-sample fit reads one fold, and one fold balances nothing, so the fold policy is
#: not part of the remedy: disabling cross-fitting is the whole of it.
_IN_SAMPLE_NATURAL_COURSE_REMEDY = (
    "disable cross-fitting (CrossFitting(enabled=False), or cross_fit=False on the engine)"
)


def _reads_no_bounded_probability(nuisance: NuisanceEstimates) -> bool:
    """Whether a policy fit's clever covariates read no probability that ``g_bounds`` bounds.

    :attr:`~cleverly.interventions.PolicySet.reads_bounded_probability` needs the built
    policies, so the classification before the fit counts a categorical policy as bounded.
    """
    policies = getattr(nuisance, "policies", None)
    return policies is not None and not policies.reads_bounded_probability


def _is_natural_course(data: CausalData, estimands: tuple[str, ...]) -> bool:
    """Whether this fit is the missing-outcome natural-course mean.

    The one place the composition is spelled.  Three callers need it before the
    nuisances exist -- the config that records whether ``g`` was fitted, the fit that
    passes ``fit_treatment=``, and the group selection that picks the fluctuation -- so
    none of them can ask :attr:`NuisanceEstimates.fits_treatment`, which is the same
    question answered after the fact.

    Parameters
    ----------
    data : CausalData
        The prepared data, read for its observation mask.
    estimands : tuple of str
        The resolved estimand names.

    Returns
    -------
    bool
        True when the outcome is missing for some rows and the only target is the
        natural-course mean.
    """
    return data.has_missing_outcome and tuple(estimands) == (NATURAL_COURSE_TARGET,)


def _reads_observed_law_only(data: CausalData, estimands: tuple[str, ...]) -> bool:
    """Whether every requested estimand is a functional of the observed law alone.

    The complete-outcome natural-course mean :math:`E[Y]` is the weighted empirical mean
    of ``Y``, and its influence curve :math:`w (Y - \\psi)` reads no nuisance
    (:attr:`~cleverly.targets.TargetContext.observed_mean`). Such a fit runs no learner:
    :meth:`TMLE._nuisances` skips the outcome regression and the treatment mechanism,
    the targeting step solves no fluctuation, and the planned fits count none. The
    missing-outcome natural course reads a response mechanism and keeps
    :func:`_is_natural_course`; a missing treatment or an intermediate adds a factor; and
    a sampling design rebuilds its curves from the nuisances, and baseline strata add
    per-stratum estimates and a simultaneous band, so none of them is on this route.

    Parameters
    ----------
    data : CausalData
        The prepared data, read for its observation masks, intermediate and design.
    estimands : tuple of str
        The resolved estimand names.

    Returns
    -------
    bool
        True when the only target is the natural-course mean and the outcome and the
        treatment are recorded on every row, with no intermediate, no sampling design and
        no baseline strata.
    """
    return (
        tuple(estimands) == (NATURAL_COURSE_TARGET,)
        and not data.has_missing_outcome
        and not data.has_missing_treatment
        and not data.has_intermediate
        and data.two_phase is None
        and data.case_control is None
        and not data.has_strata
    )


#: The targeting groups whose influence curve reads the calibrated variance propensity (X151-F18):
#: the arm means with their contrasts and attributable measures, and the ATT and ATC.
_CALIBRATED_GROUPS = frozenset({"mean", "att", "atc"})


def _retarget_config(
    config: TMLEConfig,
    *,
    g_bounds: tuple[float, float] | None,
    g_bounds_conditional: tuple[float, float] | None,
    nuisance_bound: float | None,
    alpha_sig: float | None = None,
) -> TMLEConfig:
    """Read leverage at the bounds and confidence level used for targeting."""
    return replace(
        config,
        g_bounds=config.g_bounds if g_bounds is None else g_bounds,
        g_bounds_conditional=(
            config.g_bounds_conditional if g_bounds_conditional is None else g_bounds_conditional
        ),
        missingness_bound=config.missingness_bound if nuisance_bound is None else nuisance_bound,
        alpha_sig=config.alpha_sig if alpha_sig is None else alpha_sig,
    )


def _stored_variance(fluctuations: Mapping[str, Fluctuation]) -> VarianceMechanism | None:
    """The variance propensity one draw's curves read, as its arm counts take it (X151-F18).

    Each target group's fluctuation stores the mechanism its curve read
    (``Fluctuation.variance_mechanism``), and every group of one draw stores the same one.
    ``None`` where no curve read a calibrated one.
    """
    for fluctuation in fluctuations.values():
        mechanism = getattr(fluctuation, "variance_mechanism", None)
        if isinstance(mechanism, VarianceMechanism):
            return mechanism
    return None


#: The groups whose own fluctuation :func:`_targeted_outcome` returns beside the ``mean`` one.
GROUPS_READ: Final = ("att", "atc", "natural_course")


def _targeted_outcome(fluctuations: Mapping[str, Fluctuation]) -> dict[str, InitialFit] | None:
    """The targeted outcome regression of each group, which the arm counts read residuals
    from: an ATT's residual part reads the ``att`` group's fit, and the natural-course mean of a
    fit with missing outcomes the ``natural_course`` group's.

    The ``mean`` key holds the ``mean`` group's fit, else the first group's; ``None`` for a draw
    with no fluctuation.
    """
    first = fluctuations.get("mean") or next(iter(fluctuations.values()), None)
    if first is None:
        return None
    out = {"mean": first.targeted}
    out.update({g: f.targeted for g, f in fluctuations.items() if g in GROUPS_READ})
    return out


def _regime_rows(
    nuisance: NuisanceEstimates, data: CausalData, regime: int | None = None
) -> BoolArray | None:
    """The rows that follow some regime of a regime fit (a learned rule's included), or carry a
    categorical policy's mass, else ``None``.

    A regime's clever covariate is nonzero on the rows whose treatment the regime assigns with
    positive density, so the composition count of a regime fit reads those rows. A learned
    rule's values are its out-of-fold rule at each row (``learned_rule_treat``), so its rows are
    the rows that follow the rule in their evaluation fold. A policy's clever covariate at the
    observed treatment (``PolicySet.ratio``) is nonzero on the rows whose arm the policy assigns
    with positive mass, so an arm the policy never assigns is not read. ``regime`` reads the
    followers of that one regime column.
    """
    policies = nuisance.policies
    if policies is not None and policies.is_discrete:
        ratio = np.asarray(policies.ratio, dtype=float)
        return np.asarray(np.any(ratio > 0.0, axis=1), dtype=bool)
    regimes = nuisance.regimes
    if regimes is None:
        return None
    values = np.asarray(regimes.values, dtype=float)
    arm = np.nan_to_num(np.asarray(data.treatment, dtype=float), nan=0.0).astype(int)
    if regime is not None:
        values = values[:, :, [regime]]
    return np.asarray(np.any(values[np.arange(data.n), arm, :] > 0.0, axis=1), dtype=bool)


#: The stems whose estimate is the value of one regime of the fit.
_REGIME_VALUE_STEMS = ("ey_regime", "ey_known_regime", "ey_learned_rule", "ey_optimal_rule")


#: The stems of :data:`_REGIME_VALUE_STEMS` whose rule the same sample learned.
_LEARNED_VALUE_STEMS = ("ey_learned_rule", "ey_optimal_rule")


#: The largest share of rows outside a learned rule's most common treatment at which its value
#: carries :data:`~cleverly._support.RULE_SELECTION`. Provisional: read on the S5 draws of
#: learned-rule-ovb-limits and ovb-limit-default-level (X329).
ONE_SIDED_SHARE: Final = 0.05


def _scarce_share(
    nuisance: NuisanceEstimates, regime: int, weights: FloatArray, scope: BoolArray
) -> float:
    """The weighted share of the rows in ``scope`` that a rule gives another treatment than its
    most common one there."""
    assert nuisance.regimes is not None
    assigned = np.asarray(nuisance.regimes.values, dtype=float)[scope][:, :, regime]
    masses = np.asarray(weights, dtype=float)[scope] @ assigned
    # The sum of the other arms, so that a rule with one arm reads an exact zero.
    return float(np.delete(masses, np.argmax(masses)).sum() / masses.sum())


def _own_regime(
    name: str, stratum: str | None, nuisance: NuisanceEstimates, *, cross_fit: bool
) -> int | None:
    """The column of the deterministic regime whose value ``name`` reports, else ``None``.

    The clever covariate of such a value is nonzero on the rows that follow that one regime, and
    is one weight there. A contrast, a stochastic regime's value and any other estimate of the
    fit read no single regime's followers. A stochastic regime whose density is 0 or 1 on every
    row of the sample is counted as the rule it equals there. An in-sample fit returns
    ``None``: its floor guards against nuisances that overfit a sparse arm, which the count of
    one weight does not see.
    """
    regimes = nuisance.regimes if cross_fit else None
    if regimes is None:
        return None
    values = np.asarray(regimes.values, dtype=float)
    for code in regimes.codes:
        for stem in _REGIME_VALUE_STEMS:
            marginal = parameter_name(stem, arm=regimes.labels[code])
            if name == (marginal if stratum is None else stratum_alias(marginal, stratum)):
                column = values[:, :, int(code)]
                return int(code) if np.all((column == 0.0) | (column == 1.0)) else None
    return None


def _stratum_of(
    name: str, estimates: Mapping[str, ParameterEstimate], data: CausalData
) -> str | None:
    """The label of the baseline stratum ``name`` reports, ``None`` for a marginal estimate.

    A stratum estimate is named after the marginal one of its report (:func:`stratum_alias`),
    so a policy or a regime whose own label reads like a stratum's is not taken for one.
    """
    if data.strata is not None:
        for code in range(data.n_strata):
            label = str(data.stratum_label(code))
            if any(name == stratum_alias(marginal, label) for marginal in estimates):
                return label
    return None


def _targeting_folds(fluctuation: Fluctuation) -> tuple[IntArray, ...] | None:
    """The rows of each targeting fold of a fold-targeted fluctuation, else ``None``."""
    return tuple(record.index for record in fluctuation.folds) or None


def _alignment_groups(fluctuation: Fluctuation, data: CausalData) -> tuple[IntArray, ...] | None:
    """The row groups within which a calibrated curve is shifted to the fitted curve's mean.

    Each targeting fold of a fold-targeted fit, and on a stratified fit each stratum (within
    each fold): the strata calibrate on their own rows, so aligning the marginal curve within
    each stratum keeps it the mixture of the stratum curves, as the fitted curve is.
    """
    folds = _targeting_folds(fluctuation)
    if data.strata is None:
        return folds
    strata = np.asarray(data.strata)
    base = folds if folds is not None else (np.arange(data.n, dtype=np.int64),)
    groups = []
    for fold in base:
        fold = np.asarray(fold, dtype=np.int64)
        for code in np.unique(strata[fold]):
            groups.append(fold[strata[fold] == code])
    return tuple(groups)


def _align_groups(
    folds: Sequence[IntArray] | None, index: IntArray | None, n: int
) -> tuple[IntArray, ...] | None:
    """``folds`` as positions among the ``n`` rows ``index`` selects (all rows when ``None``)."""
    if folds is None:
        return None
    if index is None:
        return tuple(np.asarray(fold, dtype=np.int64) for fold in folds)
    position = np.full(int(np.max(index)) + 1, -1, dtype=np.int64)
    position[index] = np.arange(n, dtype=np.int64)
    groups = []
    for fold in folds:
        fold = np.asarray(fold, dtype=np.int64)
        fold = fold[fold < position.size]
        rows = position[fold]
        rows = np.sort(rows[rows >= 0])
        if rows.size:
            groups.append(rows)
    return tuple(groups)


def _warn_unsettled(group: TargetGroup, records: Sequence[ProjectionFluctuation]) -> None:
    """Warn once when an alternation of a projection with its fluctuation did not settle.

    Each round's fluctuation can meet its own rule while the coefficients still move from round
    to round, so the fluctuation's own warning does not say it.  Both verdicts of the records are
    read: ``converged`` is judged at the fit's ``tol``, and at the default one the rounding of a
    solve can miss it by a few times 1e-10; ``failure`` is judged at a fixed size, which a fit
    settled at a loose ``tol`` can exceed.
    """
    settled = [record.converged or record.failure is None for record in records]
    if all(settled):
        return
    where = "" if len(settled) == 1 else f" in {settled.count(False)} of {len(settled)} fold(s)"
    _warn(
        f"the {group!r} targeting did not settle{where}: the fitted log ratio still moved by more "
        "than tol between the last two rounds of its alternation. Inspect "
        "res.fluctuations[group].projection.trace, or fit with targeting='iterative' and "
        "stopping='relative'.",
        ConvergenceWarning,
        stacklevel=4,
    )


def _stratum_block(
    marginal: Submodel,
    targeting: Submodel,
    group: TargetGroup,
    block: slice,
    probability: float,
) -> Submodel:
    """Stratum ``block`` of a stratified ``targeting`` submodel, as ``marginal``'s columns.

    Undoes ``I_s / p_s`` so that the ordinary target builder reads the stratum's rows as a
    whole sample.
    """
    return Submodel(
        unscale_block(targeting.observed[:, block], probability),
        # A continuous MSM's node covariates: the block stays a pending operation, which no
        # reader forms (msm_coefficients reads the observed block).
        cast("Any", targeting.arms).columns(block, probability)
        if is_lazy(targeting.arms)
        else {
            arm: unscale_block(values[:, block], probability)
            for arm, values in targeting.arms.items()
        },
        marginal.names,
        group,
        dict(marginal.arm_columns),
        dict(marginal.contrast_columns),
    )


def _raw_block(
    raw: tuple[Submodel, Submodel | None] | None,
    group: TargetGroup,
    block: slice,
    probability: float,
) -> Submodel | None:
    """The fitted mechanism's stratum block that a calibrated stratum curve is shifted to."""
    if raw is None:
        return None
    marginal, targeting = raw
    assert targeting is not None
    return _stratum_block(marginal, targeting, group, block, probability)


def _calibration_records(
    before: Mapping[str, ParameterEstimate],
    after: Mapping[str, ParameterEstimate],
    variance: VarianceMechanism,
) -> dict[str, PropensityCalibration]:
    """Each estimate's variance in ``after``, at the calibrated propensity, over ``before``'s."""
    out: dict[str, PropensityCalibration] = {}
    for name, estimate in after.items():
        if name not in before:
            continue
        old = float(before[name].variance)
        shift = float(estimate.variance) / old if old > 0.0 else float("nan")
        out[name] = PropensityCalibration(shift, variance.max_weight_ratio)
    return out


def _with_calibration(
    estimates: Mapping[str, ParameterEstimate], records: Mapping[str, PropensityCalibration]
) -> dict[str, ParameterEstimate]:
    """``estimates`` with each named estimate's :class:`PropensityCalibration` attached."""
    return {
        name: (
            replace(estimate, propensity_calibration=records[name]) if name in records else estimate
        )
        for name, estimate in estimates.items()
    }


def _claim_names(
    produced: Mapping[str, ParameterEstimate],
    claimed: Mapping[str, ParameterEstimate],
    group: str,
) -> None:
    """Refuse a name that a second fluctuation group would produce over the first one's.

    Every reported name comes from exactly one group.  Without this check a later group
    would replace an earlier group's estimate in the report silently, and which fluctuation
    a name was read from would depend on the order the groups ran in.
    """
    clash = sorted(set(produced) & set(claimed))
    if clash:
        raise RuntimeError(
            f"the {group!r} fluctuation produces {clash}, which an earlier group already "
            "reported; each name must come from exactly one fluctuation"
        )


def _is_joint_natural_course(data: CausalData, estimands: tuple[str, ...]) -> bool:
    """Whether this fit stacks the natural-course mean with arm-indexed targets.

    The one place the joint composition is spelled. With missing outcomes, ``par`` and
    ``paf`` read the natural-course mean beside a reference arm mean, and ``ey_obs``
    beside any arm target is the same stack. The fit solves the shipped natural-course
    fluctuation and the shipped ``mean`` fluctuation separately, from the same initial
    fit, and reports every estimate from the ``mean`` context.

    Parameters
    ----------
    data : CausalData
        The prepared data, read for its observation mask.
    estimands : tuple of str
        The resolved estimand names.

    Returns
    -------
    bool
        True when the outcome is missing for some rows, the request reads the
        natural-course mean, and it is not the scalar natural-course mean alone.
    """
    return (
        data.has_missing_outcome
        and bool({NATURAL_COURSE_TARGET, *POPULATION_INTERVENTION_TARGETS} & set(estimands))
        and tuple(estimands) != (NATURAL_COURSE_TARGET,)
    )


def _natural_course_needs_bounds(data: CausalData, bounds: object) -> bool:
    """Require declared bounds even in sample on the missing natural-course route."""
    return data.family != "binomial" and bounds is None


def _reads_natural_course(data: CausalData, estimands: tuple[str, ...]) -> bool:
    """Whether a missing-outcome fit reads the natural-course mean, alone or jointly."""
    return _is_natural_course(data, estimands) or _is_joint_natural_course(data, estimands)


def _is_arm_indexed_missing_crossfit(
    data: CausalData,
    estimands: tuple[str, ...],
    *,
    cross_fit: bool,
    axis: ParameterAxis,
) -> bool:
    """Whether this fit is a cross-fitted arm-indexed fit with missing outcomes.

    The surface of the arm-indexed stacked contract in ``point-treatment-tmle.md``. The
    shift, incremental, regime, MSM, and controlled-direct-effect fits are outside it,
    and so is the scalar natural-course mean, which has its own contract. A joint fit
    that stacks the natural-course mean with arm targets is on both surfaces.

    Parameters
    ----------
    data : CausalData
        The prepared data, read for its observation mask, intermediate, and treatment kind.
    estimands : tuple of str
        The resolved estimand names.
    cross_fit : bool
        Whether the nuisances are cross-fitted.
    axis : str
        What the fit's parameters are indexed by: ``"arm"``, ``"regime"``,
        ``"learned_rule"``, ``"policy"``, ``"rr_tilt"``, ``"ipsi"``, ``"msm"`` or
        ``"effect_modification"``.

    Returns
    -------
    bool
        True when the outcome is missing for some rows, the nuisances are cross-fitted,
        the parameters are indexed by a discrete treatment's arms, no intermediate is
        declared, and the request is not the scalar natural-course mean.
    """
    return (
        data.has_missing_outcome
        and cross_fit
        and axis in ("arm", "effect_modification")
        and not data.has_intermediate
        and not data.is_continuous_treatment
        and not _is_natural_course(data, estimands)
    )


#: The arm-indexed estimands the stacked MAR contract admits, before the outcome family
#: and arm count narrow them.
_ARM_INDEXED_ADMITTED = frozenset({"ey_obs", "par", "paf", "ey", "ey0", "ey1", "ate", "rr", "or"})

#: The names that read the natural-course mean, which the stacked contract admits for a
#: binary outcome only.
_NATURAL_COURSE_NAMES = frozenset({NATURAL_COURSE_TARGET, *POPULATION_INTERVENTION_TARGETS})

#: The first clause of every arm-indexed stacked contract refusal.
_ARM_INDEXED_CONTRACT = (
    "Cross-fitted TMLE of arm-indexed means and contrasts with missing outcomes supports "
    "one audited stacked CV-TMLE contract. "
)

#: The remedy an arm-indexed missing-outcome refusal names when the in-sample estimator
#: can run. One fold balances nothing, so the fold policy is not part of the remedy.
_IN_SAMPLE_ARM_INDEXED_REMEDY = (
    "fit in sample with cross_fit=False on the engine (CrossFitting(enabled=False))"
)

#: The audit and the remedy that both outcome-scale refusals end with.
_SCALE_AUDIT = "(docs/technical-reference/cv-tmle.md, fold and outcome-scale rules)"
#: The in-sample fit of a learned rule estimates the value of the full-sample rule, a different
#: target (X11 (a)), so its outcome-scale refusal names that change of target.
_SCALE_SUPPORT = "(Targeting(q_bounds=(lower, upper)))"
_SCALE_REMEDY = (
    f"{_SCALE_SUPPORT}. Without a known finite support, " + _IN_SAMPLE_ARM_INDEXED_REMEDY
)
_LEARNED_RULE_SCALE_REMEDY = (
    f"{_SCALE_SUPPORT}. Without a known finite support, {LEARNED_RULE_REMEDY}"
)

#: The first clause of the refusal of every other cross-fitted missing-outcome target.
#: Both contracts need arms, so the clause says so: a continuous treatment has neither,
#: and its ``Shift(0.0, cap=None)`` natural course is a shift target this refusal meets.
_CROSS_FITTED_MISSING_CONTRACTS = (
    "Cross-fitted TMLE with missing outcomes (delta=) has two audited stacked CV-TMLE "
    "contracts, the natural-course mean and the arm-indexed means and contrasts, and both "
    "apply to a discrete treatment only. "
)

#: What each parameter axis outside the two contracts is called in that refusal.
_OFF_CONTRACT_AXIS_NAMES: dict[ParameterAxis, str] = {
    "policy": "policy",
    "rr_tilt": "risk-ratio tilt",
    "ipsi": "incremental",
    "regime": "regime",
    "msm": "MSM",
    "effect_modification": "conditional-contrast projection",
}

#: The projection stems a fold-evaluated fit refuses, beside ``rr``, ``or`` and ``msm``.
_PROJECTION_STEMS = frozenset({"cate_projection", "log_crr_projection"})


def _independent_units(data: CausalData) -> tuple[IntArray, str]:
    """One label per row naming the unit a split moves as a whole, and what to call it.

    A row is the unit of an iid sample, and a *cluster* is the unit once ``id=`` declares
    one: a grouped draw moves every row of a cluster together, so an arm held by one
    cluster is an arm some training complement must lack however the split falls. Reading
    the right unit is what separates a sample that cannot be cross-fitted from one that
    can, so it is written once and named.

    Parameters
    ----------
    data : CausalData
        The prepared data.

    Returns
    -------
    tuple
        The unit label of each row, and the singular noun a refusal calls it.
    """
    if data.cluster is None:
        return np.arange(int(np.asarray(data.treatment).size), dtype=np.int64), "row"
    return np.asarray(data.cluster).reshape(-1), "cluster"


def _units_up_to_two(unit_of: IntArray, rows: BoolArray, clustered: bool) -> int:
    """The number of distinct units among ``rows``, exact below two and at least two above.

    The training-support refusals ask only whether a count reaches two, and print it when it
    does not. A row is its own unit when no cluster is declared, so the count is the number of
    rows; otherwise two units are found as soon as one label differs from the first, and only
    a count below two is counted exactly. Integer cluster codes, which every library path
    writes, then need no pass over ``n`` labels beyond one comparison.

    Parameters
    ----------
    unit_of : ndarray
        The unit label of each row, from ``_independent_units``.
    rows : ndarray
        Boolean selection of the rows to count.
    clustered : bool
        Whether the labels are declared clusters; ``False`` means ``unit_of`` is
        ``np.arange(n)``.

    Returns
    -------
    int
        The exact count when it is below two, otherwise 2.
    """
    if not clustered:  # unit_of is np.arange(n): one unit per row
        return int(np.count_nonzero(rows))
    labels = unit_of[rows]
    if not np.issubdtype(labels.dtype, np.integer):
        # Equality would split labels np.unique merges, such as NaN.
        return int(np.unique(labels).size)
    if labels.size and np.any(labels != labels[0]):
        return 2
    return int(np.unique(labels).size)


#: Why a package classification Super Learner needs two rows of every class in a training
#: complement. Written once because three refusals state it: the arm-indexed contract's
#: sample and complement checks, and the generic cross-fitting preflight.
_SUPER_LEARNER_INNER_SPLIT_RULE = (
    "The {role} learner is a package SuperLearner with a classification task, and its "
    "inner stratified split needs at least two rows in each class of its target in each "
    "training complement."
)

#: Why the full-refit bootstrap of a cross-fitted point-treatment fit reads experimental
#: (roadmap F2).  ``attach_bootstrap`` gives it as the reason of each experimental summary.
CROSS_FITTED_BOOTSTRAP_REASON = (
    "The bootstrap redraws the cross-fitting split, and a resample can put copies of one row "
    "in a training fold and its validation fold. No read source gives the bootstrap law of a "
    "cross-fitted estimator (roadmap F2); the registered full-refit bootstrap study measured "
    "the cross-fitted longitudinal arm mean and contrast, with SE-ratio intervals from 1.17 "
    "to 1.33."
)

#: The targets that report one estimate per arm, or per non-reference arm, and so more than
#: one estimate beside more than two arms (``ey`` already reports two on two arms).
_PER_ARM_CONTRASTS: frozenset[str] = frozenset({"ate", "rr", "or"})


def _reports_several_estimates(data: CausalData, estimands: Sequence[str]) -> bool:
    """Whether a fit of ``estimands`` on ``data`` reports at least two estimates.

    Read from the settings before any learner, for the repeated-band refusal.  It names the
    common expansions only (several targets, baseline strata, the arm means, a contrast over
    more than two arms); the band's construction site refuses any other.
    """
    if len(estimands) > 1 or data.has_strata:
        return True
    stems = {parameter_stem(name) for name in estimands}
    if "ey" in stems:
        return True
    if not stems & _PER_ARM_CONTRASTS or not data.has_arms:
        return False
    return data.n_arms > 2


#: Why a repeated fit cannot carry a simultaneous band.  Written once because the refusal
#: is raised from the settings before any learner, and again at the construction site as a
#: backstop for a fit that reaches it with ``simultaneous=True``.
_REPEATED_BANDS_TEXT = (
    "The multiplier construction would use a central draw's curve rather than the "
    "split-adjusted median estimator."
)
_REPEATED_BANDS_ALTERNATIVE = (
    "Leave simultaneous unset (or set it to False) for pointwise intervals, or fit one split."
)


#: The estimands of the one supported fit of a vector treatment with a dose component.
VECTOR_ESTIMANDS = frozenset({"ey_policy", "ate_policy"})


def _has_no_arms(data: CausalData) -> bool:
    """Whether the treatment carries doses and no arms.

    A continuous treatment, or a vector treatment with a continuous component, which
    :meth:`_refuse_vector_compositions` admits on the policy route only.
    """
    return data.treatment_kind in ("continuous", "vector")


def _fitted_cells(
    data: CausalData, ratio: str
) -> tuple[FloatArray, FloatArray, Callable[[float], str]] | None:
    """The cells a vector fit's categorical factor classifies, when the fit has one.

    The density route at a vector treatment with a dose fits :math:`g_C`, one multinomial
    over the observed cells of the categorical components
    (:func:`~cleverly.interventions.joint_density.evaluate_joint_density`).  A training
    complement that lacks a cell predicts probability zero for it, and the ratio of a
    policy that moves mass into that cell is then zero on the held-out rows.  So each cell
    is an arm for the support preflight, with every-level semantics.  The classifier route
    fits no cell probabilities, and a vector with no categorical component has one cell.

    Returns
    -------
    tuple or None
        ``(cell code per row, cell codes, describe)``, or ``None`` when the fit classifies
        no cells.
    """
    if data.treatment_kind != "vector" or ratio != "density":
        return None
    assert data.treatment_components is not None
    categorical = [index for index, levels in enumerate(data.component_levels) if levels]
    if not categorical:
        return None
    codes = np.asarray(data.treatment_components, dtype=float)[:, categorical]
    cells, per_row = np.unique(codes.astype(np.int64), axis=0, return_inverse=True)
    names = [data.component_names[index] for index in categorical]

    def describe(code: float) -> str:
        cell = cells[round(float(code))]
        labels = (
            f"{name}={data.component_levels[index][int(level)]!r}"
            for name, index, level in zip(names, categorical, cell, strict=True)
        )
        return f"cell ({', '.join(labels)})"

    return (
        np.asarray(per_row, dtype=float).reshape(-1),
        np.arange(cells.shape[0], dtype=float),
        describe,
    )


def _all_tilts(policies: Sequence[object]) -> bool:
    """Whether every declared policy is a risk-ratio tilt, which has its own estimands."""
    return bool(policies) and all(isinstance(item, RiskRatioTilt) for item in policies)


def _refuse_mixed_tilts(policies: Sequence[object]) -> None:
    """Refuse a fit that declares risk-ratio tilts beside other policies.

    A tilt reports ``ey_rr_tilt`` and ``ate_rr_tilt``, its own estimand names, so it is not
    reported under another policy's name.  One fit reports one parameter axis, so the two
    kinds are fitted separately.
    """
    tilts = [isinstance(item, RiskRatioTilt) for item in policies]
    if any(tilts) and not all(tilts):
        raise CapabilityError(
            "policies= holds RiskRatioTilt beside other policies. A risk-ratio tilt reports "
            "its own estimands, ey_rr_tilt and ate_rr_tilt, and one fit reports one parameter "
            "axis.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative=(
                "Fit the tilts and the other policies separately. RiskRatioTilt(1.0) is the "
                "natural course a tilt fit contrasts against."
            ),
            roadmap="X57",
        )


def _check_tilt_treatment(policies: Sequence[object], data: CausalData) -> None:
    """Refuse a risk-ratio tilt at a treatment that is not binary and coded 0 and 1."""
    if not any(isinstance(item, RiskRatioTilt) for item in policies):
        return
    levels = [] if data.is_continuous_treatment else list(data.treatment_levels)
    try:
        # A string label is not a code, even one that reads as a number ("0", "1").
        coded = (
            None
            if any(isinstance(level, (str, bytes)) for level in levels)
            else sorted(float(level) for level in levels)
        )
    except (TypeError, ValueError):
        coded = None
    if data.is_continuous_treatment or coded != [0.0, 1.0]:
        raise DataError(
            f"RiskRatioTilt sets a binary treatment coded 0 and 1, but {data.treatment_name} "
            + ("is continuous" if data.is_continuous_treatment else f"has levels {levels}")
            + ". It is lmtp's ipsi(), which keeps a treated unit treated with probability "
            "delta and otherwise sets it to 0"
        )


def _default_treatment_kind(policies: Sequence[object]) -> Literal["discrete", "continuous"]:
    """The treatment kind ``policies=`` declares when ``treatment_kind=`` is not passed.

    A risk-ratio tilt and a label map read labels, so either one declares a categorical
    treatment.  Every other policy moves a dose and so declares a continuous one.  No
    declared policy is a discrete fit.
    """
    from ..interventions import ModifiedPolicy

    if not policies:
        return "discrete"
    categorical = any(
        isinstance(item, RiskRatioTilt)
        or (isinstance(item, ModifiedPolicy) and item.apply is not None)
        for item in policies
    )
    return "discrete" if categorical else "continuous"


#: The alternative of :func:`fold_evaluated_cluster_refusal`.
_CLUSTER_FOLD_ALTERNATIVE: Final[str] = (
    "Use the default, cv_evaluation=False (CrossFitting(fold_evaluation=False) on a method). "
    "It estimates the same effect from all folds at once, avoids this amplification, and its "
    "interval still accounts for the clustering."
)


def _mass_text(value: float, rows: bool, precision: int = 3) -> str:
    """Format a cluster row count or round a mass to the requested significant digits."""
    if rows:
        return str(round(value))
    return np.format_float_positional(
        value, precision=precision, unique=False, fractional=False, trim="-"
    )


def fold_evaluated_cluster_refusal(
    data: CausalData,
    estimator: TMLE,
    estimands: Sequence[str],
    reference: float,
) -> CapabilityError | None:
    r"""The refusal of a fold-evaluated clustered fit with unequal cluster masses.

    ``cv_evaluation=True`` averages the validation-fold estimates with equal weight
    :math:`1/V`. Each fold estimate is a ratio :math:`A_v/M_v` of two sums over the fold's
    clusters: the targeted contribution and the estimand's denominator mass. The mass is the
    total weight for the arm means, the ATE and every other admitted stem; the mass of each
    non-reference arm for ``att``; and the reference arm's mass for ``atc``. Arm mass sums
    observation weights times the observed arm indicator under ``arm_mean`` or the declared
    arm probability under ``known_score``. A declaration alone keeps the indicator.

    With iid clusters and random folds of about :math:`J/V` clusters each, a nonzero
    leading ratio bias of order :math:`1/J` in the pooled estimate can be amplified by
    about :math:`V` in the equal average. Unequal cluster masses alone imply neither
    unequal fold totals nor nonzero bias. The guard checks the masses of clusters with
    positive total weight before any learner. It redirects the first failing target in
    report order to the stacked estimate of the same parameter.

    Weighted masses print on the scale of the weights as supplied (``data.weight_spec.scale``
    times the stored mean-one weights).

    A learned-rule fit is exempt. Pooling would weight its different rules by fold
    mass and could change the target, which weights the rules equally. The known-regime
    value (``ey_known_regime``) is reported on the same folds so that the contrast
    (``ate_learned_rule``) differences two estimates of one fold set. A regime
    fit without ``learned_rule=`` and with ``cv_evaluation=False`` estimates the known-regime
    value using a pooled ratio. An unclustered fit keeps the equal average.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    estimator : TMLE
        The estimator, read for ``cv_evaluation``, ``cross_fit``, ``learned_rule`` and
        ``conditional_form``.
    estimands : sequence of str
        The resolved target names, in report order.
    reference : float
        The reference arm code, which ``atc`` reads and ``att`` skips.

    Returns
    -------
    CapabilityError or None
        The :attr:`~cleverly.exceptions.RefusalReason.API_REDIRECTION` refusal, or ``None``
        when no requested estimand's denominator mass differs across clusters.
    """
    if (
        not (estimator.cv_evaluation and estimator.cross_fit)
        or data.cluster is None
        or estimator.learned_rule is not None
    ):
        return None
    weighted = data.is_weighted
    total = np.asarray(data.weights, dtype=float) if weighted else np.ones(data.n)
    binary = data.n_arms == 2 and reference == data.arm_codes[0]
    triggered: list[tuple[str, float | None, tuple[float, float, int], bool]] = []
    for name in estimands:
        stem = parameter_stem(name)
        arms: list[float | None]
        if stem == "att":
            arms = [code for code in data.arm_codes if code != reference]
        elif stem == "atc":
            arms = [reference]
        else:
            arms = [None]
        known = estimator._known_score(data, stem)
        for arm in arms:
            mass = total if arm is None else conditional_mass(data, arm, known_score=known)
            spread = unequal_positive_cluster_mass(data.cluster, mass, total)
            if spread is not None:
                triggered.append((stem, arm, spread, known is not None))
    if not triggered:
        return None
    stem, arm, spread, declared = triggered[0]
    # The stored weights average one; the message speaks in the weights the user supplied.
    scale = float(data.weight_spec.scale) if weighted else 1.0
    minimum, maximum, clusters = spread
    for precision in range(3, 18):
        low = _mass_text(minimum * scale, not weighted and not declared, precision)
        high = _mass_text(maximum * scale, not weighted and not declared, precision)
        if low != high:
            break
    span = f"from {low} to {high}"
    if arm is None:
        target = ""
        if weighted:
            differs = f"their total weight differs ({span} across {clusters} clusters)"
            quantity = "total cluster weight"
        else:
            differs = f"their sizes differ ({span} rows across {clusters} clusters)"
            quantity = "cluster size"
    else:
        rows = (
            ("treated rows" if stem == "att" else "control rows")
            if binary
            else f"rows in arm {data.arm_label(arm)}"
        )
        target = f" for {stem}"
        if stem == "att" and not binary:
            label, versus = data.arm_label(arm), data.arm_label(reference)
            target = f" for {parameter_name(stem, arm=label, versus=versus)}"
        if declared:
            probabilities = (
                ("treatment probabilities" if stem == "att" else "control probabilities")
                if binary
                else f"probabilities of arm {data.arm_label(arm)}"
            )
            noun = "weighted sum" if weighted else "sum"
            differs = (
                f"the {noun} of the declared {probabilities} per cluster differs "
                f"({span} across {clusters} clusters)"
            )
            quantity = "this sum"
        else:
            noun = f"total weight of {rows}" if weighted else f"number of {rows}"
            differs = f"the {noun} per cluster differs ({span} across {clusters} clusters)"
            quantity = f"the {noun} per cluster"
    alternative = _CLUSTER_FOLD_ALTERNATIVE
    if not declared and unequal_positive_cluster_mass(data.cluster, total, total) is None:
        # Only att or atc triggered: name every one of them, so the hint does not lead to a
        # second refusal.
        stems = " and ".join(dict.fromkeys(item[0] for item in triggered))
        keep = '("ate", "ey1", "ey0")' if data.n_arms == 2 else '("ate", "ey")'
        alternative += (
            f" Or leave out {stems}: estimands={keep} can use cv_evaluation=True with these "
            "clusters."
        )
    return CapabilityError.from_refusal(
        Refusal(
            RefusalReason.API_REDIRECTION,
            f"cv_evaluation=True cannot be used with these clusters{target}: {differs}. "
            "Equal fold weights can amplify ratio bias when the mean or effect varies "
            f"with {quantity}.",
            alternative=alternative,
        )
    )


def _fit_defaults() -> dict[str, Any]:
    """The keyword arguments of :meth:`TMLE.fit` at their defaults.

    :meth:`TMLE._plan_draws`, :meth:`TMLE._fit_levels` and :meth:`TMLE._planned_fit_levels`
    prepare a :class:`~cleverly.data.CausalData` as :meth:`TMLE.fit` prepares one passed with
    no other argument.
    """
    return {
        name: parameter.default
        for name, parameter in inspect.signature(TMLE._planned_fits).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    }


def _score_equations(result: TMLEResult, check: Any) -> Any:
    """Keep the equations that judge reported parameters outside constant cells."""
    data = result.data
    withheld = {
        name
        for name, e in result.estimates.items()
        if e._as_input().inference == CONSTANT_ARM_CELL_STATUS
    }
    if not withheld:
        return check
    cells = constant_outcome_cells(
        data.outcome,
        data.treatment,
        targeted_rows(data, result.intermediate_value),
        weights=data.weights,
    )
    labels = {str(data.arm_label(code)) for code in cells}
    rows = []
    for row in check.rows:
        if row.kind == "influence curve" and row.name in withheld:
            continue
        stem, _, suffix = row.name.rpartition("[draw ")
        if not suffix.endswith("]") or not suffix[:-1].isdigit():
            stem = ""
        draw = int(suffix[:-1]) if stem else 0
        name = stem or row.name
        if row.kind == "correction" and any(name.endswith(f"[{label}]") for label in labels):
            continue
        if row.kind != "fluctuation":
            rows.append(row)
            continue
        group = name.removesuffix(" (reduced)")
        repeat = result._repeats[draw]
        fit = repeat.fluctuations.get(group)
        if fit is None:
            rows.append(row)
            continue
        if group != "mean":
            members = [
                key
                for key in result.estimates
                if parameter_stem(key) in TARGETS and TARGETS[parameter_stem(key)].group == group
            ]
            if members and all(key in withheld for key in members):
                continue
            rows.append(replace(row, name=f"{row.name} (joint)"))
            continue
        record = fit.reduction if name != group else fit
        assert record is not None
        columns = record.names
        records = (
            record.folds
            if record is fit and record.folds and row.stopping != "relative"
            else (record,)
        )
        arms = {f"h{code:g}": code for code in data.arm_codes}
        if not columns or any(
            len(part.score) != len(columns)
            or (
                row.stopping != "relative"
                and (part.thresholds is None or len(part.thresholds) != len(columns))
            )
            for part in records
        ):
            rows.append(replace(row, name=f"{row.name} (joint)"))
            continue
        for fold, part in enumerate(records):
            location = f"{name} draw {draw}" + (f" fold {fold}" if part is not record else "")
            for j, column in enumerate(columns):
                arm = arms.get(column.split(" | ")[0])
                if arm is None and name != group and len(columns) == len(data.arm_codes):
                    arm = data.arm_codes[j]
                if arm in cells:
                    continue
                score = abs(float(part.score[j])) * repeat.nuisance.scaler.range
                bar = row.threshold if row.stopping == "relative" else float(part.thresholds[j])
                rows.append(
                    replace(
                        row,
                        name=f"{location} column {j} ({column})",
                        score=score,
                        threshold=bar,
                        passed=score <= bar,
                    )
                )
    return replace(check, rows=tuple(rows))


def score_verdict_support(
    result: TMLEResult, classification: Classification | None
) -> tuple[TMLEResult, Classification | None]:
    """``result`` and ``classification`` with the score condition of the fit's own check.

    A fit whose ``score_check()`` fails at the default tolerance names
    the unsolved equations (X150-F6). So does a fit whose predictions near an end of the
    outcome range rest on few events (:func:`~cleverly._support.floor_reason`), and a fit
    whose targeting has no finite solution on rows outside a constant arm. Equations
    specific to a withheld constant arm do not decide the label. The
    estimates, the draws' projections and the fold-level reports are stamped again from the
    new classification, so every record equals what a later
    :func:`~cleverly._support.support_for` call builds. A check that refuses or fails to run
    adds nothing, so the fit never raises here.

    Parameters
    ----------
    result : TMLEResult
        The fit's report, before its band and bootstrap.
    classification : Classification or None
        The fit's classification.

    Returns
    -------
    tuple of TMLEResult and Classification or None
        Both, unchanged when the check passes.
    """
    if classification is None:
        return result, classification
    try:
        from ..validation.score import score_check

        check = score_check(result)
        few = floor_reason(check)
        separated = _separated_outside_constant_arms(result)
    except Exception:
        return result, classification
    equations = _score_equations(result, check)
    reason = score_reason(equations)
    from .._cautions import Caution, worst_score
    from .._support import _NOT_AN_EQUATION
    from ..inference._readings import annotate

    items = []
    if reason:
        for row in equations.rows:
            if not row.passed and row.kind not in _NOT_AN_EQUATION and float(row.score) != 0:
                items.append(
                    Caution(
                        "not_solved", "not_solved", float(row.score), float(row.threshold), row.name
                    )
                )
    items = worst_score(items)
    if separated:
        items.append(Caution("not_solved", "not_solved", None, None, "separation"))
    for row in check.rows:
        floor = getattr(row, "outcome_floor", None)
        if floor is not None and floor.few_events:
            items.append(
                Caution("thin_data", "few_events", floor.events, 10, f"{row.name} outcome floor")
            )
    if items and not REFIT.get():
        result = replace(
            result, estimates={key: annotate(item, items) for key, item in result.estimates.items()}
        )
    updated = with_floor_condition(classification, few)
    updated = with_separation_condition(updated, separated)
    updated = with_score_condition(updated, reason)
    if updated == classification:
        return result, classification
    repeats = tuple(
        repeat
        if repeat.estimates is None
        else replace(
            repeat,
            estimates=stamp_inference(repeat.estimates, "influence_curve", None, updated),
        )
        for repeat in result._repeats
    )
    extra = dict(result.extra)
    detail = extra.get("cv_tmle")
    if isinstance(detail, CVTargeting):
        extra["cv_tmle"] = detail.stamped("influence_curve", None, updated)
    result = replace(
        result,
        estimates=stamp_inference(result.estimates, "influence_curve", None, updated),
        _repeats=repeats,
        extra=extra,
        config=replace(result.config, support_conditions=updated.conditions),
    )
    return result, updated


def _separated_outside_constant_arms(result: TMLEResult) -> bool:
    """Whether a targeting step has no finite solution on a row outside a constant arm.

    A constant arm is left to its status, which withholds every estimate
    that averages its rows (:func:`~cleverly.estimators._outcome_floor.constant_arm_rows`).
    Elsewhere an estimate can keep its interval and still average such rows, as a mean over
    the whole sample does when one stratum of its arm has no events.

    Parameters
    ----------
    result : TMLEResult
        The fit's report.

    Returns
    -------
    bool
        ``True`` when some draw has such a row.
    """
    rows = np.zeros(result.data.n, dtype=bool)
    for repeat in result._repeats:
        for fluctuation in repeat.fluctuations.values():
            if fluctuation.separation is not None:
                rows |= fluctuation.separation.rows
    if not rows.any():
        return False
    scored = np.asarray(targeted_rows(result.data, result.intermediate_value), dtype=bool)
    constant = constant_arm_rows(result.data, scored)
    return bool(np.any(rows if constant is None else rows & ~constant))


def _carry_support(result: TMLEResult) -> TMLEResult:
    """``result`` with no supported copy of an estimate that is itself experimental.

    The arm correction and the sparse-arm label reach ``result.estimates`` alone
    (``TMLE._with_leverage``). Each draw and the fold-level reports hold the same estimates
    without them, so :func:`~cleverly.inference.influence.carry_support` lowers their labels.
    The conditions on a one-sided learned rule reach them the same way.

    Parameters
    ----------
    result : TMLEResult
        The fit's report, after the arm correction.

    Returns
    -------
    TMLEResult
        ``result`` with only the ``support`` of some copies changed.
    """
    repeats = tuple(
        repeat
        if repeat.estimates is None
        else replace(repeat, estimates=carry_support(repeat.estimates, result.estimates))
        for repeat in result._repeats
    )
    extra = dict(result.extra)
    detail = extra.get("cv_tmle")
    if isinstance(detail, CVTargeting):
        extra["cv_tmle"] = replace(
            detail,
            pooled=carry_support(detail.pooled, result.estimates),
            fold_evaluated=carry_support(detail.fold_evaluated, result.estimates),
        )
    return replace(result, _repeats=repeats, extra=extra)


def _incremental_pool_refusal(data: CausalData) -> Refusal | None:
    if data.treatment_covariate_names is not None:
        names = ", ".join(data.treatment_adjustment_sources or ())
        return Refusal(
            RefusalReason.DIFFERENT_ESTIMAND,
            "incremental= shifts the fitted propensity score, so a mechanism on "
            f"{{{names}}} defines the shift on {{{names}}} and changes the estimand.",
            alternative="Omit treatment_adjustment=, or treatment_covariates= in TMLE.fit.",
        )
    return None


def _adaptive_replicate_refusal(data: CausalData, method: str) -> Refusal | None:
    """Redirect adaptive IPTW when the design supplies replicate weights."""
    if data.replicates is not None and method == "adaptive_iptw":
        return baseline_refusal("AdaptiveIPTW")
    return None


def _needs_scale(data: CausalData, cross_fit: bool, bounds: object) -> bool:
    """Decide the refusal of cross-fitting without a fixed outcome scale."""
    return cross_fit and data.family != "binomial" and bounds is None


def _missing_off_contract(data: CausalData, method: str, cross_fit: bool, axis: str) -> bool:
    """Identify missing-outcome requests outside both cross-fitted contracts."""
    return (
        method == "tmle"
        and cross_fit
        and data.has_missing_outcome
        and (axis not in ("arm", "effect_modification") or data.has_intermediate)
    )


class TMLE:
    """Targeted maximum likelihood estimator for a binary point treatment.

    Parameters
    ----------
    outcome_learner, treatment_learner:
        Scikit-learn-compatible nuisance estimators for ``Qbar(A, W)`` and ``g(W)``.
        When omitted, each task receives the concrete default
        :class:`~cleverly.learners.SuperLearner`.  Data that declares a known treatment
        mechanism (``treatment_probabilities=`` in :meth:`fit`) fits no treatment learner.
    missingness_learner, intermediate_learner:
        Estimators for ``P(Delta = 1 | A, W)`` and ``P(Z = 1 | A, W)``.  Default to the
        same specification as ``treatment_learner``; only used when the data supplies
        ``delta`` / ``intermediate``.
    family:
        ``"binomial"``, ``"gaussian"``, or ``"auto"`` to infer from the outcome.
    fluctuation:
        ``"logistic"`` (default) keeps targeted predictions inside the outcome's
        range; ``"linear"`` matches R's ``fluctuation="linear"``.
    targeting:
        ``"iterative"`` solves the fluctuation by Newton--Raphson; ``"one_step"`` walks
        the universal least-favorable submodel, which is more robust when the
        fluctuation has to travel far.
    cross_fit:
        Fit nuisances out of fold (default).  ``False`` reproduces R's
        ``cvQinit = FALSE`` and is only appropriate for simple parametric nuisance
        models.

        With missing outcomes (``delta=``), a cross-fitted fit of the arm-indexed means
        and contrasts (``ey``, ``ey0``, ``ey1``, ``ate``, ``rr``, ``or``) follows one
        audited stacked CV-TMLE contract: ``stratify_folds="none"``, ``n_folds`` of at
        least 5, ``repeats=1``, ``targeting_scheme="pooled"``,
        ``cv_evaluation=False``, the logistic iterative fluctuation without
        ``target_weights``, a binary outcome or a continuous one with a fixed
        ``q_bounds``, unweighted iid rows without baseline strata, and no bootstrap.
        The fit refuses ``att``, ``atc``, and every other setting before any learner is
        fitted, and it refuses a sample or a fold whose training complement cannot fit
        the response, treatment, and outcome learners. The point-treatment TMLE reference
        gives the contract and its evidence.

        With missing outcomes, a cross-fitted shift, incremental, regime, MSM, or
        controlled-direct-effect fit is refused before any learner is fitted, because no
        audited result covers it (X53 in ``docs/roadmap.md``). Fit it in sample.
        A continuous-dose MSM with missing outcomes or ``intermediate=`` is refused at
        every setting (X10 in ``docs/roadmap.md``).
    targeting_scheme:
        Where the fluctuation is fit, given cross-fitted nuisances.  ``"pooled"``
        (default) fits one common ``epsilon`` vector on the stacked out-of-fold rows.
        This is Levy's easy CV-TMLE and is the package default. The pinned R ``tmle3``
        source snapshot cited in the references implements the same update when
        ``tmle3_Update(cvtmle=TRUE)`` requests its ``"validation"`` likelihood; Levy's
        paper, not a moving package version, defines the behavior here.

        ``"fold"`` fits a different coefficient inside every validation fold, on that
        fold's rows.  It is the fold-specific update of Zheng and van der Laan (2010,
        Theorem 1), not the stacked update that Levy and ``tmle3`` define.  In either scheme the
        outcomes in a validation fold are used to fit the coefficient that fluctuates
        that fold; sample splitting applies to the initial nuisance fits, not to epsilon.
        With ``msm=`` or ``effect_modification=`` the rows of every fold must identify
        that fold's update, or the fit is refused before any learner. A fold whose update is
        identified and whose own coefficients are not, such as one without a rare modifier
        level, keeps the estimate, and the fold-evaluated report omits the coefficients with
        a warning.

        =========================================== ==============================
        setting                                      estimator
        =========================================== ==============================
        ``cross_fit=True, targeting_scheme="pooled"`` stacked CV-TMLE (Levy; default)
        ``targeting_scheme="pooled", cv_evaluation``  fold-evaluated CV-TMLE
        ``targeting_scheme="fold"``                   fold-specific targeted TMLE
        =========================================== ==============================

        The stacked implementation weights rows in the usual empirical distribution,
        exactly like an ordinary TMLE after the out-of-fold predictions have been
        assembled.  ``cv_evaluation=True`` instead normalises observation weights inside
        each fold before taking the original construction's equal ``1/V`` average.
        Cross-fitting removes the entropy condition on the initial nuisance estimators;
        it does not remove the product-rate, positivity, score-convergence, or ``L_2``
        influence-curve conditions.
    cv_evaluation:
        Use the original fold-evaluated construction: evaluate the updated distribution
        in each validation fold, average with weight ``1/V``, and use the matching
        cross-validated variance.  Requires ``cross_fit=True``.  Linear levels and
        contrasts plus ATT/ATC are supported; ``rr``, ``or`` and MSM coefficients are
        refused because their nonlinear fold aggregation has a fold-varying gradient
        that the ordinary fluctuation does not target.  Their stacked-validation reports
        remain available with the default ``cv_evaluation=False``.

        With ``strata=`` the setting reports the arm means, their linear contrasts, and
        the regime means and their contrasts, on complete data with rows as the unit.
        Each stratum estimate averages the fold plug-ins of its stratum, each fold curve
        divides by the fold's own stratum share, and the marginal estimate is the share
        mixture of the stratum estimates.  Every other stratified request refuses before
        any learner (X28 in ``docs/roadmap.md``).

        With ``id=`` and no learned rule, a request refuses before any learner when the
        clusters differ in a requested estimand's denominator mass: total weight (row count
        when unweighted) for the means and the ATE, the treated arm's mass for ``att`` and
        the reference arm's for ``atc``. Arm mass counts observed assignments under
        ``arm_mean`` and sums declared probabilities under ``known_score``, in both cases
        applying observation weights. Equal fold weights can amplify ratio bias
        when the mean or effect varies with cluster mass. The stacked report avoids
        this amplification (:func:`fold_evaluated_cluster_refusal`).
        ``estimands="all"`` drops such an ``att`` or ``atc`` unless this would leave
        ``known_score`` without a conditional target, in which case the fit refuses.

        Each fold needs positive weight for a fold average or a learned rule's record.
        With a stacked report and fold targeting, a fold without weight keeps its initial
        predictions and the fit omits the fold average with a warning. Both fold evaluation
        and fold targeting require every arm share in each positive-weight fold to lie
        strictly between zero and one for ATT and ATC.

        When this setting is true, ``result.cv_targeting`` holds the fold-evaluated
        report and the whole-sample plug-in at the same fold-reweighted fluctuation.
        That plug-in equals the default stacked report only when every fold has equal
        weight mass, which for unweighted rows means equal fold sizes.  A default
        stacked fit builds no such object: its ``result.cv_targeting`` is ``None``.
        For unequal folds the stored
        influence-curve rows are scaled by ``n/(V*n_v)`` so they represent the reported
        equal-fold estimator under the full empirical mean.

        Combines with ``repeats=R``; see there for the variance rule.  :meth:`retarget`
        and the sensitivity analyses follow the setting, so a truncation or missingness
        sweep perturbs the same fold-evaluated estimator the headline reports.
    learned_rule:
        A :class:`~cleverly.interventions.LearnedRule` to estimate the value of the rules
        learned inside each outer training fold (``ey_learned_rule``).  The learned-rule
        contract of ``docs/technical-reference/point-treatment-tmle.md`` states it.  The fit needs
        ``n_bootstrap=0``, and a cross-fitted fit needs at least five folds.  ``cross_fit=False``
        learns one rule on every row and reports the value of that full-sample rule, a
        different target, whose interval needs a Donsker class (condition C5a of the
        learned-rule contract; experimental).  ``cv_evaluation=True`` reports the
        fold-evaluated value, the ``1/V`` average of the fold values.  ``cv_evaluation=False``
        (the default) reports the stacked value, which weights fold ``v`` by its share
        ``W_v / W`` of the weight mass and centres the curve at the pooled estimate.  Either
        targeting scheme runs, and so do known observation weights and clusters.
        ``repeats=R`` above 1 reports the mean over the ``R`` splits, never the median, and
        refuses beside clusters.  With ``strata=`` the fit also reports the value inside each
        baseline stratum: under ``cv_evaluation=True`` the fold average of each fold rule's
        plug-in over the fold's rows in the stratum, with the fold-evaluated stratum
        construction, and under the stacked report the pooled plug-in over the stratum's rows;
        strata refuse beside clusters and fold targeting.
        Known regimes in ``interventions=`` beside it are more columns of the same regime set,
        on the same folds: the fit also reports each regime's value (``ey_known_regime``) and
        its contrast with the learned rule (``ate_learned_rule``), the rule minus the regime,
        or the regime minus the rule with ``reference=`` naming the rule (experimental; the
        contrast's curve is the difference of the two curves).  A
        :class:`~cleverly.interventions.NaturalCourse` in ``interventions=`` is the observed
        course: the fit reports its mean ``E[Y]`` (``ey_natural_course``), under the
        report's fold weights, and the rule's contrast with it, from the stacked curves,
        outside the joint fluctuation (experimental).  The interval is exact when the
        outcome model is consistent or the mechanism is declared; with a misspecified
        outcome model and a fitted mechanism no conservativeness result holds.  Such a fit builds no
        simultaneous band over those estimates, and ``summary()`` says why.  It refuses
        ``policies=``, ``incremental=``, ``msm=`` and an arm estimand beside it, a continuous
        treatment, missing outcomes, and a rule learner on more than two arms or with
        ``intermediate=``.
        :func:`~cleverly.interventions.learned.refuse_learned_rule_composition` states the order.
        ``LearnedRule(loss="blip")`` and ``loss="weighted_classification"`` learn each fold's
        rule with a declared learner from a doubly robust pseudo-outcome, whose outcome and
        treatment fits are cross-fitted inside the fold's training rows with this estimator's
        own learners; the fluctuation, estimate and variance do not change.
        The result records the fold summaries under ``result.extra["learned_rule"]``.
        ``estimands=["ey_optimal_rule"]`` reports the same estimate as the value of the
        optimal rule, a fixed parameter, under the further conditions of the learned-rule
        contract (X11 (f)).  It takes ``weights=`` (the optimal value of the weighted
        population), ``strata=`` (each stratum's optimal value), ``cross_fit=False``,
        ``intermediate=`` (the optimum at each level) and known regimes beside it, whose
        contrasts it reports as ``ate_optimal_rule`` (X11 (f3)); ``ey_learned_rule`` or
        ``ate_learned_rule`` beside it refuses.
    effect_modification:
        A :class:`~cleverly.effect_modification.EffectModification`: the projection of a
        conditional contrast of two arms onto a declared basis of the modifiers, reported
        as ``cate_projection[<term>]`` (difference scale) or ``log_crr_projection[<term>]``
        (log-ratio scale).  :class:`cleverly.ConditionalContrast` is the study spelling.
        It refuses ``msm=``, ``interventions=``, ``policies=``, ``incremental=``,
        ``learned_rule=`` and ``reference=``; a continuous or vector treatment, which has no
        pair of arms to contrast; strata beside an intermediate (X63 in
        ``docs/roadmap.md``); and a log ratio on a shifted outcome scale.  Strata,
        ``repeats`` above 1, the bootstrap, an intermediate and an in-sample missing
        treatment compose.
    n_folds, learner_folds:
        Outer cross-fitting folds, and the inner folds a Super Learner uses to score
        its candidates. One split needs at least five realized outer folds: a fit on two to
        four is refused, unless it combines fold targeting with ``cv_evaluation=True`` or the
        strata of replicate weights cap the count.
    split_plan:
        Reusable outer-fold assignments in repeat-major order. This controls only the
        outer folds, so ``random_state`` still controls learner and C-TMLE selection folds.
    repeats:
        How many independent draws of the whole cross-fitting split to combine. ``1``
        (default) is an ordinary fit, and is bit-for-bit an
        ordinary fit rather than an equivalent one.

        A single split is one draw from a randomised procedure, and on a moderate sample
        two seeds can move ``psi`` by an appreciable fraction of its standard error.
        Repeating the split and taking the median is the reporting rule the source below
        gives for that situation. The registered ``repeat_stability`` property compares
        one and three draws across 400 paired fold seeds on a fixed binary sample. Its
        committed result measures the reduction in across-seed spread for that design.
        Read :meth:`~cleverly.estimators.TMLEResult.repeat_spread` on your own fit.
        The point estimate is

        .. math:: \\widetilde\\psi = \\operatorname{median}_r(\\psi_r).

        Ratios use the log scale. The variance is the median of each draw's variance plus
        its squared displacement from the median point. This is the repeated-splitting
        rule in Chernozhukov et al. (2018, equation 3.14) and zEpid's cross-fit TMLE.
        It costs ``R`` times a fit.

        A draw redraws *every* split, not only the outer one: the inner cross-validation
        that scores the Super Learner's candidates, and C-TMLE's selection folds, are
        drawn from the draw's own seed.  Holding those fixed would average over one stage
        of a randomised procedure while pinning the rest.

        The aggregation is the **median**, and only the median, for every target but the
        learned-rule value. There is no aggregation setting. A learned-rule fit
        (``learned_rule=``) reports the mean of the ``R`` split estimates instead, with the
        variance :math:`n^{-2}\\sum_i \\bar\\phi_i^2` of the mean of the split curves:
        each split defines its own target, and the median estimates no defined parameter.
        The median's marginal interval follows the established within-plus-between rule.
        Under the median, joint covariance, post-fit contrasts and simultaneous bands are
        refused. The retained central-draw curve does not represent the split-adjusted
        median estimator that a multiplier band would need. The mean of a learned-rule fit
        is linear, so its covariance and contrasts read the mean curve as they read the
        curve of one split.

        ``result.repeats`` holds the per-draw nuisance fits, fluctuations and point
        estimates, and ``result.repeat_spread()`` reports how far the draws moved --
        a diagnostic of the fold noise, never a standard error.  Every sensitivity
        analysis that produces a number follows all ``R``; the diagnostics that describe
        a fitted *mechanism* report the first draw and say so.

        With ``cv_evaluation=True``, each draw contributes its fold-evaluated point and
        cross-validated variance to the same median combination rule.
    stratify_folds:
        What the outer folds are balanced on.  ``"none"`` is the default and the only
        value a cross-fitted fit accepts.  It draws ordinary unstratified V-folds from
        the seed alone, so the assignment reads neither the treatment nor the outcome
        and the cross-fitting argument conditions on a split the data did not choose.

        ``"treatment"`` and ``"treatment+outcome"`` balance the arms, and the arms
        crossed with the outcome, across folds.  Both are refused under cross-fitting.
        No shipped result covers a partition read off the data the fit then conditions
        on (``docs/technical-reference/cv-tmle.md``, fold and outcome-scale rules), and a
        rare level is a reason to fit in sample or
        to collect more of it rather than to let the outcome choose the folds.  A fit
        with ``cross_fit=False`` draws no split, so it accepts any value and uses none
        of them. Selector-based :class:`~cleverly.CTMLE` draws selection folds at every
        setting and refuses the two everywhere. Outcome-adaptive C-TMLE draws no
        selection folds, so its in-sample fit accepts an unused policy.
    g_bounds:
        Propensity truncation.  ``"auto"`` uses ``5 / (sqrt(n) log n)`` for the
        ATE family, as R's ``tmle`` 2.1.1 does, and ``0.025`` for the ATT/ATC.  The
        pinned ``tmle`` 2.1.1 uses the sample-size rule for the ATT/ATC as well, so the
        ATT/ATC value is this package's choice.  A fit on data that declares a known
        treatment mechanism refuses a bound pair that would move a known value, before any
        learner. With ``calibrate_propensity=True`` the bound governs targeting and the point
        estimate; under ``"auto"`` it does not clip the calibrated propensity the influence
        curve reads, and a numeric bound truncates both.
    calibrate_propensity:
        Read the influence curve and the arm counts at a calibrated propensity (X151-F18): on
        each level set of a constrained isotonic calibration of the fitted propensity, which
        holds at least
        :data:`~cleverly._inference_status.PROPENSITY_CALIBRATION_MIN_TREATED` rows of the arm,
        the bounded fit rescaled so its inverse weights balance there. The point estimate is
        unchanged: it reads the shape of the fitted propensity where treated rows are few but
        not its level, and the plug-in curve at the raw fit reads the level, which a penalty or
        the auto bound's clip pushes up, so its standard error falls short. Applies to an
        estimated mechanism of a binary or multi-arm treatment, for the arm means, their
        contrasts, the attributable measures and the ATT and ATC. A declared mechanism
        (``treatment_probabilities=``), regimes, policies, incremental effects, MSMs,
        effect modification, an intermediate and the composite missing-data route read the raw
        fit. :class:`~cleverly.DRTMLE`, :class:`~cleverly.CTMLE`,
        :class:`~cleverly.AdaptiveIPTW` and :class:`~cleverly.RieszTMLE` do not calibrate. The
        interval can also become narrower: where a noisy propensity fit scatters the weights,
        the raw curve's standard error is too long. ``to_frame()`` reports the variance shift
        as ``propensity_calibration_shift``.
    q_bounds:
        Finite population bounds fixed independently of the sample (R's ``Qbounds``).
        With ``None``, widening the sample range by 10% only sets the numerical scale.
        This reads held-out rows, so cross-fitting requires declared bounds. For binary
        treatment arm targets, unseen extreme values can make the interval miss.
        Even within true bounds the sample can miss rare costs. Neither low skew nor
        resampling rules them out. A Gaussian family setting does not establish normality.
    alpha:
        Predicted probabilities are bounded into ``[1 - alpha, alpha]`` before the
        logit is taken.
    target_weights:
        Use the weighted form of the fluctuation (R's ``target.gwt``).
    screen_treatment, min_retain:
        Pre-screen the covariates of the treatment model on the outcome, as R's
        ``prescreenW.g`` does: inside each training set, a cross-validated lasso of the
        outcome on the covariates, with the treatment held fixed, keeps the covariates that
        predict the outcome (:func:`~cleverly.learners.screen_by_outcome`).  An instrument,
        which predicts treatment only, is dropped.  ``min_retain`` is the fewest kept;
        ``None`` is R's ``min(ceil(n_eff / 20), p)``, which keeps every covariate unless
        ``p`` is large next to the effective sample size.  A confounder dropped from the
        treatment model leaves the estimate consistent when the outcome model is; the
        interval then also needs the outcome model's error to be ``o_P(n^{-1/2})`` (or
        ``DRTMLE``), and the estimate is biased when the outcome model is not consistent.
        Refused beside a declared known mechanism, which replaces the treatment model.
    outcome_by_arm:
        Fit one outcome regression per treatment arm (R's ``drtmle(stratify=TRUE)``).  Each
        fold fits a learner on the covariates alone for each arm, on that arm's rows with an
        observed outcome.  A prediction at row ``i`` comes from the model of the arm it is
        for: the row's own arm when observed, arm ``a`` for the counterfactual ``a``, and
        the shifted arm for an arm-coded modified treatment policy.  The default fits one
        regression on the covariates and the treatment.  An arm with no training row in a
        fold raises :class:`~cleverly.exceptions.DataError`.  A continuous dose has no arms
        and is refused.
    conditional_form:
        How the ATT and the ATC are summarized after targeting.  ``"arm_mean"`` (default)
        averages the targeted contrast over the units observed in the conditioning arm.
        ``"known_score"`` weights every unit's targeted contrast by the declared probability
        of the conditioning arm, :math:`P_n\\{g_0(c\\mid W)\\tau^*\\}/P_n g_0(c\\mid W)`.  It needs
        a declared treatment mechanism (``treatment_probabilities=``): it is the TMLE of the
        model in which that mechanism is known, and at a consistent outcome regression its
        variance is the smaller known-score bound.  The targeting step is the same.  Refused
        without a declared mechanism and on a fit that requests neither ``att`` nor ``atc``.
    estimands:
        Which estimands to report; ``"all"`` requests everything the outcome type
        supports.
    alpha_sig:
        Significance level for confidence intervals.
    n_bootstrap, bootstrap_resampling:
        Run a full-refit bootstrap with this many replicates (R's ``B``): each replicate
        refits the nuisances and the targeting step on a resample. The study used
        two-sided 95% percentile intervals with 200 finite refits per target.
    simultaneous, n_multiplier, multiplier_kind:
        Simultaneous confidence bands across estimands via the multiplier bootstrap, with
        ``n_multiplier`` draws (default 10,000).  ``simultaneous=None`` (default) builds a
        band wherever the fit defines one: a repeated fit (``repeats`` above 1) of the median
        rule has none, so it reports pointwise intervals and ``summary()`` says why.
        ``True`` requires the band and refuses such a repeated fit before any learner;
        ``False`` builds none.  ``multiplier_kind="mammen"`` (default)
        and ``"rademacher"`` resample and so stay accurate when the influence curve has
        leverage; ``"normal"`` is sampled in closed form from the max-t distribution and
        is far cheaper, but depends on the influence curves only through their covariance
        and is biased conservative under weak overlap.  See
        :mod:`cleverly.inference.multiplier`.
    band_scale:
        ``"logit"`` (default) builds the band of a probability, or of a difference of two
        probabilities, on the logit of the estimate's position in its range; ``"identity"``
        on the estimate's own scale.  See :func:`~cleverly.inference.simultaneous_bands`.
    band_reference:
        ``"normal"`` (default) bands every estimate at the multiplier critical value;
        ``"t"`` bands each estimate at the same tail of its own Student t reference, with
        degrees of freedom from its influence curve.  See
        :func:`~cleverly.inference.simultaneous_bands`.
    step_size, max_iter, tol:
        Targeting-step controls.
    stopping:
        The rule that decides the score equation is solved: ``"relative"`` (default),
        ``"scaled_var"`` or ``"sample_size"``; see :class:`cleverly.Targeting`.
        ``"relative"`` tests the relative score norm against ``tol``, as before.
    step_bound, step_search:
        ``step_bound=None`` takes the full Newton step. A positive number replaces it by the
        ``tmle3`` constrained step of at most that length, along the normalised score;
        ``step_search=False`` takes the whole bound. See :class:`cleverly.Targeting`.
    iterate:
        ``"last"`` (default) reports the iterate at which the targeting walk stopped.
        ``"best"`` reports the first minimum of the score norm on an iterative walk.
        A bounded working model or conditional contrast keeps a passing step if one
        exists and otherwise uses the minimum information norm. See :class:`cleverly.Targeting`.
    run_id:
        An identifier of your own -- an experiment id, a ticket number -- recorded on
        :attr:`TMLEResult.provenance`.  The library records no git commit of its own:
        it must not assume it is being run from inside a repository.
    cluster_variance:
        The variance of a clustered fit's estimates. ``"influence_curve"`` (default) is the
        cluster-robust variance of the influence curve. ``"jackknife"`` refits the whole
        estimator once per cluster with that cluster's rows removed, every nuisance refitted
        and the targeting redone, and reports the delete-one-cluster jackknife variance with
        the same Student t reference (:mod:`cleverly.inference.cluster_jackknife`). It needs
        ``id=``, GLM nuisances (``LogisticRegression``, ``LinearRegression``,
        :class:`~cleverly.learners.GLM`, a Super Learner of those, or a declared treatment
        mechanism) and one stacked or in-sample split whose every fold holds two clusters,
        and it is refused otherwise. The fit would cost one refit per cluster and build no
        simultaneous band. ``TMLE`` refuses ``"jackknife"`` on an in-sample fit, before any
        learner, because the in-sample family failed its floor study (roadmap F28). A stacked
        cross-fitted fit takes it from 10 positive-mass clusters, the count from which its floor
        study admits it, and refuses fewer. Check the cluster counts. ``LTMLE`` offers
        the option too.
    replicate_variance:
        The variance of a fit on data with ``replicates=`` (:mod:`cleverly.data.replicates`).
        ``"linearized"`` (default) replicates each estimate's influence curve under every
        replicate weight column. ``"refit"`` refits the whole estimator once per column and
        reads the replicate variance of the refits (:mod:`cleverly.inference.replicate`). It
        needs ``cross_fit=False``, GLM nuisances or a declared mechanism, and a design df of at
        least :data:`~cleverly._inference_status.REPLICATE_DF_FLOOR` on the design and on every
        declared baseline stratum, and it is refused otherwise. A fit without ``replicates=``
        ignores it.
    random_state, n_jobs:
        Reproducibility and parallelism. ``n_jobs`` also runs the jackknife and replicate
        refits in parallel.
    threads_per_fit:
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools), in
        this process and in every job ``n_jobs`` starts. ``None`` (default) keeps the setting
        in force: :func:`cleverly.learners.set_thread_limit`, or an enclosing
        :func:`cleverly.learners.thread_limit` block.
    sampling_learner, phase_one_learner:
        The learners of a two-phase design (``phase_two=`` in :meth:`fit`): the classifier of
        the phase-two indicator on the phase-one columns, fitted on the cohort when no
        ``sampling_probability=`` is declared, and the regression of each full-data curve
        on the phase-one columns among phase-two rows.  Default to the concrete default
        :class:`~cleverly.learners.SuperLearner` of each task.  A classifier as
        ``phase_one_learner`` is refused before any learner, since its target is a signed
        curve.  See
        :mod:`cleverly.estimators.two_phase`.
    sampling_bounds:
        The lower bound of the sampling probability of a two-phase design, on the rows not
        declared certain.  ``None`` takes ``5 / (sqrt(n) log n)`` at the cohort ``n``.
    keep_learners:
        ``True`` keeps each fold's fitted learner of every nuisance, in every draw, on the
        result as ``result.fitted_learners`` (:class:`~cleverly.learners.kept.FittedLearners`).
        ``False`` (default) keeps none. Keeping changes no reported number.
    max_memory_bytes:
        The memory budget, in bytes, of the point fit's memory check
        (:mod:`cleverly.estimators._memory`).  ``None`` (default) is the memory available
        when the fit starts.  The outer fit predicts the peak of the arrays it holds (the
        training copies of the covariates, a whole missingness or intermediate design, the
        kept vectors, the simultaneous band, the bootstrap replicates and refits, the worker
        processes of ``n_jobs``, a continuous dose's density table or density-ratio stack and
        what its draws keep, and a continuous-dose MSM's quadrature arrays) after the folds
        are drawn, and refuses a fit predicted above the budget with
        :class:`~cleverly.estimators._memory.PointMemoryError` before any learner.  A
        learner's own working memory, its copies of a table or stack included, is not
        counted.  :meth:`planned_fits` shows the prediction and never refuses.  A vector
        treatment, a continuous treatment with a tuned or fitted policy, or with
        ``dose_atoms`` on the density route, ``learned_rule=`` and a sampling design refuse a
        value and run no check, since the model does not count their per-component tables,
        tuner fits, atom models or per-fold copies; so do ``CTMLE``, ``DRTMLE``,
        ``RieszTMLE`` and ``AdaptiveIPTW``.  The binned density of a continuous treatment
        also keeps its own check, which covers nested and refit density fits and reads the
        memory available now, not this budget.

    Notes
    -----
    An unfitted instance is reusable: :meth:`fit` returns a new result object and
    does not mutate the estimator's configuration.
    """

    _assessment_method = "tmle"

    #: Whether :func:`~cleverly.sensitivity.simulated_confounding` replays a binary point fit
    #: of this class: :meth:`refit` refits every nuisance on a perturbed table.  The surface
    #: reads the declaration of the exact class, so a subclass declares its own.
    simulated_confounding_replay = True

    def _inference_status(self, data: CausalData) -> InferenceStatus:
        """Whether this estimator's estimates on ``data`` carry inference or a diagnostic.

        A hook rather than a check at the assembly point, because only the estimator
        knows what it did. It reads the estimator configuration and the prepared data
        and nothing fitted, so the status can be determined without learner results. Two
        callers ask it: ``_retarget_detailed`` stamps the estimates, and
        ``rank_exposures`` refuses before its first fit. An override that finds more
        than one status resolves them with
        :func:`~cleverly._inference_status.precedent_status`.

        Parameters
        ----------
        data : CausalData
            The prepared data the estimates are fitted on.

        Returns
        -------
        str
            One of :data:`~cleverly.inference.influence.InferenceStatus`.
            :func:`~cleverly.inference.cluster.cluster_inference_status` reads the effective
            cluster count (:func:`~cleverly.estimators.base.fit_effective_clusters`). It gives
            ``"influence_curve"`` on an unclustered fit, and ``"few_cluster_plugin"`` on a fit
            whose effective count, in total or in one baseline stratum, rounds below the
            fit's interval floor (:meth:`_cluster_interval_floor`), or where one cluster holds
            so much of the mass that the dominance condition fails.
        """
        return cluster_inference_status(
            None if data.cluster is None else fit_effective_clusters(data),
            minimum=self._cluster_interval_floor(data),
        )

    def _cluster_interval_floor(self, data: CausalData) -> int:
        """The fewest positive-mass clusters from which this fit's interval carries no label.

        The floor of the fit's floor family (:func:`~cleverly._support.point_interval_floor`):
        in-sample, stacked and fold-evaluated ``TMLE`` each have their own, and cross-fitted
        foldwise ``DRTMLE`` has one under a declared treatment mechanism only, where its linear
        remainder vanishes. Every other configuration keeps
        :data:`~cleverly._inference_status.DEFAULT_POINT_INTERVAL_CLUSTERS`.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        int
            The floor.
        """
        return point_interval_floor(self, data)

    def _summary_facts(self, result: TMLEResult) -> SummaryFacts:
        """The method facts :meth:`TMLEResult.summary` prints for a fit of this estimator.

        A hook beside :meth:`_bootstrap_diagnostic`: a subclass that has its own title,
        method line, notes or "Method details" overrides it and starts from
        :func:`~cleverly.estimators._point_summary.base_summary_facts`, which this
        default returns. The estimates table and its notes are not facts of the method, so
        no override can change how an estimate's inference status prints.
        """
        from ._point_summary import base_summary_facts

        return base_summary_facts(result)

    def _bootstrap_diagnostic(self, data: CausalData) -> bool:
        """Whether the fit declares its full-refit bootstrap interval a diagnostic.

        A hook beside :meth:`_inference_status`, because only the estimator knows which
        construction the bootstrap reruns. ``False`` here: the percentile interval publishes
        under its inferential names. Its support depends on the fit's row, confidence
        level, requested refits and usable estimates.
        :class:`~cleverly.CTMLE` returns ``True``.

        Parameters
        ----------
        data : CausalData
            The prepared data the estimates are fitted on. It is not read.

        Returns
        -------
        bool
            ``False``.
        """
        del data
        return False

    def _refuse_mismatched_arm_columns(self, data: CausalData) -> None:
        """Refuse a :class:`~cleverly.learners.ParametricOutcome` whose arm columns misread
        the treatment block.

        The outcome design leads with the treatment block: one column for a binary or a
        continuous treatment, ``K - 1`` arm indicators for ``K`` arms, and each component's
        block for a vector with a continuous component. An all-categorical vector is a discrete
        treatment over its joint levels, so it has ``K - 1`` columns for ``K`` joint levels. A
        ``ParametricOutcome`` whose ``arm_columns`` differs reads a
        covariate as an arm, or an arm as a covariate, and fits a model that nobody declared.
        The check reads the outcome learner as :meth:`_resolve_learner` resolves it, and
        :func:`~cleverly.learners.parametric.parametric_outcomes` finds the learner in a
        library or inside a wrapper too (X58 plan, 13.2, Q8).

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Raises
        ------
        MethodConfigurationError
            With code ``invalid_declaration``, when a ``ParametricOutcome`` declares another
            number of arm columns than the treatment block has.
        """
        if self.outcome_learner is None:
            return
        task: Task = "classification" if data.family == "binomial" else "regression"
        found = parametric_outcomes(self._resolve_learner(self.outcome_learner, task=task))
        if not found:
            return
        if data.treatment_kind == "vector":
            width = sum(1 if not levels else len(levels) - 1 for levels in data.component_levels)
        elif data.is_continuous_treatment:
            width = 1
        else:
            width = data.n_arms - 1
        for learner in found:
            if learner.arm_columns != width:
                raise MethodConfigurationError(
                    f"ParametricOutcome(arm_columns={learner.arm_columns!r}) does not match "
                    f"the treatment block of the data, which has {width} column(s). The "
                    "outcome design leads with that block, so the model would read a "
                    "covariate as an arm column, or an arm column as a covariate.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=(
                        f"Declare ParametricOutcome(..., arm_columns={width}): one column for a "
                        "binary treatment, K - 1 for K arms."
                    ),
                )

    def _refuse_undeclared_functions(self) -> None:
        """Raise unless every function of the configuration is declared known.

        :func:`~cleverly.msm.refuse_msm_functions` on the working model, then
        :func:`~cleverly.interventions.base.refuse_regime_densities` on the regimes. Each
        call site states why it runs this: ``_resolve_estimands_for_data`` before any
        learner, ``_retarget_detailed`` before every recomputation, and
        :func:`cleverly.rank_exposures` before its first fit.

        Raises
        ------
        DataError
            If a function is not callable, or a declaration is not one of the three states.
        CapabilityError
            If a declaration is ``None`` or ``"estimated"``.
        """
        if self.msm is not None:
            refuse_msm_functions(self.msm)
        refuse_regime_densities(self.interventions)

    #: Realized outer splits that a refit uses in place of drawing one. Only the copy that
    #: :meth:`refit` builds sets it, so no constructor argument and no fitted result holds it.
    _frozen_folds: tuple[Folds, ...] | None = None
    _frozen_seeds: tuple[int, ...] | None = None
    #: Set on the copy :meth:`_planned_fits` previews with: the declaration checks that read
    #: a tuned map fitted by a learner are left to the fit.
    _defers_learned_tuners: bool = False
    #: Set on the copy a sampling design fits each pass with
    #: (:mod:`cleverly.estimators.two_phase`), so the pass runs the ordinary fit and does
    #: not dispatch to the design again.
    _design_pass: bool = False
    #: Only the reported pass reports zero treatment probabilities.
    _first_sampling_pass: bool = False
    #: Whether this engine reads its influence curve at the calibrated variance propensity
    #: (``calibrate_propensity``). An engine that targets or selects its own mechanism sets it
    #: off: none has a derivation for calibrating that mechanism after the fact (X151-F18).
    _calibrates_variance: bool = True
    #: Whether a fit on one split of two to four folds runs
    #: (:func:`~cleverly.learners.crossfit.refuse_few_folds`).  The study of X310 measured
    #: ``TMLE`` with pooled targeting, so the subclasses with another correction set it on.  So
    #: does a copy that refits a fit's own split.
    _exempt_fold_floor: bool = False

    _check_levels = True
    _repeat_retarget = False

    def __init__(
        self,
        *,
        outcome_learner: Learner | None = None,
        treatment_learner: Learner | None = None,
        missingness_learner: Learner | None = None,
        intermediate_learner: Learner | None = None,
        family: Family = "auto",
        fluctuation: FluctuationKind = "logistic",
        targeting: TargetingMethod = "iterative",
        cross_fit: bool = True,
        targeting_scheme: TargetingScheme = "pooled",
        cv_evaluation: bool = False,
        n_folds: int = 10,
        learner_folds: int = 5,
        repeats: int = 1,
        stratify_folds: FoldStrata = "none",
        split_plan: SplitPlan | None = None,
        g_bounds: GBounds = "auto",
        calibrate_propensity: bool = True,
        q_bounds: tuple[float, float] | None = None,
        alpha: float | Literal["auto"] = "auto",
        nuisance_bound: float = DEFAULT_NUISANCE_BOUND,
        target_weights: bool = False,
        screen_treatment: bool = False,
        min_retain: int | None = None,
        outcome_by_arm: bool = False,
        conditional_form: ConditionalForm = "arm_mean",
        estimands: Sequence[EstimandName] | str | None = None,
        interventions: Sequence[Any] | None = None,
        policies: Sequence[Policy] | None = None,
        incremental: Sequence[Incremental] | None = None,
        msm: MSM | None = None,
        effect_modification: EffectModification | None = None,
        learned_rule: LearnedRule | None = None,
        density_bins: int | None = None,
        ratio: Literal["density", "classifier"] | None = None,
        reference: Any = None,
        alpha_sig: float = 0.05,
        n_bootstrap: int = 0,
        bootstrap_resampling: Resampling = "auto",
        simultaneous: bool | None = None,
        n_multiplier: int = DEFAULT_N_REPLICATES,
        multiplier_kind: MultiplierKind = DEFAULT_KIND,
        band_scale: str = DEFAULT_BAND_SCALE,
        band_reference: str = DEFAULT_BAND_REFERENCE,
        step_size: float = 1e-3,
        max_iter: int = 20,
        tol: float = 1e-10,
        stopping: StoppingRule = "relative",
        step_bound: float | None = None,
        step_search: bool = True,
        iterate: IterateChoice = "last",
        random_state: int | None = None,
        run_id: str | None = None,
        n_jobs: int = 1,
        threads_per_fit: int | None = None,
        cluster_variance: ClusterVariance = "influence_curve",
        replicate_variance: ReplicateRoute = "linearized",
        sampling_learner: Learner | None = None,
        phase_one_learner: Learner | None = None,
        sampling_bounds: float | None = None,
        keep_learners: bool = False,
        max_memory_bytes: int | None = None,
    ) -> None:
        if not isinstance(outcome_by_arm, (bool, np.bool_)):
            raise MethodConfigurationError(
                f"outcome_by_arm must be True or False; got {outcome_by_arm!r}.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass outcome_by_arm=True for one outcome regression per arm.",
            )
        if conditional_form not in CONDITIONAL_FORMS:
            raise MethodConfigurationError(
                f"conditional_form must be one of {list(CONDITIONAL_FORMS)}; got "
                f"{conditional_form!r}.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative='Pass conditional_form="arm_mean" or "known_score".',
            )
        _validate_learner(outcome_learner, "outcome_learner")
        _validate_learner(treatment_learner, "treatment_learner")
        _validate_learner(missingness_learner, "missingness_learner")
        _validate_learner(intermediate_learner, "intermediate_learner")
        _validate_learner(sampling_learner, "sampling_learner")
        _validate_learner(phase_one_learner, "phase_one_learner")
        if sampling_bounds is not None and not (
            isinstance(sampling_bounds, (int, float)) and 0.0 < float(sampling_bounds) < 0.5
        ):
            raise MethodConfigurationError(
                f"sampling_bounds must be a number in (0, 0.5) or None; got {sampling_bounds!r}.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass sampling_bounds=None for the default 5 / (sqrt(n) log n).",
            )
        self.sampling_learner = sampling_learner
        self.phase_one_learner = phase_one_learner
        self.sampling_bounds = None if sampling_bounds is None else float(sampling_bounds)
        self.run_id = run_id
        self.outcome_learner = outcome_learner
        self.treatment_learner = treatment_learner
        self.missingness_learner = missingness_learner
        self.intermediate_learner = intermediate_learner
        self.family = family
        self.fluctuation = fluctuation
        self.targeting = targeting
        self.cross_fit = cross_fit
        self.targeting_scheme = targeting_scheme
        self.cv_evaluation = cv_evaluation
        self.n_folds = n_folds
        self.learner_folds = learner_folds
        self.repeats = repeats
        self.stratify_folds = stratify_folds
        self.split_plan = split_plan
        self.g_bounds = g_bounds
        if not isinstance(calibrate_propensity, bool):
            raise MethodConfigurationError(
                f"calibrate_propensity must be True or False; got {calibrate_propensity!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        self.calibrate_propensity = calibrate_propensity
        self.q_bounds = q_bounds
        self.alpha = alpha
        self.nuisance_bound = nuisance_bound
        self.target_weights = target_weights
        self.screen_treatment = screen_treatment
        self.min_retain = min_retain
        self.outcome_by_arm = outcome_by_arm
        self.conditional_form = conditional_form
        self.estimands = estimands
        # A natural course is accepted only beside a learned rule, where the fit reports its
        # mean outside the regime set; anywhere else it refuses before any regime is built.
        regimes, natural_course = split_natural_course(interventions)
        if natural_course is not None and learned_rule is None:
            declared = (
                interventions if isinstance(interventions, (list, tuple)) else [interventions]
            )
            refuse_natural_course(list(declared), holder="interventions=")
        self.interventions = as_interventions(regimes)
        self.natural_course = natural_course
        self.policies = tuple(policies or ())
        self.incremental = tuple(incremental or ())
        refuse_mixed_interventions(self.policies, kind="policy", holder="policies=")
        refuse_policy_declarations(self.policies)
        _refuse_mixed_tilts(self.policies)
        refuse_mixed_interventions(self.incremental, kind="incremental", holder="incremental=")
        self.msm = msm
        self.effect_modification = effect_modification
        self.learned_rule = learned_rule
        self.density_bins = density_bins
        self.ratio = ratio
        self.reference = reference
        self.alpha_sig = alpha_sig
        self.n_bootstrap = n_bootstrap
        self.bootstrap_resampling = bootstrap_resampling
        self.simultaneous = simultaneous
        self.n_multiplier = n_multiplier
        self.multiplier_kind = multiplier_kind
        self.band_scale = band_scale
        self.band_reference = band_reference
        self.step_size = step_size
        self.max_iter = max_iter
        self.tol = tol
        self.stopping = stopping
        self.step_bound = step_bound
        self.step_search = step_search
        self.iterate = iterate
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        self.keep_learners = check_keep_learners(keep_learners)
        self.max_memory_bytes = check_max_memory_bytes(max_memory_bytes)
        self.cluster_variance = cluster_variance
        self.replicate_variance = replicate_variance
        self._validate_settings()

    def _uses_corrections(self, data: CausalData) -> bool:
        return False

    #: The R5 ``{what}`` of each subclass construction the jackknife does not cover.
    _JACKKNIFE_ENGINES: Final = {
        "drtmle": "the DR-TMLE reduced regressions, which are fitted on an estimated index",
        "collaborative_tmle": (
            "the collaborative propensity selection, which chooses its covariates from the data"
        ),
        "adaptive_iptw": (
            "the adaptive IPTW reduced regression, which is fitted on an estimated index"
        ),
    }

    def _refit_route(self) -> RefitRoute | None:
        """The refit variance this configuration asks for, which the route checks speak for.

        ``"jackknife"`` under ``cluster_variance="jackknife"``, ``"refit"`` under
        ``replicate_variance="refit"``, and ``None`` otherwise.
        """
        if getattr(self, "cluster_variance", "influence_curve") == "jackknife":
            return "jackknife"
        if getattr(self, "replicate_variance", "linearized") == "refit":
            return "refit"
        return None

    def _jackknife_configuration_refusal(self, route: RefitRoute | None) -> Refusal | None:
        """The R5 refusal a refit variance meets in the configuration alone.

        Asked at construction and again by the preflight, before any learner. ``None`` when
        ``route`` is ``None`` and for a configuration the refit covers. Both routes read the
        same construction checks, each text naming its own keyword. The jackknife route also
        reads the measured family refusal and its ``n_bootstrap`` check. The refit route
        reads neither: its own floor replaces the family refusal
        (:meth:`_refit_floor_refusal`), and ``n_bootstrap`` and ``cross_fit=True`` are refused
        before the route at construction.

        Parameters
        ----------
        route : {"jackknife", "refit"} or None
            The refit variance asked for (:meth:`_refit_route`).

        Returns
        -------
        Refusal or None
            The refusal naming the first construction the refit has no argument for.
        """
        if route is None:
            return None
        method = self._assessment_method
        what: str | None = None
        if method != "tmle":
            what = self._JACKKNIFE_ENGINES.get(method, f"the {method} construction")
        elif self.cv_evaluation:
            what = "a fold-evaluated estimate, whose variance is centred within folds"
        elif self.targeting_scheme == "fold" and self.cross_fit:
            what = "fold-specific targeting, whose variance is centred within folds"
        elif self.repeats != 1:
            what = REPEATED_SPLIT
        elif self.learned_rule is not None:
            what = "a learned rule, which every refit would learn again"
        elif self.incremental:
            what = (
                "an incremental propensity-score intervention, whose target moves with the "
                "mechanism"
            )
        elif self.effect_modification is not None:
            what = "an effect-modification projection"
        if what is not None:
            return jackknife_learner_refusal(what, route)
        if route == "refit":
            return None
        # The registered measurement refuses the in-sample family (few-cluster-floor-tmle, X54
        # part (c)); the stacked one takes the option from 10 clusters (_jackknife_data_refusal).
        measured = jackknife_family_refusal("tmle_stacked" if self.cross_fit else "tmle_in_sample")
        if measured is not None:
            return measured
        if self.n_bootstrap:
            return Refusal(
                RefusalReason.INVALID_DECLARATION,
                "cluster_variance='jackknife' and n_bootstrap both replace the influence-curve "
                "variance, so the fit would report two variances for one interval.",
                alternative=(
                    "Choose one variance: n_bootstrap=0, or cluster_variance='influence_curve'."
                ),
            )
        return None

    def _jackknife_data_refusal(self, data: CausalData, route: RefitRoute | None) -> Refusal | None:
        """The R5 refusal a refit variance meets on ``data``, before any learner.

        It needs clusters (the replicate design's PSU groups under ``"refit"``), a discrete
        treatment, and every nuisance the fit uses to be a GLM: the outcome learner always,
        the treatment learner unless the data declare the mechanism, the missingness learner
        with a missing outcome or treatment, and the intermediate learner with an
        intermediate.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        route : {"jackknife", "refit"} or None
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
                alternative="Pass id= to CausalData, or use the default cluster variance.",
            )
        if route == "refit" and data.replicates is None:
            return None
        if data.treatment_kind == "vector" or data.is_continuous_treatment:
            return jackknife_learner_refusal(
                "a continuous-treatment fit, whose density-ratio nuisance is not a GLM", route
            )
        roles: list[tuple[str, Any]] = [("outcome", self.outcome_learner)]
        if data.known_treatment is None:
            roles.append(("treatment", self.treatment_learner))
        if data.has_missing_outcome or data.has_missing_treatment:
            roles.append(("missingness", self.missingness_learner))
        if data.has_intermediate:
            roles.append(("intermediate", self.intermediate_learner))
        for role, learner in roles:
            if not jackknife_learner(learner):
                name = "the default library" if learner is None else type(learner).__name__
                return jackknife_learner_refusal(f"the {role} learner {name}", route)
        return None

    def _replicate_configuration_refusal(self, replicates: bool = False) -> Refusal | None:
        """The refusals ``replicate_variance="refit"`` meets at construction, before the route.

        ``cross_fit=True``, ``n_bootstrap`` and a second refit variance each own a row of the
        replicate refusal table, so they run before the route checks, and the route's own
        ``n_bootstrap`` and split checks are not reached. On data with a replicate design the
        jackknife meets its two-variance refusal here too, ahead of its own checks.

        Parameters
        ----------
        replicates : bool, default=False
            Whether the data declare a replicate design; at construction they are unknown.

        Returns
        -------
        Refusal or None
            The refusal, or ``None``.
        """
        refit = getattr(self, "replicate_variance", "linearized") == "refit"
        if (replicates or refit) and self.cluster_variance == "jackknife":
            return jackknife_beside_replicates()
        if not refit:
            return None
        if self.n_bootstrap:
            return REPLICATE_BOOTSTRAP_REFUSAL
        if self.cross_fit:
            return CROSS_FIT_REFIT_REFUSAL
        return None

    def _replicate_data_refusal(self, data: CausalData) -> Refusal | None:
        """The refusals a replicate design meets on ``data``, before any learner.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        Refusal or None
            The redirection of ``AdaptiveIPTW``, which is no TMLE estimator, the jackknife
            beside a replicate design, ``n_bootstrap`` beside it, the fold-evaluated estimate,
            or, under ``replicate_variance="refit"`` on an in-sample ``TMLE``, a design df
            below the floor; ``None`` otherwise.
        """
        if data.replicates is None:
            return None
        if refusal := _adaptive_replicate_refusal(data, self._assessment_method):
            return refusal
        if self.cluster_variance == "jackknife":
            return jackknife_beside_replicates()
        if self.n_bootstrap:
            return REPLICATE_BOOTSTRAP_REFUSAL
        if self.cv_evaluation:
            return REPLICATE_FOLD_EVALUATION_REFUSAL
        if self.replicate_variance == "refit":
            return self._refit_floor_refusal(data)
        return None

    def _refit_floor_refusal(self, data: CausalData) -> Refusal | None:
        """The df floor of ``replicate_variance="refit"`` on an in-sample ``TMLE``.

        Reads :func:`~cleverly.inference.replicate.estimate_df` over the whole design and over
        each declared baseline stratum's rows, before any learner. Below
        :data:`~cleverly._inference_status.REPLICATE_DF_FLOOR` the refit of JK1 deletions is
        the in-sample jackknife the registered measurement refuses.

        Parameters
        ----------
        data : CausalData
            The prepared data, with ``replicates``.

        Returns
        -------
        Refusal or None
            The floor refusal naming the design or the stratum, or ``None``.
        """
        rw = data.replicates
        assert rw is not None
        if self._assessment_method != "tmle" or self.cross_fit:
            return None
        df = estimate_df(rw)
        if df < REPLICATE_DF_FLOOR:
            return refit_floor_refusal("a design", df)
        if data.strata is not None:
            for code in range(data.n_strata):
                df = estimate_df(rw, (data.strata == code).astype(float))
                if df < REPLICATE_DF_FLOOR:
                    return refit_floor_refusal(f"baseline stratum {data.stratum_label(code)}", df)
        return None

    def _validate_settings(self) -> None:
        check_band_reference(self.band_reference)
        if self.learned_rule is not None:
            if not isinstance(self.learned_rule, LearnedRule):
                raise DataError(
                    "learned_rule= takes a cleverly.interventions.LearnedRule; got "
                    f"{type(self.learned_rule).__name__}"
                )
            # The first two rows of the learned-rule refusal table read the configuration alone, and
            # they come first in its order, so they refuse where they were written.  The
            # preflight asks them again for a copied or modified estimator.
            refusal = learned_rule_configuration_refusal(self)
            if refusal is not None:
                raise CapabilityError.from_refusal(refusal)
        if self.fluctuation not in ("logistic", "linear"):
            raise ValueError(
                f"fluctuation must be 'logistic' or 'linear'; got {self.fluctuation!r}"
            )
        if self.targeting not in ("iterative", "one_step"):
            raise ValueError(f"targeting must be 'iterative' or 'one_step'; got {self.targeting!r}")
        if self.targeting_scheme not in ("pooled", "fold"):
            raise ValueError(
                f"targeting_scheme must be 'pooled' or 'fold'; got {self.targeting_scheme!r}"
            )
        if self.cv_evaluation and not self.cross_fit:
            raise ValueError(
                "cv_evaluation=True reports the estimand over validation folds and "
                "needs cross-fitted nuisance predictions; pass cross_fit=True"
            )
        if self.targeting_scheme == "fold" and not self.cross_fit:
            _warn(
                "targeting_scheme='fold' needs validation folds to target within, and "
                "cross_fit=False leaves none; falling back to pooled targeting. Set "
                "cross_fit=True for the fold-specific targeting extension.",
                UserWarning,
                stacklevel=3,
            )
        if self.targeting_scheme == "fold" and self.incremental:
            raise CapabilityError(
                "targeting_scheme='fold' is not implemented for incremental interventions: "
                "their targeting alternates the outcome and treatment mechanisms, and a "
                "fold-specific version needs both equations re-solved inside every fold.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "Use targeting_scheme='pooled', which is the literature-backed "
                    "common-validation CV-TMLE update, or fit without incremental=."
                ),
                roadmap="X61",
            )
        if self.targeting == "one_step" and self.fluctuation == "linear":
            raise ValueError(
                "targeting='one_step' walks a logistic submodel and cannot be combined with "
                "fluctuation='linear'"
            )
        check_iterate(self.iterate, self.fluctuation)
        check_stopping_rule(self.stopping, self.fluctuation)
        check_step_bound(self.step_bound, self.step_search, self.fluctuation, self.targeting)
        if not 0.0 < self.alpha_sig < 1.0:
            raise MethodConfigurationError(
                f"alpha_sig must lie in (0, 1); got {self.alpha_sig}. It is the interval "
                "level Inference.alpha (the alpha= shortcut) sets.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        check_band_draws(self.n_multiplier, self.alpha_sig, draws="n_multiplier", level="alpha_sig")
        if self.alpha != "auto" and not (
            isinstance(self.alpha, Real) and 0.5 < float(self.alpha) < 1.0
        ):
            raise MethodConfigurationError(
                f"alpha must be 'auto' or lie in (0.5, 1); got {self.alpha!r}. It is "
                "Targeting.submodel_alpha (the submodel_alpha= shortcut), which bounds "
                "predicted probabilities into [1 - alpha, alpha].",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.g_bounds is None or (isinstance(self.g_bounds, str) and self.g_bounds != "auto"):
            raise MethodConfigurationError(
                f"g_bounds must be 'auto', a float, or a pair; got {self.g_bounds!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if not isinstance(self.g_bounds, str):
            resolve_g_bounds(self.g_bounds, 100.0)
        if not 0.0 < self.nuisance_bound < 0.5:
            raise ValueError(f"nuisance_bound must lie in (0, 0.5); got {self.nuisance_bound}")
        if self.n_bootstrap and self.n_bootstrap < 2:
            raise ValueError(f"n_bootstrap must be 0 or at least 2; got {self.n_bootstrap}")
        check_rule_bootstrap(getattr(self, "stopping", "relative"), self.n_bootstrap)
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
        for refusal in (
            self._replicate_configuration_refusal(),
            self._jackknife_configuration_refusal(self._refit_route()),
        ):
            if refusal is not None:
                raise CapabilityError.from_refusal(refusal)
        declared = [
            name
            for name, value in (
                ("interventions=", self.interventions),
                ("policies=", self.policies),
                ("incremental=", self.incremental),
            )
            if value
        ]
        if len(declared) > 1:
            raise CapabilityError(
                f"{' and '.join(declared)} each declare what this fit's counterfactuals "
                "are: a regime assigns a distribution over the arms from W alone, a "
                "shift moves the dose the unit actually received, and an incremental "
                "intervention tilts the odds of the mechanism that was already there. "
                "One fluctuation cannot solve their score equations at once. "
                "docs/roadmap.md X57 tracks the joint fit of several axes.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Fit them separately.",
                roadmap="X57",
            )
        if self.incremental and self.g_bounds != "auto":
            raise CapabilityError(
                "g_bounds= truncates the treatment mechanism, and on an incremental fit "
                "the mechanism is part of the *estimand*: q_delta(a) = delta_a*g_a / "
                "sum_b(delta_b*g_b), so truncating g moves Psi(delta) itself rather than "
                "regularising a denominator. It is also unnecessary: the clever "
                "covariate is delta_a/D at level a, between min(delta)/max(delta) and "
                "max(delta)/min(delta) whatever g is, which is the "
                "point of an incremental intervention.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "Leave g_bounds at its default. (nuisance_bound= is a different matter "
                    "and is accepted: with delta= the missingness mechanism divides the "
                    "covariate and is not in the estimand, so bounding it regularises "
                    "rather than retargets.)"
                ),
            )
        if self.msm is not None and (self.interventions or self.policies or self.incremental):
            other = (
                "interventions="
                if self.interventions
                else "policies="
                if self.policies
                else "incremental="
            )
            raise CapabilityError(
                f"msm= and {other} cannot be combined. A working model summarises the "
                "counterfactual means with p score equations, one per term, and "
                f"{other} replaces what those means are; one fluctuation cannot solve "
                "both. A working model over declared regimes is a coherent estimand and "
                "is not implemented: its design would have to be indexed by regime "
                "rather than by arm. docs/roadmap.md X57 tracks this stop.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "Fit them in separate fits."
                    + (
                        " A working model over modified treatment policies is fitted by LTMLE "
                        "with one node: LTMLE(regimens={...}, msm=MSM(...))."
                        if self.policies
                        else ""
                    )
                ),
                roadmap="X57",
            )
        if self.effect_modification is not None:
            self._refuse_effect_modification_settings()
        if self.msm is not None and self.reference is not None:
            raise ValueError(
                "reference= names the arm, regime or shift every contrast is taken "
                "against, and a working model reports coefficients rather than contrasts; "
                "there is nothing for it to be a reference for. Which arm is the "
                "baseline is decided by the design you gave msm=, usually by an intercept "
                "column. A difference of two coefficients comes from result.contrast()."
            )
        if self.stratify_folds not in get_args(FoldStrata):
            allowed = ", ".join(repr(value) for value in get_args(FoldStrata))
            raise ValueError(
                f"stratify_folds must be one of {allowed}; got {self.stratify_folds!r}"
            )
        check_ratio(self.ratio)
        refuse_classifier_settings(self.ratio, self.density_bins, self.treatment_learner)
        if self.density_bins is not None and self.density_bins < 3:
            raise ValueError(
                f"density_bins must be at least 3; got {self.density_bins}. Two bins make "
                "the density a single hazard, which cannot describe a dose-response."
            )
        # One ordered message source for the declaration and the engine, under two
        # exception contracts: the declaration raises MethodConfigurationError and the
        # engine raises ValueError.  See ``_cross_fit_policy_refusal``.
        reason = self._cross_fit_policy_reason()
        if reason is not None:
            # A learned-rule fit hears the setting rows of its refusal table before a shared policy
            # sentence.  Their remedy is the configuration that fits, and the shared remedies
            # (enable cross-fitting, or set repeats=1) meet one of those rows next.  The rows raise
            # ``CapabilityError``, as every row of that table does.  A policy that passes the shared
            # checks meets these rows in the preflight instead, after the data rows, because a
            # refusal that no setting repairs comes first.
            learned = None if self.learned_rule is None else learned_rule_scheme_refusal(self)
            if learned is not None:
                raise CapabilityError.from_refusal(learned)
            raise MethodConfigurationError.from_refusal(reason)

    def _cross_fit_policy_reason(self) -> Refusal | None:
        """Why this estimator's declared fold policy cannot run, or ``None``.

        Asked twice on purpose.  :meth:`_validate_settings` asks it at construction, so a
        declaration that cannot run is refused where it was written.  A fit asks it again
        in :meth:`_resolve_estimands_for_data`, because two supported operations reach a
        fit without running ``__init__``: :meth:`refit` copies an estimator, and a caller
        can reassign an attribute of a constructed estimator.  Neither may fit under a
        policy this one refuses.

        A learned-rule fit's in-sample fit has another target, the value of the full-sample
        rule, so its sentence words the in-sample offer as that change (X11 (a)).
        """
        return _cross_fit_policy_refusal(
            cross_fit=self.cross_fit,
            n_folds=self.n_folds,
            repeats=self.repeats,
            split_plan=self.split_plan,
            n_bootstrap=self.n_bootstrap,
            stratify_folds=self.stratify_folds,
            collaborative=(
                self._assessment_method == "collaborative_tmle"
                # Only a ``CTMLE`` reports this method, and its constructor sets
                # ``strategy`` before the base constructor asks this policy. The
                # outcome-adaptive and derivative strategies draw no selector folds.
                and cast("Any", self).strategy not in ("oat", "derivative")
            ),
            option_name="cross_fit",
            learned_rule=self.learned_rule is not None,
        )

    # ------------------------------------------------------------------- fit

    @fits_a_copy
    @records_fit
    @keeps_learners
    @carries_threads
    @cost_checked()
    def fit(
        self,
        data: Any,
        *,
        outcome: str | None = None,
        treatment: str | Sequence[str] | None = None,
        covariates: Sequence[str] | None = None,
        delta: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        id: str | None = None,
        intermediate: str | None = None,
        strata: Sequence[str] | None = None,
        treatment_kind: TreatmentKind | None = None,
        treatment_delta: str | None = None,
        treatment_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        treatment_covariates: Sequence[str] | None = None,
        continuous_treatment: Sequence[str] = (),
        treatment_support: Support | Mapping[str, Support] | None = None,
        dose_atoms: Sequence[float] = (),
        phase_two: str | None = None,
        phase_one: Sequence[str] = (),
        sampling_probability: str | None = None,
        certain: str | None = None,
        case_control: Any = None,
    ) -> TMLEResultSet:
        """Fit the estimator.

        Parameters
        ----------
        data : Any
            A pandas or polars dataframe, or a prepared
            :class:`~cleverly.data.CausalData`.
        outcome : str or None
            The outcome column, when ``data`` is a dataframe.
        treatment : str or Sequence[str] or None
            The treatment column, or a list of columns for a vector treatment, when
            ``data`` is a dataframe.
        covariates : Sequence[str] or None
            The covariate columns, when ``data`` is a dataframe.  ``None`` uses every
            column not claimed by another role.
        delta : str or None
            The 0/1 column that is 1 where the outcome is observed, when ``data`` is a
            dataframe.
        weights : str or None
            The weight column, when ``data`` is a dataframe. The binned treatment
            density uses positive-weight rows for the grid and training. Predictions
            and influence curves keep every row.
        weights_type : str
            How to read ``weights``.  Supplying weights changes the estimand to the
            causal parameter in the weight-tilted population -- see
            :mod:`cleverly.data.weighting` and
            :meth:`~cleverly.data.CausalData.from_frame`.
        weights_estimated : bool
            Declare that the weights came out of a fitted model.  See
            :meth:`~cleverly.data.CausalData.from_frame`.
        id : str or None
            The cluster identifier column, when ``data`` is a dataframe.
        intermediate : str or None
            The intermediate column of a controlled direct effect, when ``data`` is a
            dataframe.
        strata : Sequence[str] or None
            The columns of a finite baseline partition for conditional target
            parameters, when ``data`` is a dataframe. Each name with its stratum
            suffix must differ from every other reported name, including marginal names.
        treatment_kind : TreatmentKind or None
            ``"discrete"`` to code the treatment column into arms, ``"continuous"`` to
            keep its own values and model it with a conditional density.  ``None``
            follows ``policies=``: a modified treatment policy moves a dose and names no
            arm, so declaring one declares the treatment continuous.

            That is a default read off another *declaration*, not off the data -- a
            column at fifteen distinct values could reasonably be read either way, and
            :class:`~cleverly.data.CausalData` refuses to guess from the level count for
            exactly that reason.  Pass this explicitly to override, including to get the
            arm-coded refusal for a ``policies=`` fit on a treatment that really has arms.
        treatment_delta : str or None
            The 0/1 column that is 1 where the treatment is recorded, which declares a
            treatment missing at random.  The fit then runs the composite-indicator
            construction of :mod:`cleverly.estimators.composite` for the arm means and
            their contrasts, in sample.  See :meth:`~cleverly.data.CausalData.from_frame`.
        continuous_treatment : Sequence[str]
            The dose columns of a vector ``treatment=[...]``.  A vector with a dose column
            is fitted with ``policies=`` of :class:`~cleverly.interventions.JointPolicy`
            only, on either ``ratio`` route.  See :meth:`~cleverly.data.CausalData.from_frame`.
        treatment_support : Support, mapping of str to Support, or None
            The declared conditional support of a continuous dose,
            :class:`~cleverly.interventions.Support`.  The fit refuses, before any learner, an
            observed dose outside it and a policy that assigns a row a dose outside it
            (Díaz et al. 2023, Assumption 1).  A vector treatment maps each continuous
            component to its support, given the covariates, the categorical components and
            the doses before it in column order.  Each branch of a joint policy is checked
            on the components it assigns.  The density route reads each dose's density over
            its declared support.
        dose_atoms : sequence of float, or mapping of str to sequence of float
            The doses with a recorded point mass, such as a list price.  The policy ratio
            is then taken against Lebesgue plus counting measure on these doses, on both
            ``ratio`` routes, and a piece may send an interval to one of them with
            ``Piece(lower, upper, to_atom=value)``.  A dose with an undeclared point mass is
            refused before any learner.  A vector treatment maps each continuous component
            to its atoms, and that component's factor of the joint density is then mixed;
            the density route takes a ``to_atom`` piece at the last dose alone.
        treatment_probabilities : Any
            The known treatment mechanism ``P(A = a | W)`` of a randomized design.  The fit
            then divides by it in place of an estimate and fits no treatment learner.  The
            preferred form maps each level to the frame column that holds its probability,
            ``{"active": "p_active", "placebo": "p_placebo"}``; the array forms of
            :meth:`~cleverly.data.CausalData.from_frame` are read too.  On complete data with
            no ``intermediate=``, a known mechanism makes the estimator consistent for any
            outcome learner and its interval not conservative (Moore and van der Laan 2009,
            Sections 2 and 5).  With ``delta=`` or ``intermediate=`` the second mechanism is
            still estimated, and the ordinary TMLE conditions apply.  The declaration is
            carried on the data, so a bootstrap replicate reads the known values of its own
            rows.  Beside a prepared :class:`~cleverly.data.CausalData` the array forms are
            attached with :meth:`~cleverly.data.CausalData.with_known_mechanism`, and a
            container that already declares one refuses a second.  Beside non-constant
            ``weights`` it needs ``mechanism_law``.
        mechanism_law : {"target", "sample"} or None
            How ``treatment_probabilities`` is read beside non-constant ``weights``, where it
            is required, since a weighted fit divides by the treatment mechanism of the
            weight-tilted population.  ``"target"``: the declared probabilities hold in that
            population (randomization before sampling, as in a case-cohort subsample of a
            trial, or weights that read the covariates only), and the fit divides by them.
            ``"sample"``: they hold in the rows as drawn and the weights may read the
            treatment.  The fit then estimates the tilted mechanism as the declaration times
            a classification of the treatment by ``treatment_learner``, fitted with weights
            ``w / g0(A | W)`` on the same folds, and the fit counts as an estimated-mechanism
            fit: its interval needs the outcome regression and that classifier consistent at
            a product rate.  ``DRTMLE`` with a guard or ``evaluation=``, and
            ``AdaptiveIPTW``, refuse ``"sample"``.  See :mod:`cleverly.data.known_mechanism`.
        treatment_covariates : Sequence[str] or None
            The adjustment columns that the treatment mechanism reads, a subset of
            ``covariates``.  ``None`` reads all of them.  The outcome regression, the
            missingness mechanisms and the policy rules keep the full set.  The declaration
            restricts the observed-data model and does not change the estimand.  The result
            summary prints the restriction the interval needs.  Beside a prepared
            :class:`~cleverly.data.CausalData` it is attached with
            :meth:`~cleverly.data.CausalData.with_treatment_covariates`.  It is refused
            beside ``treatment_probabilities``, ``incremental=`` and ``strategy='oat'``.
        phase_two : str or None
            The 0/1 column that marks the phase-two rows of a two-phase cohort, the units
            whose remaining columns were measured.  The fit is then the augmented two-phase
            TMLE of :mod:`cleverly.estimators.two_phase`, whose result reports the population
            effect with the two-phase influence curve.  The columns not in ``phase_one`` may
            be missing outside phase two.
        phase_one : Sequence[str]
            The columns recorded on every row of the cohort, :math:`V`; they may name the
            outcome, the treatment and adjustment columns.  The sampling probability is
            :math:`P(C = 1 \\mid V)`.
        sampling_probability : str or None
            The column of the design's known sampling probability.  ``None`` fits it with
            ``sampling_learner`` on the cohort.
        certain : str or None
            The 0/1 column of the rows sampled with certainty, such as every case of a
            case-cohort study.  It is a function of the phase-one columns.
        case_control : CaseControl or None
            A case-control sample (:class:`~cleverly.CaseControl`), weighted to the
            population by its known prevalence, with the case-control influence curve.

        Returns
        -------
        A :class:`~cleverly.estimators.base.TMLEResultSet`: one
        :class:`~cleverly.estimators.base.TMLEResult` per parameter estimated.  An
        ordinary fit holds a single result, keyed ``None`` -- reach it with
        ``.single()``.  Passing ``intermediate=`` holds one per level of the intermediate,
        keyed by the level, because a controlled direct effect is a different parameter at
        each.
        """
        prepared = self._prepare_for_fit(
            data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            delta=delta,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            id=id,
            intermediate=intermediate,
            strata=strata,
            treatment_kind=treatment_kind,
            treatment_delta=treatment_delta,
            treatment_probabilities=treatment_probabilities,
            mechanism_law=mechanism_law,
            treatment_covariates=treatment_covariates,
            continuous_treatment=continuous_treatment,
            treatment_support=treatment_support,
            dose_atoms=dose_atoms,
            phase_two=phase_two,
            phase_one=phase_one,
            sampling_probability=sampling_probability,
            certain=certain,
            case_control=case_control,
        )
        resolved = self._resolved(prepared)
        resolved._warn_dose_clusters(prepared)
        with continued_by(resolved):
            return resolved._fit_prepared(prepared)

    @fits_a_copy
    @carries_threads
    @cost_checked("_planned_fit_levels")
    def _fit_levels(self, data: CausalData, levels: Sequence[float]) -> TMLEResultSet:
        """:meth:`fit` on prepared data with an intermediate, at the levels ``levels`` only.

        A study estimand at one level of the intermediate reads that level alone, so it is
        answered there and does not meet the cells of the other level (R6 of the X11 (f4, j4)
        plan).  The shared nuisances do not depend on the level, so the fit of one level
        equals that level of the two-level fit.  ``data`` is prepared as :meth:`fit` prepares
        a :class:`~cleverly.data.CausalData` passed with no other argument.
        """
        prepared = self._prepare_for_fit(data, **_fit_defaults())
        resolved = self._resolved(prepared)
        resolved._warn_dose_clusters(prepared)
        with continued_by(resolved):
            return resolved._fit_prepared(prepared, levels)

    def _fit_prepared(
        self, prepared: CausalData, levels: Sequence[float] = (0.0, 1.0)
    ) -> TMLEResultSet:
        """:meth:`fit` on prepared data, by an estimator whose ``ratio`` is resolved.

        ``levels`` are the levels of the intermediate the call reports; :meth:`fit` reports
        both, and :meth:`_fit_levels` passes one.

        The call holds the outer fit's turn for the memory check
        (:func:`~cleverly.estimators._memory.outer_check`): the first :meth:`_fit_single` or
        :meth:`_prepare_shared` below takes it, and every refit, replicate and later level
        finds it taken.
        """
        with point_memory.outer_check():
            results = self._fit_prepared_levels(prepared, levels)
        return results

    def _fit_prepared_levels(self, prepared: CausalData, levels: Sequence[float]) -> TMLEResultSet:
        """The body of :meth:`_fit_prepared`, inside the outer fit's turn to check memory."""
        if not prepared.has_intermediate:
            return TMLEResultSet({None: self._fit_single(prepared, intermediate_value=None)})
        levels = tuple(float(level) for level in levels)
        estimands = self._intermediate_preflight(prepared, levels)

        # The controlled direct effect at z = 0 and at z = 1 are different parameters,
        # so they get one result each -- but they are estimated from *identical*
        # nuisance models. Every model here (propensity, missingness, the intermediate
        # mechanism, and the outcome regression, whose design uses the observed Z)
        # is level-independent; only the counterfactual designs the outcome regression
        # is predicted onto differ. Fitting per level refits all four to obtain two
        # extra prediction vectors, so the levels are estimated in one pass and the
        # targeting step is run twice against the shared fits.
        if self._shares_nuisances_across_levels():
            shared = self._prepare_shared(prepared, levels, estimands)
            results: dict[float | None, TMLEResult] = {
                value: self._fit_single(prepared, intermediate_value=value, shared=shared)
                for value in levels
            }
        else:
            results = {
                value: self._fit_single(prepared, intermediate_value=value) for value in levels
            }
        return TMLEResultSet(results, prepared.intermediate_name or "Z")

    def _planned_fits(
        self,
        data: Any,
        *,
        outcome: str | None = None,
        treatment: str | Sequence[str] | None = None,
        covariates: Sequence[str] | None = None,
        delta: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        id: str | None = None,
        intermediate: str | None = None,
        strata: Sequence[str] | None = None,
        treatment_kind: TreatmentKind | None = None,
        treatment_delta: str | None = None,
        treatment_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        treatment_covariates: Sequence[str] | None = None,
        continuous_treatment: Sequence[str] = (),
        treatment_support: Support | Mapping[str, Support] | None = None,
        dose_atoms: Sequence[float] = (),
        phase_two: str | None = None,
        phase_one: Sequence[str] = (),
        sampling_probability: str | None = None,
        certain: str | None = None,
        case_control: Any = None,
    ) -> PlannedFits:
        """The learner fits :meth:`fit` would make on the same arguments, counted unfitted.

        Takes :meth:`fit`'s arguments.  It prepares the data, runs the same checks before
        the first learner (:meth:`_single_preflight`, :meth:`_draw_preflight`, and on an
        intermediate :meth:`_intermediate_preflight`), and draws the outer folds as the fit
        does, from the estimator's own seeds.  It then counts each nuisance of every draw
        (:func:`~cleverly.estimators._nuisance.plan_nuisances`).  A tuner whose boundary is
        a learner is counted, not fitted, and the checks that read its fitted map are left
        to the fit and named in :attr:`~cleverly.PlannedFits.unpreviewed`.
        """
        prepared = self._prepare_for_fit(
            data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            delta=delta,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            id=id,
            intermediate=intermediate,
            strata=strata,
            treatment_kind=treatment_kind,
            treatment_delta=treatment_delta,
            treatment_probabilities=treatment_probabilities,
            mechanism_law=mechanism_law,
            treatment_covariates=treatment_covariates,
            continuous_treatment=continuous_treatment,
            treatment_support=treatment_support,
            dose_atoms=dose_atoms,
            phase_two=phase_two,
            phase_one=phase_one,
            sampling_probability=sampling_probability,
            certain=certain,
            case_control=case_control,
        )
        engine = copy.copy(self._resolved(prepared))
        engine._defers_learned_tuners = True
        return engine._plan_prepared(prepared)

    def _planned_fit_levels(
        self,
        data: CausalData,
        levels: Sequence[float] = (0.0, 1.0),
        *,
        memory_candidate: str | None = None,
    ) -> PlannedFits:
        """Preview prepared data at the requested levels, optionally naming a ranking candidate."""
        prepared = self._prepare_for_fit(data, **_fit_defaults())
        engine = copy.copy(self._resolved(prepared))
        engine._defers_learned_tuners = True
        return engine._plan_prepared(prepared, levels, memory_candidate=memory_candidate)

    def _plan_draws(self, data: Any) -> tuple[tuple[Folds, int], ...]:
        """The outer draws :meth:`fit` realizes on ``data`` passed with no other argument.

        :class:`~cleverly.estimators.ep.EPEstimator` reads the first draw's folds, which its
        sieve-size cross-validation splits on.
        """
        prepared = self._prepare_for_fit(data, **_fit_defaults())
        estimands = self._single_preflight(prepared, None).estimands
        _, draws, _ = self._draw_preflight(prepared, estimands)
        return tuple(draws)

    def _plan_fold_state(self) -> Literal["realized", "outer realized", "one draw"]:
        """What the counted folds describe: see :attr:`~cleverly.PlannedFits.folds`."""
        if self.random_state is not None or self._frozen_seeds is not None:
            return "realized"
        if self.split_plan is not None or self._frozen_folds is not None:
            return "outer realized"
        return "one draw"

    def _plan_deferred(self, data: CausalData, builder: PlanBuilder) -> None:
        """Name the checks that read a learner-backed tuner's fitted map, or a fitted
        policy's returned policies, which the fit runs."""
        del data
        learned = declares_tuned(self.policies) and learner_backed_tuners(self.policies)
        fitted = declares_fitted(self.policies)
        if learned or fitted:
            from ._tuned_policies import unpreviewed_point_checks

            builder.defer(*unpreviewed_point_checks(fitted=fitted, tuned=learned))

    def _planned_fit_single(
        self, data: CausalData, *, intermediate_value: float | None = None
    ) -> PlannedFits:
        """The record of :meth:`_fit_single` on prepared data at one level, counted unfitted.

        :meth:`refit` runs :meth:`_fit_single` once, so :meth:`_planned_refit` reads this.
        """
        engine = copy.copy(self)
        engine._defers_learned_tuners = True
        builder = PlanBuilder()
        state = engine._plan_fold_state()
        engine._plan_deferred(data, builder)
        engine._plan_single(data, builder, state, intermediate_value)
        return builder.build(state, shape=point_shapes(data), threads=fit_threads(self))

    def _plan_prepared(
        self,
        data: CausalData,
        levels: Sequence[float] = (0.0, 1.0),
        *,
        memory_candidate: str | None = None,
    ) -> PlannedFits:
        """The record of :meth:`_planned_fits` on prepared data, at the levels ``levels``."""
        builder = PlanBuilder()
        state = self._plan_fold_state()
        self._plan_deferred(data, builder)
        if not data.has_intermediate:
            self._plan_single(
                data, builder, state, None, memory_note=True, memory_candidate=memory_candidate
            )
            return builder.build(state, shape=point_shapes(data), threads=fit_threads(self))
        levels = tuple(float(level) for level in levels)
        estimands = self._intermediate_preflight(data, levels)
        self._plan_in_sample_tuners(data, builder)
        builder.multiply("intermediate levels", len(levels))
        if not self._shares_nuisances_across_levels():
            # A variant that chooses its nuisances against a level's targeted loss refits
            # them per level (:meth:`_shares_nuisances_across_levels`).
            for index, level in enumerate(levels):
                self._plan_single(data, builder, state, level, memory_note=index == 0)
            return builder.build(state, shape=point_shapes(data), threads=fit_threads(self))
        scaler = self._scaler(data)
        draws = self._repeat_draws(data, estimands, force_treatment=True, levels=levels)
        self._plan_memory_note(
            data,
            estimands,
            draws,
            builder,
            levels=len(levels) if self.effect_modification is not None else 1,
        )
        self._plan_multipliers(data, draws, builder)
        shared = self._config(data, estimands, scaler, draws[0][0])
        for folds, seed in draws:
            self._plan_draw(
                data, folds, seed, builder, state, flags={"fit_treatment": True}, config=shared
            )
        for level in levels:
            level_estimands = self._single_preflight(data, level).estimands
            self._plan_in_sample_tuners(data, builder)
            config = self._config(data, level_estimands, scaler, draws[0][0])
            flags = self._plan_flags(data, config.estimands)
            if self.n_bootstrap:
                self._plan_bootstrap(data, draws, flags, builder, config=config, level=level)
            self._plan_replicate_refit(data, draws, flags, builder, config=config, level=level)
            self._plan_jackknife(data, draws, flags, builder, config=config, level=level)
        return builder.build(state, shape=point_shapes(data), threads=fit_threads(self))

    def _plan_single(
        self,
        data: CausalData,
        builder: PlanBuilder,
        state: str,
        intermediate_value: float | None,
        *,
        memory_note: bool = False,
        memory_candidate: str | None = None,
    ) -> None:
        """The fits of :meth:`_fit_single` at one level of the intermediate, or with none.

        ``memory_note`` adds the memory check's prediction as a note (:meth:`_plan_memory_note`):
        the outer fit's preview shows it, and a refit's, which runs no check, does not.
        """
        if not self._design_pass and (data.two_phase is not None or data.case_control is not None):
            from .two_phase import plan_design

            self._single_preflight(data, intermediate_value)
            plan_design(self, data, builder, state, intermediate_value)
            return
        estimands = self._single_preflight(data, intermediate_value).estimands
        self._plan_in_sample_tuners(data, builder)
        _, draws, config = self._draw_preflight(
            data, estimands, intermediate_value=intermediate_value
        )
        if memory_note:
            self._plan_memory_note(data, estimands, draws, builder, candidate=memory_candidate)
        self._plan_multipliers(data, draws, builder)
        flags = self._plan_flags(data, config.estimands)
        for folds, seed in draws:
            self._plan_draw(
                data,
                folds,
                seed,
                builder,
                state,
                flags=flags,
                config=config,
                level=intermediate_value,
            )
        if self.n_bootstrap:
            self._plan_bootstrap(
                data, draws, flags, builder, config=config, level=intermediate_value
            )
        self._plan_replicate_refit(
            data, draws, flags, builder, config=config, level=intermediate_value
        )
        self._plan_jackknife(data, draws, flags, builder, config=config, level=intermediate_value)

    def _plan_memory_note(
        self,
        data: CausalData,
        estimands: Sequence[str],
        draws: Sequence[tuple[Folds, int]],
        builder: PlanBuilder,
        *,
        levels: int = 1,
        candidate: str | None = None,
    ) -> None:
        """Note the memory check's prediction on the preview; a preview never refuses.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.
        draws : sequence of (Folds, int)
            The realized outer draws.
        builder : PlanBuilder
            The preview being built.
        levels : int
            Projection results sharing this set of nuisance fits.
        candidate : str or None
            Exposure named by a ranking preview.
        """
        prediction = self._point_memory_prediction(data, estimands, draws, levels)
        if prediction is not None:
            prefix = "" if candidate is None else f"Candidate {candidate!r}. "
            if candidate is not None:
                # PlanBuilder absorbs this shared explanation once across candidates.
                builder.note(
                    "Candidate memory checks exclude joint adjustment and accumulated results. "
                    "There is no peak prediction for the whole ranking."
                )
            builder.note(prefix + point_memory.preview_note(prediction))

    def _fits_no_learner(self, data: CausalData, estimands: Sequence[str]) -> bool:
        """Whether this fit reads the observed law alone and its nuisances skip every learner.

        :func:`_reads_observed_law_only` holds the composition; the plan flags say whether
        this estimator's :meth:`_nuisances` skips both the outcome regression and the
        treatment mechanism there. A variant that fits them anyway (an
        :class:`~cleverly.estimators.iptw.AdaptiveIPTW` treatment mechanism, a
        collaborative or doubly-robust fit) is not such a fit.
        """
        flags = self._plan_flags(data, estimands)
        return (
            _reads_observed_law_only(data, tuple(estimands))
            and not flags.get("fit_outcome", True)
            and not flags.get("fit_treatment", True)
        )

    def _uses_submodel_alpha(
        self, data: CausalData, estimands: Sequence[str], *, fits_outcome: bool | None
    ) -> bool:
        """Whether learning or targeting reads the logistic outcome bound."""
        if self._assessment_method == "adaptive_iptw":
            return False
        # Retargets reuse the rule learned on the original fit. Frozen replays skip learning.
        if (
            self.learned_rule is not None
            and not isinstance(self.learned_rule, FrozenLearnedRule)
            and self.learned_rule.loss == "ep"
        ):
            return True
        if self.fluctuation != "logistic":
            return False
        if fits_outcome is None:
            return not self._fits_no_learner(data, estimands)
        # A retarget can read a richer nuisance fit than this request alone would fit.
        return fits_outcome or not _reads_observed_law_only(data, tuple(estimands))

    def _plan_flags(self, data: CausalData, estimands: Sequence[str]) -> dict[str, bool]:
        """Which nuisances :meth:`_nuisances` asks :func:`fit_nuisances` for.

        A variant that overrides :meth:`_nuisances` overrides this with the flags it passes.
        """
        estimands = tuple(estimands)
        observed_law = _reads_observed_law_only(data, estimands)
        return {
            "fit_treatment": not (_is_natural_course(data, estimands) or observed_law),
            "fit_outcome": not observed_law,
        }

    def _plan_extras(
        self,
        data: CausalData,
        folds: Folds,
        seed: int | None,
        *,
        counter: FitCounter,
        builder: PlanBuilder,
        config: TMLEConfig,
        level: float | None,
    ) -> list[PlanItem]:
        """The fits a variant's :meth:`_nuisances` and targeting make beyond the nuisances.

        The base estimator makes the outcome regressions of a plug-in learned rule without
        each pair of outer folds (:meth:`_plug_in_pairs`), and no other.  ``counter`` counts
        at the realized rows, or at nominal counts in a bootstrap replicate; ``builder`` takes
        searches and notes.
        """
        del builder, config, level
        if not self._fits_rule_pairs(folds) or not self._reads_fold_plug_in_rules():
            return []
        if not counter.nominal:
            try:
                check_pair_support(data, folds)
            except PairFitError:
                return []
        return [
            PlanItem(
                "outcome_learner",
                "learned rule's outcome regression, per pair of outer folds",
                learner_name(self.outcome_learner),
                self._plan_outcome_pairs(data, folds, seed, counter),
            )
        ]

    def _fits_rule_pairs(self, folds: Folds) -> bool:
        """Whether the fit learns its rule without each pair of ``folds``."""
        rule = self.learned_rule
        return (
            rule is not None
            and rule.fold_covariance
            and not isinstance(rule, FrozenLearnedRule)
            and folds.n_folds >= 3
        )

    def _plan_outcome_pairs(
        self, data: CausalData, folds: Folds, seed: int | None, counter: FitCounter
    ) -> Count:
        """The outcome regressions fitted once per unordered pair of outer folds."""
        assignment = np.asarray(folds.assignment)
        observed = np.asarray(data.observed, dtype=bool)
        treatment = np.asarray(data.treatment, dtype=float)
        weights = np.asarray(data.weights, dtype=float)
        target = np.asarray(data.outcome, dtype=float)
        task: Task = "classification" if data.family == "binomial" else "regression"
        learner = self._resolve_learner(self.outcome_learner, task=task, seed=seed)
        count = Count()
        for first in range(folds.n_folds - 1):
            for second in range(first + 1, folds.n_folds):
                rows = observed & (assignment != first) & (assignment != second)
                for arm in data.arm_codes if self.outcome_by_arm else (None,):
                    index = np.flatnonzero(rows if arm is None else rows & (treatment == arm))
                    if (
                        task == "classification"
                        and not counter.nominal
                        and np.unique(target[index[weights[index] > 0.0]]).size == 1
                    ):
                        continue
                    count.add(counter.one(learner, target, index, task=task))
        return count

    def _plan_multipliers(
        self, data: CausalData, draws: Sequence[tuple[Folds, int]], builder: PlanBuilder
    ) -> None:
        """The factors the counts multiply by, as the record lists them."""
        builder.multiply("outer folds", draws[0][0].n_folds)
        builder.multiply("repeats", len(draws))
        if self.n_bootstrap:
            builder.multiply("bootstrap replicates", int(self.n_bootstrap))
        if not _has_no_arms(data):
            builder.multiply("arms", data.n_arms)
        if data.has_strata:
            builder.multiply("strata", data.n_strata)
        if self.incremental:
            builder.multiply("incremental tilts", len(self.incremental))
        if self.policies:
            builder.multiply("policies", len(self.policies))

    def _plan_labels(self) -> dict[str, str]:
        """Each role's learner, named as a result summary names it."""
        return {
            "outcome_learner": learner_name(self.outcome_learner),
            "treatment_learner": learner_name(self.treatment_learner),
            "missingness_learner": learner_name(
                self.missingness_learner
                if self.missingness_learner is not None
                else self.treatment_learner
            ),
            "intermediate_learner": learner_name(
                self.intermediate_learner
                if self.intermediate_learner is not None
                else self.treatment_learner
            ),
        }

    def _plan_tuner_label(self) -> str:
        """The first learner-backed boundary's learner, named as a summary names it."""
        for policy in self.policies:
            for _, tuned, _ in tuned_maps(policy):
                learner = getattr(tuned.cap, "learner", None)
                if learner is not None:
                    return learner_name(learner)
        return learner_name(None)  # pragma: no cover - called with a learner-backed tuner

    def _plan_in_sample_tuners(self, data: CausalData, builder: PlanBuilder) -> None:
        """The tuner fits of :func:`in_sample_policies` in one run of the preflight."""
        if not (declares_tuned(self.policies) and learner_backed_tuners(self.policies)):
            return
        builder.add(
            "tuner",
            "tuned cap fitted on every row, per preflight",
            self._plan_tuner_label(),
            plan_tuner_fits(self.policies, data, in_sample=True),
        )

    def _plan_learners(self, data: CausalData, seed: int | None) -> dict[str, Learner | None]:
        """The learners :meth:`_fit_nuisances` resolves for a draw."""
        outcome_task: Task = "classification" if data.family == "binomial" else "regression"
        return {
            "outcome_learner": self._resolve_learner(
                self.outcome_learner, task=outcome_task, seed=seed
            ),
            "treatment_learner": self._resolve_learner(
                self.treatment_learner, task="classification", seed=seed
            ),
            "missingness_learner": (
                self._resolve_learner(
                    self.missingness_learner,
                    task="classification",
                    fallback=self.treatment_learner,
                    seed=seed,
                )
                if data.has_missing_outcome or data.has_missing_treatment
                else None
            ),
            "intermediate_learner": (
                self._resolve_learner(
                    self.intermediate_learner,
                    task="classification",
                    fallback=self.treatment_learner,
                    seed=seed,
                )
                if data.has_intermediate
                else None
            ),
        }

    def _plan_policies(
        self, data: CausalData, folds: Folds, builder: PlanBuilder, *, scope: str
    ) -> tuple[int, tuple[object, ...]]:
        """Count a draw's tuner fits; return its classifier fits per fold and its policies.

        A tuner with no learner runs as :meth:`_fit_nuisances` runs it, with each fold's
        map checked.  A learner-backed tuner is counted, and its expanded policies are
        counted from the declaration; the policies returned are then empty, since their
        maps need the fitted tuner.
        """
        if not self.policies:
            return 0, ()
        if declares_fitted(self.policies):
            # X75 part (e): a preview never calls a fitted policy's fit.  It counts the
            # calls and the tuner fits, and leaves the classifier fits and the checks of
            # each returned policy to the fit (``PlannedFits.unpreviewed``).
            check_point_tunings(self.policies, data, folds)
            for policy in self.policies:
                if isinstance(policy, FittedPolicy):
                    builder.add(
                        "fitted policy",
                        f"fit called per fold, {scope}",
                        f"fitted policy {policy.name}",
                        plan_fitted_policies(policy, folds),
                    )
            if learner_backed_tuners(self.policies):
                builder.add(
                    "tuner",
                    f"tuned cap fitted on every row and per fold, {scope}",
                    self._plan_tuner_label(),
                    plan_tuner_fits(self.policies, data, folds=folds, in_sample=True),
                )
            return 0, ()
        if declares_tuned(self.policies) and learner_backed_tuners(self.policies):
            check_point_tunings(self.policies, data, folds)
            builder.add(
                "tuner",
                f"tuned cap fitted on every row and per fold, {scope}",
                self._plan_tuner_label(),
                plan_tuner_fits(self.policies, data, folds=folds, in_sample=True),
            )
            expanded = expanded_branches(self.policies, folds)
            return (expanded if self.ratio == "classifier" else 0), ()
        tuned = self._tuned_policies(data, folds)
        policies: tuple[object, ...] = (
            tuple(self.policies) if tuned is None else tuple(tuned.expanded)
        )
        if self.ratio != "classifier":
            return 0, policies
        return classifier_branches(data, policies), policies

    def _plan_draw(
        self,
        data: CausalData,
        folds: Folds,
        seed: int,
        builder: PlanBuilder,
        state: str,
        *,
        flags: dict[str, bool],
        config: TMLEConfig,
        level: float | None = None,
    ) -> None:
        """The fits of one draw's :meth:`_nuisances`, its regimes and searches included."""
        # The working model's refusals, without the arrays a fit builds later.
        self._msm_later(data)
        if self.effect_modification is not None:
            EffectModificationSet.evaluate(self.effect_modification, data)
        classifier_fits, policies = self._plan_policies(data, folds, builder, scope="per repeat")
        learners = self._plan_learners(data, seed)
        labels = self._plan_labels()
        roles = plan_nuisances(
            data,
            outcome_learner=cast("Learner", learners["outcome_learner"]),
            treatment_learner=cast("Learner", learners["treatment_learner"]),
            missingness_learner=learners["missingness_learner"],
            intermediate_learner=learners["intermediate_learner"],
            folds=folds,
            screen_treatment=self.screen_treatment,
            min_retain=self.min_retain,
            has_policies=bool(self.policies),
            policies=policies,
            classifier_fits=classifier_fits,
            policy_ratio=self._route,
            density_bins=self.density_bins,
            outcome_by_arm=self.outcome_by_arm,
            seed_fixed=state == "realized",
            n_jobs=self.n_jobs,
            **flags,
        )
        for item in roles:
            builder.add(
                item.role, f"{item.what}, per fold and repeat", labels[item.role], item.count
            )
        if (
            self.learned_rule is not None
            and not isinstance(self.learned_rule, FrozenLearnedRule)
            and self.learned_rule.loss != "plug_in"
        ):
            self._plan_rule(data, folds, seed, builder, state)
        counter = FitCounter(
            weights=data.weights, groups=data.cluster, seed_fixed=state == "realized"
        )
        for extra in self._plan_extras(
            data, folds, seed, counter=counter, builder=builder, config=config, level=level
        ):
            builder.add(
                extra.role,
                f"{extra.what}, per repeat",
                extra.learner,
                extra.count,
                upper=extra.upper,
                min_fits=extra.min_fits,
            )

    def _plan_rule(
        self,
        data: CausalData,
        folds: Folds,
        seed: int,
        builder: PlanBuilder,
        state: str,
        *,
        nominal: bool = False,
    ) -> None:
        """The fits of a rule learner's :func:`rule_learner_treat` in one draw.

        With the covariance between folds it also counts the rules learned without each pair
        of outer folds (:func:`rule_learner_pairs`), unless some pair cannot be fitted.

        ``nominal`` counts a refit of drawn rows, whose inner support this data cannot
        check, so the inner-support refusal is left to the refit (X106 part G2).
        """
        from ..interventions._rule_learners import inner_seed, pair_seed

        for fold, (train, _) in enumerate(folds):
            rows = np.arange(data.n) if folds.is_single else np.asarray(train)
            self._plan_one_rule(
                data, rows, inner_seed(seed, fold), builder, state, nominal, fold, "outer fold"
            )
        if not self._fits_rule_pairs(folds):
            return
        assignment = np.asarray(folds.assignment)
        pairs = PlanBuilder()
        try:
            if not nominal:
                check_pair_support(data, folds)
            for first in range(folds.n_folds - 1):
                for second in range(first + 1, folds.n_folds):
                    self._plan_one_rule(
                        data,
                        np.flatnonzero((assignment != first) & (assignment != second)),
                        pair_seed(seed, first, second),
                        pairs,
                        state,
                        nominal,
                        None,
                        "pair of outer folds",
                    )
        except (ValueError, PairFitError):
            # The fit then keeps its interval without the covariance between folds.
            return
        builder.absorb_rows(pairs)

    def _plan_one_rule(
        self,
        data: CausalData,
        rows: IntArray,
        fold_seed: int,
        builder: PlanBuilder,
        state: str,
        nominal: bool,
        fold: int | None,
        unit: str,
    ) -> None:
        """The fits of one :func:`fit_fold_rule` on ``rows``; ``unit`` names what repeats it."""
        from .._planned_fits import count_learner, count_nominal, needs_target
        from ..interventions._rule_learners import INNER_FOLDS, inner_support_refusal
        from ..learners._fitting import accepts_groups

        rule = self.learned_rule
        assert rule is not None
        fixed = state == "realized"
        labels = self._plan_labels()
        rule_label = learner_name(rule.learner)
        task: Task = "regression" if rule.loss == "blip" else "classification"
        inner = data.subset(rows)
        inner_folds = random_partition(inner.n, INNER_FOLDS, cluster=inner.cluster, seed=fold_seed)
        refusal = (
            None
            if nominal
            else inner_support_refusal(inner, inner_folds, loss=rule.loss, fold=fold)
        )
        if refusal is not None:
            raise DataError(refusal)
        learners = self._plan_learners(inner, fold_seed)
        roles = plan_nuisances(
            inner,
            outcome_learner=cast("Learner", learners["outcome_learner"]),
            treatment_learner=cast("Learner", learners["treatment_learner"]),
            missingness_learner=None,
            intermediate_learner=None,
            folds=inner_folds if fixed else None,
            screen_treatment=self.screen_treatment,
            min_retain=self.min_retain,
            outcome_by_arm=self.outcome_by_arm,
            nominal_folds=None if fixed else inner_folds.n_folds,
        )
        drawn = (
            None
            if fixed
            else "the learned rule's inner folds are drawn from a seed drawn afresh on "
            "every fit, so they are counted at their nominal counts"
        )
        for item in roles:
            builder.add(
                item.role,
                f"{item.what}, learned rule's inner cross-fit, per inner fold, {unit} and repeat",
                labels[item.role],
                item.count,
                upper=drawn,
                min_fits=None if drawn is None or item.continuous else 0,
            )
        if rule.loss == "ep":
            self._plan_ep_rule(inner, inner_folds, fold_seed, fold, builder, fixed, unit)
            return
        model = resolve_learner(rule.learner, task=task, random_state=fold_seed)
        groups = inner.cluster if inner.cluster is not None and accepts_groups(model) else None
        if rule.loss == "blip":
            # The pseudo-outcome is continuous, so only its row count and clusters matter.
            target = np.linspace(0.0, 1.0, inner.n) if needs_target(model) else None
            builder.add(
                "learned_rule",
                f"rule learner, per {unit} and repeat",
                rule_label,
                count_learner(model, target, groups=groups, seed_fixed=fixed),
            )
            return
        count = (
            count_nominal(model, np.array([0.0, 1.0]), 1, task="classification")
            if needs_target(model)
            else Count(fits=1, candidates=count_learner(model, None).candidates)
        )
        builder.add(
            "learned_rule",
            f"rule classifier, per {unit} and repeat",
            rule_label,
            count,
            upper="a fold whose pseudo-outcomes share one sign fits no classifier, and the "
            "classes a Super Learner caps its folds at are the signs of fitted values",
            min_fits=0,
        )

    def _plan_ep_rule(
        self,
        inner: CausalData,
        inner_folds: Folds,
        seed: int,
        fold: int | None,
        builder: PlanBuilder,
        fixed: bool,
        unit: str,
    ) -> None:
        """The fits of :func:`~cleverly.interventions._rule_learners.ep_fold_curve` in one fold.

        A fixed or scheduled sieve fits its curve once.  A sieve chosen by cross-validation
        refits the nuisances inside each inner training fold, on a split of
        ``INNER_FOLDS`` folds seeded by :func:`~cleverly.estimators.ep.refit_seed`, and fits
        the curve at every size there, then once at the chosen size.  Only a declared final
        learner fits anything for a curve; the default is least squares on the basis.
        """
        from .._planned_fits import count_learner
        from ..bases import Sieve
        from ..interventions._rule_learners import INNER_FOLDS, inner_support_refusal
        from ..learners._fitting import seed_unset
        from .ep import refit_seed, size_refusal

        rule = self.learned_rule
        assert rule is not None and rule.modifiers is not None
        declared = rule.sieve if rule.sieve is not None else Sieve.default(rule.modifiers)
        family = declared.basis
        final = None if rule.learner is None else seed_unset(rule.learner, seed)
        label = learner_name(rule.learner)
        labels = self._plan_labels()
        drawn = (
            None
            if fixed
            else "the learned rule's inner folds are drawn from a seed drawn afresh on every "
            "fit, so they are counted at their nominal counts"
        )

        def curve(n: int, times: int) -> None:
            if final is None or times == 0:
                return
            builder.add(
                "learned_rule",
                f"EP rule curve's final learner, per {unit} and repeat",
                label,
                count_learner(final, np.linspace(0.0, 1.0, n), seed_fixed=fixed).scaled(times),
            )

        if not declared.chosen_by_cv:
            size = int(declared.size_at(inner.n))
            refusal = size_refusal(size, family, inner.n)
            if refusal is not None:
                raise refusal
            curve(inner.n, 1)
            return
        sizes = int(family.max_size)
        for index, (train, _) in enumerate(inner_folds):
            refit = refit_seed(seed, index)
            rows = inner.subset(np.asarray(train))
            split = random_partition(rows.n, INNER_FOLDS, cluster=rows.cluster, seed=refit)
            gap = inner_support_refusal(rows, split, loss="ep", fold=fold)
            if gap is not None:
                raise DataError(gap)
            learners = self._plan_learners(rows, refit)
            roles = plan_nuisances(
                rows,
                outcome_learner=cast("Learner", learners["outcome_learner"]),
                treatment_learner=cast("Learner", learners["treatment_learner"]),
                missingness_learner=None,
                intermediate_learner=None,
                folds=split if fixed else None,
                screen_treatment=self.screen_treatment,
                min_retain=self.min_retain,
                outcome_by_arm=self.outcome_by_arm,
                nominal_folds=None if fixed else split.n_folds,
            )
            for item in roles:
                builder.add(
                    item.role,
                    f"{item.what}, EP rule's size step, per inner fold, outer fold and repeat",
                    labels[item.role],
                    item.count,
                    upper=drawn,
                    min_fits=None if drawn is None or item.continuous else 0,
                )
            curve(rows.n, sizes)
        curve(inner.n, 1)

    def _plan_replicate_refit(
        self,
        data: CausalData,
        draws: Sequence[tuple[Folds, int]],
        flags: dict[str, bool],
        builder: PlanBuilder,
        *,
        config: TMLEConfig,
        level: float | None,
    ) -> None:
        """The fits of :meth:`_replicate_refit`, one refit per replicate column, as an upper bound.

        Each refit reruns the first draw on every row under one replicate weight column, so it
        is counted as :meth:`_plan_bootstrap` counts a replicate, once per column.
        """
        if data.replicates is None or getattr(self, "replicate_variance", None) != "refit":
            return
        replicates = int(data.replicates.n_replicates)
        builder.multiply("replicate columns", replicates)
        self._plan_bootstrap(
            data,
            draws[:1],
            flags,
            builder,
            config=config,
            level=level,
            label="replicate refit",
            per_draw=replicates,
        )

    def _plan_jackknife(
        self,
        data: CausalData,
        draws: Sequence[tuple[Folds, int]],
        flags: dict[str, bool],
        builder: PlanBuilder,
        *,
        config: TMLEConfig,
        level: float | None,
    ) -> None:
        """The fits of :meth:`_jackknife`, one refit per positive-mass cluster, as an upper bound.

        Each refit leaves one cluster out and refits the first draw on its folds restricted
        to the kept rows. It is counted as :meth:`_plan_bootstrap` counts a replicate, at
        the nominal folds, and its minimum is zero because no refit runs when no estimate
        shows an interval.
        """
        if getattr(self, "cluster_variance", "influence_curve") != "jackknife":
            return
        if data.cluster is None:
            return
        weights = data.weights if data.is_weighted else None
        clusters = int(positive_mass_clusters(data.cluster, weights).size)
        if clusters < 2:
            return
        builder.multiply("left-out clusters", clusters)
        self._plan_bootstrap(
            data,
            draws[:1],
            flags,
            builder,
            config=config,
            level=level,
            label="cluster-jackknife refit",
            total=clusters,
        )

    def _plan_bootstrap(
        self,
        data: CausalData,
        draws: Sequence[tuple[Folds, int]],
        flags: dict[str, bool],
        builder: PlanBuilder,
        *,
        config: TMLEConfig,
        level: float | None,
        label: str = "bootstrap replicate",
        per_draw: int | None = None,
        total: int | None = None,
    ) -> None:
        """The fits of :meth:`_bootstrap_point_estimates` over every replicate, as an upper bound.

        A replicate's resample and folds are not drawn ahead, so each is counted at the
        realized outer fold count, the learners' nominal inner folds, and no constant-fold
        skip.  Its minimum is one fit per fold for each role whose target is continuous.
        ``label`` names what each counted fit is and ``per_draw`` how many there are per
        repeat (``n_bootstrap`` by default); a refit of drawn data, whose rows a preview does
        not draw ahead, is counted the same way (X106 part G2). ``total`` replaces the
        replicate count across every repeat and sets every minimum to zero: the cluster
        jackknife's refits, which run only when an estimate shows an interval
        (:meth:`_plan_jackknife`).
        """
        if total is None:
            replicates = (int(self.n_bootstrap) if per_draw is None else per_draw) * len(draws)
        else:
            replicates = total
        nominal = max(folds.n_folds for folds, _ in draws)
        single = all(folds.is_single for folds, _ in draws)
        fewest = nominal if (single or data.cluster is None) else 2
        why = (
            f"{label}s are counted at their nominal folds, with no fold of a "
            "binary target fitted as a constant and no replicate dropped"
        )
        labels = self._plan_labels()
        if self.policies and declares_tuned(self.policies) and learner_backed_tuners(self.policies):
            per = 1 if single else nominal + 1
            low = 1 if single else fewest + 1
            count = plan_tuner_fits(self.policies, data, in_sample=False, nominal_folds=per).scaled(
                replicates
            )
            builder.add(
                "tuner",
                f"tuned cap fitted on every row and per fold, per {label} and repeat",
                self._plan_tuner_label(),
                count,
                upper=why,
                min_fits=0 if total is not None else count.fits * low // per,
            )
        if self.policies and self.ratio == "classifier":
            if declares_data_dependent(self.policies):
                classifier_fits = expanded_branches(self.policies, draws[0][0])
            else:
                classifier_fits = classifier_branches(data, tuple(self.policies))
        else:
            classifier_fits = 0
        learners = self._plan_learners(data, draws[0][1])
        roles = plan_nuisances(
            data,
            outcome_learner=cast("Learner", learners["outcome_learner"]),
            treatment_learner=cast("Learner", learners["treatment_learner"]),
            missingness_learner=learners["missingness_learner"],
            intermediate_learner=learners["intermediate_learner"],
            folds=None,
            screen_treatment=self.screen_treatment,
            min_retain=self.min_retain,
            has_policies=bool(self.policies),
            policies=() if declares_data_dependent(self.policies) else tuple(self.policies),
            classifier_fits=classifier_fits,
            policy_ratio=self._route,
            density_bins=self.density_bins,
            outcome_by_arm=self.outcome_by_arm,
            nominal_folds=nominal,
            **flags,
        )
        for item in roles:
            count = item.count.scaled(replicates)
            low = count.fits * fewest // nominal if item.continuous and total is None else 0
            builder.add(
                item.role,
                f"{item.what}, per {label}, fold and repeat",
                labels[item.role],
                count,
                upper=why,
                min_fits=low,
            )
        nominal_counter = FitCounter(weights=data.weights, groups=data.cluster, nominal=True)
        scratch = PlanBuilder()
        for extra in self._plan_extras(
            data,
            draws[0][0],
            draws[0][1],
            counter=nominal_counter,
            builder=scratch,
            config=config,
            level=level,
        ):
            builder.add(
                extra.role,
                f"{extra.what}, per {label} and repeat",
                extra.learner,
                extra.count.scaled(replicates),
                upper=why,
                min_fits=0,
            )

    def _prepare_for_fit(self, data: Any, **declarations: Any) -> CausalData:
        """The validated data :meth:`fit` and :meth:`_planned_fits` fit, from their arguments.

        :meth:`_prepare`, then the declared dose support and atoms.
        """
        support = declarations.pop("treatment_support")
        atoms = declarations.pop("dose_atoms")
        return self._prepare(data, **declarations).with_dose_declarations(support, atoms)

    def _intermediate_preflight(
        self, data: CausalData, levels: Sequence[float] = (0.0, 1.0)
    ) -> tuple[str, ...]:
        """The checks of a fit with ``intermediate=`` before its shared nuisances, and its targets.

        :meth:`fit` and :meth:`_planned_fits` call it, so both refuse the same compositions
        before any learner: the configuration refusals first, then an empty (arm, Z = z)
        cell at each level in ``levels`` (:meth:`_refuse_absent_cells`).
        """
        if isinstance(self.learned_rule, FrozenLearnedRule):
            # Each level learns its own rules (X11 (j)), and this call reports every level, so
            # one level's frozen rules would stand in for the other's.
            raise CapabilityError.from_refusal(
                Refusal(
                    RefusalReason.INVALID_DECLARATION,
                    "TMLE.fit with intermediate= reports every level of the intermediate, "
                    "and a FrozenLearnedRule holds the rules of at most one level, because "
                    "each level learns its own rules (X11 (j)).",
                    alternative="Refit LearnedRule() with intermediate= to learn the rules "
                    "of every level.",
                )
            )

        # The intermediate path otherwise fits shared nuisances before `_fit_single`.
        # Run the full preflight here as well, so every unsupported intermediate
        # composition fails before the shared nuisance learners are fitted.
        estimands = self._preflight_fit_configuration(data).estimands
        self._refuse_absent_cells(data, tuple(levels), estimands)
        return estimands

    def _intermediate_arms_read(
        self, data: CausalData, estimands: Sequence[str]
    ) -> tuple[float, ...]:
        """The arms whose (arm, Z = z) cell a fit at a level reads in the whole sample.

        Every arm by default: a learned or optimal rule compares every arm, an arm estimand
        reports every arm, and the projection of a conditional contrast contrasts the arms at
        ``Z = z``.  Fewer only when every resolved target reads fewer: known-regime values and
        contrasts read the arms with positive density on some row (the regimes read ``W``
        alone, so :meth:`RegimeSet.evaluate` gives them without a learner), and ``ey1`` and
        ``ey0`` read arm 1 and arm 0, the codes their ``reads=`` declare.  The rule is on the
        resolved targets, so a target it does not name reads every arm.
        """
        stems = set(estimands)
        if stems and stems <= {"ey_regime", "ate_regime"} and self.interventions:
            values = np.asarray(RegimeSet.evaluate(self.interventions, data).values)
            return tuple(
                float(arm)
                for index, arm in enumerate(data.arm_codes)
                if np.any(values[:, index, :] > 0.0)
            )
        single = {"ey0": 0.0, "ey1": 1.0}
        if stems and stems <= set(single):
            return tuple(single[stem] for stem in sorted(stems))
        return tuple(float(arm) for arm in data.arm_codes)

    def _refuse_absent_cells(
        self,
        data: CausalData,
        levels: tuple[float, ...],
        estimands: Sequence[str],
    ) -> None:
        """Refuse a level of the intermediate whose fit reads an empty (arm, Z = z) cell (R6).

        Each level is a different parameter, and the value at level ``z`` is not identified
        where the sample or a baseline stratum holds no positive-weight row with ``A = a`` and
        ``Z = z`` (and an observed outcome with ``delta=``) for an arm ``a`` it reads
        (:func:`~cleverly.estimators._strata.absent_intermediate_cell`).  A call that reports
        both levels names the other level, when it passes, as a fit of its own.
        """
        if (
            not data.has_intermediate
            or data.treatment_kind == "vector"
            or data.is_continuous_treatment
        ):
            # No level fit admits a treatment without arms; its own refusal names it.
            return
        arms = self._intermediate_arms_read(data, estimands)
        regimes = set(estimands) <= {"ey_regime", "ate_regime"}

        def remedy_for(other: float | None) -> Any:
            def remedy(arm: float, code: int | None) -> str:
                tail = (
                    "collect rows in the empty cell"
                    if code is None
                    else "drop or merge the stratum, or collect rows in the empty cell"
                )
                if code is None and regimes:
                    tail += f", or declare a regime that does not assign {data.arm_label(arm)}"
                if other is None:
                    return tail[0].upper() + tail[1:] + "."
                return (
                    "Estimate the other level alone, with the study estimand at "
                    f"intermediate={_level_repr(data.intermediate_levels[round(other)])} or "
                    "TMLE.refit(data, intermediate_value="
                    f"{other:g}); or {tail}."
                )

            return remedy

        for level in levels:
            others = [
                other
                for other in (0.0, 1.0)
                if len(levels) > 1
                and other != level
                and absent_intermediate_cell(data, other, arms, remedy=remedy_for(None)) is None
            ]
            error = absent_intermediate_cell(
                data, level, arms, remedy=remedy_for(others[0] if others else None)
            )
            if error is not None:
                raise error

    def _shares_nuisances_across_levels(self) -> bool:
        """Whether the two controlled direct effects can share one set of nuisance fits.

        True for the base estimator, where the nuisances are level-independent by
        construction.  A variant that chooses *which* nuisance to hand to the targeting
        step -- :class:`~cleverly.CTMLE`, whose propensity selection is scored against a
        level-specific targeted loss -- must opt out and refit per level.
        """
        return type(self)._nuisances is TMLE._nuisances

    def _prepare_shared(
        self, data: CausalData, levels: Sequence[float], estimands: tuple[str, ...]
    ) -> tuple[OutcomeScaler, tuple[tuple[Folds, NuisanceEstimates, int], ...]]:
        """Fit the level-independent nuisances once, for every requested level.

        One ``(folds, nuisance, seed)`` triple per repeat: the levels share nuisances *within* a
        draw, which is what this method exists for, and the draws remain separate, which
        is what makes them repeats.  The scaler is a function of the outcome alone and so
        is shared across both.
        """
        scaler = self._scaler(data)
        realized = self._repeat_draws(
            data, estimands, force_treatment=True, warn_unweighted=True, levels=levels
        )
        if point_memory.take_outer_check():
            self._check_point_memory(data, estimands, realized, levels=len(levels))
        draws = []
        for folds, seed in realized:
            with keeping_draw(folds, self) as kept:
                nuisance = self._fit_nuisances(
                    data, folds, scaler, levels[0], tuple(levels[1:]), seed=seed
                )
            if kept is not None:
                nuisance = replace(nuisance, fitted_learners=kept.learners)
            draws.append((folds, nuisance, seed))
        return scaler, tuple(draws)

    @fits_a_copy
    @carries_threads
    @nested
    def refit(
        self,
        data: CausalData,
        *,
        intermediate_value: float | None = None,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int] | None = None,
    ) -> TMLEResult:
        """Run the whole fit again -- nuisances included -- on already-prepared data.

        This is the expensive counterpart to :meth:`retarget`, and the distinction
        matters.  ``retarget`` re-solves the fluctuation against cached nuisance
        estimates, so it needs nothing but arrays and is what every truncation sweep
        and every bootstrap replicate uses.  ``refit`` re-learns the nuisances, which
        is unavoidable when the *data* changed: the negative-control refutations
        (:mod:`cleverly.validation.refute`) replace the treatment or the outcome, and
        the omitted-variable analysis drops a covariate from the adjustment set.

        Pass ``intermediate_value`` when the data carries an intermediate variable, so
        the refit targets the same controlled direct effect as the original.

        ``random_state`` runs the refit under a seed of the caller's choosing, on the
        package convention that ``None`` means this estimator's own.  A refit re-learns
        the nuisances, so an estimator carrying no seed redraws its folds every time and
        gives a different answer to the same question.  A caller that has to repeat a
        refit -- :mod:`cleverly.validation.refute` reports the seed it used, so that a
        reader can -- supplies one here.  The estimator is not modified: the seed applies
        to a copy, and this instance keeps the ``random_state`` it was built with.

        A supplied :class:`~cleverly.SplitPlan` reaches the refit *unbound* from the rows
        it was realised on, and the copy is what makes that local too.  The binding exists
        to catch a plan reused on other rows, where a label silently points at another
        unit.  Every refit in this package is the same rows with a column replaced,
        perturbed, dropped or added -- which is the exact condition
        :meth:`~cleverly.SplitPlan.validate` names as safe to reuse labels under -- so
        holding the fingerprint here would refuse the placebo and negative-control
        refutations for a change that moves no row.  What a refit cannot do is change the
        row *set*: the count check inside ``validate`` still refuses that, and
        :func:`~cleverly.validation.refute` refits the subsampling test on the original labels
        of the kept rows (``frozen_folds``) and refuses the bootstrap test up front.
        :meth:`~cleverly.SplitPlan.unbound` keeps the plan's generator record, so the
        refit accepts the plan and draws its labels again to check them.

        The refit first asks :meth:`_configured_for_refit` which estimator fits ``data``.
        This estimator answers itself.  A :class:`~cleverly.CTMLE` with an explicit
        ``ordering=`` places an added covariate after the declared ordering, a
        ``"discrete"`` :class:`~cleverly.CTMLE` appends it to every candidate, and a
        :class:`~cleverly.DRTMLE` drops an ``evaluation=`` companion that lacks a covariate
        of ``data``.  Either answer is a copy, so this instance is not modified.

        Parameters
        ----------
        data : CausalData
            The prepared data to fit, usually ``result.data`` with one column changed.
        intermediate_value : float or None
            The value of the intermediate variable the controlled direct effect fixes.
        random_state : int or None
            Seed of the refit.  ``None`` keeps this estimator's own.
        frozen_folds : sequence of Folds or None
            One realized outer split per repeat, for the rows of ``data``.  The refit uses
            these labels instead of drawing a split.  The data-subset refutation passes the
            original fit's labels of the drawn units, so the refit's fold noise is the
            original's and no split is redrawn.  ``None`` draws the split as usual.
        frozen_seeds : sequence of int or None
            One seed per repeat, replacing the seeds the plan would spawn from
            ``random_state``.  The noise-covariate refutation passes the seeds of the
            original repeats, so each repeat draws the original's folds and learner seeds.

        Returns
        -------
        TMLEResult
            The result of the whole fit on ``data``.
        """
        estimator = self._refit_estimator(
            data, random_state=random_state, frozen_folds=frozen_folds, frozen_seeds=frozen_seeds
        )
        return estimator._fit_single(data, intermediate_value=intermediate_value)

    @carries_threads
    def _planned_refit(
        self,
        data: CausalData,
        *,
        intermediate_value: float | None = None,
        random_state: int | None = None,
        frozen_folds: Sequence[Folds] | None = None,
        frozen_seeds: Sequence[int] | None = None,
        nominal: bool = False,
    ) -> PlannedFits:
        """The learner fits :meth:`refit` would make on the same arguments, counted unfitted.

        :func:`cleverly._planned_fits.refit_plan` reads it.  It configures the same copy as
        :meth:`refit` and previews its :meth:`_fit_single`, so a refit refusal raises here.
        With ``nominal``, every fit is counted at the learners' nominal counts with no
        constant-fold skip, as a bootstrap replicate is, so the counts bound a refit of any
        data drawn like ``data`` (:func:`cleverly.validation.planned_refits`).
        """
        estimator = self._refit_estimator(
            data, random_state=random_state, frozen_folds=frozen_folds, frozen_seeds=frozen_seeds
        )
        if nominal:
            return estimator._planned_nominal_single(data, intermediate_value=intermediate_value)
        return estimator._planned_fit_single(data, intermediate_value=intermediate_value)

    def _planned_nominal_single(
        self, data: CausalData, *, intermediate_value: float | None = None
    ) -> PlannedFits:
        """:meth:`_planned_fit_single` at nominal counts, as an upper bound."""
        engine = copy.copy(self)
        engine._defers_learned_tuners = True
        builder = PlanBuilder()
        state = engine._plan_fold_state()
        engine._plan_deferred(data, builder)
        estimands = engine._single_preflight(data, intermediate_value).estimands
        engine._plan_in_sample_tuners(data, builder)
        _, draws, config = engine._draw_preflight(
            data, estimands, intermediate_value=intermediate_value
        )
        engine._plan_multipliers(data, draws, builder)
        flags = engine._plan_flags(data, config.estimands)
        engine._plan_bootstrap(
            data,
            draws,
            flags,
            builder,
            config=config,
            level=intermediate_value,
            label="drawn-data refit",
            per_draw=1,
        )
        rule = engine.learned_rule
        if rule is not None and not isinstance(rule, FrozenLearnedRule) and rule.loss != "plug_in":
            # A refit that does not hold the rule learns it again on the drawn rows.
            for folds, seed in draws:
                engine._plan_rule(data, folds, seed, builder, "one draw", nominal=True)
        if engine.n_bootstrap:
            engine._plan_bootstrap(
                data, draws, flags, builder, config=config, level=intermediate_value
            )
        return builder.build(state, shape=point_shapes(data), threads=fit_threads(self))

    @carries_threads
    def _refit_estimator(
        self,
        data: CausalData,
        *,
        random_state: int | None,
        frozen_folds: Sequence[Folds] | None,
        frozen_seeds: Sequence[int] | None,
    ) -> TMLE:
        """The estimator :meth:`refit` fits: this one, or a configured copy."""
        estimator = self._configured_for_refit(data)._resolved(data)
        if frozen_folds is not None:
            if estimator is self:
                estimator = copy.copy(self)
            estimator._frozen_folds = tuple(frozen_folds)
            estimator._exempt_fold_floor |= isinstance(frozen_folds, _FitSplits)
        if frozen_seeds is not None:
            if estimator is self:
                estimator = copy.copy(self)
            if estimator._frozen_folds is None:
                refuse_repeated_seeds(tuple(frozen_seeds))
            estimator._frozen_seeds = tuple(frozen_seeds)
        plan = estimator.split_plan
        if plan is not None and plan.source_fingerprint is not None:
            if estimator is self:
                estimator = copy.copy(self)
            estimator.split_plan = plan.unbound()
        if random_state is not None and random_state != estimator.random_state:
            if estimator is self:
                estimator = copy.copy(self)
            estimator.random_state = random_state
        return estimator

    #: Why every fit of this class reads the density route only, as the result records it
    #: when ``ratio=None`` resolves; ``None`` where the default can be the classifier.
    _density_only_ratio: ClassVar[str | None] = None
    #: The rule that chose ``ratio`` on a resolved copy; a set ``ratio`` was requested.
    _resolved_reason: str = REQUESTED

    def ratio_route(self, data: CausalData) -> RatioRoute:
        """The route this estimator estimates a policy ratio by on ``data``, and why.

        ``ratio=None`` resolves to the classifier for a policy on a continuous or vector
        dose, and to the binned density otherwise, and in these cases even with such a
        dose: ``density_bins`` set, a treatment learner that declares ``bin_design``, a
        declared treatment mechanism, and an estimator that reads the density only.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        RatioRoute
            The route and the rule that chose it.
        """
        if self.ratio is not None and self._resolved_reason != REQUESTED:
            # A resolved copy, as a result records it: the rule that chose its route.
            return RatioRoute(str(self.ratio), self._resolved_reason)
        only = self._density_only_ratio
        if only is None and data.known_treatment is not None:
            only = "a declared treatment mechanism fixes the ratio's denominator"
        return resolve_ratio(
            self.ratio,
            policy_dose=bool(self.policies) and _has_no_arms(data),
            density_bins=self.density_bins,
            learner=self.treatment_learner,
            density_only=only,
        )

    def _resolved(self, data: CausalData) -> TMLE:
        """This estimator with its ``ratio`` resolved on ``data``.

        Itself when ``ratio`` is set or no policy reads it, else a copy, so this instance
        keeps ``ratio=None``.  The copy is the estimator the result records, so a refit of
        the result reads the same route.
        """
        if self.ratio is not None or not self.policies:
            return self
        route = self.ratio_route(data)
        resolved = copy.copy(self)
        resolved.ratio = route.route  # type: ignore[assignment]
        resolved._resolved_reason = route.reason
        return resolved

    def _warn_dose_clusters(self, data: CausalData) -> None:
        """Warn of isolated dose clusters when this resolved fit reads the classifier."""
        if self.ratio != "classifier" or not self.policies or not _has_no_arms(data):
            return
        if data.treatment_components is None:
            doses = {data.treatment_name: data.treatment}
        else:
            doses = {
                name: data.treatment_components[:, index]
                for index, (name, levels) in enumerate(
                    zip(data.component_names, data.component_levels, strict=True)
                )
                if not levels
            }
        if data.two_phase is not None:
            # Off phase two the dose is a fill value that no learner sees (X7).
            recorded = np.asarray(data.two_phase.phase_two, dtype=bool)
            doses = {name: np.asarray(values)[recorded] for name, values in doses.items()}
        warn_isolated_clusters(doses)

    def _route_record(self) -> RatioRoute | None:
        """The resolved route this estimator fits by, or ``None`` before resolution."""
        if self.ratio is None:
            return None
        return RatioRoute(str(self.ratio), self._resolved_reason)

    @property
    def _route(self) -> str:
        """The resolved ``ratio``; a fit reads it only after :meth:`_resolved`."""
        return "density" if self.ratio is None else str(self.ratio)

    def _resolved_route(self, data: CausalData) -> str:
        """The route this fit reads on ``data``: a default ``ratio=None`` read as it resolves."""
        if self.ratio is not None or not self.policies:
            return self._route
        return str(self.ratio_route(data).route)

    def _configured_for_refit(self, data: CausalData) -> TMLE:
        """The estimator a refit on ``data`` runs, which is this one.

        A subclass whose configuration names the covariates of the data it was fitted on
        overrides this, so that a refit that adds a covariate still has a configuration
        that covers it.  An override returns a copy and never modifies this instance.

        Parameters
        ----------
        data : CausalData
            The prepared data the refit fits.

        Returns
        -------
        TMLE
            This estimator.
        """
        return self

    def _prepare(
        self,
        data: Any,
        *,
        outcome: str | None,
        treatment: str | Sequence[str] | None,
        covariates: Sequence[str] | None,
        delta: str | None,
        weights: str | None,
        id: str | None,
        intermediate: str | None,
        strata: Sequence[str] | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        treatment_kind: TreatmentKind | None = None,
        treatment_delta: str | None = None,
        treatment_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        treatment_covariates: Sequence[str] | None = None,
        continuous_treatment: Sequence[str] = (),
        phase_two: str | None = None,
        phase_one: Sequence[str] = (),
        sampling_probability: str | None = None,
        certain: str | None = None,
        case_control: Any = None,
    ) -> CausalData:
        """Coerce whatever the caller passed into a validated :class:`CausalData`."""
        designed = phase_two is not None or case_control is not None
        if isinstance(data, CausalData) and (
            designed or tuple(phase_one) or sampling_probability or certain
        ):
            raise ValueError(
                "a sampling design cannot be combined with a CausalData input; declare it on "
                "PointTreatment, or pass the frame"
            )
        if designed or tuple(phase_one) or sampling_probability or certain:
            return self._prepare_design(
                data,
                outcome=outcome,
                treatment=treatment,
                covariates=covariates,
                delta=delta,
                weights=weights,
                id=id,
                intermediate=intermediate,
                strata=strata,
                weights_type=weights_type,
                weights_estimated=weights_estimated,
                treatment_kind=treatment_kind,
                treatment_delta=treatment_delta,
                treatment_probabilities=treatment_probabilities,
                mechanism_law=mechanism_law,
                treatment_covariates=treatment_covariates,
                continuous_treatment=continuous_treatment,
                phase_two=phase_two,
                phase_one=phase_one,
                sampling_probability=sampling_probability,
                certain=certain,
                case_control=case_control,
            )
        if isinstance(data, CausalData):
            if weights_type != "probability" or weights_estimated:
                raise ValueError(
                    "weights_type/weights_estimated cannot be combined with a CausalData "
                    "input; pass them to CausalData.from_frame or from_arrays, which is "
                    "where the weight column is read"
                )
            if any(
                value is not None
                for value in (
                    outcome,
                    treatment,
                    covariates,
                    delta,
                    weights,
                    id,
                    intermediate,
                    strata,
                    treatment_kind,
                    treatment_delta,
                )
            ) or tuple(continuous_treatment):
                raise ValueError(
                    "column names cannot be combined with a CausalData input; the roles are "
                    "already assigned"
                )
            if treatment_covariates is not None and treatment_probabilities is not None:
                raise known_and_restricted("treatment_covariates")
            if treatment_covariates is not None:
                data = data.with_treatment_covariates(treatment_covariates)
            if treatment_probabilities is not None:
                return data.with_known_mechanism(
                    treatment_probabilities, mechanism_law=mechanism_law
                )
            if mechanism_law is not None:
                raise ValueError(
                    "mechanism_law= at fit reads the treatment_probabilities= passed beside "
                    "it, and this call passes none. A declaration on the CausalData carries "
                    "its own mechanism_law."
                )
            return data
        if not is_dataframe(data):
            raise TypeError(
                "fit expects a pandas or polars DataFrame, or a CausalData. For numpy arrays "
                "use cleverly.tmle(Y, A, W, ...) or CausalData.from_arrays."
            )
        if outcome is None or treatment is None:
            raise ValueError("outcome= and treatment= are required when fitting from a dataframe")
        return CausalData.from_frame(
            data,
            outcome=outcome,
            treatment=treatment,
            covariates=covariates,
            delta=delta,
            weights=weights,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            id=id,
            intermediate=intermediate,
            strata=strata,
            family=self.family,
            treatment_kind=(
                # A vector reads its kind from continuous_treatment=, and refuses this one.
                treatment_kind
                if treatment_kind is not None or not isinstance(treatment, str)
                else _default_treatment_kind(self.policies)
            ),
            treatment_delta=treatment_delta,
            treatment_probabilities=treatment_probabilities,
            mechanism_law=mechanism_law,
            treatment_covariates=treatment_covariates,
            continuous_treatment=continuous_treatment,
        )

    def _prepare_design(
        self,
        data: Any,
        *,
        phase_two: str | None,
        phase_one: Sequence[str],
        sampling_probability: str | None,
        certain: str | None,
        case_control: Any,
        **roles: Any,
    ) -> CausalData:
        """:meth:`_prepare` of a frame that declares a two-phase or case-control design."""
        from . import two_phase

        if not is_dataframe(data):
            raise TypeError("a sampling design is declared on a pandas or polars DataFrame")
        outcome, treatment = roles["outcome"], roles["treatment"]
        if outcome is None or treatment is None:
            raise ValueError("outcome= and treatment= are required when fitting from a dataframe")
        treatments = [treatment] if isinstance(treatment, str) else list(treatment)
        design_columns = {
            name for name in (phase_two, sampling_probability, certain) if name is not None
        }
        if case_control is not None and isinstance(case_control, two_phase.CaseControl):
            design_columns |= set(case_control.columns)
        covariates = roles["covariates"]
        if covariates is None:
            claimed = {
                outcome,
                *treatments,
                *(
                    roles[key]
                    for key in ("delta", "weights", "id", "intermediate", "treatment_delta")
                    if roles[key] is not None
                ),
                *design_columns,
            }
            probabilities = roles["treatment_probabilities"]
            if isinstance(probabilities, Mapping):
                claimed |= {value for value in probabilities.values() if isinstance(value, str)}
            covariates = [name for name in as_frame(data).columns if name not in claimed]
        covariates = list(covariates)
        two_phase.check_design_declaration(
            phase_two=phase_two,
            phase_one=phase_one,
            sampling_probability=sampling_probability,
            certain=certain,
            case_control=case_control,
            cluster=roles["id"],
            delta=roles["delta"],
            treatment_delta=roles["treatment_delta"],
            weights=roles["weights"],
            mechanism_law=roles["mechanism_law"],
            roles=(outcome, *treatments, *covariates),
        )
        if roles["strata"] or roles["intermediate"] is not None:
            raise CapabilityError.from_refusal(two_phase.OPTION_REFUSAL)

        def build(frame: Any, cluster: str | None = None) -> CausalData:
            return self._prepare(frame, **{**roles, "covariates": covariates, "id": cluster})

        if case_control is not None:
            return two_phase.prepare_case_control(data, design=case_control, build=build)
        assert phase_two is not None
        weights = roles["weights"]
        return two_phase.prepare_two_phase(
            data,
            outcome=outcome,
            treatment=treatments,
            roles=[outcome, *treatments, *covariates, *([weights] if weights else [])],
            weights=weights,
            phase_two=phase_two,
            phase_one=phase_one,
            sampling_probability=sampling_probability,
            certain=certain,
            build=build,
        )

    def _would_build_band(self, data: CausalData, estimands: Sequence[str]) -> bool:
        """Whether a fit of ``estimands`` on ``data`` could build a simultaneous band.

        The repeated-fit band refusal of :meth:`_preflight_fit_configuration` reads it, so a
        fit that supplies no inference is not refused before any learner for a band it never
        builds.  Every TMLE fit may build one.  The construction site in :meth:`_fit_single`
        refuses again once the reported estimates are known.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved names the fit reports.

        Returns
        -------
        bool
            ``True`` on this class.
        """
        del data, estimands
        return True

    def _preflight_fit_configuration(self, data: CausalData) -> Preflight:
        """Resolve targets and run every configuration guard before fitting learners.

        Both fit and replayability use this path, including subclass estimand checks.
        The returned targets include any exclusions for ``estimands="all"``. The returned
        conditions are the group-A rules the fit meets, each of which labels the fit
        experimental (see :class:`~cleverly._support.Preflight`).
        Scaler, propensity-bound, and reference checks need no generated folds and run
        here too. The validation of realised folds stays in :meth:`_repeat_draws`.

        A learned-rule fit runs
        :func:`~cleverly.interventions.learned.refuse_learned_rule_composition` first, before
        :meth:`_check_policies`.  That check would answer a continuous treatment by suggesting
        ``policies=``, which a learned-rule fit refuses.

        A declared missing treatment meets
        :func:`~cleverly.estimators.composite.missing_treatment_refusal` before both, which
        is the one gate for it.  The default and ``"all"`` target lists then drop the
        targets that the composite construction cannot identify, as they drop
        ``par`` and ``paf`` beside ``delta=``.

        Data that declares a known treatment mechanism meets
        :meth:`_refuse_known_compositions` first, and the bound check of
        :meth:`_refuse_moved_known_values` once the targets are resolved.
        """
        route = self._refit_route()
        if route == "refit" and data.replicates is None:
            # The refit route reads a replicate design; without one the setting would be idle.
            raise CapabilityError.from_refusal(REFIT_WITHOUT_REPLICATES_REFUSAL)
        for jackknife_refusal in (
            self._replicate_configuration_refusal(replicates=True)
            if data.replicates is not None
            else None,
            self._jackknife_configuration_refusal(route),
            self._jackknife_data_refusal(data, route),
            self._replicate_data_refusal(data),
        ):
            if jackknife_refusal is not None:
                raise CapabilityError.from_refusal(jackknife_refusal)
        self._refuse_vector_compositions(data)
        self._refuse_known_compositions(data)
        self._refuse_mismatched_arm_columns(data)
        refuse_classifier_outcome(self.outcome_learner, data.family)
        if self.outcome_by_arm:
            _refuse_by_arm_dose(data)
        if data.has_missing_treatment:
            named = None if self.estimands is None or self.estimands == "all" else self.estimands
            refusal = missing_treatment_refusal(
                self,
                data,
                None
                if named is None
                else resolve_estimands(named, data.family, data.n_arms, axis=self._axis),
            )
            if refusal is not None:
                raise refusal
        if self.learned_rule is not None:
            refuse_learned_rule_composition(data, self)
        self._check_policies(data)
        self._check_incremental(data)
        resolved = self._resolve_estimands_for_data(data)
        estimands = resolved.estimands
        if data.has_missing_treatment:
            estimands = tuple(name for name in estimands if name not in unidentified_targets())
        if data.has_strata and self.targeting_scheme == "fold":
            raise CapabilityError(
                "baseline strata are not combined with targeting_scheme='fold': each stratum "
                "would need its own fold-local update on its validation rows, and that "
                "composition is not implemented.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="Use the default pooled targeting scheme.",
                roadmap="X61",
            )
        if self.cv_evaluation:
            # The nonlinear aggregates have no fold-evaluated construction with or without
            # strata (X61), so they meet that refusal before the stratified one (X28).
            unsupported = [
                name
                for name in estimands
                if parameter_stem(name) in {"rr", "or", "msm"} | _PROJECTION_STEMS
            ]
            if unsupported:
                raise CapabilityError(
                    "cv_evaluation=True does not yet support "
                    f"{unsupported}: averaging a nonlinear parameter over folds changes "
                    "its gradient fold by fold, so the ordinary mean/MSM fluctuation no "
                    "longer solves that cross-validated score.",
                    reason=RefusalReason.IMPLEMENTATION_GAP,
                    alternative=(
                        "The stacked-validation report (cv_evaluation=False) remains "
                        "supported. Request linear levels/contrasts or ATT/ATC for "
                        "fold-wise evaluation."
                    ),
                    roadmap="X61",
                )
            refusal = fold_evaluated_strata_refusal(data, estimands)
            if refusal is not None:
                raise refusal
        if (
            self.repeats > 1
            and self.simultaneous is True
            and self.learned_rule is None
            and self.effect_modification is None
            and _reports_several_estimates(data, estimands)
            and self._would_build_band(data, estimands)
        ):
            # An explicit ``simultaneous=True`` asks for a band that no repeated fit of the
            # median rule defines.  A band needs two estimates, and one target can expand
            # into several (``ey`` over the arms, a multi-arm contrast, baseline strata), so
            # the count is read from the expansion, not from ``len(estimands)``, and the
            # refusal comes here, before any learner (X150-F3).  The construction site
            # refuses again for an expansion this count does not foresee.  The default
            # ``None`` asks for a band only where the fit defines one, so a repeated fit
            # skips it there and ``summary()`` says why.  A learned-rule fit reports the
            # mean over splits, and a projection fit takes the repeated band of
            # ``median_bands``, so both are exempt here as they are there.  The count does
            # not read the reasons a band is skipped (a t reference, a selector status), so
            # an explicit request refuses even where the default would have skipped the
            # band: asking for a band a repeated fit cannot give is refused either way.
            refuse_after_repeats(
                self.repeats,
                operation="simultaneous=True",
                text=_REPEATED_BANDS_TEXT,
                reason=RefusalReason.INFERENCE_GAP,
                alternative=_REPEATED_BANDS_ALTERNATIVE,
            )
        population_intervention = POPULATION_INTERVENTION_TARGETS.intersection(estimands)
        # ``estimands="all"`` drops ``ey_obs``, ``par`` and ``paf`` beside either
        # declaration. With missing outcomes a joint natural-course fit is a named
        # request: it adds a second fluctuation, so an ``all`` fit keeps the arm-only
        # fluctuation set and its estimates bit for bit. Beside ``intermediate=`` the
        # composition has no identified parameter, and an explicit list refuses below.
        droppable = population_intervention | ({NATURAL_COURSE_TARGET} & set(estimands))
        if (
            droppable
            and self.estimands == "all"
            and (data.has_missing_outcome or data.has_intermediate)
        ):
            estimands = tuple(name for name in estimands if name not in droppable)
            population_intervention = frozenset()
        # The natural-course contract refuses ``intermediate=`` with missing outcomes, but
        # it returns early on a complete outcome. Without this check a complete-outcome
        # fit runs, publishes the plain empirical mean of Y once per level of Z, and
        # labels each copy a controlled direct effect -- a different estimand reported
        # under a name it did not earn.
        beside_intermediate = population_intervention | ({NATURAL_COURSE_TARGET} & set(estimands))
        if beside_intermediate and data.has_intermediate:
            raise CapabilityError(
                f"{sorted(beside_intermediate)} do not yet support intermediate=: "
                "combining the natural course with a controlled mediator intervention "
                "defines the mean E[Qbar(A, z, W)], which is not implemented.",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative=(
                    "Fit the natural-course targets in a fit that declares no intermediate=."
                ),
                roadmap="X60",
            )

        # These checks also run in `_scaler` and `_config` before any nuisance learner.
        # Read the same methods here so copied settings reach the replay slot.
        self._scaler(data)
        resolve_g_bounds(self.g_bounds, self._bounds_n(data), for_att=False)
        resolve_g_bounds(self.g_bounds, self._bounds_n(data), for_att=True)
        if (
            isinstance(self.g_bounds, str)
            and data.is_weighted
            and any(group not in CONDITIONAL_GROUPS for group in self._groups(estimands, data))
            and auto_g_bounds_saturated(self._bounds_n(data))
        ):
            # The automatic bound is resolved at the Kish effective size; when a few
            # dominant weights shrink it to about 15 the bound reaches one half, every
            # propensity is truncated to 0.5 and the treatment mechanism is discarded
            # (X150-F2).  The ATT and ATC use a fixed bound, so a fit of those alone
            # never saturates.  This catches exact saturation of the whole-sample bound
            # only: a bound just short of one half, or a collaborative fit resolving
            # ``auto`` at a selection fold's smaller effective size, still runs.
            raise DataError(
                "g_bounds='auto' at this fit's effective sample size of "
                f"{self._bounds_n(data):.3g} (from {data.n} rows and their sampling weights) "
                "truncates every propensity to 0.5, which discards the treatment mechanism.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative=(
                    "Trim or check the dominant weights, or pass an explicit g_bounds= pair."
                ),
            )
        self._refuse_moved_known_values(data, estimands)
        self._refuse_known_score(data, estimands)
        reference = self._reference_arm(data)
        if self.cv_evaluation and data.cluster is not None:
            first_refusal = None
            if self.estimands == "all":
                # An ``all`` request drops what this fit cannot report, as it drops
                # ``ey_obs``, ``par`` and ``paf`` above; a default or explicit request refuses.
                kept = []
                for name in estimands:
                    if parameter_stem(name) in {"att", "atc"}:
                        error = fold_evaluated_cluster_refusal(data, self, (name,), reference)
                        if error is not None:
                            first_refusal = first_refusal or error
                            continue
                    kept.append(name)
                estimands = tuple(kept)
            refusal = fold_evaluated_cluster_refusal(data, self, estimands, reference)
            if refusal is not None:
                raise refusal
            if (
                first_refusal is not None
                and self._conditional_form() == "known_score"
                and not any(parameter_stem(name) in {"att", "atc"} for name in estimands)
            ):
                raise first_refusal
        _check_point_names(self, data, estimands, reference)
        self._check_arm_weights(data, estimands)
        return Preflight(estimands, resolved.conditions)

    def _refuse_vector_compositions(self, data: CausalData) -> None:
        """Refuse a fit of a vector treatment with a dose that has no estimand, by its reason.

        Such a treatment has no arms, so its parameters are the policy means and contrasts
        of ``TMLE(policies=[JointPolicy(...)])``, on either ratio route, with the
        missingness, intermediate and stratum compositions a dose takes.  Every other
        request meets the reason a continuous dose meets, before any learner.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Raises
        ------
        CapabilityError
            For ``CTMLE`` and ``DRTMLE``, which a continuous dose refuses; for ``msm=``; for
            a policy declared on the vector as a whole; and for an estimand that is not a
            policy mean or contrast.
        DataError
            For a fit with no ``policies=``, or one that asks for an arm-indexed axis
            (``interventions=``, ``incremental=``, a learned rule).
        """
        if data.treatment_kind != "vector":
            return
        name = data.treatment_name
        if self._assessment_method == "collaborative_tmle":
            from .ctmle import vector_discrete_treatment_refusal

            raise CapabilityError.from_refusal(vector_discrete_treatment_refusal(name))
        if self._assessment_method == "drtmle":
            from .drtmle import drtmle_axis_refusal
            from .reduced import refuse_unsupported

            for keyword in ("interventions", "policies", "incremental", "msm"):
                if getattr(self, keyword, None):
                    raise CapabilityError.from_refusal(drtmle_axis_refusal(keyword))
            refuse_unsupported("continuous")
        if self.msm is not None:
            raise CapabilityError.from_refusal(vector_msm_refusal(name))
        if (
            not self.policies
            or self.interventions
            or self.incremental
            or self.learned_rule is not None
        ):
            raise DataError.from_refusal(vector_route_refusal(name))
        for policy in self.policies:
            if not isinstance(policy, JointPolicy):
                raise CapabilityError.from_refusal(whole_vector_refusal(policy, name))
        requested = (
            ()
            if self.estimands is None or self.estimands == "all"
            else (self.estimands,)
            if isinstance(self.estimands, str)
            else tuple(self.estimands)
        )
        other = [estimand for estimand in requested if estimand not in VECTOR_ESTIMANDS]
        if other:
            raise CapabilityError(
                f"treatment {name!r} is a vector with a continuous component, and estimands= "
                f"asks for {other}. A policy fit reports {sorted(VECTOR_ESTIMANDS)}, the "
                "policy means and their contrasts; every other registered estimand names an "
                "arm, and this treatment has none.",
                reason=RefusalReason.INVALID_DECLARATION,
            )

    def _refuse_known_compositions(self, data: CausalData) -> None:
        """Refuse a composition that a declared known mechanism does not support.

        Each refusal reads the configuration and the data, before any learner.  A declared
        missing treatment is refused by
        :func:`~cleverly.estimators.composite.missing_treatment_refusal`, which the
        preflight asks next, so that one gate keeps every missing-treatment sentence.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Raises
        ------
        DataError
            For a declaration beside non-constant weights that names no
            ``mechanism_law``, which a container built by hand can carry.
        CapabilityError
            For ``CTMLE``, and for ``policies=`` with ``ratio="classifier"``, which
            learns the ratio the declaration fixes.  Both stay refused under either
            ``mechanism_law``.
        MethodConfigurationError
            For ``screen_treatment=True``, which conflicts with the declaration, and under
            ``mechanism_law="sample"`` beside weights for a treatment learner whose fit
            takes no ``sample_weight``, since the tilt classifier is defined by its weights.
        """
        if data.known_treatment is None:
            return
        refuse_ambiguous_weighted_declaration(data.known_treatment, data.weights)
        if self._assessment_method == "collaborative_tmle":
            raise CapabilityError.from_refusal(KNOWN_CTMLE_REFUSAL)
        if self.policies and self.ratio == "classifier":
            raise CapabilityError.from_refusal(KNOWN_POLICY_CLASSIFIER_REFUSAL)
        if self.screen_treatment:
            raise MethodConfigurationError.from_refusal(KNOWN_SCREEN_REFUSAL)
        if not divides_by_declaration(data):
            member = _unweighted_member(
                self._resolve_learner(self.treatment_learner, task="classification")
            )
            if member is not None:
                raise MethodConfigurationError.from_refusal(unweighted_tilt_refusal(member))

    def _refuse_known_score(self, data: CausalData, estimands: Sequence[str]) -> None:
        """Refuse ``conditional_form="known_score"`` where it has no derivation or no effect.

        The known-score plug-in weights by the declared mechanism, so a fit that estimates the
        mechanism has no interval for it; and a fit that reports neither the ATT nor the ATC
        would record an option that changed nothing.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.

        Raises
        ------
        CapabilityError
            Without a declared treatment mechanism the fit divides by: none, or one read in
            the sample beside weights that tilt the law.
        MethodConfigurationError
            When neither ``att`` nor ``atc`` is requested.
        """
        if self._conditional_form() != "known_score":
            return
        # A declaration read in the sample beside tilting weights is not the weighted law's
        # mechanism: the fit estimates that mechanism, so the form has no interval (Fix-16).
        if not divides_by_declaration(data):
            raise CapabilityError.from_refusal(KNOWN_SCORE_ESTIMATED_REFUSAL)
        if not any(parameter_stem(name) in ("att", "atc") for name in estimands):
            raise MethodConfigurationError.from_refusal(KNOWN_SCORE_NO_TARGET_REFUSAL)

    def _refuse_moved_known_values(self, data: CausalData, estimands: Sequence[str]) -> None:
        """Refuse a bound pair that would move a declared known treatment probability.

        Truncating a known design mechanism moves the estimate with no variance reason, so
        the fit checks every bound pair it uses: the ATE-family pair, and the ATT/ATC pair
        when ``att`` or ``atc`` is requested.  An incremental target reads the mechanism
        untruncated, and the natural-course mean reads none, so neither adds a pair.  The
        rule that decides which values move is :meth:`Propensity.truncate
        <cleverly.estimators._nuisance.Propensity.truncate>`, the one the targeting step
        applies.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.

        Raises
        ------
        CapabilityError
            If a bound pair would move a known value.
        """
        known = data.known_treatment
        if known is None or not divides_by_declaration(data):
            # Under mechanism_law="sample" beside weights the fit divides by an estimate,
            # which the bounds truncate as any estimated mechanism.
            return
        mean = resolve_g_bounds(self.g_bounds, self._bounds_n(data), for_att=False)
        conditional = resolve_g_bounds(self.g_bounds, self._bounds_n(data), for_att=True)
        pairs: list[tuple[float, float]] = []
        for group in self._groups(estimands):
            if group in ("ipsi", "natural_course"):
                continue
            pair = g_bounds_for(group, mean, conditional)
            if pair not in pairs:
                pairs.append(pair)
        mechanism = KnownPropensity(np.asarray(known.values, dtype=float), data.arm_codes)
        for pair in pairs:
            moved = mechanism.truncate(pair).units
            if np.any(moved):
                raise CapabilityError.from_refusal(
                    moved_known_values_refusal(int(np.count_nonzero(moved)), pair, known.values)
                )

    def _fit_single(
        self,
        data: CausalData,
        *,
        intermediate_value: float | None,
        shared: (
            tuple[OutcomeScaler, tuple[tuple[Folds, NuisanceEstimates, int], ...]] | None
        ) = None,
    ) -> TMLEResult:
        """Fit for one value of the intermediate (or for no intermediate at all).

        ``shared`` supplies nuisance fits already computed for every level of the
        intermediate; only the targeting step then runs per level.

        With ``repeats=R`` the whole construction below -- split, nuisances, targeting --
        runs ``R`` times and the reports are combined by their median, or by their mean on a
        learned-rule fit (:meth:`_combine_repeats`). The loop sits here, around
        :meth:`_nuisances` rather than inside it, which is what makes it free for the
        variants: :class:`~cleverly.CTMLE` overrides that method alone, so its propensity
        selection is repeated per draw without ``estimators/ctmle.py`` knowing repeats
        exist. Bootstrap inference repeats the same complete procedure. A simultaneous band
        is refused, because its multiplier draws would use the retained central-draw curve
        rather than the split-adjusted median estimator. The refusal needs two or more
        estimates, which is what a band needs. A repeated fit that reports one estimate
        builds no band, so it is allowed.
        """
        # Taken first, so a sampling design's passes and every nested fit find it taken.
        check_memory = point_memory.take_outer_check()
        preflight = self._single_preflight(data, intermediate_value)
        if not self._design_pass and (data.two_phase is not None or data.case_control is not None):
            # The sampling designs run their passes through this method on a flagged copy
            # (:mod:`cleverly.estimators.two_phase`), so every fit, refit and refuter that
            # reaches here goes through the design.
            from .two_phase import fit_case_control, fit_two_phase

            if data.two_phase is not None:
                return fit_two_phase(self, data)
            return fit_case_control(self, data)
        estimands = preflight.estimands
        classification = classify_point_fit(
            self, data, estimands, source="TMLE._fit_single", conditions=preflight.conditions
        )

        extra: dict[str, Any] = {}
        handles: list[DrawHandle | None] = []
        if shared is not None:
            scaler, pooled = shared
            fold_draws = [folds for folds, _, _ in pooled]
            draw_seeds = [seed for _, _, seed in pooled]
            nuisances = [
                nuisance.at_level(cast("float", intermediate_value)) for _, nuisance, _ in pooled
            ]
            config = self._config(data, estimands, scaler, fold_draws[0])
        else:
            scaler, draws, config = self._draw_preflight(
                data, estimands, warn_unweighted=True, intermediate_value=intermediate_value
            )
            if check_memory:
                # The last step before the first learner, after every refusal and the draw.
                self._check_point_memory(data, estimands, draws)
            fold_draws = [folds for folds, _ in draws]
            draw_seeds = [seed for _, seed in draws]
            nuisances = []
            for index, (folds, seed) in enumerate(draws):
                with keeping_draw(folds, self) as kept:
                    handles.append(kept)
                    nuisance, draw_extra = self._nuisances(
                        data, folds, scaler, config, intermediate_value, seed=seed
                    )
                if kept is not None:
                    nuisance = replace(nuisance, fitted_learners=kept.learners)
                nuisances.append(nuisance)
                if index == 0:
                    extra = draw_extra

        if self.learned_rule is not None:
            nuisances = whole_pair_rules(nuisances)
        if _reads_no_bounded_probability(nuisances[0]):
            # A policy fit classified as bounded before its policies were built.
            classification = without_truncation(classification)
        # A fitted policy classified as declared before its fold maps were fitted.
        classification = resolved_policy_maps(classification, self, nuisances, estimands)
        classification = resolved_fold_covariance(classification, nuisances)
        # The construction this fit ran, which every reader of the result branches on.
        extra = {**extra, "missing_data": self._missing_data_route(data, estimands)}
        self._warn_on_positivity(
            data, nuisances[0], config, intermediate_value, estimands=estimands
        )
        self._warn_on_zero_arm_probability(data, nuisances)
        self._warn_on_estimated_weights(data)
        self._warn_on_in_sample_learned_rule(data)

        per_repeat: list[dict[str, ParameterEstimate]] = []
        repeats: list[RepeatFit] = []
        details: list[CVTargeting | None] = []
        for index, (nuisance, seed) in enumerate(zip(nuisances, draw_seeds, strict=True)):
            # ``_retarget_detailed`` applies ``_inference_status`` to what it returns, and to
            # both fold-level reports, so ``per_repeat``, ``median_estimates``,
            # ``result.repeats`` and ``result.cv_targeting`` all carry it.
            retarget = partial(
                self._retarget_detailed,
                data,
                nuisance,
                estimands=estimands,
                intermediate_value=intermediate_value,
                g_bounds=config.g_bounds,
                g_bounds_conditional=config.g_bounds_conditional,
                classification=classification,
                repeat=index if len(nuisances) > 1 else None,
            )
            # The record is read before the median, so each draw keeps its own status. A
            # targeting step that refits a nuisance (a reduced regression) files into the draw.
            with reopened(handles[index] if handles else None):
                estimates, fluctuations, detail, draw_record = self._targeted_draw(data, retarget)
            if data.replicates is not None and self.replicate_variance == "linearized":
                # Each split's estimates read the replicate variance, so the median over
                # splits reads each split's own (X2).
                estimates = replicate_estimates(
                    estimates,
                    data.replicates,
                    support_of=lambda name, status, df: support_for(
                        classification, status, df, estimand=name
                    ),
                    weights=np.asarray(data.weights, dtype=float),
                )
            per_repeat.append(estimates)
            repeats.append(
                RepeatFit(
                    nuisance=nuisance,
                    fluctuations=fluctuations,
                    psi={name: value.psi for name, value in estimates.items()},
                    seed=seed,
                    inference=draw_record,
                    estimates=dict(estimates),
                )
            )
            details.append(detail)

        estimates = self._combine_repeats(per_repeat)
        estimates, quadrature, condition = self._msm_quadrature_check(data, repeats[0], estimates)
        if quadrature is not None:
            extra = {**extra, "msm_quadrature": quadrature}
        if condition is not None and classification is not None:
            # A condition of the fit, so that every later rebuild of a label (the replicate
            # refit, the jackknife, the band, a retarget and the truncation curve, which read
            # ``config.support_conditions``) carries it.
            classification = replace(
                classification, conditions=(*classification.conditions, condition)
            )
        if data.replicates is not None and self.replicate_variance == "refit":
            estimates = self._replicate_refit(
                data,
                estimates,
                fold_draws[0],
                draw_seeds[0],
                intermediate_value=intermediate_value,
                classification=classification,
            )
        if self.cluster_variance == "jackknife":
            estimates = self._jackknife(
                data,
                estimates,
                fold_draws[0],
                draw_seeds[0],
                intermediate_value=intermediate_value,
                classification=classification,
            )
        cv_detail = self._cv_detail(details, cluster=data.cluster)
        if self.cv_evaluation and cv_detail is None:
            raise DataError(
                "cv_evaluation=True needs at least two realised validation folds, but "
                "the requested split collapsed to one. Use fewer-stratified data, or "
                "fit without fold-evaluated CV-TMLE."
            )
        if self.learned_rule is not None:
            # One record per split, built for either report. ``cv_detail.fold_estimates``
            # describes the first split only, so a fold-evaluated split's fold estimates are
            # read from its own detail; with baseline strata they are the share mixtures of
            # the fold's stratum plug-ins. A stacked split has no detail without fold
            # targeting, so its fold values are read from its targeted fit, and they are
            # descriptive. An in-sample fit (cross_fit=False) reads its one pseudo-fold the
            # same way, and that value is its estimate. The record describes the marginal value.
            # The value of the optimal rule (X11 (f)) is the same column under another name.
            stem = OPTIMAL_RULE_TARGET if optimal_rule_requested(self) else "ey_learned_rule"
            name = parameter_name(stem, arm=self.learned_rule.name)
            scheme = (
                "fold_evaluated"
                if self.cv_evaluation
                else "stacked"
                if self.cross_fit
                else "in_sample"
            )
            splits = []
            for nuisance, seed, detail, report, repeat in zip(
                nuisances, draw_seeds, details, per_repeat, repeats, strict=True
            ):
                if self.cv_evaluation:
                    assert detail is not None
                    fold_values: Sequence[float] = detail.fold_estimates[name]
                else:
                    fold_values = stacked_fold_estimates(
                        nuisance, repeat.fluctuations["regime"].targeted, data.weights
                    )
                splits.append(
                    learned_rule_split(
                        self.learned_rule,
                        nuisance,
                        fold_values,
                        seed=seed,
                        estimate=report[name].psi,
                        scheme=scheme,
                        weights=data.weights,
                    )
                )
            extra = {
                **extra,
                "learned_rule": learned_rule_record(
                    self.learned_rule,
                    splits,
                    data.treatment_levels,
                    estimand=stem,
                    intermediate_name=data.intermediate_name,
                    intermediate_level=intermediate_value,
                    intermediate_label=(
                        None
                        if intermediate_value is None or not data.has_intermediate
                        else data.intermediate_label(intermediate_value)
                    ),
                    weighted=data.is_weighted,
                    strata=data.strata_names,
                    known_regimes=[str(item.name) for item in self.interventions],
                    natural_course=(
                        None if self.natural_course is None else str(self.natural_course.name)
                    ),
                ),
            }
        columns, uncounted = model_columns(
            self, data, None if config.ratio_route is None else config.ratio_route.route
        )
        result = TMLEResult(
            estimates=estimates,
            _repeats=tuple(repeats),
            data=data,
            config=replace(config, fitted_columns=columns, uncounted_models=uncounted),
            estimator=self._kept_estimator(),
            fitted_method=self._assessment_method,
            solved_corrections=self._uses_corrections(data),
            provenance=provenance_record(
                data,
                fold_draws,
                random_state=self.random_state,
                run_id=self.run_id,
                learners=(self,),
            ),
            intermediate_value=intermediate_value,
            extra=extra if cv_detail is None else {**extra, "cv_tmle": cv_detail},
        )
        decision = nuisances[0].arm_decision
        if decision is not None and decision.notice:
            _warn(decision.notice, UserWarning, stacklevel=3)
        centring = replicate_centring_warning(result)
        if centring is not None:
            _warn(centring, UserWarning, stacklevel=3)
        # Before the band and the bootstrap, which read the classification (X150-F6).
        result, classification = score_verdict_support(result, classification)
        # After the support verdict, which restamps every support, and before the band, whose
        # members read the corrected variances (X151-F5).
        result = self._with_leverage(result, nuisances, classification, intermediate_value)

        result = self._with_simultaneous(result, result._repeats, classification)

        if self.n_bootstrap:
            bootstrap = run_bootstrap(
                data,
                lambda replicate: self._bootstrap_point_estimates(
                    replicate, intermediate_value, estimands
                ),
                n_replicates=self.n_bootstrap,
                _targets=tuple(result.estimates),
                resampling=self.bootstrap_resampling,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
            result = attach_bootstrap(
                result,
                bootstrap,
                diagnostic=self._bootstrap_diagnostic(data),
                classification=classification,
                experimental_reason=(
                    None
                    if classification is None or "in_sample" in classification.key.splitting
                    else CROSS_FITTED_BOOTSTRAP_REASON
                ),
            )

        if classification is not None:
            result = replace(
                result,
                config=replace(
                    result.config,
                    support_key=classification.key,
                    support_conditions=classification.conditions,
                ),
            )
        record_fit(classification, result, source="TMLE._fit_single")
        return result

    def _with_leverage(
        self,
        result: TMLEResult,
        nuisances: Sequence[NuisanceEstimates],
        classification: Classification | None,
        intermediate_value: float | None,
    ) -> TMLEResult:
        """``result`` with the arm leverage correction and the sparse-arm label (X151-F5).

        Each built-in arm estimand (an arm mean, a difference, ratio or odds ratio of arm means,
        an ATT, an ATC, a population attributable risk or fraction) takes the correction at its
        arms' counts over the draws (:mod:`cleverly.estimators._arm_leverage`). A deterministic
        regime's mean, and a contrast of regimes that share no row, take it on the rows that
        follow each regime. A contrast of regimes that share rows, a learned rule, a policy, an
        incremental tilt, a working model, an effect modifier, a missing treatment and an
        intermediate level take the sparse-arm label below the floor without a correction: the
        correction is not derived for them (X151-F5 0.2.12 plan, section 2.1). A continuous
        treatment has no arm and is left unchanged. The draws and the fold-level reports keep
        their uncorrected numbers, and none reads supported where the result does not
        (:func:`_carry_support`).
        """
        estimates = self._leveraged(
            result.estimates,
            result.data,
            result.config,
            nuisances,
            classification,
            intermediate_value,
            fluctuations=(
                [repeat.fluctuations for repeat in result._repeats]
                if len(result._repeats) == len(nuisances)
                else None
            ),
            draw_reports=[repeat.estimates for repeat in result._repeats],
        )
        return _carry_support(replace(result, estimates=estimates))

    def _leveraged(
        self,
        estimates: Mapping[str, ParameterEstimate],
        data: CausalData,
        config: TMLEConfig,
        nuisances: Sequence[NuisanceEstimates],
        classification: Classification | None,
        intermediate_value: float | None,
        fluctuations: Sequence[Mapping[str, Fluctuation]] | None = None,
        draw_reports: Sequence[Mapping[str, ParameterEstimate] | None] | None = None,
    ) -> dict[str, ParameterEstimate]:
        """``estimates`` under the correction at the bounds of ``config``.

        See :meth:`_with_leverage`. ``fluctuations`` holds each draw's fluctuations, one per
        target group; the counts then read the variance propensity the curves read
        (:func:`_stored_variance`), so a fit whose curve reads the raw one, such as a DR-TMLE,
        counts the raw one. Without them the counts
        calibrate the fitted mechanism at ``config``'s bounds. ``draw_reports`` holds each draw's
        own estimates, whose curves the correction of a clustered fit reads.
        """
        if data.treatment_kind != "discrete":
            # A density ratio has no arm and so no row count: exempt, and documented as out of
            # the correction's scope (X151-F5 0.2.12 plan, section 2.1). Few rows can still
            # decide a coefficient of a working model over the dose.
            return label_sparse_arms(
                estimates, estimates, math.inf, 0.0, classification, what="rows"
            )
        reference = self._reference_arm(data)
        draws: list[Mapping[str, Fluctuation] | None] = (
            [None] * len(nuisances) if fluctuations is None else list(fluctuations)
        )
        variances = self._draw_mechanisms(data, config, nuisances, draws)
        # A fit of one split reports its draw.
        reports = draw_reports if len(nuisances) > 1 else None
        if not self._composes(nuisances[0], intermediate_value):
            clusters = self._leverage_reference(data, estimates)
            if nuisances[0].regimes is None:
                counts = self._arm_draw_counts(data, config, nuisances, draws, variances)
                return with_arm_leverage(
                    estimates,
                    counts,
                    cross_fit=config.cross_fit,
                    classification=classification,
                    complete_design=(
                        len(draws) == 1
                        and draws[0] is not None
                        and (mean := draws[0].get("mean")) is not None
                        and mean.targeted is not None
                        and (
                            getattr(self, "strategy", None) != "derivative"
                            or (
                                nuisances[0].treatment_partner is not None
                                and nuisances[0].folds.n == data.n
                                and (
                                    not data.has_missing_outcome
                                    or nuisances[0].missingness is not None
                                )
                            )
                        )
                        and config.parameter_axis == "arm"
                        and config.reference_arm == reference
                        and config.alpha_sig == 0.05
                    ),
                    draws=reports,
                    reference=clusters,
                )
            regime = self._regime_draw_counts(data, config, nuisances, draws, variances)
            if all(item is not None for item in regime):
                return self._regime_leveraged(
                    estimates, regime, config, classification, reports, clusters
                )
        return self._composition_labelled(
            estimates, data, config, nuisances, variances, classification, intermediate_value
        )

    def _leverage_reference(
        self, data: CausalData, estimates: Mapping[str, ParameterEstimate]
    ) -> ClusterReference | None:
        """The clusters and each estimate's centring mass, as the variances of a report read them.

        ``None`` on independent rows. A jackknife variance and a fold-evaluated one leave the mass
        off the estimate, so it is read again from the data.
        """
        if data.cluster is None:
            return None
        codes = (
            {}
            if data.strata is None
            else {str(data.stratum_label(code)): code for code in range(data.n_strata)}
        )
        named = {name: _stratum_of(name, estimates, data) for name in estimates}
        return ClusterReference(
            data.cluster,
            weights=data.weights if data.is_weighted else None,
            strata=data.strata,
            stratum_of={name: codes[label] for name, label in named.items() if label is not None},
            centring_of=_conditional_centring(
                data, estimates, self._reference_arm(data), self._known_score(data, "att")
            ),
        )

    def _composes(self, nuisance: NuisanceEstimates, intermediate_value: float | None) -> bool:
        """Whether the fit's clever covariate is not an arm or a regime over a propensity."""
        return (
            self.learned_rule is not None
            or intermediate_value is not None
            or any(
                part is not None
                for part in (
                    nuisance.policies,
                    nuisance.incremental,
                    nuisance.msm,
                    nuisance.effect_modification,
                    nuisance.treatment_observation,
                )
            )
        )

    def _draw_mechanisms(
        self,
        data: CausalData,
        config: TMLEConfig,
        nuisances: Sequence[NuisanceEstimates],
        draws: Sequence[Mapping[str, Fluctuation] | None],
    ) -> list[VarianceMechanism | None]:
        """The variance propensity each draw's counts read (:meth:`_leveraged`)."""
        reference = self._reference_arm(data)
        return [
            self._count_mechanism(data, nuisance, config, reference)
            if draw is None
            else _stored_variance(draw)
            for nuisance, draw in zip(nuisances, draws, strict=True)
        ]

    def _arm_draw_counts(
        self,
        data: CausalData,
        config: TMLEConfig,
        nuisances: Sequence[NuisanceEstimates],
        draws: Sequence[Mapping[str, Fluctuation] | None],
        variances: Sequence[VarianceMechanism | None],
    ) -> list[dict[str, ArmCount] | None]:
        """:func:`arm_counts` of each draw."""
        reference = self._reference_arm(data)
        return [
            arm_counts(
                nuisance,
                data,
                config,
                reference,
                variance=variance,
                targeted=None if draw is None else _targeted_outcome(draw),
            )
            for nuisance, variance, draw in zip(nuisances, variances, draws, strict=True)
        ]

    @staticmethod
    def _regime_draw_counts(
        data: CausalData,
        config: TMLEConfig,
        nuisances: Sequence[NuisanceEstimates],
        draws: Sequence[Mapping[str, Fluctuation] | None],
        variances: Sequence[VarianceMechanism | None],
    ) -> list[tuple[dict[str, ArmCount], dict[str, float]] | None]:
        """:func:`regime_counts` of each draw."""
        return [
            regime_counts(
                nuisance,
                data,
                config,
                variance=variance,
                targeted=None if draw is None else _targeted_outcome(draw),
            )
            for nuisance, variance, draw in zip(nuisances, variances, draws, strict=True)
        ]

    def _correction_counts(self, result: TMLEResult) -> list[dict[str, ArmCount]] | None:
        """Each draw's counts of the estimates that take the correction, or ``None``.

        The route of :meth:`_leveraged`, read again from the stored nuisances and fluctuations.
        ``None`` for a fit whose estimates take a label alone (a composition, a continuous
        treatment) or whose draws expose no arm count.
        """
        data, config = result.data, result.config
        nuisances = [repeat.nuisance for repeat in result._repeats]
        if data.treatment_kind != "discrete" or self._composes(
            nuisances[0], result.intermediate_value
        ):
            return None
        draws = [repeat.fluctuations for repeat in result._repeats]
        variances = self._draw_mechanisms(data, config, nuisances, draws)
        if nuisances[0].regimes is None:
            arms = self._arm_draw_counts(data, config, nuisances, draws, variances)
            counts = [item for item in arms if item is not None]
        else:
            regimes = self._regime_draw_counts(data, config, nuisances, draws, variances)
            counts = [item[0] for item in regimes if item is not None]
        return counts if len(counts) == len(nuisances) else None

    @staticmethod
    def _regime_leveraged(
        estimates: Mapping[str, ParameterEstimate],
        regime: Sequence[tuple[dict[str, ArmCount], dict[str, float]] | None],
        config: TMLEConfig,
        classification: Classification | None,
        draws: Sequence[Mapping[str, ParameterEstimate] | None] | None = None,
        reference: ClusterReference | None = None,
    ) -> dict[str, ParameterEstimate]:
        """A deterministic regime fit's estimates, corrected or labelled (X151-F5 0.2.12).

        A regime mean, and a contrast of regimes no row follows both of, take the correction on
        the rows that follow each regime (:func:`regime_counts`). A contrast of regimes that
        share rows, and any other estimate of the fit, takes the sparse-arm label below the
        floor without a correction, at the smallest count of the regimes.
        """
        corrected = [item[0] for item in regime if item is not None]
        labelled = [item[1] for item in regime if item is not None]
        out = with_arm_leverage(
            estimates,
            corrected,
            cross_fit=config.cross_fit,
            classification=classification,
            draws=draws,
            reference=reference,
        )
        floor = sparse_arm_floor(config.cross_fit)
        smallest = min(
            [count.label_count for draw in corrected for count in draw.values()]
            + [count for draw in labelled for count in draw.values()]
        )
        for name in estimates:
            if all(name in draw for draw in corrected):
                continue
            shared = [draw[name] for draw in labelled if name in draw]
            out = label_sparse_arms(
                out,
                (name,),
                min(shared) if shared else smallest,
                floor,
                classification,
                what="rows that follow a regime it reads, weighted by w / g",
            )
        return out

    def _composition_labelled(
        self,
        estimates: Mapping[str, ParameterEstimate],
        data: CausalData,
        config: TMLEConfig,
        nuisances: Sequence[NuisanceEstimates],
        variances: Sequence[VarianceMechanism | None],
        classification: Classification | None,
        intermediate_value: float | None,
    ) -> dict[str, ParameterEstimate]:
        """A composition's estimates under the sparse-arm label, without an arm correction.

        Its clever covariate is not an arm indicator over a propensity (a learned rule, a
        policy, an incremental tilt, a working model, an effect modifier, a missing treatment,
        an intermediate level, a stochastic regime), so the arm-mean derivation does not apply.
        Every estimate takes :data:`~cleverly._inference_status.SPARSE_ARM_STATUS` where the
        smallest row count among the arms its clever covariate divides by is under the floor
        (:func:`composition_count`; X151-F5 0.2.12 plan, section 2.1). A stratum estimate
        divides by its stratum's rows, so its count reads those rows alone. On a cross-fitted
        fit the value of one deterministic regime, such as a learned rule, is counted on the rows
        that follow it, as one block, with the weights of the reported estimate
        (:meth:`_validation_weights`; :func:`_own_regime`). A learned rule's value
        carries :data:`~cleverly._support.RULE_SELECTION` when the rule gives at most
        :data:`ONE_SIDED_SHARE` of the rows a treatment other than its most common one, and
        :data:`~cleverly._support.RULE_ONE_TREATMENT` when it gives every row the same one. A
        coefficient of a working model or a projection takes the label on the count of the rows
        that decide it too (:func:`~cleverly.estimators._arm_leverage.label_sparse_arms`).
        """
        first = nuisances[0]
        rows: BoolArray | None = None
        what = "an arm its clever covariate divides by, weighted by w / g"
        followers = f"{COUNTED_RULE_ROWS}, weighted by w / g"
        if first.treatment_observation is not None:
            rows = data.treatment_recorded
            what = "rows with a recorded treatment in an arm, weighted by w / (g P(Delta_A = 1))"
        at_level = (
            intermediate_value is not None
            and data.intermediate is not None
            and first.intermediate_density(intermediate_value, config.missingness_bound) is not None
        )
        if at_level:
            level = np.asarray(data.intermediate, dtype=float) == float(
                cast("float", intermediate_value)
            )
            rows = level if rows is None else rows & level
            what = "rows in an arm at the intermediate level, weighted by w / (g P(Z = z))"
            followers = (
                f"{COUNTED_RULE_ROWS} at the intermediate level, weighted by w / (g P(Z = z))"
            )

        def divisor(nuisance: NuisanceEstimates) -> FloatArray | None:
            """The further probabilities one draw's own fits divide by."""
            extra: FloatArray | None = None
            if nuisance.treatment_observation is not None:
                extra = np.asarray(nuisance.treatment_observation, dtype=float)
            if at_level:
                density = nuisance.intermediate_density(
                    cast("float", intermediate_value), config.missingness_bound
                )
                assert density is not None
                extra = density if extra is None else extra[:, None] * density
            return extra

        divisors = [divisor(nuisance) for nuisance in nuisances]
        in_stratum: dict[str | None, list[str]] = {None: []}
        for name in estimates:
            in_stratum.setdefault(_stratum_of(name, estimates, data), []).append(name)
        out = dict(estimates)
        for stratum, scope in estimate_scopes(data):
            by_regime: dict[int | None, list[str]] = {}
            for name in in_stratum.get(stratum, []):
                own = _own_regime(name, stratum, first, cross_fit=config.cross_fit)
                by_regime.setdefault(own, []).append(name)
            for regime, names in by_regime.items():
                learned = [name for name in names if name.startswith(_LEARNED_VALUE_STEMS)]
                if learned and self.learned_rule is not None and self.learned_rule.loss == "ep":
                    from .._support import RATE_CONDITION_SENTENCE
                    from ..inference._readings import annotate

                    for name in learned:
                        out[name] = annotate(out[name], notes=(RATE_CONDITION_SENTENCE,))
                counts = []
                shares: list[float] = []
                for nuisance, variance, extra in zip(nuisances, variances, divisors, strict=True):
                    read = _regime_rows(nuisance, data, regime)
                    if rows is not None:
                        read = rows if read is None else rows & read
                    if stratum is not None:
                        read = scope if read is None else scope & read
                    reported = None if regime is None else self._validation_weights(data, nuisance)
                    count = composition_count(
                        nuisance,
                        data,
                        config,
                        variance=variance,
                        divisor=extra,
                        rows=read,
                        one_block=regime is not None,
                        weights=reported,
                    )
                    # An infinite count is an empty scope. A stratum with no row to read, or a
                    # regime no row follows, has no support, which must not pass for a large
                    # count.
                    empty = math.isinf(count) and (stratum is not None or regime is not None)
                    counts.append(0.0 if empty else count)
                    if regime is not None and learned:
                        base = data.weights if reported is None else reported
                        shares.append(_scarce_share(nuisance, regime, base, scope))
                # A draw without a count (nan) makes the count unreadable; min() would drop it.
                smallest = math.nan if any(math.isnan(c) for c in counts) else min(counts)
                counted = what if regime is None else followers
                out = label_sparse_arms(
                    out,
                    names,
                    smallest,
                    sparse_arm_floor(config.cross_fit),
                    classification,
                    what=counted if stratum is None else f"{counted}, on the rows of {stratum}",
                )
                # A learned rule that gives nearly every row one treatment: its variance is not
                # short, but the sample that learned such a rule can misstate its value
                # (docs/technical-reference/inference.md, "Arm leverage correction").
                if classification is not None and shares and min(shares) <= ONE_SIDED_SHARE + 1e-12:
                    text = RULE_SELECTION if max(shares) > 0.0 else RULE_ONE_TREATMENT
                    for name in learned:
                        from ..inference._readings import annotate

                        support = with_rule_condition(out[name].support, text)
                        out[name] = annotate(replace(out[name], support=support), notes=(text,))
        return out

    def _retarget_leverage(
        self,
        result: TMLEResult,
        estimates: Mapping[str, ParameterEstimate],
        *,
        g_bounds: tuple[float, float] | None = None,
        g_bounds_conditional: tuple[float, float] | None = None,
        nuisance_bound: float | None = None,
        fluctuations: Sequence[Mapping[str, Fluctuation]] | None = None,
        requested_stems: Sequence[str] | None = None,
        draw_reports: Sequence[Mapping[str, ParameterEstimate]] | None = None,
    ) -> dict[str, ParameterEstimate]:
        """Retargeted ``estimates`` of ``result`` under the fit's arm leverage correction.

        A sweep retargets every draw of ``result`` (:meth:`_retarget_draw`) and combines the draws
        as the fit does. This applies the correction and the sparse-arm label the fit applies
        (X151-F5) to the combined estimates, at the counts of every draw read at the bounds of
        the sweep, so a retarget at the fit's own bounds reproduces the reported estimate. An
        unset bound is the fit's. ``fluctuations``, each draw's retargeted fluctuations, give
        the counts the variance propensity the retargeted curves read (:meth:`_leveraged`), and
        ``draw_reports``, each draw's retargeted estimates, the curves of a clustered fit.
        """
        config = _retarget_config(
            result.config,
            g_bounds=g_bounds,
            g_bounds_conditional=g_bounds_conditional,
            nuisance_bound=nuisance_bound,
        )
        nuisances = [repeat.nuisance for repeat in result._repeats]
        stems = tuple(estimates)
        if (
            self._assessment_method == "collaborative_tmle"
            and getattr(self, "strategy", None) == "derivative"
        ):
            # Rendered names lose the native arm request. Never recover it from the
            # parent fit, which can have targeted a different set of parameters.
            stems = () if requested_stems is None else tuple(requested_stems)
        classification = self._retarget_classification(
            result.data,
            nuisances[0],
            stems,
            conditions=result.config.support_conditions,
            g_bounds=g_bounds,
            g_bounds_conditional=g_bounds_conditional,
            nuisance_bound=nuisance_bound,
        )
        return self._leveraged(
            estimates,
            result.data,
            config,
            nuisances,
            classification,
            result.intermediate_value,
            fluctuations=fluctuations,
            draw_reports=draw_reports,
        )

    def _msm_quadrature_check(
        self,
        data: CausalData,
        draw: RepeatFit,
        estimates: dict[str, ParameterEstimate],
    ) -> tuple[dict[str, ParameterEstimate], dict[str, Any] | None, Refusal | None]:
        """Compare a continuous MSM's coefficients on its rule and on the doubled rule.

        The doubled rule's nodes are arms of the fit with no weight in the projection, so
        they carry the targeted predictions of the same fluctuation
        (:meth:`cleverly.msm.MSMSet.evaluate`).  The largest coefficient change over its
        standard error, on the first draw, is the fit's ``quadrature_shift``.  Above
        :data:`~cleverly.msm.QUADRATURE_SHIFT_LIMIT` the fit warns and every coefficient
        carries a caution because the curve omits quadrature error.

        The record, ``result.extra["msm_quadrature"]``, holds the shift, the limit and the
        doubled rule's coefficient for every coefficient checked; ``None`` without a doubled
        rule.  Above the limit the check also returns a condition of the fit, which the
        caller adds to the classification so that every later label carries it; the returned
        estimates already carry its sentence.
        """
        msm = draw.nuisance.msm
        fluctuation = draw.fluctuations.get("msm")
        if msm is None or msm.fine_weights is None or fluctuation is None:
            return estimates, None, None
        targeted = fluctuation.targeted
        scaler = draw.nuisance.scaler
        predictions: Any
        if is_lazy(targeted.arms):
            # Read a row tile at a time, coarse nodes first (X142 9z Part B).
            lazy = cast("Any", targeted.arms)
            columns = np.asarray([lazy.codes.index(float(arm)) for arm in msm.arms])

            def predictions(rows: IntArray) -> FloatArray:
                return scaler.unscale_levels(lazy.tile(rows)[:, columns])

        else:
            predictions = scaler.unscale_levels(
                np.column_stack([targeted.arms[arm] for arm in msm.arms])
            )
        row_sets: list[tuple[str, IntArray]] = [("", np.arange(data.n, dtype=np.int64))]
        if data.has_strata:
            assert data.strata is not None
            for code in range(data.n_strata):
                row_sets.append(
                    (
                        f"[{data.stratum_label(code)}]",
                        np.flatnonzero(data.strata == code).astype(np.int64),
                    )
                )
        coarse, fine = quadrature_shift(
            msm, predictions, data.weights, [rows for _, rows in row_sets]
        )
        shift = 0.0
        doubled: dict[str, float] = {}
        for position, (suffix, _) in enumerate(row_sets):
            for j, term in enumerate(msm.terms):
                name = f"msm[{term}]{suffix}"
                estimate = estimates.get(name)
                if estimate is None:
                    continue
                doubled[name] = float(fine[position, j])
                if not estimate.plugin_std_error > 0.0:
                    continue
                change = abs(fine[position, j] - coarse[position, j]) / estimate.plugin_std_error
                shift = max(shift, float(change))
        record = {"shift": shift, "limit": QUADRATURE_SHIFT_LIMIT, "doubled_rule": doubled}
        if shift <= QUADRATURE_SHIFT_LIMIT:
            return estimates, record, None
        note = (
            f"doubling the continuous MSM's quadrature nodes moves a coefficient by {shift:.3f} "
            "standard errors, and the influence curve does not cover quadrature error; raise "
            "nodes_per_piece"
        )
        _warn(note, DataWarning, stacklevel=4)
        condition = Refusal(
            RefusalReason.INFERENCE_GAP,
            f"{note[0].upper()}{note[1:]}, so the interval is experimental.",
            alternative="Raise nodes_per_piece on the MSM until the shift is below the limit.",
        )

        def relabelled(estimate: ParameterEstimate) -> ParameterEstimate:
            from .._cautions import Caution, merge

            gap = Caution("not_solved", "not_solved", shift, QUADRATURE_SHIFT_LIMIT, "quadrature")
            return replace(
                estimate,
                cautions=merge((*estimate.cautions, gap)),
                support=experimental_for(estimate.support, condition.condition),
            )

        # Every estimate of a continuous MSM fit is a coefficient of the projection.
        return (
            {name: relabelled(estimate) for name, estimate in estimates.items()},
            record,
            condition,
        )

    def _with_simultaneous(
        self,
        result: TMLEResult,
        repeats: Sequence[RepeatFit],
        classification: Classification | None,
    ) -> TMLEResult:
        """``result`` with the simultaneous band over its estimates, when the fit builds one.

        :meth:`_fit_single` calls it on its report, and the sampling designs
        (:mod:`cleverly.estimators.two_phase`) call it again on their rebuilt curves, so the
        band reads the curves the result reports.
        """
        estimates = result.estimates
        data = result.data
        # A simultaneous band is a joint confidence statement, so a fit that supplies no inference
        # builds none.  Skipped rather than raised, because an unset ``simultaneous`` asks for a
        # band only where one is defined:
        # raising would stop every default-configured selector-path collaborative fit over an output
        # that the selector status refuses to report anyway.  The omission is not silent --
        # ``summary()`` prints the reason, and ``simultaneous_bands()`` called directly still
        # refuses, because that is an explicit request.
        # A band over an estimate with a Student t reference is skipped for the same
        # reason: no source gives a t-calibrated joint band, and ``summary()`` says so.
        # So is a band over the known-regime values and contrasts of a learned-rule fit
        # (X11 (c2)): no witness covers a band over a data-adaptive value and fixed regimes.
        # The learned-rule value's own stratified band still runs when those are not
        # reported.
        # An estimate whose parameter status withholds its interval stays out of the band,
        # which is then a joint statement over the others, and below two of them no band is
        # built. This is the rule of ``LTMLE._bands`` (docs/architecture-invariants.md, row
        # "a band"), and ``summary()`` names the estimates left out. Two statuses are the
        # exceptions (``band_member``, ``constant_arm_members``): a bounded estimate on or
        # outside its range stays a member, and an estimate with a constant arm cell skips
        # the whole band, because a band over the others would cover a family the data chose.
        banded = {name: estimate for name, estimate in estimates.items() if band_member(estimate)}
        if (
            self.simultaneous is not False
            and not constant_arm_members(estimates)
            and len(banded) > 1
            and supplies_inference(result.inference_status)
            and not bars_default_band(banded, self.band_reference)
            and not known_regime_estimates(banded)
            and not out_of_range(banded, self.band_scale)
            and not any(estimate.jackknife is not None for estimate in banded.values())
        ):
            # A learned-rule fit reports the mean over its splits, which is linear, so the
            # band reads the mean curves as it reads the curves of one split. A learned-rule
            # fit reaches here with several estimates only with baseline strata, because
            # the band of a known-regime value or contrast is skipped above.
            # A repeated projection fit takes the longitudinal engine's repeated band: each
            # draw's critical value from its own curves, their median around the median
            # estimates (``median_bands``, P1 plan 2.3).
            repeated_projection = self.effect_modification is not None and len(repeats) > 1
            if self.learned_rule is None and not repeated_projection:
                if self.simultaneous is None and self.repeats > 1:
                    # The default asks for a band only where one is defined; ``summary()``
                    # names the repeated fit as the reason there is none.
                    return result
                refuse_after_repeats(
                    self.repeats,
                    operation="simultaneous=True",
                    text=_REPEATED_BANDS_TEXT,
                    reason=RefusalReason.INFERENCE_GAP,
                    alternative=_REPEATED_BANDS_ALTERNATIVE,
                )
            band_options: dict[str, Any] = {
                "alpha": self.alpha_sig,
                "n_replicates": self.n_multiplier,
                "kind": self.multiplier_kind,
                "random_state": self.random_state,
                "cluster": data.cluster,
                "band_scale": self.band_scale,
                "band_reference": self.band_reference,
            }
            bands = (
                median_bands(
                    [repeat.estimates for repeat in repeats if repeat.estimates is not None],
                    banded,
                    **band_options,
                )
                if repeated_projection
                else simultaneous_bands(banded, **band_options)
            )
            result = replace(
                result,
                simultaneous=replace(
                    bands,
                    support=band_support(
                        classification,
                        result.inference_status,
                        (estimate.support for estimate in banded.values()),
                        options=(self.multiplier_kind, self.band_scale, self.band_reference),
                        draws=int(self.n_multiplier),
                        names=bands.bands.keys() if bands.bands.keys() == banded.keys() else None,
                        alpha=bands.alpha,
                        shape=band_shape(weighted=data.is_weighted, cluster=data.cluster),
                    ),
                ),
            )

        return result

    @carries_threads
    def _jackknife(
        self,
        data: CausalData,
        estimates: dict[str, ParameterEstimate],
        folds: Folds,
        seed: int,
        *,
        intermediate_value: float | None,
        classification: Any,
    ) -> dict[str, ParameterEstimate]:
        """The estimates with the delete-one-cluster jackknife variance.

        Refits the whole estimator once per positive-mass cluster with that cluster's rows
        removed, on the drawn split less those rows and under the same seed, so no split is
        redrawn. A refit that raises is recorded with its error, never ignored, and a
        :class:`~cleverly.exceptions.DataWarning` names the clusters whose refit failed.

        Parameters
        ----------
        data : CausalData
            The prepared data of the full fit.
        estimates : dict of str to ParameterEstimate
            The full fit's estimates.
        folds : Folds
            The full fit's split.
        seed : int
            The full fit's seed.
        intermediate_value : float or None
            The level of the intermediate the fit targets.
        classification : Classification or None
            The fit's support classification, read for an estimate a failed refit withholds.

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
        refitter = copy.copy(self)
        refitter.keep_learners = False
        refitter.cluster_variance = "influence_curve"
        refitter.simultaneous = False
        refitter._check_levels = False
        refitter.n_jobs = 1
        cluster = data.cluster

        def one(code: int) -> tuple[int, dict[str, ParameterEstimate] | None, str]:
            keep = leave_one_cluster_out(cluster, code)
            try:
                with _suppressed(), not_kept("cluster jackknife refit"), variance_refit():
                    result = refitter.refit(
                        data.subset(keep),
                        intermediate_value=intermediate_value,
                        frozen_folds=(refit_folds(folds, keep),),
                        frozen_seeds=(seed,),
                    )
            except Exception as error:  # recorded on the estimate, never ignored
                return code, None, f"{type(error).__name__}: {str(error)[:80]}"
            return code, dict(result.estimates), ""

        refits = map_parallel(one, [int(code) for code in codes], n_jobs=self.n_jobs)
        out = jackknife_estimates(
            estimates,
            refits,
            support_of=lambda name, status: support_for(classification, status, estimand=name),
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
                "interval (status 'jackknife_refit_plugin'). result.estimates[name].jackknife"
                ".failures says what happened.",
                DataWarning,
                stacklevel=3,
            )
        return out

    @carries_threads
    def _replicate_refit(
        self,
        data: CausalData,
        estimates: dict[str, ParameterEstimate],
        folds: Folds,
        seed: int,
        *,
        intermediate_value: float | None,
        classification: Any,
    ) -> dict[str, ParameterEstimate]:
        """The estimates with the refitted replicate variance (``replicate_variance="refit"``).

        Refits the whole estimator once per replicate weight column, on every row under that
        column's weights (:meth:`CausalData.with_replicate_weights
        <cleverly.data.CausalData.with_replicate_weights>`), on the full fit's split and seed.
        A refit that raises is recorded with its error, never ignored, and a
        :class:`~cleverly.exceptions.DataWarning` names the columns whose refit failed. No
        replicate is dropped.

        Parameters
        ----------
        data : CausalData
            The prepared data of the full fit, with ``replicates``.
        estimates : dict of str to ParameterEstimate
            The full fit's estimates.
        folds : Folds
            The full fit's split, the single in-sample fold.
        seed : int
            The full fit's seed.
        intermediate_value : float or None
            The level of the intermediate the fit targets.
        classification : Classification or None
            The fit's support classification.

        Returns
        -------
        dict of str to ParameterEstimate
            :func:`~cleverly.inference.replicate.refit_estimates` of the refits, with the floor
            backstop on an in-sample ``TMLE``.
        """
        rw = data.replicates
        assert rw is not None
        refitter = copy.copy(self)
        refitter.keep_learners = False
        refitter.replicate_variance = "linearized"
        refitter._exempt_fold_floor = True  # one split of a fit that passed the floor
        refitter.simultaneous = False
        refitter._check_levels = False
        refitter.n_jobs = 1

        def one(r: int) -> tuple[int, dict[str, ParameterEstimate] | None, str]:
            try:
                with _suppressed(), not_kept("replicate refit"), variance_refit():
                    result = refitter.refit(
                        data.with_replicate_weights(r),
                        intermediate_value=intermediate_value,
                        frozen_folds=(folds,),
                        frozen_seeds=(seed,),
                    )
            except Exception as error:  # recorded on the estimate, never ignored
                return r, None, f"{type(error).__name__}: {str(error)[:80]}"
            return r, dict(result.estimates), ""

        refits = map_parallel(one, list(range(rw.n_replicates)), n_jobs=self.n_jobs)
        out = refit_estimates(
            estimates,
            refits,
            rw,
            support_of=lambda name, status, df: support_for(
                classification, status, df, estimand=name
            ),
            floor=REPLICATE_DF_FLOOR if self._assessment_method == "tmle" else None,
            weights=np.asarray(data.weights, dtype=float),
        )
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
                "'replicate_refit_plugin'). result.estimates[name].replicate.failures says what "
                "happened.",
                DataWarning,
                stacklevel=3,
            )
        return out

    def _single_preflight(self, data: CausalData, intermediate_value: float | None) -> Preflight:
        """The checks of :meth:`_fit_single` that need no fold, and the resolved targets.

        :meth:`_fit_single` and :meth:`_planned_fits` call it.
        """
        frozen = frozen_level_refusal(self.learned_rule, intermediate_value)
        if frozen is not None:
            raise CapabilityError.from_refusal(frozen)
        if not self._design_pass:
            # A sampling design refuses the compositions its influence curve does not
            # cover before any other check reads the configuration (roadmap X7).
            from .two_phase import refuse_design

            refuse_design(self, data)
        preflight = self._preflight_fit_configuration(data)
        if not self._design_pass:
            from .two_phase import refuse_design

            refuse_design(self, data, preflight.estimands)
        if intermediate_value is not None:
            # A refit, a planned refit and the engine path fit one level (R6).
            self._refuse_absent_cells(data, (float(intermediate_value),), preflight.estimands)
        return preflight

    def _draw_preflight(
        self,
        data: CausalData,
        estimands: tuple[str, ...],
        *,
        warn_unweighted: bool = False,
        intermediate_value: float | None = None,
    ) -> tuple[OutcomeScaler, tuple[tuple[Folds, int], ...], TMLEConfig]:
        """The scaler, every realized and checked outer draw, and the config of a fit.

        :meth:`_fit_single` and :meth:`_planned_fits` call it, so the preview draws the folds
        exactly as the fit does, from the estimator's own seeds, and meets the same fold
        refusals.
        """
        scaler = self._scaler(data)
        draws = self._repeat_draws(
            data,
            estimands,
            warn_unweighted=warn_unweighted,
            levels=() if intermediate_value is None else (float(intermediate_value),),
        )
        # The realised fold count can differ between draws when a cap fires on one and
        # not another, so the config -- like every read-through attribute on the result
        # -- describes the first draw.  It is then the *same* config for every draw,
        # which matters: the truncation bounds a draw is fitted under must not depend
        # on which draw it is, or the R estimates would not be estimating one thing.
        config = self._config(data, estimands, scaler, draws[0][0])
        return scaler, draws, config

    #: Whether this class runs the point-treatment memory check (X136 B3,
    #: :mod:`cleverly.estimators._memory`).  A subclass that allocates whole designs the model
    #: does not count sets it ``False``; it then refuses ``max_memory_bytes`` and runs no check.
    _point_memory_guard: ClassVar[bool] = True

    def _point_memory_scope(self, data: CausalData) -> str | None:
        """The fit the memory check does not cover, as a refusal names it, or ``None``.

        The model of :mod:`cleverly.estimators._memory` counts the training gathers, the held
        mechanism designs, the kept vectors, the band, the replicates and the refits of a
        scalar treatment, and on a continuous dose the density's hazard table or the
        classifier ratio's stacked design (X142 part 3).  Five fits are not modelled, so an
        explicit budget is refused there: a vector treatment (its component blocks and
        retained evaluations), a continuous dose whose policies are data-dependent (a tuned
        value or a :class:`~cleverly.interventions.FittedPolicy`, whose fits run per fold
        after this check), a dose with declared atoms on the density route (its atom model),
        a learned rule, which copies the data per fold, and a sampling design, which fits
        through passes of its own.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        str or None
            The subject of :func:`~cleverly.methods.memory_budget_refusal`, or ``None`` when
            the check covers the fit.
        """
        if not self._point_memory_guard:
            return type(self).__name__
        if data.is_vector_treatment:
            return "A TMLE fit of a vector treatment"
        if data.is_continuous_treatment and declares_data_dependent(self.policies):
            # Tuned values and fitted policies resolve per fold in ``_fit_nuisances``, after
            # this check; their fits and per-fold maps are not modelled.  The declaration
            # alone decides, so the check fits no tuner and calls no policy's fit.
            return "A TMLE fit of a continuous treatment with a tuned or fitted policy"
        if (
            data.is_continuous_treatment
            and data.dose_atoms
            and self._resolved_route(data) == "density"
        ):
            return (
                "A TMLE fit of a continuous treatment with declared atoms on the density "
                "route (its atom model is not modelled)"
            )
        if self.learned_rule is not None:
            return "A TMLE fit with learned_rule="
        if data.two_phase is not None or data.case_control is not None:
            return "A TMLE fit under a two-phase or case-control sampling design"
        return None

    def _continuous_msm_only(self) -> bool:
        """Whether this fit targets a continuous-dose MSM and no policy or regime.

        The one continuous-treatment fit the memory check covers: its quadrature arrays are
        counted (:func:`~cleverly.msm.continuous_msm_term`), as before the check existed.
        """
        return bool(
            self.msm is not None
            and self.msm.doses
            and not self.policies
            and not self.incremental
            and not self.interventions
        )

    def _projection_memory(
        self, data: CausalData, levels: int, folds: int, arms: int, terms: int, leverage: bool
    ) -> point_memory._Projection:
        """Resolve the projection's storage dimensions without retaining its design."""
        from ..bases import Interactions

        spec = self.effect_modification
        assert spec is not None
        clusters = largest = components = roots = 0
        smallest = 1
        cluster_bootstrap = data.cluster is not None and self.bootstrap_resampling != "iid"
        resampled = int(data.n)
        codes = None
        if data.cluster is not None:
            _, codes, counts = np.unique(data.cluster, return_inverse=True, return_counts=True)
            codes = codes.reshape(-1).astype(np.int64, copy=False)
            clusters, largest = len(counts), int(counts.max())
            smallest = int(counts.min())
            if cluster_bootstrap and self.n_bootstrap:
                # Each level runs a bootstrap. Repeats reuse the same sample.
                resampled = point_memory._resampled_rows(counts, levels * int(self.n_bootstrap))
            if leverage:
                # The working-model piece solves over whole clusters. A
                # fold never splits a cluster, but a stratum can. For the
                # marginal log ratio the fluctuation pools all strata.
                roots = point_memory._root_matrices(codes, None, terms)
                if data.strata is not None and spec.scale != "log_ratio":
                    strata = np.asarray(data.strata, dtype=np.int64)
                    roots = max(roots, point_memory._root_matrices(codes, strata, terms))
        blocks = []
        if data.strata is not None:
            for code in range(data.n_strata):
                mask = data.strata == code
                units = 0 if codes is None else len(np.unique(codes[mask]))
                blocks.append((int(mask.sum()), units))
                if leverage and codes is not None:
                    roots = max(roots, point_memory._root_matrices(codes[mask], None, terms))
        if isinstance(spec.basis, Interactions):
            components = sum(b.n_terms for b in spec.basis.basis.bases)
        return point_memory._Projection(
            levels=levels,
            arms=arms,
            clusters=clusters,
            largest_cluster=largest,
            strata=tuple(blocks),
            folds=(folds if self.targeting_scheme == "fold" else 1) * max(1, len(blocks)),
            leverage=leverage,
            multiplier=self.multiplier_kind,
            root_matrices=roots,
            log_ratio=spec.scale == "log_ratio",
            declared_ratio=spec.scale == "log_ratio" and _declared_complete(data),
            cluster_bootstrap=cluster_bootstrap,
            smallest_cluster=smallest,
            resampled_rows=resampled,
            replicate_columns=0 if data.replicates is None else data.replicates.n_replicates,
            weighted=data.is_weighted,
            components=components,
            modifier_copies=sum(
                name not in data.covariate_names for name in spec.modifiers.columns
            ),
        )

    def _point_memory_prediction(
        self,
        data: CausalData,
        estimands: Sequence[str],
        draws: Sequence[tuple[Folds, int]],
        levels: int = 1,
    ) -> point_memory.PointPrediction | None:
        """The memory model's prediction for this fit, or ``None`` where it does not apply.

        Reads the configuration, ``data`` and the realized folds only, and draws no random
        number.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.
        draws : sequence of (Folds, int)
            The realized outer draws.
        levels : int
            The intermediate levels whose results the fit keeps: every level of a
            controlled direct effect on the shared-nuisance path, else 1.

        Returns
        -------
        PointPrediction or None
            ``None`` outside :meth:`_point_memory_scope`.
        """
        if self._point_memory_scope(data) is not None or not draws:
            return None
        folds = draws[0][0]
        n_folds = 1 if folds.is_single else int(folds.n_folds)
        arms = int(data.n_arms) if data.has_arms else 1
        treatment_columns = int(
            data.treatment_block(np.take(data.treatment, [0]).astype(float)).shape[1]
        )
        # The mechanism's width read from its names: ``mechanism_covariates`` copies a subset.
        width = max(
            int(data.n_covariates) + treatment_columns + int(data.has_intermediate),
            len(data.mechanism_covariate_names) or 1,
        )
        policies = len(self.policies) + len(self.incremental)
        designs = arms + len(self.interventions) + policies + int(self.natural_course is not None)
        keys = 1 + designs + arms + policies
        if self.policies and data.has_arms and data.family == "binomial":
            # Interval predictions at every treatment, beside the policy columns.
            keys += arms * (max(1, levels) + data.has_missing_outcome + data.has_intermediate)
        if data.has_missing_outcome or data.has_missing_treatment:
            keys += 1 + arms
        if data.has_intermediate:
            keys += 2 * arms * (1 + designs)
        strata = int(data.n_strata) + 1 if data.has_strata else 1
        estimates = max(1, len(estimands)) * strata * max(1, int(levels))
        projection = None
        terms = 0
        if self.msm is not None:
            terms = len(self.msm.terms)
        elif self.effect_modification is not None:
            # Preserve rank and modifier refusals before comparing the budget.
            terms = EffectModificationSet.evaluate(self.effect_modification, data).n_terms
            projection = self._projection_memory(
                data,
                levels,
                n_folds,
                arms,
                terms,
                self._records_projection(data),
            )
        jobs = max(1, int(effective_n_jobs(resolve_n_jobs(self.n_jobs))))
        bootstrap = int(self.n_bootstrap or 0)
        msm = 0
        if self.msm is not None and self.msm.doses and data.is_continuous_treatment:
            fold_rows = 0
            if self.cross_fit and self.targeting_scheme == "fold":
                # Fold-wise targeting reads the working model on one fold's rows at a time.
                for f, _ in draws:
                    if not f.is_single:
                        sizes = np.bincount(np.asarray(f.assignment, dtype=np.int64))
                        fold_rows = max(fold_rows, int(sizes.max()))
            msm = continuous_msm_term(self.msm, data, self.density_bins, fold_rows=fold_rows)
        jackknife = 0
        if self.cluster_variance == "jackknife" and data.cluster is not None:
            weights = data.weights if data.is_weighted else None
            jackknife = int(positive_mass_clusters(data.cluster, weights).size)
        refits = 0
        if data.replicates is not None and self.replicate_variance == "refit":
            refits = int(data.replicates.n_replicates)
        if projection is not None:
            # Levels run separate bands, including median bands across repeats.
            band = (
                self.simultaneous is not False
                and data.replicates is None  # Design reference df excludes a band.
                and terms * strata > 1
                and projection.leverage
                and not jackknife
            )
        else:
            band = (
                self.simultaneous is not False
                and estimates > 1
                and not (self.simultaneous is None and len(draws) > 1)
            )
        mechanism, reading, kept_density, kept_ratio = self._mechanism_memory(
            data, estimands, [folds for folds, _ in draws], draws[0][1]
        )
        name_bytes = 0
        if bootstrap and self.msm is not None:
            from sys import getsizeof

            suffixes = [""] + [f"[{data.stratum_label(code)}]" for code in range(strata - 1)]
            name_bytes = max(1, int(levels)) * sum(
                getsizeof(f"msm[{term}]{suffix}") for term in self.msm.terms for suffix in suffixes
            )
        counts = point_memory.PointCounts(
            n=int(data.n),
            width=width,
            folds=n_folds,
            keys=keys,
            estimates=estimates,
            coefficient_name_bytes=name_bytes,
            bootstrap_clusters=(
                data.n_clusters
                if name_bytes and data.cluster is not None and self.bootstrap_resampling != "iid"
                else 0
            ),
            replicate_columns=0 if data.replicates is None else data.replicates.n_replicates,
            coefficients=terms * strata * max(1, int(levels)),
            terms=terms,
            projection=projection,
            repeats=len(draws),
            # A missing treatment's own mechanism reads the covariates alone, so it holds no
            # ``[A | W]`` design (traced: the margined prediction of an in-sample fit is 1.28
            # times its peak).
            held=bool(data.has_missing_outcome or data.has_intermediate),
            jobs=jobs,
            processes=point_memory.process_backend(),
            clustered=data.cluster is not None,
            bootstrap=bootstrap,
            jackknife=jackknife,
            refits=refits,
            band=band,
            n_multiplier=int(self.n_multiplier),
            msm=msm,
            msm_copies=(len(draws) + (min(jobs, bootstrap) if bootstrap else 0)) if msm else 0,
            warm=point_memory.warm_workers(),
            mechanism=mechanism,
            reading=reading,
            kept_density=kept_density,
            kept_ratio=kept_ratio,
        )
        return point_memory.predict(counts)

    def _mechanism_memory(
        self,
        data: CausalData,
        estimands: Sequence[str],
        draws: Sequence[Folds],
        seed: int | None,
    ) -> tuple[int, int, int, int]:
        """A continuous dose's mechanism terms of the memory model, or zeros.

        ``(mechanism, reading, kept_density, kept_ratio)`` as
        :class:`~cleverly.estimators._memory.PointCounts` reads them: the classifier route's
        ratio fits (:func:`~cleverly.learners.density_ratio.classifier_fit_memory`) when the
        fit evaluates policies by classification, else the binned density's
        (:func:`~cleverly.learners.density.density_fit_memory`), with the ``n x b x b`` ratios
        a policy set keeps on either route.  On the classifier route a policy whose map reads
        the covariates row by row builds the covariate frame here, one transient design.  A
        fit that reads no treatment mechanism (the natural course, or the observed law alone)
        has none.  Reads the grid and the folds; fits nothing and draws no random number.
        """
        from ..learners.density import density_fit_memory
        from ..learners.density_ratio import classifier_fit_memory

        if not data.is_continuous_treatment or data.is_vector_treatment:
            return 0, 0, 0, 0
        if not self._plan_flags(data, estimands).get("fit_treatment", True):
            return 0, 0, 0, 0
        learner = screened_learner(
            cast("Learner", self._plan_learners(data, seed)["treatment_learner"]),
            data,
            self.screen_treatment,
            self.min_retain,
        )
        p = int(data.mechanism_covariates.shape[1])
        if self.policies and self._resolved_route(data) == "classifier":
            steps = classifier_step_counts(self.policies, data)
            mechanism, kept_ratio = classifier_fit_memory(
                learner, int(data.n), p, draws, steps, atoms=len(data.dose_atoms)
            )
            return mechanism, 0, 0, kept_ratio
        # The density route's policy set keeps the ratios at every branch too (``ratio_at``).
        branches = 0
        for policy in self.policies:
            try:
                branches += len(policy_branches(policy))
            except (DataError, CapabilityError):
                branches += 1  # not a policy; the fit refuses it, not this count
        mask = positive_rows(data.weights)
        if mask is not None and data.dose_atoms:
            mask &= ~np.isin(data.treatment, data.dose_atoms)
            if not mask.any():
                return 0, 0, 0, 8 * int(data.n) * branches * branches
        mechanism, reading, kept = density_fit_memory(
            learner,
            np.asarray(data.treatment, dtype=float),
            draws,
            p,
            n_bins=self.density_bins,
            mask=mask,
            clustered=data.cluster is not None,
            name=data.treatment_name,
        )
        return mechanism, reading, kept, 8 * int(data.n) * branches * branches

    def _check_point_memory(
        self,
        data: CausalData,
        estimands: Sequence[str],
        draws: Sequence[tuple[Folds, int]],
        levels: int = 1,
    ) -> None:
        """Refuse the fit before its first learner when its predicted peak exceeds the budget.

        The budget is ``max_memory_bytes``, or the memory available now when that is
        ``None``; where the platform reports none, nothing is checked.  Only the outer fit
        calls it (:func:`~cleverly.estimators._memory.take_outer_check`), after every
        configuration refusal and the fold draw, so a refit, a bootstrap replicate and a
        jackknife refit never meet it, and it stays out of
        :meth:`_preflight_fit_configuration`, which the replay slot reads.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.
        draws : sequence of (Folds, int)
            The realized outer draws.
        levels : int
            The intermediate levels whose results the fit keeps (see
            :meth:`_point_memory_prediction`).

        Raises
        ------
        PointMemoryError
            When the prediction exceeds the budget.
        """
        from ..utils import memory

        prediction = self._point_memory_prediction(data, estimands, draws, levels)
        if prediction is None:
            return
        explicit = self.max_memory_bytes is not None
        budget = self.max_memory_bytes if explicit else memory.available_memory()
        if budget is not None and prediction.predicted > budget:
            raise point_memory.refusal(prediction, int(budget), explicit=explicit)

    def _missing_data_route(self, data: CausalData, estimands: tuple[str, ...]) -> str:
        """The construction this fit records under ``extra["missing_data"]``.

        A hook so that an estimator with its own route rule records it without a copy of
        :meth:`_fit_single`. ``estimands`` is the resolved target list of the fit.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : tuple of str
            The resolved targets. This route rule does not read them.

        Returns
        -------
        str
            One of :data:`~cleverly.estimators.composite.MissingDataRoute`.
        """
        del estimands
        return missing_data_route(self, data)

    def _targeted_draw(
        self,
        data: CausalData,
        retarget: Callable[[], tuple[dict[str, ParameterEstimate], Any, Any]],
    ) -> tuple[dict[str, ParameterEstimate], Any, Any, dict[str, DrawInference]]:
        """Run one draw's targeting, and record its own status and standard error per estimand.

        Parameters
        ----------
        data : CausalData
            The prepared data. This hook does not read it; the per-arm
            :class:`~cleverly.CTMLE` reads it to decide whether the draw has a stack.
        retarget : callable
            Runs the draw's targeting once. It returns the estimates, the fluctuations and
            the fold-level report.

        Returns
        -------
        tuple
            The three values of ``retarget``, then one :class:`DrawInference` per estimand,
            without a curve or a shipped standard error.
        """
        del data
        estimates, fluctuations, detail = retarget()
        record = {
            name: DrawInference(status=estimate.inference, se=float(np.sqrt(estimate.variance)))
            for name, estimate in estimates.items()
        }
        return estimates, fluctuations, detail, record

    def _cv_detail(
        self, details: Sequence[CVTargeting | None], *, cluster: IntArray | None
    ) -> CVTargeting | None:
        """One fold-level report for the whole fit, however many draws it combines.

        The fields split by what they *are*.  ``pooled``, ``fold_evaluated`` and ``variance``
        are estimates, so they follow every draw exactly as the headline report does.
        ``n_folds``, ``fold_sizes``, ``fold_estimates`` and ``fold_epsilon`` are indexed
        by fold, and fold 3 of one draw is not fold 3 of another -- there is no
        correspondence to combine along -- so they describe the first draw and
        :class:`~cleverly.CVTargeting` says which.

        A draw that produced no fold detail at all while others did would mean the draws
        were not reporting the same estimator, so under ``cv_evaluation`` it is refused
        rather than averaged around.
        """
        present = [detail for detail in details if detail is not None]
        if not present:
            return None
        if self.cv_evaluation and len(present) != len(details):
            raise RuntimeError(
                f"{len(details) - len(present)} of {len(details)} cross-fitting draws "
                "produced no validation folds to evaluate within while the others did, so "
                "cv_evaluation=True would combine fold-wise estimates from some draws "
                "with pooled ones from the rest under a single name. Re-run with fewer "
                "n_folds, or with repeats=1."
            )
        first = present[0]
        if len(present) == 1:
            return first
        # A draw whose folds could not evaluate a name has warned about it by now, with its cause.
        shared = [
            name
            for name in first.fold_evaluated
            if all(name in detail.fold_evaluated for detail in present)
        ]
        fold_evaluated = self._combine_repeats(
            [{name: detail.fold_evaluated[name] for name in shared} for detail in present]
        )
        pooled = (
            median_estimates([detail.pooled for detail in present])
            if self.learned_rule is None
            else mean_over_splits(
                [detail.pooled for detail in present], variance=influence_variance
            )
        )
        return replace(
            first,
            repeats=len(present),
            aggregate="median" if self.learned_rule is None else "mean",
            pooled=pooled,
            fold_evaluated=fold_evaluated,
            variance={name: value.variance for name, value in fold_evaluated.items()},
        )

    def _combine_repeats(
        self, per_repeat: Sequence[Mapping[str, ParameterEstimate]]
    ) -> dict[str, ParameterEstimate]:
        """Combine the reports of every draw into one.

        The median rule of :func:`~cleverly.inference.influence.median_estimates` for every
        target but the learned-rule value.  A learned-rule fit reports the mean over its
        splits (:func:`~cleverly.interventions.learned.mean_over_splits`), because each
        split defines its own target and the median of the split estimates estimates no
        defined parameter.  The variance is the split's own rule applied to the averaged
        curve: :math:`n^{-2}\\sum_i \\bar\\phi_i^2` for the fold-evaluated report, and
        :func:`~cleverly.inference.influence_variance` for the stacked report, whose split
        curves are each centred at their own pooled estimate.  ``refuse_learned_rule_composition``
        refuses ``repeats`` above 1 with clusters, so the rows here are independent.

        Parameters
        ----------
        per_repeat : sequence of mappings
            One report per draw.

        Returns
        -------
        dict
            The combined report.
        """
        if self.learned_rule is None or len(per_repeat) == 1:
            return median_estimates(per_repeat)
        return mean_over_splits(
            per_repeat,
            variance=_second_moment_over_n_squared if self.cv_evaluation else influence_variance,
        )

    # ------------------------------------------------------------- internals

    def _scaler(self, data: CausalData) -> OutcomeScaler:
        """The outcome transformation: identity for a binary outcome, scaling else."""
        if data.family == "binomial":
            if self.q_bounds is not None:
                raise ValueError("q_bounds does not apply to a binary outcome")
            return OutcomeScaler.identity()
        observed = data.outcome[data.observed]
        return OutcomeScaler.from_outcome(observed, self.q_bounds)

    def _resolve_estimands_for_data(self, data: CausalData) -> Preflight:
        """Resolve targets and enforce the initial data and declaration refusals.

        This method first checks the declared fold policy without reading the data, because a
        fit can arrive here without having run ``__init__``: :meth:`refit` copies an
        estimator, and a caller can reassign an attribute of a constructed estimator.  It
        then runs :func:`~cleverly.msm.refuse_msm_functions` and
        :func:`~cleverly.interventions.base.refuse_regime_densities`, through
        :meth:`_refuse_undeclared_functions`, for the same reason: a modified model or
        regime can carry a declaration this version refuses.
        The regime check covers a ``Stochastic`` density, a ``Rule``, and a user-written
        ``Intervention``, which ``TMLE.__init__`` admits without a check.
        Those functions state what each one refuses.  The declaration check runs before
        the data contracts in this method. :meth:`MSMSet.evaluate
        <cleverly.msm.MSMSet.evaluate>` checks the model again, but a fit reaches it only
        after those refusals.

        The refusal of a continuous-dose MSM with a missing outcome or an intermediate
        variable, :func:`~cleverly.msm.refuse_continuous_msm_mechanisms`, runs next. It
        holds at every ``cross_fit`` setting, so it runs before the cross-fitted refusal,
        whose remedy is the in-sample fit.

        The data checks of baseline strata,
        :func:`~cleverly.estimators._strata.check_stratified_targets`, run next: a stratum
        that lacks a treatment arm beside an incremental target, and a working model that
        is singular inside a stratum.

        The natural-course contract runs next, because it resolves the target list the
        arm-indexed missing-outcome contract then reads.  The refusal of every other
        cross-fitted missing-outcome target follows them.  All three name a narrower
        surface than the outcome-scale rule below, so each keeps its own sentence and the
        general rule catches what is left.

        A subclass extends this method with the refusals of its own design, such as the
        collaborative refusal of clustered data, and calls it last.  Every refusal here and
        in an override reads only the configuration and ``data``, and none fits a learner.
        :meth:`_refit_configuration_refusal` runs the enclosing
        :meth:`_preflight_fit_configuration`, including this override chain and its later
        guards, to answer whether a refit runs.
        """
        self._refuse_fold_policy()
        self._refuse_undeclared_functions()
        if self.effect_modification is not None:
            refusal = effect_modification_data_refusal(data) or log_ratio_scale_refusal(
                data, self.effect_modification.scale, self.q_bounds
            )
            if refusal is not None:
                raise CapabilityError.from_refusal(refusal)
        if self.msm is not None:
            refuse_continuous_msm_mechanisms(data, subject="An MSM (msm=)", missingness="delta=")
        if self.max_memory_bytes is not None:
            # The memory check itself runs at the outer fit, after the fold draw
            # (:meth:`_check_point_memory`); a budget it would never read is refused here, so
            # a refit and the replay slot refuse it too.
            unguarded = self._point_memory_scope(data)
            if unguarded is not None:
                from ..methods import memory_budget_refusal

                raise MethodConfigurationError.from_refusal(memory_budget_refusal(unguarded))
        check_stratified_targets(
            data,
            incremental=bool(self.incremental),
            msm=self.msm,
            density_bins=self.density_bins,
        )
        conditions: list[Refusal] = []
        estimands = self._resolve_natural_course_contract(data, conditions)
        self._resolve_arm_indexed_missing_contract(data, estimands, conditions)
        self._refuse_cross_fitted_missing_off_contract(data, estimands)
        self._refuse_unbounded_cross_fitted_scale(data)
        # The targeting and fitting options that no registered study covers label the fit
        # experimental; each is implemented, so none of them raises.
        conditions.extend(point_option_conditions(self, data))
        # An in-sample learned-rule fit with an adaptive learner (X11 (a)) runs, and its
        # interval needs the Donsker condition C5a, which no learner check certifies.
        learned = in_sample_learner_condition(self, data)
        if learned is not None:
            conditions.append(learned)
        return Preflight(estimands, tuple(conditions))

    def _fold_policy_refusal(self) -> Refusal | None:
        """The refusal a fit under a fold policy this version refuses raises, or ``None``.

        Returns
        -------
        Refusal or None
            What :meth:`_cross_fit_policy_reason` returns, then the sentence that names a
            copied or modified estimator, or ``None`` when the policy runs.
        """
        refusal = self._cross_fit_policy_reason()
        if refusal is None:
            return None
        tail = (
            "This fit was configured under a fold policy this version refuses, which a "
            "copied or modified estimator can still carry."
        )
        if refusal.alternative:
            return replace(refusal, alternative=f"{refusal.alternative.rstrip('.')}. {tail}")
        return replace(refusal, condition=f"{refusal.condition.rstrip('.')}. {tail}")

    def _refuse_fold_policy(self) -> None:
        """Raise the sentence of :meth:`_fold_policy_refusal`, when the policy is refused.

        Two call sites run it first: ``_resolve_estimands_for_data``, before any learner of
        a fit or a refit, and :func:`cleverly.rank_exposures`, before it asks the
        status of a copied or modified estimator.

        Raises
        ------
        CapabilityError
            If this version refuses the declared fold policy.
        """
        refusal = self._fold_policy_refusal()
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)

    def _refit_configuration_refusal(self, data: CausalData) -> Refusal | None:
        """Why a refit of this configuration on ``data`` is refused before any learner.

        The ``refit_nuisances`` slot of :func:`~cleverly.assessment.replayability` reads
        this, so the slot agrees with :meth:`refit`.  It runs the chain that :meth:`refit`
        runs before any learner: :meth:`_configured_for_refit`, and then
        :meth:`_preflight_fit_configuration`, which also calls
        :meth:`_resolve_estimands_for_data` with every subclass override.  One chain
        serves both, so a refusal that a subclass adds reaches the slot without a second
        list.  The declaration check in that chain has its own replay code, and
        :func:`~cleverly.assessment.replayability` asks it first.

        The chain reads the configuration and ``data`` and fits nothing, so each
        ``ValueError`` it raises is a refusal.  That includes
        :class:`~cleverly.exceptions.CapabilityError` and
        :class:`~cleverly.exceptions.DataError`, which are both ``ValueError``, and a
        malformed setting that a copied estimator can carry, such as ``q_bounds`` on a
        binary outcome or a malformed ``g_bounds`` pair.  Any other exception, a
        ``NotImplementedError`` included, is a defect and propagates.

        Parameters
        ----------
        data : CausalData
            The prepared data the refit would fit, which is the result's own data.

        Returns
        -------
        Refusal or None
            The record the refit raises, with the reason code of the check that refused, or
            ``None`` when no check refuses. A malformed setting that raises a built-in
            ``ValueError`` is an invalid declaration.
        """
        try:
            self._configured_for_refit(data)._preflight_fit_configuration(data)
        except CleverlyError as error:
            return error.refusal
        except ValueError as error:
            return Refusal(RefusalReason.INVALID_DECLARATION, str(error))
        return None

    def _refuse_cross_fitted_missing_off_contract(
        self, data: CausalData, estimands: tuple[str, ...]
    ) -> None:
        """Refuse a cross-fitted missing-outcome fit that neither audited contract covers.

        The two contracts are the natural-course mean and the arm-indexed means and
        contrasts. A shift, incremental, regime, or MSM axis, or a declared intermediate,
        puts the fit outside both. Without this refusal such a fit ran and reported an
        interval that no audit read a source for, and a ``Static`` regime or a saturated
        MSM reproduced the arm-indexed fit while it escaped that contract's refusals of
        ``repeats``, fold targeting, ``cv_evaluation``, the linear fluctuation, and
        ``id=``. X53 in ``docs/roadmap.md`` holds the missing results.

        Ordinary TMLE alone reaches this surface. :class:`~cleverly.DRTMLE` refuses the
        four axes at construction and ``intermediate=`` before its nuisances, and
        :class:`~cleverly.CTMLE` refuses every axis-indexed estimand and ``intermediate=``
        before this method runs. The natural-course mean, alone or beside arm targets, is
        arm-axis only, and its contract refuses ``intermediate=``, so it cannot reach the
        check below.
        """
        if not _missing_off_contract(data, self._assessment_method, self.cross_fit, self._axis):
            return
        parts = []
        if self._axis != "arm":
            parts.append(_OFF_CONTRACT_AXIS_NAMES[self._axis])
        if data.has_intermediate:
            parts.append("controlled-direct-effect")
        record_refusal_site(
            "tmle.off_contract_axes", RefusalReason.IMPLEMENTATION_GAP, "X53", flagged=True
        )
        raise CapabilityError(
            _CROSS_FITTED_MISSING_CONTRACTS
            + f"No audited result covers {' and '.join(parts)} targets under cross-fitting "
            "with missing outcomes.",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative=f"To estimate them, {_IN_SAMPLE_ARM_INDEXED_REMEDY}.",
            roadmap="X53",
        )

    def _outcome_scale_refusal(self, data: CausalData) -> Refusal | None:
        """The refusal a cross-fitted fit on an undeclared outcome scale raises, or ``None``.

        :meth:`_scaler` maps a continuous outcome onto ``[0, 1]`` before ``Qbar`` is
        fitted, and with ``q_bounds=None`` it takes the endpoints from the observed
        outcomes of the whole sample.  Every fold's nuisance is then fitted on a scale the
        rows it predicts helped choose, so the split no longer separates what a fold saw
        from what it is scored on.  Declaring the support is the remedy that keeps the
        separation, and fitting in sample is the one that needs no support.
        :meth:`_refuse_unbounded_cross_fitted_scale` raises the sentence.

        Parameters
        ----------
        data : CausalData
            The prepared data. Its outcome family and outcome name are read.

        Returns
        -------
        Refusal or None
            The refusal, or ``None`` when the fit is in sample, the outcome is binary, or
            ``q_bounds`` is declared.
        """
        if not _needs_scale(data, self.cross_fit, self.q_bounds):
            return None
        return Refusal(
            RefusalReason.INVALID_DECLARATION,
            f"a cross-fitted fit of a continuous outcome ({data.outcome_name}, "
            f"family={data.family!r}) needs a declared q_bounds. With q_bounds=None the "
            f"outcome scale is taken {HELD_OUT_SCALE}, "
            "so each fold's nuisance is fitted on a scale the rows it predicts helped set, "
            f"and no shipped result covers that scale {_SCALE_AUDIT}.",
            alternative=(
                "Declare the known outcome support "
                + (
                    f"{_LEARNED_RULE_SCALE_REMEDY}."
                    if self.learned_rule is not None
                    else _SCALE_REMEDY
                )
            ),
        )

    def _refuse_unbounded_cross_fitted_scale(self, data: CausalData) -> None:
        """Raise the sentence of :meth:`_outcome_scale_refusal`, when the scale is refused.

        Two call sites run it: ``_resolve_estimands_for_data``, before any learner of a fit
        or a refit, and :func:`cleverly.rank_exposures`, on each candidate's prepared
        data before it asks the status.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Raises
        ------
        CapabilityError
            If this version refuses the outcome scale of a cross-fitted fit on ``data``.
        """
        refusal = self._outcome_scale_refusal(data)
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)

    def _on_arm_indexed_stacked_surface(self, data: CausalData, estimands: tuple[str, ...]) -> bool:
        """Whether the arm-indexed stacked MAR contract governs this ordinary TMLE fit.

        A joint natural-course fit is on this surface and on the natural-course contract,
        so it meets both contracts' refusals and preflights. :class:`~cleverly.DRTMLE`
        raises its own cross-fitted missing-outcome refusal.
        """
        return (
            _is_arm_indexed_missing_crossfit(
                data, estimands, cross_fit=self.cross_fit, axis=self._axis
            )
            and self._assessment_method != "drtmle"
        )

    def _resolve_arm_indexed_missing_contract(
        self, data: CausalData, estimands: tuple[str, ...], conditions: list[Refusal]
    ) -> None:
        """Check every cross-fitted arm-indexed missing-outcome fit against the contract.

        The contract is the arm-indexed stacked contract in ``point-treatment-tmle.md``. Each
        check runs before fold generation and names the missing result, the engine
        keyword, and the public spelling. The checks run in a fixed order. A rule with no
        code path, and the fold-targeted scheme, raise: a fit that breaks several of them
        receives the first. Every other rule appends its condition to ``conditions`` and the
        fit runs labelled experimental, because the code computes the target and no study
        reviews the setting. A later refusal still raises after such a condition.
        """
        if not self._on_arm_indexed_stacked_surface(data, estimands):
            return

        def refuse(
            text: str,
            remedy: str,
            *,
            code: RefusalReason,
            roadmap: str | None = None,
            site: str | None = None,
            flagged: bool = False,
        ) -> None:
            if site is not None:
                record_refusal_site(site, code, roadmap, flagged=flagged)
            raise CapabilityError(
                _ARM_INDEXED_CONTRACT + text, reason=code, alternative=remedy, roadmap=roadmap
            )

        def note(text: str, remedy: str, *, code: RefusalReason, roadmap: str) -> None:
            conditions.append(
                Refusal(code, _ARM_INDEXED_CONTRACT + text, alternative=remedy, roadmap=roadmap)
            )

        if self._assessment_method == "collaborative_tmle":
            refuse(
                "The selector strategies and the shared outcome-adaptive design "
                "(oat_design='shared') of C-TMLE (CTMLE, or CollaborativeTMLEMethod) have no "
                "audited selection and inference result with "
                "cross-fitted arm-indexed missing outcomes. X51 in docs/roadmap.md tracks "
                "their point estimates.",
                "Use the ordinary TMLE (TMLE, or TMLEMethod), or "
                "CTMLE(strategy='oat', oat_design='per_arm') for point estimates.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X51",
            )
        if self.fluctuation != "logistic":
            note(
                "No audited result covers the linear fluctuation.",
                "Set fluctuation='logistic' (Targeting(fluctuation='logistic')).",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if self.targeting != "iterative":
            note(
                "No audited result covers the one-step update.",
                "Set targeting='iterative' (Targeting(algorithm='iterative')).",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if self.target_weights:
            note(
                "No audited result covers the weighted fluctuation.",
                "Set target_weights=False (Targeting(target_weights=False)).",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if self.cv_evaluation:
            note(
                "The fold-evaluated construction has no review of its fold plug-in and "
                "variance law.",
                "Set cv_evaluation=False (CrossFitting(fold_evaluation=False)).",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
            )
        conditional = [name for name in estimands if name in ("att", "atc")]
        if conditional:
            # The stacked natural course needs a binary outcome, so its names are offered
            # only where its contract can run.
            admitted = [
                name
                for name in resolve_estimands("all", data.family, data.n_arms)
                if name in _ARM_INDEXED_ADMITTED
                and (data.family == "binomial" or name not in _NATURAL_COURSE_NAMES)
            ]
            note(
                f"No audited result covers {conditional}. The default estimand list and "
                "estimands='all' include att and atc, and the fit drops no requested "
                "estimand silently.",
                f"Request estimands from {admitted}.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if data.family != "binomial" and self.q_bounds is None:
            refuse(
                f"A continuous outcome with q_bounds=None takes its scale {HELD_OUT_SCALE}, "
                f"and no reviewed result covers that scale {_SCALE_AUDIT}.",
                f"Declare q_bounds equal to the known outcome support {_SCALE_REMEDY}.",
                code=RefusalReason.INVALID_DECLARATION,
            )
        if self.split_plan is not None:
            note(
                "No audit covers the balance and weighting of a supplied split plan.",
                "Leave split_plan=None (CrossFitting(split_plan=None)) for package-generated "
                "folds.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
            )
        if self.repeats != 1:
            note(
                "No audited result covers the median over repeated splits after CV-TMLE targeting.",
                "Set repeats=1 (CrossFitting(repeats=1)).",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
            )
        if self.targeting_scheme != "pooled":
            refuse(
                "No direct interval result covers fold-specific targeting with missing outcomes.",
                "Set targeting_scheme='pooled' (CrossFitting(targeting_scheme='pooled')).",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
                site="arm.fold_targeting",
                flagged=True,
            )
        if data.weights_name is not None or data.is_weighted:
            note(
                "The contract covers unweighted iid rows.",
                "Drop weights= from fit (PointTreatment(weights=None)), or "
                f"{_IN_SAMPLE_ARM_INDEXED_REMEDY}.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if data.cluster is not None:
            note(
                "The contract covers unweighted iid rows.",
                "Drop id= from fit (PointTreatment(cluster=None)), or "
                f"{_IN_SAMPLE_ARM_INDEXED_REMEDY}.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if data.has_strata:
            note(
                "No audited result covers baseline strata.",
                "Drop strata= from fit (PointTreatment(strata=())).",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
            )
        if self.n_bootstrap:
            note(
                "No audited result covers bootstrap inference.",
                "Set n_bootstrap=0 (Inference(n_bootstrap=0)).",
                code=RefusalReason.INFERENCE_GAP,
                roadmap="F2",
            )

    def _design_factor_labels(self, data: CausalData) -> tuple[str, str] | None:
        """The labels of observation factors fitted on a design other than ``(A, W)``.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        tuple of str or None
            The outcome observation factor, then the treatment observation factor, or
            ``None`` for the full-covariate factors, which each reader names itself.
        """
        return None

    def _admits_natural_course_with_missing(self) -> bool:
        """Whether this estimator runs the natural-course targets with missing outcomes.

        The ordinary TMLE does. :class:`~cleverly.DRTMLE` and the collaborative selector
        strategies do not. :class:`~cleverly.CTMLE` overrides it to admit the per-arm
        outcome-adaptive design, for point estimates.

        Returns
        -------
        bool
            ``True`` when :meth:`_resolve_natural_course_contract` passes its method clause.
        """
        return self._assessment_method == "tmle"

    def _resolve_natural_course_contract(
        self, data: CausalData, conditions: list[Refusal]
    ) -> tuple[str, ...]:
        """Resolve targets and enforce the supported natural-course compositions.

        A rule with no code path, and the fold-targeted scheme, raise. Every other rule
        appends its condition to ``conditions`` and the fit runs labelled experimental.

        One resolver covers the scalar natural-course mean and the joint fit that stacks it
        with arm targets (``par``, ``paf``, or ``ey_obs`` beside arm means and contrasts).
        Both use the shipped natural-course fluctuation, so both meet the same refusals.
        """
        # A vector treatment with a dose component has no arms, as a continuous one has none.
        arms = 0 if data.treatment_kind == "vector" else data.n_arms
        estimands = learned_rule_estimands(
            self,
            resolve_estimands(
                self._effect_modification_request(), data.family, arms, axis=self._axis
            ),
        )
        if not data.has_missing_outcome:
            return estimands
        if self.estimands == "all":
            # A joint natural-course fit is a named request, so an ``all`` fit keeps the
            # shipped arm-only fluctuation set and its bit-identical estimates.
            return tuple(
                name
                for name in estimands
                if name != NATURAL_COURSE_TARGET and name not in POPULATION_INTERVENTION_TARGETS
            )
        if not _reads_natural_course(data, estimands):
            return estimands

        def refuse(
            text: str,
            remedy: str,
            *,
            code: RefusalReason,
            roadmap: str | None = None,
            site: str | None = None,
            flagged: bool = False,
        ) -> None:
            if site is not None:
                record_refusal_site(site, code, roadmap, flagged=flagged)
            raise CapabilityError(
                "NaturalCourseMean, PAR and PAF with missing outcomes currently support "
                "ordinary TMLE and, for point estimates, the per-arm outcome-adaptive CTMLE "
                f"under their audited implementation contracts. {text}",
                reason=code,
                alternative=remedy,
                roadmap=roadmap,
            )

        def note(text: str, remedy: str, *, code: RefusalReason, roadmap: str) -> None:
            conditions.append(
                Refusal(
                    code,
                    "NaturalCourseMean, PAR and PAF with missing outcomes currently support "
                    "ordinary TMLE and, for point estimates, the per-arm outcome-adaptive "
                    f"CTMLE under their audited implementation contracts. {text}",
                    alternative=remedy,
                    roadmap=roadmap,
                )
            )

        if not self._admits_natural_course_with_missing():
            remedy = (
                "Use ordinary TMLE, or CTMLE(strategy='oat', oat_design='per_arm') for point "
                "estimates."
            )
            if self._assessment_method == "drtmle" and not getattr(self, "guard", True):
                remedy += " guard=() is the ordinary TMLE, so use TMLE."
            # X50 part (c) holds the DR-TMLE route, and X51 part (a) the C-TMLE points.
            variant_item = "X50" if self._assessment_method == "drtmle" else "X51"
            refuse(
                "The C-TMLE selector strategies, the shared outcome-adaptive design "
                "and DR-TMLE need separate targeting and inference results. X51 in "
                "docs/roadmap.md tracks the C-TMLE point estimates, and X50 the DR-TMLE route.",
                remedy,
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap=variant_item,
            )
        if self.repeats != 1:
            note(
                "No audited result covers the median over repeated splits for this fit.",
                "Set repeats=1.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
            )
        if self.cross_fit and self.targeting_scheme != "pooled":
            refuse(
                "The cross-fitted estimator requires targeting_scheme='pooled'.",
                "Set targeting_scheme='pooled'.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
                site="nc.fold_targeting",
                flagged=True,
            )
        if self.cross_fit and self.cv_evaluation:
            # Not a condition: the fold-evaluated report has no natural-course mean to read
            # (``observed_mean`` raises on missing outcomes), so no code path exists.
            refuse(
                "The cross-fitted estimator requires cv_evaluation=False.",
                "Set cv_evaluation=False.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
            )
        if self.cross_fit and self.split_plan is not None:
            note(
                "The cross-fitted estimator requires package-generated folds.",
                "Leave split_plan=None.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X53",
            )
        if self.fluctuation != "logistic":
            note(
                "No audited result covers a fluctuation other than the logistic one here.",
                "Set fluctuation='logistic'.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if self.targeting != "iterative":
            note(
                "No audited result covers a targeting algorithm other than the iterative one here.",
                "Set targeting='iterative'.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if self.target_weights:
            note(
                "No audited result covers the weighted fluctuation here.",
                "Set target_weights=False.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if self.n_bootstrap:
            # X55 part (a) holds the in-sample bootstrap, and F2 the cross-fitted one.
            bootstrap_item = "F2" if self.cross_fit else "X55"
            note(
                "No audited bootstrap result covers this fit. X55 in docs/roadmap.md tracks "
                "the in-sample bootstrap with finite-dimensional nuisances, and F2 the "
                "bootstrap with data-adaptive or cross-fitted nuisances.",
                "Set n_bootstrap=0.",
                code=RefusalReason.INFERENCE_GAP,
                roadmap=bootstrap_item,
            )
        if self.cross_fit and (data.weights_name is not None or data.is_weighted):
            note(
                "The stacked contract covers unweighted iid rows.",
                "Drop weights= from fit, or fit in sample.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if self.cross_fit and data.cluster is not None:
            note(
                "The stacked contract covers unweighted iid rows.",
                "Drop id= from fit, or fit in sample.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if data.has_intermediate:
            refuse(
                "intermediate= is not implemented for these targets.",
                "Fit the natural-course target without intermediate=.",
                code=RefusalReason.IMPLEMENTATION_GAP,
                roadmap="X60",
            )
        if data.family != "binomial":
            if self.cross_fit:
                note(
                    "The cross-fitted estimator requires a binary outcome.",
                    "Fit in sample with cross_fit=False and declare q_bounds.",
                    code=RefusalReason.IMPLEMENTATION_GAP,
                    roadmap="X53",
                )
            if _natural_course_needs_bounds(data, self.q_bounds):
                refuse(
                    "Continuous outcomes require fixed, analyst-declared q_bounds.",
                    "Declare q_bounds equal to the known outcome support.",
                    code=RefusalReason.INVALID_DECLARATION,
                )
        return estimands

    def _preflight_missing_outcome_folds(
        self,
        data: CausalData,
        estimands: tuple[str, ...],
        folds: Sequence[Folds],
    ) -> None:
        """Check every realized draw of a cross-fitted missing-outcome fit before learners.

        The natural-course mean and the arm-indexed stacked contract each have their own
        minimum content. A single-fold draw fits in sample, so neither check applies.
        """
        self._preflight_natural_course_folds(data, estimands, folds)
        if (
            self._assessment_method in ("tmle", "riesz_tmle")
            and self._on_arm_indexed_stacked_surface(data, estimands)
            and not any(draw.is_single for draw in folds)
        ):
            # The Riesz route's direct fit learns neither mechanism (its plan flags say so);
            # every other fit here learns both.
            flags = (
                self._plan_flags(data, estimands) if self._assessment_method == "riesz_tmle" else {}
            )
            self._preflight_arm_indexed_folds(
                data,
                folds,
                fits_treatment=flags.get("fit_treatment", True),
                fits_missingness=flags.get("fit_missingness", True),
            )

    def _preflight_arm_indexed_folds(
        self,
        data: CausalData,
        folds: Sequence[Folds],
        *,
        fits_treatment: bool = True,
        fits_missingness: bool = True,
    ) -> None:
        """Check the arm-indexed stacked contract's minimum content before any learner fit.

        The sample needs two respondents, two nonrespondents, two respondents in each
        arm, and, for a binary outcome, two respondents with each outcome. Each training
        complement needs one respondent, one nonrespondent, one row in each arm, one
        respondent in each arm, and, for a binary outcome, both outcome classes among its
        respondents. A role whose resolved learner is a package
        :class:`~cleverly.learners.SuperLearner` with a classification task needs three
        rows in each class of its target in the sample, and two in each training
        complement, because that learner's inner split stratifies on the target. A
        sample below its minimum is refused with a remedy that does not repartition,
        because no partition can succeed. This check reads the resolved learner of each
        role and fits nothing. It cannot see a Super Learner nested inside a user
        pipeline. A fit that learns no response mechanism (``fits_missingness=False``, the
        direct Riesz representer) needs no nonrespondent, and a fit that learns no treatment
        mechanism has no treatment role to check.
        """
        subject = "cross-fitted TMLE of arm-indexed means and contrasts with missing outcomes"
        observed = np.asarray(data.observed, dtype=bool)
        treatment = np.asarray(data.treatment, dtype=float)
        arms = np.asarray(data.arm_codes, dtype=float)
        n_response = int(np.count_nonzero(observed))
        shortfalls = [
            (n_response, "respondent(s)"),
            *([(observed.size - n_response, "nonrespondent(s)")] if fits_missingness else []),
            *(
                (
                    int(np.count_nonzero(observed & (treatment == arm))),
                    f"respondent(s) in arm {data.arm_label(arm)}",
                )
                for arm in arms
            ),
        ]
        for count, kind in shortfalls:
            if count < 2:
                raise DataError(
                    f"{subject} needs at least two respondents, two nonrespondents, and two "
                    f"respondents in each arm, and the sample has {count} {kind}. Every "
                    "partition leaves some training complement short, so no fold count or "
                    f"random_state can fit the nuisances; {_IN_SAMPLE_ARM_INDEXED_REMEDY}"
                )

        # A sample minimum below which no partition can succeed. A class with c rows puts
        # c_v of them in validation fold v, so fold v's complement holds c - c_v of them,
        # and some fold holds c_v >= 1: every partition leaves a complement with at most
        # c - 1. A complement minimum of k therefore needs c >= k + 1 in the sample. That
        # is also the whole of the sample condition: the minimum is k + 1, two for the
        # binary outcome classes (k = 1) and three for a Super Learner classification role
        # (k = 2). Below it no partition succeeds, which is what lets this refusal state a
        # minimum; at or above it whether a *particular* drawn split succeeds is the
        # question the complement checks below ask, and they name no redraw.
        binary = data.family == "binomial"
        if binary:
            responses = np.asarray(data.outcome, dtype=float)[observed]
            for value in (0.0, 1.0):
                count = int(np.count_nonzero(responses == value))
                if count == 0:
                    raise DataError(
                        f"{subject} needs both outcome classes among the respondents, and "
                        f"no respondent has outcome {value:g}. No partition can supply it: "
                        "no fold count or random_state can fit the outcome regression by "
                        "cross-fitting, and an in-sample fit trains the outcome learner on "
                        "the same single class."
                    )
                if count < 2:
                    raise DataError(
                        f"{subject} needs at least two respondents with each outcome, and "
                        f"the sample has {count} respondent(s) with outcome {value:g}. Every "
                        "partition leaves some training complement without that outcome, "
                        "so no fold count or random_state can fit the outcome regression; "
                        f"{_IN_SAMPLE_ARM_INDEXED_REMEDY}"
                    )
        sample_gap = self._super_learner_sample_shortfall(
            data, fits_treatment=fits_treatment, fits_missingness=fits_missingness
        )
        if sample_gap is not None:
            role, described, count = sample_gap
            # An in-sample Super Learner splits all c rows itself, and its own
            # stratified split needs two, so that remedy holds only at c = 2.
            in_sample = f", or {_IN_SAMPLE_ARM_INDEXED_REMEDY}" if count == 2 else ""
            raise DataError(
                f"{subject} cannot fit the {role} learner: the sample holds {count} "
                f"{described}. {_SUPER_LEARNER_INNER_SPLIT_RULE.format(role=role)} Every "
                f"partition leaves some complement with at most {count - 1}, so no fold "
                f"count or random_state can fit it. Replace the {role} learner with one "
                f"that is not a package classification SuperLearner{in_sample}."
            )

        remedy = _POST_DRAW_REMEDY.format(remedy=_IN_SAMPLE_ARM_INDEXED_REMEDY)
        responding_arm = np.where(observed, treatment, -1.0)
        support: list[tuple[str, FloatArray | BoolArray, FloatArray | BoolArray]] = [
            *([("response", observed, np.array([False, True]))] if fits_missingness else []),
            ("arm", treatment, arms),
            ("responding arm", responding_arm, arms),
        ]
        if binary:
            outcome = np.where(observed, np.asarray(data.outcome, dtype=float), -1.0)
            support.append(("outcome", outcome, np.array([0.0, 1.0])))

        def describe(name: str, value: float) -> str:
            if name == "response":
                return "respondent" if value else "nonrespondent"
            if name == "arm":
                return f"row in arm {data.arm_label(value)}"
            if name == "responding arm":
                return f"respondent in arm {data.arm_label(value)}"
            return f"respondent with outcome {value:g}"

        for repeat, draw in enumerate(folds):
            gap = missing_training_support(draw, support)
            if gap is not None:
                fold, name, missing = gap
                raise DataError(
                    f"{subject} cannot fit its nuisances because repeat {repeat}, fold "
                    f"{fold}'s training complement contains no "
                    f"{describe(name, float(missing[0]))}. {remedy}"
                )

        complement_gap = self._super_learner_complement_shortfall(
            data, folds, fits_treatment=fits_treatment, fits_missingness=fits_missingness
        )
        if complement_gap is not None:
            role, repeat, fold, described, count = complement_gap
            raise DataError(
                f"{subject} cannot fit the {role} learner because repeat {repeat}, fold "
                f"{fold}'s training complement holds {count} {described}. "
                f"{_SUPER_LEARNER_INNER_SPLIT_RULE.format(role=role)} {remedy}"
            )

    def _super_learner_inner_split_roles(
        self, data: CausalData, *, fits_treatment: bool = True, fits_missingness: bool = True
    ) -> tuple[tuple[str, Task | None, BoolArray, FloatArray, Callable[[float], str]], ...]:
        """The package Super Learner roles and the targets each outer fit trains on.

        A package :class:`~cleverly.learners.SuperLearner` with a classification task
        stratifies its inner folds on the target it is fitted to. Each role is resolved
        exactly as the fit resolves it, and nothing is fitted. The outcome target is the
        scaled outcome the fit trains on. A Super Learner without a task infers it from
        each training complement, whose task may differ from the full sample's task.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        tuple of tuple
            ``(role, task, rows, target, label)`` for each package Super Learner role:
            its declared task, fitting rows, target on every row, and class description.
        """
        observed = np.asarray(data.observed, dtype=bool)
        everyone = np.ones(observed.size, dtype=bool)
        outcome_task: Task = "classification" if data.family == "binomial" else "regression"
        scaler = self._scaler(data)
        roles: list[tuple[str, Learner, BoolArray, FloatArray, Callable[[float], str]]] = [
            (
                "outcome",
                self._resolve_learner(self.outcome_learner, task=outcome_task),
                observed,
                scaler.scale(data.outcome),
                lambda value: f"respondent(s) with outcome {scaler.unscale_level(value):g}",
            ),
        ]
        if self.outcome_by_arm and not _has_no_arms(data):
            # One outcome learner per arm: each trains on the arm's rows with an observed
            # outcome, so the split rule is asked of those rows and not of the pooled ones.
            treatment = np.asarray(data.treatment, dtype=float)
            learner = roles[0][1]

            def arm_label(arm: float) -> Callable[[float], str]:
                return lambda value: (
                    f"respondent(s) in arm {data.arm_label(arm)} with outcome "
                    f"{scaler.unscale_level(value):g}"
                )

            roles[:1] = [
                (
                    "outcome",
                    learner,
                    observed & (treatment == arm),
                    scaler.scale(data.outcome),
                    arm_label(arm),
                )
                for arm in data.arm_codes
            ]
        if fits_treatment and not _has_no_arms(data):
            # The treatment mechanism trains on the rows whose treatment is recorded.
            recorded = (
                np.asarray(data.treatment_recorded, dtype=bool)
                if data.has_missing_treatment
                else everyone
            )
            roles.append(
                (
                    "treatment",
                    self._resolve_learner(self.treatment_learner, task="classification"),
                    recorded,
                    np.asarray(data.treatment, dtype=float),
                    lambda value: f"row(s) in arm {data.arm_label(value)}",
                )
            )
        cells = _fitted_cells(data, self._route) if fits_treatment else None
        if cells is not None:
            # The density route's categorical factor classifies the cells, so a package
            # Super Learner there splits on them as it would on arms.
            per_row, _, describe = cells
            roles.append(
                (
                    "treatment",
                    self._resolve_learner(self.treatment_learner, task="classification"),
                    everyone,
                    per_row,
                    lambda value: f"row(s) in {describe(value)}",
                )
            )
        if fits_missingness:
            roles.append(
                (
                    "response",
                    self._resolve_learner(
                        self.missingness_learner,
                        task="classification",
                        fallback=self.treatment_learner,
                    ),
                    everyone,
                    observed.astype(float),
                    lambda value: "respondent(s)" if value else "nonrespondent(s)",
                )
            )
        return tuple(
            (role, learner.task, rows, target, label)
            for role, learner, rows, target, label in roles
            if isinstance(learner, SuperLearner)
        )

    def _super_learner_sample_shortfall(
        self, data: CausalData, *, fits_treatment: bool = True, fits_missingness: bool = True
    ) -> tuple[str, str, int] | None:
        """The first Super Learner class the whole sample holds too few rows of.

        A class with ``c`` rows leaves at most ``c - 1`` in some training complement,
        whatever the partition, and the inner stratified split needs two. So ``c <= 2`` is
        a fact about the sample rather than about the split, which is why it is asked
        before any split is drawn and why its refusal may state a minimum.

        Parameters
        ----------
        data : CausalData
            The prepared data.

        Returns
        -------
        tuple or None
            ``(role, described class, count)`` for the first shortfall in role order, or
            ``None``.
        """
        for role, task, rows, target, label in self._super_learner_inner_split_roles(
            data, fits_treatment=fits_treatment, fits_missingness=fits_missingness
        ):
            if (task or infer_task(target[rows])) != "classification":
                continue
            for value in np.unique(target[rows]):
                count = int(np.count_nonzero(target[rows] == value))
                if count <= 2:
                    return role, label(float(value)), count
        return None

    def _super_learner_complement_shortfall(
        self,
        data: CausalData,
        folds: Sequence[Folds],
        *,
        fits_treatment: bool = True,
        fits_missingness: bool = True,
    ) -> tuple[str, int, int, str, int] | None:
        """The first training complement too thin for a Super Learner's inner split.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        folds : sequence of Folds
            One realized draw per repeat.

        Returns
        -------
        tuple or None
            ``(role, repeat, fold, described class, count)`` for the first shortfall, or
            ``None`` when every complement carries two rows of every class.
        """
        size = int(np.asarray(data.observed, dtype=bool).size)
        for role, task, rows, target, label in self._super_learner_inner_split_roles(
            data, fits_treatment=fits_treatment, fits_missingness=fits_missingness
        ):
            sample_classes = np.unique(target[rows])
            sample_classifies = (task or infer_task(target[rows])) == "classification"
            for repeat, draw in enumerate(folds):
                for fold, (train, _) in enumerate(draw):
                    kept = np.zeros(size, dtype=bool)
                    kept[train] = True
                    values = target[kept & rows]
                    if (task or infer_task(values)) != "classification":
                        continue
                    # A task-free learner can switch from regression on the sample to
                    # classification on a complement that loses an intermediate level.
                    # In that case only the complement's classes enter its inner split.
                    classes = sample_classes if sample_classifies else np.unique(values)
                    for value in classes:
                        count = int(np.count_nonzero(values == value))
                        if count == 0 and role == "outcome" and data.family == "binomial":
                            # The complement holds one value of the binary outcome, so its
                            # regression is that value and no Super Learner runs there
                            # (``ConstantFit``, the maximum-likelihood fit). One row of a
                            # class is still too few for the inner split.
                            continue
                        if count < 2:
                            return role, repeat, fold, label(float(value)), count
        return None

    def _preflight_training_support(
        self,
        data: CausalData,
        estimands: tuple[str, ...],
        folds: Sequence[Folds],
    ) -> None:
        """Check what every generated split owes a discrete-treatment fit, before learners.

        Unstratified folds are drawn from the seed alone, so nothing in the draw promises
        that each training complement carries every arm, both outcome classes of a binary
        outcome, or two rows of every class a package Super Learner stratifies its inner
        split on. Stratification used to buy the first of those and ``resolve_n_folds``
        capped the fold count to keep it. Neither is available to a split that must not
        read the treatment, so the property is *checked* on the realized draw instead, and
        checked before the first learner rather than reported from inside one.

        Three questions in one pass, in the order a reader can act on:

        1. the sample minimum, which no partition can repair: each arm, and each class of
           a binary outcome, has to appear in two independent units, rows when the data
           are iid and *clusters* when ``id=`` declared them, because a cluster is atomic
           and a split moves whole clusters;
        2. the support of each training complement, for the arms, for the rows whose
           outcome was observed, and for the binary outcome classes among them;
        3. the two-rows-per-class rule of a package classification Super Learner.

        The first is a statement about the sample, so its refusal states the minimum. The
        other two are statements about one drawn split, so they name no redraw.

        A continuous dose has no arms, so its check still covers outcome and response
        support but omits treatment-arm support. What a density fit needs from a fold is
        chosen inside that fold. A single-fold draw is skipped because it trains on every
        row.
        """
        if any(draw.is_single for draw in folds) or self._fits_no_learner(data, estimands):
            # A fit that reads the observed law alone fits no learner, so no training
            # complement owes it anything.
            return
        # The arm-indexed stacked contract and the natural-course mean each run their own
        # preflight and name their own contract, so this general one does not follow them
        # with a wider sentence about the same draw. What the two cover differs, and
        # neither is this check with a different name. The stacked contract asks the arm,
        # responding-arm, response and outcome-class questions itself, and states its own
        # sample minimums. The natural-course preflight asks about response and outcome
        # support without treatment-arm questions: that mean fits no treatment mechanism.
        if _is_natural_course(data, estimands) or self._on_arm_indexed_stacked_surface(
            data, estimands
        ):
            return
        names = {
            "collaborative_tmle": "C-TMLE",
            "drtmle": "DR-TMLE",
            "adaptive_iptw": "AdaptiveIPTW",
        }
        self._check_training_support(
            data,
            folds,
            subject=f"cross-fitted {names.get(self._assessment_method, 'TMLE')}",
            # A plain TMLE's outcome regression on a complement with one binary outcome
            # value predicts that value there (``ConstantFit``, the maximum-likelihood
            # fit), so a missing outcome class is no reason to refuse it. The other
            # methods read the outcome regression in a search, a rule or a reduced
            # regression this rule has not been checked against, and keep the refusal.
            constant_outcome=(
                self._assessment_method == "tmle"
                and self.learned_rule is None
                and not _has_no_arms(data)
            ),
            # The default remedy fits in sample, which on a learned-rule fit changes the
            # target to the value of the full-sample rule, so its remedy says so. The arm
            # minimum also offers more units at the rare arm, which keeps the target.
            **(
                {"remedy": LEARNED_RULE_REMEDY, "arm_remedy": LEARNED_RULE_ARM_REMEDY}
                if self.learned_rule is not None
                else {}
            ),
        )

    def _check_training_support(
        self,
        data: CausalData,
        folds: Sequence[Folds],
        *,
        subject: str,
        where: str = "repeat {repeat}, fold {fold}",
        remedy: str = _IN_SAMPLE_ARM_INDEXED_REMEDY,
        arm_remedy: str | None = None,
        constant_outcome: bool = False,
    ) -> None:
        """Ask one realized partition the three questions above, under a caller's name.

        Separate from :meth:`_preflight_training_support` because a collaborative fit has a
        second partition to ask them of. Its selection folds are drawn from the same seed
        and read the data no more than the outer folds do, and a selection fold whose
        training rows lack an arm makes the candidate's propensity unfittable inside the
        search rather than in the outer loop.

        Parameters
        ----------
        data : CausalData
            The rows the partition labels.
        folds : sequence of Folds
            One realized partition per repeat.
        subject : str
            What the refusal calls the fit, as the reader would name it.
        where : str
            What the refusal calls the fold that failed, formatted with ``repeat`` and
            ``fold``.
        remedy : str
            The way out that the refusal names. The default fits in sample, which is true
            of an outer split and not of a split that an in-sample fit draws itself.
        arm_remedy : str or None
            The way out of the arm minimum, which no split can meet. ``None`` reads
            ``remedy``.
        constant_outcome : bool
            Whether the fit's outcome regression takes the constant-target rule in a
            training complement with one binary outcome value. The outcome classes then
            owe one unit each in the sample and nothing to any complement.
        """
        treatment = np.asarray(data.treatment, dtype=float)
        arms = np.asarray(() if _has_no_arms(data) else data.arm_codes, dtype=float)

        def describe_arm(code: float) -> str:
            return f"arm {data.arm_label(code)}"

        describe: Callable[[float], str] = describe_arm
        what, noun = "treatment arm", "arm"
        cells = _fitted_cells(data, self._route)
        if cells is not None:
            treatment, arms, describe = cells
            what = f"cell of the categorical components of {data.treatment_name!r}"
            noun = "cell"
            remedy = f"{remedy}, or pass ratio='classifier', which fits no cell probabilities"
        arm_way_out = remedy if arm_remedy is None else arm_remedy
        observed = np.asarray(data.observed, dtype=bool)
        if data.two_phase is not None:
            # The learners of a two-phase cohort train on the phase-two rows alone, so the
            # support questions count those rows (roadmap X7).
            phase_two = np.asarray(data.weights > 0.0)
            observed = observed & phase_two
            treatment = np.where(phase_two, treatment, np.nan)
        unit_of, unit = _independent_units(data)
        clustered = unit == "cluster"
        for arm in arms:
            count = _units_up_to_two(unit_of, treatment == arm, clustered)
            if count < 2:
                raise DataError(
                    f"{subject} needs each {what} in at least two independent "
                    f"units, and {describe(arm)} appears in {count} {unit}(s). "
                    f"A split moves whole {unit}s, so every partition leaves some training "
                    f"complement without that {noun} and no fold count or seed can fit the "
                    f"treatment mechanism; {arm_way_out}"
                )
        if data.family == "binomial":
            # The sample minimum the outcome classes owe, stated for the same reason the
            # arm minimum above is: a split moves whole units, so one unit holding a class
            # leaves the complement of its own fold without it, whatever the fold count
            # and whatever the seed. The remedy is the only one that can work. Fitting in
            # sample is not offered here, because a package classification SuperLearner
            # splits the same rows again and its inner split needs two of each class too.
            outcome_values = np.asarray(data.outcome, dtype=float)
            for value in (0.0, 1.0):
                count = _units_up_to_two(unit_of, observed & (outcome_values == value), clustered)
                if count == 0 and constant_outcome:
                    raise DataError(
                        f"{subject} needs both outcome classes among the observed outcomes, "
                        f"and no {unit} has outcome {value:g}. Every training complement "
                        "would hold one value, so there is no outcome regression to fit; "
                        f"collect observations with outcome {value:g}."
                    )
                if count < 2 and not constant_outcome:
                    raise DataError(
                        f"{subject} needs each outcome class in at least two independent "
                        f"units with an observed outcome, and outcome {value:g} appears in "
                        f"{count} {unit}(s). A split moves whole {unit}s, so every partition "
                        "leaves some training complement without that class and no fold "
                        "count or seed can fit the outcome regression; collect more "
                        f"observations with outcome {value:g}."
                    )
        support: list[tuple[str, FloatArray | BoolArray, FloatArray | BoolArray]] = [
            # Every family, not the binomial one alone. The outcome regression trains on
            # the rows whose outcome was observed, on whatever scale they are on, so a
            # complement holding none of them cannot fit it. Under no missingness this
            # asks nothing, because every row is then a respondent.
            ("response", observed, np.array([True])),
        ]
        if arms.size:
            support.insert(0, ("arm", treatment, arms))
        if data.family == "binomial" and not constant_outcome:
            outcome = np.where(observed, np.asarray(data.outcome, dtype=float), -1.0)
            support.append(("outcome", outcome, np.array([0.0, 1.0])))
        post_draw = _POST_DRAW_REMEDY.format(remedy=remedy)
        for repeat, draw in enumerate(folds):
            gap = missing_training_support(draw, support)
            if gap is not None:
                fold, name, missing = gap
                value = float(missing[0])
                if name == "arm":
                    described = f"row in {describe(value)}"
                elif name == "response":
                    described = "row with an observed outcome"
                else:
                    described = f"observed outcome {value:g}"
                raise DataError(
                    f"{subject} cannot fit its nuisances because "
                    f"{where.format(repeat=repeat, fold=fold)}'s training complement "
                    f"contains no {described}. {post_draw}"
                )
        complement_gap = self._super_learner_complement_shortfall(data, folds)
        if complement_gap is not None:
            role, repeat, fold, described, count = complement_gap
            raise DataError(
                f"{subject} cannot fit the {role} learner because "
                f"{where.format(repeat=repeat, fold=fold)}'s training complement holds "
                f"{count} {described}. {_SUPER_LEARNER_INNER_SPLIT_RULE.format(role=role)} "
                f"{post_draw}"
            )

    def _preflight_natural_course_folds(
        self,
        data: CausalData,
        estimands: tuple[str, ...],
        folds: Sequence[Folds],
    ) -> None:
        """Check natural-course response and outcome support before nuisance fitting.

        The scalar mean and the joint fit both run it. A joint fit also runs the
        arm-indexed preflight, which asks the arm questions. A scalar fit with three or
        more arms asks the per-arm respondent question here: the outcome regression reads
        the realised arm, and a complement without respondents in one arm extrapolates
        that arm's held-out predictions. A two-arm scalar fit keeps the shipped checks.
        """
        if not _reads_natural_course(data, estimands) or any(draw.is_single for draw in folds):
            return
        observed = np.asarray(data.observed, dtype=bool)
        n_response = int(np.count_nonzero(observed))
        if n_response < 2 or observed.size - n_response < 2:
            kind = "respondent" if n_response < 2 else "nonrespondent"
            count = n_response if n_response < 2 else observed.size - n_response
            raise DataError(
                "cross-fitted NaturalCourseMean, PAR or PAF needs at least two of each "
                "response kind, "
                f"and the sample has {count} {kind}(s). Every partition leaves some training "
                "complement without one, so no fold count or random_state can fit the "
                f"response and outcome nuisances; {_IN_SAMPLE_NATURAL_COURSE_REMEDY}"
            )
        outcome = np.asarray(data.outcome, dtype=float)
        if data.family == "binomial":
            for value in (0.0, 1.0):
                count = int(np.count_nonzero(observed & (outcome == value)))
                if count < 2:
                    raise DataError(
                        "cross-fitted NaturalCourseMean, PAR or PAF needs at least two respondents "
                        f"with each outcome, and the sample has {count} respondent(s) "
                        f"with outcome {value:g}. Every partition leaves some training "
                        "complement without that outcome, so no fold count or random_state "
                        f"can fit the outcome regression; {_IN_SAMPLE_NATURAL_COURSE_REMEDY}"
                    )
        per_arm = _is_natural_course(data, estimands) and data.n_arms >= 3
        treatment = np.asarray(data.treatment, dtype=float)
        arms = np.asarray(data.arm_codes, dtype=float)
        if per_arm:
            for arm in arms:
                count = int(np.count_nonzero(observed & (treatment == arm)))
                if count < 2:
                    raise DataError(
                        "cross-fitted NaturalCourseMean with three or more arms needs at "
                        "least two respondents in each arm, and the sample has "
                        f"{count} respondent(s) in arm {data.arm_label(arm)}. Every "
                        "partition leaves some training complement without one, so no fold "
                        "count or random_state can fit the outcome regression; "
                        f"{_IN_SAMPLE_NATURAL_COURSE_REMEDY}"
                    )
        sample_gap = self._super_learner_sample_shortfall(data, fits_treatment=False)
        if sample_gap is not None:
            role, described, count = sample_gap
            raise DataError(
                "cross-fitted NaturalCourseMean, PAR or PAF cannot fit the "
                f"{role} learner: the sample "
                f"holds {count} {described}. "
                f"{_SUPER_LEARNER_INNER_SPLIT_RULE.format(role=role)} Collect more "
                "observations or use a learner without that inner split."
            )
        support: list[tuple[str, FloatArray | BoolArray, FloatArray | BoolArray]] = [
            ("response", observed, np.array([False, True])),
        ]
        if data.family == "binomial":
            support.append(("outcome", np.where(observed, outcome, -1.0), np.array([0.0, 1.0])))
        if per_arm:
            support.append(("responding arm", np.where(observed, treatment, -1.0), arms))
        for repeat, draw in enumerate(folds):
            gap = missing_training_support(draw, support)
            if gap is not None:
                fold, name, missing = gap
                if name == "response":
                    described = "respondent" if bool(missing[0]) else "nonrespondent"
                elif name == "responding arm":
                    described = f"respondent in arm {data.arm_label(float(missing[0]))}"
                else:
                    described = f"respondent with outcome {float(missing[0]):g}"
                raise DataError(
                    "cross-fitted NaturalCourseMean, PAR or PAF cannot fit its response "
                    "and outcome "
                    f"nuisances because repeat {repeat}, fold {fold}'s training complement "
                    f"contains no {described}. "
                    + _POST_DRAW_REMEDY.format(remedy=_IN_SAMPLE_NATURAL_COURSE_REMEDY)
                )
        complement_gap = self._super_learner_complement_shortfall(data, folds, fits_treatment=False)
        if complement_gap is not None:
            role, repeat, fold, described, count = complement_gap
            raise DataError(
                "cross-fitted NaturalCourseMean, PAR or PAF cannot fit the "
                f"{role} learner because repeat {repeat}, fold {fold}'s training "
                f"complement holds {count} {described}. "
                f"{_SUPER_LEARNER_INNER_SPLIT_RULE.format(role=role)} "
                + _POST_DRAW_REMEDY.format(remedy=_IN_SAMPLE_NATURAL_COURSE_REMEDY)
            )

    @property
    def _axis(self) -> ParameterAxis:
        """What this fit's parameters are indexed by, from which keyword was passed.

        Read off the declaration rather than off the data, so that asking a continuous
        fit for ``ate`` is refused by name instead of resolving to a report the treatment
        cannot support.  ``_validate_settings`` has already refused the keywords in
        combination, so at most one branch can be taken.
        """
        if self.learned_rule is not None:
            return "learned_rule"
        if self.effect_modification is not None:
            return "effect_modification"
        if self.msm is not None:
            return "msm"
        if self.policies:
            return "rr_tilt" if _all_tilts(self.policies) else "policy"
        if self.incremental:
            return "ipsi"
        if self.interventions:
            return "regime"
        return "arm"

    def _effect_modification_request(self) -> Sequence[str] | str | None:
        """The estimands to resolve: the declared scale's target on a projection fit.

        A conditional contrast's projection reports one target, the one its scale names, so
        its default is that target and a request for the other scale's is refused.

        Returns
        -------
        sequence of str, str or None
            The request :func:`~cleverly.targets.resolve_estimands` reads.

        Raises
        ------
        CapabilityError
            If ``estimands=`` names a target other than the declared scale's.
        """
        spec = self.effect_modification
        if spec is None:
            return self.estimands
        if self.estimands is None or self.estimands == "all":
            return (spec.target,)
        requested = (self.estimands,) if isinstance(self.estimands, str) else self.estimands
        other = [name for name in requested if name != spec.target]
        if other:
            raise CapabilityError(
                f"estimand(s) {list(other)} are not the target of this projection: "
                f"effect_modification declares scale={spec.scale!r}, which reports "
                f"{spec.target!r} alone.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "Declare the other scale on the EffectModification, or drop estimands=."
                ),
            )
        return tuple(requested)

    def _refuse_effect_modification_settings(self) -> None:
        """Refuse the settings a conditional contrast's projection does not compose with.

        Each is a keyword that names a different parameter axis.

        Raises
        ------
        CapabilityError
            For another axis keyword.
        ValueError
            For ``reference=``, which the declared pair replaces.
        """
        for keyword in ("msm", "interventions", "policies", "incremental", "learned_rule"):
            value = getattr(self, keyword)
            if value is not None and value != ():
                raise CapabilityError(
                    f"effect_modification= and {keyword}= cannot be combined: a conditional "
                    "contrast's projection is indexed by the terms of its basis, and "
                    f"{keyword}= declares a different parameter axis.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative="Fit them in separate fits.",
                )
        if self.reference is not None:
            raise ValueError(
                "reference= names the arm every contrast is taken against, and a conditional "
                "contrast declares its pair on the EffectModification (treatment=, "
                "reference=); drop reference= here."
            )

    def _check_incremental(self, data: CausalData) -> None:
        """Refuse what an incremental fit has no derivation for.

        An unsupported composition is refused by name; the arm-indexed estimands support
        both of these and are the thing to reach for.  A continuous treatment has no levels
        to tilt.  A scalar delta on a treatment with other than two levels (R1) and a
        mapping key that is not a level (R2) are refused here, before any learner.

        ``delta=`` used to be refused here too, on the grounds that a further mechanism in
        the outcome half of the covariate would be a different derivation and no oracle law
        covered it.  Both halves of that were wrong.  ``tests/discrete_law_mar.py`` is such
        a law, and taken to it the derivation *is* the same one with an extra factor:
        :math:`\\pi(A, W)` divides the outcome-side covariate and Kennedy's mechanism term
        is untouched, because :math:`q_\\delta` is a functional of :math:`P(A \\mid W)` and
        both :math:`A` and :math:`W` are recorded whatever happens to :math:`Y`.  What does
        change is the *guarantee*: see ``tests/unit/test_remainder_ipsi_mar.py``.
        """
        if not self.incremental:
            return
        if refusal := _incremental_pool_refusal(data):
            raise CapabilityError.from_refusal(refusal)
        refuse_continuous_tilt(data)
        for item in self.incremental:
            # R1 and R2 are declaration refusals: resolve every factor now, before a learner.
            # A list that mixes kinds is refused by `refuse_mixed_interventions`, not here.
            if isinstance(item, Incremental):
                item.factors(data.treatment_levels, subject=repr(data.treatment_name))
        if data.has_intermediate:
            raise CapabilityError(
                "incremental= and intermediate= are not combined. A point-treatment fit "
                "has one treatment node, and a controlled direct effect under a tilt "
                "needs a tilt node and a label node. docs/roadmap.md X57 tracks the "
                "redirection.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=(
                    "Fit it as a two-node plan: "
                    "IPSI(regimens=[DynamicRegimen('tilt, Z=z', (Incremental(delta), z))]), "
                    "fitted on the frame with treatment=[A, Z]. For a treatment with "
                    "more than two levels, declare Incremental({level: factor})."
                ),
            )

    def _check_policies(self, data: CausalData) -> None:
        """Refuse a policy the treatment cannot carry, and a dose with no policy declared.

        Both directions matter.  A policy reads the treatment that a unit received,
        :math:`d(A, W)`.  On a continuous treatment its density ratio is Equation (3) of
        Díaz, Williams, Hoffman and Schenck (2023); on a categorical one it is their discrete
        formula, and a policy must map levels to levels.  A risk-ratio tilt sets a binary
        treatment coded 0 and 1.  A ``Rule`` is :math:`d(W)`, a different policy.  A
        continuous treatment with no ``policies=`` has no estimand at all, since every
        registered arm-indexed target names a level it has none of.

        A policy with a data-tuned cap meets
        :func:`~cleverly.estimators._tuned_policies.refuse_tuned_compositions` first, and
        the declaration checks read it at the tuner fitted on every row.  Each fold map of
        a fold-average target is checked over every row when the fit evaluates it.
        """
        tuned = declares_tuned(self.policies)
        if declares_data_dependent(self.policies):
            refuse_tuned_compositions(self, data)
            # The in-sample support check fits caps before the nuisance folds are drawn.
            _check_policy_names(self.policies, data, self._realized_n_folds(data))
            if tuned and data.has_strata:
                arms = 0 if data.treatment_kind == "vector" else data.n_arms
                targets = resolve_estimands(self.estimands, data.family, arms, axis=self._axis)
                _check_point_names(self, data, targets, self._reference_policy())
        # The planned-fit preview stops before a tuner that fits a learner, so it leaves the
        # checks that read the tuned map to the fit (``PlannedFits.unpreviewed``).  A fitted
        # policy has no map before its per-fold fit calls, so the fit checks each returned
        # policy then (:meth:`_tuned_policies`), and the policies declared beside it here.
        deferred = tuned and self._defers_learned_tuners and learner_backed_tuners(self.policies)
        fixed = tuple(item for item in self.policies if not isinstance(item, FittedPolicy))
        if data.treatment_kind == "vector":
            # :meth:`_refuse_vector_compositions` admits joint policies only.  The
            # undeclared atoms (R-b4) and a declared component support are checked here,
            # before any learner (X40 parts (a) and (b)).
            # A tuned component is read at the tuner fitted on every row.
            if fixed and not deferred:
                preflight_vector_policies(
                    in_sample_policies(fixed, data) if tuned else fixed,
                    data,
                    ratio=self._route,
                    density_bins=self.density_bins,
                )
            return
        _check_tilt_treatment(self.policies, data)
        if not data.is_continuous_treatment and fixed:
            # A map on a categorical treatment must return levels; checked before any learner
            # rather than when the ratio is built (X156-F2).
            preflight_discrete_policies(fixed, data)
        if data.is_continuous_treatment and self.policies:
            # The declared support, the declared atoms and the undeclared-atom check, all
            # before any learner (X40 parts (a) and (b)).
            if fixed and not deferred:
                preflight_point_policies(
                    in_sample_policies(fixed, data) if tuned else fixed,
                    data,
                    ratio=self._route,
                    density_bins=self.density_bins,
                )
        elif data.treatment_support is not None or data.dose_atoms:
            raise DataError(
                "treatment_support= and dose_atoms= declare the dose a modified treatment "
                "policy moves, so they need policies=[...]"
            )
        if data.is_continuous_treatment and not self.policies and self.msm is None:
            # The suggested policy meets the X53 refusal of a cross-fitted fit with missing
            # outcomes, so that fit is told which fit estimates the natural course.  The
            # condition is the one ``_refuse_cross_fitted_missing_off_contract`` refuses on.
            in_sample = (
                " A cross-fitted fit with missing outcomes, declared with "
                f"{MISSING_OUTCOME_DECLARATION}, refuses a policy target (X53 in "
                "docs/roadmap.md). To estimate the natural course, "
                f"{_IN_SAMPLE_ARM_INDEXED_REMEDY}."
                if self._assessment_method == "tmle" and self.cross_fit and data.has_missing_outcome
                else ""
            )
            raise DataError(
                f"{data.treatment_name} was declared continuous, so an arm-indexed estimand "
                "names one fixed dose. The mean outcome under a fixed dose is not pathwise "
                "differentiable, so no regular estimator of it exists.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative=(
                    "Each of these pathwise-differentiable targets answers a different "
                    "question. policies=[Shift(0.5, cap=None)] is the mean outcome when every "
                    "received dose rises by 0.5, and Shift(0.0, cap=None) is the natural "
                    "course, whose mean is E[Y]. With every outcome observed and no "
                    "intermediate=, msm=MSM.linear(doses=[0.0, 0.5, 1.0]) projects the "
                    f"dose-response curve at those doses onto a line.{in_sample}"
                ),
            )

    def _reference_arm(
        self,
        data: CausalData,
        regimes: RegimeSet | None = None,
        policies: PolicySet | None = None,
    ) -> float:
        """The arm -- or regime, or shift -- code every contrast is taken against.

        On a regime or shift fit the contrasts are between *regimes* (or *shifts*), so
        ``reference=`` names one of them and the code returned indexes
        :class:`~cleverly.interventions.RegimeSet` or
        :class:`~cleverly.interventions.PolicySet`.  :meth:`_regimes` and
        :func:`~cleverly.estimators._nuisance.fit_nuisances` have already validated the
        name against what was declared, which is why this simply reads the code back.

        ``reference=None`` uses the lowest arm, which for a binary treatment is the
        control and so leaves ``ate`` meaning exactly what it always did.  Otherwise the
        value is matched against the treatment's *own* levels alone
        (:meth:`~cleverly.data.CausalData.arm_code`) -- pass ``"low"``, not ``1.0`` --
        because the codes are an encoding detail and the labels are what the caller wrote
        down.  A code is refused: on levels ``(-1, 0)`` a ``0`` is one arm's label and the
        other's code.  Levels sort in their natural order, which for strings is
        alphabetical, so the default reference on ``{"high", "low", "medium"}`` is
        ``"high"``; this argument is how to say otherwise.
        """
        if self.msm is not None:
            # Coefficients have no contrast reference; the config field is retained for
            # the shared result schema and is ignored on the MSM parameter axis.
            return 0.0
        if policies is not None:
            return policies.reference
        if regimes is not None:
            return regimes.reference
        if self.policies:
            # Resolved from the shift *names*, for the reason the regime branch gives.
            return self._reference_policy()
        if self.incremental:
            # Resolved from the tilt *names*, for the reason the regime branch gives.
            return self._reference_incremental()
        if self.learned_rule is not None:
            return self._reference_learned()
        if self.interventions:
            # Resolved from the regime *names* rather than from an evaluated RegimeSet,
            # so the config -- built before any nuisance is fitted -- can record it, and
            # so a mistyped reference fails before the fitting rather than after it.
            return self._reference_regime()
        if self.reference is None:
            return data.arm_codes[0]
        try:
            return data.arm_code(self.reference)
        except DataError as error:
            raise DataError(f"reference={error}") from None

    def _folds(self, data: CausalData, seed: int | None = None) -> Folds:
        """One draw of the split, from ``seed`` or from the plan's own.

        ``seed=None`` means "the plan's".  :meth:`_repeat_draws` always passes a concrete
        seed, because it resolves an undeclared seed before it draws.  An unstratified
        draw goes through :func:`~cleverly.learners.random_partition` inside
        :func:`make_folds`, so its :attr:`Folds.origin` records the seed.
        """
        plan = self.crossfit_plan(data)
        if not plan.cross_fit:
            return Folds.single(data.n)
        rw = data.replicates
        if rw is not None and rw.strata is not None:
            # Whole PSU groups dealt within design strata, V = min(n_folds, min_h n_h), which
            # meets Karim's (C2) balance (X2).
            assert data.cluster is not None
            drawn = plan.random_state if seed is None else seed
            return psu_balanced_folds(
                data.cluster,
                rw.strata,
                plan.n_folds,
                _fresh_seed() if drawn is None else int(drawn),
                positive=rw.positive,
            )
        return make_folds(
            data.n,
            plan.n_folds,
            stratify=self._fold_strata(data),
            cluster=data.cluster,
            random_state=plan.random_state if seed is None else seed,
        )

    def _realized_n_folds(self, data: CausalData) -> int:
        """The fold count of the splits a fit on ``data`` draws or is given, before it draws one.

        The support key holds this count (:func:`cleverly._support.point_key`), so it is the
        realized count and not ``n_folds``: the rows, the clusters, the design strata of a
        replicate design (:meth:`_folds`) or the phase-two flag of a two-phase design
        (:func:`~cleverly.estimators.two_phase.cohort_folds`) can cap the request. A frozen
        refit reads its frozen splits and a declared plan its own labels. ``1`` is an in-sample
        fit. The splits a repeated fit draws share one count; frozen splits need not, and this is
        then the smallest (:meth:`_realized_splits` gives each).
        """
        if self._frozen_folds is not None:
            return min(folds.n_folds for folds in self._frozen_folds)
        plan = self.crossfit_plan(data)
        if not plan.cross_fit:
            return 1
        if self.split_plan is not None:
            return self.split_plan.n_folds
        rw = data.replicates
        if rw is not None and rw.strata is not None:
            assert data.cluster is not None
            return psu_fold_count(data.cluster, rw.strata, plan.n_folds, positive=rw.positive)
        if data.two_phase is not None:
            stratify, cluster = data.two_phase.phase_two.astype(float), None
        else:
            stratify, cluster = self._fold_strata(data), data.cluster
        return resolve_n_folds(plan.n_folds, data.n, stratify, cluster=cluster, warn=False)

    def _realized_splits(self, data: CausalData) -> tuple[int | tuple[int, ...], int]:
        """The fold count and the number of splits a fit on ``data`` combines, for its support key.

        Copies of one frozen split are that split, whatever their fold labels
        (:func:`~cleverly.learners.crossfit.row_partition`), so only distinct partitions count.
        Frozen splits of different fold counts give the tuple of those counts, which no row
        measured.
        """
        folds, repeats = self._realized_n_folds(data), int(self.repeats)
        if self._frozen_folds is None:
            return folds, repeats
        counts = sorted({draw.n_folds for draw in self._frozen_folds})
        distinct = len({row_partition(draw) for draw in self._frozen_folds})
        return folds if len(counts) == 1 else tuple(counts), distinct

    def _validate_treatment_route(
        self, data: CausalData, estimands: tuple[str, ...], *, force_treatment: bool
    ) -> str | None:
        """Check the discrete classifier on the whole design before drawing any seeds."""
        if data.treatment_kind in ("continuous", "vector"):
            return None
        if not force_treatment and not self._plan_flags(data, estimands).get("fit_treatment", True):
            return None
        known = data.known_treatment is not None
        if known and divides_by_declaration(data):
            return None
        learner = self._resolve_learner(self.treatment_learner, task="classification")
        return validate_weighted_fit(
            screened_learner(learner, data, self.screen_treatment, self.min_retain),
            task="classification",
            groups=data.cluster is not None,
            units=design_row_units(data) is not None,
            required="tilt" if known else "ordinary" if np.ptp(data.weights) > 0 else None,
        )

    def _repeat_draws(
        self,
        data: CausalData,
        estimands: tuple[str, ...],
        *,
        force_treatment: bool = False,
        warn_unweighted: bool = False,
        levels: Sequence[float] = (),
    ) -> tuple[tuple[Folds, int], ...]:
        """Realize and validate all outer draws before fitting any nuisance model.

        Every realized draw also passes :meth:`_preflight_missing_outcome_folds` and
        :meth:`_preflight_training_support`, so each fit path that draws folds checks what
        its nuisances need from every training complement before its first learner fit.
        A fold-evaluated fit with baseline strata also passes
        :func:`~cleverly.estimators._strata.refuse_empty_stratum_folds`, which needs every
        stratum and every arm inside it in every validation fold.  Last, a fit of a working
        model passes :meth:`_preflight_projection_rank`, which reads ``levels``, the levels of
        the intermediate the draws serve.

        The supplied path first asks :meth:`SplitPlan.verify` whether the plan's generator
        record draws exactly these labels on these rows.  It then asks
        :meth:`SplitPlan.validate` whether the labels can serve these rows, and asks
        nothing else.  It does *not* compare the plan's fold count
        against :func:`resolve_n_folds`, which answers "how many folds could a generated
        stratified split make here" -- a question about a split nobody is generating.  A
        usable plan may hold more folds than that: the rarest stratum has to reach every
        training complement, not to appear once in every fold, and ``validate`` checks
        that property directly.  Declaration time rules out the one direction no cap can
        produce, more folds than declared, which ``SplitPlan._policy_refusal`` does.

        Every draw gets a concrete seed, the single-fold draw of ``cross_fit=False``
        included.  Under ``random_state=None``, :meth:`CrossFitPlan.seeds` returns ``None``
        per repeat, and this method replaces each one with a fresh seed from
        operating-system entropy.  The same seed then reaches the folds, the learners and
        the C-TMLE selection folds, and :attr:`RepeatFit.seed` records it on the result.
        A caller-declared seed passes through unchanged.
        """
        missing = self._validate_treatment_route(data, estimands, force_treatment=force_treatment)
        if warn_unweighted and missing is not None:
            _warn(
                f"{missing} does not accept sample_weight; fitting it unweighted. "
                "Observation weights will still be applied in the targeting step, but the "
                "nuisance fit ignores them.",
                UserWarning,
                stacklevel=3,
            )
        seeds = tuple(
            _fresh_seed() if seed is None else seed for seed in self.crossfit_plan(data).seeds()
        )
        if self._frozen_seeds is not None:
            if len(self._frozen_seeds) != len(seeds):
                raise DataError(
                    "frozen_seeds must hold one seed per repeat; "
                    f"got {len(self._frozen_seeds)} for {len(seeds)} repeat(s)"
                )
            seeds = self._frozen_seeds
        supplied = self.split_plan
        if self._frozen_folds is not None:
            folds = self._frozen_folds
            if len(folds) != len(seeds) or any(draw.n != data.n for draw in folds):
                raise DataError(
                    "frozen_folds must hold one split of the refit's rows per repeat; "
                    f"got {len(folds)} split(s) for {len(seeds)} repeat(s)"
                )
        elif supplied is None:
            folds = tuple(self._folds(data, seed) for seed in seeds)
        else:
            # The record check comes first: labels the recorded generator does not draw
            # are refused whatever support they would give.
            supplied.verify(n=data.n, cluster=data.cluster)
            stratify = self._fold_strata(data)
            folds = supplied.validate(
                n=data.n,
                cluster=data.cluster,
                treatment=None if _has_no_arms(data) else data.treatment,
                stratify=stratify,
                source_fingerprint=data_fingerprint(data),
            )
        self._refuse_few_folds(data, folds)
        if self.replicate_variance == "refit" and not all(draw.is_single for draw in folds):
            # ``cross_fit=False`` passed the configuration check, and a split given to ``refit``
            # cross-fits all the same.
            raise CapabilityError.from_refusal(
                replace(CROSS_FIT_REFIT_REFUSAL, alternative=REFIT_SPLIT_ALTERNATIVE)
            )
        self._preflight_cluster_validation_folds(data, folds)
        if self.cluster_variance == "jackknife" and data.cluster is not None:
            # The jackknife holds this split fixed, so every fold must keep a positive-mass
            # cluster after any one removal. The check reads the drawn labels, not J < 2V.
            weights = data.weights if data.is_weighted else None
            for draw in folds:
                if draw.is_single:
                    continue
                refusal = jackknife_fold_refusal(
                    data.cluster, weights, draw.assignment, draw.n_folds
                )
                if refusal is not None:
                    raise CapabilityError.from_refusal(refusal)
            # few-cluster-floor-stacked admits the stacked jackknife from 10 clusters (X54
            # (j)); every other cross-fitted scheme is refused with the configuration.
            refusal = jackknife_count_refusal(
                "tmle_stacked" if self.cross_fit else None,
                len(positive_mass_clusters(data.cluster, weights)),
            )
            if refusal is not None:
                raise CapabilityError.from_refusal(refusal)
        if self.cv_evaluation:
            # The fold-evaluated stratum estimate needs every stratum, and every arm inside
            # it, in every validation fold of every draw (X28).
            refuse_empty_stratum_folds(data, folds)
        self._refuse_folds_without_a_value(
            data, estimands, folds, learned=self.learned_rule is not None
        )
        # The identification refusal comes before the fold preflights, whose shortfall
        # messages name the in-sample fit as a remedy that this case does not have.
        self._refuse_arm_without_respondent(data, estimands)
        self._preflight_missing_outcome_folds(data, estimands, folds)
        self._check_arm_weights(data, estimands, folds=folds)
        self._preflight_training_support(data, estimands, folds)
        self._refuse_constant_binary_outcome(data, estimands)
        self._preflight_projection_rank(data, folds, levels)
        return tuple(zip(folds, seeds, strict=True))

    def _kept_estimator(self) -> TMLE:
        """The estimator a result keeps: this one, at its class's fold rule.

        An internal fit lifts the fold floor on its own copy. A user's refit meets it again.
        """
        if "_exempt_fold_floor" not in vars(self):
            return self
        kept = copy.copy(self)
        del kept._exempt_fold_floor
        return kept

    def _refuse_few_folds(self, data: CausalData, folds: Sequence[Folds]) -> None:
        """Refuse one split of two to four folds, unless a study measured the construction (X310).

        Fold targeting with fold evaluation was measured at two folds and passes
        (``fold-targeted-cvtmle``).  So does a count that the strata of a replicate design cap,
        when at least :data:`~cleverly.learners.crossfit.MIN_SINGLE_SPLIT_FOLDS` folds were
        declared: ``replicate-weight-tmle`` measured it.
        """
        fold_targeted = self.cv_evaluation and self.targeting_scheme == "fold"
        if self._exempt_fold_floor or fold_targeted:
            return
        design = data.replicates is not None and data.replicates.strata is not None
        drawn = self.split_plan is None and self._frozen_folds is None
        if design and drawn and self.n_folds >= MIN_SINGLE_SPLIT_FOLDS:
            return
        refuse_few_folds(
            folds,
            estimator=type(self).__name__,
            in_sample=_IN_SAMPLE_REMEDY if self.learned_rule is None else LEARNED_RULE_IN_SAMPLE,
        )

    def _refuse_folds_without_a_value(
        self,
        data: CausalData,
        estimands: Sequence[str],
        folds: Sequence[Folds],
        *,
        learned: bool = False,
    ) -> None:
        """Check every draw before fitting. Only a fit records each learned rule's value."""
        by_fold = self.cv_evaluation or self.targeting_scheme == "fold"
        if not self.cross_fit or not (by_fold or learned):
            return
        stems = {parameter_stem(name) for name in estimands}
        targets = [name for name in ("att", "atc") if name in stems]
        empty: list[str] = []
        missing: list[str] = []
        for repeat, draw in enumerate(folds):
            if draw.is_single:
                continue
            multiple = len(folds) > 1
            tests = [test for _, test in draw]
            without = weightless_folds(data.weights, tests, repeat if multiple else None)
            empty.extend(without.values())
            if not (by_fold and targets):
                continue
            for index, test in enumerate(tests):
                if index in without:
                    continue
                shares = [
                    arm_share(data.treatment, data.weights, arm, mask=test)
                    for arm in data.arm_codes
                ]
                if all(0.0 < share < 1.0 for share in shares):
                    continue
                # If one share rounds to one, the other arms together are too small.
                rounded = max(shares) >= 1.0
                arms = [
                    data.arm_label(arm)
                    for arm, share in zip(data.arm_codes, shares, strict=True)
                    if share <= 0.0 or (rounded and share < 1.0)
                ]
                fold = f"validation fold {index}" + (f" of repeat {repeat}" if multiple else "")
                missing.append(
                    f"{fold} gives arm(s) {arms} a share of its weight that is 0 or too small "
                    "to tell from 0"
                    if data.is_weighted
                    else f"{fold} holds no row in arm(s) {arms}"
                )
        if empty and (self.cv_evaluation or learned):
            reason = (
                "cv_evaluation=True averages one estimate from every validation fold"
                if self.cv_evaluation
                else "a cross-fitted learned rule reports the value of the rule of every fold"
            )
            raise _WeightlessFoldError(
                f"{reason}, and {'; '.join(empty)}. Drop the rows of weight 0 before the fit, "
                "or use fewer folds (n_folds=), so that every fold keeps several rows."
            )
        if missing:
            setting = "cv_evaluation=True" if self.cv_evaluation else 'targeting_scheme="fold"'
            names = " and ".join(targets)
            raise DataError(
                f"{setting} reads the arm shares of every validation fold for {names}, and "
                f"{'; '.join(missing)}. Use fewer folds (n_folds=), leave out {names}, or use "
                'the pooled update and the stacked report (targeting_scheme="pooled", '
                "cv_evaluation=False)."
            )

    def _preflight_projection_rank(
        self, data: CausalData, folds: Sequence[Folds], levels: Sequence[float]
    ) -> None:
        """Refuse a working model whose projection or targeting update is not identified.

        It returns at once without ``msm=`` or ``effect_modification=``.  Evaluating the model
        runs the rank check of the whole sample first
        (:func:`~cleverly.msm.check_projection_rank`), and
        :func:`~cleverly.estimators._projection_rank.refuse_unidentified_projection` makes the
        checks that read the observation weights, the received treatment and the folds.
        """
        rows = projection_rows(self, data)
        if rows is not None:
            refuse_unidentified_projection(
                rows, data, folds, by_fold=self._updates_by_fold, levels=levels
            )

    @property
    def _updates_by_fold(self) -> bool:
        """Whether each validation fold solves its own targeting update."""
        return self.targeting_scheme == "fold" and self.cross_fit

    def _check_arm_weights(
        self,
        data: CausalData,
        estimands: Sequence[str],
        *,
        folds: Sequence[Folds] = (),
        split: str = "repeat {repeat}, outer",
        require_present: bool = False,
    ) -> None:
        """Refuse a requested arm held only by rows of weight zero.

        The first pass checks the sample and strata. A split pass checks training
        complements. A complement loses all weight on an arm exactly when every
        positive row of that arm shares one validation fold. Structural absences
        and missing responses retain their separate checks.
        """
        if not data.has_arms or (not require_present and not np.any(data.weights == 0)):
            return
        stems = set(estimands) - {NATURAL_COURSE_TARGET}
        if not stems:
            return
        positive = data.weights > 0
        if data.has_missing_treatment:
            positive &= data.treatment_recorded

        def reads(arm: float, scope: BoolArray) -> bool:
            if stems <= {"ey0", "ey1"}:
                return f"ey{int(arm)}" in stems
            if self.effect_modification is not None:
                return arm in _resolve_pair(self.effect_modification, data)
            if stems <= {"ey_regime", "ate_regime"} and self.interventions:
                density = np.asarray(RegimeSet.evaluate(self.interventions, data).values)
                return bool(np.any(density[scope & positive, int(arm), :] > 0))
            if (
                self.policies
                and not _all_tilts(self.policies)
                and not declares_fitted(self.policies)
            ):
                return discrete_policy_reads(self.policies, data, scope & positive, arm)
            return True

        def refuse(arm: float, where: str) -> None:
            raise _WeightlessArmError(
                f"No row with positive weight has treatment arm {data.arm_label(arm)!r} "
                f"in {where}. Delete the zero-weight rows of that arm or give them positive weight."
            )

        for arm in data.arm_codes:
            held = data.treatment == arm
            if data.has_missing_treatment:
                held &= data.treatment_recorded
            if not require_present and not np.any(held & ~positive):
                continue
            supported = held & positive
            everyone = np.ones(data.n, dtype=bool)
            if folds:
                for repeat, draw in enumerate(folds):
                    if draw.is_single:
                        continue
                    labels = np.unique(draw.assignment[supported])
                    if (
                        labels.size == 1
                        and np.any(held & (draw.assignment != labels[0]))
                        and reads(arm, everyone)
                    ):
                        refuse(
                            arm,
                            f"the training rows of {split.format(repeat=repeat)} fold {labels[0]}",
                        )
                    if data.strata is not None and self._uses_corrections(data):
                        # Reduced regressions train on respondents within each stratum.
                        for code in range(data.n_strata):
                            scope = data.strata == code
                            eligible = scope & held & data.observed
                            local = np.unique(draw.assignment[eligible & positive])
                            if (
                                local.size == 1
                                and np.any(eligible & (draw.assignment != local[0]))
                                and reads(arm, scope)
                            ):
                                refuse(
                                    arm,
                                    f"baseline stratum {data.stratum_label(code)} in "
                                    f"the training rows of {split.format(repeat=repeat)} "
                                    f"fold {local[0]}",
                                )
                continue
            if require_present and not np.any(held):
                raise DataError(
                    f"No positive-weight row in arm {data.arm_label(arm)}. "
                    "Its targeting score is unidentified."
                )
            if not np.any(supported) and reads(arm, everyone):
                refuse(arm, "the sample")
            if data.strata is not None:
                for code in range(data.n_strata):
                    scope = data.strata == code
                    if require_present and not np.any(scope & held):
                        raise DataError(
                            f"No positive-weight row in arm {data.arm_label(arm)} in stratum "
                            f"{data.stratum_label(code)}. Its targeting score is unidentified."
                        )
                    if np.any(scope & held) and not np.any(scope & supported) and reads(arm, scope):
                        refuse(arm, f"baseline stratum {data.stratum_label(code)}")

    def _refuse_arm_without_respondent(self, data: CausalData, estimands: Sequence[str]) -> None:
        """Refuse a missing-outcome fit that reads an arm with no observed outcome (X152-F4).

        With missing outcomes every route reads ``E(Y | A = a, W, Delta = 1)`` or
        ``1 / P(Delta = 1 | A = a, W)`` at each arm ``a`` it reports (the natural-course
        mean reads every arm a row takes). An arm that holds positive-weight rows but no
        positive-weight respondent leaves both unidentified: the outcome regression
        extrapolates to it from the other arms and the response probability there is zero,
        which ``nuisance_bound`` would only clip. The cross-fitted preflights refuse such a
        sample for their own reason (a training complement without the arm); this check
        states the identification failure for every draw, the in-sample fit included,
        before any learner and before those preflights, whose remedy (fit in sample) this
        sample does not have. The whole sample reads the arms of
        :meth:`_intermediate_arms_read`, and so does each baseline stratum (``ey1`` reads arm
        1 alone there too; a known regime reads the arms with positive density on that
        stratum's rows). An arm with no positive-weight row in a scope is not read there (a
        stratum without an arm meets ``absent_arm_error``).

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.

        Raises
        ------
        DataError
            If an arm the fit reads holds positive-weight rows but no positive-weight
            respondent, in the sample or in a baseline stratum.
        """
        if (
            not data.has_missing_outcome
            or data.has_intermediate
            or data.treatment_kind == "vector"
            or data.is_continuous_treatment
        ):
            # The intermediate's cell refusal (`_refuse_absent_cells`) already counts
            # respondents in each (arm, Z = z) cell; a treatment without arms has none.
            return
        rows = np.asarray(data.weights, dtype=float) > 0.0
        if data.has_missing_treatment:
            rows &= np.asarray(data.treatment_recorded, dtype=bool)
        respondents = rows & np.asarray(data.observed, dtype=bool)
        treatment = np.asarray(data.treatment, dtype=float)
        arms_read = self._intermediate_arms_read(data, estimands)
        scopes: list[tuple[BoolArray, Sequence[float], int | None]] = [
            (np.ones(data.n, dtype=bool), arms_read, None)
        ]
        if data.has_strata:
            assert data.strata is not None
            stems = set(estimands)
            density = (
                np.asarray(RegimeSet.evaluate(self.interventions, data).values)
                if stems and stems <= {"ey_regime", "ate_regime"} and self.interventions
                else None
            )
            for code in range(data.n_strata):
                in_stratum = np.asarray(data.strata == code, dtype=bool)
                # A stratum reads the arms the whole fit reads; a known regime reads only the
                # arms it gives positive density on that stratum's rows.
                stratum_arms = (
                    arms_read
                    if density is None
                    else tuple(
                        float(arm)
                        for index, arm in enumerate(data.arm_codes)
                        if np.any(density[in_stratum, index, :] > 0.0)
                    )
                )
                scopes.append((in_stratum, stratum_arms, code))
        for scope, arms, scope_code in scopes:
            for arm in arms:
                in_arm = scope & rows & (treatment == float(arm))
                if not np.any(in_arm) or np.any(in_arm & respondents):
                    continue
                label = data.arm_label(arm)
                where = (
                    "the sample"
                    if scope_code is None
                    else f"baseline stratum {data.stratum_label(scope_code)}"
                )
                raise DataError(
                    f"the fit reads E({data.outcome_name} | {data.treatment_name} = {label}, W) "
                    f"among respondents, and {where} holds "
                    f"{int(np.count_nonzero(in_arm))} positive-weight row(s) with "
                    f"{data.treatment_name} = {label}, none with an observed outcome. The "
                    "outcome regression would extrapolate to that arm from the others and the "
                    "response probability there is zero, so no estimate of this target is "
                    "identified from the sample. Collect outcomes in that arm, or request a "
                    "target that does not read it."
                )

    def _refuse_constant_binary_outcome(self, data: CausalData, estimands: Sequence[str]) -> None:
        """Refuse a binary outcome with one value on every row the outcome learner fits.

        Such a sample has no outcome regression to learn: a classifier needs two classes,
        and a learner that accepts one class returns the constant without the fit having
        estimated anything. The cross-fitted preflights refuse the same sample under their
        own contracts, because every training complement would hold one value; this check
        states it for every draw, the in-sample fit included, before any learner. A fit
        that fits no outcome regression (the complete-outcome natural-course mean,
        ``AdaptiveIPTW``) is not refused: the natural-course mean of a constant outcome is
        that constant. When the constant is zero and the attributable fraction is requested,
        the message first says that the fraction is undefined at zero observed risk, a
        reason no learner could repair.

        Parameters
        ----------
        data : CausalData
            The prepared data.
        estimands : sequence of str
            The resolved targets.

        Raises
        ------
        DataError
            If the outcome is binary and takes one value on the rows its learner fits.
        """
        if data.family != "binomial" or not self._plan_flags(data, estimands).get(
            "fit_outcome", True
        ):
            return
        rows = np.asarray(data.observed, dtype=bool) & (np.asarray(data.weights) > 0.0)
        if data.has_missing_treatment:
            rows &= np.asarray(data.treatment_recorded, dtype=bool)
        values = np.unique(np.asarray(data.outcome, dtype=float)[rows])
        if values.size != 1:
            return
        # An outcome that is zero on every fitted row has zero observed risk, so the
        # attributable fraction divides by zero whatever a regression would return. Name that
        # first: it is the reason no learner or larger library could repair.
        fraction = (
            "paf is undefined: the observed outcome risk E[Y] is zero, and the attributable "
            "fraction 1 - E[Y^a0]/E[Y] divides by it. Also, "
            if values[0] == 0.0 and "paf" in estimands
            else ""
        )
        raise DataError(
            f"{fraction}the binary outcome {data.outcome_name!r} is {values[0]:g} on every row "
            "the outcome regression is fitted on, so there is no outcome regression to learn: "
            "a classifier needs both outcome values. Collect observations with outcome "
            f"{1.0 - values[0]:g}. Requested alone, the natural-course mean "
            "NaturalCourseMean() of a complete outcome needs no outcome regression and "
            "reports the constant."
        )

    def _preflight_cluster_validation_folds(self, data: CausalData, folds: Sequence[Folds]) -> None:
        """Refuse a fold-wise split with fewer than two positive-mass clusters in a fold.

        Two settings evaluate each validation fold on its own. ``cv_evaluation=True`` takes
        the centred variance of the cluster totals inside each fold
        (:func:`~cleverly.inference.cluster.cross_validated_variance`), and
        ``targeting_scheme="fold"`` builds each fold's estimate with a cluster-robust
        variance of its own rows. Both need two positive-mass clusters per validation fold.
        The check reads every realized or supplied draw before the first learner.
        :func:`~cleverly.learners.crossfit.random_partition` deals the clusters into
        near-equal label counts. Zero-mass clusters do not supply an independent total, so
        the check counts positive weight mass in each realized fold.
        """
        fold_targeting = self.targeting_scheme == "fold"
        if not (self.cv_evaluation or fold_targeting) or data.cluster is None:
            return
        setting = "cv_evaluation=True" if self.cv_evaluation else 'targeting_scheme="fold"'
        stacked = (
            "the stacked report (cv_evaluation=False, CrossFitting(fold_evaluation=False))"
            if self.cv_evaluation
            else 'one pooled fluctuation (targeting_scheme="pooled")'
        )
        weights = data.weights if data.is_weighted else None
        for draw in folds:
            if draw.is_single:
                continue
            for fold, (_, test) in enumerate(draw):
                held = fewest_clusters(
                    data.cluster[test], weights=None if weights is None else weights[test]
                )
                if held < 2:
                    n_clusters = fewest_clusters(data.cluster, weights=weights)
                    mass_clause = " with positive weight mass" if data.is_weighted else ""
                    raise CapabilityError(
                        f"{setting} needs at least 2 clusters{mass_clause} "
                        "in every validation fold, "
                        "because each fold's variance compares cluster totals inside the "
                        f"fold. This split puts {n_clusters} clusters{mass_clause} "
                        f"into {draw.n_folds} "
                        f"folds, and fold {fold} holds {held}.",
                        reason=RefusalReason.INVALID_DECLARATION,
                        alternative=(
                            f"Request at most {n_clusters // 2} folds "
                            f"(CrossFitting(n_folds=...)), or use {stacked}."
                        ),
                    )

    def _resolve_learner(
        self,
        spec: Learner | None,
        *,
        task: Task,
        fallback: Learner | None = None,
        seed: int | None = None,
    ) -> Learner:
        """Turn a learner specification into a fitted-per-fold estimator.

        ``seed`` is the draw's, under the same convention :meth:`_folds` uses: ``None``
        means "the estimator's own ``random_state``".  It reaches the Super Learner's
        *inner* split, so a repeat redraws the whole nested cross-validation rather than
        only the outer one -- which is what makes ``repeats=R`` a median over the
        randomised procedure instead of over one stage of it.
        """
        return resolve_learner(
            spec,
            task=task,
            n_folds=self.learner_folds,
            random_state=self.random_state if seed is None else seed,
            fallback=fallback,
        )

    def _fit_nuisances(
        self,
        data: CausalData,
        folds: Folds,
        scaler: OutcomeScaler,
        intermediate_value: float | None,
        extra_levels: Sequence[float] = (),
        seed: int | None = None,
        companion: CausalData | None = None,
        fit_treatment: bool = True,
        fit_treatment_observation: bool = True,
        fit_outcome: bool = True,
        fit_missingness: bool = True,
    ) -> NuisanceEstimates:
        outcome_task: Task = "classification" if data.family == "binomial" else "regression"
        msm: MSMSet | Callable[[], MSMSet] | None = self._msm_later(data)
        contrast = (
            None
            if self.effect_modification is None
            else EffectModificationSet.evaluate(self.effect_modification, data)
        )
        if contrast is not None:
            # Here and not in the preflight, so every repeat and every bootstrap replicate
            # meets the rule on its own rows (R7-strata-rank of the P1 plan).
            check_stratified_projection_rank(contrast, data)
        # A data-tuned cap is fitted here, on the realised split and before any learner
        # (X40 part (e)), and the expanded policies are what the nuisances evaluate.
        tuned = self._tuned_policies(data, folds)
        reference = None if self.reference is None else str(self.reference)
        estimates = fit_nuisances(
            data,
            outcome_learner=self._resolve_learner(
                self.outcome_learner, task=outcome_task, seed=seed
            ),
            treatment_learner=self._resolve_learner(
                self.treatment_learner, task="classification", seed=seed
            ),
            missingness_learner=(
                self._resolve_learner(
                    self.missingness_learner,
                    task="classification",
                    fallback=self.treatment_learner,
                    seed=seed,
                )
                if (data.has_missing_outcome and fit_missingness) or data.has_missing_treatment
                else None
            ),
            intermediate_learner=(
                self._resolve_learner(
                    self.intermediate_learner,
                    task="classification",
                    fallback=self.treatment_learner,
                    seed=seed,
                )
                if data.has_intermediate
                else None
            ),
            folds=folds,
            scaler=scaler,
            intermediate_value=intermediate_value,
            extra_levels=extra_levels,
            screen_treatment=self.screen_treatment,
            min_retain=self.min_retain,
            policies=self.policies if tuned is None else tuned.expanded,  # type: ignore[arg-type]
            policy_reference=reference if tuned is None else None,
            policy_by_fold=None if tuned is None else tuned.by_fold,  # type: ignore[arg-type]
            probe_doses=None if tuned is None else tuned.probe_doses,
            incremental=self.incremental,
            incremental_reference=None if self.reference is None else str(self.reference),
            density_bins=self.density_bins,
            policy_ratio=self._route,
            msm=msm,
            companion=companion,
            n_jobs=self.n_jobs,
            fit_treatment=fit_treatment,
            fit_treatment_observation=fit_treatment_observation,
            fit_missingness=fit_missingness,
            outcome_by_arm=self.outcome_by_arm,
            fit_outcome=fit_outcome,
            fold_plug_in_rules=self._reads_fold_plug_in_rules(),
            fold_effect_spread=(
                self._reads_fold_plug_in_rules()
                and self._allows_for_regret(data)
                and not folds.is_single
            ),
        )
        if tuned is not None:
            assert estimates.policies is not None
            evaluated = estimates.policies
            estimates = replace(
                estimates,
                policies=tuned.finish(evaluated, estimates.outcome_probes, data, reference),
                # With an intermediate, each level's tuning term reads the regression at
                # that level (X75 part (d)); ``at_level`` swaps the level's set in.
                policies_by_level={
                    level: tuned.finish(evaluated, probes, data, reference)
                    for level, probes in estimates.outcome_probes_by_level.items()
                },
            )
        if estimates.policies is not None and "density" in estimates.diagnostics:
            # Only now are expanded fitted maps back in their declared arm order.
            estimates = replace(
                estimates,
                policies=replace(
                    estimates.policies,
                    _map_records=_policy_records(self.policies),
                    _density_route=(
                        density_learner_kind(self.treatment_learner),
                        point_splitting(self),
                        "rule" if self.density_bins is None else self.density_bins,
                    ),
                ),
            )
        # Evaluated once and carried with the fits, so that every reuse -- retarget, and
        # so the truncation curve, the MNAR tilt, the omitted-variable bound -- targets
        # the regimes and the working model this fit declared, without re-running the
        # caller's rules or its design.
        # A plug-in learned rule moves the fold rules into its regime set, so the nuisances
        # do not carry a second copy.
        plug_in_pairs = self._plug_in_pairs(data, estimates, seed)
        regimes_by_level: dict[float, RegimeSet] = {}
        regimes: RegimeSet | None
        if self.learned_rule is not None and data.has_intermediate:
            # X11 (j): the rule at Z = z is learned from the outcome regression at (a, z), so
            # each level gets its own fold rules and regime set; ``at_level`` swaps them.
            # The level fits share every model, so the levels' rules come from one fold loop.
            for level in estimates.outcome_by_level:
                at_level = estimates.at_level(level)
                regimes_by_level[level] = cast(
                    "RegimeSet",
                    self._regimes(
                        data, at_level, seed=seed, plug_in_pairs=plug_in_pairs.get(level)
                    ),
                )
            primary = check_level(cast("float", intermediate_value))
            regimes = regimes_by_level[primary]
        else:
            regimes = self._regimes(
                data, estimates, seed=seed, plug_in_pairs=plug_in_pairs.get(None)
            )
        working_model = estimates.msm
        if working_model is not None and working_model.continuous and estimates.density is not None:
            # The rule is a pure function of the declaration and the bins the density reads:
            # the precheck drew it before any learner, and the deferred build drew it again.
            check_density_breaks(working_model, np.asarray(getattr(estimates.density, "edges", ())))
        return replace(
            estimates,
            regimes=regimes,
            regimes_by_level=regimes_by_level,
            msm=working_model,
            effect_modification=contrast,
            fold_plug_in_rules=None,
            fold_plug_in_rules_by_level={},
            fold_effect_spread=None,
            fold_effect_spread_by_level={},
        )

    def _tuned_policies(self, data: CausalData, folds: Folds) -> PointTunedPolicies | None:
        """Every tuned cap fitted on the draw's split, with each fold's map checked.

        ``None`` when no policy is declared or none is tuned.  :meth:`_fit_nuisances` and
        :meth:`_planned_fits` call it; the preview only where no tuner fits a learner.
        """
        tuned = resolve_point_policies(self.policies, data, folds) if self.policies else None
        if tuned is not None:
            # Each fold's map, and each fold-average component, meets R-a1, R-b1 and R-b3
            # before any learner, as the map at theta_n did in ``fit``.  A fitted policy's
            # returned policies meet here every check a declared policy meets in
            # ``_check_policies`` (X75 part (e)).
            _refuse_mixed_tilts(tuned.expanded)
            _check_tilt_treatment(tuned.expanded, data)
            if data.treatment_kind == "vector":
                preflight: Any = preflight_vector_policies
            elif data.is_continuous_treatment:
                preflight = preflight_point_policies
            else:
                preflight = None
            for fold_policies in (tuned.expanded, *(tuned.by_fold or ())):
                if preflight is not None:
                    preflight(
                        fold_policies, data, ratio=self._route, density_bins=self.density_bins
                    )
        return tuned

    def _reads_fold_plug_in_rules(self) -> bool:
        """Whether the nuisance fit evaluates every fold's plug-in rule at every row.

        A plug-in learned-rule fit stores the rule of every fold at every row in its regime
        set (:func:`~cleverly.interventions.learned.learned_rule_treat`), which the
        omitted-variable bound reads.  A frozen rule learns nothing, and a rule learner
        evaluates its own fold rules.
        """
        rule = self.learned_rule
        return (
            rule is not None and rule.loss == "plug_in" and not isinstance(rule, FrozenLearnedRule)
        )

    def _allows_for_regret(self, data: CausalData) -> bool:
        """Whether the fit's intervals allow for the regret of its learned rules (X331).

        A fit of the value of the optimal rule on two arms.  With more arms the regret has no
        estimate, and the value of the learned rules has no regret to allow for.
        """
        return optimal_rule_requested(self) and data.n_arms == 2

    def _plug_in_pairs(
        self, data: CausalData, estimates: NuisanceEstimates, seed: int | None
    ) -> dict[float | None, np.ndarray | PairFitError]:
        """The plug-in rule fitted without each pair of folds, by intermediate level.

        Empty on a fit that needs none: no plug-in rule to learn,
        ``LearnedRule(fold_covariance=False)``, or fewer than three folds.  A pair that cannot
        be fitted gives its :class:`~cleverly.inference.fold_covariance.PairFitError` at every
        level, since the levels share every model.
        """
        if not self._fits_rule_pairs(estimates.folds) or not self._reads_fold_plug_in_rules():
            return {}
        levels: tuple[float | None, ...] = (
            tuple(estimates.outcome_by_level) if data.has_intermediate else (None,)
        )
        task: Task = "classification" if data.family == "binomial" else "regression"
        try:
            return dict(
                fit_pair_rules(
                    data,
                    estimates.folds,
                    estimates.scaler,
                    outcome_learner=self._resolve_learner(
                        self.outcome_learner, task=task, seed=seed
                    ),
                    levels=levels,
                    outcome_by_arm=self.outcome_by_arm,
                    n_jobs=self.n_jobs,
                )
            )
        except PairFitError as error:
            return dict.fromkeys(levels, error)

    def _msm(self, data: CausalData) -> MSMSet | None:
        """The declared working model evaluated on ``data``, or ``None`` if none was."""
        if self.msm is None:
            return None
        return MSMSet.evaluate(self.msm, data, density_bins=self.density_bins)

    def _msm_later(self, data: CausalData) -> MSMSet | Callable[[], MSMSet] | None:
        """The working model as :func:`fit_nuisances` takes it.

        On a continuous dose its every refusal runs now, before any learner
        (:meth:`MSMSet.precheck`), and its arrays are built by the returned callable, which
        :func:`fit_nuisances` calls once the treatment mechanism has returned: the arrays
        and the density's hazard table are never held at once, as the memory guard's
        mechanism phase counts them (X142 9z D1).  A discrete working model is evaluated
        now.
        """
        if self.msm is None:
            return None
        if not data.is_continuous_treatment:
            return MSMSet.evaluate(self.msm, data, density_bins=self.density_bins)
        MSMSet.precheck(self.msm, data, density_bins=self.density_bins)
        # Built through :meth:`_msm`, the one place a fit's working model is evaluated; it
        # draws the same rule again from the declaration and the bins, reading no learner.
        return cast("Callable[[], MSMSet]", partial(self._msm, data))

    def _regimes(
        self,
        data: CausalData,
        estimates: NuisanceEstimates,
        *,
        seed: int | None = None,
        plug_in_pairs: np.ndarray | PairFitError | None = None,
    ) -> RegimeSet | None:
        """The regimes of this fit on ``data``, or ``None`` for an arm-indexed fit.

        A learned-rule fit learns its fold-local rule here
        (:func:`~cleverly.interventions.learned.learned_rule_treat`).  The plug-in rule reads
        the cross-fitted outcome regression in ``estimates``: row ``i`` of fold ``v`` carries
        the prediction of the model fitted on the complement of ``v``.  A pseudo-outcome
        loss fits its rule learner inside each training fold, from an inner cross-fit
        (:meth:`_inner_rule_nuisances`) seeded from the draw's ``seed``.  Every other fit
        evaluates its declared regimes on ``data`` and ignores ``estimates``.
        ``plug_in_pairs`` is the entry of :meth:`_plug_in_pairs` at the level of ``estimates``.
        """
        if self.learned_rule is not None:
            if seed is None:
                seed = self.random_state
            if seed is None and self.learned_rule.loss != "plug_in":
                raise RuntimeError(
                    "a learned-rule fit with a rule learner reached its rule without a draw "
                    "seed. This is a defect in cleverly: every draw of TMLE carries one."
                )
            learning: Any = {
                "fit_inner": partial(self._inner_rule_nuisances, scaler=estimates.scaler),
                "g_bounds": self._rule_g_bounds(data),
                "seed": 0 if seed is None else int(seed),
                "alpha": self.alpha,
            }
            treat, margin, fold_rules, spread = learned_rule_treat(
                data, estimates, self.learned_rule, **learning
            )
            if fold_rules is not None:
                # The diagonal at fit time, so a defect surfaces here and not at the bound.
                check_fold_rules(fold_rules, treat, estimates.folds, n_arms=data.n_arms)
            pairs, gap = learned_rule_pairs(
                data, estimates, self.learned_rule, treat, plug_in=plug_in_pairs, **learning
            )
            if gap is not None:
                _warn(
                    "The variance of the learned rule's value leaves out the covariance "
                    f"between folds: {gap}. The interval can be too short where effects are "
                    "small.",
                    UserWarning,
                    stacklevel=2,
                )
            # Known regimes beside the rule (X11 (c)) are more columns of the same set, on
            # the same folds; the fold rules and the margin stay on the learned column 0.
            known = RegimeSet.evaluate(self.interventions, data) if self.interventions else None
            return _learned_rule_regimes(
                treat,
                self.learned_rule.name,
                margin,
                fold_rules,
                known=known,
                reference=self._reference_learned(),
                n_arms=data.n_arms,
                spread=spread if self._allows_for_regret(data) else None,
                pair_rules=pairs,
            )
        if not self.interventions:
            return None
        reference = None if self.reference is None else str(self.reference)
        return RegimeSet.evaluate(self.interventions, data, reference=reference)

    def _rule_g_bounds(self, data: CausalData) -> tuple[float, float]:
        """The truncation bounds of the rule learner's pseudo-outcome: the fit's ``g_bounds``.

        The same resolution as :meth:`_config`'s ``g_bounds``, which ``result.config``
        records, at the full sample's effective size, not at the size of a training fold or
        of an inner training complement.  The bound reads no outcome or treatment, so a
        fold's rule reads nothing of that fold's validation rows through it.
        """
        return resolve_g_bounds(self.g_bounds, self._bounds_n(data), for_att=False)

    def _inner_rule_nuisances(
        self, data: CausalData, folds: Folds, seed: int, *, scaler: OutcomeScaler
    ) -> NuisanceEstimates:
        """The inner cross-fit of a rule learner's pseudo-outcome, inside one training fold.

        ``data`` holds the training rows of one outer fold, and ``folds`` their inner split.
        The outcome regression and the treatment mechanism use the fit's own learner
        templates, screening and per-arm setting, and the inner ``seed`` reaches any learner
        that draws folds of its own.  A declared known mechanism is read, not fitted.
        """
        outcome_task: Task = "classification" if data.family == "binomial" else "regression"
        return fit_nuisances(
            data,
            outcome_learner=self._resolve_learner(
                self.outcome_learner, task=outcome_task, seed=seed
            ),
            treatment_learner=self._resolve_learner(
                self.treatment_learner, task="classification", seed=seed
            ),
            missingness_learner=None,
            intermediate_learner=None,
            folds=folds,
            scaler=scaler,
            screen_treatment=self.screen_treatment,
            min_retain=self.min_retain,
            n_jobs=self.n_jobs,
            outcome_by_arm=self.outcome_by_arm,
        )

    def _reference_learned(self) -> float:
        """The reference code of a learned-rule fit: ``0`` for the rule, ``1`` otherwise.

        The learned rule is code ``0`` and the known regimes of ``interventions=`` follow it
        (X11 (c)).  With ``reference=`` naming the learned rule, or with no known regime, the
        code is ``0``, and each contrast is a known regime minus the rule.  Otherwise it is
        ``1``, and each contrast is the rule minus a known regime.  The contrast with a
        natural course takes its sign from ``reference=`` alone
        (:meth:`_natural_course_flip`), so a fit whose one comparator is the natural course,
        whose regime set holds the rule alone and so has code ``0``, still reports the rule
        minus the natural course.
        :func:`~cleverly.interventions.learned.learned_rule_configuration_refusal` has
        already refused any other ``reference=``.
        """
        assert self.learned_rule is not None
        if not self.interventions or (
            self.reference is not None and str(self.reference) == self.learned_rule.name
        ):
            return 0.0
        return 1.0

    def _natural_course_flip(self) -> bool:
        """Whether the natural-course contrast is the natural course minus the rule.

        ``True`` only when ``reference=`` names the learned rule, as for the known regimes.
        """
        rule = self.learned_rule
        return rule is not None and self.reference is not None and str(self.reference) == rule.name

    def _reference_regime(self) -> float:
        """The regime code contrasts are taken against, from ``reference=`` and the names."""
        names = [intervention.name for intervention in self.interventions]
        if self.reference is None:
            return 0.0
        if str(self.reference) not in names:
            raise DataError(f"reference={self.reference!r} is not one of the regimes {names}")
        return float(names.index(str(self.reference)))

    def _reference_incremental(self) -> float:
        """The tilt code contrasts are taken against, from ``reference=`` and the names.

        Defaults to the first declared, which is the rule the arms, regimes and shifts
        follow.  Declaring ``Incremental(1.0)`` first is the usual way to make
        ``ate_ipsi`` read as *the effect of tilting*, since q_1 is the mechanism itself.
        """
        names = [item.name for item in self.incremental]
        if self.reference is None:
            return 0.0
        if str(self.reference) not in names:
            raise DataError(
                f"reference={self.reference!r} is not one of the incremental interventions {names}"
            )
        return float(names.index(str(self.reference)))

    def _reference_policy(self) -> float:
        """The policy code contrasts are taken against, from ``reference=`` and the names.

        Defaults to the first declared policy rather than to the natural course, which is
        the same rule the arms and regimes follow -- ``reference=`` is how to say
        otherwise, and declaring ``Shift(0.0, cap=None)`` first is the usual way to make
        ``ate_policy`` read as *the effect of shifting*.
        """
        names = [policy.name for policy in self.policies]
        if self.reference is None:
            return 0.0
        if str(self.reference) not in names:
            raise DataError(f"reference={self.reference!r} is not one of the policies {names}")
        return float(names.index(str(self.reference)))

    def _nuisances(
        self,
        data: CausalData,
        folds: Folds,
        scaler: OutcomeScaler,
        config: TMLEConfig,
        intermediate_value: float | None,
        seed: int | None = None,
    ) -> tuple[NuisanceEstimates, dict[str, Any]]:
        """The nuisance fits to target against, plus any variant-specific diagnostics.

        The extension point for TMLE variants that differ only in *which* nuisance
        estimate they hand to the targeting step -- :class:`~cleverly.CTMLE` selects a
        propensity model here and reports the selection path in the extras.

        ``seed`` is the draw's, and an override that randomises anything of its own must
        thread it through rather than reach for ``self.random_state``: under ``repeats=R``
        every stage of the split is redrawn per draw, and a stage that is not would be
        held fixed across draws that were supposed to be independent.
        """
        natural_course = _is_natural_course(data, config.estimands)
        observed_law = _reads_observed_law_only(data, config.estimands)
        return (
            self._fit_nuisances(
                data,
                folds,
                scaler,
                intermediate_value,
                seed=seed,
                fit_treatment=not (natural_course or observed_law),
                fit_outcome=not observed_law,
            ),
            {},
        )

    @staticmethod
    def _bounds_n(data: CausalData) -> float:
        """The sample size ``g_bounds="auto"`` is resolved at.

        The Kish effective sample size, which equals ``data.n`` exactly when the weights
        are constant.  Truncating a weighted fit at the bound implied by its row count
        would leave the clever covariate freer than the information in the sample
        supports -- see :func:`~cleverly.utils.bounds.resolve_g_bounds`.
        """
        return data.effective_n

    def _config(
        self,
        data: CausalData,
        estimands: tuple[str, ...],
        scaler: OutcomeScaler,
        folds: Folds,
    ) -> TMLEConfig:
        labels = self._design_factor_labels(data) or ("P(Delta=1|A,W)", "P(Delta_A=1|W)")
        return TMLEConfig(
            family=data.family,
            targeting_spec=self.targeting_spec(),
            targeting_scheme=(
                self.targeting_scheme if self.cross_fit and not folds.is_single else "pooled"
            ),
            cross_fit=self.cross_fit,
            cv_evaluation=self.cv_evaluation and self.cross_fit and not folds.is_single,
            n_folds=folds.n_folds,
            g_bounds=resolve_g_bounds(self.g_bounds, self._bounds_n(data), for_att=False),
            g_bounds_conditional=resolve_g_bounds(
                self.g_bounds, self._bounds_n(data), for_att=True
            ),
            auto_bounds_n=(
                data.effective_n if self.g_bounds == "auto" and data.is_weighted else None
            ),
            missingness_bound=self.nuisance_bound,
            bounded_mechanisms=tuple(
                name
                for name, present in (
                    (labels[0], data.has_missing_outcome),
                    (labels[1], data.has_missing_treatment),
                    ("P(Z=z|A,W)", data.has_intermediate),
                )
                if present
            ),
            fits_treatment=not (
                _is_natural_course(data, estimands) or self._fits_no_learner(data, estimands)
            ),
            fits_outcome=self._plan_flags(data, estimands).get("fit_outcome", True),
            fits_no_learner=self._fits_no_learner(data, estimands),
            treatment_mechanism=(
                "known"
                if divides_by_declaration(data)
                and not _is_natural_course(data, estimands)
                and not self._fits_no_learner(data, estimands)
                else "estimated"
            ),
            continuous_treatment=_has_no_arms(data),
            ratio_route=self._route_record() if self.policies else None,
            q_bounds=None if scaler.is_identity else (scaler.lower, scaler.upper),
            screen_treatment=self.screen_treatment,
            outcome_by_arm=self.outcome_by_arm,
            conditional_form=self.conditional_form,
            estimands=estimands,
            alpha_sig=self.alpha_sig,
            random_state=self.random_state,
            n_bootstrap=self.n_bootstrap,
            reference_arm=self._reference_arm(data),
            parameter_axis=self._axis,
            crossfit=self.crossfit_plan(data),
        )

    def _warn_on_in_sample_learned_rule(self, data: CausalData) -> None:
        """Warn that an in-sample learned-rule interval needs a Donsker class.

        The warning is an :class:`~cleverly.exceptions.InSampleLearnerWarning`, so a caller
        or a study can count or filter it by category.

        The condition of :func:`~cleverly.interventions.learned.in_sample_learner_condition`
        labels the fit experimental, and a label is read only by a caller who looks.  The
        warning says it at the fit, with the remedy that removes the condition.
        """
        condition = in_sample_learner_condition(self, data)
        if condition is None:
            return
        text = condition.condition
        _warn(
            f"{text[:1].upper()}{text[1:]}. {condition.alternative}",
            InSampleLearnerWarning,
            stacklevel=3,
        )

    def _warn_on_estimated_weights(self, data: CausalData) -> None:
        """Warn that a bootstrap does not rescue inference for estimated weights.

        A user told that estimated weights need "a bootstrap that re-derives them" will
        reach for ``n_bootstrap=``, and it is the wrong tool: every replicate inherits the
        weights it was handed and merely renormalises them, so the bootstrap interval
        conditions on the fitted weights. Saying so is cheap; letting the mistake pass
        silently is not.  The warning does not compare the bootstrap with an
        influence-curve interval, because a :class:`~cleverly.DRTMLE` fit with a guard and
        estimated weights reports none (the ``"estimated_weight_plugin"`` status).
        """
        if not (data.declares_estimated_weights and self.n_bootstrap):
            return
        _warn(
            "weights_estimated=True with n_bootstrap: the bootstrap resamples rows and "
            "renormalises the weights it was given, never re-deriving them, so its "
            "intervals condition on the fitted weights. Re-deriving the weights inside "
            "each replicate needs the model that produced them, which this package never "
            "sees. See cleverly.data.weighting.",
            WeightingWarning,
            stacklevel=3,
        )

    def _positivity_bound_groups(
        self, data: CausalData, config: TMLEConfig, estimands: Sequence[str]
    ) -> list[tuple[tuple[float, float], tuple[str, ...]]]:
        """Each treatment-probability bound the fit's target groups apply, with its name.

        ``att`` and ``atc`` apply ``g_bounds_conditional``; every other group applies
        ``g_bounds``. A pair only the conditional groups apply, and that differs from
        ``g_bounds``, carries their names, so the warning says whose bound it is; a pair a
        plain group applies carries none, and a fit without a conditional group warns as
        before. ``ipsi`` and ``natural_course`` move no
        unit, as in the known-mechanism check; with no other group, ``g_bounds`` is read.
        """
        named: dict[tuple[float, float], list[str]] = {}
        plain: set[tuple[float, float]] = set()
        for group in self._groups(estimands, data):
            if group in ("ipsi", "natural_course"):
                continue
            pair = g_bounds_for(group, config.g_bounds, config.g_bounds_conditional)
            named.setdefault(pair, [])
            if group in CONDITIONAL_GROUPS:
                named[pair].append(group)
            else:
                plain.add(pair)
        if not named:
            return [(config.g_bounds, ())]
        # A pair equal to ``g_bounds`` (any explicit pair resolves both bounds to it) is the
        # fit's own bound and is not attributed to a group.
        return [
            (pair, () if pair in plain or pair == config.g_bounds else tuple(names))
            for pair, names in named.items()
        ]

    def _warn_on_zero_arm_probability(
        self, data: CausalData, nuisances: Sequence[NuisanceEstimates]
    ) -> None:
        """Report raw zero columns once, before targeting or any replay."""
        if self._axis == "ipsi" or self._first_sampling_pass:
            return
        used = np.asarray(data.weights) > 0
        if data.two_phase is not None:
            used &= np.asarray(data.two_phase.phase_two, dtype=bool)
        hits: list[tuple[float, int, str]] = []
        counts: dict[float, int] = {}
        cells = 0
        for i, draw in enumerate(nuisances, 1):
            if (
                not draw.fits_treatment
                or draw.treatment_mechanism == "known"
                or draw.riesz is not None
            ):
                continue
            split = not draw.folds.is_single and (self._updates_by_fold or self.cv_evaluation)
            blocks = [test for _, test in draw.folds] if split else [np.arange(data.n)]
            propensity = draw.propensity
            for j, block in enumerate(blocks, 1):
                selected = block[used[block]]
                strata = data.strata
                for code in range(data.n_strata if strata is not None else 1):
                    rows = selected if strata is None else selected[strata[selected] == code]
                    if not rows.size:
                        continue
                    cells += 1
                    for k, arm in enumerate(propensity.arms):
                        if not np.all(propensity.values[rows, k] == 0):
                            continue
                        place = f", repeat {i}" if len(nuisances) > 1 else ""
                        if split:
                            place += f", fold {j}"
                        if strata is not None:
                            place += f", stratum {data.stratum_label(code)}"
                        hits.append((arm, rows.size, place))
                        counts[arm] = counts.get(arm, 0) + 1

        if not hits:
            return
        sentences = []
        reported: set[float] = set()
        for arm, n, place in hits:
            if counts[arm] == cells:
                if arm in reported:
                    continue
                reported.add(arm)
                n, place = int(used.sum()), ""
            sentences.append(
                f"The fitted probability of arm {data.arm_label(arm)} is zero on all "
                f"{n} positive-weight rows{place}."
            )
        sentences.append(
            "For estimates that use this arm, truncation cannot recover how its probability "
            "varies across people. The estimate can depend heavily on the outcome regression, "
            "be biased and have an interval that misses. Check the treatment predictions and refit."
        )
        _warn(" ".join(sentences), PositivityWarning, stacklevel=3)

    def _warn_on_positivity(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        config: TMLEConfig,
        intermediate_value: float | None = None,
        *,
        estimands: Sequence[str] = (),
    ) -> None:
        # Counted per *unit*: a row is extrapolated if any arm's probability is outside the
        # bounds, since one binding denominator is enough to give that row unbounded
        # leverage.  Which cells are outside is `Propensity.truncate`'s rule rather than a
        # predicate written here, so the warning counts the rows the targeting step really
        # truncates even when the bound pair is asymmetric.
        if (
            nuisance.fits_treatment
            and self._axis == "ipsi"
            and nuisance.treatment_mechanism != "known"
        ):
            # An incremental fit reads the untruncated mechanism (X157-F8), so no unit's
            # contribution is bounded. What can go wrong instead is a mechanism at 0 or 1,
            # where every tilt is the identity and the estimate is the natural course.
            degenerate = _degenerate_share(nuisance.propensity.values)
            if degenerate > DEGENERATE_WARN_SHARE:
                _warn(
                    f"{degenerate:.1%} of units have an estimated treatment mechanism that "
                    "puts all but 1e-6 of its probability on one level. At those units an "
                    "incremental tilt barely moves the mechanism, so the estimate there is "
                    "close to the natural course. Under true separation that is right; under "
                    "an overfit treatment model it is an artefact of the fit. Inspect "
                    "res.diagnostics.support() and the treatment model.",
                    PositivityWarning,
                    stacklevel=3,
                )
        # Each target group is counted against the bound it applies: ``att`` and ``atc`` read
        # ``g_bounds_conditional``, every other group ``g_bounds`` (X177-F5).
        elif nuisance.fits_treatment:
            kind = "a known" if nuisance.treatment_mechanism == "known" else "an estimated"
            sentences = []
            for pair, groups in self._positivity_bound_groups(data, config, estimands):
                units = nuisance.propensity.truncate(pair).units
                if data.two_phase is not None:
                    # The other rows hold fill values and weight zero; no fit reads them (X7).
                    units = units[np.asarray(data.two_phase.phase_two, dtype=bool)]
                outside = float(np.mean(units)) if units.size else 0.0
                if outside > _TRUNCATION_WARN_FRACTION:
                    whose = "" if not groups else f", the bounds of {' and '.join(groups)},"
                    sentences.append(
                        f"{outside:.1%} of units have {kind} treatment probability outside "
                        f"the truncation bounds [{pair[0]:.4g}, {pair[1]:.4g}]{whose} for at "
                        "least one arm."
                    )
            if sentences:
                _warn(
                    " ".join(sentences) + " Those units still contribute, but their "
                    "contributions use bounded rather than fitted mechanism values and are "
                    "sensitive to this regularization. Inspect res.diagnostics.support() and "
                    "res.diagnostics.truncation_curve() before trusting the estimate.",
                    PositivityWarning,
                    stacklevel=3,
                )

        # The propensity is not the only denominator in the clever covariate. A
        # missingness or intermediate probability near zero gives a row exactly the same
        # unbounded leverage, and it is the one a reader is least likely to be watching
        # for -- overlap in g can look immaculate while the estimate rests on a handful
        # of rows that were very unlikely to be observed at all.
        #
        # The intermediate entry has to be the density for the level *being targeted*.
        # ``nuisance.intermediate`` holds P(Z = 1 | A, W), but the covariate divides by
        # its complement when z = 0, so reading the raw array checks the wrong tail: a
        # sample with P(Z = 1 | A, W) = 0.999 is a severe positivity violation for the
        # z = 0 effect and none at all for the z = 1 one.
        natural_course = not nuisance.fits_treatment
        missingness_values = (
            nuisance.missingness_at_realised_arm(data.treatment)
            if natural_course
            else nuisance.missingness
        )
        outcome_label, treatment_label = self._design_factor_labels(data) or (
            "P(Delta = 1 | A, W)",
            "P(Delta_A = 1 | W)",
        )
        candidates: list[tuple[str, FloatArray | None]] = [
            (outcome_label, missingness_values),
            # The treatment observation factor of a declared missing treatment divides the
            # composite covariate as the response mechanism does.
            (treatment_label, nuisance.treatment_observation),
        ]
        if nuisance.intermediate is not None and intermediate_value is not None:
            candidates.append(
                (
                    f"P(Z = {data.intermediate_label(intermediate_value)} | A, W)",
                    nuisance.intermediate_density(intermediate_value, 0.0),
                )
            )

        for label, values in candidates:
            if values is None:
                continue
            below = float(np.mean(np.asarray(values, dtype=float) < config.missingness_bound))
            if below > _TRUNCATION_WARN_FRACTION:
                guidance = (
                    "That probability is the sole denominator in the natural-course "
                    "response-residual covariate, so those rows carry outsized leverage and "
                    "the bound is trading bias for variance. Inspect "
                    "res.diagnostics.nuisance_models() and re-run with a different "
                    "nuisance_bound."
                    if natural_course
                    else "That probability divides the clever covariate just as g(W) does, "
                    "so those rows carry outsized leverage and the bound is trading bias for "
                    "variance. Inspect res.diagnostics.support() and re-run with a different "
                    "nuisance_bound."
                )
                _warn(
                    f"{below:.1%} of estimated {label} values fall below the nuisance bound "
                    f"{config.missingness_bound:.4g}. {guidance}",
                    PositivityWarning,
                    stacklevel=3,
                )

    # ------------------------------------------------------- targeting layer

    def retarget(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        *,
        estimands: Sequence[str],
        intermediate_value: float | None = None,
        g_bounds: tuple[float, float] | None = None,
        g_bounds_conditional: tuple[float, float] | None = None,
        missingness: FloatArray | None = None,
        nuisance_bound: float | None = None,
        alpha_sig: float | None = None,
        conditions: Sequence[Refusal] = (),
    ) -> tuple[dict[str, ParameterEstimate], dict[str, Fluctuation]]:
        """Run the targeting step and build estimates from cached nuisance fits.

        The returned estimates include the arm leverage correction and sparse-arm
        assessment for this split at the requested bounds. A sweep applies them
        once after combining its draws. Replicate variances here use linearization,
        even when the fit refitted each replicate. No bootstrap runs here.

        Pass ``result.config.support_conditions`` as ``conditions`` to retain the
        fit's preflight findings. By default the classification assumes none.
        Check the returned fluctuations for solver failures, including a replay that
        reaches the iteration limit before convergence.

        ``nuisance`` must come from this estimator's own fit, which supplies the design
        used for classification. A fold count this estimator cannot realize on ``data`` raises
        :class:`~cleverly.exceptions.DataError`. Another split or learner at the same count is
        not detected.

        A repeated fit reports the combination of its splits, and one nuisance holds one split. So
        its estimates here read the label of a single split, and a split of two to four folds that
        a fit refuses raises :class:`~cleverly.exceptions.MethodConfigurationError` here too.
        """
        self._check_arm_weights(data, estimands)
        self._check_arm_cache(data, nuisance, estimands)
        realized = self._realized_splits(data)[0]
        counts = realized if isinstance(realized, tuple) else (realized,)
        if nuisance.folds.n_folds not in counts:
            raise DataError(
                f"the nuisances were fitted with {nuisance.folds.n_folds} fold(s), and this "
                f"estimator fits these data with {' or '.join(map(str, counts))}. Retarget "
                "nuisances with the estimator that fitted them."
            )
        estimator = self
        if self._realized_splits(data)[1] > 1:
            self._refuse_few_folds(data, (nuisance.folds,))
            estimator = copy.copy(self)
            estimator.repeats = 1
            estimator._repeat_retarget = True
            if self.split_plan is not None:
                # The label of a fit on supplied splits says so, for one of them too.
                estimator.split_plan = SplitPlan.from_folds((nuisance.folds,))
            estimator._frozen_folds, estimator._frozen_seeds = (nuisance.folds,), None
        return estimator._retarget_draw(
            data,
            nuisance,
            estimands=estimands,
            intermediate_value=intermediate_value,
            g_bounds=g_bounds,
            g_bounds_conditional=g_bounds_conditional,
            missingness=missingness,
            nuisance_bound=nuisance_bound,
            alpha_sig=alpha_sig,
            conditions=conditions,
            finish_split=True,
        )

    def _retarget_draw(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        *,
        estimands: Sequence[str],
        intermediate_value: float | None = None,
        g_bounds: tuple[float, float] | None = None,
        g_bounds_conditional: tuple[float, float] | None = None,
        missingness: FloatArray | None = None,
        nuisance_bound: float | None = None,
        alpha_sig: float | None = None,
        conditions: Sequence[Refusal] = (),
        finish_split: bool = False,
    ) -> tuple[dict[str, ParameterEstimate], dict[str, Fluctuation]]:
        """Target one draw, deferring leverage to combination unless it stands alone."""
        model = nuisance.effect_modification or nuisance.msm
        if intermediate_value is not None and model is not None:
            # The fit checked the level it targeted, and this call can name the other one.
            refuse_unidentified_projection(
                ProjectionRows.of(model, data),
                data,
                (nuisance.folds,),
                by_fold=self._updates_by_fold,
                levels=(float(intermediate_value),),
            )
        classification = self._retarget_classification(
            data,
            nuisance,
            tuple(estimands),
            conditions=conditions,
            g_bounds=g_bounds,
            g_bounds_conditional=g_bounds_conditional,
            nuisance_bound=nuisance_bound,
        )
        estimates, fluctuations, _ = self._retarget_detailed(
            data,
            nuisance,
            estimands=estimands,
            intermediate_value=intermediate_value,
            g_bounds=g_bounds,
            g_bounds_conditional=g_bounds_conditional,
            missingness=missingness,
            nuisance_bound=nuisance_bound,
            alpha_sig=alpha_sig,
            classification=classification,
        )
        if data.replicates is not None:
            # Every retargeted point reads the linearized replicate variance of its curve; a
            # caller that needs the refit one is refused before it retargets.
            estimates = replicate_estimates(
                estimates,
                data.replicates,
                support_of=lambda name, status, df: support_for(
                    classification, status, df, estimand=name
                ),
                weights=np.asarray(data.weights, dtype=float),
            )
        if finish_split:
            config = _retarget_config(
                self._config(data, tuple(estimands), nuisance.scaler, nuisance.folds),
                g_bounds=g_bounds,
                g_bounds_conditional=g_bounds_conditional,
                nuisance_bound=nuisance_bound,
                alpha_sig=alpha_sig,
            )
            counted = (
                nuisance if missingness is None else replace(nuisance, missingness=missingness)
            )
            estimates = self._leveraged(
                estimates,
                data,
                config,
                [counted],
                classification,
                intermediate_value,
                fluctuations=[fluctuations],
                draw_reports=[estimates],
            )
            # A replay can hit the cap even when the original fit converged.
            from .._cautions import Caution
            from ..inference._readings import annotate

            stopped = [
                Caution("not_solved", "not_solved", self.max_iter, None, key)
                for key, step in fluctuations.items()
                if step.failure == "max_iter_reached"
                or any(not fold.converged and fold.n_iter >= self.max_iter for fold in step.folds)
            ]
            if stopped:
                estimates = {
                    name: annotate(estimate, stopped) for name, estimate in estimates.items()
                }
        record_fit(classification, estimates=estimates, source="TMLE.retarget")
        return estimates, fluctuations

    def _retarget_classification(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        estimands: tuple[str, ...],
        *,
        conditions: Sequence[Refusal],
        g_bounds: tuple[float, float] | None,
        g_bounds_conditional: tuple[float, float] | None,
        nuisance_bound: float | None,
    ) -> Classification | None:
        """The classification of a retarget at the given bounds (:meth:`retarget`)."""
        # The bounds this call targets decide the truncation condition, so a sweep labels each
        # bound it retargets at by that bound, not by the estimator's own.
        classification = classify_point_fit(
            self,
            data,
            estimands,
            source="TMLE.retarget",
            fits_outcome=nuisance.fits_outcome,
            conditions=conditions,
            g_bounds=g_bounds,
            g_bounds_conditional=g_bounds_conditional,
            nuisance_bound=nuisance_bound,
        )
        if _reads_no_bounded_probability(nuisance):
            classification = without_truncation(classification)
        classification = resolved_policy_maps(classification, self, (nuisance,), estimands)
        return resolved_fold_covariance(classification, (nuisance,))

    def _check_arm_cache(
        self, data: CausalData, nuisance: NuisanceEstimates, estimands: Sequence[str]
    ) -> None:
        """A complete DR-TMLE arm cache belongs to its requested construction."""
        if nuisance.arm_decision is not None:
            if nuisance.reduced is not None:
                raise DataError(
                    "These nuisances carry reduced-dimension regressions this estimator has "
                    "no learners for. Retarget with the DRTMLE that fitted them."
                )
            raise DataError("The cached DR-TMLE construction differs. Fit again.")

    def _retarget_detailed(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        *,
        estimands: Sequence[str],
        intermediate_value: float | None = None,
        g_bounds: tuple[float, float] | None = None,
        g_bounds_conditional: tuple[float, float] | None = None,
        missingness: FloatArray | None = None,
        nuisance_bound: float | None = None,
        alpha_sig: float | None = None,
        classification: Classification | None = None,
        fold_report: bool = True,
        repeat: int | None = None,
    ) -> tuple[dict[str, ParameterEstimate], dict[str, Fluctuation], CVTargeting | None]:
        """Target one draw before leverage and optionally return its fold reports.

        ``classification`` is the fit's :class:`~cleverly._support.Classification`. Each
        estimate takes its support from it at the stamp. ``None`` leaves every estimate
        with the default support, which a bootstrap replicate wants because it reports
        point estimates only.

        ``fold_report=False`` leaves out the report of each validation fold and returns ``None``
        for it, unless ``cv_evaluation=True`` makes that report the headline.  A bootstrap
        replicate passes it, because it reads the headline alone.  ``repeat`` is the index of the
        draw among several, which a warning about one of its folds names.

        The extra return value is what :meth:`fit` puts on ``result.cv_targeting``.
        Neither :meth:`retarget` nor :meth:`_retarget_draw` returns that report.

        It runs :func:`~cleverly.msm.refuse_msm_functions` and
        :func:`~cleverly.interventions.base.refuse_regime_densities` first, through
        :meth:`_refuse_undeclared_functions`, as :meth:`fit` does.  Every sweep that
        recomputes an estimate comes through here, so a recomputation refuses when those
        functions refuse a modified model or regime: a ``Stochastic`` density, a ``Rule``,
        or a user-written ``Intervention``.  They state which declarations they refuse.

        A requested target of another parameter axis is refused next.  :meth:`fit`
        resolves its targets on the fit's own axis, but a direct call can name any
        target, and the nuisances of this fit would then be read as that target's.  A
        learned rule would be reported as a known regime.
        """
        self._check_arm_cache(data, nuisance, estimands)
        self._check_arm_weights(data, estimands)
        if not self._design_pass and (data.two_phase is not None or data.case_control is not None):
            # A sampling design rebuilds the retargeted curves as its fit built them, so the
            # truncation curve and the derived risk ratio keep the design's variance.
            from .two_phase import retarget_design

            return retarget_design(
                self,
                data,
                nuisance,
                estimands=estimands,
                intermediate_value=intermediate_value,
                g_bounds=g_bounds,
                g_bounds_conditional=g_bounds_conditional,
                missingness=missingness,
                nuisance_bound=nuisance_bound,
                alpha_sig=alpha_sig,
                classification=classification,
                fold_report=fold_report,
                repeat=repeat,
            )
        self._refuse_undeclared_functions()
        requested = tuple(estimands)
        off_axis = [
            name
            for name in requested
            if name in TARGETS and not TARGETS[name].matches_axis(self._axis)
        ]
        if off_axis:
            explanation, route = _off_axis_reason(off_axis, self._axis)
            raise CapabilityError(
                f"retarget cannot report {off_axis} from this fit's nuisances. {explanation}.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=f"{route}.",
            )
        if (
            not nuisance.fits_outcome
            and not nuisance.fits_treatment
            and not data.has_missing_outcome
            and not _reads_observed_law_only(data, requested)
        ):
            raise CapabilityError(
                f"retarget cannot report {list(requested)} from this fit's nuisances: the fit "
                "reported the complete-outcome natural-course mean ey_obs alone, which reads "
                "the observed law, so it fitted no outcome regression and no treatment "
                "mechanism for another target to read.",
                reason=RefusalReason.API_REDIRECTION,
                alternative=f"Fit the estimator with estimands={tuple(requested)!r}.",
            )
        # A known-regime target of a learned-rule fit without ``interventions=`` would
        # report nothing; it refuses as the constructor refuses it (X11 (c)).
        contrast = learned_rule_retarget_refusal(self, requested)
        if contrast is not None:
            raise CapabilityError.from_refusal(contrast)
        if self.cv_evaluation and not nuisance.folds.is_single:
            # The fit refuses these before any learner; a direct call can still name a
            # target outside the fold-evaluated stratum construction (X28).
            refusal = fold_evaluated_strata_refusal(data, requested)
            if refusal is not None:
                raise refusal
        level = self.alpha_sig if alpha_sig is None else alpha_sig
        regimes = nuisance.regimes
        reference = self._reference_arm(data, regimes, nuisance.policies)
        _check_point_names(self, data, requested, reference, nuisance)
        if self.cv_evaluation and not nuisance.folds.is_single:
            # A sweep that changes the weights or the targets cannot reach a fold average
            # the fit refuses.
            refusal = fold_evaluated_cluster_refusal(data, self, requested, reference)
            if refusal is not None:
                raise refusal
            self._preflight_cluster_validation_folds(data, (nuisance.folds,))
            refuse_empty_stratum_folds(data, (nuisance.folds,))
        self._refuse_folds_without_a_value(data, requested, (nuisance.folds,))
        mean_bounds = g_bounds or resolve_g_bounds(
            self.g_bounds, self._bounds_n(data), for_att=False
        )
        conditional_bounds = g_bounds_conditional or resolve_g_bounds(
            self.g_bounds, self._bounds_n(data), for_att=True
        )
        if nuisance.arm_decision is not None and nuisance.arm_decision.fallback:
            moved = nuisance.propensity.truncate(mean_bounds).units
            if np.any(moved):
                raise CapabilityError.from_refusal(
                    moved_known_values_refusal(
                        int(np.count_nonzero(moved)), mean_bounds, nuisance.propensity.values
                    )
                )
        # The propensity the influence curve and the arm counts read (X151-F18). Targeting keeps
        # the raw, bounded fit, so no point estimate moves. Built before the composite route
        # replaces the data, which it skips: that route's mechanism carries the observation
        # probability, which is not calibrated.
        # The fit passes its resolved bounds, so "auto" is read as the auto rule's own pair on
        # an auto fit; a sweep at any other bound truncates.
        variance_auto = (
            self.g_bounds == "auto"
            and tuple(mean_bounds) == resolve_g_bounds("auto", self._bounds_n(data), for_att=False),
            self.g_bounds == "auto"
            and tuple(conditional_bounds)
            == resolve_g_bounds("auto", self._bounds_n(data), for_att=True),
        )
        variance = (
            None
            if missing_data_route(self, data) == "composite"
            else self._variance_mechanism(
                data,
                nuisance,
                mean_bounds,
                conditional_bounds,
                reference,
                auto_mean=variance_auto[0],
                auto_conditional=variance_auto[1],
                intermediate_value=intermediate_value,
            )
        )
        calibration: dict[str, PropensityCalibration] = {}
        # The inference status reads the prepared data, which the composite route replaces.
        prepared = data
        raw_composite = None
        if missing_data_route(self, data) == "composite":
            # Targeting, the curve and the corrections read the composite indicator, and
            # the composite mechanism is formed here from the fitted factors at this call's
            # bounds.  So a retarget at new bounds recomputes it and cannot read a stale one.
            # The gate admits the arm means, their contrasts, regimes and arm MSMs, which
            # read the arm covariates only, so the conditional bounds are never read here.
            state = composite_state(
                data,
                nuisance,
                g_bounds=mean_bounds,
                nuisance_bound=self.nuisance_bound if nuisance_bound is None else nuisance_bound,
                missingness=missingness,
            )
            if nuisance.fits_treatment:
                raw_composite = nuisance.propensity.values
                for factor in (
                    nuisance.treatment_observation,
                    nuisance.missingness if missingness is None else missingness,
                ):
                    if factor is not None:
                        raw_composite = raw_composite * (
                            factor[:, None] if factor.ndim == 1 else factor
                        )
            data, nuisance, mean_bounds = state.data, state.nuisance, state.bounds
            conditional_bounds = mean_bounds
            missingness = None

        # The units and the outcome range a declared stopping rule computes its threshold
        # from, built once on the data the solvers see, which is the composite data when the
        # composite route replaced it. `None` under `stopping="relative"`, which never reads it.
        stop = self._stop_context(data, nuisance)

        estimates: dict[str, ParameterEstimate] = {}
        fluctuations: dict[str, Fluctuation] = {}
        pooled_report: dict[str, ParameterEstimate] = {}
        fold_evaluated_report: dict[str, ParameterEstimate] = {}
        fold_estimates: dict[str, tuple[float, ...]] = {}
        epsilon: dict[str, tuple[float, ...]] = {}
        fold_epsilon: dict[str, tuple[tuple[float, ...], ...]] = {}
        # The stratum code of every stratum estimate, which the stamp reads for the
        # Student t reference of a clustered fit. Every other estimate reads every row.
        stratum_of: dict[str, int] = {}
        indices: list[IntArray] = []
        validation_indices = (
            [] if nuisance.folds.is_single else [test for _, test in nuisance.folds]
        )

        joint = _is_joint_natural_course(data, requested)
        # The complete-outcome natural-course mean reads the observed law alone: no
        # nuisance was fitted, so no fluctuation is solved and none is reported.
        observed_law = _reads_observed_law_only(data, requested) and not nuisance.fits_outcome
        if observed_law:
            pooled = self._observed_law_estimates(data, nuisance, requested, level, reference)
            pooled_report.update(pooled)
            if self.cv_evaluation and validation_indices:
                indices = validation_indices
                per_fold = [
                    self._observed_law_estimates(
                        data, nuisance, requested, level, reference, index=index
                    )
                    for index in indices
                ]
                fold_evaluated = _carry_cell_status(
                    _average_over_folds(
                        per_fold,
                        tuple(pooled),
                        indices,
                        binary=data.family == "binomial",
                        n=data.n,
                        cluster=data.cluster,
                        alpha=level,
                        centring=_fold_centring(self, data, pooled, reference),
                    ),
                    pooled,
                )
                fold_evaluated_report.update(fold_evaluated)
                fold_estimates.update(
                    {
                        name: tuple(values[name].psi for values in per_fold)
                        for name in fold_evaluated
                    }
                )
                estimates.update(fold_evaluated)
            else:
                estimates.update(pooled)
        groups: list[TargetGroup] = (
            []
            if observed_law
            else ["natural_course"]
            if _is_natural_course(data, requested)
            else ["natural_course", *self._groups(requested, data)]
            if joint
            else self._groups(requested, data)
        )
        # The joint route solves the natural-course fluctuation first and holds its mean
        # for the ``mean`` context, which reports every estimate of the fit.
        natural_course: ArmMean | None = None
        natural_course_strata: dict[int, ArmMean] = {}
        for group in groups:
            bounds = g_bounds_for(group, mean_bounds, conditional_bounds)
            # A group whose parameter is defined *through* the mechanism has a second
            # score equation, so its targeting alternates and returns the nuisances
            # re-tilted at the targeted g. `targeted` is what the estimates are read
            # from; `nuisance` stays the initial fit and is what the result reports.
            known = data.known_treatment
            declared = (
                group == "effect_modification"
                and known is not None
                and bool(getattr(self, "guard", ()))
            )
            if declared and known is not None:
                moved = nuisance.propensity.truncate(bounds).units
                if np.any(moved):
                    raise CapabilityError.from_refusal(
                        moved_known_values_refusal(
                            int(np.count_nonzero(moved)), bounds, known.values
                        )
                    )
            corrected = declared and needs_reduction(nuisance, group)
            targeted = nuisance
            targeting_submodel: Submodel | None = None
            # The fitted mechanism's submodel and its targeting submodel when the curves
            # below read the calibrated variance propensity (X151-F18), whose covariate no
            # score equation was solved along: each curve is shifted to the mean of the same
            # curve built on these.
            raw: tuple[Submodel, Submodel | None] | None = None
            # A tilt of a declared known mechanism is a known stochastic regime: there is no
            # mechanism equation to solve, so it takes the ordinary branch below.
            known_tilt = nuisance.incremental is not None and nuisance.incremental.mechanism_known
            if needs_mechanism(group) and not known_tilt:
                submodel, fluctuation, targeted, targeting_submodel = self._solve_mechanism(
                    data, nuisance, group, bounds, nuisance_bound, stop=stop
                )
            elif not corrected and needs_reduction(nuisance, group):
                # A fit carrying reduced-dimension regressions solves two further score
                # equations, one of which fluctuates g. Nothing about the *reported*
                # nuisances moves -- the estimand is still the plug-in mean of the targeted
                # regression -- so this returns two values, as the projection does and
                # unlike the mechanism alternation.
                submodel, fluctuation, targeting_submodel = self._solve_reduction(
                    data, nuisance, group, bounds, nuisance_bound, stop=stop
                )
            elif needs_projection(nuisance, group):
                # A log-ratio conditional contrast has a clever covariate that reads its
                # own coefficients, so the covariate and the projection are solved for
                # together. Nothing about the nuisances moves, which is why this returns
                # two values where the mechanism alternation returns three. Under strata=
                # two groups run on the same nuisances: this unstratified one, which reports
                # the marginal names, and the stratified one, whose block s reads stratum s's
                # coefficients and which reports the stratum names (P1 plan 2.2).
                submodel, fluctuation = self._solve_projection(
                    data,
                    nuisance,
                    group,
                    bounds,
                    nuisance_bound,
                    stop=stop,
                    intermediate_value=intermediate_value,
                )
                if group == STRATIFIED_RATIO_GROUP:
                    assert fluctuation.projection is not None
                    targeting_submodel = submodel
                    # The one-block covariate whose names and width the stratum readers
                    # split the stratified covariate by.
                    submodel = build_submodel(
                        data,
                        nuisance,
                        REPORTED_GROUP[group],
                        bounds=bounds,
                        nuisance_bound=(
                            self.nuisance_bound if nuisance_bound is None else nuisance_bound
                        ),
                        msm_beta=fluctuation.projection.beta[
                            : nuisance.effect_modification.n_terms
                        ],
                    )
            else:
                submodel = self._submodel(
                    data,
                    nuisance,
                    group,
                    bounds,
                    intermediate_value,
                    missingness,
                    nuisance_bound,
                    # The conditional-effect fluctuations contrast against this arm, and
                    # so must contrast against the *same* one the estimand layer reports
                    # against -- which is why it is read once, here, rather than resolved
                    # again inside the builder.
                    reference,
                )
                targeting_submodel = (
                    self._stratified_submodel(
                        data,
                        nuisance,
                        group,
                        bounds,
                        intermediate_value,
                        missingness,
                        nuisance_bound,
                        reference,
                    )
                    if data.has_strata
                    else submodel
                )
                slabs = _Companion.slabs_of(data, nuisance) if corrected else None
                lower = self.nuisance_bound if nuisance_bound is None else nuisance_bound
                _, fluctuation = self._solve(
                    data,
                    nuisance,
                    targeting_submodel,
                    stop=stop,
                    intermediate_value=intermediate_value,
                    carry=() if slabs is None else slabs.outcome_carry(group, bounds, lower),
                )
                if corrected:
                    reduction = self._reduction(data, nuisance)
                    assert reduction is not None and nuisance.effect_modification is not None
                    inner = nuisance.inner
                    if inner is not None:
                        inner = replace(inner, outcome=tuple(fluctuation.carried))
                    current = replace(nuisance, outcome=fluctuation.targeted, inner=inner)
                    reduced, _, _ = reduction.refit(current, ("qr",))
                    parts = reduced_correction_parts(
                        nuisance.scaler.scale(data.outcome),
                        fluctuation.targeted,
                        data.treatment,
                        reduced,
                        reported_mechanism(nuisance, fluctuation, reduced.arms),
                        bounds=bounds,
                        guard=reduction.guard,
                    )
                    treated, control = nuisance.effect_modification.pair
                    mean = (
                        data.weights
                        @ (parts.d_g[treated] - parts.d_g[control])
                        / data.weights.sum()
                    )
                    empty = np.empty(0)
                    record = ReductionFluctuation(
                        reduced,
                        reduction.guard,
                        bounds,
                        empty,
                        empty,
                        empty,
                        empty,
                        point_correction=nuisance.scaler.unscale_influence(mean),
                        nearest_distance=reduced.nearest_distance,
                        trace=(
                            (
                                1,
                                fluctuation.relative_score_norm,
                                np.nan,
                                np.nan,
                                fluctuation.loglik,
                            ),
                        ),
                        rounds=1,
                        max_outer=1,
                        converged=fluctuation.converged,
                        failure=fluctuation.failure,
                        exit_reason="tolerance" if fluctuation.converged else "cap",
                    )
                    fluctuation = replace(fluctuation, reduction=record)
                if variance is not None and group in _CALIBRATED_GROUPS:
                    # Every reader below takes the curve from these and the point from the
                    # targeted fit, so swapping them after the solve moves the interval only.
                    raw = (submodel, targeting_submodel)
                    fluctuation = replace(fluctuation, variance_mechanism=variance)
                    submodel, targeting_submodel = self._variance_submodels(
                        data,
                        nuisance,
                        group,
                        variance,
                        intermediate_value,
                        missingness,
                        nuisance_bound,
                        reference,
                    )
                    calibration.update(
                        self._calibration_shifts(
                            data,
                            targeted,
                            group,
                            raw[0],
                            submodel,
                            fluctuation,
                            requested,
                            level,
                            reference,
                            variance,
                            natural_course,
                            intermediate_value,
                        )
                    )
            fluctuations[group] = fluctuation

            if joint and group == "natural_course":
                # No target is built from this context: ``_estimates_for`` maps the group
                # to ``mean``, so building here would emit a second copy of every
                # mean-group target, and dict order would decide which one survives.
                natural_course = natural_course_mean(
                    nuisance.scaler.scale(data.outcome),
                    fluctuation.targeted,
                    submodel,
                    data.weights,
                    data.observed,
                )
                if data.has_strata:
                    assert targeting_submodel is not None
                    natural_course_strata = self._stratum_natural_course(
                        data, nuisance, submodel, targeting_submodel, fluctuation
                    )
                continue
            if data.family == "binomial" or raw_composite is not None:
                targeted = replace(
                    targeted,
                    missingness=targeted.missingness if missingness is None else missingness,
                    _record_inputs=(
                        bounds,
                        self.nuisance_bound if nuisance_bound is None else nuisance_bound,
                        intermediate_value,
                        raw_composite,
                    ),
                )
            transfers = self._learned_transfers(
                data, nuisance, group, bounds, intermediate_value, missingness, nuisance_bound
            )
            ratio_inverse = None
            if group in ("effect_modification_ratio", STRATIFIED_RATIO_GROUP):
                probabilities = _ratio_probabilities(prepared, targeted, bounds, missingness)
                if probabilities is not None:
                    assert targeted.effect_modification is not None
                    ratio_inverse = np.zeros(data.n)
                    for arm in targeted.effect_modification.pair:
                        take = (data.treatment == arm) & (data.weights > 0)
                        column = targeted.propensity.column_for(arm)
                        ratio_inverse[take] = 1 / probabilities[take, column]
                    del probabilities
            # Each name comes from exactly one group. Under strata= on the log ratio the
            # unstratified group reports only the marginal names and the stratified group only
            # the stratum names; every other group reports both from one fluctuation.
            pooled = (
                {}
                if group == STRATIFIED_RATIO_GROUP
                else self._estimates_for(
                    data,
                    targeted,
                    group,
                    submodel,
                    fluctuation,
                    requested,
                    level,
                    reference,
                    ratio_inverse=ratio_inverse,
                    natural_course=natural_course if group == "mean" else None,
                    raw_submodel=None if raw is None else raw[0],
                    align_folds=_alignment_groups(fluctuation, data),
                    fold_transfer=None if transfers is None else transfers[0],
                    intermediate_value=intermediate_value,
                )
            )
            _claim_names(pooled, pooled_report, group)
            pooled_report.update(pooled)
            marginal_names = tuple(pooled)
            if data.has_strata and not (
                group == "effect_modification_ratio" and STRATIFIED_RATIO_GROUP in groups
            ):
                assert targeting_submodel is not None
                stratified, codes = self._stratum_estimates(
                    data,
                    targeted,
                    # The stratified log-ratio group reads its strata as the log-ratio
                    # group would; the natural-course group keeps its own name, because its
                    # stratum means need the natural-course fluctuation's construction.
                    (REPORTED_GROUP[group] if group == STRATIFIED_RATIO_GROUP else group),
                    submodel,
                    targeting_submodel,
                    fluctuation,
                    requested,
                    level,
                    reference,
                    ratio_inverse=ratio_inverse,
                    natural_course=natural_course_strata if group == "mean" else None,
                    raw=raw,
                    align_folds=_alignment_groups(fluctuation, data),
                    fold_transfers=None if transfers is None else transfers[1:],
                    intermediate_value=intermediate_value,
                )
                stratum_of.update(codes)
                if raw is not None:
                    raw_marginal, raw_targeting = raw
                    assert raw_targeting is not None
                    before, _ = self._stratum_estimates(
                        data,
                        targeted,
                        (REPORTED_GROUP[group] if group == STRATIFIED_RATIO_GROUP else group),
                        raw_marginal,
                        raw_targeting,
                        fluctuation,
                        requested,
                        level,
                        reference,
                        natural_course=natural_course_strata if group == "mean" else None,
                        intermediate_value=intermediate_value,
                    )
                    assert fluctuation.variance_mechanism is not None
                    calibration.update(
                        _calibration_records(before, stratified, fluctuation.variance_mechanism)
                    )
                _claim_names(stratified, pooled_report, group)
                pooled.update(stratified)
                pooled_report.update(stratified)
            group_indices = (
                [record.index for record in fluctuation.folds]
                if fluctuation.folds and (fold_report or self.cv_evaluation)
                else (validation_indices if self.cv_evaluation else [])
            )
            if not group_indices:
                estimates.update(pooled)
                continue

            indices = group_indices
            epsilon[group] = tuple(fluctuation.epsilon.tolist())
            if fluctuation.folds:
                fold_epsilon[group] = tuple(
                    tuple(record.epsilon.tolist()) for record in fluctuation.folds
                )
            # The fold average weighs every fold 1/V, and the stacked report by its mass.
            equal = _equal_fold_weights(data, pooled, indices, stratum_of)
            # The *targets* to rebuild per fold, not the parameter names the pooled fit
            # produced: a target reports one parameter per arm, and `targets_for` selects
            # by target name. A target that a fold cannot evaluate is dropped there by
            # `drop_undefined`, which is what `_average_over_folds` then reconciles.
            if data.has_strata and self.cv_evaluation:
                # X28: the stratum estimates average the fold plug-ins of each stratum, and
                # the marginal estimates are their share mixtures.
                assert targeting_submodel is not None
                fold_evaluated, per_fold_values = self._fold_evaluated_strata(
                    data,
                    targeted,
                    group,
                    submodel,
                    targeting_submodel,
                    fluctuation,
                    requested,
                    level,
                    reference,
                    indices,
                    marginal_names,
                    raw=raw,
                    folds=equal,
                )
                fold_evaluated = _carry_cell_status(fold_evaluated, pooled)
                fold_evaluated_report.update(fold_evaluated)
                fold_estimates.update(per_fold_values)
                estimates.update(fold_evaluated)
                continue
            model = targeted.effect_modification or targeted.msm
            left_out = (
                weightless_folds(data.weights, indices, repeat)
                if model is None
                else folds_without_projection(model, data.weights, indices, repeat)
            )
            per_fold = [
                {}
                if fold in left_out
                else self._fold_estimates(
                    data,
                    targeted,
                    group,
                    submodel,
                    fluctuation,
                    requested,
                    level,
                    index,
                    ratio_inverse=ratio_inverse,
                    raw_submodel=None if raw is None else raw[0],
                )
                for fold, index in enumerate(indices)
            ]  # regimes ride along on `nuisance`, and are sliced per fold below
            fold_evaluated = _carry_cell_status(
                _average_over_folds(
                    per_fold,
                    tuple(pooled),
                    indices,
                    binary=data.family == "binomial",
                    n=data.n,
                    cluster=data.cluster,
                    alpha=level,
                    centring=_fold_centring(self, data, pooled, reference),
                    folds=equal,
                    left_out=tuple(left_out.values()),
                    outcome=data.outcome,
                ),
                pooled,
            )
            if not REFIT.get():
                from ..inference._readings import annotate, fold_findings

                masses = _conditional_centring(
                    data, fold_evaluated, reference, self._known_score(data, "att")
                )
                for key, part in fold_evaluated.items():
                    mass = masses.get(key, data.weights)
                    active = np.ones(data.n, bool)
                    if key in stratum_of and data.strata is not None:
                        active &= data.strata == stratum_of[key]
                    items = fold_findings(key, indices, mass, data.cluster, active, update=False)
                    fold_evaluated[key] = annotate(part, items)
            fold_evaluated_report.update(fold_evaluated)
            fold_estimates.update(
                {
                    name: tuple(values[name].psi for values in per_fold)
                    for name in fold_evaluated  # only the estimands every fold could compute
                }
            )
            estimates.update(fold_evaluated if self.cv_evaluation else pooled)

        # Stamped at the one place every estimate this estimator produces comes from, so
        # ``fit``, ``retarget`` and every sensitivity sweep that retargets a perturbed
        # input all report the same status.  Stamping in ``fit`` alone would leave the
        # truncation curve and the refutations building intervals the fit itself refuses.
        # The two fold-level reports are stamped here too, because ``CVTargeting``
        # publishes their standard errors and reads its status off them. A clustered fit
        # that supplies inference also takes its Student t reference here, from the rows
        # each estimate reads, so no builder sets degrees of freedom of its own.
        status = self._inference_status(prepared)
        if (
            status == "influence_curve"
            and self.cv_evaluation
            and indices
            and data.cluster is not None
            and smallest_training_clusters(
                data.cluster, indices, data.weights if data.is_weighted else None
            )
            < MINIMUM_FOLD_TRAINING_CLUSTERS[nuisance.treatment_mechanism]
        ):
            # X54 (e): the fold-evaluated variance is calibrated from the training-complement
            # floor of the fit's mechanism (few-cluster-fold-variance). Below it the nuisances
            # of some fold are fitted on too few clusters, and the interval is labelled.
            status = "few_cluster_plugin"
            from .._cautions import Caution
            from ..inference._readings import annotate

            training = smallest_training_clusters(
                data.cluster, indices, data.weights if data.is_weighted else None
            )
            item = Caution(
                "thin_data",
                "few_clusters",
                training,
                MINIMUM_FOLD_TRAINING_CLUSTERS[nuisance.treatment_mechanism],
                "training clusters",
            )
            estimates = {name: annotate(part, [item]) for name, part in estimates.items()}
            fold_evaluated_report = {
                name: annotate(part, [item]) for name, part in fold_evaluated_report.items()
            }
        cluster_reference = (
            None
            if prepared.cluster is None
            else ClusterReference(
                prepared.cluster,
                weights=prepared.weights if prepared.is_weighted else None,
                strata=prepared.strata,
                stratum_of=stratum_of,
                arms=treatment_arms(prepared),
                centring_of=_conditional_centring(
                    prepared,
                    {**estimates, **pooled_report, **fold_evaluated_report},
                    reference,
                    self._known_score(prepared, "att"),
                ),
                reads=point_arms_read(
                    {*estimates, *pooled_report, *fold_evaluated_report}, prepared, self, reference
                ),
            )
        )
        headline_reference: ClusterReference | None = cluster_reference
        if cluster_reference is not None and self.cv_evaluation and indices:
            # The headline is the fold-evaluated report, whose variance has J - V degrees of
            # freedom at every cluster count (ClusterReference). The stacked report keeps
            # J - 2 below 40 clusters and the normal reference from 40.
            headline_reference = cluster_reference.with_fold_evaluated(
                fold_evaluated_report, len(indices)
            )
        # A floor family's floor holds for the ATE its study measured at every count. Every
        # other estimate reads its own kind's floor, or 40 when no study sets it
        # (estimand_interval_floor, X54 (l)); the floor and its reason ride on the estimate.
        family = point_fit_floor_family(self, data)
        # What the evaluated working model or projection says about its coefficients' floors
        # (X339). Outside the families every estimate reads the default floor, and without
        # clusters none is read, so there the model is not asked.
        model_scope = (
            PointModelScope.unread()
            if family is None or prepared.cluster is None
            else point_model_scope(nuisance, prepared)
        )
        reported = tuple(
            dict.fromkeys(
                name
                for report in (estimates, pooled_report, fold_evaluated_report)
                for name in report
            )
        )
        floor_records: dict[str, tuple[int, str | None]] = {}
        effective_records: dict[str, EffectiveClusters] = {}

        def effective_of(name: str) -> EffectiveClusters | None:
            # The design-only count of one estimate: the fit's, with the estimate's own
            # centring mass for an ATT or ATC (its dominance condition reads that mass).
            if prepared.cluster is None:
                return None
            if name not in effective_records:
                centring = (
                    None if cluster_reference is None else cluster_reference.centring_of.get(name)
                )
                effective_records[name] = fit_effective_clusters(prepared, centring=centring)
            return effective_records[name]

        def estimand_status(name: str) -> InferenceStatus:
            if name == MEASURED_POINT_ESTIMAND:
                # The measured contrast reads the family floor, at which the fit's status was
                # read (cluster_inference_status).
                floor_records[name] = (cluster_interval_floor(family, longitudinal=False), None)
                return status
            kind, reason, follow = point_estimand_kind(
                name,
                estimator=self,
                data=prepared,
                regimes=regimes,
                names=reported,
                scope=model_scope,
                family=family,
            )
            floor, below, why = estimand_interval_floor(
                family, kind, longitudinal=False, follow=follow, reason=reason
            )
            floor_records[name] = (floor, why)
            return unmeasured_estimand_status(
                status,
                effective_of(name),
                floor=floor,
                below=below,
            )

        if calibration:
            estimates = _with_calibration(estimates, calibration)
            pooled_report = _with_calibration(pooled_report, calibration)
            fold_evaluated_report = _with_calibration(fold_evaluated_report, calibration)
        statuses = {name: estimand_status(name) for name in reported}
        ordered = _with_floors(
            stamp_inference(
                _in_report_order(estimates, requested),
                statuses,
                headline_reference,
                classification,
            ),
            family,
            prepared,
            floor_records,
            effective_of,
        )
        detail = (
            CVTargeting(
                n_folds=len(indices),
                fold_sizes=tuple(int(index.size) for index in indices),
                variance={name: value.variance for name, value in fold_evaluated_report.items()},
                fold_estimates=fold_estimates,
                epsilon=epsilon,
                fold_epsilon=fold_epsilon,
                headline="fold_evaluated" if self.cv_evaluation else "pooled",
                pooled=_in_report_order(pooled_report, requested),
                fold_evaluated=_in_report_order(fold_evaluated_report, requested),
                backend=data.backend,
            ).stamped(statuses, cluster_reference, classification)
            if indices
            else None
        )
        return ordered, fluctuations, detail

    def _observed_law_estimates(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        requested: Sequence[str],
        alpha_sig: float,
        reference: float,
        index: IntArray | None = None,
    ) -> dict[str, ParameterEstimate]:
        """The estimates of a fit that reads the observed law alone, on ``index``'s rows.

        :func:`_reads_observed_law_only` holds the composition: the complete-outcome
        natural-course mean, whose estimate and influence curve
        (:attr:`~cleverly.targets.TargetContext.observed_mean`) read the outcome and the
        weights only. No nuisance was fitted, so the estimates are built through
        :meth:`_estimates_for` from a submodel with no clever covariate and a fluctuation
        that moved nothing; neither is reported, and every inference status, bound and
        cell check is the one the ``mean`` group applies.
        """
        n = data.n
        empty = np.zeros((n, 0), dtype=float)
        submodel = Submodel(
            empty,
            {float(arm): empty for arm in data.arm_codes},
            (),
            "mean",
        )
        fluctuation = Fluctuation(
            epsilon=np.zeros(0, dtype=float),
            targeted=nuisance.outcome,
            score=np.zeros(0, dtype=float),
            converged=True,
            n_iter=0,
            trace=(),
            method="linear",
            names=(),
        )
        return self._estimates_for(
            data,
            nuisance,
            "mean",
            submodel,
            fluctuation,
            requested,
            alpha_sig,
            reference,
            index=index,
        )

    def _fold_estimates(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        submodel: Submodel,
        fluctuation: Fluctuation,
        supported: Sequence[str],
        alpha_sig: float,
        index: IntArray,
        raw_submodel: Submodel | None = None,
        ratio_inverse: FloatArray | None = None,
    ) -> dict[str, ParameterEstimate]:
        """Every estimand this group supports, computed inside one validation fold.

        The caller skips a fold without positive weight. In a fold with weight a
        counterfactual mean at the boundary can leave a ratio undefined. This fold's
        report omits the ratio and :func:`_average_over_folds` warns about the omission.

        Only a target that declares ``undefined_when`` may be dropped, and only its own
        entry is lost.  This replaces a bare ``except ValueError`` that retried without
        ``{"rr", "or"}`` and then returned an empty dict -- which turned any exception
        anywhere in the estimate path into a fold that silently reported nothing.
        """
        return self._estimates_for(
            data,
            nuisance,
            group,
            submodel,
            fluctuation,
            supported,
            alpha_sig,
            self._reference_arm(data, nuisance.regimes, nuisance.policies),
            ratio_inverse=ratio_inverse,
            index=index,
            drop_undefined=True,
            raw_submodel=raw_submodel,
        )

    @staticmethod
    def _groups(estimands: Sequence[str], data: CausalData | None = None) -> list[TargetGroup]:
        """Which fluctuations must be fit to cover the requested estimands.

        Each estimand family gets its own targeting step, because each has its own
        efficient influence function and therefore its own score equation to solve.
        A log-ratio conditional contrast on data with baseline strata adds the stratified
        fluctuation of its stratum names right after its own group, which then reports
        only the marginal names (P1 plan 2.2).
        """
        groups = groups_for(estimands)
        if data is not None and data.has_strata and "effect_modification_ratio" in groups:
            groups.insert(groups.index("effect_modification_ratio") + 1, STRATIFIED_RATIO_GROUP)
        return groups

    def targeting_spec(self) -> TargetingSpec:
        """The targeting settings this estimator would use, as one object.

        Recorded on every result via :attr:`TMLEConfig.targeting_spec`, so re-solving
        a fluctuation never needs the estimator itself.
        """
        return TargetingSpec(
            targeting=self.targeting,
            fluctuation=self.fluctuation,
            target_weights=self.target_weights,
            alpha=self.alpha,
            max_iter=self.max_iter,
            tol=self.tol,
            step_size=self.step_size,
            stopping=self.stopping,
            step_bound=self.step_bound,
            step_search=self.step_search,
            iterate=self.iterate,
        )

    def _fold_strata(self, data: CausalData) -> FloatArray | None:
        """What the outer folds are balanced on, as one code per row.

        ``None`` when there is nothing to balance.  A dose is the case that matters:
        stratifying on it would ask for folds balanced on a variable whose every value is
        its own stratum, which caps the fold count at the rarest "class" -- one row -- and
        refuses to split at all.  The density's bins are what a continuous treatment
        stratifies on in spirit, and they are chosen inside ``fit_conditional_density``
        from the training rows of each fold, so they cannot be known here without leaking
        the split into itself.

        Every fit reaches this method with ``stratify_folds="none"`` and leaves at the
        first branch below.  :meth:`_cross_fit_policy_reason` refuses the other two
        policies at construction, and again in :meth:`_resolve_estimands_for_data` for a
        copied or modified estimator, and it refuses them under cross-fitting and
        at every selector-based collaborative setting. The remaining branches are therefore
        reachable only by replacing this method, which is what the deliberate-mutation controls in
        ``tests/unit/test_fold_policy_rules.py`` do to put a stratified split into
        production.  The two ``"treatment+outcome"`` refusals that used to stand here
        were deleted for the same reason: no fit could meet them.
        """
        if self.stratify_folds == "none":
            return None
        if _has_no_arms(data):
            return None
        if self.stratify_folds == "treatment":
            return data.treatment
        outcome = np.where(data.observed, data.outcome, -1.0)
        codes: FloatArray = np.unique(
            np.column_stack([data.treatment, outcome]), axis=0, return_inverse=True
        )[1].astype(float)
        return codes

    def crossfit_plan(self, data: CausalData) -> CrossFitPlan:
        """The fold policy this estimator declared, as one object.

        Recorded on every result via :attr:`TMLEConfig.crossfit`, beside the fold count
        the fit actually ran.  The two can differ -- ``resolve_n_folds`` caps at the
        rarest stratum and again at the cluster count -- and the warnings that say so are
        gone by the time anyone reads the result.

        Takes ``data`` because two of the fields are answers about it rather than
        settings: whether clusters were declared, and whether the treatment has strata to
        balance at all.  Both decisions are made here and in :meth:`_folds`, which is one
        place too many, so :meth:`_folds` reads them off the plan.

        ``stratify_by`` records what the folds were held to.  It is empty on every fit
        this version runs, because :meth:`_cross_fit_policy_reason` refuses the two
        balancing policies wherever a split is drawn.  The field stays because a copied or
        modified estimator can declare such a policy, and the plan records it before the
        fit refuses it.  ``scheme`` names
        only the splits this version draws for the same reason: ``"stratified"`` and
        ``"stratified-grouped"`` needed a nonempty ``stratify_by``, so no fit could record
        them, and they were deleted.

        ``aggregate`` is ``"mean"`` on a learned-rule fit, which reports the mean over its
        splits (:meth:`_combine_repeats`), and ``"median"`` on every other fit.
        """
        cross_fit = self.cross_fit
        supplied = self.split_plan
        stratify_by: tuple[str, ...]
        if not cross_fit or _has_no_arms(data) or self.stratify_folds == "none":
            stratify_by = ()
        elif self.stratify_folds == "treatment":
            stratify_by = (data.treatment_name,)
        else:
            stratify_by = (data.treatment_name, data.outcome_name)
        clustered = cross_fit and data.cluster is not None
        if supplied is not None:
            scheme = "supplied"
        elif not cross_fit:
            scheme = "none"
        elif clustered:
            scheme = "grouped"
        else:
            scheme = "vfold"
        return CrossFitPlan(
            n_folds=self.n_folds if cross_fit else 1,
            learner_folds=self.learner_folds,
            scheme=scheme,
            stratify_by=stratify_by,
            random_state=self.random_state,
            repeats=self.repeats,
            aggregate="median" if self.learned_rule is None else "mean",
        )

    def _variance_mechanism(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        mean_bounds: tuple[float, float],
        conditional_bounds: tuple[float, float],
        reference: float,
        *,
        auto_mean: bool,
        auto_conditional: bool,
        intermediate_value: float | None = None,
    ) -> VarianceMechanism | None:
        """The calibrated variance propensity of one draw, or ``None`` where none applies.

        ``None`` with ``calibrate_propensity=False``, on an engine that does not calibrate
        (:attr:`_calibrates_variance`), and on a fit whose curve reads anything but an estimated
        mechanism of a discrete treatment at its arms: a declared mechanism, a Riesz
        representer, regimes, policies, incremental effects, an MSM, effect modification, an
        intermediate, a learned rule or an unobserved treatment. ``auto_mean`` and
        ``auto_conditional`` say whether each family's bound is the ``"auto"`` rule, which does
        not clip the calibrated propensity; a numeric bound truncates it. A stratified fit
        calibrates each stratum on its own rows.
        """
        if not (self.calibrate_propensity and self._calibrates_variance):
            return None
        prop = nuisance.propensity
        if (
            data.treatment_kind != "discrete"
            or data.is_continuous_treatment
            or self.learned_rule is not None
            or intermediate_value is not None
            or data.has_intermediate
            or nuisance.riesz is not None
            # A plain fitted mechanism only: a declared (`KnownPropensity`), weight-tilted
            # (`TiltedPropensity`) or unfitted one reads as it is.
            or type(prop) is not Propensity
            or any(
                part is not None
                for part in (
                    nuisance.regimes,
                    nuisance.policies,
                    nuisance.incremental,
                    nuisance.msm,
                    nuisance.effect_modification,
                    nuisance.treatment_observation,
                )
            )
        ):
            return None
        if any(arm not in prop.arms for arm in data.arm_codes):
            return None
        # The fitted mechanism orders the rows untruncated.
        return variance_mechanism(
            np.asarray(prop.values, dtype=float),
            prop.bounded(mean_bounds),
            prop.bounded(conditional_bounds),
            prop.columns_for(data.treatment),
            np.asarray(data.weights, dtype=float),
            prop.column_for(reference),
            PROPENSITY_CALIBRATION_MIN_TREATED,
            auto_bound=resolve_g_bounds("auto", self._bounds_n(data), for_att=False)[0],
            cluster=None if data.cluster is None else np.asarray(data.cluster),
            mean_bounds=None if auto_mean else mean_bounds,
            conditional_bounds=None if auto_conditional else conditional_bounds,
            strata=None if data.strata is None else np.asarray(data.strata),
        )

    def _count_mechanism(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        config: TMLEConfig,
        reference: float,
    ) -> VarianceMechanism | None:
        """The variance propensity the arm counts read at ``config``'s bounds, as the curve does."""
        if missing_data_route(self, data) == "composite":
            return None
        n = self._bounds_n(data)
        return self._variance_mechanism(
            data,
            nuisance,
            config.g_bounds,
            config.g_bounds_conditional,
            reference,
            auto_mean=self.g_bounds == "auto"
            and tuple(config.g_bounds) == resolve_g_bounds("auto", n, for_att=False),
            auto_conditional=self.g_bounds == "auto"
            and tuple(config.g_bounds_conditional) == resolve_g_bounds("auto", n, for_att=True),
        )

    def _variance_submodels(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        variance: VarianceMechanism,
        intermediate_value: float | None,
        missingness_override: FloatArray | None,
        nuisance_bound: float | None,
        reference: float,
    ) -> tuple[Submodel, Submodel]:
        """The marginal and the targeting submodel of ``group`` at the variance propensity.

        Built as :meth:`_submodel` and :meth:`_stratified_submodel` build them, from the
        nuisances with the propensity swapped for the variance one, which is already truncated
        as the fit's bounds say (:func:`variance_mechanism`); so the builders get the unit
        interval and clip nothing more.
        """
        values = variance.conditional if group in ("att", "atc") else variance.mean
        swapped = replace(
            nuisance,
            propensity=Propensity(values, nuisance.propensity.arms, simplex=False),
        )
        unclipped = (0.0, 1.0)
        submodel = self._submodel(
            data,
            swapped,
            group,
            unclipped,
            intermediate_value,
            missingness_override,
            nuisance_bound,
            reference,
        )
        targeting_submodel = (
            self._stratified_submodel(
                data,
                swapped,
                group,
                unclipped,
                intermediate_value,
                missingness_override,
                nuisance_bound,
                reference,
            )
            if data.has_strata
            else submodel
        )
        return submodel, targeting_submodel

    def _calibration_shifts(
        self,
        data: CausalData,
        targeted: NuisanceEstimates,
        group: TargetGroup,
        raw: Submodel,
        calibrated: Submodel,
        fluctuation: Fluctuation,
        requested: Sequence[str],
        level: float,
        reference: float,
        variance: VarianceMechanism,
        natural_course: ArmMean | None = None,
        intermediate_value: float | None = None,
    ) -> dict[str, PropensityCalibration]:
        """Each estimate's plug-in variance at the variance propensity over the one at raw ``g``."""
        with variance_refit():
            before, after = (
                self._estimates_for(
                    data,
                    targeted,
                    group,
                    submodel,
                    fluctuation,
                    requested,
                    level,
                    reference,
                    natural_course=natural_course if group == "mean" else None,
                    raw_submodel=aligned_to,
                    intermediate_value=intermediate_value,
                    align_folds=_alignment_groups(fluctuation, data),
                )
                for submodel, aligned_to in ((raw, None), (calibrated, raw))
            )
        return _calibration_records(before, after, variance)

    def _submodel(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        intermediate_value: float | None,
        missingness_override: FloatArray | None,
        nuisance_bound: float | None = None,
        reference: float | None = None,
    ) -> Submodel:
        lower = self.nuisance_bound if nuisance_bound is None else float(nuisance_bound)
        submodel = build_submodel(
            data,
            nuisance,
            group,
            bounds=bounds,
            nuisance_bound=lower,
            intermediate_value=intermediate_value,
            missingness_override=missingness_override,
            reference=reference,
        )
        if (
            group not in ("att", "atc")
            or not self.cross_fit
            or nuisance.folds.is_single
            or (self.targeting_scheme == "pooled" and not self.cv_evaluation)
        ):
            return submodel

        # A fold-evaluated CV-TMLE updates fold-specific distributions. ATT/ATC's
        # gradient contains the empirical arm probability of that distribution, so its
        # clever covariate must be rebuilt with each validation fold's probability before
        # the pieces are stacked (common epsilon) or solved separately (the extension).
        # Restricting a covariate built with the full-sample share would target a different
        # score. The Levy/tmle3 stacked report uses the full empirical distribution and
        # therefore correctly keeps the full-sample share above.
        pieces = []
        for _, test in nuisance.folds:
            if not np.any(data.weights[test] > 0.0):
                # This fold has no arm shares. Its rows enter no weighted mean.
                pieces.append((test, restrict(submodel, test)))
                continue
            fractions = np.array(
                [arm_share(data.treatment, data.weights, arm, mask=test) for arm in nuisance.arms],
                dtype=float,
            )
            fold_submodel = build_submodel(
                data,
                nuisance,
                group,
                bounds=bounds,
                nuisance_bound=lower,
                intermediate_value=intermediate_value,
                missingness_override=missingness_override,
                reference=reference,
                arm_fractions=fractions,
            )
            pieces.append((test, restrict(fold_submodel, test)))
        return stitch(pieces, data.n)

    def _stratified_submodel(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        intermediate_value: float | None,
        missingness_override: FloatArray | None,
        nuisance_bound: float | None,
        reference: float,
    ) -> Submodel:
        r"""One disjoint score block per baseline stratum.

        For stratum ``s`` the block is ``I(S=s) H_s / P_n(S=s)``.  ``H_s`` is
        rebuilt with the *conditional* arm shares for ATT/ATC; multiplying a globally
        normalised conditional-effect covariate, as a generic wrapper would do, targets
        the wrong denominator.  The blocks have disjoint support, so no redundant
        marginal column is added: the marginal score is their empirical weighted sum.

        Arm shares are read only on an arm-coded treatment.  A continuous dose has no arm
        shares, and the natural-course group fits no treatment model.
        """
        assert data.strata is not None
        lower = self.nuisance_bound if nuisance_bound is None else float(nuisance_bound)
        probabilities = stratum_probabilities(data)
        # A vector treatment with a continuous component has no arms either; its only
        # group is the policy group, which reads no arm share.
        # The declared fallback has already checked the requested arms in
        # _check_arm_weights. The mean submodel discards arm fractions.
        decision = nuisance.arm_decision
        reads_shares = (
            group != "natural_course"
            and not (group == "mean" and decision is not None and decision.fallback)
            and data.treatment_kind != "vector"
            and not data.is_continuous_treatment
        )
        pieces: list[Submodel] = []
        if group == "msm" and data.is_continuous_treatment:
            # A continuous MSM's covariate reads no stratum quantity: one covariate serves
            # every stratum's block, formed a row tile at a time (X142 9z Part B).
            shared = build_submodel(
                data,
                nuisance,
                group,
                bounds=bounds,
                nuisance_bound=lower,
                intermediate_value=intermediate_value,
                missingness_override=missingness_override,
                reference=reference,
            )
            labels = [data.stratum_label(code) for code in range(data.n_strata)]
            return stratify([shared] * data.n_strata, data.strata, probabilities, labels)
        for code in range(data.n_strata):
            mask = data.strata == code
            fractions = None
            if reads_shares:
                fractions = np.array(
                    [
                        arm_share(data.treatment, data.weights, arm, mask=mask)
                        for arm in nuisance.arms
                    ],
                    dtype=float,
                )
                if fractions.size and np.any(fractions <= 0.0):
                    raise absent_arm_error(data, nuisance.arms, fractions, code, group)
            pieces.append(
                build_submodel(
                    data,
                    nuisance,
                    group,
                    bounds=bounds,
                    nuisance_bound=lower,
                    intermediate_value=intermediate_value,
                    missingness_override=missingness_override,
                    reference=reference,
                    arm_fractions=fractions,
                )
            )
        labels = [data.stratum_label(code) for code in range(data.n_strata)]
        return stratify(pieces, data.strata, probabilities, labels)

    def _solve(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        submodel: Submodel,
        stop: StopContext | None = None,
        intermediate_value: float | None = None,
        carry: tuple[CarryItem, ...] = (),
    ) -> tuple[Submodel, Fluctuation]:
        """Solve the fluctuation, pooled over folds or one fluctuation per fold.

        Returns the submodel beside the fluctuation because under fold-wise targeting the
        two are no longer independent: a covariate that reads a fold-specific quantity --
        a log-ratio contrast's ``beta`` -- differs between folds, and the score has to be
        taken against the covariate each row was actually fluctuated by.  For every other
        group the returned submodel is the one that went in, value for value.

        ``stop`` is the stopping-rule context over all the rows.  A fold-targeted solve
        receives ``stop.restrict(test)``, so its threshold counts the fold's own units.
        """
        scaled = nuisance.scaler.scale(data.outcome)
        floors = floor_source(
            data, nuisance, submodel.group, self.alpha, intermediate_value=intermediate_value
        )
        if self.targeting_scheme == "fold" and self.cross_fit:
            if not nuisance.folds.is_single:
                projects = nuisance.msm is not None or nuisance.effect_modification is not None

                def one_fold(test: IntArray) -> tuple[Submodel, Fluctuation]:
                    along, weights = restrict(submodel, test), data.weights[test]
                    observed = data.observed[test]
                    if projects:
                        root = np.sqrt(weights[observed])[:, None]
                        dependent = dependent_columns(along.observed[observed] * root)
                        along = replace(along, singular=dependent)
                    return along, self._solve_rows(
                        scaled[test],
                        _slice_fit(nuisance.outcome, test),
                        along,
                        weights,
                        observed,
                        floor=floors.at(test),
                        warn=False,
                        stop=None if stop is None else stop.restrict(test),
                    )

                return self._solve_by_fold(
                    data,
                    nuisance,
                    one_fold,
                    submodel.group,
                    partial(restrict, submodel),
                )
            # Only reachable when resolve_n_folds collapsed the split -- too few units
            # in the rarer treatment arm to stratify. The constructor already warned
            # about the cross_fit=False route, so this is the remaining silent one.
            _warn(
                "targeting_scheme='fold' was requested but the data supports only a "
                "single fold, so there is no validation split to target within; "
                "falling back to pooled targeting.",
                UserWarning,
                stacklevel=3,
            )
        return submodel, self._solve_rows(
            scaled,
            nuisance.outcome,
            submodel,
            self._validation_weights(data, nuisance),
            data.observed,
            floor=floors.at(),
            carry=carry,
            stop=stop,
        )

    def _validation_weights(self, data: CausalData, nuisance: NuisanceEstimates) -> FloatArray:
        """Weights for one common update over the validation losses.

        Levy's easy implementation stacks the out-of-fold predictions and runs the
        ordinary empirical-risk update. The pinned ``tmle3`` snapshot corroborates that
        path. It therefore keeps ``data.weights`` unchanged. The original fold-evaluated
        construction selected by
        ``cv_evaluation=True`` instead defines its risk as the equal average of the
        validation-fold empirical risks.  Those risks normalise observation weights
        *inside* each fold.  Multiplying a fold by ``n / (V * sum(w_fold))`` expresses
        that objective as one stacked regression, including when folds have unequal row
        counts or unequal sampling-weight mass.

        With baseline strata the normalisation is inside each fold and stratum
        (:func:`~cleverly.estimators._strata.fold_evaluated_stratum_weights`), because each
        reported stratum estimate averages the fold plug-ins of its stratum.

        A fold-specific update is invariant to multiplying all of its weights by a
        constant and never calls this helper.  A non-cross-fitted fit has no validation
        risks to average and likewise keeps the original empirical measure.
        """
        if not self.cv_evaluation or not self.cross_fit or nuisance.folds.is_single:
            return data.weights
        if data.has_strata:
            # Each reported stratum estimate averages fold plug-ins over the fold's rows in
            # the stratum, so its score normalises inside each fold and stratum (X28).
            return fold_evaluated_stratum_weights(data, [test for _, test in nuisance.folds])
        weights = np.array(data.weights, dtype=float, copy=True)
        n_folds = len(nuisance.folds)
        for _, test in nuisance.folds:
            mass = float(np.sum(weights[test]))
            if mass <= 0.0:
                raise ValueError("each validation fold must have positive observation-weight mass")
            weights[test] *= data.n / (n_folds * mass)
        return weights

    def _reduction(self, data: CausalData, nuisance: NuisanceEstimates) -> ReductionSpec | None:
        """How to refit the reduced-dimension regressions, or ``None`` for a plain fit.

        The extension point for the doubly-robust variant, and the one place a targeting
        step here needs a learner.  :class:`~cleverly.DRTMLE` returns a closure over the
        learners it resolved; every other estimator returns ``None``, which is what makes
        a plain ``TMLE`` handed somebody else's nuisances refuse rather than re-solve the
        extra equations against arrays it cannot refresh.
        """
        del data, nuisance
        return None

    def _solve_mechanism(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        nuisance_bound: float | None,
        stop: StopContext | None = None,
    ) -> tuple[Submodel, Fluctuation, NuisanceEstimates, Submodel]:
        """Alternate the outcome and the treatment mechanism, with one block per stratum.

        Returns the marginal submodel, the fluctuation, the re-tilted nuisances, and the
        submodel the fluctuation solved.  The last two submodels are one object without
        baseline strata.  With strata, both equations take one block per stratum
        (:func:`~cleverly.fluctuation.submodel.stratify_columns`), and the marginal submodel
        is rebuilt at the targeted tilt for the marginal estimates.  Its score is the
        ``P_n(S = s)``-weighted sum of the solved blocks.
        """
        lower = self.nuisance_bound if nuisance_bound is None else float(nuisance_bound)
        outcome_submodel = None
        mechanism_columns = None
        if data.has_strata:
            assert data.strata is not None
            strata = data.strata
            probabilities = stratum_probabilities(data)
            reference = self._reference_arm(data, nuisance.regimes, nuisance.policies)

            def outcome_submodel(current: NuisanceEstimates) -> Submodel:
                return self._stratified_submodel(
                    data, current, group, bounds, None, None, lower, reference
                )

            def mechanism_columns(targeted: InitialFit, tilt: IPSISet) -> FloatArray:
                return stratify_columns(
                    mechanism_covariate(group, targeted, tilt), strata, probabilities
                )

        solved, fluctuation, targeted = solve_with_mechanism(
            data,
            nuisance,
            group,
            self.targeting_spec(),
            bounds=bounds,
            nuisance_bound=lower,
            scaled=nuisance.scaler.scale(data.outcome),
            weights=self._validation_weights(data, nuisance),
            observed=data.observed,
            outcome_submodel=outcome_submodel,
            mechanism_columns=mechanism_columns,
            stop=stop,
        )
        if not data.has_strata:
            return solved, fluctuation, targeted, solved
        marginal = build_submodel(data, targeted, group, bounds=bounds, nuisance_bound=lower)
        return marginal, fluctuation, targeted, solved

    def _solve_reduction(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        nuisance_bound: float | None,
        stop: StopContext | None = None,
    ) -> tuple[Submodel, Fluctuation, Submodel]:
        """Solve a projection in one pass or alternate the arm-mean equations.

        Returns the marginal submodel, the fluctuation, and the submodel the outcome
        equation was solved along.  With baseline strata every equation takes one block per
        stratum (:class:`~cleverly.estimators.targeting.StratumBlocks`), and the last is the
        marginal submodel's blocks.  Without strata the two submodels are one object.

        Pooled only.  Fold-wise targeting would need each fold's reduced regressions fitted
        out of that fold and its own alternation run inside it, which is a derivation rather
        than a loop -- :class:`~cleverly.DRTMLE` refuses ``targeting_scheme="fold"`` by name
        rather than quietly targeting pooled, which is what the mechanism alternation does.
        """
        reduction = self._reduction(data, nuisance)
        if reduction is None:
            raise ValueError(
                "these nuisances carry reduced-dimension regressions, so the targeting step "
                "has two further score equations to solve, and solving them refits those "
                f"regressions against the targeted pair, which a {type(self).__name__} has "
                "no learners for. Retarget with the DRTMLE that fitted them, or drop "
                "`reduced` to report a plain TMLE under a plain TMLE's name."
            )
        if group == "effect_modification":
            submodel, fluctuation = solve_projection_once(
                data,
                nuisance,
                group,
                self.targeting_spec(),
                reduction=reduction,
                bounds=bounds,
                nuisance_bound=self.nuisance_bound if nuisance_bound is None else nuisance_bound,
                stop=stop,
            )
            return submodel, fluctuation, submodel
        blocks = stratum_blocks(data, nuisance)
        submodel, fluctuation = solve_with_reduction(
            data,
            nuisance,
            group,
            self.targeting_spec(),
            reduction=reduction,
            bounds=bounds,
            nuisance_bound=self.nuisance_bound if nuisance_bound is None else nuisance_bound,
            scaled=nuisance.scaler.scale(data.outcome),
            weights=data.weights,
            observed=data.observed,
            # Read off the estimator rather than left to the function's default. Only a
            # `DRTMLE` reaches here -- the branch above refuses any other estimator carrying
            # reduced regressions -- but the method is defined on `TMLE`, so the attribute is
            # fetched defensively rather than assumed onto a class that does not declare it.
            max_outer=getattr(self, "max_outer", DEFAULT_MAX_OUTER),
            blocks=blocks,
            stop=stop,
        )
        return submodel, fluctuation, submodel if blocks is None else blocks.submodel(submodel)

    def _solve_projection(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        nuisance_bound: float | None,
        stop: StopContext | None = None,
        intermediate_value: float | None = None,
    ) -> tuple[Submodel, Fluctuation]:
        """Alternate the projection and the fluctuation, pooled or fold by fold.

        Under fold-wise targeting each fold runs its own alternation and so gets its own
        ``beta``.  This removes cross-fold coupling through a pooled projection, but the
        rows in a fold still fit both the ``beta`` and epsilon used for that fold.  Each
        fold's score is zero at the beta its own rows were fluctuated at, so the stitched
        score is zero as well.
        """
        spec = self.targeting_spec()
        lower = self.nuisance_bound if nuisance_bound is None else float(nuisance_bound)
        scaled = nuisance.scaler.scale(data.outcome)
        alternate = partial(
            solve_with_projection,
            data,
            nuisance,
            group,
            spec,
            bounds=bounds,
            nuisance_bound=lower,
            scaled=scaled,
            weights=self._validation_weights(data, nuisance),
            observed=data.observed,
            stop=stop,
            intermediate_value=intermediate_value,
        )
        if self.targeting_scheme == "fold" and self.cross_fit and not nuisance.folds.is_single:
            per_fold: list[ProjectionFluctuation] = []

            def one_fold(test: IntArray) -> tuple[Submodel, Fluctuation]:
                fold_submodel, fold_fluctuation = alternate(rows=test, warn=False)
                record = fold_fluctuation.projection
                assert isinstance(record, ProjectionFluctuation)
                per_fold.append(record)
                return fold_submodel, fold_fluctuation

            def untargeted(test: IntArray) -> Submodel:
                assert nuisance.effect_modification is not None
                n_terms = nuisance.effect_modification.n_terms
                per_fold.append(
                    ProjectionFluctuation(beta=np.full(n_terms, np.nan), trace=((1, 0.0, 0.0),))
                )
                return _projection_submodel(
                    data,
                    nuisance,
                    group,
                    bounds,
                    lower,
                    np.zeros(n_terms),
                    test,
                    intermediate_value=intermediate_value,
                )

            submodel, fluctuation = self._solve_by_fold(data, nuisance, one_fold, group, untargeted)
            # There is no single beta the covariate was built at here -- each fold had its
            # own, which is the point -- but there is a single beta the coefficients are
            # *reported* at: the projection of the stitched targeted fit, which is the
            # solve `msm_coefficients` runs. That is what a diagnostic rebuilding the
            # covariate wants, so it is what the record carries, with the folds beside it.
            beta = reported_beta(nuisance, fluctuation.targeted, data.weights)
            assert beta is not None
            _warn_unsettled(group, per_fold)
            return submodel, replace(
                fluctuation,
                projection=ProjectionFluctuation(
                    beta=beta,
                    trace=tuple(
                        (i, *record.trace[-1][1:]) for i, record in enumerate(per_fold) if record
                    ),
                    converged=all(record.converged for record in per_fold),
                    failure=next(
                        (record.failure for record in per_fold if record.failure is not None), None
                    ),
                    folds=tuple(per_fold),
                ),
            )
        submodel, fluctuation = alternate()
        assert isinstance(fluctuation.projection, ProjectionFluctuation)
        _warn_unsettled(group, [fluctuation.projection])
        return submodel, fluctuation

    def _solve_rows(
        self,
        scaled: FloatArray,
        initial: InitialFit,
        submodel: Submodel,
        weights: FloatArray,
        observed: BoolArray,
        *,
        floor: OutcomeFloor,
        warn: bool = True,
        stop: StopContext | None = None,
        carry: tuple[CarryItem, ...] = (),
    ) -> Fluctuation:
        return solve_submodel(
            scaled,
            initial,
            submodel,
            weights,
            observed,
            self.targeting_spec(),
            floor=floor,
            warn=warn,
            carry=carry,
            stop=stop,
        )

    def _stop_context(self, data: CausalData, nuisance: NuisanceEstimates) -> StopContext | None:
        """What a declared stopping rule needs besides the score, or ``None`` under ``relative``.

        The unit of each row is its cluster (:attr:`~cleverly.data.CausalData.cluster`), else
        the row itself, and the span is the outcome range the solver's ``[0, 1]`` scale was
        mapped from.  Every solve that receives a subset of the rows takes
        :meth:`~cleverly.fluctuation._score.StopContext.restrict` of this one. Only units with
        positive observation weight in that subset enter the threshold.
        """
        if self.stopping == "relative":
            return None
        return StopContext(data.cluster, nuisance.scaler.range, positive_rows(data.weights))

    def _no_update(self, initial: InitialFit, submodel: Submodel) -> Fluctuation:
        """The record of a fold that holds no row of positive weight, which nothing moves."""
        zero = np.zeros(submodel.dim)
        if is_lazy(initial.arms):
            initial = InitialFit(initial.observed, cast("Any", initial.arms).materialize()[0])
        ruled = self.stopping != "relative"
        return Fluctuation(
            epsilon=zero,
            targeted=initial,
            score=zero,
            converged=True,
            n_iter=0,
            trace=(0.0,),
            method="iterative" if self.targeting == "iterative" else "one_step",
            names=submodel.names,
            score_scale=zero,
            absolute_score_weights=np.zeros_like(submodel.observed),
            stopping=self.stopping,
            thresholds=zero if ruled else None,
            rule_ratio=0.0 if ruled else None,
        )

    def _solve_by_fold(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        per_fold: Callable[[IntArray], tuple[Submodel, Fluctuation]],
        group: TargetGroup,
        untargeted: Callable[[IntArray], Submodel],
    ) -> tuple[Submodel, Fluctuation]:
        """The optional fold-specific targeting extension.

        Each fold's ``epsilon`` is fit only against rows whose nuisance predictions came
        from a model trained on the other folds.  Unlike common-update CV-TMLE, which fits
        one common coefficient by pooling the validation losses, this extension fits a
        coefficient separately on each validation fold.  The fold's outcomes therefore
        *do* contribute to the coefficient that fluctuates that fold; cross-fitting
        applies to the initial nuisance predictions, not to epsilon.

        The fold-specific targeted predictions are stitched back into a full-length fit.
        Because each fold's score is zero on its own rows, the pooled score -- a sum over
        folds -- is zero too, so the estimating equation is still solved exactly on the
        full sample.  The reported ``epsilon`` is the mass-weighted average across folds
        and is a summary only; the per-fold values are kept in
        :attr:`~cleverly.fluctuation.Fluctuation.folds`.

        Stitching gives the pooled report for this separate-epsilon extension. With
        ``cv_evaluation=True`` the same fold-specific updates can also be evaluated fold
        by fold, but the result remains the fold-specific extension rather than Zheng &
        van der Laan's common-update estimator.

        ``per_fold`` returns that fold's *covariate* as well as its fluctuation, because
        the two come apart when the covariate reads something fold-specific -- a log-ratio
        contrast's ``beta``, which is solved for on the fold's own rows so that no row
        contributes to any coefficient that fluctuates it.  The pieces are stitched back by
        index, so the pooled score is taken against the covariate each row was actually
        fluctuated by and stays exactly zero.  Where the covariate is the same on every
        fold, restricting and stitching returns the array that went in, value for value.

        A fold whose rows all have weight 0 has no score to solve.  It keeps its initial fit, its
        record holds a zero update, and ``untargeted`` returns the covariate of its rows, which
        enter no weighted mean.
        """
        n = data.n
        observed = np.empty(n)
        # Reassembled arm by arm from whatever arms the nuisance fit carries, rather than
        # from a hardcoded pair, so a fold-targeted fit needs no change per arm count.
        lazy = is_lazy(nuisance.outcome.arms)
        arms: Any = {} if lazy else {level: np.empty(n) for level in nuisance.outcome.arms}
        lazy_pieces: list[tuple[IntArray, Any]] = []
        fold_records: list[FoldFluctuation] = []
        pieces: list[tuple[IntArray, Submodel]] = []
        absolute_score_weight_parts: list[FloatArray] = []
        masses = []
        reasons: list[str] = []
        iterations = 0

        for _, test in nuisance.folds:
            if np.any(data.weights[test] > 0.0):
                fold_submodel, fold_fluctuation = per_fold(test)
            else:
                fold_submodel = untargeted(test)
                fold_fluctuation = self._no_update(
                    _slice_fit(nuisance.outcome, test), fold_submodel
                )
            pieces.append((test, fold_submodel))
            if fold_fluctuation.absolute_score_weights is None:  # pragma: no cover - invariant
                raise RuntimeError("a newly solved fold did not retain its absolute score weights")
            absolute_score_weight_parts.append(fold_fluctuation.absolute_score_weights)
            observed[test] = fold_fluctuation.targeted.observed
            if lazy:
                lazy_pieces.append((test, fold_fluctuation.targeted.arms))
            else:
                for level, values in fold_fluctuation.targeted.arms.items():
                    arms[level][test] = values
            fold_records.append(
                FoldFluctuation(
                    index=test,
                    epsilon=fold_fluctuation.epsilon,
                    score=fold_fluctuation.score,
                    converged=fold_fluctuation.converged,
                    n_iter=fold_fluctuation.n_iter,
                    trace=fold_fluctuation.trace,
                    score_scale=fold_fluctuation.score_scale,
                    thresholds=fold_fluctuation.thresholds,
                    rule_ratio=fold_fluctuation.rule_ratio,
                    best_iterate=fold_fluctuation.best_iterate,
                    outcome_floor=fold_fluctuation.outcome_floor,
                    separation=fold_fluctuation.separation,
                )
            )
            masses.append(float(data.weights[test].sum()))
            reasons.append(fold_fluctuation.failure or "unknown")
            iterations += fold_fluctuation.n_iter

        if lazy:
            # Each fold's targeted node values were formed once by its solve; the stitched
            # arms read each row from its fold's copy.
            arms = stitch_lazy(lazy_pieces, n)
        targeted = InitialFit(observed, arms)
        weights_array = np.asarray(masses)
        epsilon = np.average(
            np.vstack([record.epsilon for record in fold_records]), axis=0, weights=weights_array
        )
        scaled = nuisance.scaler.scale(data.outcome)
        submodel = stitch(pieces, n)
        score = score_columns(
            scaled, targeted.observed, submodel.observed, data.weights, data.observed
        )
        scale = score_scale(submodel.observed, data.weights, data.observed)
        score_before = score_columns(
            scaled, nuisance.outcome.observed, submodel.observed, data.weights, data.observed
        )

        # Per-fold solves run with warn=False so ten folds cannot emit ten warnings.
        # That left a fold-targeted fit able to fail in three folds of ten and say
        # nothing at all, since the pooled score can still look solved: each fold's
        # score is near zero on its own rows and the failures average out. Report the
        # count once, naming the modes.
        failed = [i for i, record in enumerate(fold_records) if not record.converged]
        separation = joined_separation(fold_records, n)
        modes = sorted({reasons[i] for i in failed})
        if failed:
            _warn(
                f"{len(failed)} of {len(fold_records)} fold(s) did not converge in the "
                f"{group!r} targeting step ({', '.join(modes)}). The pooled score "
                "can still look solved because each fold's score is near zero on its own "
                "rows; inspect res.fluctuations[group].folds for the per-fold detail.",
                ConvergenceWarning,
                stacklevel=3,
            )

        return submodel, Fluctuation(
            epsilon=epsilon,
            targeted=targeted,
            score=score,
            # Under a declared rule each fold met or missed the rule on its own units, so the
            # pooled verdict is that every fold met it; the pooled score is not judged on a
            # ruler no fold used.  The same holds for a walk whose test does not read how the
            # columns are coded: the relative score of the pooled columns would.
            converged=(
                separation is None and bool(relative_score(score, scale) <= self.tol)
                if self.stopping == "relative"
                and not (
                    submodel.free_basis
                    and (self.targeting == "one_step" or self.step_bound is not None)
                )
                else all(record.converged for record in fold_records)
            ),
            n_iter=iterations,
            # These are independent fold solves, not one iteration trajectory.
            trace=(),
            method="iterative" if self.targeting == "iterative" else "one_step",
            names=submodel.names,
            score_scale=scale,
            folds=tuple(fold_records),
            score_initial=score_before,
            n_solver_calls=len(fold_records),
            failure=dominant_failure(reasons, failed),
            # Each fold solved its own projection, so there is no single beta the pooled
            # covariate was built at; the per-fold ones live on the pieces that were
            # stitched, and the *reported* coefficients come from the stitched fit.
            projection=None,
            # Keep each fold solver's own scoring weights.  In particular,
            # ``cv_evaluation=True`` normalises observation-weight mass inside a fold;
            # recomputing from ``data.weights`` here would restore the unequal masses the
            # fitted validation-risk objective deliberately removed.  Row order is not
            # needed by the concentration diagnostic, while column order is shared by the
            # stitched submodels and checked above.
            absolute_score_weights=np.vstack(absolute_score_weight_parts),
            outcome_floor=joined_floor(fold_records),
            separation=separation,
            stopping=self.stopping,
            # The largest fold ratio. The thresholds differ by fold (each counts its own
            # units) and live on `folds`, so the pooled record holds none.
            rule_ratio=(
                None
                if self.stopping == "relative"
                else max(
                    record.rule_ratio for record in fold_records if record.rule_ratio is not None
                )
            ),
        )

    @staticmethod
    def _parameter_axis(
        data: CausalData,
        regimes: RegimeSet | None,
        policies: PolicySet | None,
        incremental: IPSISet | None,
        msm: MSMSet | None,
        contrast: EffectModificationSet | None = None,
    ) -> tuple[tuple[float, ...], dict[float, Any]]:
        """The codes this fit's parameters are keyed by, and what to report them as.

        Exactly one of the four sources is live, which :meth:`_validate_settings` and
        :meth:`_check_policies` have already established: a fit cannot declare two of the
        keywords, and a continuous treatment must declare ``policies=``.

        The working model's codes index its *terms*, not its arms -- which is the whole of
        what makes ``msm`` a fourth axis rather than a target on the arm axis.
        """
        if contrast is not None:
            return contrast.codes, dict(contrast.labels)
        if msm is not None:
            return msm.codes, dict(msm.labels)
        if policies is not None:
            return policies.codes, dict(policies.labels)
        if incremental is not None:
            return incremental.codes, dict(incremental.labels)
        if regimes is not None:
            return regimes.codes, dict(regimes.labels)
        return data.arm_codes, {arm: data.arm_label(arm) for arm in data.arm_codes}

    def _corrections(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        fluctuation: Fluctuation,
        targeted: InitialFit,
        scaled: FloatArray,
        submodel: Submodel,
    ) -> dict[float, FloatArray] | None:
        """``D*_Q + D*_g`` per arm for a doubly-robust fit, ``None`` for every other.

        ``submodel`` is the mean submodel the estimates read. This hook does not read it; the
        per-arm :class:`~cleverly.CTMLE` reads its clever covariate.
        """
        del submodel
        parts = correction_parts(data, nuisance, fluctuation, targeted, scaled)
        return None if parts is None else parts.total()

    def _known_score(self, data: CausalData, group: str) -> dict[float, FloatArray] | None:
        """The declared mechanism by arm code, for the known-score ATT and ATC; else ``None``.

        Only the ``att`` and ``atc`` groups read it, and only under
        ``conditional_form="known_score"``, which the preflight admits only beside a declared
        mechanism (:meth:`_refuse_known_score`).
        """
        if group not in ("att", "atc") or self._conditional_form() != "known_score":
            return None
        known = data.known_treatment
        if known is None:  # pragma: no cover - refused by the preflight
            raise CapabilityError.from_refusal(KNOWN_SCORE_ESTIMATED_REFUSAL)
        values = np.asarray(known.values, dtype=float)
        return {code: values[:, j] for j, code in enumerate(data.arm_codes)}

    def _conditional_form(self) -> str:
        """The ATT and ATC summary, ``"arm_mean"`` for a subclass that never sets it."""
        return str(getattr(self, "conditional_form", "arm_mean"))

    def _estimates_for(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        submodel: Submodel,
        fluctuation: Fluctuation,
        requested: Sequence[str],
        alpha_sig: float,
        reference: float,
        index: IntArray | None = None,
        drop_undefined: bool = False,
        natural_course: ArmMean | None = None,
        cell_rows: IntArray | None = None,
        raw_submodel: Submodel | None = None,
        align_folds: Sequence[IntArray] | None = None,
        fold_transfer: FoldTransfer | None = None,
        intermediate_value: float | None = None,
        ratio_inverse: FloatArray | None = None,
    ) -> dict[str, ParameterEstimate]:
        """Build every estimand that this fluctuation supports.

        ``cell_rows`` are the rows the constant-cell check reads
        (:func:`~cleverly.inference.influence.bounded_status`) on the stratum or sample.
        ``None`` reads every row on the whole sample and sets no status on a
        fold-evaluated call, whose estimates take the whole-sample status
        (:func:`_carry_cell_status`).

        ``index`` restricts every input to one validation fold, which is what the
        fold-evaluated CV-TMLE needs; ``None`` uses the whole sample.  Weights are
        renormalised within the fold so that the fold's estimate and influence curve are
        exactly what a standalone fit on those rows would produce -- the package's
        convention is mean-one weights, and a fold's slice of a globally normalised
        vector does not satisfy it.

        ``natural_course`` is the joint route's natural-course mean on the rows ``index``
        selects, solved by its own fluctuation.  The joint route admits no fold evaluation,
        so ``index`` selects a baseline stratum there, and the mean is that stratum's.

        ``raw_submodel`` is the fitted mechanism's submodel when ``submodel`` is the
        calibrated variance propensity's (X151-F18); each curve is then shifted to the mean
        of the same curve on it (:attr:`~cleverly.targets.base.TargetContext.raw_submodel`),
        within each of ``align_folds`` (the targeting folds of a fold-targeted fit, as
        whole-sample rows) when given.

        ``fold_transfer`` is the covariance between folds of the learned rule's value on the
        rows ``index`` selects (:meth:`_learned_transfers`), or ``None``.
        """
        scaler = nuisance.scaler
        scaled = scaler.scale(data.outcome)
        targeted = fluctuation.targeted
        weights, observed = data.weights, data.observed
        treatment, cluster, n = data.treatment, data.cluster, data.n
        regimes = nuisance.regimes
        policies = nuisance.policies
        # Already the *targeted* tilt: `solve_with_mechanism` returns a NuisanceEstimates
        # carrying the fluctuated mechanism, and it is that one which reaches here.
        incremental = nuisance.incremental
        msm = nuisance.msm
        contrast = nuisance.effect_modification
        # The two terms doubly-robust inference subtracts, built from the arrays the
        # alternation exited at: the refitted reductions and the *targeted* mechanism, both
        # of which live on the fluctuation rather than on the nuisances. `None` for every
        # other fit, and then `counterfactual_means` is untouched character for character.
        corrections = self._corrections(data, nuisance, fluctuation, targeted, scaled, submodel)
        known_score = self._known_score(data, group)
        # A continuous-dose MSM's curve reads the residual at the initial fit the
        # fluctuation started from (`msm_coefficients`, `initial`).
        msm_initial = (
            None
            if msm is None or not data.is_continuous_treatment
            else fluctuation.start_from(nuisance.outcome)
        )
        if index is not None:
            scaled = scaled[index]
            targeted = _slice_fit(targeted, index)
            submodel = restrict(submodel, index)
            raw_submodel = None if raw_submodel is None else restrict(raw_submodel, index)
            weights = weights[index]
            weights = weights / weights.mean()
            observed = observed[index]
            treatment = treatment[index]
            if ratio_inverse is not None:
                ratio_inverse = ratio_inverse[index]
            cluster = None if cluster is None else cluster[index]
            regimes = None if regimes is None else regimes.subset(index)
            policies = None if policies is None else policies.subset(index)
            incremental = None if incremental is None else incremental.subset(index)
            msm = None if msm is None else msm.subset(index)
            msm_initial = None if msm_initial is None else msm_initial[index]
            contrast = None if contrast is None else contrast.subset(index)
            corrections = (
                None
                if corrections is None
                else {arm: values[index] for arm, values in corrections.items()}
            )
            known_score = (
                None
                if known_score is None
                else {arm: values[index] for arm, values in known_score.items()}
            )
            n = int(index.size)

        # On a regime, shift, tilt or working-model fit the parameter axis is that rather
        # than the arm, so the context is keyed by that code and labelled with those names.
        # The five cases are the same shape on purpose --
        # see TargetContext.arms. `data.arm_label` is not reached on a continuous fit,
        # where it would raise.
        codes, labels = self._parameter_axis(data, regimes, policies, incremental, msm, contrast)
        context = TargetContext(
            scaled=scaled,
            targeted=targeted,
            submodel=submodel,
            ratio_inverse=ratio_inverse,
            treatment=treatment,
            weights=weights,
            observed=observed,
            scaler=scaler,
            n=n,
            # A declared stopping rule leaves the score unsolved by design, so every
            # estimate adds the remaining score to its interval's half-width.
            rule_widened=self.stopping != "relative",
            cluster=cluster,
            alpha_sig=alpha_sig,
            arms=codes,
            arm_labels=labels,
            reference=reference,
            regimes=None if regimes is None else regimes.values,
            corrections=corrections,
            corrects_point=fluctuation.reduction is not None
            and fluctuation.reduction.point_correction is not None,
            policies=None if policies is None else policies.design,
            policy_mixing=None if policies is None else policies.mixing,
            policy_rows=None if policies is None else policies.component_rows,
            policy_terms=None if policies is None else policies.curve_terms,
            incremental=incremental,
            msm_design=None if msm is None else msm.coarse_design,
            msm_weights=None if msm is None else msm.coarse_weights,
            msm_arms=None if msm is None else msm.coarse_arms,
            msm_initial=msm_initial,
            msm_received=None if msm is None else msm.received(treatment),
            msm_link="identity" if msm is None else str(msm.link),
            effect_modification=contrast,
            always_label=(
                regimes is not None
                or policies is not None
                or incremental is not None
                or msm is not None
                or contrast is not None
            ),
            # The stacked natural-course estimator declares the raw second moment, so its variance,
            # covariance and contrasts all read one rule. ``make_estimate`` owns the map
            # from that rule to the stored variance.
            covariance_rule=(
                "second_moment" if group == "natural_course" and self.cross_fit else "centered"
            ),
            natural_course=natural_course,
            known_score=known_score,
            raw_submodel=raw_submodel,
            align_groups=_align_groups(align_folds, index, n),
            leverage=(
                None
                if index is not None and cell_rows is None
                else self._projection_leverage(data, group, fluctuation, index)
            ),
            learned_natural_course=(
                None
                if (natural := natural_course_of(self)) is None or regimes is None
                else str(natural.name)
            ),
            natural_course_flip=self._natural_course_flip(),
            fold_spread=getattr(regimes, "spread", None),
            fold_transfer=fold_transfer,
        )
        # One context per fluctuation, shared by every target in the group: the
        # mean-group estimands are different functionals of the same targeted
        # distribution, and `context.means` computes the counterfactual means once.
        out: dict[str, ParameterEstimate] = {}
        target_group = "mean" if group == "natural_course" else group
        if cell_rows is None and index is None:
            cell_rows = np.arange(data.n, dtype=np.int64)
        cells: frozenset[float] | None = None
        modifier_cells: frozenset[float] | None = None
        arm_reads: dict[float, frozenset[float]] | None = None
        # Fold estimates inherit the whole-sample status through _carry_cell_status.
        eligible_hits: dict[float, tuple[str, ...]] = {}
        before_level: dict[str, ParameterEstimate] = {}
        checks_cells = cell_rows is not None
        if checks_cells:
            scored = np.asarray(targeted_rows(data, intermediate_value), dtype=bool)
            scale = scored_outcome_scale(data.outcome, scored, data.weights)
            keep = (np.asarray(weights) > 0.0) & (scored if index is None else scored[index])
            level_hits: dict[float, list[tuple[float, float, int]]] = {}
            arm_reads = _arms_read_by_code(
                codes,
                np.asarray(treatment),
                keep,
                outcome=np.asarray(data.outcome)[cell_rows] if self._check_levels else None,
                active=np.asarray(weights) > 0,
                hits=level_hits,
                # An unfitted regression (the observed-law route) has no levels; its
                # estimates read no arm, so the arm codes stand in.
                levels=targeted.levels if nuisance.fits_outcome else tuple(sorted(data.arm_codes)),
                discrete=data.treatment_kind == "discrete",
                regimes=regimes,
                incremental=incremental,
                policies=policies,
                msm=msm,
                contrast=contrast,
            )
            _warn_level_hits(data, level_hits)
        for target in targets_for(target_group, requested):
            try:
                # One target is one functional, not one number: with K arms `ey` is a mean
                # per arm and `ate` a contrast per non-reference arm, and each comes back
                # under its own name.
                bounds = parameter_bounds(target.bounded, data.family)
                builtin = target in BUILTIN_TARGETS
                for estimate in target.build(context):
                    changes: dict[str, Any] = {}
                    if bounds is not None:
                        changes["bounds"] = bounds
                    if builtin:
                        # A custom target's functional need not be an outcome mean, so it
                        # records no family.
                        changes["outcome_family"] = data.family
                    recorded = context.reads.get(estimate.name)
                    # A working-model or projection coefficient reads the arms its model spans,
                    # and records its own code.
                    coefficient = msm is not None or contrast is not None
                    if checks_cells:
                        assert cell_rows is not None
                        constant = False
                        inherited = False
                        if arm_reads is not None:
                            if cells is None:
                                cells = frozenset(
                                    float(arm)
                                    for arm in constant_outcome_cells(
                                        data.outcome,
                                        data.treatment,
                                        cell_rows,
                                        weights=data.weights,
                                        observed=scored,
                                        scale=scale,
                                    )
                                )
                            if coefficient:
                                # A coefficient spans every arm on the whole sample.
                                read = frozenset(codes)
                                if modifier_cells is None:
                                    modifier_cells = self._modifier_cells(
                                        data, cell_rows, index, msm, contrast, scored, scale
                                    )
                                own = recorded if recorded is not None else frozenset(codes)
                                constant = bool(own & modifier_cells)
                            else:
                                # A target that records no reads counts as reading every code.
                                read = (
                                    recorded
                                    if recorded is not None
                                    else context.outcome_arms.get(estimate.name, frozenset(codes))
                                )
                            arms = frozenset().union(
                                *(arm_reads.get(code, frozenset()) for code in read)
                            )
                            constant = (
                                constant
                                or bool(cells & arms)
                                or any(level_hits.get(code) for code in read)
                            )
                            # A contrast or ratio of a mean on or outside (0, 1) takes the
                            # mean's status. Only a target that records its reads names the
                            # means it is a function of; a coefficient's code names itself.
                            inherited = (
                                data.family == "binomial"
                                and not coefficient
                                and recorded is not None
                                and any(
                                    code in context.means
                                    and outside_bounds(context.means[code].psi, (0.0, 1.0))
                                    for code in recorded
                                )
                            )
                        if (
                            builtin
                            and level_hits
                            and recorded
                            and not coefficient
                            and arm_reads
                            and any(code in level_hits for code in recorded)
                            and not (cells and cells & arms)
                            and not inherited
                            and not outside_bounds(estimate.psi, bounds)
                            and estimate.supplies_inference
                        ):
                            before_level[estimate.name] = replace(estimate, **changes)
                        changes["inference"] = bounded_status(
                            estimate.inference,
                            estimate.psi,
                            bounds,
                            constant_cell=constant,
                            reads_out_of_range=inherited,
                        )
                    out[estimate.name] = replace(estimate, **changes) if changes else estimate
            except ValueError:
                # A target that declares `undefined_when` may legitimately fail on a
                # subsample; anything else failing is a bug and must not be swallowed.
                if not (drop_undefined and target.undefined_when):
                    raise
        if fluctuation.separation is not None:
            unsolved = _unsolved_codes(context, fluctuation, index)
            before_level = {
                n: e for n, e in before_level.items() if not unsolved.intersection(context.reads[n])
            }
            out = {
                name: (
                    replace(
                        estimate,
                        inference=precedent_status([estimate.inference, SEPARATED_SCORE_STATUS]),
                    )
                    # The natural-course mean records no arm, and its fluctuation has one column.
                    if unsolved
                    and (
                        group == "natural_course"
                        or context.reads.get(name) is None
                        or unsolved & context.reads[name]
                    )
                    else estimate
                )
                for name, estimate in out.items()
            }
        records: dict[float | None, Any] = {}
        if data.family == "binomial":
            if (
                any(
                    e.bounds in ((0.0, 1.0), (-1.0, 1.0))
                    or parameter_stem(e.name) in ("par", "paf")
                    or (data.has_missing_outcome and parameter_stem(e.name) in ("rr", "or"))
                    for e in out.values()
                )
                and nuisance.fits_outcome
            ):
                records = _point_records(
                    context,
                    nuisance,
                    index,
                    data.intermediate,
                    nuisance._record_inputs
                    or (
                        resolve_g_bounds(self.g_bounds, self._bounds_n(data), for_att=False),
                        self.nuisance_bound,
                        None,
                        None,
                    ),
                    fluctuation.variance_mechanism
                    if group == "mean" and raw_submodel is not None
                    else None,
                )
            if (
                checks_cells
                and level_hits
                and type(self) is TMLE
                and self.repeats == 1
                and not self.cv_evaluation
                and data.cluster is None
                and data.replicates is None
                and self.learned_rule is None
                and incremental is None
                and msm is None
                and contrast is None
                and data.intermediate is None
                and data.treatment_kind == "discrete"
            ):
                eligible_hits = {
                    code: tuple(
                        f"visit 1, level {arm:g}, value {value:g} ({count} units)"
                        for arm, value, count in entries
                    )
                    for code, entries in level_hits.items()
                    if arm_reads and not (arm_reads[code] & (cells or frozenset()))
                }
                if eligible_hits:
                    from ..interventions import Rule, Static, Stochastic

                    # Match policy_means before reading a randomized policy's column.
                    design = context.submodel.observed
                    if context.policy_mixing is not None:
                        if context.policy_rows is not None:
                            mask = context.policy_rows
                            masses = np.array([context.weights[m].sum() for m in mask.T])
                            design = design * mask * (context.weights.sum() / masses)
                        design = design @ context.policy_mixing.T
                    for j, code in enumerate(context.arms):
                        rec = records.get(code)
                        if rec is None or j >= design.shape[1]:
                            continue
                        route = ""
                        if self.interventions and np.all(context.weights == 1):
                            spec = self.interventions[j]
                            if isinstance(spec, Static):
                                route = "static"
                            elif isinstance(spec, Rule) and spec.rule_kind == "known":
                                route = "rule"
                            elif isinstance(spec, Stochastic) and spec.density_kind == "known":
                                route = "share"
                        score = context.weights * design[:, j]
                        records[code] = replace(
                            rec,
                            final_score=np.where(context.observed, score, 0.0),
                            natural=bool(
                                policies is not None and arm_reads and not arm_reads[code]
                            ),
                            ratio_route=route,
                        )
            if (
                records
                and data.has_missing_outcome
                and data.treatment_kind == "discrete"
                and self.learned_rule is None
                and incremental is None
                and policies is None
                and nuisance.riesz is None
                and msm is None
                and contrast is None
                and group in ("mean", "natural_course", "regime")
            ):
                units = data.cluster
                if data.replicates is not None and data.replicates.groups is not None:
                    units = data.replicates.groups
                _mar_surfaces(
                    context,
                    records,
                    tuple(nuisance.propensity.arms),
                    None if units is None else np.asarray(units),
                )
            ids = data.cluster
            if data.replicates is not None and data.replicates.groups is not None:
                ids = data.replicates.groups
            grouped = data.replicates is not None or (
                ids is not None and np.unique(ids).size < len(ids)
            )
            out = _with_arm_components(
                out,
                context,
                data.family,
                records,
                eligible_hits,
                before_level,
                fold=not checks_cells,
                units=None if ids is None else np.asarray(ids),
                grouped=grouped,
            )
        if checks_cells and level_hits:
            if (
                eligible_hits
                and self.interventions
                and not self._repeat_retarget
                and not data.declares_estimated_weights
            ):
                from ..interventions import Rule

                known = {
                    code
                    for code, spec in zip(context.arms, self.interventions, strict=False)
                    if isinstance(spec, Rule) and spec.rule_kind == "known"
                }
                for name, item in out.items():
                    if item._before_level is not None and context.reads.get(name, set()) & known:
                        out[name] = item._restore_mean()
            from ..inference.influence import _LEVEL_WARNING

            for name, item in out.items():
                if item._level_source is not None:
                    _warn(
                        f"{name}, {item._level_hits[0]}. " + _LEVEL_WARNING,
                        DataWarning,
                        stacklevel=4,
                    )
        # Read unreported parents on the variance mechanism before switching
        # to the targeting mechanism for the overlap and bias measurements.
        private: dict[float, ParameterEstimate] = {}
        if not REFIT.get() and group == "mean" and data.has_missing_outcome:
            from ..inference._hidden import _Mar

            shown = {
                code
                for name, item in out.items()
                if item.scale == "level"
                for code in context.reads.get(name, ())
            }
            needed = {
                code
                for name in out
                if parameter_stem(name) in ("ate", "rr", "or", "par", "paf")
                for code in context.reads.get(name, ())
            }
            for code in needed - shown:
                record = records.get(code)
                if record is None or record.surface is None:
                    continue
                mean = context.means[code]
                key = parameter_name("ey", arm=data.arm_label(code))
                level = context.finish(key, mean.psi, mean.influence_curve, "level")
                mar = _Mar.make(record, None, "level", alpha_sig, range_logit=level.n_clusters == n)
                private[code] = replace(level, _mar=mar)
            if private and index is None and self.repeats == 1:
                from ._arm_leverage import with_draw_leverage

                config = self._config(data, tuple(requested), scaler, nuisance.folds)
                counts = arm_counts(
                    nuisance,
                    data,
                    config,
                    reference,
                    variance=fluctuation.variance_mechanism,
                    targeted=targeted,
                )
                if counts:
                    parents = {item.name: item for item in private.values()}
                    corrected = with_draw_leverage(
                        parents, counts, self._leverage_reference(data, parents)
                    )
                    private = {code: corrected[item.name] for code, item in private.items()}
        if (
            not REFIT.get()
            # The stored record follows the variance mechanism for hidden variance.
            # Counts follow the fitted and targeting mechanisms even on a calibrated fit.
            and (not records or (group == "mean" and raw_submodel is not None))
            and nuisance.fits_outcome
            and nuisance.fits_treatment
            and group in ("mean", "att", "atc", "ipsi")
            and data.treatment_kind == "discrete"
        ):
            # This record represents targeting, so its residual design must also
            # describe the fitted mechanism. Keep the variance context for the SE.
            count_context = (
                context
                if raw_submodel is None
                else replace(context, submodel=raw_submodel, raw_submodel=None, align_groups=None)
            )
            records = _point_records(
                count_context,
                nuisance,
                index,
                data.intermediate,
                nuisance._record_inputs
                or (
                    resolve_g_bounds(
                        self.g_bounds, self._bounds_n(data), for_att=group in ("att", "atc")
                    ),
                    self.nuisance_bound,
                    None,
                    None,
                ),
            )
        out = _point_findings(
            out,
            context,
            nuisance,
            records,
            group,
            data.family == "binomial",
            index,
            _align_groups(_targeting_folds(fluctuation), index, n),
            self.nuisance_bound,
            data,
            private,
        )
        sink = READS_SINK.get()
        if sink is not None:
            sink.update(context.reads)
        return out

    @staticmethod
    def _modifier_cells(
        data: CausalData,
        cell_rows: IntArray,
        index: IntArray | None,
        msm: MSMSet | None,
        contrast: EffectModificationSet | None,
        scored: BoolArray,
        scale: float,
    ) -> frozenset[float]:
        """The coefficient codes that read a constant arm-by-modifier cell.

        ``msm`` and ``contrast`` are already restricted to ``index`` when it is given, and
        ``cell_rows`` are then those rows; otherwise they span the sample and ``cell_rows``
        selects from it. :func:`_coefficients_on_constant_cells` holds the rule.

        Parameters
        ----------
        data : CausalData
            The fit's data.
        cell_rows : ndarray
            The rows the estimates read.
        index : ndarray or None
            The rows ``msm`` and ``contrast`` are restricted to, or ``None``.
        msm : MSMSet or None
            The working model.
        contrast : EffectModificationSet or None
            The projection.
        scored : ndarray
            Rows with an observed outcome at the targeted intermediate level.
        scale : float
            Largest absolute scored outcome across strata.

        Returns
        -------
        frozenset of float
            The codes of the coefficients that read a constant cell.
        """
        if msm is not None and msm.continuous:
            # A dose has no arm cell: a continuous MSM's arms are node codes, and its K nodes
            # outnumber its terms, so the scan always ended empty.  Subsetting the working
            # model would also copy the (n, K, p) design the compact layout removes (X142 9z).
            return frozenset()
        positions = cell_rows if index is None else np.arange(cell_rows.size)
        weights = np.asarray(data.weights, dtype=float)[cell_rows]
        observed = scored[cell_rows]
        # The scan reads the model's rows through ``positions`` rather than a subset, which
        # would copy the whole design (X159-F5).
        return _coefficients_on_constant_cells(
            np.asarray(data.outcome, dtype=float)[cell_rows],
            np.asarray(data.treatment, dtype=float)[cell_rows],
            (weights > 0.0) & observed,
            weights > 0.0,
            msm=msm,
            contrast=contrast,
            positions=positions,
            scale=scale,
        )

    def _learned_transfers(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        bounds: tuple[float, float],
        intermediate_value: float | None,
        missingness: FloatArray | None,
        nuisance_bound: float | None,
    ) -> list[FoldTransfer] | None:
        r"""The covariance between folds of the learned rule's value, or ``None`` without one.

        Entry 0 reads every row and entry ``1 + s`` the rows of baseline stratum ``s``, each
        with the fold weights of the stacked report. The uncentred curve of the regime that
        gives every row arm ``k`` is :math:`D(k) = H_k (Y - \bar Q_v) + \bar Q_v(k, W)`, at the
        initial outcome regression and the mechanism of the row's own fold. Its covariate is
        read from the regime builder at the uniform regime, whose density :math:`1 / K` at the
        observed arm is divided out, so every bound and every observation factor is the
        fluctuation's own.
        """
        pairs = pair_rules(nuisance) if group == "regime" else None
        if pairs is None:
            return None
        regimes = nuisance.regimes
        assert regimes is not None
        n_arms = regimes.n_arms
        uniform = RegimeSet(("uniform",), np.full((data.n, n_arms, 1), 1.0 / n_arms))
        inverse = n_arms * np.asarray(
            self._submodel(
                data,
                replace(nuisance, regimes=uniform),
                group,
                bounds,
                intermediate_value,
                missingness,
                nuisance_bound,
            ).observed[:, 0],
            dtype=float,
        )
        observed = np.asarray(data.observed, dtype=bool)
        scaled = np.where(observed, nuisance.scaler.scale(data.outcome), 0.0)
        blocks = np.empty((data.n, n_arms), dtype=float)
        for column, level in enumerate(nuisance.outcome.levels):
            fitted = np.asarray(nuisance.outcome.arms[level], dtype=float)
            follows = observed & (np.asarray(data.treatment) == level)
            blocks[:, column] = np.where(follows, inverse * (scaled - fitted), 0.0) + fitted
        blocks = nuisance.scaler.unscale_influence(blocks)
        rows: list[IntArray | None] = [None]
        if data.has_strata:
            rows += [np.flatnonzero(data.strata == code) for code in range(data.n_strata)]
        return [
            fold_transfer(
                blocks,
                realized_arms(regimes),
                pairs,
                data.weights,
                nuisance.folds.assignment,
                rows=index,
            )
            for index in rows
        ]

    def _records_projection(self, data: CausalData) -> bool:
        """A replicate design supplies its own reference even with few clusters."""
        return data.replicates is not None or supplies_inference(self._inference_status(data))

    def _projection_leverage(
        self,
        data: CausalData,
        group: TargetGroup,
        fluctuation: Fluctuation,
        index: IntArray | None,
    ) -> PointLeverage | None:
        """How the fluctuation of a coefficient group was solved, for its leverage correction.

        ``None`` for every other group, and for a fit whose cluster count withholds its
        intervals, which a replicate variance does not read. ``index`` holds the rows of one
        stratum, which solved its own equations. A jackknife and a replicate refit hold the
        leverage in their variance, so there the coefficients keep the first-order curve.
        """
        if group not in ("msm", "effect_modification", "effect_modification_ratio"):
            return None
        if not self._records_projection(data):
            return None
        # Under strata= the log ratio's marginal coefficients have a fluctuation of their own,
        # solved over every stratum together. Every other group solved one block a stratum.
        pooled = group == "effect_modification_ratio" and index is None
        solved = _targeting_folds(fluctuation) if pooled else _alignment_groups(fluctuation, data)
        block = None
        if solved is not None:
            block = np.zeros(data.n, dtype=np.int64)
            for code, rows in enumerate(solved):
                block[rows] = code
        leverage = PointLeverage(
            binary=data.family == "binomial",
            linear=self.fluctuation == "linear",
            target_weights=self.target_weights,
            cluster=data.cluster,
            centring=data.weights if data.is_weighted else None,
            block=block,
            stratum=None if pooled or data.strata is None else np.asarray(data.strata),
            cross_fitted=self.cross_fit,
            replicates=data.replicates,
            keeps_curve=self.cluster_variance == "jackknife" or self.replicate_variance == "refit",
        )
        return leverage if index is None else leverage.subset(index)

    def _stratum_estimates(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        marginal_submodel: Submodel,
        targeting_submodel: Submodel,
        fluctuation: Fluctuation,
        requested: Sequence[str],
        alpha_sig: float,
        reference: float,
        natural_course: Mapping[int, ArmMean] | None = None,
        raw: tuple[Submodel, Submodel | None] | None = None,
        align_folds: Sequence[IntArray] | None = None,
        fold_transfers: Sequence[FoldTransfer] | None = None,
        intermediate_value: float | None = None,
        ratio_inverse: FloatArray | None = None,
    ) -> tuple[dict[str, ParameterEstimate], dict[str, int]]:
        """Conditional plug-ins and full-sample influence curves for every stratum.

        ``natural_course`` holds the joint route's natural-course mean of each stratum,
        keyed by stratum code (:meth:`_stratum_natural_course`).

        ``raw`` holds the fitted mechanism's marginal and targeting submodels when the two
        submodels given are the calibrated variance propensity's (X151-F18); each stratum's
        curves are then shifted to the means of the same curves on the raw block.

        ``fold_transfers`` holds the learned rule's covariance between folds in each stratum,
        by stratum code (:meth:`_learned_transfers`).

        The second mapping gives the stratum code of each estimate, which is the row set
        it reads. :meth:`_retarget_detailed` passes it to the stamp, which sets the Student
        t reference of a clustered stratum estimate from the stratum's own cluster count.
        """
        assert data.strata is not None
        stratum_fluctuation = fluctuation
        width = marginal_submodel.dim
        if targeting_submodel.dim != width * data.n_strata:
            raise RuntimeError(
                "the stratified targeting submodel does not contain one base block per stratum"
            )
        out: dict[str, ParameterEstimate] = {}
        codes: dict[str, int] = {}
        for code, probability in enumerate(stratum_probabilities(data)):
            index = np.flatnonzero(data.strata == code).astype(np.int64)
            block = slice(code * width, (code + 1) * width)
            # Undo I_s / p_s before the ordinary target builder renormalises weights in
            # the subset.  Its resulting curve is on the n_s-row empirical scale; the
            # n/n_s embedding below restores I_s D_s / P_n(S=s), the full-law gradient.
            conditional_submodel = _stratum_block(
                marginal_submodel, targeting_submodel, group, block, probability
            )
            estimates = self._estimates_for(
                data,
                nuisance,
                group,
                conditional_submodel,
                stratum_fluctuation,
                requested,
                alpha_sig,
                reference,
                ratio_inverse=ratio_inverse,
                index=index,
                natural_course=None if not natural_course else natural_course[code],
                cell_rows=index,
                raw_submodel=_raw_block(raw, group, block, probability),
                align_folds=align_folds,
                fold_transfer=None if fold_transfers is None else fold_transfers[code],
                intermediate_value=intermediate_value,
            )
            label = data.stratum_label(code)

            def embedded(
                estimate: ParameterEstimate, name: str, index: IntArray = index
            ) -> ParameterEstimate:
                curve = embed_stratum_curve(estimate.influence_curve, index, data.n)
                whole = make_estimate(
                    name,
                    estimate.psi,
                    curve,
                    n=data.n,
                    positive_count=int(np.count_nonzero(data.weights)),
                    cluster=data.cluster,
                    scale=estimate.scale,
                    alpha=estimate.alpha,
                    log_psi=estimate.log_psi,
                    covariance_rule=estimate.covariance_rule,
                    inference=estimate._derived_inference,
                    bounds=estimate.bounds,
                    outcome_family=estimate.outcome_family,
                    skew_interval=estimate.skew_interval,
                    # The embedded curve's mean is the stratum's own residual.
                    rule_widened=estimate.rule_widened,
                    # The embedding keeps the curve's mean, so the mean it carries by
                    # construction is the stratum's own.
                    score_offset=estimate.score_offset,
                    regret=estimate.regret,
                    # The record holds the stratum's own fold weights, so it embeds unchanged.
                    folds=estimate.folds,
                )
                whole = replace(
                    whole,
                    cautions=estimate.cautions,
                    assumptions=estimate.assumptions,
                    _readings=estimate._readings,
                )
                # The embedding scales every unit's share alike and adds units that hold none.
                return replace(
                    whole,
                    _static_rr=data.cluster is None and estimate._static_rr,
                    deciding=estimate.deciding,
                    _record=estimate._record,
                    _mar=estimate._mar,
                    _contrast=estimate._contrast,
                )

            for estimate in estimates.values():
                name = stratum_alias(estimate.name, label)
                out[name] = embedded(estimate, name)
                if estimate.components is not None:
                    # The embedding is linear, so the embedded difference is still the
                    # difference of its embedded arms.
                    minuend, subtrahend = (
                        embedded(arm, stratum_alias(arm.name, label)) for arm in estimate.components
                    )
                    out[name] = with_components(out[name], minuend, subtrahend)
                codes[name] = code
        return out, codes

    def _fold_evaluated_strata(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        group: TargetGroup,
        marginal_submodel: Submodel,
        targeting_submodel: Submodel,
        fluctuation: Fluctuation,
        requested: Sequence[str],
        alpha_sig: float,
        reference: float,
        indices: Sequence[IntArray],
        marginal_names: Sequence[str],
        raw: tuple[Submodel, Submodel | None] | None = None,
        folds: Mapping[str, FoldTransfer] | None = None,
    ) -> tuple[dict[str, ParameterEstimate], dict[str, tuple[float, ...]]]:
        r"""The fold-evaluated report of a stratified fit (X28), and its fold values.

        Stratum :math:`s` of fold :math:`v` reports :math:`\psi_{s,v}`, the plug-in over the
        fold's rows in the stratum, read from the stratum's own block as
        :meth:`_stratum_estimates` reads it. Its fold curve is :math:`I(S = s) D_{s,v} /
        P_{n,v}(S = s)`, with the fold's own stratum share: the stratum's curve on its
        :math:`n_{v,s}` rows times :math:`n_v / n_{v,s}`. :func:`_average_over_folds` then
        reports :math:`V^{-1}\sum_v \psi_{s,v}` with the cross-validated variance. The update
        solves each of these scores, through
        :func:`~cleverly.estimators._strata.fold_evaluated_stratum_weights`. Each marginal
        estimate is the share mixture of its stratum estimates
        (:func:`~cleverly.estimators._strata.stratum_mixture`), not the fold average of the
        marginal plug-ins, whose score the stratum weights leave unsolved.

        ``folds`` holds the covariance between folds of each stratum's learned-rule estimates
        (:func:`_equal_fold_weights`), which the mixture combines by the same shares.

        Every whitelisted target is defined in every fold and stratum that
        :func:`~cleverly.estimators._strata.refuse_empty_stratum_folds` admits, so each
        marginal finds every stratum estimate it mixes.

        Returns
        -------
        tuple of dict
            The marginal estimates and then the stratum estimates, as the stacked report
            orders them, and the fold values of each.

        Raises
        ------
        RuntimeError
            If a marginal misses one of its stratum estimates, which no admitted fit reaches.
        """
        assert data.strata is not None
        strata = np.asarray(data.strata)
        stratum_fluctuation = fluctuation
        width = marginal_submodel.dim
        per_fold: list[dict[str, ParameterEstimate]] = [{} for _ in indices]
        names: dict[str, tuple[str, int]] = {}
        for code, probability in enumerate(stratum_probabilities(data)):
            block = slice(code * width, (code + 1) * width)
            conditional_submodel = _stratum_block(
                marginal_submodel, targeting_submodel, group, block, probability
            )
            raw_block = _raw_block(raw, group, block, probability)
            label = data.stratum_label(code)
            for fold, index in enumerate(indices):
                inside = strata[index] == code
                rows = index[inside]
                estimates = self._estimates_for(
                    data,
                    nuisance,
                    group,
                    conditional_submodel,
                    stratum_fluctuation,
                    requested,
                    alpha_sig,
                    reference,
                    index=rows,
                    raw_submodel=raw_block,
                )
                for estimate in estimates.values():
                    name = stratum_alias(estimate.name, label)
                    names[name] = (estimate.name, code)
                    # The stratum's curve on its n_{v,s} rows, embedded in the fold with the
                    # fold's own share: n_v / n_{v,s} on the stratum's rows, zero elsewhere.
                    curve = np.zeros(index.size, dtype=float)
                    curve[inside] = estimate.influence_curve * (index.size / rows.size)
                    per_fold[fold][name] = replace(
                        estimate, name=name, influence_curve=curve, n=int(index.size)
                    )
        stratum_report = _average_over_folds(
            per_fold,
            tuple(names),
            indices,
            binary=data.family == "binomial",
            outcome=data.outcome,
            n=data.n,
            cluster=None,
            alpha=alpha_sig,
            folds=folds,
        )
        values = {name: tuple(fold[name].psi for fold in per_fold) for name in stratum_report}
        report: dict[str, ParameterEstimate] = {}
        for marginal in marginal_names:
            labels = [
                stratum_alias(marginal, data.stratum_label(code)) for code in range(data.n_strata)
            ]
            missing = [name for name in labels if name not in stratum_report]
            if missing:
                # Unreachable: no target of FOLD_EVALUATED_STRATA_TARGETS is undefined in an
                # admitted fold, so a missing stratum estimate is a bug, not a dropped target.
                raise RuntimeError(
                    f"the fold-evaluated mixture {marginal!r} has no stratum estimate {missing}"
                )
            estimate, mixed = stratum_mixture(
                data,
                marginal,
                [stratum_report[name] for name in labels],
                [values[name] for name in labels],
                alpha=alpha_sig,
            )
            from .._cautions import findings, notes
            from ..inference._readings import annotate

            strata_parts = [stratum_report[name] for name in labels]
            report[marginal] = annotate(estimate, findings(strata_parts), notes(strata_parts))
            values[marginal] = mixed
        report.update(stratum_report)
        return report, values

    def _stratum_natural_course(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        marginal_submodel: Submodel,
        targeting_submodel: Submodel,
        fluctuation: Fluctuation,
    ) -> dict[int, ArmMean]:
        """The joint route's natural-course mean inside each stratum, on the stratum's rows.

        The natural-course fluctuation solved one block per stratum, so each stratum's
        block, un-scaled, is that stratum's natural-course covariate.  The mean and its curve
        are on the stratum's own rows and weights, as :meth:`_estimates_for` reads every
        stratum target.
        """
        assert data.strata is not None
        width = marginal_submodel.dim
        scaled = nuisance.scaler.scale(data.outcome)
        out: dict[int, ArmMean] = {}
        for code, probability in enumerate(stratum_probabilities(data)):
            index = np.flatnonzero(data.strata == code).astype(np.int64)
            block = slice(code * width, (code + 1) * width)
            covariate = Submodel(
                unscale_block(targeting_submodel.observed[:, block], probability),
                {
                    arm: unscale_block(values[:, block], probability)
                    for arm, values in targeting_submodel.arms.items()
                },
                marginal_submodel.names,
                "natural_course",
            )
            weights = data.weights[index]
            out[code] = natural_course_mean(
                scaled[index],
                _slice_fit(fluctuation.targeted, index),
                restrict(covariate, index),
                weights / weights.mean(),
                data.observed[index],
            )
        return out

    def _bootstrap_point_estimates(
        self,
        data: CausalData,
        intermediate_value: float | None,
        estimands: tuple[str, ...],
    ) -> Mapping[str, tuple[float, float]]:
        """One bootstrap replicate: a full refit, its estimates and standard errors.

        Goes through :meth:`_nuisances` rather than :meth:`_fit_nuisances` so that a
        variant which *selects* a nuisance model repeats that selection in every
        replicate -- otherwise the bootstrap would understate the variability the
        selection itself contributes.

        A replicate repeats the cross-fitting draws for the same reason, which is why the
        loop is here rather than around the caller: the bootstrap has to resample the
        estimator that was reported, and under ``repeats=R`` that estimator is the median
        of ``R`` draws, whose fold noise is already reduced. Bootstrapping a single
        draw instead would attribute variability to the report that it does not
        have.  It costs ``B * R`` fits, which is the honest price of the two settings
        together.

        ``estimands`` is the point fit's resolved tuple.  Resolving ``self.estimands``
        again on a replicate would undo what the point fit's preflight dropped: an
        ``estimands="all"`` fit with ``delta=`` or ``intermediate=`` drops ``ey_obs``,
        ``par`` and ``paf``, and a replicate that asked for them again failed, or
        published draws for names the fit never reported.
        """
        if intermediate_value is not None:
            # A resample that empties a cell the fit reads is a failed replicate, dropped and
            # counted as every failed replicate is (``inference.bootstrap``), before any learner.
            self._refuse_absent_cells(data, (float(intermediate_value),), estimands)
        self._check_arm_weights(data, estimands)
        if data.treatment_kind == "vector" and any(data.component_levels):
            self._check_policies(data)
        _check_point_names(self, data, estimands, self._reference_arm(data))
        scaler = self._scaler(data)
        draws = self._repeat_draws(
            data,
            estimands,
            levels=() if intermediate_value is None else (float(intermediate_value),),
        )
        fold_draws = [folds for folds, _ in draws]
        config = self._config(data, estimands, scaler, fold_draws[0])
        per_repeat = []
        for folds, seed in draws:
            nuisance, _ = self._nuisances(
                data, folds, scaler, config, intermediate_value, seed=seed
            )
            # Not the public ``retarget``: a replicate never classifies, it carries its fit's label.
            with variance_refit():
                estimates, _, _ = self._retarget_detailed(
                    data,
                    nuisance,
                    estimands=estimands,
                    intermediate_value=intermediate_value,
                    fold_report=False,
                )
            per_repeat.append(estimates)
        combined = self._combine_repeats(per_repeat)
        # The plug-in standard error is the replicate's own curve at every status, which is
        # what a studentized interval divides by (``RefitFn``).
        return {
            name: (estimate.psi, estimate._bootstrap_std_error())
            for name, estimate in combined.items()
        }


def reported_mechanism(
    nuisance: NuisanceEstimates,
    fluctuation: Fluctuation,
    arms: tuple[float, ...],
) -> FloatArray:
    """The mechanism the reduced corrections were formed at, in the shape they read it in.

    A tilted mechanism is whatever the alternation solved for. Missing-outcome targeting
    keeps treatment and observation mechanisms separate; this function returns the former,
    while the latter is stored on the reduction fluctuation.

    Shared by :func:`correction_parts` and
    :func:`~cleverly.validation.drtmle.correction_check` for the same reason
    ``correction_parts`` is module level: the reported curve and the diagnostic that
    checks it must not be able to describe different mechanisms.
    """
    if fluctuation.mechanism is not None:
        return np.asarray(fluctuation.mechanism.propensity, dtype=float)
    # The carrier rule: one column exactly when the two-arm complement form applies.  A
    # composite mechanism is off the simplex and is returned whole at every arm count.
    if len(arms) == 2 and nuisance.propensity.simplex:
        return nuisance.propensity.arm(arms[1])
    return np.asarray(nuisance.propensity.values, dtype=float)


def correction_parts(
    data: CausalData,
    nuisance: NuisanceEstimates,
    fluctuation: Fluctuation,
    targeted: InitialFit,
    scaled: FloatArray,
) -> CorrectionParts | None:
    """The doubly-robust corrections at the state a fit returned; ``None`` for other fits.

    Read entirely off the fluctuation, which is where the alternation left the pieces: the
    refitted reduced regressions, the targeted mechanism and the truncation the two extra
    covariates divided by.  A curve built from ``result.nuisance`` instead would be the
    curve of a fit nobody ran -- those arrays are deliberately the *initial* ones.  Without
    the ``"Q"`` guard no mechanism was tilted and the initial one is what equation (10) was
    solved beside, so that is what the curve reads.  :func:`reported_mechanism` makes that
    choice, and it returns the **treatment** mechanism throughout: missing-outcome targeting
    keeps the observation mechanism separate, and it arrives here on
    :attr:`~cleverly.estimators.targeting.ReductionFluctuation.observation` instead.

    Module level rather than a method of :class:`TMLE`, and that is the whole point: the
    reported curve and :func:`~cleverly.validation.drtmle.correction_check`'s identity both
    come through here, so neither can end up describing a different state from the other.
    A result read back from disk has no estimator to ask, which is the other reason.

    ``guard`` comes off the record too, and is what says which corrections belong in the
    curve at all: a fit guarding one nuisance solves one of the two extra equations and
    subtracts one term.  It was read here by
    :func:`~cleverly.validation.drtmle.correction_check` and not by the curve, which is
    the partial-guard correction invariant.
    """
    reduction = fluctuation.reduction
    if reduction is None:
        return None
    mechanism = reported_mechanism(nuisance, fluctuation, reduction.reduced.arms)
    if reduction.observation is not None:
        if reduction.missingness_bound is None:
            raise ValueError("a missing-outcome reduction record has no observation bound")
        return missing_outcome_correction_parts(
            scaled,
            targeted,
            data.treatment,
            data.observed,
            reduction.reduced,
            mechanism,
            np.asarray(reduction.observation.propensity, dtype=float),
            g_bounds=reduction.bounds,
            missingness_bound=reduction.missingness_bound,
            guard=tuple(reduction.guard),
        )
    return reduced_correction_parts(
        scaled,
        targeted,
        data.treatment,
        reduction.reduced,
        mechanism,
        bounds=reduction.bounds,
        mechanism_index=reduction.mechanism_index,
        guard=tuple(reduction.guard),
    )


def _slice_fit(fit: InitialFit, index: IntArray) -> InitialFit:
    """The targeted (or initial) predictions for one subset of rows."""
    return fit.restrict(index)


def _with_floors(
    estimates: Mapping[str, ParameterEstimate],
    family: str | None,
    data: CausalData,
    floors: Mapping[str, tuple[int, str | None]],
    effective_of: Callable[[str], EffectiveClusters | None],
) -> dict[str, ParameterEstimate]:
    """Each estimate with its floor family, the count its status compared, its floor and reason.

    A clustered fit records them on every estimate it reports (X54 (l)): the result's
    ``estimand_floors`` and every derived estimate read them there. The count is the
    estimate's effective number of clusters, the conservative reading over its strata.
    """
    if data.cluster is None:
        return dict(estimates)
    out = {}
    for name, estimate in estimates.items():
        floor, reason = floors.get(name, (None, None))
        effective = effective_of(name)
        out[name] = replace(
            estimate,
            floor_family=family,
            effective_clusters=None if effective is None else effective.effective,
            estimand_floor=floor if family is not None else None,
            floor_reason=reason,
        )
        from ..inference._readings import design

        out[name] = design(out[name], data.cluster, data.family == "binomial", longitudinal=False)
    return out


def _conditional_centring(
    data: CausalData,
    estimates: Iterable[str],
    reference: float,
    known_score: Mapping[float, FloatArray] | None = None,
) -> dict[str, FloatArray]:
    """The centring mass of each ATT and ATC of a clustered point fit, keyed by name.

    An ATT's curve is centred on the units of its own arm and an ATC's on the reference arm's
    (:func:`~cleverly.estimators.base.conditional_mass`), so the variance's leverage and the
    dominance condition read that mass. ``reference`` is the arm *code* of
    :meth:`TMLE._reference_arm`, the coding ``data.treatment`` holds, never the label the
    caller passed. ``known_score`` is the declared mechanism by arm code of a fit under
    ``conditional_form="known_score"``. The names are built from the codes, as the report
    builds them, so no label is parsed. A stratum estimate gets its marginal counterpart's
    mass; :meth:`~cleverly.inference.influence.ClusterReference.centring` restricts it to the
    stratum's rows.
    """
    wanted = {name for name in estimates if parameter_stem(name) in ("att", "atc")}
    if not data.has_arms or not wanted:
        return {}
    versus = data.arm_label(reference)
    shared: dict[float, FloatArray] = {}
    masses: dict[str, FloatArray] = {}
    for code in data.arm_codes:
        if code == reference:
            continue
        for stem, conditioning in (("att", float(code)), ("atc", float(reference))):
            marginal = arm_alias(
                stem, arm=data.arm_label(code), versus=versus, collapse=data.is_binary_treatment
            )
            names = [marginal]
            if data.has_strata:
                names += [
                    stratum_alias(marginal, data.stratum_label(stratum))
                    for stratum in range(data.n_strata)
                ]
            for name in wanted.intersection(names):
                if conditioning not in shared:
                    shared[conditioning] = conditional_mass(
                        data, conditioning, known_score=known_score
                    )
                masses[name] = shared[conditioning]
    if missing := wanted - set(masses):
        # Falling back to the weights would give these a wrong standard error silently.
        raise RuntimeError(f"no centring mass for {sorted(missing)}: a defect in cleverly")
    return masses


def _in_report_order(
    estimates: Mapping[str, ParameterEstimate], requested: Sequence[str]
) -> dict[str, ParameterEstimate]:
    """Order reported parameters by the *target* that produced them.

    ``requested`` holds target names in registry order; ``estimates`` is keyed by
    parameter name, which is the target's name for a two-armed fit and
    ``"ate[medium vs low]"`` for a wider one.  Grouping by
    :func:`~cleverly.targets.parameter_stem` restores the registry's report order across
    groups -- the targeting steps run group by group, so the raw insertion order
    interleaves as ``ate, ey1, ey0, att, atc`` rather than the registry's
    ``ate, att, atc, ey1, ey0``.

    Within one target the parameters keep the order it emitted them in, which is arm
    order.
    """
    order = {name: position for position, name in enumerate(requested)}
    fallback = len(order)
    return {
        name: estimates[name]
        for name in sorted(estimates, key=lambda n: order.get(parameter_stem(n), fallback))
    }


def _second_moment_over_n_squared(curve: FloatArray) -> float:
    """The fold-evaluated variance of a stored curve, :math:`n^{-2}\\sum_i \\phi_i^2`.

    :func:`_average_over_folds` stores :math:`\\phi_i = (n / (V n_v)) D_i`, so on rows
    this equals :func:`~cleverly.inference.cross_validated_variance` of the fold curve.
    """
    values = np.asarray(curve, dtype=float)
    return float(np.sum(np.square(values)) / values.size**2)


def _point_records(
    context: TargetContext,
    nuisance: NuisanceEstimates,
    index: IntArray | None,
    intermediate: FloatArray | None,
    settings: tuple[tuple[float, float], float, float | None, FloatArray | None],
    variance: VarianceMechanism | None = None,
) -> dict[float | None, Any]:
    """Retain the initial predictions and the residual at the fitted fluctuation."""
    from ..inference._hidden import Node, PointPredictions, PolicyRecord, Population

    bounds, lower, level, composite = settings
    n = context.n
    rows = np.arange(n) if index is None else index
    followed = context.observed
    if intermediate is not None and level is not None:
        followed = followed & (intermediate[rows] == level)
    y = context.scaled if np.all(followed) else np.where(followed, context.scaled, np.nan)
    residual = np.where(followed, context.scaled - context.targeted.observed, 0.0)
    maps = None if nuisance.policies is None else nuisance.policies.component_codes
    mask = context.policy_rows
    shares = None
    if mask is not None:
        w = context.weights
        # policy_means centres each component over its own held-out rows.
        # The weights here already refer to the estimate's stratum.
        masses = np.array([w[held].sum() for held in mask.T])
        shares = w.sum() / masses
    scales: dict[int, FloatArray] = {}
    if context.policies is not None and maps is None:
        design = context.submodel.observed
        if context.policy_mixing is not None:
            if mask is None or shares is None:
                design = design @ context.policy_mixing.T
            else:
                mixing = context.policy_mixing * shares
                design = (design * mask) @ mixing.T
                scales = {j: mask @ row for j, row in enumerate(mixing)}
        unit = np.ones((n, 1))
        node = Node(np.zeros(n, dtype=np.int64), unit, unit, np.ones(n, bool), True)
        population = Population(rows, context.weights, y, (1, None), (node,))
        return {
            code: PolicyRecord(
                population,
                (design[:, [int(code)]],),
                (nuisance.outcome.observed[rows, None],),
                (residual,),
                fold_scale=scales.get(int(code)),
            )
            for code in context.arms
        }
    if nuisance.riesz is not None:
        # The direct representer includes the response mechanism. The
        # ordinary inverse-probability factors are therefore both one.
        members = nuisance.riesz.members
        taken = np.full(n, -1, dtype=np.int64)
        arm_columns = []
        for j, member in enumerate(members):
            taken[context.treatment == member.level] = j
            column = nuisance.outcome.arms[member.level]
            arm_columns.append(column if index is None else column[index])
        predictions_by_arm = PointPredictions(tuple(arm_columns))
        unit = np.broadcast_to(1.0, (n, len(members)))
        node = Node(taken, unit, unit, np.ones(n, bool))
        population = Population(rows, context.weights, y, (1, None), (node,))
        static = np.eye(len(members))
        return {
            member.level: PolicyRecord(
                population,
                (np.broadcast_to(static[j], unit.shape),),
                predictions_by_arm,
                (residual,),
                representer=member.alpha_star if index is None else member.alpha_star[index],
            )
            for j, member in enumerate(members)
        }
    if not nuisance.fits_treatment:
        return {}
    levels = nuisance.propensity.arms
    if not levels:
        return {}
    predictions: Sequence[FloatArray]
    if maps is None:
        columns = tuple(nuisance.outcome.arms.get(a, nuisance.outcome.observed) for a in levels)
    else:
        columns = nuisance.record_predictions[level]
        nuisance = replace(
            nuisance,
            missingness=nuisance.record_missingness,
            intermediate=nuisance.record_intermediate,
        )
    predictions = PointPredictions(columns if index is None else tuple(c[index] for c in columns))
    if variance is None:
        raw = nuisance.propensity.values
        bounded = nuisance.propensity.bounded(bounds)
        if index is not None:
            raw = raw[index]
            bounded = bounded[index]
    else:
        # The score alignment shifts the curve's mean. Its residual
        # coefficient reads the calibrated level propensity.
        bounded = variance.mean if index is None else variance.mean[index]
        raw = variance.unbounded_mean
        if index is not None:
            raw = bounded if raw is variance.mean else raw[index]
    if maps is not None and nuisance.policies is not None:
        from ..interventions.policy import induced_probabilities

        mixing = nuisance.policies.weights
        induced = np.stack(
            [induced_probabilities(maps[rows, j], bounded) for j in range(maps.shape[1])],
            axis=2,
        )
        if mask is not None and shares is not None:
            mixing = mixing * shares
            induced *= mask[:, None, :]
            scales = {j: mask @ row for j, row in enumerate(mixing)}
        chances = induced @ mixing.T
    elif context.incremental is not None:
        chances = context.incremental.values
        bounded = context.incremental.propensity.copy()
    elif context.regimes is not None:
        chances = context.regimes
    else:
        chances = np.broadcast_to(np.eye(len(levels)), (n, len(levels), len(levels)))
    recorded = np.isfinite(context.treatment)
    taken = nuisance.propensity.columns_for(np.where(recorded, context.treatment, levels[0]))
    response = nuisance.bounded_missingness(lower)
    omitted = composite is None and response is None and not np.all(context.observed)
    raw_response = nuisance.missingness
    if level is not None:
        density = nuisance.intermediate_density(level, lower)
        unbounded = nuisance.intermediate_density(level, 0.0)
        if density is not None and unbounded is not None:
            response = density if response is None else response * density
            raw_response = unbounded if raw_response is None else raw_response * unbounded
    if nuisance.treatment_observation is not None:
        pi = nuisance.treatment_observation[rows]
        if pi.ndim == 1:
            pi = pi[:, None]
        raw = raw * pi
        bounded = bounded * np.maximum(pi, lower)
    before = raw if composite is None else composite[rows]
    after = bounded
    if response is not None and raw_response is not None:
        before = raw * raw_response[rows]
        after = bounded * response[rows]
    # Missing treatments contribute mass but can never follow a level.
    node = Node(np.where(recorded, taken, -1), after, before, np.ones(n, bool))
    population = Population(rows, context.weights, y, (1, None), (node,))
    result: dict[float | None, Any] = {}
    for j, code in enumerate(context.arms):
        if j >= chances.shape[2]:
            continue
        result[code] = PolicyRecord(
            population,
            (chances[:, :, j],),
            predictions,
            (residual,),
            ((after, before, omitted),),
            fold_scale=scales.get(j),
        )
    if (
        any(parameter_stem(name) in ("par", "paf", "ey_obs") for name in context.reads)
        and context.reference in result
        and nuisance.propensity is not None
    ):
        treatment = nuisance.propensity.values[rows]
        seen = (
            np.ones_like(treatment)
            if response is None
            else np.broadcast_to(response[rows], treatment.shape)
        )
        observed_residual = context.observed_mean.residual
        result[None] = replace(
            result[context.reference],
            chances=(treatment,),
            response=seen,
            residuals=(residual if observed_residual is None else observed_residual,),
        )
    return result


def _unsolved_codes(
    context: TargetContext, fluctuation: Fluctuation, index: IntArray | None
) -> frozenset[float]:
    """The codes of the means or coefficients whose own score has no finite solution.

    Parameters
    ----------
    context : TargetContext
        The fit on the rows the estimates read.
    fluctuation : Fluctuation
        The step's solves, at least one without a finite solution.  A fold-specific step has
        one coefficient per fold, so a code counts when one fold leaves it open.
    index : ndarray or None
        The rows of ``context`` in the sample, or ``None`` for every row.

    Returns
    -------
    frozenset of float
        The codes of :attr:`~cleverly.targets.TargetContext.reads`.  An estimate that reads
        one takes ``"separated_score_plugin"``.
    """
    submodel = context.submodel
    separation = fluctuation.separation
    assert separation is not None
    separated = separation.rows
    scored = np.asarray(context.observed, dtype=bool) & (np.asarray(context.weights) > 0.0)
    solves = [np.ones(separated.size, dtype=bool)]
    if fluctuation.folds:
        solves = []
        for record in fluctuation.folds:
            if record.separation is not None:
                solves.append(np.zeros(separated.size, dtype=bool))
                solves[-1][record.index] = True
    if index is not None:
        separated = separated[index]
        solves = [rows[index] for rows in solves]
    columns = np.zeros(submodel.dim, dtype=bool)
    for rows in solves:
        columns |= separated_columns(submodel.observed, scored & rows, separated)
    codes = tuple(context.arms)
    if submodel.dim == len(codes):
        position = submodel.arm_columns or {code: at for at, code in enumerate(codes)}
        return frozenset(code for code in codes if columns[position[code]])
    # The columns are not the parameters one by one, as for the effect among the treated.
    return frozenset(codes) if np.any(columns) else frozenset()


def _mar_surfaces(
    context: TargetContext,
    records: dict[float | None, Any],
    levels: tuple[float, ...],
    units: IntArray | None,
) -> None:
    """Retain each solve's substitution, including missing rows, before embedding."""
    from ..inference._hidden import _Surface

    if not levels:
        return
    matrix = None
    for code, record in records.items():
        rows = record.population.rows
        if code is None:
            mean = context.observed_mean
            observed = context.scaled if np.all(context.observed) else mean.surface
            if observed is None:
                continue
            fitted = observed[:, None].copy()
            plug = observed
        else:
            if context.submodel.group == "natural_course" or code not in context.means:
                continue
            mean = context.means[code]
            if matrix is None:
                matrix = np.column_stack(
                    [context.targeted.arms.get(a, context.targeted.observed) for a in levels]
                )
            fitted = matrix
            plug = np.einsum("ij,ij->i", record.chances[0], fitted)
        if not np.isclose(np.average(plug, weights=context.weights), mean.psi, atol=1e-12, rtol=0):
            continue
        curve = mean.influence_curve.copy()
        ids = rows.copy() if units is None else units[rows]
        for array in (fitted, curve, ids):
            array.setflags(write=False)
        records[code] = replace(
            record, surface=_Surface(fitted, curve, ids, (len(rows),), (mean.psi,))
        )


def _with_arm_components(
    estimates: dict[str, ParameterEstimate],
    context: TargetContext,
    family: str,
    records: dict[float | None, Any],
    hits: dict[float, tuple[str, ...]],
    before: dict[str, ParameterEstimate],
    *,
    fold: bool = False,
    units: IntArray | None = None,
    grouped: bool = False,
) -> dict[str, ParameterEstimate]:
    """Record each bounded difference's two arm means, so its interval reads them.

    A difference of two arm means of one fit (bounds ``(-1, 1)``, reading two codes of
    :attr:`~cleverly.targets.TargetContext.means`) gets the two means as
    :attr:`~cleverly.inference.ParameterEstimate.components`, built from the same counterfactual
    means and curves on the same rows, clusters and covariance rule, with bounds ``(0, 1)``.
    :func:`~cleverly.inference.with_components` records them only when the difference is the
    difference of the two in its estimate and its curve, so a contrast of another form (an
    ``att``, say) keeps its identity interval. The mean under a learned rule carries the
    covariance between its folds, as the difference does. A withheld difference keeps its
    status. A screened pair keeps the level refusal on its public arms.
    """
    from ..inference._hidden import _Mar

    out = dict(estimates)
    means: dict[float, ArmMean] | None = None
    natural = records.get(None)
    for name, estimate in estimates.items():
        read = context.reads.get(name)
        stem = parameter_stem(name)
        if stem in ("rr", "or") and read and len(read) == 2 and context.reference in read:
            code = next(c for c in read if c != context.reference)
            mar = _Mar.make(records.get(code), records.get(context.reference), stem, estimate.alpha)
            if mar is not None:
                out[name] = replace(estimate, _mar=mar)
        if natural is not None and parameter_stem(name) == "ey_obs":
            out[name] = replace(estimate, _record=natural)
        if natural is not None and parameter_stem(name) in ("par", "paf"):
            from ..inference.results import attributable

            design = (
                grouped
                or units is not None
                or estimate.stamped_df is not None
                or estimate.curve_t_reference
                or estimate.replicate is not None
            )
            delayed = units is not None and not grouped and not fold
            rows = natural.population.rows
            ref = context.means[context.reference]
            obs = context.observed_mean
            reference_surface = context.targeted.arms[context.reference]
            own = context.scaled if np.all(context.observed) else obs.surface
            surfaces = payload = iid = None
            if own is not None and np.allclose(
                np.average(
                    np.stack((reference_surface, own)), axis=1, weights=natural.population.weights
                ),
                [ref.psi, obs.psi],
                atol=1e-12,
                rtol=0,
            ):
                surfaces = (reference_surface, own)
                curves = (ref.influence_curve / len(rows), obs.influence_curve / len(rows))
                if design:
                    ids = rows if units is None else units[rows]
                    payload = (ids, curves)
                if not design or delayed:
                    iid = curves
            elif design:
                continue
            elif estimate.scale == "fraction":
                assert own is not None
                surfaces = (reference_surface, own)
            out[name] = attributable(
                estimate,
                records[context.reference],
                natural,
                context.means[context.reference].psi,
                context.observed_mean.psi,
                fold=fold,
                surfaces=surfaces,
                grouped=payload,
                delayed=delayed,
                iid=iid,
            )
        if estimate.bounds == (0.0, 1.0) and read and len(read) == 1:
            code = next(iter(read))
            record = records.get(code)
            mar = _Mar.make(
                record,
                None,
                "level",
                estimate.alpha,
                range_logit=estimate._range_scale() is not None,
            )
            mean = replace(estimate, _record=record, _mar=mar)
            if code in hits and mean.inference == CONSTANT_ARM_CELL_STATUS and name in before:
                mean = replace(
                    mean,
                    _level_hits=hits[code],
                    _before_level=replace(before[name], _record=mean._record, _mar=mar),
                )
            out[name] = replace(mean, _level_records=(mean._record,)) if hits else mean
        if estimate.bounds != (-1.0, 1.0) or read is None or len(read) != 2:
            continue
        if means is None:
            means = context.means
        if not all(code in means for code in read):
            continue
        arms: dict[float, ParameterEstimate] = {}
        for code in read:
            psi, curve = unscale(
                means[code].psi, means[code].influence_curve, context.scaler, "level"
            )
            arms[code] = make_estimate(
                f"{name}[arm {code:g}]",
                psi,
                curve,
                n=context.n,
                positive_count=int(np.count_nonzero(context.weights)),
                cluster=context.cluster,
                scale="level",
                alpha=context.alpha_sig,
                covariance_rule=context.covariance_rule,
                rule_widened=context.rule_widened,
                bounds=(0.0, 1.0),
                outcome_family=cast("OutcomeFamily", family),
                folds=context.fold_transfer if code == LEARNED_RULE_CODE else None,
            )
            arms[code] = replace(arms[code], _record=records.get(code))
        first, second = sorted(read)
        for minuend, subtrahend in ((first, second), (second, first)):
            recorded = with_components(estimate, arms[minuend], arms[subtrahend])
            if recorded.components is not None:
                mar = _Mar.make(
                    records.get(minuend), records.get(subtrahend), "difference", estimate.alpha
                )
                out[name] = replace(recorded, _mar=mar) if mar is not None else recorded
                if (
                    recorded.inference == CONSTANT_ARM_CELL_STATUS
                    and any(c in hits for c in read)
                    and name in before
                ):
                    from ..inference.influence import _level_difference

                    def public_arm(code: float, arm: ParameterEstimate) -> ParameterEstimate:
                        return (
                            replace(
                                arm,
                                inference=CONSTANT_ARM_CELL_STATUS,
                                _before_level=arm,
                                _level_hits=hits[code],
                            )
                            if code in hits
                            else arm
                        )

                    public = (
                        public_arm(minuend, arms[minuend]),
                        public_arm(subtrahend, arms[subtrahend]),
                    )
                    diagnostic = any(
                        p._record is not None and p._record.fold_scale is not None for p in public
                    )
                    out[name] = _level_difference(
                        replace(before[name], _mar=mar),
                        public,
                        CONSTANT_ARM_CELL_STATUS,
                        diagnostic=diagnostic,
                    )
                break
    return out


def _warn_level_hits(data: CausalData, hits: dict[float, list[tuple[float, float, int]]]) -> None:
    details = list(
        dict.fromkeys(
            f"arm {data.arm_label(arm)}, value {value:g}"
            for entries in hits.values()
            for arm, value, _ in entries
        )
    )
    if details:
        _warn(
            "A treatment level has one observed outcome on the rows the intervention reads. "
            + ". ".join(details[:10])
            + ". Treat a value fixed by design as known. Otherwise check whether outcomes vary "
            "within each arm under another intervention.",
            DataWarning,
            stacklevel=4,
        )


def _arms_read_by_code(
    codes: Sequence[float],
    treatment: FloatArray,
    keep: BoolArray,
    levels: Sequence[float],
    *,
    outcome: FloatArray | None = None,
    active: BoolArray | None = None,
    hits: dict[float, list[tuple[float, float, int]]] | None = None,
    discrete: bool,
    regimes: RegimeSet | None,
    incremental: IPSISet | None,
    policies: PolicySet | None,
    msm: MSMSet | None,
    contrast: EffectModificationSet | None,
) -> dict[float, frozenset[float]] | None:
    r"""The treatment arms whose outcome residuals each parameter code's mean reads.

    A mean of a discrete treatment reads arm ``a`` when its residual term
    :math:`h(A, W)\{Y - \bar Q(A, W)\}` carries a nonzero weight on some row of ``keep`` that
    received ``a``. On such an arm a single observed outcome value leaves the arm's residual
    variance out of the influence curve, which is the constant-cell defect
    (:func:`~cleverly.inference.influence.bounded_status`). An arm mean reads its own arm. A
    regime, a learned rule or an IPSI tilt reads every arm where its density
    :math:`g^\star(a \mid W)` is positive on such a row, and a policy on a categorical
    treatment every arm where its ratio is nonzero. The natural course, an IPSI tilt with
    one factor on every level or a policy preserving every input level, reads no arm: its curve is
    :math:`Y - \psi` exactly, which reads each observed outcome as the empirical mean
    ``ey_obs`` does. A working-model or projection coefficient of a discrete treatment counts
    as reading every arm, the span of its model.

    Parameters
    ----------
    codes : sequence of float
        The fit's parameter codes: arms, regimes, tilts or policies.
    treatment : ndarray
        ``(m,)`` treatment codes of the rows the estimates read.
    keep : ndarray
        ``(m,)`` booleans, the rows of positive weight with an observed outcome.
    levels : sequence of float
        The arm codes, ascending, that index the arm columns of a regime or tilt density.
    outcome : ndarray or None
        Observed values in their original units. Omitted for design refits.
    active : ndarray or None
        Positive-weight histories, including those with a missing outcome.
    hits : dict or None
        Receives each constant arm, outcome value and scored count by parameter code.
    discrete : bool
        Whether the treatment is a single discrete column.
    regimes : RegimeSet or None
        The regimes or learned rule of a regime fit, on the same rows.
    incremental : IPSISet or None
        The tilts of an IPSI fit, on the same rows.
    policies : PolicySet or None
        The policies or risk-ratio tilts of a policy fit, on the same rows.
    msm : MSMSet or None
        The working model of an MSM fit.
    contrast : EffectModificationSet or None
        The projection of an effect-modification fit.

    Returns
    -------
    dict of float to frozenset of float, or None
        The arms each code reads. ``None`` when the treatment has no arms: a continuous or
        vector treatment, a policy on one, and any fit whose treatment is not one column.
    """
    if treatment.ndim != 1:
        return None
    if contrast is not None or msm is not None:
        if not discrete:
            return None
        return {float(code): frozenset(float(level) for level in levels) for code in codes}

    def inspect_rows(code: float, rows: BoolArray) -> frozenset[float]:
        from ..inference.influence import one_value

        arms = frozenset(float(arm) for arm in np.unique(treatment[rows]))
        if outcome is not None and hits is not None:
            scale = float(np.max(np.abs(outcome[rows]), initial=0.0))
            for arm in arms:
                values = outcome[rows & (treatment == arm)]
                if one_value(values, scale):
                    hits.setdefault(code, []).append((arm, float(values[0]), len(values)))
        return arms

    if policies is not None:
        from ..interventions.policy import _identity_maps

        if not policies.is_discrete:
            return None
        ratio = np.asarray(policies.policy_ratio, dtype=float)
        moved = np.asarray(policies.moved, dtype=bool)[keep]
        mixing = np.asarray(policies.weights, dtype=float)
        out: dict[float, frozenset[float]] = {}
        for column, code in enumerate(codes):
            natural_map = not moved[:, mixing[column] > 0.0].any()
            if outcome is not None and policies.component_codes is not None:
                natural_map = _identity_maps(
                    [
                        (prob, policies.component_codes[:, j, :])
                        for j, prob in enumerate(mixing[column])
                    ],
                    keep if active is None else active,
                )
            if natural_map:
                # The natural course: its curve is ``Y - psi`` exactly, as for ``ey_obs``.
                out[float(code)] = frozenset()
                continue
            out[float(code)] = inspect_rows(float(code), keep & (ratio[:, column] != 0.0))
        return out
    natural: set[int] = set()
    if incremental is not None:
        density = np.asarray(incremental.values, dtype=float)
        # A tilt with one factor on every level is the natural course.
        natural = {
            column for column, factors in enumerate(incremental.factors) if len(set(factors)) == 1
        }
    elif regimes is not None:
        density = np.asarray(regimes.values, dtype=float)
    else:
        return {float(code): frozenset({float(code)}) for code in codes}
    out = {}
    for column, code in enumerate(codes):
        rows = np.zeros_like(keep)
        if column not in natural:
            for position, level in enumerate(levels):
                rows |= keep & (treatment == level) & (density[:, position, column] > 0.0)
        out[float(code)] = inspect_rows(float(code), rows)
    return out


def _coefficients_on_constant_cells(
    outcome: FloatArray,
    treatment: FloatArray,
    qualifying: BoolArray,
    positive: BoolArray,
    *,
    msm: MSMSet | None,
    contrast: EffectModificationSet | None,
    positions: IntArray | None = None,
    scale: float | None = None,
) -> frozenset[float]:
    r"""The coefficient codes of a saturated working model that read a constant modifier cell.

    A row's modifier pattern is everything the model reads from it: for a working model the
    design :math:`\varphi(a, V_i)` and the weight :math:`h(a, V_i)` at every arm, and for a
    projection the basis :math:`\varphi(V_i)`. A cell is one arm at one pattern. When the
    model is saturated over its cells, with as many cells of positive weight as terms, the
    fitted model passes through each cell's mean (on the link scale), so the coefficients are
    :math:`\Phi^{-1}` times the cell means, and coefficient :math:`j` reads cell :math:`c`
    exactly when :math:`(\Phi^{-1})_{jc} \ne 0`. A coefficient that reads a cell whose
    qualifying rows show one outcome value has the constant-cell defect of an arm mean in
    one stratum (:func:`~cleverly.inference.influence.bounded_status`). A projection cell is a
    pattern, and it reads the two contrasted arms there.

    A model with more cells than terms pools cells, as a continuous modifier always does, and
    returns no code: its coefficients take the whole-sample check alone.

    Parameters
    ----------
    outcome : ndarray
        ``(m,)`` outcomes of the rows the estimates read.
    treatment : ndarray
        ``(m,)`` treatment codes of the same rows.
    qualifying : ndarray
        ``(m,)`` booleans, the rows of positive weight with an observed outcome.
    positive : ndarray
        ``(m,)`` booleans, the rows of positive weight, which define the model's patterns.
    msm : MSMSet or None
        The working model on the same rows.
    contrast : EffectModificationSet or None
        The projection on the same rows, or on every row when ``positions`` is given.
    positions : ndarray or None
        ``(m,)`` the row of ``msm`` or ``contrast`` each of the ``m`` rows reads, so the caller
        need not copy a design to restrict it; ``None`` when they are on the same rows.
    scale : float or None
        Largest absolute scored outcome across strata. Defaults to the qualifying rows.

    Returns
    -------
    frozenset of float
        The codes of the coefficients that read a constant cell.
    """
    if contrast is not None:
        design = np.asarray(contrast.design, dtype=float)
        weights = None
    elif msm is not None:
        design = np.asarray(msm.design, dtype=float)
        weights = np.asarray(msm.weights, dtype=float)
    else:
        return frozenset()
    rows = np.flatnonzero(positive)
    if rows.size == 0:
        return frozenset()
    terms = design.shape[-1]
    source = rows if positions is None else np.asarray(positions)[rows]
    # Each projection pattern is one cell, so more patterns than terms pools cells and the
    # loop below could only end in the empty answer. Leaving as soon as the scan finds one
    # pattern too many skips the rest of the scan and the cell loop, which is quadratic for
    # a continuous modifier.
    if weights is not None:
        active = np.max(weights, axis=1)[source] > 0
        rows, source = rows[active], source[active]
        if not rows.size:
            return frozenset()
    found = distinct_rows(design, weights, source, limit=terms)
    if found is None:
        return frozenset()
    first, label = found

    cells: list[FloatArray] = []
    flags: list[bool] = []
    if scale is None:
        scale = float(np.max(np.abs(outcome[qualifying]), initial=0.0))
    for pattern, at in enumerate(source[first]):
        if contrast is not None:
            cells.append(design[at])
            flags.append(
                _pattern_has_constant_cell(
                    rows[label == pattern], contrast.pair, outcome, treatment, qualifying, scale
                )
            )
            continue
        assert msm is not None
        assert weights is not None
        for position, arm in enumerate(msm.arms):
            if weights[at, position] > 0.0:
                cells.append(design[at, position])
                flags.append(
                    _pattern_has_constant_cell(
                        rows[label == pattern], (arm,), outcome, treatment, qualifying, scale
                    )
                )
        if len(cells) > terms:
            return frozenset()
    if len(cells) != terms or not any(flags):
        return frozenset()
    try:
        inverse = np.linalg.inv(np.vstack(cells))
    except np.linalg.LinAlgError:
        return frozenset()
    # Each coefficient against its own largest weight: another one can be in other units.
    size = np.abs(inverse)
    reads = size > 1e-10 * size.max(axis=1, keepdims=True)
    hit = np.asarray(flags, dtype=bool)
    return frozenset(float(j) for j in range(terms) if bool(np.any(reads[j] & hit)))


def _pattern_has_constant_cell(
    members: IntArray,
    arms: Sequence[float],
    outcome: FloatArray,
    treatment: FloatArray,
    qualifying: BoolArray,
    scale: float,
) -> bool:
    """Whether a modifier pattern's qualifying rows show one outcome value in one of ``arms``.

    Parameters
    ----------
    members : ndarray
        Row indices of the pattern.
    arms : sequence of float
        The treatment codes whose cells to check.
    outcome : ndarray
        ``(m,)`` outcomes.
    treatment : ndarray
        ``(m,)`` treatment codes.
    qualifying : ndarray
        ``(m,)`` booleans, the rows of positive weight with an observed outcome.
    scale : float
        Largest absolute outcome over all qualifying rows.

    Returns
    -------
    bool
        ``True`` when some arm's cell is non-empty and constant.
    """
    for arm in arms:
        cell = members[qualifying[members] & (treatment[members] == arm)]
        if one_value(outcome[cell], scale):
            return True
    return False


def _carry_cell_status(
    estimates: Mapping[str, ParameterEstimate],
    pooled: Mapping[str, ParameterEstimate],
) -> dict[str, ParameterEstimate]:
    """Fold-evaluated estimates with the whole-sample cell statuses and their own range check.

    A fold-evaluated estimate reads the rows of its stratum, or of the whole sample, so it
    takes ``"constant_arm_cell_plugin"`` or ``"separated_score_plugin"`` when the estimate of
    the same name built on those rows has it, and ``"out_of_range_plugin"`` when its own value
    lies on or outside its bounds or when that estimate inherited the status from a mean it reads
    (:func:`~cleverly.inference.influence.bounded_status`). No fold's own rows set a status.
    It also keeps the outcome family of that estimate.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The fold-evaluated estimates.
    pooled : mapping of str to ParameterEstimate
        The estimates of the same names built on the whole sample and on each stratum.

    Returns
    -------
    dict of str to ParameterEstimate
        ``estimates``, each with its status and family.
    """
    out: dict[str, ParameterEstimate] = {}
    for name, estimate in estimates.items():
        source = pooled.get(name)
        constant = source is not None and source._as_input().inference == CONSTANT_ARM_CELL_STATUS
        separated = source is not None and source.inference == SEPARATED_SCORE_STATUS
        # A whole-sample contrast or ratio that inherited the range status from a mean it
        # reads, rather than taking it from its own value, passes it on.
        inherited = (
            source is not None
            and source.inference == OUT_OF_RANGE_STATUS
            and not outside_bounds(source.psi, source.bounds)
        )
        out[name] = replace(
            estimate,
            inference=bounded_status(
                precedent_status([estimate.inference, SEPARATED_SCORE_STATUS])
                if separated
                else estimate.inference,
                estimate.psi,
                estimate.bounds,
                constant_cell=constant,
                reads_out_of_range=inherited,
            ),
            outcome_family=None if source is None else source.outcome_family,
            skew_interval=source is not None and source.skew_interval,
            _static_rr=source is not None
            and source._static_rr
            and estimate.n_clusters == estimate.n,
        )
    return out


def weightless_folds(
    weights: FloatArray,
    folds: Sequence[IntArray],
    repeat: int | None = None,
    *,
    kind: str = "validation fold",
) -> dict[int, str]:
    """Describe each fold that has no weight, in fold order."""
    suffix = "" if repeat is None else f" of repeat {repeat}"
    return {
        index: f"{kind} {index}{suffix} holds no row of positive weight"
        for index, rows in enumerate(folds)
        if not np.any(weights[rows] > 0)
    }


def _fold_centring(
    estimator: Any, data: CausalData, names: Iterable[str], reference: float
) -> dict[str, FloatArray]:
    """The centring mass of each fold-evaluated estimate of a clustered fit, keyed by name.

    The masses the in-sample report reads (:func:`_conditional_centring`), and the weights for
    every other name. A name of an unweighted fit that is left out reads one per row. Each
    validation fold reads its own rows' part. Empty on independent rows.
    """
    if data.cluster is None:
        return {}
    names = tuple(names)
    weights = dict.fromkeys(names, data.weights) if data.is_weighted else {}
    known_score = estimator._known_score(data, "att")
    return {**weights, **_conditional_centring(data, names, reference, known_score)}


def _equal_fold_weights(
    data: CausalData,
    pooled: Mapping[str, ParameterEstimate],
    indices: Sequence[IntArray],
    stratum_of: Mapping[str, int],
) -> dict[str, FoldTransfer]:
    """The covariance between folds of each learned-rule estimate, with every fold at ``1/V``.

    The stacked report's record weighs fold ``v`` by its share of the weight of the rows the
    estimate reads, the stratum's rows for a stratum estimate, so each record is divided by that
    share and multiplied by ``1/V``.
    """
    out: dict[str, FoldTransfer] = {}
    weights = np.asarray(data.weights, dtype=float)
    for name, estimate in pooled.items():
        if estimate.folds is None:
            continue
        read = weights
        if name in stratum_of:
            read = np.where(np.asarray(data.strata) == stratum_of[name], weights, 0.0)
        mass = np.array([read[index].sum() for index in indices])
        # A fold without a row to read holds a zero record, which any factor keeps.
        share = np.where(mass > 0.0, mass, np.inf) / mass.sum()
        out[name] = estimate.folds.reweighted(1.0 / (len(indices) * share))
    return out


def _average_over_folds(
    per_fold: Sequence[Mapping[str, ParameterEstimate]],
    supported: Sequence[str],
    indices: Sequence[IntArray],
    *,
    n: int,
    cluster: IntArray | None,
    alpha: float,
    centring: Mapping[str, FloatArray] | None = None,
    folds: Mapping[str, FoldTransfer] | None = None,
    left_out: Sequence[str] = (),
    outcome: FloatArray | None = None,
    binary: bool = False,
) -> dict[str, ParameterEstimate]:
    """Assemble the original fold-evaluated CV-TMLE from its fold-wise pieces.

    The point estimate is the unweighted ``1/V`` average of the fold plug-ins, matching
    Zheng & van der Laan and matching the fold weighting
    :func:`~cleverly.inference.cross_validated_variance` already uses -- so the estimate
    and its variance are weighted the same way, with no extra knob.  Observation weights
    still apply *within* a fold.  Ratios are averaged on the log scale, which is where
    their influence curve and Wald interval live, so that ``psi == exp(log_psi)`` holds
    and :attr:`~cleverly.inference.ParameterEstimate.ci` stays on the boundary-respecting
    scale.

    The variance reads the raw fold-specific curves.  The curve stored on the aggregate
    report is additionally scaled by ``n / (V n_v)`` inside fold ``v`` so its ordinary
    full-sample mean represents the equal ``1/V`` fold average even when fold sizes differ.
    A common validation update need not make any one fold's score zero, which is why
    :func:`cross_validated_variance` uses the uncentred fold second moments for rows; the
    cluster branch centres within each fold, on the estimate's own mass: ``centring`` by
    name, one per row for a name it leaves out. The estimate carries its per-cluster terms
    (:func:`~cleverly.inference.cluster.fold_cluster_terms`), so the joint covariance and a
    contrast read the same mass.

    ``folds`` holds the covariance between folds of each learned-rule estimate, under the equal
    fold weights of this average. The variance then adds it.

    A clustered fit without a learned rule with unequal cluster masses never reaches
    this average: its request refuses first (:func:`fold_evaluated_cluster_refusal`). The
    ``cv_targeting`` diagnostic of a fold-targeted fit with ``cv_evaluation=False`` still
    averages here.

    ``left_out`` names the folds without positive weight or an identified projection.
    The warning explains why the report omits the entire average.
    """
    out: dict[str, ParameterEstimate] = {}
    dropped: list[str] = []
    n_clusters = n if cluster is None else int(np.unique(cluster).size)
    # The clustered covariance sums each fold's cluster-robust covariance, so it needs the
    # partition; independent rows read the stored curves alone.
    partition = (
        None
        if cluster is None
        else FoldPartition(tuple(indices), np.asarray(cluster), form="second_moment")
    )

    from ..inference._hidden import _Mar, fold_record
    from ..inference.influence import _PolicyInterval

    for name in supported:
        if not all(name in values for values in per_fold):
            dropped.append(name)
            continue
        parts = [values[name] for values in per_fold]
        fold_curve = np.empty(n, dtype=float)
        influence_curve = np.empty(n, dtype=float)
        for index, part in zip(indices, parts, strict=True):
            fold_curve[index] = part.influence_curve
            # ``ParameterEstimate.influence_curve`` is represented under the full
            # empirical mean.  An equal ``1/V`` average of fold estimators whose own
            # curves are averaged over ``n_v`` rows therefore needs the factor
            # ``n / (V n_v)`` on rows from fold v.  It is one only for equal folds.
            influence_curve[index] = n / (len(indices) * index.size) * part.influence_curve

        scale = parts[0].scale
        log_psi: float | None = None
        if scale == "ratio":
            mean_log = float(np.mean([part.log_psi for part in parts]))
            log_psi = mean_log
            psi = float(np.exp(mean_log))
        else:
            psi = float(np.mean([part.psi for part in parts]))

        mass = None if centring is None else centring.get(name)
        variance = cross_validated_variance(fold_curve, indices, cluster, centring=mass)
        record = None if folds is None else folds.get(name)
        if record is not None:
            record = record.at(variance)
            variance = record.variance
        out[name] = ParameterEstimate(
            name=name,
            psi=psi,
            influence_curve=influence_curve,
            variance=variance,
            folds=record,
            n=n,
            n_clusters=n_clusters,
            positive_count=sum(part.positive_count or part.n for part in parts),
            scale=scale,
            alpha=alpha,
            log_psi=log_psi,
            # Declared, not inherited from the fold pieces. The stored variance is the
            # cross-validated one above, and the covariance, contrasts and ratios read the
            # matrix it is the diagonal of (fold_evaluated_covariance).
            # docs/technical-reference/inference.md states this contract.
            covariance_rule="fold_evaluated",
            partition=partition,
            cluster_terms=None
            if cluster is None
            else fold_cluster_terms(influence_curve, indices, np.asarray(cluster), mass),
            bounds=parts[0].bounds,
            _record=fold_record([part._record for part in parts]),
            _mar=_Mar.folds([part._mar for part in parts], alpha, cluster is None),
            skew_interval=all(part.skew_interval for part in parts),
            _static_rr=cluster is None and all(part._static_rr for part in parts),
            _contrast=_PolicyInterval.pooled(parts, alpha, variance),
            rule_widened=any(part.rule_widened for part in parts),
            # The aggregate curve's mean is the folds' equal average of their means, so the
            # mean each fold's curve carries by construction averages the same way.
            score_offset=float(np.mean([part.score_offset for part in parts])),
            regret=mean_regret([part.regret for part in parts]),
        )

        if not REFIT.get():
            from ..inference._readings import fold_average

            out[name] = fold_average(out[name], parts, cluster, outcome, binary=binary)

    if out and not REFIT.get():
        from .._cautions import findings, notes
        from ..inference._readings import annotate

        # A fold-local reading is shared only by estimates reading that mean.
        # Resolve those links inside this report, never through the pooled report.
        owners = {
            id(r): part
            for key, part in out.items()
            if part.scale == "level"
            for r in per_fold[0][key]._readings
        }
        for key, part in out.items():
            if part.scale == "level":
                continue
            parents = [owners[id(r)] for r in per_fold[0][key]._readings if id(r) in owners]
            if parents:
                linked = replace(part, _readings=tuple(r for p in parents for r in p._readings))
                out[key] = annotate(linked, findings(parents), notes(parents))

    if left_out:
        stems = ", ".join(repr(stem) for stem in dict.fromkeys(map(parameter_stem, dropped)))
        where = "that fold gives" if len(left_out) == 1 else "those folds give"
        _warn(
            f"{stems} is omitted from the fold-evaluated report: {'; '.join(left_out)}, so "
            f"{where} no usable estimate. The reported estimate reads every row "
            "and does not use the estimate of a single fold.",
            UserWarning,
            stacklevel=3,
        )
    elif dropped:
        _warn(
            f"{', '.join(dropped)} could not be evaluated inside every validation fold "
            "(for example, a counterfactual mean at the boundary), so it is omitted "
            "from the cross-validated report. Fewer "
            "folds (n_folds=) would give each one more units to work with.",
            UserWarning,
            stacklevel=3,
        )
    return out


def tmle(
    Y: Any,
    A: Any,
    W: Any,
    *,
    Delta: Any = None,
    DeltaA: Any = None,
    Z: Any = None,
    obsWeights: Any = None,
    weights_type: str = "probability",
    weights_estimated: bool = False,
    id: Any = None,
    covariate_names: Sequence[str] | None = None,
    g1W: Any = None,
    mechanism_law: MechanismLaw | None = None,
    **kwargs: Any,
) -> TMLEResultSet:
    """Array-oriented entry point, mirroring ``tmle(Y, A, W, ...)`` in R.

    A thin wrapper over :class:`TMLE`; the argument names follow R's ``tmle`` package
    so existing analysis scripts translate directly.  Every keyword accepted by
    :class:`TMLE` may be passed through.  ``DeltaA`` is the treatment observation
    indicator in R ``drtmle``'s spelling, beside ``Delta`` for the outcome.  ``g1W`` is
    R's known ``P(A = 1 | W)``, read as the ``(n,)`` form of ``treatment_probabilities=``
    at two arms; it replaces the treatment learner.  Beside non-constant ``obsWeights`` it
    needs ``mechanism_law``, as :meth:`TMLE.fit` describes.

    >>> import numpy as np
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly.estimators.tmle import tmle
    >>> rng = np.random.default_rng(0)
    >>> W = rng.normal(size=(500, 3))
    >>> A = rng.binomial(1, 0.5, 500).astype(float)
    >>> Y = A + W[:, 0] + rng.normal(size=500)
    >>> res = tmle(
    ...     Y,
    ...     A,
    ...     W,
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ... ).single()
    >>> bool(np.isfinite(res.psi("ate")))
    True
    """
    data = CausalData.from_arrays(
        Y,
        A,
        W,
        covariate_names=covariate_names,
        delta=Delta,
        weights=obsWeights,
        weights_type=weights_type,
        weights_estimated=weights_estimated,
        id=id,
        intermediate=Z,
        family=kwargs.get("family", "auto"),
        treatment_delta=DeltaA,
        treatment_probabilities=g1W,
        mechanism_law=mechanism_law,
    )
    estimator = TMLE(**kwargs)
    return estimator.fit(data)


def _point_findings(
    estimates: dict[str, ParameterEstimate],
    ctx: TargetContext,
    nuisance: NuisanceEstimates,
    records: dict[float | None, Any],
    group: str,
    binary: bool,
    index: IntArray | None,
    folds: Sequence[IntArray] | None,
    lower: float,
    data: CausalData,
    private: dict[float, ParameterEstimate],
) -> dict[str, ParameterEstimate]:
    """Read each arm once per target population, including unreported component means."""
    from .._cautions import Caution, arm_name
    from ..inference._hidden import Node, PolicyRecord, Population
    from ..inference._readings import annotate, design, fold_findings, read_record, with_readings
    from ..inference.cluster import influence_variance
    from ..inference.thin_data import unseen_error

    if REFIT.get():
        return estimates
    y = ctx.scaler.unscale_levels(ctx.scaled[ctx.observed])
    error = unseen_error(y, binary=binary)
    out = {}
    cache: dict[tuple[float | None, float | None], tuple[list[Caution], list[str]]] = {}
    retained: dict[tuple[float | None, float | None], list[_Reading]] = {}
    levels = {
        next(iter(read)): estimates[name]
        for name, read in ctx.reads.items()
        if read and len(read) == 1 and name in estimates and estimates[name].scale == "level"
    }
    levels.update(private)
    if not nuisance.fits_treatment and nuisance.missingness is not None:
        idx = np.arange(ctx.n) if index is None else index
        raw = np.asarray(nuisance.missingness[idx]).reshape(ctx.n, -1)
        if raw.shape[1] == 1:
            node = Node(
                np.zeros(ctx.n, dtype=np.int64), np.maximum(raw, lower), raw, np.ones(ctx.n, bool)
            )
            pop = Population(
                idx, ctx.weights, np.where(ctx.observed, ctx.scaled, np.nan), (1, None), (node,)
            )
            records[None] = PolicyRecord(
                pop, (np.ones_like(raw),), (ctx.targeted.observed[:, None],), ()
            )
    for name, estimate in estimates.items():
        part = design(estimate, ctx.cluster, binary)
        decision = getattr(nuisance, "arm_decision", None)
        if decision is not None and not decision.cross_fit and not decision.fallback:
            part = annotate(
                part,
                (
                    Caution(
                        "fit_setting", "same_rows", dimension, 4, f"reduced regression {family}"
                    )
                    for family, dimension, passed in decision.readings
                    if not passed
                ),
            )
        if nuisance.riesz is not None or (
            ctx.policies is not None
            and nuisance.policies is not None
            and nuisance.policies.component_codes is None
        ):
            part = annotate(part, notes=("poor_overlap not checked. No expected count exists.",))
        read = ctx.reads.get(name) or ctx.outcome_arms.get(name)
        codes: list[float | None] = [*sorted(read)] if read else []
        if parameter_stem(name) in ("ey_obs", "paf", "par") or (not codes and None in records):
            codes.append(None)
        conditioning = None
        if group in ("att", "atc") and read:
            conditioning = (
                ctx.reference
                if group == "atc"
                else next((a for a in read if a != ctx.reference), None)
            )
        for code in codes:
            if code is None:
                where = "observed outcome"
            elif code == LEARNED_RULE_CODE and ("learned_rule" in name or "optimal_rule" in name):
                where = "the learned rule"
            elif (
                ctx.effect_modification is not None
                or ctx.msm_design is not None
                or (not data.is_vector_treatment and data.is_continuous_treatment)
            ):
                where = name
            elif ctx.policies is not None or ctx.regimes is not None or ctx.incremental is not None:
                where = f"plan {ctx.label(code)}"
            else:
                where = arm_name(data.arm_label(code))
            key = (code, conditioning)
            if key not in cache:
                items: list[Caution] = []
                notes: list[str] = []
                record = records.get(code)
                if code == LEARNED_RULE_CODE and ("learned_rule" in name or "optimal_rule" in name):
                    items.append(
                        Caution("experimental", "experimental", None, None, "learned rule")
                    )
                if folds:
                    arm = ctx.observed if code is None else ctx.observed & (ctx.treatment == code)
                    if conditioning == code and ctx.known_score is not None:
                        arm = np.ones(ctx.n, bool)
                    items.extend(
                        fold_findings(where, folds, ctx.weights, ctx.cluster, arm, update=True)
                    )
                if (
                    nuisance.riesz is not None
                    and record is not None
                    and record.representer is not None
                ):
                    # The fit-wide note already covers every direct representer.
                    pass
                elif record is not None and error is not None:
                    se = 0.0
                    overlap_se = None
                    if conditioning is not None and code is not None:
                        where += f" among the people of {arm_name(data.arm_label(conditioning))}"
                        own = ctx.treatment == conditioning
                        mass = np.average(own, weights=ctx.weights)
                        score = nuisance.propensity.values[
                            :, nuisance.propensity.column_for(conditioning)
                        ]
                        if index is not None:
                            score = score[index]
                        weight = (
                            own.astype(float)
                            if ctx.known_score is None
                            else ctx.known_score[conditioning]
                        )
                        if (
                            mass > 0
                            and np.sum(weight * ctx.weights) > 0
                            and code in ctx.targeted.arms
                        ):
                            record = replace(
                                record, chances=(record.chances[0] * (score / mass)[:, None],)
                            )
                            q = ctx.targeted.arms[code]
                            psi = np.average(q, weights=ctx.weights * weight)
                            a = next(a for a in codes if a is not None and a != ctx.reference)
                            column = ctx.submodel.contrast_column_for(a)
                            sign = 1 if code != ctx.reference else -1
                            residual = np.where(
                                ctx.observed & (ctx.treatment == code),
                                ctx.scaled - ctx.targeted.observed,
                                0.0,
                            )
                            curve = ctx.weights * (
                                sign * column * residual
                                + weight / np.average(weight, weights=ctx.weights) * (q - psi)
                            )
                            se = float(
                                np.sqrt(
                                    influence_variance(
                                        ctx.scaler.unscale_influence(curve),
                                        ctx.cluster,
                                        centring=ctx.weights * weight,
                                    )
                                )
                            )
                    elif code is not None and code in levels:
                        se = levels[code].plugin_std_error
                        overlap_se = levels[code]._overlap_se
                    elif code is not None and code in ctx.__dict__.get("means", {}):
                        curve = ctx.scaler.unscale_influence(ctx.means[code].influence_curve)
                        se = float(
                            np.sqrt(influence_variance(curve, ctx.cluster, centring=ctx.weights))
                        )
                    elif code is None and parameter_stem(name) in ("par", "paf"):
                        mean = ctx.observed_mean
                        se = ctx.finish(
                            "ey_obs", mean.psi, mean.influence_curve, "level"
                        ).plugin_std_error
                    elif estimate.scale == "level":
                        se = estimate.plugin_std_error
                        overlap_se = estimate._overlap_se
                    found, extra = read_record(
                        record,
                        where,
                        se,
                        error,
                        binary,
                        ctx.cluster,
                        retain=retained.setdefault(key, []),
                        overlap_se=overlap_se,
                    )
                    items.extend(found)
                    notes.extend(extra)
                elif code is not None and nuisance.riesz is None:
                    notes.append(f"poor_overlap not checked for {where}.")
                cache[key] = (items, notes)
            part = annotate(part, *cache[key])
            if retained.get(key) and (part.scale != "level" or len(codes) == 1):
                part = with_readings(part, (*part._readings, *retained[key]))
        out[name] = part
    return out
