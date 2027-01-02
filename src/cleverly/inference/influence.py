r"""Estimands and the influence curves their estimates are reported from.

Efficient influence curves, everywhere but one: :func:`reduced_corrections` builds the two
terms a doubly-robust fit *subtracts* from :math:`D^*`, and the difference is the
estimator's own asymptotic influence function at the nuisance limits rather than the
canonical gradient at :math:`P_0`.  The distinction is set out there and in
:mod:`cleverly.estimators.drtmle`; it is called out in this first line because a reader who
knows that TMLE's curve is the efficient one has no other reason to think this module holds
anything else.

Most single-draw estimates report a weighted targeted mean and the centered sample variance of
their influence curve divided by :math:`n`. Two exceptions exist. The stacked missing-outcome
natural-course CV-TMLE uses the curve's raw second moment. Fold-evaluated CV-TMLE uses the
cross-validated variance of the fold curves. Repeated cross-fitting reports the median point and
median split-adjusted variance while retaining a central draw's curve for marginal diagnostics.
Writing the curve explicitly supports cluster-robust variance, simultaneous bands, the delta
method, and score diagnostics where the declared covariance rule defines them.

The influence curves, on the ``[0, 1]`` outcome scale, with
:math:`r_i = \Delta_i (Y_i - \bar Q^*(A_i, W_i))`:

.. math::

    \mathrm{IC}^{EY_1}_i &= h_1(A_i, W_i)\, r_i + \bar Q^*(1, W_i) - \psi_1 \\
    \mathrm{IC}^{EY_0}_i &= h_0(A_i, W_i)\, r_i + \bar Q^*(0, W_i) - \psi_0 \\
    \mathrm{IC}^{ATE}_i  &= \mathrm{IC}^{EY_1}_i - \mathrm{IC}^{EY_0}_i \\
    \mathrm{IC}^{ATT[a]}_i  &= h_a(A_i, W_i)\, r_i
        + \frac{\mathbb 1\{A_i = a\}}{P(A = a)}
          \bigl(\bar Q^*(a, W_i) - \bar Q^*(r, W_i) - \psi_{a}\bigr)

with :math:`r` the reference arm, one such curve per non-reference arm, and the ATC
mirrors it with :math:`\mathbb 1\{A_i = r\} / P(A = r)` in place of the arm's own
indicator -- every one of its parameters conditioning on the same population.  With two
arms this is the classic ATT, :math:`a = 1` and :math:`r = 0`.  Note that these curves
carry an extra term beyond "clever covariate times residual": the estimand conditions on a
*random* event (``A = a``), so the uncertainty in ``P(A = a)`` contributes.  Omitting
it -- a common bug -- understates the standard error.

Observation weights enter as :math:`\mathrm{IC}_i \mapsto \tilde w_i \mathrm{IC}_i` with
:math:`\tilde w` normalised to mean one, so weighted and unweighted variances are
directly comparable.  That row-wise multiplication is not a convenience: with every
nuisance fitted and every average taken under the weighted empirical measure, the
estimand is the same functional evaluated at the tilted law
:math:`dP_w = w\,dP / E[w]`, and its efficient influence function is exactly
:math:`(w / E[w])\, D^*_{P_w}`.  :mod:`cleverly.data.weighting` derives that, states
which weighting problems it does and does not cover, and
``tests/unit/test_weighted_estimand.py`` verifies it numerically against a longhand
statement of :math:`\Psi(P_w)`.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, cast

import numpy as np
from scipy.linalg import eigvalsh
from scipy.linalg.lapack import dgetrf, dgetrs
from scipy.special import expit

from .._inference_status import display_status

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary
    from ..data.causal_data import CausalData
    from ..estimators._nuisance import NuisanceEstimates

from .. import _cautions as annotations_for
from .._cautions import Caution
from .._inference_status import (
    ARM_LEVERAGE_COUNT_FLOOR,
    CONSTANT_ARM_CELL_STATUS,
    FEW_CLUSTER_THRESHOLD,
    FEW_DECIDING_UNITS_STATUS,
    MINIMUM_T_REFERENCE_CLUSTERS,
    OUT_OF_RANGE_STATUS,
    PARAMETER_STATUSES,
    SPARSE_ARM_STATUS,
    TRUNCATED_CUMULATIVE_STATUS,
    UNREPORTED_INTERVAL_STATUSES,
    UNSEEN_HISTORY_STATUS,
    InferenceStatus,
    is_labelled,
    precedent_status,
    status_record,
    supplies_inference,
)
from .._support import (
    UNCLASSIFIED,
    Classification,
    Support,
    experimental_for,
    rule_conditions,
    support_conditions,
    support_for,
    with_rule_condition,
)
from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import warn as _warn
from ..data.replicates import ReplicateWeights
from ..exceptions import CapabilityError, ConvergenceWarning, DataError, refuse_inference
from ..fluctuation.iterative import InitialFit
from ..fluctuation.node_arms import is_lazy
from ..fluctuation.submodel import Submodel
from ..msm import (
    Link,
    ProjectionFit,
    link_for,
    projection_tile_rows,
    solve_projection,
    solve_projection_tiles,
)
from ..utils.bounds import OutcomeScaler, bound
from ._hidden import (
    AdaptiveRecord,
    PolicyRecord,
    _Grouped,
    _Mar,
    _RatioComponent,
    adaptive_variance,
    hidden_variance,
)
from ._incidence import Leaf
from ._projection_leverage import (
    DecidingCombination,
    PointLeverage,
    ScorePiece,
    Unread,
    combine,
    correct,
    empty_cells,
    pooled_covariance,
    sparse_rows_note,
    working_model_piece,
)
from ._silent_outcomes import OutcomeRows, received_block
from .cluster import (
    FOLD_PARTITION_REFUSAL,
    ArmTotals,
    ClusterForm,
    ClusterGroup,
    ClusterInput,
    ClusterTerms,
    EffectiveClusters,
    FoldPartition,
    SampledClusters,
    _df_value,
    carrying_rows,
    cluster_inference_status,
    cluster_reads,
    cluster_reference_df,
    cluster_sums,
    deciding_clusters_df,
    effective_clusters,
    fold_codes,
    fold_evaluated_reference_df,
    fold_evaluated_variance,
    fold_scales,
    fold_slopes,
    influence_variance,
    level_factor,
    residual_scales,
    rounded_clusters,
    sampled_clusters,
    stacked_second_moment_variance,
    terms_variance,
)
from .cluster_jackknife import JackknifeCovariance, JackknifeVariance
from .delta import (
    Transform,
    implied_correlation,
    log_odds_ratio_influence,
    log_ratio_influence,
    mover_ci,
    reference_quantiles,
    skew_widened_ci,
    wald_ci,
    wald_statistic,
)
from .fold_covariance import FoldTransfer
from .node_variance import NodeLoadings, NodeVariance
from .policy import PolicyCovariance, PolicyVariance, VarianceSource
from .regret import RegretAllowance
from .replicate import (
    POLICY_WEIGHTED_REFUSAL,
    SECOND_MOMENT_REFUSAL,
    RefitCovariance,
    ReplicateVariance,
    estimate_df,
    replicate_variance,
)
from .switched import SWITCHED_REFUSAL, SwitchedVariance, switched_record
from .unseen_history import UnseenShift

__all__ = [
    "BoundedKind",
    "ClusterReference",
    "CorrectionParts",
    "CovarianceRule",
    "ICParts",
    "InferenceStatus",
    "IntervalReference",
    "OutcomeFamily",
    "ParameterEstimate",
    "PropensityCalibration",
    "Scale",
    "WaldTest",
    "atc_estimate",
    "att_estimate",
    "bars_default_band",
    "bootstrap_column",
    "bootstrap_is_diagnostic",
    "bootstrap_line",
    "bounded_status",
    "carry_support",
    "constant_outcome_cells",
    "counterfactual_mean_parts",
    "counterfactual_means",
    "curve_acceleration",
    "effect_modification_coefficients",
    "fewest_sampled_clusters",
    "has_t_reference",
    "interval_reference",
    "ipsi_means",
    "is_labelled",
    "kish_count",
    "make_estimate",
    "median_estimates",
    "minimum_reference_df",
    "missing_outcome_correction_parts",
    "msm_coefficients",
    "natural_course_mean",
    "omission_reach",
    "omitted_ratio",
    "parameter_bounds",
    "policy_means",
    "ratio_estimates",
    "reduced_correction_parts",
    "reduced_corrections",
    "reference_label",
    "regime_means",
    "restamp_parameter_statuses",
    "satterthwaite_df",
    "spread_name",
    "stamp_inference",
    "supplies_inference",
    "support_column",
    "support_notes",
    "with_components",
]

Scale = Literal["level", "difference", "ratio", "fraction"]

#: What :meth:`ClusterReference.sampled` counts for one estimate: which clusters, and the arm
#: indicators they hold rows of.
ArmsRead = tuple[ClusterGroup, tuple[BoolArray, ...]]

#: The outcome family a builder records on an estimate: a binary outcome or a continuous one.
OutcomeFamily = Literal["binomial", "gaussian"]

#: How an estimate's joint covariance is read off its influence curve.  ``"policy_weighted"``
#: reads the curve's centred variance and the fit's policy-weighted covariance
#: (:mod:`cleverly.inference.policy`), and reports the larger of the two.  ``"switched"``
#: reports the curve's centred variance raised to its predictable variation where the curve is
#: sparse (:mod:`cleverly.inference.switched`); its joint covariance is the fit's, not the curves'.
#: ``"fold_evaluated"`` is the cross-validated variance of a fold-evaluated estimate and the
#: matrix it is the diagonal of (:func:`~cleverly.inference.cluster.fold_evaluated_covariance`).
CovarianceRule = Literal[
    "centered", "second_moment", "policy_weighted", "switched", "fold_evaluated"
]

#: What kind of bounded functional a target is: a mean of the outcome, or a difference of two
#: such means.  :func:`parameter_bounds` turns it into the range on a binary outcome.
BoundedKind = Literal["mean", "difference"]

#: The open range of each bounded kind on a binary outcome.
_BINARY_RANGES: dict[str, tuple[float, float]] = {
    "mean": (0.0, 1.0),
    "difference": (-1.0, 1.0),
}


def parameter_bounds(kind: BoundedKind | None, family: str) -> tuple[float, float] | None:
    """The open range a parameter lies in, from its declared kind and the outcome family.

    Parameters
    ----------
    kind : {"mean", "difference"} or None
        The target's declaration: a mean of the outcome, a difference of two such means, or
        ``None`` for any other functional.
    family : str
        The outcome family of the fit.

    Returns
    -------
    tuple of float or None
        ``(0, 1)`` for a mean and ``(-1, 1)`` for a difference of a ``"binomial"`` outcome,
        and ``None`` otherwise.  A continuous outcome has no range here, even with declared
        outcome bounds, because a scaled range can be data-derived and the binomial
        mean-variance coupling the logit band corrects does not apply.
    """
    if kind is None or family != "binomial":
        return None
    return _BINARY_RANGES[kind]


def outside_bounds(psi: float, bounds: tuple[float, float] | None) -> bool:
    """Whether an estimate lies on or outside its open range, in float arithmetic.

    A ``nan`` estimate is not outside its range: it has no value to place, and its interval is
    ``(nan, nan)`` under any status.
    """
    if bounds is None or math.isnan(psi):
        return False
    low, high = bounds
    return not (low < psi < high)


def _finite_range(bounds: tuple[float, float]) -> bool:
    """Whether ``bounds`` is a finite, non-empty open range a logit can map."""
    low, high = bounds
    return bool(np.isfinite(low) and np.isfinite(high) and low < high)


def family_of(data: Any) -> OutcomeFamily | None:
    """The outcome family an estimate of ``data`` records: its resolved family, or ``None``.

    Parameters
    ----------
    data : object
        A validated data container with a ``family`` attribute.

    Returns
    -------
    {"binomial", "gaussian"} or None
        The resolved family, and ``None`` for a container that records none.
    """
    family = getattr(data, "family", None)
    if family == "binomial":
        return "binomial"
    if family == "gaussian":
        return "gaussian"
    return None


def bounded_status(
    inference: InferenceStatus,
    psi: float,
    bounds: tuple[float, float] | None,
    *,
    constant_cell: bool = False,
    reads_out_of_range: bool = False,
) -> InferenceStatus:
    """The status a builder gives an estimate that reads bounded means.

    ``"constant_arm_cell_plugin"`` when a treatment arm the estimate reads holds a single
    observed outcome value in its stratum, else ``"out_of_range_plugin"`` when the estimate
    lies on or outside ``bounds`` or reads a mean that does, else ``inference``. The constant
    cell wins when both apply, because it is the cause. Either replaces ``"influence_curve"``
    and every status that shows its interval, and neither replaces a status that already
    withholds it. An estimate without ``bounds``, such as a risk ratio, takes a status only
    from ``constant_cell`` and ``reads_out_of_range``.

    Parameters
    ----------
    inference : str
        The status the estimate was built with, one of :data:`InferenceStatus`.
    psi : float
        The estimate.
    bounds : tuple of float or None
        The open range of the parameter, from :func:`parameter_bounds`. ``None`` sets no range
        check on ``psi`` itself.
    constant_cell : bool, default=False
        Whether an arm the estimate reads holds one observed outcome value, from
        :func:`constant_outcome_cells`.
    reads_out_of_range : bool, default=False
        Whether a bounded mean the estimate is a function of lies on or outside its range,
        so that a contrast or ratio of it inherits the status.

    Returns
    -------
    str
        One of :data:`InferenceStatus`.

    Examples
    --------
    >>> from cleverly.inference.influence import bounded_status
    >>> bounded_status("influence_curve", 1.0, (0.0, 1.0))
    'out_of_range_plugin'
    >>> bounded_status("influence_curve", 0.3, (0.0, 1.0), constant_cell=True)
    'constant_arm_cell_plugin'
    >>> bounded_status("influence_curve", 0.3, (0.0, 1.0))
    'influence_curve'
    >>> bounded_status("influence_curve", 1.4, None, constant_cell=True)
    'constant_arm_cell_plugin'
    """
    if not supplies_inference(inference):
        return inference
    if constant_cell:
        return CONSTANT_ARM_CELL_STATUS
    if reads_out_of_range or outside_bounds(psi, bounds):
        return OUT_OF_RANGE_STATUS
    return inference


# ``InferenceStatus`` and ``supplies_inference`` live in the leaf module
# :mod:`cleverly._inference_status`, beside the table of what each status says, and are
# re-exported here, where the documentation names them.  ``inference`` is a field with a
# class-level default on :class:`ParameterEstimate`, so a constructor call that omits it
# declares ``"influence_curve"``.

#: The name each spread column takes when the package supplies no inference.  The one
#: table of "which number under which name": every frame, record and printed label that
#: publishes a spread of the reported curve reads its name through :func:`spread_name`,
#: and an inferential name with no entry here cannot be published for a diagnostic
#: estimate at all.  ``p_value`` has no entry, because a diagnostic estimate reports no
#: p-value under any name.
_DIAGNOSTIC_NAMES: Mapping[str, str] = MappingProxyType(
    {
        # ParameterEstimate.to_dict, truncation_curve and missingness_tilt.
        "std_err": "plugin_std_err",
        "ci_lower": "plugin_interval_lower",
        "ci_upper": "plugin_interval_upper",
        # A percentile interval is a confidence interval too.  The numbers stay, under
        # the "percentile range" wording ``TMLEResult.summary`` prints for them.
        "bootstrap_ci_lower": "bootstrap_range_lower",
        "bootstrap_ci_upper": "bootstrap_range_upper",
        # The bootstrap spread is the sample standard deviation of the replicate
        # estimates, which is a standard error only where the status supplies inference.
        # ``bootstrap_std_err`` is the ``to_dict`` key and ``bootstrap se`` the summary label.
        "bootstrap_std_err": "bootstrap_sd",
        "bootstrap se": "bootstrap sd",
        # RefutationTest.to_frame, which names the accessor it read.
        "std_error": "plugin_std_error",
        # StudyResult.to_frame.
        "mean_std_error": "mean_plugin_std_error",
        # NuisanceDiagnostics.repeat_spread_frame and its printed table.
        "reported_standard_error": "plugin_standard_error",
        "ratio_to_standard_error": "ratio_to_plugin_standard_error",
        "reported se": "plugin se",
        "sd/se": "sd/plugin se",
        # The noun the coverage-study verdict traces a shortfall to.
        "reported standard error": "plug-in standard error",
        # The unit a refutation detail and a score-check verdict count in.
        "standard errors": "plug-in standard errors",
        "influence-curve standard errors": "plug-in standard errors",
        # CVTargeting.to_frame and its printed table.
        "cv_std_err": "cv_plugin_std_err",
        "pooled_std_err": "pooled_plugin_std_err",
        "cv std_err": "cv plugin_std_err",
        # SensitivityBounds.to_dict and summary, robustness_value, and the assessment's
        # robustness row.  The one-sided limits reuse ``ci_lower`` and ``ci_upper``.
        "robustness_value_ci": "robustness_value_plugin_interval",
        "rva": "rv_plugin_interval",
        "confidence-limit value": "plug-in interval value",
        "one-sided CIs": "one-sided plug-in intervals",
        "confidence bound": "plug-in interval limit",
    }
)


def spread_name(name: str, status: InferenceStatus) -> str:
    """The name a spread of the reported curve is published under at an inference status.

    An estimate the package supplies inference for keeps every inferential name. A
    diagnostic estimate publishes the same number under the name
    :data:`_DIAGNOSTIC_NAMES` gives it, which makes no coverage claim.

    Parameters
    ----------
    name : str
        The inferential name, as an ordinary fit publishes it.
    status : str
        The inference status of the estimate the number belongs to. One of
        :data:`InferenceStatus`, which the
        :doc:`inference reference </technical-reference/inference>` lists.

    Returns
    -------
    str
        ``name`` under ``"influence_curve"``, and its diagnostic name otherwise.

    Raises
    ------
    KeyError
        When ``status`` is a diagnostic status and ``name`` has no diagnostic name. A
        new inferential column has to be entered in the table before a diagnostic fit
        can publish it.
    """
    if supplies_inference(status):
        return name
    return _DIAGNOSTIC_NAMES[name]


def bootstrap_column(name: str, status: InferenceStatus, diagnostic: bool) -> str:
    """The name a bootstrap column is published under.

    A bootstrap column keeps its inferential name only when the estimate's status supplies
    inference *and* the bootstrap is not a diagnostic (:func:`bootstrap_is_diagnostic`).
    Otherwise it takes the diagnostic name of :data:`_DIAGNOSTIC_NAMES`.
    :func:`spread_name` keeps its one key, the status.

    Parameters
    ----------
    name : str
        The inferential name, such as ``"bootstrap_ci_lower"`` or ``"bootstrap se"``.
    status : str
        The inference status of the estimate. One of :data:`InferenceStatus`.
    diagnostic : bool
        Whether the bootstrap is published as a diagnostic.

    Returns
    -------
    str
        ``name``, or its diagnostic name.
    """
    if supplies_inference(status) and not diagnostic:
        return name
    return _DIAGNOSTIC_NAMES[name]


#: Why a bootstrap percentile interval is printed as a range on a fit whose status
#: supplies inference: the fit declares the bootstrap a diagnostic.
DIAGNOSTIC_BOOTSTRAP_NOTE = (
    "a diagnostic: the collaborative fit selects its propensity model on each resample, and "
    "no registered study measures the coverage of that interval"
)

#: Why the bootstrap of an estimate that adds the boundary-node supplement is a diagnostic.
BOUNDARY_NODE_BOOTSTRAP_NOTE = (
    "a diagnostic: resampling keeps the flagged node's one value and cannot recover variation "
    "bounded by the boundary-node supplement"
)

# Above this correlation the arm limits can lose the cancellation in the difference.
MOVER_MAX_CORRELATION: Final = 0.3

# Several treatment decisions give many chances to find a small group with one
# outcome by chance. Always adding the bound inflated SEs even at ordinary risks.
HIDDEN_FLAG: Final = 1.3
_HIDDEN_REASON: Final = (
    "Few of the rows that decide this contrast show both outcomes, so its standard error "
    "was raised by a bound. With several treatment times that interval has no coverage evidence."
)
_NO_GAP_REASON: Final = (
    "No row of this sample tells the two policies apart. The interval and its "
    "p-value give no evidence of no effect."
)
_MEDIAN_REASON: Final = (
    "Few outcomes decide this comparison in repeated splits. "
    "The median uses each split\u2019s own variance."
)
_DROPPED_REASON: Final = (
    "An input difference has variance added for outcomes that few deciding rows show. "
    "None was added here, so this interval can be too short."
)
_DERIVED_REASON: Final = (
    "An input contrast was flagged because few deciding rows show both outcomes. "
    "No variance was added for this in the derived interval."
)


def _over_limit(factor: float) -> bool:
    return factor > HIDDEN_FLAG * (1.0 + 1e-9)


def _flag_band(record: Support, members: Iterable[ParameterEstimate]) -> Support:
    reasons = dict.fromkeys(item._flag for item in members if item._flag)
    return record._with_flag(" ".join(reasons))


#: The pointwise bootstrap interval: ``"percentile"`` (the ``np.quantile`` limits) or
#: ``"bca"`` (bias-corrected and accelerated, read as order statistics).
BootstrapInterval = Literal["percentile", "bca"]

#: The printed name of each bootstrap interval.
BOOTSTRAP_INTERVAL_LABELS: Mapping[str, str] = MappingProxyType(
    {"percentile": "percentile", "bca": "BCa"}
)


def bootstrap_is_diagnostic(estimate: ParameterEstimate) -> bool:
    """Whether the bootstrap of an estimate is published as a diagnostic.

    The one rule. A bootstrap is a diagnostic when the estimate's status withholds its
    interval, when the fit declares the bootstrap a diagnostic
    (:attr:`BootstrapSummary.diagnostic`), or when the fit reads fewer clusters than the
    floor (:attr:`BootstrapSummary.below_floor`). The cluster count decides the last case, not
    the status, so a fit with estimated weights and few clusters is a diagnostic too. A
    bootstrap that none of these makes a diagnostic publishes the inferential names, and its
    :attr:`BootstrapSummary.support` says whether a registered row measures it.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate that carries a bootstrap summary.

    Returns
    -------
    bool
        ``True`` when the summary prints a percentile range and ``to_dict`` publishes the
        diagnostic names.
    """
    summary = estimate.bootstrap
    return (
        estimate._restored
        or not estimate.supplies_inference
        or (summary is not None and (summary.diagnostic or summary.below_floor))
    )


def bootstrap_diagnostic_reason(estimate: ParameterEstimate) -> str:
    """Why the bootstrap of an estimate is a diagnostic, as a key of the summary's notes.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate whose bootstrap :func:`bootstrap_is_diagnostic` reads as a diagnostic.

    Returns
    -------
    str
        ``"withheld"`` when the status withholds the interval, ``"below_floor"`` when the fit
        reads too few clusters, ``"boundary_node"`` when the estimate adds the boundary-node
        supplement, ``"hidden_variance"`` when the policy contrast adds variance for unseen
        outcomes, and ``"declared"`` when the fit declares its bootstrap a diagnostic.
    """
    estimate = estimate._as_input()
    summary = estimate.bootstrap
    assert summary is not None
    if not estimate.supplies_inference:
        return "withheld"
    if summary.below_floor:
        return "below_floor"
    if estimate._restored or estimate._added or summary.hidden_variance:
        return "hidden_variance"
    if summary.boundary_node:
        return "boundary_node"
    return "declared"


def bootstrap_line(estimate: ParameterEstimate) -> str:
    """The printed bootstrap spread and interval of one estimate.

    One body for both result summaries. The labels come from
    :func:`~cleverly.inference.influence.bootstrap_column` under
    :func:`bootstrap_is_diagnostic`, so a fit whose status supplies no inference, a fit
    below the cluster floor, or a fit that declares its bootstrap a diagnostic prints
    ``bootstrap sd`` and a range. A fit with a t reference at or above the floor prints
    ``bootstrap se`` and a confidence interval.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate that carries a bootstrap summary.

    Returns
    -------
    str
        The line, without the estimate's name.
    """
    estimate = estimate._as_input()
    summary = estimate.bootstrap
    assert summary is not None
    low, high = summary.ci
    label = bootstrap_column("bootstrap se", estimate.inference, bootstrap_is_diagnostic(estimate))
    spread = f"{label} {summary.std_error:.4g}  "
    interval = BOOTSTRAP_INTERVAL_LABELS[summary.interval]
    marker = "†" if summary.cautions else ""
    if label == "bootstrap se":
        return f"{spread}{interval} CI [{low:.5g}, {high:.5g}]{marker}"
    # A bootstrap interval is a confidence interval, and this estimate reports none. The
    # same two numbers are printed as a range under the diagnostic framing, rather than
    # the bootstrap being refused outright.
    if not estimate.supplies_inference:
        note = status_record(estimate.inference).bootstrap_note
    elif summary.below_floor:
        note = status_record("few_cluster_plugin").bootstrap_note
    elif estimate._restored or estimate._added or summary.hidden_variance:
        note = "a diagnostic: resampling cannot recover the variance added for unseen outcomes"
    elif summary.boundary_node:
        note = BOUNDARY_NODE_BOOTSTRAP_NOTE
    else:
        note = DIAGNOSTIC_BOOTSTRAP_NOTE
    return f"{spread}{interval} range [{low:.5g}, {high:.5g}]{marker} ({note})"


@dataclass(frozen=True)
class WaldTest:
    """A two-sided Wald test of one estimate against a declared null value.

    The statistic is ``(inference_value - null_inference_value) / std_error``, with both
    values on the estimate's inference scale. That is the log scale for a ratio and the
    scale of the transform for a transformed contrast. This is the statistic of
    ``wald_test(null = )`` in R ``drtmle`` 1.1.2 (``R/test.R``, lines 85 to 183).

    Parameters
    ----------
    name : str
        The name of the tested estimate.
    null : float
        The null value on the reported scale, as the caller wrote it.
    null_inference_value : float
        The null value on the inference scale.
    statistic : float
        The Wald statistic.
    pvalue : float
        The two-sided p-value, on the normal reference or on the Student t reference of
        the estimate.
    scale : {"level", "difference", "ratio", "fraction"}
        The reported scale of the estimate.
    reference_df : float or None, default=None
        The degrees of freedom of the t reference the p-value reads:
        :attr:`ParameterEstimate.reference_df`, or the curve's df of an estimate that declares
        :attr:`ParameterEstimate.curve_t_reference`. ``None`` for the normal reference.
    transform : str or None, default=None
        The name of the transform the estimate's interval is built on, or ``None`` when
        the estimate carries none. The test is computed on that scale.
    interval_scale : str, default="identity"
        The scale the test and the estimate's interval are computed on, as
        :attr:`ParameterEstimate.interval_scale` gives it. On ``"range_logit"`` the null is
        mapped through the logit, and a null on or outside the open range has an infinite
        statistic and p-value 0. On ``"mover"``, ``"skew_t"`` and ``"log_skew_t"`` the interval is
        asymmetric. The p-value is the largest ``alpha`` at which the null still lies inside
        the level ``1 - alpha`` interval, and the statistic is ``Phi^-1(1 - p/2)`` with the
        sign of the estimate minus the null. The p-value's floor of ``1e-15`` caps that
        statistic at about 8.03, so far from the null read the p-value, not the statistic.
    _static_rr : bool
        Whether the estimate is a static arm risk ratio. Its summary distinguishes
        the normal and t references when the interval widens.

    Notes
    -----
    An estimate with an allowance for regret (:attr:`ParameterEstimate.regret`) is tested at
    the null value moved toward the estimate by the allowance, so that the test inverts its
    interval. ``null`` and ``null_inference_value`` keep the caller's value. The statistic is
    the one at the moved value, and 0 with p-value 1 when the allowance reaches the estimate.
    """

    name: str
    null: float
    null_inference_value: float
    statistic: float
    pvalue: float
    scale: Scale
    reference_df: float | None = None
    transform: str | None = None
    interval_scale: str = "identity"
    _static_rr: bool = field(default=False, repr=False, kw_only=True)

    def to_dict(self) -> dict[str, Any]:
        """The test as a mapping of its fields.

        Returns
        -------
        dict of str to Any
            ``estimand``, ``null``, ``null_inference_value``, ``statistic``, ``p_value``,
            ``scale``, ``reference_df``, ``transform`` and ``interval_scale``.
        """
        return {
            "estimand": self.name,
            "null": self.null,
            "null_inference_value": self.null_inference_value,
            "statistic": self.statistic,
            "p_value": self.pvalue,
            "scale": self.scale,
            "reference_df": self.reference_df,
            "transform": self.transform,
            "interval_scale": self.interval_scale,
        }

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the test.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds how the statistic is formed.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._summaries import wald_summary

        return wald_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._summaries import wald_repr

        return wald_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


@dataclass(frozen=True)
class ClusterReference:
    r"""The rows, arms and centring each estimate of a clustered report reads.

    A builder records which rows an estimate reads, and the stamp turns that record into
    the estimate's variance and degrees of freedom. An estimate named in :attr:`stratum_of`
    reads the rows of its baseline stratum. Every other estimate reads every row.

    The variance is the delete-one-cluster jackknife of
    :func:`~cleverly.inference.influence_variance` on the estimate's centring mass: the
    weights, or the mass in :attr:`centring_of`, on the rows the estimate reads
    (:meth:`centring`). The reference is
    :func:`~cleverly.inference.cluster.cluster_reference_df` of the estimate's effective
    cluster counts (:func:`~cleverly.inference.cluster.effective_clusters`), read with its
    curve and the fit's :attr:`arms`.

    An estimate named in :attr:`fold_evaluated` carries the fold-evaluated variance of
    :func:`~cleverly.inference.cross_validated_variance`. That variance centres the cluster
    totals inside each of the :attr:`validation_folds` folds, so such an estimate takes
    :math:`J - V`, the pooled within-group count
    (:func:`~cleverly.inference.cluster.fold_evaluated_reference_df`), and the smaller
    :math:`\max(K_{df} - 2, 1)` below 40 effective clusters.

    An estimate named in :attr:`deciding_df` can rest on a few of the fit's clusters whatever the
    fit's count is. When :math:`d + 1`, the number of clusters that decide it, rounds below 40, it
    takes the smaller of :math:`d` and the degrees of freedom above. Below 3 it is withheld
    (:meth:`withheld_status`).

    Parameters
    ----------
    cluster : ndarray of int
        The cluster label of each row.
    weights : ndarray of float or None, default=None
        The observation weight of each row, or ``None`` for an unweighted fit.
    strata : ndarray of int or None, default=None
        The baseline stratum code of each row, or ``None`` for a fit without strata.
    stratum_of : mapping of str to int, default={}
        The stratum code of each stratum estimate, keyed by estimate name.
    fold_evaluated : frozenset of str, default=frozenset()
        The names whose variance is the fold-evaluated one.
    validation_folds : int, default=0
        The number of validation folds that variance averages over.
    arms : tuple of ndarray of bool, default=()
        The arm indicators of the fit's estimand family, which the effective count reads
        (:func:`~cleverly.inference.cluster.effective_clusters`). Empty for a family with no
        arms.
    centring_of : mapping of str to ndarray, default={}
        The centring mass of each estimate whose curve is not centred on the weights, keyed
        by estimate name: the treated weights of an ATT, the reference arm's of an ATC. Over
        every row for a stratum estimate too: :meth:`centring` restricts it to the stratum.
    arms_of : mapping of str to tuple of ndarray of bool, default={}
        The arm indicators of each estimate whose arms are its own rather than the fit's
        :attr:`arms`, keyed by estimate name: the follow indicators at each node of the
        regimens a longitudinal estimate reads.
    reads : mapping of str to tuple, default={}
        The ``(group, arms)`` whose clusters :meth:`sampled` counts, keyed by estimate name.
        Empty arms are an estimate with no arms by design. A name missing here has arms its
        builder does not know, and reads no count. It is kept apart from :attr:`arms_of`, which
        sets the degrees of freedom: this count only describes the interval (X238).
    deciding_df : mapping of str to float, default={}
        The :func:`~cleverly.inference.cluster.deciding_clusters_df` of each estimate that a few
        of the fit's clusters can decide, keyed by estimate name. A clustered
        :class:`~cleverly.longitudinal.StructuralNestedMean` fills it. A name missing here reads
        the counts of the design and of its curve alone.
    """

    cluster: IntArray
    weights: FloatArray | None = None
    strata: IntArray | None = None
    stratum_of: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    fold_evaluated: frozenset[str] = frozenset()
    validation_folds: int = 0
    arms: tuple[BoolArray, ...] = ()
    centring_of: Mapping[str, FloatArray] = field(default_factory=lambda: MappingProxyType({}))
    arms_of: Mapping[str, tuple[BoolArray, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    reads: Mapping[str, ArmsRead] = field(default_factory=lambda: MappingProxyType({}))
    deciding_df: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))
    _stratum_masses: dict[tuple[int | None, int], FloatArray] = field(
        init=False, compare=False, repr=False, default_factory=dict
    )

    def with_fold_evaluated(self, names: Iterable[str], validation_folds: int) -> ClusterReference:
        r"""This record with ``names`` read as fold-evaluated estimates over that many folds.

        Parameters
        ----------
        names : iterable of str
            The names whose variance is the fold-evaluated one.
        validation_folds : int
            The number of validation folds.

        Returns
        -------
        ClusterReference
            A copy that applies :math:`J - V` to ``names`` at every cluster count.
        """
        return replace(
            self, fold_evaluated=frozenset(names), validation_folds=int(validation_folds)
        )

    def _rows(self, name: str) -> BoolArray | None:
        code = self.stratum_of.get(name)
        if code is None:
            return None
        assert self.strata is not None
        return np.asarray(self.strata == code, dtype=bool)

    def centring(self, name: str) -> FloatArray | None:
        """The centring mass of the estimate called ``name``, ``None`` for one per row.

        A stratum estimate's curve is ``phi - c psi`` with ``c`` zero outside its stratum, so
        its mass is the marginal one times the stratum indicator. Estimates that share a mass
        and a stratum share one read-only array.

        Parameters
        ----------
        name : str
            The estimate name.

        Returns
        -------
        ndarray or None
            :attr:`centring_of` for that name, else the weights, on the rows the estimate reads.
        """
        own = self.centring_of.get(name)
        mass = self.weights if own is None else own
        rows = self._rows(name)
        if rows is None:
            return mass
        # The record holds every mass it reads, so an array's id names it while the record lives.
        key = (None if mass is None else id(mass), self.stratum_of[name])
        if key not in self._stratum_masses:
            inside = np.asarray(rows, dtype=float)
            product = inside if mass is None else np.asarray(mass, dtype=float) * inside
            product.flags.writeable = False
            self._stratum_masses[key] = product
        return self._stratum_masses[key]

    def effective(self, name: str, curve: FloatArray | None = None) -> EffectiveClusters:
        """The effective cluster counts of the estimate called ``name``.

        Parameters
        ----------
        name : str
            The estimate name.
        curve : ndarray or None, default=None
            The estimate's influence curve, which the df count reads. ``None`` reads the
            design alone.

        Returns
        -------
        EffectiveClusters
            :func:`~cleverly.inference.cluster.effective_clusters` over the rows it reads,
            with its arms in :attr:`arms_of` or else the fit's :attr:`arms`.
        """
        return effective_clusters(
            self.cluster,
            weights=self.weights,
            rows=self._rows(name),
            centring=self.centring_of.get(name),
            curve=curve,
            arms=self.arms_of.get(name, self.arms) or None,
        )

    def sampled(self, name: str) -> SampledClusters | None:
        """The clusters that could have shown a kind of cluster to the estimate called ``name``.

        Parameters
        ----------
        name : str
            The estimate name.

        Returns
        -------
        SampledClusters or None
            :func:`~cleverly.inference.cluster.sampled_clusters` over the rows and arms it
            reads, or ``None`` when its arms are not known or one of them is empty.
        """
        read = self.reads.get(name)
        if read is None:
            return None
        group, arms = read
        sampled = sampled_clusters(
            self.cluster, weights=self.weights, rows=self._rows(name), arms=arms, group=group
        )
        return sampled if sampled.count > 0 else None

    def variance(self, name: str, curve: FloatArray) -> float:
        """The cluster-robust variance of the estimate called ``name``.

        Parameters
        ----------
        name : str
            The estimate name.
        curve : ndarray
            The estimate's influence curve over every row.

        Returns
        -------
        float
            :func:`~cleverly.inference.influence_variance` on its centring mass.
        """
        return influence_variance(curve, self.cluster, centring=self.centring(name))

    def reference_df(
        self,
        name: str,
        curve: FloatArray | None = None,
        effective: EffectiveClusters | None = None,
    ) -> float | None:
        """The degrees of freedom of the estimate called ``name``.

        Parameters
        ----------
        name : str
            The estimate name.
        curve : ndarray or None, default=None
            The estimate's influence curve, which the df count reads. ``None`` reads the
            design alone.
        effective : EffectiveClusters or None, default=None
            The estimate's counts, already read by :meth:`effective` with ``curve``. ``None``
            reads them here.

        Returns
        -------
        float or None
            :func:`~cleverly.inference.cluster.fold_evaluated_reference_df` for a
            fold-evaluated estimate, and
            :func:`~cleverly.inference.cluster.cluster_reference_df` otherwise, over the rows
            the estimate reads. An estimate that few clusters decide takes the smaller of that
            and its :attr:`deciding_df`.

        Raises
        ------
        ValueError
            When the estimate is withheld: fewer than
            :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS` clusters are read,
            or decide it.
        """
        design = self.design_df(name, curve, effective)
        own = self.deciding_df.get(name, math.inf)
        # A count that is not finite is not read: rounded_clusters gives it -1.
        if not math.isfinite(own) or rounded_clusters(own + 1.0) >= FEW_CLUSTER_THRESHOLD:
            return design
        if self.withheld_status(name) is not None:
            raise ValueError(
                f"a Student t reference needs at least {MINIMUM_T_REFERENCE_CLUSTERS} clusters "
                f"that decide the estimate; {own + 1.0:.1f} decide {name!r}. Only an estimate "
                "whose status shows an interval reads the reference"
            )
        return _df_value(own if design is None else min(design, own))

    def design_df(
        self,
        name: str,
        curve: FloatArray | None = None,
        effective: EffectiveClusters | None = None,
    ) -> float | None:
        """The degrees of freedom the counts of the fit give ``name``, before :attr:`deciding_df`.

        A joint test of several coefficients reads this one, because the clusters that decide
        one of them enter its reference law another way.

        Parameters
        ----------
        name, curve, effective
            As in :meth:`reference_df`.

        Returns
        -------
        float or None
            :func:`~cleverly.inference.cluster.fold_evaluated_reference_df` or
            :func:`~cleverly.inference.cluster.cluster_reference_df`, and ``None`` when no
            few-cluster rule applies.
        """
        if effective is None:
            effective = self.effective(name, curve)
        if name in self.fold_evaluated:
            return fold_evaluated_reference_df(
                self.cluster,
                self.validation_folds,
                self.weights,
                rows=self._rows(name),
                effective=effective,
            )
        return cluster_reference_df(effective)

    def with_deciding(self, estimates: Mapping[str, ParameterEstimate]) -> ClusterReference:
        """This record with the :attr:`deciding_df` that ``estimates`` carry.

        Parameters
        ----------
        estimates : mapping of str to ParameterEstimate
            The report. An estimate with a :attr:`ParameterEstimate.deciding` record gives the
            smallest degrees of freedom over its splits.

        Returns
        -------
        ClusterReference
            A copy, or this record when no estimate carries one.
        """
        found = {
            name: min(part.deciding_df for part in estimate.deciding)
            for name, estimate in estimates.items()
            if estimate.deciding
        }
        return replace(self, deciding_df={**self.deciding_df, **found}) if found else self

    def withheld_status(self, name: str) -> InferenceStatus | None:
        """The status of an estimate that too few clusters decide.

        Parameters
        ----------
        name : str
            The estimate name.

        Returns
        -------
        str or None
            ``"few_deciding_units_plugin"`` when fewer than
            :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS` clusters decide
            it, else ``None``.
        """
        own = self.deciding_df.get(name, math.inf)
        return FEW_DECIDING_UNITS_STATUS if own + 1.0 < MINIMUM_T_REFERENCE_CLUSTERS else None


def deciding_reference(
    parts: Sequence[DecidingCombination],
) -> tuple[InferenceStatus | None, float | None]:
    """The withheld status and the degrees of freedom that the deciding units of an estimate give.

    Parameters
    ----------
    parts : sequence of DecidingCombination
        What decides the estimate, one record a split. The smallest count is read.

    Returns
    -------
    tuple of (str or None, float or None)
        :data:`~cleverly._inference_status.FEW_DECIDING_UNITS_STATUS` below 3 units. The degrees
        of freedom when the count of units rounds below 40, and ``None`` otherwise.
    """
    return deciding_df_reference(min((part.deciding_df for part in parts), default=math.inf))


def deciding_df_reference(own: float) -> tuple[InferenceStatus | None, float | None]:
    """:func:`deciding_reference` of the smallest degrees of freedom ``own`` of an estimate.

    Parameters
    ----------
    own : float
        One less than the number of units that decide the estimate.

    Returns
    -------
    tuple of (str or None, float or None)
        The withheld status and the degrees of freedom.
    """
    if own + 1.0 < MINIMUM_T_REFERENCE_CLUSTERS:
        return FEW_DECIDING_UNITS_STATUS, None
    if not math.isfinite(own) or rounded_clusters(own + 1.0) >= FEW_CLUSTER_THRESHOLD:
        return None, None
    return None, float(_df_value(own))


def replicate_reference(
    parts: Sequence[DecidingCombination], df: float
) -> tuple[InferenceStatus | None, float | None]:
    """:func:`deciding_reference` on a replicate-weight design with ``df`` degrees of freedom.

    Parameters
    ----------
    parts : sequence of DecidingCombination
        What decides the estimate, one record a split.
    df : float
        The degrees of freedom of the design.

    Returns
    -------
    tuple of (str or None, float or None)
        The status that withholds the interval, or ``None``, and the smaller of ``df`` and the
        degrees of freedom of the units that decide it.
    """
    withheld, own = deciding_reference(parts)
    if withheld is not None:
        return withheld, None
    return None, float(_df_value(df if own is None else min(df, own)))


def _with_deciding_rows(estimate: ParameterEstimate) -> ParameterEstimate:
    """An unclustered estimate with the status and df that the rows deciding it give.

    A clustered one, which holds its rule in ``reference_df`` already, is returned as it is.
    """
    if not estimate.deciding or not supplies_inference(estimate.inference):
        return estimate
    if estimate.n_clusters < estimate.n or estimate.reference_df is not None:
        return estimate
    withheld, df = deciding_reference(estimate.deciding)
    if withheld is not None:
        return replace(
            estimate,
            inference=withheld,
            design_status=estimate.inference,
            reference_df=None,
            deciding_df=None,
        )
    return estimate if df == estimate.deciding_df else replace(estimate, deciding_df=df)


def status_before(estimate: ParameterEstimate, stamp: InferenceStatus) -> InferenceStatus | None:
    """The :attr:`ParameterEstimate.design_status` of ``estimate`` once it takes ``stamp``.

    A draw takes the status of the draws that too few units decide, and a contrast that more
    units decide still reads the status the draw had itself.  So does a refit's variance, on a
    draw that takes the status of an unseen treatment history.
    """
    if stamp not in (FEW_DECIDING_UNITS_STATUS, UNSEEN_HISTORY_STATUS):
        return estimate.design_status
    if stamp == UNSEEN_HISTORY_STATUS and estimate.inference == stamp:
        return estimate.design_status
    return estimate.design_status or estimate.inference


class DerivedDeciding(NamedTuple):
    """What the deciding units of a derived estimate give it (:func:`derived_deciding`)."""

    withheld: InferenceStatus | None
    note: str | None
    reference_df: float | None
    fields: dict[str, Any]
    parts: tuple[DecidingCombination, ...]


def derived_deciding(
    inputs: Sequence[ParameterEstimate], slopes: Sequence[float]
) -> DerivedDeciding | None:
    """The reference of a function of projection coefficients, read from the units deciding it.

    The smallest degrees of freedom of the inputs is the wrong rule: a difference of two
    coefficients can cancel what is dense in both and rest on fewer units than either, and a
    fitted value can rest on more units than its thinnest coefficient.

    Parameters
    ----------
    inputs : sequence of ParameterEstimate
        The inputs of the derived estimate.
    slopes : sequence of float
        Its gradient in their reported values.

    Returns
    -------
    DerivedDeciding or None
        The status that withholds it, why its rows are too few for the support label or
        ``None``, its ``reference_df``, the other fields of its record, and the records that
        gave them. ``None`` when an input it reads has no deciding record: the estimate then
        keeps the smallest degrees of freedom of its inputs.
        Inputs from different designs, such as two nodes, keep the smallest count of the inputs.
    """
    read = [
        (float(slope), item) for slope, item in zip(slopes, inputs, strict=True) if slope != 0.0
    ]
    if not read or any(not item.deciding for _, item in read):
        return None
    splits = {len(item.deciding) for _, item in read}
    joined = (
        [
            combine([(slope, item.deciding[index]) for slope, item in read])
            for index in range(splits.pop())
        ]
        if len(splits) == 1
        else [None]
    )
    parts = tuple(part for part in joined if part is not None)
    if len(parts) < len(joined):
        parts = ()
    own = parts or tuple(part for _, item in read for part in item.deciding)
    withheld, df = deciding_reference(own)
    design = min((item.design_df for _, item in read if item.design_df is not None), default=None)
    clustered = any(item.n_clusters < item.n or item.reference_df is not None for _, item in read)
    known = [value for value in (design, df) if value is not None]
    return DerivedDeciding(
        withheld,
        sparse_rows_note(own),
        _df_value(min(known)) if clustered and known and withheld is None else None,
        {
            "deciding": parts,
            "deciding_df": None if clustered or withheld is not None else df,
            "design_df": design,
        },
        own,
    )


def _restamped_variance(
    estimate: ParameterEstimate, reference: ClusterReference, name: str
) -> float | None:
    """The cluster-robust curve variance a stamp gives an estimate not centred at one per row.

    ``name`` is the reported estimate whose centring mass is read: a component of a difference
    reads its parent's, because its own name is not one the report holds.

    ``None`` keeps the stored variance: an estimate whose variance is not the plain centred
    curve variance (a node, jackknife, replicate, policy or switched record, or another rule),
    and one whose centring is one per row, which its builder already used. The covariance between
    folds of a learned rule is added to the returned variance (:func:`_with_curve_variance`).
    """
    if (
        estimate.covariance_rule != "centered"
        or estimate.node is not None
        or estimate.jackknife is not None
        or estimate.replicate is not None
        or estimate.policy is not None
        or estimate.switched is not None
    ):
        return None
    if reference.centring(name) is None:
        return None
    curve = np.asarray(estimate.influence_curve, dtype=float).reshape(-1)
    if curve.size != np.asarray(reference.cluster).size:
        return None
    return reference.variance(name, curve)


def _with_curve_variance(estimate: ParameterEstimate, variance: float) -> dict[str, Any]:
    """The changes that give ``estimate`` a curve variance, with what its folds add to it."""
    if estimate.folds is None:
        return {"variance": variance}
    folds = estimate.folds.at(variance)
    return {"variance": folds.variance, "folds": folds}


def _restamped_variances(
    estimate: ParameterEstimate, reference: ClusterReference
) -> dict[str, Any]:
    """The variance, centring and components changes :func:`_restamped_variance` gives."""
    variance = _restamped_variance(estimate, reference, estimate.name)
    if variance is None:
        return {}
    centring = reference.centring(estimate.name)
    changes = {**_with_curve_variance(estimate, variance), "centring": centring}
    if estimate.components is not None:
        parts = []
        for part in estimate.components:
            own = _restamped_variance(part, reference, estimate.name)
            parts.append(
                part
                if own is None
                else replace(part, **_with_curve_variance(part, own), centring=centring)
            )
        changes["components"] = tuple(parts)
    return changes


def restamp_cluster_reference(
    estimates: Mapping[str, ParameterEstimate],
    reference: ClusterReference | None,
    support_of: Callable[[InferenceStatus, float | None], Support] | None = None,
    *,
    minimum: int | None = None,
    floors: Mapping[str, int | None] | None = None,
) -> dict[str, ParameterEstimate]:
    """Give each clustered estimate that shows an interval the status, variance and df it reads.

    The part of :func:`stamp_inference` that a builder with its own statuses applies. Each
    estimate whose status supplies inference first reads its own effective cluster count
    (:meth:`ClusterReference.effective`, on its rows, arms and centring), which can lie below
    the design count its fit's status read. Below
    :data:`~cleverly._inference_status.MINIMUM_T_REFERENCE_CLUSTERS` the estimate is withheld
    (``"no_cluster_variance_plugin"``, no reference). An ``"influence_curve"`` estimate whose
    own count rounds below its floor, or whose dominance condition fails, takes
    ``"few_cluster_plugin"``; any other status it carries already says more and stands
    (:func:`~cleverly.inference.cluster.cluster_inference_status`). An estimate that fewer than
    three clusters decide is withheld too (:meth:`ClusterReference.withheld_status`). An
    estimate whose record of deciding units (:attr:`ParameterEstimate.deciding`) holds too few
    of them, or few enough for a t, takes its status and degrees of freedom from it, on an
    unclustered fit too. An estimate that still shows an interval then takes the variance of
    :meth:`ClusterReference.variance` on its centring mass (when that mass is not one per row) and
    the degrees of freedom of :meth:`ClusterReference.reference_df` read with its curve. An
    estimate withheld for its few deciding units or by the cumulative bound's rule takes that
    variance and mass too, because a function of it can rest on many units and reads them. Every
    other estimate is returned as built.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report, keyed by estimand.
    reference : ClusterReference or None
        The rows, arms and centring each estimate reads, or ``None`` on an unclustered fit.
    support_of : callable or None, default=None
        ``(status, reference_df) -> Support``, the support of an estimate whose status or df
        moved. ``None`` keeps the support as built.
    minimum : int or None, default=None
        The interval floor of an estimate not named in ``floors``: the fit's floor, which its
        status read. ``None`` reads
        :data:`~cleverly._inference_status.DEFAULT_POINT_INTERVAL_CLUSTERS`.
    floors : mapping of str to int or None, or None, default=None
        Each estimate's own floor
        (:func:`~cleverly._inference_status.estimand_interval_floor`), keyed by name. A name
        missing, or mapped to ``None``, reads ``minimum``.

    Returns
    -------
    dict of str to ParameterEstimate
        ``estimates`` in the same order.
    """
    if reference is None:
        unclustered: dict[str, ParameterEstimate] = {}
        for name, built in estimates.items():
            own = _with_deciding_rows(built)
            if own is not built and support_of is not None:
                own = replace(own, support=support_of(own.inference, own.stamped_df))
            unclustered[name] = own
        return unclustered
    reference = reference.with_deciding(estimates)
    out: dict[str, ParameterEstimate] = {}
    for name, built in estimates.items():
        estimate = replace(built, sampled_clusters=reference.sampled(name))
        if not supplies_inference(estimate.inference):
            if estimate.inference == TRUNCATED_CUMULATIVE_STATUS:
                # The bound's rule moves no standard error: a contrast of the estimate reads it.
                estimate = replace(estimate, **_restamped_variances(estimate, reference))
            out[name] = estimate
            continue
        curve = np.asarray(estimate.influence_curve, dtype=float).reshape(-1)
        own_rows = curve.size == np.asarray(reference.cluster).size
        effective = reference.effective(name, curve if own_rows else None)
        own_floor = None if floors is None else floors.get(name)
        status = _own_cluster_status(
            estimate.inference, effective, minimum if own_floor is None else own_floor
        )
        changes: dict[str, Any] = {}
        withheld = reference.withheld_status(name)
        if withheld is not None and supplies_inference(status):
            changes["design_status"], status = status, withheld
        if estimate.deciding:
            changes["design_df"] = reference.design_df(name, curve if own_rows else None, effective)
        if status != estimate.inference:
            changes["inference"] = status
        if not supplies_inference(status):
            changes["reference_df"] = None
            if status == FEW_DECIDING_UNITS_STATUS:
                changes.update(_restamped_variances(estimate, reference))
            if support_of is not None:
                changes["support"] = support_of(status, None)
            out[name] = replace(estimate, **changes)
            continue
        changes.update(_restamped_variances(estimate, reference))
        df = reference.reference_df(name, curve if own_rows else None, effective)
        changes["reference_df"] = df
        if support_of is not None:
            changes["support"] = support_of(status, df)
        out[name] = replace(estimate, **changes)
    from ._readings import refresh_inputs

    return refresh_inputs(out)


def _own_cluster_status(
    status: InferenceStatus, effective: EffectiveClusters, minimum: int | None
) -> InferenceStatus:
    """The status of an estimate that shows an interval, after its own effective count.

    Withheld below three effective clusters whatever ``status`` says; ``"few_cluster_plugin"``
    in place of ``"influence_curve"`` below the floor or under the dominance condition; else
    ``status``.
    """
    own = cluster_inference_status(effective, minimum=minimum)
    if not supplies_inference(own):
        return own
    if own == "few_cluster_plugin" and status == "influence_curve":
        return own
    return status


def stamp_inference(
    estimates: Mapping[str, ParameterEstimate],
    status: InferenceStatus | Mapping[str, InferenceStatus],
    reference: ClusterReference | None = None,
    classification: Classification | None = None,
) -> dict[str, ParameterEstimate]:
    """Give each estimate of a report the status, reference and support its fit gives.

    The one stamp. Under a status that withholds its interval, every estimate declares
    ``status`` and keeps the normal reference of its diagnostic. Under a status that shows its
    interval, every estimate that carries no status of its own declares ``status`` and takes
    the degrees of freedom of the rows it reads. Under ``"influence_curve"`` every estimate
    keeps the status it was built with, and, when ``reference`` is given, takes the degrees of
    freedom too. ``TMLE._retarget_detailed`` applies it to the fit's estimates, and
    :meth:`~cleverly.estimators.CVTargeting.stamped` to both fold-level reports.

    When ``classification`` is given, each estimate also takes the
    :class:`~cleverly._support.Support` that :func:`~cleverly._support.support_for` computes
    from its final status and reference.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report, keyed by estimand.
    status : str or mapping of str to str
        One of :data:`InferenceStatus`, or one per estimand when the estimates of one fit take
        different statuses: a floor family's floor holds for its measured contrast alone
        (:func:`~cleverly.inference.cluster.unmeasured_estimand_status`).
    reference : ClusterReference or None, default=None
        The rows each estimate reads, on a clustered fit. ``None`` keeps every
        :attr:`ParameterEstimate.reference_df` as built.
    classification : Classification or None, default=None
        The classification of the fit. ``None`` keeps every :attr:`ParameterEstimate.support`
        as built.

    Returns
    -------
    dict of str to ParameterEstimate
        ``estimates`` in the same order. Every array and number is unchanged, except the
        variance of a clustered centred-curve estimate whose centring is not one per row,
        which ``reference`` recomputes on its centring mass
        (:meth:`ClusterReference.variance`).
    """
    if reference is not None:
        reference = reference.with_deciding(estimates)
    stamped: dict[str, ParameterEstimate] = {}
    for name, estimate in estimates.items():
        own = status if isinstance(status, str) else status[name]
        changes: dict[str, Any] = {}
        if reference is not None:
            changes["sampled_clusters"] = reference.sampled(name)
        if not supplies_inference(own):
            stamped[name] = replace(
                estimate, inference=own, reference_df=None, deciding_df=None, **changes
            )
            continue
        if is_labelled(own) and estimate.inference == "influence_curve":
            changes["inference"] = own
        if reference is not None:
            changes.update(_restamped_variances(estimate, reference))
            curve = np.asarray(estimate.influence_curve, dtype=float).reshape(-1)
            read = curve if curve.size == np.asarray(reference.cluster).size else None
            if estimate.deciding:
                changes["design_df"] = reference.design_df(name, read)
            withheld = reference.withheld_status(name)
            if withheld is not None and estimate.inference in UNREPORTED_INTERVAL_STATUSES:
                # Its standard error leaves the variance of some rows out, so a status that
                # shows the plug-in interval may not replace it.
                changes["reference_df"] = None
            elif withheld is not None:
                changes["design_status"] = changes.get("inference", estimate.inference)
                changes.update(inference=withheld, reference_df=None)
            else:
                changes["reference_df"] = reference.reference_df(name, read)
        final = replace(estimate, **changes) if changes else estimate
        stamped[name] = _with_deciding_rows(final) if reference is None else final
    from ._readings import refresh_inputs

    stamped = refresh_inputs(stamped)
    if classification is None:
        return stamped
    from .._support import (
        BINARY_ASSUMPTION,
        IN_SAMPLE_ADAPTIVE,
        NO_FOLD_COVARIANCE_REASON,
        RATE_CONDITION_SENTENCE,
        STRUCTURAL_RATE_CONDITION_SENTENCE,
    )
    from ._readings import annotate

    for name, estimate in stamped.items():
        support = support_for(
            classification, estimate._as_input().inference, estimate.stamped_df, estimand=name
        )
        items = []
        notes = [note for note in support_conditions(support.reason) if note != BINARY_ASSUMPTION]
        key = classification.key
        if key.engine and key.engine[0] == "drtmle" and key.kind == "point":
            known = "known_mechanism" in key.qualifiers and key.missing == ("complete",)
            notes.append(annotations_for.DR_KNOWN if known else annotations_for.DR_ESTIMATED)
        if RATE_CONDITION_SENTENCE in support.reason:
            notes.append(RATE_CONDITION_SENTENCE)
        if STRUCTURAL_RATE_CONDITION_SENTENCE in support.reason:
            notes.append(STRUCTURAL_RATE_CONDITION_SENTENCE)
        if NO_FOLD_COVARIANCE_REASON in support.reason:
            notes.append(NO_FOLD_COVARIANCE_REASON)
        if "in_sample" in classification.key.splitting:
            width = classification.design_width
            if IN_SAMPLE_ADAPTIVE in classification.key.qualifiers:
                items.append(Caution("fit_setting", "same_rows", None, None, "in-sample learner"))
            if width is not None and width.past and not width.learned:
                items.append(
                    Caution(
                        "fit_setting",
                        "same_rows",
                        None if width.unread else width.ratio,
                        width.limit,
                        "design width",
                    )
                )
        stamped[name] = annotate(replace(estimate, support=support), items, notes)
    return stamped


def carry_support(
    copies: Mapping[str, ParameterEstimate], reported: Mapping[str, ParameterEstimate]
) -> dict[str, ParameterEstimate]:
    """Propagate later findings from the reported estimates to their copies.

    A sparse-arm finding can arrive after draws or side reports have been recorded.
    Keep any earlier reason on each copy. Every copy takes the conditions on a
    one-sided learned rule that the reported estimate carries
    (:data:`~cleverly._support.RULE_CONDITIONS`).

    Parameters
    ----------
    copies : mapping of str to ParameterEstimate
        One draw, or another report of the same fit, keyed by estimand.
    reported : mapping of str to ParameterEstimate
        The estimates of the result, after the last step that labels them.

    Returns
    -------
    dict of str to ParameterEstimate
        ``copies`` in the same order. Only ``support`` changes: the numbers and the status
        stay, because the interval of the copy is what it was. The levels in the
        ``components`` of a contrast are left as they are.
    """
    found = dict(copies)
    for name, estimate in copies.items():
        own = reported.get(name)
        if (
            own is not None
            and own.support._ordinary.label == "experimental"
            and estimate.support._ordinary.label == "supported"
        ):
            found[name] = replace(estimate, support=own.support._ordinary)
        if own is not None:
            for text in rule_conditions(own.support._ordinary.reason):
                support = with_rule_condition(found[name].support._ordinary, text)
                found[name] = replace(found[name], support=support)
    return found


def has_t_reference(estimates: Mapping[str, ParameterEstimate]) -> bool:
    """Whether any estimate of a report carries a Student t reference.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report, keyed by estimand.

    Returns
    -------
    bool
        ``True`` when one :attr:`ParameterEstimate.stamped_df` is set. A summary then
        prints a ``df`` column, and a fit skips its default simultaneous band.
    """
    return any(estimate.stamped_df is not None for estimate in estimates.values())


def bars_default_band(
    estimates: Mapping[str, ParameterEstimate], band_reference: str = "normal"
) -> bool:
    """Whether a Student t reference among ``estimates`` stops a fit's default band.

    A :attr:`ParameterEstimate.reference_df` stops it whatever the band's reference. A
    :attr:`ParameterEstimate.deciding_df` stops only the normal band, because a band with
    ``band_reference="t"`` puts each member on its own t reference, capped at that value.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The members of the band, keyed by estimand.
    band_reference : {"normal", "t"}, default="normal"
        The reference that the fit asks for.

    Returns
    -------
    bool
        ``True`` when the fit reports no simultaneous band.
    """
    return any(
        estimate.reference_df is not None
        or (estimate.deciding_df is not None and band_reference == "normal")
        for estimate in estimates.values()
    )


def fewest_sampled_clusters(estimates: Sequence[ParameterEstimate]) -> SampledClusters | None:
    """The sampled-cluster count of an estimate derived from ``estimates``.

    Parameters
    ----------
    estimates : sequence of ParameterEstimate
        The inputs of the derived estimate.

    Returns
    -------
    SampledClusters or None
        The smallest :attr:`ParameterEstimate.sampled_clusters`, or ``None`` when an input has
        none, since its arms are then not known. Inputs that each read one arm make a derived
        estimate that reads the smallest of them.
    """
    counts = [estimate.sampled_clusters for estimate in estimates]
    known = [count for count in counts if count is not None]
    if not known or len(known) < len(counts):
        return None
    fewest = min(known, key=lambda item: item.count)
    if fewest.group == "arm" and len(known) > 1:
        return replace(fewest, group="smallest_arm")
    return fewest


_LEVEL_REFUSAL = (
    "A treatment level has one outcome value. This fit has no bound for the missing "
    "variation. Check the follower counts."
)
_LEVEL_WARNING = (
    "0 events or 0 non-events here. The widened interval can still miss. "
    "Check follower counts and overlap."
)


def reference_label(estimate: ParameterEstimate) -> str:
    """The ``df`` cell a summary prints for one estimate.

    Parameters
    ----------
    estimate : ParameterEstimate
        A reported estimate.

    Returns
    -------
    str
        The degrees of freedom, or ``"normal"`` for the normal reference.
    """
    if estimate.deciding_df is not None:
        return f"{estimate.effective_df:.1f}"
    reference = estimate._capped_reference()
    return "normal" if reference is None else str(reference)


def minimum_reference_df(estimates: Sequence[ParameterEstimate]) -> float | None:
    """The degrees of freedom of an estimate derived from ``estimates``.

    The reference policy takes the smallest of the inputs' degrees of freedom, with the
    normal reference counting as infinite. When the inputs share a reference, the contrast
    retains it. This policy does not establish conservative coverage for correlated inputs
    with different references.

    Parameters
    ----------
    estimates : sequence of ParameterEstimate
        The inputs of the derived estimate.

    Returns
    -------
    float or None
        The smallest :attr:`ParameterEstimate.reference_df`, or ``None`` when every input
        uses the normal reference.
    """
    values = [estimate.reference_df for estimate in estimates if estimate.reference_df is not None]
    return min(values) if values else None


def _curve_squares(curve: FloatArray, rows: Any, centered: bool) -> FloatArray:
    """The squared terms of ``curve`` over ``rows``, centred within them when asked."""
    values = np.asarray(curve, dtype=float).reshape(-1)
    if rows is not None:
        values = values[np.asarray(rows)]
    if centered and values.size:
        values = values - values.mean()
    return np.asarray(values**2, dtype=float)


def kish_count(curve: FloatArray, *, rows: Any = None, centered: bool = True) -> float:
    r"""The Kish count of an influence curve, :math:`(\sum u_i^2)^2 / \sum u_i^4`.

    The count is the number of equal terms that would carry the same share of the variance as
    the curve's terms ``u`` do. It equals the number of terms when every term has the same
    magnitude and falls toward 1 as one term dominates. It has no floor.

    Parameters
    ----------
    curve : ndarray
        The per-observation influence curve.
    rows : array-like or None, default=None
        A boolean mask or integer indices of the terms to read. ``None`` reads every term.
    centered : bool, default=True
        Whether to centre the terms at their mean over ``rows`` first.

    Returns
    -------
    float
        The count, ``inf`` when every term is 0.

    See Also
    --------
    satterthwaite_df : The moment-matched degrees of freedom of the same terms.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference import kish_count
    >>> kish_count(np.array([1.0, -1.0, 1.0, -1.0]))
    4.0
    >>> round(kish_count(np.array([3.0, -1.0, -1.0, -1.0])), 4)
    1.7143
    """
    squares = _curve_squares(curve, rows, centered)
    fourth = float(np.sum(squares**2))
    return math.inf if fourth == 0.0 else float(np.sum(squares) ** 2 / fourth)


def arm_variance_share(weight: FloatArray, cluster: Any = None) -> float:
    r"""The count of rows an inverse-propensity arm weight's variance sits on.

    With ``h`` the weight over the arm's rows, the count is
    :math:`(\sum h_i^2)^2 / \sum h_i^4`, the number of equal weights that would carry the same
    share of the variance. With ``cluster`` it is
    :math:`(\sum h_i^2)^2 / \sum_g (\sum_{i \in g} h_i^2)^2`, over the clusters of the rows.
    It is :func:`kish_count` of ``h ** 2`` read as a curve, uncentred.

    Parameters
    ----------
    weight : ndarray
        The arm's weight on its own rows, such as ``w / g`` on the rows of the arm.
    cluster : array-like or None, default=None
        The cluster of each of those rows, or ``None`` for the row count.

    Returns
    -------
    float
        The count, ``inf`` for an empty arm or a weight that is 0 everywhere.

    See Also
    --------
    kish_count : The same count of an influence curve's terms.
    LeverageCorrection : The correction that reads it.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.influence import arm_variance_share
    >>> arm_variance_share(np.full(4, 2.0))
    4.0
    >>> round(arm_variance_share(np.array([1.0, 1.0, 3.0])), 4)
    1.4578
    >>> round(arm_variance_share(np.full(4, 2.0), cluster=np.array([0, 0, 1, 2])), 4)
    2.6667
    """
    h = np.asarray(weight, dtype=float).reshape(-1)
    squares = h * h
    if cluster is None:
        fourth = float(np.sum(squares * squares))
    else:
        _, groups = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)
        sums = np.bincount(groups, weights=squares)
        fourth = float(np.sum(sums * sums))
    if h.size == 0 or fourth == 0.0:
        return math.inf
    return float(np.sum(squares) ** 2 / fourth)


def _fold_centered_terms(curve: FloatArray, folds: Sequence[IntArray]) -> FloatArray:
    r"""The terms whose uncentred sum of squares is the fold-centred variance times :math:`n^2`.

    The fold-centred variance is :math:`V^{-1}\sum_v n_v^{-1}\sum_{i\in v}
    (D_i-\bar D_v)^2/n`. Term :math:`i` of fold :math:`v` is
    :math:`(D_i-\bar D_v)\sqrt{n/(V n_v)}`, so its df and acceleration read the deviations
    the variance sums (X148-F11). As under the ``"centered"`` rule, the df takes no
    deduction for the estimated fold means, about :math:`V/n` of the terms.
    """
    terms = np.zeros_like(curve)
    n, n_folds = curve.size, len(folds)
    for fold in folds:
        index = np.asarray(fold)
        piece = curve[index]
        terms[index] = (piece - piece.mean()) * math.sqrt(n / (n_folds * index.size))
    return terms


def satterthwaite_df(curve: FloatArray, *, rows: Any = None, centered: bool = True) -> float:
    r"""The moment-matched degrees of freedom of the plug-in variance of an influence curve.

    With ``u`` the curve's ``m`` terms over ``rows``, the plug-in variance is proportional to
    :math:`\sum u_i^2`. Matching a scaled chi-squared law to its first two moments, with the
    variance of the sum estimated from the terms themselves, gives

    .. math::

        \nu = \frac{2 (\sum u_i^2)^2}{\sum (u_i^2 - \overline{u^2})^2}
            = \frac{2 K}{1 - K / m},

    with :math:`K` the :func:`kish_count` of the same terms. It is the Satterthwaite (1946)
    value of Bell and McCaffrey (2002) for a variance that is a sum of squared terms, and
    :math:`2 m / (\hat\kappa - 1)` in the terms' sample kurtosis :math:`\hat\kappa`. It is at
    least :math:`2 m / (m - 1)` and has no floor.

    Parameters
    ----------
    curve : ndarray
        The per-observation influence curve.
    rows : array-like or None, default=None
        A boolean mask or integer indices of the terms to read. ``None`` reads every term.
        An estimate reads the rows where its curve is not 0, so a stratum's degrees of
        freedom count the stratum's rows.
    centered : bool, default=True
        Whether to centre the terms at their mean over ``rows`` first.

    Returns
    -------
    float
        The degrees of freedom, ``inf`` when every squared term is equal.

    See Also
    --------
    kish_count : The count :math:`K` the value is written in.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference import satterthwaite_df
    >>> satterthwaite_df(np.array([3.0, -1.0, -1.0, -1.0]))
    6.0
    """
    squares = _curve_squares(curve, rows, centered)
    if not squares.size:
        return math.inf
    spread = float(np.sum((squares - squares.mean()) ** 2))
    return math.inf if spread == 0.0 else float(2.0 * np.sum(squares) ** 2 / spread)


def curve_acceleration(curve: FloatArray, *, rows: Any = None, centered: bool = True) -> float:
    r"""The acceleration of an influence curve, :math:`\tfrac16 \sum u_i^3 / (\sum u_i^2)^{3/2}`.

    With ``u`` the curve's ``m`` terms over ``rows``, this is DiCiccio and Efron's (1996,
    display 6.6) nonparametric acceleration with the curve's terms as the empirical influence
    values. It equals :math:`\hat\gamma / (6 \sqrt{m})` in the terms' sample skewness
    :math:`\hat\gamma`, so it is of order :math:`m^{-1/2}` on a skewed curve and of order
    :math:`1/m` on a symmetric one. It is invariant to a positive rescaling of the curve and
    changes sign under a negative rescaling.

    Parameters
    ----------
    curve : ndarray
        The per-observation influence curve.
    rows : array-like or None, default=None
        A boolean mask or integer indices of the terms to read. ``None`` reads every term.
    centered : bool, default=True
        Whether to centre the terms at their mean over ``rows`` first.

    Returns
    -------
    float
        The acceleration, ``0.0`` when every term is 0.

    See Also
    --------
    kish_count : The effective number of terms of the same curve.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference import curve_acceleration
    >>> round(curve_acceleration(np.array([3.0, -1.0, -1.0, -1.0])), 6)
    0.096225
    >>> curve_acceleration(np.array([1.0, -1.0, 2.0, -2.0]))
    0.0
    """
    values = np.asarray(curve, dtype=float).reshape(-1)
    if rows is not None:
        values = values[np.asarray(rows)]
    if centered and values.size:
        values = values - values.mean()
    second = float(np.sum(values**2))
    if second == 0.0:
        return 0.0
    return float(np.sum(values**3) / (6.0 * second**1.5))


def one_value(values: FloatArray, scale: float) -> bool:
    """Whether a nonempty cell is constant to rounding precision on the fit's scale."""
    return bool(values.size and np.ptp(values) <= 8 * np.finfo(float).eps * scale)


def scored_outcome_scale(outcome: Any, observed: Any, weights: Any) -> float:
    """Largest absolute outcome on the fit's observed, positive-weight rows."""
    scored = np.asarray(observed, dtype=bool) & (np.asarray(weights) > 0)
    return float(np.max(np.abs(np.asarray(outcome)[scored].astype(float, copy=False)), initial=0.0))


def constant_outcome_cells(
    outcome: Any,
    treatment: Any,
    rows: Any,
    *,
    weights: Any = None,
    observed: Any = None,
    scale: float | None = None,
) -> frozenset[Any]:
    """The treatment arms whose observed outcomes over ``rows`` take a single value.

    An arm counts when it has at least one qualifying row: a row of ``rows`` with positive
    weight and an observed outcome. An arm with no qualifying row is not returned.
    The spread may be at most eight times machine precision times the largest absolute
    scored outcome of the fit, in the original units.

    Parameters
    ----------
    outcome : array-like
        ``(n,)`` outcomes. Values on unobserved rows are not read.
    treatment : array-like
        ``(n,)`` treatment levels.
    rows : array-like
        A boolean mask or integer indices of the rows an estimate reads, such as one stratum.
    weights : array-like or None, default=None
        ``(n,)`` observation weights. A row of weight 0 is not read. ``None`` reads every row.
    observed : array-like or None, default=None
        ``(n,)`` booleans, ``True`` where the outcome is observed. ``None`` reads every row as
        observed.
    scale : float or None, default=None
        Largest absolute scored outcome of the fit. Supply it when ``rows`` selects a
        stratum. With ``None``, the qualifying rows determine the scale.

    Returns
    -------
    frozenset
        The treatment levels, as Python scalars, of the arms whose qualifying rows all show
        one outcome value.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference import constant_outcome_cells
    >>> outcome = np.array([1, 1, 1, 0, 1, 0])
    >>> treatment = np.array([1, 1, 1, 0, 0, 0])
    >>> sorted(constant_outcome_cells(outcome, treatment, np.ones(6, dtype=bool)))
    [1]
    """
    y = np.asarray(outcome).reshape(-1)
    a = np.asarray(treatment).reshape(-1)
    keep = np.zeros(a.shape[0], dtype=bool)
    keep[np.asarray(rows)] = True
    if weights is not None:
        keep &= np.asarray(weights, dtype=float).reshape(-1) > 0.0
    if observed is not None:
        keep &= np.asarray(observed, dtype=bool).reshape(-1)
    if scale is None:
        scale = float(np.max(np.abs(y[keep].astype(float, copy=False)), initial=0.0))
    arms = []
    for level in np.unique(a[keep]):
        values = y[keep & (a == level)]
        if one_value(np.asarray(values, dtype=float), scale):
            arms.append(level.item() if hasattr(level, "item") else level)
    return frozenset(arms)


#: The levels :meth:`ParameterEstimate._inverted_test` reads before it bisects: fine near
#: the levels a report reads, down to ``1e-15`` in the tail, where the critical values of
#: :func:`~cleverly.inference.reference_quantile` stop being finite.
_INVERSION_GRID = np.unique(
    np.concatenate(
        (
            np.logspace(-15.0, -4.0, 100),
            np.logspace(-4.0, -1.0, 200),
            np.linspace(0.1, 1.0 - 1e-9, 1000),
        )
    )
)


def _range_logit_limits(
    psi: float, std_error: float, alpha: float, df: float | None = None
) -> tuple[float, float]:
    """The logit-scale interval of a mean in ``(0, 1)``, mapped back.

    The normal reference, or the Student t at ``df`` when it is given.
    """
    scale = Transform.range_logit(0.0, 1.0)
    slope = scale.slope(psi)
    low, high = wald_ci(float(scale.forward(psi)), std_error * slope, alpha, df=df)
    return (float(scale.inverse(low)), float(scale.inverse(high)))


@dataclass(frozen=True)
class PropensityCalibration:
    """How far the calibrated variance propensity moved an estimate's variance (X151-F18).

    A point-treatment TMLE reads its influence curve at a calibrated propensity
    (:mod:`cleverly.estimators._propensity_calibration`); its point estimate keeps the raw fit.
    This records the comparison on the estimate. It is a diagnostic, not a label rule.

    Parameters
    ----------
    shift : float
        The plug-in variance at the calibrated propensity over the one at the raw, bounded fit.
        Above one where the fitted propensity sat too high where the estimate reads it.
    max_weight_ratio : float
        The largest inverse weight of the calibrated propensity on a row of its own arm times
        the mean family's auto bound: how far the largest weight passes the ceiling the auto
        bound set on the raw fit.

    Examples
    --------
    >>> from cleverly.inference.influence import PropensityCalibration
    >>> PropensityCalibration(shift=1.21, max_weight_ratio=2.4).shift
    1.21
    """

    shift: float
    max_weight_ratio: float


LEVERAGE_FACTOR_COUNT_MIN: float = 1.01
"""The smallest factor count the leverage multiplier divides by."""

LEVERAGE_DF_MIN: float = 1.0
"""The smallest degrees of freedom the leverage cap takes."""


def arm_leverage(
    clever: FloatArray,
    weights: FloatArray | None = None,
    cluster: Any = None,
    residual: FloatArray | None = None,
) -> ArmLeverage:
    r"""The leverage pieces of one arm's weighted one-parameter fluctuation.

    For an arm with clever covariate :math:`h` and observation weights :math:`w` on its rows,
    the fluctuation :math:`\hat\varepsilon = \sum w h e / \sum w h^2` gives row :math:`i`
    the leverage mass :math:`\ell_i = w_i h_i^2 / S` and the variance share
    :math:`q_i = w_i^2 h_i^2 / T`, with :math:`S = \sum w h^2` and :math:`T = \sum w^2 h^2`.
    Then :math:`A = \sum \ell_i q_i`, :math:`B = \sum \ell_i^2` and the Satterthwaite count
    of the weighted plug-in variance is :math:`c_S = 1 / \sum q_i^2`. With ``cluster`` each sum
    runs over the clusters' totals of :math:`\ell` and :math:`q`. At unit weights
    :math:`A = B = 1 / c_S`, and :math:`c_S` is :func:`arm_variance_share` of :math:`w h`
    (X151-F5 0.2.12 plan, section 4.3).

    Parameters
    ----------
    clever : ndarray
        The arm's clever covariate :math:`h` on its rows, such as ``1 / g``.
    weights : ndarray or None, default=None
        The observation weights on those rows; ``None`` reads unit weights.
    cluster : array-like or None, default=None
        The cluster of each of those rows, or ``None``.
    residual : ndarray or None, default=None
        The targeted residuals :math:`\hat e` on those rows, from which the arm's residual part
        :math:`R = \sum_g (\sum_{i \in g} w_i h_i \hat e_i)^2` of the influence-curve variance
        is read (each row its own group without ``cluster``); ``None`` leaves it ``nan``.

    Returns
    -------
    ArmLeverage
        The pieces, with gradient 1. An empty arm, or one whose weight is
        0 everywhere, reads ``A = B = 0`` and an infinite count.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.influence import arm_leverage
    >>> arm = arm_leverage(np.full(4, 2.0))
    >>> arm.leverage, arm.leverage_square, arm.count
    (0.25, 0.25, 4.0)
    """
    h = np.asarray(clever, dtype=float).reshape(-1)
    w = np.ones_like(h) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    s_sum = float(np.sum(w * h * h))
    t_sum = float(np.sum(w * w * h * h))
    if h.size == 0 or not (s_sum > 0.0 and t_sum > 0.0):
        return ArmLeverage(0.0, 0.0, math.inf, math.nan)
    mass = w * h * h / s_sum
    share = w * w * h * h / t_sum
    part = None if residual is None else w * h * np.asarray(residual, dtype=float).reshape(-1)
    if cluster is not None:
        _, groups = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)
        mass = np.bincount(groups, weights=mass)
        share = np.bincount(groups, weights=share)
        if part is not None:
            part = np.bincount(groups, weights=part)
    fourth = float(np.sum(share * share))
    return ArmLeverage(
        leverage=float(np.sum(mass * share)),
        leverage_square=float(np.sum(mass * mass)),
        count=math.inf if fourth == 0.0 else 1.0 / fourth,
        residual=math.nan if part is None else float(np.sum(part * part)),
    )


@dataclass(frozen=True)
class ArmLeverage:
    """The leverage pieces of one arm an inverse-propensity estimate reads (X151-F5 0.2.12).

    :func:`arm_leverage` reads them off the arm's clever covariate and observation weights.
    :meth:`factor` is the arm's variance factor; a contrast combines its arms' factors over
    their residual shares (:attr:`LeverageCorrection.multiplier`).

    Parameters
    ----------
    leverage : float
        ``A``, the leverage mass weighted by the variance share, summed over rows or clusters.
    leverage_square : float
        ``B``, the summed squared leverage mass.
    count : float
        ``c_S``, the Satterthwaite count of the arm's weighted plug-in variance.
    residual : float
        ``R_a``, the arm's residual (leverage-shrunk) part of the influence-curve variance,
        ``nan`` when unread.
    gradient : float, default=1.0
        ``gamma_a``, the delta-method gradient of the estimand in the arm's mean on its interval
        scale: 1 or -1 for a difference, ``1 / mu`` for a log risk ratio, ``1 / (mu (1 - mu))``
        for a log odds ratio.
    rows : float, default=nan
        The arm's row count, :func:`arm_variance_share` of its weight on its rows.
    key : str, default=""
        The arm's identity within a fit, such as ``"arm:1"`` for arm 1's inverse-propensity
        block, ``"flat:1"`` for its flat block in an ATT, ``"arm:1@s=0"`` for arm 1's block in
        stratum ``s=0`` and ``"regime:always"`` for the followers of a regime: a contrast built
        after the fit merges two inputs' arms only when they share it. Empty for an arm built
        without one.
    clusters : ArmTotals or None, default=None
        The arm's leverage and residual totals by cluster on a clustered fit
        (:class:`~cleverly.inference.cluster.ArmTotals`), ``None`` on independent rows.
    level : float, default=nan
        On a clustered fit, the expectation of the arm's part of the uncorrected variance
        relative to the variance the arm adds
        (:attr:`~cleverly.inference.cluster.ClusterForm.levels`). ``nan`` on independent rows.

    Attributes
    ----------
    concentrated : bool
    """

    leverage: float
    leverage_square: float
    count: float
    residual: float
    gradient: float = 1.0
    rows: float = math.nan
    key: str = ""
    clusters: ArmTotals | None = field(default=None, repr=False, compare=False)
    level: float = field(default=math.nan, compare=False)

    @classmethod
    def unit(cls, count: float) -> ArmLeverage:
        """The pieces of an arm of ``count`` equal unit weights: ``A = B = 1 / count``."""
        inverse = 1.0 / max(count, LEVERAGE_FACTOR_COUNT_MIN)
        return cls(inverse, inverse, count, math.nan, rows=count)

    @property
    def concentrated(self) -> bool:
        """Whether ``1 - 2A + B < 1 / ARM_LEVERAGE_COUNT_FLOOR``, ``c < 2`` unweighted."""
        return bool(
            1.0 - 2.0 * self.leverage + self.leverage_square < 1.0 / ARM_LEVERAGE_COUNT_FLOOR
        )

    @property
    def leverage_count(self) -> float:
        """``1 / (2A - B)``, the count at unit weights: under 2 where :attr:`concentrated`."""
        return 1.0 / max(2.0 * self.leverage - self.leverage_square, 1e-300)

    def factor(self, allowance: float) -> float:
        """``(1 + (1 + b) B) / (1 - 2A + B)`` at the allowance ``b``.

        A :attr:`concentrated` arm is held at the count floor: ``A = B = 1 / 2``, which gives
        ``3 + b``. An arm of a clustered fit takes ``1 / level`` between 1 and 2
        (:func:`~cleverly.inference.cluster.level_factor`), with no allowance: its
        cluster-robust variance already divides each cluster's total by one minus its share.
        """
        if self.clusters is not None:
            return level_factor(self.level)
        leverage, square = self.leverage, self.leverage_square
        if self.concentrated:
            leverage = square = 1.0 / ARM_LEVERAGE_COUNT_FLOOR
        return (1.0 + (1.0 + allowance) * square) / (1.0 - 2.0 * leverage + square)


@dataclass(frozen=True)
class LeverageCorrection:
    """The small-sample leverage correction of an inverse-propensity arm estimate.

    An arm whose inverse-propensity weight sits on few rows has a plug-in influence-curve
    variance that is biased low, by about ``1 / count``, the summed squared leverage of the
    fluctuation. The correction multiplies the variance by :attr:`multiplier` and reads a
    Student t at :attr:`df`. The first-order factor is ``1 + (2 + allowance) / count``, the HC3
    factor widened by an allowance, at the smallest :func:`arm_variance_share` over the arms the
    estimand reads. With :attr:`exact` the factor is the derived one of each arm's weighted
    fluctuation (:meth:`ArmLeverage.factor`), combined over a contrast's arms by their residual
    shares, and the degrees of freedom are capped at the Satterthwaite count in the cap's scope
    (X151-F5 0.2.12 plan, section 4.3). On a clustered fit :attr:`cluster_multiplier` and
    :attr:`cluster_df` take the place of the shares and the cap.

    Parameters
    ----------
    factor_count : float
        The count the first-order multiplier reads: the row count on an unclustered fit and the
        cluster-level count on a clustered one.
    label_count : float
        The row count, which the degrees of freedom and the label read.
    allowance : float
        What the multiplier adds to the HC3 coefficient 2, for the bias that remains after it.
    scales_variance : bool, default=True
        Whether the variance takes the multiplier. ``False`` on a jackknife or a replicate
        variance, linearized or refit, which takes the degrees-of-freedom cap only.
    exact : bool, default=False
        Whether the multiplier is the derived factor (``True``) or the first-order one.
    arms : tuple of ArmLeverage, default=()
        Each arm's pieces, read by the derived factor. Empty reads one arm of
        ``factor_count`` unit weights.
    cap_count : float or None, default=None
        The Satterthwaite count the degrees of freedom are capped at, the smallest over the
        arms, or ``None`` outside the cap's scope.
    row_factor_count : float, default=nan
        The row count of the factor's weights, which equals ``factor_count`` on an unclustered
        fit.
    total_variance : float, default=nan
        The influence-curve variance before the correction.
    cluster_multiplier : float or None, default=None
        On a clustered fit, the corrected variance over the uncorrected one
        (:attr:`~cleverly.inference.cluster.ClusterForm.multiplier`): each arm's
        :meth:`ArmLeverage.factor` multiplies that arm's residual part alone. ``None`` on
        independent rows.
    cluster_df : float or None, default=None
        On a clustered fit, the smaller of the Bell-McCaffrey degrees of freedom of the reported
        variance and those of the clusters that decide the estimate
        (:attr:`~cleverly.inference.cluster.ClusterForm.reference_df` and ``deciding_df``).
    draw_leverage_count : float, default=inf
        The smallest :attr:`ArmLeverage.leverage_count` over the cross-fitting draws of a repeated
        fit. :attr:`arms` holds one draw's arms, and the label reads every draw.

    Attributes
    ----------
    multiplier : float
    df : float
    concentrated : bool
    shares : tuple of float

    Examples
    --------
    >>> from cleverly.inference.influence import LeverageCorrection
    >>> record = LeverageCorrection(factor_count=20.0, label_count=20.0, allowance=2.0)
    >>> record.multiplier, record.df
    (1.2, 19.0)
    >>> exact = LeverageCorrection(factor_count=20.0, label_count=20.0, allowance=0.0, exact=True)
    >>> round(exact.multiplier, 6)
    1.105263
    """

    factor_count: float
    label_count: float
    allowance: float
    scales_variance: bool = True
    exact: bool = False
    arms: tuple[ArmLeverage, ...] = ()
    cap_count: float | None = None
    row_factor_count: float = math.nan
    total_variance: float = math.nan
    cluster_multiplier: float | None = None
    cluster_df: float | None = None
    draw_leverage_count: float = math.inf

    def _arms(self) -> tuple[ArmLeverage, ...]:
        """:attr:`arms`, or one arm of unit weights at ``factor_count``."""
        return self.arms or (ArmLeverage.unit(self.factor_count),)

    @property
    def shares(self) -> tuple[float, ...]:
        """Each arm's share ``gamma_a^2 R_a / sum gamma^2 R`` of the residual variance.

        One arm takes the whole share. Where the residual parts are not all read, or sum to 0,
        the arm with the largest factor takes it, which is the larger multiplier.
        """
        arms = self._arms()
        if len(arms) > 1 and self.shares_read:
            parts = np.array([arm.gradient**2 * arm.residual for arm in arms], dtype=float)
            return tuple(float(part / np.sum(parts)) for part in parts)
        largest = int(np.argmax([arm.factor(self.allowance) for arm in arms]))
        return tuple(1.0 if index == largest else 0.0 for index in range(len(arms)))

    @property
    def shares_read(self) -> bool:
        """Whether :attr:`shares` read the arms' residual parts: ``True`` on one arm, and on a
        contrast whose parts are all read and sum above 0. ``False`` where the shares fell back
        to the largest-factor arm."""
        arms = self._arms()
        if len(arms) <= 1:
            return True
        parts = np.array([arm.gradient**2 * arm.residual for arm in arms], dtype=float)
        return bool(np.all(np.isfinite(parts)) and float(np.sum(parts)) > 0.0)

    @property
    def concentrated(self) -> bool:
        """Whether an arm of a derived record is below the count floor.

        One row or one cluster then holds more than half of the arm's variance share, and the
        estimate is labelled. On independent rows the arm's factor and the degrees of freedom are
        held there. On a clustered fit both are continuous through the floor.
        """
        return self.exact and any(arm.concentrated for arm in self._arms())

    @property
    def leverage_count(self) -> float:
        """The smallest leverage count of an arm in any draw. The estimate is labelled under 2."""
        return min(self.draw_leverage_count, *(arm.leverage_count for arm in self._arms()))

    @property
    def multiplier(self) -> float:
        """The variance factor.

        First-order: ``1 + (2 + allowance) / factor_count``, the count floored at 1.01. With
        :attr:`exact`: ``1 + sum_a s_a (m_a - 1)``, with ``m_a`` each arm's
        :meth:`ArmLeverage.factor` and ``s_a`` its :attr:`shares`. On a clustered fit it is
        :attr:`cluster_multiplier`.
        """
        if self.cluster_multiplier is not None:
            return self.cluster_multiplier
        if not self.exact:
            return 1.0 + (2.0 + self.allowance) / max(self.factor_count, LEVERAGE_FACTOR_COUNT_MIN)
        arms = self._arms()
        return 1.0 + sum(
            share * (arm.factor(self.allowance) - 1.0)
            for share, arm in zip(self.shares, arms, strict=True)
        )

    @property
    def df(self) -> float:
        """The cap on the estimate's degrees of freedom, floored at 1.

        ``label_count - 1``; with :attr:`cap_count`, the smaller of that and ``cap_count - 1``;
        1 on a :attr:`concentrated` record. On a clustered fit, the smaller of
        ``label_count - 1`` and :attr:`cluster_df`.
        """
        if self.cluster_df is not None:
            return max(min(self.label_count - 1.0, self.cluster_df), LEVERAGE_DF_MIN)
        if self.concentrated:
            return LEVERAGE_DF_MIN
        count = self.label_count
        if self.exact and self.cap_count is not None:
            count = min(count, self.cap_count)
        return max(count - 1.0, LEVERAGE_DF_MIN)

    @property
    def reference_floor(self) -> float:
        """The smallest df an interval on the unclustered scales reads under this record.

        5 on independent rows. 1 on a fit whose clusters hold one row each, which reads those
        scales with the clustered correction, so that its interval does not move when a second
        row joins a cluster.
        """
        return 5.0 if self.cluster_df is None else LEVERAGE_DF_MIN


@dataclass(frozen=True)
class _PolicyInterval:
    """Variance on the current scale, before the several-decision check."""

    bound: float
    decisions: int
    largest: float
    reason: str = ""
    grouped: bool = False
    net: bool = False
    on_stamp: float | None = None
    missing: bool = False
    fold: (
        tuple[
            PolicyRecord,
            PolicyRecord,
            tuple[float, float],
            _RatioComponent | None,
            _Grouped | None,
            tuple[FloatArray, FloatArray] | None,
        ]
        | None
    ) = None

    @classmethod
    def pooled(
        cls, parts: Sequence[ParameterEstimate], alpha: float, variance: float
    ) -> _PolicyInterval | None:
        """Pool validation rows before checking cuts, retaining each fold's gradient."""
        from ._hidden import fold_record, observed_variance

        folds = [p._contrast.fold for p in parts if p._contrast and p._contrast.fold]
        if not folds:
            return cls.mixture(parts, [1.0 / len(parts)] * len(parts))
        assert len(folds) == len(parts)
        arm = fold_record([a for a, *_ in folds])
        natural = fold_record([b for _, b, *_ in folds])
        assert arm is not None and natural is not None
        gradients = np.vstack([np.tile(s, (len(a.population.rows), 1)) for a, _, s, *_ in folds])
        fraction = parts[0].scale == "fraction"
        payloads = [g for *_, g, _ in folds if g is not None]
        local = [pair for *_, pair in folds if pair is not None]
        iid = None
        if not payloads and len(local) == len(folds):
            iid = (np.concatenate([x for x, _ in local]), np.concatenate([y for _, y in local]))
        ratio = tuple(r for *_, r, _, _ in folds if r is not None)
        if not payloads and iid is None and not fraction and natural.tilt is None:
            ratio = ()
        assert not ratio or len(ratio) == len(folds)
        grouped = None
        if payloads:
            assert len(payloads) == len(folds)
            ids = np.concatenate([g[0] for g in payloads])
            curves = [c for _, c in payloads if c is not None]
            grouped = (
                ids,
                (np.concatenate([c[0] for c in curves]), np.concatenate([c[1] for c in curves]))
                if curves
                else None,
            )
        bound = observed_variance(
            arm,
            natural,
            alpha,
            (gradients[:, 0], gradients[:, 1]),
            ratio=ratio or None,
            grouped=grouped,
            fraction=fraction,
            iid=iid,
        )
        return cls(bound, 1, variance, grouped=grouped is not None, missing=True)

    @classmethod
    def mixture(
        cls, parts: Sequence[ParameterEstimate], weights: Sequence[float]
    ) -> _PolicyInterval | None:
        """Independent strata contribute variance with squared weights."""
        if not any(p._contrast for p in parts):
            return None
        bound = sum(w * w * p._hidden for w, p in zip(weights, parts, strict=True))
        grouped = any(p._contrast and p._contrast.grouped for p in parts)
        return cls(
            bound,
            1,
            max(p.variance for p in parts),
            grouped=grouped,
            net=grouped,
            missing=all(p._contrast.missing for p in parts if p._contrast),
        )

    def mapped(self, slope: float) -> _PolicyInterval:
        return replace(
            self,
            bound=self.bound * slope**2,
            largest=self.largest * slope**2,
            on_stamp=None if self.on_stamp is None else self.on_stamp * slope**2,
        )


class _EventHit(NamedTuple):
    """A projection cell and the endpoint of its regression at one visit."""

    plan: str
    cause: str | None
    horizon: int
    visit: int
    unresolved: bool
    all_events: bool

    def sentence(self) -> str:
        cause = "" if self.cause is None else f" of cause {self.cause!r}"
        where = f"Plan {self.plan!r}, horizon {self.horizon}, visit {self.visit}"
        # At an incremental visit every treatment follows the plan, so one wording fits
        # SDR and IPSI.
        who = "with positive weight, still observed and following the plan"
        if self.all_events:
            # An earlier target of one carries a later certainty back. It counts no events there.
            had = "had" if self.visit == self.horizon else "was predicted to have"
            fact = f"{where}: everyone {who}, {had} the event{cause}."
        else:
            fact = f"{where} had no events{cause} among people {who}."
        if self.unresolved:
            fact += " Could not determine which rows this coefficient reads."
        return (
            fact + " The standard error can miss variation at that visit. Read the estimate only."
        )


def _event_union(parts: Sequence[ParameterEstimate]) -> tuple[_EventHit, ...]:
    """Keep selection order, including uncertainty from any split."""
    found: dict[tuple[str, str | None, int, int], _EventHit] = {}
    for part in parts:
        for hit in part._event_hits:
            key = (hit.plan, hit.cause, hit.horizon, hit.visit)
            if key not in found or hit.unresolved:
                found[key] = hit
    return tuple(found.values())


@dataclass(frozen=True)
class ParameterEstimate:
    """A point estimate with everything needed to do inference on it.

    Parameters
    ----------
    name : str
        Stable alias of the estimand.
    psi : float
        The estimate, on the outcome's original scale.
    influence_curve : ndarray
        Per-observation influence curve on the *inference* scale -- the original
        outcome scale for levels and differences, the log scale for ratios.
    variance : float
        Variance on the inference scale.
    n : int
        Number of observations behind the estimate.
    n_clusters : int
        Independent clusters behind it, which is what the variance divides by.
    scale : {"level", "difference", "ratio", "fraction"}
        Scale the estimate is reported on, which decides how the interval is built.
    alpha : float
        Significance level of :attr:`ci`.
    log_psi : float or None
        Present for ratios only: the estimate on the log scale.
    bootstrap : BootstrapSummary or None
        Bootstrap summary, when ``n_bootstrap > 0`` was requested.
    covariance_rule : str
        One of :data:`CovarianceRule`: how joint covariance and delta-method contrasts are
        computed from the influence curve. ``"centered"`` uses the sample covariance at the
        observation or cluster unit. ``"fold_evaluated"`` is the rule of a fold-evaluated
        (cross-validated) estimate: :attr:`variance` is the cross-validated variance and the
        covariance is the matrix it is the diagonal of
        (:func:`~cleverly.inference.cluster.fold_evaluated_covariance`), reading
        :attr:`partition` where the fit is clustered or the curve is fold-centred.
        ``"second_moment"`` uses the raw second moment that the stacked cross-fitted
        natural-course mean reports as its variance. ``"policy_weighted"`` is the rule of a
        longitudinal fit with ``variance="policy_weighted"``: the variance is the larger of
        the centred curve variance and the policy-weighted one that :attr:`policy` holds,
        and a joint covariance matrix is not defined. ``"switched"`` is the rule of a
        continuous-time survival fit with ``variance="switched"``: :attr:`variance` is the
        centred curve variance, raised to the predictable variation that :attr:`switched`
        records when the curve is sparse, and a contrast reads the fit's covariance through
        the result's own methods.
    inference : str
        Whether the package supplies inference for this estimate. One of
        :data:`InferenceStatus`. The
        :doc:`inference reference </technical-reference/inference>` lists each status
        and its reason.
        ``"influence_curve"`` is the ordinary case, and :attr:`std_error`, :attr:`ci`
        and :attr:`pvalue` answer. A status whose record shows its interval answers the
        same three accessors. Read the cautions below the table. At any
        other status those three accessors raise with the status's reason, and
        :attr:`plugin_std_error` and :attr:`plugin_interval` report the retained
        diagnostic.
    transform : Transform or None
        A monotone map that the interval and the test are computed on, set by
        ``contrast(..., transform=)``. ``None`` for every estimate a fit reports.
    reference_df : float or None
        Degrees of freedom of the Student t reference of :attr:`ci`, :attr:`pvalue` and
        :attr:`plugin_interval`, or ``None`` for the normal reference. A clustered fit
        with fewer than 40 clusters with positive weight mass sets it to the cluster
        count minus 2, per estimate. A clustered fold-evaluated estimate takes the cluster
        count minus the number of validation folds, at every cluster count. A replicate
        fit sets it to the estimate's design df at every df, which the bootstrap makes
        fractional.
    bounds : tuple of float or None
        The open interval the parameter lies in, when the fit knows it: ``(0, 1)`` for a mean
        of a binary outcome and ``(-1, 1)`` for a difference of two such means. A
        simultaneous band with ``band_scale="logit"`` is built on the logit of the
        estimate's position in this range. ``None`` for every other parameter, including any
        parameter of a continuous outcome.
    rule_widened : bool
        Whether :attr:`ci` and :attr:`pvalue` add the remaining score to the half-width.
        ``True`` for an estimate of a fit under a declared stopping rule
        (``stopping="scaled_var"`` or ``"sample_size"``), and for every estimate derived
        from one. Such a fit stops adjusting before the score equation is solved, so the
        mean of the influence curve, :attr:`score`, is left in the error. The interval is
        then ``inference_value +/- (critical * std_error + |score|)`` on the inference
        scale, which keeps its level whatever the residual's dependence on the error.
        :attr:`plugin_interval` is widened with it. The plain Wald interval of such an
        estimate is ``dataclasses.replace(estimate, rule_widened=False).ci``.
    outcome_family : {"binomial", "gaussian"} or None
        The family of the outcome the estimate is a functional of, when its builder records
        it: ``"binomial"`` for a binary outcome and ``"gaussian"`` for a continuous one.
        ``None`` when the builder does not record it. A contrast keeps the family its inputs
        share. It decides :attr:`effective_df`, and on an unclustered estimate of a
        ``"gaussian"`` outcome, or one with :attr:`skew_interval`, :attr:`ci` is the
        skew-widened t interval (:func:`~cleverly.inference.skew_widened_ci`).
    components : tuple of ParameterEstimate or None
        The two unscaled risks ``(minuend, subtrahend)`` of one fit, or ``None`` when the
        builder records no pair. For a spacing ``d`` (ordinarily 1),
        ``psi = d * (first.psi - second.psi)`` and ``IC = d * (IC_first - IC_second)``.
        A longitudinal contrast keeps each copy's own sparse-history label, including on
        replay. An eligible difference uses its own skew-widened t for shared rows or
        correlation above 0.3, except when the policies agree throughout. Otherwise
        correlated MOVER combines the means'
        logit-scale intervals (:func:`~cleverly.inference.mover_ci`), with the correlation
        implied by the three variances (:func:`~cleverly.inference.implied_correlation`).
        The correlation uses all three variances in risk units.
        With several treatment decisions and no constant level, the difference adds variance for
        hidden outcomes only when it raises the reported standard error by a factor above
        1.3. A qualifying pair with a constant level takes the full amount. A raised
        multi-decision interval reports this addition. With one decision the variance
        enters without a flag, including for a held treatment or separable effects.
    range_interval : bool
        Whether a ``"level"`` estimate with finite :attr:`bounds` other than ``(0, 1)`` forms
        its interval and test on the logit of its position in that range, as a mean of a
        binary outcome does. The curve and :attr:`std_error` stay on the reported scale.
        ``True`` for a restricted mean of a continuous-time survival fit, whose range is
        ``(0, tau)``; ``False`` for every other estimate.
    switched : SwitchedVariance or None
        Under the ``"switched"`` rule, both variances of the estimate and the relative
        standard deviation of its curve's variance
        (:class:`~cleverly.inference.switched.SwitchedVariance`). ``None`` under every other
        rule.

    policy : PolicyVariance or None
        Under the ``"policy_weighted"`` rule, both variances of the estimate, its gradient
        over the fit's levels and the fit's shared policy-weighted covariance
        (:class:`~cleverly.inference.policy.PolicyVariance`). ``None`` under every other
        rule.
    node : NodeVariance or None
        On a longitudinal estimate whose recursion read a node regression as a constant 0
        or 1, inside the reach of the boundary-node supplement, the curve's variance and the
        node supplement with the fit's shared per-unit loadings
        (:class:`~cleverly.inference.node_variance.NodeVariance`). :attr:`variance` is then
        their sum, and the interval and test read it. ``None`` on every other estimate.
    folds : FoldTransfer or None
        On an estimate of a cross-fitted learned rule, the curve's variance and what each
        fold's report moves by when another fold leaves the learning of its rule
        (:class:`~cleverly.inference.fold_covariance.FoldTransfer`). :attr:`variance` is then
        the curve's plus the estimated covariance between folds, when that is positive, and
        the interval and test read the sum. ``None`` on every other estimate.
    jackknife : JackknifeVariance or None
        On an estimate of a fit with ``cluster_variance="jackknife"``, the delete-one-cluster
        jackknife record: the fit's shared covariance of its reported estimates, this
        estimate's gradient over them, its influence-curve variance and the clusters whose
        refit failed (:class:`~cleverly.inference.cluster_jackknife.JackknifeVariance`).
        :attr:`variance` is then the jackknife variance, plus the boundary-node supplement
        when :attr:`node` is set, and the interval and test read it on the curve's own scale
        and reference. ``None`` on every other estimate.
    replicate : ReplicateVariance or None
        On an estimate of a fit with ``replicates=``, the replicate-weight record: the fit's
        design, the route (``"linearized"`` or ``"refit"``), the estimate's design df, its
        cluster-robust curve variance as a diagnostic, and under ``"refit"`` the fit's
        refitted covariance, this estimate's gradient over it and the replicates whose refit
        failed (:class:`~cleverly.inference.replicate.ReplicateVariance`). :attr:`variance`
        is then the replicate variance, plus the boundary-node supplement when :attr:`node`
        is set, and :attr:`reference_df` is the design df. ``None`` on every other estimate.
    floor_family : str or None
        The few-cluster floor family of the fit that reported the estimate
        (:data:`~cleverly._inference_status.CLUSTER_INTERVAL_FLOORS`), or of the inputs of a
        derived estimate. ``None`` outside every family.
    effective_clusters : float or None
        The effective number of clusters the estimate's status compared with its floor
        (:func:`~cleverly.inference.cluster.effective_clusters`), the conservative reading over
        the baseline strata of a stratified fit; the floor reads ``floor(K + 0.5)``. ``None``
        for an unclustered fit.
    estimand_floor : int or None
        The estimate's own interval floor
        (:func:`~cleverly._inference_status.estimand_interval_floor`); ``None`` for a family's
        measured contrast, which reads the family floor, and outside every family.
    floor_reason : str or None
        Why no study sets a floor for the estimate below 40 clusters, one of
        :data:`~cleverly._inference_status.UNMEASURED_REASONS`; ``None`` for a measured estimate.
    sampled_clusters : SampledClusters or None
        The clusters that could have shown a kind of cluster to the estimate
        (:func:`~cleverly.inference.cluster.sampled_clusters`), which the summary's note on the
        population of clusters reads. No status, reference or interval reads it. ``None`` for an
        unclustered or replicate fit, and when the estimate's arms are not known.
    curve_t_reference : bool
        Whether an unclustered estimate with no :attr:`reference_df` reads a Student t at
        ``max(small_sample_df, 5)`` on the scale it already uses (range-logit, identity, log
        or a transform). The interval stays symmetric on that scale, so the test is the Wald
        test with that reference and :attr:`interval_scale` keeps its name. A difference of
        two means that would read the MOVER interval reads the identity t instead, as a
        stored difference does. A continuous-time survival risk and difference declare it only
        while ``cleverly.survival.result.CURVE_T_RISKS`` is on; it is off, because the t did not
        ship.
    skew_interval : bool
        Whether an unclustered estimate takes the skew-widened t interval whatever its
        :attr:`outcome_family`, as an estimate of a continuous outcome does. A dose-response
        pair and a ratio of policies sharing rows declare it. A clustered estimate, one with a
        :attr:`reference_df` or a :attr:`curve_t_reference`, and one that takes the range-logit
        or MOVER interval ignore it and keep their own rule.
    leverage : LeverageCorrection or None
        The small-sample leverage correction of an inverse-propensity arm estimate
        (:func:`apply_leverage`), or ``None``. With it :attr:`variance` already carries
        :attr:`LeverageCorrection.multiplier` (unless the record keeps the variance, on a refit
        route), and the estimate's degrees of freedom are capped at
        :attr:`LeverageCorrection.df`. An unclustered estimate reads a Student t at
        ``max(min(small_sample_df, df), 5)`` when it declares :attr:`curve_t_reference` and at
        ``max(df, 5)`` otherwise (``df`` alone on a fit with one row in each cluster), on the scale
        it already uses: range-logit, identity, log, a transform, the skew-widened t (whose df is
        ``max(min(small_sample_df, df), 5)``) and MOVER, whose two means each read that t at their
        own small-sample df and the difference's multiplier. A clustered estimate reads the t at
        ``min(reference_df, df)``, or at ``df`` without a :attr:`reference_df`, and
        :attr:`reference_df` itself keeps the cluster reference.
    propensity_calibration : PropensityCalibration or None
        On an estimate whose curve reads the calibrated variance propensity, how far that moved
        its plug-in variance (:class:`PropensityCalibration`); ``None`` otherwise. A stratum
        estimate records its own shift. A fit with ``repeats`` above 1 records the median shift
        and the largest weight ratio of its draws, and a two-phase fit the shift of its second
        pass's curve, before the phase-one augmentation.
    partition : FoldPartition or None
        The validation partition the ``"fold_evaluated"`` rule reads on a clustered fit or
        under the fold-centred form; ``None`` otherwise. One record is shared by a fit's
        estimates.
    positive_count : int or None, default=None
        Number of rows with positive observation weight. None counts every row.
    centring : ndarray or None
        On a clustered estimate, the ``(n,)`` centring mass its cluster-robust variance reads
        (:func:`~cleverly.inference.influence_variance`): the weights, or the treated weights
        of an ATT, times the stratum indicator for a stratum estimate. ``None`` reads one per
        row, unless :attr:`cluster_terms` is set.
    cluster_terms : ClusterTerms or None
        The per-cluster terms (:class:`~cleverly.inference.cluster.ClusterTerms`) of a clustered
        estimate whose curve and one mass do not give them, on the scale of
        :attr:`influence_curve`: one derived from estimates with different centring masses,
        which combines its inputs' terms by the gradient, or a fold-evaluated one, whose terms
        centre inside its validation folds. The variance, the joint covariance and a band read
        them in place of the curve and :attr:`centring`. ``None`` on every other estimate.
    score_offset : float
        The sample mean the curve carries by construction rather than through an unsolved
        equation; :attr:`score` subtracts it. Zero except for a continuous dose's working-model
        coefficients, whose curve reads the initial residual while the fluctuation solved its
        score at the targeted one (:func:`msm_coefficients`). The ``"centered"`` rule, the only
        one those coefficients use, takes the mean off the variance either way.
    regret : RegretAllowance or None
        On an estimate that reads the value of the optimal rule, what :attr:`ci`,
        :attr:`plugin_interval` and a simultaneous band add at each end, on the reported scale,
        for the estimated regret of the learned rules
        (:class:`~cleverly.inference.RegretAllowance`). The ends move on the reported scale and
        stay inside :attr:`bounds`, and :attr:`pvalue` inverts the moved interval.
        :attr:`psi` and :attr:`std_error` do not read it. ``None`` on every other estimate, and
        on a fit that gives no estimate of the regret.

    deciding : tuple of DecidingCombination
        On a coefficient of a projection, or a function of some, the working variance that each
        row or cluster holds of it, one record a split
        (:class:`~cleverly.inference._projection_leverage.DecidingCombination`). Its curve then
        carries the leverage correction. Empty on every other estimate.
    deciding_df : float or None
        On an unclustered estimate that fewer than 40 rows decide, the degrees of freedom they
        give. The interval and the test read a t at the smaller of this and what they read
        without it. A clustered estimate holds the same rule in :attr:`reference_df`.
    design_df : float or None
        On a clustered estimate with a :attr:`deciding` record, the degrees of freedom that the
        counts of the fit give, before the clusters that decide it lower them. A joint test
        reads it. ``None`` when no few-cluster rule applies.
    design_status : str or None
        On an estimate that too few units decide, the :attr:`inference` it had before that rule
        withheld it. A contrast that more units decide reads it. On an estimate of
        ``"unseen_history_plugin"``, the status before that rule, which a refit's variance reads.
        ``None`` on every other estimate.
    first_order_curve : ndarray or None
        Uncorrected coefficient curve for the cumulative bound diagnostic.
    omission_centring : ndarray or None
        Observation masses for its cluster sums. None uses unit masses.
    omitted_curve : ndarray or None
        On an estimate of a longitudinal fit whose cumulative bound clips a row that the
        estimate reads, what the bound leaves out of :attr:`first_order_curve` for a
        coefficient or :attr:`influence_curve` for a plan. The
        curve at the raw weights with the same residuals is the sum of the two. A derived
        estimate combines the omitted curves of its inputs as it combines their curves.
        ``None`` on every other estimate.
    bound_ratio : float or None
        The estimate's own :func:`omitted_ratio`: its standard error, over the error that the
        same residuals give at the raw weights. It is 1 when the cumulative bound clips no row
        that the estimate reads, and 0 for a nonfinite restoration, including a scored raw zero.
        An estimate below :data:`BOUND_RATIO_CUT` whose :attr:`omission_reach` is
        at least :data:`REACH_CUT` or cannot be computed takes the
        ``"truncated_cumulative_plugin"`` status. Any
        other can still take that status, from a named input or, for plans alone, a few large
        weights under ``g_bounds="auto"``. A fit with ``repeats`` above 1 holds the ratio and
        the reach of one draw (:func:`deciding_draw`). ``None`` where the rule does not run.
    omission_error : float or None
        The size of the error that the cumulative bound could hide in the estimate, on the
        scale of :attr:`influence_curve`: the clipped mass of the population at each node times
        the size of the residuals there and later. ``inf`` where the fit gives no such reading.
        A derived estimate adds those of its inputs with the absolute slopes, and a fit with
        ``repeats`` above 1 holds the largest of its draws. ``None`` where the rule does not
        run.
    omission_reach : float or None
        :attr:`omission_error` in standard errors of the estimate (:func:`omission_reach`). It
        is 0 when the bound clips no row at risk under a plan that the estimate reads, whether
        or not the row followed it. Where reach cannot be computed, the ratio alone decides.
        ``None`` where the rule does not run.
    unseen : UnseenShift or None
        How far an error of the outcome model in treatment histories that no unit has can move the
        estimate (:mod:`cleverly.inference.unseen_history`). ``None`` when no policy of the fit
        uses such a history, and on the median of a repeated fit, whose draws carry it.

    Attributes
    ----------
    variance_source : str
    stamped_df : float or None
    small_sample_df : float or None
        The :func:`satterthwaite_df` of :attr:`influence_curve` over the rows where it is not
        0, centred there under the ``"centered"`` covariance rule and the fold-centred form,
        uncentred under the ``"second_moment"`` and ``"fold_evaluated"`` rules. Computed when
        the estimate is built, so :func:`dataclasses.replace` recomputes it. ``None`` for a
        clustered estimate, whose reference is :attr:`reference_df`, and when :attr:`variance`
        is not positive and finite.
    acceleration : float or None
        The :func:`curve_acceleration` of :attr:`influence_curve` over the same rows and with
        the same centring as :attr:`small_sample_df`, and ``None`` in the same cases. Computed
        when the estimate is built. The skew-widened interval reads it.
    effective_df : float or None
    interval_scale : str
    std_error : float
    plugin_std_error : float
    inference_value : float
    reported_slope : float
    ci : tuple of float
    plugin_interval : tuple of float
    pvalue : float
    supplies_inference : bool
    residual_margin : float

    See Also
    --------
    cleverly.estimators.TMLEResult : The mapping these are read out of.
    cleverly.inference.influence_variance : The variance an estimate is given.
    cleverly.inference.simultaneous_bands : Joint bands over several of these.
    cleverly.inference.WaldTest : What :meth:`wald_test` returns at a declared null.

    Examples
    --------
    Read an estimate from a fitted result:

    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import ATE, CausalStudy, PointTreatment
    >>> from cleverly.datasets import make_linear_ate
    >>> frame, _ = make_linear_ate(n=80, seed=1)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=PointTreatment(
    ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
    ...     ),
    ... )
    >>> result = study.identify(ATE()).estimate(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ...     random_state=0,
    ... )
    >>> estimate = result["ate"]
    >>> estimate.name, estimate.n
    ('ate', 80)
    >>> estimate.ci[0] < estimate.ci[1]
    True
    >>> estimate.interval_scale
    'skew_t'

    The small-sample reference applies a Student t only where the builder records a
    continuous outcome:

    >>> import numpy as np
    >>> from cleverly.inference import make_estimate
    >>> curve = np.array([3.0, -1.0, -1.0, -1.0])
    >>> make_estimate("ey1", 0.5, curve, n=4, rule_widened=False).effective_df is None
    True
    >>> make_estimate(
    ...     "ey1", 0.5, curve, n=4, rule_widened=False, outcome_family="gaussian"
    ... ).effective_df
    6.0

    Test the estimate against a declared null value:

    >>> test = estimate.wald_test(null=1.0)
    >>> test.null, test.pvalue < 1.0
    (1.0, True)
    """

    name: str
    psi: float
    influence_curve: FloatArray
    variance: float
    n: int
    n_clusters: int
    scale: Scale = "difference"
    alpha: float = 0.05
    log_psi: float | None = None
    bootstrap: BootstrapSummary | None = None
    covariance_rule: CovarianceRule = "centered"
    inference: InferenceStatus = "influence_curve"
    transform: Transform | None = None
    reference_df: float | None = None
    support: Support = field(default=UNCLASSIFIED, repr=False)
    bounds: tuple[float, float] | None = None
    policy: PolicyVariance | None = None
    node: NodeVariance | None = None
    folds: FoldTransfer | None = field(default=None, compare=False, repr=False)
    jackknife: JackknifeVariance | None = None
    replicate: ReplicateVariance | None = None
    rule_widened: bool = False
    outcome_family: OutcomeFamily | None = None
    components: tuple[ParameterEstimate, ParameterEstimate] | None = field(
        default=None, compare=False, repr=False
    )
    cautions: tuple[Caution, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    assumptions: tuple[str, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    _readings: tuple[annotations_for._Reading, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    _adaptive: AdaptiveRecord | None = field(default=None, compare=False, repr=False, kw_only=True)
    _adaptive_pair: tuple[AdaptiveRecord, AdaptiveRecord] | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )
    _adaptive_checked: bool = field(init=False, default=False, compare=False, repr=False)
    # A pooled level can have neither a split contrast nor a variance addition.
    _pooled: bool = field(default=False, compare=False, repr=False, kw_only=True)
    _split_implicit: bool = field(default=False, compare=False, repr=False, kw_only=True)
    _split_adaptive: bool = field(default=False, compare=False, repr=False, kw_only=True)
    _split_base: float | None = field(default=None, compare=False, repr=False, kw_only=True)
    _mar: _Mar | None = field(default=None, compare=False, repr=False, kw_only=True)
    _before_mar: float = field(init=False, default=0.0, repr=False)
    _record: PolicyRecord | None = field(default=None, compare=False, repr=False, kw_only=True)
    _before_level: ParameterEstimate | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )
    # The diagnostic keeps the original critical value even after inferential df go.
    _event_df: float | None = field(default=None, repr=False, compare=False, kw_only=True)
    _event_hits: tuple[_EventHit, ...] = field(default=(), repr=False, compare=False, kw_only=True)
    _level_hits: tuple[str, ...] = field(default=(), repr=False, kw_only=True)
    _ratio_pair: tuple[ParameterEstimate, ParameterEstimate, str] | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )
    _level_source: ParameterEstimate | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )
    # Draws and retargets start uncorrected. Only apply_leverage records a correction.
    _level_leverage: LeverageCorrection | None = field(
        default=None, compare=False, repr=False, kw_only=True
    )
    _level_prefix: bytes = field(default=b"", compare=False, repr=False, kw_only=True)
    _level_loss: InferenceStatus | None = field(default=None, repr=False, kw_only=True)
    _level_records: tuple[PolicyRecord | AdaptiveRecord | None, ...] = field(
        default=(), compare=False, repr=False, kw_only=True
    )
    _fold_diagnostic: bool = field(default=False, repr=False, kw_only=True)
    _split_added: bool | None = field(default=None, repr=False, kw_only=True)
    _split_policy_added: bool = field(default=False, compare=False, repr=False, kw_only=True)
    _contrast: _PolicyInterval | None = field(default=None, repr=False, kw_only=True)
    _added: float = field(init=False, default=0.0, repr=False)
    _hidden: float = field(init=False, default=0.0, repr=False)
    _inherited_flag: str = field(default="", kw_only=True, repr=False)
    _missing_drop: bool = field(
        metadata={"interval_annotation": True},
        default=False,
        compare=False,
        repr=False,
        kw_only=True,
    )
    range_interval: bool = False
    switched: SwitchedVariance | None = None
    floor_family: str | None = None
    effective_clusters: float | None = None
    estimand_floor: int | None = None
    floor_reason: str | None = None
    sampled_clusters: SampledClusters | None = None
    curve_t_reference: bool = False
    skew_interval: bool = False
    # Whether the estimate comes from two distinct static arms with a binary outcome and no
    # declared clusters. The final curve and variance determine any widening.
    _static_rr: bool = field(default=False, repr=False, kw_only=True)
    leverage: LeverageCorrection | None = None
    propensity_calibration: PropensityCalibration | None = None
    partition: FoldPartition | None = field(default=None, compare=False, repr=False)
    positive_count: int | None = field(default=None, repr=False)
    centring: FloatArray | None = field(default=None, compare=False, repr=False)
    cluster_terms: ClusterTerms | None = field(default=None, compare=False, repr=False)
    score_offset: float = 0.0
    regret: RegretAllowance | None = None
    deciding: tuple[DecidingCombination, ...] = field(default=(), compare=False, repr=False)
    deciding_df: float | None = None
    design_df: float | None = None
    design_status: InferenceStatus | None = None
    first_order_curve: FloatArray | None = field(default=None, compare=False, repr=False)
    omission_centring: FloatArray | None = field(default=None, compare=False, repr=False)
    omitted_curve: FloatArray | None = field(default=None, compare=False, repr=False)
    bound_ratio: float | None = None
    omission_error: float | None = None
    omission_reach: float | None = None
    unseen: UnseenShift | None = field(default=None, compare=False, repr=False)
    small_sample_df: float | None = field(init=False, compare=False, repr=False)
    acceleration: float | None = field(init=False, compare=False, repr=False)
    # Signed contributions to a derived incidence within one complete fold draw.
    _incidence: tuple[Leaf, ...] = field(default=(), kw_only=True, compare=False, repr=False)
    # A hint for forest labels when a custom function has no declared scale. A saved estimate
    # records it only when it is set. It has no effect on inference.
    _unspecified_contrast: bool = field(default=False, kw_only=True, compare=False, repr=False)
    #: Positive spacing: the difference is this many times ``components[0] - components[1]``.
    _unit: float = field(default=1.0, kw_only=True, repr=False)
    #: The default variance of the difference before the multiplication by ``_unit``, used while
    #: it agrees with the current variance in risk units.
    _unit_variance: float | None = field(default=None, kw_only=True, compare=False, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        """Omit empty incidence records and the unset plot hint."""
        state = vars(self).copy()
        if not self._incidence:
            state.pop("_incidence", None)
        if not self._unspecified_contrast:
            state.pop("_unspecified_contrast", None)
        return state

    @property
    def variance_source(self) -> VarianceSource:
        """Which variance :attr:`variance` is.

        ``"policy_weighted"`` only under ``variance="policy_weighted"``, when that variance
        is usable and larger than the influence-curve variance. ``"predictable_variation"``
        only under ``variance="switched"``, when the curve is sparse and its predictable
        variation is usable and larger than its centred variance. ``"boundary_node"`` when the
        estimate carries the boundary-node supplement (:attr:`node`). ``"jackknife"`` when it
        carries a jackknife record (:attr:`jackknife`), with or without the supplement.
        ``"fold_covariance"`` when it carries the covariance between folds of a learned rule
        (:attr:`folds`), also where that adds 0.
        ``"replicate"`` when it carries a replicate record (:attr:`replicate`), first of all.
        ``"split_hidden_variance"`` when any split added variance for unseen outcomes,
        even if the median stayed the same.
        ``"hidden_variance"`` takes precedence when a contrast adds variance for outcomes
        that its observed policy followers may have missed.
        ``"influence_curve"`` otherwise.
        """
        if self._split_added:
            return "split_hidden_variance"
        if self._added and self.supplies_inference:
            return "hidden_variance"
        if self.replicate is not None:
            return "replicate"
        if self.jackknife is not None:
            return "jackknife"
        if self.node is not None:
            return "boundary_node"
        if self.folds is not None:
            return "fold_covariance"
        if self.policy is not None:
            return self.policy.source
        return "influence_curve" if self.switched is None else self.switched.source

    @property
    def stamped_df(self) -> float | None:
        """The df of the t reference its fit gave it: :attr:`reference_df` or :attr:`deciding_df`.

        ``None`` for an estimate whose reference is the normal one or its curve's own.
        """
        return self.deciding_df if self.reference_df is None else self.reference_df

    @property
    def _flag(self) -> str:
        if not self.supplies_inference:
            return ""
        if self._inherited_flag == _DROPPED_REASON:
            return ""
        if self._inherited_flag:
            return self._inherited_flag
        return _HIDDEN_REASON if self._added and self._several_decisions else ""

    @property
    def _several_decisions(self) -> bool:
        if self._contrast is not None and self.skew_interval:
            return self._contrast.decisions > 1
        if self.components is None:
            return False
        record = self.components[0]._record
        return record is not None and record.decisions > 1

    @property
    def _split_variance(self) -> float:
        """Include only the addition taken by this split."""
        return self.variance + self._added if self._added else self.variance

    @property
    def _checked_difference(self) -> bool:
        return self.supplies_inference and (
            self._adaptive_checked
            or (
                self._difference_arms() is not None
                and self._mover_arms() is None
                and self._takes_skew()
            )
        )

    @property
    def _hidden_factor(self) -> float:
        if not self._hidden or not self._several_decisions:
            return 1.0
        return math.sqrt(1.0 + self._hidden / self.variance) if self.variance > 0 else math.inf

    @property
    def _restored(self) -> bool:
        return self._level_loss is not None and self.supplies_inference

    @property
    def _derived_inference(self) -> InferenceStatus:
        """A restored difference's bound covers only the original subtraction."""
        if self._level_loss is not None and self.supplies_inference:
            return self._level_loss
        return self.inference

    def _private_arms(self) -> tuple[ParameterEstimate, ParameterEstimate] | None:
        if self.components is None or not self._restored:
            return self.components
        a, b = self.components
        return a._before_level or a, b._before_level or b

    def __post_init__(self) -> None:
        self._legacy_interval()
        object.__setattr__(self, "_before_mar", self._added)
        if self._mar is not None and self.supplies_inference:
            existing = 0.0 if self.node is None else self.node.node_variance
            object.__setattr__(self, "_added", max(self._added, self._mar.gross - existing))
        if not annotations_for.REFIT.get():
            # Limits are measured against the error of the interval shown.
            self._annotate_interval()

    @property
    def _policy_added(self) -> bool:
        """Whether rows shared by two policies raised the variance.

        The allowance for missing outcomes also raises it. That allowance is the remedy and
        can be small in a sound fit, so it is no caution by itself.
        """
        return bool(self._before_mar) and not (
            self._contrast is not None and self._contrast.missing
        )

    def _pre_mar_std_error(self) -> float:
        """Standard error for overlap assessment before the missing-outcome supplement."""
        return _root(self.variance + self._before_mar)

    def _legacy_interval(self) -> None:
        # replace() passes the displayed support back. Rebuild from the ordinary
        # record even when the new components or status remove the flag.
        if self.support is not None:
            object.__setattr__(self, "support", self.support._ordinary)
        object.__setattr__(self, "small_sample_df", self._small_sample_df())
        object.__setattr__(self, "acceleration", self._acceleration())
        if self._inherited_flag and self.supplies_inference:
            if self._inherited_flag == _DROPPED_REASON:
                # A one-decision supplement explains the interval without changing its label.
                support = replace(
                    self.support,
                    reason=f"{self.support.reason} {_DROPPED_REASON}",
                    _before_flag=self.support,
                )
            else:
                support = self.support._with_flag(self._inherited_flag)
            object.__setattr__(self, "support", support)
        if (
            self._contrast is not None
            and self._contrast.on_stamp is not None
            and (
                self.stamped_df is not None or self.curve_t_reference or self.replicate is not None
            )
        ):
            part = self._contrast
            object.__setattr__(
                self,
                "_contrast",
                replace(part, bound=self._contrast.on_stamp, grouped=True, on_stamp=None),
            )
        if self._level_source is not None:
            self._resolve_mean()
        elif self._level_loss is not None:
            self._resolve_level()
        elif self._contrast is not None and self._contrast.grouped:
            if self.supplies_inference:
                self._apply_bound(self._contrast.bound / self._unit**2, net=self._contrast.net)
        elif self._contrast is not None and self.skew_interval:
            self._resolve_contrast(self._contrast)
        else:
            self._resolve_adaptive()
            self._assemble_difference()

    def _annotate_interval(self) -> None:
        """Read the final variance decision without feeding it back into inference."""
        items = [
            item
            for item in self.cautions
            # A withheld transformation still exports its source's constant levels.
            if (
                item.level_outcome is None
                or (self.transform is not None and not self.supplies_inference)
            )
            and item.where
            not in {
                "hidden variance",
                "stored omission reach",
                "estimated weights",
                "working model",
            }
        ]
        unchecked = f"limits_bind not checked for {self.name}."
        notes = [
            note for note in self.assumptions if note != unchecked or self.omission_reach is None
        ]
        # Re-read the action on the combined estimate. Several-decision
        # splits can add variance individually while their median only flags.
        notes = [
            n
            for n in notes
            if n
            not in (
                "Variance for unseen outcomes was added.",
                "Variance for unseen outcomes was flagged.",
            )
        ]
        if self._readings and self.scale == "level":
            places = {
                place for reading in self._readings for place in (reading.where, reading.bias_place)
            }
            items = [
                item
                for item in items
                if item.where not in places or item.code not in ("limits_bind", "poor_overlap")
            ]
            for reading in self._readings:
                fresh, unavailable = reading.evaluate(self.plugin_std_error, self._overlap_se)
                for prefix in ("poor_overlap not checked in full", "limits_bind not checked"):
                    place = reading.where if prefix.startswith("poor") else reading.bias_place
                    note = f"{prefix} for {place}."
                    if note in notes and (
                        prefix.startswith("poor")
                        or self.omission_reach is None
                        or np.isfinite(self.omission_reach)
                    ):
                        notes.remove(note)
                items.extend(fresh)
                notes.extend(unavailable)
        if self.components:
            # A joint estimate can outlive the original component variances.
            # Read its refreshed measurements instead of adding obsolete crossings.
            refreshed = {p for r in self._readings for p in (r.where, r.bias_place)}
            items.extend(
                v
                for v in annotations_for.findings(self.components)
                if v.where not in refreshed or v.code not in ("poor_overlap", "limits_bind")
            )
            notes.extend(annotations_for.notes(self.components))
        if self.supplies_inference:
            if self.omission_reach is not None and not np.isfinite(self.omission_reach):
                notes.append(unchecked)
            items.extend(
                annotations_for.limit_caution("stored omission reach", self.omission_reach)
            )
            if self.replicate is not None and self.replicate.df < 15:
                items.append(
                    Caution(
                        "thin_data",
                        "few_clusters",
                        self.replicate.df,
                        15,
                        "design degrees of freedom",
                    )
                )
            if self.inference == "estimated_weight_plugin":
                items.append(
                    Caution("fit_setting", "fixed_weights", None, None, "estimated weights")
                )
            if self.inference == "working_model_projection":
                items.append(Caution("experimental", "experimental", None, None, "working model"))
            if self._restored:
                arms = self._ratio_pair[:2] if self._ratio_pair else self.components or ()
                hits = self._level_hits or tuple(hit for arm in arms for hit in arm._level_hits)
                for hit in hits:
                    place, _, detail = hit.rpartition(", value ")
                    if not place:
                        continue
                    value, _, units = detail.partition(" (")
                    items.append(
                        Caution(
                            "thin_data",
                            "few_events",
                            0,
                            10,
                            place,
                            level_outcome=(int(value), int(units.split()[0])),
                        )
                    )
            elif (
                self._policy_added
                or self._split_policy_added
                or (
                    self._inherited_flag
                    and not (self._missing_drop and self._inherited_flag == _DROPPED_REASON)
                )
            ):
                items.append(Caution("thin_data", "few_events", 0, 10, "hidden variance"))
                notes.append(
                    "Variance for unseen outcomes was added."
                    if self._policy_added or self._split_policy_added
                    else "Variance for unseen outcomes was flagged."
                )
            if self.node is not None:
                items.append(Caution("thin_data", "few_events", 0, 10, "boundary node"))
        object.__setattr__(self, "cautions", annotations_for.merge(items))
        object.__setattr__(self, "assumptions", tuple(dict.fromkeys(notes)))

    def _resolve_contrast(self, part: _PolicyInterval) -> None:
        if (
            self.supplies_inference
            and self.n_clusters >= self.n
            and self.stamped_df is None
            and not self.curve_t_reference
            and self.replicate is None
        ):
            # The policy bound already holds the squared slopes, so it is on the reported scale.
            self._apply_bound(part.bound / self._unit**2)
            if self.variance / self._unit**2 <= 1e-12 * part.largest:
                object.__setattr__(self, "small_sample_df", float(self.n - 1))
                object.__setattr__(self, "acceleration", 0.0)
            self._explain(part.reason)

    def _pay_ratio(self) -> bool:
        """Recheck both means and the fitted log contrast at the current alpha."""
        assert self._ratio_pair is not None
        a, b, kind = self._ratio_pair
        x, y = a._record, b._record
        if (
            self.scale != "ratio"
            or self.log_psi is None
            or self.transform is not None
            or self.components is not None
            or not self.supplies_inference
            or self.outcome_family != "binomial"
            or self.policy is not None
            or self.replicate is not None
            or self.jackknife is not None
            or self.sampled_clusters is not None
            or self.n_clusters != self.n
            or self._contrast is None
            or self._contrast.reason
            or self.stamped_df is not None
            or self.curve_t_reference
            or self.interval_scale != "log_skew_t"
            or x is None
            or y is None
            or x.population is not y.population
            or self._level_records != (x, y)
            or kind not in ("rr", "or")
            or x.fold_scale is not None
            or y.fold_scale is not None
            or x.splits
            or y.splits
            or not x.shared(y)
            or x.identical(y)
            or not (a._level_hits or b._level_hits)
            or not np.isfinite(self.variance)
            or self.variance < 0
        ):
            return False
        routes = {x.ratio_route, y.ratio_route}
        if routes not in ({"long"}, {"rule"}, {"rule", "static"}, {"rule", "share"}):
            return False
        for arm in (a, b):
            before = arm._before_level or arm
            if (
                arm._level_records != (arm._record,)
                or before._record is not arm._record
                or not before.supplies_inference
                or not (arm.supplies_inference or arm.inference == self._level_loss)
                or not 0 < arm.psi < 1
                or arm.psi != before.psi
                or not np.array_equal(arm.influence_curve, before.influence_curve)
                or any(
                    v.scale != "level"
                    or v.transform is not None
                    or v.outcome_family != "binomial"
                    or v.bounds != (0.0, 1.0)
                    or v.n != self.n
                    or v.n_clusters != self.n
                    or v.covariance_rule != self.covariance_rule
                    for v in (arm, before)
                )
            ):
                return False

        def slope(t: float) -> float:
            return 1 / t if kind == "rr" else 1 / (t * (1 - t))

        g = (slope(a.psi), -slope(b.psi))
        point = np.log(a.psi) - np.log(b.psi)
        if kind == "or":
            point += np.log1p(-b.psi) - np.log1p(-a.psi)
        if not (
            np.isfinite(g).all()
            and np.isfinite(self.psi)
            and self.psi > 0
            and np.isclose(self.log_psi, point, rtol=0, atol=1e-9)
            and np.isclose(math.log(self.psi), point, rtol=0, atol=1e-9)
            and np.allclose(
                self.influence_curve,
                g[0] * a.influence_curve + g[1] * b.influence_curve,
                rtol=1e-9,
                atol=1e-9,
            )
        ):
            return False
        bound = hidden_variance(
            x,
            y,
            self.alpha,
            g,
            require_group=True,
            level_counts=(len(a._level_hits), len(b._level_hits)),
        )
        if not np.isfinite(bound) or bound < 0:
            return False
        part = replace(self._contrast, bound=bound)
        object.__setattr__(self, "_contrast", part)
        self._resolve_contrast(part)
        with np.errstate(over="ignore", under="ignore"):
            lo, hi = self.ci
        if not (
            self._hidden
            == self._added
            == max(0.0, bound - (self.node.node_variance if self.node else 0.0))
            and 0 < lo <= hi < math.inf
            and 0 < self.std_error < math.inf
            and np.isfinite(self.pvalue)
        ):
            return False
        self._level_note((a, b), "ratio")
        return True

    def _level_note(self, arms: tuple[ParameterEstimate, ...], target: str) -> None:
        outcomes = " or ".join(
            word
            for v, word in (("0", "events"), ("1", "non-events"))
            if any(f"value {v} " in hit for arm in arms for hit in arm._level_hits)
        )
        missing = (
            "The mean has no interval. "
            if target == "difference" and any(not arm.supplies_inference for arm in arms)
            else ""
        )
        reason = (
            f"One treatment level had 0 {outcomes}. {missing}The {target} accounts for that level, "
            "but sparse events can make its interval too narrow. "
            "Check the follower counts at this visit."
        )
        object.__setattr__(
            self,
            "support",
            replace(
                self.support,
                reason=f"{self.support.reason} {reason}",
                _before_flag=self.support._ordinary,
            ),
        )

    def _restore_mean(self, prefix: bytes = b"") -> ParameterEstimate:
        """Keep the original refusal as the input to all subsequent combinations."""
        ordinary = self._before_level
        if ordinary is None or not ordinary.supplies_inference or len(self._level_hits) != 1:
            return self
        candidate = replace(
            self,
            inference=ordinary.inference,
            _level_loss=self.inference,
            _level_source=self,
            _level_prefix=prefix,
        )
        return candidate if candidate.supplies_inference else self

    def _as_input(self) -> ParameterEstimate:
        if self._level_source is None:
            return self
        return replace(
            self,
            inference=self._level_source.inference,
            variance=self._level_source.variance,
            leverage=None,
            support=self._level_source.support,
            _level_loss=None,
            _level_source=None,
            _level_leverage=None,
            _level_prefix=b"",
        )

    def _resolve_mean(self) -> None:
        from ._hidden import _mean_shift

        original = self._level_source
        assert original is not None
        a = self._before_level
        r = self._record
        loss = original.inference
        if (
            loss not in ("constant_node_plugin", "constant_arm_cell_plugin")
            or self._level_loss != loss
            or a is None
            or a is not original._before_level
            or r is None
            or r is not original._record
            or r is not a._record
            or self._level_records != (r,)
            or self._level_hits != original._level_hits
            or len(self._level_hits) != 1
            or not a.supplies_inference
            or a._added
            or a._hidden
            or self.inference not in (a.inference, SPARSE_ARM_STATUS)
            or self.name != a.name
            or self.psi != a.psi
            or not 0 < self.psi < 1
            or self.alpha != a.alpha
            or not 0 < self.alpha < 1
            or a.leverage is not None
            or self.leverage is not self._level_leverage
            or (self.leverage is not None and not self.leverage.scales_variance)
            # The arm correction scales the sampling variance. The allowance comes after it.
            or self.variance
            != a.variance * (self.leverage.multiplier if self.leverage is not None else 1.0)
            or not np.isfinite(self.variance)
            or self.variance < 0
            or self.n != a.n
            or self.influence_curve.shape != (self.n,)
            or not np.isfinite(self.influence_curve).all()
            or not np.array_equal(self.influence_curve, a.influence_curve)
            or any(
                e.scale != "level"
                or e.outcome_family != "binomial"
                or e.bounds != (0.0, 1.0)
                or e.transform is not None
                or e.components is not None
                or e.node is not None
                or e.policy is not None
                or e.folds is not None
                or e.replicate is not None
                or e.jackknife is not None
                or e.switched is not None
                or e._contrast is not None
                or e._ratio_pair is not None
                or e._adaptive is not None
                or e._fold_diagnostic
                or e.n_clusters != e.n
                or e.covariance_rule != "centered"
                or e.curve_t_reference
                or e.stamped_df is not None
                or e.interval_scale != "range_logit"
                or reference_label(e) != "normal"
                for e in (self, a)
            )
        ):
            object.__setattr__(self, "inference", loss)
            return
        z = float(reference_quantiles(self.alpha))
        d = _mean_shift(r, self._level_prefix, self.n, self.alpha)
        if d is not None and np.isfinite(d) and d > 0 and np.isfinite(z) and z > 0:
            extra = d / z
            added = extra * (2 * math.sqrt(self.variance) + extra)
            if added > 0 and np.isfinite(self.variance + added):
                self._apply_bound(added)
                low, high = self.ci
                if np.isfinite([low, high]).all() and low <= self.psi <= high:
                    return
                object.__setattr__(self, "_added", 0.0)
                object.__setattr__(self, "_hidden", 0.0)
        object.__setattr__(self, "inference", loss)

    def _resolve_level(self) -> None:
        # Only the private means can supply the interval algebra. Public components
        # keep every refusal, including the one that triggered this calculation.
        assert self._level_loss is not None
        node = self.node.node_variance if self.node is not None else 0.0
        if not np.isfinite(node) or node < 0 or not np.isfinite(self.variance) or self.variance < 0:
            object.__setattr__(self, "inference", self._level_loss)
        if (
            self._level_loss == CONSTANT_ARM_CELL_STATUS
            and self._level_hits
            and self.scale == "difference"
            and self.outcome_family == "binomial"
            and self.transform is None
            and self.n_clusters == self.n
            and self.replicate is None
            and self.jackknife is None
            and self.node is None
            and self.policy is None
            and (
                (self._adaptive_pair is not None and self._adaptive_pair == self._level_records)
                or (self._split_adaptive and self._split_added is not None)
            )
        ):
            self._resolve_adaptive()
            if (
                self._adaptive_checked
                and self._hidden == self._added
                and np.isfinite(self.std_error)
                and np.isfinite(self.ci).all()
            ):
                self._level_note((self,), "difference")
                return
            object.__setattr__(self, "_adaptive_checked", False)
        if self._ratio_pair is not None and self._pay_ratio():
            return
        if self._fold_diagnostic and self.inference == self._level_loss:
            object.__setattr__(self, "inference", "influence_curve")
        parts = self._private_arms()
        if (
            self.supplies_inference
            and parts is not None
            and self.components is not None
            and self.outcome_family == "binomial"
            and self.policy is None
            and self.replicate is None
            and self.jackknife is None
            and self.transform is None
            and self.scale == "difference"
            and self.sampled_clusters is None
            and any(p._level_hits for p in self.components)
            and tuple(p._record for p in self.components) == self._level_records
            and all(
                p.outcome_family == "binomial"
                and p.scale == "level"
                and p.supplies_inference
                and (public.supplies_inference or public.inference == self._level_loss)
                and public.outcome_family == "binomial"
                and p._record is public._record
                for p, public in zip(parts, self.components, strict=True)
            )
            and _matches_difference(self, *self.components)
            and _matches_difference(self, *parts)
            and self._difference_arms() is not None
            and self._mover_arms() is None
        ):
            one, zero = (p._record for p in parts)
            if (
                one is not None
                and zero is not None
                and not one.splits
                and not zero.splits
                and one.compatible(zero)
                and not one.identical(zero)
                and all(not n.continuous for n in one.population.nodes)
                and (one.decisions == 1 or (one.fold_scale is None and zero.fold_scale is None))
            ):
                required = self._assemble_difference()
                if (
                    required is not None
                    and self._hidden == self._added == required
                    and not self._fold_diagnostic
                    and self.interval_scale == "skew_t"
                    and np.isfinite(self.std_error)
                    and np.isfinite(self.ci).all()
                ):
                    self._level_note(self.components, "difference")
                    return
        if self.supplies_inference:
            object.__setattr__(self, "inference", self._level_loss)
        if not self._fold_diagnostic:
            object.__setattr__(self, "_added", 0.0)
            object.__setattr__(self, "_hidden", 0.0)
        object.__setattr__(self, "support", self.support._ordinary)

    def _resolve_adaptive(self) -> None:
        if self._split_adaptive and self.supplies_inference:
            object.__setattr__(self, "_adaptive_checked", True)
        if self._adaptive_pair is not None and (
            self.supplies_inference
            and self.scale == "difference"
            and self.transform is None
            and self.n_clusters >= self.n
            and self.stamped_df is None
            and not self.curve_t_reference
            and self.replicate is None
        ):
            one_ai, zero_ai = self._adaptive_pair
            bound_ai = adaptive_variance(
                one_ai, zero_ai, self.alpha, level_count=len(self._level_hits)
            )
            if bound_ai is not None:
                object.__setattr__(self, "_adaptive_checked", True)
                self._apply_bound(bound_ai)
            elif one_ai.population is zero_ai.population and one_ai.identical(zero_ai):
                self._explain(_NO_GAP_REASON)
        if (
            (self._adaptive_checked or (self.skew_interval and self._split_added is not None))
            and self.supplies_inference
            and self.variance + self._added > 0
            and not np.any(self.influence_curve)
        ):
            object.__setattr__(self, "small_sample_df", float(self.n - 1))
            object.__setattr__(self, "acceleration", 0.0)

    def _assemble_difference(self) -> float | None:
        if (
            self.components is None
            or self.scale != "difference"
            or self.bounds != (-self._unit, self._unit)
        ):
            return None
        if not self.supplies_inference:
            return None
        one, zero = (arm._record for arm in self.components)
        skew = self._difference_arms() is not None and self._mover_arms() is None
        if skew and not np.any(self.influence_curve):
            object.__setattr__(self, "small_sample_df", float(self.n - 1))
            object.__setattr__(self, "acceleration", 0.0)
        reason = ""
        if one is None or zero is None or not one.compatible(zero):
            reason = "Missing or incompatible policy records prevent checking for hidden variance."
        elif one.identical(zero):
            reason = (
                "No row of this sample tells the two policies apart. The interval and its "
                "p-value give no evidence of no effect."
            )
        elif skew:
            bound = (
                hidden_variance(
                    one,
                    zero,
                    self.alpha,
                    require_group=True,
                    level_counts=(
                        len(self.components[0]._level_hits),
                        len(self.components[1]._level_hits),
                    )
                    if not self._fold_diagnostic
                    else None,
                )
                if self._level_loss is not None
                else hidden_variance(one, zero, self.alpha)
            )
            if self._level_loss is not None and (not np.isfinite(bound) or bound < 0):
                return None
            self._apply_bound(bound)
        self._explain(reason)
        return self._hidden if skew and not reason else None

    def _apply_bound(self, bound: float, *, net: bool = False) -> None:
        # ``bound`` is on the scale of the unscaled risks. Subtracting there keeps a bound that the
        # node supplement covers exactly from leaving a rounding error at another spacing.
        existing = 0.0
        if self.node is not None and not net:
            existing = (
                self.node.node_variance
                if self._unit == 1.0
                else self.node.loadings.bound(self.node.gradient / self._unit)
            )
        object.__setattr__(self, "_hidden", max(0.0, bound - existing) * self._unit**2)
        if (
            (self._level_loss is not None and not self._fold_diagnostic)
            or not self._several_decisions
            or _over_limit(self._hidden_factor)
        ):
            object.__setattr__(self, "_added", self._hidden)
            if self._flag:
                object.__setattr__(self, "support", self.support._with_flag(self._flag))

    def _explain(self, reason: str) -> None:
        # A rebuild can replace the policy records, including an unavailable pair.
        if self.cautions:
            object.__setattr__(
                self, "cautions", tuple(v for v in self.cautions if v.where != "policy contrast")
            )
        if self.assumptions:
            object.__setattr__(
                self,
                "assumptions",
                tuple(
                    s
                    for s in self.assumptions
                    if s != "few_events not checked for hidden variance."
                    and not s.startswith("No row of this sample tells the two policies apart.")
                ),
            )
        if reason and not annotations_for.REFIT.get():
            if reason.startswith("No row"):
                object.__setattr__(
                    self,
                    "cautions",
                    (*self.cautions, Caution("thin_data", "few_rows", 0, 24, "policy contrast")),
                )
                note = reason
            else:
                note = "few_events not checked for hidden variance."
            object.__setattr__(self, "assumptions", (*self.assumptions, note))
        if reason and reason not in self.support.reason:
            updated = experimental_for(self.support, reason)
            if self.support.label == "experimental":
                updated = replace(updated, reason=f"{reason} {self.support.reason}")
            object.__setattr__(self, "support", updated)

    def _carrying_curve(self) -> tuple[FloatArray, BoolArray, bool] | None:
        """The terms the small-sample quantities read, or ``None`` when they do not apply.

        ``None`` on a clustered estimate and when :attr:`variance` is not positive and finite.
        Otherwise the terms, the rows where the curve is not 0, and whether to centre the
        terms there: under the ``"centered"`` covariance rule. The ``"second_moment"`` and
        ``"fold_evaluated"`` rules read the curve uncentred, except that the fold-centred form
        of :attr:`partition` reads the terms its variance sums (``_fold_centered_terms``).
        """
        if self.n_clusters < self.n:
            return None
        if not (np.isfinite(self.variance) and self.variance > 0.0):
            return None
        curve = np.asarray(self.influence_curve, dtype=float).reshape(-1)
        rows = carrying_rows(curve)
        if (
            self._level_loss is not None
            and self.components is not None
            and 0 < self._unit < 1
            and self.variance >= np.finfo(float).tiny
        ):
            # Both moment ratios cancel the scale. An exact binary shift keeps the
            # third and fourth powers from underflowing at small time spacings.
            curve = np.ldexp(curve, -math.frexp(self._unit)[1])
        if self.covariance_rule == "second_moment":
            return curve, rows, False
        if self.covariance_rule == "fold_evaluated":
            partition = self.partition
            if partition is not None and partition.form == "fold_centered":
                # The variance sums every row's deviation from its fold mean.
                terms = _fold_centered_terms(curve, partition.folds)
                return terms, np.ones(terms.size, dtype=bool), False
            return curve, rows, False
        return curve, rows, True

    def _small_sample_df(self) -> float | None:
        """:attr:`small_sample_df`, from the curve's non-zero rows; no status is read or set."""
        terms = self._carrying_curve()
        if terms is None:
            return None
        curve, rows, centered = terms
        return satterthwaite_df(curve, rows=rows, centered=centered)

    def _acceleration(self) -> float | None:
        """:attr:`acceleration`, over the rows :attr:`small_sample_df` reads."""
        terms = self._carrying_curve()
        if terms is None:
            return None
        curve, rows, centered = terms
        return curve_acceleration(curve, rows=rows, centered=centered)

    @property
    def effective_df(self) -> float | None:
        """The degrees of freedom the small-sample reference rule assigns this estimate.

        On a clustered estimate, and on any that carries a :attr:`reference_df`,
        :attr:`reference_df` capped by :attr:`leverage`. On any other,
        ``max(small_sample_df, 5)`` when it declares :attr:`curve_t_reference` (its interval
        and test then read that t), when :attr:`outcome_family` is ``"gaussian"``, or when it
        takes the skew-widened t for a shared policy or a difference with shared rows or high
        correlation, and ``None``, the normal
        reference, otherwise: for a binary outcome and for an estimate whose family is not
        recorded alike. The skew-widened interval reads it (:attr:`interval_scale`
        ``"skew_t"``). A :attr:`deciding_df` caps any of them with no floor: the floor of 5
        guards a noisy moment of the curve, and that count is not one. Widening a static
        risk ratio preserves the base interval's degrees of freedom, including the normal
        reference when there are none.
        """
        if self.n_clusters < self.n or self.reference_df is not None:
            return self._capped_reference()
        return self._capped_by_rows(self._unclustered_df())

    def _capped_by_rows(self, df: float | None) -> float | None:
        """The smaller of ``df`` and :attr:`deciding_df`, where ``None`` is the normal."""
        if self.deciding_df is None:
            return df
        return self.deciding_df if df is None else min(df, self.deciding_df)

    def _unclustered_df(self) -> float | None:
        """:attr:`effective_df` of an unclustered estimate, before :attr:`deciding_df`."""
        if self.curve_t_reference:
            return self._declared_curve_df()
        if self._mover_arms() is not None and self.leverage is not None:
            return min(self._leverage_arm_df(arm) for arm in self._mover_arms() or ())
        if self.small_sample_df is not None and (
            self.outcome_family == "gaussian" or self._takes_skew()
        ):
            if self.leverage is None:
                return max(self.small_sample_df, 5.0)
            return max(min(self.small_sample_df, self.leverage.df), self.leverage.reference_floor)
        return self._declared_curve_df()

    def _curve_df(self) -> float | None:
        """The df of the curve's t reference (:attr:`curve_t_reference`), or ``None``.

        ``max(small_sample_df, 5)`` on an unclustered estimate that declares the reference and
        carries no :attr:`reference_df`; ``None`` otherwise, which is the normal reference.
        Under :attr:`leverage` an unclustered estimate with no :attr:`reference_df` reads the
        t at ``max(min(small_sample_df, df), 5)`` when it declares the reference and at
        ``max(df, 5)`` when it does not. A :attr:`deciding_df` caps it, and stands alone
        without one.
        """
        if self.reference_df is not None or self.n_clusters < self.n:
            return None
        return self._capped_by_rows(self._declared_curve_df())

    def _declared_curve_df(self) -> float | None:
        """:meth:`_curve_df` before :attr:`deciding_df`."""
        if self.leverage is not None:
            return self._leverage_arm_df(self)
        if not self.curve_t_reference or self.small_sample_df is None:
            return None
        return max(self.small_sample_df, 5.0)

    def _leverage_arm_df(self, arm: ParameterEstimate) -> float:
        """The t df an unclustered ``arm`` reads under this estimate's :attr:`leverage`.

        The cap, or the arm's own curve df when it declares :attr:`curve_t_reference` and that
        df is smaller, floored at 5, or at 1 on a fit of singleton clusters
        (:attr:`LeverageCorrection.reference_floor`).
        """
        assert self.leverage is not None
        cap = self.leverage.df
        if arm.curve_t_reference and arm.small_sample_df is not None:
            cap = min(float(arm.small_sample_df), cap)
        return max(cap, self.leverage.reference_floor)

    def _capped_reference(self) -> float | None:
        """:attr:`reference_df`, capped by :attr:`leverage` on a clustered estimate.

        ``min(reference_df, df)``, or the cap alone without a :attr:`reference_df`, on a
        clustered estimate under :attr:`leverage`; :attr:`reference_df` otherwise. An
        unclustered estimate under :attr:`leverage` reads its cap through :meth:`_curve_df`
        instead, which keeps the scale it already uses.
        """
        if self.leverage is None or (self.n_clusters == self.n and self.reference_df is None):
            return self.reference_df
        if self.reference_df is None:
            return self.leverage.df
        return min(float(self.reference_df), self.leverage.df)

    @property
    def interval_scale(self) -> str:
        """The scale :attr:`ci` is formed on.

        The transform's name for a transformed estimate, ``"log"`` for a ratio,
        ``"range_logit"`` for an unclustered mean of a binary outcome (:attr:`bounds`
        ``(0, 1)`` on the ``"level"`` scale) or an estimate under :attr:`range_interval`,
        ``"mover"`` for disjoint bounded arms at correlation at most 0.3 or identical policies,
        ``"log_skew_t"`` for ratios of overlapping policies or a static risk ratio with
        twice the absolute acceleration above its log standard error, and the transform name with
        ``"_skew_t"`` for their mapped contrasts. The scale is
        ``"skew_t"`` for other eligible differences with or without added variance,
        ``"skew_t"`` for an unclustered estimate of a continuous outcome (:attr:`outcome_family`
        ``"gaussian"``), or one that declares :attr:`skew_interval`, on a scale other than a
        ratio, and ``"identity"`` otherwise.
        """
        if self.transform is not None:
            return self.transform.name + ("_skew_t" if self.reads_skew_t else "")
        if self._range_scale() is not None:
            return "range_logit"
        if self._mover_arms() is not None:
            return "mover"
        if self._skew_reference() is not None:
            return "log_skew_t" if self.scale == "ratio" else "skew_t"
        return "log" if self.scale == "ratio" else "identity"

    def _range_scale(self) -> Transform | None:
        """The range-logit map of a bounded unclustered mean, or ``None``.

        An unclustered estimate with :attr:`bounds` ``(0, 1)``, or finite bounds under
        :attr:`range_interval`, the ``"level"`` scale and no :attr:`transform` forms its interval
        and test on the logit scale with the normal reference, or with the t of
        :attr:`curve_t_reference` when it declares one. A difference keeps the identity scale, and a
        clustered estimate keeps its reference. An estimate with a Student t reference keeps it too,
        which covers singleton clusters: their count equals :attr:`n`, but a stratum with few of
        them reads a t.
        """
        if (
            self.transform is not None
            or self.scale != "level"
            or self.bounds is None
            or not (
                self.bounds == (0.0, 1.0) or (self.range_interval and _finite_range(self.bounds))
            )
            or self.n_clusters < self.n
            or self.reference_df is not None
        ):
            return None
        return Transform.range_logit(*self.bounds)

    def _mover_arms(self) -> tuple[ParameterEstimate, ParameterEstimate] | None:
        """Keep MOVER for indistinguishable policies and weakly correlated disjoint arms."""
        arms = self._difference_arms()
        if arms is None:
            return None
        one, zero = (arm._record for arm in arms)
        variance = self._risk_variance()
        first, second = self._arm_variance(arms[0]), self._arm_variance(arms[1])
        if one is not None and zero is not None:
            if one.identical(zero):
                return arms
            if one.shared(zero):
                return None
        elif variance <= 1e-12 * max(first, second):
            return arms
        r = implied_correlation(variance, first, second)
        return arms if np.isfinite(r) and r <= MOVER_MAX_CORRELATION else None

    def _difference_arms(self) -> tuple[ParameterEstimate, ParameterEstimate] | None:
        """The two means eligible for an asymmetric difference interval, if any.

        An unclustered difference with bounds ``(-d, d)`` for spacing ``d``, scale
        ``"difference"``, no transform, no t reference and no :attr:`curve_t_reference`,
        with :attr:`components` whose two means each take
        the range-logit interval, lie inside ``(0, 1)``, show their interval, and differ by
        ``psi / d`` (to ``1e-9``). Anything else, including a copy whose components no longer match
        it, keeps the identity interval.
        """
        parts = self._private_arms()
        if (
            parts is None
            or self.transform is not None
            or self.scale != "difference"
            or self.bounds != (-self._unit, self._unit)
            or self.n_clusters < self.n
            or self.reference_df is not None
            or self.curve_t_reference
            or outside_bounds(self.psi, self.bounds)
        ):
            return None
        minuend, subtrahend = parts
        for arm in parts:
            if (
                arm._range_scale() is None
                or outside_bounds(arm.psi, arm.bounds)
                or arm.inference in UNREPORTED_INTERVAL_STATUSES
                or not (np.isfinite(arm.variance) and arm.variance > 0.0)
            ):
                return None
        if not abs(self.psi / self._unit - (minuend.psi - subtrahend.psi)) <= 1e-9:
            return None
        return minuend, subtrahend

    @property
    def reads_skew_t(self) -> bool:
        """Whether the interval uses the skew-widened t on its inference scale."""
        return self._skew_reference() is not None

    def _takes_skew(self) -> bool:
        """Whether the estimate takes the skew-widened interval, its df aside.

        :attr:`effective_df` and :meth:`_skew_reference` both read it, so an estimate that
        declares :attr:`skew_interval` has a df only where its interval uses one. It reads no df
        itself: :meth:`_skew_reference` reads :attr:`effective_df`, which would recurse.
        """
        return (
            (
                self.outcome_family == "gaussian"
                or self.skew_interval
                or self._adaptive_checked
                or self._difference_arms() is not None
            )
            and (
                (
                    self.skew_interval
                    and (self._contrast is not None or self._split_added is not None)
                )
                or (self.transform is None and self.scale != "ratio")
            )
            and self.replicate is None
            and not self.curve_t_reference
            and self.n_clusters >= self.n
            and self.reference_df is None
            and self.acceleration is not None
            and bool(np.isfinite(self.acceleration))
            and self._range_scale() is None
            and self._mover_arms() is None
        )

    def _widens_static_rr(self) -> bool:
        """Screen the final log ratio using its reported variance, including corrections."""
        if not (
            self._static_rr
            and self.supplies_inference
            and self.scale == "ratio"
            and self.transform is None
            and self.psi > 0
            and math.isfinite(self.psi)
            and self.log_psi is not None
            and math.isfinite(self.log_psi)
            and self.n_clusters == self.n
            and self.replicate is None
            and self.reference_df is None
            and not self.curve_t_reference
            and self.acceleration is not None
            and math.isfinite(self.acceleration)
            and math.isfinite(self.variance)
            and self.variance > 0
        ):
            return False
        return 2 * abs(float(self.acceleration)) > math.sqrt(self.variance)

    def _skew_reference(self) -> tuple[float, float] | None:
        """``(df, acceleration)`` of the skew-widened interval, or ``None`` when it does not apply.

        An unclustered estimate of a continuous outcome, or one that declares
        :attr:`skew_interval`, without a separate t reference, whose :attr:`effective_df` and
        :attr:`acceleration` are known. An estimate that also takes the range-logit scale keeps it,
        as :attr:`interval_scale` reads the range-logit scale first: no builder sets :attr:`bounds`
        on a continuous outcome, but a copy made with ``dataclasses.replace`` can, and its interval,
        test and scale then agree.
        """
        # Keep the base reference. Entering _takes_skew would change the df itself.
        if self._widens_static_rr():
            assert self.acceleration is not None
            df = self.effective_df
            return (math.inf if df is None else float(df)), float(self.acceleration)
        if not self._takes_skew():
            return None
        df = self.effective_df
        if df is None:
            return None
        assert self.acceleration is not None
        return float(df), float(self.acceleration)

    def _mover_interval(
        self, arms: tuple[ParameterEstimate, ParameterEstimate], alpha: float, margin: float
    ) -> tuple[float, float]:
        """Correlated MOVER at level ``1 - alpha``, each side widened by ``margin``."""
        minuend, subtrahend = arms
        limits = [
            _range_logit_limits(
                arm.psi, self._arm_std_error(arm), alpha, df=self._mover_arm_df(arm)
            )
            for arm in arms
        ]
        correlation = implied_correlation(
            self._risk_variance(),
            self._arm_variance(minuend),
            self._arm_variance(subtrahend),
        )
        if not np.isfinite(correlation):
            return (float("nan"), float("nan"))
        low, high = mover_ci(
            float(minuend.psi), limits[0], float(subtrahend.psi), limits[1], correlation=correlation
        )
        low, high = self._unit * low, self._unit * high
        if self._added > self._before_mar:
            half = float(reference_quantiles(alpha)) * self._plugin_std_error()
            low, high = min(low, self.psi - half), max(high, self.psi + half)
        return self._policy_union(low - margin, high + margin, alpha, margin)

    def _arm_variance(self, arm: ParameterEstimate) -> float:
        """A MOVER mean's variance, times this estimate's leverage multiplier when it has one.

        The components a fit builds for a difference are raw curves; under :attr:`leverage`
        each takes the difference's multiplier, as the difference's own variance does. A
        component that carries its own record (the corrected means a user contrast reads)
        already holds its multiplier and keeps its variance.

        When the learned rule equals the comparator on every row, the difference drops the
        covariance between folds (:attr:`~cleverly.inference.fold_covariance.FoldTransfer.dropped`),
        and so does each mean here: the three variances must come from one curve.
        """
        variance = arm._default_variance()
        if self.folds is not None and self.folds.dropped and arm.folds is not None:
            variance = float(arm.folds.influence_variance)
        if arm.leverage is None and self.leverage is not None and self.leverage.scales_variance:
            variance *= self.leverage.multiplier
        return variance

    def _arm_std_error(self, arm: ParameterEstimate) -> float:
        """The square root of :meth:`_arm_variance`, ``nan`` when it is not usable."""
        variance = self._arm_variance(arm)
        if not np.isfinite(variance) or variance < 0:
            return float("nan")
        return float(np.sqrt(variance))

    def _mover_arm_df(self, arm: ParameterEstimate) -> float | None:
        """The t df a MOVER mean's limits read: ``None`` (normal) without :attr:`leverage`."""
        return None if self.leverage is None else self._leverage_arm_df(arm)

    def _asymmetric_interval(self, alpha: float, margin: float) -> tuple[float, float] | None:
        """The MOVER or skew-widened interval at ``alpha``, or ``None`` when neither applies."""
        arms = self._mover_arms()
        if arms is not None:
            return self._mover_interval(arms, alpha, margin)
        reference = self._skew_reference()
        if reference is not None:
            df, acceleration = reference
            low, high = skew_widened_ci(
                float(self.inference_value),
                self._default_std_error(),
                alpha,
                df=df,
                acceleration=acceleration,
                margin=margin,
            )
            return self._policy_union(low, high, alpha, margin)
        return None

    def _default_variance(self) -> float:
        """The influence-curve variance the default interval reads, under any variance rule.

        Under ``variance="policy_weighted"`` :attr:`variance` is the larger of the two, and the
        default interval still reads the influence-curve one; the policy-weighted half-width
        enters through :meth:`_policy_union`.
        """
        if self.policy is not None:
            return float(self.policy.influence_variance)
        return float(self.variance)

    def _risk_variance(self) -> float:
        """:meth:`_default_variance` in units of the two risks.

        Rounding in the scaled variance must not move a correlation across the MOVER limit,
        so the variance read before the multiplication is used while it is still this one's.
        """
        variance = self._default_variance() / self._unit**2
        kept = self._unit_variance
        if kept is not None and abs(variance - kept) <= 1e-12 * kept:
            return kept
        return variance

    def _default_std_error(self) -> float:
        """The square root of :meth:`_default_variance`, ``nan`` when it is not usable."""
        variance = self._default_variance() + (self._added if self.supplies_inference else 0.0)
        if not np.isfinite(variance) or variance < 0:
            return float("nan")
        return float(np.sqrt(variance))

    def _policy_union(
        self, low: float, high: float, alpha: float, margin: float
    ) -> tuple[float, float]:
        """An asymmetric interval joined with the normal interval at the policy-weighted SE.

        The union keeps each side at least as wide as both, as
        :meth:`~cleverly.inference.policy.PolicyVariance.interval` does for a symmetric one.
        Without a usable policy-weighted variance it returns the interval unchanged.
        """
        if self.policy is None or not self.policy.usable:
            return low, high
        spread = float(np.sqrt(self.policy.policy_variance))
        other_low, other_high = wald_ci(float(self.inference_value), spread, alpha, margin=margin)
        return (min(low, other_low), max(high, other_high))

    def _grid_limits(self, margin: float) -> tuple[FloatArray, FloatArray]:
        """The asymmetric interval's limits at every level of the inversion grid, at once."""
        alphas = _INVERSION_GRID
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            z = reference_quantiles(alphas)
            arms = self._mover_arms()
            if arms is not None:
                halves = []
                for arm in arms:
                    centre = math.log(arm.psi / (1.0 - arm.psi))
                    spread = self._arm_std_error(arm) / (arm.psi * (1.0 - arm.psi))
                    arm_df = self._mover_arm_df(arm)
                    critical = z if arm_df is None else reference_quantiles(alphas, arm_df)
                    low, high = expit(centre - critical * spread), expit(centre + critical * spread)
                    halves.append((arm.psi - low, high - arm.psi))
                (down_1, up_1), (down_0, up_0) = halves
                r = implied_correlation(
                    self._risk_variance(),
                    self._arm_variance(arms[0]),
                    self._arm_variance(arms[1]),
                )
                lower = down_1**2 + up_0**2 - 2.0 * r * down_1 * up_0
                upper = up_1**2 + down_0**2 - 2.0 * r * up_1 * down_0
                if self._added > self._before_mar:
                    square = (z * self._plugin_std_error() / self._unit) ** 2
                    lower, upper = np.maximum(lower, square), np.maximum(upper, square)
                return self._policy_grid(
                    z,
                    self.inference_value - self._unit * np.sqrt(np.maximum(lower, 0.0)) - margin,
                    self.inference_value + self._unit * np.sqrt(np.maximum(upper, 0.0)) + margin,
                    margin,
                )
            reference = self._skew_reference()
            assert reference is not None
            df, acceleration = reference
            critical = z if not np.isfinite(df) else reference_quantiles(alphas, df)
            shift = acceleration * (2.0 * z * z + 1.0)
            se = self._default_std_error()
            return self._policy_grid(
                z,
                self.inference_value - (se * np.maximum(critical, critical - shift) + margin),
                self.inference_value + (se * np.maximum(critical, critical + shift) + margin),
                margin,
            )

    def _policy_grid(
        self, z: FloatArray, lows: FloatArray, highs: FloatArray, margin: float
    ) -> tuple[FloatArray, FloatArray]:
        """:meth:`_policy_union` at every level of the inversion grid, with ``z`` its quantiles."""
        if self.policy is None or not self.policy.usable:
            return lows, highs
        half = float(np.sqrt(self.policy.policy_variance)) * z + margin
        return np.minimum(lows, self.inference_value - half), np.maximum(
            highs, self.inference_value + half
        )

    def _inverted_test(self, null: float, margin: float) -> tuple[float, float]:
        """The statistic and p-value that invert the asymmetric interval at ``null``.

        The p-value is the largest ``alpha`` at which ``null`` still lies inside the level
        ``1 - alpha`` interval: the last ``alpha`` of a grid at which it does, refined by
        bisection to ``1e-12`` against the next one. Where the limits widen as ``alpha``
        falls, which they do over the levels a report reads, it is at most ``alpha`` exactly
        when the null lies outside the level ``1 - alpha`` interval. A null outside the
        interval at every level of the grid gets ``1e-15``, the grid's floor. The statistic
        is ``Phi^-1(1 - p/2)`` with the sign of the estimate minus the null.
        """
        if np.isnan(null):
            # An undefined null gives an undefined test, as the symmetric statistic does.
            return float("nan"), float("nan")
        if not np.isfinite(null):
            pvalue = 0.0 if np.isfinite(self.inference_value) else float("nan")
        else:

            def outside(alpha: float) -> bool:
                interval = self._asymmetric_interval(alpha, margin)
                assert interval is not None
                low, high = interval
                return not (low <= null <= high)

            if not np.isfinite(sum(self._asymmetric_interval(0.05, margin) or (np.nan,))):
                return float("nan"), float("nan")
            lows, highs = self._grid_limits(margin)
            with np.errstate(invalid="ignore"):
                inside = (lows <= null) & (null <= highs)
            hits = np.flatnonzero(inside)
            if hits.size == 0:
                pvalue = float(_INVERSION_GRID[0])
            elif hits[-1] == _INVERSION_GRID.size - 1:
                pvalue = 1.0
            else:
                last = int(hits[-1])
                low = float(_INVERSION_GRID[last])
                high = float(_INVERSION_GRID[last + 1])
                while high - low > 1e-12:
                    middle = 0.5 * (low + high)
                    if outside(middle):
                        high = middle
                    else:
                        low = middle
                pvalue = high
        if not np.isfinite(pvalue):
            return float("nan"), float("nan")
        magnitude = float(reference_quantiles(pvalue))
        sign = 1.0 if self.inference_value >= null else -1.0
        if self.transform is not None and self.transform.slope(self.psi) < 0:
            sign = -sign
        return sign * magnitude, float(pvalue)

    @property
    def _overlap_se(self) -> float:
        """Use the current variance before additions for unseen outcomes."""
        return _root(self.variance if self._split_base is None else self._split_base)

    def _bootstrap_std_error(self) -> float:
        """Curve-only spread for a resample, excluding both variance supplements."""
        if self.node is not None:
            return float(np.sqrt(max(self.node.influence_variance, 0.0)))
        if self.folds is not None:
            return _root(self.folds.influence_variance)
        if self._split_base is not None:
            return _root(self._split_base)
        if self._added:
            return _root(self.variance)
        return self.plugin_std_error

    def _plugin_std_error(self) -> float:
        """The plug-in standard error, under any inference status.

        One body for :attr:`std_error` and :attr:`plugin_std_error`, so the retained
        diagnostic is the same arithmetic on the same curve rather than a second
        implementation of it.
        """
        if not np.isfinite(self.variance) or self.variance < 0:
            return float("nan")
        return float(np.sqrt(self.variance + (self._added if self.supplies_inference else 0.0)))

    def _residual_margin(self, widen: bool) -> float:
        """What a declared stopping rule adds to the half-width, on the inference scale.

        ``abs(score)`` when ``widen``, else zero. The one place the widening is computed,
        so a change to the half-width (a reference distribution, a bounded scale) composes
        with it rather than replacing it.
        """
        return abs(self.score) if widen else 0.0

    @property
    def residual_margin(self) -> float:
        """What :attr:`ci` adds to its half-width, on the inference scale.

        ``abs(score)`` under :attr:`rule_widened`, else ``0.0``. A simultaneous band of a
        widened estimate adds the same amount to each component's half-width.
        """
        return self._residual_margin(self.rule_widened)

    def _wald_interval(self, *, widen: bool) -> tuple[float, float]:
        """The Wald interval of the plug-in curve, under any inference status.

        One body for :attr:`ci` and :attr:`plugin_interval`, for the same reason
        :meth:`_plugin_std_error` has one. ``widen`` adds the remaining score to the
        half-width on the inference scale, before any map back to the reported scale.

        Under a status of :data:`~cleverly._inference_status.UNREPORTED_INTERVAL_STATUSES` it
        is ``(nan, nan)``. On a bounded unclustered mean (:meth:`_range_scale`) it is the
        interval on the logit scale, mapped back, with the normal reference (the t of
        :attr:`curve_t_reference` when declared); the remaining
        score enters that scale as ``abs(score) * f'(psi)``, the delta-method image of the
        level-scale margin under the same slope that carries the standard error. The check
        that the estimate lies inside its range runs first, so the map is never evaluated at
        or beyond a bound. An estimate on or outside its range that carries no withheld
        status, which only a hand-built estimate can, keeps the identity interval.

        A bounded difference with usable :attr:`components` takes MOVER or the skew-widened
        t according to overlap and correlation. An unclustered continuous estimate, or
        one with :attr:`skew_interval`, takes the skew-widened t at :attr:`effective_df` with
        :attr:`acceleration`
        (:attr:`interval_scale` ``"mover"`` and ``"skew_t"``). On either, ``widen`` adds the
        remaining score to each side's half-width. A static risk ratio with
        :attr:`interval_scale` ``"log_skew_t"`` keeps its own critical value and
        widens only the side indicated by :attr:`acceleration`.

        Under ``variance="policy_weighted"`` the half-width on the same scale is the larger
        of the default one and the normal half-width at the policy-weighted standard error
        (:meth:`~cleverly.inference.policy.PolicyVariance.interval`), so the interval
        contains the default one on every scale.
        """
        return self._interval_limits(self.alpha, self._residual_margin(widen))

    def _interval_limits(self, alpha: float, margin: float) -> tuple[float, float]:
        """The interval :meth:`_wald_interval` describes, at level ``1 - alpha``.

        ``margin`` is added to each side's half-width on the inference scale, as the
        remaining score is. :func:`interval_reference` reads it at other levels and margins.
        The allowance of :attr:`regret` is added last, on the reported scale.
        """
        return self._with_allowance(*self._rule_limits(alpha, margin))

    def _with_allowance(self, low: float, high: float) -> tuple[float, float]:
        """The ends moved out by the allowance of :attr:`regret`, inside the parameter's range.

        With no allowance, or one of 0, the ends come back unchanged. A ratio stays
        nonnegative, and a transformed estimate stays in the closure of its transform's domain.
        """
        if self.regret is None or not self.regret.total > 0.0:
            return low, high
        if not (np.isfinite(low) and np.isfinite(high)):
            return low, high
        floor, ceiling = self._reported_range(low, high)
        return (max(low - self.regret.below, floor), min(high + self.regret.above, ceiling))

    def _reported_range(self, low: float, high: float) -> tuple[float, float]:
        """The range an interval ``(low, high)`` stays in when the allowance moves its ends."""
        if self.transform is not None:
            try:
                with np.errstate(all="ignore"):
                    ends = sorted(float(self.transform.inverse(end)) for end in (-np.inf, np.inf))
            except (ValueError, ArithmeticError):
                return (-np.inf, np.inf)
            # A map whose inverse has no limits there tells nothing about its domain.
            holds = ends[0] <= low and high <= ends[1]
            return (ends[0], ends[1]) if holds else (-np.inf, np.inf)
        if self.scale == "ratio":
            return (0.0, np.inf)
        if self.bounds is not None and not outside_bounds(self.psi, self.bounds):
            return self.bounds
        return (-np.inf, np.inf)

    def _rule_limits(self, alpha: float, margin: float) -> tuple[float, float]:
        """The interval at level ``1 - alpha`` without the allowance of :attr:`regret`."""
        if self.inference in UNREPORTED_INTERVAL_STATUSES:
            return (float("nan"), float("nan"))
        center = self.inference_value
        df = self._event_df if self._event_df is not None else self._test_df()
        asymmetric = self._asymmetric_interval(alpha, margin)
        if asymmetric is not None:
            low, high = asymmetric
        else:
            scale = None if outside_bounds(self.psi, self.bounds) else self._range_scale()
            if scale is not None:
                slope = scale.slope(self.psi)
                low, high = self._half_width_interval(
                    float(scale.forward(self.psi)),
                    slope,
                    alpha,
                    df=self._curve_df(),
                    margin=margin * slope,
                )
                if not (np.isfinite(low) and np.isfinite(high)):
                    return (float("nan"), float("nan"))
                return (float(scale.inverse(low)), float(scale.inverse(high)))
            low, high = self._half_width_interval(center, 1.0, alpha, df=df, margin=margin)
        if self.transform is not None:
            if not (np.isfinite(low) and np.isfinite(high)):
                return (float("nan"), float("nan"))
            # Sorted, so a decreasing transform still gives an ordered interval.
            mapped = sorted(
                (float(self.transform.inverse(low)), float(self.transform.inverse(high)))
            )
            return (mapped[0], mapped[1])
        if self.scale == "ratio":
            return (float(np.exp(low)), float(np.exp(high)))
        return (low, high)

    def _half_width_interval(
        self, center: float, slope: float, alpha: float, *, df: float | None, margin: float
    ) -> tuple[float, float]:
        """The Wald interval on the scale :meth:`_wald_interval` chose, before any map back.

        ``slope`` carries the standard error onto that scale (1 on the inference scale). Under
        ``variance="policy_weighted"`` the half-width is the larger of the default one and the
        normal one at the policy-weighted standard error, both carried by the same slope
        (:meth:`~cleverly.inference.policy.PolicyVariance.interval`).
        """
        if self.policy is not None:
            limits = self.policy.interval(center, alpha, df, slope=slope, margin=margin)
            if self._added <= self._before_mar:
                return limits
            low, high = wald_ci(
                center, self._plugin_std_error() * slope, alpha, df=df, margin=margin
            )
            return min(low, limits[0]), max(high, limits[1])
        return wald_ci(center, self._plugin_std_error() * slope, alpha, df=df, margin=margin)

    def _null_inference_value(self, null: float | None) -> tuple[float, float]:
        """The null on the reported scale and on the scale the test is computed on."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return self._map_null(null)

    def _test_scale(self) -> Transform | None:
        """The range-logit map the test reads, or ``None`` for the inference scale."""
        return None if outside_bounds(self.psi, self.bounds) else self._range_scale()

    def _map_null(self, null: float | None) -> tuple[float, float]:
        scale = self._test_scale()
        if scale is not None:
            reported = 0.0 if null is None else float(null)
            low, high = cast("tuple[float, float]", self.bounds)
            # A null on or outside the open range maps to an infinite value, so its p-value
            # is 0: the interval lies inside the range and excludes it.
            if reported <= low:
                return reported, float("-inf")
            if reported >= high:
                return reported, float("inf")
            return reported, float(scale.forward(reported))
        if null is None:
            null = 1.0 if self.scale == "ratio" else 0.0
            if self.transform is not None:
                mapped = float(self.transform.forward(null))
                if not np.isfinite(mapped):
                    raise ValueError(
                        f"the default null {null:g} has no value under the transform "
                        f"{self.transform.name!r}. Call wald_test(null=...) with a null "
                        "inside the transform's domain"
                    )
                return float(null), mapped
            return float(null), 0.0
        null = float(null)
        if self.transform is not None:
            mapped = float(self.transform.forward(null))
            if not np.isfinite(mapped):
                raise ValueError(
                    f"the null {null:g} has no value under the transform "
                    f"{self.transform.name!r}; pass a null inside the transform's domain"
                )
            return null, mapped
        if self.scale == "ratio":
            if not null > 0.0:
                raise ValueError(f"a ratio-scale null must be positive; got {null:g}")
            return null, float(np.log(null))
        return null, null

    def _plugin_wald_test(self, null: float | None) -> WaldTest:
        """The Wald test of the plug-in curve, under any inference status.

        One body for :meth:`wald_test`, :attr:`pvalue` and the rejection rate
        :class:`~cleverly.validation.CoverageStudy` measures, so a study that measures the
        diagnostic evaluates the refused property's arithmetic rather than a second rule.
        Under :attr:`rule_widened` the test inverts :attr:`ci`: it rejects exactly when the
        null lies outside the widened interval. On the asymmetric intervals
        (:attr:`interval_scale` ``"mover"`` and ``"skew_t"``) the p-value inverts the interval
        itself, so it is at most ``alpha`` exactly when the null lies outside the level
        ``1 - alpha`` interval. An estimate with :attr:`curve_t_reference` reads the same t as
        its interval, so the test inverts that interval too. An allowance for regret moves the
        null toward the estimate (:meth:`_allowed_test`).
        """
        reported, mapped = self._null_inference_value(null)
        if self.regret is not None and self.regret.total > 0.0:
            statistic, pvalue = self._allowed_test(reported)
        else:
            statistic, pvalue = self._test_value(mapped)
        return WaldTest(
            name=self.name,
            null=reported,
            null_inference_value=mapped,
            statistic=statistic,
            pvalue=pvalue,
            scale=self.scale,
            reference_df=self._test_df(),
            transform=None if self.transform is None else self.transform.name,
            interval_scale=self.interval_scale,
            _static_rr=self._static_rr,
        )

    def _allowed_test(self, null: float) -> tuple[float, float]:
        """The statistic and p-value that invert the interval with its allowance for regret.

        The null lies in the moved interval exactly when some value from ``null - above`` to
        ``null + below`` lies in the interval without the allowance, so the p-value is the
        largest over that range: the one at the value nearest the estimate, and 1 when the range
        holds the estimate. The nearest value lies between the null and the estimate, hence
        inside the domain of the estimate's scale. A null outside :attr:`bounds` has p-value 0,
        because the moved interval ends there. An estimate with a standard error of 0 has no
        test without the allowance; with it, the p-value is 1 inside the interval and 0 outside.
        """
        assert self.regret is not None
        nan = float("nan")
        low, high = self._rule_limits(self.alpha, self.residual_margin)
        if np.isnan(null) or not (np.isfinite(low) and np.isfinite(high)):
            return nan, nan
        away = float("inf") if self.psi >= null else float("-inf")
        if (
            self.bounds is not None
            and not outside_bounds(self.psi, self.bounds)
            and not self.bounds[0] <= null <= self.bounds[1]
        ):
            return away, 0.0
        if self._plugin_std_error() == 0.0:
            # The finished ends, and not a moved null: the subtraction can round past the end.
            low, high = self._with_allowance(low, high)
            return (0.0, 1.0) if low <= null <= high else (away, 0.0)
        nearest = min(max(self.psi, null - self.regret.above), null + self.regret.below)
        if nearest == self.psi:
            return 0.0, 1.0
        return self._test_value(self._null_inference_value(nearest)[1])

    def _test_value(self, mapped: float) -> tuple[float, float]:
        """The statistic and p-value at a null on the test's scale, without any allowance."""
        scale = self._test_scale()
        if self.inference in UNREPORTED_INTERVAL_STATUSES:
            statistic, pvalue = float("nan"), float("nan")
        elif self._mover_arms() is not None or self._skew_reference() is not None:
            statistic, pvalue = self._inverted_test(mapped, self.residual_margin)
        elif self.policy is not None:
            slope = 1.0 if scale is None else scale.slope(self.psi)
            value = self.inference_value if scale is None else float(scale.forward(self.psi))
            statistic, pvalue = self.policy.test(
                value,
                mapped,
                self._curve_df() if scale is not None else self._test_df(),
                slope=slope,
                margin=self.residual_margin * slope,
            )
        elif scale is not None:
            slope = scale.slope(self.psi)
            statistic, pvalue = wald_statistic(
                float(scale.forward(self.psi)),
                mapped,
                self._plugin_std_error() * slope,
                df=self._curve_df(),
                margin=self.residual_margin * slope,
            )
        else:
            statistic, pvalue = wald_statistic(
                self.inference_value,
                mapped,
                self._plugin_std_error(),
                df=self._test_df(),
                margin=self.residual_margin,
            )
        return statistic, pvalue

    def _test_df(self) -> float | None:
        """The df of the symmetric t reference: :attr:`reference_df`, else the curve's.

        Under :attr:`leverage` a clustered estimate reads the capped reference.
        """
        reference = self._capped_reference()
        return reference if reference is not None else self._curve_df()

    def _plugin_pvalue(self) -> float:
        """The two-sided p-value at the scale's default null, under any inference status."""
        return self._plugin_wald_test(None).pvalue

    def _reported_pvalue(self) -> float:
        """The default test for a report, with a missing test represented by ``nan``."""
        try:
            return self._plugin_pvalue()
        except ValueError:
            # A transformed estimate can have a valid interval without a default test.
            # Its default null lies outside the transform's domain; wald_test(null=...)
            # still lets the caller declare an interior null.
            return float("nan")

    def _cache_token(self) -> dict[str, Any]:
        """The content an assessment cache key reads when this estimate is an argument."""
        # ``deciding`` is left out: the curve and the two df below carry what it gave, and
        # hashing the working variance of every row would cost more than it tells apart.
        return {
            field_.name: getattr(self, field_.name)
            for field_ in fields(self)
            if field_.name not in {"deciding", "_unspecified_contrast"}
            and not field_.metadata.get("interval_annotation")
        }

    @property
    def supplies_inference(self) -> bool:
        """Whether the package supplies inference for this estimate.

        ``True`` when :attr:`inference` is ``"influence_curve"`` or a status that shows its
        interval, which is when :attr:`std_error`, :attr:`ci` and :attr:`pvalue` answer.
        """
        return supplies_inference(self.inference)

    def spread_columns(self, *, pvalue: bool = True) -> dict[str, float]:
        """The standard error, interval and p-value, each under its status-appropriate name.

        An estimate the package supplies inference for returns ``std_err``,
        ``ci_lower``, ``ci_upper`` and ``p_value``. A diagnostic estimate returns the
        same standard error and interval under the names :func:`spread_name` gives them,
        and no p-value. The numbers are the bodies :attr:`plugin_std_error` and
        :attr:`plugin_interval` read, so they are identical under either status.

        Parameters
        ----------
        pvalue : bool, default=True
            Whether to include ``p_value`` for an estimate that supplies inference. A
            frame with no p-value column passes ``False``.

        Returns
        -------
        dict of str to float
            The columns, in the order ``to_dict`` publishes them.
        """
        low, high = self._wald_interval(widen=self.rule_widened)
        columns = {
            spread_name("std_err", self.inference): self._plugin_std_error(),
            spread_name("ci_lower", self.inference): low,
            spread_name("ci_upper", self.inference): high,
        }
        if pvalue and self.supplies_inference:
            columns["p_value"] = self._reported_pvalue()
        return columns

    @property
    def std_error(self) -> float:
        """Standard error on the inference scale.

        Raises
        ------
        CapabilityError
            When :attr:`supplies_inference` is ``False``. Read
            :attr:`plugin_std_error` for the retained diagnostic.
        """
        refuse_inference(self.inference, operation=".std_error")
        return self._plugin_std_error()

    @property
    def curve_std_error(self) -> float:
        """Plug-in standard error of the influence curve alone.

        :attr:`plugin_std_error` on every estimate but one that carries :attr:`folds` or
        :attr:`node`: it leaves out the covariance between folds and the boundary-node
        supplement. A numerical tolerance, and a test that holds the learned rules fixed, reads
        this one: fixed rules have no covariance between folds, and a longer interval must not
        loosen a tolerance.
        """
        if self.node is not None:
            return _root(self.node.influence_variance)
        if self.folds is None:
            return self._plugin_std_error()
        return _root(
            self.folds.influence_variance + (self._added if self.supplies_inference else 0.0)
        )

    @property
    def plugin_std_error(self) -> float:
        """Plug-in standard error of the reported curve, at every inference status.

        A diagnostic and not a standard error for an estimate whose
        :attr:`supplies_inference` is ``False``. On an ordinary estimate it is
        :attr:`std_error` under a name that makes no coverage claim.
        """
        return self._plugin_std_error()

    @property
    def inference_value(self) -> float:
        """Return the estimate on the scale used by its influence curve."""
        if self.transform is not None:
            return float(self.transform.forward(self.psi))
        if self.scale == "ratio":
            if self.log_psi is None:
                raise ValueError("a ratio-scale estimate requires log_psi for inference")
            return float(self.log_psi)
        return float(self.psi)

    @property
    def reported_slope(self) -> float:
        """The slope of the reported value in the inference-scale value.

        ``1 / slope`` of a transform, :attr:`psi` of a ratio and 1 otherwise, so that
        ``std_error * reported_slope`` is the standard error on the reported scale. ``nan``
        where the transform has no finite nonzero slope.
        """
        if self.transform is not None:
            slope = float(self.transform.slope(self.psi))
            return 1.0 / slope if np.isfinite(slope) and slope != 0.0 else float("nan")
        return float(self.psi) if self.scale == "ratio" else 1.0

    @property
    def ci(self) -> tuple[float, float]:
        """Confidence interval at level ``1 - alpha``.

        A shared-policy ratio uses the skew-widened t on the log scale. A static arm risk
        ratio compares twice the endpoint's absolute acceleration with its log standard
        error and keeps the endpoint's usual critical value.
        The limits return to the reported scale in increasing order.

        For a difference of two policy means, the skew-widened t uses the total
        standard error, including any applied bound for hidden outcomes. A median
        over repeated splits can be flagged without any increase in variance.
        Its interval can then be far too short.
        The limits can extend beyond the bounds of the difference.

        On a bounded unclustered mean (:attr:`interval_scale` ``"range_logit"``) the limits are
        mapped back from the logit scale, so an estimate within about ``1e-12`` of a bound with
        a wide standard error can show a limit that rounds to the bound itself, ``0.0`` or
        ``1.0``, in float arithmetic. The test of that bound still reads it as outside the open
        range and gives p-value 0. The interval holds the open range in exact arithmetic.

        Raises
        ------
        CapabilityError
            When :attr:`supplies_inference` is ``False``. Read
            :attr:`plugin_interval` for the retained diagnostic.
        """
        refuse_inference(self.inference, operation=".ci")
        return self._wald_interval(widen=self.rule_widened)

    @property
    def plugin_interval(self) -> tuple[float, float]:
        """Wald interval of the plug-in curve, at level ``1 - alpha``.

        A diagnostic and not a confidence interval. It is the interval :attr:`ci`
        builds, read through a name that makes no coverage claim, so a fit whose
        inference the package refuses can still report the spread of the curve it
        computed. At a non-inferential status the coverage of this interval is
        unestablished, for the reason the
        :doc:`inference reference </technical-reference/inference>` gives. The
        registered selector studies measure it and report it as a diagnostic.

        Under :attr:`rule_widened` it adds the remaining score to its half-width, as
        :attr:`ci` does.
        """
        return self._wald_interval(widen=self.rule_widened)

    @property
    def pvalue(self) -> float:
        """Two-sided p-value against the null of no effect.

        The null is zero for a level, difference or fraction and one for a ratio
        (i.e. zero on the log scale). A transformed estimate maps that null through its
        transform. The value is ``wald_test().pvalue``, from the same body.

        Raises
        ------
        CapabilityError
            When :attr:`supplies_inference` is ``False``. This fit reports no
            p-value.
        """
        refuse_inference(self.inference, operation=".pvalue")
        return self._plugin_pvalue()

    def wald_test(self, null: float | None = None) -> WaldTest:
        """Test the estimate against a declared null value.

        The statistic is computed on the inference scale. A ratio's null is mapped to the
        log scale, and a transformed estimate's null is mapped through its transform.

        Parameters
        ----------
        null : float or None, default=None
            The null value on the reported scale. ``None`` takes the scale's default:
            zero for a level, difference or fraction, and one for a ratio.

        Returns
        -------
        WaldTest
            The statistic and its two-sided p-value. At ``null=None`` its p-value is
            :attr:`pvalue`.

        Raises
        ------
        CapabilityError
            When :attr:`supplies_inference` is ``False``. The fit reports no test.
        ValueError
            When a ratio-scale null is not positive, or a transformed estimate's null has
            no value under its transform.

        Examples
        --------
        >>> import numpy as np
        >>> from cleverly.inference import make_estimate
        >>> estimate = make_estimate(
        ...     "ey1", 0.4, np.array([0.1, -0.1, 0.2, -0.2]), n=4, rule_widened=False
        ... )
        >>> test = estimate.wald_test(null=0.4)
        >>> test.statistic, test.pvalue
        (0.0, 1.0)
        """
        refuse_inference(self.inference, operation=".wald_test()")
        return self._plugin_wald_test(null)

    @property
    def score(self) -> float:
        """Mean of the influence curve, less :attr:`score_offset`.

        Targeting is supposed to drive this to zero; :mod:`cleverly.validation.score`
        compares it against the standard error to decide whether it did.  The offset is the
        part of the mean the curve carries by construction, so what is left is the equation
        the fluctuation solved.
        """
        return float(np.mean(self.influence_curve)) - self.score_offset

    def with_bootstrap(self, summary: BootstrapSummary) -> ParameterEstimate:
        """Return a copy with bootstrap inference attached.

        Parameters
        ----------
        summary : BootstrapSummary
            Percentile interval and bootstrap standard error to attach.

        Returns
        -------
        ParameterEstimate
            A copy carrying that summary. The analytic interval is unchanged. An estimate that
            supplies no inference marks the summary as a diagnostic.
        """
        if not self.supplies_inference:
            summary = replace(summary, diagnostic=True, withheld=True)
        return replace(self, bootstrap=summary)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation.

        ``cautions`` lists distinct codes. ``caution_counts`` keeps the exact readings.
        ``assumptions`` lists the conditions as sentences.
        ``inference`` is present for every status except ``"influence_curve"``, and names it.
        An estimate the package supplies inference for, either at ``"influence_curve"`` or at a
        status that shows its interval, emits ``std_err``, ``ci_lower``, ``ci_upper`` and
        ``p_value``. One whose :attr:`supplies_inference` is ``False`` emits
        ``plugin_std_err``, ``plugin_interval_lower`` and ``plugin_interval_upper`` in their
        place, and no ``p_value``. Its bootstrap columns are ``bootstrap_sd``,
        ``bootstrap_range_lower`` and ``bootstrap_range_upper`` rather than
        ``bootstrap_std_err``, ``bootstrap_ci_lower`` and ``bootstrap_ci_upper``. The bootstrap
        columns take the same diagnostic names when :func:`bootstrap_is_diagnostic` is
        ``True``. A bootstrap adds ``bootstrap_cautions``,
        ``bootstrap_caution_counts`` and ``bootstrap_assumptions``.
        Percentile rows add ``bootstrap_n_requested``,
        ``bootstrap_n_usable``, ``bootstrap_n_failed`` (refits that raised) and
        ``bootstrap_level`` (a fraction). A transformed estimate adds
        ``transform`` and ``transform_psi``, the estimate
        on the transform's scale. ``interval_scale`` names the scale the interval is formed on
        (:attr:`interval_scale`). An estimate with a Student t reference adds ``reference_df``,
        and its bootstrap columns take the diagnostic names. An estimate under the leverage
        correction (:attr:`leverage`) adds ``leverage_multiplier`` (1 on a refit route, which
        keeps its variance), ``leverage_df``, the cap on its degrees of freedom, and
        ``arm_count``, the count of rows its sparsest arm's weight sits on. An estimate whose curve
        reads the calibrated variance propensity (:attr:`propensity_calibration`) adds
        ``propensity_calibration_shift``, its plug-in variance over the one at the raw fit, and
        ``propensity_calibration_max_weight``, its largest weight over the auto bound's ceiling.
        An estimate under a
        declared stopping rule adds ``rule_widened`` (``True``) and ``residual_margin``, so a
        consumer can tell that ``ci_lower`` and ``ci_upper`` include the margin. An estimate of
        a cross-fitted learned rule adds ``variance_source`` (``"fold_covariance"``),
        ``influence_curve_std_err`` and ``fold_covariance_std_err``, the square root of what
        the covariance between folds adds to the variance (:attr:`folds`). An estimate
        under the ``"switched"`` rule adds ``variance_source``, both standard errors
        (``influence_curve_std_err`` and ``predictable_variation_std_err``) and
        ``variance_rel_sd``, the relative standard deviation that the switch reads.
        ``std_err`` is present
        exactly when :attr:`supplies_inference` is ``True``, so a programmatic consumer has a
        total test. An estimate under
        ``variance="policy_weighted"`` adds ``variance_source`` and both standard errors,
        ``influence_curve_std_err`` and ``policy_weighted_std_err`` (``nan`` when that variance
        is not used), on the outcome's scale before any interval map. An estimate with the
        boundary-node supplement adds ``variance_source`` (``"boundary_node"``),
        ``influence_curve_std_err`` and ``boundary_node_std_err``, the square root of the
        supplement alone. An estimate with a jackknife record adds ``variance_source``
        (``"jackknife"``), ``influence_curve_std_err`` and ``jackknife_std_err`` (``nan`` when
        a refit failed), and ``jackknife_failed_refits``, the count of failed refits. An estimate
        with a replicate record adds ``variance_source`` (``"replicate"``), ``replicate_route``,
        ``replicate_df`` and ``influence_curve_std_err``, the cluster-robust standard error of
        the curve over the PSU groups. An estimate with an allowance for regret
        (:attr:`regret`) adds ``regret_below`` and ``regret_above``, what its interval adds at
        each end, and ``unsettled_share``.

        Returns
        -------
        dict
            A JSON-compatible mapping of every reported field.
        """
        row: dict[str, Any] = {"estimand": self.name, "psi": self.psi}
        if self._event_hits:
            row["event_free_visits"] = " ".join(hit.sentence() for hit in self._event_hits)
        row.update(annotations_for.export(self))
        if is_labelled(self.inference):
            row["inference"] = display_status(self.inference)
        row.update(self.spread_columns())
        if self.reference_df is not None:
            row["reference_df"] = self.reference_df
        if (self.reads_skew_t or self._curve_df() is not None) and self.effective_df is not None:
            row["effective_df"] = float(self.effective_df)
        if self.leverage is not None:
            row["leverage_multiplier"] = (
                self.leverage.multiplier if self.leverage.scales_variance else 1.0
            )
            row["leverage_df"] = self.leverage.df
            row["arm_count"] = self.leverage.label_count
        if self.propensity_calibration is not None:
            row["propensity_calibration_shift"] = self.propensity_calibration.shift
            row["propensity_calibration_max_weight"] = self.propensity_calibration.max_weight_ratio
        if self.policy is not None:
            row["variance_source"] = self.variance_source
            row["influence_curve_std_err"] = float(
                np.sqrt(max(self.policy.influence_variance, 0.0))
            )
            row["policy_weighted_std_err"] = (
                float(np.sqrt(self.policy.policy_variance)) if self.policy.usable else float("nan")
            )
        if self._split_added:
            row["variance_source"] = self.variance_source
        if self._added and self.supplies_inference:
            row["variance_source"] = self.variance_source
            row.setdefault("influence_curve_std_err", _root(self.variance))
            row["hidden_std_err"] = _root(self._added)
        if self.node is not None:
            row["variance_source"] = self.variance_source
            row["influence_curve_std_err"] = float(np.sqrt(max(self.node.influence_variance, 0.0)))
            row["boundary_node_std_err"] = float(np.sqrt(self.node.node_variance))
        if self.folds is not None:
            row["variance_source"] = self.variance_source
            row["influence_curve_std_err"] = _root(self.folds.influence_variance)
            row["fold_covariance_std_err"] = _root(self.folds.added)
        if self.jackknife is not None:
            row["variance_source"] = self.variance_source
            row["influence_curve_std_err"] = float(
                np.sqrt(max(self.jackknife.influence_variance, 0.0))
            )
            jackknife = self.jackknife.jackknife_variance
            usable = bool(np.isfinite(jackknife) and jackknife >= 0)
            row["jackknife_std_err"] = float(np.sqrt(jackknife)) if usable else float("nan")
            row["jackknife_failed_refits"] = len(self.jackknife.failed_refits)
        if self.replicate is not None:
            row["variance_source"] = self.variance_source
            row["replicate_route"] = self.replicate.route
            row["replicate_df"] = float(self.replicate.df)
            row["influence_curve_std_err"] = _root(self.replicate.influence_variance)
        if self.rule_widened:
            row["rule_widened"] = True
            row["residual_margin"] = self.residual_margin
        if self.switched is not None:
            row["variance_source"] = self.variance_source
            row["influence_curve_std_err"] = _root(self.switched.influence_variance)
            row["predictable_variation_std_err"] = _root(self.switched.predictable_variance)
            row["variance_rel_sd"] = self.switched.relative_sd
        if self.regret is not None:
            row["regret_below"] = self.regret.below
            row["regret_above"] = self.regret.above
            row["unsettled_share"] = self.regret.unsettled
        row["scale"] = self.scale
        row["interval_scale"] = self.interval_scale
        if self.log_psi is not None:
            row["log_psi"] = self.log_psi
        if self.transform is not None:
            row["transform"] = self.transform.name
            row["transform_psi"] = self.inference_value
        if self.bootstrap is not None:
            diagnostic = bootstrap_is_diagnostic(self)
            for key, value in (
                ("bootstrap_std_err", self.bootstrap.std_error),
                ("bootstrap_ci_lower", self.bootstrap.ci[0]),
                ("bootstrap_ci_upper", self.bootstrap.ci[1]),
            ):
                row[bootstrap_column(key, self.inference, diagnostic)] = value
            row.update(annotations_for.export(self.bootstrap, "bootstrap_"))
            row["bootstrap_interval"] = self.bootstrap.interval
            if self.bootstrap.interval == "percentile":
                row["bootstrap_n_requested"] = self.bootstrap.n_requested
                row["bootstrap_n_usable"] = self.bootstrap.n_replicates
                row["bootstrap_n_failed"] = self.bootstrap.n_failed_refits
                row["bootstrap_level"] = self.bootstrap.level
            if self.bootstrap.interval == "bca":
                row["bootstrap_z0"] = self.bootstrap.z0
                row["bootstrap_acceleration"] = self.bootstrap.acceleration
        return row

    def to_frame(self, backend: str | None = None) -> Any:
        """This estimate as a one-row frame: the row of :meth:`to_dict`.

        Parameters
        ----------
        backend : str or None, default=None
            The dataframe library to return, such as ``"pandas"`` or ``"polars"``; ``None``
            uses the default one.

        Returns
        -------
        dataframe
            One row, in ``backend``.
        """
        from ..utils.frames import frame_from_dict

        return frame_from_dict(
            {key: [value] for key, value in self.to_dict().items()}, backend=backend
        )

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the estimate, laid out like a statsmodels summary.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds the level and the bootstrap interval when there is one.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._summaries import estimate_summary

        return estimate_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._summaries import estimate_repr

        return estimate_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


# replace() must pass the private record to the generated initializer. Keep
# internal keywords out of the signature presented to callers and documentation.
_estimate_signature = inspect.signature(ParameterEstimate)
cast(Any, ParameterEstimate).__signature__ = _estimate_signature.replace(
    parameters=[
        p
        for p in _estimate_signature.parameters.values()
        if not p.name.startswith("_") and p.name not in {"cautions", "assumptions", "support"}
    ]
)


def support_column(estimates: Mapping[str, ParameterEstimate]) -> list[str] | None:
    """Read the private classifications in report order.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report, keyed by estimand.

    Returns
    -------
    list of str or None
        The classifications or None for a uniform positive decision.
    """
    labels: list[str] = [estimate.support.label for estimate in estimates.values()]
    return labels if "experimental" in labels else None


def _refutation_input(estimate: Any) -> Any:
    """Keep the original diagnostic for refutations and their checkpoint keys."""
    return estimate._as_input() if isinstance(estimate, ParameterEstimate) else estimate


def support_notes(estimates: Mapping[str, ParameterEstimate]) -> list[str]:
    """Read the cautions and assumptions of the estimates.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report, keyed by estimand.

    Returns
    -------
    list of str
        The notes in first-seen order. A reason that covers only some estimates names them.
        Empty when no findings or assumptions apply.
    """
    return annotations_for.lines(dict(estimates))


@dataclass(frozen=True)
class BootstrapSummary:
    """The replicate distribution of one estimand under the full-refit bootstrap.

    The fields describe the construction. The inference status of the estimate decides
    the names that :meth:`ParameterEstimate.to_dict` and the result summary publish them
    under: at a status that supplies no inference, ``std_error`` is published as
    ``bootstrap_sd`` and ``ci`` as a range.

    Parameters
    ----------
    std_error : float
        Sample standard deviation of the finite replicate estimates, ``ddof=1``. ``nan``
        with fewer than two finite estimates, as every limit below.
    ci : tuple of float
        Two-sided limits of the interval named by ``interval``.
    ci_one_sided_lower : float
        Lower one-sided limit.
    ci_one_sided_upper : float
        Upper one-sided limit.
    n_replicates : int
        Replicates with a finite estimate.
    n_failed : int
        Failed full refits. A derived parameter also counts requested draws with missing,
        nonfinite, or out-of-domain derived values.
    draws : ndarray
        The finite replicate estimates.
    n_requested : int
        Number of full refits requested.
    n_failed_refits : int
        Refits that raised. Subtract this and the usable count from the request
        to count successful refits without a finite value for this target.
    level : float
        Confidence level of the two-sided limits, as a fraction.
    _measured : tuple of int and float or None, default=None
        Requested count and alpha for an otherwise eligible percentile interval.
    diagnostic : bool, default=False
        Whether the fit declares the bootstrap interval a diagnostic. ``True`` publishes
        the columns under their diagnostic names, through :func:`bootstrap_column`, at every
        status. The collaborative fit sets it, and so does an estimate that supplies no
        inference or adds the boundary-node supplement.
    hidden_variance : bool, default=False
        Whether resampling misses variance added for a policy difference.
    boundary_node : bool, default=False
        Whether the estimate adds the boundary-node supplement. ``True`` comes with
        ``diagnostic``: every row resample keeps the flagged node's one value, so the
        bootstrap cannot see the variance the supplement bounds.
    below_floor : bool, default=False
        Whether the fit reads fewer clusters with positive weight mass than the interval floor
        (10 for a point fit, 20 for a longitudinal one). ``True`` publishes the columns under
        their diagnostic names at every status, because no registered study measures a
        bootstrap interval below the floor.
    cluster_floor : int or None, default=None
        The floor a below-floor fit fell short of, which the summary note names. ``None``
        when ``below_floor`` is ``False``.
    withheld : bool, default=False
        Whether the estimate's own status supplies no inference. ``True`` comes with
        ``diagnostic``.
    interval : {"percentile", "bca"}, default="percentile"
        Which interval ``ci`` and the one-sided limits are: the ``np.quantile`` percentile
        limits, or the bias-corrected and accelerated limits of
        :func:`~cleverly.inference.bootstrap.bca_interval`.
    z0 : float or None, default=None
        The BCa bias correction, on a BCa summary.
    acceleration : float or None, default=None
        The BCa acceleration, from the estimate's own influence curve (summed within clusters
        when clusters were resampled), on a BCa summary.
    withheld_reason : str or None, default=None
        Why the replicates gave no interval and no standard error
        (:attr:`~cleverly.inference.BootstrapResult.withheld_reason`), or ``None``.
    """

    std_error: float
    ci: tuple[float, float]
    ci_one_sided_lower: float
    ci_one_sided_upper: float
    n_replicates: int
    n_failed: int
    draws: FloatArray
    n_requested: int
    cautions: tuple[Caution, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    assumptions: tuple[str, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    n_failed_refits: int
    level: float
    _measured: tuple[int, float] | None = None
    diagnostic: bool = False
    boundary_node: bool = False
    hidden_variance: bool = False
    _point_clusters: bool = field(default=False, repr=False, compare=False, kw_only=True)
    below_floor: bool = False
    cluster_floor: int | None = None
    withheld: bool = False
    support: Support = field(default=UNCLASSIFIED, repr=False)
    interval: BootstrapInterval = "percentile"
    z0: float | None = None
    acceleration: float | None = None
    withheld_reason: str | None = None

    @property
    def variance(self) -> float:
        return float(self.std_error**2)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the replicates behind this interval.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds the one-sided limits and the BCa corrections.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._summaries import bootstrap_summary_summary

        return bootstrap_summary_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._summaries import bootstrap_summary_repr

        return bootstrap_summary_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


#: Why the raw second-moment rule refuses clusters. One text for the estimate constructor
#: and the covariance helpers in :mod:`cleverly.inference.results`.
_SECOND_MOMENT_CLUSTER_REFUSAL = (
    "the raw second-moment covariance rule is defined for independent rows only, "
    "and this result declares clusters"
)


def without_leverage(
    estimate: ParameterEstimate,
) -> tuple[ParameterEstimate, LeverageCorrection | None]:
    """A derived estimate at its variance before the leverage correction, and its record.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate whose record states the variance it was applied to
        (:attr:`LeverageCorrection.total_variance`), or one without a record.

    Returns
    -------
    tuple of ParameterEstimate and LeverageCorrection or None
        The uncorrected estimate and the record to apply later.
    """
    record = estimate.leverage
    if record is None:
        return estimate, None
    raw = replace(estimate, leverage=None, _level_leverage=None, variance=record.total_variance)
    return raw, record


def combined_leverage(records: Sequence[LeverageCorrection]) -> LeverageCorrection:
    """The one correction of a median over draws, from each draw's own.

    The rule a fitted estimate of a repeated fit takes: the smallest counts and the smallest cap
    over the draws, with the arms of the draw whose multiplier is largest. The smallest leverage
    count goes with it, because the label reads every draw.

    Parameters
    ----------
    records : sequence of LeverageCorrection
        One record per draw, not empty.

    Returns
    -------
    LeverageCorrection
        The correction of the median estimate.
    """
    caps = [record.cap_count for record in records if record.cap_count is not None]
    clustered = [record.cluster_df for record in records if record.cluster_df is not None]
    return replace(
        max(records, key=lambda record: record.multiplier),
        factor_count=min(record.factor_count for record in records),
        label_count=min(record.label_count for record in records),
        row_factor_count=min(record.row_factor_count for record in records),
        cap_count=min(caps) if caps else None,
        cluster_df=min(clustered) if clustered else None,
        total_variance=math.nan,
        draw_leverage_count=min(record.leverage_count for record in records),
    )


def _fold_numbers(estimate: ParameterEstimate, cluster: Any) -> IntArray | None:
    """The validation fold of each cluster of a fold-evaluated estimate, else ``None``."""
    if estimate.partition is None or estimate.partition.cluster is None:
        return None
    return fold_codes(cluster, estimate.partition.folds)


def clustered_leverage(
    estimate: ParameterEstimate,
    record: LeverageCorrection,
    cluster: Any,
    centring: FloatArray | None,
) -> LeverageCorrection:
    """The correction of a fitted clustered estimate, from its arms' cluster totals.

    Each arm of ``record`` holds its leverage by cluster, and its residual totals on the scale of
    the curve. This gives the totals the fold weights of a fold-evaluated curve, places the arm in
    the estimate's centring, and reads the multiplier and the degrees of freedom
    off :class:`~cleverly.inference.cluster.ClusterForm`.

    Parameters
    ----------
    estimate : ParameterEstimate
        The uncorrected estimate, with the curve its variance reads.
    record : LeverageCorrection
        A derived record whose arms carry :attr:`ArmLeverage.clusters`.
    cluster : ndarray of int
        ``(n,)`` cluster codes.
    centring : ndarray or None
        ``(n,)`` the mass the estimate averages over; ``None`` reads one per row.

    Returns
    -------
    LeverageCorrection
        ``record`` with its clustered fields. Where a residual total cannot be read the
        multiplier is the largest arm's, and the degrees of freedom count the clusters that hold
        the arm with the fewest.
    """
    curve = np.asarray(estimate.influence_curve, dtype=float).reshape(-1)
    folds = _fold_numbers(estimate, cluster)
    shares, read = cluster_reads(curve, cluster, centring, folds)
    arms = []
    for arm in record.arms:
        assert arm.clusters is not None and arm.clusters.centring is not None
        # Before it is placed an arm holds the mass its residual part divides by, whose fold
        # shares set the fold weights of that part. The curve can centre on another mass (the
        # known propensity's, for an ATT of a declared mechanism).
        # The working covariance of the totals reads the same scale.
        scale = fold_scales(arm.clusters.centring, folds)
        mean, slope = fold_slopes(arm.clusters, folds)
        if slope is not None:
            scale = scale * slope
        placed = replace(
            arm.clusters,
            total=arm.clusters.total * scale,
            centring=shares,
            read=read,
            slope=slope,
            scale=None if folds is None else scale,
        )
        arms.append(replace(arm, gradient=arm.gradient * mean, clusters=placed))
    slopes = [arm.clusters.slope for arm in arms if arm.clusters is not None]
    fitted = ClusterInput(
        1.0,
        shares,
        read,
        totals=cluster_sums(curve, cluster),
        slope=slopes[0] if len(slopes) == 1 else None,
    )
    corrected = estimate.jackknife is None and estimate.replicate is None
    return _formed(record, [fitted], arms, folds, corrected)


def _formed(
    record: LeverageCorrection,
    inputs: Sequence[ClusterInput],
    arms: Sequence[ArmLeverage],
    folds: IntArray | None,
    corrected: bool,
) -> LeverageCorrection:
    """``record`` with ``arms`` and the multiplier and degrees of freedom of their form."""
    held = [arm.clusters for arm in arms if arm.clusters is not None]
    readable = all(
        item.readable and math.isfinite(arm.gradient) for arm, item in zip(arms, held, strict=True)
    )
    form = ClusterForm(
        inputs,
        [
            (arm.gradient, item)
            if readable
            else (1.0, replace(item, total=np.zeros(item.total.size)))
            for arm, item in zip(arms, held, strict=True)
        ],
        folds,
        corrected=corrected,
    )
    if readable:
        multiplier, df = form.multiplier, min(form.reference_df, form.deciding_df)
    else:
        multiplier = max(form.factors)
        df = min(
            deciding_clusters_df(residual_scales(item, folds) ** 2 * item.share) for item in held
        )
    return replace(
        record,
        arms=tuple(replace(arm, level=level) for arm, level in zip(arms, form.levels, strict=True)),
        cluster_multiplier=multiplier if corrected else 1.0,
        cluster_df=df,
    )


def _shared_clustered(
    estimates: Sequence[ParameterEstimate],
    gradient: Sequence[float],
    record: LeverageCorrection,
    cluster: Any,
) -> LeverageCorrection:
    """The correction of a clustered contrast, on the sum of its inputs' variance terms.

    Each input reads its own clusters and centring mass, so the terms of its curve are centred on
    its own (:class:`~cleverly.inference.cluster.ClusterInput`). An input without a record has no
    arm, and its whole curve is plug-in. An arm whose gradients cancel adds nothing. If an input's
    record holds no cluster arrays the contrast takes no factor and the smallest degrees of
    freedom of its inputs. Arrays whose residual totals are not finite take the fallback of a
    fitted estimate (:func:`clustered_leverage`).
    """
    records = [estimate.leverage for estimate in estimates]
    held = [arm for item in records if item is not None for arm in item.arms]
    if not all(
        item is None or (item.arms and all(arm.clusters is not None for arm in item.arms))
        for item in records
    ):
        return replace(
            record,
            arms=(),
            cluster_multiplier=1.0,
            cluster_df=min(item.df for item in records if item is not None),
        )
    folds = next(
        (codes for item in estimates if (codes := _fold_numbers(item, cluster)) is not None), None
    )
    inputs = []
    shared: dict[tuple[Any, ...], list[ArmLeverage]] = {}
    for index, (estimate, item, slope) in enumerate(zip(estimates, records, gradient, strict=True)):
        curve = np.asarray(estimate.influence_curve, dtype=float).reshape(-1)
        own = item.arms if item is not None else ()
        mass = [arm.clusters for arm in own if arm.clusters is not None]
        shares, read = cluster_reads(curve, cluster, estimate.centring, folds)
        if mass:
            # The arms hold the mass of a variance whose estimate does not store it. The arms of
            # an estimate that is itself a contrast can hold several, and it is centred on their
            # mean here, for its plug-in part alone.
            size = [abs(arm.gradient) for arm in own]
            shares = np.asarray(
                np.average([_placed(entry)[0] for entry in mass], axis=0, weights=size)
            )
            read = np.any([_placed(entry)[1] for entry in mass], axis=0)
        elif estimate.centring is None and estimate.cluster_terms is not None:
            # A plug-in input that stores its terms alone averages over the mass the others do.
            others = [arm.clusters for arm in held if arm.clusters is not None]
            shares = np.asarray(np.mean([_placed(entry)[0] for entry in others], axis=0))
        varied = [arm.clusters.slope for arm in own if arm.clusters is not None]
        slopes = None
        if any(item is not None for item in varied):
            each = [np.ones(shares.size) if item is None else item for item in varied]
            weight = [abs(arm.gradient) for arm in own]
            slopes = np.asarray(np.average(each, axis=0, weights=weight))
        stored = None if estimate.cluster_terms is None else estimate.cluster_terms.variance
        inputs.append(
            ClusterInput(
                float(slope),
                shares,
                read,
                totals=cluster_sums(curve, cluster),
                terms=stored,
                slope=slopes,
            )
        )
        for position, arm in enumerate(own):
            key = (arm.key,) if arm.key else ("", index, position)
            shared.setdefault(key, []).append(replace(arm, gradient=float(slope) * arm.gradient))
    merged = [_merged_arm(parts, folds) for parts in shared.values()]
    arms = [arm for arm in merged if arm is not None]
    corrected = all(item is None or item.scales_variance for item in records)
    return _formed(record, inputs, arms, folds, corrected)


def _merged_arm(parts: Sequence[ArmLeverage], folds: IntArray | None) -> ArmLeverage | None:
    """One arm that several inputs share, at the sum of their gradients, or ``None`` if it cancels.

    Inputs with one slope in every fold hold the same totals. An attributable fraction gives each
    fold its own slope, and the totals and scales then add at their gradients. Such an arm cancels
    only where it does so in every fold: at slopes that sum to zero over the folds it does not
    move the estimate, and its residuals still vary in the variance. A gradient that is not finite
    keeps its arm, so the record falls back to its counts.
    """
    last = parts[-1]
    weights = np.array([arm.gradient for arm in parts], dtype=float)
    held = [arm.clusters for arm in parts if arm.clusters is not None]
    assert last.clusters is not None and len(held) == len(parts)
    ones = np.ones(last.clusters.total.size)
    slopes = np.stack([ones if item.slope is None else item.slope for item in held])
    gradient = float(np.sum(weights))
    if not np.all(np.isfinite(weights)):
        return replace(last, gradient=gradient)
    # A numerical gradient leaves a cancelled arm a slope of about 1e-10 of the parts that cancel.
    least = 1e-8 * float(np.max(np.abs(weights) @ np.abs(slopes)))
    if float(np.max(np.abs(weights @ slopes))) <= least:
        return None
    if len(parts) == 1 or all(item.slope is None for item in held):
        return replace(last, gradient=gradient)
    # The arm's totals and scale are stored over its mean slope, which is kept off zero. Only
    # their products with it are read, and an arm's level that is large at any such slope.
    if abs(gradient) < least:
        gradient = math.copysign(least, gradient)
    scales = np.stack([residual_scales(item, folds) for item in held])
    return replace(
        last,
        gradient=gradient,
        clusters=replace(
            last.clusters,
            total=weights @ np.stack([item.total for item in held]) / gradient,
            slope=weights @ slopes / gradient,
            scale=weights @ scales / gradient,
        ),
    )


def _placed(arm: ArmTotals) -> tuple[FloatArray, BoolArray]:
    """The centring shares and the read clusters of an arm placed in an estimate."""
    assert arm.centring is not None and arm.read is not None
    return arm.centring, arm.read


def scaled_leverage(
    record: LeverageCorrection | None, slope: float, total_variance: float
) -> LeverageCorrection | None:
    """The record of an estimate whose curve is multiplied by ``slope``.

    The multiplier and the degrees of freedom do not change. Each arm's gradient follows the curve,
    so a contrast built from the mapped estimate reads its arms on the mapped scale.

    Parameters
    ----------
    record : LeverageCorrection or None
        The correction before the map.
    slope : float
        The factor of the curve.
    total_variance : float
        The mapped estimate's variance before the correction.

    Returns
    -------
    LeverageCorrection or None
        The mapped record, ``None`` for ``None``.
    """
    if record is None:
        return None
    return replace(
        record,
        arms=tuple(replace(arm, gradient=slope * arm.gradient) for arm in record.arms),
        total_variance=total_variance,
    )


def shared_leverage(
    estimates: Sequence[ParameterEstimate],
    gradient: Sequence[float] | None = None,
    *,
    total_variance: float = math.nan,
    cluster: Any = None,
) -> LeverageCorrection | None:
    """The leverage correction of an estimate derived from ``estimates``, or ``None``.

    The smallest factor and label counts of the inputs that carry a correction, at their
    allowance, as a fitted contrast reads the smallest count over the arms it involves. When
    every input's record is derived (:attr:`LeverageCorrection.exact`) the result is derived
    too, with the smallest cap. Given the derived estimate's
    ``gradient`` in each input on that input's inference scale, and arm pieces on every input,
    it reads the inputs' arms, each arm's gradient multiplied by its input's, and an arm two
    inputs share once at the sum of its gradients: the residual-share combination of a fitted
    contrast (X151-F5 0.2.12 plan, section 4.3), so ``ey1 - ey0`` built after the fit
    takes the fitted ATE's factor. Without them it reads unit weights of the smallest count.
    ``None`` when no input carries one.

    Parameters
    ----------
    estimates : sequence of ParameterEstimate
        The inputs of the derived estimate.
    gradient : sequence of float or None, default=None
        The derived estimate's gradient in each input, on the input's inference scale, in
        the order of ``estimates``.
    total_variance : float, default=nan
        The derived estimate's variance before the correction, which the record keeps.
    cluster : ndarray of int or None, default=None
        The cluster codes of a clustered fit. The record then splits the contrast's own
        variance into its arms' residual parts and its plug-in part
        (:class:`~cleverly.inference.cluster.ClusterForm`).

    Returns
    -------
    LeverageCorrection or None
        The correction the derived estimate takes.
    """
    records = [estimate.leverage for estimate in estimates if estimate.leverage is not None]
    if not records:
        return None
    exact = all(record.exact for record in records)
    caps = [record.cap_count for record in records if record.cap_count is not None]
    if any(record.cluster_df is not None for record in records):
        if cluster is None or gradient is None:
            raise ValueError("the correction of a clustered contrast needs cluster= and gradient=")
        clustered = LeverageCorrection(
            factor_count=min(record.factor_count for record in records),
            label_count=min(record.label_count for record in records),
            allowance=max(record.allowance for record in records),
            exact=True,
            total_variance=total_variance,
        )
        return _shared_clustered(estimates, gradient, clustered, cluster)
    return LeverageCorrection(
        factor_count=min(record.factor_count for record in records),
        label_count=min(record.label_count for record in records),
        allowance=max(record.allowance for record in records),
        exact=exact,
        arms=_contrast_arms(estimates, gradient) if exact else (),
        cap_count=min(caps) if exact and caps else None,
        total_variance=total_variance,
    )


def _contrast_arms(
    estimates: Sequence[ParameterEstimate], gradient: Sequence[float] | None
) -> tuple[ArmLeverage, ...]:
    """The arms a derived contrast reads, or ``()`` where they are not all known.

    Each input's arms at its gradient times the contrast's, an arm two inputs share once at
    the sum. An arm the contrast's gradient leaves at 0 is dropped unless every one is.
    """
    if gradient is None or len(gradient) != len(estimates):
        return ()
    merged: dict[tuple[Any, ...], ArmLeverage] = {}
    for index, (estimate, slope) in enumerate(zip(estimates, gradient, strict=True)):
        record = estimate.leverage
        if record is None or not record.arms or not math.isfinite(slope):
            return ()
        for position, arm in enumerate(record.arms):
            # An arm merges with another input's only on the same identity; an
            # arm without one is its own.
            key = (arm.key,) if arm.key else ("", index, position)
            known = merged.get(key)
            weight = slope * arm.gradient + (0.0 if known is None else known.gradient)
            merged[key] = replace(arm, gradient=weight)
    arms = tuple(arm for arm in merged.values() if arm.gradient != 0.0)
    return arms or tuple(merged.values())


def with_leverage(
    estimate: ParameterEstimate, record: LeverageCorrection | None
) -> ParameterEstimate:
    """:func:`apply_leverage` when ``record`` is given, else ``estimate`` unchanged."""
    return estimate if record is None else apply_leverage(estimate, record)


def apply_leverage(estimate: ParameterEstimate, record: LeverageCorrection) -> ParameterEstimate:
    """Apply the small-sample leverage correction to one estimate.

    The variance, and both variances of a policy-weighted record, take
    :attr:`LeverageCorrection.multiplier` unless the estimate carries a jackknife or a
    replicate record, which takes the degrees-of-freedom cap only. A refit (a jackknife, or a
    replicate refit) already reads the leverage. A linearized replicate variance reads a
    Student t at the design's degrees of freedom, and the replicate-weight study measured it
    calibrated without the multiplier, which widened its intervals by 12% to 29% (X151-F5).
    The record is stored on the estimate (:attr:`ParameterEstimate.leverage`), which reads the
    cap from it; :attr:`ParameterEstimate.reference_df`, :attr:`ParameterEstimate.psi` and the
    components of a MOVER difference stay as they are. An estimate whose status supplies no
    inference is returned unchanged.

    Parameters
    ----------
    estimate : ParameterEstimate
        An estimate of an inverse-propensity arm mean or a contrast of them.
    record : LeverageCorrection
        The correction, at the counts of the arms the estimate reads.

    Returns
    -------
    ParameterEstimate
        The corrected estimate.

    Raises
    ------
    ValueError
        When ``estimate`` already carries a correction.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference import make_estimate
    >>> from cleverly.inference.influence import LeverageCorrection, apply_leverage
    >>> curve = np.array([3.0, -1.0, -1.0, -1.0, 2.0, -2.0])
    >>> estimate = make_estimate("ey1", 0.5, curve, n=6, rule_widened=False)
    >>> record = LeverageCorrection(factor_count=20.0, label_count=20.0, allowance=2.0)
    >>> corrected = apply_leverage(estimate, record)
    >>> bool(np.isclose(corrected.variance, estimate.variance * 1.2))
    True
    >>> corrected.effective_df
    19.0
    """
    if estimate.leverage is not None:
        raise ValueError(f"{estimate.name!r} already carries a leverage correction")
    if not supplies_inference(estimate.inference):
        return estimate
    if estimate.jackknife is not None or estimate.replicate is not None:
        record = replace(record, scales_variance=False)
    changes: dict[str, Any] = {"leverage": record}
    if estimate._level_source is not None:
        changes["_level_leverage"] = record
    if record.scales_variance:
        factor = record.multiplier
        changes["variance"] = float(estimate.variance) * factor
        if estimate._split_base is not None:
            changes["_split_base"] = estimate._split_base * factor
            changes["variance"] = changes["_split_base"] + (
                estimate.variance - estimate._split_base
            )
        if estimate.policy is not None:
            changes["policy"] = replace(
                estimate.policy,
                influence_variance=float(estimate.policy.influence_variance) * factor,
                policy_variance=float(estimate.policy.policy_variance) * factor,
            )
    return replace(estimate, **changes)


def with_components(
    difference: ParameterEstimate,
    minuend: ParameterEstimate,
    subtrahend: ParameterEstimate,
    *,
    tolerance: float = 1e-9,
) -> ParameterEstimate:
    """Record the unscaled risks behind a bounded difference.

    For spacing ``d`` (ordinarily 1), require ``psi = d * (minuend.psi - subtrahend.psi)``
    and ``IC = d * (IC_minuend - IC_subtrahend)``. The checks apply ``tolerance`` in risk
    units, relative to the largest curve term for the curve. Both risks must use the same
    rows, clusters and covariance rule as the difference, with bounds ``(0, 1)`` for each
    risk and ``(-d, d)`` for the difference. That curve identity
    makes the correlation that :func:`~cleverly.inference.implied_correlation` reads from the
    three variances exact. Recording the arms recomputes the bound for hidden variance
    and decides whether to add it and flag the difference.
    Otherwise ``difference`` is returned unchanged and keeps the identity interval.

    Parameters
    ----------
    difference : ParameterEstimate
        The bounded difference.
    minuend : ParameterEstimate
        The mean the difference adds.
    subtrahend : ParameterEstimate
        The mean the difference subtracts.
    tolerance : float, default=1e-9
        The largest relative gap the two identities may show.

    Returns
    -------
    ParameterEstimate
        ``difference`` with :attr:`~ParameterEstimate.components` set, or unchanged.

    Examples
    --------
    >>> import numpy as np
    >>> from dataclasses import replace
    >>> from cleverly.inference import make_estimate, with_components
    >>> one = replace(
    ...     make_estimate("ey1", 0.6, np.array([0.4, -0.6, 0.4, -0.2]), n=4,
    ...                   scale="level", rule_widened=False),
    ...     bounds=(0.0, 1.0),
    ... )
    >>> zero = replace(
    ...     make_estimate("ey0", 0.3, np.array([-0.3, 0.1, 0.5, -0.3]), n=4,
    ...                   scale="level", rule_widened=False),
    ...     bounds=(0.0, 1.0),
    ... )
    >>> ate = replace(
    ...     make_estimate("ate", 0.3, one.influence_curve - zero.influence_curve, n=4,
    ...                   rule_widened=False),
    ...     bounds=(-1.0, 1.0),
    ... )
    >>> with_components(ate, one, zero).interval_scale
    'mover'
    """
    if not _matches_difference(difference, minuend, subtrahend, tolerance):
        return difference
    return replace(difference, components=(minuend, subtrahend))


def _level_difference(
    candidate: ParameterEstimate,
    public: tuple[ParameterEstimate, ParameterEstimate],
    loss: InferenceStatus,
    *,
    diagnostic: bool = False,
) -> ParameterEstimate:
    return replace(
        candidate,
        components=public,
        _contrast=None,
        _level_loss=loss,
        _fold_diagnostic=diagnostic,
        _level_records=tuple(p._record for p in public),
    )


def _matches_difference(
    difference: ParameterEstimate,
    minuend: ParameterEstimate,
    subtrahend: ParameterEstimate,
    tolerance: float = 1e-9,
) -> bool:
    unit = difference._unit
    if (
        difference.bounds != (-unit, unit)
        or minuend.bounds != (0.0, 1.0)
        or subtrahend.bounds != (0.0, 1.0)
        or not (difference.n == minuend.n == subtrahend.n)
        or not (difference.n_clusters == minuend.n_clusters == subtrahend.n_clusters)
        or not (difference.covariance_rule == minuend.covariance_rule == subtrahend.covariance_rule)
    ):
        return False
    curve = np.asarray(difference.influence_curve, dtype=float).reshape(-1) / unit
    one = np.asarray(minuend.influence_curve, dtype=float).reshape(-1)
    zero = np.asarray(subtrahend.influence_curve, dtype=float).reshape(-1)
    if not (curve.shape == one.shape == zero.shape) or curve.size == 0:
        return False
    scale = max(1.0, float(np.max(np.abs(one))), float(np.max(np.abs(zero))))
    return bool(
        abs(difference.psi / unit - (minuend.psi - subtrahend.psi)) <= tolerance
        and float(np.max(np.abs(curve - (one - zero)))) <= tolerance * scale
    )


@dataclass(frozen=True)
class IntervalReference:
    """The interval rule an estimate ships, read at one point, spread and level.

    Parameters
    ----------
    psi : float
        The point the limits are formed about, on the reported scale.
    std_error : float
        The spread the limits read, on the inference scale.
    lower : float
        The lower limit, on the reported scale. ``nan`` when the estimate withholds its
        interval or the point leaves the range its rule needs.
    upper : float
        The upper limit, on the reported scale, ``nan`` alike.
    level : float
        The coverage level: two-sided for ``sided="two"``, each side's for ``sided="one"``.
    sided : {"two", "one"}
        Whether ``(lower, upper)`` is a two-sided interval or two one-sided limits.
    interval_scale : str
        The rule the limits follow, as :attr:`~ParameterEstimate.interval_scale` names it:
        the end point's, which is the estimate's unless the end point's curve leaves the
        skew-widened rule without an acceleration. ``"mover"`` without components reads the
        estimate's own MOVER multiples.
    df : float or None
        The Student t degrees of freedom the rule reads, or ``None`` for the normal
        reference: :attr:`~ParameterEstimate.effective_df` on ``"skew_t"``, ``None`` on
        ``"mover"``, and otherwise :attr:`~ParameterEstimate.reference_df`, or the curve's
        df when the estimate declares :attr:`~ParameterEstimate.curve_t_reference` (on
        ``"range_logit"`` too).
    acceleration : float or None
        The acceleration the skew-widened rule reads, and ``None`` under any other rule.
    margin : float
        What each side adds to its half-width on the inference scale.
    supplies_inference : bool
        Whether the estimate supplies inference. ``False`` marks the limits a diagnostic.

    Attributes
    ----------
    lower_half_width : float
    upper_half_width : float
    reference : str
    """

    psi: float
    std_error: float
    lower: float
    upper: float
    level: float
    sided: Literal["two", "one"]
    interval_scale: str
    df: float | None
    acceleration: float | None
    margin: float
    supplies_inference: bool

    @property
    def lower_half_width(self) -> float:
        """``psi - lower``, on the reported scale."""
        return float(self.psi - self.lower)

    @property
    def upper_half_width(self) -> float:
        """``upper - psi``, on the reported scale."""
        return float(self.upper - self.psi)

    @property
    def reference(self) -> str:
        """``"normal"``, or ``"t"`` when :attr:`df` is set."""
        return "normal" if self.df is None else "t"


def interval_reference(
    estimate: ParameterEstimate,
    *,
    level: float | None = None,
    sided: Literal["two", "one"] = "two",
    psi: float | None = None,
    std_error: float | None = None,
    influence_curve: FloatArray | None = None,
    components: tuple[ParameterEstimate, ParameterEstimate] | None = None,
    margin: float = 0.0,
) -> IntervalReference:
    """Read the interval rule an estimate ships, at another point, spread or level.

    A shared-policy ratio uses the skew-widened t on the log scale. A static arm risk
    ratio compares twice the endpoint's absolute acceleration with its log standard
    error and keeps the endpoint's usual critical value.
    The limits return to the reported scale in increasing order.

    A sensitivity bound forms its limits about its own end point with its own standard
    error. This helper gives those limits under the rule the estimate's
    :attr:`~ParameterEstimate.ci` follows, so a bound at no confounding reproduces the shipped
    interval rather than a normal ``psi +/- z * se`` rebuilt beside it. The rule is the
    estimate's: its :attr:`~ParameterEstimate.reference_df` (set over the target's rows and
    clusters), its scale or transform, the range-logit scale of a bounded mean, the
    skew-widened t of an unclustered continuous outcome or of an estimate that declares
    ``skew_interval``, and correlated MOVER or the skew-widened t for a bounded
    difference. A skew-widened difference keeps the fitted flag and added variance
    at either end and at every level.

    With no ``psi``, ``std_error``, ``influence_curve`` or ``components`` the limits are the
    estimate's own plug-in interval at ``level``. Otherwise the end point uses ``psi`` in
    place of the estimate's point and ``std_error ** 2`` in place of its variance, under the default
    variance rule, since a ``"policy_weighted"`` record describes the estimate's own spread
    only. ``influence_curve``, when given, replaces the curve the skew-widened rule reads its
    degrees of freedom and acceleration from. Under correlated MOVER the end point needs the
    two unscaled risks. Pass them as ``components``. Without them, each side
    keeps the multiple of the standard error that the estimate's own MOVER interval spans on
    that side.

    An estimate whose status withholds its interval
    (``"constant_arm_cell_plugin"``, ``"out_of_range_plugin"``) gives ``nan`` limits, as does
    a range-logit end point on or outside ``(0, 1)``. Any other status gives the plug-in
    rule, with :attr:`IntervalReference.supplies_inference` ``False`` where the estimate
    supplies none.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate whose rule is read.
    level : float or None, default=None
        The coverage level. ``None`` takes ``1 - estimate.alpha`` and needs ``sided="two"``.
    sided : {"two", "one"}, default="two"
        ``"two"`` for a two-sided interval at ``level``. ``"one"`` for two one-sided limits
        each at ``level``, which are the two-sided interval at ``2 * level - 1``.
    psi : float or None, default=None
        The end point, on the reported scale.
    std_error : float or None, default=None
        The end point's standard error on the inference scale. For one split, exclude
        the variance the rule adds separately for hidden outcomes. For a median of repeats,
        include the additions already pooled across splits. Required with ``influence_curve``.
    influence_curve : ndarray or None, default=None
        The end point's influence curve.
    components : tuple of ParameterEstimate or None, default=None
        The unscaled risks. Their difference times the fitted spacing gives the end point.
    margin : float, default=0.0
        What each side adds to its half-width on the inference scale, such as the score a
        stopping rule leaves.

    Returns
    -------
    IntervalReference
        The limits, the half-widths and the reference they read.

    Raises
    ------
    ValueError
        When ``level`` lies outside ``(0, 1)`` (``(0.5, 1)`` one-sided), ``margin`` is
        negative, ``influence_curve`` comes without ``std_error``, or ``components`` do not
        make the end point a difference of eligible bounded means. Also raised when
        ``components`` are supplied after pooling additions across splits.

    See Also
    --------
    ParameterEstimate.ci : The interval this reads at the estimate's own point and level.
    cleverly.sensitivity.omitted_variable_bounds : Reads its limits through this rule.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference import interval_reference, make_estimate
    >>> curve = np.array([3.0, -1.0, -1.0, -1.0, 2.0, -2.0])
    >>> estimate = make_estimate(
    ...     "ey1", 1.0, curve, n=6, rule_widened=False, outcome_family="gaussian"
    ... )
    >>> read = interval_reference(estimate)
    >>> bool(np.allclose((read.lower, read.upper), estimate.ci))
    True
    >>> read.interval_scale, read.reference
    ('skew_t', 't')
    >>> moved = interval_reference(estimate, psi=2.0, std_error=0.5)
    >>> moved.lower_half_width < moved.upper_half_width
    True
    """
    if level is None:
        if sided != "two":
            raise ValueError("a one-sided reference needs a declared level")
        level = 1.0 - float(estimate.alpha)
    level = float(level)
    if sided == "two":
        if not 0.0 < level < 1.0:
            raise ValueError(f"level must lie in (0, 1); got {level!r}")
        alpha = 1.0 - level
    elif sided == "one":
        if not 0.5 < level < 1.0:
            raise ValueError(f"a one-sided level must lie in (0.5, 1); got {level!r}")
        alpha = 2.0 * (1.0 - level)
    else:
        raise ValueError(f"sided must be 'two' or 'one'; got {sided!r}")
    if not (np.isfinite(margin) and margin >= 0.0):
        raise ValueError(f"margin must be finite and nonnegative; got {margin!r}")
    if influence_curve is not None and std_error is None:
        raise ValueError("pass std_error with influence_curve")
    if components is not None and estimate._split_added:
        raise ValueError(
            "The variance already includes additions pooled across splits. "
            "Call interval_reference without components."
        )
    own = psi is None and std_error is None and influence_curve is None and components is None
    point = float(estimate.psi) if psi is None else float(psi)
    rule = estimate.interval_scale
    if own:
        endpoint = estimate
    else:
        # A policy-weighted record holds the estimate's own two variances; the end point has
        # only its own standard error, so it reads the default rule at that spread.
        changes: dict[str, Any] = {"psi": point, "components": components, "policy": None}
        if std_error is not None:
            changes["variance"] = float(std_error) ** 2
        elif estimate.policy is not None:
            changes["variance"] = estimate._default_variance()
        if influence_curve is not None:
            changes["influence_curve"] = np.asarray(influence_curve, dtype=float).reshape(-1)
        if estimate.scale == "ratio":
            changes["log_psi"] = math.log(point) if point > 0.0 else float("nan")
        if (
            estimate.reads_skew_t
            and (
                estimate._difference_arms() is not None
                or estimate._adaptive_pair is not None
                or estimate._ratio_pair is not None
            )
            and (estimate._level_loss or not (estimate._contrast and estimate.skew_interval))
        ):
            # The variance below already holds the addition, so drop the records it comes from.
            changes.update(
                _mar=None,
                components=None,
                _adaptive_pair=None,
                skew_interval=True,
                _inherited_flag=estimate._flag,
                _level_loss=None,
                _ratio_pair=None,
                _level_records=(),
                _contrast=(
                    replace(estimate._contrast, bound=0.0)
                    if estimate._contrast is not None and estimate.scale == "ratio"
                    else None
                ),
            )
            changes["variance"] = changes.get("variance", estimate.variance) + estimate._added
        endpoint = replace(estimate, **changes)
        if changes["components"] is not None and endpoint._difference_arms() is None:
            raise ValueError(
                "components must be two bounded means whose difference is the end point; "
                f"the end point reads the {endpoint.interval_scale!r} interval with them"
            )
    spread = endpoint._plugin_std_error()
    transported = rule == "mover" and endpoint._difference_arms() is None
    if not transported:
        rule = endpoint.interval_scale
    df: float | None
    acceleration: float | None = None
    nan = float("nan")
    withheld = estimate.inference in UNREPORTED_INTERVAL_STATUSES
    if withheld or (rule == "range_logit" and outside_bounds(point, estimate.bounds)):
        low, high = nan, nan
    elif transported:
        # The end point has no means to read: keep each side's multiple of the standard
        # error that the estimate's own MOVER interval spans at this level.
        base_low, base_high = estimate._rule_limits(alpha, 0.0)
        base = estimate._plugin_std_error()
        if base > 0.0 and np.isfinite(base):
            low = point - (estimate.psi - base_low) / base * spread - margin
            high = point + (base_high - estimate.psi) / base * spread + margin
            # The allowance for regret is an amount and not a multiple of the standard error.
            low, high = endpoint._with_allowance(low, high)
        else:
            low, high = nan, nan
    else:
        low, high = endpoint._interval_limits(alpha, margin)
    if endpoint.reads_skew_t:
        df, acceleration = endpoint.effective_df, endpoint.acceleration
    elif rule == "mover":
        df = None
    else:
        test_df = endpoint._test_df()
        df = None if test_df is None else float(test_df)
    return IntervalReference(
        psi=point,
        std_error=spread,
        lower=float(low),
        upper=float(high),
        level=level,
        sided=sided,
        interval_scale=rule,
        df=df,
        acceleration=acceleration,
        margin=float(margin),
        supplies_inference=estimate.supplies_inference,
    )


def _policy_record(
    positive_count: int | None,
    ic: FloatArray,
    covariance_rule: str,
    cluster: IntArray | None,
    policy: PolicyCovariance | None,
    gradient: FloatArray | None,
) -> PolicyVariance:
    """The policy-weighted record of one estimate, for :func:`make_estimate`.

    The default rules never reach this function, so their variance runs the shipped code.
    """
    if covariance_rule != "policy_weighted":
        raise ValueError(
            f"a policy-weighted covariance needs covariance_rule='policy_weighted'; got "
            f"{covariance_rule!r}"
        )
    if policy is None or gradient is None:
        raise ValueError("covariance_rule='policy_weighted' needs policy and gradient")
    if cluster is not None:
        raise ValueError("the policy-weighted variance is defined for independent rows only")
    weights = np.asarray(gradient, dtype=float).reshape(-1)
    if weights.size != len(policy.names):
        raise ValueError(
            f"gradient has {weights.size} entries and the policy covariance has "
            f"{len(policy.names)} levels"
        )
    return PolicyVariance(
        covariance=policy,
        gradient=weights,
        influence_variance=influence_variance(ic, None, positive_count=positive_count),
        policy_variance=policy.quadratic(weights),
    )


#: An estimate whose :func:`omitted_ratio` lies below this reports no interval.  With a
#: shortfall that is all variance, or all bias, an interval at the cut covers .937, the smallest
#: two-decimal cut that keeps the .935 the default cumulative bound is held to.
BOUND_RATIO_CUT: Final = 0.95


def combined_omission(parts: Sequence[FloatArray]) -> FloatArray | None:
    """The sum of signed omitted curves, ``None`` when there is none.

    A row at which one of them is infinite is infinite in the sum, whatever the signs: the
    bound hides an unknown amount there, and two unknown amounts do not cancel.

    Parameters
    ----------
    parts : sequence of ndarray
        The omitted curves, each times its slope.

    Returns
    -------
    ndarray or None
        The omitted curve of the combination.
    """
    if not parts:
        return None
    stacked = np.stack(parts)
    unbounded = np.isinf(stacked).any(axis=0)
    total = np.where(np.isinf(stacked), 0.0, stacked).sum(axis=0)
    return np.asarray(np.where(unbounded, np.inf, total))


def omitted_ratio(
    curve: FloatArray,
    omitted: FloatArray | None,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
    positive_count: int | None = None,
) -> float:
    r"""The standard error of an estimate over its error at the unclipped weights.

    .. math::

        R = \frac{\widehat{SE}(D_b)}{\sqrt{\widehat{SE}(D_b + O)^2 + \bar O^2}},

    with :math:`D_b` the influence curve at the cumulative bound and :math:`O` what the bound
    leaves out of it.  The mean of :math:`O` estimates minus the bias that the clipping leaves
    in the estimate, and :math:`D_b + O` has the variance that the clipping hides.

    Parameters
    ----------
    curve : ndarray
        ``(n,)`` influence curve.
    omitted : ndarray or None
        ``(n,)`` omitted curve on the same scale, ``None`` when nothing was clipped.
    cluster : ndarray or None, default=None
        ``(n,)`` cluster codes, whose sums the standard errors then read.
    centring : ndarray or None, default=None
        Row masses for centring both curves on a weighted clustered fit.
    positive_count : int or None, default=None
        Number of rows with positive observation weight.

    Returns
    -------
    float
        The ratio: 1 without an omitted curve, and 0 when the omitted curve is not finite.
    """
    if omitted is None:
        return 1.0
    left_out = np.asarray(omitted, dtype=float)
    if not bool(np.all(np.isfinite(left_out))):
        return 0.0
    whole = influence_variance(
        np.asarray(curve, dtype=float) + left_out, cluster, centring, positive_count
    )
    error = whole + float(np.mean(left_out)) ** 2
    if not error > 0.0:
        return 1.0
    return float(np.sqrt(influence_variance(curve, cluster, centring, positive_count) / error))


#: The reach (:func:`omission_reach`) from which a ratio below :data:`BOUND_RATIO_CUT`
#: withholds an interval.  An error of .652 standard errors with a right standard error covers
#: .90, and one of .464 covers .925.  The reach takes the size of the error from residuals, whose
#: mean square holds the outcome's own variance too, so at .65 an error no larger than the
#: outcome's standard deviation is at most .460 standard errors.
REACH_CUT: Final = 0.65


def omission_reach(
    error: float,
    curve: FloatArray,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
    positive_count: int | None = None,
) -> float:
    """The error that a cumulative bound could hide, in standard errors of the estimate.

    Parameters
    ----------
    error : float
        The error on the scale of ``curve`` (:attr:`ParameterEstimate.omission_error`),
        ``inf`` where no reach is defined.
    curve : ndarray
        ``(n,)`` influence curve.
    cluster : ndarray or None, default=None
        ``(n,)`` cluster codes, whose sums the standard error then reads.
    centring : ndarray or None, default=None
        Row masses for centring the curve on a weighted clustered fit.
    positive_count : int or None, default=None
        Number of rows with positive observation weight.

    Returns
    -------
    float
        The reach is 0 without an error. When reach cannot be computed, ``inf``
        leaves the decision to the bound ratio alone.
    """
    if not error > 0.0:
        return 0.0
    spread = float(np.sqrt(influence_variance(curve, cluster, centring, positive_count)))
    return float(error) / spread if spread > 0.0 else float("inf")


def bound_hides(ratio: float, reach: float) -> bool:
    """Whether a cumulative bound leaves too much out of an estimate for an interval.

    Both conditions are needed.  A low ratio alone also comes from two or three followers with
    large raw weights, where the clipped part of the population is too small to matter.

    Parameters
    ----------
    ratio : float
        :func:`omitted_ratio`.
    reach : float
        :func:`omission_reach`.

    Returns
    -------
    bool
        Whether the ratio is below :data:`BOUND_RATIO_CUT` and the reach at least
        :data:`REACH_CUT`.
    """
    return ratio < BOUND_RATIO_CUT and reach >= REACH_CUT


def deciding_draw(draws: Sequence[ParameterEstimate]) -> ParameterEstimate | None:
    """The draw of a repeated fit whose bound ratio and reach the median reports.

    Parameters
    ----------
    draws : sequence of ParameterEstimate
        One parameter's estimate in each draw.

    Returns
    -------
    ParameterEstimate or None
        Of the draws that :func:`bound_hides` withholds, the one with the smallest ratio.
        Without such a draw, the one with the smallest ratio of all.  ``None`` where the rule
        does not run.
    """
    read = [draw for draw in draws if draw.bound_ratio is not None]
    hidden = [draw for draw in read if bound_hides(*_omission_pair(draw))]
    return min(hidden or read, key=lambda draw: _omission_pair(draw)[0], default=None)


def _omission_pair(estimate: ParameterEstimate) -> tuple[float, float]:
    """The ratio and the reach of an estimate that the rule ran on."""
    assert estimate.bound_ratio is not None and estimate.omission_reach is not None
    return estimate.bound_ratio, estimate.omission_reach


def make_estimate(
    name: str,
    psi: float,
    influence_curve: FloatArray,
    *,
    n: int,
    rule_widened: bool,
    positive_count: int | None = None,
    cluster: IntArray | None = None,
    scale: Scale = "difference",
    alpha: float = 0.05,
    log_psi: float | None = None,
    covariance_rule: CovarianceRule = "centered",
    inference: InferenceStatus = "influence_curve",
    reference_df: float | None = None,
    support: Support = UNCLASSIFIED,
    bounds: tuple[float, float] | None = None,
    outcome_family: OutcomeFamily | None = None,
    range_interval: bool = False,
    curve_t_reference: bool = False,
    skew_interval: bool = False,
    predictable_variance: float | None = None,
    policy: PolicyCovariance | None = None,
    gradient: FloatArray | None = None,
    node: NodeLoadings | None = None,
    node_gradient: FloatArray | None = None,
    folds: FoldTransfer | None = None,
    jackknife: JackknifeCovariance | None = None,
    jackknife_gradient: FloatArray | None = None,
    jackknife_failed: Sequence[int] = (),
    replicates: ReplicateWeights | None = None,
    refit: tuple[RefitCovariance, FloatArray, Sequence[int]] | None = None,
    partition: FoldPartition | None = None,
    centring: FloatArray | None = None,
    cluster_terms: ClusterTerms | None = None,
    score_offset: float = 0.0,
    first_order_curve: FloatArray | None = None,
    omission_centring: FloatArray | None = None,
    omitted_curve: FloatArray | None = None,
    bound_ratio: float | None = None,
    omission_error: float | None = None,
    omission_reach: float | None = None,
    regret: RegretAllowance | None = None,
    deciding: Sequence[DecidingCombination] = (),
) -> ParameterEstimate:
    """Assemble a :class:`ParameterEstimate`, computing its variance under its rule.

    This function owns the map from a covariance rule to a stored variance, so an
    estimate's :attr:`~ParameterEstimate.variance` and its declared
    :attr:`~ParameterEstimate.covariance_rule` cannot disagree.

    Parameters
    ----------
    name : str
        Stable alias of the estimand.
    psi : float
        The estimate, on the outcome's original scale.
    influence_curve : ndarray
        Per-observation influence curve on the inference scale.
    n : int
        Number of observations behind the estimate.
    rule_widened : bool
        Whether the interval adds the remaining score to its half-width
        (:attr:`ParameterEstimate.rule_widened`). A fit passes whether it ran under a
        declared stopping rule. An estimate built from other estimates passes ``True``
        when any input is widened. It has no default, so every caller states it.
    positive_count : int or None, default=None
        Number of rows with positive observation weight. None counts every row.
    cluster : ndarray or None, default=None
        ``(n,)`` cluster codes, or ``None`` for independent rows.
    scale : {"level", "difference", "ratio", "fraction"}, default="difference"
        Scale the estimate is reported on.
    alpha : float, default=0.05
        Significance level of the interval.
    log_psi : float or None, default=None
        The estimate on the log scale, for a ratio only.
    covariance_rule : str, default="centered"
        One of the five rules below. ``"centered"`` stores
        :func:`~cleverly.inference.influence_variance`.
        ``"second_moment"`` stores
        :func:`~cleverly.inference.cluster.stacked_second_moment_variance` and refuses a
        cluster. ``"policy_weighted"`` stores the larger of the centred variance and
        ``gradient`` 's quadratic form in ``policy``, with the fallback of
        :mod:`cleverly.inference.policy`, and needs both arguments. ``"switched"`` stores the
        centred variance, raised to ``predictable_variance`` when the curve is sparse
        (:class:`~cleverly.inference.switched.SwitchedVariance`); it needs that argument and
        refuses a cluster. ``"fold_evaluated"`` stores
        :func:`~cleverly.inference.cluster.fold_evaluated_variance` under ``partition``, and
        refuses a cluster without one.
    inference : str, default="influence_curve"
        Whether the package supplies inference for the estimate. One of
        :data:`InferenceStatus`, which the
        :doc:`inference reference </technical-reference/inference>` lists. The default
        is the ordinary case, so a caller that does not pass it builds an inferential
        estimate.
    reference_df : float or None, default=None
        Degrees of freedom of a Student t reference, which a derived estimate computes
        with :func:`minimum_reference_df`. ``None`` takes the normal reference. A fitted
        report's own estimates take theirs from :func:`stamp_inference`.
    bounds : tuple of float or None, default=None
        The open interval the parameter lies in, from :func:`parameter_bounds`. An estimate
        on or outside it takes ``"out_of_range_plugin"`` (:func:`bounded_status`).
    outcome_family : {"binomial", "gaussian"} or None, default=None
        The family of the outcome, when the caller knows it.
    range_interval : bool, default=False
        Whether a level estimate with finite ``bounds`` forms its interval on the logit of its
        position in them (:attr:`ParameterEstimate.range_interval`).
    curve_t_reference : bool, default=False
        Whether the interval and test read a Student t at ``max(small_sample_df, 5)``, the
        curve's moment degrees of freedom floored at 5
        (:attr:`ParameterEstimate.curve_t_reference`).
    skew_interval : bool, default=False
        Whether an unclustered estimate takes the skew-widened t interval whatever its
        ``outcome_family`` (:attr:`ParameterEstimate.skew_interval`).
    predictable_variance : float or None, default=None
        The estimate's predictable variation on its inference scale, under the
        ``"switched"`` rule only, which refuses ``policy``, ``gradient``, ``node`` and
        ``node_gradient`` beside it.
    policy : PolicyCovariance or None, default=None
        The fit's policy-weighted covariance of its levels, under the ``"policy_weighted"``
        rule only.
    gradient : ndarray or None, default=None
        ``(k,)`` the estimate's gradient on its inference scale with respect to the levels
        of ``policy``, under the ``"policy_weighted"`` rule only.
    node : NodeLoadings or None, default=None
        The fit's boundary-node loadings, for an estimate that reads a flagged node inside
        the supplement's reach. The stored variance is then the centred curve variance plus
        ``node.bound(node_gradient)``. Only the ``"centered"`` rule takes it.
    node_gradient : ndarray or None, default=None
        ``(L,)`` the estimate's gradient on its inference scale with respect to the levels
        of ``node``, given with ``node``.
    folds : FoldTransfer or None, default=None
        The covariance between folds of a learned rule, on the estimate's inference scale. The
        stored variance is then the rule's curve variance plus
        :attr:`~cleverly.inference.fold_covariance.FoldTransfer.added`. Only the
        ``"centered"`` and ``"fold_evaluated"`` rules take it, with no other added variance.
    jackknife : JackknifeCovariance or None, default=None
        The fit's jackknife covariance of its reported estimates, for an estimate derived from
        estimates of a ``cluster_variance="jackknife"`` fit. The stored variance is then
        ``jackknife.quadratic(jackknife_gradient)``, plus the node supplement with ``node``.
        Only the ``"centered"`` rule takes it.
    jackknife_gradient : ndarray or None, default=None
        ``(k,)`` the estimate's gradient on its inference scale with respect to the reported
        estimates of ``jackknife``, given with ``jackknife``.
    jackknife_failed : sequence of int, default=()
        The clusters whose refit failed for an input; the estimate then keeps its curve
        variance and the inputs' withheld status.
    replicates : ReplicateWeights or None, default=None
        The replicate design of a fit with ``replicates=``. The stored variance is then the
        linearized replicate variance of the curve
        (:func:`~cleverly.inference.replicate.replicate_variance`), plus the node supplement
        with ``node``, and ``reference_df`` is the curve's design df
        (:func:`~cleverly.inference.replicate.estimate_df`). Only the ``"centered"`` rule takes
        it.
    refit : tuple or None, default=None
        ``(covariance, gradient, failed)`` of an estimate derived from estimates of a
        ``replicate_variance="refit"`` fit, given with ``replicates``: the fit's
        :class:`~cleverly.inference.replicate.RefitCovariance`, the estimate's gradient over its
        estimates, and the replicates whose refit failed for an input. The stored variance is
        then ``covariance.quadratic(gradient)``.
    partition : FoldPartition or None, default=None
        The validation partition of a ``"fold_evaluated"`` estimate, needed on a clustered fit
        and under the fold-centred form, and carried on the estimate. Only that rule takes it.
    centring : ndarray or None, default=None
        ``(n,)`` centring mass of each row, which the clustered variance's leverage reads
        (:func:`~cleverly.inference.influence_variance`): the weights, the treated weights of
        an ATT. ``None`` reads one per row.
    cluster_terms : ClusterTerms or None, default=None
        The terms of a clustered estimate derived from estimates with different centring
        masses, or from fold-evaluated ones (:attr:`ParameterEstimate.cluster_terms`). They
        replace the curve's variance at one mass wherever it is read, so ``centring`` is not
        given beside them.
    score_offset : float, default=0.0
        The curve's mean by construction (:attr:`ParameterEstimate.score_offset`).
    first_order_curve : ndarray or None, default=None
        First-order coefficient curve before variance corrections.
    omission_centring : ndarray or None, default=None
        Cluster centring masses for the cumulative bound diagnostic.
    omitted_curve : ndarray or None, default=None
        What a cumulative bound leaves out of the curve
        (:attr:`ParameterEstimate.omitted_curve`).
    bound_ratio : float or None, default=None
        The ratio the caller's status read (:attr:`ParameterEstimate.bound_ratio`).
    omission_error : float or None, default=None
        The error that the bound could hide (:attr:`ParameterEstimate.omission_error`).
    omission_reach : float or None, default=None
        The same in standard errors (:attr:`ParameterEstimate.omission_reach`).
    regret : RegretAllowance or None, default=None
        What the interval adds for the regret of learned rules
        (:attr:`ParameterEstimate.regret`), on the reported scale.
    deciding : sequence of DecidingCombination, default=()
        What decides the estimate (:attr:`ParameterEstimate.deciding`), read with ``replicates``
        alone: ``reference_df`` is then the smaller of the design's own degrees of freedom and
        those of the units that decide it (:func:`replicate_reference`), and a status that
        withholds the interval stands.

    Returns
    -------
    ParameterEstimate
        The estimate, declaring ``covariance_rule``, ``inference``, ``reference_df``,
        ``support``, ``bounds``, ``rule_widened``, ``outcome_family`` and, under the
        ``"policy_weighted"`` rule, ``policy``, under the ``"switched"`` rule, ``switched``, or with
        ``node``, its node record.
    """
    ic = np.asarray(influence_curve, dtype=float).reshape(-1)
    if cluster_terms is not None and (cluster is None or centring is not None):
        raise ValueError("cluster_terms= needs cluster= and replaces centring=")

    def curve_variance() -> float:
        if cluster_terms is not None:
            return terms_variance(cluster_terms.variance, ic.size)
        return influence_variance(ic, cluster, centring, positive_count)

    record: PolicyVariance | None = None
    switched: SwitchedVariance | None = None
    supplement: NodeVariance | None = None
    jackknife_record: JackknifeVariance | None = None
    replicate_record: ReplicateVariance | None = None
    if refit is not None and replicates is None:
        raise ValueError("a refit replicate variance needs its design, replicates=")
    if replicates is not None:
        if covariance_rule == "second_moment":
            raise CapabilityError.from_refusal(SECOND_MOMENT_REFUSAL)
        if covariance_rule == "policy_weighted" or policy is not None:
            raise CapabilityError.from_refusal(POLICY_WEIGHTED_REFUSAL)
        if covariance_rule != "centered" or predictable_variance is not None:
            raise ValueError(
                "the replicate variance replaces the centred curve variance only; got "
                f"covariance_rule={covariance_rule!r}"
            )
        if jackknife is not None:
            raise ValueError("an estimate carries one replicate or jackknife variance, not both")
    if jackknife is not None or jackknife_gradient is not None:
        if jackknife is None or jackknife_gradient is None:
            raise ValueError("a jackknife variance needs jackknife and jackknife_gradient")
        if covariance_rule != "centered":
            raise ValueError(
                "the jackknife variance replaces the centred curve variance only; got "
                f"covariance_rule={covariance_rule!r}"
            )
        lam = np.asarray(jackknife_gradient, dtype=float).reshape(-1)
        if lam.size != len(jackknife.names):
            raise ValueError(
                f"jackknife_gradient has {lam.size} entries and the jackknife covariance has "
                f"{len(jackknife.names)} estimates"
            )
        jackknife_record = JackknifeVariance(
            jackknife, lam, curve_variance(), tuple(jackknife_failed)
        )
    if covariance_rule == "switched" and predictable_variance is None:
        # A copy of a switched estimate that does not carry its predictable variation.
        raise CapabilityError.from_refusal(SWITCHED_REFUSAL)
    if predictable_variance is not None:
        if covariance_rule != "switched":
            raise ValueError(
                f"a predictable variance needs covariance_rule='switched'; got {covariance_rule!r}"
            )
        if cluster is not None:
            raise ValueError("the switched variance is defined for independent rows only")
        others = {
            "node": node,
            "node_gradient": node_gradient,
            "policy": policy,
            "gradient": gradient,
        }
        passed = [key for key, value in others.items() if value is not None]
        if passed:
            raise ValueError(
                f"the switched variance takes no {', '.join(passed)}: it is the centred curve "
                "variance raised to the predictable variation, with no node or policy term"
            )
        switched = switched_record(ic, influence_variance(ic, None), predictable_variance)
        variance = switched.variance
    elif node is not None or node_gradient is not None:
        if node is None or node_gradient is None:
            raise ValueError("a boundary-node supplement needs node and node_gradient")
        if covariance_rule != "centered":
            raise ValueError(
                "the boundary-node supplement adds to the centred curve variance only; got "
                f"covariance_rule={covariance_rule!r}"
            )
        weights = np.asarray(node_gradient, dtype=float).reshape(-1)
        if weights.size != len(node.levels):
            raise ValueError(
                f"node_gradient has {weights.size} entries and the loadings have "
                f"{len(node.levels)} levels"
            )
        supplement = NodeVariance(node, weights, curve_variance())
        variance = supplement.variance
    elif covariance_rule == "policy_weighted" or policy is not None or gradient is not None:
        record = _policy_record(positive_count, ic, covariance_rule, cluster, policy, gradient)
        variance = record.variance
    elif covariance_rule == "second_moment":
        if cluster is not None:
            raise ValueError(_SECOND_MOMENT_CLUSTER_REFUSAL)
        variance = stacked_second_moment_variance(ic)
    elif covariance_rule == "fold_evaluated":
        if cluster is not None and (partition is None or partition.cluster is None):
            raise ValueError(FOLD_PARTITION_REFUSAL)
        variance = (
            fold_evaluated_variance(ic, partition)
            if cluster_terms is None
            else terms_variance(cluster_terms.variance, ic.size)
        )
    elif covariance_rule == "centered":
        variance = curve_variance()
    else:
        raise ValueError(
            "covariance_rule must be 'centered', 'second_moment', 'policy_weighted', "
            f"'switched' or 'fold_evaluated'; got {covariance_rule!r}"
        )
    if partition is not None and covariance_rule != "fold_evaluated":
        raise ValueError(
            f"a validation partition needs covariance_rule='fold_evaluated'; got "
            f"{covariance_rule!r}"
        )
    if jackknife_record is not None and not jackknife_record.failed_refits:
        variance = jackknife_record.jackknife_variance + (
            0.0 if supplement is None else supplement.node_variance
        )
    if replicates is not None:
        node_part = 0.0 if supplement is None else supplement.node_variance
        if refit is None:
            # The rows where the curve of a projection coefficient is nonzero do not count its
            # design: the units that decide it are counted through the variance's own form.
            df = estimate_df(replicates, None if deciding else ic)
            if deciding:
                withheld, reference_df = replicate_reference(deciding, df)
                if withheld is not None and supplies_inference(inference):
                    inference = withheld
            else:
                reference_df = int(df) if df.is_integer() else df
            replicate_record = ReplicateVariance(
                design=replicates,
                route="linearized",
                influence_variance=curve_variance(),
                df=df,
            )
            variance = replicate_variance(ic, replicates) + node_part
        else:
            covariance, lam, failed = refit
            lam = np.asarray(lam, dtype=float).reshape(-1)
            if lam.size != len(covariance.names):
                raise ValueError(
                    f"the refit gradient has {lam.size} entries and the refit covariance has "
                    f"{len(covariance.names)} estimates"
                )
            replicate_record = ReplicateVariance(
                design=replicates,
                route="refit",
                influence_variance=curve_variance(),
                df=float("nan") if reference_df is None else float(reference_df),
                covariance=covariance,
                gradient=lam,
                failed_replicates=tuple(int(code) for code in failed),
            )
            variance = (
                replicate_variance(ic, replicates)
                if replicate_record.failed_replicates
                else replicate_record.refit_variance
            ) + node_part
    if folds is not None:
        replaced = (record, switched, supplement, jackknife_record, replicate_record)
        if covariance_rule not in ("centered", "fold_evaluated") or any(
            item is not None for item in replaced
        ):
            raise ValueError(
                "the covariance between folds of a learned rule adds to the curve variance only; "
                f"got covariance_rule={covariance_rule!r}"
            )
        folds = folds.at(variance)
        variance = folds.variance
    n_clusters = n if cluster is None else int(np.unique(cluster).size)
    inference = bounded_status(inference, float(psi), bounds)
    return ParameterEstimate(
        name=name,
        psi=float(psi),
        influence_curve=ic,
        variance=variance,
        positive_count=positive_count,
        n=n,
        n_clusters=n_clusters,
        scale=scale,
        alpha=alpha,
        log_psi=log_psi,
        covariance_rule=covariance_rule,
        inference=inference,
        reference_df=reference_df if supplies_inference(inference) else None,
        support=support,
        bounds=bounds,
        policy=record,
        node=supplement,
        folds=folds,
        jackknife=jackknife_record,
        replicate=replicate_record,
        rule_widened=rule_widened,
        outcome_family=outcome_family,
        range_interval=range_interval,
        curve_t_reference=curve_t_reference,
        skew_interval=skew_interval,
        switched=switched,
        partition=partition,
        centring=None if cluster is None or centring is None else np.asarray(centring, dtype=float),
        cluster_terms=cluster_terms,
        score_offset=float(score_offset),
        first_order_curve=first_order_curve,
        omission_centring=omission_centring,
        omitted_curve=omitted_curve,
        bound_ratio=bound_ratio,
        omission_error=omission_error,
        omission_reach=omission_reach,
        regret=regret,
    )


def _root(variance: float) -> float:
    """The standard error of a variance, ``nan`` when it is negative or not finite."""
    if not np.isfinite(variance) or variance < 0.0:
        return float("nan")
    return float(np.sqrt(variance))


def _median_adjusted_variance(points: FloatArray, variances: Sequence[float]) -> float:
    r"""The split-adjusted variance of one coordinate over repeated draws.

    :math:`\operatorname{median}_r\{\widehat\sigma_r^2 + (t_r - \tilde t)^2\}`, with
    :math:`t_r` the draws' values on the inference scale and :math:`\tilde t` their median
    (Chernozhukov et al. 2018, equation 3.14, for one coordinate).  :func:`median_estimates`
    and the one-name route of
    :func:`~cleverly.inference.results.median_covariance` both call it, so a one-name
    covariance equals the reported variance bit for bit.

    Parameters
    ----------
    points : ndarray
        The draws' values on the inference scale.
    variances : sequence of float
        The draws' variances on the same scale.

    Returns
    -------
    float
        The median of the adjusted variances.
    """
    median_point = float(np.median(points))
    return float(
        np.median(
            [
                variance + (point - median_point) ** 2
                for variance, point in zip(variances, points, strict=True)
            ]
        )
    )


def with_precedent_status(
    per_repeat: Sequence[Mapping[str, ParameterEstimate]],
) -> list[dict[str, ParameterEstimate]]:
    """Copies of the draws, each estimate re-stamped with the precedent of its draws.

    A longitudinal parameter can take a parameter status in one draw and not in another,
    because a node regression can read a constant target in one draw's training rows only.
    :func:`median_estimates` refuses such a mix.  This function stamps every draw's estimate
    of a name with :func:`~cleverly._inference_status.precedent_status` over that name's
    draws, so a parameter that withholds inference in any draw withholds it in the median.
    A re-stamped estimate that supplies no inference loses its Student t reference, as
    :func:`make_estimate` drops it, and takes the support record of a draw that holds the
    precedent status, because a record reads the final status.  That record is right for an
    estimate whose record follows from its own status; a derived estimate whose inputs are
    withheld in different draws needs its inputs harmonized first, as
    :class:`~cleverly.longitudinal.LongitudinalResult` does.  The inputs are not changed.

    Parameters
    ----------
    per_repeat : sequence of mappings
        One estimate mapping per draw.

    Returns
    -------
    list of dict
        One re-stamped estimate mapping per draw, in the input order.
    """
    out = [dict(report) for report in per_repeat]
    names = {name for report in per_repeat for name in report}
    for name in names:
        parts = [report[name] for report in per_repeat if name in report]
        statuses = {part.inference for part in parts}
        if len(statuses) < 2:
            continue
        stamp = precedent_status(statuses)
        support = _record_of(parts, stamp)
        for report in out:
            if name in report and report[name].inference != stamp:
                estimate = report[name]
                report[name] = replace(
                    estimate,
                    inference=stamp,
                    design_status=status_before(estimate, stamp),
                    reference_df=estimate.reference_df if supplies_inference(stamp) else None,
                    deciding_df=estimate.deciding_df if supplies_inference(stamp) else None,
                    support=support,
                )
    return out


def _record_of(parts: Sequence[ParameterEstimate], status: str) -> Support:
    """The support record of the first draw that holds ``status``.

    A support record reads the final status (:func:`~cleverly._support.support_for`): a
    withheld status needs the row's point kind, a shown one its Wald kind.  A draw restamped
    to the precedent status therefore takes the record of a draw that already holds it.  The
    precedent is one of the draws' statuses, so such a draw exists.
    """
    return next(part.support._ordinary for part in parts if part.inference == status)


def restamp_parameter_statuses(
    per_repeat: Sequence[Mapping[str, ParameterEstimate]],
) -> list[dict[str, ParameterEstimate]]:
    """Give every draw of an estimand the precedent of its draws' parameter statuses.

    A parameter status (:data:`~cleverly._inference_status.PARAMETER_STATUSES`) belongs to
    one estimate of one draw, such as an arm whose stacked curve failed on that draw's
    split. The median over draws reads every draw, so it takes the status of the most
    restrictive draw. An estimate holds a parameter status only beside a fit status that
    shows its interval (:func:`stamp_inference`), so the restamp applies when every other
    draw of the estimand reports that one fit status. Draws with different fit statuses keep
    them, and :func:`median_estimates` refuses the combination: that guard finds a real
    defect.

    The order of the stamps on a repeated fit is this restamp, then the median. A support
    record reads the final status and is stamped on each draw before the restamp, so a
    restamped estimate takes the record of a draw that already holds the precedent status.
    Draws that already hold it keep their own records, so the median still refuses draws
    whose records differ for another reason.

    Parameters
    ----------
    per_repeat : sequence of mappings
        One estimate mapping per draw.

    Returns
    -------
    list of dict
        The draws, with each restamped estimate replaced. The input is not changed.
    """
    out = [dict(report) for report in per_repeat]
    if len(out) < 2:
        return out
    shared = [name for name in out[0] if all(name in report for report in out)]
    for name in shared:
        for report in out:
            part = report[name]
            if part._restored and not part._adaptive_checked:
                report[name] = replace(part, inference=part._derived_inference)
        statuses = [report[name].inference for report in out]
        if not any(status in PARAMETER_STATUSES for status in statuses):
            continue
        fit_level = {status for status in statuses if status not in PARAMETER_STATUSES}
        if len(fit_level) > 1 or not all(supplies_inference(status) for status in fit_level):
            continue
        status = precedent_status(statuses)
        support = _record_of([report[name] for report in out], status)
        for report in out:
            if report[name].inference != status:
                report[name] = replace(
                    report[name],
                    inference=status,
                    design_status=status_before(report[name], status),
                    support=support,
                )
    return [_one_reference_kind(report, out, shared) for report in out]


def _one_reference_kind(
    report: Mapping[str, ParameterEstimate],
    draws: Sequence[Mapping[str, ParameterEstimate]],
    names: Sequence[str],
) -> dict[str, ParameterEstimate]:
    """``report`` with the support of each projection estimate read at one reference kind.

    Few units can decide a coefficient in one draw and enough of them in another, so one draw's
    record licenses a t interval and the other's a normal one. The median reads the smallest
    degrees of freedom of the draws, so it takes the record of the draw that holds them.
    """
    out = dict(report)
    for name in names:
        parts = [draw[name] for draw in draws]
        read = [part.stamped_df for part in parts if part.stamped_df is not None]
        if not all(part.deciding for part in parts) or not 0 < len(read) < len(parts):
            continue
        fewest = min(
            (part for part in parts if part.stamped_df is not None),
            key=lambda part: cast("float", part.stamped_df),
        )
        out[name] = replace(out[name], support=fewest.support._ordinary)
    return out


def same_centring(first: FloatArray | None, second: FloatArray | None) -> bool:
    """Whether two centring masses hold the same values, ``None`` read as one per row.

    Parameters
    ----------
    first : ndarray or None
        ``(n,)`` a centring mass.
    second : ndarray or None
        ``(n,)`` a centring mass.

    Returns
    -------
    bool
        ``True`` when they agree at every row.
    """
    if first is second:
        return True
    if first is None or second is None:
        held = first if second is None else second
        return bool(np.all(np.asarray(held) == 1.0))
    return bool(np.array_equal(first, second))


def _central_mass(
    central: Sequence[ParameterEstimate],
) -> tuple[FloatArray | None, ClusterTerms | None]:
    """The centring mass or the cluster terms of the central draws' mean curve.

    The mass reads the design and not the split, so the draws share it. Terms are linear in
    the curve, so the mean curve's are the draws' mean. Central draws that disagree, one of
    them carrying a boundary-node record, say, keep one per row.
    """
    terms = [part.cluster_terms for part in central if part.cluster_terms is not None]
    if terms:
        if len(terms) < len(central):
            return None, None
        return None, ClusterTerms(
            np.asarray(np.mean([item.variance for item in terms], axis=0), dtype=float),
            np.asarray(np.mean([item.band for item in terms], axis=0), dtype=float),
        )
    first = central[0].centring
    return (first if all(same_centring(first, part.centring) for part in central) else None), None


def _central_draws(points: FloatArray) -> IntArray:
    """The draw at the median point, or the two central draws of an even count."""
    order = np.argsort(points, kind="stable")
    middle = len(order) // 2
    return np.asarray(
        order[middle : middle + 1] if len(order) % 2 else order[middle - 1 : middle + 1]
    )


def median_estimates(
    per_repeat: Sequence[Mapping[str, ParameterEstimate]],
) -> dict[str, ParameterEstimate]:
    r"""Combine repeated cross-fitting estimates by their median.

    Each entry is one complete draw of the cross-fitting split. The point estimate is
    the median over draws on each estimate's inference scale: the log scale for a ratio,
    the transform's scale for an estimate with a ``transform``, and the reported scale
    otherwise. A transformed estimate reports ``transform.inverse`` of that median and keeps
    its transform. The variance follows Chernozhukov et al. (2018, equation 3.14) and zEpid's
    repeated cross-fit TMLE implementation, on the same scale:

    .. math::

        \widetilde\sigma^2 = \operatorname{median}_r\left\{
        \widehat\sigma_r^2 + (\widehat t_r - \widetilde t)^2\right\}.

    This rule includes within-draw uncertainty and between-draw displacement. For an odd
    repeat count, the reported marginal influence curve comes from the draw at the median
    point. For an even count, it is the mean of the two central draws' curves. The curve
    supports marginal diagnostics, and it carries the draws' centring mass, which a band's
    degrees of freedom and a joint covariance read. Each draw includes its own allowance
    for unseen outcomes before adding displacement. With several decisions the median
    of the split multipliers determines the flag independently. Eligible differences
    use skew widening when every split does. The central curve supplies skewness.

    A draw whose estimate holds a parameter status passes it to the median
    (:func:`restamp_parameter_statuses`). Draws that declare different fit statuses for one
    estimate raise.

    Parameters
    ----------
    per_repeat : sequence of mappings
        One estimate mapping per draw. A one-element sequence returns its input unchanged.

    Returns
    -------
    dict
        Median-combined estimates for names present in every draw.

    Raises
    ------
    ValueError
        When the draws of one name declare different covariance rules, inference statuses
        or transforms, or a draw carries an allowance for regret.
    """
    if not per_repeat:
        raise ValueError("median_estimates needs at least one repeat")
    if len(per_repeat) == 1:
        return dict(per_repeat[0])
    per_repeat = restamp_parameter_statuses(per_repeat)

    shared = [name for name in per_repeat[0] if all(name in report for report in per_repeat)]
    # Every name of any repeat, in first-seen order: a name a later repeat adds is dropped
    # as surely as one a later repeat lacks.
    seen = list(dict.fromkeys(name for report in per_repeat for name in report))
    dropped = [name for name in seen if name not in shared]
    if dropped:
        # Silence here would report a median over a subset of the draws under the same
        # name as a median over all of them.
        _warn(
            f"{', '.join(dropped)} was estimated in some cross-fitting repeats but not "
            "in all of them (a draw whose targeting step failed, or a fold with no "
            "units in the conditioning arm), so it is omitted from the median report "
            "rather than combined over fewer draws than the rest.",
            UserWarning,
            stacklevel=2,
        )

    out: dict[str, ParameterEstimate] = {}
    for name in shared:
        parts = [report[name] for report in per_repeat]
        if any(part.regret is not None for part in parts):
            raise ValueError(
                f"{name} carries an allowance for regret, which the median over draws does "
                "not combine; a learned-rule fit reports the mean over its splits"
            )
        rules = {part.covariance_rule for part in parts}
        if len(rules) != 1:
            raise ValueError(
                f"{name} declares different covariance rules {sorted(rules)} across "
                "repeats; a median over draws needs one rule"
            )
        if rules == {"policy_weighted"}:
            # A fit with variance="policy_weighted" is in sample, so it has one draw.
            raise ValueError(
                f"{name} reads the policy-weighted variance, which is defined for one "
                "in-sample draw; a median over draws does not combine it"
            )
        statuses = {part.inference for part in parts}
        if len(statuses) != 1:
            raise ValueError(
                f"{name} declares different inference statuses {sorted(statuses)} across "
                "repeats; a median over draws is inferential output or it is not, and "
                "combining the two would report one draw's refusal under another's name"
            )
        transforms = {None if part.transform is None else part.transform.name for part in parts}
        if len(transforms) != 1:
            shown = sorted(str(value) for value in transforms)
            raise ValueError(
                f"{name} declares different transforms {shown} across repeats; a median "
                "over draws needs one inference scale"
            )
        transform = parts[0].transform
        supports = {part.support._ordinary for part in parts}
        if len(supports) != 1:
            raise ValueError(
                f"{name} carries different support records across repeats; a median over "
                "draws estimates one configuration, and combining two would label the median "
                "with one draw's evidence"
            )
        scale = parts[0].scale
        log_psi: float | None = None
        if transform is not None:
            # The transform's scale is the inference scale, so the median and the
            # displacement are taken there and the reported value is mapped back.
            points = np.asarray([part.inference_value for part in parts], dtype=float)
            median_point = float(np.median(points))
            psi = float(transform.inverse(median_point))
        elif scale == "ratio":
            # ``points`` and ``median_point`` are on the reporting scale, which for a
            # ratio is the log scale.  The displacement term below reads them, so a ratio
            # gets its between-draw spread in log units and not in ratio units.
            points = np.asarray([part.log_psi for part in parts], dtype=float)
            median_point = float(np.median(points))
            log_psi = median_point
            psi = float(np.exp(median_point))
        else:
            points = np.asarray([part.psi for part in parts], dtype=float)
            median_point = float(np.median(points))
            psi = median_point

        central = _central_draws(points)
        influence_curve = np.mean(
            [np.asarray(parts[int(index)].influence_curve, dtype=float) for index in central],
            axis=0,
        )
        # The curve is the central draws' average, so its mean by construction is too.
        score_offset = float(np.mean([parts[int(index)].score_offset for index in central]))
        variance = _median_adjusted_variance(points, [part._split_variance for part in parts])
        added = any(part._added for part in parts)
        base = (
            _median_adjusted_variance(points, [part.variance for part in parts]) if added else None
        )
        checked = all(part._checked_difference for part in parts)
        flagged = (
            parts[0].supplies_inference
            and any(part._hidden for part in parts)
            and _over_limit(float(np.median([part._hidden_factor for part in parts])))
        )
        # An addition enters its split's variance even when the median stays quiet.
        policy = sum(part._policy_added for part in parts)
        # A restored split licenses only the original difference, even
        # when another split needed no allowance.
        restored = [part for part in parts if part._restored]
        centring, terms = _central_mass([parts[int(index)] for index in central])
        omitted = [parts[int(index)].omitted_curve for index in central]
        errors = [part.omission_error for part in parts if part.omission_error is not None]
        decider = deciding_draw(parts)
        # Too few units in one split withhold the median, which then has no reference.
        undecided = parts[0].inference == FEW_DECIDING_UNITS_STATUS
        out[name] = ParameterEstimate(
            name=name,
            psi=psi,
            influence_curve=np.asarray(influence_curve, dtype=float),
            variance=variance,
            positive_count=parts[0].positive_count,
            n=parts[0].n,
            n_clusters=parts[0].n_clusters,
            scale=scale,
            alpha=parts[0].alpha,
            log_psi=log_psi,
            # The stored variance is the median-adjusted rule above under either
            # declaration. The declared rule still decides how covariance reads the curve.
            covariance_rule=parts[0].covariance_rule,
            inference=parts[0].inference,
            transform=transform,
            reference_df=None if undecided else minimum_reference_df(parts),
            deciding=tuple(record for part in parts for record in part.deciding)
            if all(part.deciding for part in parts)
            else (),
            deciding_df=None
            if undecided
            else min(
                (part.deciding_df for part in parts if part.deciding_df is not None), default=None
            ),
            design_df=min(
                (part.design_df for part in parts if part.design_df is not None), default=None
            ),
            design_status=precedent_status(
                part.design_status or "influence_curve" for part in parts
            )
            if undecided or parts[0].inference == UNSEEN_HISTORY_STATUS
            else None,
            cautions=annotations_for.repeated(parts),
            assumptions=annotations_for.notes(parts),
            support=parts[0].support._ordinary,
            _pooled=True,
            # False records a checked split contrast even when all additions
            # vanish. It still uses the skew correction on its inference scale.
            _split_added=added if added or checked or any(p._contrast for p in parts) else None,
            _split_base=base,
            _split_policy_added=(
                flagged if any(p._several_decisions for p in parts) else 2 * policy >= len(parts)
            ),
            _split_implicit=checked and not any(p._contrast for p in parts),
            _split_adaptive=all(p._adaptive_checked for p in parts),
            _event_hits=_event_union(parts),
            _event_df=min(
                (part._event_df for part in parts if part._event_df is not None), default=None
            ),
            _level_hits=tuple(hit for part in restored for hit in part._level_hits),
            _level_loss=restored[0]._level_loss if restored else None,
            _inherited_flag=_MEDIAN_REASON if flagged else "",
            bounds=parts[0].bounds,
            outcome_family=parts[0].outcome_family,
            curve_t_reference=all(part.curve_t_reference for part in parts),
            skew_interval=checked or all(part.skew_interval for part in parts),
            _static_rr=all(part._static_rr and part.n_clusters == part.n for part in parts),
            rule_widened=any(part.rule_widened for part in parts),
            score_offset=score_offset,
            # Every draw shares one replicate design, so the median carries the record and
            # its contrasts, covariance and band read the replicate operator.
            replicate=parts[0].replicate,
            centring=centring,
            cluster_terms=terms,
            propensity_calibration=_median_calibration(parts),
            _unspecified_contrast=any(
                part._unspecified_contrast and part.components is None for part in parts
            ),
            sampled_clusters=parts[0].sampled_clusters,
            first_order_curve=None
            if parts[0].first_order_curve is None
            else np.mean([np.asarray(parts[int(i)].first_order_curve) for i in central], axis=0),
            omission_centring=parts[0].omission_centring,
            omitted_curve=None
            if all(curve is None for curve in omitted)
            else np.mean(
                [np.zeros_like(influence_curve) if curve is None else curve for curve in omitted],
                axis=0,
            ),
            bound_ratio=None if decider is None else decider.bound_ratio,
            # A function of the median reads the largest error of a draw.
            omission_error=max(errors, default=None),
            omission_reach=None if decider is None else decider.omission_reach,
        )
    return out


def _median_calibration(parts: Sequence[ParameterEstimate]) -> PropensityCalibration | None:
    """The median shift and the largest weight ratio of the draws, ``None`` where one has none."""
    records = [
        part.propensity_calibration for part in parts if part.propensity_calibration is not None
    ]
    if len(records) != len(parts):
        return None
    return PropensityCalibration(
        float(np.median([record.shift for record in records])),
        max(record.max_weight_ratio for record in records),
    )


def _expect(submodel: Submodel, group: str) -> None:
    """Refuse a submodel from the wrong group.

    Every curve here reads a fluctuation built for one score equation, and reading the
    wrong one would not raise on its own -- the shapes line up and the arithmetic would
    quietly answer for a different parameter.  Hence a guard at the top of each, and
    hence one function rather than the eight copies of the same two lines it replaces.
    """
    if submodel.group != group:
        raise ValueError(f"expected the {group!r} submodel; got {submodel.group!r}")


def _initial_residual(
    outcome: FloatArray, initial: FloatArray, observed: BoolArray | None
) -> FloatArray:
    """``Y - Qbar`` at the observed rows from an initial fit's predictions, zero elsewhere."""
    y = np.asarray(outcome, dtype=float).reshape(-1)
    q = np.asarray(initial, dtype=float).reshape(-1)
    if q.shape != y.shape:
        raise ValueError(f"the initial predictions have shape {q.shape}; expected {y.shape}")
    residual = y - q
    if observed is None:
        return residual
    return np.where(np.asarray(observed, dtype=bool), residual, 0.0)


def _residual(outcome: FloatArray, targeted: InitialFit, observed: BoolArray | None) -> FloatArray:
    r"""``Delta * (Y - Q*(A, W))`` on the scaled outcome scale."""
    y = np.asarray(outcome, dtype=float).reshape(-1)
    residual = y - targeted.observed
    if observed is None:
        return residual
    return np.where(np.asarray(observed, dtype=bool), residual, 0.0)


class ArmMean(NamedTuple):
    r"""One counterfactual mean :math:`E[Y(a)]` and its influence curve.

    Both on the *scaled* outcome scale; :meth:`~cleverly.targets.TargetContext.finish`
    maps back.

    Also the carrier for the other things a fluctuation produces one of per parameter: a
    working model's coefficients (:func:`msm_coefficients`) and the conditional effects
    (:func:`att_estimate`).  What is shared is the shape -- an estimate and the curve it
    is entitled to -- which is all anything downstream reads.
    """

    psi: float
    influence_curve: FloatArray
    #: The curve's sample mean by construction, which
    #: :attr:`ParameterEstimate.score_offset` carries; zero but for a continuous dose's
    #: working-model coefficients (:func:`msm_coefficients`) and for a projection's corrected
    #: curve, whose mean is the score its solved equations leave plus what the correction adds.
    offset: float = 0.0
    #: What decides a projection's coefficient, for a curve that carries the leverage correction.
    deciding: DecidingCombination | None = None
    #: The natural course uses the residual from its own outcome update.
    residual: FloatArray | None = None
    #: Predictions at received treatment from the natural-course solve.
    surface: FloatArray | None = None


def natural_course_mean(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray,
) -> ArmMean:
    r"""The MAR natural-course mean and efficient influence curve.

    .. math::

        \hat\psi = P_n m^*(A,W), \qquad
        D^*(O) = \frac{\Delta}{\pi(A,W)}\{Y-m^*(A,W)\}+m^*(A,W)-\psi.

    No treatment mechanism appears: the plug-in integrates over the empirical joint
    distribution of ``(A, W)`` rather than substituting a fitted treatment law.
    """
    _expect(submodel, "natural_course")
    w = np.asarray(weights, dtype=float).reshape(-1)
    prediction = np.asarray(targeted.observed, dtype=float)
    psi = float(np.average(prediction, weights=w))
    residual = _residual(outcome, targeted, observed)
    return ArmMean(
        psi,
        w * (submodel.observed[:, 0] * residual + prediction - psi),
        residual=residual,
        surface=prediction,
    )


def counterfactual_means(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray | None = None,
    corrections: Mapping[float, FloatArray] | None = None,
) -> dict[float, ArmMean]:
    r"""Every counterfactual mean and its influence curve, keyed by arm.

    .. math::

        \hat\Psi_a = \frac1n \sum_i \bar Q^*(a, W_i),
        \qquad
        D_a^*(O) = h_a(A, W)\,\{Y - \bar Q^*(A, W)\} + \bar Q^*(a, W) - \Psi_a

    A mapping rather than the ``(psi1, IC1, psi0, IC0)`` tuple this used to return: the
    four-tuple could not describe a third arm, and unpacking it was the last thing in the
    estimand layer that counted the arms.

    ``submodel`` must be the *unweighted* mean submodel even when the fluctuation was fit
    in weighted form: the influence curve is defined by the true clever covariate, not by
    the reparameterisation used to fit it.

    ``corrections`` are :func:`reduced_corrections`' :math:`D^*_Q + D^*_g`, **subtracted**,
    for a fit that solved the doubly-robust equations.  ``None`` -- every fit that did not --
    leaves the expression below untouched character for character, which matters: see the
    comment on the sum.  The subtraction cannot move :math:`\hat\Psi`, since the targeting
    drove all three empirical means to zero; what it moves is the variance, which is the
    whole of what that variant buys.
    """
    _expect(submodel, "mean")
    w = np.asarray(weights, dtype=float).reshape(-1)
    residual = _residual(outcome, targeted, observed)

    out: dict[float, ArmMean] = {}
    for arm in targeted.levels:
        prediction = targeted.arms[arm]
        psi = float(np.average(prediction, weights=w))
        # Summed in this association deliberately.  Splitting the bracket to reuse
        # ICParts here would be mathematically identical and would change the last bit of
        # every influence curve, because floating-point addition is not associative. The
        # decomposition is a diagnostic (`counterfactual_mean_parts`); the estimation path
        # keeps the arithmetic its regression fixtures were built against.
        if corrections is None:
            out[arm] = ArmMean(psi, w * (submodel.column_for(arm) * residual + prediction - psi))
        else:
            out[arm] = ArmMean(
                psi,
                w
                * (
                    submodel.column_for(arm) * residual
                    + prediction
                    - psi
                    - np.asarray(corrections[arm], dtype=float)
                ),
            )
    return out


def reduced_corrections(
    outcome: FloatArray,
    targeted: InitialFit,
    treatment: FloatArray,
    reduced: Any,
    propensity: FloatArray,
    *,
    bounds: tuple[float, float],
    guard: tuple[str, ...],
) -> dict[float, FloatArray]:
    r""":math:`D^*_Q + D^*_g` per arm, the terms doubly-robust inference subtracts.

    .. math::

        D^*_g &= \frac{Q_r(a, W)}{g^*(a|W)}\,\{1_a - g^*(a|W)\} \\
        D^*_Q &= 1_a\,\frac{g_{r,2}(a|W)}{g_{r,1}(a|W)}\,\{Y - \bar Q^*(a, W)\}

    The second display is the default univariate form.  The bivariate construction uses
    :math:`D^*_Q=1_a(g_r-g^*)/(g^*g_r)\{Y-\bar Q^*\}` instead; the mechanism correction is
    unchanged.

    Randomized missing-outcome fits do not enter this two-correction function. They use
    :func:`missing_outcome_correction_parts`, which keeps the paper's treatment,
    observation and outcome blocks separate.

    In either setting the reported curve is :math:`D^* - D^*_Q - D^*_g`.  **Minus**, both
    of them: that is
    what ``drtmle`` computes and what Theorem 1 derives (see below), and a sum is the
    plausible transcription error.  Since the
    targeting drove all three empirical means to zero, the combination cannot move the point
    estimate however the signs go -- it moves only the variance, so nothing that reports
    :math:`\hat\Psi` can catch getting this wrong.  ``tests/unit/test_influence_drtmle.py``
    carries the sign as a negative control at deliberately wrong nuisances, which is the
    only place it is visible: at the truth :math:`Q_r` and the outcome-correction numerator
    vanish row by row and the reported curve *equals* :math:`D^*` array for array.

    **Validity is not efficiency.**  Under misspecification the canonical gradient at
    :math:`P_0` is still :math:`D^*`; what this subtraction leaves is the **estimator's**
    asymptotic influence function at the nuisance limits, and the estimator is generally not
    efficient there.  So a doubly-robust interval is not a narrower one and not an efficient
    one.  With one nuisance wrong it is valid only in the cases
    ``docs/technical-reference/dr-tmle/theorem.md`` lists.  When both nuisances are
    consistent, :math:`Q_r` and the outcome-correction numerator converge to zero and the
    curve approaches the efficient curve.  At the true nuisance functions, both corrections
    vanish row by row.
    Worth saying explicitly because the numbers invite the opposite reading -- in the guide's
    own worked example the corrected standard error is the smaller of the two.

    **The sign was challenged and the challenge is answered.**  The 2016 working paper's §3.1
    *display* defines the mechanism-side correction with a leading minus,
    :math:`D_A = -Q_r/g\,(A - g)`, and Theorem 1 subtracts :math:`D_A` -- which read together
    would make the theorem's curve :math:`D^* + Q_r/g\,(A - g)`, the opposite of this
    function's. The sign discrepancy is **resolved in favour of this implementation** on
    the paper's own appendices: each derives its block as
    :math:`P_0[\text{term}] = -(P_n - P_0)D + P_n D + (\text{second order})`, an identity
    satisfiable only with :math:`D` equal to the **positive** term, so appendix A forces
    :math:`D_A = +Q_r/g\,(A - g)` and appendix B forces :math:`D_Y` to be the positive
    quantity below.  Theorem 1's own :math:`\sigma^2_n = P_n\{D^* - D_A - D_Y\}^2` is then
    exactly what this function's caller computes.  The paper also prints :math:`D_Y` twice
    with two signs, which is the other reason not to settle it from a display.
    ``tests/unit/test_theorem_drtmle.py`` checks the appendix step that fixes the
    orientation, and pins these arrays against the theorem's terms;
    ``docs/technical-reference/dr-tmle/theorem.md`` carries the argument.

    The published 2017 article confirms both corrected TMLE constructions; the sign adjudication
    still rests on the explicit appendix identity plus exact-law arithmetic rather than on a
    second transcription of the same formula.

    **And the decomposition is now pinned against a perturbation of the law**, which is the
    check every other estimand in this package gets and the one this variant could not have
    until a fixture was made wrong on purpose.  In each half of the union model -- one
    nuisance consistent, the other a declared constant -- with the reduced regressions
    saturated, the corrected curve *is* the efficient influence function row for row:

    .. math::

        \frac{1}{g_1} - \frac{g_{r,2}}{g_{r,1}} = \frac{1}{g_0},
        \qquad
        D^* (\bar Q^*, g_0) - D^*_g = D^*(\bar Q_0, g_0),

    the second because the :math:`\bar Q^*` in the residual and the one inside
    :math:`Q_r = \bar Q_0 - \bar Q^*` cancel.  The identity holds because the consistent
    nuisance separates every cell of ``tests/discrete_law.py``.  On a continuous law the
    conditioning term of ``docs/technical-reference/dr-tmle/theorem.md`` can remain
    (``tests/unit/test_conditioning_remainder_drtmle.py``).
    ``tests/unit/test_influence_gateaux_drtmle.py`` checks the identity against
    ``tests/discrete_law.py``'s complex-step derivative -- from a real fit as well as from
    longhand, at ``rtol=0``.  A flipped sign misses by ``0.55`` to ``2.8`` against a
    ``1e-12`` window, which was watched rather than argued.

    And note exactly what the reference to ``drtmle`` is: **no number this package produces
    has been compared against that package's, and none will be.**  There is no cross-language
    test here or in CI and none is planned.  So "what that package computes" is a statement
    about a formula read out of its source -- **provenance** -- and not about agreement with
    anything it returns.  That is a decision and not a gap: both implementations descend from
    one source, so agreement would be evidence about the transcription and blind to exactly
    the error above, which is why the sign was settled by the appendices instead.
    ``docs/architecture-invariants.md``, *Validation and evidence*, carries the reasoning for
    using independent validation and the condition that would reopen it.

    **The two terms are built by** :func:`reduced_correction_parts` **and added here**, so
    that :func:`~cleverly.validation.drtmle.correction_check` takes each one's empirical
    mean from this expression rather than from a second copy of it.  A second copy is how
    an identity check comes to agree with a curve neither of them is.  A fit reaches the
    sum through :meth:`CorrectionParts.total` rather than through this function, which is
    where the two terms are also reported apart; this is the sum written down once.

    **One correction per equation the fit actually solved**, which is what ``guard`` selects
    and is the crossing ``guard=`` has everywhere else: :math:`D^*_g` is equation (9)'s, the
    one the ``"Q"`` guard adds, and :math:`D^*_Q` is equation (10)'s, the one ``"g"`` adds.
    A fit guarding one nuisance subtracts one term. Subtracting both would leave the unsolved
    equation's arbitrary mean in the curve, measured at
    :math:`2.8\times10^{-3}` on a ``guard=("g",)`` fit against a :math:`7.7\times10^{-6}` bar
    with **no** row clipped, so it is not the bounded-mechanism centring defect in another
    guise. The derivation was
    already in the repository -- ``tests/unit/test_remainder_drtmle.py`` adds each correction
    only under the guard whose equation removes it, and shows that two guards over-correct on
    an exact law; ``tests/unit/test_drtmle_fit.py`` fits one end to end.  ``DRTMLE``'s own
    default is both guards, so the ordinary fit is unaffected.

    Parameters
    ----------
    targeted, propensity:
        The **targeted** regression and the targeted :math:`g^*(a_1 \mid W)` as an ``(n,)``
        array, both as the alternation left them.  Reading the initial mechanism here would
        report a curve for a fit nobody ran, since the equations were solved at the tilted
        one.
    reduced:
        The :class:`~cleverly.estimators.reduced.ReducedSet` the equations were finally
        solved against -- the refit, not the fit's own.  Typed loosely to keep this module
        free of :mod:`cleverly.estimators`, which imports it.
    bounds:
        The same mechanism truncation the clever covariates divided by.
    guard:
        Which of the two extra equations this fit solved, in ``DRTMLE.guard``'s vocabulary,
        and so which corrections belong in its curve.  **Required, with no default**, which
        is the point: an earlier caller did not pass this, and a default of both would
        make that caller's mistake the fallback for the next one.
    """
    return reduced_correction_parts(
        outcome,
        targeted,
        treatment,
        reduced,
        propensity,
        bounds=bounds,
        guard=guard,
    ).total()


@dataclass(frozen=True)
class CorrectionParts:
    r"""The two corrections kept apart, plus what the mechanism truncation absorbed.

    :func:`reduced_corrections` is the sum of the first two and is what the reported curve
    subtracts.  They are built here rather than there so that
    :func:`~cleverly.validation.drtmle.correction_check` can take each one's empirical mean
    **from the same expression the curve carries** -- an identity checked against a second
    implementation of the same formula is not an identity, and this is the one class of
    defect that check exists to catch.

    Attributes
    ----------
    d_g, d_q:
        Rowwise :math:`D^*_g(a)` and :math:`D^*_Q(a)` per arm, on the ``[0, 1]`` scaled
        outcome that :math:`Q_r` and the fluctuation's residual both live on.
    clip_bias:
        Rowwise :math:`Q_r(a, W)/g^b(a|W)\,\{g(a|W) - g^b(a|W)\}` per arm -- the quantity
        called :math:`B_{clip}`, in the orientation that expression defines it in.
        It is **exactly** the difference between the mechanism score the
        alternation solves, at the raw tilted :math:`g^*`, and the mean of the
        :math:`D^*_g` above, which truncates :math:`g^*` in its residual as well as in its
        denominator -- *negated*, since the residual is
        :math:`1_a - g` in one and :math:`1_a - g^b` in the other:

        .. math::

            P_n[w\,D^*_g] - S_g^{\text{stored}} = P_n[w\,B_{clip}]

        Zero on every row the bound leaves alone, so its mean is zero whenever nothing
        clips.  It is a diagnostic and not a correction: nothing subtracts it.

        **It is now zero on every fit**, and that is the intended convention rather than a broken
        column. :func:`~cleverly.fluctuation.mechanism.solve_bounded_mechanism` runs at the
        ``DRTMLE``
        call sites, so the mechanism the alternation carries forward is already truncated
        and there is no second array left for this to measure the distance to.  What still
        varies between draws, and what a fixture is chosen on, is
        :attr:`~cleverly.validation.drtmle.CorrectionRow.margin`.
    clipped:
        Which rows the mechanism truncation binds on. Empty on every converged bounded fit for the
        same reason: a converged bounded tilt lies inside the bounds.  On record because
        "the identity holds" was uninformative on a draw where the bound never bit -- the
        degeneracy that hid the centring mismatch -- and because zero here is now the
        assertion that the bounded convention is active.
    guard:
        Which equations the fit solved, and so which of the two terms :meth:`total` puts in
        the curve.  **Both arrays are built whatever it says**, because the term a fit does
        *not* subtract is exactly what
        :func:`~cleverly.validation.drtmle.correction_check` reports as a diagnostic -- and
        it has to come from this expression rather than from a second copy of it, for the
        reason above.  It travels here rather than being read off the fluctuation twice, so
        that :func:`~cleverly.estimators.tmle.correction_parts` is the one place the guard
        is copied off the record and the curve and the check cannot select differently.
    """

    d_g: dict[float, FloatArray]
    d_q: dict[float, FloatArray]
    clip_bias: dict[float, FloatArray]
    clipped: BoolArray
    guard: tuple[str, ...]
    d_a: dict[float, FloatArray] | None = None
    d_m: dict[float, FloatArray] | None = None
    d_y: dict[float, FloatArray] | None = None

    def total(self) -> dict[float, FloatArray]:
        """What the curve subtracts: one correction per equation :attr:`guard` solved.

        :math:`D^*_Q + D^*_g` under both guards, and under both alone -- the ``"Q"`` guard
        is what adds equation (9), so it is what puts :math:`D^*_g` here, and ``"g"`` adds
        equation (10) and puts :math:`D^*_Q` here.  Membership rather than equality, since
        ``DRTMLE`` validates the guard's contents and not its order.

        The both-guards line below is character for character the single expression this
        replaced.  Re-associating it -- through ``sum()``, or a comprehension over a list
        of terms -- moves the last bit of every ordinary doubly-robust curve, for the
        reason :func:`counterfactual_means` records about its own arithmetic.

        An empty guard **raises**.  Such a fit fits no reduced regressions at all and never
        reaches here; returning zeros would make it the plain estimator recovered by a
        branch, which is the thing ``DRTMLE._nuisances``' short circuit exists to avoid.
        """
        has_q, has_g = "Q" in self.guard, "g" in self.guard
        # Aliased rather than copied on the single-guard branches: nothing mutates what
        # this returns -- the curve subtracts it and `_slice_fit`'s sibling indexing copies.
        if has_q and has_g:
            return {arm: np.asarray(self.d_g[arm] + self.d_q[arm], dtype=float) for arm in self.d_g}
        if has_q:
            return {arm: np.asarray(self.d_g[arm], dtype=float) for arm in self.d_g}
        if has_g:
            return {arm: np.asarray(self.d_q[arm], dtype=float) for arm in self.d_g}
        raise ValueError(
            "a doubly-robust curve needs at least one guard; an empty guard fits no "
            "reduced regressions and must not reach the corrections at all"
        )


def reduced_correction_parts(
    outcome: FloatArray,
    targeted: InitialFit,
    treatment: FloatArray,
    reduced: Any,
    propensity: FloatArray,
    *,
    bounds: tuple[float, float],
    guard: tuple[str, ...],
    mechanism_index: FloatArray | None = None,
) -> CorrectionParts:
    """:func:`reduced_corrections`' two terms before they are added, and the clipping bias.

    A projection uses ``mechanism_index`` for the divisor of the mechanism correction
    and the returned probabilities for the residual. With declared probabilities the
    second correction is absent. Otherwise both terms are built whatever ``guard``
    says; it is :meth:`~cleverly.inference.influence.CorrectionParts.total` that selects,
    in the same association the single expression used, so the reported curve is unchanged
    to the last bit.

    **Complete-data fits only**, and there is no missing-outcome mask to pass: a fit with
    ``delta=`` and a non-empty guard builds the five reductions and goes to
    :func:`missing_outcome_correction_parts` instead, while an empty guard fits no
    reductions and forms no corrections at all.
    """
    y = np.asarray(outcome, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    raw = np.asarray(propensity, dtype=float)
    # The carrier rule: one column is the two-arm complement form.  A composite mechanism
    # arrives as ``(n, K)`` at every arm count, because its columns do not sum to one.
    if raw.ndim == 1:
        if len(reduced.arms) != 2:
            raise ValueError(f"a one-column mechanism requires two arms; got {list(reduced.arms)}")
        raw1 = raw.reshape(-1)
        g1 = bound(raw1, float(bounds[0]), float(bounds[1]))
        mechanism = {reduced.arms[0]: 1.0 - g1, reduced.arms[1]: g1}
        # The complement rather than a separately clipped array, exactly as
        # `Propensity.bounded` and `reduced_mechanism_covariate` take it.
        untruncated = {reduced.arms[0]: 1.0 - raw1, reduced.arms[1]: raw1}
        clipped = np.asarray(raw1 != g1, dtype=bool)
    else:
        if raw.shape != (y.size, len(reduced.arms)):
            raise ValueError(
                f"the targeted mechanism must be ({y.size}, {len(reduced.arms)}); got {raw.shape}"
            )
        bounded = bound(raw, float(bounds[0]), float(bounds[1]))
        mechanism = {arm: bounded[:, j] for j, arm in enumerate(reduced.arms)}
        untruncated = {arm: raw[:, j] for j, arm in enumerate(reduced.arms)}
        # Reduced **over the arms**, so this stays one bit per row as the binary branch's
        # is and as `clipped` is documented and reported: the arms are clipped column by
        # column here, and counting the cells would report "3800 row(s) of 2000" on a
        # three-armed fit whose bound binds on two arms at most rows.
        clipped = np.asarray((raw != bounded).any(axis=1), dtype=bool)
    gr = None if reduced.gr2 is None else reduced.bounded_gr1(bounds)

    d_g: dict[float, FloatArray] = {}
    d_q: dict[float, FloatArray] = {}
    clip_bias: dict[float, FloatArray] = {}
    if getattr(reduced, "n_terms", None) is not None:
        # A projection's set: one correction per arm and basis term, ``(n, p)`` per arm, each
        # weight already inside Q_{r,j} and g_{r,2,j} (P1 PR 3 plan, 2.1).
        residual = (y - np.asarray(targeted.observed, dtype=float))[:, None]
        for j, arm in enumerate(reduced.arms):
            indicator = (a == float(arm)).astype(float)[:, None]
            g_a = mechanism[arm][:, None]
            qr_terms = np.asarray(reduced.qr, dtype=float)[:, j, :]
            divisor = g_a if mechanism_index is None else mechanism_index[:, j, None]
            d_g[arm] = qr_terms / divisor * (indicator - g_a)
            clip_bias[arm] = qr_terms / divisor * (untruncated[arm][:, None] - g_a)
            if gr is None:
                continue
            ratio_terms = np.asarray(reduced.gr2, dtype=float)[:, j, :] / gr[:, j, None]
            d_q[arm] = indicator * ratio_terms * residual

        return CorrectionParts(d_g, d_q, clip_bias, clipped, tuple(guard))
    assert gr is not None
    for j, arm in enumerate(reduced.arms):
        # The residual and the mechanism have to denote the same event -- `mechanism` is
        # P(A = a | W), so the indicator is 1(A = a) and nothing else multiplies it.  A
        # mask on only one side is the canonical-source discrepancy that gated this
        # feature, and it is the reason `observed=` is not a parameter here.
        indicator = (a == float(arm)).astype(float)
        qr = np.asarray(reduced.qr, dtype=float)[:, j]
        d_g[arm] = qr / mechanism[arm] * (indicator - mechanism[arm])
        # The outcome residual is at the arm this row took, so the indicator already puts
        # it at `arm` and nothing further selects rows.
        if reduced.reduction == "univariate":
            ratio = np.asarray(reduced.gr2, dtype=float)[:, j] / gr[:, j]
        else:
            # van der Laan's bivariate correction and pinned R `eval_Dstar_Q`:
            # I(A=a) / gr * (gr-g) / g * (Y-Q).  `mechanism` is the same bounded
            # targeted margin used by the ordinary and Qr corrections.
            ratio = (gr[:, j] - mechanism[arm]) / (mechanism[arm] * gr[:, j])
        d_q[arm] = indicator * ratio * (y - targeted.observed)
        clip_bias[arm] = qr / mechanism[arm] * (untruncated[arm] - mechanism[arm])
    return CorrectionParts(d_g, d_q, clip_bias, clipped, tuple(guard))


def missing_outcome_correction_parts(
    outcome: FloatArray,
    targeted: InitialFit,
    treatment: FloatArray,
    observed: BoolArray,
    reduced: Any,
    propensity: FloatArray,
    missingness: FloatArray,
    *,
    g_bounds: tuple[float, float],
    missingness_bound: float,
    guard: tuple[str, ...],
) -> CorrectionParts:
    r"""The separate treatment, observation and outcome corrections in the paper.

    ``propensity`` is the targeted treatment mechanism in the shape the fit tilted it. At two
    arms it is ``g_1`` of the one shared tilt, and arm 0 takes the complement. Above two arms
    it is the ``(n, K)`` armwise mechanism, and each column is bounded separately.
    """
    y = np.asarray(outcome, dtype=float).reshape(-1)
    a = np.asarray(treatment, dtype=float).reshape(-1)
    delta = np.asarray(observed, dtype=float).reshape(-1)
    if len(reduced.arms) == 2:
        raw_g = np.asarray(propensity, dtype=float).reshape(-1)
        bounded_upper = bound(raw_g, float(g_bounds[0]), float(g_bounds[1]))
        g_a = np.column_stack([1.0 - bounded_upper, bounded_upper])
        clipped_g = np.asarray(raw_g != bounded_upper, dtype=bool)
    else:
        raw_k = np.asarray(propensity, dtype=float)
        if raw_k.shape != (y.size, len(reduced.arms)):
            raise ValueError(
                f"the targeted mechanism must be ({y.size}, {len(reduced.arms)}); got {raw_k.shape}"
            )
        g_a = bound(raw_k, float(g_bounds[0]), float(g_bounds[1]))
        # Reduced over the arms, so that `clipped` stays one bit per row, as in
        # `reduced_correction_parts`.
        clipped_g = np.asarray((raw_k != g_a).any(axis=1), dtype=bool)
    raw_m = np.asarray(missingness, dtype=float)
    g_m = bound(raw_m, float(missingness_bound), 1.0)
    gamma_a = reduced.bounded_gamma_a(g_bounds)
    gamma_m = reduced.bounded_gamma_m(missingness_bound)
    w2 = np.asarray(reduced.r_a, dtype=float) / (gamma_a * gamma_m)
    w2 += np.asarray(reduced.r_m, dtype=float) / gamma_m
    e = np.asarray(reduced.e, dtype=float)

    d_a: dict[float, FloatArray] = {}
    d_m: dict[float, FloatArray] = {}
    d_y: dict[float, FloatArray] = {}
    d_g: dict[float, FloatArray] = {}
    zeros: dict[float, FloatArray] = {}
    for j, arm in enumerate(reduced.arms):
        indicator = (a == float(arm)).astype(float)
        d_a[arm] = e[:, j] / g_a[:, j] * (indicator - g_a[:, j])
        d_m[arm] = indicator * e[:, j] / (g_a[:, j] * g_m[:, j]) * (delta - g_m[:, j])
        d_y[arm] = indicator * delta * w2[:, j] * (y - np.asarray(targeted.observed, dtype=float))
        d_g[arm] = np.asarray(d_a[arm] + d_m[arm], dtype=float)
        zeros[arm] = np.zeros_like(d_g[arm])
    clipped = np.asarray(clipped_g | np.any(raw_m != g_m, axis=1), dtype=bool)
    return CorrectionParts(
        d_g=d_g,
        d_q=d_y,
        clip_bias=zeros,
        clipped=clipped,
        guard=tuple(guard),
        d_a=d_a,
        d_m=d_m,
        d_y=d_y,
    )


def policy_means(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray | None = None,
    mixing: FloatArray | None = None,
    rows: BoolArray | None = None,
    terms: FloatArray | None = None,
) -> dict[float, ArmMean]:
    r"""Each policy's mean and influence curve, keyed by policy code.

    .. math::

        \hat\Psi_r = \frac1n \sum_i \bar Q^*\bigl(d_r(A_i, W_i), W_i\bigr),
        \qquad
        D_r^*(O) = h_r(A, W)\,\{Y - \bar Q^*(A, W)\}
                   + \bar Q^*\bigl(d_r(A,W), W\bigr) - \Psi_r

    **Why this is not** :func:`regime_means` **at the induced density.**  A shift
    :math:`d` induces the density :math:`g^d(b \mid w) = \sum_{a : d(a,w)=b} g(a \mid w)`,
    and the two parameters are equal:

    .. math::

        E[\bar Q(d(A,W), W)]
          = E_W\Bigl[\sum_a g(a \mid W) \bar Q(d(a,W), W)\Bigr]
          = E_W\Bigl[\sum_b g^d(b \mid W) \bar Q(b, W)\Bigr].

    The clever covariates are equal too, entry for entry.  The **influence curves are
    not**.  A regime's plug-in term is :math:`\sum_b g^d(b \mid W)\,\bar Q^*(b, W)`, a
    function of :math:`W` alone; a shift's is :math:`\bar Q^*(d(A,W), W)`, which reads the
    dose the unit actually received.  The two agree only in conditional expectation given
    :math:`W`, so their difference

    .. math::

        \bar Q^*(d(A,W), W) - E\bigl[\bar Q^*(d(A,W), W) \mid W\bigr]

    is mean zero given :math:`W` and uncorrelated with the regime curve -- the residual
    half of that curve is centred given :math:`(A, W)`, and its plug-in half is
    :math:`W`-measurable.  Hence the exact identity

    .. math::

        \operatorname{Var}(D^*_{\text{mtp}})
          = \operatorname{Var}(D^*_{\text{regime}})
          + \operatorname{Var}\bigl(\bar Q(d(A,W),W) - E[\bar Q(d(A,W),W) \mid W]\bigr).

    An MTP has variance at least as large as the known stochastic regime with the same mean.
    The added term is a conditional variance, and it is positive wherever the shift moves the
    dose -- the price of an intervention that reads the natural value of treatment.  So this
    must not delegate to :func:`regime_means`, and
    ``tests/unit/test_influence_gateaux_shift.py`` keeps a negative control that fails if
    someone later makes it.

    Arithmetically this *is* :func:`counterfactual_means` with the arm replaced by the
    shift: ``arm_columns`` is populated for the ``mtp`` group, so ``column_for`` answers,
    and ``targeted.arms[r]`` already holds :math:`\bar Q^*` at the shifted dose.  The
    bracket below is summed in the same association for the same reason the comment there
    gives.

    **Data-tuned caps (X40 part (e)).**  ``rows`` restricts component ``c`` to the rows
    ``rows[:, c]``: a fold-average policy's component ``k`` is the map fitted on fold
    ``k``'s training rows, and its mean :math:`\hat\psi_k` is the weighted mean over fold
    ``k``'s held-out rows.  Row ``i`` of fold ``k`` carries
    :math:`(W / W_k) w_i (D_i - \hat\psi_k)`, with :math:`W` the total and :math:`W_k`
    the fold's weight mass, so the policy's ``mixing`` row of :math:`1/V` gives Hubbard,
    Kherad-Pajouh and van der Laan's (2016) Theorem 1 variance.  ``terms`` adds, to policy
    ``s``'s curve, the chain-rule term :math:`\partial\Phi_n' \mathrm{IF}` of a
    population target (``(n, S)``, zero for every other policy).
    """
    _expect(submodel, "mtp")
    w = np.asarray(weights, dtype=float).reshape(-1)
    residual = _residual(outcome, targeted, observed)

    out: dict[float, ArmMean] = {}
    for index, code in enumerate(targeted.levels):
        prediction = targeted.arms[code]
        if rows is None or bool(np.all(rows[:, index])):
            psi = float(np.average(prediction, weights=w))
            curve = w * (submodel.column_for(code) * residual + prediction - psi)
        else:
            held = np.asarray(rows[:, index], dtype=bool)
            psi = float(np.average(prediction[held], weights=w[held]))
            scale = float(np.sum(w)) / float(np.sum(w[held]))
            curve = np.where(
                held,
                scale * w * (submodel.column_for(code) * residual + prediction - psi),
                0.0,
            )
        out[code] = ArmMean(psi, np.asarray(curve, dtype=float))
    if mixing is not None:
        out = _mixed_policy_means(out, mixing)
    if terms is None:
        return out
    return {
        code: ArmMean(
            part.psi,
            np.asarray(part.influence_curve, dtype=float) + np.asarray(terms[:, int(code)]),
        )
        for code, part in out.items()
    }


def _mixed_policy_means(out: dict[float, ArmMean], mixing: FloatArray) -> dict[float, ArmMean]:
    """Each policy's mean and curve as the known-weight sum of its components'."""
    # A randomized policy's mean is the known-weight sum of its components' means, and so
    # is its curve: the randomizer law does not depend on P, so integrating it out is
    # linearity of expectation and adds no term (Diaz et al. 2023, Section 2).
    components = [out[float(index)] for index in range(len(out))]
    mixed: dict[float, ArmMean] = {}
    for row, probabilities in enumerate(np.asarray(mixing, dtype=float)):
        used = [(float(p), components[c]) for c, p in enumerate(probabilities) if p > 0.0]
        psi = sum(p * part.psi for p, part in used)
        curve = sum(p * np.asarray(part.influence_curve, dtype=float) for p, part in used)
        mixed[float(row)] = ArmMean(float(psi), np.asarray(curve, dtype=float))
    return mixed


def regime_means(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    regimes: FloatArray,
    weights: FloatArray,
    observed: BoolArray | None = None,
) -> dict[float, ArmMean]:
    r"""Every regime's counterfactual mean and influence curve, keyed by regime code.

    .. math::

        \hat\Psi_r = \frac1n \sum_i \sum_a g^\star_r(a \mid W_i)\, \bar Q^*(a, W_i),
        \qquad
        D_r^*(O) = h_r(A, W)\,\{Y - \bar Q^*(A, W)\}
                   + \sum_a g^\star_r(a \mid W)\,\bar Q^*(a, W) - \Psi_r

    The counterpart of :func:`counterfactual_means` for the ``regime`` fluctuation, and
    the same influence curve with :math:`\mathbb 1\{a = v\}` in place of
    :math:`g^\star_r` -- which is why a static regime reproduces the arm result.

    Two details are not interchangeable with the arm version.  The mixture over arms is
    taken **after** fluctuation, on :math:`\bar Q^*` rather than :math:`\bar Q^0`: a
    plug-in of the *targeted* distribution is what makes this a substitution estimator
    that solves the score equation.  And the residual column is read off the submodel
    directly, because :attr:`~cleverly.fluctuation.submodel.Submodel.arm_columns` is
    empty here -- no column belongs to an arm, so
    :meth:`~cleverly.fluctuation.submodel.Submodel.column_for` has nothing to answer.

    ``regimes`` is the ``(n, K, R)`` density; ``submodel`` must be the *unweighted*
    ``regime`` submodel even when the fluctuation was fit in weighted form, for the
    reason :func:`counterfactual_means` gives.
    """
    _expect(submodel, "regime")
    star = np.asarray(regimes, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    residual = _residual(outcome, targeted, observed)
    levels = targeted.levels
    if star.shape[1] != len(levels):
        raise ValueError(
            f"regimes has {star.shape[1]} arm column(s) but the targeted fit has "
            f"{len(levels)} arm(s) {list(levels)}"
        )
    if star.shape[2] != submodel.dim:
        raise ValueError(
            f"regimes describes {star.shape[2]} regime(s) but the submodel has "
            f"{submodel.dim} column(s)"
        )
    # (n, K) of the targeted predictions, columns in the same order the densities use.
    predictions = np.column_stack([targeted.arms[level] for level in levels])

    out: dict[float, ArmMean] = {}
    for index in range(star.shape[2]):
        mixture = np.einsum("ij,ij->i", star[:, :, index], predictions)
        psi = float(np.average(mixture, weights=w))
        out[float(index)] = ArmMean(
            psi, w * (submodel.observed[:, index] * residual + mixture - psi)
        )
    return out


def ipsi_means(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    incremental: Any,
    treatment: FloatArray,
    weights: FloatArray,
    observed: BoolArray | None = None,
) -> dict[float, ArmMean]:
    r"""Every tilt's counterfactual mean and influence curve, keyed by tilt code.

    .. math::

        \hat\Psi_r = \frac1n \sum_i m_r(W_i),
        \qquad
        m_r(W) = \sum_a q_{r}(a \mid W)\, \bar Q^*(a, W)

        D_r^*(O) = h_r(A, W)\,\{Y - \bar Q^*(A, W)\}
                 + h_r(A, W)\,\{\bar Q^*(A, W) - m_r(W)\}
                 + m_r(W) - \Psi_r

    with :math:`q_r(a) = \delta_{r,a} g(a)/D_r` and :math:`h_r(a) = \delta_{r,a}/D_r`.  The
    middle term is the mechanism term: its coefficient is
    :math:`\partial m_r/\partial g_b = h_r(b)\{\bar Q^*(b) - m_r\}`, evaluated on the
    mechanism score :math:`1\{A=b\} - g_b` and summed over :math:`b`.  For two levels it is
    :math:`\delta_r\{\bar Q^*(1,W) - \bar Q^*(0,W)\}(A - g^*)/D_r^2`, and that expression is
    the one computed there, so the binary arrays are bit-identical to the ones the binary
    path produced before the categorical form existed.

    **The middle term is the whole reason this is not** :func:`regime_means`.  A
    :class:`~cleverly.interventions.Stochastic` regime evaluated at the very same density
    :math:`q_{r}` has the same mean and, entry for entry, the same clever covariate; its
    influence curve is this one without the middle term.  Because :math:`q_r` is built out of
    :math:`g`, the parameter moves when the mechanism does, and that dependence is a pathwise
    derivative the regime curve has no term for.

    The gap is not a wash.  The extra term is mean zero given :math:`W` and orthogonal to
    both halves of the regime curve -- the residual half is centred given :math:`(A, W)`,
    the plug-in half is :math:`W`-measurable -- so

    .. math::

        \operatorname{Var}(D^*_{\text{ipsi}})
            = \operatorname{Var}(D^*_{\text{regime}})
            + \operatorname{Var}\!\left(h_r(A)\{\bar Q(A) - m_r\}\right),

    an exact decomposition.  Treating an incremental intervention as the regime that
    induces it therefore does not merely report a different quantity: it reports a
    standard error that is too *small*, always.
    ``tests/unit/test_influence_gateaux_ipsi.py`` keeps that identity as a negative
    control, on the same terms ``tests/unit/test_influence_gateaux_shift.py`` does for
    the shift axis.

    ``incremental`` is the :class:`~cleverly.interventions.IPSISet` **as targeted** -- its
    :attr:`~cleverly.interventions.IPSISet.propensity` must be the fluctuated mechanism,
    not the initial one, or the middle term would be evaluated at a :math:`g` the plug-in
    did not use.  Carrying the mechanism on the same object as the density is what makes
    that impossible to get wrong rather than merely documented.

    A tilt of a **known** mechanism (:attr:`~cleverly.interventions.IPSISet.mechanism_known`)
    omits the middle term.  With :math:`g_0` known the model has no mechanism scores, so the
    efficient curve is the full-model curve projected off that tangent space, which removes
    exactly the mechanism term.  The result is the curve of the known stochastic
    regime :math:`q_\delta(g_0)`.
    """
    _expect(submodel, "ipsi")
    density = np.asarray(incremental.values, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    residual = _residual(outcome, targeted, observed)
    levels = targeted.levels
    if density.shape[1] != len(levels):
        raise ValueError(
            f"the tilted density has {density.shape[1]} arm column(s) but the targeted fit "
            f"has {len(levels)} arm(s) {list(levels)}"
        )
    if density.shape[2] != submodel.dim:
        raise ValueError(
            f"the tilt describes {density.shape[2]} intervention(s) but the submodel has "
            f"{submodel.dim} column(s)"
        )
    # (n, K) of the targeted predictions, columns in the same order the densities use.
    predictions = np.column_stack([targeted.arms[level] for level in levels])
    a = np.asarray(treatment, dtype=float).reshape(-1)
    # Two levels keep the expression the binary path has always used, so that its arrays are
    # unchanged to the last bit.
    term = _ipsi_term_binary if len(levels) == 2 else _ipsi_term_general

    out: dict[float, ArmMean] = {}
    for index in range(density.shape[2]):
        mixture = np.einsum("ij,ij->i", density[:, :, index], predictions)
        psi = float(np.average(mixture, weights=w))
        mechanism_term = (
            0.0
            if incremental.mechanism_known
            else term(incremental, predictions, mixture, a, index)
        )
        curve = submodel.observed[:, index] * residual + mechanism_term + mixture - psi
        out[float(index)] = ArmMean(psi, w * curve)
    return out


def _ipsi_term_binary(
    incremental: Any, predictions: FloatArray, mixture: FloatArray, a: FloatArray, index: int
) -> FloatArray:
    r""":math:`\delta\{\bar Q^*(1,W) - \bar Q^*(0,W)\}(A - g^*)/D^2`, Kennedy's mechanism term."""
    del mixture
    blip = predictions[:, 1] - predictions[:, 0]
    treated_residual = a - np.asarray(incremental.propensity, dtype=float)[:, 1]
    return np.asarray(incremental.binary_derivative[:, index] * blip * treated_residual)


def _ipsi_term_general(
    incremental: Any, predictions: FloatArray, mixture: FloatArray, a: FloatArray, index: int
) -> FloatArray:
    r""":math:`h(A)\{\bar Q^*(A, W) - m(W)\}`: the mechanism term for any number of levels."""
    at_observed = predictions[np.arange(a.size), np.rint(a).astype(int)]
    # The tilt factor at the received level.  Not `submodel.observed`, which carries the
    # missingness weight of the outcome half and has no place in this term.
    return np.asarray(incremental.observed(a)[:, index] * (at_observed - mixture))


def _raw_predictions(
    targeted: InitialFit, levels: tuple[float, ...], scaler: OutcomeScaler
) -> FloatArray:
    """``(n, K)`` targeted predictions on the *original* outcome scale, arms in order."""
    return scaler.unscale_levels(np.column_stack([targeted.arms[level] for level in levels]))


def _tiled_msm_projection(
    phi: FloatArray,
    h: FloatArray,
    targeted: InitialFit,
    levels: tuple[float, ...],
    w: FloatArray,
    scaler: OutcomeScaler,
    link: str,
) -> tuple[ProjectionFit, FloatArray]:
    """The projection of lazy node predictions and its ``(n, p)`` plug-in rows, a tile at a time.

    ``phi`` and ``h`` may be broadcast views of row-constant blocks; their row slices are
    views too, so no ``(n, K, p)`` array is formed.
    """
    arms = cast("Any", targeted.arms)
    columns = np.asarray([arms.codes.index(float(level)) for level in levels], dtype=np.int64)
    n, p = int(w.size), int(phi.shape[2])
    # Sized as the projection's own passes are: its contractions hold about 2.6 p + 11 arrays.
    step = projection_tile_rows(len(levels), p)

    def tiles() -> Iterator[tuple[FloatArray, FloatArray, FloatArray, FloatArray]]:
        for start in range(0, n, step):
            rows = slice(start, min(start + step, n))
            q = scaler.unscale_levels(
                arms.tile(np.arange(rows.start, rows.stop, dtype=np.int64))[:, columns]
            )
            yield phi[rows], h[rows], q, w[rows]

    fit = solve_projection_tiles(tiles, float(w.sum()), p, link)
    spec = link_for(link)
    plugin = np.empty((n, p))
    for start, (phi_t, h_t, q_t, _) in zip(range(0, n, step), tiles(), strict=True):
        fitted = np.asarray(spec.inverse(np.einsum("ijp,p->ij", phi_t, fit.beta)), dtype=float)
        weighted_design = phi_t * h_t[:, :, None]
        plugin[start : start + q_t.shape[0]] = np.einsum(
            "ijp,ij->ip", weighted_design, q_t - fitted
        )
    return fit, plugin


def msm_coefficients(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    design: FloatArray,
    model_weights: FloatArray,
    weights: FloatArray,
    scaler: OutcomeScaler,
    observed: BoolArray | None = None,
    link: str = "identity",
    *,
    arms: Sequence[float] | None = None,
    initial: FloatArray | None = None,
    leverage: PointLeverage | None = None,
    received: tuple[FloatArray, FloatArray] | None = None,
) -> dict[float, ArmMean]:
    r"""A working model's coefficients and their influence curves, keyed by coefficient.

    :math:`\hat\beta` minimises the link's cumulant loss over the targeted predictions,
    so it solves :math:`U(\beta, \bar Q^*) = P_n[\sum_a h\,\varphi\,(\bar Q^* - m)] = 0`
    (:func:`~cleverly.msm.solve_projection`).  For the identity link that is the closed
    form :math:`M^{-1} P_n[\sum_a h\,\varphi\,\bar Q^*]`, and under every link

    .. math::

        D_\beta^*(O) = M^{-1}\Big[
            H(A, W)\,\{Y - \bar Q^*(A, W)\}
            + \sum_a h(a, V)\,\varphi(a, V)\,
              \big\{\bar Q^*(a, W) - m(a, V; \hat\beta)\big\}
        \Big],
        \qquad
        M = P_n\Big[\textstyle\sum_a h\,\tfrac{dm}{d\eta}\,\varphi\varphi^\top\Big],

    -- the standard M-estimation form, with :math:`M = -\partial U/\partial\beta` the
    matrix :func:`~cleverly.msm.solve_projection` returns.  :math:`M` carries no *further*
    term because :math:`U(\beta_0, \bar Q_0) = 0` at the truth, so the variation of
    :math:`M^{-1}` multiplies zero.  It does not involve :math:`\bar Q`, because the
    estimating equation is linear in :math:`\bar Q`, so it carries no curvature term under
    any link.  It carries no nuisance either, because :math:`h` and :math:`\varphi` are
    known functions; see :mod:`cleverly.msm` for the estimand and for why the weights have
    to be known for that to hold.  This is the curve of Rosenblum and van der Laan (2010),
    equation (17), with their normalising matrix.

    Both halves are zero in the sample after targeting, for two different reasons.  The
    first is zero because the ``msm`` fluctuation solved its own score equation along
    :math:`H = h\varphi/g`, which is free of :math:`\beta`, so one fluctuation does it.
    The second is zero *by construction*: :math:`\hat\beta` is the stationary point of the
    projection loss against :math:`\bar Q^*`, so the residuals it leaves are orthogonal to
    :math:`h\,\varphi`.

    **The projection is solved on the original outcome scale**, unlike every other
    estimand here, which works on the scaled outcome and maps back afterwards.  A
    coefficient vector has no single :class:`Scale` to map back *with*: writing
    :math:`\bar Q^*_{\text{raw}} = \ell + r\,\bar Q^*_{\text{scaled}}` gives
    :math:`\beta_{\text{raw}} = \ell M^{-1} P_n[\sum_a h \varphi] + r\,
    \beta_{\text{scaled}}`, and the first term collapses to "the intercept picks up
    :math:`\ell`, the slopes pick up nothing" *only* when the design happens to contain an
    intercept column.  Solving where the coefficients are reported removes the question
    rather than requiring a design to promise something.  Nothing is lost: the residual
    rescales by the same :math:`r`, so a score that is zero on one scale is zero on the
    other.  The consequence for callers is that these estimates must **not** go through
    :meth:`~cleverly.targets.TargetContext.finish`, which would unscale a second time.

    Parameters
    ----------
    design:
        ``(n, K, p)`` array :math:`\varphi(a, V)`, arms in ``targeted.levels`` order.
    model_weights:
        ``(n, K)`` array :math:`h(a, V)`.
    weights:
        The ``(n,)`` *observation* weights, which are a different thing: they tilt the
        population the projection is taken over, while ``model_weights`` says how the
        arms are traded off within it.
    scaler:
        Maps the targeted predictions back off ``[0, 1]``.
    link:
        The working model's declared link, by name.  A *string* rather than a
        :class:`~cleverly.msm.Link`, for the same reason the arrays are passed plainly:
        this layer is written against what a saved result carries.
    arms:
        The targeted arms ``design`` is keyed by, in order, when it covers only some of
        them: a continuous dose's coarse rule (:attr:`~cleverly.msm.MSMSet.coarse_arms`).
        ``None`` means every targeted arm.
    initial : FloatArray or None
        A continuous dose's initial outcome regression at the observed dose, on the scaled
        outcome, as the fluctuation started from it: out of fold when cross-fitted, and
        bounded as the logistic solver bounds it.  Given, the curve's residual is
        :math:`Y - \bar Q` rather than :math:`Y - \bar Q^*`, with the node term still at
        :math:`\bar Q^*`.  That term's sample mean is not zero, because the fluctuation solved
        its score at :math:`\bar Q^*`; the ``"centered"`` variance rule, the only one a working
        model's coefficients use, takes it off.  The weighted fluctuation moves the observed rows by
        :math:`\epsilon^\top h\varphi(A)`, which is :math:`O(1)` under a misspecified
        :math:`\bar Q`, and the targeted residual it leaves runs the standard error short of
        the replicate spread (``docs/technical-reference/msm-projections.md``).  ``None`` keeps
        the targeted residual: the arm MSMs, whose clever covariate is bounded by the arm
        positivity floor.
    leverage : PointLeverage or None
        How the fluctuation was solved.  Given, the curves carry the leverage correction of
        :mod:`cleverly.inference._projection_leverage`, and each coefficient the record of the
        units that decide it.  ``None`` gives the first-order curves.
    received : tuple of FloatArray or None
        The ``(n, p)`` design and ``(n,)`` projection weights at the treatment each row received
        (:meth:`~cleverly.msm.MSMSet.received`).  Given with ``leverage``, the record also finds
        the coefficients that rows of one outcome value decide.

    Both arrays are passed plainly rather than as a
    :class:`~cleverly.msm.MSMSet`, on the same terms as ``regimes`` and ``policies``: the
    inference layer is written against arrays so that it does not depend on the objects
    that produced them.
    """
    _expect(submodel, "msm")
    phi = np.asarray(design, dtype=float)
    h = np.asarray(model_weights, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    levels = targeted.levels if arms is None else tuple(float(arm) for arm in arms)
    if phi.ndim != 3 or phi.shape[1] != len(levels):
        raise ValueError(
            f"the working model's design must have shape (n, {len(levels)}, p) for arms "
            f"{list(levels)}; got {phi.shape}"
        )
    if phi.shape[2] != submodel.dim:
        raise ValueError(
            f"the working model has {phi.shape[2]} term(s) but the submodel has "
            f"{submodel.dim} column(s)"
        )
    if h.shape != phi.shape[:2]:
        raise ValueError(
            f"the working model's weights must have shape {phi.shape[:2]}; got {h.shape}"
        )

    if initial is None:
        residual = scaler.unscale_influence(_residual(outcome, targeted, observed))
    else:
        residual = scaler.unscale_influence(_initial_residual(outcome, initial, observed))
    spec = link_for(str(link))
    if is_lazy(targeted.arms):
        # A continuous MSM's targeted node predictions are read a row tile at a time
        # (X142 9z Part B): the projection's sums and the plug-in rows are formed per tile.
        fit, plugin = _tiled_msm_projection(phi, h, targeted, levels, w, scaler, str(link))
    else:
        predictions = _raw_predictions(targeted, levels, scaler)
        fit = solve_projection(phi, h, predictions, w, str(link))
        plugin = None
    if not fit.converged:
        # Bounded targeted means inside the link's range have a finite minimiser, so this
        # is a numerical failure: the coefficients and their curve describe an equation
        # that was not solved.
        _warn(
            f"the working model's {link} projection did not converge in {fit.n_iter} "
            f"Newton steps (relative score {fit.score:.1e}), so its coefficients "
            "and standard errors solve its estimating equation only approximately.",
            ConvergenceWarning,
            stacklevel=2,
        )
    beta = fit.beta
    if plugin is None:
        fitted = np.asarray(spec.inverse(np.einsum("ijp,p->ij", phi, beta)), dtype=float)
        # (n, K, p) -- h * phi, the estimating equation's weight under every link.
        weighted_design = phi * h[:, :, None]

        # (n, p): the plug-in half, sum_a h * phi * (Qbar* - m(a, V; beta)).
        plugin = np.einsum("ijp,ij->ip", weighted_design, predictions - fitted)
    contribution = w[:, None] * (submodel.observed * residual[:, None] + plugin)
    influence = np.linalg.solve(fit.jacobian, contribution.T).T
    # The part of the curve's mean that the initial residual puts there: the targeted
    # residual's curve has mean zero once the fluctuation solved its score, so the score
    # check reads the curve's mean less this, which is that equation (ParameterEstimate.score).
    offsets = np.zeros(phi.shape[2], dtype=float)
    if initial is not None:
        targeted_residual = scaler.unscale_influence(_residual(outcome, targeted, observed))
        shift = w[:, None] * submodel.observed * (residual - targeted_residual)[:, None]
        offsets = np.linalg.solve(fit.jacobian, shift.mean(axis=0))

    if leverage is None:
        return {
            float(j): ArmMean(
                float(beta[j]), np.ascontiguousarray(influence[:, j]), float(offsets[j])
            )
            for j in range(phi.shape[2])
        }
    identity = np.eye(phi.shape[2])
    pieces = [
        leverage.fluctuation(
            np.asarray(submodel.observed, dtype=float),
            w,
            targeted.observed,
            residual,
            observed,
            loading=identity,
            metric=fit.jacobian,
            # The fluctuation does not shrink the initial residual.
            solves=initial is None,
        ),
        _msm_projection_piece(phi, h, targeted, levels, w, scaler, spec, beta),
    ]
    outcomes: tuple[OutcomeRows, ...] = ()
    if received is not None:
        outcomes = (
            received_block(
                submodel.observed,
                *received,
                w,
                scaler.unscale_influence(outcome),
                residual,
                observed,
            ),
        )
    return _corrected_coefficients(
        beta, influence, offsets, pieces, fit.jacobian, leverage, outcomes=outcomes
    )


def _msm_projection_piece(
    phi: FloatArray,
    h: FloatArray,
    targeted: InitialFit,
    levels: tuple[float, ...],
    w: FloatArray,
    scaler: OutcomeScaler,
    spec: Link,
    beta: FloatArray,
) -> ScorePiece:
    """The projection residual of a working model, read a block of rows at a time."""
    lazy = is_lazy(targeted.arms)
    columns = (
        np.asarray([cast("Any", targeted.arms).codes.index(level) for level in levels])
        if lazy
        else None
    )
    predictions = None if lazy else _raw_predictions(targeted, levels, scaler)

    def fitted(rows: IntArray) -> tuple[FloatArray, FloatArray]:
        eta = np.einsum("ijp,p->ij", phi[rows], beta)
        return eta, np.asarray(spec.inverse(eta), dtype=float)

    def residual(rows: IntArray) -> FloatArray:
        q = (
            scaler.unscale_levels(cast("Any", targeted.arms).tile(rows)[:, columns])
            if predictions is None
            else predictions[rows]
        )
        return np.asarray(q - fitted(rows)[1], dtype=float)

    return working_model_piece(
        phi,
        h,
        w,
        lambda rows: np.asarray(spec.slope(fitted(rows)[1]), dtype=float),
        residual,
        block=projection_tile_rows(*phi.shape[1:]),
    )


def _corrected_coefficients(
    beta: FloatArray,
    first_order: FloatArray,
    offsets: FloatArray,
    pieces: Sequence[ScorePiece],
    jacobian: FloatArray,
    leverage: PointLeverage,
    fixed: FloatArray | None = None,
    unread: tuple[Unread, ...] = (),
    outcomes: tuple[OutcomeRows, ...] = (),
) -> dict[float, ArmMean]:
    """The coefficients with their corrected curves and what decides each of them.

    The correction adds to a curve's mean.  The addition joins the offset, so the score of an
    estimate is still the equation the fit solved.
    """
    corrected = correct(
        pieces,
        jacobian,
        first_order.shape[0],
        cluster=leverage.cluster,
        centring=leverage.centring,
        fixed=fixed,
        unread=unread,
        outcomes=outcomes,
        cross_fitted=leverage.cross_fitted,
        replicates=leverage.replicates,
    )
    if leverage.keeps_curve:
        corrected = corrected.keeping(first_order, leverage.replicates)
    added = corrected.curve.mean(axis=0) - first_order.mean(axis=0)
    unit = np.eye(beta.size)
    return {
        float(j): ArmMean(
            float(beta[j]),
            np.ascontiguousarray(corrected.curve[:, j]),
            float(offsets[j] + added[j]),
            DecidingCombination(corrected.design, unit[j]),
        )
        for j in range(beta.size)
    }


#: Rows per block of a projection's influence curves (X159-F5).
_INFLUENCE_BLOCK = 4096


def _declared_complete(data: CausalData) -> bool:
    """Can this full fit use the declared divisor, before inspecting truncation?"""
    from ..data.known_mechanism import divides_by_declaration

    return (
        divides_by_declaration(data)
        and not data.has_missing_outcome
        and not data.has_missing_treatment
        and not data.has_intermediate
        and data.two_phase is None
        and data.case_control is None
    )


def _ratio_probabilities(
    data: CausalData,
    nuisance: NuisanceEstimates,
    bounds: tuple[float, float],
    missingness: FloatArray | None = None,
) -> FloatArray | None:
    """Return the actual declared probabilities only if every row kept them."""
    if (
        not _declared_complete(data)
        or missingness is not None
        or nuisance.treatment_mechanism != "known"
        or nuisance.missingness is not None
        or nuisance.treatment_observation is not None
    ):
        return None
    bounded = nuisance.propensity.truncate(bounds)
    return None if np.any(bounded.units) else bounded.values


def _ratio_jacobian(
    plugin: FloatArray, design: FloatArray, e: FloatArray, weights: FloatArray, total: FloatArray
) -> FloatArray:
    """Blend the signed derivative toward the fitted one in the fitted metric."""
    error = "Cannot form a positive log-ratio inference Jacobian on these rows."
    try:
        with np.errstate(over="raise", divide="raise", invalid="raise", under="ignore"):
            w = np.asarray(weights, dtype=float)
            if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
                raise DataError(error)
            v = w / w.sum()
            base = (plugin + plugin.T) / 2
            if not np.isfinite(base).all() or np.any(base.diagonal() <= 0):
                raise DataError(error)
            scale = np.sqrt(base.diagonal())
            norm = np.outer(scale, scale)
            metric = base / norm
            np.linalg.cholesky(metric)
            signed = np.zeros_like(base, dtype=float)
            for start in range(0, len(w), _INFLUENCE_BLOCK):
                rows = slice(start, start + _INFLUENCE_BLOCK)
                keep = w[rows] > 0
                x = design[rows][keep]
                prob = e[rows][keep]
                factor = v[rows][keep] * total[rows][keep] * prob * (1 - prob)
                signed += x.T @ (factor[:, None] * x)
            signed = (signed + signed.T) / 2
            spectrum = eigvalsh(signed / norm, metric)
            if not np.isfinite(spectrum).all():
                raise DataError(error)
            minimum = float(spectrum[0])
            floor = float(np.linalg.norm(v))
            k = 0.0 if floor >= 1 and minimum < floor else 1.0
            while k and 1 - k + k * minimum < floor:
                k /= 2
            result = (1 - k) * base + k * signed
            scaled = result / norm
            if not np.isfinite(scaled).all():
                raise DataError(error)
            np.linalg.cholesky(scaled)
            return result
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        raise DataError(error) from exc


def effect_modification_coefficients(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    model: Any,
    weights: FloatArray,
    scaler: OutcomeScaler,
    observed: BoolArray | None = None,
    corrections: Mapping[float, FloatArray] | None = None,
    leverage: PointLeverage | None = None,
    treatment: FloatArray | None = None,
    corrects_point: bool = False,
    ratio_inverse: FloatArray | None = None,
) -> dict[float, ArmMean]:
    r"""A conditional contrast's projection coefficients and their influence curves.

    ``model`` is a :class:`~cleverly.effect_modification.EffectModificationSet`.  With
    :math:`\bar Q^*` the targeted arm regressions on the outcome's own scale and
    :math:`H` the clever covariate the fluctuation solved:

    - **difference scale.** :math:`\hat\beta = M_n^{-1} P_n[\varphi\,\tau^*]`,
      :math:`\tau^* = \bar Q^*_t - \bar Q^*_r`, and

      .. math::

          D_\beta(O) = M^{-1}\big[\varphi(V)\{\tau^*(W) - \varphi(V)^\top\hat\beta\}
                       + H(A, W)\,\Delta\,\{Y - \bar Q^*(A, W)\}\big],

      the delta method of :math:`(M, m) \mapsto M^{-1} m` with the chain rule for the
      known weight :math:`\varphi` (``docs/technical-reference/conditional-effects.md``).
      :math:`M` contributes no term of its own beyond the first bracket, because
      :math:`M` is a mean of a known function of :math:`V`.
    - **log-ratio scale.** :math:`\hat\beta` solves
      :math:`U_n(\beta) = P_n[\varphi\{(\bar Q^*_t + \bar Q^*_r) e - \bar Q^*_t\}] = 0`,
      :math:`e = \operatorname{expit}(\varphi^\top\beta)`, and by the implicit-function
      step

      .. math::

          D_\beta(O) = -J^{-1}\big[\varphi\{(\bar Q^*_t + \bar Q^*_r) e - \bar Q^*_t\}
                        + H(A, W)\,\Delta\,\{Y - \bar Q^*(A, W)\}\big],

      with fitted derivative
      :math:`B = P_n[\varphi\varphi^\top(\bar Q^*_t + \bar Q^*_r) e(1 - e)]` and
      :math:`H = \varphi\{e - \mathbb 1\{A = t\}\}/(g\,\Pi)` on the pair's rows.

      Normally :math:`J=B`. With complete data and unchanged declared assignment
      probabilities in the target population, replace each fitted arm mean in the derivative
      by :math:`d_a=\bar Q_a^*+1\{A=a\}(Y-\bar Q_a^*)/g_a`. Use the largest dyadic share
      of this derivative whose blend with :math:`B` has minimum relative eigenvalue at least
      the Euclidean norm of the normalized row weights. Only inference uses this blend.

    Both are on the outcome's own scale, so a target finishes them with
    :meth:`~cleverly.targets.TargetContext.finish_unscaled`.  The difference scale reports
    :math:`(b - a)` times the scaled contrast; the log ratio is free of the scale, which
    needs the outcome's lower bound at 0 (refused otherwise before any learner).

    Parameters
    ----------
    outcome : ndarray
        The scaled outcome.
    targeted : InitialFit
        The targeted arm regressions, on the scaled outcome.
    submodel : Submodel
        The ``effect_modification`` or ``effect_modification_ratio`` submodel solved.
    model : EffectModificationSet
        The evaluated projection.
    weights : ndarray
        ``(n,)`` observation weights.
    scaler : OutcomeScaler
        Maps the targeted predictions back off ``[0, 1]``.
    observed : ndarray or None
        The outcome-observation mask.
    ratio_inverse : ndarray or None
        Inverse declared probability of the received arm, zero outside the pair.
    corrects_point : bool
        Subtract the projected mean correction before forming the curve and leverage.
    corrections : mapping of float to ndarray, or None
        The doubly-robust corrections of a DR-TMLE projection, ``(n, p)`` per arm on the
        scaled outcome: :math:`D_{A,j,a} + D_{Y,j,a}`, or the one a single guard solved.
        Subtracted inside the bracket as :math:`\sum_a s(a) (D_{A,a} + D_{Y,a})`, the
        difference scale only (P1 PR 3 plan, 2.1).  ``None`` for every other fit.
    leverage : PointLeverage or None
        How the fluctuation was solved.  Given, the curves carry the leverage correction of
        :mod:`cleverly.inference._projection_leverage`; the ``corrections`` stay as they are.
    treatment : ndarray or None
        ``(n,)`` treatment codes.  Given with ``leverage``, a coefficient of a saturated basis
        that reads a cell in which no row of a contrasted arm informs the fluctuation has no
        interval, and neither has one that rows of one outcome value decide.

    Returns
    -------
    dict of float to ArmMean
        One coefficient and its influence curve per term, keyed by coefficient code.
    """
    group = "effect_modification_ratio" if model.scale == "log_ratio" else "effect_modification"
    _expect(submodel, group)
    if submodel.dim != model.n_terms:
        raise ValueError(
            f"the basis has {model.n_terms} term(s) but the submodel has {submodel.dim} column(s)"
        )
    w = np.asarray(weights, dtype=float).reshape(-1)
    residual = scaler.unscale_influence(_residual(outcome, targeted, observed))
    predictions = _raw_predictions(targeted, model.arms, scaler)
    fit = model.project(predictions, w)
    beta = fit.beta
    if corrects_point:
        assert corrections is not None
        treated, reference = model.pair
        correction = scaler.unscale_influence(corrections[treated] - corrections[reference])
        beta = beta - np.linalg.solve(fit.jacobian, w @ correction / w.sum())
    phi = model.design
    t, r = model.arms.index(model.pair[0]), model.arms.index(model.pair[1])
    difference = model.scale == "difference"
    if not difference and corrections is not None:  # pragma: no cover - refused before any learner
        raise ValueError("corrections must be None on a log-ratio projection")
    linear = phi @ beta
    if difference:
        # The plug-in's per-row factor: the contrast's residual about the projection.
        factor = predictions[:, t] - predictions[:, r] - linear
    else:
        e = expit(linear)
        factor = (predictions[:, t] + predictions[:, r]) * e - predictions[:, t]
    correction_pair = None
    if corrections is not None:
        correction_pair = (
            np.asarray(corrections[model.pair[0]], dtype=float),
            np.asarray(corrections[model.pair[1]], dtype=float),
        )
    # The influence curves are built a block of rows at a time against one factorization of
    # the Jacobian, so the fit holds the (n, p) result and one block, not the plug-in, the
    # contribution and the solver's copies of each at once (X159-F5).
    # LAPACK's getrf, as lu_factor calls it, without lu_factor's process-wide warning on a
    # singular matrix: an exactly singular Jacobian raises as np.linalg.solve did.
    jacobian = fit.jacobian
    if not difference and ratio_inverse is not None:
        total = predictions[:, t] + predictions[:, r] + residual * ratio_inverse
        jacobian = _ratio_jacobian(jacobian, phi, e, w, total)
    lu, pivots, info = dgetrf(np.asarray(jacobian, dtype=float))
    if info > 0:
        raise np.linalg.LinAlgError("Singular matrix")
    if info < 0:  # pragma: no cover - a malformed argument, which numpy's arrays never are
        raise ValueError(f"illegal value in argument {-info} of getrf")
    influence = np.empty((phi.shape[0], phi.shape[1]), order="F")
    for start in range(0, phi.shape[0], _INFLUENCE_BLOCK):
        rows = slice(start, start + _INFLUENCE_BLOCK)
        contribution = submodel.observed[rows] * residual[rows, None]
        contribution += phi[rows] * factor[rows, None]
        contribution *= w[rows, None]
        if correction_pair is not None:
            correction = scaler.unscale_influence(
                correction_pair[0][rows] - correction_pair[1][rows]
            )
            contribution -= w[rows, None] * correction
        solved, _ = dgetrs(lu, pivots, contribution.T)
        block = solved.T
        influence[rows] = block if difference else -block
    if leverage is None:
        return {
            float(j): ArmMean(float(beta[j]), np.ascontiguousarray(influence[:, j]))
            for j in range(model.n_terms)
        }
    loading = np.eye(model.n_terms) * (1.0 if difference else -1.0)
    both = predictions[:, t] + predictions[:, r]
    own = factor[:, None]
    pieces = [
        leverage.fluctuation(
            np.asarray(submodel.observed, dtype=float),
            w,
            targeted.observed,
            residual,
            observed,
            loading=loading,
            metric=jacobian,
        ),
        ScorePiece(
            phi[:, None, :],
            w[:, None],
            np.ones_like(own) if difference else (both * e * (1.0 - e))[:, None],
            own,
            pooled_covariance(own, (w > 0.0).astype(float)[:, None], w),
            loading,
        ),
    ]
    fixed = None
    if correction_pair is not None:
        reduced = scaler.unscale_influence(correction_pair[0] - correction_pair[1])
        fixed = np.linalg.solve(fit.jacobian, (-w[:, None] * reduced).T).T
    unread: tuple[Unread, ...] = ()
    outcomes: tuple[OutcomeRows, ...] = ()
    if treatment is not None:
        # A row with no covariate, such as one at another level of an intermediate, solves nothing.
        informs = (w > 0.0) & np.any(submodel.observed != 0.0, axis=1)
        if observed is not None:
            informs = informs & np.asarray(observed, dtype=bool)
        received = np.where(informs, treatment, np.nan)
        unread = empty_cells(phi, w > 0.0, received, model.pair, block=leverage.stratum)
        treated = received == model.pair[0]
        factor = np.where(treated, 1.0, -1.0) if difference else np.where(treated, e - 1.0, e)
        block = received_block(
            submodel.observed,
            phi,
            factor,
            w,
            scaler.unscale_influence(outcome),
            residual,
            observed,
            arms=(treated, received == model.pair[1]),
        )
        outcomes = (block.mapped(loading),)
    return _corrected_coefficients(
        beta,
        influence,
        np.zeros(model.n_terms),
        pieces,
        jacobian,
        leverage,
        fixed,
        unread,
        outcomes,
    )


class ICParts(NamedTuple):
    r"""The two halves of an influence curve, kept apart.

    .. math::

        D^*(O) = \underbrace{H(A, W)\,\{Y - Q^*(A, W)\}}_{\text{residual}}
                 + \underbrace{Q^*(a, W) - \Psi}_{\text{plug-in}}

    They answer different questions, and summing them immediately -- which this code
    used to do -- throws that away.  A heavy tail in the *residual* term is a
    positivity artefact: one unit with a large inverse-propensity weight dominating
    the estimating equation.  A heavy tail in the *plug-in* term is genuine outcome
    heterogeneity, which no amount of truncation will fix.  Their relative size also
    says how much work targeting is doing.
    """

    residual: FloatArray
    plugin: FloatArray
    #: The doubly-robust correction, ``-(D*_Q + D*_g)``, for a fit that solved the extra
    #: score equations -- or the one term of it a single-guard fit solved for, since this
    #: is :meth:`CorrectionParts.total` negated and that selects.  **Not** the ``guard=``
    #: tuple, which shares only the name; zeros for every other fit, which is what keeps
    #: ``total`` and
    #: ``shares()`` reading exactly as they did before that variant existed.  It belongs to
    #: neither half above -- it is neither a positivity artefact nor outcome heterogeneity
    #: but the term the extra score equations remove from the curve -- and leaving it out
    #: would make this decomposition disagree with the curve by the whole of what the
    #: variant does.
    guard: FloatArray | None = None

    @property
    def total(self) -> FloatArray:
        summed = np.asarray(self.residual + self.plugin, dtype=float)
        if self.guard is None:
            return summed
        return np.asarray(summed + self.guard, dtype=float)

    def shares(self) -> dict[str, float]:
        """Each term's share of the influence curve's variance."""
        total = float(np.var(self.total))
        if total <= 0:
            out = {"residual": float("nan"), "plugin": float("nan")}
            return out if self.guard is None else {**out, "guard": float("nan")}
        shares = {
            "residual": float(np.var(self.residual)) / total,
            "plugin": float(np.var(self.plugin)) / total,
        }
        if self.guard is None:
            return shares
        return {**shares, "guard": float(np.var(self.guard)) / total}


def counterfactual_mean_parts(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    weights: FloatArray,
    observed: BoolArray | None = None,
    corrections: Mapping[float, FloatArray] | None = None,
) -> dict[float, ICParts]:
    """The decomposed influence curves behind :func:`counterfactual_means`, per arm.

    ``parts.total`` agrees with the summed curve to floating-point rounding rather
    than bit-for-bit: the sum there is bracketed differently, and addition is not
    associative.  The gap is a few ULP and is asserted in
    ``tests/unit/test_ic_parts.py``; use :func:`counterfactual_means` for the
    estimate and this for the diagnostic.

    ``corrections`` is what :func:`counterfactual_means` subtracts, and must be passed
    whenever it was: this is meant to decompose *the* curve, and a decomposition missing a
    term the curve has is worse than no decomposition at all.
    """
    _expect(submodel, "mean")
    w = np.asarray(weights, dtype=float).reshape(-1)
    residual = _residual(outcome, targeted, observed)
    return {
        arm: ICParts(
            w * submodel.column_for(arm) * residual,
            w * (targeted.arms[arm] - float(np.average(targeted.arms[arm], weights=w))),
            None if corrections is None else -w * np.asarray(corrections[arm], dtype=float),
        )
        for arm in targeted.levels
    }


def att_estimate(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    treatment: FloatArray,
    weights: FloatArray,
    observed: BoolArray | None = None,
    *,
    reference: float = 0.0,
    known_score: Mapping[float, FloatArray] | None = None,
) -> dict[float, ArmMean]:
    """The effect among each non-reference arm's own units, on the scaled outcome scale.

    One entry per non-reference arm, keyed by that arm -- a single entry, the classic
    ATT, when the treatment is binary.  ``known_score`` maps each arm code to its declared
    probability ``g_0(a | W)``; given, the estimate is the known-score plug-in of
    :func:`_conditional_effects`.
    """
    _expect(submodel, "att")
    return _conditional_effects(
        outcome,
        targeted,
        submodel,
        treatment,
        weights,
        observed,
        reference,
        conditions_on_arm=True,
        known_score=known_score,
    )


def atc_estimate(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    treatment: FloatArray,
    weights: FloatArray,
    observed: BoolArray | None = None,
    *,
    reference: float = 0.0,
    known_score: Mapping[float, FloatArray] | None = None,
) -> dict[float, ArmMean]:
    """The mirror image: each contrast among the *reference* arm's units."""
    _expect(submodel, "atc")
    return _conditional_effects(
        outcome,
        targeted,
        submodel,
        treatment,
        weights,
        observed,
        reference,
        conditions_on_arm=False,
        known_score=known_score,
    )


def _conditional_effects(
    outcome: FloatArray,
    targeted: InitialFit,
    submodel: Submodel,
    treatment: FloatArray,
    weights: FloatArray,
    observed: BoolArray | None,
    reference: float,
    *,
    conditions_on_arm: bool,
    known_score: Mapping[float, FloatArray] | None = None,
) -> dict[float, ArmMean]:
    r"""``E[Y^a - Y^r | A = c]`` per non-reference arm, with ``c`` the group's population.

    ``conditions_on_arm`` picks which: the contrast arm itself for the ATT, the reference
    arm for the ATC, where every parameter conditions on the same population.

    The default plug-in averages the contrast over the units observed in arm ``c``.  With
    ``known_score`` (the declared mechanism, one column per arm code) it is the known-score
    plug-in :math:`P_n\{g_0(c\mid W)(\bar Q^*_a-\bar Q^*_r)\}/P_n g_0(c\mid W)`, the TMLE of the
    model in which :math:`g_0` is known.  The residual term is the same in both, because the
    targeting step and its score are; only the last term of the curve changes, from
    :math:`\mathbb 1(A=c)(\tau-\psi)/P_n\mathbb 1(A=c)` to
    :math:`g_0(c\mid W)(\tau-\psi)/P_n g_0(c\mid W)`.  The difference is the projection of the
    arm-mean curve on the mechanism's tangent space, so the known-score curve has the smaller
    variance at a consistent outcome regression (the known-score ATT bound of Chen, Hong and
    Tarozzi 2008, Theorem 2).

    The columns are read by :meth:`~cleverly.fluctuation.submodel.Submodel.contrast_column_for`
    rather than positionally, so an implementation that lined the arms up by order would
    fail on the three-armed law rather than pass on a coincidence.
    """
    a = np.asarray(treatment, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    residual = _residual(outcome, targeted, observed)
    out: dict[float, ArmMean] = {}
    for arm in sorted(submodel.contrast_columns):
        conditioning = arm if conditions_on_arm else reference
        indicator = np.asarray(a == conditioning, dtype=float)
        share = float(np.average(indicator, weights=w))
        if share <= 0:
            raise ValueError(f"no observations in arm {conditioning:g}: the estimand is undefined")

        contrast = targeted.arms[arm] - targeted.arms[reference]
        column = submodel.contrast_column_for(arm)
        if known_score is None:
            weight, mass = indicator, share
        else:
            # The residual term keeps the targeting's clever covariate, normalized by the
            # arm share P_n(A = c); the projection term is normalized by P_n g0(c | W). The
            # two estimate the same p, so the curve is D_KS to first order.
            weight = np.asarray(known_score[conditioning], dtype=float).reshape(-1)
            mass = float(np.average(weight, weights=w))
        psi = float(np.average(contrast, weights=w * weight))
        out[arm] = ArmMean(psi, w * (column * residual + (weight / mass) * (contrast - psi)))
    return out


def ratio_estimates(
    psi_one: float,
    ic_one: FloatArray,
    psi_zero: float,
    ic_zero: FloatArray,
    *,
    n: int,
    rule_widened: bool,
    cluster: IntArray | None = None,
    alpha: float = 0.05,
    which: tuple[str, ...] = ("rr", "or"),
    centring: FloatArray | None = None,
) -> dict[str, ParameterEstimate]:
    """Risk ratio and odds ratio, with inference on the log scale.

    Only meaningful for a binary outcome, where the counterfactual means are risks
    in ``(0, 1)``; the caller is responsible for not asking otherwise. ``rule_widened``
    is ``True`` when either arm's curve comes from a fit under a declared stopping rule:
    the log-scale curve is the chain rule of the arm curves, so its mean is the log-scale
    residual the interval adds. ``centring`` is the ``(n,)`` centring mass both means share on a
    clustered sample, the weights of a weighted one
    (:func:`~cleverly.inference.influence_variance`); ``None`` reads one per row.
    """
    out: dict[str, ParameterEstimate] = {}
    if "rr" in which:
        log_psi, ic = log_ratio_influence(psi_one, ic_one, psi_zero, ic_zero)
        out["rr"] = make_estimate(
            "rr",
            float(np.exp(log_psi)),
            ic,
            n=n,
            positive_count=None if centring is None else int(np.count_nonzero(centring)),
            cluster=cluster,
            scale="ratio",
            alpha=alpha,
            log_psi=log_psi,
            rule_widened=rule_widened,
            centring=centring,
        )
        if cluster is None:
            out["rr"] = replace(out["rr"], _static_rr=True)
    if "or" in which:
        log_psi, ic = log_odds_ratio_influence(psi_one, ic_one, psi_zero, ic_zero)
        out["or"] = make_estimate(
            "or",
            float(np.exp(log_psi)),
            ic,
            n=n,
            positive_count=None if centring is None else int(np.count_nonzero(centring)),
            cluster=cluster,
            scale="ratio",
            alpha=alpha,
            log_psi=log_psi,
            rule_widened=rule_widened,
            centring=centring,
        )
    return out


def unscale(
    psi: float, ic: FloatArray, scaler: OutcomeScaler, scale: Scale
) -> tuple[float, FloatArray]:
    """Map an estimate and its influence curve back to the original outcome scale.

    A level picks up the location shift, a difference does not, and an influence
    curve never does -- it is already centred.
    """
    if scale == "ratio":
        if not scaler.is_identity:
            raise ValueError("ratio estimands are only defined for an unscaled (binary) outcome")
        return psi, np.asarray(ic, dtype=float)
    if scaler.is_identity:
        return psi, np.asarray(ic, dtype=float)
    value = scaler.unscale_level(psi) if scale == "level" else scaler.unscale_difference(psi)
    return value, scaler.unscale_influence(ic)
