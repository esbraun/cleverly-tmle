"""Shared scalar-result composition.

Point-treatment and longitudinal estimators produce different scientific artifacts, but
their mapping, covariance, and delta-method operations have exactly the same algebra.
Keeping that algebra here prevents result classes from drifting while leaving their
method-specific reporting and diagnostics separate.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import chain, product
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, TypeVar, cast

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary

from .._inference_status import (
    CONSTANT_ARM_CELL_STATUS,
    CONSTANT_NODE_STATUS,
    ESTIMAND_FLOOR_STATUSES,
    FEW_CLUSTER_THRESHOLD,
    FEW_DECIDING_UNITS_STATUS,
    PARAMETER_STATUSES,
    SPARSE_ARM_STATUS,
    TRUNCATED_CUMULATIVE_STATUS,
    UNMEASURED_ESTIMAND_STATUS,
    UNSEEN_HISTORY_STATUS,
    InferenceStatus,
    cluster_interval_floor,
    precedent_status,
)
from .._support import (
    RATE_CONDITION_SENTENCE,
    Classification,
    Kind,
    Support,
    TargetInterval,
    _with_condition,
    before_target_check,
    combine_support,
    experimental_for,
    interval_floor,
    joint_ratios,
    point_contrast_gap,
    support_conditions,
    support_for,
    unchecked_derived,
    uncounted_arm_reasons,
    with_width,
    without_width,
)
from .._typing import FloatArray, IntArray
from ..exceptions import CapabilityError, RefusalReason
from . import _incidence
from ._projection_leverage import DecidingCombination
from .bootstrap import BootstrapInterval, BootstrapResult, bca_acceleration
from .cluster import (
    FOLD_PARTITION_REFUSAL,
    ClusterTerms,
    FoldPartition,
    cleared_sum,
    cluster_terms,
    fold_cluster_terms,
    fold_evaluated_covariance,
    influence_covariance,
    rounded_clusters,
    stacked_second_moment_covariance,
    terms_covariance,
)
from .cluster_jackknife import reads_refits
from .delta import (
    Transform,
    _delta_gradient,
    _scalar_value,
    delta_method,
    log_odds_ratio_influence,
    log_ratio_influence,
)
from .fold_covariance import combine_folds, fold_covariance_matrix, shared_folds
from .influence import (
    _DERIVED_REASON,
    _DROPPED_REASON,
    _SECOND_MOMENT_CLUSTER_REFUSAL,
    BootstrapSummary,
    CovarianceRule,
    OutcomeFamily,
    ParameterEstimate,
    Scale,
    _median_adjusted_variance,
    _PolicyInterval,
    bound_hides,
    combined_omission,
    derived_deciding,
    fewest_sampled_clusters,
    make_estimate,
    median_estimates,
    minimum_reference_df,
    omission_reach,
    omitted_ratio,
    same_centring,
    scaled_leverage,
    shared_leverage,
    spread_name,
    status_before,
    supplies_inference,
    with_components,
    with_leverage,
    with_precedent_status,
)
from .node_variance import analytic_decision_variance
from .regret import combined_regret
from .replicate import linearized_variance, replicate_covariance
from .switched import SWITCHED_REFUSAL
from .unseen_history import UnseenShift, with_unseen

__all__ = [
    "RepeatSpread",
    "as_reported",
    "attach_bootstrap",
    "check_transform_scale",
    "covariance_rule",
    "derived_bootstrap",
    "derived_floor",
    "estimand_floor_reasons",
    "estimand_floors",
    "estimate_covariance",
    "estimate_curves",
    "inference_status",
    "linear_functional",
    "median_covariance",
    "median_derived",
    "ratio_contrast",
    "refuse_odds_ratio",
    "repeat_spread",
    "reported_status",
    "select_estimates",
    "shared_family",
    "shared_partition",
    "smooth_contrast",
    "sole_estimate",
    "split_noise_lines",
    "transform_estimate",
]

RatioKind = Literal["rr", "or"]


def sole_estimate(estimates: Mapping[str, ParameterEstimate]) -> ParameterEstimate:
    """Return the sole estimate, refusing to guess on a multi-parameter result."""
    if len(estimates) != 1:
        raise ValueError(
            "this result contains multiple parameters; index the one you want from "
            f"{list(estimates)}"
        )
    return next(iter(estimates.values()))


def select_estimates(
    estimates: Mapping[str, ParameterEstimate], names: Sequence[str] | None
) -> tuple[str, ...]:
    """Normalize and validate a requested ordered subset of estimates.

    A bare string is refused rather than split into its characters: ``names`` is a sequence
    of names, so one name is passed as ``["ate"]``.
    """
    if isinstance(names, str):
        raise TypeError(
            f"parameter names are a sequence of names; got the string {names!r}. Pass "
            f"[{names!r}] for one parameter. This result reports {list(estimates)}"
        )
    chosen = tuple(estimates) if names is None else tuple(names)
    if not chosen:
        raise ValueError(f"no parameters selected; this result reports {list(estimates)}")
    missing = [name for name in chosen if name not in estimates]
    if missing:
        raise KeyError(f"unknown parameter(s) {missing}; this result reports {list(estimates)}")
    return chosen


def estimate_curves(estimates: Mapping[str, ParameterEstimate]) -> dict[str, FloatArray]:
    """Influence curves in the result's stable report order."""
    return {name: estimate.influence_curve for name, estimate in estimates.items()}


def _missing_cluster_error(
    estimates: Iterable[ParameterEstimate], cluster: Any
) -> ValueError | None:
    """A count identifies grouped rows but cannot recover their membership."""
    if cluster is not None:
        return None
    for estimate in estimates:
        if estimate.n_clusters < estimate.n:
            return ValueError(
                f"{estimate.name} records {estimate.n_clusters} clusters for {estimate.n} rows. "
                "Pass cluster=result.data.cluster."
            )
    return None


def covariance_rule(
    estimates: Mapping[str, ParameterEstimate],
    names: Sequence[str],
    *,
    cluster: Any = None,
) -> CovarianceRule:
    """The one covariance rule every selected estimate declares.

    A selection that mixes rules is refused. No derivation here supplies the
    cross-covariance between a centred curve and a raw second moment. A selection of
    ``"switched"`` estimates is refused too: their variance is not the variance of their
    curves, so a contrast of the curves would report the influence-curve variance beside
    inputs that report the predictable variation.

    Pass ``cluster=result.data.cluster`` if a selected estimate records fewer
    clusters than rows.
    """
    rules = {estimates[name].covariance_rule for name in names}
    if "switched" in rules:
        raise CapabilityError.from_refusal(SWITCHED_REFUSAL)
    if len(rules) != 1:
        raise ValueError(
            f"the selected estimates {list(names)} declare different covariance rules "
            f"{sorted(rules)}; select estimates that share one rule"
        )
    rule = rules.pop()
    if rule == "second_moment" and cluster is not None:
        raise ValueError(_SECOND_MOMENT_CLUSTER_REFUSAL)
    if error := _missing_cluster_error((estimates[name] for name in names), cluster):
        raise error
    return rule


def shared_partition(
    estimates: Mapping[str, ParameterEstimate],
    names: Sequence[str],
    rule: CovarianceRule,
    *,
    cluster: Any = None,
) -> FoldPartition | None:
    """The one validation partition the selected ``"fold_evaluated"`` estimates read.

    ``None`` under any other rule, and for unclustered fold-evaluated estimates that read
    their curves alone. A selection whose estimates carry different partition records, or
    none where one is needed, is refused: the joint covariance of a clustered
    fold-evaluated fit is a sum over its validation folds.

    Pass ``cluster=result.data.cluster`` if a selected estimate records fewer
    clusters than rows.
    """
    if error := _missing_cluster_error((estimates[name] for name in names), cluster):
        raise error
    if rule != "fold_evaluated":
        return None
    if cluster is not None and any(
        estimates[name].partition is None or estimates[name].partition.cluster is None  # type: ignore[union-attr]
        for name in names
    ):
        raise ValueError(FOLD_PARTITION_REFUSAL)
    # Records are compared by content: each group of a fit builds its own record over the
    # same fold arrays.
    records = {
        None if record is None else record._cache_token(): record
        for record in (estimates[name].partition for name in names)
    }
    if len(records) != 1:
        raise ValueError(
            f"the selected estimates {list(names)} are fold-evaluated on different validation "
            "partitions, so their joint covariance is not defined; select estimates of one fit"
        )
    return next(iter(records.values()))


def inference_status(
    estimates: Mapping[str, ParameterEstimate],
    names: Sequence[str],
) -> InferenceStatus:
    """The one inference status every selected estimate declares.

    A selection that mixes fit statuses is refused. A contrast of one inferential estimate
    and one working-mechanism plug-in estimate is not inference, and inheriting the
    inferential status would launder the refused half into an interval.

    A status of :data:`~cleverly._inference_status.PARAMETER_STATUSES` belongs to one
    parameter and sits beside its fit's status. A selection that reads such a parameter
    takes it, through :func:`~cleverly._inference_status.precedent_status`, so a contrast of
    a constant-node risk and an ordinary one is a constant-node diagnostic.
    """
    statuses = {estimates[name]._derived_inference for name in names}
    fit_level = {status for status in statuses if status not in PARAMETER_STATUSES}
    if len(fit_level) > 1:
        raise ValueError(
            f"the selected estimates {list(names)} declare different inference statuses "
            f"{sorted(statuses)}; a contrast is inferential output or it is not"
        )
    if len(fit_level) < len(statuses):
        return precedent_status(statuses)
    return statuses.pop()


def shared_family(estimates: Sequence[ParameterEstimate]) -> OutcomeFamily | None:
    """The outcome family every input of a derived estimate records, or ``None``.

    Parameters
    ----------
    estimates : sequence of ParameterEstimate
        The inputs of the derived estimate.

    Returns
    -------
    str or None
        The one :attr:`~cleverly.inference.ParameterEstimate.outcome_family` the inputs share,
        and ``None`` when they record different families or any records none.
    """
    families = {estimate.outcome_family for estimate in estimates}
    return families.pop() if len(families) == 1 else None


def reported_status(estimates: Mapping[str, ParameterEstimate]) -> InferenceStatus:
    """The one inference status of the fit a report holds.

    A report with no estimate refuses nothing, so its status is ``"influence_curve"``.
    Otherwise this is :func:`inference_status` over every estimate, which refuses a mix of
    fit statuses. A parameter status
    (:data:`~cleverly._inference_status.PARAMETER_STATUSES`) is not the fit's, so it is left
    out unless every estimate declares one.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one report, keyed by name.

    Returns
    -------
    str
        One of :data:`~cleverly.inference.influence.InferenceStatus`.

    Raises
    ------
    ValueError
        When the estimates declare two different fit statuses. A parameter status beside
        the fit status does not raise.
    """
    if not estimates:
        return "influence_curve"
    fitted = tuple(
        name for name, estimate in estimates.items() if estimate.inference not in PARAMETER_STATUSES
    )
    return inference_status(estimates, fitted or tuple(estimates))


#: The floor reason of an estimate derived after the fit from inputs below 40 clusters.
DERIVED_FLOOR_REASON = "derived after the fit"


def derived_floor(
    estimates: Mapping[str, ParameterEstimate],
    names: Sequence[str],
    status: InferenceStatus,
) -> tuple[InferenceStatus, dict[str, Any]]:
    """The status and floor fields of an estimate derived from ``names`` after the fit.

    No study measured a function of a fit's estimates that the fit did not report, so a derived
    estimate has no floor of its own (X54 (l)). When any input carries a floor family and the
    fewest effective clusters an input read rounds below 40 (``floor(K + 0.5)``), the derived
    estimate takes
    :data:`~cleverly._inference_status.UNMEASURED_ESTIMAND_STATUS` beside ``status``, through
    :func:`~cleverly._inference_status.precedent_status`, so a withheld input status still wins.
    Its floor is 40 and its reason :data:`DERIVED_FLOOR_REASON`.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.
    names : sequence of str
        The inputs of the derived estimate.
    status : str
        The status the inputs share (:func:`inference_status`).

    Returns
    -------
    tuple of (str, dict)
        The derived estimate's status, and its floor fields for
        :func:`~cleverly.inference.influence.make_estimate` (empty for inputs without a floor
        family).
    """
    floored = [estimates[key] for key in names if estimates[key].floor_family is not None]
    counts = [item.effective_clusters for item in floored if item.effective_clusters is not None]
    if not floored or not counts:
        return status, {}
    fewest = min(counts)
    fields: dict[str, Any] = {
        "floor_family": floored[0].floor_family,
        "effective_clusters": fewest,
        "estimand_floor": FEW_CLUSTER_THRESHOLD,
    }
    if rounded_clusters(fewest) >= FEW_CLUSTER_THRESHOLD:
        return status, fields
    derived = precedent_status((status, UNMEASURED_ESTIMAND_STATUS))
    if derived == UNMEASURED_ESTIMAND_STATUS:
        fields["floor_reason"] = DERIVED_FLOOR_REASON
    return derived, fields


def estimand_floors(estimates: Mapping[str, ParameterEstimate]) -> dict[str, int]:
    """Each estimate's own few-cluster floor, for the estimates that carry one.

    A clustered fit of a floor family records on each estimate the floor its status was read
    at (:attr:`~cleverly.inference.ParameterEstimate.estimand_floor`): the measured floor of
    its kind, or 40 when no study sets it (X54 (l)). An unclustered fit, or a fit outside
    the floor families, records none, and this is empty.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.

    Returns
    -------
    dict of str to int
        The floor of each estimate that records one, keyed by name.
    """
    return {
        name: int(estimate.estimand_floor)
        for name, estimate in estimates.items()
        if estimate.estimand_floor is not None
    }


def estimand_floor_reasons(estimates: Mapping[str, ParameterEstimate]) -> dict[str, str]:
    """Why each estimate without a measured floor reads 40, for those that record a reason.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.

    Returns
    -------
    dict of str to str
        The reason of each estimate that records one, one of
        :data:`~cleverly._inference_status.UNMEASURED_REASONS`, keyed by name.
    """
    return {
        name: estimate.floor_reason
        for name, estimate in estimates.items()
        if estimate.floor_reason is not None
    }


#: Why a fit with ``variance="policy_weighted"`` reports no joint covariance matrix.
POLICY_COVARIANCE_REFUSAL = (
    "under variance='policy_weighted' the fit defines the variance of each linear functional "
    "as a maximum, which is not a covariance matrix; use contrast()."
)


#: Why an estimate with the boundary-node supplement has no joint covariance matrix.
NODE_COVARIANCE_REFUSAL = (
    "the boundary-node supplement bounds the variance of each functional of the levels by a "
    "per-unit sum of absolute loadings, which is not a quadratic form, so no covariance "
    "matrix carries it."
)


def shared_policy(estimates: Mapping[str, ParameterEstimate], names: Sequence[str]) -> Any:
    """The one policy-weighted covariance the selected estimates share.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.
    names : sequence of str
        The selected names, each under the ``"policy_weighted"`` rule.

    Returns
    -------
    PolicyCovariance
        The covariance of the first selected estimate, which every other one shares.

    Raises
    ------
    CapabilityError
        When the selected estimates come from different policy-weighted fits.
    """
    records = [estimates[name].policy for name in names]
    if any(record is None for record in records):
        raise ValueError(
            f"the selected estimates {list(names)} declare covariance_rule='policy_weighted' "
            "without a policy-weighted record"
        )
    # Content equality: two separately run fits pass only with identical matrices, which
    # needs identical data and seeds, and their curves then agree as well.
    first = records[0].covariance  # type: ignore[union-attr]
    if any(not first.same_as(record.covariance) for record in records[1:]):  # type: ignore[union-attr]
        raise CapabilityError(
            f"the selected estimates {list(names)} read different policy-weighted "
            "covariances, so they come from different fits and no joint variance is defined.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Select estimates of one fit.",
        )
    return first


def shared_node(estimates: Mapping[str, ParameterEstimate], names: Sequence[str]) -> Any:
    """The one set of boundary-node loadings the selected estimates share, or ``None``.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.
    names : sequence of str
        The selected names.

    Returns
    -------
    NodeLoadings or None
        The loadings of the selected estimates that carry the boundary-node supplement, or
        ``None`` when none does. A selected estimate without one reads no flagged node, so
        it enters a derived estimate's node gradient with zeros.

    Raises
    ------
    CapabilityError
        When the selected estimates carry loadings of different fits.
    """
    records = [estimates[name].node for name in names if estimates[name].node is not None]
    if not records:
        return None
    first = records[0].loadings  # type: ignore[union-attr]
    if any(not first.same_as(record.loadings) for record in records[1:]):  # type: ignore[union-attr]
        raise CapabilityError(
            f"the selected estimates {list(names)} read the boundary-node loadings of "
            "different fits, so no joint node bound is defined.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Select estimates of one fit.",
        )
    return first


def shared_jackknife(estimates: Mapping[str, ParameterEstimate], names: Sequence[str]) -> Any:
    """The one jackknife covariance the selected estimates share, or ``None``.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.
    names : sequence of str
        The selected names.

    Returns
    -------
    JackknifeCovariance or None
        The covariance of the selected estimates of a ``cluster_variance="jackknife"`` fit, or
        ``None`` when none carries a jackknife record.

    Raises
    ------
    CapabilityError
        When some selected estimates carry a jackknife record and others do not, or when they
        carry the records of different fits: no joint jackknife variance is then defined.
    """
    records = [estimates[name].jackknife for name in names]
    present = [record for record in records if record is not None]
    if not present:
        return None
    if len(present) != len(records):
        raise CapabilityError(
            f"the selected estimates {list(names)} mix a cluster jackknife variance with an "
            "influence-curve variance, so no joint variance is defined.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Select estimates of one cluster_variance='jackknife' fit.",
        )
    first = present[0].covariance
    if any(not first.same_as(record.covariance) for record in present[1:]):
        raise CapabilityError(
            f"the selected estimates {list(names)} read the jackknife covariances of "
            "different fits, so no joint variance is defined.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Select estimates of one fit.",
        )
    return first


def shared_replicates(estimates: Mapping[str, ParameterEstimate], names: Sequence[str]) -> Any:
    """The one replicate record the selected estimates share, or ``None``.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.
    names : sequence of str
        The selected names.

    Returns
    -------
    ReplicateVariance or None
        The first selected estimate's replicate record, whose design, route and refit
        covariance every selected estimate shares, or ``None`` when none carries one.

    Raises
    ------
    CapabilityError
        When some selected estimates carry a replicate variance and others do not, or when
        they carry the designs, routes or refit covariances of different fits.
    """
    records = [estimates[name].replicate for name in names]
    present = [record for record in records if record is not None]
    if not present:
        return None
    if len(present) != len(records):
        raise CapabilityError(
            f"the selected estimates {list(names)} mix a replicate variance with another "
            "variance, so no joint variance is defined.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Select estimates of one fit with replicates=.",
        )
    first = present[0]
    for record in present[1:]:
        same = record.design is first.design and record.route == first.route
        if first.covariance is None or record.covariance is None:
            same = same and first.covariance is record.covariance
        elif same:
            same = first.covariance.same_as(record.covariance)
        if not same:
            raise CapabilityError(
                f"the selected estimates {list(names)} read the replicate variances of "
                "different fits, so no joint variance is defined.",
                reason=RefusalReason.INFERENCE_GAP,
                alternative="Select estimates of one fit.",
            )
    return first


def _derived_refits(
    estimates: Mapping[str, ParameterEstimate], names: Sequence[str]
) -> tuple[Any, Any]:
    """The jackknife and the replicate record that a function of the selected estimates reads.

    An estimate that a status withholds has no covariance over the refits
    (:func:`~cleverly.inference.cluster_jackknife.reads_refits`). A function of it is withheld
    too, so its variance is only a diagnostic, and it comes from the curves. Without this a fit
    whose restricted mean reads one withheld risk would stop.
    """
    outside = [estimates[name] for name in names if not reads_refits(estimates[name])]
    if any(item.jackknife is None for item in outside):
        jackknife = None
    else:
        jackknife = shared_jackknife(estimates, names)
    if any(item.replicate is not None and item.replicate.covariance is None for item in outside):
        estimates = {
            name: item
            if item.replicate is None
            else replace(item, replicate=replace(item.replicate, covariance=None))
            for name, item in ((name, estimates[name]) for name in names)
        }
    return jackknife, shared_replicates(estimates, names)


def _reported_stack(
    estimate: ParameterEstimate,
    policy: Any = None,
    node: Any = None,
    jackknife: Any = None,
    refit: Any = None,
    terms: ClusterTerms | None = None,
) -> FloatArray:
    """The reported-scale curve, followed by the reported-scale gradients it carries.

    A contrast, a ratio and a transform act linearly on the curve. The policy gradient and the
    boundary-node gradient over the fit's levels move under the same map, so stacking them
    below the curve lets one computation carry all of them. An estimate without a node record
    carries a zero node gradient: it reads no flagged node. ``terms`` are the estimate's
    per-cluster terms at its own centring mass (:func:`_input_terms`), linear in its curve too.
    """
    parts = [_reported_vector(estimate, estimate.influence_curve)]
    if policy is not None:
        assert estimate.policy is not None
        parts.append(_reported_vector(estimate, estimate.policy.gradient))
    if node is not None:
        if estimate.node is None:
            parts.append(np.zeros(len(node.levels)))
        else:
            parts.append(_reported_vector(estimate, estimate.node.gradient))
    if jackknife is not None:
        assert estimate.jackknife is not None
        parts.append(_reported_vector(estimate, estimate.jackknife.gradient))
    if refit is not None:
        assert estimate.replicate is not None and estimate.replicate.gradient is not None
        parts.append(_reported_vector(estimate, estimate.replicate.gradient))
    if terms is not None:
        parts.append(_reported_vector(estimate, terms.variance))
        parts.append(_reported_vector(estimate, terms.band))
    return np.concatenate(parts)


def _split_stack(
    vector: FloatArray,
    policy: Any = None,
    node: Any = None,
    jackknife: Any = None,
    refit: Any = None,
    n_terms: int | None = None,
) -> tuple[FloatArray, dict[str, Any]]:
    """The curve, and the ``make_estimate`` arguments of the gradients, from a stacked vector.

    ``n_terms`` is the number of clusters when :func:`_reported_stack` stacked cluster terms.
    """
    carried: dict[str, Any] = {}
    if n_terms is not None:
        carried.update(
            cluster_terms=ClusterTerms(vector[-2 * n_terms : -n_terms], vector[-n_terms:])
        )
        vector = vector[: -2 * n_terms]
    if refit is not None:
        k = len(refit.names)
        carried.update(refit_gradient=vector[-k:])
        vector = vector[:-k]
    if jackknife is not None:
        k = len(jackknife.names)
        carried.update(jackknife=jackknife, jackknife_gradient=vector[-k:])
        vector = vector[:-k]
    if node is not None:
        k = len(node.levels)
        carried.update(node=node, node_gradient=vector[-k:])
        vector = vector[:-k]
    if policy is not None:
        k = len(policy.names)
        carried.update(policy=policy, gradient=vector[-k:])
        vector = vector[:-k]
    return vector, carried


def _derived_unseen(
    inputs: Sequence[ParameterEstimate], slopes: Sequence[float]
) -> UnseenShift | None:
    """The possible shift of a function of ``inputs``, or ``None`` when no input carries one.

    ``slopes`` are the function's derivatives in each input's reported value, on the function's own
    inference scale, so a mean that cancels between the inputs has no weight.
    """
    carried = [item.unseen for item in inputs if item.unseen is not None]
    if not carried:
        return None
    record = carried[0].record
    if any(not record.same_as(other.record) for other in carried[1:]):
        raise CapabilityError(
            f"the selected estimates {[item.name for item in inputs]} read the unseen treatment "
            "histories of different fits, so no joint shift is defined.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Select estimates of one fit.",
        )
    gradient = np.zeros(len(record.names))
    for item, slope in zip(inputs, slopes, strict=True):
        if item.unseen is not None:
            gradient += float(slope) * item.reported_slope * item.unseen.gradient
    return UnseenShift(record, gradient)


def _analytic_variance(estimate: ParameterEstimate) -> float:
    """The variance of the estimate's curve under its rule, before a refit variance replaced it.

    With a boundary node it holds the binomial part of the supplement alone, as the rule for unseen
    histories reads it (:func:`~cleverly.inference.node_variance.analytic_decision_variance`).
    """
    supplement = 0.0 if estimate.node is None else estimate.node.decision_variance
    if estimate.replicate is not None and estimate.replicate.covariance is not None:
        return linearized_variance(estimate, estimate.replicate.design) + supplement
    if estimate.jackknife is not None:
        return estimate.jackknife.influence_variance + supplement
    return analytic_decision_variance(estimate.variance, estimate.node)


def _judged_unseen(
    estimate: ParameterEstimate,
    inputs: Sequence[ParameterEstimate],
    slopes: Sequence[float],
    support_of: Callable[[InferenceStatus], Support],
) -> ParameterEstimate:
    """A finished function of ``inputs``, judged by its own shift from unseen histories.

    Its own test comes beside the status it inherits: two means can each be shown and their
    difference be withheld, because the difference has a much smaller standard error.
    """
    if estimate.inference == UNSEEN_HISTORY_STATUS:
        earlier = [
            (item.design_status or "influence_curve")
            if item.inference == UNSEEN_HISTORY_STATUS
            else item.inference
            for item in inputs
        ]
        # The unseen histories come first, so they hide a truncation that is the result's own.
        ratio, reach = estimate.bound_ratio, estimate.omission_reach
        if ratio is not None and reach is not None and bound_hides(ratio, reach):
            earlier.append(TRUNCATED_CUMULATIVE_STATUS)
        before = precedent_status(earlier)
        estimate = replace(estimate, design_status=before)
    unseen = _derived_unseen(inputs, slopes)
    if unseen is None:
        return estimate
    return with_unseen(estimate, unseen, _analytic_variance(estimate), support_of)


def _replicate_arguments(
    estimates: Mapping[str, ParameterEstimate],
    names: Sequence[str],
    replicate: Any,
    carried: dict[str, Any],
) -> dict[str, Any]:
    """The ``make_estimate`` replicate arguments of a derived estimate, from its inputs."""
    if replicate is None:
        return {}
    gradient = carried.pop("refit_gradient", None)
    if replicate.covariance is None:
        return {"replicates": replicate.design}
    failed = sorted(
        {
            code
            for name in names
            for code in estimates[name].replicate.failed_replicates  # type: ignore[union-attr]
        }
    )
    return {"replicates": replicate.design, "refit": (replicate.covariance, gradient, failed)}


def _jackknife_failed(
    estimates: Mapping[str, ParameterEstimate], names: Sequence[str], jackknife: Any
) -> dict[str, Any]:
    """The failed refits a derived estimate inherits from its inputs, as a ``make_estimate`` key."""
    if jackknife is None:
        return {}
    failed = sorted(
        {
            code
            for name in names
            for code in (estimates[name].jackknife.failed_refits)  # type: ignore[union-attr]
        }
    )
    return {"jackknife_failed": tuple(failed)}


def estimate_covariance(
    estimates: Mapping[str, ParameterEstimate],
    names: Sequence[str] | None,
    *,
    cluster: Any = None,
) -> FloatArray:
    """Joint covariance under the rule the selected estimates declare.

    Hidden variance enters each diagonal after leverage scaling. No part of it
    is shared between contrasts in the off-diagonal entries. A new contrast
    can select a different group of hidden outcomes, so projecting this matrix
    cannot recover its allowance.

    The ``"centered"`` rule is the sample covariance at the observation or declared cluster
    unit. The ``"second_moment"`` rule is the raw second moment. The ``"fold_evaluated"``
    rule is :func:`~cleverly.inference.cluster.fold_evaluated_covariance` on the estimates'
    shared partition, whose diagonal is their stored cross-validated variance. Under each
    rule, an estimate's diagonal entry does not depend on which other estimates are selected.

    An estimate under the arm leverage correction scales its row and column by the square root
    of its multiplier (:func:`leverage_scaled`), so the diagonal stays its stored variance.

    Estimates of a cross-fitted learned rule add the positive part of their joint covariance
    between folds (:func:`~cleverly.inference.fold_covariance.fold_covariance_matrix`). With one
    learned value the diagonal stays the stored variance. With several, such as two strata, a
    diagonal entry can exceed it and depends on the selection: read ``std_error`` for one
    estimate. Estimates whose rules come from different folds are refused.

    Pass ``cluster=result.data.cluster`` if a selected estimate records fewer
    clusters than rows.
    """
    chosen = select_estimates(estimates, names)
    covariance = _rule_covariance(estimates, chosen, cluster=cluster)
    records = [estimates[name].folds for name in chosen]
    if shared_folds(records, chosen):
        covariance = covariance + fold_covariance_matrix(records)
    covariance = leverage_scaled(covariance, estimates, chosen)
    for index, name in enumerate(chosen):
        if estimates[name].supplies_inference:
            covariance[index, index] += estimates[name]._added
    return covariance


def leverage_scaled(
    covariance: FloatArray, estimates: Mapping[str, ParameterEstimate], chosen: Sequence[str]
) -> FloatArray:
    """``covariance`` with each corrected estimate's row and column scaled by its multiplier.

    The arm leverage correction (X151-F5) multiplies an estimate's variance by
    :attr:`~cleverly.inference.influence.LeverageCorrection.multiplier`. Scaling the row and the
    column of each such estimate by the square root of its multiplier carries the correction to
    the joint matrix: its diagonal is each stored variance, and its correlations are unchanged.
    A median over splits that holds added variance is the exception: only its base takes the
    multiplier, so with several names its diagonal need not equal the stored variance.
    A refit variance (``scales_variance`` false) is left as it is.
    """
    if len(chosen) == 1:
        item = estimates[chosen[0]]
        if (
            item._split_base is not None
            and item.leverage is not None
            and item.leverage.scales_variance
        ):
            # Only the base of a median takes leverage. The aggregate matrix
            # cannot separate the two medians after norm ordering.
            return np.array([[item.variance]], dtype=float)
    scale = np.ones(len(chosen))
    for index, name in enumerate(chosen):
        record = estimates[name].leverage
        if record is not None and record.scales_variance:
            scale[index] = np.sqrt(record.multiplier)
    if np.all(scale == 1.0):
        return covariance
    return np.asarray(covariance * np.outer(scale, scale), dtype=float)


def _rule_covariance(
    estimates: Mapping[str, ParameterEstimate],
    chosen: Sequence[str],
    *,
    cluster: Any = None,
) -> FloatArray:
    """:func:`estimate_covariance` before the leverage scaling."""
    rule = covariance_rule(estimates, chosen, cluster=cluster)
    if rule == "policy_weighted":
        raise CapabilityError(
            POLICY_COVARIANCE_REFUSAL,
            reason=RefusalReason.INFERENCE_GAP,
            alternative=(
                "Call contrast() for the variance of a smooth function of the estimates, or "
                "refit with variance='influence_curve' for the covariance matrix."
            ),
        )
    supplemented = [name for name in chosen if estimates[name].node is not None]
    if supplemented:
        raise CapabilityError(
            f"{supplemented} add a boundary-node variance: " + NODE_COVARIANCE_REFUSAL,
            reason=RefusalReason.INFERENCE_GAP,
            alternative=(
                "Call contrast() for the variance of a smooth function of the estimates, or "
                "report horizons at which the followers hold both outcome values."
            ),
        )
    replicate = shared_replicates(estimates, chosen)
    if replicate is not None and replicate.covariance is not None:
        # The refitted replicate covariance of the reported estimates, carried to the selection
        # by each estimate's gradient, as the jackknife's below.
        records = [estimates[name].replicate for name in chosen]
        rows = []
        for record in records:
            # shared_replicates checked that every selected estimate carries a refit record.
            assert record is not None and record.gradient is not None
            rows.append(np.asarray(record.gradient, dtype=float))
        gradients = np.vstack(rows)
        covariance = gradients @ replicate.covariance.matrix @ gradients.T
        for index, record in enumerate(records):
            if record is not None and record.failed_replicates:
                covariance[index, :] = np.nan
                covariance[:, index] = np.nan
        return np.asarray(covariance, dtype=float)
    if replicate is not None:
        return replicate_covariance(
            np.column_stack([estimates[name].influence_curve for name in chosen]),
            replicate.design,
        )
    jackknife = shared_jackknife(estimates, chosen)
    if jackknife is not None:
        # The jackknife covariance of the reported estimates, carried to the selection by
        # each estimate's gradient on its inference scale. A failed refit leaves its entries
        # undefined.
        gradients = np.vstack([estimates[name].jackknife.gradient for name in chosen])  # type: ignore[union-attr]
        covariance = gradients @ jackknife.matrix @ gradients.T
        for index, name in enumerate(chosen):
            if estimates[name].jackknife.failed_refits:  # type: ignore[union-attr]
                covariance[index, :] = np.nan
                covariance[:, index] = np.nan
        return np.asarray(covariance, dtype=float)
    curves = np.column_stack([estimates[name].influence_curve for name in chosen])
    if rule == "second_moment":
        return stacked_second_moment_covariance(curves)
    if rule == "fold_evaluated":
        partition = shared_partition(estimates, chosen, rule, cluster=cluster)
        if partition is None or partition.cluster is None:
            return fold_evaluated_covariance(curves, partition)
        cluster = partition.cluster
    if cluster is not None and (
        rule == "fold_evaluated"
        or any(estimates[name].cluster_terms is not None for name in chosen)
    ):
        terms = [_estimate_terms(estimates[name], cluster).variance for name in chosen]
        return terms_covariance(np.column_stack(terms), curves.shape[0])
    return influence_covariance(
        curves, cluster=cluster, centring=_centrings(estimates, chosen, curves.shape[0])
    )


def _centrings(
    estimates: Mapping[str, ParameterEstimate], chosen: Sequence[str], n: int
) -> FloatArray | None:
    """The ``(n, k)`` centring masses of the chosen estimates, or ``None`` for one per row."""
    own = [estimates[name].centring for name in chosen]
    if all(item is None for item in own):
        return None
    return np.column_stack(
        [np.ones(n) if item is None else np.asarray(item, dtype=float) for item in own]
    )


def _estimate_terms(estimate: ParameterEstimate, cluster: Any) -> ClusterTerms:
    """The per-cluster terms of an estimate: those it stores, else its curve's at its own mass."""
    if estimate.cluster_terms is not None:
        return estimate.cluster_terms
    if estimate.partition is not None:
        return fold_cluster_terms(
            estimate.influence_curve, estimate.partition.folds, cluster, estimate.centring
        )
    return cluster_terms(estimate.influence_curve, cluster, estimate.centring)


def _input_terms(
    estimates: Mapping[str, ParameterEstimate], chosen: Sequence[str], rule: str, cluster: Any
) -> tuple[list[ClusterTerms | None], FloatArray | None]:
    """The terms and the centring mass a derived estimate's clustered variance reads.

    The inputs of one mass give a curve centred on that mass, so the mass is returned and no
    terms are. Inputs of different masses, a stratum's with another's or an ATT with an ATE,
    have no common one: each input's terms are taken at its own mass, and the derived
    estimate carries the gradient's combination of them. Its variance is then the gradient's
    quadratic form with :func:`~cleverly.inference.influence_covariance` of the inputs, each
    column at its own mass. A clustered fold-evaluated estimate always carries its terms,
    which centre inside its validation folds.
    """
    inputs = [estimates[name] for name in chosen]
    first = inputs[0].centring
    if (
        cluster is None
        or rule not in ("centered", "fold_evaluated")
        or (
            all(item.cluster_terms is None for item in inputs)
            and all(same_centring(first, item.centring) for item in inputs)
        )
    ):
        return [None] * len(inputs), first
    return [_estimate_terms(item, cluster) for item in inputs], None


class DerivedStamp(NamedTuple):
    """What the rows or clusters that decide a derived estimate give it.

    ``withheld`` is the status that withholds its interval, or ``None``. ``reference_df`` and
    ``deciding_df`` are its fields of those names.
    """

    withheld: InferenceStatus | None = None
    reference_df: float | None = None
    deciding_df: float | None = None


#: ``(slopes, curve) -> DerivedStamp``: the reference of a derived estimate read from its own
#: gradient in the reported inputs and its own curve, not from its inputs' references.
DerivedReference = Callable[[Sequence[float], FloatArray], DerivedStamp]


def _decided(
    inputs: Sequence[ParameterEstimate],
    slopes: Sequence[float],
    status: InferenceStatus,
    support: Support,
) -> tuple[InferenceStatus, float | None, dict[str, Any], Support, tuple[DecidingCombination, ...]]:
    """The status, ``reference_df``, deciding fields, support and records of a function.

    Projection coefficients give the function the units that decide *it*
    (:func:`~cleverly.inference.influence.derived_deciding`).  Any other inputs give it the
    smallest degrees of freedom among them.
    """
    if status == TRUNCATED_CUMULATIVE_STATUS and any(
        item.first_order_curve is not None for item in inputs
    ):
        return status, None, {}, support, ()
    lowered = [item.deciding_df for item in inputs if item.deciding_df is not None]
    fields: dict[str, Any] = {"deciding_df": min(lowered)} if lowered else {}
    own = derived_deciding(inputs, slopes) if supplies_inference(status) else None
    if own is None:
        return status, minimum_reference_df(inputs), fields, support, ()
    if own.withheld is not None:
        return own.withheld, None, {**own.fields, "design_status": status}, support, own.parts
    if own.note is not None:
        status = precedent_status((status, SPARSE_ARM_STATUS))
        support = experimental_for(support, own.note)
    return status, own.reference_df, own.fields, support, own.parts


def _status_before_deciding(
    estimates: Mapping[str, ParameterEstimate], chosen: Sequence[str], own: bool = False
) -> InferenceStatus:
    """The status of a function of ``chosen``, before the units that decide it are counted.

    A projection coefficient that too few units decide is withheld, but a combination of it can
    rest on many: two levels coded against a thin reference level have a dense difference.  So
    that status is read again for the combination (:func:`derived_deciding`), and here each
    withheld input gives the status it had before.  ``own`` says that the caller reads the units
    from a record of its own (:data:`DerivedReference`), so the inputs need carry none.
    """
    status = inference_status(estimates, chosen)
    inputs = [estimates[key] for key in chosen]
    if status != FEW_DECIDING_UNITS_STATUS or not (own or all(item.deciding for item in inputs)):
        return status
    return precedent_status(item.design_status or item.inference for item in inputs)


class _DefaultDifference(str):
    """Distinguish omission from an explicit scale while displaying 'difference'."""


_DEFAULT_DIFFERENCE = cast(Scale, _DefaultDifference("difference"))


_UNCHECKED = "Hidden outcomes were not checked for this contrast of derived estimates."


def _input_reason(inputs: Sequence[ParameterEstimate], *, mapped: bool = False) -> str:
    if len(inputs) == 2 and any(
        item.scale != "level"
        and not item._adaptive_checked
        and (item._contrast is not None or item.components is not None or item._split_added)
        for item in inputs
    ):
        return _UNCHECKED
    if any(item._flag for item in inputs):
        return _DERIVED_REASON
    if any(
        (item._before_mar if mapped else item._added)
        or item._split_added
        or item._inherited_flag == _DROPPED_REASON
        for item in inputs
    ):
        return _DROPPED_REASON
    return ""


def attributable(
    estimate: ParameterEstimate,
    arm: Any,
    natural: Any,
    reference: float,
    observed: float,
    *,
    fold: bool = False,
    surfaces: tuple[FloatArray, FloatArray] | None = None,
    grouped: tuple[IntArray, tuple[FloatArray, FloatArray] | None] | None = None,
    iid: tuple[FloatArray, FloatArray] | None = None,
    delayed: bool = False,
    response_pair: tuple[FloatArray, FloatArray] | None = None,
) -> ParameterEstimate:
    """Read both solves at the reported means, including a tilt when present."""
    from ._hidden import observed_variance

    if grouped is None and (
        estimate.n_clusters < estimate.n
        or estimate.stamped_df is not None
        or estimate.curve_t_reference
        or estimate.replicate is not None
    ):
        return estimate
    slopes = (
        (-1.0 / observed, reference / observed**2) if estimate.scale == "fraction" else (-1.0, 1.0)
    )
    component = None
    fraction = estimate.scale == "fraction"
    if natural.tilt is not None:
        if surfaces is None or response_pair is None:
            raise RuntimeError("A tilted comparison needs both fitted risks and response chances")
        component = (len(surfaces[0]), reference, observed, *surfaces)
    elif fraction or grouped is not None or iid is not None:
        if surfaces is None:
            raise RuntimeError("An attributable movement needs both fitted surfaces")
        component = (len(surfaces[0]), reference, observed, *surfaces)
    if fold:
        return replace(
            estimate,
            skew_interval=estimate.skew_interval if grouped is not None else True,
            _contrast=_PolicyInterval(
                0.0,
                1,
                estimate.variance,
                fold=(arm, natural, slopes, component, grouped, iid),
                grouped=grouped is not None,
            ),
        )
    bound = observed_variance(
        arm,
        natural,
        estimate.alpha,
        slopes,
        ratio=(component,) if component else None,
        grouped=grouped,
        iid=iid if grouped is None else None,
        response_pair=response_pair,
        fraction=fraction,
    )
    # A design with singleton IDs can receive a t reference only after this
    # solve. Keep X424 until the design actually supplies that reference.
    on_stamp = None
    if delayed:
        on_stamp = bound
        grouped = None
        bound = observed_variance(
            arm,
            natural,
            estimate.alpha,
            slopes,
            ratio=(component,) if (fraction or iid is not None) and component else None,
            iid=iid,
            fraction=fraction,
        )
    return replace(
        estimate,
        skew_interval=estimate.skew_interval if grouped is not None else True,
        _contrast=_PolicyInterval(
            bound,
            1,
            estimate.variance,
            on_stamp=on_stamp,
            grouped=grouped is not None,
        ),
    )


def policy_contrast(
    estimate: ParameterEstimate,
    inputs: Sequence[ParameterEstimate],
    slopes: Sequence[float],
    *,
    active: bool = True,
) -> ParameterEstimate:
    """Keep the gradient's bound for an immediate or subsequent change of scale."""
    from ._hidden import hidden_variance

    if (
        len(inputs) != 2
        or estimate.n_clusters < estimate.n
        or estimate.stamped_df is not None
        or estimate.curve_t_reference
        or estimate.replicate is not None
        or any(x.scale != "level" for x in inputs)
    ):
        return estimate
    one, zero = (x._record for x in inputs)
    if one is None or zero is None or not one.shared(zero):
        return estimate
    active = active or (
        one.population.target[1] == "mediation"
        and estimate.scale == "difference"
        and tuple(slopes) == (1.0, -1.0)
    )
    reason = ""
    if not one.compatible(zero):
        reason = "Incompatible policy records prevent checking for hidden variance."
    elif one.identical(zero):
        reason = (
            "No row of this sample tells the two policies apart. The interval and its "
            "p-value give no evidence of no effect."
        )
    bound = hidden_variance(one, zero, estimate.alpha, (float(slopes[0]), float(slopes[1])))
    part = _PolicyInterval(bound, one.decisions, max(x.variance for x in inputs), reason)
    return replace(estimate, _contrast=part, skew_interval=active or estimate.skew_interval)


def smooth_contrast(
    estimates: Mapping[str, ParameterEstimate],
    function: Callable[[FloatArray], float],
    names: Sequence[str],
    *,
    n: int,
    cluster: Any = None,
    alpha: float = 0.05,
    name: str | None = None,
    scale: Scale = _DEFAULT_DIFFERENCE,
    gradient: Callable[[FloatArray], FloatArray] | None = None,
    transform: Transform | None = None,
    support_kind: Kind = "derived",
    own_target: bool | None = None,
    reference_of: DerivedReference | None = None,
    _pair_weight: float | None = None,
    _unit_variance: float | None = None,
) -> ParameterEstimate:
    """Apply the delta method to a smooth function of jointly estimated parameters.

    The derived estimate inherits the covariance rule of its inputs, and its variance
    applies that rule to the derived influence curve. Before a leverage correction,
    the variance equals the gradient's quadratic form with the raw joint covariance
    on compatible scales. On a clustered fit the inputs can have different centring masses
    (two strata, or an ATT with an ATE). The quadratic form then reads each input's curve at
    its own mass, through the per-cluster terms the derived estimate carries
    (:attr:`~cleverly.inference.ParameterEstimate.cluster_terms`).
    :func:`estimate_covariance` reads input inference scales and includes marginal
    corrections. Apply the chain rule to the uncorrected curves and correct the projected
    variance once using the contrast's own arm contributions.

    For compatible binary risks with missing outcomes, the signed gradient
    determines a separate allowance in each draw. A nonlinear function can
    move further than its local approximation. Use the fitted attributable
    measures or the dedicated ratio calculation when those are the target.

    Subtracting two AdaptiveIPTW levels of the same solve can check hidden
    variance. Subtracting two derived differences uses the delta curve and loses
    their individual allowances.

    A point-treatment callback has experimental support even when its local value and
    derivative agree with a registered target.

    The identity holds before the arm leverage correction. A derived estimate takes one
    leverage multiplier of its own, read from the arms of all its inputs, while
    :func:`estimate_covariance` scales each input by that input's multiplier, so the two
    differ when the inputs' multipliers do.

    It inherits the inference status of its inputs too. A contrast of estimates the
    package supplies no inference for is itself refused, rather than becoming an
    interval that its inputs do not have. Its Student t reference takes the smallest
    degrees of freedom of its inputs (:func:`~cleverly.inference.influence.minimum_reference_df`).

    Omitting ``scale`` uses difference inference and leaves the plot quantity unspecified.
    With ``scale="ratio"`` the value must be positive. The estimate stores
    ``log_psi = log(value)`` and the curve divided by the value, which is the chain rule
    for the log. With ``transform=`` the curve is multiplied by the transform's slope at
    the value, and the interval is mapped back through the inverse. Input curves are first
    mapped from their inference scales to the reported scales that ``function`` reads.

    Two mechanisms carry one idea here: ``scale="ratio"`` with ``log_psi`` and
    ``transform=Transform.log()``. Both stay, because every registered ``rr`` and ``or``
    estimate stores ``log_psi``, and saved frames name it. For the same positive quotient
    ``x / y`` and gradient ``(1 / y, -x / y**2)``, both apply the log slope
    ``1 / (x / y)`` and give the same standard error and interval. Compare p-values
    with ``wald_test(null=1)`` on both, or use the same positive null on both.
    The ratio defaults to 1. The transformed contrast defaults to 0, outside the log domain.

    ``support_kind`` is the kind every input's support row must license
    (:func:`~cleverly._support.combine_support`): ``"derived"`` for a ratio or a contrast,
    and a restricted-mean kind for a restricted mean of a binned survival curve.
    ``own_target`` says who checks what the derived estimate estimates. By default nobody does,
    so on a row that declares the targets its studies measured the result is experimental
    (:func:`~cleverly._support.unchecked_derived`). ``False`` says that the caller checks it next
    and that each input must be measured too. ``True`` says that the caller checks it next as a
    target with cells of its own, so the records of the inputs before their target check are
    combined (:func:`~cleverly._support.before_target_check`).
    ``reference_of`` replaces the smallest degrees of freedom of the inputs by the derived
    estimate's own (:data:`DerivedReference`).  It is read only when the status of the inputs
    supplies inference, and the caller passes the inputs without the label of a sparse count,
    which it reads for the result itself.  A function of projection coefficients needs none: it
    reads the units that decide it from the records its inputs carry
    (:func:`~cleverly.inference.influence.derived_deciding`).

    Pass ``cluster=result.data.cluster`` if a selected estimate records fewer
    clusters than rows.
    """
    implicit = scale is _DEFAULT_DIFFERENCE
    if implicit:
        scale = "difference"
    check_transform_scale(scale, transform)
    chosen = select_estimates(estimates, names)
    rule = covariance_rule(estimates, chosen, cluster=cluster)
    status, floors = derived_floor(
        estimates,
        chosen,
        _status_before_deciding(estimates, chosen, own=reference_of is not None),
    )
    policy = shared_policy(estimates, chosen) if rule == "policy_weighted" else None
    node = shared_node(estimates, chosen)
    jackknife, replicate = _derived_refits(estimates, chosen)
    refit = None if replicate is None else replicate.covariance
    terms, centring = _input_terms(estimates, chosen, rule, cluster)
    n_terms = None if terms[0] is None else terms[0].variance.size
    stacked = any(item is not None for item in (policy, node, jackknife, refit, n_terms))
    if not stacked:
        curves = [_reported_curve(estimates[key]) for key in chosen]
    else:
        # Under the policy-weighted rule, with a boundary-node supplement, with a cluster
        # jackknife, or with a refitted replicate variance, each input's gradient over the
        # fit's levels rides below its curve, and so do its cluster terms when the inputs'
        # centring masses differ, so the delta method's one linear map carries them all.
        curves = [
            _reported_stack(estimates[key], policy, node, jackknife, refit, own)
            for key, own in zip(chosen, terms, strict=True)
        ]
    if _pair_weight is None or abs(_pair_weight) == 1.0:
        value, curve = delta_method(
            function,
            [estimates[key].psi for key in chosen],
            curves,
            gradient=gradient,
        )
    else:
        # Cancel equal rows exactly, including every gradient in the stack.
        value = function(np.array([estimates[key].psi for key in chosen]))
        curve = _pair_weight * (curves[0] - curves[1])
    inputs = [estimates[key] for key in chosen]
    slopes = _delta_gradient(function, [item.psi for item in inputs], gradient=gradient)
    # Decide the difference before changing its inference scale.
    active = np.flatnonzero(slopes)
    verified = False
    # A large intercept can swamp a 1e-6 difference and separate opposite slopes.
    # Use full-span secants only if the local derivatives agree to rounding and
    # the callback also matches that line on the grid.
    if (
        gradient is None
        and transform is None
        and scale in ("level", "difference")
        and 0 < len(active) <= 2
        and (len(active) == 2 or any(p._added for p in inputs))
        and all(p._record is not None and p._record.surface is not None for p in inputs)
        and abs(value) * np.finfo(float).eps > 1e-15 * max(abs(slopes))
    ):
        psi = np.array([item.psi for item in inputs])
        wide = slopes.copy()
        try:
            with warnings.catch_warnings(action="error"):
                for j in active:
                    low, high = psi.copy(), psi.copy()
                    low[j], high[j] = 0.0, 1.0
                    wide[j] = _scalar_value(function, high) - _scalar_value(function, low)
        except Exception:
            pass
        else:
            if (
                np.all(np.sign(wide) == np.sign(slopes))
                and max(abs(wide - slopes)) <= 2e6 * np.finfo(float).eps * abs(value)
                and _is_linear(function, psi.tolist(), wide)
            ):
                verified = True
                slopes = wide
                curve = np.column_stack(curves) @ slopes
    level_pair = False
    if scale == "difference" and cluster is None and len(active) == 2:
        i, j = active
        arms = inputs[i], inputs[j]
        if any(p._before_level for p in arms) and all(
            p.scale == "level" and p.bounds == (0.0, 1.0) for p in arms
        ):
            w = float(slopes[i])
            gap = arms[0].psi - arms[1].psi
            slope_error = abs(slopes[j] / w + 1)
            point_error = abs(value / w - gap)
            # Both slopes can round outwards. Central differences can also
            # lose precision on subtraction. Widen only the veto.
            tol = 1e-6 if gradient is None else 2.01e-9
            level_pair = slope_error <= tol and point_error <= 1e-9 + tol * abs(gap)
            matched = len(inputs) == 2 and max(slope_error, point_error) <= 1e-9
    pair_transform = transform if level_pair else None
    if level_pair:
        transform = None
        # Numerical slopes can veto a pair but cannot certify a new spacing.
        if (
            matched
            and _pair_weight is None
            and gradient is not None
            and w == -slopes[1]
            and abs(w) != 1
        ):
            _pair_weight = w
            curve = w * (curves[0] - curves[1])
    if reference_of is not None and not stacked:
        # Rows that cancel between the inputs are 0 by algebra, so no count reads their rounding.
        curve = cleared_sum(curve, np.abs(np.column_stack(curves)) @ np.abs(slopes))
    log_psi: float | None = None
    # The slope of the inference scale in the function's value, which the arms' gradients follow.
    outer = 1.0
    if scale == "ratio":
        if not (np.isfinite(value) and value > 0.0):
            raise ValueError(f"a ratio-scale contrast needs a positive value; got {value:.6g}")
        log_psi = float(np.log(value))
        # The same arithmetic as ``Transform.log()`` below, so the two routes agree bit for
        # bit.
        outer = 1.0 / value
        curve = outer * curve
    if transform is not None:
        outer = _transform_slope(value, transform)
        curve = outer * curve
    carried: dict[str, Any] = {}
    if stacked:
        curve, carried = _split_stack(curve, policy, node, jackknife, refit, n_terms)
        carried.update(_jackknife_failed(estimates, chosen, jackknife))
    carried.update(_replicate_arguments(estimates, chosen, replicate, carried))
    # The support and the reference read the status, so the bound's omission decides first.
    omission, status = _derived_omission(
        inputs, [outer * float(slope) for slope in slopes], curve, status, cluster, centring
    )
    parents = _input_records((estimates[key].support._ordinary for key in chosen), bool(own_target))

    def support_at(status: InferenceStatus) -> Support:
        interval = _shown_interval(status, rule)
        record = _derived_support(estimates, chosen, own_target, interval, kind=support_kind)
        return point_contrast_gap(record, parents, custom=True)

    support = support_at(status)
    status, reference_df, decided, support, deciding = _decided(
        inputs, [float(slope) for slope in slopes], status, support
    )
    # What a curve's mean holds by construction maps as the curve does, so the derived score is
    # still what the fits left unsolved.
    offset = sum(
        float(slope) * item.reported_slope * item.score_offset
        for slope, item in zip(slopes, inputs, strict=True)
    )
    if log_psi is not None:
        offset /= value
    if transform is not None:
        offset *= _transform_slope(value, transform)
    if reference_of is not None and supplies_inference(status):
        stamp = reference_of([float(slope) for slope in slopes], curve)
        reference_df, decided = stamp.reference_df, {"deciding_df": stamp.deciding_df}
        if stamp.withheld is not None:
            decided["design_status"], status = status, stamp.withheld
    folds = combine_folds(
        [
            (outer * float(slope) * item.reported_slope, item)
            for slope, item in zip(slopes, inputs, strict=True)
        ],
        chosen,
    )
    estimate = make_estimate(
        name or f"contrast({', '.join(chosen)})",
        value,
        curve,
        **carried,
        **omission,
        folds=folds,
        n=n,
        cluster=cluster,
        scale=scale,
        alpha=alpha,
        log_psi=log_psi,
        covariance_rule=rule,
        partition=shared_partition(estimates, chosen, rule, cluster=cluster),
        centring=centring,
        inference=status,
        reference_df=reference_df,
        support=support,
        outcome_family=shared_family([estimates[key] for key in chosen]),
        curve_t_reference=all(estimates[key].curve_t_reference for key in chosen),
        # A mapped contrast decides from the two records below.
        skew_interval=scale != "ratio"
        and transform is None
        and all(
            estimates[key].skew_interval
            and estimates[key]._contrast is None
            and estimates[key].scale == "level"
            for key in chosen
        ),
        rule_widened=any(estimates[key].rule_widened for key in chosen),
        regret=combined_regret([item.regret for item in inputs], [float(s) for s in slopes]),
        deciding=deciding,
    )
    estimate = with_leverage(
        replace(
            estimate,
            **floors,
            **decided,
            _unspecified_contrast=implicit,
            _inherited_flag=_input_reason([inputs[j] for j in active]),
            sampled_clusters=fewest_sampled_clusters(inputs),
            score_offset=offset,
        ),
        scaled_leverage(
            shared_leverage(
                inputs,
                [
                    float(slope) * item.reported_slope
                    for slope, item in zip(slopes, inputs, strict=True)
                ],
                cluster=cluster,
            ),
            outer,
            float(estimate.variance),
        ),
    )
    estimate = _judged_unseen(
        estimate, inputs, [outer * float(slope) for slope in slopes], support_at
    )
    estimate = policy_contrast(
        estimate,
        inputs,
        [outer * float(s) for s in slopes],
        active=transform is not None or scale == "ratio",
    )

    if (
        estimate.inference == CONSTANT_ARM_CELL_STATUS
        and estimate._inherited_flag == _DROPPED_REASON
        and any(item._adaptive_checked and item._restored for item in inputs)
    ):
        # This remains a refusal. Retain the explanation when the median
        # rebuilds its support from the draw's ordinary record.
        estimate = replace(
            estimate,
            support=_with_condition(estimate.support, _DROPPED_REASON),
        )

    def level_difference(result: ParameterEstimate) -> ParameterEstimate:
        def recompute(
            private: dict[str, ParameterEstimate], *, adaptive: bool = False
        ) -> ParameterEstimate:
            return smooth_contrast(
                private,
                function,
                chosen,
                n=n,
                alpha=alpha,
                name=result.name,
                scale=scale,
                gradient=gradient,
                own_target=own_target,
                support_kind=support_kind,
                reference_of=reference_of if adaptive else None,
                _pair_weight=_pair_weight,
                _unit_variance=_unit_variance,
            )

        if (
            cluster is None
            and result._adaptive_pair is not None
            and result.inference == CONSTANT_ARM_CELL_STATUS
            and any(p._level_hits for p in inputs)
            and all(
                p.supplies_inference
                or (p.inference == CONSTANT_ARM_CELL_STATUS and p._before_level is not None)
                for p in inputs
            )
        ):
            private = {}
            for key, part in zip(chosen, inputs, strict=True):
                before = part._before_level
                private[key] = (
                    part
                    if before is None
                    else replace(
                        part, inference=before.inference, _before_level=None, _level_hits=()
                    )
                )
            candidate = recompute(private, adaptive=True)
            if candidate.supplies_inference and candidate._adaptive_pair == result._adaptive_pair:
                return replace(
                    candidate,
                    _level_records=result._adaptive_pair,
                    _level_loss=result.inference,
                    _level_hits=tuple(h for p in inputs for h in p._level_hits),
                )
            return result
        if level_pair:
            from .influence import _level_difference, _matches_difference

            if result.supplies_inference:
                result = replace(
                    result, inference=CONSTANT_NODE_STATUS, support=support_at(CONSTANT_NODE_STATUS)
                )
            if not matched or not result.components or abs(abs(w) / result._unit - 1) > 1e-9:
                return result
            a, b = result.components
            constant = (CONSTANT_NODE_STATUS, CONSTANT_ARM_CELL_STATUS)
            if result.inference not in constant or a._record is None or b._record is None:
                return result
            # Every stored pair of these two risks is read, so their order does not matter. One that
            # is withheld for a reason of its own, or that is not the difference of these risks as
            # they are now, leaves this one withheld.
            found: list[tuple[bool, ParameterEstimate]] = []
            refused = False
            for stored in estimates.values():
                if stored.components is None or (
                    stored._level_loss is None and stored.supplies_inference
                ):
                    continue
                if stored._level_loss is None:
                    # The components of a stored pair can have other names than its risks.
                    if {p.name for p in stored.components} == set(chosen) or {
                        id(p._record) for p in stored.components
                    } == {id(a._record), id(b._record)}:
                        if stored.inference not in constant:
                            return result
                        refused = True
                    continue
                left, right = stored.components
                pair = (a, b) if left._record is a._record else (b, a)
                if left._record is not pair[0]._record or right._record is not pair[1]._record:
                    continue
                if (
                    not stored._restored
                    or not _matches_difference(stored, *pair)
                    or any(
                        p.folds is not q.folds
                        or p.regret != q.regret
                        or p.rule_widened != q.rule_widened
                        or p.score_offset != q.score_offset
                        for p, q in zip(pair, stored.components, strict=True)
                    )
                ):
                    return result
                found.append((pair[0] is a and stored._unit == result._unit, stored))
            if found:
                # Use the fit's first pair as the source in both directions. Later
                # derived copies can veto it but cannot supply a different bootstrap.
                exact, stored = found[0]
                rate = stored.variance / stored._unit**2
                if any(
                    (other.leverage is None) != (stored.leverage is None)
                    or not np.isclose(other.variance / other._unit**2, rate, rtol=1e-9, atol=0)
                    for _, other in found
                ):
                    variance = next((p.variance for same, p in found if same), result.variance)
                    return replace(result, variance=variance)
                if exact:
                    return replace(
                        stored,
                        name=result.name,
                        alpha=alpha,
                        components=(a, b),
                        _level_records=(a._record, b._record),
                        _unspecified_contrast=implicit,
                    )
                if stored.leverage is None:
                    # The other order or spacing. Everything is the contrast just computed but
                    # the variance, which a fold average or a stratified fit has of its own.
                    return _level_difference(
                        replace(
                            result,
                            inference=stored.inference,
                            support=stored.support,
                            variance=rate * result._unit**2,
                        ),
                        (a, b),
                        cast("InferenceStatus", stored._level_loss),
                    )
            elif refused:
                return result
            if (
                a._record.population is b._record.population
                and all(p._level_records == (p._record,) for p in inputs)
                and a._record.fold_scale is None
                and b._record.fold_scale is None
            ):
                private = {key: p._before_level or p for key, p in zip(chosen, inputs, strict=True)}
                candidate = recompute(private)
                if candidate.supplies_inference:
                    return _level_difference(candidate, (a, b), result.inference)
        return result

    if transform is not None:
        estimate = replace(estimate, transform=transform)
    else:
        estimate = level_difference(
            _difference_of_means(
                estimate,
                inputs,
                slopes,
                _pair_weight,
                _unit_variance,
            )
        )
    estimate = _missing_contrast(
        estimate,
        [(inputs[j], float(slopes[j])) for j in sorted(active, key=lambda i: chosen[i])],
        outer=outer,
        numeric=gradient is None,
        # A central difference with step 1e-6 carries the rounding of the value.
        noise=0.0 if verified or gradient is not None else 2e6 * np.finfo(float).eps * abs(value),
        linear=lambda: verified or _is_linear(function, [item.psi for item in inputs], slopes),
    )
    if estimate._added and estimate._inherited_flag == _DROPPED_REASON and estimate._mar is None:
        estimate = replace(estimate, _inherited_flag="")
    if any(item._incidence for item in inputs):
        leaves = _incidence.combine(inputs, slopes)
        estimate = replace(estimate, _incidence=leaves)
        if estimate.supplies_inference and _incidence.withhold(leaves, not np.any(slopes)):
            return replace(
                estimate, inference=CONSTANT_NODE_STATUS, support=support_at(CONSTANT_NODE_STATUS)
            )
    if pair_transform is not None:
        return transform_estimate(estimate, pair_transform, cluster=cluster)
    return estimate


def _derived_omission(
    inputs: Sequence[ParameterEstimate],
    slopes: Sequence[float],
    curve: FloatArray,
    status: InferenceStatus,
    cluster: Any,
    centring: FloatArray | None,
) -> tuple[dict[str, Any], InferenceStatus]:
    """What a cumulative bound leaves out of a derived estimate, and the status it then has.

    The omitted curve combines by the gradient, as the influence curve does, so two levels
    that both keep their interval can have a difference that does not: a covariate that
    drives both omissions cancels in neither.

    Parameters
    ----------
    inputs : sequence of ParameterEstimate
        The estimates it is a function of.
    slopes : sequence of float
        The derivative of the result, on its inference scale, in each input's reported value.
    curve : ndarray
        The result's influence curve.
    status : str
        The status the inputs give.
    cluster : ndarray or None
        The cluster codes of the fit.
    centring : ndarray or None
        The mass shared by the input estimates.  An input that the cumulative bound withholds
        holds it too.  One withheld for another reason can hold none, and the ratio of a function
        of it is then read without the mass.  Its status is withheld either way.

    Returns
    -------
    tuple
        The ``omitted_curve``, ``bound_ratio``, ``omission_error`` and ``omission_reach`` of
        the result, and its status.  All are ``None`` when the rule does not run for some input.
    """
    if any(item.bound_ratio is None for item in inputs):
        return {}, status
    fields: dict[str, Any] = {}
    if all(item.first_order_curve is not None for item in inputs):
        curve = sum(
            (
                slope * item.reported_slope * np.asarray(item.first_order_curve)
                for slope, item in zip(slopes, inputs, strict=True)
                if slope * item.reported_slope != 0.0
            ),
            start=np.zeros_like(curve),
        )
        centring = inputs[0].omission_centring
        fields.update(first_order_curve=curve, omission_centring=centring)
    parts = [
        slope * item.reported_slope * item.omitted_curve
        for slope, item in zip(slopes, inputs, strict=True)
        if item.omitted_curve is not None and slope * item.reported_slope != 0.0
    ]
    omitted = combined_omission(parts)
    ratio = omitted_ratio(curve, omitted, cluster, centring)
    # The errors of the inputs add with the absolute slopes, and the sum is then read in the
    # result's own standard error: a difference can have a smaller one than either level.  An
    # input without a reach leaves the result without one, unless its slope is 0.
    error = sum(
        abs(slope * item.reported_slope) * item.omission_error
        for slope, item in zip(slopes, inputs, strict=True)
        if item.omission_error and slope * item.reported_slope != 0.0
    )
    reach = omission_reach(error, curve, cluster, centring)
    if bound_hides(ratio, reach):
        status = precedent_status((status, TRUNCATED_CUMULATIVE_STATUS))
    return {
        **fields,
        "omitted_curve": omitted,
        "bound_ratio": ratio,
        "omission_error": error,
        "omission_reach": reach,
    }, status


def _shown_interval(status: str, rule: str) -> TargetInterval:
    """The interval that an estimate with this status and covariance rule shows."""
    if not supplies_inference(status):
        return "point"
    return "policy" if rule == "policy_weighted" else "wald"


def _derived_support(
    estimates: Mapping[str, ParameterEstimate],
    chosen: Sequence[str],
    own_target: bool | None,
    interval: TargetInterval,
    *,
    kind: Kind,
    quantity: str | None = None,
    arm_ratio: RatioKind | None = None,
) -> Support:
    """The support of a function of ``chosen``, given who checks its target.

    ``own_target`` is that of :func:`smooth_contrast`.
    """
    parents = [estimates[key].support._ordinary for key in chosen]
    record = combine_support(
        _input_records(parents, bool(own_target)),
        kind=kind,
        quantity=quantity,
        interval=interval,
        arm_ratio=arm_ratio,
    )
    return unchecked_derived(record, parents) if own_target is None else record


def _input_records(supports: Iterable[Support], own_target: bool) -> list[Support]:
    """The records a derived estimate combines: the inputs' own, or those before the target check.

    A restricted mean and a ratio have cells of their own. Their inputs can be unmeasured
    targets of the row that measured them, so with ``own_target`` the check of the inputs is
    left out, and the caller checks the derived target.
    """
    return [before_target_check(item) if own_target else item for item in supports]


def _attributable_difference(
    estimate: ParameterEstimate, left: ParameterEstimate, right: ParameterEstimate
) -> ParameterEstimate:
    """Recover the joint residual credit for a natural mean and a static arm."""
    arm, natural = left._record, right._record
    if arm is None or natural is None:
        return estimate
    if arm.response is not None:
        arm, natural = natural, arm
    if (
        arm.response is not None
        or natural.response is None
        or natural.tilt is not None
        or arm.tilt is not None
        or arm.splits
        or natural.splits
        or not arm.compatible(natural)
    ):
        return estimate
    a, b = arm.surface, natural.surface
    if a is None or b is None or len(a.sizes) != 1 or a.sizes != b.sizes:
        return estimate
    if b.fitted.shape[1] != 1 or not np.array_equal(a.units, b.units):
        return estimate
    if not (
        np.all(arm.chances[0] == arm.chances[0][:1])
        and np.count_nonzero(arm.chances[0][0]) == 1
        and np.max(arm.chances[0][0]) == 1
    ):
        return estimate
    if estimate.scale == "fraction":
        estimate = replace(estimate, scale="difference")
    # Match the fitted PAR's two solves and per-row contributions in _with_arm_components.
    n = a.sizes[0]
    reference = np.einsum("ij,ij->i", arm.chances[0], a.fitted)
    curves = (a.curve / n, b.curve / n)
    clustered = (
        estimate.n_clusters < estimate.n
        or estimate.stamped_df is not None
        or estimate.curve_t_reference
        or estimate.replicate is not None
    )
    return attributable(
        estimate,
        arm,
        natural,
        a.means[0],
        b.means[0],
        surfaces=(reference, b.fitted[:, 0]),
        grouped=(a.units, curves) if clustered else None,
        iid=None if clustered else curves,
    )


def _is_linear(
    function: Callable[[FloatArray], float],
    values: Sequence[float],
    slopes: Sequence[float] | FloatArray,
) -> bool:
    """Check the local line on a finite grid. A match cannot prove linearity."""
    psi, weight = np.asarray(values, dtype=float), np.asarray(slopes, dtype=float)
    active = np.flatnonzero(weight)
    size = float(np.max(np.abs(weight)))
    try:
        with warnings.catch_warnings(action="error"):
            value = _scalar_value(function, psi.copy())
            tolerance = 1e-8 * size + 1e-14 * abs(value)
            # A stationary coordinate can still change the range.
            for j in np.flatnonzero(weight == 0):
                for end in (0.0, 1.0):
                    at = psi.copy()
                    at[j] = end
                    if abs(_scalar_value(function, at) - value) > tolerance:
                        return False
            grid = [(x / 2, x, (1 + x) / 2) for x in psi[active]]
            for probe in chain(product(*grid), product((0.0, 1.0), repeat=len(active))):
                at = psi.copy()
                at[active] = probe
                if np.array_equal(at, psi):
                    continue
                line = value + float(weight @ (at - psi))
                if abs(_scalar_value(function, at) - line) > tolerance:
                    return False
    except Exception:
        # An optional off-estimate evaluation cannot invalidate the local contrast.
        return False
    return True


def _missing_contrast(
    estimate: ParameterEstimate,
    active: list[tuple[ParameterEstimate, float]],
    *,
    numeric: bool,
    noise: float,
    outer: float,
    linear: Callable[[], bool],
) -> ParameterEstimate:
    """Choose payment from the local gradient and interval shape from the callback."""
    from ._hidden import _common_surfaces, _linear_bound, _LinearMar, _Mar, _mar_mode

    plain = estimate.scale in ("level", "difference") and estimate.transform is None
    if not active or any(item.scale != "level" for item, _ in active):
        return estimate
    records = [item._record for item, _ in active if item._record is not None]
    surfaces = (
        _common_surfaces(records)
        if len(records) == len(active)
        and all(p.bounds == (0.0, 1.0) for p, _ in active)
        and _mar_mode() != "off"
        else []
    )
    if not surfaces and not plain:
        return estimate
    straight = linear() if surfaces else False
    if surfaces:
        flag = estimate._inherited_flag
        if flag == _DROPPED_REASON and not any(p._before_mar or p._split_added for p, _ in active):
            flag = ""
        estimate = replace(estimate, _nonlinear_mar=not straight, _inherited_flag=flag)
    if len(active) == 1:
        level, c = active[0]
        if level._mar is not None and (level._mar.gross or surfaces):
            estimate = replace(
                estimate, _mar=replace(level._mar, gross=(c * outer) ** 2 * level._mar.gross)
            )
        elif not surfaces:
            return estimate
        if (
            plain
            and level._range_scale() is not None
            and level.bounds is not None
            and (straight if surfaces else linear())
        ):
            lo, hi = sorted(estimate.psi + c * (v - level.psi) for v in level.bounds)
            return replace(estimate, bounds=(lo, hi), range_interval=True)
        return estimate
    if len(active) == 2:
        (left, c), (right, d) = sorted(active, key=lambda pair: -pair[1])
        tolerance = max(1e-9 * max(abs(c), abs(d)), noise) if numeric else 0.0
        if abs(c + d) <= tolerance:
            if numeric and abs(c - 1) <= 1e-9:
                c = 1.0
            mar = _Mar.make(left._record, right._record, "difference", estimate.alpha, pooled=True)
            if mar is not None:
                estimate = replace(estimate, _mar=replace(mar, gross=(c * outer) ** 2 * mar.gross))
                if surfaces and (not straight or not plain):
                    return replace(estimate, skew_interval=False)
                if surfaces and left.covariance_rule == "fold_evaluated":
                    shift = estimate.psi - c * (left.psi - right.psi)
                    return replace(
                        estimate,
                        bounds=(shift - c, shift + c),
                        components=None,
                        skew_interval=False,
                    )
            else:
                par = _attributable_difference(estimate, left, right)
                if par is not estimate and par._contrast is not None:
                    part = replace(par._contrast, bound=c**2 * par._contrast.bound)
                    if not plain:
                        return replace(estimate, _mar=_LinearMar(outer**2 * part.bound))
                    if part.grouped:
                        return replace(par, _contrast=part)
                    if not (straight if surfaces else linear()):
                        return replace(
                            estimate, _contrast=replace(part, symmetric=True), skew_interval=False
                        )
                    shift = estimate.psi - c * (left.psi - right.psi)
                    return replace(par, _contrast=part, bounds=(shift - c, shift + c))
            if (
                estimate.n_clusters == estimate.n
                and estimate.stamped_df is None
                and estimate.components is None
                and left._record is not None
                and left._record.surface is not None
                and right._record is not None
                and right._record.surface is not None
                and left._before_level is None
                and right._before_level is None
                and (straight if surfaces else linear())
                and (mar is not None or not surfaces)
            ):
                shift = estimate.psi - c * (left.psi - right.psi)
                bounded = replace(estimate, bounds=(shift - c, shift + c), _unit=c, _shift=shift)
                recorded = with_components(bounded, left, right)
                if recorded.components is not None:
                    return recorded
            if mar is not None:
                return estimate
    if not surfaces:
        return estimate
    gross = _linear_bound(records, surfaces, [g for _, g in active], estimate.alpha)
    policy = estimate._contrast
    if policy is not None and estimate.skew_interval:
        policy = replace(policy, symmetric=True)
    return replace(
        estimate, _mar=_LinearMar(outer**2 * gross), skew_interval=False, _contrast=policy
    )


def _difference_of_means(
    estimate: ParameterEstimate,
    inputs: Sequence[ParameterEstimate],
    slopes: Sequence[float] | FloatArray,
    pair_weight: float | None,
    unit_variance: float | None,
) -> ParameterEstimate:
    """A contrast that is the difference of two bounded means of one fit, with its components.

    For spacing ``d`` (ordinarily 1) the contrast gets bounds ``(-d, d)`` and unscaled risks as
    :attr:`~cleverly.inference.ParameterEstimate.components`, so the interval can use MOVER or the
    skew-widened t of the difference. :func:`~cleverly.inference.with_components` checks
    that the point and curve divided by ``d`` are the corresponding differences. Any other
    contrast is returned unchanged. Clustered differences can carry an allowance without
    recording components.
    """
    if (
        estimate.scale != "difference"
        or estimate.n_clusters < estimate.n
        or estimate.stamped_df is not None
        or len(inputs) != 2
        or any(part.scale != "level" for part in inputs)
    ):
        return estimate
    unit = 1.0 if pair_weight is None else abs(pair_weight)
    for j in (0, 1):
        left, right = inputs[j], inputs[1 - j]
        if (
            left._adaptive is not None
            and right._adaptive is not None
            and left._adaptive.population is right._adaptive.population
            and abs(slopes[j] / unit - 1) <= 1e-9
            and abs(slopes[1 - j] / unit + 1) <= 1e-9
            and abs(estimate.psi / unit - (left.psi - right.psi)) <= 1e-9
        ):
            a, b = left.influence_curve, right.influence_curve
            curve = estimate.influence_curve / unit
            if (
                curve.shape == a.shape == b.shape
                and curve.size
                and np.max(abs(curve - (a - b)))
                <= 1e-9 * max(1.0, float(np.max(abs(a))), float(np.max(abs(b))))
            ):
                return replace(
                    estimate, _unit=unit, _adaptive_pair=(left._adaptive, right._adaptive)
                )
    if any(part.bounds != (0.0, 1.0) for part in inputs):
        return estimate
    if pair_weight is not None:
        first, second = inputs if pair_weight > 0 else reversed(inputs)
        bounded = replace(estimate, bounds=(-unit, unit), _unit=unit, _unit_variance=unit_variance)
        recorded = with_components(bounded, first, second)
        return recorded if recorded.components is not None else estimate
    # Let _missing_contrast check the slopes and callback before attaching components.
    if all(
        p._record is not None and p._record.surface is not None and p._before_level is None
        for p in inputs
    ):
        return estimate
    bounded = replace(estimate, bounds=(-1.0, 1.0))
    first, second = inputs
    for minuend, subtrahend in ((first, second), (second, first)):
        recorded = with_components(bounded, minuend, subtrahend)
        if recorded.components is not None:
            return recorded
    return estimate


def check_transform_scale(scale: Scale, transform: Transform | None) -> None:
    """Refuse a reported scale that cannot carry ``transform``.

    Parameters
    ----------
    scale : str
        The reported scale of a derived estimate.
    transform : Transform or None
        The map of its inference scale.

    Raises
    ------
    ValueError
        When ``transform`` is given with ``scale="ratio"`` or a scale other than
        ``"level"`` and ``"difference"``.
    """
    if transform is None:
        return
    if scale == "ratio":
        raise ValueError(
            "a ratio-scale estimate already carries the log transform. Pass "
            'scale="ratio" or transform=, not both'
        )
    if scale not in ("level", "difference"):
        raise ValueError(
            "with transform=, scale names the scale of psi and must be 'level' or "
            f"'difference'; the transform carries the inference scale. Got {scale!r}"
        )


def _transform_slope(value: float, transform: Transform) -> float:
    """The transform's slope at ``value``, refusing a value outside its domain."""
    mapped = float(transform.forward(value))
    slope = transform.slope(value)
    if not (np.isfinite(mapped) and np.isfinite(slope)):
        raise ValueError(
            f"the contrast value {value:.6g} has no finite value or slope under the "
            f"transform {transform.name!r}"
        )
    return float(slope)


def transform_estimate(
    estimate: ParameterEstimate, transform: Transform, *, cluster: Any = None
) -> ParameterEstimate:
    """``estimate`` carried to the inference scale of ``transform``.

    Apply the transform once to each split before combining the estimates with
    ``median_estimates``. A pooled median lacks the individual slopes and displacements
    needed to compute the variance on the new scale.

    The arithmetic of :func:`smooth_contrast` with ``transform=``: the curve is multiplied
    by the transform's slope at the value, and the variance is read off that curve under the
    estimate's covariance rule; a switched estimate's predictable variation is multiplied by
    the slope squared, and the switch is read on the mapped curve. A difference that
    regained its interval by accounting for a constant treatment level loses that
    exception under a transform, just as in ``smooth_contrast(..., transform=T)``.
    The support record comes from the input estimate.

    Parameters
    ----------
    estimate : ParameterEstimate
        An untransformed estimate on the ``"level"`` or ``"difference"`` scale.
    transform : Transform
        The monotone map of the inference scale.
    cluster : ndarray or None, default=None
        Pass ``cluster=result.data.cluster`` if the estimate
        records fewer clusters than rows. Use ``None`` for independent rows.

    Returns
    -------
    ParameterEstimate
        The estimate with ``transform`` set.

    Raises
    ------
    ValueError
        If the estimate is a pooled median or already has a transform, if the transform
        has no finite value or slope at the estimate, or if an estimate that records
        fewer clusters than rows or carries cluster terms gets no ``cluster``.
    """
    if estimate._pooled:
        raise ValueError(
            "For a pooled median, call transform_estimate on each split before median_estimates."
        )
    if estimate.transform is not None:
        raise ValueError(
            "This estimate already has a transform, so call transform_estimate on the original "
            "untransformed estimate."
        )
    if estimate.cluster_terms is not None and cluster is None:
        raise ValueError(
            f"{estimate.name} carries its variance by cluster, so transform_estimate needs the "
            "cluster codes of its fit. Pass cluster=result.data.cluster."
        )
    if error := _missing_cluster_error((estimate,), cluster):
        raise error
    slope = _transform_slope(estimate.psi, transform)
    carried: dict[str, Any] = (
        {}
        if estimate.policy is None
        else {
            "policy": estimate.policy.covariance,
            "gradient": slope * estimate.policy.gradient,
        }
    )
    if estimate.node is not None:
        carried.update(node=estimate.node.loadings, node_gradient=slope * estimate.node.gradient)
    if estimate.jackknife is not None:
        carried.update(
            jackknife=estimate.jackknife.covariance,
            jackknife_gradient=slope * estimate.jackknife.gradient,
            jackknife_failed=estimate.jackknife.failed_refits,
        )
    if estimate.replicate is not None:
        record = estimate.replicate
        carried["replicates"] = record.design
        if record.covariance is not None:
            assert record.gradient is not None
            carried["refit"] = (
                record.covariance,
                slope * record.gradient,
                record.failed_replicates,
            )
    mapped = make_estimate(
        estimate.name,
        estimate.psi,
        slope * estimate.influence_curve,
        folds=None if estimate.folds is None else estimate.folds.scaled(slope),
        **carried,
        n=estimate.n,
        cluster=cluster,
        scale=estimate.scale,
        alpha=estimate.alpha,
        log_psi=estimate.log_psi,
        covariance_rule=estimate.covariance_rule,
        partition=estimate.partition,
        centring=estimate.centring,
        cluster_terms=None
        if estimate.cluster_terms is None
        else estimate.cluster_terms.scaled(slope),
        inference=estimate._derived_inference,
        reference_df=estimate.reference_df,
        support=estimate.support._ordinary,
        outcome_family=estimate.outcome_family,
        curve_t_reference=estimate.curve_t_reference,
        rule_widened=estimate.rule_widened,
        # The ratio and the reach do not move with the scale of the curve.
        first_order_curve=None
        if estimate.first_order_curve is None
        else slope * estimate.first_order_curve,
        omission_centring=estimate.omission_centring,
        omitted_curve=None if estimate.omitted_curve is None else slope * estimate.omitted_curve,
        bound_ratio=estimate.bound_ratio,
        omission_error=None
        if estimate.omission_error is None
        else abs(slope) * estimate.omission_error,
        omission_reach=estimate.omission_reach,
        deciding=estimate.deciding,
        # The delta method carries the predictable variation by the same slope as the curve.
        predictable_variance=None
        if estimate.switched is None
        else slope**2 * estimate.switched.predictable_variance,
        # On the reported scale, which the transform leaves alone.
        regret=estimate.regret,
    )
    mapped = with_leverage(
        mapped, scaled_leverage(estimate.leverage, slope, float(mapped.variance))
    )
    return replace(
        mapped,
        transform=transform,
        _contrast=None if estimate._contrast is None else estimate._contrast.mapped(slope),
        _mar=None
        if estimate._mar is None
        else replace(estimate._mar, gross=estimate._mar.gross * slope**2),
        skew_interval=estimate._contrast is not None,
        _incidence=estimate._incidence,
        _nonlinear_mar=estimate._nonlinear_mar,
        _inherited_flag=_input_reason([estimate], mapped=True)
        if estimate._contrast is None
        else "",
        _unspecified_contrast=estimate._unspecified_contrast and estimate.components is None,
        score_offset=slope * estimate.score_offset,
        # The slope is one constant, so the variance ratio is the source estimate's.
        propensity_calibration=estimate.propensity_calibration,
        sampled_clusters=estimate.sampled_clusters,
        deciding=estimate.deciding,
        deciding_df=estimate.deciding_df,
        design_df=estimate.design_df,
        design_status=estimate.design_status,
        # The shift and the standard error scale by one slope, so the status stands.
        unseen=None
        if estimate.unseen is None
        else UnseenShift(estimate.unseen.record, slope * estimate.unseen.gradient),
    )


def _named_draw(error: Exception, draw: int, total: int) -> Exception:
    """``error`` again, of the same type, with its message prefixed by the draw."""
    message = error.args[0] if len(error.args) == 1 and isinstance(error.args[0], str) else error
    text = f"draw {draw} of {total}: {message}"
    try:
        return type(error)(text)
    except TypeError:  # pragma: no cover - an exception type with a custom constructor
        return ValueError(text)


def as_reported(draw: ParameterEstimate, reported: ParameterEstimate) -> ParameterEstimate:
    """``draw`` under the status and support record of the median ``reported``.

    A derived estimate of a repeated fit reads every draw under the reported estimate's
    status and support record, the precedent of the draws, so its draws carry one record
    and :func:`median_derived` can combine them. Each draw keeps its own hidden-variance
    flag. The median's flag belongs to the report alone.
    """
    before = status_before(draw, reported.inference)
    if reported.inference == FEW_DECIDING_UNITS_STATUS and before and reported.design_status:
        # The sparse-arm label reaches the report after the median, and not the draws.
        before = precedent_status([before, reported.design_status])
    if draw.inference == reported.inference:
        return draw if before == draw.design_status else replace(draw, design_status=before)
    return replace(
        draw,
        inference=reported.inference,
        design_status=before,
        reference_df=draw.reference_df if supplies_inference(reported.inference) else None,
        deciding_df=draw.deciding_df if supplies_inference(reported.inference) else None,
        support=reported.support._ordinary,
    )


def _with_fewest_rows_support(results: Sequence[ParameterEstimate]) -> list[ParameterEstimate]:
    """Every draw's result with the support of the draw in which the fewest rows decide it.

    The draws of one fit share their configuration, so their supports differ only in the count
    of deciding rows, which a function of projection coefficients reads in each draw.  The
    median reads the reference of the draw with the fewest units, and its label follows.
    """
    counted = [result for result in results if result.deciding and result.supplies_inference]
    if not counted:
        return list(results)
    fewest = min(counted, key=lambda item: min(part.row_count for part in item.deciding))
    return [
        replace(result, support=fewest.support._ordinary) if result.supplies_inference else result
        for result in results
    ]


def median_derived(
    per_draw: Sequence[Mapping[str, ParameterEstimate]],
    function: Callable[[Mapping[str, ParameterEstimate]], ParameterEstimate] | None = None,
    *,
    indexed: Callable[[int, Mapping[str, ParameterEstimate]], ParameterEstimate] | None = None,
    reported_inputs: Mapping[str, ParameterEstimate] | None = None,
    transform: Transform | None = None,
    cluster: Any = None,
) -> ParameterEstimate:
    """A derived estimate of a repeated fit: computed in every draw, then combined.

    ``function`` maps one draw's estimates to the derived estimate, such as a contrast, a
    ratio or a restricted mean.  It runs on every draw.  A refusal it raises in draw ``r``
    is raised again with its own type, prefixed ``draw r of R:``.  With ``transform=``,
    every draw's value is carried to the transform's scale before any median, and a draw
    where the transform is undefined is refused.  Each draw's result is then stamped with
    the precedent of the draws' statuses
    (:func:`~cleverly.inference.influence.with_precedent_status`), and
    :func:`~cleverly.inference.influence.median_estimates` combines them on their inference
    scale.  So the report is the median of the per-draw functional, never the functional
    of the medians.

    Parameters
    ----------
    per_draw : sequence of mappings
        One estimate mapping per draw.
    function : callable or None, default=None
        The derived estimate of one draw, as a function of that draw's estimates.  It
        returns an untransformed estimate when ``transform`` is given.
    reported_inputs : mapping of str to ParameterEstimate or None, default=None
        Input medians whose flags apply to the derived report.
    indexed : callable or None, default=None
        ``function`` for a caller that also reads the draw's own record: it takes the draw's
        index, counted from 0, and then the draw's estimates.  Pass one of the two.
    transform : Transform or None, default=None
        The map of the inference scale, applied to each draw's result.
    cluster : ndarray or None, default=None
        Pass ``cluster=result.data.cluster`` if any draw input or callback result
        records fewer clusters than rows. Use ``None`` for independent rows.

    Returns
    -------
    ParameterEstimate
        The median-combined derived estimate.

    Raises
    ------
    ValueError
        When a draw lacks required cluster codes or its callback raises ``ValueError``.
    KeyError
        When ``function`` raises it in one draw, such as for a name a draw lacks.
    TypeError
        When ``function`` raises it in one draw.
    CapabilityError
        When a transform has no finite value or slope at a draw's value or ``function``
        refuses one draw. Each error from ``function`` keeps its type,
        and its message starts ``draw r of R:``.
    """
    if (function is None) == (indexed is None):
        raise TypeError("median_derived takes exactly one of function= and indexed=")
    total = len(per_draw)
    results: list[ParameterEstimate] = []
    for index, estimates in enumerate(per_draw, start=1):
        try:
            if missing := _missing_cluster_error(estimates.values(), cluster):
                raise missing
            if indexed is not None:
                results.append(indexed(index - 1, estimates))
            elif function is not None:
                results.append(function(estimates))
            if missing := _missing_cluster_error((results[-1],), cluster):
                raise missing
        except (ValueError, KeyError, TypeError, CapabilityError) as error:
            raise _named_draw(error, index, total) from error
    unmapped = results
    if transform is not None:
        mapped: list[ParameterEstimate] = []
        for index, result in enumerate(results, start=1):
            try:
                mapped.append(transform_estimate(result, transform, cluster=cluster))
            except ValueError as error:
                raise CapabilityError(
                    f"draw {index} of {total}: the contrast value {result.psi:.6g} has no "
                    f"finite value or slope under the transform {transform.name!r}. The "
                    "median over draws is taken on the transform's scale, so the transform "
                    "must be defined at every draw's value.",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative=(
                        "Use a transform defined there, drop transform= for the natural "
                        "scale, or fit separately. For inference on a drawn split with at least "
                        "five realized folds, fit separately with repeats=1 and "
                        "random_state=result.repeats[r].seed, subject to the fit's own checks. "
                        "Supply matching folds for supplied or frozen splits."
                    ),
                ) from error
        results = mapped
    name = results[0].name
    results = _with_fewest_rows_support(results)
    stamped = with_precedent_status([{name: result} for result in results])
    median = median_estimates(stamped)[name]
    if any(part._nonlinear_mar for part in results):
        median = replace(median, _nonlinear_mar=True)
    if all(part.range_interval for part in results):
        median = replace(median, range_interval=True)
    elif any(part.bounds is None for part in results):
        median = replace(median, bounds=None)
    if any(part._inherited_flag == _UNCHECKED for part in results):
        return replace(median, _inherited_flag=_UNCHECKED)
    inputs = reported_inputs or {}
    if any(item._flag for item in inputs.values()):
        return replace(median, _inherited_flag=_DERIVED_REASON)

    def supplemented(parts: Iterable[ParameterEstimate]) -> bool:
        return 2 * sum(bool(part._added and not part._flag) for part in parts) >= total

    if (
        any(item._split_adaptive and item._split_added for item in inputs.values())
        # Each draw knows which slopes were nonzero and whether it added variance.
        or 2 * sum(part._inherited_flag == _DROPPED_REASON for part in unmapped) >= total
        or (
            transform is not None
            and supplemented(unmapped)
            and not median._split_added
            and not any(e._contrast for e in unmapped)
        )
    ):
        return replace(median, _inherited_flag=_DROPPED_REASON)
    return median


def median_covariance(
    per_draw: Sequence[Mapping[str, ParameterEstimate]],
    names: Sequence[str],
    *,
    cluster: Any = None,
) -> FloatArray:
    r"""The joint covariance of a repeated fit, by the matrix rule of equation (3.14).

    Chernozhukov et al. (2018, Definition 3.3 and equation 3.14, pp. C29-C30).  Let
    :math:`t_r` be draw :math:`r`'s estimates of ``names`` on their inference scales,
    :math:`\tilde t` their coordinatewise median, :math:`d_r = t_r - \tilde t`, and
    :math:`\Sigma_r` draw :math:`r`'s :func:`estimate_covariance` of ``names``.  Each draw
    gives the candidate :math:`C_r = \Sigma_r + d_r d_r^\top`.  The result is the candidate
    with the median operator norm, its largest eigenvalue, with ties to the lower draw
    index.  At an even draw count it is the mean of the two candidates with the central
    operator norms.  That mean is nonnegative definite, and its norm can be below both
    candidates' norms. Each draw includes its own hidden variance on the diagonal
    before ordering. A one-name median uses the complete split variances directly.

    The matrix is the rule for the **selected** vector.  The chosen draw depends on the
    selection, so an entry, the diagonal included, can differ between two selections that
    share a name, and from that name's reported variance.  One name is the exception: its
    1x1 matrix is the reported variance bit for bit, because it is computed by the same
    scalar rule.  Each draw is first stamped with the precedent of the draws' statuses, so
    the selection supplies inference only when every draw does.

    Parameters
    ----------
    per_draw : sequence of mappings
        One estimate mapping per draw.
    names : sequence of str
        The selected estimates, in output order.
    cluster : ndarray or None, default=None
        Pass ``cluster=result.data.cluster`` if any selected estimate in any draw
        records fewer clusters than rows. Use ``None`` for independent rows.

    Returns
    -------
    ndarray
        The ``(k, k)`` matrix.
    """
    stamped = with_precedent_status(per_draw)
    chosen = select_estimates(stamped[0], names)
    if error := _missing_cluster_error(
        (draw[name] for draw in stamped for name in chosen), cluster
    ):
        raise error
    if len(chosen) == 1:
        parts = [draw[chosen[0]] for draw in stamped]
        points = np.asarray([part.inference_value for part in parts], dtype=float)
        variance = _median_adjusted_variance(points, [part._split_variance for part in parts])
        return np.array([[variance]], dtype=float)
    values = np.array(
        [[draw[name].inference_value for name in chosen] for draw in stamped], dtype=float
    )
    displacement = values - np.median(values, axis=0, keepdims=True)
    candidates = [
        estimate_covariance(draw, chosen, cluster=cluster) + np.outer(offset, offset)
        for draw, offset in zip(stamped, displacement, strict=True)
    ]
    norms = np.array([float(np.linalg.eigvalsh(candidate)[-1]) for candidate in candidates])
    order = np.argsort(norms, kind="stable")
    middle = len(candidates) // 2
    if len(candidates) % 2:
        return np.asarray(candidates[int(order[middle])], dtype=float)
    low, high = int(order[middle - 1]), int(order[middle])
    return np.asarray((candidates[low] + candidates[high]) / 2.0, dtype=float)


class RepeatSpread(dict[str, float]):
    """How much each estimate moved between random splits into folds.

    What :meth:`~cleverly.estimators.TMLEResult.repeat_spread` and
    :meth:`~cleverly.longitudinal.LongitudinalResult.repeat_spread` return. It is a ``dict``
    from estimand name to the standard deviation of that estimate across the splits, on the
    scale its standard error is on, and it prints a summary that sets each spread beside the
    standard error it should be read against.

    Parameters
    ----------
    spreads : mapping of str to float
        The standard deviation across the splits, per estimand; ``nan`` where a split gave
        a value the scale cannot take.
    n_repeats : int
        The number of splits.
    std_errors : mapping of str to float
        The spread each estimate's interval uses: the standard error, or the plug-in
        diagnostic of an estimate that supplies no inference.
    inferential : mapping of str to bool
        Whether each estimate supplies inference.
    scales : mapping of str to str
        The scale each spread is taken on: ``"log"`` for a ratio, otherwise ``"original"``.
    aggregate : {"median", "mean"}, default="median"
        How the fit combined the splits. The median's standard error includes the spread
        between splits. The mean of a learned-rule fit does not add it, because each split
        has its own target and the fit estimates their mean.
    """

    def __init__(
        self,
        spreads: Mapping[str, float],
        n_repeats: int,
        std_errors: Mapping[str, float],
        inferential: Mapping[str, bool],
        scales: Mapping[str, str],
        aggregate: Literal["median", "mean"] = "median",
    ) -> None:
        super().__init__(spreads)
        self.n_repeats = int(n_repeats)
        self.std_errors = dict(std_errors)
        self.inferential = dict(inferential)
        self.scales = dict(scales)
        self.aggregate = aggregate

    def __reduce__(self) -> tuple[Any, ...]:
        return (
            RepeatSpread,
            (
                dict(self),
                self.n_repeats,
                self.std_errors,
                self.inferential,
                self.scales,
                self.aggregate,
            ),
        )

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per estimand: the spread, the standard error it is read against, and
        their ratio.

        Parameters
        ----------
        backend : str or None, default=None
            The dataframe library to return, such as ``"pandas"`` or ``"polars"``; ``None``
            uses the default one.

        Returns
        -------
        dataframe
            The columns ``estimand``, ``spread``, ``std_err`` (``None`` for an estimate that
            supplies no inference), ``plugin_std_err``, ``ratio`` and ``scale``, in
            ``backend``.
        """
        from ..utils.frames import frame_from_dict

        names = list(self)
        return frame_from_dict(
            {
                "estimand": names,
                "spread": [self[name] for name in names],
                "std_err": [
                    self.std_errors[name] if self.inferential[name] else None for name in names
                ],
                "plugin_std_err": [self.std_errors[name] for name in names],
                "ratio": [
                    self[name] / self.std_errors[name]
                    if self.std_errors[name] > 0
                    else float("nan")
                    for name in names
                ],
                "scale": [self.scales[name] for name in names],
            },
            backend=backend,
        )

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the spreads beside the standard errors.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds which scale a ratio's spread is on.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._summaries import spread_summary

        return spread_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._summaries import spread_repr

        return spread_repr(self, self.n_repeats)

    def __str__(self) -> str:
        return str(self.summary())

    def _repr_html_(self) -> str:
        return self.summary().as_html()


@dataclass(frozen=True, slots=True)
class SplitPoint:
    """A reported point and its descriptive spread within one split."""

    psi: float
    scale: str
    plugin_spread: float
    spread_scale: str
    context: str = field(default="one split", init=False)


def split_points(estimates: Mapping[str, ParameterEstimate]) -> dict[str, SplitPoint]:
    """Keep points in reported units and spreads in inference units."""
    return {
        name: SplitPoint(
            float(e.psi),
            e.scale,
            e.plugin_std_error,
            "transform:" + e.transform.name
            if e.transform is not None
            else "log ratio"
            if e.scale == "ratio"
            else e.scale,
        )
        for name, e in estimates.items()
    }


def repeat_spread(
    estimates: Mapping[str, ParameterEstimate],
    draws: Sequence[Mapping[str, float]],
    *,
    aggregate: Literal["median", "mean"] = "median",
) -> RepeatSpread:
    """Split spread of each estimate across the draws, on its inference scale.

    The body of :meth:`cleverly.estimators.TMLEResult.repeat_spread` and
    :meth:`cleverly.longitudinal.LongitudinalResult.repeat_spread`, which document it.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The combined estimates, which give each name's reported scale.
    draws : sequence of mappings
        Each draw's point estimates, keyed by name.
    aggregate : {"median", "mean"}, default="median"
        How the fit combined the draws, which the summary's note reads.

    Returns
    -------
    RepeatSpread
        The standard deviation across the draws, per estimand present in every draw, as a
        mapping that also prints a summary.

    Raises
    ------
    CapabilityError
        When there are fewer than two draws.
    """
    if len(draws) < 2:
        raise CapabilityError(
            "repeat_spread() describes how much psi moved between draws of the "
            f"cross-fitting split, and this fit has {len(draws)}.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Fit with repeats=2 or more.",
        )
    shared = [name for name in estimates if all(name in draw for draw in draws)]
    spreads: dict[str, float] = {}
    for name in shared:
        values = np.asarray([draw[name] for draw in draws], dtype=float)
        # Outside the ratio branch, because a draw that is not finite has no spread on
        # any scale.  Leaving it inside sent an infinite difference-scale draw into
        # ``np.std``, which warns and therefore raises under this project's
        # ``error::RuntimeWarning`` filter rather than yielding the promised ``nan``.
        if not np.all(np.isfinite(values)):
            spreads[name] = float("nan")
            continue
        if estimates[name].scale == "ratio":
            if np.any(values <= 0.0):
                spreads[name] = float("nan")
                continue
            values = np.log(values)
        spreads[name] = float(np.std(values, ddof=1))
    return RepeatSpread(
        spreads,
        n_repeats=len(draws),
        std_errors={name: float(estimates[name].plugin_std_error) for name in spreads},
        inferential={name: bool(estimates[name].supplies_inference) for name in spreads},
        scales={
            name: "log" if estimates[name].scale == "ratio" else "original" for name in spreads
        },
        aggregate=aggregate,
    )


def split_noise_lines(
    estimates: Mapping[str, ParameterEstimate],
    spreads: Mapping[str, float],
    n_repeats: int,
    status: InferenceStatus,
) -> list[str]:
    """The lines a repeated fit's summary prints under its table.

    A note that the report is coordinatewise, then the split spread of each estimand beside
    its plug-in standard error.  Shared by the point-treatment and longitudinal summaries.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The combined estimates.
    spreads : Mapping of str to float
        :func:`repeat_spread` of the fit.
    n_repeats : int
        The number of draws.
    status : str
        The fit's inference status, which names the spread column.

    Returns
    -------
    list of str
        The lines, with an empty line before each block.
    """
    lines = [
        "",
        # Printed under the table rather than left to the scope document, because a
        # reader who subtracts two rows of that table gets a third number the fit
        # never reported.
        "the report above is coordinatewise: each row is the median of its own "
        "draws, so algebraic identities among the rows (ate versus ey1 - ey0, "
        "say) do not hold.",
        "",
        # Beside the standard error rather than in a separate report, because the
        # comparison is the whole content of the number: on its own "0.0065" says
        # nothing about whether the split mattered.
        f"split noise: spread across the {n_repeats} draws on the inference "
        "scale (the log scale for a ratio), a diagnostic and not a standard error:",
    ]
    for name, value in spreads.items():
        # The plug-in accessor: this share is a diagnostic ratio, and the fit may
        # be one whose standard error the package refuses to name as one.
        error = estimates[name].plugin_std_error
        # "-" and a named reason, as every other table in this package renders a
        # cell it has no value for.
        if not np.isfinite(value):
            lines.append(f"  {name:<5s} -  (no spread on the inference scale)")
            continue
        # Named as ``to_frame`` names the same number, so a selector-path fit
        # does not describe its diagnostic as a standard error here.
        label = spread_name("std_err", status)
        share = f"{value / error:.0%} of {label}" if error > 0 else f"{label} unavailable"
        lines.append(f"  {name:<5s} {value:.4g}  ({share})")
    return lines


def _reported_curve(estimate: ParameterEstimate) -> FloatArray:
    """The input curve on the reported scale that a contrast's function reads.

    Ratios store the curve of their log, and transformed estimates store the curve of
    their forward map. Undo that map before applying the contrast's derivative.
    """
    curve = estimate.influence_curve
    if estimate.transform is not None:
        mapped = float(estimate.transform.forward(estimate.psi))
        slope = estimate.transform.slope(estimate.psi)
        if not (np.isfinite(mapped) and np.isfinite(slope) and slope != 0.0):
            raise ValueError(
                f"the input estimate {estimate.name!r} needs a finite transformed value "
                "and a finite nonzero slope to recover its reported-scale influence curve"
            )
        return np.asarray(curve / slope, dtype=float)
    if estimate.scale == "ratio":
        if not (np.isfinite(estimate.psi) and estimate.psi > 0.0):
            raise ValueError(
                f"the ratio input {estimate.name!r} needs a positive finite value to "
                "recover its reported-scale influence curve"
            )
        return np.asarray(estimate.psi * curve, dtype=float)
    return curve


def _reported_vector(estimate: ParameterEstimate, curve: FloatArray) -> FloatArray:
    """``curve``, a vector on the estimate's inference scale, mapped to its reported scale.

    The arithmetic of :func:`_reported_curve`, for the policy-weighted rule, which maps the
    curve and the policy gradient together. :func:`_reported_curve` keeps its own body so the
    default rules run the shipped code.
    """
    if estimate.transform is not None:
        mapped = float(estimate.transform.forward(estimate.psi))
        slope = estimate.transform.slope(estimate.psi)
        if not (np.isfinite(mapped) and np.isfinite(slope) and slope != 0.0):
            raise ValueError(
                f"the input estimate {estimate.name!r} needs a finite transformed value "
                "and a finite nonzero slope to recover its reported-scale influence curve"
            )
        return np.asarray(curve / slope, dtype=float)
    if estimate.scale == "ratio":
        if not (np.isfinite(estimate.psi) and estimate.psi > 0.0):
            raise ValueError(
                f"the ratio input {estimate.name!r} needs a positive finite value to "
                "recover its reported-scale influence curve"
            )
        return np.asarray(estimate.psi * curve, dtype=float)
    return curve


def ratio_contrast(
    estimates: Mapping[str, ParameterEstimate],
    numerator: str,
    denominator: str,
    *,
    kind: RatioKind = "rr",
    complement: bool = False,
    n: int,
    cluster: Any = None,
    alpha: float = 0.05,
    name: str,
    own_target: bool | None = None,
    arm_ratio: RatioKind | None = None,
) -> ParameterEstimate:
    r"""The risk ratio or odds ratio of two level estimates, with inference on the log scale.

    Policies that share rows use a skew-widened t on the log scale when the
    fit has no separate reference. For two static arms the log Wald interval
    can cover too rarely when risk is close to one.

    For a risk ratio, :math:`\log\psi = \log\psi_a - \log\psi_b` with curve
    :math:`IC_a/\psi_a - IC_b/\psi_b`. For an odds ratio the curve is
    :math:`IC_a/(\psi_a(1-\psi_a)) - IC_b/(\psi_b(1-\psi_b))`. This is the curve of
    ``lmtp_contrast(type = "rr")`` and ``type = "or"`` in R ``lmtp`` 1.5.4. With
    ``complement=True`` each level is mapped to :math:`1 - \psi` and its curve to
    :math:`-IC` first, which gives the ratio of two survival probabilities.

    The derived estimate inherits the covariance rule, the inference status and the
    smallest reference degrees of freedom of its inputs, as :func:`smooth_contrast` does.
    A transformed level's curve is first mapped back to its reported probability scale.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.
    numerator : str
        The name of the level in the numerator.
    denominator : str
        The name of the level in the denominator.
    kind : {"rr", "or"}, default="rr"
        A ratio of the levels, or a ratio of their odds.
    complement : bool, default=False
        Whether to take the ratio of :math:`1 - \psi` instead of :math:`\psi`.
    n : int
        Number of observations behind the estimates.
    cluster : ndarray or None, default=None
        Pass ``cluster=result.data.cluster`` if either level
        records fewer clusters than rows. Use ``None`` for independent rows.
    alpha : float, default=0.05
        Significance level of the interval.
    name : str
        The name of the derived estimate.
    own_target : bool or None, default=None
        Who checks the ratio's own target, as for :func:`smooth_contrast`. By default nobody
        does, and a ratio on a row that declares its targets is experimental.
    arm_ratio : {"rr", "or"} or None, default None
        The ratio kind for two selected arm means, including the reciprocal comparison.

    Returns
    -------
    ParameterEstimate
        The ratio, on the ``"ratio"`` scale with ``log_psi`` set.

    Raises
    ------
    ValueError
        When an input is not reported on the ``"level"`` scale, when the selection mixes
        covariance rules or statuses, when required cluster codes are missing, or when
        a level is outside the domain of the log.
    """
    chosen = select_estimates(estimates, (numerator, denominator))
    for key in chosen:
        if estimates[key].scale != "level":
            raise ValueError(
                f"a ratio compares two levels, and {key!r} is reported on the "
                f"{estimates[key].scale!r} scale. Pass two level estimates, such as two "
                "counterfactual means"
            )
    rule = covariance_rule(estimates, chosen, cluster=cluster)
    status, floors = derived_floor(estimates, chosen, _status_before_deciding(estimates, chosen))
    policy = shared_policy(estimates, chosen) if rule == "policy_weighted" else None
    node = shared_node(estimates, chosen)
    jackknife, replicate = _derived_refits(estimates, chosen)
    refit = None if replicate is None else replicate.covariance
    top, bottom = estimates[numerator], estimates[denominator]
    terms, centring = _input_terms(estimates, (numerator, denominator), rule, cluster)
    n_terms = None if terms[0] is None else terms[0].variance.size
    stacked = any(item is not None for item in (policy, node, jackknife, refit, n_terms))
    if not stacked:
        psi_a, ic_a = top.psi, _reported_curve(top)
        psi_b, ic_b = bottom.psi, _reported_curve(bottom)
    else:
        # The log-ratio curves are linear in the input curves, so the policy, node,
        # jackknife and refitted replicate gradients and the cluster terms ride along.
        psi_a, ic_a = top.psi, _reported_stack(top, policy, node, jackknife, refit, terms[0])
        psi_b, ic_b = (
            bottom.psi,
            _reported_stack(bottom, policy, node, jackknife, refit, terms[1]),
        )
    if complement:
        psi_a, ic_a = 1.0 - psi_a, -ic_a
        psi_b, ic_b = 1.0 - psi_b, -ic_b
    if kind not in ("rr", "or"):
        raise ValueError(f"kind must be 'rr' or 'or'; got {kind!r}")
    influence = log_ratio_influence if kind == "rr" else log_odds_ratio_influence
    try:
        log_psi, curve = influence(psi_a, ic_a, psi_b, ic_b)
    except ValueError:
        # The helpers name EY1 and EY0, which is wrong for a regimen level or a survival
        # view, so the refusal is restated with the caller's own inputs.
        view = "1 - " if complement else ""
        domain = "strictly positive" if kind == "rr" else "strictly inside (0, 1)"
        raise ValueError(
            f"the {'risk' if kind == 'rr' else 'odds'} ratio needs both inputs {domain}; got "
            f"{view}{numerator}={psi_a:.6g} and {view}{denominator}={psi_b:.6g}"
        ) from None
    # The log-ratio's gradient in each input's reported value, which the arms' shares read.
    sign = -1.0 if complement else 1.0
    slopes = [sign / psi if kind == "rr" else sign / (psi * (1.0 - psi)) for psi in (psi_a, psi_b)]
    slopes[1] = -slopes[1]
    carried: dict[str, Any] = {}
    if stacked:
        curve, carried = _split_stack(curve, policy, node, jackknife, refit, n_terms)
        carried.update(_jackknife_failed(estimates, chosen, jackknife))
    # A replicate fit's ratio reads the replicate records, as smooth_contrast's (X2).
    carried.update(_replicate_arguments(estimates, chosen, replicate, carried))
    omission, status = _derived_omission([top, bottom], slopes, curve, status, cluster, centring)
    parents = _input_records((estimates[key].support for key in chosen), bool(own_target))

    def support_at(status: InferenceStatus) -> Support:
        return _derived_support(
            estimates,
            chosen,
            own_target,
            _shown_interval(status, rule),
            kind="derived",
            quantity="risk ratio" if kind == "rr" and not complement else None,
            arm_ratio=arm_ratio if arm_ratio == kind and not complement else None,
        )

    support = support_at(status)
    status, reference_df, decided, support, deciding = _decided(
        [top, bottom], slopes, status, support
    )
    # In each input's curve, which the covariance between folds and the leverage records read.
    curve_slopes = [
        slope * item.reported_slope for slope, item in zip(slopes, (top, bottom), strict=True)
    ]
    estimate = make_estimate(
        name,
        float(np.exp(log_psi)),
        curve,
        **carried,
        **omission,
        folds=combine_folds(list(zip(curve_slopes, (top, bottom), strict=True)), chosen),
        n=n,
        cluster=cluster,
        scale="ratio",
        alpha=alpha,
        log_psi=log_psi,
        covariance_rule=rule,
        partition=shared_partition(estimates, chosen, rule, cluster=cluster),
        centring=centring,
        inference=status,
        reference_df=reference_df,
        # Only the fitted point route can verify the selected arms and their procedure.
        support=point_contrast_gap(support, parents),
        outcome_family=shared_family([estimates[key] for key in chosen]),
        curve_t_reference=all(estimates[key].curve_t_reference for key in chosen),
        rule_widened=any(estimates[key].rule_widened for key in chosen),
        # The gradient of the ratio itself, which is the log-ratio's times the ratio.
        regret=combined_regret(
            [top.regret, bottom.regret], [float(np.exp(log_psi)) * slope for slope in slopes]
        ),
        deciding=deciding,
    )
    estimate = with_leverage(
        replace(
            estimate,
            **floors,
            **decided,
            score_offset=curve_slopes[0] * top.score_offset + curve_slopes[1] * bottom.score_offset,
            sampled_clusters=fewest_sampled_clusters([top, bottom]),
        ),
        shared_leverage(
            [top, bottom],
            curve_slopes,
            total_variance=float(estimate.variance),
            cluster=cluster,
        ),
    )
    estimate = _judged_unseen(
        estimate,
        [top, bottom],
        slopes,
        lambda status: point_contrast_gap(support_at(status), parents),
    )
    # A direct comparison of unrecorded means cannot establish overlap.
    # Result methods verify their own static arms and regimen targets.
    if (
        own_target is None
        and arm_ratio is None
        and (top._record is None or bottom._record is None)
        and estimate.support.label == "experimental"
        and estimate.supplies_inference
        and estimate.n_clusters == estimate.n
        and estimate.stamped_df is None
        and estimate.replicate is None
        and not estimate.curve_t_reference
        and not (top.curve_t_reference or bottom.curve_t_reference)
    ):
        reason = "Missing policy records prevent checking whether these means share rows."
        return replace(estimate, support=experimental_for(estimate.support, reason))
    from ._hidden import _Mar

    mar = _Mar.make(
        top._record,
        bottom._record,
        "complement" if complement and kind == "rr" else kind,
        estimate.alpha,
        pooled=True,
    )
    if mar is not None:
        estimate = replace(estimate, _mar=mar)
    result = policy_contrast(estimate, [top, bottom], slopes)
    if (
        not complement
        and cluster is None
        and (top._level_hits or bottom._level_hits)
        and result.inference in ("constant_node_plugin", "constant_arm_cell_plugin")
        and all(not arm._level_hits or arm._before_level is not None for arm in (top, bottom))
        and 0 < top.psi < 1
        and 0 < bottom.psi < 1
    ):
        private = {
            key: arm._before_level or arm for key, arm in ((numerator, top), (denominator, bottom))
        }
        if all(arm.supplies_inference and not arm._level_hits for arm in private.values()):
            candidate = ratio_contrast(
                private,
                numerator,
                denominator,
                kind=kind,
                n=n,
                alpha=alpha,
                name=name,
                own_target=own_target,
                arm_ratio=arm_ratio,
            )
            if candidate.supplies_inference and candidate._contrast is not None:
                paid = replace(
                    candidate,
                    _ratio_pair=(top, bottom, kind),
                    _level_loss=result.inference,
                    _level_records=(top._record, bottom._record),
                )
                if paid.supplies_inference:
                    return paid
    return result


# These cells scored the difference alone, even when a fit also reports arm means.
_ATE_ONLY_PERCENTILE_ROWS = {
    "T01.binary",  # boot_ate_point_tmle
    "T31",  # ate__known_g__q_wrong__percentile
}

# Requested refits and two-sided alpha of the canonical percentile cells.
_PERCENTILE_SETTINGS: dict[str, tuple[int, float]] = {
    "T01.binary": (200, 0.05),  # full_refit_bootstrap / boot_ate_point_tmle
    "T31": (200, 0.05),  # known_mechanism / ate__known_g__q_wrong__percentile
    "T49.in_sample": (200, 0.05),  # projection_compositions / insample_2k
    "T50.in_sample": (200, 0.05),  # projection_compositions / insample_crr_2k
    "G01": (200, 0.05),  # full_refit_bootstrap / boot_{ey,ate}_end_of_study
    "G11.nodes4": (200, 0.05),  # full_refit_bootstrap / boot_{risk2,risk4,rmst}_survival
}


def _percentile_counts(name: str, summary: BootstrapSummary) -> str:
    # A genuinely different alpha can still round to 95% at the report's precision.
    level = format(100 * summary.level, ".16g")
    unit = "refit" if summary.n_replicates == 1 else "refits"
    return (
        f"{name} has {summary.n_replicates} usable {unit} out of "
        f"{summary.n_requested} requested at {level}% confidence."
    )


def _finalize_bootstrap(
    provisional: Support,
    interval: BootstrapInterval,
    alpha: float,
    bootstrap: BootstrapResult,
    drawn: BootstrapSummary,
    name: str,
    *,
    incomplete: int | None = None,
) -> BootstrapSummary:
    """Restrict an existing percentile license to its measured settings and usable draws."""
    if interval != "percentile":
        return replace(drawn, support=provisional)
    setting = None
    withheld = drawn.withheld_reason
    complete = bootstrap.n_failed == 0 and drawn.n_replicates == bootstrap.n_requested
    reasons = [_percentile_counts(name, drawn)]
    if provisional.label == "supported":
        setting = _PERCENTILE_SETTINGS.get(provisional.row or "")
        if setting is None:
            reasons.append("No percentile setting is registered for this estimate.")
        else:
            count, measured_alpha = setting
            if complete and bootstrap.n_requested == count and abs(alpha - measured_alpha) <= 1e-15:
                return replace(drawn, support=provisional)
            reasons.append(
                f"The study checked a two-sided {(1 - measured_alpha) * 100:g}% interval "
                f"with {count} requested refits. Support requires all {count} to be usable."
            )
        reasons.extend(support_conditions(provisional.reason))
        if RATE_CONDITION_SENTENCE in provisional.reason:
            reasons.append(RATE_CONDITION_SENTENCE)
    else:
        if complete and incomplete is None:
            return replace(drawn, support=provisional)
        reasons.append(provisional.reason)
    if withheld is not None:
        reasons.append(withheld)
    if not complete or incomplete is not None:
        failed = bootstrap.n_failed
        failures = "was 1 failed refit" if failed == 1 else f"were {failed} failed refits"
        reasons.append(f"For {name} there {failures}.")
        if incomplete is not None:
            lost = bootstrap.n_requested - failed - incomplete - drawn.n_replicates
            rows = "row" if incomplete == 1 else "rows"
            changes = "transformation" if lost == 1 else "transformations"
            reasons.append(
                f"{name} had {incomplete} incomplete input {rows} and {lost} additional "
                f"nonfinite {changes} on complete rows."
            )
        if not complete:
            reasons.append("Keeping only successful, finite estimates may select the refits.")
        if drawn.n_replicates < 2:
            reasons.append(
                "Fewer than two finite estimates remain, so no percentile limits can be computed."
            )
    support = replace(
        provisional,
        label="experimental",
        reason=" ".join(reasons),
        evidence=provisional.evidence if provisional.label == "experimental" else (),
    )
    return replace(drawn, support=support, _measured=setting)


def derived_bootstrap(
    estimates: Mapping[str, ParameterEstimate],
    bootstrap: BootstrapResult | None,
    names: Sequence[str],
    function: Callable[[FloatArray], float],
    *,
    alpha: float,
    derived: ParameterEstimate | None = None,
    cluster: IntArray | None = None,
    own_target: bool | None = None,
    support_kind: Kind = "derived",
    arm_ratio: RatioKind | None = None,
) -> BootstrapSummary | None:
    """The bootstrap summary of a derived estimate, from its inputs' replicate draws.

    Each bootstrap replicate already holds a point estimate of every reported parameter, in
    aligned rows of :attr:`BootstrapResult.draws`.  Applying ``function`` to each row gives
    the replicate value of the derived estimate, so its interval is the one the full refit
    implies. A replicate with a missing input gives a missing value. Domain-invalid ratios
    also give missing values. The failure count includes every requested replicate without
    a finite derived value. User callable exceptions propagate. The summary is supported
    only when every input's summary is and each row of the inputs lists the ``derived``
    kind. A point-treatment contrast also needs a study of its own bootstrap
    interval. Percentile support requires a finite transformation on every
    requested refit at the registered count and confidence level.

    The derived summary takes the interval of its inputs. A BCa interval reads its
    acceleration from the derived estimate's influence curve on the scale of its draws
    (the delta-method curve of :func:`smooth_contrast` with a ratio's log and a
    ``transform=`` undone), and its bias correction from the derived point estimate.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of the fit.
    bootstrap : BootstrapResult or None
        The fit's replicate draws.
    names : sequence of str
        The inputs, in the order ``function`` reads them.
    function : callable
        The derived value as a function of the inputs.
    alpha : float
        Significance level of the interval.
    derived : ParameterEstimate or None, default=None
        The derived estimate. Required when the inputs carry BCa summaries.
    cluster : ndarray or None, default=None
        Pass ``cluster=result.data.cluster`` if a selected input or ``derived`` records fewer
        clusters than rows, even without draws. BCa acceleration sums the curve within
        clusters when the bootstrap resampled clusters.
    own_target : bool or None, default=None
        Who checks the derived estimate's own target, as for :func:`smooth_contrast`. By
        default nobody does, and a summary on a row that declares its targets is
        experimental.
    support_kind : str, default="derived"
        The :data:`~cleverly._support.Kind` that the width of the inputs' regressions is read for
        (:func:`~cleverly._support.with_width`). The rows are checked for ``"derived"``.
    arm_ratio : {"rr", "or"} or None, default None
        The ratio kind for two selected arm means, including the reciprocal comparison.

    Returns
    -------
    BootstrapSummary or None
        ``None`` when the fit carries no bootstrap, or an input has no draws.

    Raises
    ------
    ValueError
        When the inputs carry BCa summaries and ``derived`` is ``None``, the inputs mix
        two intervals, or required cluster codes are missing.
    """
    selected = (estimates[name] for name in names if name in estimates)
    inputs = selected if derived is None else chain(selected, (derived,))
    if bootstrap is None or any(name not in bootstrap.draws for name in names):
        if error := _missing_cluster_error(inputs, cluster):
            raise error
        return None
    summaries = [estimates[name].bootstrap for name in names]
    if any(summary is None for summary in summaries):
        if error := _missing_cluster_error(inputs, cluster):
            raise error
        return None
    intervals = {summary.interval for summary in summaries if summary is not None}
    if len(intervals) != 1:
        raise ValueError(f"the inputs of a derived bootstrap mix intervals {sorted(intervals)}")
    interval = intervals.pop()
    # Keep BCa's more specific error ahead of missing codes. Otherwise evaluate
    # the callback before checking for a derived estimate, as usual.
    missing_derived = "a BCa summary of a derived estimate needs the derived estimate"
    if error := _missing_cluster_error(inputs, cluster):
        if interval == "bca" and derived is None:
            raise ValueError(missing_derived)
        raise error
    matrix = np.column_stack([np.asarray(bootstrap.draws[name], dtype=float) for name in names])
    values = np.array(
        [float(function(row)) if np.all(np.isfinite(row)) else np.nan for row in matrix]
    )
    replicates = BootstrapResult(
        draws={"derived": values},
        n_requested=bootstrap.n_requested,
        n_failed=bootstrap.n_requested - int(np.count_nonzero(np.isfinite(values))),
        n_unidentified=bootstrap.n_unidentified,
        n_weightless=bootstrap.n_weightless,
        resampling=bootstrap.resampling,
    )
    if interval == "bca":
        if derived is None:
            raise ValueError(missing_derived)
        summary = replicates.interval(
            "derived",
            alpha,
            interval="bca",
            estimate=derived.psi,
            acceleration=bca_acceleration(
                _reported_curve(derived), cluster if bootstrap.resampling == "cluster" else None
            ),
        )
    else:
        summary = replicates.interval("derived", alpha)
    kept = [item for item in summaries if item is not None]
    # The width of the inputs is written last, so the counts that each step below puts in front
    # of a reason stay in front of it.
    layered = _input_records((item.support for item in kept), bool(own_target))
    parents = [without_width(item) for item in layered]
    support = combine_support(parents, kind="derived", interval=interval, arm_ratio=arm_ratio)
    if interval == "percentile":
        # Name experimental inputs before identical reasons can coalesce. Keep
        # the original combined row, limits, evidence and derived-kind decision.
        named = []
        for name, item, record in zip(names, kept, parents, strict=True):
            if record.label == "experimental":
                counts = _percentile_counts(name, item)
                if not record.reason.startswith(counts):
                    record = replace(record, reason=f"{counts} {record.reason}")
            named.append(record)
        if named != parents:
            joined = combine_support(named, kind="derived", interval=interval, arm_ratio=arm_ratio)
            support = replace(support, reason=joined.reason)
    if own_target is None:
        support = unchecked_derived(support, parents)
    summary = _finalize_bootstrap(
        support,
        interval,
        alpha,
        bootstrap,
        summary,
        derived.name if derived is not None else "Derived estimate",
        incomplete=int(np.count_nonzero(~np.all(np.isfinite(matrix), axis=1))),
    )
    # Apply the procedure check last, retaining failed-refit and settings diagnostics.
    qualified = point_contrast_gap(
        summary.support,
        [*parents, *(estimates[key].support._ordinary for key in names)],
        bootstrap=True,
    )
    if qualified is not summary.support:
        summary = replace(summary, support=qualified, _measured=None)
    ratios = joint_ratios(layered)
    if ratios:
        wide = with_width(summary.support, ratios, support_kind, interval)
        summary = replace(summary, support=wide)
    # A derived estimate below its floor of 40 (:func:`derived_floor`) labels its bootstrap
    # interval as its inputs' do below theirs.
    unmeasured = derived is not None and derived.inference in ESTIMAND_FLOOR_STATUSES
    withheld = (
        any(item.withheld for item in kept) if derived is None else not derived.supplies_inference
    )
    hidden = bool(
        derived is not None and (derived._added or derived._restored or derived._split_added)
    ) or any(item.hidden_variance for item in kept)
    return replace(
        summary,
        hidden_variance=hidden,
        n_failed_refits=bootstrap.n_failed,
        # An input's own withheld interval does not decide that of a given derived estimate, but
        # its boundary node does.
        diagnostic=withheld
        or hidden
        or any(item.diagnostic and (item.boundary_node or not item.withheld) for item in kept),
        withheld=withheld,
        boundary_node=any(item.boundary_node for item in kept),
        below_floor=any(item.below_floor for item in kept) or unmeasured,
        cluster_floor=(
            derived.estimand_floor
            if unmeasured and derived is not None
            else next((item.cluster_floor for item in kept if item.below_floor), None)
        ),
    )


def with_derived_bootstrap(
    derived: ParameterEstimate,
    estimates: Mapping[str, ParameterEstimate],
    bootstrap: BootstrapResult | None,
    names: Sequence[str],
    function: Callable[[FloatArray], float],
    *,
    cluster: IntArray | None = None,
    own_target: bool = False,
    support_kind: Kind = "derived",
    arm_ratio: RatioKind | None = None,
) -> ParameterEstimate:
    """``derived`` with the bootstrap summary :func:`derived_bootstrap` gives, if any.

    Pass ``cluster=result.data.cluster`` if an input or ``derived`` records fewer
    clusters than rows.
    """
    summary = derived_bootstrap(
        estimates,
        bootstrap,
        names,
        function,
        alpha=derived.alpha,
        derived=derived,
        cluster=cluster,
        own_target=own_target,
        support_kind=support_kind,
        arm_ratio=arm_ratio,
    )
    return derived if summary is None else derived.with_bootstrap(summary)


def ratio_function(kind: RatioKind, complement: bool) -> Callable[[FloatArray], float]:
    """The ratio of two levels as a function of the pair, for replicate draws."""

    def value(pair: FloatArray) -> float:
        a, b = float(pair[0]), float(pair[1])
        if complement:
            a, b = 1.0 - a, 1.0 - b
        if kind == "rr":
            if not (np.isfinite(a) and np.isfinite(b) and a > 0.0 and b > 0.0):
                return float("nan")
            return a / b
        if not (0.0 < a < 1.0 and 0.0 < b < 1.0):
            return float("nan")
        return (a / (1.0 - a)) / (b / (1.0 - b))

    return value


def _pair_weight(vector: FloatArray, constant: float) -> float | None:
    """Signed first weight of an exact nonzero multiple of a difference."""
    if vector.size == 2 and constant == 0.0:
        first, second = vector
        if np.isfinite(first) and first == -second != 0.0:
            return float(first)
    return None


def linear_function(
    weights: Sequence[float], constant: float = 0.0
) -> Callable[[FloatArray], float]:
    """``constant + weights . values``, for replicate draws."""
    vector = np.asarray(weights, dtype=float)
    pair = _pair_weight(vector, constant)

    def value(values: FloatArray) -> float:
        if pair is not None and abs(pair) != 1.0:
            return float(pair * (values[0] - values[1]))
        return float(constant + vector @ np.asarray(values, dtype=float))

    return value


def linear_functional(
    estimates: Mapping[str, ParameterEstimate],
    weights: Mapping[str, float],
    *,
    constant: float = 0.0,
    n: int,
    cluster: Any = None,
    alpha: float = 0.05,
    name: str,
    scale: Scale,
    support_kind: Kind = "derived",
    own_target: bool | None = None,
) -> ParameterEstimate:
    r"""A constant plus a weighted sum of estimates, with its exact influence curve.

    The value is :math:`c + \sum_k w_k \psi_k` and the curve is
    :math:`\sum_k w_k IC_k`. It runs through :func:`smooth_contrast` with the analytic
    gradient, so the status and the covariance rule are inherited and the curve is exact.

    Parameters
    ----------
    estimates : Mapping of str to ParameterEstimate
        The estimates of one fit.
    weights : Mapping of str to float
        The weight of each selected estimate, in the order of the sum.
    constant : float, default=0.0
        The constant :math:`c`.
    n : int
        Number of observations behind the estimates.
    cluster : ndarray or None, default=None
        Pass ``cluster=result.data.cluster`` if any selected estimate
        records fewer clusters than rows. Use ``None`` for independent rows.
    alpha : float, default=0.05
        Significance level of the interval.
    name : str
        The name of the derived estimate.
    scale : {"level", "difference", "ratio", "fraction"}
        The reported scale of the derived estimate.
    support_kind : str, default="derived"
        A member of :data:`cleverly._support.Kind`: the kind the support rows of the inputs
        must license. A restricted mean of a binned survival curve passes
        ``"restricted_mean"``, and the difference of two regimens' restricted means
        ``"restricted_mean_difference"``.
    own_target : bool or None, default=None
        Who checks the target of the sum, as for :func:`smooth_contrast`. By default nobody
        does, and a sum on a row that declares its targets is experimental.

    Returns
    -------
    ParameterEstimate
        The linear functional.
    """
    chosen = tuple(weights)
    vector = np.array([float(weights[key]) for key in chosen], dtype=float)

    pair = _pair_weight(vector, constant) if scale == "difference" else None
    unit_variance = None
    if pair is not None and abs(pair) != 1.0:
        # Use the same covariance and leverage rules at unit spacing. At one the
        # calculation stops here without building another contrast.
        unit_variance = linear_functional(
            estimates,
            {key: float(np.sign(weights[key])) for key in chosen},
            n=n,
            cluster=cluster,
            alpha=alpha,
            name=name,
            scale=scale,
            support_kind=support_kind,
            own_target=own_target,
        )._default_variance()

    def value(psi: FloatArray) -> float:
        if pair is not None and abs(pair) != 1.0:
            return float(pair * (psi[0] - psi[1]))
        return float(constant + vector @ np.asarray(psi, dtype=float))

    def gradient(psi: FloatArray) -> FloatArray:
        return vector

    return smooth_contrast(
        estimates,
        value,
        chosen,
        n=n,
        cluster=cluster,
        alpha=alpha,
        name=name,
        scale=scale,
        _pair_weight=pair,
        _unit_variance=unit_variance,
        gradient=gradient,
        support_kind=support_kind,
        own_target=own_target,
    )


def refuse_odds_ratio(family: str) -> None:
    """Refuse an odds ratio on a fit whose outcome is not binary.

    The registry's own admission rule for ``or``, ``TARGETS["or"].requires_family``, so a
    post-fit ratio and a fitted one are admitted by one rule.

    Parameters
    ----------
    family : str
        The outcome family of the fit.

    Raises
    ------
    CapabilityError
        When the family is not the one the odds ratio requires.
    """
    from ..targets import TARGETS

    required = TARGETS["or"].requires_family
    if required is not None and family != required:
        raise CapabilityError(
            "an odds ratio compares two probabilities, and this fit's outcome family is "
            f"{family!r}.",
            reason=RefusalReason.API_REDIRECTION,
            alternative='Use kind="rr" for a ratio of means.',
        )


class _BootstrappableResult(Protocol):
    @property
    def estimates(self) -> Mapping[str, ParameterEstimate]: ...

    @property
    def config(self) -> Any: ...


_ResultT = TypeVar("_ResultT", bound=_BootstrappableResult)


def attach_bootstrap(
    result: _ResultT,
    bootstrap: BootstrapResult,
    *,
    diagnostic: bool = False,
    classification: Classification | None = None,
    interval: BootstrapInterval = "percentile",
    experimental_reason: str | None = None,
) -> _ResultT:
    """Return a copy of ``result`` with bootstrap summaries attached.

    One function for a point-treatment and a longitudinal result, so both publish the
    same summaries under the same rule.

    Parameters
    ----------
    result : TMLEResult or LongitudinalResult
        The fitted result.
    bootstrap : BootstrapResult
        The replicate draws.
    diagnostic : bool, default=False
        Whether the fit declares its bootstrap interval a diagnostic. Stored on each
        :class:`~cleverly.inference.BootstrapSummary`. An estimate that adds the boundary-node
        supplement (:attr:`~cleverly.inference.ParameterEstimate.node`) is a diagnostic
        whatever this says: every row resample keeps the node's one value.
    classification : Classification or None, default=None
        The fit's classification. Each summary starts with the support that
        :func:`~cleverly._support.support_for` gives for the interval's kind: ``"bootstrap"``
        for a percentile interval and ``"bootstrap_bca"`` for a BCa interval. A summary reads
        below the cluster floor when the key's dependence is ``"below_floor"``, or when its
        estimate carries ``"few_cluster_estimand_plugin"`` or ``"unmeasured_estimand_plugin"``,
        which stamps that estimate's own floor
        (:attr:`~cleverly.inference.ParameterEstimate.estimand_floor`, the default floor of its
        kind when unset). For the binary point TMLE and the known treatment
        mechanism, the percentile studies assessed only the ATE. Each output
        needs its own evidence. Percentile support also requires 200 requested and usable
        refits, no failed refits and a 95% confidence level. ``None`` leaves the
        interval outside the registered evidence.
    interval : {"percentile", "bca"}, default="percentile"
        The pointwise interval. A BCa interval reads each estimate's acceleration from its
        own influence curve (:func:`~cleverly.inference.bootstrap.bca_acceleration`), summed within
        clusters when the bootstrap resamples clusters.
    experimental_reason : str or None, default=None
        The sentence a summary whose support reads experimental gives as its reason, in place
        of the generic one.  When the estimate itself reads experimental, the summary keeps
        the generic reason, which names why, and adds this sentence after it.  The
        point-treatment TMLE passes the reason of a cross-fitted bootstrap (roadmap F2);
        ``None`` keeps the generic reason.

    Returns
    -------
    TMLEResult or LongitudinalResult
        A copy whose estimates carry their bootstrap summaries.
    """
    alpha = result.config.alpha_sig
    if interval == "percentile":
        absent = [name for name in result.estimates if name not in bootstrap.draws]
        if absent:
            size = bootstrap.n_requested - bootstrap.n_failed
            bootstrap = replace(
                bootstrap,
                draws={**bootstrap.draws, **{name: np.full(size, np.nan) for name in absent}},
                std_errors={
                    **bootstrap.std_errors,
                    **{name: np.full(size, np.nan) for name in absent},
                },
            )
    below_floor = classification is not None and classification.key.dependence == "below_floor"
    cluster_floor = (
        interval_floor(classification.key) if classification is not None and below_floor else None
    )
    # An estimate no floor study measured keeps the default floor of its kind, so a fit at or
    # above its family's floor still reads such an estimate's bootstrap below that default.
    default_floor = (
        cluster_interval_floor(None, longitudinal=classification.key.kind != "point")
        if classification is not None
        else None
    )
    kind: Kind = "bootstrap_bca" if interval == "bca" else "bootstrap"
    # A cluster bootstrap resamples clusters, so its acceleration reads the cluster sums.
    unit = (
        getattr(getattr(result, "data", None), "cluster", None)
        if bootstrap.resampling == "cluster"
        else None
    )

    def summary(name: str, estimate: ParameterEstimate) -> BootstrapSummary:
        if interval == "bca":
            drawn = bootstrap.interval(
                name,
                alpha,
                interval="bca",
                estimate=estimate.psi,
                acceleration=bca_acceleration(estimate.influence_curve, unit),
            )
        else:
            drawn = bootstrap.interval(name, alpha)
        # A row resample keeps a flagged node's one value, so the bootstrap spread leaves out
        # the variance the boundary-node supplement bounds; that interval is a diagnostic.
        unmeasured = (
            not below_floor
            and default_floor is not None
            and estimate.inference in ESTIMAND_FLOOR_STATUSES
        )
        support = support_for(
            classification,
            estimate.inference,
            estimate.stamped_df,
            kind=kind,
            shown_reasons=uncounted_arm_reasons([estimate.support._ordinary]),
            estimand=name,
        )
        # An estimate that is itself experimental keeps the generic reason, which names why
        # its own fit reads experimental, and adds the given one after it.
        if experimental_reason is not None and support.label == "experimental":
            reason = (
                f"{support.reason} {experimental_reason}"
                if estimate.support._ordinary.label == "experimental" and support.reason
                else " ".join([experimental_reason, *support_conditions(support.reason)])
            )
            support = replace(support, reason=reason)
        target_allowed = support.row not in _ATE_ONLY_PERCENTILE_ROWS or name == "ate"
        if interval == "percentile" and support.label == "supported" and not target_allowed:
            reasons = [
                "The percentile study measured the ATE only.",
                f"It did not assess the percentile interval for {name}.",
                *support_conditions(support.reason),
            ]
            if RATE_CONDITION_SENTENCE in support.reason:
                reasons.append(RATE_CONDITION_SENTENCE)
            support = replace(support, label="experimental", reason=" ".join(reasons), evidence=())
        added = estimate._restored or bool(estimate._added or estimate._split_added)
        unavailable = added or not estimate.supplies_inference
        return replace(
            _finalize_bootstrap(support, interval, alpha, bootstrap, drawn, name),
            diagnostic=diagnostic or estimate.node is not None or unavailable,
            withheld=not estimate.supplies_inference,
            boundary_node=estimate.node is not None,
            hidden_variance=added,
            below_floor=below_floor or unmeasured,
            cluster_floor=(
                (estimate.estimand_floor or default_floor) if unmeasured else cluster_floor
            ),
        )

    estimates = {
        name: (
            estimate.with_bootstrap(summary(name, estimate))
            if name in bootstrap.draws
            else estimate
        )
        for name, estimate in result.estimates.items()
    }
    bootstrap = bootstrap._with_marks(
        {name: estimate.bootstrap for name, estimate in estimates.items()}
    )
    return replace(result, estimates=estimates, bootstrap=bootstrap)  # type: ignore[type-var]
