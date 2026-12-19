"""The arm leverage correction and the sparse-arm label of a point-treatment fit (X151-F5).

An inverse-propensity arm estimate reads the arm's weight ``h``: ``w / g_a`` on the rows of arm
``a`` (divided by the observation probability as well on a fit with missing outcomes), and, for
an ATT of ``a`` against the reference ``r``, ``w g_a / g_r`` on the reference rows, or
``w g_r / g_a`` on the rows of ``a`` for the ATC. :func:`arm_counts` reads the count of rows that
weight's variance sits on (:func:`~cleverly.inference.influence.arm_variance_share`) for every
built-in arm estimand of one draw, the smallest over the arms the estimand reads. The label count
of an ATT or an ATC pools that weight with the flat weight ``w`` on the arm it does not reweight,
and its factor count reads the reweighted arm alone.
:func:`with_arm_leverage` applies :class:`~cleverly.inference.influence.LeverageCorrection` at those
counts and stamps :data:`~cleverly._inference_status.SPARSE_ARM_STATUS` below the floor. On a
clustered fit whose treatment varies within a cluster the allowance adds
:func:`cluster_arm_allowance`, the constant
:data:`~cleverly._inference_status.CLUSTER_ARM_ALLOWANCE` (``(z^2 + 1) / 2``, the D6 selection),
and with
:data:`~cleverly._inference_status.CLUSTER_ARM_LABEL` an estimate whose cluster-level factor
count is below the floor takes the label too.
``docs/technical-reference/inference.md`` (section "Arm leverage correction") states the rule.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from .._inference_status import (
    ARM_LEVERAGE_ALLOWANCE,
    ARM_SUPPORT_FLOOR,
    ARM_SUPPORT_FLOOR_IN_SAMPLE,
    ATT_ARM_FLOOR,
    CLUSTER_ARM_ALLOWANCE,
    CLUSTER_ARM_LABEL,
    CLUSTER_ARM_TRANSFER,
    SPARSE_ARM_STATUS,
    STATUS_RECORDS,
    precedent_status,
    supplies_inference,
)
from .._support import Classification, Support, support_for
from .._typing import BoolArray, FloatArray
from ..data.causal_data import CausalData
from ..inference.influence import LeverageCorrection, ParameterEstimate, apply_leverage
from ..inference.influence import arm_variance_share as _share
from ..targets.base import arm_alias, parameter_name, stratum_alias
from ._nuisance import NuisanceEstimates, UnfittedPropensity
from ._propensity_calibration import VarianceMechanism

__all__ = [
    "NO_ARM_COUNT_REASON",
    "ArmCount",
    "arm_counts",
    "cluster_arm_allowance",
    "estimand_floor",
    "sparse_arm_floor",
    "with_arm_leverage",
]

#: The reason an estimate takes the sparse-arm label without a count.
NO_ARM_COUNT_REASON = "The arm count is not available for this estimator."

#: Stems whose estimate reads one arm's weight, or the minimum over two arms' weights.
_DIFFERENCE_STEMS = ("ate", "rr", "or")
_REFERENCE_STEMS = ("par", "paf")
_TREATED_STEMS = ("att", "atc")

#: One block of an estimand: the rows a weight lives on and the weight on them.
_Block = tuple[BoolArray, FloatArray]

#: The blocks an estimand's factor count reads, and the blocks its label count reads.
_Members = tuple[list[_Block], list[_Block]]


class ArmCount(NamedTuple):
    """The counts of one arm estimand of one draw.

    Parameters
    ----------
    factor_count : float
        The count the multiplier reads: the row count on an unclustered fit and the cluster-level
        count on a clustered one.
    label_count : float
        The row count the degrees of freedom and the label read.
    row_factor_count : float
        The row count of the factor's weights, which equals ``factor_count`` on an unclustered
        fit.
    varies_within_clusters : bool
        Whether the fit is clustered and its treatment varies within a cluster of two or more
        rows.
    """

    factor_count: float
    label_count: float
    row_factor_count: float
    varies_within_clusters: bool


def cluster_arm_allowance(
    count: ArmCount,
    coefficient: float | None = None,
    transfer: bool | None = None,
) -> float:
    """The clustered arm term the allowance of the leverage correction adds.

    The cluster-summed variance's Satterthwaite degrees of freedom are the cluster-level count
    ``c`` rather than the row count ``r``, so the Student t term ``kappa / count`` of the interval,
    which the reference reads at ``r``, misses ``kappa (1/c - 1/r)``. Added to the allowance, the
    transfer ``kappa (1 - c / r)`` restores it in the factor ``1 + (2 + b + term) / c``. The
    bracket ``kappa`` instead reads the whole t term at ``c``. The term is 0 unless the treatment
    varies within a cluster: where it is assigned by cluster the cluster rule already reads it.

    Parameters
    ----------
    count : ArmCount
        The estimand's counts.
    coefficient : float or None, default=None
        ``kappa``; ``None`` reads :data:`~cleverly._inference_status.CLUSTER_ARM_ALLOWANCE`.
    transfer : bool or None, default=None
        The transfer (``True``) or the bracket (``False``); ``None`` reads
        :data:`~cleverly._inference_status.CLUSTER_ARM_TRANSFER`.

    Returns
    -------
    float
        The term, never negative.
    """
    kappa = CLUSTER_ARM_ALLOWANCE if coefficient is None else coefficient
    shape = CLUSTER_ARM_TRANSFER if transfer is None else transfer
    if kappa == 0.0 or not count.varies_within_clusters:
        return 0.0
    if not shape:
        return kappa
    if not count.row_factor_count > 0.0:
        return 0.0
    return kappa * max(1.0 - count.factor_count / count.row_factor_count, 0.0)


def _varies_within_clusters(treatment: FloatArray, cluster: Any) -> bool:
    """Whether some cluster of two or more rows holds two treatment values."""
    _, inverse, sizes = np.unique(cluster, return_inverse=True, return_counts=True)
    low = np.full(sizes.size, np.inf)
    high = np.full(sizes.size, -np.inf)
    np.minimum.at(low, inverse, treatment)
    np.maximum.at(high, inverse, treatment)
    big = sizes >= 2
    return bool(np.any(low[big] != high[big]))


def sparse_arm_floor(cross_fit: bool) -> float:
    """The count below which an arm estimate takes the sparse-arm label.

    :data:`~cleverly._inference_status.ARM_SUPPORT_FLOOR` on a cross-fitted fit and
    :data:`~cleverly._inference_status.ARM_SUPPORT_FLOOR_IN_SAMPLE` on an in-sample one.
    """
    return ARM_SUPPORT_FLOOR if cross_fit else ARM_SUPPORT_FLOOR_IN_SAMPLE


def estimand_floor(name: str, cross_fit: bool) -> float:
    """The floor the label count of the arm estimate ``name`` is read against.

    :func:`sparse_arm_floor`, raised to :data:`~cleverly._inference_status.ATT_ARM_FLOOR` for an
    ATT or an ATC (X151-F15).
    """
    floor = sparse_arm_floor(cross_fit)
    if name.split("[", 1)[0] in _TREATED_STEMS:
        return max(floor, ATT_ARM_FLOOR)
    return floor


def _names(stem: str, arm: Any, versus: Any = None) -> tuple[str, ...]:
    """The collapsed and the labelled name of one per-arm or per-contrast estimate."""
    return tuple(
        dict.fromkeys(
            arm_alias(stem, arm=arm, versus=versus, collapse=collapse) for collapse in (True, False)
        )
    )


def _estimand_blocks(
    data: CausalData,
    propensity: FloatArray,
    conditional: FloatArray,
    missingness: FloatArray | None,
    column: Mapping[float, int],
    reference: float,
    rows: BoolArray,
) -> dict[str, _Members]:
    """Every built-in arm estimand's factor and label weight blocks, on ``rows``.

    An estimand's two lists are the same except for the ATT and the ATC. Their factor reads the
    reweighted arm's block, and their label reads that block pooled with the flat block of the
    other arm, ``w`` (divided by the observation probability on a fit with missing outcomes).
    """
    treatment = np.asarray(data.treatment, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    observed = (
        np.ones(data.n, dtype=bool) if missingness is None else np.asarray(data.observed, bool)
    )

    def block(arm: float, matrix: FloatArray, numerator: FloatArray | None = None) -> _Block:
        mask = rows & observed & (treatment == arm)
        j = column[arm]
        h = weights[mask] / matrix[mask, j]
        if missingness is not None:
            h = h / missingness[mask, j]
        if numerator is not None:
            h = h * numerator[mask]
        return mask, h

    def flat(arm: float) -> _Block:
        mask = rows & observed & (treatment == arm)
        h = weights[mask]
        if missingness is not None:
            h = h / missingness[mask, column[arm]]
        return mask, h

    def pooled(first: _Block, second: _Block) -> _Block:
        mask = first[0] | second[0]
        h = np.zeros(data.n)
        h[first[0]] = first[1]
        h[second[0]] = second[1]
        return mask, h[mask]

    label = data.arm_label
    arm_block = {arm: block(arm, propensity) for arm in column}
    out: dict[str, _Members] = {}
    for arm in column:
        out[parameter_name("ey", arm=label(arm))] = ([arm_block[arm]],) * 2
    if data.is_binary_treatment:
        for arm, name in ((1.0, "ey1"), (0.0, "ey0")):
            if arm in arm_block:
                out[name] = ([arm_block[arm]],) * 2
    for name in _names("par", label(reference)) + _names("paf", label(reference)):
        out[name] = ([arm_block[reference]],) * 2
    for arm in column:
        if arm == reference:
            continue
        for stem in _DIFFERENCE_STEMS:
            for name in _names(stem, label(arm), label(reference)):
                out[name] = ([arm_block[arm], arm_block[reference]],) * 2
        # The ATT reads the reference arm's rows at g_a / g_r, the ATC the arm's rows at
        # g_r / g_a, both at the conditional bounds: the control block of each. The label pools
        # it with the flat block of the other arm.
        att = block(reference, conditional, conditional[:, column[arm]])
        atc = block(arm, conditional, conditional[:, column[reference]])
        # The D5 selection (X151-F5, plans commit 83106aa1) read the pooled label count.
        att_label = pooled(flat(arm), att)
        atc_label = pooled(flat(reference), atc)
        for name in _names("att", label(arm), label(reference)):
            out[name] = ([att], [att_label])
        for name in _names("atc", label(arm), label(reference)):
            out[name] = ([atc], [atc_label])
    return out


def arm_counts(
    nuisance: NuisanceEstimates,
    data: CausalData,
    config: Any,
    reference: float,
    *,
    variance: VarianceMechanism | None = None,
) -> dict[str, ArmCount] | None:
    """The factor and label counts of every built-in arm estimand of one draw.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The draw's nuisance fits.
    data : CausalData
        The fitted data.
    config : EstimatorConfig
        The fit's configuration, which holds the bounds the targeting step applied.
    reference : float
        The reference arm's code.
    variance : VarianceMechanism or None
        The calibrated variance propensity the fit's influence curve reads (X151-F18), whose
        weights the counts then read in place of the bounded fit's; ``None`` reads the fit.

    Returns
    -------
    dict of str to ArmCount, or None
        The counts keyed by every name a built-in arm estimand of the fit can take, stratum
        names included: the smallest count over the arms the estimand reads, with the
        cluster-level count as the factor count on a clustered fit. The label count of an ATT or
        an ATC reads its control weight pooled with the flat weight of the other arm, and its
        factor count the control weight alone. ``None`` when the draw exposes no fitted
        treatment mechanism.
    """
    if nuisance.riesz is not None or isinstance(nuisance.propensity, UnfittedPropensity):
        return None
    prop = nuisance.propensity
    arms = [arm for arm in data.arm_codes if arm in prop.arms]
    if len(arms) != data.n_arms:
        return None
    column = {arm: prop.column_for(arm) for arm in arms}
    if variance is None:
        propensity = np.asarray(nuisance.bounded_propensity(config.g_bounds), dtype=float)
        conditional = np.asarray(
            nuisance.bounded_propensity(config.g_bounds_conditional), dtype=float
        )
    else:
        propensity, conditional = variance.mean, variance.conditional
    missing = nuisance.bounded_missingness(config.missingness_bound)
    missingness = None if missing is None else np.asarray(missing, dtype=float)
    cluster = None if data.cluster is None else np.asarray(data.cluster)
    varies = cluster is not None and _varies_within_clusters(
        np.asarray(data.treatment, dtype=float), cluster
    )
    scopes: list[tuple[str | None, BoolArray]] = [(None, np.ones(data.n, dtype=bool))]
    if data.strata is not None:
        strata = np.asarray(data.strata)
        scopes += [(data.stratum_label(code), strata == code) for code in range(data.n_strata)]
    out: dict[str, ArmCount] = {}
    for stratum, rows in scopes:
        blocks = _estimand_blocks(
            data, propensity, conditional, missingness, column, reference, rows
        )
        for name, (factor_members, label_members) in blocks.items():
            label_count = min(_share(h) for _, h in label_members)
            row_factor_count = min(_share(h) for _, h in factor_members)
            factor_count = (
                row_factor_count
                if cluster is None
                else min(_share(h, cluster[mask]) for mask, h in factor_members)
            )
            key = name if stratum is None else stratum_alias(name, stratum)
            out[key] = ArmCount(factor_count, label_count, row_factor_count, varies)
    return out


def _sparse_support(
    estimate: ParameterEstimate,
    status: str,
    classification: Classification | None,
    note: str,
) -> Support:
    """The support of an estimate under the sparse-arm label, with ``note`` appended."""
    support = support_for(classification, status, estimate.reference_df)
    if classification is None:
        return support
    record = STATUS_RECORDS[SPARSE_ARM_STATUS]
    assert record.shown_reason is not None and record.reopened_by is not None
    reasons = [support.reason]
    if status != SPARSE_ARM_STATUS:
        reasons.append(record.shown_reason)
    reasons.append(note)
    return replace(
        support,
        label="experimental",
        reason=" ".join(reasons),
        evidence=tuple(dict.fromkeys([*support.evidence, record.reopened_by])),
    )


def _labelled(
    estimate: ParameterEstimate, classification: Classification | None, note: str
) -> ParameterEstimate:
    """``estimate`` under the sparse-arm label, unless a withheld status already rules it."""
    status = precedent_status([estimate.inference, SPARSE_ARM_STATUS])
    if not supplies_inference(status):
        return estimate
    return replace(
        estimate,
        inference=status,
        support=_sparse_support(estimate, status, classification, note),
    )


def with_arm_leverage(
    estimates: Mapping[str, ParameterEstimate],
    counts: Sequence[Mapping[str, ArmCount] | None],
    *,
    cross_fit: bool,
    classification: Classification | None,
) -> dict[str, ParameterEstimate]:
    """Every arm estimate of a report under the leverage correction and the sparse-arm label.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report.
    counts : sequence of mapping or None
        :func:`arm_counts` of each draw. A ``None`` entry means a draw without a count, and
        every arm estimate then takes the label without a correction.
    cross_fit : bool
        Whether the fit was cross-fitted, which chooses the floor (:func:`estimand_floor`).
    classification : Classification or None
        The fit's classification, which the support of a labelled estimate reads.

    Returns
    -------
    dict of str to ParameterEstimate
        The report, with each arm estimate corrected at the smallest count over the draws, and
        labelled where its label count is under the floor. The allowance adds
        :func:`cluster_arm_allowance` at those counts. With
        :data:`~cleverly._inference_status.CLUSTER_ARM_LABEL`, a clustered estimate whose
        treatment varies within a cluster is labelled where its factor count is under the floor
        too. Every other estimate is unchanged.
    """
    out = dict(estimates)
    if any(draw is None for draw in counts):
        for name in _arm_names(estimates):
            out[name] = _labelled(estimates[name], classification, NO_ARM_COUNT_REASON)
        return out
    for name, estimate in estimates.items():
        per_draw = [draw[name] for draw in counts if draw is not None and name in draw]
        if not per_draw or not supplies_inference(estimate.inference):
            continue
        count = ArmCount(
            min(draw.factor_count for draw in per_draw),
            min(draw.label_count for draw in per_draw),
            min(draw.row_factor_count for draw in per_draw),
            any(draw.varies_within_clusters for draw in per_draw),
        )
        factor_count, label_count = count.factor_count, count.label_count
        if not (math.isfinite(factor_count) and math.isfinite(label_count)):
            continue
        allowance = ARM_LEVERAGE_ALLOWANCE + cluster_arm_allowance(count)
        record = LeverageCorrection(factor_count, label_count, allowance)
        corrected = apply_leverage(estimate, record)
        floor = estimand_floor(name, cross_fit)
        if label_count < floor:
            note = (
                f"The inverse-propensity weight of an arm it reads sits on about "
                f"{label_count:.0f} effective rows (floor {floor:.0f})."
            )
            corrected = _labelled(corrected, classification, note)
        elif CLUSTER_ARM_LABEL and count.varies_within_clusters and factor_count < floor:
            note = (
                f"The inverse-propensity weight of an arm it reads sits in about "
                f"{factor_count:.0f} effective clusters (floor {floor:.0f})."
            )
            corrected = _labelled(corrected, classification, note)
        out[name] = corrected
    return out


def _arm_names(estimates: Mapping[str, ParameterEstimate]) -> set[str]:
    """The names of a report's built-in arm estimands, read off their stems."""
    stems = {"ey", "ey1", "ey0", "att", "atc", *_DIFFERENCE_STEMS, *_REFERENCE_STEMS}
    return {name for name in estimates if name.split("[", 1)[0] in stems}
