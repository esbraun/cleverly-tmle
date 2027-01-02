"""The arm leverage correction and the sparse-arm label of a point-treatment fit (X151-F5).

An inverse-propensity arm estimate reads the arm's weight ``h``: ``w / g_a`` on the rows of arm
``a`` (divided by the observation probability as well on a fit with missing outcomes), and, for
an ATT of ``a`` against the reference ``r``, ``w g_a / g_r`` on the reference rows, or
``w g_r / g_a`` on the rows of ``a`` for the ATC. :func:`arm_counts` reads the count of rows that
weight's variance sits on (:func:`~cleverly.inference.influence.arm_variance_share`) for every
built-in arm estimand of one draw, the smallest over the arms the estimand reads, and each arm's
leverage pieces (:func:`~cleverly.inference.influence.arm_leverage`). The label count of an ATT or
an ATC pools that weight with the flat weight ``w`` on the arm it does not reweight, and its
first-order factor count reads the reweighted arm alone.
:func:`with_arm_leverage` applies :class:`~cleverly.inference.influence.LeverageCorrection` at those
counts and stamps :data:`~cleverly._inference_status.SPARSE_ARM_STATUS` below the floor. Under
:data:`~cleverly._inference_status.ARM_LEVERAGE_EXACT` the factor is the derived one of each arm's
weighted fluctuation, and a contrast combines its arms' factors by their residual shares. An arm
whose leverage is concentrated is labelled. On independent rows it is held at the count floor, and
the degrees of freedom are capped at the Satterthwaite count inside
:data:`~cleverly._inference_status.ARM_DF_CAP_SCOPE`. On a clustered fit each arm carries its
leverage and its residual totals by cluster, and
:class:`~cleverly.inference.cluster.ClusterForm` reads the factor of each arm's own part of the
variance and the degrees of freedom off them
(:func:`~cleverly.inference.influence.clustered_leverage`).
``docs/technical-reference/inference.md`` (section "Arm leverage correction") states the rule.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, NamedTuple

import numpy as np

from .._inference_status import (
    ARM_COUNT_UNAVAILABLE_REASON,
    ARM_DF_CAP_SCOPE,
    ARM_DF_CAP_SCOPES,
    ARM_LEVERAGE_ALLOWANCE,
    ARM_LEVERAGE_EXACT,
    ARM_SUPPORT_FLOOR,
    ARM_SUPPORT_FLOOR_IN_SAMPLE,
    ATT_ARM_FLOOR,
    SPARSE_ARM_STATUS,
    STATUS_RECORDS,
    precedent_status,
    supplies_inference,
)
from .._support import (
    UNCLASSIFIED,
    Classification,
    Support,
    experimental_for,
    support_conditions,
    support_for,
    under_width,
)
from .._typing import BoolArray, FloatArray, IntArray
from ..data.causal_data import CausalData
from ..fluctuation.iterative import InitialFit
from ..inference._projection_leverage import sparse_rows_note
from ..inference.cluster import ArmTotals
from ..inference.influence import (
    ARM_LEVERAGE_COUNT_FLOOR,
    ArmLeverage,
    ClusterReference,
    LeverageCorrection,
    ParameterEstimate,
    apply_leverage,
    arm_leverage,
    clustered_leverage,
    combined_leverage,
)
from ..inference.influence import arm_variance_share as _share
from ..targets.base import arm_alias, parameter_name, stratum_alias
from ..utils.bounds import OutcomeScaler
from ..utils.text import distinct_texts
from ._nuisance import NuisanceEstimates, UnfittedPropensity, WeightedOutcome
from ._propensity_calibration import VarianceMechanism

__all__ = [
    "CONCENTRATED_LEVERAGE_NOTE",
    "UNCORRECTED_ARM_REASON",
    "ArmCount",
    "arm_counts",
    "composition_count",
    "estimand_floor",
    "is_weighted",
    "label_sparse_arms",
    "label_sparse_rows",
    "regime_counts",
    "sparse_arm_floor",
    "uncorrected_arm_note",
    "with_arm_leverage",
    "with_draw_leverage",
    "with_sparse_note",
]

#: The reason an estimate takes the sparse-arm label without the correction: its estimand is not
#: an arm mean of one treatment mechanism.
UNCORRECTED_ARM_REASON = (
    "The arm leverage correction is not derived for this estimand, so its interval is not "
    "widened for an inverse-propensity weight that sits on few rows."
)

#: The note of an estimate whose arm is concentrated (``1 - 2A + B < 1/2``, the count floor). One
#: row or cluster then holds more than half the arm's variance share ``q``, because
#: ``1 - 2A + B = 1 - sum(q^2) + sum((l - q)^2)`` and ``max(q) >= sum(q^2)``. With unequal weights
#: its leverage ``l`` can be under half.
CONCENTRATED_LEVERAGE_NOTE = (
    "One row or cluster holds more than half the variance share of an arm it reads (effective "
    "count by leverage {count}, floor {floor})."
)

#: Stems whose estimate reads one arm's weight, or the minimum over two arms' weights.
_DIFFERENCE_STEMS = ("ate", "rr", "or")
_REFERENCE_STEMS = ("par", "paf")
_TREATED_STEMS = ("att", "atc")

#: One block of an estimand: the rows a weight lives on and the weight on them.
_Block = tuple[BoolArray, FloatArray]

#: The blocks an estimand's factor count reads, the blocks its label count reads, and the blocks
#: of its derived factor, each with the arm code its gradient reads and the gradient's sign.
#: ``(factor members, label members, [(block, arm code, sign, block kind)])``; the kind (``arm``,
#: ``flat``, ``att``, ``atc``) and the code name the block across estimates, so a
#: post-fit contrast merges an arm only with itself.
_Members = tuple[list[_Block], list[_Block], list[tuple[_Block, float, float, str]]]


class ArmCount(NamedTuple):
    """The counts of one arm estimand of one draw.

    Parameters
    ----------
    factor_count : float
        The count the first-order multiplier reads: the row count on an unclustered fit and the
        cluster-level count on a clustered one.
    label_count : float
        The row count the degrees of freedom and the label read.
    row_factor_count : float
        The row count of the factor's weights, which equals ``factor_count`` on an unclustered
        fit.
    arms : tuple of ArmLeverage, default=()
        The leverage pieces of each arm the derived factor reads, with its gradient
        (:func:`~cleverly.inference.influence.arm_leverage`).
    weighted : bool, default=False
        Whether the fit's observation weights are not all equal (:func:`is_weighted`).
    """

    factor_count: float
    label_count: float
    row_factor_count: float
    arms: tuple[ArmLeverage, ...] = ()
    weighted: bool = False


def is_weighted(weights: FloatArray | None) -> bool:
    """Whether observation weights vary: ``max / min - 1`` at least ``1e-12``.

    Weights that are all equal read as unweighted, so a fit with ``weights = 3`` everywhere takes
    the unweighted interval under every scope of the degrees-of-freedom cap.
    """
    if weights is None:
        return False
    w = np.asarray(weights, dtype=float).reshape(-1)
    if w.size == 0:
        return False
    low, high = float(np.min(w)), float(np.max(w))
    if not low > 0.0:
        return high > low
    return high / low - 1.0 >= 1e-12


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
) -> dict[str, tuple[_Members, str]]:
    """Every built-in arm estimand's weight blocks on ``rows``, with its stem.

    An estimand's factor and label lists are the same except for the ATT and the ATC. Their
    first-order factor reads the reweighted arm's block, and their label reads that block pooled
    with the flat block of the other arm, ``w`` (divided by the observation probability on a fit
    with missing outcomes). The derived factor reads every arm the estimand's curve divides by:
    the ATT's flat treated block and reweighted reference block, each with its arm's code and
    the sign of its gradient.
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
    out: dict[str, tuple[_Members, str]] = {}

    def one(arm: float) -> _Members:
        return [arm_block[arm]], [arm_block[arm]], [(arm_block[arm], arm, 1.0, "arm")]

    for arm in column:
        out[parameter_name("ey", arm=label(arm))] = (one(arm), "ey")
    if data.is_binary_treatment:
        for arm, name in ((1.0, "ey1"), (0.0, "ey0")):
            if arm in arm_block:
                out[name] = (one(arm), "ey")
    for stem in _REFERENCE_STEMS:
        for name in _names(stem, label(reference)):
            out[name] = (one(reference), stem)
    for arm in column:
        if arm == reference:
            continue
        pair = [arm_block[arm], arm_block[reference]]
        signed = [
            (arm_block[arm], arm, 1.0, "arm"),
            (arm_block[reference], reference, -1.0, "arm"),
        ]
        for stem in _DIFFERENCE_STEMS:
            for name in _names(stem, label(arm), label(reference)):
                out[name] = ((pair, pair, signed), stem)
        # The ATT reads the reference arm's rows at g_a / g_r, the ATC the arm's rows at
        # g_r / g_a, both at the conditional bounds: the control block of each. The label pools
        # it with the flat block of the other arm.
        att = block(reference, conditional, conditional[:, column[arm]])
        atc = block(arm, conditional, conditional[:, column[reference]])
        # The development selection of the floor read the pooled label count.
        att_label = pooled(flat(arm), att)
        atc_label = pooled(flat(reference), atc)
        for name in _names("att", label(arm), label(reference)):
            out[name] = (
                (
                    [att],
                    [att_label],
                    [(flat(arm), arm, 1.0, "flat"), (att, reference, -1.0, f"att:{arm:g}")],
                ),
                "att",
            )
        for name in _names("atc", label(arm), label(reference)):
            out[name] = (
                (
                    [atc],
                    [atc_label],
                    [
                        (atc, arm, 1.0, f"atc:{reference:g}"),
                        (flat(reference), reference, -1.0, "flat"),
                    ],
                ),
                "atc",
            )
    return out


def _gradient(stem: str, sign: float, mean: float, natural: float) -> float:
    """The delta-method gradient of a ``stem`` estimand in one arm's mean, on its interval scale.

    1 or -1 on the difference scale (an arm mean, a difference, an ATT or ATC); ``1 / mu`` on
    the log risk-ratio scale and ``1 / (mu (1 - mu))`` on the log odds-ratio scale, signed.
    A population attributable risk ``E[Y] - mu`` reads -1 and a fraction ``1 - mu / E[Y]`` reads
    ``-1 / E[Y]``, with ``natural`` the natural-course mean ``E[Y]``. ``nan`` where the mean is
    not read or the gradient is not finite, which hands the share to the larger factor.
    """
    if stem == "rr":
        value = 1.0 / mean if mean != 0.0 else math.nan
    elif stem == "or":
        value = 1.0 / (mean * (1.0 - mean)) if 0.0 < mean < 1.0 else math.nan
    elif stem == "par":
        value = -1.0
    elif stem == "paf":
        value = -1.0 / natural if natural != 0.0 else math.nan
    else:
        value = 1.0
    return sign * value if math.isfinite(value) else math.nan


def estimate_scopes(data: CausalData) -> list[tuple[str | None, BoolArray]]:
    """The rows each report of a fit divides by: every row, then each baseline stratum's.

    Parameters
    ----------
    data : CausalData
        The fitted data.

    Returns
    -------
    list of tuple
        ``(None, every row)`` for the marginal estimates, then each stratum's label and rows.
    """
    scopes: list[tuple[str | None, BoolArray]] = [(None, np.ones(data.n, dtype=bool))]
    if data.strata is not None:
        strata = np.asarray(data.strata)
        scopes += [(data.stratum_label(code), strata == code) for code in range(data.n_strata)]
    return scopes


def arm_counts(
    nuisance: NuisanceEstimates,
    data: CausalData,
    config: Any,
    reference: float,
    *,
    variance: VarianceMechanism | None = None,
    targeted: InitialFit | Mapping[str, InitialFit] | None = None,
) -> dict[str, ArmCount] | None:
    """The factor and label counts, and the arms' leverage pieces, of every arm estimand of a draw.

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
    targeted : InitialFit, mapping of str to InitialFit, or None, default=None
        The draw's targeted outcome regression, on the ``[0, 1]`` scale of ``nuisance.scaler``,
        from which each arm's residual part and mean are read (the residual shares and the
        gradients of the derived contrast factor); ``None`` reads the initial regression. A
        mapping holds each targeting group's fit: an ATT reads the ``att`` group's residuals, an
        ATC the ``atc`` group's and every other estimand the ``mean`` group's, each falling back
        to the ``mean`` group's where its own is absent. The arm means read the ``mean`` group,
        and the natural-course mean of an attributable fraction the ``natural_course`` group on
        a fit with missing outcomes.

    Returns
    -------
    dict of str to ArmCount, or None
        The counts keyed by every name a built-in arm estimand of the fit can take, stratum
        names included: the smallest count over the arms the estimand reads, with the
        cluster-level count as the factor count on a clustered fit, and each arm's pieces. The
        label count of an ATT or an ATC reads its control weight pooled with the flat weight of
        the other arm, and its first-order factor count the control weight alone. ``None`` when
        the draw exposes no fitted treatment mechanism.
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
    weights = np.asarray(data.weights, dtype=float)
    weighted = is_weighted(weights)
    fits: Mapping[str, InitialFit | None] = (
        dict(targeted) if isinstance(targeted, Mapping) else {"mean": targeted}
    )
    mean_fit = fits.get("mean")
    codes, n_clusters = _cluster_coding(cluster)
    span = _outcome_span(nuisance)
    residual, predictions = _residuals(nuisance, data, mean_fit)
    parts = _weighted_parts(mean_fit, cluster)
    if parts and nuisance.scaler is not None:
        predictions = {
            arm: np.asarray(nuisance.scaler.unscale_levels(values), dtype=float)
            for arm, (_, values) in parts.items()
        }
    natural_course = _natural_course(nuisance, data, fits.get("natural_course"))
    treatment = np.asarray(data.treatment, dtype=float)
    group_residual = {
        group: _residuals(nuisance, data, fit)[0]
        for group, fit in fits.items()
        if group in ("att", "atc") and fit is not None
    }
    out: dict[str, ArmCount] = {}
    for stratum, rows in estimate_scopes(data):
        blocks = _estimand_blocks(
            data, propensity, conditional, missingness, column, reference, rows
        )
        means = {arm: _arm_mean(predictions.get(arm), weights, rows) for arm in column}
        natural = _arm_mean(natural_course, weights, rows)
        for name, ((factor_members, label_members, signed), stem) in blocks.items():
            label_count = min(_share(h) for _, h in label_members)
            row_factor_count = min(_share(h) for _, h in factor_members)
            factor_count = (
                row_factor_count
                if cluster is None
                else min(_share(h, cluster[mask]) for mask, h in factor_members)
            )
            own = group_residual.get(stem, residual) if stem in ("att", "atc") else residual
            # The residual part of an ATT or an ATC divides by the weight of the arm it
            # conditions on, also where its curve is centred on a known propensity's mass.
            averaged = weights * rows
            for _, arm, _, kind in signed:
                if kind == "flat":
                    averaged = averaged * (treatment == arm)
            exact = tuple(
                replace(
                    _piece(
                        h,
                        weights[mask],
                        None if codes is None else codes[mask],
                        None if own is None else own[mask],
                        None
                        if codes is None
                        else _Averaged.over(
                            averaged, codes, n_clusters, natural_course if stem == "paf" else None
                        ),
                        span,
                        parts[arm][0][mask] if arm in parts else None,
                    ),
                    gradient=_gradient(stem, sign, means[arm], natural),
                    # The stratum scopes the identity: a post-fit contrast of one arm across
                    # two strata reads two row blocks.
                    key=f"{kind}:{arm:g}" if stratum is None else f"{kind}:{arm:g}@{stratum}",
                )
                for (mask, h), arm, sign, kind in signed
            )
            key = name if stratum is None else stratum_alias(name, stratum)
            out[key] = ArmCount(factor_count, label_count, row_factor_count, exact, weighted)
    return out


class _Averaged(NamedTuple):
    """The mass a residual part divides by: ``n`` over its total, and its shares by cluster.

    ``risk`` holds each cluster's part of the mean of the outcome under that mass, for the arm of an
    attributable fraction (:attr:`~cleverly.inference.cluster.ArmTotals.risk`).
    """

    scale: float
    shares: FloatArray
    risk: FloatArray | None = None

    @classmethod
    def over(
        cls,
        mass: FloatArray,
        cluster: IntArray,
        n_clusters: int,
        outcome: FloatArray | None = None,
    ) -> _Averaged:
        """The record of the ``(n,)`` ``mass``, with the mean of ``outcome`` where it is given."""
        total = np.bincount(cluster, weights=mass, minlength=n_clusters)
        whole = float(np.sum(total))
        if not whole > 0.0:
            return cls(math.nan, np.asarray(total, dtype=float))
        risk = None
        if outcome is not None:
            risk = np.bincount(cluster, weights=mass * outcome, minlength=n_clusters) / whole
        return cls(mass.size / whole, np.asarray(total / whole, dtype=float), risk)


def _weighted_parts(
    fit: InitialFit | None, cluster: Any
) -> Mapping[float, tuple[FloatArray, FloatArray]]:
    """The parts of a clustered :class:`WeightedOutcome`, empty for any other fit."""
    return fit.parts if cluster is not None and isinstance(fit, WeightedOutcome) else {}


def _piece(
    h: FloatArray,
    w: FloatArray,
    cluster: IntArray | None,
    residual: FloatArray | None,
    averaged: _Averaged | None = None,
    span: float = 1.0,
    part: FloatArray | None = None,
) -> ArmLeverage:
    """One block's pieces, its weight ``h`` split into ``w`` and the clever covariate.

    On a clustered fit ``cluster`` numbers the clusters of the fit, ``averaged`` is the mass the
    residual part divides by, and the piece keeps the block's leverage and its residual totals by
    cluster, on the scale of the estimate's curve before any fold weight. ``span`` is the width of
    the scale the residuals are on. ``part`` is the residual term of the curve per unit weight
    where the fit holds that and not a residual (:class:`WeightedOutcome`).
    """
    clever = np.divide(h, w, out=np.zeros_like(h), where=w > 0.0)
    piece = replace(arm_leverage(clever, w, cluster, residual), rows=_share(h))
    if cluster is None or averaged is None:
        return piece
    n_clusters = averaged.shares.size

    def shares(values: FloatArray) -> FloatArray:
        total = np.bincount(cluster, weights=values, minlength=n_clusters)
        whole = float(np.sum(total))
        return np.asarray(total / whole if whole > 0.0 else total, dtype=float)

    if part is not None:
        fitted = averaged.scale * span * w * part
    elif residual is not None:
        fitted = averaged.scale * span * h * residual
    else:
        fitted = np.full(h.size, math.nan)
    return replace(
        piece,
        clusters=ArmTotals(
            mass=shares(h * clever),
            share=shares(h * h),
            total=np.bincount(cluster, weights=fitted, minlength=n_clusters).astype(float),
            centring=averaged.shares,
            risk=averaged.risk,
        ),
    )


def _cluster_coding(cluster: Any) -> tuple[IntArray | None, int]:
    """Every row's cluster number in sorted label order, and the number of clusters."""
    if cluster is None:
        return None, 0
    labels, codes = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)
    return codes.reshape(-1), int(labels.size)


def _outcome_span(nuisance: NuisanceEstimates) -> float:
    """The width of the outcome scale the residuals of :func:`_residuals` are divided by."""
    scaler: OutcomeScaler | None = getattr(nuisance, "scaler", None)
    return 1.0 if scaler is None else float(scaler.range)


def _natural_course(
    nuisance: NuisanceEstimates, data: CausalData, targeted: InitialFit | None
) -> FloatArray | None:
    """The values whose weighted mean is the natural-course mean ``E[Y]``, ``None`` when unread.

    The outcome on a complete fit, and the prediction of the ``natural_course`` fluctuation on a
    fit with missing outcomes.
    """
    if targeted is not None:
        scaler: OutcomeScaler | None = getattr(nuisance, "scaler", None)
        if scaler is None:
            return None
        return np.asarray(scaler.unscale_levels(np.asarray(targeted.observed)), dtype=float)
    try:
        outcome = np.asarray(data.outcome, dtype=float)
    except (TypeError, ValueError, AttributeError):
        return None
    return outcome if bool(np.all(np.isfinite(outcome))) else None


def _residuals(
    nuisance: NuisanceEstimates, data: CausalData, targeted: InitialFit | None
) -> tuple[FloatArray | None, dict[float, FloatArray]]:
    """The targeted residuals on the ``[0, 1]`` scale and each arm's predictions on the outcome's.

    The residuals are ``nan`` where the outcome is missing; ``None`` where the outcome is not
    readable. The predictions are keyed by arm code.
    """
    fit = getattr(nuisance, "targeting_outcome", None) if targeted is None else targeted
    if fit is None:
        fit = getattr(nuisance, "outcome", None)
    scaler: OutcomeScaler | None = getattr(nuisance, "scaler", None)
    if fit is None or scaler is None:
        return None, {}
    try:
        outcome = np.asarray(data.outcome, dtype=float)
        observed = np.asarray(fit.observed, dtype=float)
        arms = {float(arm): np.asarray(values, dtype=float) for arm, values in fit.arms.items()}
    except (TypeError, ValueError, AttributeError):
        return None, {}
    if observed.shape != outcome.shape:
        return None, {}
    with np.errstate(invalid="ignore"):
        residual = np.asarray(scaler.scale(outcome), dtype=float) - observed
    predictions = {
        arm: np.asarray(scaler.unscale_levels(values), dtype=float)
        for arm, values in arms.items()
        if values.shape == outcome.shape
    }
    return residual, predictions


def _arm_mean(prediction: FloatArray | None, weights: FloatArray, rows: BoolArray) -> float:
    """The weighted mean of one arm's predictions over ``rows``, ``nan`` when unread."""
    if prediction is None:
        return math.nan
    w = weights[rows]
    total = float(np.sum(w))
    return float(np.sum(w * prediction[rows]) / total) if total > 0.0 else math.nan


def _base_mechanism(
    nuisance: NuisanceEstimates,
    config: Any,
    variance: VarianceMechanism | None,
) -> FloatArray:
    """The ``(n, K)`` propensity an arm weight divides by: the variance one, or the bounded fit."""
    if variance is not None:
        return np.asarray(variance.mean, dtype=float)
    return np.asarray(nuisance.bounded_propensity(config.g_bounds), dtype=float)


def composition_count(
    nuisance: NuisanceEstimates,
    data: CausalData,
    config: Any,
    *,
    variance: VarianceMechanism | None = None,
    divisor: FloatArray | None = None,
    rows: BoolArray | None = None,
    arms: Sequence[float] | None = None,
    one_block: bool = False,
    weights: FloatArray | None = None,
) -> float:
    """The smallest arm row count of a composition whose clever covariate divides by the arms.

    Each arm's count is :func:`~cleverly.inference.influence.arm_variance_share` of
    ``w / (g_a pi_a d_a)`` on the rows of arm ``a`` with an observed outcome (and in ``rows``),
    where ``pi_a`` is the bounded observation probability on a fit with missing outcomes and
    ``d_a`` the column ``a`` of ``divisor`` (such as ``P(Delta_A = 1 | W)`` or
    ``P(Z = z | A = a, W)``). The count of a policy, an incremental tilt, a working model and an
    effect modifier reads every arm (X151-F5 0.2.12 plan, section 2.1).

    The value of one deterministic regime, a learned rule's included, has the single clever
    covariate ``1{A = d(W)} w / (g pi d)``. With ``one_block`` the count is the share of that one
    weight over every row in ``rows``, as :func:`regime_counts` reads a known regime's followers.
    An arm the rule assigns to few rows then counts by the variance its rows carry. On a
    clustered fit the count is over clusters, which is never above the one over rows.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The draw's nuisance fits.
    data : CausalData
        The fitted data.
    config : EstimatorConfig
        The fit's configuration, which holds the bounds the targeting step applied.
    variance : VarianceMechanism or None, default=None
        The calibrated variance propensity the curves read; ``None`` reads the bounded fit.
    divisor : ndarray or None, default=None
        ``(n,)`` or ``(n, K)`` further probabilities the weight divides by.
    rows : ndarray or None, default=None
        ``(n,)`` mask of the rows the composition's clever covariate is nonzero on.
    arms : sequence of float or None, default=None
        The arm codes to read; ``None`` reads every arm.
    one_block : bool, default=False
        Whether the arms' rows carry one clever covariate, so their weights are one block. The
        default takes each arm's rows as a block and returns the smallest count.
    weights : ndarray or None, default=None
        ``(n,)`` weights ``w`` of the reported estimate; ``None`` reads the observation weights.
        A fold-evaluated estimate averages its folds equally, so a row's weight in it also
        divides by the weight mass of its fold (and stratum).

    Returns
    -------
    float
        The smallest count; ``inf`` when no arm is in scope, ``nan`` when the draw exposes no
        fitted arm mechanism (a Riesz representer, an unfitted propensity), which the label
        reads as "no count" and labels.
    """
    if nuisance.riesz is not None or isinstance(nuisance.propensity, UnfittedPropensity):
        return math.nan
    prop = nuisance.propensity
    codes = [arm for arm in data.arm_codes if arm in prop.arms]
    if arms is not None:
        codes = [arm for arm in codes if arm in set(arms)]
    mechanism = _base_mechanism(nuisance, config, variance)
    missing = nuisance.bounded_missingness(config.missingness_bound)
    treatment = np.asarray(data.treatment, dtype=float)
    weights = np.asarray(data.weights if weights is None else weights, dtype=float)
    observed = np.ones(data.n, dtype=bool) if missing is None else np.asarray(data.observed, bool)
    scope = observed if rows is None else observed & np.asarray(rows, dtype=bool)
    extra = None if divisor is None else np.asarray(divisor, dtype=float)
    blocks: list[FloatArray] = []
    masks: list[BoolArray] = []
    for arm in codes:
        j = prop.column_for(arm)
        mask = scope & (treatment == arm)
        if not mask.any():
            continue
        denominator = mechanism[mask, j]
        if missing is not None:
            denominator = denominator * np.asarray(missing, dtype=float)[mask, j]
        if extra is not None:
            denominator = denominator * (extra[mask] if extra.ndim == 1 else extra[mask, j])
        blocks.append(weights[mask] / denominator)
        masks.append(mask)
    if one_block and blocks:
        block = np.concatenate(blocks)
        if data.cluster is None:
            return _share(block)
        cluster = np.asarray(data.cluster)
        return _share(block, np.concatenate([cluster[m] for m in masks]))
    return min((_share(block) for block in blocks), default=math.inf)


def regime_counts(
    nuisance: NuisanceEstimates,
    data: CausalData,
    config: Any,
    *,
    variance: VarianceMechanism | None = None,
    targeted: InitialFit | Mapping[str, InitialFit] | None = None,
) -> tuple[dict[str, ArmCount], dict[str, float]] | None:
    """The counts of every regime mean and regime contrast of a deterministic regime fit.

    A deterministic regime's clever covariate is ``1{A = d(W)} / g(d(W) | W)``, an arm indicator
    over a propensity, so the arm-mean derivation applies on the rows that follow the regime
    (X151-F5 0.2.12 plan, section 2.1). ``ey_regime[r]`` reads one arm, the followers of ``r``,
    and ``ate_regime[r vs s]`` the two with gradients 1 and -1 when no row follows both. A
    contrast of regimes that share rows has no cross-term for its covarying residual parts, so
    it takes no count here and is returned in the second mapping, with its smallest row count,
    for the label. An estimate of a regime no row follows has nothing to correct, and is
    returned there at a count of 0.

    A stratum estimate divides by its stratum's rows, so on a fit with baseline strata each
    name is also returned under its stratum alias, read on those rows alone, as
    :func:`arm_counts` reads an arm estimate.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The draw's nuisance fits, with :attr:`~NuisanceEstimates.regimes`.
    data : CausalData
        The fitted data.
    config : EstimatorConfig
        The fit's configuration, which holds the bounds the targeting step applied.
    variance : VarianceMechanism or None, default=None
        The calibrated variance propensity the curves read; ``None`` reads the bounded fit.
    targeted : InitialFit, mapping of str to InitialFit, or None, default=None
        The draw's targeted outcome regression, from which the residual parts are read; of a
        mapping, its ``mean`` entry (the regime fit's first group).

    Returns
    -------
    tuple of (dict of str to ArmCount, dict of str to float), or None
        The corrected names' counts and the labelled names' smallest row counts; ``None`` when
        a regime is not deterministic or the draw exposes no mechanism.
    """
    regimes = nuisance.regimes
    if regimes is None or nuisance.riesz is not None:
        return None
    if isinstance(nuisance.propensity, UnfittedPropensity):
        return None
    values = np.asarray(regimes.values, dtype=float)
    if not np.all((values == 0.0) | (values == 1.0)):
        return None
    prop = nuisance.propensity
    mechanism = _base_mechanism(nuisance, config, variance)
    missing = nuisance.bounded_missingness(config.missingness_bound)
    treatment = np.asarray(data.treatment, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    observed = np.ones(data.n, dtype=bool) if missing is None else np.asarray(data.observed, bool)
    cluster = None if data.cluster is None else np.asarray(data.cluster)
    weighted = is_weighted(weights)
    if isinstance(targeted, Mapping):
        targeted = targeted.get("mean")
    residual, _ = _residuals(nuisance, data, targeted)
    parts = _weighted_parts(targeted, cluster)
    numbered, n_clusters = _cluster_coding(cluster)
    span = _outcome_span(nuisance)
    index = np.arange(data.n)
    arm = treatment.astype(int)
    columns = np.array([prop.column_for(float(code)) for code in data.arm_codes])
    g_observed = mechanism[index, columns[arm]]
    if missing is not None:
        g_observed = g_observed * np.asarray(missing, dtype=float)[index, columns[arm]]
    labels = regimes.labels

    def counts_of(
        blocks: Mapping[float, tuple[BoolArray, FloatArray]],
        stratum: str | None,
        codes: Sequence[float],
        signs: Sequence[float],
    ) -> ArmCount:
        label = min(_share(blocks[code][1]) for code in codes)
        factor = (
            label
            if cluster is None
            else min(_share(blocks[code][1], cluster[blocks[code][0]]) for code in codes)
        )
        averaged = (
            None
            if numbered is None
            else _Averaged.over(weights * scopes[stratum], numbered, n_clusters)
        )
        pieces = tuple(
            replace(
                _piece(
                    blocks[code][1],
                    weights[blocks[code][0]],
                    None if numbered is None else numbered[blocks[code][0]],
                    None if residual is None else residual[blocks[code][0]],
                    averaged,
                    span,
                    parts[code][0][blocks[code][0]] if code in parts else None,
                ),
                gradient=sign,
                # The stratum scopes the identity, as in arm_counts.
                key=f"regime:{labels[code]}"
                if stratum is None
                else f"regime:{labels[code]}@{stratum}",
            )
            for code, sign in zip(codes, signs, strict=True)
        )
        return ArmCount(factor, label, label, pieces, weighted)

    scopes = dict(estimate_scopes(data))
    corrected: dict[str, ArmCount] = {}
    labelled: dict[str, float] = {}
    for stratum, rows in estimate_scopes(data):
        blocks: dict[float, tuple[BoolArray, FloatArray]] = {}
        for code in regimes.codes:
            follows = rows & observed & (values[index, arm, int(code)] == 1.0)
            blocks[code] = (follows, weights[follows] / g_observed[follows])
        members: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
            f"ey_regime[{labels[code]}]": ((code,), (1.0,)) for code in regimes.codes
        }
        reference = regimes.reference
        members |= {
            f"ate_regime[{labels[code]} vs {labels[reference]}]": ((code, reference), (1.0, -1.0))
            for code in regimes.codes
            if code != reference
        }
        for marginal, (codes, signs) in members.items():
            name = marginal if stratum is None else stratum_alias(marginal, stratum)
            if not all(blocks[code][0].any() for code in codes):
                labelled[name] = 0.0
            elif len(codes) == 2 and np.any(blocks[codes[0]][0] & blocks[codes[1]][0]):
                labelled[name] = min(_share(blocks[code][1]) for code in codes)
            else:
                corrected[name] = counts_of(blocks, stratum, codes, signs)
    return corrected, labelled


def _sparse_support(
    estimate: ParameterEstimate,
    status: str,
    classification: Classification | None,
    note: str | None,
    counted: bool = True,
    completed: bool = False,
    shown: str | None = None,
) -> Support:
    """The support of an estimate under the sparse-arm label, with ``note`` appended.

    ``counted`` says whether the fit has a count of the arm's rows. Without one the label states
    :data:`~cleverly._inference_status.ARM_COUNT_UNAVAILABLE_REASON`, not a measured shortfall.
    ``shown`` replaces both where the arms hold enough rows and the coefficient does not.
    """
    if shown is None:
        shown = (
            STATUS_RECORDS[SPARSE_ARM_STATUS].shown_reason
            if counted
            else ARM_COUNT_UNAVAILABLE_REASON
        )
    assert shown is not None
    support = support_for(
        classification,
        status,
        estimate.stamped_df,
        estimand=estimate.name,
        completed_estimate=estimate if completed else None,
        shown_reasons={SPARSE_ARM_STATUS: shown},
    )
    if classification is None:
        return support
    record = STATUS_RECORDS[SPARSE_ARM_STATUS]
    assert record.reopened_by is not None
    reopened_by = record.reopened_by
    added = [] if status == SPARSE_ARM_STATUS else [shown]
    if note is not None:
        added.append(note)

    def noted(item: Support) -> Support:
        # The record before the target check is noted too, so a ratio built from it regains
        # no support.
        return replace(
            item,
            label="experimental",
            reason=" ".join([item.reason, *added]),
            evidence=tuple(dict.fromkeys([*item.evidence, reopened_by])),
            row_record=None if item.row_record is None else noted(item.row_record),
        )

    return noted(support)


def _labelled(
    estimate: ParameterEstimate,
    classification: Classification | None,
    note: str | None,
    *,
    counted: bool = True,
    completed: bool = False,
    shown: str | None = None,
) -> ParameterEstimate:
    """``estimate`` under the sparse-arm label, unless a withheld status already rules it."""
    status = precedent_status([estimate.inference, SPARSE_ARM_STATUS])
    if not supplies_inference(status):
        return estimate
    return replace(
        estimate,
        inference=status,
        support=_sparse_support(
            estimate, status, classification, note, counted, completed=completed, shown=shown
        ),
    )


def _clustered_record(
    estimates: Sequence[ParameterEstimate],
    per_draw: Sequence[ArmCount],
    reference: ClusterReference,
    total_variance: float,
) -> LeverageCorrection:
    """The correction of a clustered estimate, from each draw's own curve and arms.

    Each draw has its own arms, curve and centring, so it has its own multiplier and degrees of
    freedom (:func:`~cleverly.inference.influence.clustered_leverage`). The report takes the
    largest multiplier and the smallest degrees of freedom over the draws.
    """
    records = []
    for estimate, draw in zip(estimates, per_draw, strict=True):
        record = LeverageCorrection(
            draw.factor_count,
            draw.label_count,
            ARM_LEVERAGE_ALLOWANCE,
            exact=True,
            arms=draw.arms,
            row_factor_count=draw.row_factor_count,
        )
        records.append(
            clustered_leverage(
                estimate, record, reference.cluster, reference.centring(estimate.name)
            )
        )
    return replace(combined_leverage(records), total_variance=total_variance)


def _record(
    estimate: ParameterEstimate,
    per_draw: Sequence[ArmCount],
    draws: Sequence[ParameterEstimate] | None = None,
    reference: ClusterReference | None = None,
) -> tuple[LeverageCorrection, ArmCount]:
    """The correction of ``estimate`` at the counts of its draws, and the counts it read.

    The first-order record reads the smallest counts over the draws. The derived record reads
    the arms of the draw whose derived factor is largest, the smallest label count, and the
    smallest Satterthwaite count as its cap inside the scope. The label reads the smallest
    leverage count over the draws, also where a draw with a larger factor gives the arms. On a
    clustered fit the derived record is :func:`_clustered_record`, which reads each draw's
    estimate in ``draws``.
    """
    count = ArmCount(
        min(draw.factor_count for draw in per_draw),
        min(draw.label_count for draw in per_draw),
        min(draw.row_factor_count for draw in per_draw),
        (),
        any(draw.weighted for draw in per_draw),
    )
    if ARM_DF_CAP_SCOPE not in ARM_DF_CAP_SCOPES:
        raise ValueError(
            f"the df cap scope must be one of {ARM_DF_CAP_SCOPES}; got {ARM_DF_CAP_SCOPE!r}"
        )
    total = float(estimate.variance)
    if not ARM_LEVERAGE_EXACT or not all(draw.arms for draw in per_draw):
        record = LeverageCorrection(
            count.factor_count,
            count.label_count,
            ARM_LEVERAGE_ALLOWANCE,
            arms=per_draw[0].arms,
            row_factor_count=count.row_factor_count,
            total_variance=total,
        )
        return record, count
    if all(arm.clusters is not None for draw in per_draw for arm in draw.arms):
        if reference is None:
            raise ValueError("the correction of a clustered estimate needs reference=")
        own = [estimate] if draws is None else draws
        return _clustered_record(own, per_draw, reference, total), count
    in_scope = ARM_DF_CAP_SCOPE == "every" or count.weighted
    cap = min(min(arm.count for arm in draw.arms) for draw in per_draw) if in_scope else None
    best: LeverageCorrection | None = None
    for draw in per_draw:
        candidate = LeverageCorrection(
            count.factor_count,
            count.label_count,
            ARM_LEVERAGE_ALLOWANCE,
            exact=True,
            arms=draw.arms,
            cap_count=cap,
            row_factor_count=count.row_factor_count,
            total_variance=total,
            draw_leverage_count=min(
                arm.leverage_count for counted in per_draw for arm in counted.arms
            ),
        )
        if best is None or candidate.multiplier > best.multiplier:
            best = candidate
    assert best is not None
    return best, count


def with_arm_leverage(
    estimates: Mapping[str, ParameterEstimate],
    counts: Sequence[Mapping[str, ArmCount] | None],
    *,
    cross_fit: bool,
    classification: Classification | None,
    complete_design: bool = False,
    draws: Sequence[Mapping[str, ParameterEstimate] | None] | None = None,
    reference: ClusterReference | None = None,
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
    complete_design : bool, default False
        Whether the single fitted draw supplied its targeted arm regressions. Only a
        completed correction on that draw can license a derivative interval.
    draws : sequence of mapping, or None, default=None
        Each draw's own uncorrected report, whose curves a clustered correction reads. ``None``
        reads ``estimates`` as the report of the one draw.
    reference : ClusterReference or None, default=None
        The clusters and the centring mass of each estimate of a clustered fit.

    Returns
    -------
    dict of str to ParameterEstimate
        The report, with each arm estimate corrected at its draws' counts, and labelled where
        its label count is under the floor or, under the derived factor, where an arm's leverage
        is concentrated. Every other estimate is unchanged.
    """
    out = dict(estimates)
    from ..inference._readings import annotate, rows

    if any(draw is None for draw in counts):
        for name in _arm_names(estimates):
            out[name] = annotate(
                _labelled(estimates[name], classification, None, counted=False),
                notes=("few_rows not checked for the smaller arm.",),
            )
        return out
    if reference is not None and draws is None and len(counts) > 1:
        raise ValueError("a clustered correction after repeated splits needs draws=")
    for name, estimate in estimates.items():
        per_draw = [draw[name] for draw in counts if draw is not None and name in draw]
        if not per_draw:
            continue
        if not supplies_inference(estimate.inference):
            # The export still reports the arm count without a variance correction.
            if all(_readable(draw) for draw in per_draw):
                smallest = min(draw.label_count for draw in per_draw)
                out[name] = rows(estimate, smallest, estimand_floor(name, cross_fit), f"{name} arm")
            continue
        if not all(_readable(draw) for draw in per_draw):
            out[name] = annotate(estimate, notes=("few_rows not checked for the smaller arm.",))
            continue
        own = None
        if reference is not None and draws is not None:
            own = [
                report[name]
                for report, held in zip(draws, counts, strict=True)
                if held is not None and name in held and report is not None and name in report
            ]
            if len(own) != len(per_draw):
                raise ValueError(f"a draw with a count of {name!r} holds no estimate of it")
        record, count = _record(estimate, per_draw, own, reference)
        corrected = apply_leverage(estimate, record)
        # Observe completion here. A provisional draw or a skipped correction cannot
        # qualify just because the sparse-arm label is absent.
        completed = (
            complete_design
            and classification is not None
            and classification.row is not None
            and classification.row.derivative_target is not None
            and len(counts) == len(per_draw) == 1
            and corrected.leverage is record
            and corrected.name == name
        )
        floor = estimand_floor(name, cross_fit)
        if count.label_count < floor:
            held, needed = distinct_texts(count.label_count, floor, spec=".0f")
            note = (
                f"The inverse-propensity weight of an arm it reads sits on about "
                f"{held} effective rows (floor {needed})."
            )
            corrected = _labelled(corrected, classification, note, completed=completed)
        elif record.exact and record.leverage_count < ARM_LEVERAGE_COUNT_FLOOR:
            held, needed = distinct_texts(
                record.leverage_count, ARM_LEVERAGE_COUNT_FLOOR, spec=".2f"
            )
            note = CONCENTRATED_LEVERAGE_NOTE.format(count=held, floor=f"{float(needed):g}")
            corrected = _labelled(corrected, classification, note, completed=completed)
        elif completed:
            corrected = replace(
                corrected,
                support=support_for(
                    classification,
                    corrected.inference,
                    corrected.reference_df,
                    estimand=name,
                    completed_estimate=corrected,
                ),
            )
        corrected = rows(corrected, count.label_count, floor, f"{name} arm")
        if record.exact and record.leverage_count < ARM_LEVERAGE_COUNT_FLOOR:
            corrected = rows(
                corrected, record.leverage_count, ARM_LEVERAGE_COUNT_FLOOR, f"{name} leverage"
            )
        out[name] = corrected
    from ..inference._readings import refresh_inputs

    return refresh_inputs(out)


def _readable(count: ArmCount) -> bool:
    """Whether both counts of an estimand of one draw are finite."""
    return math.isfinite(count.factor_count) and math.isfinite(count.label_count)


def with_draw_leverage(
    estimates: Mapping[str, ParameterEstimate],
    counts: Mapping[str, ArmCount],
    reference: ClusterReference | None = None,
) -> dict[str, ParameterEstimate]:
    """One draw's own estimates under the correction at that draw's counts, without the label.

    A repeated fit corrects its median report, so its stored draws carry no record. An estimate
    derived in each draw reads its arms off the records this gives, and is then taken back to its
    uncorrected variance (:func:`~cleverly.inference.influence.without_leverage`) before the
    median.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        One draw's estimates.
    counts : mapping of str to ArmCount
        The draw's counts (:func:`arm_counts`, or the corrected ones of :func:`regime_counts`).
    reference : ClusterReference or None, default=None
        The clusters and the centring mass of each estimate of a clustered fit.

    Returns
    -------
    dict of str to ParameterEstimate
        The estimates, each with a count corrected at it.
    """
    from ..inference._readings import refresh_inputs

    return refresh_inputs(
        {
            name: apply_leverage(estimate, _record(estimate, [counts[name]], None, reference)[0])
            if name in counts
            and _readable(counts[name])
            and supplies_inference(estimate.inference)
            and estimate.leverage is None
            else estimate
            for name, estimate in estimates.items()
        }
    )


def uncorrected_arm_note(
    count: float, floor: float, what: str, *, corrected: bool = False
) -> str | None:
    """Why a composition of ``count`` takes the sparse-arm label, or ``None`` at the floor or above.

    Parameters
    ----------
    count : float
        The smallest count, ``nan`` when none can be read.
    floor : float
        The floor it is read against.
    what : str
        What the count counts.
    corrected : bool, default False
        Whether the estimate carries the leverage correction of a projection's coefficients
        (:mod:`cleverly.inference._projection_leverage`), so its interval is widened.

    Returns
    -------
    str or None
        The reason text, or ``None`` when the estimate takes no label.
    """
    opening = "" if corrected else f"{UNCORRECTED_ARM_REASON} "
    if math.isnan(count):
        return f"{opening}No count of {what} can be read."
    if count < floor:
        held, needed = distinct_texts(count, floor, spec=".0f")
        return f"{opening}The smallest count of {what} is about {held} (floor {needed})."
    return None


def with_sparse_note(
    estimate: ParameterEstimate, note: str, *, counted: bool = True
) -> ParameterEstimate:
    """``estimate`` under the sparse-arm label, its support built on the one it carries.

    The replay of a longitudinal fit reads it: the result keeps each estimate's support and not
    the classification that :func:`label_sparse_arms` reads.

    Parameters
    ----------
    estimate : ParameterEstimate
        The estimate, with its support before the label.
    note : str
        The reason of :func:`uncorrected_arm_note`.
    counted : bool
        Whether a count was read. Without one the reason is
        :data:`~cleverly._inference_status.ARM_COUNT_UNAVAILABLE_REASON`, not a shortfall.

    Returns
    -------
    ParameterEstimate
        The labelled estimate, or ``estimate`` when its status withholds the interval.
    """
    status = precedent_status([estimate.inference, SPARSE_ARM_STATUS])
    if not supplies_inference(status):
        return estimate
    support = estimate.support._ordinary
    if support != UNCLASSIFIED:
        support = _noted(support, note, counted)
    return replace(estimate, inference=status, support=support)


@under_width
def _noted(support: Support, note: str, counted: bool) -> Support:
    """``support`` made experimental by ``note``, and its record before the target check too."""
    record = STATUS_RECORDS[SPARSE_ARM_STATUS]
    assert record.shown_reason is not None and record.reopened_by is not None
    shown = record.shown_reason if counted else ARM_COUNT_UNAVAILABLE_REASON
    kept = support.label == "experimental"
    return replace(
        support,
        label="experimental",
        reason=" ".join(
            [support.reason, shown, note]
            if kept
            else [shown, note, *support_conditions(support.reason)]
        ),
        evidence=tuple(dict.fromkeys([*(support.evidence if kept else ()), record.reopened_by])),
        row_record=None
        if support.row_record is None
        else _noted(support.row_record, note, counted),
    )


def label_sparse_arms(
    estimates: Mapping[str, ParameterEstimate],
    names: Iterable[str],
    count: float,
    floor: float,
    classification: Classification | None,
    *,
    what: str,
) -> dict[str, ParameterEstimate]:
    """Label ``names`` of a report whose arm count is under ``floor``, or that few rows decide.

    The rule for a composition whose clever covariate is not an arm indicator over a propensity
    (X151-F5 0.2.12 plan, section 2.1): the arm-mean derivation does not apply, so its estimates
    take no factor; they take :data:`~cleverly._inference_status.SPARSE_ARM_STATUS` where the
    smallest count among the arms its clever covariate divides by, or the count of all rows that
    follow a rule for the value of one rule, is under the floor, and a well-supported fit is
    unchanged. A coefficient of a projection or a working model carries a correction of its own,
    and takes the label too when the rows that decide it are under the floor of
    :attr:`~cleverly.inference._projection_leverage.DecidingDesign.row_floor`.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report.
    names : iterable of str
        The estimates the count covers.
    count : float
        The smallest count. ``nan`` when the composition exposes no count (no fitted arm
        mechanism, or a history whose count is undefined), which is labelled: the correction's
        support cannot be read. ``inf`` when no arm is in the composition's
        scope, which is not.
    floor : float
        The floor it is read against.
    classification : Classification or None
        The fit's classification, which the support of a labelled estimate reads.
    what : str
        What the count counts, for the reason text.

    Returns
    -------
    dict of str to ParameterEstimate
        The report, labelled where the count is under the floor.
    """
    out = dict(estimates)
    for name in names:
        if name not in out:
            continue
        parts = out[name].deciding
        from ..inference._readings import rows as read_rows

        out[name] = read_rows(
            out[name],
            count,
            floor,
            what.replace(
                "an arm its clever covariate divides by, weighted by w / g", "the smaller arm"
            )
            .replace(
                "rows that follow a treatment history it reads, weighted by w / prod g",
                "the followers of the plan",
            )
            .replace(
                "rows with a recorded treatment in an arm, weighted by w / (g P(Delta_A = 1))",
                "the smaller arm among rows with a recorded treatment",
            )
            .replace(
                "rows in an arm at the intermediate level, weighted by w / (g P(Z = z))",
                "the smaller arm at that intermediate level",
            )
            .replace(
                "rows that follow a regime it reads, weighted by w / g", "the followers of the plan"
            ),
        )
        arm = uncorrected_arm_note(count, floor, what, corrected=bool(parts))
        if not supplies_inference(out[name].inference):
            before = out[name].design_status
            if before is not None and arm is not None:
                # A contrast that more units decide reads the arms of the fit too.
                before = precedent_status([before, SPARSE_ARM_STATUS])
                out[name] = replace(out[name], design_status=before)
            continue
        rows = sparse_rows_note(parts)
        if arm is None and rows is None:
            continue
        out[name] = _labelled(
            out[name],
            classification,
            None if arm is None else " ".join(filter(None, (arm, rows))),
            counted=not math.isnan(count),
            shown=rows if arm is None else None,
        )
    return out


def label_sparse_rows(
    estimates: Mapping[str, ParameterEstimate], classification: Classification | None = None
) -> dict[str, ParameterEstimate]:
    """Label the projection coefficients of a report that few rows decide.

    The rule for a fit that reports no arm count: :func:`label_sparse_arms` without one.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report.
    classification : Classification or None, default None
        The fit's classification.  Without one a labelled estimate keeps the support it carries,
        made experimental.

    Returns
    -------
    dict of str to ParameterEstimate
        The report, labelled where the rows are under the floor.
    """
    out = dict(estimates)
    for name, estimate in estimates.items():
        rows = sparse_rows_note(estimate.deciding)
        status = precedent_status([estimate.inference, SPARSE_ARM_STATUS])
        if rows is None or not supplies_inference(status):
            continue
        support = (
            experimental_for(estimate.support._ordinary, rows)
            if classification is None
            else _sparse_support(estimate, status, classification, None, shown=rows)
        )
        out[name] = replace(estimate, inference=status, support=support)
    return out


def _arm_names(estimates: Mapping[str, ParameterEstimate]) -> set[str]:
    """The names of a report's built-in arm estimands, read off their stems."""
    stems = {"ey", "ey1", "ey0", "att", "atc", *_DIFFERENCE_STEMS, *_REFERENCE_STEMS}
    return {name for name in estimates if name.split("[", 1)[0] in stems}
