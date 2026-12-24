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
weighted fluctuation, a contrast combines its arms' factors by their residual shares, an arm whose
leverage is concentrated is labelled and held at the count floor, and the degrees of freedom are
capped at the Satterthwaite count inside :data:`~cleverly._inference_status.ARM_DF_CAP_SCOPE`. On
a clustered fit whose treatment varies within a cluster each arm adds
:func:`cluster_arm_allowance` in the shape :data:`~cleverly._inference_status.CLUSTER_ARM_SHAPE`.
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
    CLUSTER_ARM_ALLOWANCE,
    CLUSTER_ARM_SHAPE,
    CLUSTER_ARM_SHAPES,
    DRTMLE_SPARSE_REASON,
    DRTMLE_UNAVAILABLE_REASON,
    SPARSE_ARM_STATUS,
    STATUS_RECORDS,
    precedent_status,
    supplies_inference,
)
from .._support import (
    UNCLASSIFIED,
    Classification,
    Support,
    support_conditions,
    support_for,
    under_width,
)
from .._typing import BoolArray, FloatArray
from ..data.causal_data import CausalData
from ..fluctuation.iterative import InitialFit
from ..inference.influence import (
    ARM_LEVERAGE_COUNT_FLOOR,
    ArmLeverage,
    LeverageCorrection,
    ParameterEstimate,
    apply_leverage,
    arm_leverage,
)
from ..inference.influence import arm_variance_share as _share
from ..targets.base import arm_alias, parameter_name, stratum_alias
from ..utils.bounds import OutcomeScaler
from ..utils.text import distinct_texts
from ._nuisance import NuisanceEstimates, UnfittedPropensity
from ._propensity_calibration import VarianceMechanism

__all__ = [
    "CONCENTRATED_LEVERAGE_NOTE",
    "UNCORRECTED_ARM_REASON",
    "ArmCount",
    "arm_counts",
    "cluster_arm_allowance",
    "composition_count",
    "estimand_floor",
    "is_weighted",
    "label_sparse_arms",
    "regime_counts",
    "sparse_arm_floor",
    "uncorrected_arm_note",
    "with_arm_leverage",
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
    "count by leverage {count}, floor {floor}), so its variance has under one degree of freedom."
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
    varies_within_clusters : bool
        Whether the fit is clustered and its treatment varies within a cluster of two or more
        rows.
    arms : tuple of ArmLeverage, default=()
        The leverage pieces of each arm the derived factor reads, with its gradient
        (:func:`~cleverly.inference.influence.arm_leverage`).
    weighted : bool, default=False
        Whether the fit's observation weights are not all equal (:func:`is_weighted`).
    """

    factor_count: float
    label_count: float
    row_factor_count: float
    varies_within_clusters: bool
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


def cluster_arm_allowance(
    count: ArmCount,
    coefficient: float | None = None,
    shape: str | None = None,
    *,
    factor_count: float | None = None,
    reference_df: float | None = None,
) -> float:
    """The clustered arm term the factor of the leverage correction adds over the count.

    The cluster-summed variance's Satterthwaite degrees of freedom are the cluster-level count
    ``c`` rather than the row count, so the interval misses part of the Student t term
    ``kappa / c``. ``"bracket"`` adds ``kappa`` whatever the reference. ``"transfer"``
    adds ``kappa (1 - c / c_lab)``, the term moved from ``t(c_lab - 1)``. ``"reference"``
    adds ``kappa (1 - c / (df_ref + 1))``, the term the shipped reference ``t(df_ref)`` does not
    carry, with ``df_ref`` the smaller of ``reference_df`` (the few-cluster reference) and
    ``c_lab - 1``. The term is 0 unless the treatment varies within a cluster: where it is
    assigned by cluster the cluster rule already reads it.

    Parameters
    ----------
    count : ArmCount
        The estimand's counts.
    coefficient : float or None, default=None
        ``kappa``; ``None`` reads :data:`~cleverly._inference_status.CLUSTER_ARM_ALLOWANCE`.
    shape : str or None, default=None
        One of :data:`~cleverly._inference_status.CLUSTER_ARM_SHAPES`; ``None`` reads
        :data:`~cleverly._inference_status.CLUSTER_ARM_SHAPE`.
    factor_count : float or None, default=None
        The count ``c`` the term reads, one arm's Satterthwaite count under the derived factor;
        ``None`` reads ``count.factor_count``.
    reference_df : float or None, default=None
        The degrees of freedom of the reference the estimate reads before the leverage cap, the
        few-cluster rule's; ``None`` where it sets none.

    Returns
    -------
    float
        The term, never negative.

    Raises
    ------
    ValueError
        When ``shape`` is not a known shape.
    """
    kappa = CLUSTER_ARM_ALLOWANCE if coefficient is None else coefficient
    form = CLUSTER_ARM_SHAPE if shape is None else shape
    if form not in CLUSTER_ARM_SHAPES:
        raise ValueError(
            f"the clustered arm shape must be one of {CLUSTER_ARM_SHAPES}; got {form!r}"
        )
    if kappa == 0.0 or not count.varies_within_clusters:
        return 0.0
    if form == "bracket":
        return kappa
    c = count.factor_count if factor_count is None else factor_count
    rows = count.label_count
    if form == "reference":
        rows = min(rows, math.inf if reference_df is None else float(reference_df) + 1.0)
    if not (rows > 0.0 and math.isfinite(rows)):
        return 0.0
    return kappa * max(1.0 - c / rows, 0.0)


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


def _gradient(stem: str, sign: float, mean: float) -> float:
    """The delta-method gradient of a ``stem`` estimand in one arm's mean, on its interval scale.

    1 or -1 on the difference scale (an arm mean, a difference, an ATT or ATC, and the one arm a
    population attributable risk or fraction reads); ``1 / mu`` on the log risk-ratio scale and
    ``1 / (mu (1 - mu))`` on the log odds-ratio scale, signed. ``nan`` where the arm's mean is
    not read or the gradient is not finite, which hands the share to the larger factor.
    """
    if stem == "rr":
        value = 1.0 / mean if mean != 0.0 else math.nan
    elif stem == "or":
        value = 1.0 / (mean * (1.0 - mean)) if 0.0 < mean < 1.0 else math.nan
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
        to the ``mean`` group's where its own is absent. The arm means read the ``mean`` group.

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
    varies = cluster is not None and _varies_within_clusters(
        np.asarray(data.treatment, dtype=float), cluster
    )
    weights = np.asarray(data.weights, dtype=float)
    weighted = is_weighted(weights)
    fits: Mapping[str, InitialFit | None] = (
        dict(targeted) if isinstance(targeted, Mapping) else {"mean": targeted}
    )
    mean_fit = fits.get("mean")
    residual, predictions = _residuals(nuisance, data, mean_fit)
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
        for name, ((factor_members, label_members, signed), stem) in blocks.items():
            label_count = min(_share(h) for _, h in label_members)
            row_factor_count = min(_share(h) for _, h in factor_members)
            factor_count = (
                row_factor_count
                if cluster is None
                else min(_share(h, cluster[mask]) for mask, h in factor_members)
            )
            own = group_residual.get(stem, residual) if stem in ("att", "atc") else residual
            exact = tuple(
                replace(
                    _piece(
                        h,
                        weights[mask],
                        None if cluster is None else cluster[mask],
                        None if own is None else own[mask],
                    ),
                    gradient=_gradient(stem, sign, means[arm]),
                    # The stratum scopes the identity: a post-fit contrast of one arm across
                    # two strata reads two row blocks.
                    key=f"{kind}:{arm:g}" if stratum is None else f"{kind}:{arm:g}@{stratum}",
                )
                for (mask, h), arm, sign, kind in signed
            )
            key = name if stratum is None else stratum_alias(name, stratum)
            out[key] = ArmCount(
                factor_count, label_count, row_factor_count, varies, exact, weighted
            )
    return out


def _piece(h: FloatArray, w: FloatArray, cluster: Any, residual: FloatArray | None) -> ArmLeverage:
    """One block's pieces, its weight ``h`` split into ``w`` and the clever covariate."""
    clever = np.divide(h, w, out=np.zeros_like(h), where=w > 0.0)
    return replace(arm_leverage(clever, w, cluster, residual), rows=_share(h))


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
) -> float:
    """The smallest arm row count of a composition whose clever covariate divides by the arms.

    Each arm's count is :func:`~cleverly.inference.influence.arm_variance_share` of
    ``w / (g_a pi_a d_a)`` on the rows of arm ``a`` with an observed outcome (and in ``rows``),
    where ``pi_a`` is the bounded observation probability on a fit with missing outcomes and
    ``d_a`` the column ``a`` of ``divisor`` (such as ``P(Delta_A = 1 | W)`` or
    ``P(Z = z | A = a, W)``). The count of a policy, an incremental tilt, a working model and an
    effect modifier reads every arm (X151-F5 0.2.12 plan, section 2.1).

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
    weights = np.asarray(data.weights, dtype=float)
    observed = np.ones(data.n, dtype=bool) if missing is None else np.asarray(data.observed, bool)
    scope = observed if rows is None else observed & np.asarray(rows, dtype=bool)
    extra = None if divisor is None else np.asarray(divisor, dtype=float)
    smallest = math.inf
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
        smallest = min(smallest, _share(weights[mask] / denominator))
    return smallest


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
    varies = cluster is not None and _varies_within_clusters(treatment, cluster)
    weighted = is_weighted(weights)
    if isinstance(targeted, Mapping):
        targeted = targeted.get("mean")
    residual, _ = _residuals(nuisance, data, targeted)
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
        pieces = tuple(
            replace(
                _piece(
                    blocks[code][1],
                    weights[blocks[code][0]],
                    None if cluster is None else cluster[blocks[code][0]],
                    None if residual is None else residual[blocks[code][0]],
                ),
                gradient=sign,
                # The stratum scopes the identity, as in arm_counts.
                key=f"regime:{labels[code]}"
                if stratum is None
                else f"regime:{labels[code]}@{stratum}",
            )
            for code, sign in zip(codes, signs, strict=True)
        )
        return ArmCount(factor, label, label, varies, pieces, weighted)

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
        members |= {
            f"ate_regime[{labels[code]} vs {labels[other]}]": ((code, other), (1.0, -1.0))
            for code in regimes.codes
            for other in regimes.codes
            if code != other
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


_DR_SENSITIVITY = 0.07
# Each draw gives one vector per arm and source, or the unavailable input's name.
_DRVector = FloatArray | str
_DRDraw = tuple[Mapping[float, _DRVector], Mapping[float, _DRVector]]


def _dr_concentration(values: FloatArray) -> tuple[float, float] | str:
    """Squared-weight count and squared excess sensitivity, or why they are unavailable."""
    if not values.size:
        return "no observed rows"
    if not np.isfinite(values).all():
        return "nonfinite values"
    largest = float(np.max(np.abs(values)))
    if largest == 0:
        return "all values are zero"
    count = _share(values / largest)
    return count, max(0.0, 1.0 / count - 1.0 / values.size)


class _DRWarning(NamedTuple):
    severity: float
    reason: str
    detail: str


def _dr_warning(
    draws: Sequence[_DRDraw], arm: float, mask: BoolArray, floor: float, *, label: Any
) -> _DRWarning | None:
    """Largest relative threshold violation, with ties in draw and then source order."""
    worst = None
    m = int(mask.sum())
    for index, draw in enumerate(draws, start=1):
        for source, by_arm in zip(
            ("corrected outcome coefficient", "calibrated inverse propensity"), draw, strict=True
        ):
            prefix = f"DR-TMLE support check for arm {label} on draw {index} ({source}, m={m})"
            values = by_arm.get(arm, "missing arm column")
            check = values if isinstance(values, str) else _dr_concentration(values[mask])
            if isinstance(check, str):
                return _DRWarning(
                    math.inf, DRTMLE_UNAVAILABLE_REASON, f"{prefix} unavailable ({check})."
                )
            count, squared = check
            if count >= floor and squared <= _DR_SENSITIVITY**2:
                continue
            sensitivity = math.sqrt(squared)
            severity = max(floor / count, sensitivity / _DR_SENSITIVITY)
            if worst is None or severity > worst.severity:
                held, needed = distinct_texts(count, floor, spec=".4g")
                observed, limit = distinct_texts(sensitivity, _DR_SENSITIVITY, spec=".4g")
                worst = _DRWarning(
                    severity,
                    DRTMLE_SPARSE_REASON,
                    f"{prefix} found an effective count of {held} (floor {needed}) "
                    f"and sensitivity {observed} (threshold {limit}).",
                )
    return worst


def _with_dr_support(
    estimates: dict[str, ParameterEstimate],
    data: CausalData,
    reference: float,
    draws: Sequence[_DRDraw],
    cross_fit: bool,
    classification: Classification | None,
) -> dict[str, ParameterEstimate]:
    """Attach one warning per affected target, after the raw leverage correction."""
    out = dict(estimates)
    column = {arm: j for j, arm in enumerate(data.arm_codes)}
    # Only membership and masks are needed here. Unit denominators avoid importing
    # either diagnostic vector into the leverage calculation.
    ones = np.ones((data.n, len(column)))
    for stratum, rows in estimate_scopes(data):
        blocks = _estimand_blocks(data, ones, ones, None, column, reference, rows)
        checks: dict[tuple[float, float], _DRWarning | None] = {}
        for name, ((_, _, signed), stem) in blocks.items():
            key = name if stratum is None else stratum_alias(name, stratum)
            if key not in estimates or stem not in ("ey", *_DIFFERENCE_STEMS):
                continue
            floor = estimand_floor(key, cross_fit)
            worst = None
            for (mask, _), arm, _, _ in signed:
                if (arm, floor) not in checks:
                    checks[arm, floor] = _dr_warning(
                        draws, arm, mask, floor, label=data.arm_label(arm)
                    )
                check = checks[arm, floor]
                # Ties across arms follow the estimand's signed membership order.
                if check is not None and (worst is None or check.severity > worst.severity):
                    worst = check
            if worst is not None:
                out[key] = _labelled(
                    estimates[key], classification, worst.detail, reason=worst.reason
                )
    return out


def _sparse_support(
    estimate: ParameterEstimate,
    status: str,
    classification: Classification | None,
    note: str | None,
    counted: bool = True,
    completed: bool = False,
    reason: str | None = None,
) -> Support:
    """The support of an estimate under the sparse-arm label, with ``note`` appended.

    ``counted`` says whether the fit has a count of the arm's rows. Without one the label states
    :data:`~cleverly._inference_status.ARM_COUNT_UNAVAILABLE_REASON`, not a measured shortfall.
    """
    shown = reason or (
        STATUS_RECORDS[SPARSE_ARM_STATUS].shown_reason if counted else ARM_COUNT_UNAVAILABLE_REASON
    )
    assert shown is not None
    # A previous sparse decision already has the correct classification, target
    # qualification and precedence. Keep it intact when adding another warning.
    previous = estimate.support
    if previous._sparse_notes or ARM_COUNT_UNAVAILABLE_REASON in previous.reason:
        support = previous
    else:
        support = support_for(
            classification,
            status,
            estimate.reference_df,
            estimand=estimate.name,
            completed_estimate=estimate if completed else None,
            shown_reasons={SPARSE_ARM_STATUS: shown},
        )
    record = STATUS_RECORDS[SPARSE_ARM_STATUS]
    assert record.reopened_by is not None
    reopened_by = record.reopened_by

    def noted(item: Support) -> Support:
        # The record before the target check is noted too, so a ratio built from it regains
        # no support.
        added = [shown] if shown not in item.reason else []
        notes = item._sparse_notes
        if note is not None and note not in notes:
            notes = (*notes, note)
            if note not in item.reason:
                added.append(note)
        return replace(
            item,
            _sparse_notes=notes,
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
    reason: str | None = None,
) -> ParameterEstimate:
    """``estimate`` under the sparse-arm label, unless a withheld status already rules it."""
    status = precedent_status([estimate.inference, SPARSE_ARM_STATUS])
    if not supplies_inference(status):
        return estimate
    return replace(
        estimate,
        inference=status,
        support=_sparse_support(
            estimate, status, classification, note, counted, completed=completed, reason=reason
        ),
    )


def _record(
    estimate: ParameterEstimate, per_draw: Sequence[ArmCount]
) -> tuple[LeverageCorrection, ArmCount]:
    """The correction of ``estimate`` at the counts of its draws, and the counts it read.

    The first-order record reads the smallest counts over the draws. The derived record reads
    the arms of the draw whose derived factor is largest, the smallest label count, and the
    smallest Satterthwaite count as its cap inside the scope.
    """
    count = ArmCount(
        min(draw.factor_count for draw in per_draw),
        min(draw.label_count for draw in per_draw),
        min(draw.row_factor_count for draw in per_draw),
        any(draw.varies_within_clusters for draw in per_draw),
        (),
        any(draw.weighted for draw in per_draw),
    )
    if ARM_DF_CAP_SCOPE not in ARM_DF_CAP_SCOPES:
        raise ValueError(
            f"the df cap scope must be one of {ARM_DF_CAP_SCOPES}; got {ARM_DF_CAP_SCOPE!r}"
        )
    reference_df = None if estimate.reference_df is None else float(estimate.reference_df)
    total = float(estimate.variance)
    if not ARM_LEVERAGE_EXACT or not all(draw.arms for draw in per_draw):
        allowance = ARM_LEVERAGE_ALLOWANCE + cluster_arm_allowance(count, reference_df=reference_df)
        record = LeverageCorrection(
            count.factor_count,
            count.label_count,
            allowance,
            arms=per_draw[0].arms,
            row_factor_count=count.row_factor_count,
            total_variance=total,
        )
        return record, count
    in_scope = ARM_DF_CAP_SCOPE == "every" or count.weighted
    cap = min(min(arm.count for arm in draw.arms) for draw in per_draw) if in_scope else None
    best: LeverageCorrection | None = None
    for draw in per_draw:
        arms = tuple(
            replace(
                arm,
                cluster_term=cluster_arm_allowance(
                    count,
                    shape="reference" if in_scope else None,
                    factor_count=arm.count,
                    reference_df=(
                        reference_df
                        if cap is None
                        else min(math.inf if reference_df is None else reference_df, cap - 1.0)
                    ),
                ),
            )
            for arm in draw.arms
        )
        candidate = LeverageCorrection(
            count.factor_count,
            count.label_count,
            ARM_LEVERAGE_ALLOWANCE,
            exact=True,
            arms=arms,
            cap_count=cap,
            row_factor_count=count.row_factor_count,
            total_variance=total,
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

    Returns
    -------
    dict of str to ParameterEstimate
        The report, with each arm estimate corrected at its draws' counts, and labelled where
        its label count is under the floor or, under the derived factor, where an arm's leverage
        is concentrated. Every other estimate is unchanged.
    """
    out = dict(estimates)
    if any(draw is None for draw in counts):
        for name in _arm_names(estimates):
            out[name] = _labelled(estimates[name], classification, None, counted=False)
        return out
    for name, estimate in estimates.items():
        per_draw = [draw[name] for draw in counts if draw is not None and name in draw]
        if not per_draw or not supplies_inference(estimate.inference):
            continue
        if not all(
            math.isfinite(draw.factor_count) and math.isfinite(draw.label_count)
            for draw in per_draw
        ):
            continue
        record, count = _record(estimate, per_draw)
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
        elif record.concentrated:
            # 1 / (2A - B), the count at unit weights: under 2 exactly where 1 - 2A + B < 1/2.
            smallest = min(
                1.0 / max(2.0 * arm.leverage - arm.leverage_square, 1e-300) for arm in record.arms
            )
            held, needed = distinct_texts(smallest, ARM_LEVERAGE_COUNT_FLOOR, spec=".2f")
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
        out[name] = corrected
    return out


def uncorrected_arm_note(count: float, floor: float, what: str) -> str | None:
    """Why a composition of ``count`` takes the sparse-arm label, or ``None`` at the floor or above.

    Parameters
    ----------
    count : float
        The smallest count, ``nan`` when none can be read.
    floor : float
        The floor it is read against.
    what : str
        What the count counts.

    Returns
    -------
    str or None
        The reason text, or ``None`` when the estimate takes no label.
    """
    if math.isnan(count):
        return f"{UNCORRECTED_ARM_REASON} No count of {what} can be read."
    if count < floor:
        held, needed = distinct_texts(count, floor, spec=".0f")
        return (
            f"{UNCORRECTED_ARM_REASON} The smallest count of {what} is about {held} "
            f"(floor {needed})."
        )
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
    support = estimate.support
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
    """Label ``names`` of a report whose arm count is under ``floor``, without a correction.

    The rule for a composition whose clever covariate is not an arm indicator over a propensity
    (X151-F5 0.2.12 plan, section 2.1): the arm-mean derivation does not apply, so its estimates
    take no factor; they take :data:`~cleverly._inference_status.SPARSE_ARM_STATUS` where the
    smallest count among the arms its clever covariate divides by is under the floor, and a
    well-supported fit is unchanged.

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
    note = uncorrected_arm_note(count, floor, what)
    if note is None:
        return out
    for name in names:
        if name in out and supplies_inference(out[name].inference):
            out[name] = _labelled(out[name], classification, note, counted=not math.isnan(count))
    return out


def _arm_names(estimates: Mapping[str, ParameterEstimate]) -> set[str]:
    """The names of a report's built-in arm estimands, read off their stems."""
    stems = {"ey", "ey1", "ey0", "att", "atc", *_DIFFERENCE_STEMS, *_REFERENCE_STEMS}
    return {name for name in estimates if name.split("[", 1)[0] in stems}
