"""The calibrated variance propensity of a point-treatment TMLE (X151-F18).

A TMLE's point estimate self-normalizes where the treated rows are few: it reads the shape of the
fitted propensity there but not its level. Its plug-in influence curve reads the level, so a
fitted propensity biased upward in a sparse region (a penalty, or the auto bound's clip) makes the
standard error too short. This module builds the propensity the influence curve and the arm
counts read in its place. Targeting, and so every point estimate, keeps the raw, bounded fit.

The construction has two parts.

1. **Level sets.** For each arm ``a``, an isotonic regression of ``1(A = a)`` on the raw fitted
   ``g_a`` (weighted pool-adjacent-violators, with the sampling weights as case weights) under the
   level-set invariant: every level set holds at least ``k_min`` rows of arm ``a`` with positive
   weight (distinct clusters on a clustered fit). Adjacent blocks pool on a violation **or on equal
   values**, and a deficient block merges into the neighbour whose merge raises the weighted
   squared error least (:func:`calibrate`). Each level set's value is its weighted arm frequency,
   so the calibrated weights balance on every level set.
2. **Shape.** On each level set ``L`` of arm ``a``, a row takes
   ``g~_a * sum_{A=a in L}(w / g~_a) / sum_L w``, where ``g~`` is the bounded fit targeting reads
   (:func:`level_rescaled`). Its inverse sums to ``sum_L w`` over the level set's arm-``a`` rows,
   as the isotonic weight does, while the ratios between rows stay ``g~``'s.

An ATT or ATC weight is calibrated on the pair of arms it compares (:func:`pair_odds`): on the rows
of ``a`` and the reference ``r``, the share ``g_r / (g_a + g_r)`` of the arm whose rows carry the
weight, counted on that arm. The plan is ``rows/X151/fixes/F18/plan.md`` (revision 5) in the
plans repository, and ``docs/technical-reference/inference.md`` states the rule.

Bounds: under ``g_bounds="auto"`` the variance propensity is not clipped; its weight is an
observed level-set frequency backed by ``k_min`` rows rather than an extrapolated ``1 / g``. A
numeric bound truncates it at that bound, as it truncates the fit targeting reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .._inference_status import ARM_SUPPORT_FLOOR_IN_SAMPLE
from .._typing import BoolArray, FloatArray, IntArray
from ._arm_leverage import _arm_block, _piece, _pooled_block, _share, estimand_floor

__all__ = [
    "EQUAL_TOLERANCE",
    "VarianceMechanism",
    "calibrate",
    "level_rescaled",
    "pair_odds",
    "variance_mechanism",
]

#: The relative tolerance under which two adjacent blocks' weighted means count as equal: the
#: blocks pool when ``|s_L w_M - s_M w_L| <= EQUAL_TOLERANCE * w_L * w_M`` (plan section 4.1).
EQUAL_TOLERANCE = 1e-12


class _Blocks:
    """Adjacent blocks of rows sorted by score, each holding its sums and its count."""

    __slots__ = ("count", "end", "start", "sum_w", "sum_wy", "units")

    def __init__(self) -> None:
        self.start: list[int] = []
        self.end: list[int] = []
        self.sum_wy: list[float] = []
        self.sum_w: list[float] = []
        self.count: list[int] = []
        self.units: list[set[object] | None] = []

    def __len__(self) -> int:
        return len(self.start)

    def push(self, start: int, end: int, swy: float, sw: float, units: set[object] | None) -> None:
        self.start.append(start)
        self.end.append(end)
        self.sum_wy.append(swy)
        self.sum_w.append(sw)
        self.units.append(units)
        self.count.append(0 if units is None else len(units))

    def merge(self, i: int) -> None:
        """Merge block ``i`` with block ``i + 1`` in place."""
        self.end[i] = self.end[i + 1]
        self.sum_wy[i] += self.sum_wy[i + 1]
        self.sum_w[i] += self.sum_w[i + 1]
        first, second = self.units[i], self.units[i + 1]
        if first is not None and second is not None:
            first |= second
            self.count[i] = len(first)
        else:
            self.count[i] += self.count[i + 1]
        for column in (self.start, self.end, self.sum_wy, self.sum_w, self.count, self.units):
            del column[i + 1]

    def pools(self, i: int) -> bool:
        """Whether block ``i`` and block ``i + 1`` pool: a violation, equal means, or no mass."""
        lw, rw = self.sum_w[i], self.sum_w[i + 1]
        if lw <= 0.0 or rw <= 0.0:
            return True
        cross = self.sum_wy[i] * rw - self.sum_wy[i + 1] * lw
        return cross >= -EQUAL_TOLERANCE * lw * rw

    def mean(self, i: int) -> float:
        return self.sum_wy[i] / self.sum_w[i] if self.sum_w[i] > 0.0 else 0.0

    def cost(self, i: int) -> float:
        """The rise in weighted squared error when blocks ``i`` and ``i + 1`` merge."""
        lw, rw = self.sum_w[i], self.sum_w[i + 1]
        if lw <= 0.0 or rw <= 0.0:
            return 0.0
        return lw * rw / (lw + rw) * (self.mean(i) - self.mean(i + 1)) ** 2


def calibrate(
    score: FloatArray,
    indicator: FloatArray,
    weights: FloatArray,
    k_min: int,
    *,
    cluster: Sequence[object] | np.ndarray | None = None,
) -> tuple[FloatArray, IntArray]:
    """Isotonic fit of ``indicator`` on ``score`` under the level-set invariant.

    Parameters
    ----------
    score : ndarray
        What orders the rows: the raw fitted propensity of the arm, untruncated.
    indicator : ndarray
        ``1(A = a)``, zero or one.
    weights : ndarray
        The sampling weights, nonnegative.
    k_min : int
        The fewest counted rows a level set holds. A row counts when its indicator is one and
        its weight positive; on a clustered fit a level set counts its distinct such clusters.
        Zero gives the unconstrained isotonic fit with equal values pooled.
    cluster : array-like or None
        The cluster of each row, or ``None``.

    Returns
    -------
    values : ndarray
        The calibrated value of every row, in the input order: the weighted mean of
        ``indicator`` over its level set.
    level_set : ndarray of int
        Each row's level set, numbered in ascending order of ``score``.

    Notes
    -----
    Rows are sorted by ``score`` and runs of equal score form the initial blocks. A stack pass of
    pool-adjacent-violators pools adjacent blocks on a violation or on equal means
    (:data:`EQUAL_TOLERANCE`), so a level set is a maximal run of equal fitted value. The merge
    rule then takes, while some block's count is below ``k_min``, the deficient block with the
    smallest score and merges it into the adjacent block whose merge raises the weighted squared
    error least (the lower neighbour on a tie), re-pooling equal means after each merge. An arm
    whose total count is below ``k_min`` gets one level set. Merging adjacent blocks of a monotone
    sequence gives a value between theirs, so the output stays monotone, and each block's value
    is its weighted mean, so ``sum_L w (1(A = a) / value - 1) = 0`` on every level set that holds
    a counted row.
    """
    score = np.asarray(score, dtype=float)
    y = np.asarray(indicator, dtype=float)
    w = np.asarray(weights, dtype=float)
    n = score.shape[0]
    if n == 0:
        return np.empty(0), np.empty(0, dtype=np.int64)
    order = np.argsort(score, kind="mergesort")
    s, ys, ws = score[order], y[order], w[order]
    counted = (ys == 1.0) & (ws > 0.0)
    units = None if cluster is None else np.asarray(cluster, dtype=object)[order]
    starts = np.flatnonzero(np.r_[True, np.diff(s) != 0.0])
    ends = np.r_[starts[1:], n]
    swy = np.add.reduceat(ws * ys, starts)
    sw = np.add.reduceat(ws, starts)
    counts = np.add.reduceat(counted.astype(np.int64), starts)

    blocks = _Blocks()
    for b in range(starts.shape[0]):
        a, e = int(starts[b]), int(ends[b])
        if units is None:
            blocks.push(a, e, float(swy[b]), float(sw[b]), None)
            blocks.count[-1] = int(counts[b])
        else:
            members = {units[i] for i in range(a, e) if counted[i]}
            blocks.push(a, e, float(swy[b]), float(sw[b]), members)
        while len(blocks) > 1 and blocks.pools(len(blocks) - 2):
            blocks.merge(len(blocks) - 2)

    if k_min > 0:
        total = (
            int(counted.sum())
            if units is None
            else len({units[i] for i in np.flatnonzero(counted)})
        )
        if total < k_min:
            while len(blocks) > 1:
                blocks.merge(0)
        else:
            low = 0
            while True:
                j = next((i for i in range(low, len(blocks)) if blocks.count[i] < k_min), None)
                if j is None:
                    break
                options = []
                if j > 0:
                    options.append((blocks.cost(j - 1), 0, j - 1))
                if j + 1 < len(blocks):
                    options.append((blocks.cost(j), 1, j))
                _, _, at = min(options)
                blocks.merge(at)
                # Re-pool equal means around the merged block; the merge cannot create a
                # violation, because the merged value lies between its parts'.
                while at > 0 and blocks.pools(at - 1):
                    blocks.merge(at - 1)
                    at -= 1
                while at + 1 < len(blocks) and blocks.pools(at):
                    blocks.merge(at)
                low = max(at - 1, 0)

    values_sorted = np.empty(n)
    ids_sorted = np.empty(n, dtype=np.int64)
    for k in range(len(blocks)):
        a, e = blocks.start[k], blocks.end[k]
        values_sorted[a:e] = blocks.mean(k)
        ids_sorted[a:e] = k
    values = np.empty(n)
    ids = np.empty(n, dtype=np.int64)
    values[order] = values_sorted
    ids[order] = ids_sorted
    return values, ids


def level_rescaled(
    shape: FloatArray,
    indicator: FloatArray,
    weights: FloatArray,
    level_set: IntArray,
) -> FloatArray:
    """The variance propensity: ``shape`` rescaled to balance on every level set.

    Row ``i`` of level set ``L`` takes ``shape_i * sum_{A=a in L}(w / shape) / sum_L w``, so the
    inverse weights of the level set's arm rows sum to ``sum_L w`` while the ratios between rows
    stay ``shape``'s. A level set whose arm rows carry no weight keeps ``shape``.

    Parameters
    ----------
    shape : ndarray
        The bounded fitted propensity of the arm, positive.
    indicator : ndarray
        ``1(A = a)``.
    weights : ndarray
        The sampling weights.
    level_set : ndarray of int
        Each row's level set (:func:`calibrate`).

    Returns
    -------
    ndarray
        The variance propensity of every row.
    """
    shape = np.asarray(shape, dtype=float)
    y = np.asarray(indicator, dtype=float)
    w = np.asarray(weights, dtype=float)
    ids = np.asarray(level_set, dtype=np.int64)
    size = int(ids.max()) + 1 if ids.size else 0
    inverse = np.divide(w * y, shape, out=np.zeros_like(shape), where=(y == 1.0) & (shape > 0.0))
    arm_mass = np.bincount(ids, weights=inverse, minlength=size)
    mass = np.bincount(ids, weights=w, minlength=size)
    factor = np.divide(arm_mass, mass, out=np.zeros(size), where=(mass > 0.0) & (arm_mass > 0.0))
    scale = factor[ids]
    return np.where(scale > 0.0, shape * scale, shape)


#: The largest value a calibrated propensity takes under ``"auto"``: the double below one, which
#: the clever-covariate builders admit (they require ``g`` strictly inside ``(0, 1)``).
_BELOW_ONE = float(np.nextafter(1.0, 0.0))


def _truncated(values: FloatArray, bounds: tuple[float, float] | None) -> FloatArray:
    """``values`` inside ``bounds`` under a numeric bound, and below one under ``"auto"``.

    A value at or above one arises where the rescaling lifts a row whose shape is high in its
    level set: in a level set whose rows are all in the arm, and in a mixed one whose arm rows
    sit near one, which is common for the share an ATT or ATC calibrates. The cap gives such a
    row a weight of one, below what balance asks, so the level set's arm weights then sum to
    more than its weight mass: the curve is wider there, never narrower.
    """
    if bounds is None:
        return np.minimum(values, _BELOW_ONE)
    return np.clip(values, float(bounds[0]), float(bounds[1]))


def _calibrated_arm(
    raw: FloatArray,
    shape: FloatArray,
    indicator: FloatArray,
    weights: FloatArray,
    k_min: int,
    cluster: np.ndarray | None,
    bounds: tuple[float, float] | None,
    strata: np.ndarray | None = None,
) -> FloatArray:
    """One arm's variance propensity, calibrated within each stratum when ``strata`` is given.

    A stratified fit reports each stratum's estimate from that stratum's rows, so each stratum
    is calibrated on its own rows: its level sets then balance inside the stratum, and their
    union balances the whole sample too.
    """
    if strata is None:
        _, level_set = calibrate(raw, indicator, weights, k_min, cluster=cluster)
        return _truncated(level_rescaled(shape, indicator, weights, level_set), bounds)
    out = np.empty(len(raw))
    for code in np.unique(strata):
        rows = np.flatnonzero(strata == code)
        out[rows] = _calibrated_arm(
            raw[rows],
            shape[rows],
            indicator[rows],
            weights[rows],
            k_min,
            None if cluster is None else cluster[rows],
            bounds,
        )
    return out


def _pair_inputs(
    raw: FloatArray, shape: FloatArray, carrier: int, other: int, columns: IntArray
) -> tuple[BoolArray, FloatArray, FloatArray, FloatArray]:
    """Rank and rescale on the two-arm population, in input order."""
    pair = (columns == carrier) | (columns == other)

    bounded = shape[pair, carrier]
    share = bounded / (bounded + shape[pair, other])
    own = raw[pair, carrier]
    total = own + raw[pair, other]
    score = np.divide(own, total, out=share.copy(), where=total > 0.0)
    return pair, score, share, (columns[pair] == carrier).astype(float)


def _pair_ranks_defined(raw: FloatArray, columns: IntArray) -> bool:
    """An on-pair 0/0 requires zero on the observed arm and at least one other arm."""
    zero = raw[np.arange(len(columns)), columns] == 0.0
    # Even rows with zero weight participate in score ties.
    return not zero.any() or not (np.count_nonzero(raw[zero] == 0.0, axis=1) > 1).any()


def pair_odds(
    raw: FloatArray,
    shape: FloatArray,
    carrier: int,
    other: int,
    treatment_columns: IntArray,
    weights: FloatArray,
    k_min: int,
    *,
    cluster: np.ndarray | None = None,
    bounds: tuple[float, float] | None = None,
    strata: np.ndarray | None = None,
) -> FloatArray:
    """The calibrated odds ``g_other / g_carrier`` on the rows of the carrying arm.

    The rows of the pair are those in either arm. On them the share of the carrying arm,
    ``rho = g_carrier / (g_other + g_carrier)``, is calibrated against ``1(A = carrier)`` with
    ``k_min`` counted on the carrying arm's rows, and rescaled to the shape of the bounded share
    (:func:`level_rescaled`). The weight is ``1 / rho - 1``, and on every level set it sums over
    the carrying arm's rows to the other arm's weight mass. For an ATT of ``a`` against ``r`` the
    carrier is ``r``; for the ATC it is ``a``. With two arms on the simplex the share is the
    carrier's own propensity, so this is that arm's calibration. A numeric bound truncates the
    calibrated share at it. If both raw probabilities vanish on a pair row, rank it by
    its bounded share (one half for equal lower clips). Every defined raw rank, including
    zero, is retained.

    Parameters
    ----------
    raw, shape : ndarray
        The ``(n, K)`` raw fit and the fit at the group's bounds.
    carrier, other : int
        The columns of the arm whose rows carry the weight and of the other arm.
    treatment_columns : ndarray of int
        The column of each row's observed arm.
    weights : ndarray
        The sampling weights.
    k_min : int
        :func:`calibrate`'s count.
    cluster : ndarray or None
        The cluster of each row.
    bounds : tuple of float or None
        A numeric bound, or ``None`` for ``"auto"``.
    strata : ndarray or None
        The estimation stratum of each row; each stratum is calibrated on its own rows.

    Returns
    -------
    ndarray
        The odds on the carrying arm's rows and zero elsewhere, ``(n,)``.
    """
    pair, raw_share, shape_share, indicator = _pair_inputs(
        raw, shape, carrier, other, treatment_columns
    )
    share = _calibrated_arm(
        raw_share,
        shape_share,
        indicator,
        np.asarray(weights, dtype=float)[pair],
        k_min,
        None if cluster is None else np.asarray(cluster, dtype=object)[pair],
        bounds,
        None if strata is None else np.asarray(strata)[pair],
    )
    odds = np.zeros(raw.shape[0])
    rows = np.flatnonzero(pair)[indicator == 1.0]
    odds[rows] = 1.0 / share[indicator == 1.0] - 1.0
    return odds


@dataclass(frozen=True)
class VarianceMechanism:
    """The propensities the influence curve and the arm counts read on a calibrated fit.

    Attributes
    ----------
    mean : ndarray
        ``(n, K)``: column ``j`` is arm ``j``'s variance propensity (:func:`level_rescaled`),
        which the arm means, their contrasts and the population attributable measures read.
    conditional : ndarray
        ``(n, K)`` inside ``(0, 1)``, for the ATT and the ATC. Only its ratios mean anything: on
        a reference row, column ``a`` over the reference column is the pair's calibrated odds
        ``g_a / g_r`` (:func:`pair_odds`) for every arm ``a``; on a row of arm ``a``, the
        reference column over column ``a`` is the calibrated odds ``g_r / g_a``. Those are the
        ratios the ATT and ATC builders and the arm counts take, and no other entry is read:
        the rest hold placeholders inside ``(0, 1)`` that the builders admit. So the
        counterfactual columns of a submodel built from it (``Submodel.arms``) carry no
        meaning outside those ratios, and no reader takes them.
    max_weight_ratio : float
        The largest inverse weight of :attr:`mean` on a row of its own arm times the mean
        family's auto bound: the ratio of the largest weight to the ceiling the auto bound
        allowed the raw fit.
    """

    mean: FloatArray
    conditional: FloatArray
    max_weight_ratio: float


# This is a row minimum. The label still uses an effective count.
_POOL_MIN = int(ARM_SUPPORT_FLOOR_IN_SAMPLE)


def _can_pool(indicator: FloatArray, weights: FloatArray, level_set: IntArray) -> bool:
    """Keep fine resolution in any level below one eighth of the overall carrier rate."""
    carriers = indicator * weights
    if np.count_nonzero((indicator == 1.0) & (weights > 0.0)) < _POOL_MIN:
        return False
    mass = np.bincount(level_set, weights=weights)
    arm_mass = np.bincount(level_set, weights=carriers)
    if not ((mass > 0.0) & (arm_mass > 0.0)).all():
        return False
    return bool(np.all(arm_mass / mass >= carriers.sum() / weights.sum() / 8))


def _support_flags(
    v: VarianceMechanism,
    columns: IntArray,
    weights: FloatArray,
    reference: int,
    marginals: bool,
) -> tuple[bool, ...] | None:
    """Read the pre-precedence count and concentration flags, or fail on a degenerate block."""
    flags: list[bool] = []
    arms = range(v.mean.shape[1])
    masks = [columns == j for j in arms]

    def member(h: FloatArray, w: FloatArray) -> float:
        piece = _piece(h, w, None, None)
        if not np.isfinite([piece.rows, piece.count, piece.leverage, piece.leverage_square]).all():
            return np.nan
        flags.append(piece.concentrated)
        return piece.rows

    if marginals:
        for a in arms:
            own = masks[a]
            _, h = _arm_block(weights, own, v.mean, a)
            count = member(h, weights[own])
            if not np.isfinite(count):
                return None
            flags.append(count < estimand_floor("ey", False))
            # Each flat block is identical across references and orientations.
            if not np.isfinite(member(weights[own], weights[own])):
                return None

    for j in arms:
        if j == reference:
            continue
        for stem, a, b in (("att", reference, j), ("atc", j, reference)):
            own, other = masks[a], masks[b]
            carrier = _arm_block(weights, own, v.conditional, a, numerator=v.conditional[:, b])
            if not np.isfinite(member(carrier[1], weights[own])):
                return None
            # Only the pooled count governs the label. A carrier can cross the
            # floor alone without affecting the support decision.
            _, pooled = _pooled_block((other, weights[other]), carrier)
            count = _share(pooled)
            if not np.isfinite(count):
                return None
            flags.append(count < estimand_floor(stem, False))
    return tuple(flags)


def _same_support(
    baseline: VarianceMechanism,
    candidate: VarianceMechanism,
    columns: IntArray,
    weights: FloatArray,
    reference: int,
    *,
    marginals: bool = True,
) -> bool:
    """Veto changes in either direction, even when another status masks the label."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        old = _support_flags(baseline, columns, weights, reference, marginals)
        return old is not None and old == _support_flags(
            candidate, columns, weights, reference, marginals
        )


def _encode(
    mean: FloatArray,
    att_odds: FloatArray,
    atc_odds: FloatArray,
    columns: IntArray,
    reference: int,
    ratio: float,
) -> VarianceMechanism:
    """Encode pair odds under the given reference before reading any support flags."""
    # Each row holds its odds as ratios to one base column, scaled so every entry lies inside
    # (0, 1): the base is 1 / (2 (1 + largest odds)) on the row.
    conditional = np.full_like(mean, 0.5)
    on_reference = columns == reference
    base = 0.5 / (1.0 + att_odds[on_reference].max(axis=1))
    conditional[on_reference] = att_odds[on_reference] * base[:, None]
    conditional[on_reference, reference] = base
    elsewhere = ~on_reference
    base = 0.5 / (1.0 + atc_odds[elsewhere])
    rows = np.flatnonzero(elsewhere)
    conditional[rows, columns[elsewhere]] = base
    conditional[rows, reference] = atc_odds[elsewhere] * base
    return VarianceMechanism(mean, conditional, ratio)


def _guarded_mechanism(
    raw: FloatArray,
    mean_shape: FloatArray,
    conditional_shape: FloatArray,
    columns: IntArray,
    weights: FloatArray,
    reference: int,
    k_min: int,
    auto_bound: float,
    mean_bounds: tuple[float, float] | None,
    conditional_bounds: tuple[float, float] | None,
) -> VarianceMechanism:
    """Choose one minimum for all arms, both orientations and every possible reference."""
    n, k = raw.shape
    arms = range(k)
    rows = np.arange(n)

    def build(minimum: int) -> tuple[FloatArray, FloatArray, float, bool]:
        # Row i of arm a stores its odds for every other arm b in column b.
        # Each orientation therefore needs just one calibration per minimum.
        mean = np.empty((n, k))
        odds = np.zeros((n, k))
        eligible = minimum == k_min
        for a in arms:
            own = columns == a
            y = own.astype(float)
            _, ids = calibrate(raw[:, a], y, weights, minimum)
            eligible = eligible and _can_pool(y, weights, ids)
            mean[:, a] = _truncated(level_rescaled(mean_shape[:, a], y, weights, ids), mean_bounds)
            for b in arms:
                if a == b:
                    continue
                pair, score, shape, indicator = _pair_inputs(raw, conditional_shape, a, b, columns)
                # Even for binary treatment the division by the pair sum can
                # change a tie. Reuse the partition only at identical scores.
                if k == 2 and np.array_equal(score, raw[:, a]):
                    pair_ids = ids
                    w = weights
                else:
                    w = weights[pair]
                    _, pair_ids = calibrate(score, indicator, w, minimum)
                    eligible = eligible and _can_pool(indicator, w, pair_ids)
                share = _truncated(
                    level_rescaled(shape, indicator, w, pair_ids), conditional_bounds
                )
                odds[own, b] = 1.0 / share[indicator == 1.0] - 1.0
        ratio = float(np.max(1.0 / mean[rows, columns])) * float(auto_bound)
        return mean, odds, ratio, eligible

    mean, odds, ratio, eligible = build(k_min)
    baseline = _encode(mean, odds, odds[:, reference], columns, reference, ratio)
    if not eligible:
        return baseline
    pooled, other, scale, _ = build(_POOL_MIN)
    candidate = _encode(pooled, other, other[:, reference], columns, reference, scale)
    if not _same_support(baseline, candidate, columns, weights, reference):
        return baseline
    for ref in arms:
        if ref != reference and not _same_support(
            _encode(mean, odds, odds[:, ref], columns, ref, ratio),
            _encode(pooled, other, other[:, ref], columns, ref, scale),
            columns,
            weights,
            ref,
            marginals=False,
        ):
            return baseline
    return candidate


def variance_mechanism(
    raw: FloatArray,
    mean_shape: FloatArray,
    conditional_shape: FloatArray,
    treatment_columns: IntArray,
    weights: FloatArray,
    reference: int,
    k_min: int,
    *,
    auto_bound: float,
    cluster: np.ndarray | None = None,
    mean_bounds: tuple[float, float] | None = None,
    conditional_bounds: tuple[float, float] | None = None,
    strata: np.ndarray | None = None,
    guard: bool = False,
) -> VarianceMechanism:
    """Both variance propensities of one draw.

    Parameters
    ----------
    raw : ndarray
        The ``(n, K)`` raw fitted propensity, untruncated: what orders each calibration.
    mean_shape, conditional_shape : ndarray
        The fit at the mean family's and at the ATT/ATC's bounds: the shapes.
    treatment_columns : ndarray of int
        The column of each row's observed arm.
    weights : ndarray
        The sampling weights.
    reference : int
        The reference arm's column.
    k_min : int
        :func:`calibrate`'s count.
    auto_bound : float
        The mean family's auto bound at the fit's sample size, for
        :attr:`VarianceMechanism.max_weight_ratio`.
    cluster : ndarray or None
        The cluster of each row.
    mean_bounds, conditional_bounds : tuple of float or None
        Numeric bounds, or ``None`` under ``"auto"``.
    strata : ndarray or None
        The estimation stratum of each row on a stratified fit; each stratum is calibrated on
        its own rows (:func:`_calibrated_arm`).
    guard : bool, default=False
        On an eligible in-sample fit, consider raising the row minimum from 20 to 160.
        Every on-pair raw share must be defined, even at zero weight.
        All marginal and pair levels must pass the local frequency screen and all reference
        choices must preserve the sparse-arm and concentration flags.

    Returns
    -------
    VarianceMechanism
    """
    raw = np.asarray(raw, dtype=float)
    n, k = raw.shape
    w = np.asarray(weights, dtype=float)
    columns = np.asarray(treatment_columns, dtype=np.int64)
    if (
        guard
        and cluster is None
        and strata is None
        and np.all(np.bincount(columns[w > 0.0], minlength=k) >= _POOL_MIN)
        and _pair_ranks_defined(raw, columns)
    ):
        return _guarded_mechanism(
            raw,
            mean_shape,
            conditional_shape,
            columns,
            w,
            reference,
            k_min,
            auto_bound,
            mean_bounds,
            conditional_bounds,
        )
    mean = np.empty((n, k))
    largest = 0.0
    for j in range(k):
        indicator = (columns == j).astype(float)
        mean[:, j] = _calibrated_arm(
            raw[:, j], mean_shape[:, j], indicator, w, k_min, cluster, mean_bounds, strata
        )
        own = (indicator == 1.0) & (mean[:, j] > 0.0)
        if own.any():
            largest = max(largest, float(np.max(1.0 / mean[own, j])))
    att_odds = np.zeros((n, k))
    atc_odds = np.zeros(n)
    for j in range(k):
        if j == reference:
            continue
        att_odds[:, j] = pair_odds(
            raw,
            conditional_shape,
            reference,
            j,
            columns,
            w,
            k_min,
            cluster=cluster,
            bounds=conditional_bounds,
            strata=strata,
        )
        atc = pair_odds(
            raw,
            conditional_shape,
            j,
            reference,
            columns,
            w,
            k_min,
            cluster=cluster,
            bounds=conditional_bounds,
            strata=strata,
        )
        on_arm = columns == j
        atc_odds[on_arm] = atc[on_arm]
    return _encode(mean, att_odds, atc_odds, columns, reference, largest * float(auto_bound))
