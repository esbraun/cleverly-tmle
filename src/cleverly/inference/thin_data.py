"""Counts on the rows of a single target, independent of the fitted result."""

from __future__ import annotations

import math

import numpy as np

from .._typing import FloatArray, IntArray
from .bootstrap import cluster_sums
from .influence import kish_count


def _prefix(
    key: FloatArray, used: FloatArray, wanted: FloatArray, target: float | None
) -> float | None:
    """Take a common fraction of the crossing block, including near ties."""
    if not key.size:
        return None
    # A randomized trial with a common chance has just one block.
    if np.all(key == key[0]) and math.isfinite(key[0]):
        total = float(used.sum())
        if target is None:
            return float(wanted.sum()) / 2 if total else None
        value_sum = float(wanted.sum())
        return value_sum if total <= target else value_sum * target / total
    order = np.argsort(-key, kind="stable")
    rank = key[order]
    if not np.isfinite(rank[0]) or not np.isfinite(rank[-1]):
        return None
    ends = np.flatnonzero(rank[1:] < rank[:-1] * (1 - 1e-9)) + 1
    mass = used[order]
    value = wanted[order]
    total = float(mass.sum())
    if target is None:
        if not total:
            return None
        target = total / 2
    if total <= target:
        return float(value.sum())
    # Search by block. In particular a zero-chance prefix contributes its
    # target mass even though it uses none of the one expected follower.
    blocks = np.add.reduceat(mass, np.r_[0, ends])
    cumulative = blocks.cumsum()
    j = min(int(cumulative.searchsorted(target)), len(ends))
    start = int(ends[j - 1]) if j else 0
    end = int(ends[j]) if j < len(ends) else key.size
    before = cumulative[j - 1] if j else 0.0
    if not blocks[j]:
        return None
    partial = value[start:end].sum() * (target - before) / blocks[j]
    return float(value[:start].sum() + partial)


def half_weight_followers(c: FloatArray, g: FloatArray) -> float | None:
    """Count expected followers holding half the expected squared weight.

    Parameters
    ----------
    c : ndarray
        Weight applied to a follower, including observation weight once.
    g : ndarray
        Unbounded chance of following and being observed.

    Returns
    -------
    float or None
        Expected followers, or no reading without positive mass.
    """
    if c.size and np.all(c == c[0]) and np.all(g == g[0]):
        if not math.isfinite(c[0]) or c[0] <= 0 or not g[0] > 0:
            return None
        return float(g[0]) * g.size / 2
    mass = c * c * g
    return _prefix(mass, mass, g, None)


def one_follower_shift(
    c: FloatArray, g: FloatArray, h: FloatArray, error: float, nse: float, rho: float = 1.0
) -> float | None:
    """Measure a one-follower group's possible shift in standard errors.

    Parameters
    ----------
    c : ndarray
        Limited follower weights.
    g : ndarray
        Raw chances at this visit.
    h : ndarray
        Target contributions before this visit.
    error : float
        Largest error of the unseen group.
    nse : float
        Population row count times the final standard error of this mean.
    rho : float, default=1
        Chance to stay after this visit.

    Returns
    -------
    float or None
        Possible shift, unavailable without a positive standard error.
    """
    if not nse > 0 or not math.isfinite(nse):
        return None
    share = _prefix(c, g if rho == 1.0 else g * rho, h, 1.0)
    return None if share is None else share * error / nse


def stay_chance(h: FloatArray, g: FloatArray, later: float = 1.0) -> float:
    """Extend the chance to stay by one visit toward baseline.

    Parameters
    ----------
    h : ndarray
        Prior weights on rows still following.
    g : ndarray
        Raw chances on those rows.
    later : float, default=1
        Chance after this visit.

    Returns
    -------
    float
        Product including this visit.
    """
    keep = h > 0
    if not keep.any() or np.any(g[keep] <= 0):
        return 0.0
    return float(later * h[keep].sum() / (h[keep] / g[keep]).sum())


def unseen_error(y: FloatArray, *, binary: bool, span: float | None = None) -> float | None:
    """Bound an unseen group's outcome error.

    Parameters
    ----------
    y : ndarray
        Observed outcomes.
    binary : bool
        Whether the outcome is yes/no.
    span : float or None
        Declared upper bound minus lower bound.

    Returns
    -------
    float or None
        One for binary outcomes or two population standard deviations
        capped at the declared range, if data are available.
    """
    if binary:
        return 1.0
    if not y.size:
        return None
    error = 2 * float(y.std())
    return error if span is None else min(span, error)


def limit_bias(
    h: FloatArray,
    g: FloatArray,
    limited: FloatArray,
    q: FloatArray | None,
    error: float,
    se: float,
    *,
    n: int | None = None,
) -> float | None:
    """Bound the bias in either direction in standard errors.

    Parameters
    ----------
    h : ndarray
        Row contributions to the target.
    g : ndarray
        Raw chances.
    limited : ndarray
        Chances after limiting.
    q : ndarray or None
        Binary predictions, absent for a continuous outcome.
    error : float
        Twice the continuous outcome standard deviation.
    se : float
        Final standard error of the mean.
    n : int or None
        Population size when a row has multiple policy cells.

    Returns
    -------
    float or None
        Larger directional bound, if measurable.
    """
    if not h.size or not se > 0 or not math.isfinite(se) or np.any(limited <= 0):
        return None
    if g is limited or np.array_equal(g, limited):
        return 0.0
    w = h * (1 - g / limited)
    if q is None:
        bias = error * np.abs(w).sum()
    else:
        pos, neg = np.maximum(w, 0), np.maximum(-w, 0)
        bias = max((pos * (1 - q) + neg * q).sum(), (pos * q + neg * (1 - q)).sum())
    return float(bias / ((h.size if n is None else n) * se))


def fold_rows(weights: FloatArray, cluster: IntArray | None = None) -> float:
    """Count independent units in one fold and group.

    Parameters
    ----------
    weights : ndarray
        Nonnegative row weights.
    cluster : ndarray or None
        Cluster identifiers.

    Returns
    -------
    float
        Kish count of positive unit weights.
    """
    units = cluster_sums(weights, cluster) if weights.size else weights
    squares = float(np.sum(units**2))
    return float(units.sum() ** 2 / squares) if squares else 0.0


def fold_split(k: FloatArray, n: FloatArray) -> float | None:
    """Measure how evenly one arm is split for separate fold updates.

    Parameters
    ----------
    k : ndarray
        Positive-weight units of the arm per fold.
    n : ndarray
        Positive-weight units per fold.

    Returns
    -------
    float or None
        Ratio to compare to 0.8649, undefined for an empty arm or fold.
    """
    if not k.size or np.any(k <= 0) or np.any(n <= 0):
        return None
    return float(((k - 1) / n**2).sum() / ((k / n).mean() ** 2 * (1 / k).sum()))


def fold_bias(weights: FloatArray, sizes: FloatArray) -> float | None:
    """Measure the weighted fold mean bias in standard errors.

    Parameters
    ----------
    weights : ndarray
        Unit weights in the centring group.
    sizes : ndarray
        Positive unit counts of the group in each fold.

    Returns
    -------
    float or None
        Coefficient of variation times the root sum of inverse fold sizes.
    """
    positive = weights[weights > 0]
    if not positive.size or not sizes.size or np.any(sizes <= 0):
        return None
    return float(positive.std() / positive.mean() * np.sqrt((1 / sizes).sum()))


def rarer_events(y: FloatArray) -> int:
    """Count the rarer binary response.

    Parameters
    ----------
    y : ndarray
        Observed responses of deciding rows.

    Returns
    -------
    int
        Smaller of event and non-event counts.
    """
    events = int(np.count_nonzero(y))
    return min(events, y.size - events)


def tail_rows(curve: FloatArray, cluster: IntArray | None = None) -> float | None:
    """Count independent units carrying the variance as in the sparse report.

    Parameters
    ----------
    curve : ndarray
        Final influence curve.
    cluster : ndarray or None
        Cluster identifiers.

    Returns
    -------
    float or None
        Effective count, infinite for a flat curve and absent for no rows.
    """
    return kish_count(cluster_sums(curve, cluster)) if curve.size else None


def cumulative_bias(
    clipped_mass: FloatArray | None, error: float, se: float, reach: float | None
) -> float | None:
    """Read the larger of cumulative bias and stored omission reach.

    Parameters
    ----------
    clipped_mass : ndarray or None
        Clipped target shares by visit, absent for a coefficient.
    error : float
        Largest outcome error.
    se : float
        Final standard error.
    reach : float or None
        Stored reach in standard errors.

    Returns
    -------
    float or None
        Bias bound for the mean, or the coefficient's own reach.
    """
    if clipped_mass is None:
        return reach
    if not se > 0 or not math.isfinite(se):
        return None
    bias = float(clipped_mass.sum() * error / se)
    return bias if reach is None else max(bias, reach)
