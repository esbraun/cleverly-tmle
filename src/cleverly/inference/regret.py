r"""The allowance for regret in the interval of the value of the optimal rule (X331).

The value of the optimal rule is estimated by the value of the rules learned in the training
folds, which is lower by their regret
:math:`R = V^{-1}\sum_v E[|b(W)|\,1\{d_v(W) \ne d_0(W)\}]`, with :math:`b` the effect given the
covariates.  The regret is no part of the influence curve, so the interval sits too low by it.
The fold fits hold an estimate.  With :math:`b_v(W_i)` the effect fold ``v``'s model gives row
``i``, :math:`\bar b_i` their mean and :math:`s_i^2 = \sum_v (b_v(W_i) - \bar b_i)^2` the grouped
jackknife variance of one fold's effect,

.. math::

    \hat R = P_n\,|\bar b| \Phi(-|\bar b| / s), \qquad U = P_n\, 2\Phi(-|\bar b| / s).

The interval adds :math:`\hat R \ge 0` to the end that faces the optimal value, so it contains
the interval without it.  :math:`U` is the share of rows on which a fold's rule could go either
way.  It is a diagnostic: no label, interval or test reads it.

The sum of squares is not divided by ``V``.  The variance of a full-sample effect is
:math:`(V - 1)/V` times it, and a rule learned on :math:`(V - 1)/V` of the rows has
:math:`V/(V - 1)` times the full-sample variance, so the factors cancel.  That holds for folds of
about equal size and a learner whose estimate is close to an average over rows.  A learner that
selects variables gives folds that agree with each other, and the estimate is then far too low.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .._typing import FloatArray

__all__ = [
    "FoldSpread",
    "RegretAllowance",
    "combined_regret",
    "fold_spread",
    "mean_regret",
    "regret_estimate",
]


@dataclass(frozen=True)
class RegretAllowance:
    """What an interval adds at each end for the regret of the learned rules.

    Parameters
    ----------
    below : float
        What the lower end moves down by, on the reported scale, nonnegative.  Positive for an
        estimate that subtracts the value of the optimal rule.
    above : float
        What the upper end moves up by, on the reported scale, nonnegative.  Positive for an
        estimate that adds it.
    unsettled : float
        The share of rows on which a fold's rule could go either way, in ``[0, 1]``.  For a
        combination of estimates, the largest of theirs.

    Raises
    ------
    ValueError
        If an amount is negative or not finite, or the share lies outside ``[0, 1]``.

    Examples
    --------
    >>> from cleverly.inference import RegretAllowance
    >>> RegretAllowance(below=0.0, above=0.01, unsettled=0.2).total
    0.01
    """

    below: float
    above: float
    unsettled: float

    def __post_init__(self) -> None:
        for name in ("below", "above"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and nonnegative; got {value!r}")
        if not 0.0 <= self.unsettled <= 1.0:
            raise ValueError(f"unsettled must lie in [0, 1]; got {self.unsettled!r}")

    @property
    def total(self) -> float:
        """What the interval gains in length before any clip at the range."""
        return self.below + self.above


@dataclass(frozen=True)
class FoldSpread:
    """The effects every fold's model gives every row, reduced to two moments.

    Parameters
    ----------
    mean : ndarray
        ``(n,)`` the mean over the folds, on the outcome's own scale.
    squares : ndarray
        ``(n,)`` the sum over the folds of the squared deviations from it.
    """

    mean: FloatArray
    squares: FloatArray

    def subset(self, index: FloatArray) -> FoldSpread:
        """The same moments on the rows ``index``."""
        return FoldSpread(self.mean[index], self.squares[index])

    def scaled(self, factor: float) -> FoldSpread:
        """The moments of ``factor`` times every effect."""
        return FoldSpread(factor * self.mean, factor**2 * self.squares)


def fold_spread(effects: np.ndarray) -> FoldSpread:
    """Reduce every fold's effect at every row to its mean and sum of squared deviations.

    The effects are read in single precision and summed in double, so folds that give a row one
    value have a sum of squares of exactly 0.

    Parameters
    ----------
    effects : ndarray
        ``(V, n)`` effects, row ``v`` from the model of fold ``v``.

    Returns
    -------
    FoldSpread
        The two moments of each row.
    """
    slab = np.asarray(effects, dtype=np.float32)
    mean = np.zeros(slab.shape[1], dtype=float)
    for row in slab:
        mean += row
    mean /= slab.shape[0]
    squares = np.zeros_like(mean)
    for row in slab:
        squares += np.square(row - mean)
    return FoldSpread(mean, squares)


def regret_estimate(spread: FoldSpread, weights: FloatArray) -> tuple[float, float]:
    r"""The estimated regret of the fold rules and the share of unsettled rows.

    A row where every fold gives an effect of exactly 0 adds nothing to the regret and counts
    as unsettled, because the fit says nothing about its rule.

    Parameters
    ----------
    spread : FoldSpread
        The moments of the rows the estimate averages over.
    weights : ndarray
        ``(n,)`` the observation weights of those rows.

    Returns
    -------
    tuple of float
        :math:`\hat R`, on the scale of the effects, and :math:`U`.
    """
    size = np.abs(np.asarray(spread.mean, dtype=float))
    deviation = np.sqrt(np.asarray(spread.squares, dtype=float))
    # Without spread the ratio is infinite at a nonzero effect, and 0 at a zero one.
    ratio = np.where(size > 0.0, np.inf, 0.0)
    np.divide(size, deviation, out=ratio, where=deviation > 0.0)
    wrong = norm.sf(ratio)
    weights = np.asarray(weights, dtype=float)
    regret = float(np.average(size * wrong, weights=weights))
    return regret, min(1.0, float(np.average(2.0 * wrong, weights=weights)))


def combined_regret(
    records: Sequence[RegretAllowance | None], slopes: Sequence[float]
) -> RegretAllowance | None:
    """The allowance of a function of estimates, from its gradient on the reported scales.

    A positive slope carries an input's ends to the same side and a negative one swaps them.

    Parameters
    ----------
    records : sequence of RegretAllowance or None
        The input estimates' allowances, ``None`` for an estimate with none.
    slopes : sequence of float
        The derivative of the reported value in each input's reported value.

    Returns
    -------
    RegretAllowance or None
        The allowance, with the largest unsettled share of the inputs that carry one, or
        ``None`` when none does.
    """
    held = [
        (record, float(slope))
        for record, slope in zip(records, slopes, strict=True)
        if record is not None
    ]
    if not held:
        return None
    return RegretAllowance(
        below=sum(slope * r.below if slope > 0.0 else -slope * r.above for r, slope in held),
        above=sum(slope * r.above if slope > 0.0 else -slope * r.below for r, slope in held),
        unsettled=max(r.unsettled for r, _ in held),
    )


def mean_regret(
    records: Sequence[RegretAllowance | None], weights: Sequence[float] | None = None
) -> RegretAllowance | None:
    """The allowance of an average of estimates of one parameter over folds, strata or splits.

    Parameters
    ----------
    records : sequence of RegretAllowance or None
        The parts' allowances.
    weights : sequence of float or None
        The share of each part, summing to 1, or ``None`` for equal shares.

    Returns
    -------
    RegretAllowance or None
        The average of every field, or ``None`` when no part carries an allowance.

    Raises
    ------
    RuntimeError
        If some parts carry an allowance and others do not.  One declaration makes every part,
        so no fit reaches it.
    """
    held = [record for record in records if record is not None]
    if not held:
        return None
    if len(held) != len(records):
        raise RuntimeError(
            "some parts of an estimate carry an allowance for regret and others do not. "
            "This is a defect in cleverly."
        )
    share = np.full(len(held), 1.0 / len(held)) if weights is None else np.asarray(weights, float)
    return RegretAllowance(
        below=float(share @ [record.below for record in held]),
        above=float(share @ [record.above for record in held]),
        unsettled=min(1.0, float(share @ [record.unsettled for record in held])),
    )
