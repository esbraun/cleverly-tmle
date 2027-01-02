r"""The boundary-node supplement of a longitudinal estimate whose recursion read a boundary node.

An ``LTMLE`` node regression whose target holds one value, 0 or 1, on every fitted row is
that value, so the node's term :math:`C_{t,i}(Z_{t,i} - \bar Q^*_{t,i})` of the influence curve
is identically zero and the curve's variance leaves the node out
(:func:`~cleverly.longitudinal.sequential.constant_nodes`). The fit also holds the node's hazard
at 0, so where the true hazard is :math:`d` the estimate is off by :math:`d` times the share of
the plug-in that rests on the node. This module adds a variance that reaches that error.

**The limit of the hazard.** With no event among :math:`m` independent units whose node hazard is
:math:`h`, :math:`P(\text{no event}) = (1-h)^m`. The value

.. math::

    \hat h(m) = 1 - (\alpha/2)^{1/m}

solves :math:`(1-h)^m = \alpha/2`, the exact one-sided :math:`1-\alpha/2` upper limit of a
binomial proportion with zero events (:func:`hazard_bound`). Clustered, a cluster holds no
event with probability at most :math:`1-h` whatever the dependence inside it, so the limit over
:math:`m` clusters holds without a dependence model. The case "all hold 1" is the mirror image.

**The reach.** A flagged cell is a node, a treatment level or path, and the units at risk there.
:math:`M_i` is the plug-in mass of row :math:`i`: its weight, times the regimen's probability of
the cell for the row, times the fitted probability of being event-free before the node.
:math:`\omega_i` is the row's weight at the plan: the clever weight the regimen would give it in
the cell, with the treatment chance before any bound. The rows are read again above each value
:math:`c` of :math:`\omega_i`, with :math:`m(c)` the units there that carry the regimen's weight in
the cell:

.. math::

    R = \max_c\ \hat h(m(c))\ \max\Big(n^{-1}\sum_{\omega_i \ge c} M_i,\
        n^{-1}\sum_{\text{cell},\ \omega_i \ge c} |C_i|\Big), \qquad \hat h(0) = 1

(:func:`cell_reach`). "No event" limits how many rows of a stratum can be at risk, and that number
is the stratum's mass over its weight, so a few followers of large weight are not hidden among many
of small weight. Where a cluster has more than one such row in the cell, a second set of cuts
orders the clusters by their total :math:`|C_u|`, because the rows of a cluster can share one fate.
Under a modified treatment policy, a trimmed ratio, or a treatment drawn at an iterated-mean node,
:math:`\omega_i` is not known for a row that does not follow. There :math:`|C_i|` orders the rows,
and a row that carries no weight comes last.

A common risk across units is needed to interpret a binomial upper limit as
a limit on each row's risk. With unlike risks, weights or cluster sizes can
concentrate the variance on a few high-risk rows. The uncapped binomial part
uses :math:`\hat h(1-\hat h)`. This is the largest variance up to that limit
only when :math:`\hat h \le 1/2` (at least six units at 95% confidence).
Above it the maximum is one quarter. The reach calculation uses the cap below.

**The supplement.** For each flagged cell of level fit :math:`r` at node :math:`t` and each
independent unit :math:`u` (a row, or a cluster) the loading is
:math:`\ell_{r,t,u} = \kappa\,s_t \sum_{i\in R_{r,t}\cap u}|C_{r,t,i}|`, with
:math:`s_t^2 = p(1-p)` at :math:`p = \min(\hat h(m), 1/2)`, the largest variance of a yes/no outcome
whose risk is at most :math:`\hat h(m)`, and :math:`\kappa \ge 1` the smallest factor for which the
interval of the cell alone reaches the hidden error,
:math:`z\,n^{-1}(\sum_u \ell_{r,t,u}^2)^{1/2} \ge R`. An estimate with gradient :math:`\lambda` over
the levels adds

.. math::

    \hat\sigma^2_{node}(\lambda) = n^{-2}\sum_u\Big(\sum_t\sum_r|\lambda_r|\,\ell_{r,t,u}\Big)^2

when clustered, and :math:`n^{-2}\sum_u\sum_t(\sum_r|\lambda_r|\ell_{r,t,u})^2` on independent
rows, where a row's residuals at different nodes are martingale increments and so
uncorrelated (:meth:`NodeLoadings.bound`). The reported variance is
:math:`\hat\sigma^2_{IC} + \hat\sigma^2_{node}(\lambda)`, and the interval keeps the curve's
scale, slope and reference (:class:`NodeVariance`).

**The binomial part alone.** :attr:`NodeLoadings.decision` holds the loadings with
:math:`s_t^2 = \hat h(1-\hat h)` over every unit of the cell and :math:`\kappa = 1`. The rule for
unseen treatment histories compares a possible shift with the standard error, and it reads this
part (:attr:`NodeVariance.decision_variance`): what the supplement adds for the error that a cell
can hide must not make room for a second error.

**What it claims.** On the scale of the risk, for one hidden cell beside a known rest, with a
known mass and true treatment chances, the error exceeds :math:`R` with probability at most
:math:`\alpha/2` when the rows of the cell share one hazard, at any :math:`m`. For any hazards it
does so approximately, when the heaviest group of rows that holds risk has many units. With
clusters the same holds with the cluster as the unit, when ``g_bounds`` clips no chance. A
treatment model that gives a thin stratum too large a chance puts the rows in the wrong order,
and the reach then misses that stratum.

At a law whose node hazards lie in :math:`(0, 1)` and whose node risk sets grow linearly in
:math:`n`, a flagged node has probability at most :math:`(1-h_{min})^{cn}`, and the supplemented
interval differs from the ordinary one only on that event, so it inherits the shipped coverage.
At a true hazard of exactly 0 or 1 the true node term is zero, and the supplement only widens a
correct interval. The registered studies ``boundary-node-ltmle`` and ``thin-node-supplement``
measure finite samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, NamedTuple

import numpy as np

from .._typing import FloatArray, IntArray

__all__ = [
    "BOUNDARY_ALPHA_SPLIT",
    "BoundaryNode",
    "NodeLoadings",
    "NodeVariance",
    "analytic_decision_variance",
    "cell_reach",
    "hazard_bound",
]

#: The share of the two-sided level the one-sided bound spends: :math:`\alpha/2`.
BOUNDARY_ALPHA_SPLIT: Final[float] = 0.5


def hazard_bound(units: int, alpha: float) -> float:
    r"""The exact one-sided upper limit of a hazard with no event among ``units`` units.

    :math:`\hat h_U = 1 - (\alpha/2)^{1/m}`, which solves :math:`(1-h)^m = \alpha/2`.

    Parameters
    ----------
    units : int
        :math:`m`, the independent units with a positive-weight row at the node: rows when
        unclustered, clusters when clustered.
    alpha : float
        The two-sided level of the fit's intervals, in ``(0, 1)``.

    Returns
    -------
    float
        :math:`\hat h_U`, in ``(0, 1)``.

    Raises
    ------
    ValueError
        When ``units`` is below 1 or ``alpha`` is outside ``(0, 1)``.

    Examples
    --------
    >>> from cleverly.inference.node_variance import hazard_bound
    >>> round(hazard_bound(1, 0.05), 6)
    0.975
    >>> bound = hazard_bound(200, 0.05)
    >>> round((1.0 - bound) ** 200, 6)
    0.025
    """
    if int(units) != units or units < 1:
        raise ValueError(f"a hazard bound needs at least one unit at the node; got {units!r}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1); got {alpha!r}")
    return float(1.0 - (BOUNDARY_ALPHA_SPLIT * alpha) ** (1.0 / int(units)))


def _significant(values: FloatArray, digits: int = 9) -> FloatArray:
    """``values`` rounded to ``digits`` significant digits, each on its own.

    Zero and infinity stay. A size relative to the largest value would merge every finite weight
    beside an infinite one.
    """
    out = np.array(values, dtype=float)
    read = np.isfinite(out) & (out > 0.0)
    exponent = np.floor(np.log10(out[read]))
    mantissa = np.round(out[read] / 10.0**exponent, digits - 1)
    carried = mantissa >= 10.0
    out[read] = np.where(carried, 1.0, mantissa) * 10.0 ** (exponent + carried)
    return out


def cell_reach(
    units: IntArray,
    order: FloatArray,
    mass: FloatArray,
    coefficient: FloatArray,
    *,
    alpha: float,
    n: int,
) -> float:
    r"""The largest error :math:`R` that one event-free cell can hide.

    The largest, over the cuts :math:`c` of ``order``, of :math:`\hat h(m(c))` times the larger of
    the mass and the absolute coefficients at or above the cut, over ``n``. Here :math:`m(c)` counts
    the units with a nonzero coefficient at or above the cut, and :math:`\hat h(0) = 1`: a stratum
    with mass and no follower can hide all of its mass. The cuts are the distinct values of
    ``order``, rounded to nine significant digits, over the entries with mass or a coefficient.

    Parameters
    ----------
    units : ndarray
        ``(k,)`` the independent unit of each entry.
    order : ndarray
        ``(k,)`` the size by which the entries are cut, larger first. ``inf`` comes first.
    mass : ndarray
        ``(k,)`` each entry's plug-in mass, non-negative.
    coefficient : ndarray
        ``(k,)`` each entry's coefficient in the cell, zero for one outside it.
    alpha : float
        The two-sided level of the fit's intervals, in ``(0, 1)``.
    n : int
        The rows behind the fit.

    Returns
    -------
    float
        :math:`R`, zero when no entry has mass or a coefficient.

    Examples
    --------
    Three followers of weight 10 beside a hundred of weight 1 are read on their own:

    >>> import numpy as np
    >>> from cleverly.inference.node_variance import cell_reach, hazard_bound
    >>> weight = np.repeat([10.0, 1.0], [3, 100])
    >>> reach = cell_reach(np.arange(103), weight, weight, weight, alpha=0.05, n=1000)
    >>> round(reach, 6) == round(hazard_bound(3, 0.05) * 30 / 1000, 6)
    True
    """
    size = np.abs(np.asarray(coefficient, dtype=float))
    held = np.asarray(mass, dtype=float)
    read = np.flatnonzero((held > 0.0) | (size > 0.0))
    if not read.size:
        return 0.0
    level = _significant(np.asarray(order, dtype=float)[read])
    ranked = np.argsort(-level, kind="stable")
    level, read = level[ranked], read[ranked]
    # A unit counts from its heaviest row with a coefficient on.
    carries = np.flatnonzero(size[read] > 0.0)
    _, first = np.unique(np.asarray(units)[read][carries], return_index=True)
    counted = np.zeros(read.size)
    counted[carries[first]] = 1.0
    ends = np.append(level[1:] < level[:-1], True)
    m = np.cumsum(counted)[ends]
    largest = np.maximum(np.cumsum(held[read])[ends], np.cumsum(size[read])[ends])
    limit = np.ones(m.size)
    some = m > 0.0
    limit[some] = 1.0 - (BOUNDARY_ALPHA_SPLIT * alpha) ** (1.0 / m[some])
    return float(np.max(limit * largest)) / n


class BoundaryNode(NamedTuple):
    """One flagged node of one level fit, as the supplement reads it."""

    #: The name of the level estimate whose fit read the node.
    level: str
    #: The one-based node.
    node: int
    #: The constant value the node's target held on its fitted rows, 0 or 1.
    value: float
    #: :math:`m`, the independent units that carry the regimen's weight in the cell, or every
    #: unit with a positive-weight row in it where :attr:`reach` is ``None``.
    units: int
    #: :math:`\hat h(m)`, the hazard bound at ``units``.
    bound: float
    #: :math:`R`, the largest error the cell can hide in the level, on the estimate's scale
    #: (:func:`cell_reach`). ``None`` where the cell keeps the binomial part alone: no row of it
    #: carries the regimen's weight, or the level sits at 0 or 1 and withholds its interval.
    reach: float | None = None


@dataclass(frozen=True, eq=False)
class NodeLoadings:
    r"""The per-unit loadings of every flagged node of one fit, shared by its estimates.

    Parameters
    ----------
    levels : tuple of str
        The names of the level estimates with at least one flagged node, in the order of the
        second axis of :attr:`loadings`.
    loadings : ndarray
        ``(U, L, T)`` :math:`\ell_{r,t,u}` on the outcome's scale: units by levels by the
        flagged node times, zero where a level read no flagged node at that time.
    times : tuple of int
        The one-based node times of the third axis.
    clustered : bool
        Whether the units are clusters, so that the bound sums every node of a unit inside
        the square.
    n : int
        The rows behind the fit, the :math:`n` of the curve variance.
    nodes : tuple of BoundaryNode
        Each flagged node of each level.
    decision : ndarray
        ``(U, L, T)`` the loadings of the binomial part alone, which the rule for unseen
        treatment histories reads.
    """

    levels: tuple[str, ...]
    loadings: FloatArray
    times: tuple[int, ...]
    clustered: bool
    n: int
    nodes: tuple[BoundaryNode, ...]
    decision: FloatArray

    def bound(self, gradient: FloatArray, *, decision: bool = False) -> float:
        r"""The node variance :math:`\hat\sigma^2_{node}(\lambda)` of a functional of the levels.

        Parameters
        ----------
        gradient : ndarray
            ``(L,)`` :math:`\lambda` on the estimate's inference scale, in the order of
            :attr:`levels`.
        decision : bool, default=False
            Whether to read :attr:`decision` in place of :attr:`loadings`.

        Returns
        -------
        float
            The per-unit sum over nodes and levels, squared and summed over units, over
            :math:`n^2` when clustered; the per-unit-and-node sum over levels when not.
        """
        weights = np.abs(np.asarray(gradient, dtype=float).reshape(-1))
        if weights.size != len(self.levels):
            raise ValueError(
                f"the gradient has {weights.size} entries and the loadings have "
                f"{len(self.levels)} levels"
            )
        # (U, T): each unit's loading at each node, summed over levels with |lambda_r|.
        per_node = np.einsum("ult,l->ut", self.decision if decision else self.loadings, weights)
        if self.clustered:
            total = float(np.sum(np.sum(per_node, axis=1) ** 2))
        else:
            total = float(np.sum(per_node**2))
        return total / float(self.n) ** 2

    def same_as(self, other: NodeLoadings) -> bool:
        """Whether ``other`` is this fit's loadings: the same object, or equal content.

        Parameters
        ----------
        other : NodeLoadings
            The loadings of another estimate.

        Returns
        -------
        bool
            ``True`` when the levels, times, unit kind and loadings agree.
        """
        return other is self or (
            other.levels == self.levels
            and other.times == self.times
            and other.clustered == self.clustered
            and other.n == self.n
            and bool(np.array_equal(other.loadings, self.loadings))
            and bool(np.array_equal(other.decision, self.decision))
        )


@dataclass(frozen=True)
class NodeVariance:
    r"""Both variance parts of an estimate whose recursion read a boundary node.

    The reported variance is :attr:`variance`, the curve's plus the node supplement, and the
    estimate's interval and test read it on the curve's own scale and reference.

    Parameters
    ----------
    loadings : NodeLoadings
        The fit's shared loadings.
    gradient : ndarray
        ``(L,)`` :math:`\lambda`, the estimate's gradient on its inference scale with respect
        to the levels of :attr:`loadings`.
    influence_variance : float
        :math:`\hat\sigma^2_{IC}`, the variance of the estimate's influence curve.

    Attributes
    ----------
    node_variance : float
    decision_variance : float
    variance : float
    """

    loadings: NodeLoadings
    gradient: FloatArray
    influence_variance: float

    @property
    def node_variance(self) -> float:
        """The supplement :math:`\\hat\\sigma^2_{node}(\\lambda)`, non-negative."""
        return self.loadings.bound(self.gradient)

    @property
    def decision_variance(self) -> float:
        """The binomial part of the supplement alone, at most :attr:`node_variance`."""
        return self.loadings.bound(self.gradient, decision=True)

    @property
    def variance(self) -> float:
        """The reported variance, :math:`\\hat\\sigma^2_{IC} + \\hat\\sigma^2_{node}`."""
        return float(self.influence_variance + self.node_variance)


def analytic_decision_variance(variance: float, node: NodeVariance | None) -> float:
    """The variance a rule reads when it decides whether to withhold an interval.

    Parameters
    ----------
    variance : float
        A variance that holds :attr:`NodeVariance.node_variance` of ``node``.
    node : NodeVariance or None
        The estimate's node record.

    Returns
    -------
    float
        ``variance`` with :attr:`NodeVariance.decision_variance` in place of the whole
        supplement, and ``variance`` itself without a record.
    """
    if node is None:
        return variance
    if variance == node.variance:
        # Taking the supplement off again could round across the limit of the rule.
        return float(node.influence_variance + node.decision_variance)
    return float(variance - node.node_variance + node.decision_variance)
