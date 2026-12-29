r"""The kernel-smoothed dose-response curve: its declaration, weights, quadrature and targeting.

For a continuous treatment :math:`A`, the dose-response curve
:math:`\theta(a) = E\{\bar Q(a, W)\}` is not pathwise differentiable at a fixed dose, so no
root-n interval exists for it in a nonparametric model.  Its kernel-smoothed version at a
declared bandwidth :math:`h` and dose :math:`a_0`,

.. math::

    \theta_h(a_0) = \int_D w_{h,a_0}(a)\,\theta(a)\,da,

is a known linear functional of the curve and is pathwise differentiable.  The weight
:math:`w_{h,a_0}` is the local-linear equivalent kernel under Lebesgue measure on the declared
dose interval :math:`D`: it integrates to one and has zero first moment about :math:`a_0`, so
:math:`\theta_h(a_0) = \theta(a_0)` wherever the curve is linear on the kernel's support, at
interior and boundary doses.  In the interior it equals the kernel
:math:`K_h(\cdot - a_0)`; at a boundary it is signed.

The efficient influence function is

.. math::

    D(O) = \frac{w(A)}{g(A \mid W)}\{Y - \bar Q(A, W)\} + \int_D w(a)\bar Q(a, W)\,da
    - \theta_h(a_0),

and the exact remainder is a product of the density error and the outcome-regression error
(``docs/technical-reference/dose-response.md``).

This module holds the parts that do not depend on how the nuisances were fitted:
:class:`DoseResponse` (the declaration), :func:`equivalent_kernel`, :class:`QuadratureRule`
(a composite Gauss-Legendre rule on a partition of :math:`D` shared by every pair), and
:func:`target_pair` (one pooled one-dimensional fluctuation and the plug-in).  The estimator
that fits the nuisances is :class:`cleverly.estimators.DoseResponseTMLE`.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from scipy.special import expit, logit

from ._typing import FloatArray, IntArray
from .exceptions import DataError
from .fluctuation._score import finite_root
from .utils.bounds import OutcomeFloor, resolve_outcome_floor

__all__ = [
    "DoseResponse",
    "KernelName",
    "PairTarget",
    "QuadratureRule",
    "cap_score_weight",
    "composite_rule",
    "density_breaks",
    "equivalent_kernel",
    "influence_curve",
    "kernel",
    "node_kish",
    "pair_name",
    "plug_in",
    "target_pair",
]

#: The kernels a declaration may name.  Each is a symmetric density on ``[-1, 1]``.
KernelName = Literal["epanechnikov", "triweight", "uniform"]

#: The most (bandwidth, dose) pairs one declaration may hold.  Each pair is its own fluctuation,
#: and the node table grows with the pair count, so the cap bounds memory and run time.
MAX_PAIRS: Final[int] = 200

#: Gauss-Legendre nodes used to compute the exact local-linear moment matrix.  Every kernel in
#: :data:`KernelName` is a polynomial of degree at most 6 on its support, so the integrand of the
#: moment matrix has degree at most 8 and 16 nodes integrate it exactly.
_MOMENT_NODES: Final[int] = 16

#: The default node Kish floor below which a pair's interval carries a label
#: (:func:`node_kish`).  The smallest floor a band rule on the coverage pilots does not reject,
#: accepted by an acceptance study on fresh seeds; intervals below it are X95 in
#: ``docs/roadmap.md``.
DEFAULT_SUPPORT_FLOOR: Final[float] = 60.0


def kernel(name: KernelName, u: FloatArray) -> FloatArray:
    """Evaluate a declared kernel at ``u``; zero outside ``[-1, 1]``.

    Parameters
    ----------
    name : {"epanechnikov", "triweight", "uniform"}
        The kernel.
    u : ndarray
        Points at which to evaluate it.

    Returns
    -------
    ndarray
        The kernel at ``u``, with the shape of ``u``.
    """
    x = np.asarray(u, dtype=float)
    inside = np.abs(x) <= 1.0
    if name == "epanechnikov":
        value = 0.75 * (1.0 - x * x)
    elif name == "triweight":
        value = (35.0 / 32.0) * (1.0 - x * x) ** 3
    elif name == "uniform":
        value = np.full_like(x, 0.5)
    else:
        raise DataError(f"unknown kernel {name!r}; choose epanechnikov, triweight or uniform")
    return np.asarray(np.where(inside, value, 0.0), dtype=float)


def _support_piece(a0: float, h: float, lower: float, upper: float) -> tuple[float, float]:
    return max(a0 - h, lower), min(a0 + h, upper)


def _moment_inverse_row(
    name: KernelName, a0: float, h: float, lower: float, upper: float
) -> FloatArray:
    """The first row of :math:`M^{-1}`, the local-linear moment matrix on the kernel's support."""
    left, right = _support_piece(a0, h, lower, upper)
    x, wq = np.polynomial.legendre.leggauss(_MOMENT_NODES)
    a = 0.5 * (right - left) * x + 0.5 * (right + left)
    mass = 0.5 * (right - left) * wq * kernel(name, (a - a0) / h) / h
    z = (a - a0) / h
    moment = np.array(
        [
            [mass.sum(), (mass * z).sum()],
            [(mass * z).sum(), (mass * z * z).sum()],
        ]
    )
    return np.asarray(np.linalg.solve(moment, np.array([1.0, 0.0])), dtype=float)


def equivalent_kernel(
    a: FloatArray,
    a0: float,
    h: float,
    support: tuple[float, float],
    name: KernelName = "epanechnikov",
) -> FloatArray:
    r"""The local-linear equivalent kernel :math:`w_{h,a_0}(a)`, Lebesgue measure on ``support``.

    :math:`w(a) = e_1^\top M^{-1}(1, (a - a_0)/h)^\top K_h(a - a_0)\,1\{a \in D\}`, with
    :math:`M = \int_D (1, z)^\top (1, z) K_h(a - a_0)\,da` and :math:`z = (a - a_0)/h`.  It
    depends on the declaration only, never on the data.

    Parameters
    ----------
    a : ndarray
        Doses at which to evaluate the weight.
    a0 : float
        The evaluation dose, inside ``support``.
    h : float
        The bandwidth, positive.
    support : tuple of float
        The declared dose interval ``(lower, upper)``.
    name : {"epanechnikov", "triweight", "uniform"}
        The kernel.

    Returns
    -------
    ndarray
        The weight at ``a``, with the shape of ``a``.
    """
    lower, upper = float(support[0]), float(support[1])
    row = _moment_inverse_row(name, float(a0), float(h), lower, upper)
    x = np.asarray(a, dtype=float)
    z = (x - a0) / h
    inside = (x >= lower) & (x <= upper)
    value = (row[0] + row[1] * z) * kernel(name, z) / h
    return np.asarray(np.where(inside, value, 0.0), dtype=float)


def density_breaks(edges: FloatArray) -> FloatArray:
    """The break points a binned density needs in a quadrature rule: its edges and bin centres.

    The package's binned density is log-linear between a bin edge and a bin centre
    (:mod:`cleverly.learners.density`), so a rule with a break at each of them integrates a
    smooth function of the density on every piece.

    Parameters
    ----------
    edges : ndarray
        The density's increasing bin edges.

    Returns
    -------
    ndarray
        The edges followed by the bin centres, unsorted.
    """
    edges = np.asarray(edges, dtype=float)
    return np.concatenate([edges, 0.5 * (edges[:-1] + edges[1:])])


def composite_rule(
    lower: float,
    upper: float,
    breaks: Sequence[float] | FloatArray,
    nodes_per_piece: int,
) -> tuple[FloatArray, FloatArray]:
    """A composite Gauss-Legendre rule on ``[lower, upper]`` with a piece between every break.

    Parameters
    ----------
    lower : float
        The interval's lower end, always a break.
    upper : float
        The interval's upper end, always a break.
    breaks : sequence of float
        Further break points; those outside the open interval are ignored and duplicates
        merge.
    nodes_per_piece : int
        Gauss-Legendre nodes on each piece.

    Returns
    -------
    nodes : ndarray
        ``(K,)`` increasing nodes, every one inside a piece.
    mass : ndarray
        ``(K,)`` quadrature masses: ``sum(mass * f(nodes))`` approximates the integral of
        ``f`` over ``[lower, upper]``.
    """
    extra = np.asarray(list(breaks), dtype=float)
    extra = extra[(extra > lower) & (extra < upper)]
    points = np.unique(np.concatenate([[float(lower), float(upper)], extra]))
    x, wq = np.polynomial.legendre.leggauss(int(nodes_per_piece))
    nodes: list[FloatArray] = []
    masses: list[FloatArray] = []
    for left, right in itertools.pairwise(points):
        nodes.append(0.5 * (right - left) * x + 0.5 * (right + left))
        masses.append(0.5 * (right - left) * wq)
    return np.concatenate(nodes), np.concatenate(masses)


def pair_name(h: float, a0: float) -> str:
    """The parameter name of one (bandwidth, dose) pair, with a fixed float format.

    Parameters
    ----------
    h : float
        The bandwidth.
    a0 : float
        The dose.

    Returns
    -------
    str
        ``"dose_response[h=<h>,a=<a0>]"``, each number formatted with ``%.10g``.
    """
    return f"dose_response[h={h:.10g},a={a0:.10g}]"


@dataclass(frozen=True)
class DoseResponse:
    r"""The declaration of a kernel-smoothed dose-response curve.

    Every field is part of the estimand and must be chosen without reading the data, as
    :attr:`cleverly.msm.MSM.doses` is.  A dose interval taken from sample quantiles of the
    treatment moves the target at boundary pairs by an amount of order :math:`n^{-1/2}` that the
    reported influence curve omits.

    The target at each pair :math:`(h, a_0)` is the smoothed curve
    :math:`\theta_h(a_0) = \int_D w_{h,a_0}(a)\theta(a)\,da` (:func:`equivalent_kernel`), not the
    curve :math:`\theta(a_0)` itself.  The two differ by :math:`O(h^2)` where the curve is twice
    differentiable.

    Parameters
    ----------
    doses : tuple of float
        The evaluation doses, strictly increasing and inside ``support``.
    bandwidths : tuple of float
        The bandwidths, positive and distinct.
    support : tuple of float
        The dose interval :math:`D = (a_\mathrm{lo}, a_\mathrm{hi})`.  It must lie inside the
        observed dose range, with a margin, because the fitted density is zero outside it.
    kernel : {"epanechnikov", "triweight", "uniform"}
        The kernel.  The registered study measures the Epanechnikov kernel only, so a fit with
        another kernel reads experimental.
    nodes_per_piece : int
        Gauss-Legendre nodes on each piece of the quadrature partition.
    support_floor : float
        The node Kish effective size (:func:`node_kish`), and the window row count, below which
        a pair's interval carries the ``"low_dose_support_plugin"`` label.  A floor below the
        default 60 makes every pair and the band read experimental, because the registered
        study measured the ``supported`` label at the default floor only.

    Examples
    --------
    >>> from cleverly.dose_response import DoseResponse
    >>> curve = DoseResponse(doses=(1.0, 2.0), bandwidths=(0.5,), support=(0.0, 3.0))
    >>> curve.pairs
    ((0.5, 1.0), (0.5, 2.0))
    """

    doses: tuple[float, ...]
    bandwidths: tuple[float, ...]
    support: tuple[float, float]
    kernel: KernelName = "epanechnikov"
    nodes_per_piece: int = 8
    support_floor: float = DEFAULT_SUPPORT_FLOOR

    def __post_init__(self) -> None:
        doses = tuple(float(d) for d in np.asarray(self.doses, dtype=float).reshape(-1))
        bandwidths = tuple(float(b) for b in np.asarray(self.bandwidths, dtype=float).reshape(-1))
        if len(self.support) != 2:
            raise DataError("support must be a pair (lower, upper)")
        lower, upper = float(self.support[0]), float(self.support[1])
        object.__setattr__(self, "doses", doses)
        object.__setattr__(self, "bandwidths", bandwidths)
        object.__setattr__(self, "support", (lower, upper))
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise DataError("support must be finite with lower < upper")
        if not doses:
            raise DataError("a dose-response curve needs at least one dose")
        if not bandwidths:
            raise DataError("a dose-response curve needs at least one bandwidth")
        if any(not math.isfinite(d) for d in doses) or np.any(np.diff(doses) <= 0.0):
            raise DataError("doses must be finite and strictly increasing")
        if doses[0] < lower or doses[-1] > upper:
            raise DataError(f"every dose must lie inside the support [{lower:g}, {upper:g}]")
        if any(not (math.isfinite(b) and b > 0.0) for b in bandwidths):
            raise DataError("bandwidths must be finite and positive")
        if len(set(bandwidths)) != len(bandwidths):
            raise DataError("bandwidths must be distinct")
        if self.kernel not in ("epanechnikov", "triweight", "uniform"):
            raise DataError(
                f"unknown kernel {self.kernel!r}; choose epanechnikov, triweight or uniform"
            )
        if len(doses) * len(bandwidths) > MAX_PAIRS:
            raise DataError(
                f"a dose-response declaration holds at most {MAX_PAIRS} (bandwidth, dose) pairs; "
                f"got {len(doses) * len(bandwidths)}"
            )
        if int(self.nodes_per_piece) != self.nodes_per_piece or self.nodes_per_piece < 2:
            raise DataError("nodes_per_piece must be an integer of at least 2")
        if not (math.isfinite(self.support_floor) and self.support_floor >= 0.0):
            raise DataError("support_floor must be finite and non-negative")
        names = [pair_name(h, a0) for h, a0 in self.pairs]
        if len(set(names)) != len(names):
            raise DataError(
                "two declared values coincide after formatting to 10 significant digits"
            )

    @classmethod
    def spanning(
        cls,
        support: tuple[float, float],
        n_doses: int = 9,
        fractions: Sequence[float] = (0.1, 0.15, 0.2, 0.3),
        **kwargs: object,
    ) -> DoseResponse:
        """Build doses and bandwidths from the declared interval alone.

        The doses are ``n_doses`` equally spaced points from the lower to the upper end of
        ``support``, and the bandwidths are ``fractions`` of its length.

        Parameters
        ----------
        support : tuple of float
            The dose interval.
        n_doses : int
            The number of evaluation doses.
        fractions : sequence of float
            Bandwidths as fractions of the interval's length.
        **kwargs : object
            The remaining fields of :class:`DoseResponse`.

        Returns
        -------
        DoseResponse
            The declaration.
        """
        lower, upper = float(support[0]), float(support[1])
        if int(n_doses) != n_doses or n_doses < 1:
            raise DataError("n_doses must be a positive integer")
        doses = tuple(np.linspace(lower, upper, int(n_doses)).tolist())
        span = upper - lower
        bandwidths = tuple(float(f) * span for f in fractions)
        return cls(doses=doses, bandwidths=bandwidths, support=(lower, upper), **kwargs)  # type: ignore[arg-type]

    @property
    def pairs(self) -> tuple[tuple[float, float], ...]:
        """Every declared ``(bandwidth, dose)`` pair, bandwidth-major."""
        return tuple((h, a0) for h in self.bandwidths for a0 in self.doses)

    @property
    def names(self) -> tuple[str, ...]:
        """The parameter name of each pair, in :attr:`pairs` order."""
        return tuple(pair_name(h, a0) for h, a0 in self.pairs)

    def weight(self, h: float, a0: float, a: FloatArray) -> FloatArray:
        """The equivalent kernel of one pair at doses ``a``.

        Parameters
        ----------
        h : float
            The bandwidth.
        a0 : float
            The dose.
        a : ndarray
            Doses at which to evaluate the weight.

        Returns
        -------
        ndarray
            The weight, with the shape of ``a``.
        """
        return equivalent_kernel(a, a0, h, self.support, self.kernel)

    def breaks(self) -> FloatArray:
        """The break points the declaration puts into the quadrature partition.

        Returns
        -------
        ndarray
            The interval's endpoints and every :math:`a_0 \\pm h` inside it, sorted.
        """
        lower, upper = self.support
        points = [lower, upper]
        for h, a0 in self.pairs:
            for point in (a0 - h, a0 + h):
                if lower < point < upper:
                    points.append(point)
        return np.unique(np.asarray(points, dtype=float))

    def quadrature(
        self, extra_breaks: Sequence[float] | FloatArray = (), *, refine: int = 1
    ) -> QuadratureRule:
        """The composite Gauss-Legendre rule shared by every pair.

        Parameters
        ----------
        extra_breaks : sequence of float
            More break points, such as a binned density's edges and bin centres, so that the
            density is log-linear on each piece.
        refine : int
            Multiplies :attr:`nodes_per_piece`; the doubling diagnostic passes 2.

        Returns
        -------
        QuadratureRule
            Nodes and per-pair weights.
        """
        lower, upper = self.support
        extra = np.asarray(list(extra_breaks), dtype=float)
        node, mass = composite_rule(
            lower,
            upper,
            np.concatenate([self.breaks(), extra]),
            int(self.nodes_per_piece) * int(refine),
        )
        weights = np.vstack([mass * self.weight(h, a0, node) for h, a0 in self.pairs])
        return QuadratureRule(node, weights)


@dataclass(frozen=True)
class QuadratureRule:
    r"""A composite quadrature rule over the declared dose interval.

    Parameters
    ----------
    nodes : ndarray
        ``(K,)`` quadrature doses.
    weights : ndarray
        ``(P, K)``: for each pair, the quadrature mass times the equivalent kernel at each node,
        so :math:`\int_D w_p(a) f(a)\,da \approx \sum_k \mathrm{weights}_{pk} f(a_k)`.
    """

    nodes: FloatArray
    weights: FloatArray

    @property
    def n_nodes(self) -> int:
        """Return the number of quadrature doses."""
        return int(self.nodes.size)

    def used(self) -> FloatArray:
        """``(K,)`` booleans: the nodes where some pair's weight is nonzero."""
        return np.asarray(np.any(self.weights != 0.0, axis=0))


@dataclass(frozen=True)
class PairTarget:
    """One pair's targeted estimate on the scaled outcome, before the scale is undone.

    Parameters
    ----------
    psi : float
        The plug-in of the targeted regression.
    influence_curve : ndarray
        ``(n,)`` per-row influence curve on the scaled outcome.
    epsilon : float
        The fluctuation coefficient.
    score : float
        The weighted mean of the clever covariate times the targeted residual at the solution.
    converged : bool
        Whether the score reached the tolerance.
    """

    psi: float
    influence_curve: FloatArray
    epsilon: float
    score: float
    converged: bool


@dataclass(frozen=True)
class _PairSupport:
    rows: int
    kish: float
    sample_kish: float
    min_density: float
    max_covariate: float


def plug_in(q_nodes: FloatArray, pair_weights: FloatArray, row_weights: FloatArray) -> FloatArray:
    r"""Per-row :math:`\int_D w(a)\bar Q(a, W_i)\,da` by the quadrature rule.

    Parameters
    ----------
    q_nodes : ndarray
        ``(n, K)`` outcome regression at the quadrature doses.
    pair_weights : ndarray
        ``(K,)`` one row of :attr:`QuadratureRule.weights`.
    row_weights : ndarray
        ``(n,)`` observation weights; unused here, accepted so a caller's call reads alike.

    Returns
    -------
    ndarray
        ``(n,)`` per-row integrals.
    """
    del row_weights
    return np.asarray(q_nodes @ pair_weights, dtype=float)


def influence_curve(
    y: FloatArray,
    q_obs: FloatArray,
    h_obs: FloatArray,
    integral: FloatArray,
    psi: float,
    row_weights: FloatArray | None = None,
) -> FloatArray:
    r"""The influence curve :math:`H\{Y - \bar Q(A, W)\} - c + \int_D w\bar Q(\cdot, W) - \psi`.

    The residual is taken at the regression passed, the initial one in the estimator, whose
    weighted mean :math:`c = P_n \omega H\{Y - \bar Q\}` is not zero; with ``row_weights``
    :math:`c` is taken off so the curve has weighted mean zero, as the one-step's sample
    variance does, and a row with zero weight (outside a stratum) keeps a zero curve.  Without
    ``row_weights`` the curve is the population one, :math:`c = 0`, as an exact-law check
    integrates it.

    Parameters
    ----------
    y : ndarray
        ``(n,)`` outcome.
    q_obs : ndarray
        ``(n,)`` outcome regression at the observed dose.
    h_obs : ndarray
        ``(n,)`` clever covariate :math:`w(A)/g(A \mid W)` at the observed dose.
    integral : ndarray
        ``(n,)`` per-row :math:`\int_D w(a)\bar Q(a, W)\,da`.
    psi : float
        The parameter value.
    row_weights : ndarray or None
        ``(n,)`` observation weights normalised to mean one, or ``None`` for the population
        curve, uncentred.

    Returns
    -------
    ndarray
        ``(n,)`` influence curve.
    """
    residual = h_obs * (y - q_obs)
    if row_weights is None:
        return np.asarray(residual + integral - psi, dtype=float)
    centre = float(np.mean(row_weights * residual)) / float(np.mean(row_weights))
    return np.asarray(row_weights * (residual - centre + integral - psi), dtype=float)


#: The largest margin a scaled regression keeps from 0 and 1 before the logit of the logistic
#: fluctuation.
BOUND: Final[float] = 1e-5


def resolve_dose_floor(
    y: FloatArray,
    q_obs: FloatArray,
    weights: FloatArray,
    strata: IntArray | None = None,
) -> OutcomeFloor:
    """The interval the logistic fluctuation starts in, from the outcomes themselves.

    A fixed margin of :data:`BOUND` is a share of the outcome's declared range.  It is not
    small when the outcomes fill a small part of that range, so the margin follows them
    (:func:`~cleverly.utils.bounds.resolve_outcome_floor`).  No dose has a mean of its own, so
    all rows are one group, or one per stratum.

    Parameters
    ----------
    y : ndarray
        ``(n,)`` outcome on the scaled range.
    q_obs : ndarray
        ``(n,)`` initial regression at the observed dose, scaled.
    weights : ndarray
        ``(n,)`` observation weights.
    strata : ndarray or None
        ``(n,)`` stratum codes.

    Returns
    -------
    OutcomeFloor
        The interval, at most :data:`BOUND` from either end.
    """
    groups = (
        [np.ones(y.size, dtype=bool)]
        if strata is None
        else [strata == s for s in np.unique(strata)]
    )
    return resolve_outcome_floor("auto", y, q_obs, weights, groups=groups, cap=BOUND)


def starting_regression(
    q: FloatArray, fluctuation: Literal["logistic", "linear"], floor: OutcomeFloor
) -> FloatArray:
    """The regression the fluctuation starts from, clipped into ``floor`` if logistic.

    The influence curve takes its residual here, so the residual and the score start at the same
    regression.
    """
    return _fluctuate(q, np.zeros_like(q), 0.0, fluctuation, floor)


def _fluctuate(
    q: FloatArray,
    h: FloatArray,
    epsilon: float,
    kind: Literal["logistic", "linear"],
    floor: OutcomeFloor,
) -> FloatArray:
    if kind == "linear":
        return np.asarray(q + epsilon * h, dtype=float)
    return _fluctuate_from_logit(_clipped_logit(q, floor), h, epsilon)


def _clipped_logit(q: FloatArray, floor: OutcomeFloor) -> FloatArray:
    """The logit of ``q`` clipped into ``floor``: the logistic fluctuation's offset."""
    return np.asarray(logit(np.clip(q, floor.lower, floor.upper)), dtype=float)


def _fluctuate_from_logit(offset: FloatArray, h: FloatArray, epsilon: float) -> FloatArray:
    """The logistic fluctuation from its offset :func:`_clipped_logit`.

    One offset serves every cell of a node tile, whose initial predictions are the same
    (X142 9z part E); the values are those of :func:`_fluctuate`, which calls this.
    """
    return np.asarray(expit(offset + epsilon * h), dtype=float)


#: The share of the score's variance one row may carry, against every smaller row together,
#: before :func:`cap_score_weight` clips it.
SCORE_WEIGHT_SHARE: Final[float] = 1.0


def cap_score_weight(
    h_obs: FloatArray, row_weights: FloatArray, share: float = SCORE_WEIGHT_SHARE
) -> tuple[FloatArray, int]:
    r"""Clip the score weights of rows that each outweigh every smaller row together.

    Rows are taken by :math:`|H|`, largest first, with :math:`s_i = \omega_i H_i^2` each row's
    part of the score's variance.  A row is an outlier when :math:`s_i` exceeds ``share`` times
    the sum of :math:`s` over the rows below it; the scan stops at the first row that is not,
    and every outlier's :math:`|H|` is clipped to that row's, sign kept.  When
    :math:`E[H^2]` is finite, :math:`\max_i H_i^2 / \sum_j H_j^2 \to 0`, so the cap binds
    with probability tending to zero and the estimator's expansion is the uncapped one.  It
    catches a single row whose fitted density is far too small (X158-F6): one such row sets
    the weighted fluctuation's :math:`\varepsilon` to its own residual.  Where nothing binds
    the weights come back unchanged, the same array.

    It does not catch two comparably large rows, neither of which outweighs the other plus the
    rest.  Rows are ordered by :math:`|H|` and judged by :math:`s`, so a row with the largest
    :math:`|H|` and a small weight stops the scan above a dominating row with a larger one.  In
    a cell of two carrying rows the larger is always clipped to the smaller.

    Parameters
    ----------
    h_obs : ndarray
        ``(n,)`` clever covariate at the observed dose.
    row_weights : ndarray
        ``(n,)`` observation weights; a zero-weight row carries no share and is left as it is.
    share : float
        The share a row may carry against every smaller row together.

    Returns
    -------
    tuple
        ``(capped, n_capped)``: the clipped weights, and how many rows were clipped.
    """
    size = np.abs(h_obs)
    part = row_weights * h_obs * h_obs
    # Only rows that carry a share are scanned: a zero-weight row (another stratum's) or a
    # zero-H row neither stops the scan nor is clipped.
    carrying = np.flatnonzero(part > 0.0)
    if carrying.size < 2:
        return h_obs, 0
    order = carrying[np.argsort(-size[carrying], kind="stable")]
    ordered = part[order]
    below = np.cumsum(ordered[::-1])[::-1] - ordered
    inside = ordered <= share * below
    # With every carrying row an outlier (a cell of a few rows) the smallest one sets the cap.
    first = int(np.argmax(inside)) if inside.any() else ordered.size - 1
    cap = float(size[order[first]])
    clipped = order[:first][size[order[:first]] > cap]
    if clipped.size == 0:
        return h_obs, 0
    capped = h_obs.astype(float, copy=True)
    capped[clipped] = np.sign(h_obs[clipped]) * cap
    return capped, int(clipped.size)


def target_pair(
    y: FloatArray,
    q_obs: FloatArray,
    q_nodes: FloatArray,
    h_obs: FloatArray,
    w_obs: FloatArray,
    w_nodes: FloatArray,
    pair_weights: FloatArray,
    row_weights: FloatArray,
    *,
    floor: OutcomeFloor,
    fluctuation: Literal["logistic", "linear"] = "logistic",
    tol: float = 1e-10,
    max_iter: int = 100,
) -> PairTarget:
    r"""One pooled one-dimensional weighted fluctuation for one pair, its plug-in and its curve.

    The submodel is :math:`\mathrm{logit}\,\bar Q_\varepsilon(a, W) = \mathrm{logit}\,\bar Q(a, W)
    + \varepsilon w(a)`, fitted with row weights :math:`\omega_i H_i / w(A_i)`, where
    :math:`H(a, W) = w(a)/\hat g(a \mid W)`.  :math:`\varepsilon` solves
    :math:`\sum_i \omega_i H(A_i, W_i)\{Y_i - \bar Q_\varepsilon(A_i, W_i)\} = 0` over all rows,
    the efficient score, and the plug-in reads the same submodel at the quadrature doses.  The
    shift at a node is :math:`\varepsilon w(a_k)`, bounded by the kernel, so a small density
    cannot saturate it.  ``"linear"`` uses :math:`\bar Q + \varepsilon w`.

    The influence curve takes its residual at the initial regression,
    :math:`H\{Y - \bar Q(A, W)\} + \int_D w\bar Q_\varepsilon(\cdot, W) - \psi`.  The
    score and the curve both read :math:`H` after :func:`cap_score_weight`.

    Parameters
    ----------
    y : ndarray
        ``(n,)`` outcome on the scaled range.
    q_obs : ndarray
        ``(n,)`` initial regression at the observed dose, scaled.
    q_nodes : ndarray
        ``(n, K)`` initial regression at the quadrature doses, scaled.
    h_obs : ndarray
        ``(n,)`` clever covariate :math:`w(A)/\hat g(A \mid W)` at the observed dose.
    w_obs : ndarray
        ``(n,)`` the pair's weight :math:`w(A)` at the observed dose.
    w_nodes : ndarray
        ``(K,)`` the pair's weight at the quadrature doses.
    pair_weights : ndarray
        ``(K,)`` the pair's row of :attr:`QuadratureRule.weights`.
    row_weights : ndarray
        ``(n,)`` observation weights.
    floor : OutcomeFloor
        The interval a scaled regression is clipped into before the logit
        (:func:`resolve_dose_floor`).
    fluctuation : {"logistic", "linear"}
        The submodel.
    tol : float
        Tolerance on the mean weighted score.
    max_iter : int
        Newton steps allowed.

    Returns
    -------
    PairTarget
        The targeted plug-in and influence curve on the scaled outcome.
    """
    omega = np.asarray(row_weights, dtype=float)
    omega = omega / omega.mean()
    h_obs, _ = cap_score_weight(h_obs, omega)
    epsilon, score, converged = solve_fluctuation(
        y,
        q_obs,
        h_obs,
        w_obs,
        omega,
        floor=floor,
        fluctuation=fluctuation,
        tol=tol,
        max_iter=max_iter,
    )
    targeted_nodes = _fluctuate(q_nodes, w_nodes, epsilon, fluctuation, floor)
    integral = plug_in(targeted_nodes, pair_weights, omega)
    psi = float(np.mean(omega * integral))
    initial = starting_regression(q_obs, fluctuation, floor)
    curve = influence_curve(y, initial, h_obs, integral, psi, omega)
    return PairTarget(psi, curve, float(epsilon), score, converged)


def solve_fluctuation(
    y: FloatArray,
    q_obs: FloatArray,
    h_obs: FloatArray,
    w_obs: FloatArray,
    omega: FloatArray,
    *,
    floor: OutcomeFloor,
    fluctuation: Literal["logistic", "linear"] = "logistic",
    tol: float = 1e-10,
    max_iter: int = 100,
) -> tuple[float, float, bool]:
    r""":func:`target_pair`'s :math:`\varepsilon`, which reads the observed dose only.

    The covariate is :math:`w(A)` and the score weight :math:`H = w(A)/\hat g(A \mid W)`: the
    score is :math:`P_n \omega H\{Y - \bar Q_\varepsilon\}`, its derivative
    :math:`-P_n \omega H w \bar Q_\varepsilon(1 - \bar Q_\varepsilon)` (``"logistic"``) or
    :math:`-P_n \omega H w` (``"linear"``, solved in closed form).  :math:`H w = w^2/\hat g`
    is never negative, so the score is monotone in :math:`\varepsilon`.

    Parameters
    ----------
    y : ndarray
        ``(n,)`` outcome on the scaled range.
    q_obs : ndarray
        ``(n,)`` initial regression at the observed dose, scaled.
    h_obs : ndarray
        ``(n,)`` clever covariate at the observed dose, the score weight.
    w_obs : ndarray
        ``(n,)`` the pair's weight at the observed dose, the covariate.
    omega : ndarray
        ``(n,)`` observation weights normalised to mean one.
    floor : OutcomeFloor
        The interval a scaled regression is clipped into before the logit
        (:func:`resolve_dose_floor`).
    fluctuation : {"logistic", "linear"}
        The submodel.
    tol : float
        Tolerance on the mean weighted score.
    max_iter : int
        Newton steps allowed.

    Returns
    -------
    tuple
        ``(epsilon, score, converged)``.
    """
    epsilon = 0.0
    converged = False
    initial = h_obs * (y - _fluctuate(q_obs, w_obs, 0.0, fluctuation, floor))
    score = float(np.mean(omega * initial))
    # The score need only be small next to its own standard error; an absolute tolerance
    # alone can sit below float precision when the clever covariate is large (a small h).
    tol = max(tol, 1e-6 * float(np.sqrt(np.mean(omega * initial * initial) / y.size)))
    product = h_obs * w_obs
    if fluctuation == "linear":
        denominator = float(np.mean(omega * product))
        epsilon = score / denominator if denominator > 0.0 else 0.0
        fitted = _fluctuate(q_obs, w_obs, epsilon, fluctuation, floor)
        score = float(np.mean(omega * h_obs * (y - fitted)))
        converged = denominator > 0.0
    else:
        for _ in range(max_iter):
            fitted = _fluctuate(q_obs, w_obs, epsilon, fluctuation, floor)
            score = float(np.mean(omega * h_obs * (y - fitted)))
            if abs(score) <= tol:
                converged = True
                break
            information = float(np.mean(omega * product * fitted * (1.0 - fitted)))
            if information <= 0.0:
                break
            step = score / information
            # Halve the step until the absolute score falls, so a far start cannot overshoot.
            for _half in range(40):
                trial = _fluctuate(q_obs, w_obs, epsilon + step, fluctuation, floor)
                trial_score = float(np.mean(omega * h_obs * (y - trial)))
                if abs(trial_score) < abs(score):
                    break
                step *= 0.5
            epsilon += step
        else:
            fitted = _fluctuate(q_obs, w_obs, epsilon, fluctuation, floor)
            score = float(np.mean(omega * h_obs * (y - fitted)))
            converged = abs(score) <= tol
        if converged:
            # The logits carry no clip, so a cell without events can end at a small score.
            carrying = w_obs != 0.0
            fitting = np.divide(omega * h_obs, w_obs, out=np.zeros_like(omega), where=carrying)
            converged = finite_root(
                w_obs[:, None],
                y,
                fitting,
                _fluctuate(q_obs, w_obs, 0.0, fluctuation, floor),
                _fluctuate(q_obs, w_obs, epsilon, fluctuation, floor),
            )
    return float(epsilon), score, converged


def node_kish(rows: int, pair_weights: FloatArray, inverse_sum: float) -> float:
    r"""The node Kish effective size of one pair in one stratum.

    :math:`n\,(\int_D |w|)^2 / P_n \int_D w^2/\hat g(\cdot \mid W)`, the population Kish
    size :math:`n\,(E|H|)^2/E H^2` of the clever covariate written as integrals over the dose
    interval, so it reads the fitted density at the quadrature nodes and not the sampled
    doses.  Rows count equally.  The sample Kish of :math:`H` at the observed doses runs high
    under a heavy-tailed :math:`H`, because a sample rarely holds the rows that set
    :math:`E H^2`; the node Kish integrates over them.

    Parameters
    ----------
    rows : int
        Rows in the stratum, :math:`n`.
    pair_weights : ndarray
        ``(K,)`` the pair's row of :attr:`QuadratureRule.weights`, :math:`m_k w(a_k)`.
    inverse_sum : float
        :math:`\sum_i \sum_k m_k w(a_k)^2/\hat g(a_k \mid W_i)` over the stratum's rows,
        the pair's weights times :math:`w(a_k)/\hat g(a_k \mid W_i)` summed.

    Returns
    -------
    float
        The node Kish size; zero when the sum is not positive.
    """
    if inverse_sum <= 0.0:
        return 0.0
    total = float(np.abs(pair_weights).sum())
    return float(rows) * float(rows) * total * total / float(inverse_sum)


def inverse_density(g: FloatArray) -> FloatArray:
    r""":math:`1/\hat g`, zero where the density is not positive (such a used node refuses)."""
    return np.divide(1.0, g, out=np.zeros_like(g), where=g > 0.0)


def support_from(
    h_obs: FloatArray,
    g_obs: FloatArray,
    weight_obs: FloatArray,
    node_minimum: float | None,
    kish: float,
) -> _PairSupport:
    """One pair's support: loaded rows, node and sample Kish, least density, largest covariate."""
    loaded = weight_obs != 0.0
    rows = int(loaded.sum())
    absolute = np.abs(h_obs)
    total = float(absolute.sum())
    squares = float((h_obs * h_obs).sum())
    sample = total * total / squares if squares > 0.0 else 0.0
    densities = [float(g_obs[loaded].min())] if rows else []
    if node_minimum is not None:
        densities.append(node_minimum)
    smallest = float(min(densities)) if densities else float("nan")
    largest = float(absolute.max()) if absolute.size else 0.0
    return _PairSupport(rows, kish, sample, smallest, largest)
