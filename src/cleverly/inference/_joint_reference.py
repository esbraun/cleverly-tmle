r"""The reference of a joint Wald test of projection coefficients (X319).

The statistic :math:`T^2 = b^\top S^{-1} b` reads an estimated covariance :math:`S`.  Its
chi-square reference takes :math:`S` as known, which errs by more as the number ``q`` of terms
grows, because the smallest directions of :math:`S` are the ones that inflate :math:`T^2`.

Let :math:`\Gamma_g` be the working variance of unit :math:`g` for *all* the coefficients of the fit
and :math:`G_g = \Gamma^{-1/2} \Gamma_g \Gamma^{-1/2}`, so that :math:`\sum_g G_g = I`.  With unit
totals :math:`u_g \sim N(0, G_g)` and :math:`t = \sum_g u_g`, the corrected totals are
:math:`(I - G_g)^{-1/2}(u_g - G_g t)`.  The tested terms are :math:`A t`, where :math:`A` has
orthonormal rows, and :math:`S` is the sum of the squares of :math:`A` times the corrected totals.
A coefficient that is fitted and not tested, such as the intercept, takes a share of every unit's
residual, so the draws hold it too.  :math:`S` does not depend on :math:`t`, so with :math:`w`
uniform on the unit sphere of the tested terms

.. math::

    p = E\big[ P\{\chi^2_q > T^2 / (w^\top S^{-1} w)\} \big].

``docs/technical-reference/inference.md``, "Joint test of projection coefficients", states the
rule and its limits.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.stats import chi2

from .._typing import BoolArray, FloatArray
from ..fluctuation import node_arms
from ._projection_leverage import DecidingDesign

__all__ = ["JointPValue", "joint_p_value"]

#: The trace of ``G_g`` below which a unit enters ``S`` by its expectation.  The traces sum to
#: ``q``, so at most ``250 q`` units are drawn.
SMALL_UNIT = 4e-3

#: Matrices drawn at first: the larger number when at most :data:`FEW_UNITS` units are drawn.
FEW_UNITS = 250
DRAWS_FEW_UNITS = 20_000
DRAWS_MANY_UNITS = 5_000

#: Directions ``w`` read against each drawn matrix.
DIRECTIONS = 8

#: Matrices per block, where the tile budget (``node_arms.TILE_BYTES``) allows that many.
BLOCK_DRAWS = 250

#: The relative standard error at which a p-value is resolved.
RESOLVED_ERROR = 0.2

#: How often the draws double while the p-value is not resolved.
DOUBLINGS = 4

#: A bound under this value ends the draws: a smaller one would not change a reading.
SMALL_BOUND = 1e-3

#: The probability with which the reported bound fails, shared by the looks the rule can take.
BOUND_ERROR = 0.01

#: The share of a direction that one unit holds above which the unit alone sets it.
_ALONE = 1e-10

#: The relative eigenvalue below which the working variance has no spread in a direction.
_SINGULAR = 1e-12

_SEED = 319


class JointPValue(NamedTuple):
    """A p-value, and whether it is an upper bound because the draws do not resolve it."""

    value: float
    is_bound: bool


def _semidefinite_root(matrix: FloatArray) -> FloatArray:
    values, vectors = np.linalg.eigh(matrix)
    return np.asarray((vectors * np.sqrt(np.clip(values, 0.0, None))) @ vectors.T, dtype=float)


class _CovarianceLaw:
    """Draws of ``w' S^-1 w`` for the units of one split.

    Parameters
    ----------
    large : ndarray
        The ``(K, r, r)`` matrices ``G_g`` of the units that are drawn.
    rest : ndarray
        The ``(r, r)`` sum of the others.
    tested : ndarray
        The ``(q, r)`` orthonormal rows ``A`` that give the tested terms.
    """

    def __init__(self, large: FloatArray, rest: FloatArray, tested: FloatArray) -> None:
        values, vectors = np.linalg.eigh(large)
        values = np.clip(values, 0.0, 1.0)
        turned = np.swapaxes(vectors, 1, 2)
        left = 1.0 - values
        # A direction that a unit alone sets has a fitted total of 0, and no factor revives it.
        lift = np.where(left > _ALONE, 1.0 / np.sqrt(np.maximum(left, _ALONE)), 0.0)
        self._large = large
        self._tested = tested
        self._rest = tested @ rest @ tested.T
        self._root = (vectors * np.sqrt(values)[:, None, :]) @ turned
        self._lift = (vectors * lift[:, None, :]) @ turned @ tested.T
        # Every term can rest on the drawn units, so this root is semidefinite only.
        self._rest_root = _semidefinite_root(rest)
        self._generator = np.random.default_rng(_SEED)
        count, size = large.shape[0], rest.shape[0]
        held = 4 * count * size + 2 * size**2 + DIRECTIONS * size
        self._block = min(BLOCK_DRAWS, max(1, node_arms.TILE_BYTES // (8 * held)))

    def averages(self, statistic: float, draws: int) -> FloatArray:
        """For each of ``draws`` new matrices, the mean chi-square tail over its directions."""
        size, width = self._tested.shape
        out = []
        for start in range(0, draws, self._block):
            count = min(self._block, draws - start)
            normal = self._generator.normal
            totals = normal(size=(self._large.shape[0], count, width)) @ self._root
            whole = totals.sum(axis=0) + normal(size=(count, width)) @ self._rest_root
            lifted = (totals - whole @ self._large) @ self._lift
            covariance = self._rest + lifted.transpose(1, 2, 0) @ lifted.transpose(1, 0, 2)
            values, vectors = np.linalg.eigh(covariance)
            # A singular matrix puts the statistic anywhere, so its tail probability is near 1.
            values = np.maximum(values, np.finfo(float).eps * np.maximum(values[:, -1:], 1.0))
            w = normal(size=(count, DIRECTIONS, size))
            w /= np.linalg.norm(w, axis=2, keepdims=True)
            inflation = np.sum((w @ vectors) ** 2 / values[:, None, :], axis=2)
            out.append(chi2.sf(statistic / inflation, size).mean(axis=1))
        return np.concatenate(out)


def _resolved(averages: FloatArray) -> bool:
    """Whether the standard error of the mean is at most :data:`RESOLVED_ERROR` of it.

    The averages are divided by their largest first: the squares of tiny tails underflow, and
    the error would then read as 0.
    """
    top = float(averages.max())
    if not top > 0.0:
        return False
    scaled = averages / top
    error = float(np.std(scaled, ddof=1)) / math.sqrt(scaled.size)
    return error <= RESOLVED_ERROR * float(scaled.mean())


def _upper_bound(averages: FloatArray) -> float:
    r"""The empirical Bernstein upper bound of a mean of values in ``[0, 1]``.

    It holds at any law, where the mean plus two standard errors does not: the mean can rest on
    rare draws, and a run that misses them has a small error too.
    """
    log = math.log(2.0 * (DOUBLINGS + 1) / BOUND_ERROR)
    count = averages.size
    variance = float(np.var(averages, ddof=1))
    bound = (
        float(averages.mean())
        + math.sqrt(2.0 * variance * log / count)
        + 7.0 * log / (3.0 * (count - 1))
    )
    return min(bound, 1.0)


def _whitened(
    design: DecidingDesign, coefficients: FloatArray
) -> tuple[FloatArray, FloatArray, BoolArray]:
    """The maps to whitened terms, and the units large enough to draw.

    Returns
    -------
    tuple of ndarray
        The ``(r, p)`` map from the coefficients of the fit to ``r`` terms whose working variance is
        ``I``, the ``(q, r)`` orthonormal rows that give the tested terms from them, and whether
        each unit has a trace above :data:`SMALL_UNIT` in the tested terms.

    Raises
    ------
    numpy.linalg.LinAlgError
        When the working variance of the tested terms is singular.
    """
    units = design.units
    total = units.total()
    spreads = np.sqrt(np.clip(np.diag(total), 0.0, None))
    scale = np.where(spreads > 0.0, spreads, 1.0)
    values, vectors = np.linalg.eigh(total / np.outer(scale, scale))
    # A fitted direction without variance moves nothing, and the tested terms may not need it.
    kept = values > _SINGULAR * values[-1]
    root = np.sqrt(values[kept])
    white = (vectors[:, kept] / root).T / scale
    back = coefficients @ (scale[:, None] * vectors[:, kept] * root)
    spread = np.sqrt(np.sum(back**2, axis=1))
    # Against the variance the term would have if its coefficients were uncorrelated: a term
    # whose variance cancels leaves rounding error.
    apart = np.sqrt(np.sum((coefficients * spreads) ** 2, axis=1))
    if not np.all((apart > 0.0) & (spread > np.sqrt(_SINGULAR) * apart)):
        raise np.linalg.LinAlgError("a tested term has no working variance")
    back = back / spread[:, None]
    shared = back @ back.T
    if np.linalg.eigvalsh(shared)[0] <= _SINGULAR:
        raise np.linalg.LinAlgError("the tested terms repeat one another")
    tested = np.linalg.solve(np.linalg.cholesky(shared), back)
    sizes = units.quadratic(tested @ white).sum(axis=1)
    return white, np.asarray(tested, dtype=float), np.asarray(sizes > SMALL_UNIT, dtype=bool)


def joint_p_value(
    statistic: float, design: DecidingDesign, coefficients: FloatArray
) -> JointPValue:
    """The p-value of a joint Wald statistic, read against its own law.

    Parameters
    ----------
    statistic : float
        The statistic, less any margin of a stopping rule.
    design : DecidingDesign
        The working variances of the split's units.
    coefficients : ndarray
        The ``(q, p)`` tested combinations.

    Returns
    -------
    JointPValue
        The chi-square's own p-value where no unit is large enough to draw, and never less than
        it.  An upper bound where the draws do not resolve the p-value.

    Raises
    ------
    numpy.linalg.LinAlgError
        When the working variance of the terms is singular.
    """
    size = coefficients.shape[0]
    plain = float(chi2.sf(statistic, size))
    white, tested, drawn = _whitened(design, coefficients)
    if math.isnan(statistic) or not drawn.any():
        return JointPValue(plain, False)
    large = white @ design.units.matrices(np.flatnonzero(drawn)) @ white.T
    law = _CovarianceLaw(large, np.eye(white.shape[0]) - large.sum(axis=0), tested)
    draws = DRAWS_FEW_UNITS if large.shape[0] <= FEW_UNITS else DRAWS_MANY_UNITS
    averages = law.averages(statistic, draws)
    for _ in range(DOUBLINGS):
        if _resolved(averages) or _upper_bound(averages) < SMALL_BOUND:
            break
        averages = np.concatenate([averages, law.averages(statistic, averages.size)])
    resolved = _resolved(averages)
    value = float(averages.mean()) if resolved else _upper_bound(averages)
    return JointPValue(max(value, plain), not resolved and value > plain)
