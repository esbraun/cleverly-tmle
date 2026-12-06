"""Beta quantiles that are checked against the distribution function.

SciPy's inverse regularized incomplete beta function (behind ``scipy.stats.beta.ppf`` and
``scipy.special.betaincinv``) returns isolated wrong values for some large shape parameters:
under SciPy 1.18, ``beta.ppf(0.99, 1000, 20201)`` gives 0.125 where the quantile is 0.0506, and
``beta.cdf`` of the returned value is 1. A Clopper-Pearson endpoint is such a quantile, so a wrong
value would move an exact binomial bound and could flip the reading built on it.

:func:`beta_quantile` is the one place this code base takes a beta quantile. It keeps SciPy's
value wherever ``beta.cdf`` of that value returns the requested level, and re-solves
``beta.cdf(x) = q`` on ``[0, 1]`` by bracketing wherever it does not.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import optimize, stats

__all__ = ["beta_quantile"]

#: How far ``beta.cdf`` of a returned quantile may sit from its level before it is re-solved.
#: A correct double-precision quantile of any shape this code base uses lands within about
#: 1e-13 of its level, and the wrong values SciPy returns miss it by far more.
QUANTILE_CHECK = 1e-9


def beta_quantile(q: Any, a: Any, b: Any) -> Any:
    """``scipy.stats.beta.ppf(q, a, b)``, re-solved wherever ``beta.cdf`` disagrees with ``q``.

    Each finite quantile at a level strictly inside ``(0, 1)`` is checked: where
    ``|beta.cdf(x, a, b) - q|`` exceeds :data:`QUANTILE_CHECK`, ``x`` is replaced by the root of
    ``beta.cdf(x, a, b) - q`` that Brent's method brackets on ``[0, 1]``. The replacement is kept
    only when it meets the level more closely than SciPy's value did.

    Parameters
    ----------
    q : array_like
        The lower-tail probability.
    a : array_like
        The first shape parameter.
    b : array_like
        The second shape parameter.

    Returns
    -------
    numpy.ndarray or numpy.float64
        The quantiles, broadcast as ``beta.ppf`` broadcasts its arguments, with the same ``nan``
        for an invalid argument (a non-positive shape, or a level outside ``[0, 1]``). A scalar
        call returns a NumPy scalar.
    """
    q_arr, a_arr, b_arr = np.broadcast_arrays(
        np.asarray(q, dtype=float), np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    )
    shape = q_arr.shape
    q_flat, a_flat, b_flat = q_arr.reshape(-1), a_arr.reshape(-1), b_arr.reshape(-1)
    with np.errstate(invalid="ignore"):
        value = np.array(stats.beta.ppf(q_flat, a_flat, b_flat), dtype=float).reshape(-1)
        checked = (a_flat > 0) & (b_flat > 0) & (q_flat > 0) & (q_flat < 1)
        miss = np.zeros_like(checked)
        miss[checked] = ~(
            np.abs(
                stats.beta.cdf(value[checked], a_flat[checked], b_flat[checked]) - q_flat[checked]
            )
            <= QUANTILE_CHECK
        )
    for index in np.flatnonzero(miss):
        level, p, r = float(q_flat[index]), float(a_flat[index]), float(b_flat[index])
        root = optimize.brentq(
            lambda x, level=level, p=p, r=r: float(stats.beta.cdf(x, p, r)) - level,
            0.0,
            1.0,
            xtol=1e-300,
            maxiter=500,
        )
        before = value[index]
        before_gap = (
            abs(float(stats.beta.cdf(before, p, r)) - level) if np.isfinite(before) else np.inf
        )
        if abs(float(stats.beta.cdf(root, p, r)) - level) < before_gap:
            value[index] = root
    out = value.reshape(shape)
    return out[()] if out.ndim == 0 else out
