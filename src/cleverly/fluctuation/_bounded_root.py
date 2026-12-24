"""Recover missed roots of the bounded binary mechanism equation.

The search minimizes the integral of the clipped logistic score. Its gradient
is minus the score, including the constant contributions from pinned rows.
Exact directional minimization needs only this gradient, so we never subtract
nearly equal values of the primitive or use the endpoint likelihood as a loss.
"""

from __future__ import annotations

from math import fsum

import numpy as np
from scipy.special import expit, logit

from .._typing import FloatArray
from ._score import score_columns

_EPS = np.finfo(float).eps
_MAX = np.finfo(float).max
_BFGS_PER_COLUMN = 100
_RESTARTS = 20


class _Separated(Exception):
    """A projected target exceeds the largest moment allowed by the bounds."""


def _line(
    response: FloatArray,
    predictor: FloatArray,
    slope: FloatArray,
    mass: FloatArray,
    bounds: tuple[float, float],
    tol: float,
) -> float:
    """Find the first zero in the descent direction, returning zero on a stall."""
    moving = slope != 0
    t, b = predictor[moving], slope[moving]
    a, wb = response[moving], mass[moving] * b
    lower, upper = bounds

    def score(step: float) -> float:
        trial = t + step * b
        if not np.isfinite(trial).all():
            # Exclude this endpoint and bisect back into the finite interval.
            return -np.inf
        p = np.clip(expit(trial), lower, upper)
        return fsum(wb * (a - p))

    initial = score(0.0)
    if initial == 0:
        return 0.0
    sign = 1.0 if initial > 0 else -1.0
    b, wb = sign * b, sign * wb
    tail = wb * (a - np.where(b > 0, upper, lower))
    # Do not diagnose separation from last-bit product or summation errors.
    if fsum(tail) > 8 * _EPS * fsum(abs(tail)):
        raise _Separated

    # Tight directional solves keep small components visible in coupled fits.
    noise = 4 * _EPS * fsum(abs(wb))
    goal = min(tol, noise)
    knots = np.unique(np.concatenate(((logit(lower) - t) / b, (logit(upper) - t) / b)))
    knots = knots[(knots > 0) & np.isfinite(knots)]
    lo, left = 0.0, abs(initial)
    start, end = 0, len(knots)
    while start < end:
        mid = (start + end) // 2
        u = float(knots[mid])
        value = score(u)
        if value > goal:
            lo, left = u, value
            start = mid + 1
        else:
            end = mid

    if start < len(knots):
        hi = float(knots[start])
        right = score(hi)
    else:
        # A remote breakpoint can overflow. Doubling from at least one spans
        # the finite positive exponents in at most 1025 evaluations.
        hi = float(np.nextafter(lo, np.inf))
        if not np.isfinite(hi):
            return sign * lo
        right = score(hi)
        while right > goal and hi < _MAX:
            lo, left = hi, right
            hi = min(max(1.0, 2 * hi), _MAX)
            right = score(hi)

    if abs(right) <= goal:
        # Rounding at the entry knot of a zero plateau can leave the score
        # just above the target there. Prefer its near edge to the exit knot.
        if lo > 0:
            for inner in (np.nextafter(lo, hi), lo + 0.5 * (hi - lo)):
                if inner < hi and abs(score(inner)) <= goal:
                    return sign * float(inner)
        return sign * hi
    if right > 0:
        return sign * hi if right <= max(noise, tol) else 0.0

    # Every other iteration bisects. 2150 halvings suffice even from the
    # largest binary64 interval down to adjacent subnormals.
    for i in range(4300):
        if np.nextafter(lo, hi) >= hi:
            break
        fraction = 0.5 if i % 2 else left / (left - right)
        u = lo + fraction * (hi - lo)
        if not lo < u < hi:
            u = lo + 0.5 * (hi - lo)
        value = score(u)
        if abs(value) <= goal:
            return sign * u
        if value > 0:
            lo, left = u, value
        else:
            hi, right = u, value
    if not np.isfinite(right) and left > tol:
        return 0.0
    return sign * (lo if left < -right else hi)


def _update(inverse: FloatArray, step: FloatArray, change: FloatArray) -> FloatArray:
    """Apply inverse BFGS when curvature reliably preserves positive definiteness."""
    curvature = step @ change
    scale = np.linalg.norm(step) * np.linalg.norm(change)
    identity = np.eye(len(step))
    if not np.isfinite(scale) or curvature <= np.sqrt(_EPS) * scale:
        return identity
    transform = identity - np.outer(step, change) / curvature
    candidate = transform @ inverse @ transform.T + np.outer(step, step) / curvature
    if not np.isfinite(candidate).all():
        return identity
    return 0.5 * candidate + 0.5 * candidate.T


def _solve(
    a: FloatArray,
    offset: FloatArray,
    x: FloatArray,
    mass: FloatArray,
    bounds: tuple[float, float],
    limits: FloatArray,
) -> FloatArray | None:
    """Solve a connected block with the full sample normalization."""
    size = x.shape[1]
    theta = np.zeros(size)
    t = offset
    p = np.clip(expit(t), *bounds)
    score = x.T @ (mass * (a - p))
    tol = float(np.min(limits))

    def advance(direction: FloatArray) -> bool:
        nonlocal theta, t, p, score
        magnitude = np.max(abs(direction))
        if not np.isfinite(magnitude) or magnitude == 0:
            return False
        direction = direction / magnitude
        slope = x @ direction
        if not np.isfinite(slope).all():
            return False
        step = _line(a, t, slope, mass, bounds, tol)
        proposal = theta + step * direction
        if not np.isfinite(proposal).all() or np.array_equal(proposal, theta):
            return False
        trial = offset + x @ proposal
        if not np.isfinite(trial).all():
            return False
        theta, t = proposal, trial
        p = np.clip(expit(t), *bounds)
        score = x.T @ (mass * (a - p))
        return True

    def solved() -> bool:
        return bool(np.all(abs(score) <= limits))

    if solved():
        return theta
    identity = np.eye(size)
    if size == 1:
        advance(identity[0])
        return theta if solved() else None

    inverse = identity
    remaining = _BFGS_PER_COLUMN * size
    for attempt in range(_RESTARTS + 1):
        while remaining:
            remaining -= 1
            direction = inverse @ score
            descent = direction @ score
            if not np.isfinite(descent) or descent <= 0:
                inverse = identity
                direction = score
            previous, before = theta, score
            if not advance(direction):
                break
            if solved():
                return theta
            inverse = _update(inverse, theta - previous, before - score)
        if attempt == _RESTARTS:
            break

        previous = theta
        for axis in identity:
            advance(axis)
            if solved():
                return theta
        # Pinned rows affect the gradient even when the free Hessian loses rank.
        free = (p > bounds[0]) & (p < bounds[1])
        if np.any(free):
            variance = mass[free] * p[free] * (1 - p[free])
            hessian = x[free].T @ (variance[:, None] * x[free])
            try:
                polish = np.linalg.lstsq(hessian, score, rcond=None)[0]
            except np.linalg.LinAlgError:
                polish = np.zeros(size)
            if np.isfinite(polish).all() and polish @ score > 0:
                advance(polish)
                if solved():
                    return theta
        if np.array_equal(previous, theta):
            break
        inverse = identity
    return None


def recover_bounded_root(
    response: FloatArray,
    offset: FloatArray,
    design: FloatArray,
    weights: FloatArray,
    bounds: tuple[float, float],
    tol: float,
) -> FloatArray | None:
    """Return a verified coefficient in original units, or None on a miss."""
    positive = weights > 0
    epsilon = np.zeros(design.shape[1])
    if not np.any(positive):
        return epsilon
    if not np.isfinite(design).all() or not np.isfinite(offset).all():
        return None

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        # Unit total mass is equivalent to mean-one weights and divisor n.
        w = weights[positive]
        relative = w / np.max(w)
        total = relative.sum()
        mass = relative / total
        h = design[positive]
        scale = np.max(abs(h), axis=0)
        active = scale > 0
        x = h / np.where(active, scale, 1.0)
        limits = np.minimum(tol, (tol / scale) * (len(weights) / total) / np.max(w))
        a, o = response[positive], offset[positive]

        # Expand through shared positive-weight rows until the block closes.
        support = h != 0
        pending = active.copy()
        while np.any(pending):
            columns = np.zeros_like(active)
            columns[np.argmax(pending)] = True
            while True:
                rows = np.any(support[:, columns], axis=1)
                linked = np.any(support[rows], axis=0)
                if np.array_equal(columns, linked):
                    break
                columns = linked
            try:
                theta = _solve(
                    a[rows], o[rows], x[rows][:, columns], mass[rows], bounds, limits[columns]
                )
            except _Separated:
                return None
            if theta is None:
                return None
            epsilon[columns] = theta / scale[columns]
            pending[columns] = False

        if not np.isfinite(epsilon).all():
            return None
        predictor = offset + design @ epsilon
        if not np.isfinite(predictor).all():
            return None
        p = np.clip(expit(predictor), *bounds)
        scaled = x.T @ (mass * (a - p[positive]))
        original = score_columns(response, p, design, weights, np.ones_like(positive))
        if np.all(abs(scaled) <= tol) and np.all(abs(original) <= tol):
            return epsilon
    return None
