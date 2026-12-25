"""Recover missed roots of the bounded binary mechanism equation.

The search minimizes the integral of the clipped logistic score. Its gradient
is minus the score, including the constant contributions from pinned rows.
Exact directional minimization needs only this gradient, so we never subtract
nearly equal values of the primitive or use the endpoint likelihood as a loss.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from heapq import merge
from math import fsum

import numpy as np
from scipy.special import expit, logit

from .._typing import BoolArray, FloatArray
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
    remote = np.any(np.isposinf(knots))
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
    elif not remote:
        # Every moving row has reached its final bound. A rounded positive
        # tail cannot improve by doubling the step on this plateau.
        return sign * lo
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


def _plateau_probes(
    response: FloatArray,
    predictor: FloatArray,
    slope: FloatArray,
    mass: FloatArray,
    bounds: tuple[float, float],
    step: float,
) -> Iterator[float]:
    """Find plateaus a tight directional search may have passed or undershot."""
    moving = slope != 0
    b = slope[moving]
    t = predictor[moving]
    a = response[moving]
    wb = mass[moving] * b
    noise = 8 * _EPS * fsum(abs(wb))
    initial = fsum(wb * (a - np.clip(expit(t), *bounds)))
    sign = 1.0 if step >= 0 else -1.0
    forward = _oriented_probes(a, t, b, wb, bounds, noise, sign, step)
    if abs(initial) <= noise:
        # Normalization can erase or reverse the sign of the original score.
        # Compare both rays by distance, even when _line returned zero.
        reverse = _oriented_probes(a, t, b, wb, bounds, noise, -sign, 0.0)
        yield from merge(forward, reverse, key=abs)
    elif step != 0:
        yield from forward


def _oriented_probes(
    a: FloatArray,
    t: FloatArray,
    b: FloatArray,
    wb: FloatArray,
    bounds: tuple[float, float],
    noise: float,
    sign: float,
    step: float,
) -> Iterator[float]:
    """Probe successive plateau entrances along a single ray."""
    b, wb = sign * b, sign * wb
    lower, upper = bounds
    first = (logit(lower) - t) / b
    second = (logit(upper) - t) / b
    # The gaps in the union of free intervals are exactly the plateaus.
    # Sorting starts and tracking the furthest end also handles nested intervals.
    starts = np.minimum(first, second)
    order = np.argsort(starts)
    ends = np.maximum.accumulate(np.maximum(first, second)[order])
    following = np.append(starts[order[1:]], np.inf)
    gaps = (ends > 0) & (ends < following)
    if not np.any(gaps):
        return
    edges, exits = ends[gaps], following[gaps]
    before = wb * (a - np.where(b > 0, lower, upper))
    after = wb * (a - np.where(b > 0, upper, lower))

    def pinned_score(edge: float) -> float:
        return fsum(np.where(starts <= edge, after, before))

    # These scores decrease monotonically. Locate the roundoff band without
    # evaluating all rows at every gap, including knots skipped by _line.
    left, right = 0, len(edges)
    while left < right:
        mid = (left + right) // 2
        if pinned_score(edges[mid]) > noise:
            left = mid + 1
        else:
            right = mid
    checked_step = step == 0
    for edge, end in zip(edges[left:], exits[left:], strict=True):
        if pinned_score(edge) < -noise:
            break
        # A small negative rounding error can put the tight crossing just
        # before a plateau. Keep the closer step if it already solves the fit.
        if edge > abs(step) and not checked_step:
            yield step
            checked_step = True
        yield sign * float(edge)
        for inner in (np.nextafter(edge, end), edge * (1 + 16 * _EPS), edge + (end - edge) / 2):
            if edge < inner < end:
                yield sign * float(inner)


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
    target: float,
    tol: float,
    verified: Callable[[FloatArray], bool],
) -> FloatArray | None:
    """Solve a block with the full sample normalization."""
    size = x.shape[1]
    theta = np.zeros(size)
    t = offset
    p = np.clip(expit(t), *bounds)
    score = x.T @ (mass * (a - p))
    plateau_root = False

    def advance(direction: FloatArray) -> bool:
        nonlocal theta, t, p, score, plateau_root
        magnitude = np.max(abs(direction))
        if not np.isfinite(magnitude) or magnitude == 0:
            return False
        direction = direction / magnitude
        slope = x @ direction
        if not np.isfinite(slope).all():
            return False
        step = _line(a, t, slope, mass, bounds, target)
        for probe in _plateau_probes(a, t, slope, mass, bounds, step):
            candidate = theta + probe * direction
            if verified(candidate):
                theta = candidate
                plateau_root = True
                return True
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
        nonlocal theta
        if plateau_root:
            return True
        # The refinement target can be below roundoff in scaled units.
        # Test the actual mapped equation before taking another step.
        if not np.all(abs(score) <= tol):
            return False
        if verified(theta):
            return True
        # Mapping a knot back can put a pinned row just inside the bounds.
        # Probe both neighbors and a short distance inside a possible plateau.
        for nearby in (
            np.nextafter(theta, 0.0),
            np.nextafter(theta, np.where(theta == 0, 0.0, np.copysign(np.inf, theta))),
            theta * (1 + 16 * _EPS),
        ):
            if verified(nearby):
                theta = nearby
                return True
        return False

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
    *,
    require_gradient: bool = False,
    qualify: Callable[[FloatArray], bool] | None = None,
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
        if require_gradient:
            limits = np.minimum(limits, tol / scale)
        a, o = response[positive], offset[positive]

        def verified(candidate: FloatArray, columns: BoolArray) -> bool:
            # Evaluate the full arrays to match the reduction order and
            # divisor of the reported score, even for a disconnected block.
            if not np.isfinite(candidate).all():
                return False
            predictor = offset + design @ candidate
            if not np.isfinite(predictor).all():
                return False
            p = np.clip(expit(predictor), *bounds)
            scaled = x.T @ (mass * (a - p[positive]))
            original = score_columns(response, p, design, weights, np.ones_like(positive))
            if require_gradient:
                gradient = design.T @ (weights * (response - p))
                if not np.all(abs(gradient[columns]) / weights.sum() <= tol):
                    return False
            return bool(
                np.all(abs(scaled[columns]) <= tol) and np.all(abs(original[columns]) <= tol)
            )

        def solve_block(
            rows: BoolArray,
            columns: BoolArray,
            certificate: Callable[[FloatArray], bool] | None = None,
        ) -> bool:
            def check_block(theta: FloatArray) -> bool:
                candidate = epsilon.copy()
                candidate[columns] = theta / scale[columns]
                return verified(candidate, columns) and (
                    certificate is None or certificate(candidate)
                )

            try:
                theta = _solve(
                    a[rows],
                    o[rows],
                    x[rows][:, columns],
                    mass[rows],
                    bounds,
                    float(np.min(limits[columns])),
                    tol,
                    check_block,
                )
            except _Separated:
                return False
            if theta is None:
                return False
            epsilon[columns] = theta / scale[columns]
            return True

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
            if not solve_block(rows, columns):
                return None
            pending[columns] = False

        # The extra test may couple columns across disconnected supports.
        # Only the assembled coefficient is a candidate for that test.
        if not verified(epsilon, np.ones_like(active)):
            return None
    if qualify is None or qualify(epsilon):
        return epsilon
    if not np.any(active):
        return None

    # A small moment can leave a large correction in the design span.
    # Retry from zero with all active columns so even a plateau probe
    # must pass the certificate on the complete coefficient.
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        epsilon = np.zeros_like(epsilon)
        if not solve_block(np.any(support, axis=1), active, qualify):
            return None
        if not verified(epsilon, np.ones_like(active)):
            return None
    return epsilon if qualify(epsilon) else None
