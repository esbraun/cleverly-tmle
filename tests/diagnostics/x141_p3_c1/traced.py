"""The two inner Newton solvers of the pre-node fluctuation, copied with every decision recorded.

X141 part 3, C1 (plan section 5). :func:`traced_newton_logistic` is
:func:`cleverly.fluctuation.iterative._newton_logistic` and :func:`traced_newton` is
:func:`cleverly.fluctuation._stacked._newton`, line for line, except that each comparison that
steers the solve appends an :class:`Event` to :data:`EVENTS`: the statistic, the threshold it is
compared with, and the decision taken. The C1 hook runs a solve twice, once with the shipped
function and once with the traced copy patched in, and requires the two results to be identical,
so the events describe the solve that the fit used. ``tests/unit/test_x141_p3_traced.py`` pins
the copies to the shipped functions' source and checks them bit for bit.

An event's ``kind`` is one of:

- ``gradient``: ``max|g| / total_weight <= tol`` (stop, converged);
- ``condition``: the Hessian's condition number against ``1 / _ILL_CONDITIONED`` (sticky
  ``singular_hessian``); ``decision`` is True when the Hessian is flagged;
- ``search``: one backtracking trial, its statistic ``candidate - (loglik - slack)`` against 0
  (accept);
- ``step``: ``max|scale * step| <= tol`` (stop, converged).

The outer loop's decisions are read from the returned ``Fluctuation`` (``trace`` against
``tol``) and from the steps these copies return, which the hook records as ``outer_step``
events: ``max|step| <= tol`` when the inner solve converged.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import numpy as np

from cleverly.fluctuation import _stacked
from cleverly.fluctuation import iterative as _iterative
from cleverly.fluctuation._score import quasi_loglik
from cleverly.fluctuation.iterative import NewtonDetail, _solve_step
from cleverly.utils.bounds import expit

__all__ = ["EVENTS", "Event", "shipped_sources", "traced_newton", "traced_newton_logistic"]


@dataclass(frozen=True)
class Event:
    """One decision: its kind, where it fell, its statistic, its threshold and the outcome."""

    kind: str
    outer: int
    inner: int
    trial: int
    statistic: float
    threshold: float
    decision: bool
    #: The size a rounding gap in ``statistic`` is relative to: ``max(1, |loglik|)`` for a
    #: search margin (its threshold is 0), ``|threshold|`` otherwise.
    scale: float


#: The events of the solve being traced, in order; the hook clears it before each solve.
EVENTS: list[Event] = []
#: The outer iteration the next inner call belongs to (set by the hook's counter).
_OUTER = {"index": 0}


def _event(
    kind: str,
    inner: int,
    trial: int,
    statistic: float,
    threshold: float,
    decision: bool,
    scale: float | None = None,
) -> None:
    size = abs(float(threshold)) if scale is None else float(scale)
    EVENTS.append(
        Event(
            kind, _OUTER["index"], inner, trial, float(statistic), float(threshold), decision, size
        )
    )


def _observe(detail: NewtonDetail, hessian: np.ndarray, inner: int) -> None:
    detail.observe(hessian)
    threshold = 1.0 / _iterative._ILL_CONDITIONED
    condition = detail.hessian_condition
    flagged = not np.isfinite(condition) or condition > threshold
    _event("condition", inner, 0, condition, threshold, bool(flagged))


def traced_newton_logistic(x, y, offset, weights, *, max_iter=50, tol=1e-12):
    """``iterative._newton_logistic``, its decisions recorded."""
    _OUTER["index"] += 1
    k = x.shape[1]
    epsilon = np.zeros(k)
    detail = NewtonDetail()
    if x.size == 0 or np.allclose(x, 0.0):
        return epsilon, True, detail

    total_weight = weights.sum()
    if total_weight <= 0:
        return epsilon, True, detail

    loglik = quasi_loglik(y, expit(offset), weights)
    detail.loglik = loglik
    for inner in range(max_iter):
        eta = offset + x @ epsilon
        p = expit(eta)
        gradient = x.T @ (weights * (y - p))
        statistic = np.max(np.abs(gradient)) / total_weight
        _event("gradient", inner, 0, statistic, tol, bool(statistic <= tol))
        if statistic <= tol:
            return epsilon, True, detail

        detail.iterations += 1
        variance = weights * p * (1.0 - p)
        hessian = x.T @ (x * variance[:, None])
        _observe(detail, hessian, inner)
        step = _solve_step(hessian, gradient)
        if step is None:
            detail.failure = "nonfinite_step"
            return epsilon, False, detail

        slack = _iterative._LINE_SEARCH_SLACK * max(1.0, abs(loglik))
        scale = 1.0
        for trial in range(30):
            candidate = epsilon + scale * step
            candidate_loglik = quasi_loglik(y, expit(offset + x @ candidate), weights)
            margin = candidate_loglik - (loglik - slack)
            _event(
                "search",
                inner,
                trial,
                margin,
                0.0,
                bool(candidate_loglik >= loglik - slack),
                max(1.0, abs(loglik)),
            )
            if candidate_loglik >= loglik - slack:
                epsilon, loglik = candidate, candidate_loglik
                detail.loglik = loglik
                break
            scale *= 0.5
        else:
            detail.failure = "line_search_exhausted"
            return epsilon, False, detail

        moved = np.max(np.abs(scale * step))
        _event("step", inner, 0, moved, tol, bool(moved <= tol))
        if moved <= tol:
            return epsilon, True, detail
    detail.failure = "max_iter_reached"
    return epsilon, False, detail


def traced_newton(y, offset, flat_weights, *, max_iter=50, tol=1e-12):
    """``_stacked._newton``, its decisions recorded."""
    _OUTER["index"] += 1
    r = y.shape[0]
    epsilon = np.zeros(r)
    detail = NewtonDetail()
    weights = flat_weights.reshape(y.shape)
    flat_y = y.reshape(-1)
    total_weight = flat_weights.sum()
    if total_weight <= 0:
        return epsilon, True, detail

    loglik = quasi_loglik(flat_y, expit(offset.reshape(-1)), flat_weights)
    detail.loglik = loglik
    for inner in range(max_iter):
        p = expit(offset + epsilon[:, None])
        gradient = np.sum(weights * (y - p), axis=1)
        statistic = np.max(np.abs(gradient)) / total_weight
        _event("gradient", inner, 0, statistic, tol, bool(statistic <= tol))
        if statistic <= tol:
            return epsilon, True, detail

        detail.iterations += 1
        variance = weights * p * (1.0 - p)
        hessian = np.diag(np.sum(variance, axis=1))
        _observe(detail, hessian, inner)
        step = _solve_step(hessian, gradient)
        if step is None:
            detail.failure = "nonfinite_step"
            return epsilon, False, detail

        slack = _iterative._LINE_SEARCH_SLACK * max(1.0, abs(loglik))
        scale = 1.0
        for trial in range(30):
            candidate = epsilon + scale * step
            fitted = expit(offset + candidate[:, None]).reshape(-1)
            candidate_loglik = quasi_loglik(flat_y, fitted, flat_weights)
            margin = candidate_loglik - (loglik - slack)
            _event(
                "search",
                inner,
                trial,
                margin,
                0.0,
                bool(candidate_loglik >= loglik - slack),
                max(1.0, abs(loglik)),
            )
            if candidate_loglik >= loglik - slack:
                epsilon, loglik = candidate, candidate_loglik
                detail.loglik = loglik
                break
            scale *= 0.5
        else:
            detail.failure = "line_search_exhausted"
            return epsilon, False, detail

        moved = np.max(np.abs(scale * step))
        _event("step", inner, 0, moved, tol, bool(moved <= tol))
        if moved <= tol:
            return epsilon, True, detail
    detail.failure = "max_iter_reached"
    return epsilon, False, detail


def shipped_sources() -> dict[str, str]:
    """The source of the two shipped functions and of ``NewtonDetail.observe``, which the copies
    follow; the unit test pins their hashes so a change to either side is seen."""
    return {
        "_newton_logistic": inspect.getsource(_iterative._newton_logistic),
        "_newton": inspect.getsource(_stacked._newton),
        "observe": inspect.getsource(NewtonDetail.observe),
    }
