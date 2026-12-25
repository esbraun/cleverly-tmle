"""The logistic fluctuation of a stacked block-indicator design, without the design (X141 part 3).

The pre-node stage of :class:`~cleverly.longitudinal.BlipProjection`
(:func:`~cleverly.longitudinal._prefix.target_prefix`) solves one logistic fluctuation per
earlier node over the ``r`` components that are not constant. It stacks the components: row
``(j, i)`` of the stack is component ``j`` of unit ``i``, and its covariate is the indicator
``e_j``. The design is ``kron(I_r, 1_n)``, ``8 n r^2`` bytes, and
:func:`~cleverly.fluctuation.iterative.solve_fluctuation` holds several copies of it.

On that design, ``x @ eps`` is ``eps[j]``, ``x' v`` holds the per-component sums of ``v`` and
the Hessian ``x' diag(v) x`` is diagonal. So :func:`solve_stacked` runs
``solve_fluctuation``'s default route (``kind="logistic"``, ``stopping="relative"``,
``iterate="last"``, no carry, no bound, no ``target_weights``) on ``(r, n)`` arrays.

Every rule is the same joint one:

- the inner Newton's gradient test against the total weight;
- its backtracking line search on the summed quasi-likelihood;
- its step test;
- the outer loop's relative score, ``max_iter`` and break;
- the failure classification and the warning.

So iteration counts and labels match the kron path. Separate per-component solves would not
match: the line search and the stopping are joint.

Most of the arithmetic is the kron path's own:

- :func:`~cleverly.fluctuation.iterative._solve_step` and
  :meth:`~cleverly.fluctuation.iterative.NewtonDetail.observe` take the ``r x r`` diagonal
  Hessian.
- The quasi-likelihood and the total weight reduce the flat masked vector, in the kron path's
  component-major order.
- The score and its scale are the kron path's sequential column sums, which a cumulative sum
  along each component reproduces bit for bit.

Only the per-component sums of the gradient and of the Hessian's diagonal differ from BLAS's
``x' v``, by rounding.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._typing import BoolArray, FloatArray
from .._warnings import warn as _warn
from ..exceptions import ConvergenceWarning
from ..utils.bounds import OutcomeFloor, expit, logit
from . import iterative as _iterative
from ._score import quasi_loglik
from .iterative import (
    _FAILURE_TEXT,
    Fluctuation,
    InitialFit,
    NewtonDetail,
    _classify,
    _solve_step,
)

__all__ = ["solve_stacked"]

#: The arm key of a stacked fit: the stage has one counterfactual, the observed rows.
_ARM = 0.0


def _sequential_sums(values: FloatArray) -> FloatArray:
    """Each row's sum, in the order the kron path's ``mean(axis=0)`` adds it.

    NumPy reduces the stacked ``(n r, r)`` contributions over their first axis one row after
    another, so each component's sum is sequential over its own rows (the other rows add exact
    zeros): a cumulative sum reproduces it, where ``np.sum(axis=1)`` would sum pairwise. With
    one component the stacked array is one contiguous column, which NumPy sums pairwise, as
    ``np.sum`` does.
    """
    if values.shape[0] == 1:
        return np.sum(values, axis=1)
    return np.cumsum(values, axis=1)[:, -1]


def _score(y: FloatArray, current: FloatArray, weights: FloatArray, mask: BoolArray) -> FloatArray:
    """``score_columns`` on the indicator design: the mean over the ``n r`` stacked rows."""
    residual = np.where(mask, y - current, 0.0)
    return _sequential_sums(weights * residual) / residual.size


def _relative(score: FloatArray, scale: FloatArray) -> float:
    """``relative_score``."""
    if score.size == 0:
        return 0.0
    return float(np.max(np.abs(score) / np.maximum(scale, 1e-300)))


def _newton(
    y: FloatArray,
    offset: FloatArray,
    flat_weights: FloatArray,
    *,
    max_iter: int = 50,
    tol: float = 1e-12,
) -> tuple[FloatArray, bool, NewtonDetail]:
    """``_newton_logistic`` on the indicator design, over the masked ``(r, n_obs)`` rows.

    ``y`` and ``offset`` are ``(r, n_obs)``. ``flat_weights`` is the masked loss weight tiled
    over the components, the kron path's masked weight vector.
    """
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
    for _ in range(max_iter):
        p = expit(offset + epsilon[:, None])
        gradient = np.sum(weights * (y - p), axis=1)
        if np.max(np.abs(gradient)) / total_weight <= tol:
            return epsilon, True, detail

        detail.iterations += 1
        variance = weights * p * (1.0 - p)
        hessian = np.diag(np.sum(variance, axis=1))
        detail.observe(hessian)
        step = _solve_step(hessian, gradient)
        if step is None:
            detail.failure = "nonfinite_step"
            return epsilon, False, detail

        slack = _iterative._LINE_SEARCH_SLACK * max(1.0, abs(loglik))
        scale = 1.0
        for _ in range(30):
            candidate = epsilon + scale * step
            trial = expit(offset + candidate[:, None]).reshape(-1)
            candidate_loglik = quasi_loglik(flat_y, trial, flat_weights)
            if candidate_loglik >= loglik - slack:
                epsilon, loglik = candidate, candidate_loglik
                detail.loglik = loglik
                break
            scale *= 0.5
        else:
            detail.failure = "line_search_exhausted"
            return epsilon, False, detail

        if np.max(np.abs(scale * step)) <= tol:
            return epsilon, True, detail
    detail.failure = "max_iter_reached"
    return epsilon, False, detail


def solve_stacked(
    outcome: FloatArray,
    initial: FloatArray,
    loss: FloatArray,
    observed: BoolArray,
    names: Sequence[str],
    *,
    floor: OutcomeFloor,
    max_iter: int = 20,
    tol: float = 1e-10,
    warn: bool = True,
) -> Fluctuation:
    """The default-route logistic fluctuation of the stacked components, without their design.

    It equals :func:`~cleverly.fluctuation.iterative.solve_fluctuation` with the indicator
    design ``kron(I_r, 1_n)``, the outcome ``outcome.ravel()``, the initial fit
    ``initial.ravel()``, the weights ``np.tile(loss, r)`` and the mask
    ``np.tile(observed, r)``, up to the rounding of the gradient's and the Hessian's
    per-component sums.

    Parameters
    ----------
    outcome : ndarray of shape (r, n)
        Each component's outcome on the ``[0, 1]`` scale; values at unobserved rows are
        ignored.
    initial : ndarray of shape (r, n)
        Each component's initial prediction on the ``[0, 1]`` scale.
    loss : ndarray of shape (n,)
        Each unit's loss weight, shared by the components.
    observed : ndarray of bool, shape (n,)
        The units whose outcome is observed, shared by the components.
    names : sequence of str
        The name of each component's ``epsilon``.
    floor : OutcomeFloor
        The interval the predictions are clipped into at the start and after each step.  Its
        ``every_step`` must be true: the blip prefix keeps its own fixed margin.
    max_iter : int
        The outer iterations.
    tol : float
        The relative-score tolerance.
    warn : bool
        Whether a fit that does not converge warns.

    Returns
    -------
    Fluctuation
        As ``solve_fluctuation`` returns it, its targeted values and ``score`` stacked
        component-major (``(r n,)``). ``absolute_score_weights`` is ``None``: no report reads
        the loads of a pre-node fluctuation, and they would be the ``(n r, r)`` array the
        design was.

    Raises
    ------
    ValueError
        When the shapes disagree, there is no component, ``names`` does not name each
        component, or no unit is observed.
    """
    y = np.asarray(outcome, dtype=float)
    start = np.asarray(initial, dtype=float)
    w = np.asarray(loss, dtype=float).reshape(-1)
    mask = np.asarray(observed, dtype=bool).reshape(-1)
    if y.ndim != 2:
        raise ValueError(f"outcome and initial must both be (r, n); got outcome {y.shape}")
    r, n = y.shape
    if start.shape != (r, n) or w.shape[0] != n or mask.shape[0] != n:
        raise ValueError(
            f"outcome and initial must both be (r, n) and loss and observed (n,); got "
            f"{y.shape}, {start.shape}, {w.shape}, {mask.shape}"
        )
    if r < 1:
        raise ValueError("a stacked fluctuation needs at least one component")
    if len(names) != r:
        raise ValueError(f"one name per component: {r} components, {len(names)} names")
    if not mask.any():
        raise ValueError("no observed outcomes: the fluctuation has nothing to fit")
    if not floor.every_step:
        raise ValueError("a stacked fluctuation takes a fixed floor, applied at every step")
    weights = np.broadcast_to(w, (r, n))
    flat_weights = np.tile(w[mask], r)

    current = floor.start(start)
    epsilon = np.zeros(r)
    scale = _sequential_sums(np.broadcast_to(np.where(mask, np.abs(w), 0.0), (r, n))) / (r * n)
    score_before = _score(y, current, weights, mask)
    trace: list[float] = [_relative(score_before, scale)]
    iterations = 0
    detail = NewtonDetail()

    for iterations in range(1, max_iter + 1):  # noqa: B007 - reported after the loop
        step, step_converged, detail = _newton(
            y[:, mask], logit(current[:, mask]), flat_weights, tol=min(tol, 1e-12)
        )
        epsilon = epsilon + step
        current = floor.step(expit(logit(current) + step[:, None]))
        score = _score(y, current, weights, mask)
        trace.append(_relative(score, scale))
        if trace[-1] <= tol or (step_converged and np.max(np.abs(step)) <= tol):
            break

    score = _score(y, current, weights, mask)
    relative = _relative(score, scale)
    converged = bool(relative <= tol)
    stacked = current.reshape(-1)
    targeted = InitialFit(stacked, {_ARM: stacked})
    failure = (
        None
        if converged
        else _classify(epsilon, targeted, detail, floor, iterations, max_iter, np.tile(mask, r))
    )
    if not converged and warn:
        _warn(
            f"targeting step did not drive the relative score below {tol:g} after "
            f"{iterations} iteration(s) (relative score = {relative:.3g}): "
            f"{_FAILURE_TEXT[failure] if failure else 'cause not identified'}. "
            "Inspect res.fluctuations[group].failure and res.diagnostics.support().",
            ConvergenceWarning,
            stacklevel=2,
        )
    return Fluctuation(
        epsilon=epsilon,
        targeted=targeted,
        carried=(),
        score=score,
        converged=converged,
        n_iter=iterations,
        trace=tuple(trace),
        method="iterative",
        names=tuple(names),
        score_scale=scale,
        score_initial=score_before,
        failure=failure,
        hessian_condition=detail.hessian_condition,
        epsilon_std_error=detail.epsilon_std_error,
        loglik=detail.loglik,
        absolute_score_weights=None,
        outcome_floor=floor,
    )
