r"""Targeted estimation of the missingness-tilted parameters, with their own curves.

For arm :math:`a` with tilt :math:`\gamma_a`, on the outcome scaled to ``[0, 1]``, write
:math:`\pi_a(W) = P(\Delta = 1 \mid A = a, W)`,
:math:`\bar Q_a(W) = E[Y \mid \Delta = 1, A = a, W]` and
:math:`h_a = \operatorname{expit}(\operatorname{logit} \bar Q_a + \gamma_a)`.  The tilted
regression is :math:`m_a = \pi_a \bar Q_a + (1 - \pi_a) h_a`, and every tilted parameter is
a functional of the :math:`m_a`.  Differentiating :math:`m_a` in :math:`\bar Q_a` and in
:math:`\pi_a` gives the residual block of every tilted curve,

.. math::

    R_a = \frac{\Delta\,\kappa_a\,(Y - \bar Q_a)}{\pi_a} + (\bar Q_a - h_a)(\Delta - \pi_a),
    \qquad
    \kappa_a = \pi_a + (1 - \pi_a)\,\frac{h_a (1 - h_a)}{\bar Q_a (1 - \bar Q_a)}.

At :math:`\gamma_a = 0`, :math:`\kappa_a = 1` and :math:`h_a = \bar Q_a`, so the block is the
missing-at-random residual.

The estimator is a TMLE of the tilted parameter.  It starts from the targeted regression,
the full-covariate missingness mechanism and the bounded treatment mechanism of one
cross-fitting draw, and fluctuates :math:`\bar Q` and :math:`\pi` together, one coefficient
per column of the target's arm weights :math:`b_{j,a}(W)`:

.. math::

    \operatorname{logit} \bar Q_a(\varepsilon) = \operatorname{logit} \bar Q_a
      + \sum_j \varepsilon_j\, b_{j,a} \kappa_a / \pi_a,
    \qquad
    \operatorname{logit} \pi_a(\varepsilon) = \operatorname{logit} \pi_a
      + \sum_j \varepsilon_j\, b_{j,a} (\bar Q_a - h_a).

The two submodels share one coefficient per column, so the score of a coefficient is the
sum of the two halves of the residual block, and solving it solves the tilted estimating
equation.  :math:`\kappa_a` and :math:`h_a` read :math:`\bar Q_a`, so the covariates are
recomputed after every Newton step until each column's relative score meets the fit's
tolerance.  At :math:`\gamma = 0` the mechanism covariate is zero and the outcome covariate is
the missing-at-random one, which the fit's targeted regression already solves, so nothing
moves and the estimate is the reported one.  The tilted parameter is not doubly robust in
:math:`\bar Q`, because :math:`h_a` is nonlinear in it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import warn as _warn
from ..data.causal_data import arm_share
from ..estimators._nuisance import tilt_missingness
from ..exceptions import DataWarning
from ..inference.delta import log_odds_ratio_influence, log_ratio_influence
from ..inference.influence import (
    CovarianceRule,
    Scale,
    make_estimate,
    unscale,
    with_components,
)
from ..targets.base import aligned_within
from ..utils.bounds import expit, g_bounds_for, logit

#: Predictions are kept this far inside ``(0, 1)`` while the fluctuation moves them, the
#: guard the package's logistic submodel applies.
_EDGE = 1e-9

#: The most Newton steps one solve may take.
_MAX_ITER = 200


@dataclass(frozen=True)
class TiltSolve:
    """One solved tilt fluctuation.

    Parameters
    ----------
    outcome : ndarray
        ``(n, K)`` the fluctuated outcome regression at every arm.
    mechanism : ndarray
        ``(n, K)`` the fluctuated missingness mechanism at every arm.
    converged : bool
        Whether both relative scores reached the tolerance.
    n_iter : int
        Newton steps taken.
    score : float
        The largest relative score at the end.
    """

    outcome: FloatArray
    mechanism: FloatArray
    converged: bool
    n_iter: int
    score: float


@dataclass(frozen=True)
class TiltPoint:
    """The targeted tilted point estimate of one target, without its interval.

    Parameters
    ----------
    psi : float
        The estimate on the reported scale, the value the full path reports.
    parts : tuple of float
        The two means a nonlinear target is formed from, on the outcome's level scale:
        ``(arm, versus)`` for ``rr`` and ``or``, ``(ey_obs, reference)`` for ``paf``.
        Empty for a linear target.
    """

    psi: float
    parts: tuple[float, ...] = ()


def tilted_regression(outcome: FloatArray, mechanism: FloatArray, gamma: FloatArray) -> FloatArray:
    """``m_a = pi_a Q_a + (1 - pi_a) h_a`` for every arm column."""
    h = expit(logit(outcome) + gamma)
    return np.asarray(mechanism * outcome + (1.0 - mechanism) * h, dtype=float)


def tilt_slope(q: FloatArray, pi: FloatArray, gamma: FloatArray) -> FloatArray:
    """Derivative of the tilted risk in the arm regression."""
    h = expit(logit(q) + gamma)
    return np.asarray(pi + (1 - pi) * h * (1 - h) / (q * (1 - q)), dtype=float)


def residual_block(
    scaled: FloatArray,
    observed: BoolArray,
    outcome: FloatArray,
    mechanism: FloatArray,
    gamma: FloatArray,
) -> FloatArray:
    r"""``R_a`` for every row and arm column, ``(n, K)``.

    The row's own arm is the only column a curve reads; the others are returned so the
    caller can index by the received arm without a loop.
    """
    h = expit(logit(outcome) + gamma)
    kappa = mechanism + (1.0 - mechanism) * h * (1.0 - h) / (outcome * (1.0 - outcome))
    delta = np.asarray(observed, dtype=float)[:, None]
    y = np.where(np.asarray(observed, dtype=bool), scaled, 0.0)[:, None]
    return np.asarray(
        delta * kappa * (y - outcome) / mechanism + (outcome - h) * (delta - mechanism),
        dtype=float,
    )


def solve_tilt(
    scaled: FloatArray,
    observed: BoolArray,
    received: IntArray,
    weights: FloatArray,
    outcome: FloatArray,
    mechanism: FloatArray,
    gamma: FloatArray,
    arm_weights: FloatArray,
    *,
    tol: float = 1e-10,
) -> TiltSolve:
    r"""Fluctuate ``Qbar`` and ``pi`` together until the tilted score is solved.

    Parameters
    ----------
    scaled : ndarray
        ``(n,)`` the outcome on the ``[0, 1]`` scale; read only where ``observed``.
    observed : ndarray of bool
        ``(n,)`` the outcome indicator ``Delta``.
    received : ndarray of int
        ``(n,)`` each row's arm, as a column index.
    weights : ndarray
        ``(n,)`` observation weights.
    outcome : ndarray
        ``(n, K)`` the starting ``Qbar_a(W)``.
    mechanism : ndarray
        ``(n, K)`` the starting ``pi_a(W)``.
    gamma : ndarray
        ``(K,)`` the tilt of each arm.
    arm_weights : ndarray
        ``(n, K, J)`` the target's arm weight :math:`b_{j,a}(W)` of each column ``j``, which
        already divides by the treatment mechanism where the target's curve does.
    tol : float
        The relative score each column must reach, the fit's ``targeting_spec.tol``.

    Returns
    -------
    TiltSolve
        The fluctuated regressions and how the solve ended.
    """
    q = np.clip(np.asarray(outcome, dtype=float), _EDGE, 1.0 - _EDGE)
    p = np.clip(np.asarray(mechanism, dtype=float), _EDGE, 1.0 - _EDGE)
    b = np.asarray(arm_weights, dtype=float)
    g = np.asarray(gamma, dtype=float)[None, :]
    a = np.asarray(received, dtype=int)
    w = np.asarray(weights, dtype=float)
    d = np.asarray(observed, dtype=bool)
    y = np.where(d, np.asarray(scaled, dtype=float), 0.0)
    m = q.shape[0]
    at = np.arange(m)
    delta = d.astype(float)

    def covariates(q: FloatArray, p: FloatArray) -> tuple[FloatArray, FloatArray]:
        h = expit(logit(q) + g)
        kappa = p + (1.0 - p) * h * (1.0 - h) / (q * (1.0 - q))
        # (m, K, J): the outcome and the mechanism clever covariates of every column.
        return b * (kappa / p)[:, :, None], b * (q - h)[:, :, None]

    def evaluate(
        q: FloatArray, p: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, float]:
        # The covariates at (q, p), their rows at the received arm, the total score of each
        # column (the outcome half plus the mechanism half) and its largest value relative
        # to the most it could be.  Evaluated once per iterate: the Newton step at an
        # iterate reads the same covariates and score that decided it had not converged.
        hq, hp = covariates(q, p)
        own_q, own_p = hq[at, a], hp[at, a]
        total = (w * delta * (y - q[at, a])) @ own_q / m + (w * (delta - p[at, a])) @ own_p / m
        scale = np.maximum(
            (np.abs(w * delta) @ np.abs(own_q) + np.abs(w) @ np.abs(own_p)) / m, 1e-300
        )
        return hq, hp, own_q, own_p, total, float(np.max(np.abs(total) / scale, initial=0.0))

    converged = False
    iteration = 0
    hq, hp, own_q, own_p, total, relative = evaluate(q, p)
    while iteration < _MAX_ITER:
        if relative <= tol:
            converged = True
            break
        iteration += 1
        # One Newton step of the summed weighted log likelihood of the two submodels, with
        # one coefficient per column shared by both.  Sharing it is what keeps the mechanism
        # still as gamma goes to zero, where its covariate vanishes: a coefficient of its
        # own would solve the mechanism score along that vanishing direction at any gamma,
        # and the estimate would jump at gamma = 0.
        vq = w * delta * q[at, a] * (1.0 - q[at, a])
        vp = w * p[at, a] * (1.0 - p[at, a])
        gram = ((own_q * vq[:, None]).T @ own_q + (own_p * vp[:, None]).T @ own_p) / m
        step = np.asarray(np.linalg.lstsq(gram, total, rcond=None)[0], dtype=float)
        # The updated mechanism is not clipped back to ``missingness_bound``.  That floor
        # guards the initial fit; the update is a score-solving submodel step, and clipping
        # its result would break the estimating equation the step solves.  The departure from
        # the bounded start is of the order of the coefficient, which shrinks with n.
        q = np.clip(expit(logit(q) + hq @ step), _EDGE, 1.0 - _EDGE)
        p = np.clip(expit(logit(p) + hp @ step), _EDGE, 1.0 - _EDGE)
        hq, hp, own_q, own_p, total, relative = evaluate(q, p)
    else:
        converged = relative <= tol

    return TiltSolve(q, p, converged, iteration, relative)


def arm_columns(received: IntArray, propensity: FloatArray) -> FloatArray:
    """The arm weights of the arm means: column ``j`` is ``1 / g_j`` on arm ``j``.

    Parameters
    ----------
    received : ndarray of int
        ``(n,)`` each row's arm column.
    propensity : ndarray
        ``(n, K)`` the bounded treatment mechanism.

    Returns
    -------
    ndarray
        ``(n, K, K)``.
    """
    n, k = propensity.shape
    del received
    out = np.zeros((n, k, k))
    for j in range(k):
        out[:, j, j] = 1.0 / propensity[:, j]
    return out


def contrast_columns(propensity: FloatArray, pairs: Sequence[tuple[int, int, int]]) -> FloatArray:
    """The arm weights of conditional contrasts, one column per ``(arm, reference, on)``.

    Column ``j`` for the contrast of arm ``k`` against ``r`` among arm ``c`` is
    ``g_c / g_k`` on arm ``k`` and ``-g_c / g_r`` on arm ``r``.

    Parameters
    ----------
    propensity : ndarray
        ``(n, K)`` the bounded treatment mechanism.
    pairs : sequence of tuple of int
        ``(arm, reference, conditioning)`` column indices per contrast.

    Returns
    -------
    ndarray
        ``(n, K, J)``.
    """
    n, k = propensity.shape
    out = np.zeros((n, k, len(pairs)))
    for j, (arm, reference, on) in enumerate(pairs):
        out[:, arm, j] = propensity[:, on] / propensity[:, arm]
        out[:, reference, j] = -propensity[:, on] / propensity[:, reference]
    return out


def natural_course_columns(n: int, k: int) -> FloatArray:
    """The arm weights of the natural-course mean: one column, ``1`` at every arm."""
    return np.ones((n, k, 1))


def arm_mean_curves(
    solve: TiltSolve,
    scaled: FloatArray,
    observed: BoolArray,
    received: IntArray,
    weights: FloatArray,
    propensity: FloatArray,
    gamma: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Every tilted arm mean and its weighted curve on the scaled outcome.

    Returns
    -------
    tuple of ndarray
        ``(K,)`` the means and ``(n, K)`` the curves, ``w (m_a - psi_a + 1{A = a} R_a / g_a)``.
    """
    w = np.asarray(weights, dtype=float)
    regression = tilted_regression(solve.outcome, solve.mechanism, gamma[None, :])
    psi = np.average(regression, axis=0, weights=w)
    block = residual_block(scaled, observed, solve.outcome, solve.mechanism, gamma[None, :])
    n, k = regression.shape
    own = np.zeros((n, k))
    own[np.arange(n), received] = 1.0
    curves = w[:, None] * (regression - psi + own * block / propensity)
    return np.asarray(psi, dtype=float), np.asarray(curves, dtype=float)


def contrast_curves(
    solve: TiltSolve,
    scaled: FloatArray,
    observed: BoolArray,
    received: IntArray,
    weights: FloatArray,
    propensity: FloatArray,
    gamma: FloatArray,
    pairs: Sequence[tuple[int, int, int]],
) -> tuple[FloatArray, FloatArray]:
    r"""Each tilted conditional contrast and its weighted curve on the scaled outcome.

    For arm ``k`` against ``r`` among arm ``c`` with share ``p``,

    .. math::

        D = \frac{w}{p}\Bigl[1\{A = c\}(m_k - m_r - \psi)
          + g_c\Bigl(\frac{1\{A = k\} R_k}{g_k} - \frac{1\{A = r\} R_r}{g_r}\Bigr)\Bigr].

    Returns
    -------
    tuple of ndarray
        ``(J,)`` the contrasts and ``(n, J)`` the curves.
    """
    w = np.asarray(weights, dtype=float)
    regression = tilted_regression(solve.outcome, solve.mechanism, gamma[None, :])
    block = residual_block(scaled, observed, solve.outcome, solve.mechanism, gamma[None, :])
    n = regression.shape[0]
    rows = np.arange(n)
    own_block = block[rows, received]
    psi = np.zeros(len(pairs))
    curves = np.zeros((n, len(pairs)))
    for j, (arm, reference, on) in enumerate(pairs):
        indicator = (received == on).astype(float)
        share = float(np.average(indicator, weights=w))
        contrast = regression[:, arm] - regression[:, reference]
        psi[j] = float(np.average(contrast, weights=w * indicator))
        residual = np.where(
            received == arm,
            own_block / propensity[:, arm],
            np.where(received == reference, -own_block / propensity[:, reference], 0.0),
        )
        curves[:, j] = w * (indicator * (contrast - psi[j]) + propensity[:, on] * residual) / share
    return psi, curves


def natural_course_curve(
    solve: TiltSolve,
    scaled: FloatArray,
    observed: BoolArray,
    received: IntArray,
    weights: FloatArray,
    gamma: FloatArray,
) -> tuple[float, FloatArray]:
    """The tilted natural-course mean and its weighted curve, ``w (m_A - psi + R_A)``."""
    w = np.asarray(weights, dtype=float)
    rows = np.arange(received.shape[0])
    regression = tilted_regression(solve.outcome, solve.mechanism, gamma[None, :])[rows, received]
    block = residual_block(scaled, observed, solve.outcome, solve.mechanism, gamma[None, :])
    psi = float(np.average(regression, weights=w))
    return psi, np.asarray(w * (regression - psi + block[rows, received]), dtype=float)


# ----------------------------------------------------------------- reading a fitted result


#: The target kinds whose tilted curve is derived here.  A regime mean and an MSM
#: coefficient keep the diagnostic spread: their tilted curves need a derivation of their
#: own (the regime density and the working-model projection enter the curve).
INFERENTIAL_KINDS = frozenset({"arm", "ratio", "natural_course", "par", "paf"})


def tilt_interval_exclusion(result: Any) -> str | None:
    """Why no tilted parameter of this fit gets an interval, or ``None`` when they can.

    Read after the fit-wide tilt refusals, so the result is a point-treatment fit with arms
    and missing outcomes.  Each sentence names what the tilted interval would need.

    Parameters
    ----------
    result : Any
        A fitted result that the fit-wide tilt rules admit.

    Returns
    -------
    str or None
        The reason, or ``None``.
    """
    from ..estimators.tmle import TMLE

    estimator = getattr(result, "estimator", None)
    name = type(estimator).__name__
    if name == "DRTMLE" or getattr(result, "solved_corrections", False):
        return (
            "the tilted parameter is not doubly robust in the outcome regression, so no "
            "tilted interval can inherit this fit's one-wrong-nuisance guarantee, and a "
            "plain tilted TMLE from its nuisances would claim less than the fit's label implies"
        )
    if name == "CTMLE":
        return (
            "a collaborative fit estimates its treatment mechanism only as far as the "
            "missing-at-random parameter needs, and that this suffices for the tilted "
            "parameter, whose clever covariates read the tilt, is not shown"
        )
    if type(estimator) is not TMLE:
        return f"no targeted tilt is derived from the nuisances of a {name} fit"
    if result.extra.get("missing_data", "missing_outcome") != "missing_outcome":
        return (
            "the fit reads a composite observation mechanism, and the tilt is defined on the "
            "outcome-missingness mechanism alone"
        )
    if result.data.has_intermediate:
        return "no targeted tilt is derived for a controlled direct effect"
    return None


_A = TypeVar("_A", bound=np.ndarray)


def _frozen(array: _A) -> _A:
    """A read-only view, so a sweep's shared input cannot be written by one tilt."""
    view = array.view()
    view.flags.writeable = False
    return view


class TiltInputs:
    """The gamma-invariant inputs of the targeted tilt of one cross-fitting draw.

    Every array here reads the fit and the draw only, never the tilt, so a sweep over
    ``gamma`` builds them once per draw instead of once per ``gamma``.  The arrays are
    computed by exactly the expressions the per-``gamma`` construction used, and nothing
    downstream writes into them, so every solve and estimate is bitwise the one a fresh
    construction gives.

    Parameters
    ----------
    result : Any
        The fitted result.
    repeat : RepeatFit
        The draw whose targeted regressions and mechanisms start the fluctuation.
    """

    def __init__(self, result: Any, repeat: Any) -> None:
        data = result.data
        config = result.config
        nuisance = repeat.nuisance
        self.result = result
        self.repeat = repeat
        self.arms = tuple(nuisance.arms)
        self.column = {arm: self.arms.index(arm) for arm in self.arms}
        lookup = np.array([float(arm) for arm in self.arms], dtype=float)
        treatment = np.asarray(data.treatment, dtype=float)
        # Each row's arm as a column index.  ``data.treatment`` holds arm codes only, so the
        # position of the code among the arms is the column ``self.column`` names.
        order = np.argsort(lookup, kind="stable")
        position = np.searchsorted(lookup[order], treatment)
        position = np.minimum(position, lookup.size - 1)
        if not np.array_equal(lookup[order][position], treatment):
            raise KeyError("a treatment value is not one of the fitted arms")
        self.received = _frozen(np.asarray(order[position], dtype=int))
        self.observed = _frozen(np.asarray(data.observed, dtype=bool))
        raw = np.asarray(data.outcome, dtype=float)
        self.scaled = _frozen(
            np.where(self.observed, nuisance.scaler.scale(np.where(self.observed, raw, 0.0)), 0.0)
        )
        self.weights = _frozen(np.asarray(data.weights, dtype=float))
        mechanism = tilt_missingness(nuisance, config.missingness_bound)
        assert mechanism is not None
        self.mechanism = _frozen(mechanism)
        self.folds = (
            [_frozen(np.asarray(test, dtype=int)) for _, test in nuisance.folds]
            if config.cv_evaluation and not nuisance.folds.is_single
            else None
        )
        # The fit's own update weights: under the fold-evaluated construction they normalise
        # the weight mass inside each validation fold, and solving with any other weights
        # would move the fluctuation at gamma = 0 away from the fit's.
        self.solve_weights = _frozen(
            np.asarray(result.estimator._validation_weights(data, nuisance), dtype=float)
        )
        self._regressions: dict[str, FloatArray] = {}
        self._propensities: dict[str, FloatArray] = {}
        self._columns: dict[Any, FloatArray] = {}

    def regression(self, group: str) -> FloatArray:
        """The targeted regression of ``group`` at every arm, ``(n, K)``."""
        if group not in self._regressions:
            n = self.result.data.n
            targeted = self.repeat.fluctuations[group].targeted
            if group == "natural_course":
                # Only the received arm is read, by the curve and by the plug-in.
                out = np.full((n, len(self.arms)), 0.5)
                out[np.arange(n), self.received] = np.asarray(targeted.observed, dtype=float)
            else:
                out = np.column_stack(
                    [np.asarray(targeted.arms[arm], dtype=float) for arm in self.arms]
                )
            self._regressions[group] = _frozen(out)
        return self._regressions[group]

    def propensity(self, group: str) -> FloatArray:
        """The bounded treatment mechanism ``group``'s target divides by, ``(n, K)``."""
        if group not in self._propensities:
            config = self.result.config
            bounds = g_bounds_for(group, config.g_bounds, config.g_bounds_conditional)
            self._propensities[group] = _frozen(
                np.asarray(self.repeat.nuisance.bounded_propensity(bounds), dtype=float)
            )
        return self._propensities[group]

    def variance_propensity(self, group: str) -> FloatArray | None:
        """The calibrated propensity ``group``'s curve reads (X151-F18), ``(n, K)``, or ``None``.

        The fit's own curve reads it in place of :meth:`propensity`, and the update never
        does, so the tilt reads it for the curve only and its estimate at ``gamma = 0`` is the
        fit's. ``None`` when the fit's curve read the fitted mechanism.
        """
        fluctuation = self.repeat.fluctuations.get(group)
        variance = None if fluctuation is None else fluctuation.variance_mechanism
        if variance is None:
            return None
        conditional = group in ("att", "atc")
        return np.asarray(variance.conditional if conditional else variance.mean, dtype=float)

    def align_groups(self, group: str, rows: IntArray | None) -> tuple[IntArray, ...] | None:
        """The row groups the fit shifted ``group``'s calibrated curve in, among ``rows``."""
        from ..estimators.tmle import _align_groups, _alignment_groups

        data = self.result.data
        groups = _alignment_groups(self.repeat.fluctuations[group], data)
        return _align_groups(groups, rows, data.n if rows is None else rows.size)

    def columns(self, key: Any, build: Callable[[], FloatArray]) -> FloatArray:
        """The arm weights stored under ``key``, built by ``build()`` on first use."""
        if key not in self._columns:
            self._columns[key] = _frozen(build())
        return self._columns[key]


def targeted_tilt_estimates(
    result: Any,
    repeat: Any,
    targets: Sequence[Any],
    gamma: float,
    direction: Mapping[float, float],
    inputs: TiltInputs | None = None,
    *,
    point_only: bool = False,
) -> tuple[dict[str, Any], bool]:
    """The targeted tilted estimate of every target, from one cross-fitting draw.

    Parameters
    ----------
    result : Any
        The fitted result.
    repeat : RepeatFit
        The draw whose targeted regressions and mechanisms start the fluctuation.
    targets : sequence of _TiltTarget
        The targets to estimate, each of an :data:`INFERENTIAL_KINDS` kind.
    gamma : float
        The tilt magnitude.
    direction : mapping of float to float
        The per-arm multiplier, by arm code.
    inputs : TiltInputs or None
        The draw's gamma-invariant inputs, shared across a sweep; ``None`` builds them.
    point_only : bool
        Return a :class:`TiltPoint` per target in place of the estimate: the same point,
        without the interval and the estimate object the point search never reads.  A
        fold-evaluated fit averages fold estimates, so it builds them and keeps their points.

    Returns
    -------
    tuple of dict and bool
        The estimates (or points) by name, on the reported scale, and whether every solve
        converged.
    """
    data = result.data
    config = result.config
    if inputs is None:
        inputs = TiltInputs(result, repeat)
    nuisance = repeat.nuisance
    scaler = nuisance.scaler
    arms = inputs.arms
    column = inputs.column
    received = inputs.received
    observed = inputs.observed
    scaled = inputs.scaled
    weights = inputs.weights
    mechanism = inputs.mechanism
    tilt = np.array([gamma * direction[arm] for arm in arms], dtype=float)
    tol = float(config.targeting_spec.tol)
    n = data.n
    alpha = float(config.alpha_sig)
    folds = inputs.folds
    solve_weights = inputs.solve_weights
    converged = True
    solved: dict[Any, TiltSolve] = {}

    def solve(key: Any, columns: FloatArray, start: FloatArray) -> TiltSolve:
        # Fold-specific targeting with missing outcomes is refused by the fit, so every fit
        # reaching here fluctuates once on the pooled sample.
        nonlocal converged
        if key not in solved:
            solved[key] = solve_tilt(
                scaled, observed, received, solve_weights, start, mechanism, tilt, columns, tol=tol
            )
            converged = converged and solved[key].converged
            lowest = float(np.min(solved[key].mechanism[np.arange(n), received]))
            if lowest < config.missingness_bound:
                # Re-clipping would break the solved equation, so the update keeps its value
                # and says that 1 / pi now exceeds the fit's bound on it.
                _warn(
                    f"the tilt update at gamma = {gamma:g} moved the response probability "
                    f"below the fit's missingness_bound {config.missingness_bound:g}: its "
                    f"smallest value is {lowest:.3g}, so 1 / pi in the correction and the "
                    "influence curve exceeds the bound the fit declared.",
                    DataWarning,
                    stacklevel=2,
                )
        return solved[key]

    regression = inputs.regression
    propensity = inputs.propensity
    variance_propensity = inputs.variance_propensity

    # The fold-evaluated report is assembled from fold estimates, so it needs them whole.
    points = point_only and folds is None

    def report(rows: IntArray | None) -> dict[str, Any]:
        # Every target on the rows ``rows`` selects, one validation fold or (``None``) the
        # whole sample, from the pooled fluctuations.  A fold's weights are renormalised to
        # mean one, so its estimate and curve are those of a standalone fit on its rows.
        at = slice(None) if rows is None else rows
        size = n if rows is None else rows.size
        y, d, a = scaled[at], observed[at], received[at]
        w = weights[at] / (1.0 if rows is None else float(np.mean(weights[at])))
        positive_count = int(np.count_nonzero(w))
        cluster = None if data.cluster is None else np.asarray(data.cluster)[at]
        # A replicate design gives each tilted estimate its linearized replicate variance, as
        # the fit's own estimates carry (cleverly.inference.replicate).
        design = getattr(data, "replicates", None)
        replicates = design if design is None or rows is None else design.subset(rows)

        def cut(out: TiltSolve) -> TiltSolve:
            if rows is None:
                return out
            return TiltSolve(
                out.outcome[rows], out.mechanism[rows], out.converged, out.n_iter, out.score
            )

        means: dict[str, tuple[FloatArray, FloatArray]] = {}

        def arm_means(group: str) -> tuple[FloatArray, FloatArray]:
            if group not in means:
                g = propensity(group)
                columns = inputs.columns(("arm", group), lambda: arm_columns(received, g))
                out = solve(("arm", group), columns, regression(group))
                psi, curves = arm_mean_curves(cut(out), y, d, a, w, g[at], tilt)
                calibrated = variance_propensity(group)
                if calibrated is not None:
                    # As the fit reads it: the curve at the calibrated propensity, shifted to
                    # the mean of the curve at the fitted one within each stratum
                    # (cleverly.targets.base.aligned_within).
                    curves = aligned_within(
                        arm_mean_curves(cut(out), y, d, a, w, calibrated[at], tilt)[1],
                        curves,
                        w,
                        inputs.align_groups(group, rows),
                    )
                means[group] = (psi, curves)
            return means[group]

        observed_mean: list[tuple[float, FloatArray]] = []

        def natural_course() -> tuple[float, FloatArray]:
            if not observed_mean:
                columns = inputs.columns(
                    "natural_course", lambda: natural_course_columns(n, len(arms))
                )
                out = solve("natural_course", columns, regression("natural_course"))
                observed_mean.append(natural_course_curve(cut(out), y, d, a, w, tilt))
            return observed_mean[0]

        def mass(reported: Any) -> FloatArray | None:
            # The centring mass the reported estimate's clustered variance reads, which its two
            # arm means share. A fold's rows keep their part of it.
            own = reported.centring
            return own if own is None or rows is None else np.asarray(own, dtype=float)[rows]

        def finish(
            target: Any,
            psi: float,
            curve: FloatArray,
            scale: Scale,
            arms: tuple[tuple[float, FloatArray], tuple[float, FloatArray]] | None = None,
            parts: tuple[float, ...] = (),
        ) -> Any:
            reported = result[target.name]
            log_psi = None
            if scale == "fraction":
                value, ic = psi, curve
            else:
                value, ic = unscale(psi, curve, scaler, scale)
            if scale == "ratio":
                log_psi, value = psi, float(np.exp(psi))
            if points:
                return TiltPoint(float(value), parts)
            # A fold-evaluated report's pieces are fold-local estimates under the centred rule,
            # as the fit's own pieces are; ``_average_over_folds`` stamps the average.
            rule: CovarianceRule = (
                "centered"
                if reported.covariance_rule == "fold_evaluated"
                else reported.covariance_rule
            )
            estimate = make_estimate(
                target.name,
                value,
                ic,
                n=size,
                cluster=cluster,
                replicates=replicates,
                scale=scale,
                alpha=alpha,
                log_psi=log_psi,
                covariance_rule=rule,
                inference=reported.inference,
                reference_df=reported.reference_df,
                # The tilted refit solves its own score to tolerance (``solve_tilt``).
                rule_widened=False,
                centring=mass(reported),
                positive_count=positive_count,
                # The fit's bounds and outcome family choose the shipped interval scale
                # (range-logit, MOVER or skew-widened t), as on the reported estimate.
                bounds=reported.bounds,
                outcome_family=reported.outcome_family,
                skew_interval=reported.skew_interval,
            )
            if scale == "ratio" and reported._static_rr and cluster is None:
                estimate = replace(estimate, _static_rr=True)
            if (
                target.kind in ("par", "paf")
                and data.family == "binomial"
                and cluster is None
                and replicates is None
            ):
                from ..inference._hidden import Node, PolicyRecord, Population
                from ..inference.results import attributable

                arm = cut(solved[("arm", target.group)])
                natural = cut(solved["natural_course"])
                pi = arm.mechanism
                g = repeat.nuisance.propensity.values[at]
                # Use the residual coefficient of the reported curve, including
                # its calibration. The mass still uses the fitted treatment chance.
                calibrated = variance_propensity(target.group)
                bounded = propensity(target.group) if calibrated is None else calibrated
                raw = g
                if calibrated is not None:
                    mechanism_fit = repeat.fluctuations[target.group].variance_mechanism
                    assert mechanism_fit is not None
                    raw = mechanism_fit.unbounded_mean[at]
                node = Node(a, bounded[at] * pi, raw * pi, np.ones(size, bool))
                pop = Population(np.arange(size), w, np.where(d, y, np.nan), (1, None), (node,))
                predictions = np.column_stack(
                    [repeat.nuisance.outcome.arms[code][at] for code in inputs.arms]
                )
                ref = column[target.code]
                policy = np.broadcast_to(np.eye(len(inputs.arms))[ref], g.shape)
                ix = (np.arange(size), a)
                first = PolicyRecord(
                    pop, (policy,), (predictions,), (np.where(d, y - arm.outcome[ix], 0.0),)
                )
                second = PolicyRecord(
                    pop,
                    (g,),
                    (predictions,),
                    (np.where(d, y - natural.outcome[ix], 0.0),),
                    response=pi,
                    tilt=tilt,
                    kappa=tilt_slope(arm.outcome, pi, tilt),
                )
                surfaces = (
                    tilted_regression(arm.outcome, pi, tilt[None, :])[:, ref],
                    tilted_regression(natural.outcome, natural.mechanism, tilt[None, :])[ix],
                )
                base, aligned = arm_means(target.group)
                observed, own = natural_course()
                iid = None
                if np.allclose(
                    np.average(np.stack(surfaces), axis=1, weights=w),
                    [base[ref], observed],
                    atol=1e-12,
                    rtol=0,
                ):
                    iid = (aligned[:, ref] / size, own / size)
                return attributable(
                    estimate,
                    first,
                    second,
                    float(base[ref]),
                    observed,
                    surfaces=surfaces,
                    iid=iid,
                    response_pair=(pi[:, ref], natural.mechanism[ix]),
                )
            if arms is None or reported.bounds != (-1.0, 1.0):
                return estimate
            one, zero = (
                make_estimate(
                    f"{target.name}[{side}]",
                    *unscale(arm_psi, arm_curve, scaler, "level"),
                    n=size,
                    cluster=cluster,
                    replicates=replicates,
                    scale="level",
                    alpha=alpha,
                    covariance_rule=rule,
                    inference=reported.inference,
                    reference_df=reported.reference_df,
                    rule_widened=False,
                    centring=mass(reported),
                    positive_count=positive_count,
                    bounds=(0.0, 1.0),
                    outcome_family=reported.outcome_family,
                    skew_interval=reported.skew_interval,
                )
                for side, (arm_psi, arm_curve) in zip(("arm", "versus"), arms, strict=True)
            )
            if reported.components is not None:
                one = replace(one, _record=reported.components[0]._record)
                zero = replace(zero, _record=reported.components[1]._record)
            return with_components(estimate, one, zero)

        def level(index: int, psi_arms: FloatArray, curves: FloatArray) -> float:
            # One tilted arm mean on the outcome's own scale.
            return float(unscale(psi_arms[index], curves[:, index], scaler, "level")[0])

        out: dict[str, Any] = {}
        for target in targets:
            kind = target.kind
            if kind == "arm":
                parameter = target.parameter
                conditioning = parameter.conditions_on
                if conditioning is None:
                    psi_arms, curves = arm_means(parameter.group)
                    i = column[parameter.arm]
                    if parameter.versus is None:
                        out[target.name] = finish(target, psi_arms[i], curves[:, i], "level")
                    else:
                        r = column[parameter.versus]
                        out[target.name] = finish(
                            target,
                            psi_arms[i] - psi_arms[r],
                            curves[:, i] - curves[:, r],
                            "difference",
                            arms=((psi_arms[i], curves[:, i]), (psi_arms[r], curves[:, r])),
                        )
                    continue
                g = propensity(parameter.group)
                pair = [(column[parameter.arm], column[parameter.versus], column[conditioning])]
                key = ("contrast", parameter.group, pair[0])

                def build(
                    g: FloatArray = g,
                    pair: list[tuple[int, int, int]] = pair,
                    on: Any = conditioning,
                ) -> FloatArray:
                    built = contrast_columns(g, pair)
                    if folds is not None:
                        # The fit rebuilds this covariate with each validation fold's share
                        # of the conditioning arm, so the common update solves the equal
                        # average of the fold scores; a common share would target a
                        # different equation.
                        for fold in folds:
                            built[fold] /= arm_share(data.treatment, data.weights, on, mask=fold)
                    return built

                columns = inputs.columns(key, build)
                fitted = solve(key, columns, regression(parameter.group))
                psi_c, curve_c = contrast_curves(cut(fitted), y, d, a, w, g[at], tilt, pair)
                calibrated = variance_propensity(parameter.group)
                if calibrated is not None:
                    curve_c = aligned_within(
                        contrast_curves(cut(fitted), y, d, a, w, calibrated[at], tilt, pair)[1],
                        curve_c,
                        w,
                        inputs.align_groups(parameter.group, rows),
                    )
                out[target.name] = finish(target, float(psi_c[0]), curve_c[:, 0], "difference")
            elif kind == "natural_course":
                psi_o, curve_o = natural_course()
                out[target.name] = finish(target, psi_o, curve_o, "level")
            elif kind in {"par", "paf"}:
                psi_o, curve_o = natural_course()
                psi_arms, curves = arm_means(target.group)
                r = column[target.code]
                if kind == "par":
                    out[target.name] = finish(
                        target, psi_o - psi_arms[r], curve_o - curves[:, r], "difference"
                    )
                else:
                    # The fraction reads the two means on the outcome's own scale.  The fit
                    # admits paf only on a binary outcome, whose scaler is the identity, so
                    # this is the scale the fit's own paf target reads.
                    whole, whole_curve = unscale(psi_o, curve_o, scaler, "level")
                    base, base_curve = unscale(psi_arms[r], curves[:, r], scaler, "level")
                    psi = 1.0 - base / whole
                    curve = -base_curve / whole + base * whole_curve / whole**2
                    out[target.name] = finish(
                        target, psi, curve, "fraction", parts=(float(whole), float(base))
                    )
            elif kind == "ratio":
                psi_arms, curves = arm_means(target.group)
                i, r = column[target.code], column[target.versus]
                ratio = log_ratio_influence if target.stem == "rr" else log_odds_ratio_influence
                log_psi, curve = ratio(psi_arms[i], curves[:, i], psi_arms[r], curves[:, r])
                out[target.name] = finish(
                    target,
                    log_psi,
                    curve,
                    "ratio",
                    parts=(level(i, psi_arms, curves), level(r, psi_arms, curves)),
                )
            else:  # pragma: no cover - the caller passes only the inferential kinds
                raise ValueError(f"no targeted tilt for the {kind!r} kind")
        return out

    def restore_zero(values: dict[str, Any]) -> dict[str, Any]:
        # Zero tilt reads this split's original solve, after any fold averaging.
        if not point_only and not np.any(tilt):
            attributable_names = {t.name for t in targets if t.kind in ("par", "paf")}
            for name, value in values.items():
                source = (repeat.estimates or {}).get(name, result[name])
                if source._mar is not None:
                    values[name] = replace(value, _mar=source._mar)
                elif name in attributable_names or (
                    source._contrast is not None and source._contrast.grouped
                ):
                    values[name] = replace(value, _contrast=source._contrast)
        return values

    if folds is None:
        return restore_zero(report(None)), converged
    from ..estimators.tmle import _average_over_folds, _fold_centring

    # The fold-evaluated construction: the equal 1/V average of the fold plug-ins, with the
    # cross-validated variance, assembled exactly as the fit assembles its own report.
    per_fold = [report(rows) for rows in folds]
    names = [target.name for target in targets]
    averaged = _average_over_folds(
        per_fold,
        names,
        folds,
        n=n,
        cluster=data.cluster,
        alpha=alpha,
        centring=_fold_centring(
            result.estimator, data, names, result.estimator._reference_arm(data)
        ),
    )
    if point_only:
        return {name: TiltPoint(float(averaged[name].psi)) for name in averaged}, converged
    return restore_zero(averaged), converged
