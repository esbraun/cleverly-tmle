r"""Fluctuating the treatment mechanism, for parameters that are defined through it.

Every other fluctuation in this package moves the outcome regression.  That is enough
whenever the target parameter is a functional of :math:`\bar Q` and the covariate
distribution alone: the efficient influence function then lives entirely in the tangent
space those two span, and one submodel through :math:`\bar Q^0` reaches all of it.

An :class:`~cleverly.interventions.Incremental` intervention is not such a parameter.
Its :math:`q_\delta(a) = \delta_a g(a) / \sum_b \delta_b g(b)` is built out of the
mechanism, so

.. math::

    \Psi(\delta) = E\!\left[\sum_a q_\delta(a \mid W)\,\bar Q(a, W)\right]

mentions :math:`g` directly and its influence function carries a term
:math:`\sum_b (\partial m/\partial g_b)\{1(A=b) - g_b\}` that no fluctuation of
:math:`\bar Q` can touch -- it is a score in the tangent space of the *treatment*
mechanism.  A TMLE that solved only the :math:`\bar Q` equation would report an influence
curve it had not made mean zero, which is the one thing the method is for.

So the mechanism gets a submodel of its own.  On two levels it is logistic,

.. math::

    \operatorname{logit} g_\epsilon(W) = \operatorname{logit} \hat g(W)
                                       + \epsilon^\top H_g(W),
    \qquad
    \frac{\partial}{\partial \epsilon} \log g_\epsilon(A \mid W)
        = H_g(W)\,\{A - g_\epsilon(W)\},

with :math:`H_g = \delta\{\bar Q(1,W) - \bar Q(0,W)\}/D_\delta^2`, which is
:meth:`~cleverly.interventions.IPSISet.binary_derivative` times the blip.  On three or more
levels it is the softmax submodel,

.. math::

    g_\epsilon(a \mid W) \propto \hat g(a \mid W)\,\exp\{\epsilon^\top H_g(a, W)\},
    \qquad
    \frac{\partial}{\partial \epsilon} \log g_\epsilon(A \mid W)
        = H_g(A, W) - \sum_a g_\epsilon(a \mid W)\, H_g(a, W),

with :math:`H_g(a, W) = h_\delta(a, W)\{\bar Q(a, W) - m(W)\}`.  Rows of :math:`g_\epsilon`
stay on the simplex.  At the current mechanism :math:`\sum_a g_a H_g(a) = 0`, so the score at
the solution is exactly the mechanism term :math:`H_g(A)`.  At two levels the softmax
submodel is the logistic one with covariate :math:`H_g(1) - H_g(0)`, so the binary path keeps
its logistic solver and its arrays.

**Two levels use the same solver.**  A weighted logistic MLE with an offset and no
intercept is what :func:`~cleverly.fluctuation.iterative.solve_fluctuation` already runs;
only :math:`(y, \text{offset})` change, from :math:`(Y, \operatorname{logit}\bar Q^0)` to
:math:`(A, \operatorname{logit}\hat g)`.  Sharing
:func:`~cleverly.fluctuation.iterative._newton_logistic` rather than writing a second
Newton loop is deliberate: two solvers would mean two line searches, two failure
vocabularies and two definitions of "converged" for one idea.  The softmax solver
:func:`solve_multinomial_mechanism` keeps that vocabulary: the same damped Newton step, the
same backtracking on the log-likelihood, the same :class:`MechanismFluctuation` record and
failure names.  It is concave, so a Newton step with backtracking converges.

**The tilt is logistic or softmax whatever ``fluctuation=`` says.**  A linear tilt of a
probability is not a probability, and here the tilted mechanism is not merely a regression
target --
it is substituted back into :math:`\Psi`, so a value outside :math:`(0, 1)` would not be
an inaccuracy but a nonsense.  ``fluctuation="linear"`` therefore applies to the outcome
regression only.

**Why the two alternate.**  :math:`H_g` is a function of the targeted :math:`\bar Q^*`
and the outcome covariate :math:`h` is a function of the targeted :math:`g^*`, so neither
can be solved once and left.  The alternation is coordinate ascent on one joint
likelihood -- :math:`P_n \log g_\epsilon(A \mid W)` and the outcome quasi-likelihood are
separate factors of the likelihood of :math:`(A, Y) \mid W`, and each step maximises its
own factor with the other held fixed -- so the joint value never decreases and the loop
converges to a stationary point rather than merely being hoped to settle.
:func:`~cleverly.estimators.targeting.solve_with_mechanism` runs it and records the
per-iteration trace, because a loop that stalls should be visible in
:func:`~cleverly.validation.score_check` rather than inferred.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
from scipy import optimize
from scipy.special import expit, logit

from .._typing import FloatArray
from ._bounded_root import recover_bounded_root
from ._score import quasi_loglik, relative_score, score_columns, score_scale
from .iterative import (
    _LINE_SEARCH_SLACK,
    InitialFit,
    NewtonDetail,
    TargetingFailure,
    _newton_logistic,
    _solve_step,
)

if TYPE_CHECKING:  # pragma: no cover - `interventions` does not import `fluctuation`
    from ..interventions import IPSISet

__all__ = [
    "MECHANISM_BUILDERS",
    "MechanismCarry",
    "MechanismFluctuation",
    "apply_mechanism_tilt",
    "armwise_mechanism_score",
    "mechanism_covariate",
    "mechanism_score",
    "multinomial_mechanism_score",
    "needs_mechanism",
    "register_mechanism",
    "solve_armwise_bounded_mechanism",
    "solve_bounded_mechanism",
    "solve_mechanism",
    "solve_multinomial_mechanism",
    "split_mechanism_carry",
]

#: One item of ``carry`` on this side: a further mechanism moved by the same tilt.
#:
#: A bare array takes the **production** covariate.  A ``(base, covariate)`` pair takes one
#: of its own, which is what an evaluation companion and a foldwise DR-TMLE slab need:
#: :math:`Q_r/g^*` at rows the fit never saw, or built from another fold's reduced
#: regressions, is a different array at the same :math:`\epsilon`.  The counterpart of
#: :data:`~cleverly.fluctuation.iterative.CarryItem` on the outcome side.
MechanismCarry: TypeAlias = "FloatArray | tuple[FloatArray, FloatArray]"


def split_mechanism_carry(
    carry: Sequence[MechanismCarry], default: FloatArray
) -> tuple[tuple[FloatArray, ...], tuple[FloatArray, ...]]:
    """The carried mechanisms and the covariate each of them is tilted along.

    The counterpart of :func:`~cleverly.fluctuation.iterative.split_carry`, written for the
    same reason: one definition of what a carried item is, read by both solvers here.
    """
    bases: list[FloatArray] = []
    covariates: list[FloatArray] = []
    for item in carry:
        if isinstance(item, tuple):
            base, own = item
            bases.append(base)
            covariates.append(own)
        else:
            bases.append(item)
            covariates.append(default)
    return tuple(bases), tuple(covariates)


#: How far from 0 and 1 an initial mechanism is held before its logit is taken.  This is
#: **not** a truncation of the mechanism in the ``g_bounds`` sense -- it does not enter
#: any clever covariate and it cannot move the estimand at a row where the propensity is
#: interior.  It exists because ``logit(0)`` is ``-inf``, and a row whose fitted
#: propensity is exactly 0 or 1 would otherwise put a non-finite offset into the Newton
#: solve.  Such a row is one the fluctuation cannot move anyway: it sits at the boundary
#: of the model, where the submodel through it is degenerate.
_LOGIT_GUARD = 1e-12


@dataclass(frozen=True)
class MechanismFluctuation:
    """The targeted treatment mechanism, and how the solve for it went.

    A sibling of :class:`~cleverly.fluctuation.iterative.Fluctuation` rather than a
    subclass: it reports the same kind of thing about a different equation, and the two
    are carried together on a fit that solves both.

    Parameters
    ----------
    propensity : FloatArray
        ``(n,)`` for two levels, the targeted :math:`g^*(1 \\mid W)`; ``(n, K)`` for more,
        the targeted :math:`g^*(a \\mid W)` with rows on the simplex.  This is what
        :math:`\\Psi(\\delta)` is evaluated at, and what the influence curve's
        :math:`(A - g)` is taken against.  It is **not** written back onto
        :class:`~cleverly.estimators._nuisance.NuisanceEstimates`, which keeps the
        initial cross-fitted mechanism exactly as it keeps the initial
        :math:`\\bar Q` -- so ``retarget`` stays idempotent and the nuisance diagnostics
        keep describing the model that was actually fitted.
    epsilon : FloatArray
        One coefficient per tilt.
    score : FloatArray
        :math:`P_n[H_g (A - g^*)]` after targeting.
    score_scale : FloatArray
        The largest magnitude the score could have had.
    score_initial : FloatArray
        The score before targeting.  The three are reported on the same footing as the
        outcome fluctuation's so that :func:`~cleverly.validation.score_check` can put the
        two equations in one table.

    Attributes
    ----------
    relative_score : float
    """

    propensity: FloatArray
    epsilon: FloatArray
    score: FloatArray
    score_scale: FloatArray
    score_initial: FloatArray
    #: Further mechanisms in carry order share the production coefficients.
    #: For complete Q, each carry projects into its own frozen box and uses
    #: the production block's segment fraction, even when production needed
    #: no projection. Empty when unused. :class:`~cleverly.DRTMLE` asks
    #: for them with an ``evaluation=`` companion and with ``reduced_crossfit="foldwise"``.
    #: Nothing here reads them: they take the tilt and contribute nothing to it.
    carried: tuple[FloatArray, ...] = ()
    converged: bool = True
    n_iter: int = 0
    epsilon_std_error: FloatArray | None = None
    hessian_condition: float | None = None
    loglik: float | None = None
    failure: TargetingFailure | None = None
    #: One ``(outer, q_score, g_score, joint_loglik)`` row per alternation step, filled
    #: in by :func:`~cleverly.estimators.targeting.solve_with_mechanism`. For bounded
    #: DR-TMLE fits the endpoint objective tracks progress and can decrease.
    trace: tuple[tuple[int, float, float, float], ...] = field(default_factory=tuple)
    #: Under a declared stopping rule, the outcome rule ratio the outer exit read at each
    #: round, in step with :attr:`trace`.  Empty under ``stopping="relative"``.
    rule_trace: tuple[float, ...] = field(default_factory=tuple)

    #: The bounded solver's acceptance units. A recovered root can be
    #: interior even though the Newton proposal clipped, so the endpoint
    #: alone cannot distinguish these checks.
    score_rule: Literal["gradient", "mean", "both"] = "gradient"
    #: Complete Q treatment steps only. An accepted segment from a certified
    #: free proposal need not solve the realized fixed-design score (converged).
    segment_valid: bool | None = None
    #: In indicator-major, then stratum order. Epsilon is the free coefficient.
    segment_fractions: FloatArray | None = None

    @property
    def relative_score(self) -> float:
        """Largest score component relative to its maximum possible magnitude."""
        return relative_score(self.score, self.score_scale)


#: Builders of the mechanism clever covariate, keyed by target group.  A registry rather
#: than a branch so that a group needing a mechanism fluctuation declares itself here
#: instead of being added to a list inside the estimator, exactly as
#: :data:`~cleverly.fluctuation.submodel.SUBMODEL_BUILDERS` works for the outcome side.
MECHANISM_BUILDERS: dict[str, Callable[..., FloatArray]] = {}


def register_mechanism(group: str, builder: Callable[..., FloatArray]) -> Callable[..., FloatArray]:
    """Declare that ``group``'s score equation has a treatment-mechanism half."""
    if group in MECHANISM_BUILDERS:
        raise ValueError(f"a mechanism covariate for group {group!r} is already registered")
    MECHANISM_BUILDERS[group] = builder
    return builder


def ipsi_mechanism_covariate(targeted: InitialFit, incremental: IPSISet) -> FloatArray:
    r"""The covariate of the mechanism fluctuation: ``(n, R)`` for two levels, ``(n, K, R)`` else.

    Two levels give the blip weighted by :math:`\partial q_\delta / \partial g`,
    :math:`\delta_r \{\bar Q^*(1, W) - \bar Q^*(0, W)\} / D_{\delta_r}^2`, for the logistic
    submodel.  Three or more levels give :math:`H_r(a, W) = h_r(a, W)\{\bar Q^*(a, W) -
    m_r(W)\}` with :math:`m_r = \sum_a q_r(a)\bar Q^*(a)`, the coefficient of level
    :math:`a` in the mechanism score, for the softmax submodel.  Either reads the *targeted*
    outcome regression, which is why the alternation exists: with the initial
    :math:`\bar Q^0` here the mechanism would be tilted toward the wrong equation.

    The covariate is on the ``[0, 1]`` outcome scale, as every other clever covariate here
    is.  The whole influence curve is mapped back by ``ctx.finish``, and it is linear in the
    outcome, so no term needs unscaling on its own.
    """
    build = _covariate_binary if incremental.n_arms == 2 else _covariate_general
    return build(targeted, incremental)


def _covariate_binary(targeted: InitialFit, incremental: IPSISet) -> FloatArray:
    """``(n, R)``: the blip weighted by ``delta / D^2``, for the logistic submodel."""
    arms = targeted.arms
    blip = np.asarray(arms[1.0], dtype=float) - np.asarray(arms[0.0], dtype=float)
    return np.asarray(incremental.binary_derivative * blip[:, None], dtype=float)


def _covariate_general(targeted: InitialFit, incremental: IPSISet) -> FloatArray:
    """``(n, K, R)``: ``h_r(a)(Qbar*_a - m_r)``, for the softmax submodel."""
    predictions = np.column_stack([targeted.arms[level] for level in targeted.levels])
    mixture = np.einsum("ijr,ij->ir", np.asarray(incremental.values, dtype=float), predictions)
    centred = predictions[:, :, None] - mixture[:, None, :]
    return np.asarray(np.asarray(incremental.weights, dtype=float) * centred, dtype=float)


register_mechanism("ipsi", ipsi_mechanism_covariate)


def needs_mechanism(group: str) -> bool:
    """Whether ``group``'s targeting is unfinished when the outcome fluctuation converges."""
    return group in MECHANISM_BUILDERS


def mechanism_covariate(group: str, targeted: InitialFit, carrier: IPSISet) -> FloatArray:
    """The mechanism clever covariate for ``group``, by registry lookup."""
    try:
        builder = MECHANISM_BUILDERS[group]
    except KeyError:
        raise ValueError(
            f"group {group!r} has no mechanism covariate; registered groups are "
            f"{sorted(MECHANISM_BUILDERS)}. Use register_mechanism() to add one."
        ) from None
    return builder(targeted, carrier)


def mechanism_score(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """``(score, scale)`` for the mechanism equation, without solving it.

    The alternation needs this: after the outcome fluctuation moves, the mechanism
    covariate moves with it, so the score that was solved a moment ago is stale.  Testing
    convergence against a stale score is how a two-equation loop exits having solved one
    of them, which is exactly the failure the ``delta = 1`` identity catches.
    """
    a = np.asarray(treatment, dtype=float).reshape(-1)
    g = np.asarray(propensity, dtype=float).reshape(-1)
    h = np.asarray(covariate, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    everywhere = np.ones(a.size, dtype=bool)
    return score_columns(a, g, h, w, everywhere), score_scale(h, w, everywhere)


def armwise_mechanism_score(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    arms: tuple[float, ...],
) -> tuple[FloatArray, FloatArray]:
    r"""Equation-(9) scores for independent one-vs-rest mechanism fluctuations.

    This is the multi-valued construction used by ``drtmle``: each arm has the binary
    likelihood score ``H_a {1(A=a) - g_a}`` and its own scalar fluctuation.  The columns
    are intentionally not renormalised after targeting.  They are nuisance denominators,
    not a stochastic intervention, and renormalising would disturb every solved score.
    """
    a = np.asarray(treatment, dtype=float).reshape(-1)
    g = np.asarray(propensity, dtype=float)
    h = np.asarray(covariate, dtype=float)
    width = _armwise_width(a, g, h, arms)
    k = len(arms)
    scores: list[float] = []
    scales: list[float] = []
    for column, arm in enumerate(arms):
        score, scale = mechanism_score(
            (a == arm).astype(float), g[:, column], h[:, column : k * width : k], weights
        )
        scores.extend(float(value) for value in score)
        scales.extend(float(value) for value in scale)
    return np.asarray(scores, dtype=float), np.asarray(scales, dtype=float)


def _armwise_width(a: FloatArray, g: FloatArray, h: FloatArray, arms: tuple[float, ...]) -> int:
    """How many covariate columns each arm has: one, or one per baseline stratum.

    The covariate is ``(n, K)``, or ``(n, K S)`` in the stratum-major layout of
    :func:`~cleverly.fluctuation.submodel.stratify_columns`, where arm ``j``'s columns are
    ``j, j + K, ...``.
    """
    k = len(arms)
    if g.shape != (a.size, k) or h.ndim != 2 or h.shape[0] != a.size or h.shape[1] % k:
        raise ValueError(
            f"armwise mechanism must be ({a.size}, {k}) and its covariate ({a.size}, {k}) "
            f"or ({a.size}, {k} S); got {g.shape} and {h.shape}"
        )
    return int(h.shape[1] // k)


def multinomial_mechanism_score(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    r"""``(score, scale)`` of the softmax mechanism equation, without solving it.

    The score of column :math:`r` is :math:`P_n[w\{H_r(A) - \sum_a g_a H_r(a)\}]`.  Its scale
    is :math:`P_n[w\{\max_a H_r(a) - \min_a H_r(a)\}]`, the largest the score could be.  For
    two levels it is the logistic score of the covariate :math:`H(1) - H(0)` and its scale.

    A function of its own and not a branch of :func:`mechanism_score`, which the DR-TMLE
    equations also read.

    Parameters
    ----------
    treatment : ndarray
        ``(n,)`` observed arm codes.
    propensity : ndarray
        ``(n, K)`` mechanism, columns in arm-code order.
    covariate : ndarray
        ``(n, K, R)`` covariate :math:`H_r(a, W)`.
    weights : ndarray
        ``(n,)`` observation weights.

    Returns
    -------
    tuple of ndarray
        The ``(R,)`` score and its ``(R,)`` scale.
    """
    a = np.rint(np.asarray(treatment, dtype=float).reshape(-1)).astype(int)
    g = np.asarray(propensity, dtype=float)
    h = np.asarray(covariate, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if h.ndim != 3 or g.shape != h.shape[:2] or h.shape[0] != a.size:
        raise ValueError(
            f"the softmax mechanism must be ({a.size}, K) and its covariate ({a.size}, K, R); "
            f"got {g.shape} and {h.shape}"
        )
    observed = h[np.arange(a.size), a, :]
    expected = np.einsum("ij,ijr->ir", g, h)
    score = (w[:, None] * (observed - expected)).mean(axis=0)
    scale = (np.abs(w)[:, None] * (h.max(axis=1) - h.min(axis=1))).mean(axis=0)
    return np.asarray(score, dtype=float), np.asarray(scale, dtype=float)


def apply_mechanism_tilt(
    propensity: FloatArray,
    covariate: FloatArray,
    epsilon: FloatArray,
    *,
    bounds: tuple[float, float] | None = None,
) -> FloatArray:
    r""":math:`\operatorname{expit}(\operatorname{logit}\hat g + H_g\epsilon)`, optionally clipped.

    The mechanism tilt written once, so that the two solvers below and every caller moving
    a *further* array by the same fluctuation apply one map rather than three copies of it.
    Unlike the outcome fluctuation there is no step sequence to reproduce: the Newton
    iteration here is on :math:`\epsilon` alone and the array is formed once from the final
    coefficient, which is why this can be a function of ``(base, H, epsilon)`` and
    :attr:`~cleverly.fluctuation.iterative.Fluctuation.carried` cannot.

    ``bounds`` is passed on the branch :func:`solve_bounded_mechanism` takes, and left
    ``None`` on the branch it does not, so a carried array is truncated exactly when the
    array it accompanies was.
    """
    g = np.asarray(propensity, dtype=float).reshape(-1)
    offset = logit(np.clip(g, _LOGIT_GUARD, 1.0 - _LOGIT_GUARD))
    tilt = np.asarray(expit(offset + np.asarray(covariate, dtype=float) @ epsilon), dtype=float)
    return tilt if bounds is None else np.clip(tilt, float(bounds[0]), float(bounds[1]))


def solve_mechanism(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    *,
    max_iter: int = 50,
    tol: float = 1e-12,
    carry: Sequence[MechanismCarry] = (),
) -> MechanismFluctuation:
    r"""Tilt ``propensity`` along ``covariate`` until :math:`P_n[H_g (A - g^*)] = 0`.

    ``propensity`` is :math:`\hat g(1 \mid W)` as an ``(n,)`` array and ``covariate`` the
    ``(n, R)`` matrix :math:`H_g`.  The returned mechanism is
    :math:`\operatorname{expit}(\operatorname{logit}\hat g + \epsilon^\top H_g)`.

    An all-zero covariate is not a failure and not a special case: the score is already
    zero, :math:`\epsilon` is zero and the mechanism comes back untouched.  That happens
    at :math:`\delta = 1`, where the blip weight is finite but the parameter does not
    depend on :math:`g` in a way targeting could improve, and wherever the outcome
    regression finds no treatment effect at all.
    """
    a = np.asarray(treatment, dtype=float).reshape(-1)
    g = np.asarray(propensity, dtype=float).reshape(-1)
    h = np.asarray(covariate, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if h.ndim != 2 or h.shape[0] != a.size:
        raise ValueError(f"mechanism covariate must be ({a.size}, R); got {h.shape}")
    everywhere = np.ones(a.size, dtype=bool)

    offset = logit(np.clip(g, _LOGIT_GUARD, 1.0 - _LOGIT_GUARD))
    before = score_columns(a, g, h, w, everywhere)

    epsilon, converged, detail = _newton_logistic(h, a, offset, w, max_iter=max_iter, tol=tol)
    tilted = np.asarray(expit(offset + h @ epsilon), dtype=float)

    failure: TargetingFailure | None = detail.failure
    if failure is None and not converged:
        failure = "max_iter_reached"
    bases, covariates = split_mechanism_carry(carry, h)
    return MechanismFluctuation(
        propensity=tilted,
        carried=tuple(
            apply_mechanism_tilt(base, own, epsilon)
            for base, own in zip(bases, covariates, strict=True)
        ),
        epsilon=epsilon,
        score=score_columns(a, tilted, h, w, everywhere),
        score_scale=score_scale(h, w, everywhere),
        score_initial=before,
        converged=converged,
        n_iter=max_iter,
        epsilon_std_error=detail.epsilon_std_error,
        hessian_condition=detail.hessian_condition,
        loglik=detail.loglik,
        failure=failure,
    )


def solve_multinomial_mechanism(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    *,
    max_iter: int = 50,
    tol: float = 1e-12,
) -> MechanismFluctuation:
    r"""Tilt a multinomial ``propensity`` along ``covariate`` until its softmax score is zero.

    The submodel is :math:`g_\epsilon(a) \propto \hat g(a)\exp\{\epsilon^\top H(a)\}`.  The
    weighted log-likelihood :math:`\sum_i w_i \log g_\epsilon(A_i \mid W_i)` is concave in
    :math:`\epsilon`, with gradient :math:`\sum_i w_i\{H(A_i) - E_{g_\epsilon}H\}` and
    Hessian :math:`-\sum_i w_i \operatorname{Cov}_{g_\epsilon}(H)`.  A damped Newton step
    with backtracking on the log-likelihood solves it, on the terms
    :func:`~cleverly.fluctuation.iterative._newton_logistic` does for two levels.  Rows stay
    on the simplex.  An all-zero covariate is not a failure: :math:`\epsilon` is zero and the
    mechanism comes back untouched.  A level with :math:`\hat g(a \mid W_i) = 0` keeps zero
    mass in that row at every :math:`\epsilon`.  The two-level :func:`solve_mechanism` clips
    :math:`\hat g` at ``1e-12`` instead, so that its binary arrays are those of the binary
    path before this solver existed.

    Not :func:`solve_armwise_bounded_mechanism`, which fits one unnormalised one-versus-rest
    mechanism per arm for DR-TMLE and does not keep rows on the simplex.

    Parameters
    ----------
    treatment : ndarray
        ``(n,)`` observed arm codes.
    propensity : ndarray
        ``(n, K)`` mechanism :math:`\hat g`, columns in arm-code order.
    covariate : ndarray
        ``(n, K, R)`` covariate :math:`H_r(a, W)`.
    weights : ndarray
        ``(n,)`` observation weights.
    max_iter : int
        Newton iteration limit.
    tol : float
        Convergence threshold on the gradient per unit of weight, and on the step size.

    Returns
    -------
    MechanismFluctuation
        The targeted ``(n, K)`` mechanism, ``epsilon`` of length ``R`` and the score record.
    """
    a = np.rint(np.asarray(treatment, dtype=float).reshape(-1)).astype(int)
    g = np.asarray(propensity, dtype=float)
    h = np.asarray(covariate, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    if h.ndim != 3 or g.shape != h.shape[:2] or h.shape[0] != a.size:
        raise ValueError(
            f"the softmax mechanism must be ({a.size}, K) and its covariate ({a.size}, K, R); "
            f"got {g.shape} and {h.shape}"
        )
    rows = np.arange(a.size)
    # A level the mechanism excludes (g = 0 exactly) stays excluded: the submodel multiplies g
    # by a positive factor, so its mass is zero at every epsilon.  The guard that keeps the
    # logarithm finite applies to a positive g only.  A row with no positive entry is not a
    # distribution, and keeps the guard so that the softmax stays defined.
    support = (g > 0.0) | ~(g > 0.0).any(axis=1, keepdims=True)
    log_g = np.where(support, np.log(np.clip(g, _LOGIT_GUARD, 1.0)), -np.inf)

    def tilted(epsilon: FloatArray) -> FloatArray:
        eta = log_g + h @ epsilon
        eta = eta - eta.max(axis=1, keepdims=True)
        p = np.exp(eta)
        return np.asarray(p / p.sum(axis=1, keepdims=True), dtype=float)

    def loglik(p: FloatArray) -> float:
        return float(np.sum(w * np.log(np.clip(p[rows, a], 1e-15, 1.0))))

    before, scale = multinomial_mechanism_score(a, g, h, w)
    detail = NewtonDetail()
    epsilon = np.zeros(h.shape[2])
    p = tilted(epsilon)
    current = loglik(p)
    detail.loglik = current
    total_weight = float(w.sum())
    iterations = 0
    converged = True
    if h.size and not np.allclose(h, 0.0) and total_weight > 0.0:
        converged = False
        for _ in range(max_iter):
            mean_h = np.einsum("ij,ijr->ir", p, h)
            gradient = (w[:, None] * (h[rows, a, :] - mean_h)).sum(axis=0)
            if np.max(np.abs(gradient)) / total_weight <= tol:
                converged = True
                break
            second = np.einsum("i,ij,ijr,ijs->rs", w, p, h, h)
            hessian = second - np.einsum("i,ir,is->rs", w, mean_h, mean_h)
            detail.observe(hessian)
            step = _solve_step(hessian, gradient)
            if step is None:
                detail.failure = "nonfinite_step"
                break
            # Backtracking, on the terms _newton_logistic gives: the slack is relative to the
            # size of the log-likelihood, so a step near the optimum is not rejected for
            # falling below the floating-point granularity of a number of that size.
            slack = _LINE_SEARCH_SLACK * max(1.0, abs(current))
            factor = 1.0
            for _ in range(30):
                candidate = epsilon + factor * step
                p_candidate = tilted(candidate)
                value = loglik(p_candidate)
                if value >= current - slack:
                    epsilon, p, current = candidate, p_candidate, value
                    detail.loglik = current
                    break
                factor *= 0.5
            else:
                detail.failure = "line_search_exhausted"
                break
            iterations += 1
            if np.max(np.abs(factor * step)) <= tol:
                converged = True
                break
        else:
            detail.failure = "max_iter_reached"
    final = tilted(epsilon) if np.any(epsilon) else g
    failure: TargetingFailure | None = detail.failure
    if failure is None and not converged:
        failure = "max_iter_reached"
    score, _ = multinomial_mechanism_score(a, final, h, w)
    return MechanismFluctuation(
        propensity=final,
        epsilon=epsilon,
        score=score,
        score_scale=scale,
        score_initial=before,
        converged=converged,
        n_iter=iterations,
        epsilon_std_error=detail.epsilon_std_error,
        hessian_condition=detail.hessian_condition,
        loglik=detail.loglik,
        failure=failure,
    )


#: Share of rows pinned against the truncation past which an *unsolved* bounded mechanism
#: equation is called ``"bounds_pinned"`` rather than ``"max_iter_reached"``.  The same 1%
#: :func:`~cleverly.fluctuation.iterative._classify` uses on the outcome side, and
#: for the same reason: below it, a state with a few rows at the boundary is one a solver
#: could still have moved, so the failure is the solver's rather than the geometry's.
_PINNED_SHARE = 0.01


def _finite_mechanism_loglik(value: float | None) -> float:
    if value is None or not np.isfinite(value):
        raise ValueError("the bounded mechanism log likelihood must be present and finite")
    return value


def solve_bounded_mechanism(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    *,
    bounds: tuple[float, float],
    max_iter: int = 50,
    tol: float = 1e-12,
    carry: Sequence[MechanismCarry] = (),
    qualify: Callable[[FloatArray], bool] | None = None,
) -> MechanismFluctuation:
    r"""Tilt ``propensity`` until the score **at the truncated mechanism** is zero.

    :func:`solve_mechanism` solves :math:`P_n[H_g(A - g^*)] = 0` at the raw
    :math:`\operatorname{expit}` tilt.  This solves

    .. math::

        F(\epsilon) = P_n\bigl[w\,H_g\,\{1_a - \bar g_\epsilon\}\bigr] = 0,
        \qquad
        \bar g_\epsilon = \operatorname{clip}
            \bigl(\operatorname{expit}(\operatorname{logit}\hat g + H_g\epsilon),\;
                  \text{lo},\,\text{hi}\bigr),

    where the covariate, including its incoming denominator, stays fixed throughout
    the solve. The outer loop must check the score again after changing the denominator
    or refitting reductions. Solving this inner equation alone cannot establish that the
    final influence curve is centered.

    When no fitting row clips, we retain explicit Newton failures and verify each
    success. A numerically small design that Newton skipped uses the full-sample score.
    Other free successes must satisfy Newton's gradient tolerance per unit weight,
    since a small coefficient step can still move the linear predictor substantially.

    When fitting rows clip, we check the bounded score at the warm start and then,
    if needed, at a hybrid solver proposal. Recovery starts from zero if both miss
    or a free success failed verification. Every recovery candidate must pass the
    scaled equations and the original weighted score test with the full sample divisor.
    Recovery after a small Newton step must also satisfy the gradient tolerance.

    The reported objective uses the guarded log likelihood on the free path and the
    Bernoulli log likelihood of the returned probabilities on the clipped path. It can
    decrease as the bounded score approaches zero. Clipped and recovered roots omit
    proposal curvature and coefficient standard errors. All paths retain the raw
    incoming score.

    **Why not fluctuate inside the bounds instead.**  A smooth bounded submodel --
    :math:`\text{lo} + (\text{hi} - \text{lo})\operatorname{expit}(\operatorname{logit} u_0 +
    H_g\epsilon)` -- never leaves the bounds and needs no projection, and is preferable *to
    post-fit clipping* (``docs/technical-reference/dr-tmle/targeting.md``).  It was
    prototyped and it loses twice.  It is a **different submodel on every fit**, not only on
    the clipping ones: at inert bounds of ``1e-6`` it moved a no-clip fixture's ``psi`` by
    ``2.7e-03`` standard errors where this function moves it by zero.  And where the bound does
    bind it left the final score at ``1.5e-07`` against this branch's ``2.1e-10``, because its
    derivative :math:`(\text{hi} - \text{lo})u(1 - u)` collapses near the bounds.  §7's stated
    reason -- that a projection applied *after* an unconstrained optimisation does not solve
    the clipped state's first-order condition -- is an argument against clipping afterwards,
    which is what this function does not do.

    A flat score can change beyond the next clipping breakpoint. If recovery fails,
    ``bounds_pinned`` describes the share of pinned rows at the retained endpoint.
    Neither this label nor exhaustion of a search budget establishes infeasibility.

    Parameters
    ----------
    bounds : tuple[float, float]
        The ``g_bounds`` truncation, the same pair
        :func:`~cleverly.fluctuation.reduced.reduced_mechanism_covariate` built ``covariate``'s
        denominator at and :func:`~cleverly.inference.influence.reduced_correction_parts`
        reads.  Passing a different pair here would put the residual and the denominator at two
        mechanisms again, which is the defect rather than a variant of it.

    qualify : callable, optional
        Additional convergence test for positive-mass fits. Receives the proposed
        coefficient in original units. A miss continues the existing search.
        Only the production equation may enter this test.

    Notes
    -----
    Not used by ``ipsi``, which calls :func:`solve_mechanism` through
    :func:`~cleverly.estimators.targeting.solve_with_mechanism`.  That estimand is a functional
    of :math:`g` itself and truncating it would move :math:`\Psi(\delta)` rather than
    regularise a denominator, so ``g_bounds`` is refused there outright -- and that path is a
    regression surface, which is why this is a sibling function rather than a keyword on that
    one.
    """
    a = np.asarray(treatment, dtype=float).reshape(-1)
    h = np.asarray(covariate, dtype=float)
    w = np.asarray(weights, dtype=float).reshape(-1)
    lower, upper = float(bounds[0]), float(bounds[1])
    if not 0.0 < lower < upper < 1.0:
        raise ValueError(f"the mechanism truncation must satisfy 0 < lo < hi < 1; got {bounds}")

    g = np.asarray(propensity, dtype=float).reshape(-1)
    if g.shape != a.shape or w.shape != a.shape:
        raise ValueError("mechanism responses, probabilities and weights must align")
    if not np.all((a == 0.0) | (a == 1.0)):
        raise ValueError("the bounded mechanism response must be binary")
    if not np.all(np.isfinite(w) & (w >= 0.0)):
        raise ValueError("bounded mechanism weights must be finite and nonnegative")

    plain = solve_mechanism(a, propensity, h, w, max_iter=max_iter, tol=tol, carry=carry)
    raw = np.asarray(plain.propensity, dtype=float)
    if not np.all((raw >= 0.0) & (raw <= 1.0)):
        raise ValueError("the mechanism proposal must contain finite probabilities")

    def gradient_solved(prediction: FloatArray) -> bool:
        # Match _newton_logistic, including its reduction order and weight divisor.
        gradient = h.T @ (w * (a - prediction))
        return bool(np.max(np.abs(gradient)) / w.sum() <= tol)

    clipped = bool(np.any((raw < lower) | (raw > upper)))
    require_gradient = False
    if not clipped:
        # Match the early exits before _newton_logistic evaluates its objective.
        missing = plain.loglik is None or np.isnan(plain.loglik)
        shortcut = missing and (h.size == 0 or np.allclose(h, 0.0))
        if missing and (shortcut or not np.any(w)):
            plain = replace(plain, loglik=quasi_loglik(a, raw, w))
        _finite_mechanism_loglik(plain.loglik)
        if not plain.converged or not np.any(w):
            return plain
        solved_plain = not np.any(np.abs(plain.score) > tol) if shortcut else gradient_solved(raw)
        if solved_plain and (qualify is None or (plain.failure is None and qualify(plain.epsilon))):
            return replace(plain, score_rule="mean") if shortcut else plain
        # A singular Hessian can leave a failure marker alongside a small
        # step. Keep the diagnosis and endpoint without claiming convergence.
        if plain.failure is not None:
            return replace(plain, converged=False)
        # A small Newton step must pass the gradient test even if its
        # replacement contacts a bound. Skipped designs use the full-sample score.
        require_gradient = not shortcut

    offset = logit(np.clip(g, _LOGIT_GUARD, 1.0 - _LOGIT_GUARD))
    everywhere = np.ones(a.size, dtype=bool)

    def at(epsilon: FloatArray) -> tuple[FloatArray, FloatArray]:
        tilt = np.asarray(expit(offset + h @ epsilon), dtype=float)
        return tilt, np.clip(tilt, lower, upper)

    def residual(epsilon: FloatArray) -> FloatArray:
        return score_columns(a, at(epsilon)[1], h, w, everywhere)

    def endpoint(epsilon: FloatArray) -> tuple[MechanismFluctuation, bool] | None:
        # Check original units on every fitting row, including zero-weight rows.
        if epsilon.shape != plain.epsilon.shape or not np.all(np.isfinite(epsilon)):
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            tilt, prediction = at(epsilon)
            if not np.all(np.isfinite(prediction)):
                return None
            score = score_columns(a, prediction, h, w, everywhere)
            if not np.all(np.isfinite(score)):
                return None
            # A clipped proposal keeps bounded semantics even at an interior root.
            bounded = clipped or bool(np.any((tilt < lower) | (tilt > upper)))
            if bounded:
                # The observation ceiling can be nextafter(1, 0).
                logp = np.where(a == 1.0, np.log(prediction), np.log1p(-prediction))
                loglik = float(np.sum(w * logp))
            else:
                loglik = quasi_loglik(a, prediction, w)
            if not np.isfinite(loglik):
                return None
        converged = bool(np.all(np.abs(score) <= tol))
        if converged and qualify is not None and not qualify(epsilon):
            converged = False
        failure: TargetingFailure | None = None
        if not converged:
            pinned = float(np.mean((tilt <= lower) | (tilt >= upper)))
            failure = "bounds_pinned" if pinned > _PINNED_SHARE else "max_iter_reached"
        fit = replace(
            plain,
            propensity=prediction,
            carried=(),
            epsilon=epsilon,
            score=score,
            converged=converged,
            epsilon_std_error=None,
            hessian_condition=None,
            loglik=loglik,
            failure=failure,
            score_rule="both" if require_gradient else "mean",
        )
        return fit, bounded

    if clipped:
        warm = endpoint(plain.epsilon)
        if warm is None:
            raise ValueError("the bounded mechanism warm start must have a finite endpoint")
        fit, bounded = warm
        if not fit.converged:
            with np.errstate(over="ignore", invalid="ignore"):
                solved = optimize.root(residual, plain.epsilon.copy(), method="hybr")
            hybrid = endpoint(np.asarray(solved.x, dtype=float))
            if hybrid is not None:
                fit, bounded = hybrid
    else:
        fit = replace(plain, converged=False, failure="max_iter_reached")
        bounded = False

    if not fit.converged:
        # Recovery checks the scaled equations before returning coefficients.
        # Verify the original score and any Newton criterion at the mapped fit.
        if qualify is not None:
            candidate = recover_bounded_root(
                a, offset, h, w, bounds, tol, require_gradient=require_gradient, qualify=qualify
            )
        elif require_gradient:
            candidate = recover_bounded_root(a, offset, h, w, bounds, tol, require_gradient=True)
        else:
            candidate = recover_bounded_root(a, offset, h, w, bounds, tol)
        if candidate is not None:
            recovered = endpoint(candidate)
            if (
                recovered is not None
                and recovered[0].converged
                and (not require_gradient or gradient_solved(recovered[0].propensity))
            ):
                fit, bounded = recovered

    # Carries follow the selected fitting endpoint and never choose the branch.
    bases, covariates = split_mechanism_carry(carry, h)
    carried = tuple(
        apply_mechanism_tilt(base, own, fit.epsilon, bounds=bounds if bounded else None)
        for base, own in zip(bases, covariates, strict=True)
    )
    return replace(fit, carried=carried)


def solve_armwise_bounded_mechanism(
    treatment: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    arms: tuple[float, ...],
    *,
    bounds: tuple[float, float],
    max_iter: int = 50,
    tol: float = 1e-12,
    carry: Sequence[MechanismCarry] = (),
) -> MechanismFluctuation:
    r"""Apply :func:`solve_bounded_mechanism` independently to every treatment arm.

    The R ``drtmle`` implementation calls the binary fluctuation once per arm with
    ``1(A=a)`` as its response.  This wrapper is that loop with the package's bounded-root
    convention retained.  Keeping it here makes the multi-arm route reuse the vetted
    binary solver rather than grow a second optimisation implementation. The objective
    sums all one-versus-rest log likelihoods without renormalising the probabilities.
    """
    a = np.asarray(treatment, dtype=float).reshape(-1)
    g = np.asarray(propensity, dtype=float)
    h = np.asarray(covariate, dtype=float)
    width = _armwise_width(a, g, h, arms)
    k = len(arms)

    bases, covariates = split_mechanism_carry(carry, h)
    for base, own in zip(bases, covariates, strict=True):
        if np.asarray(base).shape != g.shape or np.asarray(own).shape != h.shape:
            raise ValueError(
                "an armwise carried mechanism and its covariate must have the same "
                f"shape as the fitted mechanism {g.shape} and covariate {h.shape}; got "
                f"{np.asarray(base).shape} and {np.asarray(own).shape}"
            )

    solved: list[MechanismFluctuation] = []
    for column, arm in enumerate(arms):
        solved.append(
            solve_bounded_mechanism(
                (a == arm).astype(float),
                g[:, column],
                h[:, column : k * width : k],
                weights,
                bounds=bounds,
                max_iter=max_iter,
                tol=tol,
                carry=tuple(
                    (np.asarray(base)[:, column], np.asarray(own)[:, column : k * width : k])
                    for base, own in zip(bases, covariates, strict=True)
                ),
            )
        )

    failures = [fit.failure for fit in solved if fit.failure is not None]
    standard_errors = [fit.epsilon_std_error for fit in solved]
    # Newton leaves NaN when it never formed a Hessian. An infinite condition
    # number from a singular Hessian still contributes to the maximum.
    conditions = [
        fit.hessian_condition
        for fit in solved
        if fit.hessian_condition is not None and not np.isnan(fit.hessian_condition)
    ]
    loglik = sum(_finite_mechanism_loglik(fit.loglik) for fit in solved)
    return MechanismFluctuation(
        propensity=np.column_stack([fit.propensity for fit in solved]),
        carried=tuple(
            np.column_stack([fit.carried[item] for fit in solved]) for item in range(len(bases))
        ),
        epsilon=np.concatenate([fit.epsilon for fit in solved]),
        score=np.concatenate([fit.score for fit in solved]),
        score_scale=np.concatenate([fit.score_scale for fit in solved]),
        score_initial=np.concatenate([fit.score_initial for fit in solved]),
        converged=all(fit.converged for fit in solved),
        n_iter=max((fit.n_iter for fit in solved), default=0),
        epsilon_std_error=(
            None
            if any(value is None for value in standard_errors)
            else np.concatenate([value for value in standard_errors if value is not None])
        ),
        hessian_condition=max(conditions) if conditions and len(conditions) == k else None,
        loglik=_finite_mechanism_loglik(loglik),
        failure=failures[0] if failures else None,
    )
