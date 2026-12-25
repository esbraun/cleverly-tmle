"""Bounding, link functions and the bounded-continuous-outcome transformation.

TMLE for a continuous outcome is carried out on a ``[0, 1]``-scaled version of the
outcome, using a logistic fluctuation, and the resulting estimate is mapped back
to the original scale (Gruber & van der Laan, 2010).  Doing so keeps the targeted
estimate inside the observed range of ``Y`` and makes the fluctuation step a
weighted logistic regression regardless of the outcome type.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

import numpy as np

from .._typing import BoolArray, CumulativeGBounds, FloatArray, GBounds
from ..exceptions import DataError, MethodConfigurationError, RefusalReason
from .records import sentinel_equality

__all__ = [
    "CUMULATIVE_BOUND_CAP",
    "LOGIT_GUARD",
    "OUTCOME_FLOOR_CAP",
    "OutcomeFloor",
    "OutcomeScaler",
    "bound",
    "combined_floor",
    "expit",
    "logit",
    "policy_scale_refusal",
    "resolve_cumulative_g_bounds",
    "resolve_g_bounds",
    "resolve_hazard_floors",
    "resolve_outcome_floor",
]

# Largest magnitude passed to ``exp`` before ``expit`` saturates anyway.
_EXP_CLIP = 709.0

#: The guard of :func:`logit`.  No outcome floor falls under it.
LOGIT_GUARD: float = 1e-12

#: Largest lower bound ``g_bounds="auto"`` sets on a cumulative longitudinal mechanism
#: probability.  It is R ``ltmle``'s fixed ``gbounds`` lower value, which the rate rule
#: crosses at an effective size of 3,702.8: up to 3,702 the rule resolves to exactly this cap.
CUMULATIVE_BOUND_CAP: float = 0.01


def policy_scale_refusal(outcome: str) -> str:
    """R-f1 of X40: a continuous outcome under a modified treatment policy needs ``q_bounds``.

    Parameters
    ----------
    outcome : str
        The outcome column.

    Returns
    -------
    str
        The refusal text.
    """
    return (
        f"a continuous outcome ({outcome!r}) under a modified treatment policy needs q_bounds "
        "equal to its known support. The estimator of Díaz et al. (2023), Section 5.2, maps "
        "the outcome onto [0, 1] with known bounds, and a policy on a continuous dose moves "
        "rows toward doses where few outcomes were recorded, so the bounds must be the "
        "support the outcome can take, not the range this sample shows. Declare "
        "q_bounds=(lower, upper); the fit raises on an outcome outside them and never clips "
        "one"
    )


def bound(x: FloatArray, lower: float, upper: float) -> FloatArray:
    """Clip ``x`` into ``[lower, upper]``.

    A thin wrapper over :func:`numpy.clip` that exists so the intent reads
    clearly at call sites, where bounding is a statistical decision rather than
    a numerical convenience.
    """
    if upper < lower:
        raise ValueError(f"upper bound {upper} is below lower bound {lower}")
    return np.clip(np.asarray(x, dtype=float), lower, upper)


def expit(x: FloatArray) -> FloatArray:
    """Numerically stable inverse logit."""
    z = np.clip(np.asarray(x, dtype=float), -_EXP_CLIP, _EXP_CLIP)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)


def logit(p: FloatArray, eps: float = LOGIT_GUARD) -> FloatArray:
    """Logit with the argument pulled inside ``(0, 1)`` first."""
    q = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.asarray(np.log(q / (1.0 - q)), dtype=float)


#: The largest floor ``submodel_alpha="auto"`` sets.  Written as a complement so that a fit at
#: the cap is clipped at exactly the pair that ``submodel_alpha=0.9995`` clips at.
OUTCOME_FLOOR_CAP: float = 1.0 - 0.9995

#: The number of effective events, or of effective residuals, under which a clipped fit is
#: not covered by the argument for the rule.
FEW_EVENTS: float = 10.0


@sentinel_equality
@dataclass(frozen=True)
class OutcomeFloor:
    """The interval that logistic targeting keeps the outcome predictions in.

    The caller resolves it once with :func:`resolve_outcome_floor` and passes the same
    object to the solver and to everything else that clips.

    Parameters
    ----------
    lower, upper : float
        The interval, on the scale of the solver.
    every_step : bool
        Whether the predictions are clipped again after each step.  A clip after a step
        leaves the score unsolved, so only an explicit ``submodel_alpha`` and the hazard
        walks ask for it.
    clip_start : bool
        Whether the solve starts at an initial fit and clips it.  ``False`` for a call that
        continues from a targeted fit (:meth:`continued`).
    events : float
        The smallest effective number of events over the groups that have one, or ``nan``.
    moved : float
        The share of the scored rows whose initial prediction the interval moves.
    few_events : bool
        Whether a group has a prediction beyond the cap and fewer than
        :data:`FEW_EVENTS` effective events or effective residuals.
    """

    lower: float
    upper: float
    every_step: bool = False
    clip_start: bool = True
    events: float = float("nan")
    moved: float = 0.0
    few_events: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.lower < self.upper < 1.0:
            raise ValueError(
                f"an outcome floor needs 0 < lower < upper < 1; got {(self.lower, self.upper)}"
            )

    @classmethod
    def fixed(cls, alpha: float) -> OutcomeFloor:
        """The symmetric pair ``[1 - alpha, alpha]`` of R's ``tmle``, applied at every step."""
        if not 0.5 < alpha < 1.0:
            raise MethodConfigurationError(f"alpha must lie in (0.5, 1); got {alpha}")
        return cls(1.0 - alpha, float(alpha), every_step=True)

    @property
    def logits(self) -> tuple[float, float]:
        """The interval on the logit scale, which is exactly symmetric when the pair is."""
        high = float(np.log(self.upper / (1.0 - self.upper)))
        if self.lower == 1.0 - self.upper:
            return -high, high
        return float(np.log(self.lower / (1.0 - self.lower))), high

    @property
    def clips_start(self) -> bool:
        """Whether a solve clips the predictions it starts from."""
        return self.clip_start or self.every_step

    @property
    def edges(self) -> tuple[float, float]:
        """The values a pinned prediction sits at: the pair, or the guard of ``logit``."""
        if self.every_step:
            return self.lower, self.upper
        return LOGIT_GUARD, 1.0 - LOGIT_GUARD

    def start(self, p: FloatArray) -> FloatArray:
        """The predictions a solve starts from."""
        return bound(p, self.lower, self.upper) if self.clips_start else p

    def step(self, p: FloatArray) -> FloatArray:
        """The predictions after a step."""
        return bound(p, self.lower, self.upper) if self.every_step else p

    def continued(self) -> OutcomeFloor:
        """The floor of a solve that starts at a fit which was already targeted."""
        return replace(self, clip_start=False)


def combined_floor(
    floors: Sequence[OutcomeFloor],
    sizes: Sequence[int],
    scored: Sequence[FloatArray] | None = None,
) -> OutcomeFloor:
    """One floor for several sets of rows: the widest interval, the fewest events, any warning.

    Parameters
    ----------
    floors : sequence of OutcomeFloor
        The floor of each set.
    sizes : sequence of int
        The rows of each set, which weight the share moved.
    scored : sequence of ndarray, optional
        The scored initial predictions of each set, for one solve over all the sets.  The
        share moved is then the one the common interval moves, not the mean over the sets.

    Returns
    -------
    OutcomeFloor
        The floor of one solve over all the sets, or the record of one solve per set.
    """
    known = [floor.events for floor in floors if np.isfinite(floor.events)]
    lower = min(floor.lower for floor in floors)
    upper = max(floor.upper for floor in floors)
    shares = (
        [floor.moved for floor in floors]
        if scored is None
        else [float(np.mean((q < lower) | (q > upper))) if q.size else 0.0 for q in scored]
    )
    return replace(
        floors[0],
        lower=lower,
        upper=upper,
        events=min(known) if known else float("nan"),
        moved=float(np.average(shares, weights=sizes)),
        few_events=any(floor.few_events for floor in floors),
    )


def resolve_outcome_floor(
    spec: float | str,
    y: FloatArray,
    initial: FloatArray,
    weights: FloatArray,
    *,
    groups: Sequence[FloatArray | BoolArray],
    counts: FloatArray | None = None,
    withheld: BoolArray | None = None,
    cap: float = OUTCOME_FLOOR_CAP,
) -> OutcomeFloor:
    r"""Turn a ``submodel_alpha`` specification into the interval of one targeting solve.

    A number gives the fixed symmetric pair.  ``"auto"`` follows the outcome.  For a group
    with weights :math:`w`, let :math:`E = (\sum w y)^2 / \sum (w y)^2` be its effective
    number of events and

    .. math::

        r(y) = \frac{\min\{\sqrt{\sum w^2 y^2}, \sqrt{\sum w^2 (y - Q)^2}\}}
                    {\sum w \; \max(1, \log E)}.

    The first term is the mean over :math:`\sqrt E`.  The floor is the smallest
    :math:`r(y)` over the groups and one minus the ceiling is the smallest
    :math:`r(1 - y)`, each at most ``cap``.

    Parameters
    ----------
    spec : float or "auto"
        The ``submodel_alpha`` of the fit.
    y : ndarray of shape (n,)
        The outcomes of the scored rows, on the scale of the solver.
    initial : ndarray of shape (n,)
        The initial predictions of the same rows, before any clip.
    weights : ndarray of shape (n,)
        The observation weights.  Never the inverse-probability weights or the clever
        covariate: the floor describes the outcome, not the mechanism.
    groups : sequence of ndarray of shape (n,)
        One mask, or one non-negative weight per row, for each set of rows that carries a
        reported mean.  Groups may overlap.
    counts : ndarray of shape (n,), optional
        How often each row occurs, for a bootstrap that draws frequencies.
    withheld : ndarray of bool, shape (n,), optional
        The rows whose means lose their interval whatever the floor is.  A group inside them
        does not count for ``few_events``.
    cap : float
        The largest floor.

    Returns
    -------
    OutcomeFloor
        The interval, with the counts that the diagnostics and the support label read.
    """
    fixed = None if spec == "auto" else OutcomeFloor.fixed(float(spec))
    y = np.asarray(y, dtype=float).reshape(-1)
    q = np.asarray(initial, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    c = np.ones_like(w) if counts is None else np.asarray(counts, dtype=float).reshape(-1)
    lower = upper = cap
    smallest = float("inf")
    few = False
    for group in groups:
        share = np.asarray(group, dtype=float).reshape(-1)
        keep = (share * w * c) > 0.0
        if not keep.any():
            continue
        if keep.all():
            v, k, yy, qq = share * w, c, y, q
        else:
            v, k, yy, qq = (share * w)[keep], c[keep], y[keep], q[keep]
        residual = yy - qq
        spread = float(np.sum(k * (v * residual) ** 2))
        mass = float(np.sum(k * v))
        r_low, e_low = _floor_rate(yy, v, k, mass, spread)
        r_high, e_high = _floor_rate(1.0 - yy, v, k, mass, spread)
        lower, upper = min(lower, r_low), min(upper, r_high)
        smallest = min(smallest, e_low or np.inf, e_high or np.inf)
        below, above = bool(np.any(qq < cap)), bool(np.any(qq > 1.0 - cap))
        if (below or above) and not (withheld is not None and np.all(withheld[keep])):
            few = few or (
                (below and e_low < FEW_EVENTS)
                or (above and e_high < FEW_EVENTS)
                or _effective_residuals(yy, residual, v, k) < FEW_EVENTS
            )
    pair = (
        (float(max(lower, LOGIT_GUARD)), float(1.0 - max(upper, LOGIT_GUARD)))
        if fixed is None
        else (fixed.lower, fixed.upper)
    )
    scored = c > 0.0
    total = float(np.sum(c))
    moved = scored & ((q < pair[0]) | (q > pair[1]))
    return OutcomeFloor(
        *pair,
        every_step=fixed is not None,
        events=smallest if np.isfinite(smallest) else float("nan"),
        moved=float(np.sum(c[moved])) / total if total > 0.0 else 0.0,
        few_events=few,
    )


def _floor_rate(
    y: FloatArray, w: FloatArray, counts: FloatArray, mass: float, spread: float
) -> tuple[float, float]:
    """``r(y)`` and the effective number of events of one group; a group without any is skipped."""
    return _rate_of(
        float(np.sum(counts * w * y)), float(np.sum(counts * (w * y) ** 2)), spread, mass
    )


def _rate_of(total: float, square: float, spread: float, mass: float) -> tuple[float, float]:
    """``r(y)`` and the effective number of events, from the sums of one group."""
    if not square > 0.0:
        return float("inf"), 0.0
    events = total**2 / square
    rate = float(np.sqrt(min(square, spread))) / (mass * max(1.0, np.log(max(events, 1.0))))
    return rate, events


def resolve_hazard_floors(
    spec: float | str,
    events: FloatArray,
    initial: FloatArray,
    groups: Sequence[FloatArray],
    ends: Sequence[int],
    *,
    cap: float = OUTCOME_FLOOR_CAP,
) -> tuple[OutcomeFloor, ...]:
    r"""The interval of a hazard walk at each reported horizon.

    The rows of a group are its person-visits up to the horizon.  The floor is the smallest
    :math:`r(y)` of :func:`resolve_outcome_floor` over the groups and causes.  The ceiling
    leaves the residual term out: a rare hazard has small residuals, so that term would raise
    the ceiling in almost every fit.  The walks clip after every step, so ``every_step`` is
    true.

    Parameters
    ----------
    spec : float or "auto"
        The ``submodel_alpha`` of the fit.
    events : ndarray of shape (n, T, J)
        The event of each cause at each person-visit, a fraction where the outcome is one.
    initial : ndarray of shape (n, T, J)
        The initial hazards at the observed treatment, before any clip.
    groups : sequence of ndarray of shape (n, T)
        The weight of each person-visit in each group, zero off the risk set.  It never
        holds an inverse probability.
    ends : sequence of int
        The last visit of each horizon, counted from one.
    cap : float
        The largest floor.

    Returns
    -------
    tuple of OutcomeFloor
        One interval per horizon.
    """
    y = np.asarray(events, dtype=float)
    q = np.asarray(initial, dtype=float)
    n_causes = y.shape[2]
    last = np.asarray([int(end) - 1 for end in ends], dtype=int)
    fixed = None if spec == "auto" else OutcomeFloor.fixed(float(spec))
    lower = np.full(last.size, cap)
    upper = np.full(last.size, cap)
    smallest = np.full(last.size, np.inf)
    few = np.zeros(last.size, dtype=bool)
    counted = np.zeros(y.shape[:2], dtype=bool)

    def through(values: FloatArray) -> FloatArray:
        """The running sum over the visits, read at each horizon."""
        return np.asarray(np.cumsum(values.sum(axis=0))[last], dtype=float)

    for group in groups:
        v = np.asarray(group, dtype=float)
        scored = v > 0.0
        counted |= scored
        mass = through(np.where(scored, v, 0.0))
        for j in range(n_causes):
            yy = np.where(scored, y[..., j], 0.0)
            non = np.where(scored, 1.0 - y[..., j], 0.0)
            residual = np.where(scored, y[..., j] - q[..., j], 0.0)
            binary = bool(np.all((yy == 0.0) | (yy == 1.0)))
            size = residual**2 if binary else np.abs(residual)
            total, square = through(v * yy), through((v * yy) ** 2)
            others, others_square = through(v * non), through((v * non) ** 2)
            spread = through((v * residual) ** 2)
            carried = through(v * size)
            below = np.cumsum((scored & (q[..., j] < cap)).any(axis=0))[last] > 0
            above = np.cumsum((scored & (q[..., j] > 1.0 - cap)).any(axis=0))[last] > 0
            for h in range(last.size):
                if not mass[h] > 0.0:
                    continue
                low, e_low = _rate_of(total[h], square[h], spread[h], mass[h])
                high, e_high = _rate_of(others[h], others_square[h], np.inf, mass[h])
                lower[h], upper[h] = min(lower[h], low), min(upper[h], high)
                smallest[h] = min(smallest[h], e_low or np.inf, e_high or np.inf)
                held = carried[h] ** 2 / spread[h] if spread[h] > 0.0 else 0.0
                few[h] |= (
                    (below[h] and e_low < FEW_EVENTS)
                    or (above[h] and e_high < FEW_EVENTS)
                    or ((below[h] or above[h]) and held < FEW_EVENTS)
                )
    out = []
    for h, end in enumerate(last.tolist()):
        pair = (
            (max(float(lower[h]), LOGIT_GUARD), 1.0 - max(float(upper[h]), LOGIT_GUARD))
            if fixed is None
            else (fixed.lower, fixed.upper)
        )
        visits = counted[:, : end + 1]
        outside = visits & ((q < pair[0]) | (q > pair[1])).any(axis=2)[:, : end + 1]
        n_visits = int(np.count_nonzero(visits))
        out.append(
            OutcomeFloor(
                *pair,
                every_step=True,
                events=float(smallest[h]) if np.isfinite(smallest[h]) else float("nan"),
                moved=int(np.count_nonzero(outside)) / n_visits if n_visits else 0.0,
                few_events=bool(few[h]),
            )
        )
    return tuple(out)


def _effective_residuals(
    y: FloatArray, residual: FloatArray, w: FloatArray, counts: FloatArray
) -> float:
    """How many rows carry the residual variance; zero when every residual is zero."""
    square = float(np.sum(counts * (w * residual) ** 2))
    if not square > 0.0:
        return 0.0
    binary = bool(np.all((y == 0.0) | (y == 1.0)))
    size = residual**2 if binary else np.abs(residual)
    return float(np.sum(counts * w * size)) ** 2 / square


#: Target groups whose clever covariate reweights one arm by the propensity **odds**
#: ``g1 / g0``, and so needs the tighter ``for_att=True`` truncation.  Every other group
#: divides by ``g`` once, like the mean family, and takes the ordinary bound.
#:
#: A named set rather than the ``group == "mean"`` test the three call sites used to
#: repeat.  That test was written when ``mean``, ``att`` and ``atc`` were the only groups,
#: where "not mean" *was* "an odds"; as groups were added they silently inherited the ATT
#: bound instead -- and a group registered through
#: :func:`~cleverly.fluctuation.register_submodel` inherited it too, with nothing saying
#: so.  The point summary reports this bound as the "ATT/ATC" one, which
#: is what it now is.
CONDITIONAL_GROUPS: frozenset[str] = frozenset({"att", "atc"})


def g_bounds_for(
    group: str, mean_bounds: tuple[float, float], conditional_bounds: tuple[float, float]
) -> tuple[float, float]:
    """Which of a fit's two truncation bounds applies to ``group``."""
    return conditional_bounds if group in CONDITIONAL_GROUPS else mean_bounds


def resolve_g_bounds(spec: GBounds, n: float, *, for_att: bool = False) -> tuple[float, float]:
    """Turn a user-facing ``g_bounds`` specification into an explicit pair.

    ``"auto"`` gives ``5 / (sqrt(n) * log(n))`` for the mean/ATE family, which is the
    sample-size default of R's ``tmle`` 2.1.1, and a fixed ``0.025`` for the ATT and ATC,
    whose influence curves are more sensitive to small ``1 - g(W)`` in the control arm.
    The ATT/ATC value is this package's choice: the pinned ``tmle`` 2.1.1 bounds its ATT
    mechanism at ``c(gbound, 1 - gbound)`` with the same sample-size ``gbound``.

    ``n`` is a float rather than a count because a weighted fit passes its *effective*
    sample size.  The rule is a bias-variance compromise -- truncate hard enough that the
    variance of ``1/g`` stays controlled, loosely enough that the truncation bias vanishes
    -- and the sample size governing both sides is the one the estimator's variance is
    really working from.  Under a design effect of 4 the row count would set a bound
    nearly three times too loose.  This is a deliberate divergence from R's ``tmle``,
    which resolves the rule at the row count whatever the weights say; it takes effect
    only for weighted fits, and is reported in the summary when it does.
    """
    if isinstance(spec, str):
        if spec != "auto":
            raise MethodConfigurationError(
                f"g_bounds must be 'auto', a float, or a pair; got {spec!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        lower = 0.025 if for_att else _auto_rate(n)
        lower = float(min(lower, 0.5 - 1e-9))
        return lower, 1.0 - lower

    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        lower = float(spec)
        if not 0.0 < lower < 0.5:
            raise MethodConfigurationError(
                f"scalar g_bounds must lie in (0, 0.5); got {lower}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        return lower, 1.0 - lower

    lower, upper = _bounds_pair(spec, "g_bounds")
    if not 0.0 < lower < upper < 1.0:
        raise MethodConfigurationError(
            f"g_bounds pair must satisfy 0 < lower < upper < 1; got {(lower, upper)}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    return lower, upper


def _auto_rate(n: float) -> float:
    """The ``g_bounds="auto"`` rate ``5 / (sqrt(n) * log(n))``, refused below ``n = 3``."""
    if n < 3:
        raise DataError(
            "g_bounds='auto' needs an effective sample size of at least 3; got "
            f"{n:.3g}. With sampling weights the effective size is the Kish size "
            "(sum w)^2 / sum w^2, which one dominant weight drives toward 1.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Trim the weights, or pass an explicit g_bounds=.",
        )
    return float(5.0 / (np.sqrt(n) * np.log(n)))


def _bounds_pair(spec: object, name: str) -> tuple[float, float]:
    """``spec`` as a pair of two finite floats, or a refusal that names the argument."""
    try:
        values = [float(value) for value in cast("tuple[float, float]", spec)]
    except (TypeError, ValueError):
        values = []
    if len(values) != 2 or not all(np.isfinite(values)):
        raise MethodConfigurationError(
            f"{name} must be a pair (lower, upper) of finite numbers; got {spec!r}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    return values[0], values[1]


def auto_g_bounds_saturated(n: float) -> bool:
    """Whether ``g_bounds="auto"`` at sample size ``n`` truncates every propensity to 0.5.

    The rule ``5 / (sqrt(n) * log(n))`` reaches its cap of one half near ``n = 15``, so a
    weighted fit whose Kish effective size falls there or below would discard the treatment
    mechanism.  Below 3 the rule is undefined.

    Parameters
    ----------
    n : float
        The (effective) sample size the bound is resolved at.

    Returns
    -------
    bool
        ``True`` when the rule is undefined or saturated at ``n``.
    """
    return bool(n < 3 or 5.0 / (np.sqrt(n) * np.log(n)) >= 0.5 - 1e-9)


def resolve_cumulative_g_bounds(
    spec: CumulativeGBounds, n: float | None = None
) -> tuple[float, float]:
    """Turn a cumulative longitudinal ``g_bounds`` specification into an explicit pair.

    ``"auto"`` gives ``(min(0.01, 5 / (sqrt(n) * log(n))), 1.0)``: the point-treatment
    rate of :func:`resolve_g_bounds`, capped at R ``ltmle``'s fixed lower value. The two
    cross at an effective size of 3,702.8, so up to 3,702 the rule returns exactly ``0.01``.
    Above it the bound shrinks with ``n``, and no R comparator exists. The rate removes the
    truncation bias and its omitted term ``(1 - g / g_b) (Q* - Q0)`` only once it falls
    below the smallest cumulative probability. A law with no floor on that probability
    stays in the binding regime, and the rule gives no double-robustness guarantee.

    The rate is the sample-size rule of Gruber et al. (2022, *Am J Epidemiol*
    191(9):1640-1651, p. 1642) for a marginal point-treatment effect, at the plain sample
    size. Its use on a cumulative probability and its reading of the Kish size are this
    package's extensions, which no published rule or theorem covers.

    A scalar is lower-only shorthand: unlike a point-treatment propensity, the
    regimen-specific cumulative probability is already for the selected path and no
    complementary arm is constructed from it, so the upper value is one.

    Parameters
    ----------
    spec : float, tuple of float, or "auto"
        The ``g_bounds`` argument of a longitudinal estimator.
    n : float, optional
        The effective sample size: the Kish size ``(sum w)^2 / sum w^2`` of the sampling
        weights, or the row count without them. ``"auto"`` needs it; an explicit bound
        ignores it.

    Returns
    -------
    tuple of float
        The ``(lower, upper)`` pair, with ``0 < lower < upper <= 1``.

    Raises
    ------
    MethodConfigurationError
        When ``spec`` is a string other than ``"auto"``, ``"auto"`` comes without ``n``,
        or a bound lies outside ``(0, 1]``.
    DataError
        When ``"auto"`` meets an effective size below 3, where the rate is undefined.
    """
    if isinstance(spec, str):
        if spec != "auto":
            raise MethodConfigurationError(
                f"cumulative g_bounds must be 'auto', a float, or a pair; got {spec!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if n is None:
            raise MethodConfigurationError(
                "g_bounds='auto' resolves at the effective sample size, and none was given.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass n=, or an explicit (lower, upper) pair.",
            )
        return min(CUMULATIVE_BOUND_CAP, _auto_rate(n)), 1.0

    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        lower = float(spec)
        if not 0.0 < lower < 1.0:
            raise MethodConfigurationError(
                f"scalar cumulative g_bounds must lie in (0, 1); got {lower}"
            )
        return lower, 1.0

    lower, upper = (float(v) for v in cast("tuple[float, float]", spec))
    if not 0.0 < lower < upper <= 1.0:
        raise MethodConfigurationError(
            f"cumulative g_bounds pair must satisfy 0 < lower < upper <= 1; got {(lower, upper)}"
        )
    return lower, upper


@dataclass(frozen=True)
class OutcomeScaler:
    """Maps a bounded continuous outcome onto ``[0, 1]`` and back.

    Attributes
    ----------
    lower, upper:
        The assumed support of the outcome.  Estimates are mapped back with
        ``range = upper - lower``; a *level* (a mean such as ``EY1``) maps back as
        ``lower + range * value`` while a *difference* (ATE, ATT, ATC) and every
        influence curve maps back as ``range * value`` — the location shift
        cancels in a contrast and does not affect a centred influence curve.
    """

    lower: float
    upper: float

    @property
    def range(self) -> float:
        return self.upper - self.lower

    @classmethod
    def identity(cls) -> OutcomeScaler:
        """Scaler for outcomes already on ``[0, 1]`` (binary or proportions)."""
        return cls(0.0, 1.0)

    @classmethod
    def from_outcome(
        cls,
        y: FloatArray,
        bounds: tuple[float, float] | None = None,
        *,
        pad: float = 0.1,
    ) -> OutcomeScaler:
        """Derive a scaler from the observed outcome.

        With ``bounds=None`` the observed range is widened by ``pad`` (10% by
        default) on each side, so the targeted estimate is not pinned to the
        sample extremes.  Pass ``bounds`` explicitly whenever the outcome has a
        known support -- it is the analogue of ``Qbounds`` in R's ``tmle``.
        """
        finite = np.asarray(y, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            raise DataError("cannot derive outcome bounds: no finite outcome values")

        if bounds is not None:
            lower, upper = _bounds_pair(bounds, "q_bounds")
            if upper <= lower:
                raise MethodConfigurationError(
                    f"q_bounds must satisfy lower < upper; got {(lower, upper)}",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            if finite.min() < lower or finite.max() > upper:
                raise DataError(
                    "observed outcomes fall outside q_bounds "
                    f"{(lower, upper)}: observed range "
                    f"{(float(finite.min()), float(finite.max()))}",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative="Declare q_bounds that contain every observed outcome.",
                )
            return cls(lower, upper)

        lo, hi = float(finite.min()), float(finite.max())
        if hi == lo:
            # Degenerate outcome: widen by a unit so the scaler stays invertible.
            return cls(lo - 0.5, hi + 0.5)
        width = hi - lo
        return cls(lo - pad * width, hi + pad * width)

    def scale(self, y: FloatArray) -> FloatArray:
        """Map outcomes onto ``[0, 1]``."""
        return np.asarray((np.asarray(y, dtype=float) - self.lower) / self.range, dtype=float)

    def unscale_level(self, value: float) -> float:
        """Map a mean back onto the original outcome scale."""
        return self.lower + self.range * value

    def unscale_difference(self, value: float) -> float:
        """Map a contrast of means back onto the original outcome scale."""
        return self.range * value

    def unscale_levels(self, values: FloatArray) -> FloatArray:
        """:meth:`unscale_level` applied elementwise to an array of predictions.

        A matrix of counterfactual predictions -- one column per arm, regime or cell --
        mapped back onto the outcome's own scale.  It is the same ``lower + range * v``
        the scalar method is, and it exists because three call sites had written that
        expression out rather than call a method annotated for one mean.

        The identity scaler returns the array rather than rebuilding it.  That is an
        allocation saved and not a difference: ``0.0 + 1.0 * v`` is ``v`` for every value
        a prediction can take.
        """
        array = np.asarray(values, dtype=float)
        if self.is_identity:
            return array
        return np.asarray(self.lower + self.range * array, dtype=float)

    def unscale_influence(self, ic: FloatArray) -> FloatArray:
        """Map an influence curve back onto the original outcome scale."""
        return np.asarray(self.range * np.asarray(ic, dtype=float), dtype=float)

    @property
    def is_identity(self) -> bool:
        return self.lower == 0.0 and self.upper == 1.0
