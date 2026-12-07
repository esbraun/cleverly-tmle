"""The laws of the X131 study ``survival-calibration-continuous`` (plan rev 5, section 5).

Baseline ``L1, L2 ~ N(0, 1)`` and ``L3 ~ Bernoulli(0.5)``, independent; ``logit P(A = 1 | L)
= 0.3 L1 - 0.4 L2 + 0.3 L3``. Every hazard is Weibull-type, ``lambda(t | x) = lambda0 k t^(k-1)
exp(eta(x))`` with the common shape :data:`SHAPE`, so a main-terms Cox model is correctly
specified exactly when ``eta`` is linear in ``(A, L1, L2, L3)`` and constant in time.

=========  =====================================================================================
law        construction
=========  =====================================================================================
``C``      event ``eta = 0.5 L1 + 0.3 L2 - 0.4 A + 0.3 L3`` at scale :data:`EVENT_SCALE`;
           censoring ``eta_c = 0.4 L2 + 0.3 L1 - 0.2 A`` at scale ``CENSORING_SCALE["C"]``
``Cc``     ``C`` with a competing cause ``eta_2 = -0.3 L1 + 0.4 L3`` at :data:`COMPETING_SCALE`
``Ch``     ``C`` with the censoring scale raised for an event share of about 0.20
``C10``    ``C`` with the censoring scale raised for an event share of about 0.10 (pilot only)
``NPH``    ``C`` with the event coefficient of ``L1`` at ``0.2 + h`` before the knot
           :func:`event_knot` and ``0.2 - h`` after it
``INT``    ``C`` with ``gamma L1 L2`` added to the event ``eta`` (:data:`INTERACTION`)
``CW``     ``C`` with the censoring coefficient of ``L2`` at ``+b`` before the knot
           :func:`censoring_knot` and ``-b`` after it
``NPHc``,  each wrong law with ``Cc``'s competing cause
``INTc``,
``CWc``
=========  =====================================================================================

Part B (``survival-calibration-local``) adds laws whose interaction size is a field
(:func:`interaction_law`): ``INT55`` and ``INT55c`` are ``INT`` and ``INTc`` with ``gamma``
of their own, and ``CINT`` and ``CINTc`` are ``C`` and ``Cc`` with ``gamma_c L1 L2`` added to the
censoring ``eta_c``, the omitted censoring interaction a main-terms censoring model misses.

``h`` and ``b`` are the switch sizes (:data:`SWITCH`), which the design test sizes by the
large-sample noncentrality method (plan section 5). A switch's knot splits the window the fits
read: the time before which half of the proportional base law's occurrences before its ``t80``
fall (events of any cause for ``NPH``, censorings for ``CW``), the base being ``Cc`` for a ``c``
law and ``C`` otherwise. The fits stop at the target time, so a knot past it, or near it, would
leave a switch the window cannot see. The event share (events of any cause before the cut over
``n``), the 80th percentile ``t80`` of the observed time and the knots are
computed from the law by a Gauss-Hermite sum over ``(L1, L2)`` and an exact sum over ``(L3,
A)``; the event share splits each step of a time grid by the hazard increments (:func:`shares`).
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.special import expit

#: The Weibull shape of every hazard.
SHAPE: Final[float] = 1.5
#: The baseline scale of the cause-1 hazard.
EVENT_SCALE: Final[float] = 0.7
#: The baseline scale of the competing cause of the ``c`` laws.
COMPETING_SCALE: Final[float] = 0.3
#: The censoring baseline scale of each censoring family: ``C`` (about 36% censored before
#: the cut), ``Ch`` (event share about 0.20) and ``C10`` (event share about 0.10).
CENSORING_SCALE: Final[Mapping[str, float]] = {"C": 0.6, "Ch": 2.2, "C10": 5.2}
#: ``gamma`` of the omitted interaction ``gamma L1 L2`` of ``INT`` and ``INTc``.
INTERACTION: Final[float] = 1.0
#: The centre of the ``NPH`` switch: the ``L1`` coefficient runs at ``0.2 + h`` then ``0.2 - h``.
NPH_CENTRE: Final[float] = 0.2
#: The stated switch sizes the design test starts from: ``h = 0.7`` (``+0.9`` to ``-0.5``) and
#: ``b = 1.1`` (plan section 5).
STATED_SWITCH: Final[Mapping[str, float]] = {"NPH": 0.7, "NPHc": 0.7, "CW": 1.1, "CWc": 1.1}
#: The declared switch sizes: the first size of the noncentrality search
#: (:mod:`tests.studies.survival_calibration_continuous_switch`) whose median ``lambda`` reaches
#: 20 at ``n = 2000``, read off ``survival_calibration_continuous_switch.json``.
SWITCH: Final[Mapping[str, float]] = {"NPH": 0.7, "NPHc": 1.1, "CW": 1.1, "CWc": 1.2}

COVARIATES: Final[tuple[str, ...]] = ("L1", "L2", "L3")
TREATMENT: Final[str] = "A"


@dataclass(frozen=True)
class Law:
    """One law of the study.

    Parameters
    ----------
    name : str
        The law's name.
    censoring : str
        The censoring family, a key of :data:`CENSORING_SCALE`.
    competing : bool
        Whether a competing cause is present.
    event : {"cox", "nph", "int"}
        The cause-1 hazard: proportional, the ``L1`` switch, or the omitted interaction.
    censoring_kind : {"cox", "cw", "int"}
        The censoring hazard: proportional, the ``L2`` switch, or ``gamma L1 L2`` added.
    size : float or None
        The switch size, or ``None`` for the declared :data:`SWITCH` (the design test's
        noncentrality search reads other sizes).
    gamma : float or None
        The omitted interaction's size: the event's on ``event="int"`` (``None`` reads
        :data:`INTERACTION`), the censoring's on ``censoring_kind="int"``.
    """

    name: str
    censoring: str = "C"
    competing: bool = False
    event: str = "cox"
    censoring_kind: str = "cox"
    size: float | None = None
    gamma: float | None = None

    @property
    def correct(self) -> bool:
        """Whether main-terms Cox models of every hazard are correctly specified."""
        return self.event == "cox" and self.censoring_kind == "cox"

    @property
    def switch(self) -> float:
        """The law's switch size, or 0 on a law without a switch."""
        if self.size is not None:
            return float(self.size)
        return float(SWITCH.get(self.name, 0.0))

    @property
    def interaction(self) -> float:
        """The event's omitted interaction, or 0 on a law without one."""
        if self.event != "int":
            return 0.0
        return float(INTERACTION if self.gamma is None else self.gamma)

    @property
    def censoring_interaction(self) -> float:
        """The censoring's omitted interaction, or 0 on a law without one."""
        return float(self.gamma or 0.0) if self.censoring_kind == "int" else 0.0


#: The Part B laws with an interaction size of their own: ``name -> (base fields)``.
INTERACTION_LAWS: Final[Mapping[str, Mapping[str, object]]] = {
    "INT55": {"event": "int"},
    "INT55c": {"event": "int", "competing": True},
    "CINT": {"censoring_kind": "int"},
    "CINTc": {"censoring_kind": "int", "competing": True},
}


def interaction_law(name: str, gamma: float) -> Law:
    """The Part B law ``name`` (a key of :data:`INTERACTION_LAWS`) at interaction size ``gamma``."""
    return Law(name, gamma=float(gamma), **INTERACTION_LAWS[name])  # type: ignore[arg-type]


def resolve(law: str | Law) -> Law:
    """The :class:`Law` of a name, or the law itself."""
    return LAWS[law] if isinstance(law, str) else law


LAWS: Final[Mapping[str, Law]] = {
    law.name: law
    for law in (
        Law("C"),
        Law("Cc", competing=True),
        Law("Ch", censoring="Ch"),
        Law("C10", censoring="C10"),
        Law("NPH", event="nph"),
        Law("INT", event="int"),
        Law("CW", censoring_kind="cw"),
        Law("NPHc", competing=True, event="nph"),
        Law("INTc", competing=True, event="int"),
        Law("CWc", competing=True, censoring_kind="cw"),
    )
}


# ---- the linear predictors ---------------------------------------------------------------------


def propensity(L1: np.ndarray, L2: np.ndarray, L3: np.ndarray) -> np.ndarray:
    """``P(A = 1 | L)``."""
    return np.asarray(expit(0.3 * L1 - 0.4 * L2 + 0.3 * L3))


def _event_rest(A: np.ndarray, L2: np.ndarray, L3: np.ndarray) -> np.ndarray:
    """The cause-1 linear predictor without its ``L1`` term."""
    return 0.3 * L2 - 0.4 * A + 0.3 * L3


def _competing_eta(L1: np.ndarray, L3: np.ndarray) -> np.ndarray:
    return -0.3 * L1 + 0.4 * L3


def _censoring_rest(A: np.ndarray, L1: np.ndarray) -> np.ndarray:
    """The censoring linear predictor without its ``L2`` term."""
    return 0.3 * L1 - 0.2 * A


def _piecewise_cumulative(
    t: np.ndarray, scale: np.ndarray, before: np.ndarray, after: np.ndarray, knot: float
) -> np.ndarray:
    """``scale (e^before min(t, knot)^k + e^after (t^k - knot^k)_+)`` on broadcast arrays."""
    k = SHAPE
    early = np.minimum(t, knot) ** k
    late = np.maximum(t**k - knot**k, 0.0)
    return scale * (np.exp(before) * early + np.exp(after) * late)


def _piecewise_draw(
    e: np.ndarray, scale: np.ndarray, before: np.ndarray, after: np.ndarray, knot: float
) -> np.ndarray:
    """Invert :func:`_piecewise_cumulative` at unit-exponential draws ``e``."""
    k = SHAPE
    first = scale * np.exp(before)
    second = scale * np.exp(after)
    at_knot = first * knot**k
    early = (e / first) ** (1.0 / k)
    late = (knot**k + np.maximum(e - at_knot, 0.0) / second) ** (1.0 / k)
    return np.where(e <= at_knot, early, late)


def cumulative_hazards(
    law: Law, t: np.ndarray, A: np.ndarray, L1: np.ndarray, L2: np.ndarray, L3: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The all-cause event and the censoring cumulative hazards at ``t`` given ``x``.

    The arrays broadcast; ``t`` may carry a trailing time axis against ``(n, 1)`` covariates.
    """
    k = SHAPE
    rest = _event_rest(A, L2, L3)
    if law.event == "nph":
        h = law.switch
        event = _piecewise_cumulative(
            t,
            EVENT_SCALE * np.exp(rest),
            (NPH_CENTRE + h) * L1,
            (NPH_CENTRE - h) * L1,
            event_knot(law.competing),
        )
    else:
        eta = 0.5 * L1 + rest + law.interaction * L1 * L2
        event = EVENT_SCALE * np.exp(eta) * t**k
    if law.competing:
        event = event + COMPETING_SCALE * np.exp(_competing_eta(L1, L3)) * t**k
    scale = CENSORING_SCALE[law.censoring] * np.exp(_censoring_rest(A, L1))
    if law.censoring_kind == "cw":
        b = law.switch
        censoring = _piecewise_cumulative(t, scale, b * L2, -b * L2, censoring_knot(law.competing))
    else:
        censoring = scale * np.exp(0.4 * L2 + law.censoring_interaction * L1 * L2) * t**k
    return event, censoring


# ---- one draw ----------------------------------------------------------------------------------


def draw(name: str | Law, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``n`` rows of law ``name``.

    Columns ``time``, ``event`` (0 censored, else the cause), :data:`TREATMENT` and
    :data:`COVARIATES`. Each cause's latent time and the censoring time are drawn independently
    given ``x``; ties have probability zero.
    """
    law = resolve(name)
    rng = np.random.default_rng(seed)
    L1 = rng.standard_normal(n)
    L2 = rng.standard_normal(n)
    L3 = rng.binomial(1, 0.5, n).astype(float)
    A = rng.binomial(1, propensity(L1, L2, L3)).astype(float)
    e1, e2, ec = rng.exponential(size=(3, n))
    k = SHAPE
    rest = _event_rest(A, L2, L3)
    if law.event == "nph":
        h = law.switch
        t1 = _piecewise_draw(
            e1,
            EVENT_SCALE * np.exp(rest),
            (NPH_CENTRE + h) * L1,
            (NPH_CENTRE - h) * L1,
            event_knot(law.competing),
        )
    else:
        eta = 0.5 * L1 + rest + law.interaction * L1 * L2
        t1 = (e1 / (EVENT_SCALE * np.exp(eta))) ** (1.0 / k)
    if law.competing:
        t2 = (e2 / (COMPETING_SCALE * np.exp(_competing_eta(L1, L3)))) ** (1.0 / k)
    else:
        t2 = np.full(n, np.inf)
    scale = CENSORING_SCALE[law.censoring] * np.exp(_censoring_rest(A, L1))
    if law.censoring_kind == "cw":
        b = law.switch
        c = _piecewise_draw(ec, scale, b * L2, -b * L2, censoring_knot(law.competing))
    else:
        c = (ec / (scale * np.exp(0.4 * L2 + law.censoring_interaction * L1 * L2))) ** (1.0 / k)
    t = np.minimum(t1, t2)
    cause = np.where(t1 <= t2, 1, 2)
    observed = t <= c
    return pd.DataFrame(
        {
            "time": np.where(observed, t, c),
            "event": np.where(observed, cause, 0).astype(int),
            TREATMENT: A.astype(int),
            "L1": L1,
            "L2": L2,
            "L3": L3,
        }
    )


def true_curves(
    name: str | Law, frame: pd.DataFrame, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The true all-cause survival ``S(t | x)`` and censoring survival ``G(t | x)`` of each row.

    Each row reads its own time ``times[i]``. Every law's curves are continuous, so the value
    just before a time equals the value at it.
    """
    law = resolve(name)
    event, censoring = cumulative_hazards(
        law,
        np.asarray(times, dtype=float),
        frame[TREATMENT].to_numpy(dtype=float),
        frame["L1"].to_numpy(dtype=float),
        frame["L2"].to_numpy(dtype=float),
        frame["L3"].to_numpy(dtype=float),
    )
    return np.exp(-event), np.exp(-censoring)


# ---- quantities of the law ---------------------------------------------------------------------

#: Gauss-Hermite nodes per normal covariate in the law's sums.
QUADRATURE_NODES: Final[int] = 40
#: Steps of the time grid of :func:`shares` (exact within a step; the knots are added).
TIME_POINTS: Final[int] = 400
#: Cumulative hazards above this are read as certain exit (``exp(-cap)`` is 0).
HAZARD_CAP: Final[float] = 1e300


@functools.cache
def _nodes() -> tuple[np.ndarray, ...]:
    """``(A, L1, L2, L3, weight)`` of the law's covariate sum, weights adding to one."""
    points, weights = np.polynomial.hermite_e.hermegauss(QUADRATURE_NODES)
    weights = weights / weights.sum()
    g1, g2 = (v.ravel() for v in np.meshgrid(points, points, indexing="ij"))
    w12 = np.outer(weights, weights).ravel()
    parts = []
    for l3 in (0.0, 1.0):
        p = propensity(g1, g2, np.full(g1.size, l3))
        for a, pa in ((1.0, p), (0.0, 1.0 - p)):
            parts.append((np.full(g1.size, a), g1, g2, np.full(g1.size, l3), 0.5 * w12 * pa))
    return tuple(np.concatenate(column) for column in zip(*parts, strict=True))


def _survival_mean(law: Law, t: float, which: str) -> float:
    """The marginal ``P(T > t)`` (``which="event"``), ``P(C > t)`` or ``P(T~ > t)``."""
    A, L1, L2, L3, weight = _nodes()
    event, censoring = cumulative_hazards(law, np.asarray(t), A, L1, L2, L3)
    total = {"event": event, "censoring": censoring, "observed": event + censoring}[which]
    return float(np.sum(weight * np.exp(-total)))


def _quantile(law: Law, which: str, level: float) -> float:
    return float(
        optimize.brentq(
            lambda t: _survival_mean(law, t, which) - (1.0 - level), 1e-9, 1e3, xtol=1e-12
        )
    )


def _window_median(competing: bool, which: str) -> float:
    """The time before which half of the base law's ``which`` occurrences before its ``t80``
    fall: the base is ``Cc`` when ``competing`` and ``C`` otherwise."""
    base = Law("base", competing=competing)
    half = 0.5 * shares(base)[which]
    return float(
        optimize.brentq(lambda t: shares(base, t)[which] - half, 1e-6, t80(base), xtol=1e-12)
    )


@functools.cache
def event_knot(competing: bool) -> float:
    """The knot of the ``NPH`` switch: the window median of the base law's events, any cause."""
    return _window_median(competing, "event")


@functools.cache
def censoring_knot(competing: bool) -> float:
    """The knot of the ``CW`` switch: the window median of the base law's censorings."""
    return _window_median(competing, "censored")


def t80(name: str | Law) -> float:
    """The 80th percentile of law ``name``'s observed time, the study's target time."""
    return _quantile(resolve(name), "observed", 0.8)


def shares(name: str | Law, cut: float | None = None) -> dict[str, float]:
    """The shares of rows with an event (any cause), a censoring, and neither, before ``cut``.

    ``cut`` defaults to :func:`t80`. On each step of a time grid that holds the switch knots,
    the chance of leaving the risk set is split between event and censoring in the ratio of
    their cumulative-hazard increments. Every hazard has the common shape, so that ratio is
    constant in time within a step, and the split is exact up to the covariate sum.
    """
    law = resolve(name)
    cut = t80(law) if cut is None else cut
    A, L1, L2, L3, weight = _nodes()
    knots = [
        knot
        for knot in (
            event_knot(law.competing) if law.event == "nph" else None,
            censoring_knot(law.competing) if law.censoring_kind == "cw" else None,
        )
        if knot is not None and 0.0 < knot < cut
    ]
    grid = np.unique(np.concatenate([np.linspace(0.0, cut, TIME_POINTS + 1), knots]))
    with np.errstate(over="ignore", invalid="ignore"):
        event, censoring = cumulative_hazards(
            law, grid[None, :], A[:, None], L1[:, None], L2[:, None], L3[:, None]
        )
        event = np.minimum(event, HAZARD_CAP)
        censoring = np.minimum(censoring, HAZARD_CAP)
        alive = np.exp(-(event + censoring))
        d_event, d_censoring = np.diff(event, axis=1), np.diff(censoring, axis=1)
        total = d_event + d_censoring
        ratio = np.divide(d_event, total, out=np.zeros_like(total), where=total > 0)
    leaving = alive[:, :-1] - alive[:, 1:]
    event_share = float(np.sum(weight * (leaving * ratio).sum(axis=1)))
    beyond = float(np.sum(weight * alive[:, -1]))
    return {"event": event_share, "censored": 1.0 - beyond - event_share, "beyond": beyond}


__all__ = [
    "CENSORING_SCALE",
    "COMPETING_SCALE",
    "COVARIATES",
    "EVENT_SCALE",
    "INTERACTION",
    "INTERACTION_LAWS",
    "LAWS",
    "SHAPE",
    "STATED_SWITCH",
    "SWITCH",
    "TREATMENT",
    "Law",
    "censoring_knot",
    "cumulative_hazards",
    "draw",
    "event_knot",
    "interaction_law",
    "resolve",
    "shares",
    "t80",
    "true_curves",
]
