r"""The laws of the ``longitudinal-calibration`` study (X131 Part C), with their true hazards.

**Law LD** (plan-C section 6; ``pilot-c/seqpit_check.py``): six nodes, a baseline
:math:`W \sim N(0, 1)`, a treatment :math:`A \sim` Bernoulli(expit(:math:`0.3 W`)) held over
the nodes, and a covariate measured at every node, :math:`L_1 = 0.5 W + \varepsilon` and
:math:`L_k = 0.6 L_{k-1} + 0.4 A + \varepsilon`. At node :math:`k` the unit is first retained
with probability expit(:math:`2.6 + \beta_c L_k + q_c L_k^2 + 0.3 A`), then, if retained, has
the event with probability expit(:math:`-2.0 + \beta_h L_k + q_h L_k^2 - 0.5 A + 0.2 W + u`),
with :math:`\beta_c = -0.6`, :math:`\beta_h = 0.8`, :math:`q_c = q_h = 0` and no frailty
:math:`u` on the size law (:class:`LD`). The power variants move one value each: ``LD-h`` and
``LD-c`` the coefficient of :math:`L_k` that the wrong fit omits, ``LDq-h`` and ``LDq-c`` the
quadratic term the linear fit misses. ``LC`` adds a two-point frailty :math:`u_c = \pm f`
shared by the units of a cluster; its true hazard is the one a fit targets, given the unit's
own history, which averages the frailty over its posterior given the unit's survival so far
(plan-C review 3, finding 2). ``LDe`` replaces the event by one binary outcome at the end
of follow-up, expit(:math:`-0.5 + 0.6 L_6 - 0.5 A + 0.2 W`), observed when retained through
node six.

**Law LT** (a ``TimeToEvent`` grid): baseline covariates :math:`W_1, W_2 \sim N(0, 1)`,
:math:`A \sim` Bernoulli(expit(:math:`0.4 W_1`)), integer times on the grid :math:`1, \dots, 6`.
At node :math:`k` an at-risk unit has cause 1 with probability
expit(:math:`\alpha_{1k} + 0.5 W_1 - 0.4 A`), and otherwise cause 2 with probability
expit(:math:`\alpha_{2k} - 0.3 W_1 + 0.3 A`): sequential logits, so each of the engine's
cause-specific pseudo-hazards is a logistic model; an event-free unit is then censored at
:math:`k` (observed through node :math:`k`) with probability
expit(:math:`-2.6 + 0.5 W_2 + 0.3 A`) for :math:`k < 6`. ``LT1`` has cause 1 alone.

**Law CT** is the registered continuous-time longitudinal law
(:mod:`tests.studies.continuous_time_longitudinal_law`, :class:`Coefficients`) with its visits
stopped after :data:`VISITS` of them, so that no fold's visit cap falls short of the visits
(plan-C section 6), and without the registered law's end of follow-up at day 30 (:class:`CT`,
``end``). Its variants move one value: ``CT-d`` scales the coefficient of :math:`L`
in both cause intensities, ``CT-c`` and ``CT-v`` set it in the censoring and the visit
intensities, and ``CTn-d`` (``CTn-c``) makes the coefficient of :math:`L` in the cause
(censoring) intensities :math:`\beta + d` before day :data:`SWITCH_DAY` and
:math:`\beta - d` after it.

Every draw also returns its true hazards, so the oracle cells read the same at-risk rules and
history as a fit (:func:`cleverly.survival._path_calibration.array_clocks` and
:class:`cleverly.survival.longitudinal.ClockRows`).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from cleverly.survival import CoxHazard
from tests.studies import continuous_time_longitudinal_law as ct_law

K: Final[int] = 6


# ------------------------------------------------------------------------------ law LD


@dataclass(frozen=True)
class LD:
    """The values of a law of the LD family.

    Parameters
    ----------
    hazard_l : float
        The event's coefficient of :math:`L_k`.
    retention_l : float
        The retention's coefficient of :math:`L_k`.
    hazard_q : float
        The event's coefficient of :math:`L_k^2`.
    retention_q : float
        The retention's coefficient of :math:`L_k^2`.
    frailty : float
        The cluster frailty in the event's linear predictor: :math:`u_c = \\pm` ``frailty``,
        each with probability one half, shared by the units of a cluster.
    cluster_size : int
        Units per cluster (``1``: no clusters).
    end_of_study : bool
        Whether the outcome is one binary value at the end instead of an event.
    """

    hazard_l: float = 0.8
    retention_l: float = -0.6
    hazard_q: float = 0.0
    retention_q: float = 0.0
    frailty: float = 0.0
    cluster_size: int = 1
    end_of_study: bool = False

    def hazard(self, L: np.ndarray, A: np.ndarray, W: np.ndarray, u: np.ndarray) -> np.ndarray:
        """The event's probability at a node."""
        return np.asarray(
            expit(-2.0 + self.hazard_l * L + self.hazard_q * L**2 - 0.5 * A + 0.2 * W + u)
        )

    def retention(self, L: np.ndarray, A: np.ndarray) -> np.ndarray:
        """The retention probability at a node."""
        return np.asarray(expit(2.6 + self.retention_l * L + self.retention_q * L**2 + 0.3 * A))


@dataclass(frozen=True)
class Draw:
    """One draw: the frame the fit reads and the true arrays the oracle reads.

    Parameters
    ----------
    frame : pandas.DataFrame
        The wide frame.
    hazards : ndarray
        ``(n, K)`` the true event probability at each node, 0 where not defined.
    retention : ndarray
        ``(n, K)`` the true retention at each node, 1 where not defined.
    columns : dict
        The ``fit`` keywords that read the frame.
    """

    frame: pd.DataFrame
    hazards: np.ndarray
    retention: np.ndarray
    columns: Mapping[str, Any] = field(default_factory=dict)


def ld_columns(law: LD) -> dict[str, Any]:
    """The ``fit`` keywords of an LD frame."""
    columns: dict[str, Any] = {
        "treatment": "A",
        "baseline": ["W", "L1"],
        "censoring": [f"C{k}" for k in range(1, K + 1)],
        "time_varying": [[]] + [[f"L{k}"] for k in range(2, K + 1)],
        "outcome": "Y" if law.end_of_study else [f"Y{k}" for k in range(1, K + 1)],
    }
    if law.cluster_size > 1:
        columns["id"] = "cluster"
    return columns


def draw_ld(law: LD, n: int, seed: int | np.random.Generator) -> Draw:
    """A draw of an LD law, wide, with its true node hazards and retention."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=n)
    A = (rng.random(n) < expit(0.3 * W)).astype(float)
    L = 0.5 * W + rng.normal(size=n)
    cluster = np.arange(n) // max(int(law.cluster_size), 1)
    sign = np.where(rng.random(int(cluster.max()) + 1) < 0.5, -1.0, 1.0)
    u = (sign * law.frailty)[cluster]
    # The frailty's posterior given the unit's own survival so far (its covariates and its
    # censoring do not depend on it): the hazard a fit targets, which the oracle reads.
    support = np.array([-law.frailty, law.frailty])
    log_post = np.zeros((n, 2))
    out: dict[str, Any] = {"W": W, "L1": L.copy(), "A": A}
    hazards = np.zeros((n, K))
    retention = np.ones((n, K))
    alive = np.ones(n, dtype=bool)
    observed = np.ones(n, dtype=bool)
    for k in range(1, K + 1):
        if k > 1:
            L = 0.6 * L + 0.4 * A + rng.normal(size=n)
            out[f"L{k}"] = np.where(alive & observed, L, np.nan)
        risk = alive & observed
        keep = law.retention(L, A)
        lam = law.hazard(L, A, W, u)
        each = np.column_stack([law.hazard(L, A, W, np.full(n, v)) for v in support])
        post = np.exp(log_post - log_post.max(axis=1, keepdims=True))
        post /= post.sum(axis=1, keepdims=True)
        marginal = (post * each).sum(axis=1)
        log_post += np.log1p(-each)
        retention[risk, k - 1] = keep[risk]
        C = rng.random(n) < keep
        out[f"C{k}"] = np.where(risk, C.astype(float), np.where(observed, np.nan, 0.0))
        if law.end_of_study:
            observed &= np.where(risk, C, True)
            continue
        hazards[risk & C, k - 1] = marginal[risk & C]
        Y = rng.random(n) < lam
        out[f"Y{k}"] = np.where(risk & C, Y.astype(float), np.where(alive, np.nan, 1.0))
        observed &= np.where(risk, C, True)
        alive &= ~(risk & C & Y)
    frame = pd.DataFrame(out)
    if law.end_of_study:
        p = expit(-0.5 + 0.6 * L - 0.5 * A + 0.2 * W)
        frame["Y"] = np.where(observed, (rng.random(n) < p).astype(float), np.nan)
        for k in range(2, K + 1):
            frame.loc[frame[f"C{k - 1}"] == 0, f"C{k}"] = 0.0
    else:
        for k in range(2, K + 1):
            gone = frame[f"Y{k - 1}"] == 1
            frame.loc[gone, f"C{k}"] = np.nan
            frame.loc[gone, f"Y{k}"] = 1.0
            frame.loc[frame[f"C{k - 1}"] == 0, f"C{k}"] = 0.0
    if law.cluster_size > 1:
        frame["cluster"] = cluster
    return Draw(frame, hazards, retention, ld_columns(law))


# ------------------------------------------------------------------------------ law LT


@dataclass(frozen=True)
class LT:
    """The values of a law of the LT family.

    Parameters
    ----------
    causes : int
        One or two causes.
    """

    causes: int = 2

    def intercepts(self) -> np.ndarray:
        """``(causes, K)`` the node intercepts of each cause's linear predictor."""
        base = np.array(
            [[-2.4, -2.3, -2.2, -2.2, -2.1, -2.0], [-3.0, -2.9, -2.8, -2.8, -2.7, -2.6]]
        )
        return base[: self.causes]


def draw_lt(law: LT, n: int, seed: int | np.random.Generator) -> Draw:
    """A draw of an LT law: one row per unit with its grid time and event code."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(size=n)
    W2 = rng.normal(size=n)
    A = (rng.random(n) < expit(0.4 * W1)).astype(float)
    alpha = law.intercepts()
    slopes = [(0.5, -0.4), (-0.3, 0.3)][: law.causes]
    time = np.full(n, float(K))
    event = np.zeros(n, dtype=int)
    hazards = np.zeros((n, K))
    retention = np.ones((n, K))
    risk = np.ones(n, dtype=bool)
    keep = expit(-(-2.6 + 0.5 * W2 + 0.3 * A))
    for k in range(1, K + 1):
        eta = np.column_stack([alpha[j, k - 1] + b * W1 + c * A for j, (b, c) in enumerate(slopes)])
        # Sequential logits (the engine's parametrization, ``survtmle``'s rho): cause 1, then
        # cause 2 among the units without cause 1, so each pseudo-hazard is logistic.
        rho = expit(eta)
        probs = rho * np.cumprod(np.column_stack([np.ones(n), 1.0 - rho[:, :-1]]), axis=1)
        hazards[risk, k - 1] = probs[risk].sum(axis=1)
        u = rng.random(n)
        cut = np.cumsum(probs, axis=1)
        cause = np.where(u < cut[:, -1], 1 + (u[:, None] >= cut).sum(axis=1), 0)
        hit = risk & (cause > 0)
        time[hit], event[hit] = float(k), cause[hit]
        risk &= ~hit
        if k < K:
            # Censored at k: observed through node k, so node k + 1's retention.
            retention[risk, k] = keep[risk]
            censored = risk & (rng.random(n) >= keep)
            time[censored] = float(k)
            risk &= ~censored
    frame = pd.DataFrame({"time": time, "event": event, "W1": W1, "W2": W2, "A": A})
    columns = {
        "time": "time",
        "event": "event",
        "treatment": "A",
        "baseline": ["W1", "W2"],
        "grid": list(range(1, K + 1)),
    }
    return Draw(frame, hazards, retention, columns)


# ------------------------------------------------------------------------------ law CT

#: The visits after which law CT stops visiting: below every fold's visit cap at ``n = 2000``
#: (P0 checks the cap).
VISITS: Final[int] = 3
#: The day at which ``CTn-d``'s and ``CTn-c``'s coefficient of :math:`L` switches.
SWITCH_DAY: Final[float] = 10.0
#: The target times of the continuous-time fits; the last one is the clocks' end.
CT_TIMES: Final[tuple[float, float]] = (10.0, 20.0)


@dataclass(frozen=True)
class CT:
    """The values of a law of the CT family.

    Parameters
    ----------
    death_scale : float
        The factor on both causes' coefficients of :math:`L`.
    censoring_l : float
        The censoring's coefficient of :math:`L`.
    visit_l : float
        The visit intensity's coefficient of :math:`L`.
    drift : float
        ``CTn-d``'s change of the causes' coefficients of :math:`L` at :data:`SWITCH_DAY`
        (``+drift`` before, ``-drift`` after).
    drift_censoring : float
        ``CTn-c``'s change of the censoring's coefficient of :math:`L` at :data:`SWITCH_DAY`.
    visits : int
        The visits after which no visit occurs.
    end : float
        The end of follow-up: none. Before Fix-21 the engines fit each nuisance on all
        follow-up, so the registered law's end at day 30, after the clocks' end at day 20,
        entered the censoring fit as a mass of censorings at one time that no proportional
        hazards fit carries (its coefficient of :math:`L` read about 0.18 for 0.6 in P0). The
        engines now fit on the window up to day 20, so an end after it would not matter; the
        laws keep none, which P0 ran.
    """

    death_scale: float = 1.0
    censoring_l: float = ct_law.COEFFICIENTS.censoring[1]
    visit_l: float = ct_law.COEFFICIENTS.visit[1]
    drift: float = 0.0
    drift_censoring: float = 0.0
    visits: int = VISITS
    end: float = math.inf

    def coefficients(self, epoch: int) -> ct_law.Coefficients:
        """The registered law's coefficients with this law's values, before (0) or after (1)
        :data:`SWITCH_DAY`."""
        c = ct_law.COEFFICIENTS
        sign = 1.0 if epoch == 0 else -1.0
        shift, shift_c = sign * self.drift, sign * self.drift_censoring
        b1, a1, l1, w1 = c.cause1
        b2, a2, l2, w12, w22 = c.cause2
        c1 = (b1, a1, l1 * self.death_scale + shift, w1)
        c2 = (b2, a2, l2 * self.death_scale + shift, w12, w22)
        cens = (c.censoring[0], self.censoring_l + shift_c, c.censoring[2])
        visit = (c.visit[0], self.visit_l, c.visit[2])
        return dataclasses.replace(c, cause1=c1, cause2=c2, censoring=cens, visit=visit)


@dataclass(frozen=True)
class CTDraw:
    """One draw of a CT law.

    Parameters
    ----------
    frame : pandas.DataFrame
        ``id, start, stop, event, W1, W2, L, A``, one row per interval between visits, and the
        true intensities of each row: ``rate_death`` (both causes), ``rate_visit`` and
        ``rate_censoring`` before :data:`SWITCH_DAY` and ``*_late`` after it.
    """

    frame: pd.DataFrame


def draw_ct(law: CT, n: int, seed: int | np.random.Generator) -> CTDraw:
    """A draw of a CT law: the registered law's race, visits stopped after ``law.visits``."""
    rng = np.random.default_rng(seed)
    early, late = law.coefficients(0), law.coefficients(1)
    state = ct_law._baseline(n, rng, early)
    ids = np.arange(n)
    start = np.zeros(n)
    count = np.zeros(n, dtype=int)
    rows: dict[str, list[np.ndarray]] = {
        name: []
        for name in (
            "id",
            "start",
            "stop",
            "event",
            "W1",
            "W2",
            "L",
            "A",
            "rate_death",
            "rate_visit",
            "rate_censoring",
            "rate_death_late",
            "rate_visit_late",
            "rate_censoring_late",
        )
    }
    end = law.end
    while ids.size:
        rates = []
        for c in (early, late):
            r1, r2, rv, rc = c.rates(state)
            rv = np.where(count >= law.visits, 0.0, rv)
            rates.append((r1, r2, rv, rc))
        # The race is memoryless: draw in the epoch the segment starts in, and redraw at the
        # switch day when the first draw passes it.
        epoch = (start >= SWITCH_DAY).astype(int)
        r1 = np.where(epoch == 0, rates[0][0], rates[1][0])
        r2 = np.where(epoch == 0, rates[0][1], rates[1][1])
        rv = np.where(epoch == 0, rates[0][2], rates[1][2])
        rc = np.where(epoch == 0, rates[0][3], rates[1][3])
        total = r1 + r2 + rv + rc
        stop = start + rng.exponential(1.0 / total)
        cross = (epoch == 0) & (stop > SWITCH_DAY)
        if cross.any():
            r1 = np.where(cross, rates[1][0], r1)
            r2 = np.where(cross, rates[1][1], r2)
            rv = np.where(cross, rates[1][2], rv)
            rc = np.where(cross, rates[1][3], rc)
            total = r1 + r2 + rv + rc
            stop = np.where(cross, SWITCH_DAY + rng.exponential(1.0 / total), stop)
        stop = np.minimum(stop, end)
        u = rng.random(ids.size) * total
        cause = np.where(u < r1, 1, np.where(u < r1 + r2, 2, 0))
        visit = (cause == 0) & (u < r1 + r2 + rv) & (stop < end)
        cause = np.where(stop >= end, 0, cause)
        for name, value in (
            ("id", ids),
            ("start", start),
            ("stop", stop),
            ("event", cause),
            ("W1", state.w1),
            ("W2", state.w2),
            ("L", state.l),
            ("A", state.a),
            ("rate_death", rates[0][0] + rates[0][1]),
            ("rate_visit", rates[0][2]),
            ("rate_censoring", rates[0][3]),
            ("rate_death_late", rates[1][0] + rates[1][1]),
            ("rate_visit_late", rates[1][2]),
            ("rate_censoring_late", rates[1][3]),
        ):
            rows[name].append(np.asarray(value, dtype=float))
        ids, start, state, count = ids[visit], stop[visit], state.take(visit), count[visit] + 1
        state.l = (rng.random(ids.size) < early.p_l(state.l, state.a, state.w1)).astype(float)
        state.a = (rng.random(ids.size) < early.p_a(state.l, state.a, state.w2)).astype(float)
    frame = pd.DataFrame({name: np.concatenate(parts) for name, parts in rows.items()})
    frame["id"] = frame["id"].astype(int)
    frame["event"] = frame["event"].astype(int)
    frame = frame.sort_values(["id", "start"], kind="stable", ignore_index=True)
    return CTDraw(frame)


#: The window column of :math:`L` in a CT fit's hazard design.
L_COLUMN: Final = 3

#: The ``fit`` keywords of a CT frame.
CT_COLUMNS: Final[dict[str, Any]] = {
    "id": "id",
    "start": "start",
    "stop": "stop",
    "event": "event",
    "treatment": "A",
    "baseline": ["W1", "W2"],
    "time_varying": ["L"],
}


def ct_compensator(frame: pd.DataFrame, column: str, lo: Any, hi: Any) -> np.ndarray:
    """Each row's true cumulative intensity of one process over ``(lo, hi]``.

    ``column`` names the early rate (``rate_death``, ``rate_visit``, ``rate_censoring``); its
    ``_late`` partner applies from :data:`SWITCH_DAY`.
    """
    early = frame[column].to_numpy()
    late = frame[f"{column}_late"].to_numpy()
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    before = np.clip(np.minimum(hi, SWITCH_DAY) - lo, 0.0, None)
    after = np.clip(hi - np.maximum(lo, SWITCH_DAY), 0.0, None)
    return np.asarray(early * before + late * after)


# ------------------------------------------------------------------------------ learners


class KeepColumns(ClassifierMixin, BaseEstimator):
    """``base`` fitted on some design columns only: the wrong fit omits the others.

    Parameters
    ----------
    base : estimator
        A classifier.
    drop : tuple of int
        The design columns dropped, counted from the start; negative counts from the end.
    """

    def __init__(self, base: Any = None, drop: tuple[int, ...] = ()) -> None:
        self.base = base
        self.drop = drop

    def _reduce(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        width = X.shape[1]
        gone = {d % width for d in self.drop if -width <= d < width}
        return X[:, [j for j in range(width) if j not in gone]]

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> KeepColumns:
        self.model_ = clone(self.base)
        reduced = self._reduce(X)
        if sample_weight is None:
            self.model_.fit(reduced, y)
        else:
            self.model_.fit(reduced, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._reduce(X)))

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._reduce(X)))


#: The continuous-time window's width on law CT, and the column of the visit index :math:`k`.
#: The window ends with the first-visit indicator X171-F7 appended; columns 0 to 6 keep their
#: places, so ``L_COLUMN`` and ``K_COLUMN`` read the same variables as before it.
WINDOW_WIDTH: Final[int] = 8
K_COLUMN: Final[int] = 5


def _window(X: Any) -> np.ndarray:
    """The window as floats, refusing a width other than law CT's.

    A window change that inserted a column would shift ``L_COLUMN`` or ``K_COLUMN`` and
    mis-specify the wrong fits and ``CO2`` silently; this stops the run instead.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != WINDOW_WIDTH:
        raise ValueError(f"law CT's window has {WINDOW_WIDTH} columns; got shape {X.shape}")
    return X


class CoxWithout(CoxHazard):
    r"""``CoxHazard("main")`` fitted without one column of the continuous-time window.

    The window is :math:`[A(s_k), W_1, W_2, L(s_k), A(s_{k-1}), k, s_k, 1\{k = 0\}]`
    (:func:`cleverly.survival._longitudinal_nuisance.design`); ``column=3`` omits :math:`L`,
    which is what the wrong fits of ``CF2`` to ``CF4`` do.

    Parameters
    ----------
    column : int
        The window column dropped.
    """

    def __init__(self, column: int = L_COLUMN) -> None:
        super().__init__("main")
        self.column = column

    def _drop(self, X: Any) -> np.ndarray:
        return np.delete(_window(X), self.column, axis=1)

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> CoxWithout:
        super().fit(self._drop(X), time, event, entry)
        return self

    def linear_predictor(self, X: Any) -> np.ndarray:
        return super().linear_predictor(self._drop(X))

    def _standardized_eta(self, X: Any) -> np.ndarray:
        return super()._standardized_eta(self._drop(X))


class TrueIntensity(CoxHazard):
    r"""Law CT's true intensity of one process, as a hazard learner that fits nothing.

    It returns the law's own rates on the window
    :math:`[A(s_k), W_1, W_2, L(s_k), A(s_{k-1}), k, s_k, 1\{k = 0\}]`, so a fit through it runs
    the shipped clock pass (``_Fit._clock_rows``) on the true intensities (cell ``CO2``; study
    design review, finding 4). The clocks read the causes' sum only, so each cause's learner
    returns ``share`` of the combined death rate.

    Parameters
    ----------
    process : {"death", "censoring", "visit"}
        The process.
    share : float
        The share of the combined death rate each cause's learner returns.
    """

    def __init__(self, process: str = "death", share: float = 0.5) -> None:
        super().__init__("main")
        self.process = process
        self.share = share

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> TrueIntensity:
        self.fitted_ = True
        return self

    def rate(self, X: Any) -> np.ndarray:
        """Each window row's true rate per day."""
        X = _window(X)
        a, w1, w2, ell, k = X[:, 0], X[:, 1], X[:, 2], X[:, L_COLUMN], X[:, K_COLUMN]
        c = CT().coefficients(0)
        if self.process == "death":
            b1, a1, l1, x1 = c.cause1
            b2, a2, l2, x12, x22 = c.cause2
            both = b1 * np.exp(a1 * a + l1 * ell + x1 * w1) + b2 * np.exp(
                a2 * a + l2 * ell + x12 * w1 + x22 * w2
            )
            return np.asarray(self.share * both)
        if self.process == "censoring":
            return np.asarray(c.censoring[0] * np.exp(c.censoring[1] * ell + c.censoring[2] * a))
        visit = c.visit[0] * np.exp(c.visit[1] * ell + c.visit[2] * a)
        return np.asarray(np.where(k < VISITS, visit, 0.0))

    def hazard_factors(self, X: Any, times: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.rate(X), np.asarray(times, dtype=float)

    def linear_predictor(self, X: Any) -> np.ndarray:
        return np.log(np.maximum(self.rate(X), 1e-300))

    def _standardized_eta(self, X: Any) -> np.ndarray:
        return self.linear_predictor(X)


class OmitL(KeepColumns):
    """``base`` fitted on an LD design without :math:`L_1, \\dots, L_k` (column 0 is W, the
    last column A)."""

    def _reduce(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X[:, [0, X.shape[1] - 1]]


LAWS: Final[Mapping[str, Any]] = {
    "LD": LD(),
    "LDe": LD(end_of_study=True),
    "LT": LT(),
    "LT1": LT(causes=1),
    "CT": CT(),
}
