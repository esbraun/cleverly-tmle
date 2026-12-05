r"""The longitudinal laws of X132 Part B's pilot P0-B and its declared study (plan B section 5.1,
plans repository).

Three nodes, a baseline covariate ``W`` and a time-varying ``L_t`` before each binary treatment
``A_t``, dropout ``C_t`` after each treatment (``C_t = 1`` stays), and a continuous outcome after
the last node:

- ``L_1 ~ N(0, 1)``, ``L_{t+1} = 0.5 L_t + 0.7 A_t + e``;
- ``A_t ~ Bernoulli(expit(beta_0 + beta_1 L_t + 0.6 A_{t-1}))``, ``beta_0 = -0.3``,
  ``beta_1 = 1.2`` (the prototype's law, ``prototype-B/cum.py``);
- ``C_t ~ Bernoulli(expit(2 - 0.5 L_t + 0.5 A_t))``;
- ``Y = 0.5 L_4 + A_3 + 0.3 W + e``.

=====  ===========================================================  ==============================
law    change from LB0                                              role
=====  ===========================================================  ==============================
LB0    none                                                         size, false alarm
LB1    node 2 adds ``d L_2 A_1`` (P0-B's ladder of ``d``)           per-node and cumulative
                                                                    detection, slope near 1
LB3    ``beta_0 = -1.5``                                            size with heavy weights
LB3s   ``beta_1 = 2.5``                                             redraw size on steep scores
LB4    node 2 adds ``c L_1`` (P0-B's ladder of ``c``)               cumulative detection only
LB5    retention reads ``A_t`` at -1.5; the censoring learner omits  cumulative detection
       ``A_t``
LB6    none; a stochastic policy at node 2 (arm 1 with 0.5)         policy members' size
LB5c   an event ``R_t`` and a competing cause ``D_t`` after each       the competing members' size
       retention, the competing cause eliminated                    on a correct learned fit
LBC    200 clusters of 10; a cluster intercept ``b_c ~ N(0, 1)``    the clustered reference's size
       in every node's treatment logit                              under within-cluster dependence
=====  ===========================================================  ==============================

LB5c (:func:`simulate_competing`, the declared study only) keeps LB0's treatment and retention
and adds, on the rows retained at node ``t``, a competing cause
``D_t ~ Bernoulli(expit(-2.5 + 0.4 L_t - 0.5 A_t))`` and, on those without it, the event
``R_t ~ Bernoulli(expit(-2 + 0.5 L_t - 0.4 A_t))``. Both are absorbing, and ``D_t`` is eliminated
(``eliminate=["death"]``), so the fit's competing factor ``P(D_t = 0 | H_t, C_t = 1)`` is a main-terms
logistic in the history and a main-terms GLM is its true model. The engine takes no declared
competing factor, so the competing members' size is read on that learned fit (plan 5.1).

LBC (:func:`simulate_clustered`, the declared study only) adds ``b_c`` to LB0's treatment logit
at every node, so two units of one cluster have dependent treatment residuals given their own
histories (Part A's LC, longitudinal). The factor a unit's fit divides by is its marginal
``P(A_t = 1 | H_t)``, with ``b`` integrated against its posterior given the unit's own earlier
treatments (Gauss-Hermite, :data:`HERMITE_NODES`): retention and ``L`` do not read ``b``, so
nothing else in ``H_t`` informs it, and retention stays exact.

On LB4 the node-2 treatment learner is :class:`LaggedProjection`: main terms in ``W``, ``L_2``
and ``A_1``, blind to ``L_1``, so it approximates the projection ``E[g_2 | L_2, A_1]`` (plan 5.1).
A main-terms GLM on the full history would be the true model there. On LB5 the censoring learner
is :class:`OmitTreatment`, a main-terms logistic without ``A_t``.

:func:`simulate` returns the frame and the true factors at each row's observed history, the
arrays ``treatment_probabilities=`` and ``censoring_probabilities=`` of
:meth:`~cleverly.longitudinal.LTMLE.fit` declare (an oracle fit). A row's factor after it left
holds a placeholder the fit never reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin

NODES: Final[int] = 3
N: Final[int] = 2_000
BETA_0: Final[float] = -0.3
BETA_1: Final[float] = 1.2
LAG: Final[float] = 0.6
#: P0-B's ladders: LB1's interaction ``d`` and LB4's lagged coefficient ``c``.
LB1_LADDER: Final[tuple[float, ...]] = (-1.0, -1.5, -2.0)
LB4_LADDER: Final[tuple[float, ...]] = (-1.0, -1.5, -2.0, -2.5)
#: The coefficient of ``A_t`` in the retention law, and LB5's (a censoring learner that omits
#: ``A_t`` then misses a large effect; the cumulative member reads it per regimen).
RETENTION_A: Final[float] = 0.5
LB5_RETENTION_A: Final[float] = -1.5
TREATMENT: Final[tuple[str, ...]] = tuple(f"A{t}" for t in range(1, NODES + 1))
CENSORING: Final[tuple[str, ...]] = tuple(f"C{t}" for t in range(1, NODES + 1))
TIME_VARYING: Final[tuple[str, ...]] = tuple(f"L{t}" for t in range(1, NODES + 1))
COLUMNS: Final[dict[str, Any]] = {
    "outcome": "Y",
    "treatment": list(TREATMENT),
    "baseline": ["W"],
    "time_varying": [[name] for name in TIME_VARYING],
    "censoring": list(CENSORING),
}
REGIMENS: Final[dict[str, int]] = {"always": 1, "never": 0}
#: LB6's policy: arm 1 with this probability at node 2, the always regimen's arm elsewhere.
LB6_POLICY: Final[float] = 0.5
#: The width of node 2's treatment design, ``[W, L_1, L_2, A_1]``; the only treatment or
#: censoring design of this panel with four columns (treatment 2, 4, 6; censoring 3, 5, 7).
NODE2_WIDTH: Final[int] = 4
#: The bounds every fit uses: low enough that no declared cumulative factor is moved.
G_BOUNDS: Final[tuple[float, float]] = (1e-6, 1.0)
#: The outcome bounds a cross-fitted fit declares: far outside ``Y``'s range under every law
#: (``|Y| < 8`` in 10^6 draws of LB0, LB3 and LB4), so no prediction is clipped.
Q_BOUNDS: Final[tuple[float, float]] = (-25.0, 25.0)


@dataclass(frozen=True)
class Law:
    """One law's constants.

    Parameters
    ----------
    name : str
        The law.
    beta_0 : float
        The treatment intercept.
    beta_1 : float
        The coefficient of ``L_t``.
    interaction : float
        LB1's ``d``: node 2's coefficient of ``L_2 A_1``.
    lagged : float
        LB4's ``c``: node 2's coefficient of ``L_1``.
    retention_a : float
        The coefficient of ``A_t`` in the retention law (LB5 strengthens it).
    """

    name: str
    beta_0: float = BETA_0
    beta_1: float = BETA_1
    interaction: float = 0.0
    lagged: float = 0.0
    retention_a: float = RETENTION_A


def law(name: str, value: float | None = None) -> Law:
    """The constants of law ``name``; ``value`` is LB1's ``d`` or LB4's ``c``."""
    if name == "LB0":
        return Law("LB0")
    if name == "LB1":
        return Law("LB1", interaction=float(LB1_LADDER[0] if value is None else value))
    if name == "LB3":
        return Law("LB3", beta_0=-1.5)
    if name == "LB3s":
        return Law("LB3s", beta_1=2.5)
    if name == "LB4":
        return Law("LB4", lagged=float(LB4_LADDER[0] if value is None else value))
    if name == "LB5":
        return Law(name, retention_a=LB5_RETENTION_A if value is None else float(value))
    if name == "LB6":
        return Law(name)
    raise ValueError(f"unknown law {name!r}")


def _policy_density(rows: Any) -> Any:
    """LB6's node-2 policy: arm 1 with :data:`LB6_POLICY`, on every row."""
    return np.tile([1.0 - LB6_POLICY, LB6_POLICY], (len(rows), 1))


def regimens(name: str) -> dict[str, Any]:
    """The regimens law ``name`` fits: always and never, and on LB6 a stochastic plan."""
    if name != "LB6":
        return dict(REGIMENS)
    from cleverly.interventions import Stochastic
    from cleverly.longitudinal import DynamicRegimen

    node = Stochastic(_policy_density, "half", density_kind="known")
    return {**REGIMENS, "half": DynamicRegimen("half", (1, node, 1))}


def _logistic(x: Any, y: Any, sample_weight: Any) -> Any:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=1e6, max_iter=5000).fit(x, y, sample_weight=sample_weight)


class LaggedProjection(ClassifierMixin, BaseEstimator):
    """LB4's treatment learner: on node 2's design (four columns, ``[W, L_1, L_2, A_1]``), a
    main-terms logistic in ``W``, ``L_2`` and ``A_1`` without ``L_1``; on every other node a
    main-terms logistic. A spline of ``L_2`` by ``A_1`` was tried and rejected: its variance
    made node 2's per-node member reject at 0.11 at ``c = -2`` (repeat study review)."""

    def _features(self, x: Any) -> Any:
        x = np.asarray(x, dtype=float)
        if x.shape[1] != NODE2_WIDTH:
            return x
        return x[:, [0, 2, 3]]

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> LaggedProjection:
        x = np.asarray(x, dtype=float)
        self.model_ = _logistic(self._features(x), y, sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x: Any) -> Any:
        return self.model_.predict_proba(self._features(x))


class OmitTreatment(ClassifierMixin, BaseEstimator):
    """LB5's censoring learner: a main-terms logistic without the design's last column, which
    is ``A_t`` on every censoring design of this panel."""

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> OmitTreatment:
        self.model_ = _logistic(np.asarray(x, dtype=float)[:, :-1], y, sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x: Any) -> Any:
        return self.model_.predict_proba(np.asarray(x, dtype=float)[:, :-1])


class CurrentTerms(ClassifierMixin, BaseEstimator):
    """LB5c's competing learner: a main-terms logistic in ``L_t`` and ``A_t`` alone, the law's own
    terms. A competing design at node ``t`` is ``[W, L_1 .. L_t, A_1 .. A_t]``. A main-terms GLM
    on the whole history is also correct, but with 30 to 60 events a fit its out-of-fold score
    was overfitted (calibration slope near 0.5) and node 3's member read 0.105 at 0.05, against
    0.055 on the true score (study review B, finding 2)."""

    def _features(self, x: Any) -> Any:
        x = np.asarray(x, dtype=float)
        t = (x.shape[1] - 1) // 2
        return x[:, [t, x.shape[1] - 1]]

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> CurrentTerms:
        self.model_ = _logistic(self._features(x), y, sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x: Any) -> Any:
        return self.model_.predict_proba(self._features(x))


def true_competing(frame: pd.DataFrame, time: int) -> np.ndarray:
    """LB5c's competing factor ``P(D_t = 0 | H_t, C_t = 1)`` at every unit's node-``t`` history
    (any value off the rows at risk, which no reading uses)."""
    l_now = np.nan_to_num(frame[f"L{time}"].to_numpy(dtype=float))
    a_now = np.nan_to_num(frame[f"A{time}"].to_numpy(dtype=float))
    return np.asarray(1.0 - competing_score(l_now, a_now), dtype=float)


def weight_p99(g: Any, r: Any, frame: pd.DataFrame) -> float:
    """The 99th percentile of the always regimen's cumulative weight ``prod 1 / (g_t r_t)`` on
    the units that follow it to the end (plan 5.1's heavy-weight measure)."""
    follows = np.ones(len(frame), dtype=bool)
    for t in range(1, NODES + 1):
        follows &= (frame[f"A{t}"].to_numpy() == 1) & (frame[f"C{t}"].to_numpy() == 1)
    if not follows.any():
        return float("nan")
    weights = 1.0 / np.prod(np.asarray(g) * np.asarray(r), axis=1)
    return float(np.quantile(weights[follows], 0.99))


def treatment_score(spec: Law, t: int, l_now: Any, l_first: Any, a_before: Any) -> Any:
    """``P(A_t = 1 | H_t)``."""
    eta = spec.beta_0 + spec.beta_1 * l_now + LAG * a_before
    if t == 2:
        eta = eta + spec.interaction * l_now * a_before + spec.lagged * l_first
    return expit(eta)


def retention_score(l_now: Any, a_now: Any, coefficient: float = RETENTION_A) -> Any:
    """``P(C_t = 1 | H_t, A_t)``."""
    return expit(2.0 - 0.5 * l_now + coefficient * a_now)


def competing_score(l_now: Any, a_now: Any) -> Any:
    """LB5c's ``P(D_t = 1 | H_t, C_t = 1)``, the competing cause."""
    return expit(-2.5 + 0.4 * l_now - 0.5 * a_now)


def event_score(l_now: Any, a_now: Any) -> Any:
    """LB5c's ``P(R_t = 1 | H_t, C_t = 1, D_t = 0)``, the event."""
    return expit(-2.0 + 0.5 * l_now - 0.4 * a_now)


EVENTS: Final[tuple[str, ...]] = tuple(f"R{t}" for t in range(1, NODES + 1))
DEATHS: Final[tuple[str, ...]] = tuple(f"D{t}" for t in range(1, NODES + 1))
#: LB5c's columns: an event and a competing cause per node, the cause ``death`` eliminated.
COMPETING_COLUMNS: Final[dict[str, Any]] = {
    **{key: value for key, value in COLUMNS.items() if key != "outcome"},
    "outcome": {"event": list(EVENTS), "death": list(DEATHS)},
    "eliminate": ["death"],
}


def simulate_competing(n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One LB5c sample: the frame, and the true treatment and retention factors, each
    ``(n, 3)``. A unit with an event carries it (and a 0 for the other cause) to the last node;
    a censored unit has ``nan`` after."""
    spec = law("LB0")
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    l_now = rng.normal(size=n)
    l_first = l_now.copy()
    a_before = np.zeros(n)
    here = np.ones(n, dtype=bool)
    had_event = np.zeros(n, dtype=bool)
    had_death = np.zeros(n, dtype=bool)
    columns: dict[str, np.ndarray] = {"W": w}
    g = np.full((n, NODES), 0.5)
    r = np.ones((n, NODES))
    for t in range(1, NODES + 1):
        score = treatment_score(spec, t, l_now, l_first, a_before)
        a = (rng.random(n) < score).astype(float)
        keep = retention_score(l_now, a)
        stays = rng.random(n) < keep
        dies = stays & (rng.random(n) < competing_score(l_now, a))
        event = stays & ~dies & (rng.random(n) < event_score(l_now, a))
        g[:, t - 1] = np.where(here, score, 0.5)
        r[:, t - 1] = np.where(here, keep, 1.0)
        observed = here & stays
        columns[f"L{t}"] = np.where(here, l_now, np.nan)
        columns[f"A{t}"] = np.where(here, a, np.nan)
        columns[f"C{t}"] = np.where(here, stays.astype(float), np.nan)
        columns[f"R{t}"] = np.where(
            had_event, 1.0, np.where(had_death, 0.0, np.where(observed, event, np.nan))
        )
        columns[f"D{t}"] = np.where(
            had_death, 1.0, np.where(had_event, 0.0, np.where(observed, dies, np.nan))
        )
        had_event |= observed & event
        had_death |= observed & dies
        here = observed & ~event & ~dies
        l_now = 0.5 * l_now + 0.7 * a + rng.normal(size=n)
        a_before = a
    order = ["W"] + [
        c for t in range(1, NODES + 1) for c in (f"L{t}", f"A{t}", f"C{t}", f"R{t}", f"D{t}")
    ]
    return pd.DataFrame({name: columns[name] for name in order}), g, r


#: LBC: units per cluster, the SD of the cluster intercept, and the Gauss-Hermite nodes of the
#: marginal treatment factor.
CLUSTER_SIZE: Final[int] = 10
CLUSTER_SD: Final[float] = 1.0
HERMITE_NODES: Final[int] = 40


def simulate_clustered(
    n: int, seed: int, sd: float = CLUSTER_SD
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """One LBC sample: the frame, the marginal treatment factors and the retention factors, each
    ``(n, 3)``, and each unit's cluster. ``n`` must be a whole number of clusters."""
    if n % CLUSTER_SIZE:
        raise ValueError(f"n = {n} is not a whole number of clusters of {CLUSTER_SIZE}")
    spec = law("LB0")
    rng = np.random.default_rng(seed)
    cluster = np.repeat(np.arange(n // CLUSTER_SIZE), CLUSTER_SIZE)
    intercept = sd * rng.standard_normal(n // CLUSTER_SIZE)[cluster]
    nodes, weights = np.polynomial.hermite_e.hermegauss(HERMITE_NODES)
    log_prior = np.log(weights / weights.sum())
    # Each unit's log posterior weight of b = sd * node given its own earlier treatments.
    log_post = np.tile(log_prior, (n, 1))
    w = rng.normal(size=n)
    l_now = rng.normal(size=n)
    l_first = l_now.copy()
    a_before = np.zeros(n)
    here = np.ones(n, dtype=bool)
    columns: dict[str, np.ndarray] = {"W": w}
    g = np.full((n, NODES), 0.5)
    r = np.ones((n, NODES))
    for t in range(1, NODES + 1):
        eta = logit(treatment_score(spec, t, l_now, l_first, a_before))
        a = (rng.random(n) < expit(eta + intercept)).astype(float)
        at_node = expit(eta[:, None] + sd * nodes[None, :])
        post = np.exp(log_post - log_post.max(axis=1, keepdims=True))
        score = (post * at_node).sum(axis=1) / post.sum(axis=1)
        log_post = log_post + np.log(np.where(a[:, None] == 1.0, at_node, 1.0 - at_node))
        keep = retention_score(l_now, a, spec.retention_a)
        stays = rng.random(n) < keep
        g[:, t - 1] = np.where(here, score, 0.5)
        r[:, t - 1] = np.where(here, keep, 1.0)
        columns[f"L{t}"] = np.where(here, l_now, np.nan)
        columns[f"A{t}"] = np.where(here, a, np.nan)
        columns[f"C{t}"] = np.where(here, stays.astype(float), np.nan)
        here = here & stays
        l_now = 0.5 * l_now + 0.7 * a + rng.normal(size=n)
        a_before = a
    y = 0.5 * l_now + a_before + 0.3 * w + rng.normal(size=n)
    columns["Y"] = np.where(here, y, np.nan)
    order = ["W"] + [c for t in range(1, NODES + 1) for c in (f"L{t}", f"A{t}", f"C{t}")] + ["Y"]
    return pd.DataFrame({name: columns[name] for name in order}), g, r, cluster


def simulate(spec: Law, n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One sample: the frame, and the true treatment and retention factors, each ``(n, 3)``."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    l_now = rng.normal(size=n)
    l_first = l_now.copy()
    a_before = np.zeros(n)
    here = np.ones(n, dtype=bool)
    columns: dict[str, np.ndarray] = {"W": w}
    g = np.full((n, NODES), 0.5)
    r = np.ones((n, NODES))
    for t in range(1, NODES + 1):
        score = treatment_score(spec, t, l_now, l_first, a_before)
        a = (rng.random(n) < score).astype(float)
        keep = retention_score(l_now, a, spec.retention_a)
        stays = rng.random(n) < keep
        g[:, t - 1] = np.where(here, score, 0.5)
        r[:, t - 1] = np.where(here, keep, 1.0)
        columns[f"L{t}"] = np.where(here, l_now, np.nan)
        columns[f"A{t}"] = np.where(here, a, np.nan)
        columns[f"C{t}"] = np.where(here, stays.astype(float), np.nan)
        here = here & stays
        l_now = 0.5 * l_now + 0.7 * a + rng.normal(size=n)
        a_before = a
    y = 0.5 * l_now + a_before + 0.3 * w + rng.normal(size=n)
    columns["Y"] = np.where(here, y, np.nan)
    order = ["W"] + [c for t in range(1, NODES + 1) for c in (f"L{t}", f"A{t}", f"C{t}")] + ["Y"]
    return pd.DataFrame({name: columns[name] for name in order}), g, r


__all__ = [
    "CLUSTER_SD",
    "CLUSTER_SIZE",
    "COLUMNS",
    "COMPETING_COLUMNS",
    "G_BOUNDS",
    "HERMITE_NODES",
    "LB1_LADDER",
    "LB4_LADDER",
    "LB5_RETENTION_A",
    "LB6_POLICY",
    "NODES",
    "Q_BOUNDS",
    "REGIMENS",
    "RETENTION_A",
    "CurrentTerms",
    "LaggedProjection",
    "Law",
    "N",
    "competing_score",
    "event_score",
    "law",
    "regimens",
    "retention_score",
    "simulate",
    "simulate_clustered",
    "simulate_competing",
    "treatment_score",
    "true_competing",
    "weight_p99",
]
