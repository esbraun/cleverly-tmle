r"""Law ``LH``, its learners and its exact-law limits for the hazard ratio trim (X80).

``LTMLE(survival_model="hazard", ratio_trim=q)`` caps every per-node factor
:math:`e_{r,s} = q_{r,s} / (g_s c_s)` of the hazard clever covariate's weight at the regimen's
threshold :math:`Q_q`, the type-7 quantile of ``lmtp``'s ``n x T`` entries, at every arm
(:mod:`cleverly.longitudinal.ratio_trim`).  The fit solves the trimmed score
:math:`P_n D_{\tilde w}(\lambda^*) = 0`.  With the true mechanism
:math:`\psi(\lambda) - \psi_0 = -P_0 D_{w_0}(\lambda)` for any hazards, so the limit is

.. math::

    \psi(\bar\lambda) - \psi_0 = P_0\big[D_{\tilde w}(\bar\lambda) - D_{w_0}(\bar\lambda)\big]
        = \sum_{k \le t} P_0\Big[(\tilde w_k - w_k)(A, W)\, R_k
          \sum_l \bar\kappa_l(k)\,\big(dN_l(k) - \bar\lambda_l(k)\big)\Big],

which vanishes when every hazard model is correct, since each martingale increment has mean
zero for any weight function, and not otherwise (:func:`hazard_remainder`).

Law ``LH``, three nodes, with ``W ~ Uniform(0, 1)``:

* ``A ~ Bernoulli(expit(-3 + 4 W))``, weak support at low ``W``;
* retention ``C_k ~ Bernoulli(expit(2.5 + 0.5 W))`` at every node, before the node's event;
* one cause, ``lambda(k | a, W) = expit(-2.5 - 2 W + 0.5 a)``; or two causes, cause 1 with that
  hazard and cause 2 with ``expit(-3 + W - 0.5 a)`` among the units at risk free of cause 1,
  which is how the package fits a second cause.

The regimens are always-treat, the known policy ``q(1 | W) = 0.7`` and never-treat.  The node-wise
logistic hazard learner :class:`Logistic` in ``(W, A)`` contains the hazards; the W-blind learner
:class:`WBlind` drops ``W``.  The treatment and retention learners are :class:`Logistic` too,
which contains the mechanisms.

**Exact-law limits.**  :func:`quadrature_frame` writes the law as a weighted finite data set,
Gauss-Legendre nodes in ``W`` times every arm and path, each row weighted by its probability.  A
fit with ``weights=`` on it is the estimator applied to the law.  The package's threshold reads
the unweighted rows, so :func:`limit_fit` replaces it by :func:`population_threshold`, the
quantile of the law's entry distribution, which the sample quantile converges to, and places
the nodes on the pieces of ``[0, 1]`` between the ``W`` at which some factor at some arm equals a
threshold, so every integrand is smooth on its piece.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import itertools
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

from tests.studies._option_trim_law import Logistic

T = 3
LAW = "LH"
#: The declared trim of the gated cells, and the reported one.
TRIM = 0.95
REPORTED_TRIM = 0.99
G_BOUNDS = (0.01, 1.0)
TOL = 1e-10
MAX_ITER = 100
STEP_SIZE = 1e-2
QUADRATURE_NODES = 40
#: The folds of a cross-fitted setting.
N_FOLDS = 5
#: The known policy's probability of treatment.
POLICY_P = 0.7
#: ``q_r(a | W)`` of each regimen, indexed by arm.
MASS = {"always": (0.0, 1.0), "policy": (1.0 - POLICY_P, POLICY_P), "never": (1.0, 0.0)}
#: The exact limit of the W-blind fit trimmed at ``TRIM`` minus the truth, by
#: ``(targeting, regimen, causes, cause index)``.  A trimmed fit targets each regimen by its own
#: walk, so the limit is the same whether the regimen is fitted alone or with the others.
#: Recomputed by ``tests/unit/test_option_ratio_trim_hazard_witness.py`` on the quadrature frame
#: of :func:`limit_fit`, at :data:`DECLARED_TOLERANCE`.
DECLARED_LIMIT = {
    ("iterative", "always", 1, 0): -0.042843707524240465,
    ("iterative", "policy", 1, 0): -0.032970002530486944,
    ("one_step", "always", 1, 0): -0.042844255560717304,
    ("one_step", "policy", 1, 0): -0.032968287196967636,
    ("iterative", "always", 2, 0): -0.04205475955812431,
    ("iterative", "always", 2, 1): 0.022674626295113604,
    ("iterative", "policy", 2, 0): -0.03231331674749248,
    ("iterative", "policy", 2, 1): 0.01925796012447789,
    ("one_step", "always", 2, 0): -0.0420548126095438,
    ("one_step", "always", 2, 1): 0.022674371349010375,
    ("one_step", "policy", 2, 0): -0.03231110164486517,
    ("one_step", "policy", 2, 1): 0.01925380943295027,
    ("iterative", "never", 1, 0): 0.006296849318172967,
    ("one_step", "never", 1, 0): 0.0062958357871012866,
    ("iterative", "never", 2, 0): 0.0060600609263207345,
    ("iterative", "never", 2, 1): -0.008770522272705528,
    ("one_step", "never", 2, 0): 0.006059185625590088,
    ("one_step", "never", 2, 1): -0.008769976829572257,
}

#: How closely a recomputed limit must reproduce :data:`DECLARED_LIMIT`, by algorithm.  With
#: W-blind hazards the trimmed score equations have a set of solutions, so a limit is fixed by
#: the package's walk, not by the equations alone: an independent full-step per-horizon TMLE
#: solving the same trimmed score lands within ``1.1e-8`` of the per-horizon values at 0.95 and
#: up to ``9.1e-6`` away at 0.99.  D1 recomputes a limit with the package's own walk on the
#: quadrature law, so it compares the walk with itself.  A one-step walk stops at the point its
#: discretized path reaches, so a one-step value is fixed to the walk's step discretization
#: (``STEP_SIZE = 1e-2``), about ``1e-7``: a smaller step moves it by up to ``8.4e-8``, and a
#: frame cut elsewhere changes the step history and moved it by ``5.1e-8``.  The tolerance and
#: the quadrature move it by under ``1e-9``.  The per-horizon values, the remainder identity
#: and a regimen's joint-equals-alone identity compare two readings of one targeted state and
#: keep ``1e-8``.
DECLARED_TOLERANCE = {"iterative": 1e-8, "one_step": 2e-7}

#: The exact limit of the one-cause W-blind fit trimmed at ``REPORTED_TRIM`` minus the truth,
#: by ``(targeting, regimen)``: the reported cells of ``option-ratio-trim-hazard``, recomputed
#: by ``tests/unit/test_option_ratio_trim_hazard_design.py`` at :data:`DECLARED_TOLERANCE`.
REPORTED_LIMIT = {
    ("iterative", "always"): -0.014836230681806895,
    ("iterative", "policy"): -0.012071939789923103,
    ("iterative", "never"): 0.0006882502346220037,
    ("one_step", "always"): -0.014872452232399996,
    ("one_step", "policy"): -0.012084346759349107,
    ("one_step", "never"): 0.0006878218079746645,
}
#: The smallest exact limit of a gated control, in SDs of its estimate at n = 2,000.
CONTROL_FLOOR_SD = 1.5


# ------------------------------------------------------------------------------- the law
def p_treatment(w: Any) -> Any:
    """``P(A = 1 | W)``."""
    return expit(-3.0 + 4.0 * np.asarray(w, dtype=float))


def p_arm(w: Any, arm: int) -> Any:
    """``P(A = arm | W)``."""
    p = p_treatment(w)
    return p if arm else 1.0 - p


def p_retention(w: Any) -> Any:
    """``P(C_k = 1 | W)`` at every node."""
    return expit(2.5 + 0.5 * np.asarray(w, dtype=float))


def hazards(w: Any, arm: int, causes: int) -> tuple[Any, ...]:
    """The cause-specific hazards ``lambda_l(k | arm, W)``, the same at every node."""
    w = np.asarray(w, dtype=float)
    first = expit(-2.5 - 2.0 * w + 0.5 * arm)
    if causes == 1:
        return (first,)
    return first, (1.0 - first) * expit(-3.0 + w - 0.5 * arm)


def incidence(w: Any, arm: int, causes: int, horizon: int, cause: int = 0) -> Any:
    """``F_j(t | arm, W)`` of cause index ``cause``, without censoring."""
    rates = hazards(w, arm, causes)
    total = sum(rates)
    survival = 1.0
    out = 0.0
    for _ in range(horizon):
        out = out + survival * rates[cause]
        survival = survival * (1.0 - total)
    return out


def truth(regimen: str, causes: int = 1, horizon: int = T, cause: int = 0) -> float:
    """``E sum_a q_r(a | W) F_j(t | a, W)`` by adaptive quadrature."""

    def integrand(w: float) -> float:
        return float(
            sum(MASS[regimen][arm] * incidence(w, arm, causes, horizon, cause) for arm in (0, 1))
        )

    return float(quad(integrand, 0.0, 1.0, epsabs=1e-14, epsrel=1e-12, limit=200)[0])


def _at_risk_mass(w: Any, arm: int, causes: int, node: int) -> Any:
    """``P(A = arm, at risk and uncensored at node | W)``: where an entry is positive."""
    c = p_retention(w)
    total = sum(hazards(w, arm, causes))
    return p_arm(w, arm) * (c * (1.0 - total)) ** (node - 1) * c


def factors(w: Any, regimen: str, arm: int) -> tuple[Any, ...]:
    """The per-node factors ``e_{r,k}(arm, W)``: ``q / (g c)`` at node 1, ``1 / c`` later."""
    c = p_retention(w)
    first = MASS[regimen][arm] / (p_arm(w, arm) * c)
    return (first, *([1.0 / c] * (T - 1)))


def _crossings(function: Any, level: float) -> list[float]:
    """The ``W`` in ``(0, 1)`` at which ``function(W) = level``."""
    grid = np.linspace(0.0, 1.0, 2001)
    values = np.asarray(function(grid), dtype=float) - level
    roots = []
    for left, right, a, b in zip(grid[:-1], grid[1:], values[:-1], values[1:], strict=True):
        if a == 0.0:
            roots.append(float(left))
        elif a * b < 0.0:
            roots.append(
                float(brentq(lambda w: float(function(w)) - level, left, right, xtol=1e-15))
            )
    return roots


def _node_survival(regimen: str, causes: int, x: float, node: int) -> float:
    """``P(entry_k > x)`` under ``LH`` at node ``k`` of one regimen; zero off the risk set."""
    total = 0.0
    for arm in (0, 1):
        if node == 1 and MASS[regimen][arm] == 0.0:
            continue

        def factor(w: Any, arm: int = arm) -> Any:
            return factors(w, regimen, arm)[node - 1]

        def density(w: float, arm: int = arm) -> float:
            return float(_at_risk_mass(w, arm, causes, node))

        edges = [0.0, *_crossings(factor, x), 1.0]
        for left, right in itertools.pairwise(edges):
            if float(factor(0.5 * (left + right))) > x:
                total += float(quad(density, left, right, epsabs=1e-15, epsrel=1e-13, limit=200)[0])
    return total


def _entry_survival(regimen: str, causes: int, x: float) -> float:
    """``sum_k P(entry_k > x)`` under ``LH``, the entries of every node of one regimen."""
    return sum(_node_survival(regimen, causes, x, node) for node in range(1, T + 1))


def trimmed_share(regimen: str, quantile: float, node: int, causes: int = 1) -> float:
    """The population share of node ``node``'s positive entries above the regimen's threshold.

    The limit of ``trimmed[:, k].sum() / (entries[:, k] > 0).sum()`` of a fit's
    :class:`~cleverly.longitudinal.ratio_trim.RatioTrim`; an entry is positive exactly when
    the unit is at risk and uncensored at the node and the regimen gives its arm mass.
    """
    threshold = population_threshold(regimen, quantile, causes)
    return _node_survival(regimen, causes, threshold, node) / _node_survival(
        regimen, causes, 0.0, node
    )


@functools.cache
def population_threshold(regimen: str, quantile: float, causes: int = 1) -> float:
    """The ``quantile`` of the law's ``n x T`` entries, the limit of the sample ``Q_q``.

    An entry is a node drawn with probability ``1 / T``, so ``Q_q`` solves
    ``sum_k P(entry_k > x) = T (1 - q)``.
    """
    target = T * (1.0 - quantile)
    return float(
        brentq(lambda x: _entry_survival(regimen, causes, x) - target, 1e-6, 1e4, xtol=1e-14)
    )


def cut_points(thresholds: dict[str, float]) -> tuple[float, ...]:
    """The ``W`` at which some regimen's factor at some arm equals its threshold."""
    cuts: set[float] = set()
    for regimen, threshold in thresholds.items():
        for arm in (0, 1):
            if MASS[regimen][arm] == 0.0:
                continue
            for node in range(T):
                cuts.update(
                    _crossings(lambda w, a=arm, k=node, r=regimen: factors(w, r, a)[k], threshold)
                )
    return tuple(sorted(cuts))


def quadrature_frame(
    causes: int = 1, nodes: int = QUADRATURE_NODES, cuts: tuple[float, ...] = ()
) -> pd.DataFrame:
    """``LH`` as a weighted finite data set: column ``weight`` holds each row's probability.

    Each path stops at its node's censoring or event; a missing column is NaN.  With two
    causes the event columns are ``R_k`` (cause one) and ``D_k`` (cause two).
    """
    x, weights = np.polynomial.legendre.leggauss(nodes)
    edges = [0.0, *cuts, 1.0]
    points = np.concatenate(
        [lo + (hi - lo) * (x + 1.0) / 2.0 for lo, hi in itertools.pairwise(edges)]
    )
    masses = np.concatenate([(hi - lo) * weights / 2.0 for lo, hi in itertools.pairwise(edges)])
    labels = ["Y"] if causes == 1 else ["R", "D"]
    rows: list[dict[str, float]] = []
    for w, mass in zip(points, masses, strict=True):
        w = float(w)
        c = float(p_retention(w))
        for arm in (0, 1):
            rates = [float(rate) for rate in hazards(w, arm, causes)]
            base: dict[str, float] = {"W": w, "A": float(arm)}
            for k in range(1, T + 1):
                for label in labels:
                    base[f"{label}{k}"] = np.nan
                base[f"C{k}"] = np.nan
            path = float(mass * p_arm(w, arm))
            history = dict(base)
            for k in range(1, T + 1):
                rows.append({**history, f"C{k}": 0.0, "weight": path * (1.0 - c)})
                history[f"C{k}"] = 1.0
                for cause, rate in enumerate(rates):
                    row = {**history, **{f"{label}{k}": 0.0 for label in labels}}
                    row[f"{labels[cause]}{k}"] = 1.0
                    rows.append({**row, "weight": path * c * rate})
                for label in labels:
                    history[f"{label}{k}"] = 0.0
                path = path * c * (1.0 - sum(rates))
            rows.append({**history, "weight": path})
    columns = ["W", "A"] + [
        name for k in range(1, T + 1) for name in (f"C{k}", *(f"{label}{k}" for label in labels))
    ]
    return pd.DataFrame(rows)[[*columns, "weight"]]


def sample(n: int, seed: int, causes: int = 1) -> pd.DataFrame:
    """One draw of ``n`` units of ``LH``, in the columns of :func:`quadrature_frame`.

    Each unit is censored or fails at a node before the next one, and its later columns are
    missing.  With two causes a unit fails of cause one with its hazard, and of cause two with
    the second hazard among the units free of cause one.
    """
    rng = np.random.default_rng(seed)
    w = rng.uniform(size=n)
    a = rng.binomial(1, p_treatment(w))
    labels = ["Y"] if causes == 1 else ["R", "D"]
    frame = pd.DataFrame({"W": w, "A": a.astype(float)})
    rates = np.where(
        a[:, None] == 1,
        np.column_stack(hazards(w, 1, causes)),
        np.column_stack(hazards(w, 0, causes)),
    )
    alive = np.ones(n, dtype=bool)
    for k in range(1, T + 1):
        kept = rng.uniform(size=n) < p_retention(w)
        frame[f"C{k}"] = np.where(alive, kept.astype(float), np.nan)
        alive = alive & kept
        draw = rng.uniform(size=n)
        edges = np.cumsum(rates, axis=1)
        cause = np.sum(draw[:, None] >= edges, axis=1)
        for index, label in enumerate(labels):
            frame[f"{label}{k}"] = np.where(alive, (cause == index).astype(float), np.nan)
        alive = alive & (cause == len(labels))
    return frame


def outcome(causes: int) -> Any:
    """The ``outcome=`` keyword of a fit."""
    if causes == 1:
        return [f"Y{k}" for k in range(1, T + 1)]
    return {
        "one": [f"R{k}" for k in range(1, T + 1)],
        "two": [f"D{k}" for k in range(1, T + 1)],
    }


# ---------------------------------------------------------------------------- the learners
class WBlind(BaseEstimator, ClassifierMixin):
    """The wrong hazard learner: :class:`Logistic` without the first design column, ``W``."""

    #: A fixed finite-dimensional fit, or cell means on a discrete design (X129).
    cleverly_learner_family = "donsker"

    def cleverly_design_columns(self, columns: int) -> int:
        """Every column but the first."""
        return columns - 1

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> WBlind:
        self.model_ = Logistic().fit(np.asarray(design, dtype=float)[:, 1:], target, sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, design: Any) -> np.ndarray:
        return self.model_.predict_proba(np.asarray(design, dtype=float)[:, 1:])


# --------------------------------------------------------------------------- the settings
@dataclass(frozen=True)
class Setting:
    """One fit configuration of ``LH``.

    Parameters
    ----------
    targeting : str
        ``"iterative"`` (per horizon) or ``"one_step"``.
    hazard : str
        ``"right"`` (:class:`Logistic`) or ``"wrong"`` (:class:`WBlind`).
    trim : float or None
        The declared ``ratio_trim=``, or ``None``.
    causes : int
        One cause or two.
    regimens : tuple of str
        The regimens the fit targets, of :data:`MASS`.
    cross_fit : bool
        Cross-fit the learners over :data:`N_FOLDS` folds.
    """

    targeting: str
    hazard: str
    trim: float | None
    causes: int = 1
    regimens: tuple[str, ...] = tuple(MASS)
    cross_fit: bool = False


def setting_name(targeting: str, cross_fit: bool, hazard: str, trim: float | None) -> str:
    """``<targeting>_<fold>_<hazard>_<trim>``, the name of a study fit."""
    fold = "stacked" if cross_fit else "in_sample"
    label = "untrimmed" if trim is None else f"trim{round(100 * trim)}"
    return f"{targeting}_{fold}_{hazard}_{label}"


def _study_settings() -> dict[str, Setting]:
    out: dict[str, Setting] = {}
    for targeting in ("iterative", "one_step"):
        rows = [
            (False, "right", TRIM),
            (True, "right", TRIM),
            (False, "wrong", TRIM),
            (True, "wrong", TRIM),
            (False, "wrong", None),
            (False, "right", REPORTED_TRIM),
            (False, "wrong", REPORTED_TRIM),
            (False, "right", None),
        ]
        for cross_fit, hazard, trim in rows:
            name = setting_name(targeting, cross_fit, hazard, trim)
            out[name] = Setting(targeting, hazard, trim, cross_fit=cross_fit)
    return out


#: The 16 fits of ``option-ratio-trim-hazard``, each targeting the three regimens on one cause:
#: per horizon and in one step, in sample and 5-fold cross-fitted, the correct and the W-blind
#: hazard learner, trimmed at :data:`TRIM`, at :data:`REPORTED_TRIM`, or untrimmed.  Only the
#: fits at :data:`TRIM` are cross-fitted.
SETTINGS: dict[str, Setting] = _study_settings()


def regimens(labels: tuple[str, ...] = tuple(MASS)) -> dict[str, Any]:
    """The named regimens of always-treat, the known policy and never-treat."""
    from cleverly.interventions import Stochastic

    def policy(frame: pd.DataFrame) -> np.ndarray:
        return np.tile([1.0 - POLICY_P, POLICY_P], (len(frame), 1))

    every = {
        "always": 1,
        "policy": Stochastic(policy, "policy", density_kind="known"),
        "never": 0,
    }
    return {label: every[label] for label in labels}


def estimator(setting: Setting, **overrides: Any) -> Any:
    """The setting's hazard ``LTMLE``."""
    from cleverly.longitudinal import LTMLE

    options: dict[str, Any] = {
        "survival_model": "hazard",
        "targeting": setting.targeting,
        "outcome_learner": Logistic() if setting.hazard == "right" else WBlind(),
        "treatment_learner": Logistic(),
        "censoring_learner": Logistic(),
        "n_folds": N_FOLDS if setting.cross_fit else 1,
        "simultaneous": False,
        "g_bounds": G_BOUNDS,
        "ratio_trim": setting.trim,
        "max_iter": MAX_ITER,
        "tol": TOL,
        "step_size": STEP_SIZE,
        "random_state": 0,
    }
    options.update(overrides)
    return LTMLE(regimens(setting.regimens), **options)


def fit(
    frame: pd.DataFrame,
    setting: Setting,
    *,
    weights: str | None = None,
    quiet: bool = True,
    **overrides: Any,
) -> Any:
    """Fit a setting on one sample, or on the weighted law with ``weights=``.

    With ``quiet`` every warning of the fit is silenced; without it the caller sees them.
    """
    keywords: dict[str, Any] = {
        "treatment": "A",
        "baseline": ["W"],
        "censoring": [f"C{k}" for k in range(1, T + 1)],
        "outcome": outcome(setting.causes),
    }
    if weights is not None:
        keywords["weights"] = weights
    if not quiet:
        return estimator(setting, **overrides).fit(frame, **keywords)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator(setting, **overrides).fit(frame, **keywords)


# ------------------------------------------------------------------------ exact-law limits
@contextlib.contextmanager
def fixed_thresholds(thresholds: dict[str, float]) -> Iterator[None]:
    """Make every trim inside use the given threshold of each plan in place of the sample's."""
    estimator_module = importlib.import_module("cleverly.longitudinal.estimator")
    trim_module = importlib.import_module("cleverly.longitudinal.ratio_trim")
    original = estimator_module.trim_ratios

    def trim(data: Any, plans: Any, mechanism: Any, quantile: float) -> dict[str, Any]:
        out = {}
        for plan in plans:
            entries = trim_module.node_ratio_entries(data, plan, mechanism)
            threshold = thresholds[plan.label]
            out[plan.label] = trim_module.RatioTrim(
                quantile=float(quantile),
                threshold=threshold,
                entries=entries,
                cumulative=np.cumprod(np.minimum(entries, threshold), axis=1),
                trimmed=entries > threshold,
            )
        return out

    estimator_module.trim_ratios = trim  # type: ignore[attr-defined]
    try:
        yield
    finally:
        estimator_module.trim_ratios = original  # type: ignore[attr-defined]


@dataclass(frozen=True)
class LimitFit:
    """A setting's weighted fit on the quadrature law.

    Parameters
    ----------
    frame : pd.DataFrame
        The quadrature law.
    result : LongitudinalResult
        The fit.
    states : list of tuple
        ``(labels, state)`` of every call of the influence curve, in call order, with the
        labels of the regimens the walk targets: a per-horizon fit reports each horizon from
        its own call, and a one-step walk from its last.  A trimmed fit targets each regimen
        by its own walk, so each label has its own calls.
    thresholds : dict of str to float
        The population thresholds of every regimen of a trimmed setting, empty otherwise.
    targeting : str
        The setting's algorithm.
    curves : list of tuple
        ``(horizons, curves, weights)`` of every call of :data:`states`, in the same order: the
        call's horizons, its ``(R, J, H, n)`` weighted influence curves and the mean-one
        observation weights they carry.
    """

    frame: pd.DataFrame
    result: Any
    states: list[Any]
    thresholds: dict[str, float]
    targeting: str
    curves: list[Any]

    def _call(self, horizon: int, regimen: str) -> int:
        own = [index for index, (labels, _) in enumerate(self.states) if regimen in labels]
        if self.targeting == "one_step":
            return own[-1]
        assert len(own) == T
        return own[horizon - 1]

    def state(self, horizon: int, regimen: str) -> Any:
        """The targeted state the reported value of ``regimen`` at ``horizon`` reads."""
        return self.states[self._call(horizon, regimen)][1]

    def influence_sd(self, regimen: str, n: int, horizon: int = T, cause: int = 0) -> float:
        """The SD at ``n`` of the reported value's influence curve under the law.

        The curve is the fit's own, at its targeted hazards and its (trimmed) weights, so for a
        trimmed fit it is the plug-in curve the package keeps, not its sampling spread.
        """
        index = self._call(horizon, regimen)
        labels, _ = self.states[index]
        horizons, curves, weights = self.curves[index]
        curve = np.asarray(curves)[
            list(labels).index(regimen), cause, list(horizons).index(horizon)
        ]
        weight = np.asarray(weights, dtype=float)
        variance = float(np.mean(curve**2 / weight))
        return float(np.sqrt(variance / n))


def limit_fit(
    setting: Setting,
    nodes: int = QUADRATURE_NODES,
    *,
    quiet: bool = True,
    override: dict[str, float] | None = None,
) -> LimitFit:
    """The setting's weighted fit on the quadrature law, trimmed at the law's quantile.

    ``quiet`` is passed to :func:`fit`.  ``override`` replaces the threshold of the regimens it
    names, ``inf`` for a trim that moves nothing; the frame stays cut at the law's thresholds.
    """
    hazard_module = importlib.import_module("cleverly.longitudinal.hazard")
    thresholds: dict[str, float] = {}
    if setting.trim is not None:
        # Every regimen's threshold, whichever regimens the setting fits: one frame per
        # quantile and cause count, so a regimen fitted alone and fitted with the others reads
        # the same rows and the two fits agree exactly.
        thresholds = {
            label: population_threshold(label, setting.trim, setting.causes) for label in MASS
        }
    frame = quadrature_frame(setting.causes, nodes, cut_points(thresholds))
    thresholds.update(override or {})
    states: list[Any] = []
    curves: list[Any] = []
    targeting: list[tuple[str, ...]] = []
    original, target = hazard_module.influence, hazard_module._target

    def recording(state: Any, inputs: Any, horizons: Any) -> Any:
        states.append((targeting[-1], state))
        out = original(state, inputs, horizons)
        curves.append((tuple(horizons), out[1], np.asarray(inputs.weights)))
        return out

    def labelled(data: Any, labels: Any, *args: Any, **kwargs: Any) -> Any:
        targeting.append(tuple(labels))
        return target(data, labels, *args, **kwargs)

    hazard_module.influence, hazard_module._target = recording, labelled
    try:
        with fixed_thresholds(thresholds) if thresholds else contextlib.nullcontext():
            result = fit(frame, setting, weights="weight", quiet=quiet)
    finally:
        hazard_module.influence, hazard_module._target = original, target
    return LimitFit(frame, result, states, thresholds, setting.targeting, curves)


def estimand(regimen: str, horizon: int = T, cause: str | None = None) -> str:
    """The estimate's name in a result."""
    if cause is None:
        return f"risk_regimen[{regimen} @ t={horizon}]"
    return f"cif_regimen[{regimen}, {cause} @ t={horizon}]"


def hand_weight(
    w: np.ndarray, arm: np.ndarray, regimen: str, threshold: float | None
) -> np.ndarray:
    """``(n, T)`` the trimmed (or, with ``threshold=None``, true) weight at each row's arm."""
    lower, upper = G_BOUNDS
    out = np.zeros((w.size, T))
    for a in (0, 1):
        rows = arm == a
        q = MASS[regimen][a]
        if q == 0.0 or not rows.any():
            continue
        e = np.column_stack(factors(w[rows], regimen, a))
        raw = np.cumprod(
            np.column_stack(
                [p_arm(w[rows], a) * p_retention(w[rows])] + [p_retention(w[rows])] * (T - 1)
            ),
            axis=1,
        )
        kept = np.clip(raw, lower, upper)
        if threshold is not None:
            capped = np.cumprod(np.minimum(e, threshold), axis=1)
            hit = np.logical_or.accumulate(e > threshold, axis=1)
            implied = np.where(hit, q / capped, raw)
            limited = np.clip(implied, lower, upper)
            if regimen == "policy":
                limited = np.where(hit, np.maximum(implied, lower), limited)
            kept = limited
        out[rows] = q / kept
    return out


def hazard_remainder(fitted: LimitFit, regimen: str, horizon: int = T, cause: int = 0) -> float:
    r"""``sum_k P_0[(w~_k - w_k) R_k sum_l kappa_l (dN_l - lambda*_l)]`` at the targeted hazards.

    The weights come from the law's mechanism and thresholds, not from the fit; the hazards,
    incidences and survivals are the targeted state's at each row's arm.
    """
    frame = fitted.frame
    state = fitted.state(horizon, regimen)
    w = frame["W"].to_numpy(dtype=float)
    arm = frame["A"].to_numpy(dtype=np.int64)
    rows = np.arange(len(frame))
    threshold = fitted.thresholds.get(regimen)
    difference = hand_weight(w, arm, regimen, threshold) - hand_weight(w, arm, regimen, None)
    hazard = np.asarray(state.hazards)[rows, :, arm]  # (n, T, J)
    cumulative = np.asarray(state.incidence)[rows, :, arm, cause]  # (n, T)
    survival = np.asarray(state.survival)[rows, :, arm]  # (n, T)
    labels = ["Y"] if hazard.shape[2] == 1 else ["R", "D"]
    total = 0.0
    weight = frame["weight"].to_numpy(dtype=float)
    weight = weight / weight.sum()
    for k in range(horizon):
        risk = np.ones(len(frame), dtype=bool)
        for s in range(1, k + 1):
            risk &= np.nan_to_num(frame[f"C{s}"].to_numpy(dtype=float)) == 1.0
            for label in labels:
                risk &= np.nan_to_num(frame[f"{label}{s}"].to_numpy(dtype=float)) == 0.0
        risk &= np.nan_to_num(frame[f"C{k + 1}"].to_numpy(dtype=float)) == 1.0
        spill = np.divide(
            cumulative[:, horizon - 1] - cumulative[:, k],
            survival[:, k],
            out=np.zeros(len(frame)),
            where=survival[:, k] > 0.0,
        )
        term = np.zeros(len(frame))
        for l, label in enumerate(labels):
            events = np.nan_to_num(frame[f"{label}{k + 1}"].to_numpy(dtype=float))
            kappa = (1.0 if l == cause else 0.0) - spill
            term += kappa * (events - hazard[:, k, l])
        total += float(np.sum(weight * np.where(risk, difference[:, k] * term, 0.0)))
    return total
