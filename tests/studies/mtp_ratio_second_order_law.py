"""Law H of the ``mtp-ratio-second-order`` study: a dose law the location-scale argument misses.

The classifier ratio route's targeted second-order candidate (Fix-18) has the stacked label's
true log odds in its span when the dose is a location-scale family in the history.  Law H is
not: at each node the dose is a two-component normal mixture whose weight, means and one scale
move with the history, truncated as a whole to ``[0, 6]``, so the true log odds are not
quadratic in the dose.

.. code-block:: text

    W1 ~ Bernoulli(1/2), W2 ~ N(0, 1), W3 ~ Uniform(0, 1)
    A_t | H_t ~ pi f1 + (1 - pi) f2, the mixture truncated to [0, 6]
        pi  = expit(0.5 W1 - 0.8 W3)
        f1  = N(2.0 + 0.8 sin(W2) + 0.5 A1 [t = 2], exp(-0.2 + 0.3 W3)^2)
        f2  = N(3.5 + 0.3 W2^2 + 0.3 A1 [t = 2], 0.6^2)
    L2 | W, A1 ~ Bernoulli(expit(-1 + 0.35 A1 - 0.4 W1 + 0.3 W2 - 0.4 W3))
    Y | ... ~ Bernoulli(expit(-2.2 + 0.25 A1 + 0.45 A2 - 0.03 A2^2 + 0.5 L2
                              + 0.3 W1 + 0.3 W2 - 0.4 W3))

The node-2 dose does not read ``L2``.  The plans act at node 2 only: ``natural``, ``up``
(``+0.5``, held at its own dose when the move passes 5.5) and ``scale`` (``x 1.25``, the same
hold).  Neither has an atom.

**Truth.**  :func:`truth` integrates the g-formula by tensor quadrature: composite
Gauss-Legendre on the normal density in ``W2`` (:func:`_normal_rule` says why not
Gauss-Hermite), Gauss-Legendre in ``W3`` and in each dose, the dose rules split at the truncation edges,
the cap and the cap's preimages (5.0 for ``up``, 4.4 for ``scale``), where an integrand jumps.
Doubling every order moves it by less than ``1e-10``, and a Monte Carlo simulation of the law
agrees; the fast tests check both and that :data:`TRUTH` is the quadrature.

**Influence function.**  :func:`eif` is the efficient influence function of Díaz, Williams,
Hoffman and Schenck (2023), Theorem 2, on the exact nuisances: the node-2 regression is
:func:`outcome_mean`, the node-1 regression is :func:`first_regression` (one-dimensional
quadrature in ``A2`` per row), and the node-2 ratio is their Equation (3) on the mixture
(:func:`node_ratio`).  The node-1 ratio is one, since every plan leaves ``A1`` alone.

**Oracles.**  :class:`OracleLogOddsH` is the correctly specified classifier of the stacked ratio
route, a logistic regression on the exact log ratios of both moving plans, and
:class:`OraclePseudoH` the correctly specified first regression, least squares on the exact
first regressions of every plan.  Each is a finite-dimensional model that holds the truth, so
an arm built on it has a remainder of order ``1/n``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.interventions import Scale, Shift
from cleverly.longitudinal import DynamicRegimen

LOWER, UPPER = 0.0, 6.0
CAP = 5.5
STEP = 0.5
FACTOR = 1.25
SD2 = 0.6

#: The columns a fit reads, in the order the route stacks them: baseline, then each node's
#: time-varying covariates and dose.
COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2", "W3"],
    "time_varying": [[], ["L2"]],
    "continuous_treatment": ["A1", "A2"],
}


# ---------------------------------------------------------------------------- the law


def _arrays(*values: Any) -> tuple[np.ndarray, ...]:
    return tuple(np.asarray(v, dtype=float) for v in values)


def mixture(node: int, w1: Any, w2: Any, w3: Any, a1: Any = 0.0) -> tuple[np.ndarray, ...]:
    """``(pi, mu1, sd1, mu2, sd2)`` of the dose mixture at ``node`` before truncation."""
    w1, w2, w3, a1 = np.broadcast_arrays(*_arrays(w1, w2, w3, a1))
    late = 1.0 if node == 2 else 0.0
    pi = expit(0.5 * w1 - 0.8 * w3)
    mu1 = 2.0 + 0.8 * np.sin(w2) + late * 0.5 * a1
    sd1 = np.exp(-0.2 + 0.3 * w3)
    mu2 = 3.5 + 0.3 * w2**2 + late * 0.3 * a1
    sd2 = np.full_like(mu2, SD2)
    return pi, mu1, sd1, mu2, sd2


def _mass(mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return norm.cdf((UPPER - mu) / sd) - norm.cdf((LOWER - mu) / sd)


_ROOT_2PI = np.sqrt(2.0 * np.pi)


def dose_pdf(a: Any, node: int, w1: Any, w2: Any, w3: Any, a1: Any = 0.0) -> np.ndarray:
    """The truncated mixture density of the dose at ``node``, broadcasting ``a`` and the history."""
    a = np.asarray(a, dtype=float)
    pi, mu1, sd1, mu2, sd2 = mixture(node, w1, w2, w3, a1)
    total = pi * _mass(mu1, sd1) + (1.0 - pi) * _mass(mu2, sd2)
    first = pi / (sd1 * _ROOT_2PI * total)
    second = (1.0 - pi) / (sd2 * _ROOT_2PI * total)
    raw = first * np.exp(-0.5 * ((a - mu1) / sd1) ** 2) + second * np.exp(
        -0.5 * ((a - mu2) / sd2) ** 2
    )
    inside = (a >= LOWER) & (a <= UPPER)
    return np.where(inside, raw, 0.0)


def dose_draw(
    rng: np.random.Generator, node: int, w1: Any, w2: Any, w3: Any, a1: Any = 0.0
) -> np.ndarray:
    """One exact draw of the truncated mixture per history.

    The truncated mixture is the mixture of the truncated components with weights proportional
    to ``pi_k`` times each component's mass in ``[0, 6]``; each component is drawn by its inverse
    distribution function.
    """
    pi, mu1, sd1, mu2, sd2 = mixture(node, w1, w2, w3, a1)
    m1, m2 = _mass(mu1, sd1), _mass(mu2, sd2)
    first = rng.uniform(size=pi.shape) < pi * m1 / (pi * m1 + (1.0 - pi) * m2)
    mu, sd = np.where(first, mu1, mu2), np.where(first, sd1, sd2)
    u = rng.uniform(norm.cdf((LOWER - mu) / sd), norm.cdf((UPPER - mu) / sd))
    return np.clip(mu + sd * norm.ppf(u), LOWER, UPPER)


def p_l2(w1: Any, w2: Any, w3: Any, a1: Any) -> np.ndarray:
    w1, w2, w3, a1 = _arrays(w1, w2, w3, a1)
    return expit(-1.0 + 0.35 * a1 - 0.4 * w1 + 0.3 * w2 - 0.4 * w3)


def _outcome_history(w1: Any, w2: Any, w3: Any, a1: Any, l2: Any) -> Any:
    """The part of the outcome's log odds that does not read ``A2``."""
    return -2.2 + 0.25 * a1 + 0.5 * l2 + 0.3 * w1 + 0.3 * w2 - 0.4 * w3


def _outcome_dose(a2: Any) -> Any:
    """The part of the outcome's log odds that reads ``A2``."""
    return 0.45 * a2 - 0.03 * a2**2


def outcome_mean(w1: Any, w2: Any, w3: Any, a1: Any, l2: Any, a2: Any) -> np.ndarray:
    w1, w2, w3, a1, l2, a2 = _arrays(w1, w2, w3, a1, l2, a2)
    return expit(_outcome_history(w1, w2, w3, a1, l2) + _outcome_dose(a2))


def sample(n: int, seed: int) -> pd.DataFrame:
    """``n`` rows of law H."""
    rng = np.random.default_rng(seed)
    w1 = rng.integers(0, 2, n).astype(float)
    w2 = rng.normal(size=n)
    w3 = rng.uniform(size=n)
    a1 = dose_draw(rng, 1, w1, w2, w3)
    l2 = rng.binomial(1, p_l2(w1, w2, w3, a1)).astype(float)
    a2 = dose_draw(rng, 2, w1, w2, w3, a1)
    y = rng.binomial(1, outcome_mean(w1, w2, w3, a1, l2, a2)).astype(float)
    return pd.DataFrame({"W1": w1, "W2": w2, "W3": w3, "A1": a1, "L2": l2, "A2": a2, "Y": y})


# ---------------------------------------------------------------------------- plans


def _identity(a: Any) -> np.ndarray:
    return np.asarray(a, dtype=float)


def _up(a: Any) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.where(a + STEP > CAP, a, a + STEP)


def _scale(a: Any) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.where(a * FACTOR > CAP, a, a * FACTOR)


#: Each plan's node-2 map.  Node 1 is the identity under every plan.
MAPS: dict[str, Callable[[Any], np.ndarray]] = {"natural": _identity, "up": _up, "scale": _scale}
LABELS = tuple(MAPS)
MOVING = ("up", "scale")
#: Every dose at which an integrand of :func:`truth` or :func:`eif` jumps.
BREAKS = (CAP - STEP, CAP / FACTOR, CAP)

NATURAL = Shift(0.0, cap=None)
UP = Shift(STEP, cap=CAP)
SCALE = Scale(FACTOR, cap=CAP)


def regimens() -> dict[str, Any]:
    """The plans as policy objects, in :data:`LABELS` order."""
    return {
        "natural": NATURAL,
        "up": DynamicRegimen("up", (NATURAL, UP)),
        "scale": DynamicRegimen("scale", (NATURAL, SCALE)),
    }


def node_ratio(label: str, a2: Any, w1: Any, w2: Any, w3: Any, a1: Any) -> np.ndarray:
    """Equation (3) of Díaz et al. (2023) at node 2: ``g^d(a2 | h) / g(a2 | h)`` on the mixture.

    A dose ``b`` is reached from the dose the plan moves onto it (with the Jacobian of the
    inverse map) and, where the move would pass the cap, from itself.
    """
    a = np.asarray(a2, dtype=float)
    if label == "natural":
        return np.ones_like(a)
    g = dose_pdf(a, 2, w1, w2, w3, a1)
    safe = np.where(g > 0.0, g, 1.0)
    if label == "up":
        moved = dose_pdf(a - STEP, 2, w1, w2, w3, a1) * (a <= CAP)
        held = a + STEP > CAP
    elif label == "scale":
        moved = dose_pdf(a / FACTOR, 2, w1, w2, w3, a1) / FACTOR * (a <= CAP)
        held = a * FACTOR > CAP
    else:
        raise ValueError(f"unknown plan {label!r}")
    return np.where(g > 0.0, moved / safe, 0.0) + held


# ---------------------------------------------------------------------------- quadrature


def dose_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre on ``[0, 6]``, ``order`` nodes per piece, split at the breaks.

    The pieces below the lowest break are halved again, so no piece is wider than 2.2, the
    width the narrowest mixture component (SD 0.6) resolves at the base order.
    """
    points = sorted({LOWER, UPPER, 0.5 * BREAKS[1], *BREAKS})
    base, weights = np.polynomial.legendre.leggauss(order)
    nodes, scaled = [], []
    for low, high in itertools.pairwise(points):
        half = 0.5 * (high - low)
        nodes.append(low + half * (base + 1.0))
        scaled.append(half * weights)
    return np.concatenate(nodes), np.concatenate(scaled)


#: The ``W2`` rule covers ``[-8.5, 8.5]`` in pieces of width one; the mass outside is 2e-17.
NORMAL_REACH = 8.5


def _normal_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre for ``E f(Z)``, ``Z ~ N(0, 1)``, ``order`` nodes per piece.

    Gauss-Hermite converges slowly here: the second component's mean grows as ``0.3 W2^2``
    and leaves ``[0, 6]`` near ``|W2| = 2.9``, so the truncated mixture turns over quickly
    in the tails.  A composite rule on the normal density resolves that turn.
    """
    points = np.linspace(-NORMAL_REACH, NORMAL_REACH, int(2 * NORMAL_REACH) + 1)
    base, weights = np.polynomial.legendre.leggauss(order)
    nodes, scaled = [], []
    for low, high in itertools.pairwise(points):
        half = 0.5 * (high - low)
        x = low + half * (base + 1.0)
        nodes.append(x)
        scaled.append(half * weights * norm.pdf(x))
    return np.concatenate(nodes), np.concatenate(scaled)


def _unit_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre on ``[0, 1]``."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return 0.5 * (nodes + 1.0), 0.5 * weights


#: Rows per block of :func:`first_regression`, keeping its (rows x nodes) arrays small.
_BLOCK = 4096
#: The base orders of :func:`truth`: nodes per ``W2`` piece, ``W3`` nodes, nodes per dose piece.
ORDERS = (8, 8, 16)


def first_regressions(
    labels: tuple[str, ...], w1: Any, w2: Any, w3: Any, a1: Any, order: int = ORDERS[2]
) -> np.ndarray:
    """``m_1(h_1) = E[m_2(d(A2), H2) | H1 = h_1]`` of each plan, by quadrature in ``A2``.

    Returns an array ``(len(labels), rows)``; the plans share the density evaluations.
    """
    w1, w2, w3, a1 = np.broadcast_arrays(*(np.atleast_1d(v) for v in _arrays(w1, w2, w3, a1)))
    if len(a1) > _BLOCK:
        return np.concatenate(
            [
                first_regressions(
                    labels,
                    w1[i : i + _BLOCK],
                    w2[i : i + _BLOCK],
                    w3[i : i + _BLOCK],
                    a1[i : i + _BLOCK],
                    order,
                )
                for i in range(0, len(a1), _BLOCK)
            ],
            axis=1,
        )
    nodes, weights = dose_rule(order)
    col = (w1[:, None], w2[:, None], w3[:, None], a1[:, None])
    weighted = weights[None, :] * dose_pdf(nodes[None, :], 2, *col)
    p = p_l2(w1, w2, w3, a1)[:, None]
    high = _outcome_history(w1, w2, w3, a1, 1.0)[:, None]
    low = _outcome_history(w1, w2, w3, a1, 0.0)[:, None]
    out = np.empty((len(labels), len(a1)))
    for k, label in enumerate(labels):
        dose = _outcome_dose(MAPS[label](nodes))[None, :]
        q = p * expit(high + dose) + (1.0 - p) * expit(low + dose)
        out[k] = np.sum(weighted * q, axis=1)
    return out


def first_regression(
    label: str, w1: Any, w2: Any, w3: Any, a1: Any, order: int = ORDERS[2]
) -> np.ndarray:
    """:func:`first_regressions` of one plan."""
    return first_regressions((label,), w1, w2, w3, a1, order)[0]


def means_under(orders: tuple[int, int, int] = ORDERS) -> dict[str, float]:
    """``E[Y]`` under every plan by tensor quadrature at the given orders."""
    n2, n3, nd = orders
    z, wz = _normal_rule(n2)
    u, wu = _unit_rule(n3)
    a, wa = dose_rule(nd)
    grid = np.meshgrid(z, u, a, indexing="ij")
    weight = (wz[:, None, None] * wu[None, :, None] * wa[None, None, :]).ravel()
    w2, w3, a1 = (g.ravel() for g in grid)
    psi = np.zeros(len(LABELS))
    for w1 in (0.0, 1.0):
        inner = first_regressions(LABELS, w1, w2, w3, a1, nd)
        psi += 0.5 * np.sum(weight * dose_pdf(a1, 1, w1, w2, w3) * inner, axis=1)
    return dict(zip(LABELS, (float(v) for v in psi), strict=True))


#: ``E[Y]`` under each plan: :func:`means_under` at :data:`ORDERS`, which moves by less than
#: ``1e-10`` at twice every order (``tests/unit/test_mtp_ratio_second_order_law.py``).
TRUTH: dict[str, float] = {
    "natural": 0.502351200635764,
    "up": 0.5211687476302105,
    "scale": 0.5247905189792059,
}


def truth(label: str) -> float:
    """``E[Y]`` under a plan (:data:`TRUTH`)."""
    return TRUTH[label]


def contrast_truth(label: str, reference: str = "natural") -> float:
    return truth(label) - truth(reference)


# ---------------------------------------------------------------------------- influence function


def _columns(frame: pd.DataFrame) -> tuple[np.ndarray, ...]:
    return tuple(frame[k].to_numpy(dtype=float) for k in ("W1", "W2", "W3", "A1", "L2", "A2", "Y"))


def eif(label: str, frame: pd.DataFrame) -> np.ndarray:
    """The efficient influence function of ``E[Y]`` under a plan, at every row of ``frame``.

    ``m_1(H1) - psi + r_1 (m_2(d(A2), H2) - m_1(H1)) + r_1 r_2 (Y - m_2(A2, H2))`` with
    ``r_1 = 1``; ``m_1`` cancels but is kept so the form is the theorem's.
    """
    w1, w2, w3, a1, l2, a2, y = _columns(frame)
    r1 = np.ones_like(a1)
    r2 = node_ratio(label, a2, w1, w2, w3, a1)
    m2_observed = outcome_mean(w1, w2, w3, a1, l2, a2)
    m2_policy = outcome_mean(w1, w2, w3, a1, l2, MAPS[label](a2))
    m1 = first_regression(label, w1, w2, w3, a1)
    return m1 - truth(label) + r1 * (m2_policy - m1) + r1 * r2 * (y - m2_observed)


def contrast_eif(label: str, frame: pd.DataFrame, reference: str = "natural") -> np.ndarray:
    return eif(label, frame) - eif(reference, frame)


#: Draws of the efficiency-bound sample, and its own seed (outside the run's seed tree).
BOUND_DRAWS = 1_000_000
BOUND_SEED = 2026112891


@cache
def contrast_variance(label: str) -> float:
    """``var(D0)`` of the contrast with ``natural``, on :data:`BOUND_DRAWS` draws of the law."""
    frame = sample(BOUND_DRAWS, BOUND_SEED)
    return float(np.var(contrast_eif(label, frame), ddof=1))


# ---------------------------------------------------------------------------- oracle learners


def _node2_history(design: np.ndarray) -> tuple[np.ndarray, ...]:
    """``(a2, w1, w2, w3, a1)`` of a node-2 stacked design ``[A2, W1, W2, W3, L2, A1]``."""
    return design[:, 0], design[:, 1], design[:, 2], design[:, 3], design[:, 5]


class OracleLogOddsH(BaseEstimator):
    r"""The correctly specified classifier of the stacked ratio route on law H.

    The stacked label's odds are :math:`g^d(a \mid h) / g(a \mid h)`.  This learner fits a
    logistic regression on the exact log ratios of ``up`` and ``scale`` at node 2, so the true
    odds of either plan are in the model (intercept 0, that plan's coefficient 1, the other 0),
    and one learner serves a fit of every plan at once.  At node 1, where every plan is the
    identity, both features are zero and the model is its intercept.  The design is the dose
    followed by the history, ``[A1, W1, W2, W3]`` at node 1 and ``[A2, W1, W2, W3, L2, A1]`` at
    node 2.
    """

    #: Reads the stacked design by position, so it takes the design without step columns.
    policy_steps = "omit"

    def _features(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        if design.shape[1] == 4:
            return np.zeros((len(design), len(MOVING)))
        if design.shape[1] != 6:
            raise ValueError(f"unexpected classifier design width {design.shape[1]}")
        a2, w1, w2, w3, a1 = _node2_history(design)
        return np.column_stack(
            [np.log(np.clip(node_ratio(k, a2, w1, w2, w3, a1), 1e-13, None)) for k in MOVING]
        )

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleLogOddsH:
        self.model_ = LogisticRegression(penalty=None, max_iter=1000).fit(
            self._features(X), np.asarray(y), sample_weight=sample_weight
        )
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._features(X)), dtype=float)


class OraclePseudoH(BaseEstimator):
    """The correctly specified first regression on law H: least squares on the exact ``m_1``.

    The node-1 pseudo-outcome's regression on ``H1 = [W1, W2, W3, A1]`` is the first regression
    of the plan being fitted.  Its features are the exact first regressions of every plan
    (:func:`first_regression`), so the truth of each plan is in the model and one learner serves
    a fit of every plan at once.
    """

    def _features(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        if design.shape[1] != 4:
            raise ValueError(f"unexpected first-regression design width {design.shape[1]}")
        w1, w2, w3, a1 = design.T
        return np.column_stack([first_regression(k, w1, w2, w3, a1) for k in LABELS])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OraclePseudoH:
        self.model_ = LinearRegression().fit(self._features(X), y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._features(X)), dtype=float)


class CorrectOutcomeH(BaseEstimator):
    """The final regression's correctly specified logistic model on law H.

    A quasi-binomial fit on ``[W1, W2, W3, L2, A1, A2, A2^2]``, the outcome's
    exact log-odds terms.  The design is the node-2 history followed by the dose.
    """

    def _design(self, X: Any) -> np.ndarray:
        matrix = np.asarray(X, dtype=float)
        if matrix.shape[1] != 6:
            raise ValueError(f"unexpected outcome design width {matrix.shape[1]}")
        return np.column_stack([matrix, matrix[:, -1] ** 2])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CorrectOutcomeH:
        from tests.studies.fractional_glm import QuasiBinomialGLM

        self.model_ = QuasiBinomialGLM().fit(self._design(X), y, sample_weight=sample_weight)
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._design(X)), dtype=float)

    def predict_proba(self, X: Any) -> np.ndarray:
        p = np.clip(self.predict(X), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])
