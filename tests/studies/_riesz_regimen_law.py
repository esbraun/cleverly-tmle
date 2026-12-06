r"""Law RL of ``riesz-regimen`` (R1 plan 5.4): two nodes with censoring, exact by enumeration.

.. code-block:: text

    W  ~ U(-1, 1)
    A1 | W          ~ Bern(expit(0.2 + 0.8 W))
    L1 | A1, W      ~ Bern(expit(-0.3 + 2.5 A1 + 1.5 W))
    C2 | L1, A1, W  ~ Bern(expit(-2.2 + 0.4 L1 - 0.3 A1))
    A2 | L1, A1, W  ~ Bern(expit(-0.2 + 0.9 L1 + 0.5 A1 - 0.4 W))
    Y  | ...        ~ Bern(expit(-1.5 + 0.6 A1 + 0.8 A2 + 4 L1 + 2 W - 0.4 A2 L1))

``C2`` and ``A2`` are independent given ``(W, A1, L1)``, so the law is the same whichever is
drawn first. The panel is drawn in the library's layout, where node 2's censoring indicator is
read after its treatment (``O2 = 1 - C2``, ``Y`` missing when ``C2 = 1``), and every
follower's node-2 factor is ``P(C2 = 0, A2 = d2 | W, A1, L1) = c_2 g_2``.

Regimens (:data:`REGIMENS`): static ``s11 = (1, 1)`` and ``s00 = (0, 0)``, and the dynamic
``d = (1(W > 0), L1)``. Estimands: the three means and the contrast ``s11 - s00``
(:data:`ESTIMANDS`).

Every number is exact: an enumeration over ``(A1, L1, C2, A2, Y)`` at each node of a
Gauss-Legendre rule in ``W``, split at the dynamic regimen's jump ``W = 0``. The efficient
influence curve ``phi_0`` is evaluated on drawn rows from the same parts
(:func:`phi`), and :func:`efficient_variances` computes ``E[phi_0^2]`` twice: by enumeration
of ``phi_0`` over the support, and from the closed sum of its three martingale terms.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Final

import numpy as np
import pandas as pd
from scipy.special import expit

#: The jump of the dynamic regimen's first rule.
JUMP: Final[float] = 0.0
#: Gauss-Legendre nodes on each side of :data:`JUMP`.
POINTS: Final[int] = 64

#: The regimens, by label: each node's rule as a function of ``(W, L1)``.
RULES: Final[dict[str, tuple[Callable[[np.ndarray], np.ndarray], Callable[..., np.ndarray]]]] = {
    "s11": (lambda w: np.ones_like(w), lambda w, l1: np.ones_like(l1)),
    "s00": (lambda w: np.zeros_like(w), lambda w, l1: np.zeros_like(l1)),
    "d": (lambda w: (w > JUMP).astype(float), lambda w, l1: np.asarray(l1, dtype=float)),
}
REGIMENS: Final[tuple[str, ...]] = tuple(RULES)
#: The contrast's regimens, treated first.
CONTRAST: Final[tuple[str, str]] = ("s11", "s00")
#: The estimand names: each regimen's mean and the contrast.
ESTIMANDS: Final[tuple[str, ...]] = (*REGIMENS, "contrast")


def g1(w: np.ndarray) -> np.ndarray:
    """``P(A1 = 1 | W)``."""
    return np.asarray(expit(0.2 + 0.8 * w))


def l1_prob(a1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``P(L1 = 1 | A1, W)``."""
    return np.asarray(expit(-0.3 + 2.5 * a1 + 1.5 * w))


def c2_prob(l1: np.ndarray, a1: np.ndarray) -> np.ndarray:
    """``P(C2 = 1 | L1, A1)``: censoring."""
    return np.asarray(expit(-2.2 + 0.4 * l1 - 0.3 * a1))


def g2(l1: np.ndarray, a1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``P(A2 = 1 | L1, A1, W)``."""
    return np.asarray(expit(-0.2 + 0.9 * l1 + 0.5 * a1 - 0.4 * w))


def q2(w: np.ndarray, a1: np.ndarray, l1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """``E[Y | W, A1, L1, C2 = 0, A2]``."""
    return np.asarray(expit(-1.5 + 0.6 * a1 + 0.8 * a2 + 4.0 * l1 + 2.0 * w - 0.4 * a2 * l1))


def bern(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The Bernoulli mass of ``x`` at success probability ``p``."""
    return np.where(np.asarray(x) == 1, p, 1.0 - p)


def draw(n: int, seed: int) -> pd.DataFrame:
    """``n`` units of law RL as a wide panel: ``W, A1, L1, A2, O1, O2, Y``."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1.0, 1.0, n)
    a1 = rng.binomial(1, g1(w)).astype(float)
    l1 = rng.binomial(1, l1_prob(a1, w)).astype(float)
    c2 = rng.binomial(1, c2_prob(l1, a1)).astype(float)
    a2 = rng.binomial(1, g2(l1, a1, w)).astype(float)
    y = rng.binomial(1, q2(w, a1, l1, a2)).astype(float)
    y[c2 == 1.0] = np.nan
    return pd.DataFrame(
        {"W": w, "A1": a1, "L1": l1, "A2": a2, "O1": np.ones(n), "O2": 1.0 - c2, "Y": y}
    )


# ------------------------------------------------------------------------ the regimen parts


def follow2(regimen: str, w: np.ndarray, l1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """``1(A2 = d2(W, L1))``."""
    return (np.asarray(a2) == RULES[regimen][1](w, l1)).astype(float)


def g2_followed(regimen: str, w: np.ndarray, a1: np.ndarray, l1: np.ndarray) -> np.ndarray:
    """``P(A2 = d2 | W, A1, L1)``."""
    return np.asarray(bern(g2(l1, a1, w), RULES[regimen][1](w, l1)))


def q2_regimen(regimen: str, w: np.ndarray, a1: np.ndarray, l1: np.ndarray) -> np.ndarray:
    """``Q_2^d(W, A1, L1) = Q_2(W, A1, L1, d2(W, L1))``, the node-1 pseudo-outcome."""
    return q2(w, a1, l1, RULES[regimen][1](w, l1))


def q1(regimen: str, w: np.ndarray, a1: np.ndarray) -> np.ndarray:
    """``Q_1^d(W, A1) = E[Q_2^d(W, A1, L1) | W, A1]``."""
    p = l1_prob(a1, w)
    return np.asarray(
        p * q2_regimen(regimen, w, a1, np.ones_like(w))
        + (1.0 - p) * q2_regimen(regimen, w, a1, np.zeros_like(w))
    )


def g1_followed(regimen: str, w: np.ndarray) -> np.ndarray:
    """``P(A1 = d1(W) | W)``."""
    return np.asarray(bern(g1(w), RULES[regimen][0](w)))


def alpha1(regimen: str, w: np.ndarray) -> np.ndarray:
    """Node 1's stage representer on its cell, ``1 / g_1(d_1 | W)``."""
    return 1.0 / g1_followed(regimen, w)


def alpha2(regimen: str, w: np.ndarray, a1: np.ndarray, l1: np.ndarray) -> np.ndarray:
    """Node 2's stage representer on its cell, ``1 / (c_2 g_2(d_2 | H_2))``."""
    return 1.0 / ((1.0 - c2_prob(l1, a1)) * g2_followed(regimen, w, a1, l1))


# ------------------------------------------------------------------------------ quadrature


@dataclass(frozen=True)
class Grid:
    """The quadrature of ``W`` and the enumeration of the discrete coordinates.

    Parameters
    ----------
    w : ndarray
        The ``W`` node of each support point.
    a1, l1, c2, a2, y : ndarray
        The discrete coordinates (``y`` is 0 on a censored point, where it is not drawn).
    mass : ndarray
        Each support point's probability: the ``W`` weight times the discrete masses.
    """

    w: np.ndarray
    a1: np.ndarray
    l1: np.ndarray
    c2: np.ndarray
    a2: np.ndarray
    y: np.ndarray
    mass: np.ndarray


def w_nodes(points: int = POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes of ``U(-1, 1)``, split at :data:`JUMP`; weights sum to 1."""
    x, v = np.polynomial.legendre.leggauss(points)
    left, right = (-1.0, JUMP), (JUMP, 1.0)
    nodes = [(b - a) / 2.0 * x + (a + b) / 2.0 for a, b in (left, right)]
    weights = [(b - a) / 2.0 * v / 2.0 for a, b in (left, right)]
    return np.concatenate(nodes), np.concatenate(weights)


@cache
def grid(points: int = POINTS) -> Grid:
    """Every support point ``(W node, A1, L1, C2, A2, Y)`` with its probability."""
    w, v = w_nodes(points)
    combos = np.array(
        [
            (a1, l1, c2, a2, y)
            for a1 in (0, 1)
            for l1 in (0, 1)
            for c2 in (0, 1)
            for a2 in (0, 1)
            for y in ((0, 1) if c2 == 0 else (0,))
        ],
        dtype=float,
    )
    ww = np.repeat(w, len(combos))
    vv = np.repeat(v, len(combos))
    a1, l1, c2, a2, y = (np.tile(combos[:, k], len(w)) for k in range(5))
    mass = (
        vv
        * bern(g1(ww), a1)
        * bern(l1_prob(a1, ww), l1)
        * bern(c2_prob(l1, a1), c2)
        * bern(g2(l1, a1, ww), a2)
        * np.where(c2 == 0, bern(q2(ww, a1, l1, a2), y), 1.0)
    )
    return Grid(ww, a1, l1, c2, a2, y, mass)


@cache
def truths(points: int = POINTS) -> dict[str, float]:
    """Each regimen's mean ``E[Q_1^d(W, d_1(W))]`` and the contrast, by quadrature."""
    w, v = w_nodes(points)
    out = {r: float(np.sum(v * q1(r, w, RULES[r][0](w)))) for r in REGIMENS}
    out["contrast"] = out[CONTRAST[0]] - out[CONTRAST[1]]
    return out


@cache
def ipw_truths(points: int = POINTS) -> dict[str, float]:
    """The same truths by the weighting identity ``E[alpha_1 alpha_2 1(C2 = 0) Y]``."""
    g = grid(points)
    out = {}
    for r in REGIMENS:
        weight = (
            (g.a1 == RULES[r][0](g.w))
            * (g.c2 == 0)
            * follow2(r, g.w, g.l1, g.a2)
            * alpha1(r, g.w)
            * alpha2(r, g.w, g.a1, g.l1)
        )
        out[r] = float(np.sum(g.mass * weight * g.y))
    out["contrast"] = out[CONTRAST[0]] - out[CONTRAST[1]]
    return out


# ---------------------------------------------------------------- the efficient influence curve


def _phi_regimen(
    regimen: str,
    w: np.ndarray,
    a1: np.ndarray,
    l1: np.ndarray,
    observed: np.ndarray,
    a2: np.ndarray,
    y: np.ndarray,
    truth: float,
    *,
    drop_residual: bool = False,
    drop_node1: bool = False,
) -> np.ndarray:
    """``phi_0`` of one regimen mean on given coordinates (``y`` read only where observed).

    ``drop_residual`` removes the outcome residual term and ``drop_node1`` node 1's term
    ``alpha_1 (Q_2^d - Q_1^d)``: the mutations the design test reads.
    """
    d1 = RULES[regimen][0](w)
    followed1 = (a1 == d1).astype(float)
    node1 = q1(regimen, w, d1) - truth
    q1_observed = q1(regimen, w, a1)
    node2 = followed1 * alpha1(regimen, w) * (q2_regimen(regimen, w, a1, l1) - q1_observed)
    if drop_node1:
        node2 = 0.0 * node2
    if drop_residual:
        return np.asarray(node1 + node2)
    followed2 = followed1 * observed * follow2(regimen, w, l1, a2)
    residual = np.where(followed2 > 0, np.nan_to_num(y) - q2(w, a1, l1, a2), 0.0)
    node3 = followed2 * alpha1(regimen, w) * alpha2(regimen, w, a1, l1) * residual
    return np.asarray(node1 + node2 + node3)


def _phi(
    estimand: str,
    columns: Mapping[str, np.ndarray],
    truth_of: Mapping[str, float],
    *,
    drop_residual: bool = False,
    drop_node1: bool = False,
) -> np.ndarray:
    args = (columns["W"], columns["A1"], columns["L1"], columns["O2"], columns["A2"], columns["Y"])

    def one(regimen: str) -> np.ndarray:
        return _phi_regimen(
            regimen,
            *args,
            truth_of[regimen],
            drop_residual=drop_residual,
            drop_node1=drop_node1,
        )

    if estimand == "contrast":
        return one(CONTRAST[0]) - one(CONTRAST[1])
    return one(estimand)


def phi(frame: pd.DataFrame, estimand: str, *, drop_residual: bool = False) -> np.ndarray:
    """``phi_0`` of ``estimand`` on the drawn rows of ``frame``.

    ``drop_residual`` removes the outcome residual term, the mutation the pooled
    ``oracle_condition`` check must catch.
    """
    columns = {name: frame[name].to_numpy(dtype=float) for name in ("W", "A1", "L1", "A2", "O2")}
    columns["Y"] = frame["Y"].to_numpy(dtype=float)
    return _phi(estimand, columns, truths(), drop_residual=drop_residual)


@cache
def efficient_variances(points: int = POINTS) -> dict[str, float]:
    """``E[phi_0^2]`` per estimand, by enumeration of ``phi_0`` over the support."""
    g = grid(points)
    columns = {"W": g.w, "A1": g.a1, "L1": g.l1, "A2": g.a2, "O2": 1.0 - g.c2, "Y": g.y}
    t = truths(points)
    return {e: float(np.sum(g.mass * _phi(e, columns, t) ** 2)) for e in ESTIMANDS}


def closed_variance(regimen: str, points: int = POINTS) -> float:
    """``E[phi_0^2]`` of one regimen mean as the sum of its three martingale terms.

    ``E[(Q_1^d - psi)^2] + E[(Q_2^d - Q_1^d)^2 / g_1^d] + E[Q_2 (1 - Q_2) / (g_1 c_2 g_2)]``,
    each over the followers' law: a second route to :func:`efficient_variances`.
    """
    w, v = w_nodes(points)
    d1 = RULES[regimen][0](w)
    psi = truths(points)[regimen]
    first = np.sum(v * (q1(regimen, w, d1) - psi) ** 2)
    second = third = 0.0
    for level in (0.0, 1.0):
        l1 = np.full_like(w, level)
        p_l = bern(l1_prob(d1, w), l1)
        gap = q2_regimen(regimen, w, d1, l1) - q1(regimen, w, d1)
        second += np.sum(v * p_l * gap**2 / g1_followed(regimen, w))
        q = q2_regimen(regimen, w, d1, l1)
        third += np.sum(v * p_l * q * (1.0 - q) * alpha1(regimen, w) * alpha2(regimen, w, d1, l1))
    return float(first + second + third)


@cache
def dropped_node1_ratios(points: int = POINTS) -> dict[str, float]:
    """The SE ratio an estimator would read whose curve lacks node 1's term, at the law.

    ``sqrt(E[phi_0^2 without alpha_1 (Q_2^d - Q_1^d)] / E[phi_0^2])`` per estimand: the
    martingale terms are orthogonal, so it is ``sqrt(1 - share)`` of node 1's share of the
    efficient variance.
    """
    g = grid(points)
    columns = {"W": g.w, "A1": g.a1, "L1": g.l1, "A2": g.a2, "O2": 1.0 - g.c2, "Y": g.y}
    t = truths(points)
    full = efficient_variances(points)
    return {
        e: float(np.sqrt(np.sum(g.mass * _phi(e, columns, t, drop_node1=True) ** 2) / full[e]))
        for e in ESTIMANDS
    }
