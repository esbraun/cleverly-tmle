r"""An exact law with an omitted binary confounder, for the learned-rule bound witnesses.

Every report of a learned-rule fit, with its fold rules held fixed, is a linear functional
:math:`\theta(\bar Q) = E\sum_d c(d, W)\bar Q(d, W)` of the outcome regression with a known
weight ``c`` over the values ``d`` of the treatment node.  The node is the arm ``A``, or the
pair ``(A, Z)`` of an arm and a level of an intermediate.  Its Riesz representer is
:math:`\alpha = c(D, W) / p(D \mid W)`, so Theorem 2 of Chernozhukov, Cinelli, Newey, Sharma
and Syrgkanis (2026) gives the long-minus-short difference
:math:`\theta_L - \theta_S = E[\Delta\bar Q\,\Delta\alpha]`.  :class:`ExactLaw` enumerates both
sides, so a witness checks that a setting's weight is the representer of its functional and
that a mutated weight misses the difference.

The helpers at the end compute the combined representer a fit should read from its stored
fold rules and nuisances, row by row, which the witnesses compare with the bound's own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from cleverly.interventions.learned import fold_rules
from cleverly.utils.bounds import g_bounds_for


@dataclass(frozen=True)
class ExactLaw:
    """A discrete law of ``(W, U, D, Y)``: ``W`` in ``m`` levels, binary ``U`` omitted.

    Parameters
    ----------
    p_w : numpy.ndarray
        ``(m,)`` ``P(W = w)``.
    p_u : numpy.ndarray
        ``(m,)`` ``P(U = 1 | W = w)``.
    p_long : numpy.ndarray
        ``(J, m, 2)`` ``p_L(d | w, u)``, summing to one over ``d``.
    q_long : numpy.ndarray
        ``(J, m, 2)`` ``Qbar_L(d, w, u)``.
    """

    p_w: np.ndarray
    p_u: np.ndarray
    p_long: np.ndarray
    q_long: np.ndarray

    def joint(self) -> np.ndarray:
        """``P(W = w, U = u)``, ``(m, 2)``."""
        return self.p_w[:, None] * np.column_stack([1.0 - self.p_u, self.p_u])

    def p_short(self) -> np.ndarray:
        """``p_S(d | w)``, ``(J, m)``."""
        return np.sum(self.joint()[None] * self.p_long, axis=2) / self.p_w[None]

    def q_short(self) -> np.ndarray:
        """``Qbar_S(d, w)``, ``(J, m)``."""
        mass = self.joint()[None] * self.p_long
        return np.sum(mass * self.q_long, axis=2) / np.sum(mass, axis=2)

    def theta_long(self, c: np.ndarray) -> float:
        """``E_L sum_d c(d, W) Qbar_L(d, W, U)``."""
        return float(np.sum(self.joint()[None] * c[:, :, None] * self.q_long))

    def theta_short(self, c: np.ndarray) -> float:
        """``E sum_d c(d, W) Qbar_S(d, W)``."""
        return float(np.sum(self.p_w[None] * c * self.q_short()))

    def product(self, c: np.ndarray) -> float:
        """``E[dQ (alpha_L - alpha_S)]`` for the representer ``c / p`` of each model."""
        mass = self.joint()[None] * self.p_long
        dq = self.q_long - self.q_short()[:, :, None]
        alpha_long = c[:, :, None] / self.p_long
        alpha_short = (c / self.p_short())[:, :, None]
        return float(np.sum(mass * dq * (alpha_long - alpha_short)))

    def nu2_short(self, c: np.ndarray) -> float:
        """``E[alpha_S^2] = E sum_d c(d, W)^2 / p_S(d | W)``."""
        return float(np.sum(self.p_w[None] * c**2 / self.p_short()))


def law(n_nodes: int, n_levels: int = 3, seed: int = 0) -> ExactLaw:
    """A law with ``n_nodes`` treatment values whose long mechanism and regression read ``U``.

    Parameters
    ----------
    n_nodes : int
        ``J``, the values of the treatment node.
    n_levels : int
        ``m``, the levels of ``W``.
    seed : int
        Seed of the draw of the law's tables.

    Returns
    -------
    ExactLaw
        Positivity holds: every ``p_L(d | w, u)`` is at least ``0.25 / J``.
    """
    rng = np.random.default_rng(seed)
    p_w = rng.dirichlet(np.full(n_levels, 4.0))
    p_u = rng.uniform(0.2, 0.8, n_levels)
    raw = rng.dirichlet(np.full(n_nodes, 2.0), size=(n_levels, 2))
    p_long = np.moveaxis(0.75 * raw + 0.25 / n_nodes, -1, 0)
    q_long = rng.uniform(0.05, 0.95, (n_nodes, n_levels, 2))
    return ExactLaw(p_w, p_u, p_long, q_long)


# ----------------------------------------------------------------- the fit's representer


def bounded_mechanism(result: Any, split: int = 0) -> np.ndarray:
    """``g(a | W)`` of one split, ``(n, K)``, under the regime group's bounds."""
    config = result.config
    bounds = g_bounds_for("regime", config.g_bounds, config.g_bounds_conditional)
    return np.asarray(result.repeats[split].nuisance.bounded_propensity(bounds), dtype=float)


def rule_density(result: Any, split: int = 0) -> np.ndarray:
    r""":math:`g^\star(a \mid W_i) = \sum_v \omega_v 1\{a = d_v(W_i)\}`, ``(n, K)``, longhand.

    The fold weights are ``1/V`` under the fold-evaluated report and ``W_v / W`` under the
    stacked report, computed here from the folds and the row weights.
    """
    nuisance = result.repeats[split].nuisance
    rules = fold_rules(nuisance)
    assert rules is not None
    record = result.extra["learned_rule"]
    n_arms = len(nuisance.arms)
    if record.scheme == "stacked":
        weights = np.asarray(result.data.weights, dtype=float)
        masses = np.array([weights[np.asarray(test)].sum() for _, test in nuisance.folds])
        omega = masses / masses.sum()
    else:
        omega = np.full(rules.shape[1], 1.0 / rules.shape[1])
    return np.column_stack([(rules == arm).astype(float) @ omega for arm in range(n_arms)])


def at_observed(values: np.ndarray, result: Any) -> np.ndarray:
    """``values[i, A_i]``, with the arm read as its position in the fit's arms."""
    arms = list(result.repeats[0].nuisance.arms)
    index = np.array([arms.index(float(a)) for a in np.asarray(result.data.treatment)])
    return values[np.arange(values.shape[0]), index]


def doubly_robust_nu2(c: np.ndarray, g: np.ndarray, result: Any, offset: float = 0.0) -> float:
    r"""``P_n[2 m(O, alpha) - alpha^2]`` for the representer ``c / g + offset``.

    ``m(O, alpha) = sum_a c(a) alpha(a) + offset alpha(A)``: ``offset = -1`` reads the
    contrast with the natural course, whose functional subtracts :math:`E[\bar Q(A, W)]`.
    """
    alpha = c / g + offset
    m = np.sum(c * alpha, axis=1) + offset * at_observed(alpha, result)
    observed = at_observed(alpha, result)
    return float(np.average(2.0 * m - observed**2, weights=result.data.weights))
