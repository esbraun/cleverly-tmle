r"""Two-node laws with declared atoms in the node-2 dose, by quadrature, for ``mtp-tuning-extensions``.

The implementation never enters this module (``tests/unit/test_mtp_tuning_extensions_design.py``
checks its imports).  The laws are law Q of :mod:`tests.law_q_tuned` with the node-2 dose
a mixture: given the history :math:`H_2 = (W, A_1, L_2)` the dose is the declared atom
:math:`a_k` with probability :math:`p_k`, and otherwise follows a continuous part, a normal
truncated to ``[-4, 4]``.  The outcome is :math:`Y \sim \mathrm{Beta}(30 m, 30 (1 - m))` with
:math:`m = \mathrm{expit}(3 (A_2 - s) + 0.5 L_2 + 0.3 A_1 + 0.2 W)`.

======  ===============================================================================
law     definition
======  ===============================================================================
``Q``   law Q itself, no atom: the cross-check against :mod:`tests.law_q_tuned`
``QA``  law Q with one atom at 0 of mass 0.5 (X75 plan 5.1, cells P1, P2 and P4)
``Q2A`` :math:`W \sim U(0, 1)`, atoms at 0 and 1 of masses 0.25 and 0.15, the continuous
        part :math:`N(0.2 + 1.4 W + 0.15 A_1 + 0.1 L_2, 0.7^2)` and :math:`s = 0.5` (cell P3)
======  ===============================================================================

The policy at node ``t`` is ``Shift(delta_t, cap=c_t(h))``: :math:`d_t(a) = a + \delta_t` where
that is at most :math:`c_t(h)`, else :math:`a`.  The cap is the population tuner
:math:`\theta_t(P)`, a dose quantile or a linear quantile regression of :math:`A_2` on ``W``
(the pseudo-true :math:`\beta`, which solves :math:`E[\tilde H (q - 1\{A_2 \le \beta'\tilde
H\})] = 0`), or a declared constant.  The parameter :math:`\Psi = \Phi(\theta(P))` and its
curve

.. math::

    D_\Psi = D_\Phi(\theta_0) + \sum_t \partial_t\Phi(\theta_0)' \mathrm{IF}_t

are written longhand (X75 plan 2.1).  :math:`D_\Phi` is the LMTP curve of Díaz, Williams,
Hoffman and Schenck (2023), Theorem 2, whose node-2 ratio at an atom is the assigned mass over
the observed mass.  At node 2, :math:`\mathrm{IF}_2` is the quantile's
:math:`-(1\{A_2 \le \theta\} - q) / f_c(\theta)` with :math:`f_c` the continuous part's
marginal sub-density (zero when the quantile sits on an atom, case A2), or the regression's
:math:`J^{-1} \tilde H (q - 1\{A_2 \le \beta'\tilde H\})` with
:math:`J = E[\tilde H \tilde H' g_c(\beta'\tilde H \mid H_2)] + \sum_k p_k f_W(w_k)
\tilde H(w_k) \tilde H(w_k)' / \beta_1` at the crossings :math:`\beta'\tilde H(w_k) = a_k`.
:math:`\partial_2\Phi` is the continuous term
:math:`E[W_1 g_c(e_2 \mid H_2) \{m(c_2) - m(e_2)\} \partial c_2/\partial\theta_2]` plus, for
each atom :math:`a_k` that the map moves onto the declared atom :math:`b_k = a_k + \delta_2`,
the surface term :math:`p_k f_W(w^*) E[W_1 \{m(b_k) - m(a_k)\} \mid W = w^*] \tilde H(w^*) /
\beta_1` at :math:`c_2(w^*) = b_k` (zero for a constant cap, condition A4).

A path tilts one factor: :math:`W`, :math:`A_1` and the continuous part of :math:`A_2` by
:math:`\exp(\epsilon \tanh(\cdot))`, :math:`L_2` by :math:`\mathrm{logit}\, p + \epsilon`, and
the atom masses by :math:`p_k e^\epsilon / (P e^\epsilon + 1 - P)` with :math:`P = \sum_k p_k`.
Every integral is Gauss-Legendre quadrature split at the points where its integrand jumps.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

A_RANGE = (-4.0, 4.0)
#: The Beta law's conditional variance is ``m (1 - m) / (30 + 1)``.
BETA_PRECISION = 30.0
_K = 20
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(_K)
_HERMITE = np.polynomial.hermite_e.hermegauss(60)
_Z, _ZW = _HERMITE[0], _HERMITE[1] / np.sum(_HERMITE[1])

__all__ = ["LAWS", "AtomLawQ", "Tilt", "Tuner", "law", "pathwise_derivative", "sample"]


def expit(x: np.ndarray) -> np.ndarray:
    return np.asarray(special.expit(x), dtype=float)


def _gl(lo: float, hi: float, splits: object = ()) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on ``[lo, hi]``, split at the points inside it."""
    inside = sorted(
        {float(x) for x in np.atleast_1d(np.asarray(splits, dtype=float)) if lo < x < hi}
    )
    xs, ws = [], []
    for left, right in itertools.pairwise([lo, *inside, hi]):
        half, mid = 0.5 * (right - left), 0.5 * (right + left)
        xs.append(mid + half * _NODES)
        ws.append(half * _WEIGHTS)
    return np.concatenate(xs), np.concatenate(ws)


def _gl_rows(splits: np.ndarray, pieces: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Per-row Gauss-Legendre on ``A_RANGE`` split at each row's ``splits`` ``(..., S)``.

    Each segment is cut into ``pieces`` equal parts.  Returns ``(..., M)`` nodes and weights; a
    split outside the range gives segments of zero weight.
    """
    lo, hi = A_RANGE
    edges = np.sort(np.clip(np.asarray(splits, dtype=float), lo, hi), axis=-1)
    batch = edges.shape[:-1]
    edges = np.concatenate([np.full((*batch, 1), lo), edges, np.full((*batch, 1), hi)], axis=-1)
    fine = [edges[..., :1]]
    for j in range(edges.shape[-1] - 1):
        left, right = edges[..., j : j + 1], edges[..., j + 1 : j + 2]
        for k in range(1, pieces + 1):
            fine.append(left + (right - left) * k / pieces)
    edges = np.concatenate(fine, axis=-1)
    left, right = edges[..., :-1], edges[..., 1:]
    half, mid = 0.5 * (right - left), 0.5 * (right + left)
    x = mid[..., None] + half[..., None] * _NODES
    w = half[..., None] * _WEIGHTS
    return x.reshape((*batch, -1)), w.reshape((*batch, -1))


@dataclass(frozen=True)
class Tilt:
    """The path coordinates: one exponent per tilted factor."""

    w: float = 0.0
    a1: float = 0.0
    l2: float = 0.0
    a2: float = 0.0
    atom: float = 0.0


@dataclass(frozen=True)
class Tuner:
    """The cap of one node: a dose quantile, a linear quantile regression on ``W``, or a
    declared constant.

    Parameters
    ----------
    q : float
        The level of a quantile or a regression.
    features : tuple of str
        ``("W",)`` for a regression of the dose on ``W``, empty for a quantile.  Node 2 only.
    constant : float or None
        A declared numeric cap, which no tuner fits.
    """

    q: float = 0.5
    features: tuple[str, ...] = ()
    constant: float | None = None


@dataclass(frozen=True)
class AtomLawQ:
    """Law Q with declared atoms at node 2, optionally tilted, and the caps of its plan.

    Parameters
    ----------
    atoms : tuple of tuple of float
        ``(value, mass)`` of each declared atom of the node-2 dose.
    uniform_w : bool
        ``W ~ U(0, 1)`` when ``True``; law Q's normal truncated to ``[-2.5, 2.5]`` otherwise.
    mean2 : tuple of float
        ``(intercept, A1, L2, W)`` coefficients of the continuous part's mean at node 2.
    sd2 : float
        The continuous part's scale at node 2.
    s : float
        The outcome's offset.
    tuners : tuple of Tuner
        The cap of node 1 and of node 2.
    deltas : tuple of float
        The shift of each node.
    tilt : Tilt
        The path coordinates.
    """

    atoms: tuple[tuple[float, float], ...] = ()
    uniform_w: bool = False
    mean2: tuple[float, float, float, float] = (0.0, 0.4, 0.6, 0.3)
    sd2: float = 1.0
    s: float = 0.0
    tuners: tuple[Tuner, Tuner] = (Tuner(), Tuner())
    deltas: tuple[float, float] = (1.0, 1.0)
    tilt: Tilt = field(default_factory=Tilt)

    # ------------------------------------------------------------------ the factors

    @property
    def values(self) -> np.ndarray:
        return np.array([value for value, _ in self.atoms], dtype=float)

    @property
    def w_range(self) -> tuple[float, float]:
        return (0.0, 1.0) if self.uniform_w else (-2.5, 2.5)

    def _w_raw(self, w: np.ndarray) -> np.ndarray:
        base = np.ones_like(w) if self.uniform_w else stats.norm.pdf(w)
        return base * np.exp(self.tilt.w * np.tanh(w))

    @cached_property
    def _w_total(self) -> float:
        x, wt = _gl(*self.w_range, [0.0] if not self.uniform_w else [])
        return float(np.sum(wt * self._w_raw(x)))

    def f_w(self, w: np.ndarray) -> np.ndarray:
        """The density of ``W``."""
        w = np.asarray(w, dtype=float)
        lo, hi = self.w_range
        return np.where((w >= lo) & (w <= hi), self._w_raw(w) / self._w_total, 0.0)

    @cached_property
    def masses(self) -> np.ndarray:
        """The (tilted) atom masses, constant in the history."""
        raw = np.array([mass for _, mass in self.atoms], dtype=float)
        total = float(raw.sum())
        return raw * np.exp(self.tilt.atom) / (total * np.exp(self.tilt.atom) + 1.0 - total)

    @property
    def continuous_mass(self) -> float:
        return 1.0 - float(self.masses.sum())

    @staticmethod
    def _normaliser(mean: np.ndarray, sd: float, eps: float) -> np.ndarray:
        """The mass on ``A_RANGE`` of the normal tilted by ``exp(eps tanh a)``."""
        lo, hi = A_RANGE
        if eps == 0.0:
            return np.asarray(
                stats.norm.cdf(hi, loc=mean, scale=sd) - stats.norm.cdf(lo, loc=mean, scale=sd)
            )
        x, wt = _gl_rows(np.stack([mean - 4 * sd, mean, mean + 4 * sd], axis=-1))
        raw = stats.norm.pdf(x, loc=mean[..., None], scale=sd) * np.exp(eps * np.tanh(x))
        return np.sum(raw * wt, axis=-1)

    @classmethod
    def _tilted_normal(cls, a: np.ndarray, mean: np.ndarray, sd: float, eps: float) -> np.ndarray:
        """The density of the truncated normal tilted by ``exp(eps tanh a)``."""
        a, mean = np.asarray(a, dtype=float), np.asarray(mean, dtype=float)
        lo, hi = A_RANGE
        inside = (a >= lo) & (a <= hi)
        value = stats.norm.pdf(a, loc=mean, scale=sd) * np.exp(eps * np.tanh(a))
        # The normaliser reads the mean alone, before it broadcasts against the doses.
        return np.where(inside, value / cls._normaliser(mean, sd, eps), 0.0)

    @staticmethod
    def _tilted_cdf(t: np.ndarray, mean: np.ndarray, sd: float, eps: float) -> np.ndarray:
        """``P(X <= t)`` under :meth:`_tilted_normal`."""
        t, mean = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(mean, dtype=float))
        if eps == 0.0:
            lo, hi = A_RANGE
            low = stats.norm.cdf(lo, loc=mean, scale=sd)
            top = stats.norm.cdf(hi, loc=mean, scale=sd)
            return np.asarray(
                (stats.norm.cdf(np.clip(t, lo, hi), loc=mean, scale=sd) - low) / (top - low)
            )
        splits = np.stack([mean - 4 * sd, mean, mean + 4 * sd, t], axis=-1)
        x, wt = _gl_rows(splits)
        raw = stats.norm.pdf(x, loc=mean[..., None], scale=sd) * np.exp(eps * np.tanh(x))
        return np.sum(raw * wt * (x <= t[..., None]), axis=-1) / np.sum(raw * wt, axis=-1)

    def mean1(self, w: np.ndarray) -> np.ndarray:
        return 0.5 * np.asarray(w, dtype=float)

    def g1(self, a: np.ndarray, w: np.ndarray) -> np.ndarray:
        return self._tilted_normal(a, self.mean1(w), 1.0, self.tilt.a1)

    def cdf1(self, t: np.ndarray, w: np.ndarray) -> np.ndarray:
        return self._tilted_cdf(t, self.mean1(w), 1.0, self.tilt.a1)

    def p_l2(self, w: np.ndarray, a1: np.ndarray) -> np.ndarray:
        return expit(0.4 * np.asarray(a1) + 0.3 * np.asarray(w) + self.tilt.l2)

    def mean2_of(self, w: np.ndarray, a1: np.ndarray, l2: np.ndarray) -> np.ndarray:
        c, ca, cl, cw = self.mean2
        return c + ca * np.asarray(a1) + cl * np.asarray(l2) + cw * np.asarray(w)

    def g_c(self, a: np.ndarray, w: np.ndarray, a1: np.ndarray, l2: np.ndarray) -> np.ndarray:
        """The continuous part's sub-density at node 2 (it integrates to ``1 - P``)."""
        mean = self.mean2_of(w, a1, l2)
        return self.continuous_mass * self._tilted_normal(a, mean, self.sd2, self.tilt.a2)

    def cdf2(self, t: np.ndarray, w: np.ndarray, a1: np.ndarray, l2: np.ndarray) -> np.ndarray:
        """``P(A_2 <= t | H_2)``, atoms included."""
        t = np.asarray(t, dtype=float)
        mean = self.mean2_of(w, a1, l2)
        out = self.continuous_mass * self._tilted_cdf(t, mean, self.sd2, self.tilt.a2)
        for value, mass in zip(self.values, self.masses, strict=True):
            out = out + mass * (value <= t)
        return np.asarray(out)

    def m(self, w: np.ndarray, a1: np.ndarray, l2: np.ndarray, a2: np.ndarray) -> np.ndarray:
        return expit(3.0 * (np.asarray(a2) - self.s) + 0.5 * l2 + 0.3 * a1 + 0.2 * w)

    # ------------------------------------------------------------------ the maps

    def move(self, node: int, a: np.ndarray, c: np.ndarray) -> np.ndarray:
        moved = np.asarray(a) + self.deltas[node - 1]
        return np.where(moved <= c, moved, a)

    # ------------------------------------------------------------------ grids

    def _w_nodes(self, splits: object = ()) -> tuple[np.ndarray, np.ndarray]:
        extra = [] if self.uniform_w else [0.0]
        x, wt = _gl(*self.w_range, [*extra, *np.atleast_1d(np.asarray(splits, dtype=float))])
        return x, self.f_w(x) * wt

    def _a1_nodes(self, w: np.ndarray, c1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-``w`` nodes of ``A_1``, split at the cap, the last moved dose and the floor."""
        d = self.deltas[0]
        mean = self.mean1(w)
        splits = np.stack([c1 - d, c1, mean, np.full(w.shape, A_RANGE[0] + d)], axis=-1)
        return _gl_rows(splits, pieces=3)

    def _a2_nodes(self, mean: np.ndarray, c2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-history nodes of the continuous ``A_2``, split where its integrands jump."""
        d, sd = self.deltas[1], self.sd2
        splits = np.stack(
            [c2 - d, c2, mean - 4 * sd, mean, mean + 4 * sd, np.full(c2.shape, A_RANGE[0] + d)],
            axis=-1,
        )
        return _gl_rows(splits)

    def _crossings(self, beta: np.ndarray, values: object) -> list[float]:
        """The ``w`` inside the ``W`` range where a regression boundary equals a value."""
        if self.tuners[1].features != ("W",) or beta[1] == 0.0:
            return []
        lo, hi = self.w_range
        out = (np.atleast_1d(np.asarray(values, dtype=float)) - beta[0]) / beta[1]
        return [float(x) for x in out if lo < x < hi]

    def _w_splits(self, theta2: np.ndarray) -> list[float]:
        values = np.concatenate([self.values, self.values + self.deltas[1]])
        return self._crossings(theta2, values)

    # ------------------------------------------------------------------ caps

    def design2(self, w: np.ndarray) -> np.ndarray:
        w = np.asarray(w, dtype=float)
        if self.tuners[1].features == ("W",):
            return np.stack([np.ones_like(w), w], axis=-1)
        return np.ones((*w.shape, 1))

    def cap(self, node: int, w: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        """``c_t``: a function of ``W`` alone at either node."""
        w = np.asarray(w, dtype=float)
        tuner = self.tuners[node - 1]
        if tuner.constant is not None and theta is None:
            return np.full(w.shape, float(tuner.constant))
        value = self.theta[node - 1] if theta is None else np.asarray(theta, dtype=float)
        if node == 2 and tuner.features == ("W",):
            return value[0] + value[1] * w
        return np.full(w.shape, float(value[0]))

    # ------------------------------------------------------------------ tuners

    def _observed_h2(self, w_splits: object = ()) -> tuple[np.ndarray, ...]:
        """``(w, a1, l2, mass)`` of the observed node-2 history, flattened."""
        w, fw = self._w_nodes(w_splits)
        mean = self.mean1(w)
        a1, wa = _gl_rows(np.stack([mean - 4, mean, mean + 4], axis=-1), pieces=2)
        mass = fw[:, None] * self.g1(a1, w[:, None]) * wa
        ww = np.broadcast_to(w[:, None], a1.shape)
        p = self.p_l2(ww, a1)
        return (
            np.concatenate([ww.ravel(), ww.ravel()]),
            np.concatenate([a1.ravel(), a1.ravel()]),
            np.concatenate([np.zeros(a1.size), np.ones(a1.size)]),
            np.concatenate([(mass * (1.0 - p)).ravel(), (mass * p).ravel()]),
        )

    def marginal_cdf(self, node: int, t: float) -> float:
        if node == 1:
            w, fw = self._w_nodes()
            return float(np.sum(fw * self.cdf1(np.full(w.size, t), w)))
        w, a1, l2, mass = self._observed_h2()
        return float(np.sum(mass * self.cdf2(np.full(w.size, t), w, a1, l2)))

    def marginal_density(self, node: int, t: float) -> float:
        """The marginal density at node 1, or the continuous part's sub-density at node 2."""
        if node == 1:
            w, fw = self._w_nodes()
            return float(np.sum(fw * self.g1(np.full(w.size, t), w)))
        w, a1, l2, mass = self._observed_h2()
        return float(np.sum(mass * self.g_c(np.full(w.size, t), w, a1, l2)))

    def _quantile(self, node: int, q: float) -> float:
        if node == 2:
            # The quantile sits on an atom when the level is inside its jump (case A2).
            for value in self.values:
                if self.marginal_cdf(2, value - 1e-12) < q <= self.marginal_cdf(2, value):
                    return float(value)
        return float(
            optimize.brentq(
                lambda t: self.marginal_cdf(node, t) - q, *A_RANGE, xtol=1e-15, rtol=1e-15
            )
        )

    @cached_property
    def theta(self) -> tuple[np.ndarray, np.ndarray]:
        """The population tuner of each node (the declared constant where there is one)."""
        out = []
        for node, tuner in enumerate(self.tuners, start=1):
            if tuner.constant is not None:
                out.append(np.array([float(tuner.constant)]))
            elif tuner.features:
                out.append(self._regression())
            else:
                out.append(np.array([self._quantile(node, tuner.q)]))
        return out[0], out[1]

    def _regression_equation(self, beta: np.ndarray) -> np.ndarray:
        q = self.tuners[1].q
        w, a1, l2, mass = self._observed_h2(self._crossings(beta, self.values))
        index = beta[0] + beta[1] * w
        resid = q - self.cdf2(index, w, a1, l2)
        return np.sum((mass * resid)[:, None] * self.design2(w), axis=0)

    def _regression(self) -> np.ndarray:
        c, _, _, cw = self.mean2
        solved = optimize.root(
            self._regression_equation, np.array([c, cw]), method="hybr", tol=1e-14
        )
        residual = float(np.max(np.abs(self._regression_equation(solved.x))))
        assert residual < 1e-12, (solved.message, residual)
        return np.asarray(solved.x, dtype=float)

    # ------------------------------------------------------------------ the parameter

    def node2_value(
        self,
        w: np.ndarray,
        a1: np.ndarray,
        l2: np.ndarray,
        c2: np.ndarray,
        *,
        atom_only: bool = False,
    ) -> np.ndarray:
        """``E[m(H_2, d_2(A_2)) | H_2]`` at the cap ``c2``, elementwise."""
        w, a1, l2, c2 = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (w, a1, l2, c2)))
        total = np.zeros(w.shape)
        for value, mass in zip(self.values, self.masses, strict=True):
            total = total + mass * self.m(w, a1, l2, self.move(2, np.full(w.shape, value), c2))
        if atom_only:
            return total
        mean = self.mean2_of(w, a1, l2)
        x, wx = self._a2_nodes(mean, c2)
        ew, ea, el = w[..., None], a1[..., None], l2[..., None]
        dens = self.g_c(x, ew, ea, el)
        value = self.m(ew, ea, el, self.move(2, x, c2[..., None]))
        return total + np.sum(dens * value * wx, axis=-1)

    def q1(self, w: np.ndarray, b: np.ndarray, theta2: np.ndarray | None = None) -> np.ndarray:
        """``m_1(b, w) = E[m(H_2, d_2(A_2)) | A_1 = b, W = w]``, elementwise."""
        w, b = np.broadcast_arrays(np.asarray(w, dtype=float), np.asarray(b, dtype=float))
        c2 = self.cap(2, w, theta2)
        p = self.p_l2(w, b)
        return (1.0 - p) * self.node2_value(w, b, np.zeros(w.shape), c2) + p * self.node2_value(
            w, b, np.ones(w.shape), c2
        )

    def psi(self, theta: tuple[np.ndarray, np.ndarray] | None = None) -> float:
        """:math:`\\Phi(P, \\theta)`, the mean under the maps at ``theta`` (default the tuners)."""
        theta1 = None if theta is None else theta[0]
        theta2 = self.theta[1] if theta is None else np.asarray(theta[1], dtype=float)
        w, fw = self._w_nodes(self._w_splits(theta2))
        c1 = self.cap(1, w, theta1)
        a1, wa = self._a1_nodes(w, c1)
        moved = self.move(1, a1, c1[:, None])
        inner = self.g1(a1, w[:, None]) * self.q1(w[:, None], moved, theta2) * wa
        return float(np.sum(fw * inner.sum(axis=1)))

    @cached_property
    def tuned_psi(self) -> float:
        """:math:`\\Psi(P) = \\Phi(P, \\theta(P))`."""
        return self.psi()

    def tilted(self, path: str, eps: float) -> AtomLawQ:
        return replace(self, tilt=Tilt(**{path: eps}))

    # ------------------------------------------------------------------ the curve

    @cached_property
    def on_atom(self) -> bool:
        """Case A2 at node 2: the dose quantile sits on a declared atom."""
        tuner = self.tuners[1]
        if tuner.features or tuner.constant is not None:
            return False
        return bool(np.any(self.values == float(self.theta[1][0])))

    def _intervened_h2(self, w: np.ndarray) -> tuple[np.ndarray, ...]:
        """``(b, l2, mass)`` of the history after node 1's map, per ``w`` row ``(nw, M, 2)``.

        ``mass`` holds the node-1 dose law and the law of ``L_2`` given the moved dose, not
        the ``W`` weight.
        """
        c1 = self.cap(1, w)
        a1, wa = self._a1_nodes(w, c1)
        b = self.move(1, a1, c1[:, None])
        mass1 = self.g1(a1, w[:, None]) * wa
        p = self.p_l2(w[:, None], b)
        bb = np.stack([b, b], axis=-1)
        ll = np.broadcast_to(np.array([0.0, 1.0]), bb.shape)
        mm = np.stack([mass1 * (1.0 - p), mass1 * p], axis=-1)
        return bb, ll, mm

    def derivative(self, node: int, *, atom_term: bool = True) -> np.ndarray:
        """:math:`\\partial\\Phi / \\partial\\theta_t` at the population tuner."""
        if node == 1:
            # Node 1's value reads node 2's map, whose atom moves step where c_2 crosses.
            w, fw = self._w_nodes(self._w_splits(self.theta[1]))
            c1 = self.cap(1, w)
            e1 = c1 - self.deltas[0]
            jump = self.g1(e1, w) * (self.q1(w, c1) - self.q1(w, e1))
            return np.array([float(np.sum(fw * jump))])
        out = self.continuous_derivative()
        if atom_term:
            out = out + self.atom_derivative()
        return out

    def continuous_derivative(self, theta2: np.ndarray | None = None) -> np.ndarray:
        """Term 1 of :math:`\\partial_2\\Phi`: the continuous part's density at the edge."""
        theta2 = self.theta[1] if theta2 is None else theta2
        w, fw = self._w_nodes(self._w_splits(theta2))
        bb, ll, mm = self._intervened_h2(w)
        ww = np.broadcast_to(w[:, None, None], bb.shape)
        c2 = self.cap(2, ww, theta2)
        e2 = c2 - self.deltas[1]
        jump = self.g_c(e2, ww, bb, ll) * (self.m(ww, bb, ll, c2) - self.m(ww, bb, ll, e2))
        weight = fw[:, None, None] * mm * jump
        return np.sum(weight[..., None] * self.design2(ww), axis=(0, 1, 2))

    def atom_derivative(self) -> np.ndarray:
        """Term 2 of :math:`\\partial_2\\Phi`: zero for a constant cap (condition A4)."""
        p = self.design2(np.zeros(1)).shape[-1]
        out = np.zeros(p)
        if self.tuners[1].features != ("W",):
            return out
        beta = self.theta[1]
        declared = set(self.values.tolist())
        for value, mass in zip(self.values, self.masses, strict=True):
            image = value + self.deltas[1]
            if image not in declared:
                continue
            for star in self._crossings(beta, [image]):
                ws = np.array([star])
                bb, ll, mm = self._intervened_h2(ws)
                ww = np.full(bb.shape, star)
                jump = self.m(ww, bb, ll, image) - self.m(ww, bb, ll, value)
                inner = float(np.sum(mm * jump))
                out = out + mass * inner * float(self.f_w(ws)[0]) * self.design2(ws)[0] / beta[1]
        return out

    @cached_property
    def f_c2(self) -> float:
        """The continuous part's marginal sub-density at the node-2 quantile."""
        return self.marginal_density(2, float(self.theta[1][0]))

    @cached_property
    def jacobian(self) -> np.ndarray:
        """:math:`J` of the node-2 regression: the continuous density at the index, plus each
        atom's crossing."""
        beta = self.theta[1]
        w, a1, l2, mass = self._observed_h2(self._crossings(beta, self.values))
        h = self.design2(w)
        dens = self.g_c(beta[0] + beta[1] * w, w, a1, l2)
        out = (h * (mass * dens)[:, None]).T @ h
        for value, p in zip(self.values, self.masses, strict=True):
            for star in self._crossings(beta, [value]):
                hs = self.design2(np.array([star]))[0]
                out = out + p * float(self.f_w(np.array([star]))[0]) * np.outer(hs, hs) / beta[1]
        return np.asarray(out)

    def influence(self, node: int, w: np.ndarray, a: np.ndarray) -> np.ndarray:
        """``(..., p)`` the tuner's influence function at ``(W, A_t)``."""
        tuner = self.tuners[node - 1]
        if tuner.constant is not None:
            return np.zeros((*np.shape(a), 1))
        theta = self.theta[node - 1]
        if node == 1:
            density = self.marginal_density(1, float(theta[0]))
            return (-((a <= theta[0]).astype(float) - tuner.q) / density)[..., None]
        if self.on_atom:
            return np.zeros((*np.shape(a), 1))
        if not tuner.features:
            return (-((a <= theta[0]).astype(float) - tuner.q) / self.f_c2)[..., None]
        index = theta[0] + theta[1] * w
        score = self.design2(w) * (tuner.q - (a <= index).astype(float))[..., None]
        return score @ np.linalg.inv(self.jacobian).T

    def continuity_influence(self, w: np.ndarray, a: np.ndarray) -> np.ndarray:
        """The A1 form at node 2 at a quantile on an atom: the mutation M75-a2."""
        theta = float(self.theta[1][0])
        density = self.marginal_density(2, theta)
        return (-((a <= theta).astype(float) - self.tuners[1].q) / density)[..., None]

    @cached_property
    def points(self) -> dict[str, np.ndarray]:
        """The observed law as weighted points: ``W, A1, L2, A2``, the mass and the atom flag.

        Each array is ``(nw, M1, 2, M2 + K)``, the continuous ``A_2`` nodes then the atoms.
        """
        w, fw = self._w_nodes(self._w_splits(self.theta[1]))
        c1 = self.cap(1, w)
        a1, wa = self._a1_nodes(w, c1)
        mass1 = fw[:, None] * self.g1(a1, w[:, None]) * wa
        p = self.p_l2(w[:, None], a1)
        ww = np.broadcast_to(w[:, None, None], (*a1.shape, 2))
        aa1 = np.broadcast_to(a1[..., None], ww.shape)
        ll = np.broadcast_to(np.array([0.0, 1.0]), ww.shape)
        mass2 = np.stack([mass1 * (1.0 - p), mass1 * p], axis=-1)
        c2 = self.cap(2, ww)
        x, wx = self._a2_nodes(self.mean2_of(ww, aa1, ll), c2)
        dens = self.g_c(x, ww[..., None], aa1[..., None], ll[..., None]) * wx
        k = self.values.size
        a2 = np.concatenate([x, np.broadcast_to(self.values, (*ww.shape, k))], axis=-1)
        amass = np.broadcast_to(self.masses, (*ww.shape, k))
        mass = mass2[..., None] * np.concatenate([dens, amass], axis=-1)
        shape = a2.shape
        flag = np.zeros(shape, dtype=bool)
        flag[..., x.shape[-1] :] = True
        return {
            "W": np.broadcast_to(ww[..., None], shape),
            "A1": np.broadcast_to(aa1[..., None], shape),
            "L2": np.broadcast_to(ll[..., None], shape),
            "A2": a2,
            "mass": mass,
            "atom": flag,
        }

    def ratio1(self, a1: np.ndarray, w: np.ndarray) -> np.ndarray:
        """:math:`r_1`, the node-1 ratio at the observed dose."""
        c1 = self.cap(1, w)
        d = self.deltas[0]
        g = self.g1(a1, w)
        induced = self.g1(a1 - d, w) * (a1 <= c1) + g * (a1 > c1 - d)
        return np.where(g > 0.0, induced / np.where(g > 0.0, g, 1.0), 0.0)

    def ratio2(self, pts: dict[str, np.ndarray]) -> np.ndarray:
        """:math:`r_2` at every point: the continuous ratio, or assigned over observed mass."""
        w, a1, l2, a2 = pts["W"], pts["A1"], pts["L2"], pts["A2"]
        c2 = self.cap(2, w)
        d = self.deltas[1]
        g = self.g_c(a2, w, a1, l2)
        induced = self.g_c(a2 - d, w, a1, l2) * (a2 <= c2) + g * (a2 > c2 - d)
        out = np.where(g > 0.0, induced / np.where(g > 0.0, g, 1.0), 0.0)
        for j, (value, mass) in enumerate(zip(self.values, self.masses, strict=True)):
            assigned = mass * (value + d > c2)
            for k, (other, other_mass) in enumerate(zip(self.values, self.masses, strict=True)):
                if k != j and other + d == value:
                    assigned = assigned + other_mass * (value <= c2)
            on = pts["atom"] & (a2 == value)
            out = np.where(on, assigned / mass, out)
        return np.asarray(out)

    @cached_property
    def _pieces(self) -> dict[str, np.ndarray]:
        """The parts of :math:`D_\\Psi` at every point (the ``Y`` residual as its variance)."""
        pts = self.points
        w, a1, l2, a2 = pts["W"], pts["A1"], pts["L2"], pts["A2"]
        c1 = self.cap(1, w)
        c2 = self.cap(2, w)
        q_obs = self.q1(w[..., 0], a1[..., 0])[..., None]
        q_moved = self.q1(w[..., 0], self.move(1, a1[..., 0], c1[..., 0]))[..., None]
        r1 = self.ratio1(a1[..., 0], w[..., 0])[..., None]
        r2 = self.ratio2(pts)
        mean = self.m(w, a1, l2, a2)
        value = self.m(w, a1, l2, self.move(2, a2, c2))
        plug = np.broadcast_to(q_moved - self.tuned_psi, a2.shape) + r1 * (value - q_obs)
        noise = (r1 * r2) ** 2 * mean * (1.0 - mean) / (BETA_PRECISION + 1.0)
        tune1 = self.influence(1, w, a1) @ self.derivative(1)
        influence2 = self.influence(2, w, a2)
        return {
            "plug": plug,
            "noise": noise,
            "tune1": tune1,
            "tune2_continuous": influence2 @ self.continuous_derivative(),
            "tune2_atom": influence2 @ self.atom_derivative(),
            "mass": pts["mass"],
        }

    def curve(
        self, *, tune1: float = 1.0, tune2: float = 1.0, atom: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(mass, pre, noise)``: the curve before its ``Y`` residual, with each tuning part
        scaled (``0`` drops it; the default is :math:`D_\\Psi`)."""
        pieces = self._pieces
        pre = (
            pieces["plug"]
            + tune1 * pieces["tune1"]
            + tune2 * (pieces["tune2_continuous"] + atom * pieces["tune2_atom"])
        )
        return pieces["mass"], pre, pieces["noise"]

    def curve_sd(self, *, extra: np.ndarray | None = None, **scales: float) -> float:
        """The SD of a curve (:meth:`curve`'s parts, plus ``extra`` at every point)."""
        mass, pre, noise = self.curve(**scales)
        if extra is not None:
            pre = pre + extra
        mean = float(np.sum(mass * pre))
        return float(np.sqrt(np.sum(mass * (pre**2 + noise)) - mean**2))

    @property
    def efficient_sd(self) -> float:
        """The SD of :math:`D_\\Psi`."""
        return self.curve_sd()

    @property
    def plug_in_sd(self) -> float:
        """The SD of :math:`D_\\Phi(\\theta_0)`, the curve without either tuning term."""
        return self.curve_sd(tune1=0.0, tune2=0.0)

    def score_pairing(self, path: str) -> float:
        """:math:`E[D_\\Psi s]` for the score ``s`` of one path, by quadrature."""
        pts = self.points
        mass, pre, _ = self.curve()
        w, a1, l2, a2 = pts["W"], pts["A1"], pts["L2"], pts["A2"]
        if path == "w":
            score = np.tanh(w) - float(np.sum(mass * np.tanh(w)))
        elif path == "a1":
            given = np.sum(mass * np.tanh(a1), axis=(1, 2, 3), keepdims=True) / np.sum(
                mass, axis=(1, 2, 3), keepdims=True
            )
            score = np.tanh(a1) - given
        elif path == "l2":
            score = l2 - self.p_l2(w, a1)
        elif path == "a2":
            cont = ~pts["atom"]
            weight = mass * cont
            given = np.sum(weight * np.tanh(a2), axis=3, keepdims=True) / np.sum(
                weight, axis=3, keepdims=True
            )
            score = np.where(cont, np.tanh(a2) - given, 0.0)
        elif path == "atom":
            score = pts["atom"].astype(float) - float(self.masses.sum())
        else:
            raise ValueError(f"the paths are 'w', 'a1', 'l2', 'a2' and 'atom'; got {path!r}")
        return float(np.sum(mass * pre * score))

    # ------------------------------------------------------------------ tuner errors

    def tuner_se(self, n: int) -> float:
        """The node-2 dose quantile's standard error at ``n`` rows."""
        q = self.tuners[1].q
        return float(np.sqrt(q * (1.0 - q) / n) / self.f_c2)

    def tuner_covariance(self, n: int) -> np.ndarray:
        """``(p, p)`` the node-2 tuner's sampling covariance at ``n`` rows."""
        pts = self.points
        w, a2, mass = pts["W"], pts["A2"], pts["mass"]
        inf = self.influence(2, w, a2)
        weight = np.broadcast_to(mass, inf.shape[:-1]).reshape(-1)
        flat = inf.reshape(-1, inf.shape[-1])
        return (flat.T * weight) @ flat / n

    def refusal_bound(self, n: int, ceiling: float) -> float:
        """A Gaussian bound on ``P(max_w c_n(w) >= ceiling)`` for a node-2 regression on ``W``.

        The boundary is linear in ``w``, so its largest error over the ``W`` range sits at an
        end; the bound adds the two ends' normal tails at the tuner covariance.
        """
        cov = self.tuner_covariance(n)
        out = 0.0
        for end in self.w_range:
            h = self.design2(np.array([end]))[0]
            mean = float(h @ self.theta[1])
            sd = float(np.sqrt(h @ cov @ h))
            out += float(stats.norm.sf((ceiling - mean) / sd))
        return out

    # ------------------------------------------------------------------ kernels

    def silverman_scale(self, values: np.ndarray, *, continuous: bool) -> float:
        """Silverman's scale ``0.9 min(sd, IQR / 1.34)`` of ``values`` over the observed law.

        ``values`` is an array over :attr:`points`; ``continuous`` keeps the rows off the
        atoms, as the package's kernels at a dose with atoms do.
        """
        pts = self.points
        mass = pts["mass"] * (~pts["atom"] if continuous else 1.0)
        v = np.broadcast_to(values, mass.shape).ravel()
        m = mass.ravel() / mass.sum()
        mean = float(np.sum(m * v))
        sd = float(np.sqrt(np.sum(m * (v - mean) ** 2)))
        order = np.argsort(v, kind="stable")
        cumulative = np.cumsum(m[order])
        upper, lower = np.interp([0.75, 0.25], cumulative, v[order])
        return 0.9 * min(sd, float(upper - lower) / 1.34)

    def bandwidths(self, rule: str, n: int) -> dict[str, float]:
        """The bandwidth of each kernel the fit forms at ``n`` rows, with the law's scales.

        ``f1`` and ``dPhi1`` read the node-1 doses (constant cap).  ``f2`` reads the node-2
        doses off the atoms, ``dPhi2`` the gap ``A_2 - c_2`` off the atoms, ``atom2`` the
        boundary ``c_2(H_2)`` and ``J2`` the residual ``A_2 - c_2`` on every row, at
        ``n^(-1/3)``; ``f2_all`` reads every node-2 dose (the mutation M75-a1).
        """
        pts = self.points
        half = 0.5 if rule == "undersmoothed" else 1.0
        rate = n ** (-0.2)
        c2 = self.cap(2, pts["W"])
        out = {
            "f1": half * self.silverman_scale(pts["A1"], continuous=False) * rate,
            "f2": half * self.silverman_scale(pts["A2"], continuous=True) * rate,
            "f2_all": half * self.silverman_scale(pts["A2"], continuous=False) * rate,
            "dPhi2": half * self.silverman_scale(pts["A2"] - c2, continuous=True) * rate,
            "J2": half * self.silverman_scale(pts["A2"] - c2, continuous=False) * n ** (-1 / 3),
        }
        out["dPhi1"] = out["f1"]
        if self.tuners[1].features == ("W",):
            out["atom2"] = half * self.silverman_scale(c2, continuous=False) * rate
        return out

    def smoothed_continuous_density(self, theta: float, h: float) -> float:
        """``E[f_c-hat(theta)]``: the continuous sub-density convolved with ``N(0, h^2)``."""
        return float(
            sum(wt * self.marginal_density(2, theta - h * z) for z, wt in zip(_Z, _ZW, strict=True))
        )

    def smoothed_all_density(self, theta: float, h: float) -> float:
        """``E[f-hat(theta)]`` of a kernel over every node-2 row, atoms included (M75-a1)."""
        atoms = sum(
            mass * float(stats.norm.pdf((theta - value) / h)) / h
            for value, mass in zip(self.values, self.masses, strict=True)
        )
        return self.smoothed_continuous_density(theta, h) + atoms

    def kernel_biases(self, rule: str, n: int) -> dict[str, float]:
        """The relative kernel bias of each kernel quantity of the plan at ``n``, by quadrature.

        A vector or matrix reads its largest error over its largest entry.  The keys are those
        of :meth:`bandwidths` that the plan forms (``f2_all`` is the mutation's and is left out).
        """
        h = self.bandwidths(rule, n)
        out: dict[str, float] = {}

        def relative(estimate: np.ndarray, truth: np.ndarray) -> float:
            return float(np.max(np.abs(estimate - truth)) / np.max(np.abs(truth)))

        theta1 = float(self.theta[0][0])
        smoothed = sum(
            wt * self.marginal_density(1, theta1 - h["f1"] * z)
            for z, wt in zip(_Z, _ZW, strict=True)
        )
        out["f1"] = abs(smoothed / self.marginal_density(1, theta1) - 1.0)
        out["dPhi1"] = relative(self._smoothed_derivative1(h["dPhi1"]), self.derivative(1))
        out["dPhi2"] = relative(
            self._smoothed_continuous_derivative(h["dPhi2"]), self.continuous_derivative()
        )
        tuner = self.tuners[1]
        if tuner.features == ("W",):
            out["atom2"] = relative(
                self._smoothed_atom_derivative(h["atom2"]), self.atom_derivative()
            )
            out["J2"] = relative(self._box_jacobian(h["J2"]), self.jacobian)
        elif not self.on_atom:
            theta2 = float(self.theta[1][0])
            out["f2"] = abs(self.smoothed_continuous_density(theta2, h["f2"]) / self.f_c2 - 1.0)
        return out

    def _smoothed_derivative1(self, h: float) -> np.ndarray:
        w, fw = self._w_nodes(self._w_splits(self.theta[1]))
        c1 = self.cap(1, w)
        e1 = c1 - self.deltas[0]
        g = sum(wt * self.g1(e1 - h * z, w) for z, wt in zip(_Z, _ZW, strict=True))
        return np.array([float(np.sum(fw * g * (self.q1(w, c1) - self.q1(w, e1))))])

    def _smoothed_continuous_derivative(self, h: float) -> np.ndarray:
        theta2 = self.theta[1]
        w, fw = self._w_nodes(self._w_splits(theta2))
        bb, ll, mm = self._intervened_h2(w)
        ww = np.broadcast_to(w[:, None, None], bb.shape)
        c2 = self.cap(2, ww, theta2)
        e2 = c2 - self.deltas[1]
        g = sum(wt * self.g_c(e2 - h * z, ww, bb, ll) for z, wt in zip(_Z, _ZW, strict=True))
        jump = g * (self.m(ww, bb, ll, c2) - self.m(ww, bb, ll, e2))
        weight = fw[:, None, None] * mm * jump
        return np.sum(weight[..., None] * self.design2(ww), axis=(0, 1, 2))

    def _smoothed_atom_derivative(self, h: float) -> np.ndarray:
        """``E`` of the atom term's normal kernel ``K_h(c_2 - b_k) / h`` in the boundary."""
        beta = self.theta[1]
        out = np.zeros(2)
        declared = set(self.values.tolist())
        for value, mass in zip(self.values, self.masses, strict=True):
            image = value + self.deltas[1]
            if image not in declared:
                continue
            # The boundary is b + h z at w = (b + h z - beta0) / beta1.
            for z, wt in zip(_Z, _ZW, strict=True):
                star = (image + h * z - beta[0]) / beta[1]
                ws = np.array([star])
                if self.f_w(ws)[0] == 0.0:
                    continue
                bb, ll, mm = self._intervened_h2(ws)
                xx = np.full(bb.shape, star)
                inner = float(np.sum(mm * (self.m(xx, bb, ll, image) - self.m(xx, bb, ll, value))))
                out = (
                    out + wt * mass * inner * float(self.f_w(ws)[0]) * self.design2(ws)[0] / beta[1]
                )
        return out

    def _box_jacobian(self, h: float) -> np.ndarray:
        """``E`` of Powell's box estimate at bandwidth ``h``, the atoms' rows included."""
        beta = self.theta[1]
        crossings = self._crossings(beta, np.concatenate([self.values - h, self.values + h]))
        w, a1, l2, mass = self._observed_h2(crossings)
        x = self.design2(w)
        index = beta[0] + beta[1] * w
        mean = self.mean2_of(w, a1, l2)
        cont = self.continuous_mass * (
            self._tilted_cdf(index + h, mean, self.sd2, self.tilt.a2)
            - self._tilted_cdf(index - h, mean, self.sd2, self.tilt.a2)
        )
        box = cont + sum(
            p * (np.abs(value - index) <= h)
            for value, p in zip(self.values, self.masses, strict=True)
        )
        return np.asarray((x * (mass * box / (2.0 * h))[:, None]).T @ x)


#: Law Q's outcome offset, the median of its node-2 dose minus 0.5 (:mod:`tests.law_q_tuned`).
LAW_Q_OFFSET = -0.20047173724849743

#: Each law's factors, before its caps: law Q, law QA and law Q2A.
LAWS: dict[str, dict[str, object]] = {
    "Q": {"atoms": (), "s": LAW_Q_OFFSET},
    "QA": {"atoms": ((0.0, 0.5),), "s": LAW_Q_OFFSET},
    "Q2A": {
        "uniform_w": True,
        "atoms": ((0.0, 0.25), (1.0, 0.15)),
        "mean2": (0.2, 0.15, 0.1, 1.4),
        "sd2": 0.7,
        "s": 0.5,
    },
}


def law(name: str, tuners: tuple[Tuner, Tuner] = (Tuner(), Tuner()), **extra: object) -> AtomLawQ:
    """The law ``name`` of :data:`LAWS` under the caps ``tuners``."""
    return AtomLawQ(tuners=tuners, **{**LAWS[name], **extra})  # type: ignore[arg-type]


def pathwise_derivative(base: AtomLawQ, path: str, step: float = 2e-3) -> float:
    """``d/de Psi(P_e)`` at zero by the four-point central difference."""

    def at(eps: float) -> float:
        return base.tilted(path, eps).tuned_psi

    return (8.0 * (at(step) - at(-step)) - (at(2 * step) - at(-2 * step))) / (12.0 * step)


def sample(name: str, n: int, seed: int) -> pd.DataFrame:
    """``n`` draws of the untilted law ``name``: columns ``W, A1, L2, A2, Y``."""
    spec = law(name)
    rng = np.random.default_rng(seed)
    if spec.uniform_w:
        w = rng.uniform(size=n)
    else:
        w = stats.truncnorm.rvs(-2.5, 2.5, size=n, random_state=rng)
    mean1 = spec.mean1(w)
    a1 = stats.truncnorm.rvs(-4.0 - mean1, 4.0 - mean1, loc=mean1, size=n, random_state=rng)
    l2 = (rng.uniform(size=n) < spec.p_l2(w, a1)).astype(float)
    mean2 = spec.mean2_of(w, a1, l2)
    sd = spec.sd2
    a2 = stats.truncnorm.rvs(
        (A_RANGE[0] - mean2) / sd,
        (A_RANGE[1] - mean2) / sd,
        loc=mean2,
        scale=sd,
        size=n,
        random_state=rng,
    )
    if spec.atoms:
        u = rng.uniform(size=n)
        edge = 0.0
        for value, mass in spec.atoms:
            a2 = np.where((u >= edge) & (u < edge + mass), value, a2)
            edge += mass
    m = spec.m(w, a1, l2, a2)
    y = rng.beta(BETA_PRECISION * m, BETA_PRECISION * (1.0 - m))
    return pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": y})
