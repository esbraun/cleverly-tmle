r"""Point laws with declared dose atoms for the X75 tuned-cap witnesses, by quadrature.

The implementation never enters this module (``tests/unit/test_tuned_caps_atoms.py`` checks its
imports).  The law: :math:`W \sim U(0, 1)`; given :math:`W`, the dose :math:`A` is the declared
atom :math:`a_k` with probability :math:`p_k`, and otherwise follows the continuous part
:math:`N(0.35 + 0.8 W, 0.4^2)` truncated to ``[-4, 4]``; :math:`Y \sim \mathrm{Beta}(30 m,
30 (1 - m))` with :math:`m(a, w) = \mathrm{expit}(3 (a - 0.5) + 0.3 w)`.  The policy is
``Shift(1.0, cap=c(w))``: :math:`d(a) = a + 1` where :math:`a + 1 \le c(w)`, else :math:`a`.
The cap is the population tuner :math:`\theta(P)`: a dose quantile, or a linear quantile
regression on ``W`` (the pseudo-true :math:`\beta(P)`, which solves
:math:`E[\tilde H (q - 1\{A \le \beta'\tilde H\})] = 0`).

Law QA declares one atom at 0 of mass 0.25; law Q2A declares atoms at 0 and 1 of mass 0.15
each, where atom 0 moves onto atom 1 wherever :math:`c(w) \ge 1` and atom 1 is held (the
boundary stays below 2).  The parameter :math:`\Psi = \Phi(\theta(P))` and the curve

.. math::

    D_\Psi = r(A, W)\{Y - m(A, W)\} + m(d(A, W), W) - \Psi + \partial\Phi' \mathrm{IF}

are written longhand (X75 plan 2.1).  :math:`\mathrm{IF}` is the quantile's
:math:`-(1\{A \le \theta\} - q) / f_c(\theta)` with :math:`f_c` the continuous part's
sub-density (zero on an atom, case A2), or :math:`J^{-1} \tilde H (q - 1\{A \le
\beta'\tilde H\})` with :math:`J = E[\tilde H \tilde H' g_c(\beta'\tilde H \mid W)] + \sum_k
p_k f_W(w_k) \tilde H(w_k) \tilde H(w_k)' / \beta_1`.  :math:`\partial\Phi` is the continuous
term :math:`E[g_c(e \mid W) \{m(c) - m(e)\} \partial c/\partial\theta]` plus, for each atom
:math:`a_k` moved onto the declared atom :math:`b_k = a_k + 1`, the surface term
:math:`p_k \{m(b_k, w^*) - m(a_k, w^*)\} f_W(w^*) \tilde H(w^*) / \beta_1` at
:math:`c(w^*) = b_k`.  A path tilts one factor: the ``W`` law by
:math:`\exp(\epsilon \tanh w)`, the dose law by :math:`\exp(\epsilon \tanh a)`, or the atom
masses by :math:`\exp(\epsilon)`.  Every integral is Gauss-Legendre quadrature split at the
points where its integrand jumps.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

DELTA = 1.0
A_RANGE = (-4.0, 4.0)
MEAN = (0.35, 0.8)
SD = 0.4
OFFSET = 0.5
_K = 24
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(_K)
#: Law QA and law Q2A: ``(value, mass)`` of each declared atom.
QA = ((0.0, 0.25),)
Q2A = ((0.0, 0.15), (1.0, 0.15))

__all__ = ["A_RANGE", "Q2A", "QA", "AtomLaw", "pathwise_derivative", "sample"]


def expit(x: np.ndarray) -> np.ndarray:
    return special.expit(x)


def _gl(
    lo: float, hi: float, splits: list[float] | np.ndarray = ()
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on ``[lo, hi]``, split at the points inside it."""
    inside = sorted(
        {float(x) for x in np.atleast_1d(np.asarray(splits, dtype=float)) if lo < x < hi}
    )
    edges = [lo, *inside, hi]
    xs, ws = [], []
    for left, right in itertools.pairwise(edges):
        half, mid = 0.5 * (right - left), 0.5 * (right + left)
        xs.append(mid + half * _NODES)
        ws.append(half * _WEIGHTS)
    return np.concatenate(xs), np.concatenate(ws)


def _gl_rows(
    lo: float, splits: np.ndarray, hi: float, pieces: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Per-row Gauss-Legendre on ``[lo, hi]`` split at each row's ``splits`` ``(B, S)``.

    Each segment is cut into ``pieces`` equal parts, so the narrow normal stays resolved.
    Returns ``(B, M)`` nodes and weights; a split outside the range gives a zero segment.
    """
    edges = np.sort(np.clip(np.atleast_2d(splits), lo, hi), axis=1)
    batch = edges.shape[0]
    edges = np.concatenate([np.full((batch, 1), lo), edges, np.full((batch, 1), hi)], axis=1)
    fine = [edges[:, :1]]
    for j in range(edges.shape[1] - 1):
        left, right = edges[:, j : j + 1], edges[:, j + 1 : j + 2]
        for k in range(1, pieces + 1):
            fine.append(left + (right - left) * k / pieces)
    edges = np.concatenate(fine, axis=1)
    left, right = edges[:, :-1], edges[:, 1:]
    half, mid = 0.5 * (right - left), 0.5 * (right + left)
    x = mid[..., None] + half[..., None] * _NODES
    w = half[..., None] * _WEIGHTS
    return x.reshape(batch, -1), w.reshape(batch, -1)


@dataclass(frozen=True)
class AtomLaw:
    """A point law with declared atoms, optionally tilted, and the tuner of its cap.

    Parameters
    ----------
    atoms : tuple of tuple of float
        ``(value, mass)`` of each declared atom: :data:`QA` or :data:`Q2A`.
    q : float
        The tuner's level.
    regression : bool
        ``True`` for a linear quantile regression on ``W``, ``False`` for a dose quantile.
    tilt : tuple of float
        The path coordinates ``(w, a, atom)``.
    """

    atoms: tuple[tuple[float, float], ...] = QA
    q: float = 0.6
    regression: bool = False
    tilt: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mean: tuple[float, float] = MEAN

    # ------------------------------------------------------------ the law

    @property
    def values(self) -> np.ndarray:
        return np.array([value for value, _ in self.atoms], dtype=float)

    @property
    def masses(self) -> np.ndarray:
        return np.array([mass for _, mass in self.atoms], dtype=float)

    def m(self, a: np.ndarray, w: np.ndarray) -> np.ndarray:
        """:math:`m(a, w) = E[Y \\mid A = a, W = w]`."""
        return expit(3.0 * (np.asarray(a) - OFFSET) + 0.3 * np.asarray(w))

    def _continuous(self, a: np.ndarray, w: np.ndarray) -> np.ndarray:
        """The untilted continuous density given ``W``, before its mass ``1 - sum p``."""
        mean = self.mean[0] + self.mean[1] * np.asarray(w)
        lo, hi = (A_RANGE[0] - mean) / SD, (A_RANGE[1] - mean) / SD
        return stats.truncnorm.pdf(a, lo, hi, loc=mean, scale=SD)

    @cached_property
    def _w_norm(self) -> float:
        x, wt = _gl(0.0, 1.0)
        return float(np.sum(wt * np.exp(self.tilt[0] * np.tanh(x))))

    def f_w(self, w: np.ndarray) -> np.ndarray:
        """The (tilted) density of ``W`` on ``[0, 1]``."""
        return np.exp(self.tilt[0] * np.tanh(np.asarray(w))) / self._w_norm

    def _atom_weights(self) -> np.ndarray:
        """The unnormalised (tilted) atom masses."""
        return self.masses * np.exp(self.tilt[1] * np.tanh(self.values) + self.tilt[2])

    def _z(self, w: np.ndarray) -> np.ndarray:
        """The normaliser of the tilted dose law given each ``w``."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        mean = self.mean[0] + self.mean[1] * w
        a, wa = _gl_rows(*A_RANGE[:1], np.stack([mean - 4 * SD, mean + 4 * SD], axis=1), A_RANGE[1])
        cont = np.sum(
            wa * self._continuous(a, w[:, None]) * np.exp(self.tilt[1] * np.tanh(a)), axis=1
        )
        return np.sum(self._atom_weights()) + (1.0 - self.masses.sum()) * cont

    def atom_mass(self, w: np.ndarray) -> np.ndarray:
        """``(B, K)`` the atom masses given each ``w``."""
        return self._atom_weights()[None, :] / self._z(w)[:, None]

    def g_c(self, a: np.ndarray, w: np.ndarray, z: np.ndarray | None = None) -> np.ndarray:
        """The continuous sub-density at ``a`` given ``w`` (rows of ``w`` broadcast)."""
        w = np.asarray(w, dtype=float)
        z = self._z(np.atleast_1d(w).reshape(-1)).reshape(np.shape(w)) if z is None else z
        tilt = np.exp(self.tilt[1] * np.tanh(a))
        return (1.0 - self.masses.sum()) * self._continuous(a, w) * tilt / z

    def cdf(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        """``P(A <= x | W = w)`` for each pair."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        w = np.atleast_1d(np.asarray(w, dtype=float))
        x, w = np.broadcast_arrays(x, w)
        z = self._z(w)
        # The continuous part over [-4, x], in eight equal parts for the narrow normal.
        lo, parts = A_RANGE[0], 8
        segs_x, segs_w = [], []
        for k in range(parts):
            left = lo + (x - lo) * k / parts
            right = lo + (x - lo) * (k + 1) / parts
            segs_x.append(0.5 * (left + right)[:, None] + 0.5 * (right - left)[:, None] * _NODES)
            segs_w.append(0.5 * (right - left)[:, None] * _WEIGHTS)
        nodes, weights = np.concatenate(segs_x, axis=1), np.concatenate(segs_w, axis=1)
        cont = np.sum(weights * self.g_c(nodes, w[:, None], z[:, None]), axis=1)
        atoms = (self.values[None, :] <= x[:, None]) * self.atom_mass(w)
        return cont + atoms.sum(axis=1)

    # ------------------------------------------------------------ the tuner

    def cap(self, w: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        theta = self.theta if theta is None else theta
        w = np.asarray(w, dtype=float)
        if self.regression:
            return theta[0] + theta[1] * w
        return np.full(w.shape, float(theta[0]))

    def design(self, w: np.ndarray) -> np.ndarray:
        w = np.atleast_1d(np.asarray(w, dtype=float))
        if self.regression:
            return np.stack([np.ones_like(w), w], axis=-1)
        return np.ones((*w.shape, 1))

    def _crossings(self, theta: np.ndarray, values: np.ndarray) -> list[float]:
        """The ``w`` in ``(0, 1)`` where the boundary equals one of ``values``."""
        if not self.regression or theta[1] == 0.0:
            return []
        out = (np.asarray(values) - theta[0]) / theta[1]
        return [float(x) for x in out if 0.0 < x < 1.0]

    @cached_property
    def theta(self) -> np.ndarray:
        """The population tuner, solved to ``1e-14``."""
        if not self.regression:
            w, ww = _gl(0.0, 1.0)
            fw = self.f_w(w) * ww

            def gap(x: float) -> float:
                return float(np.sum(fw * self.cdf(np.full(w.size, x), w))) - self.q

            # The quantile sits on an atom when the level is inside its jump (case A2).
            for value in self.values:
                below = gap(value - 1e-12) + self.q
                at = gap(value) + self.q
                if below < self.q <= at:
                    return np.array([value])
            lo, hi = A_RANGE
            return np.array([optimize.brentq(gap, lo, hi, xtol=1e-15, rtol=1e-15)])

        def equation(beta: np.ndarray) -> np.ndarray:
            w, ww = _gl(0.0, 1.0, self._crossings(beta, self.values))
            fw = self.f_w(w) * ww
            index = beta[0] + beta[1] * w
            resid = self.q - self.cdf(index, w)
            return np.sum(fw[:, None] * self.design(w) * resid[:, None], axis=0)

        start = np.array([self.mean[0], self.mean[1]])
        solved = optimize.root(equation, start, method="hybr", tol=1e-14)
        assert float(np.max(np.abs(equation(solved.x)))) < 1e-13, solved.message
        return np.asarray(solved.x, dtype=float)

    # ------------------------------------------------------------ the parameter

    def _w_nodes(self) -> tuple[np.ndarray, np.ndarray]:
        theta = self.theta
        splits = self._crossings(theta, np.concatenate([self.values, self.values + DELTA]))
        w, ww = _gl(0.0, 1.0, splits)
        return w, self.f_w(w) * ww

    def _a_nodes(
        self, w: np.ndarray, extra: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        c = self.cap(w)
        splits = [c - DELTA, c]
        if extra is not None:
            splits.append(extra)
        mean = self.mean[0] + self.mean[1] * w
        splits += [mean - 4 * SD, mean + 4 * SD]
        return _gl_rows(A_RANGE[0], np.stack(splits, axis=1), A_RANGE[1])

    def move(self, a: np.ndarray, c: np.ndarray) -> np.ndarray:
        moved = a + DELTA
        return np.where(moved <= c, moved, a)

    @cached_property
    def psi(self) -> float:
        """:math:`\\Phi(\\theta(P))`."""
        w, fw = self._w_nodes()
        c = self.cap(w)
        a, wa = self._a_nodes(w)
        z = self._z(w)
        cont = np.sum(
            wa * self.g_c(a, w[:, None], z[:, None]) * self.m(self.move(a, c[:, None]), w[:, None]),
            axis=1,
        )
        atoms = np.sum(
            self.atom_mass(w) * self.m(self.move(self.values[None, :], c[:, None]), w[:, None]),
            axis=1,
        )
        return float(np.sum(fw * (cont + atoms)))

    def tilted(self, path: str, eps: float) -> AtomLaw:
        index = {"w": 0, "a": 1, "atom": 2}[path]
        tilt = [0.0, 0.0, 0.0]
        tilt[index] = eps
        return AtomLaw(self.atoms, self.q, self.regression, tuple(tilt), self.mean)  # type: ignore[arg-type]

    # ------------------------------------------------------------ the curve at the untilted law

    @cached_property
    def f_c(self) -> float:
        """The continuous part's marginal sub-density at a dose quantile."""
        w, ww = _gl(0.0, 1.0)
        theta = float(self.theta[0])
        return float(np.sum(self.f_w(w) * ww * self.g_c(np.full(w.size, theta), w)))

    @cached_property
    def on_atom(self) -> bool:
        return not self.regression and bool(np.any(self.values == float(self.theta[0])))

    @cached_property
    def jacobian(self) -> np.ndarray:
        """:math:`J`: the continuous part's density at the index, plus each atom's crossing."""
        beta = self.theta
        w, ww = _gl(0.0, 1.0)
        fw = self.f_w(w) * ww
        h = self.design(w)
        dens = self.g_c(beta[0] + beta[1] * w, w)
        out = (h * (fw * dens)[:, None]).T @ h
        for value in self.values:
            for star in self._crossings(beta, [value]):
                hs = self.design(np.array([star]))[0]
                p = float(self.atom_mass(np.array([star]))[0, list(self.values).index(value)])
                out = out + p * float(self.f_w(np.array([star]))[0]) * np.outer(hs, hs) / beta[1]
        return out

    def influence(self, a: np.ndarray, w: np.ndarray) -> np.ndarray:
        """``(..., p)`` the tuner's influence function at ``(a, w)``."""
        if self.on_atom:
            return np.zeros((*np.shape(a), 1))
        if not self.regression:
            theta = float(self.theta[0])
            return (-((a <= theta).astype(float) - self.q) / self.f_c)[..., None]
        beta = self.theta
        index = beta[0] + beta[1] * w
        score = self.design(w) * (self.q - (a <= index).astype(float))[..., None]
        return score @ np.linalg.inv(self.jacobian).T

    def derivative(self, atom_term: bool = True) -> np.ndarray:
        """:math:`\\partial\\Phi/\\partial\\theta`: the continuous term plus the atom terms."""
        w, fw = self._w_nodes()
        c = self.cap(w)
        e = c - DELTA
        cont = self.g_c(e, w) * (self.m(c, w) - self.m(e, w))
        out = np.sum((fw * cont)[:, None] * self.design(w), axis=0)
        if atom_term:
            out = out + self.atom_derivative()
        return out

    def atom_derivative(self) -> np.ndarray:
        """The atom terms alone (term 2 of X75 plan 2.1): zero for a constant boundary."""
        p = 2 if self.regression else 1
        out = np.zeros(p)
        if not self.regression:
            return out
        beta = self.theta
        declared = set(self.values.tolist())
        for k, value in enumerate(self.values):
            image = value + DELTA
            if image not in declared:
                continue
            for star in self._crossings(beta, [image]):
                ws = np.array([star])
                mass = float(self.atom_mass(ws)[0, k])
                jump = float(self.m(image, star) - self.m(value, star))
                out = out + mass * jump * float(self.f_w(ws)[0]) * self.design(ws)[0] / beta[1]
        return out

    def _points(self, extra_a: bool = False) -> tuple[np.ndarray, ...]:
        """``(w, a, mass)`` of the observed law: continuous nodes and atoms, per ``w`` node."""
        w, fw = self._w_nodes()
        c = self.cap(w)
        index = c if self.regression else np.full(w.size, float(self.theta[0]))
        a, wa = self._a_nodes(w, index)
        z = self._z(w)
        mass = fw[:, None] * wa * self.g_c(a, w[:, None], z[:, None])
        atoms = np.broadcast_to(self.values[None, :], (w.size, self.values.size))
        amass = fw[:, None] * self.atom_mass(w)
        aa = np.concatenate([a, atoms], axis=1)
        mm = np.concatenate([mass, amass], axis=1)
        ww = np.broadcast_to(w[:, None], aa.shape)
        return ww, aa, mm, c

    def curve(self, *, tuning: bool = True, atom_term: bool = True) -> tuple[np.ndarray, ...]:
        """``(w, a, mass, plug, tune)`` on the observed law, the parts of :math:`D_\\Psi`."""
        ww, aa, mm, c = self._points()
        plug = self.m(self.move(aa, c[:, None]), ww) - self.psi
        tune = np.zeros_like(plug)
        if tuning:
            tune = self.influence(aa, ww) @ self.derivative(atom_term)
        return ww, aa, mm, plug, tune

    def score_pairing(self, path: str, *, tuning: bool = True, atom_term: bool = True) -> float:
        """:math:`E[D_\\Psi s]` for the score of path ``"w"``, ``"a"`` or ``"atom"``."""
        ww, aa, mm, plug, tune = self.curve(tuning=tuning, atom_term=atom_term)
        term = plug + tune
        w = ww[:, 0]
        if path == "w":
            fw = mm.sum(axis=1)
            score = np.tanh(ww) - float(np.sum(fw * np.tanh(w)))
        elif path == "a":
            given = np.sum(mm * np.tanh(aa), axis=1) / mm.sum(axis=1)
            score = np.tanh(aa) - given[:, None]
        elif path == "atom":
            is_atom = np.isin(aa, self.values).astype(float)
            given = np.sum(mm * is_atom, axis=1) / mm.sum(axis=1)
            score = is_atom - given[:, None]
        else:
            raise ValueError(f"the paths are 'w', 'a' and 'atom'; got {path!r}")
        return float(np.sum(mm * term * score))

    def ratio(self, aa: np.ndarray, ww: np.ndarray, c: np.ndarray) -> np.ndarray:
        """The density ratio of the assigned law, continuous doses and atoms."""
        z = self._z(ww[:, 0])[:, None]
        g = self.g_c(aa, ww, z)
        gpre = self.g_c(aa - DELTA, ww, z)
        induced = gpre * (aa <= c[:, None]) + g * (aa > c[:, None] - DELTA)
        out = np.where(g > 0.0, induced / np.where(g > 0.0, g, 1.0), 0.0)
        masses = self.atom_mass(ww[:, 0])
        for j, value in enumerate(self.values):
            assigned = masses[:, j] * (value + DELTA > c)
            for k, other in enumerate(self.values):
                if other + DELTA == value:
                    assigned = assigned + masses[:, k] * (value <= c)
            on = aa == value
            out = np.where(on, (assigned / masses[:, j])[:, None], out)
        return out

    def spreads(self) -> tuple[float, float, float]:
        """The SDs of the tuning term, of its atom part, and of :math:`D_\\Phi`."""
        ww, aa, mm, c = self._points()
        plug = self.m(self.move(aa, c[:, None]), ww) - self.psi
        influence = self.influence(aa, ww)
        tune = influence @ self.derivative()
        atom = influence @ self.atom_derivative()
        mean = self.m(aa, ww)
        noise = self.ratio(aa, ww, c) ** 2 * mean * (1.0 - mean) / 31.0
        return (
            float(np.sqrt(np.sum(mm * tune**2))),
            float(np.sqrt(np.sum(mm * atom**2))),
            float(np.sqrt(np.sum(mm * (plug**2 + noise)))),
        )

    def tuner_se(self, n: int) -> float:
        """The dose quantile's standard error at ``n`` rows."""
        return float(np.sqrt(self.q * (1.0 - self.q) / n) / self.f_c)


def pathwise_derivative(law: AtomLaw, path: str, step: float = 2e-3) -> float:
    """``d/de Psi(P_e)`` at zero by the four-point central difference."""

    def at(eps: float) -> float:
        return law.tilted(path, eps).psi

    return (8.0 * (at(step) - at(-step)) - (at(2 * step) - at(-2 * step))) / (12.0 * step)


def sample(
    n: int,
    seed: int,
    atoms: tuple[tuple[float, float], ...] = QA,
    mean: tuple[float, float] = MEAN,
) -> pd.DataFrame:
    """``n`` draws of the untilted law: columns ``W``, ``A`` and ``Y``."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(size=n)
    centre = mean[0] + mean[1] * w
    a = stats.truncnorm.rvs(
        (A_RANGE[0] - centre) / SD,
        (A_RANGE[1] - centre) / SD,
        loc=centre,
        scale=SD,
        size=n,
        random_state=rng,
    )
    u = rng.uniform(size=n)
    edge = 0.0
    for value, mass in atoms:
        a = np.where((u >= edge) & (u < edge + mass), value, a)
        edge += mass
    m = expit(3.0 * (a - OFFSET) + 0.3 * w)
    y = rng.beta(30.0 * m, 30.0 * (1.0 - m))
    return pd.DataFrame({"W": w, "A": a, "Y": y})
