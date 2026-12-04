r"""The laws, quadrature and exact truths of the freeze-1 Riesz studies (R1 plan, 5.1-5.5).

Five laws, each with a sampler from an explicit seed and its exact truths:

``NA`` (``riesz-point``, and ``riesz-direct``'s DL-na)
    :math:`W_1, W_2 \sim U(-1, 1)`, :math:`W_3 \sim \mathrm{Bern}(0.5)`, :math:`s = 2 W_3 - 1`,
    :math:`g(W) = \mathrm{expit}(0.2 + 0.5 W_1 - 0.4 W_2 + 1.6 W_1 W_2 s)` and
    :math:`Y \sim \mathrm{Bern}(\mathrm{expit}(-0.3 + 0.7 A + 0.5 W_1 + 0.4 W_2 + 1.4 W_1 W_2 s
    - 0.8 A W_1 W_2 s))`.
``DL`` (DL-point; DL-mar adds :math:`C`)
    :math:`g = \mathrm{expit}(0.3 + 0.9 W_1 - 0.7 W_2 + 0.8 W_1 W_2 + 0.3 W_3 + 0.6
    \sin(\pi W_1))` and :math:`Y \sim \mathrm{Bern}(\mathrm{expit}(-0.4 + 0.8 A + 0.7 W_1 +
    0.9 W_2^2 - 0.7 A W_2 + 0.4 W_3 + 0.6 W_1 W_2 + 1.6 \max(0, W_1 - 0.2)))`. The kink at
    :math:`W_1 = 0.2` lies outside ``FLEX``'s span at every finite knot count. DL-mar observes
    the outcome when :math:`C = 1`, :math:`C \sim \mathrm{Bern}(\mathrm{expit}(1.2 - 0.6 A +
    0.5 W_2))`.
``WO`` (``riesz-weak-overlap``, law PL with an overlap scale ``s``)
    :math:`g = \mathrm{expit}(s (0.3 + 0.9 W_1 - 0.7 W_2 + 0.8 W_1 W_2 + 0.3 W_3))` and
    :math:`Y \sim \mathrm{Bern}(\mathrm{expit}(-0.4 + 0.8 A + 0.7 W_1 + 0.9 W_2^2 - 0.7 A W_2 +
    0.4 W_3))`, with ``s`` in 1, 1.8 and 2.6.
``MTP`` (DL-mtp)
    :math:`W_1 \sim U(-1, 1)`, :math:`W_3 \sim \mathrm{Bern}(0.5)`, :math:`A \mid W` on
    :math:`[0, 1]` with density :math:`1 + \theta(w)(a - 1/2)`,
    :math:`\theta(w) = 1.2 \tanh(0.9 W_1 + 0.6 W_3 - 0.3)`, sampled by its closed-form inverse
    CDF, and :math:`Y = 1 + A + W_1 - 0.5 W_1^2 + 0.6 A W_1 + 0.4 W_3 + N(0, 1)`. Two policies:
    ``smooth``, :math:`d(a) = a + 0.5 a (1 - a)`, and ``cap``, ``Shift(0.2, cap=1.0)``, which
    keeps a dose whose shift would pass 1.

**Quadrature.** Every truth is finite enumeration over the binary coordinates times
Gauss-Legendre quadrature in each continuous one. A coordinate in which an integrand has a kink
or a jump is split there into panels: ``W1`` at 0.2 on DL, and the dose at 0.2 and 0.8 on MTP,
where the capped policy's map jumps at 0.8 and its density ratio at 0.2 and 0.8. The plan names
only the DL split; the MTP split is the same rule applied to the capped policy. :func:`nodes`
takes ``points`` per unsplit coordinate and ``points // 2`` per panel of a split one (64, or 32
per panel), or, on the dense route, ``points`` per panel (400 per panel). The design tests
compare the two routes to 1e-5.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import expit

#: The overlap scales of ``riesz-weak-overlap``: moderate, weak and severe.
OVERLAP_SCALES: Final[dict[str, float]] = {"moderate": 1.0, "weak": 1.8, "severe": 2.6}

#: The kink of the DL outcome, on ``W1``.
KINK: Final[float] = 0.2
#: The jumps of the capped policy on the dose: its ratio at 0.2 and 0.8, its map at 0.8.
DOSE_SPLITS: Final[tuple[float, ...]] = (0.2, 0.8)
#: The shift of the capped policy and its cap.
CAP_SHIFT: Final[float] = 0.2
CAP: Final[float] = 1.0

#: The quadrature routes of the design tests: 64 nodes per coordinate (32 per panel when split)
#: and 400 per panel.
COARSE: Final[int] = 64
DENSE: Final[int] = 400


def nodes(
    lower: float, upper: float, points: int, splits: tuple[float, ...] = (), *, dense: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on ``[lower, upper]``, split at ``splits``.

    Parameters
    ----------
    lower, upper : float
        The interval.
    points : int
        Nodes of an unsplit coordinate.
    splits : tuple of float
        Interior points where an integrand has a kink or a jump.
    dense : bool
        ``True`` puts ``points`` nodes in every panel; ``False`` puts ``points // 2`` in each
        panel of a split coordinate.

    Returns
    -------
    tuple of ndarray
        The nodes and the weights of Lebesgue measure on the interval.
    """
    edges = (lower, *splits, upper)
    per_panel = points if (dense or not splits) else points // 2
    x, w = leggauss(per_panel)
    out_x, out_w = [], []
    for a, b in pairwise(edges):
        out_x.append((x + 1.0) / 2.0 * (b - a) + a)
        out_w.append(w * (b - a) / 2.0)
    return np.concatenate(out_x), np.concatenate(out_w)


# ---------------------------------------------------------------------------- binary-arm laws


@dataclass(frozen=True)
class ArmLaw:
    """A binary-treatment law on ``(W1, W2, W3)`` with a binary outcome.

    Parameters
    ----------
    name : str
        ``"NA"``, ``"DL"`` or ``"WO"``.
    mar : bool
        Whether the outcome is observed only when ``C = 1`` (DL-mar).
    scale : float
        The overlap scale ``s`` of ``WO``; 1 elsewhere.
    """

    name: str
    mar: bool = False
    scale: float = 1.0

    @property
    def splits(self) -> tuple[float, ...]:
        """The ``W1`` split points of the law's integrands."""
        return (KINK,) if self.name == "DL" else ()

    def g_logit(self, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> np.ndarray:
        """The logit of ``P(A = 1 | W)``."""
        if self.name == "NA":
            s = 2.0 * w3 - 1.0
            return 0.2 + 0.5 * w1 - 0.4 * w2 + 1.6 * w1 * w2 * s
        if self.name == "DL":
            return 0.3 + 0.9 * w1 - 0.7 * w2 + 0.8 * w1 * w2 + 0.3 * w3 + 0.6 * np.sin(np.pi * w1)
        if self.name == "WO":
            return self.scale * (0.3 + 0.9 * w1 - 0.7 * w2 + 0.8 * w1 * w2 + 0.3 * w3)
        raise KeyError(self.name)

    def g(self, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> np.ndarray:
        """``P(A = 1 | W)``."""
        return expit(self.g_logit(w1, w2, w3))

    def q_logit(
        self, a: float | np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray
    ) -> np.ndarray:
        """The logit of ``P(Y = 1 | A = a, W)``."""
        if self.name == "NA":
            s = 2.0 * w3 - 1.0
            return -0.3 + 0.7 * a + 0.5 * w1 + 0.4 * w2 + 1.4 * w1 * w2 * s - 0.8 * a * w1 * w2 * s
        base = -0.4 + 0.8 * a + 0.7 * w1 + 0.9 * w2**2 - 0.7 * a * w2 + 0.4 * w3
        if self.name == "DL":
            return base + 0.6 * w1 * w2 + 1.6 * np.maximum(0.0, w1 - KINK)
        if self.name == "WO":
            return base
        raise KeyError(self.name)

    def q(
        self, a: float | np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray
    ) -> np.ndarray:
        """``P(Y = 1 | A = a, W)``."""
        return expit(self.q_logit(a, w1, w2, w3))

    def pi(
        self, a: float | np.ndarray, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray
    ) -> np.ndarray:
        """``P(C = 1 | A = a, W)``: 1 without missingness."""
        del w1, w3
        if not self.mar:
            return np.ones_like(np.asarray(w2, dtype=float))
        return expit(1.2 - 0.6 * np.asarray(a, dtype=float) + 0.5 * w2)

    def draw(self, n: int, seed: int) -> pd.DataFrame:
        """One sample of ``n`` rows: ``W1, W2, W3, A, Y`` and, on DL-mar, ``R`` (observed).

        The coordinates are drawn in that order from one generator, so a law change that
        leaves a coordinate's distribution alone leaves its draw alone too.
        """
        rng = np.random.default_rng(seed)
        w1 = rng.uniform(-1.0, 1.0, n)
        w2 = rng.uniform(-1.0, 1.0, n)
        w3 = rng.binomial(1, 0.5, n).astype(float)
        a = (rng.uniform(size=n) < self.g(w1, w2, w3)).astype(float)
        y = (rng.uniform(size=n) < self.q(a, w1, w2, w3)).astype(float)
        frame = pd.DataFrame({"W1": w1, "W2": w2, "W3": w3, "A": a, "Y": y})
        if self.mar:
            seen = rng.uniform(size=n) < self.pi(a, w1, w2, w3)
            frame["R"] = seen.astype(float)
            frame["Y"] = np.where(seen, y, np.nan)
        return frame


NA: Final = ArmLaw("NA")
DL_POINT: Final = ArmLaw("DL")
DL_MAR: Final = ArmLaw("DL", mar=True)


def overlap_law(rung: str) -> ArmLaw:
    """``WO`` at the overlap rung ``rung`` (moderate, weak or severe)."""
    return ArmLaw("WO", scale=OVERLAP_SCALES[rung])


@dataclass(frozen=True)
class ArmGrid:
    """A quadrature grid over ``(W1, W2, W3)``: nodes and the weights of the law of ``W``.

    Parameters
    ----------
    w1, w2, w3 : ndarray
        The nodes.
    weight : ndarray
        ``P(W in cell)``: the weights sum to 1.
    """

    w1: np.ndarray
    w2: np.ndarray
    w3: np.ndarray
    weight: np.ndarray

    @property
    def u1(self) -> np.ndarray:
        """The population CDF of ``W1`` at the nodes."""
        return (self.w1 + 1.0) / 2.0

    @property
    def u2(self) -> np.ndarray:
        """The population CDF of ``W2`` at the nodes."""
        return (self.w2 + 1.0) / 2.0

    @property
    def history(self) -> np.ndarray:
        """The nodes as an ``(m, 3)`` history in the order ``W1, W2, W3``."""
        return np.column_stack([self.w1, self.w2, self.w3])


def arm_grid(law: ArmLaw, points: int = COARSE, *, dense: bool = False) -> ArmGrid:
    """The quadrature grid of ``law``, split where its integrands kink."""
    x1, v1 = nodes(-1.0, 1.0, points, law.splits, dense=dense)
    x2, v2 = nodes(-1.0, 1.0, points, dense=dense)
    a, b = np.meshgrid(x1, x2, indexing="ij")
    weight = np.outer(v1, v2).ravel() / 4.0
    return ArmGrid(
        w1=np.tile(a.ravel(), 2),
        w2=np.tile(b.ravel(), 2),
        w3=np.repeat([0.0, 1.0], a.size),
        weight=np.tile(weight, 2) * 0.5,
    )


def arm_parts(law: ArmLaw, grid: ArmGrid) -> dict[str, Mapping[int, np.ndarray]]:
    """The law's nuisances on ``grid``: ``g_a``, ``Q_a``, ``pi_a`` and ``alpha_0`` per arm.

    ``alpha_0`` of arm ``a`` is ``1 / (g_a pi_a)``, the representer on the cell
    ``1(A = a) C``; ``fit`` is ``g_a pi_a``, the weight of that cell.
    """
    g1 = law.g(grid.w1, grid.w2, grid.w3)
    g = {1: g1, 0: 1.0 - g1}
    q = {a: law.q(float(a), grid.w1, grid.w2, grid.w3) for a in (1, 0)}
    pi = {a: law.pi(float(a), grid.w1, grid.w2, grid.w3) for a in (1, 0)}
    fit = {a: g[a] * pi[a] for a in (1, 0)}
    alpha = {a: 1.0 / fit[a] for a in (1, 0)}
    return {"g": g, "q": q, "pi": pi, "fit": fit, "alpha": alpha}


#: The parameters of a binary-arm law, and the scale its inference is reported on.
ARM_ESTIMANDS: Final[dict[str, str]] = {
    "ey1": "identity",
    "ey0": "identity",
    "ate": "identity",
    "rr": "log",
    "or": "log",
}


def arm_truths(law: ArmLaw, points: int = COARSE, *, dense: bool = False) -> dict[str, float]:
    """The exact parameters of ``law`` and their efficient variances.

    Returns ``ey1``, ``ey0``, ``ate``, ``rr`` and ``or``, and ``var_<estimand>``: the variance
    of the efficient influence curve on the scale the estimand's inference is reported on (the
    log scale for the two ratios). With a missing outcome the outcome-noise term of arm ``a``
    is divided by ``g_a pi_a``.
    """
    grid = arm_grid(law, points, dense=dense)
    parts = arm_parts(law, grid)
    w, q, fit = grid.weight, parts["q"], parts["fit"]
    ey = {a: float(np.sum(w * q[a])) for a in (1, 0)}
    centred = {a: q[a] - ey[a] for a in (1, 0)}
    noise = {a: q[a] * (1.0 - q[a]) / fit[a] for a in (1, 0)}

    def variance(c1: float, c0: float) -> float:
        """``Var(c1 IF_1 - c0 IF_0)`` for the arm-mean influence curves."""
        mean_part = (c1 * centred[1] - c0 * centred[0]) ** 2
        return float(np.sum(w * (mean_part + c1**2 * noise[1] + c0**2 * noise[0])))

    e1, e0 = ey[1], ey[0]
    return {
        "ey1": e1,
        "ey0": e0,
        "ate": e1 - e0,
        "rr": e1 / e0,
        "or": (e1 / (1.0 - e1)) / (e0 / (1.0 - e0)),
        "var_ey1": variance(1.0, 0.0),
        "var_ey0": variance(0.0, -1.0),
        "var_ate": variance(1.0, 1.0),
        "var_rr": variance(1.0 / e1, 1.0 / e0),
        "var_or": variance(1.0 / (e1 * (1.0 - e1)), 1.0 / (e0 * (1.0 - e0))),
        "var_plugin_ate": float(np.sum(w * (q[1] - q[0] - (e1 - e0)) ** 2)),
    }


def inference_truth(truths: Mapping[str, float], estimand: str) -> float:
    """The truth on the scale the estimand's inference is reported on."""
    value = float(truths[estimand])
    return float(np.log(value)) if ARM_ESTIMANDS.get(estimand) == "log" else value


# ---------------------------------------------------------------------------- the dose law


def theta(w1: np.ndarray, w3: np.ndarray) -> np.ndarray:
    """The slope of the dose density: ``1.2 tanh(0.9 W1 + 0.6 W3 - 0.3)``."""
    return 1.2 * np.tanh(0.9 * w1 + 0.6 * w3 - 0.3)


def dose_density(a: np.ndarray, w1: np.ndarray, w3: np.ndarray) -> np.ndarray:
    """``g(a | w) = 1 + theta(w) (a - 1/2)`` on ``[0, 1]``."""
    return 1.0 + theta(w1, w3) * (np.asarray(a, dtype=float) - 0.5)


def dose_mean(a: np.ndarray, w1: np.ndarray, w3: np.ndarray) -> np.ndarray:
    """``E[Y | A = a, W] = 1 + a + W1 - 0.5 W1^2 + 0.6 a W1 + 0.4 W3``."""
    return 1.0 + a + w1 - 0.5 * w1**2 + 0.6 * a * w1 + 0.4 * w3


def smooth_map(a: np.ndarray) -> np.ndarray:
    """P-smooth: ``d(a) = a + 0.5 a (1 - a)``, a smooth bijection of ``[0, 1]``."""
    return a + 0.5 * a * (1.0 - a)


def smooth_inverse(b: np.ndarray) -> np.ndarray:
    """The inverse of :func:`smooth_map`: ``1.5 - sqrt(2.25 - 2 b)``."""
    return 1.5 - np.sqrt(2.25 - 2.0 * np.asarray(b, dtype=float))


def smooth_derivative(b: np.ndarray) -> np.ndarray:
    """The derivative of :func:`smooth_inverse`: ``1 / sqrt(2.25 - 2 b)``."""
    return 1.0 / np.sqrt(2.25 - 2.0 * np.asarray(b, dtype=float))


def cap_map(a: np.ndarray) -> np.ndarray:
    """P-cap: ``a + 0.2`` where that stays at most 1, else ``a``."""
    a = np.asarray(a, dtype=float)
    return np.where(a + CAP_SHIFT <= CAP, a + CAP_SHIFT, a)


def ratio(policy: str, a: np.ndarray, w1: np.ndarray, w3: np.ndarray) -> np.ndarray:
    """The policy's density ratio at the observed dose: the representer ``alpha_0``."""
    a = np.asarray(a, dtype=float)
    g = dose_density(a, w1, w3)
    if policy == "smooth":
        return dose_density(smooth_inverse(a), w1, w3) * smooth_derivative(a) / g
    if policy == "cap":
        shifted = np.where(a >= CAP_SHIFT, dose_density(a - CAP_SHIFT, w1, w3), 0.0)
        kept = np.where(a > CAP - CAP_SHIFT, g, 0.0)
        return (shifted + kept) / g
    raise KeyError(policy)


def policy_map(policy: str) -> Callable[[np.ndarray], np.ndarray]:
    """The dose map of ``policy``."""
    return {"smooth": smooth_map, "cap": cap_map}[policy]


#: The supremum of each policy's ratio, in closed form. P-smooth reaches 2 at ``a = 1``
#: (``g(1) / g(1) * 1 / sqrt(0.25)``); P-cap reaches ``1 + g(0.8) / g(1)`` at ``a = 1`` with
#: the smallest slope ``theta = 1.2 tanh(-1.2)``.
def ratio_supremum(policy: str) -> float:
    """The exact supremum of ``policy``'s density ratio over the support."""
    if policy == "smooth":
        return 2.0
    t = 1.2 * np.tanh(-1.2)
    return float(1.0 + (1.0 + 0.3 * t) / (1.0 + 0.5 * t))


#: Q-bounds of the continuous outcome: the conditional mean's range on the support, widened by
#: 6.5 outcome SDs (two-sided tail 8e-11 per row), rounded outward.
DOSE_Q_BOUNDS: Final[tuple[float, float]] = (-7.0, 11.0)


def draw_dose(n: int, seed: int) -> pd.DataFrame:
    """One DL-mtp sample: ``W1, W3, A, Y``."""
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-1.0, 1.0, n)
    w3 = rng.binomial(1, 0.5, n).astype(float)
    t = theta(w1, w3)
    u = rng.uniform(size=n)
    # F(a) = a + t (a^2 - a) / 2 = u; the root in [0, 1]. t is never 0 on this law's support
    # except on a null set, and the guard keeps the uniform there.
    safe = np.where(np.abs(t) < 1e-12, 1.0, t)
    root = ((safe / 2.0 - 1.0) + np.sqrt((1.0 - safe / 2.0) ** 2 + 2.0 * safe * u)) / safe
    a = np.where(np.abs(t) < 1e-12, u, root)
    y = dose_mean(a, w1, w3) + rng.normal(size=n)
    return pd.DataFrame({"W1": w1, "W3": w3, "A": a, "Y": y})


@dataclass(frozen=True)
class DoseGrid:
    """A quadrature grid over ``(W1, A, W3)`` with the weights of the joint law.

    Parameters
    ----------
    w1, a, w3 : ndarray
        The nodes.
    weight : ndarray
        ``P(W, A in cell)``: the weights sum to 1.
    """

    w1: np.ndarray
    a: np.ndarray
    w3: np.ndarray
    weight: np.ndarray

    @property
    def history(self) -> np.ndarray:
        """The nodes in the direct fit's history order ``W1, W3, A``."""
        return np.column_stack([self.w1, self.w3, self.a])


def dose_grid(points: int = COARSE, *, dense: bool = False) -> DoseGrid:
    """The quadrature grid of the dose law, split at the capped policy's jumps."""
    x1, v1 = nodes(-1.0, 1.0, points, dense=dense)
    xa, va = nodes(0.0, 1.0, points, DOSE_SPLITS, dense=dense)
    a, b = np.meshgrid(x1, xa, indexing="ij")
    w1 = np.tile(a.ravel(), 2)
    dose = np.tile(b.ravel(), 2)
    w3 = np.repeat([0.0, 1.0], a.size)
    base = np.tile(np.outer(v1, va).ravel() / 2.0, 2) * 0.5
    return DoseGrid(w1=w1, a=dose, w3=w3, weight=base * dose_density(dose, w1, w3))


def dose_cdf(a: np.ndarray) -> np.ndarray:
    """The marginal CDF of the dose: ``a + E[theta] (a^2 - a) / 2``."""
    x1, v1 = nodes(-1.0, 1.0, COARSE)
    mean_theta = 0.25 * float(
        np.sum(v1 * (theta(x1, np.zeros_like(x1)) + theta(x1, np.ones_like(x1))))
    )
    a = np.asarray(a, dtype=float)
    return a + mean_theta * (a**2 - a) / 2.0


#: The two policies of DL-mtp, in member order.
POLICIES: Final[tuple[str, ...]] = ("smooth", "cap")


def dose_truths(points: int = COARSE, *, dense: bool = False) -> dict[str, float]:
    """Each policy mean and the variance of its efficient influence curve.

    The influence curve of ``E[Q(d(A), W)]`` is ``Q(d(A), W) - psi + alpha_0 (Y - Q(A, W))``;
    the outcome noise is ``N(0, 1)``.
    """
    grid = dose_grid(points, dense=dense)
    out: dict[str, float] = {}
    for policy in POLICIES:
        mapped = dose_mean(policy_map(policy)(grid.a), grid.w1, grid.w3)
        psi = float(np.sum(grid.weight * mapped))
        alpha = ratio(policy, grid.a, grid.w1, grid.w3)
        out[policy] = psi
        out[f"var_{policy}"] = float(np.sum(grid.weight * ((mapped - psi) ** 2 + alpha**2)))
        out[f"mass_{policy}"] = float(np.sum(grid.weight * alpha))
    return out
