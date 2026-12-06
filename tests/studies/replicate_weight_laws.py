r"""The two-stage survey law of ``replicate-weight-tmle`` (X2 S1), with its exact truth.

The first stage is super-population and with replacement: every sampled PSU is a fresh draw.

* **Strata.** :math:`h = 1..L`, equal population shares, and a stratum score :math:`Z_h`
  equally spaced on :math:`[-1.5, 1.5]` (:func:`draw_stratified`). The unstratified layout of
  cell U draws :math:`Z \sim U(-1.5, 1.5)` once per PSU (:func:`draw_unstratified`).
* **PSUs.** :math:`c \sim N(0, \sigma_c^2)` and :data:`UNITS` units with
  :math:`W_1 = c + e_1`, :math:`e_1 \sim N(0, 1)`; :math:`W_2 \sim N(0, 1)`;
  :math:`W_3 \sim \mathrm{Bern}(0.5)`.
* **Treatment.** :math:`\operatorname{logit} P(A=1) = -0.2 + 0.5W_1 - 0.4W_2 + 0.3W_3 + 0.3Z`.
* **Outcome.** :math:`Y = 2Z + (\tau_0 + \alpha Z + \beta W_1)A + W_1 + 0.5W_2 + 0.5W_3 +
  \varepsilon`, :math:`\varepsilon \sim N(0, 1)`.
* **Within-PSU sampling.** :data:`SAMPLED` units drawn with replacement with probability
  :math:`\propto \exp(\gamma W_1)`, normalized within the PSU, each weighted
  :math:`w_i = 1/(n_h\, m\, p_i)` (:math:`1/(J m p_i)` unstratified).

Selection reads :math:`W_1` alone, and :math:`W_1` is an adjustment covariate, so the
conditional laws of :math:`A` and :math:`Y` given :math:`(W_1, W_2, W_3, Z)` are those of the
population and both nuisances of config A are correctly specified. The truths are exact:
:math:`E Z = E W_1 = E W_2 = 0` and :math:`E W_3 = 1/2`, so :math:`\psi_{\rm ATE} = \tau_0 = 1`,
:math:`E Y(0) = 0.25` and :math:`E Y(1) = 1.25` (:func:`truths`).

The levers are :math:`(\alpha, \sigma_c, \gamma)` (:data:`LEVERS`, plan rev 6 section 5.1);
:math:`\beta = 1` and :math:`\tau_0 = 1` are fixed. The pilot reads the three lever targets
(:data:`LEVER_TARGETS`) and the design test recomputes them from the committed pilot.

:func:`oracle_curve` is the law's efficient curve at the true nuisances, which the design test
reads for the plan-time lever check without fitting a learner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

#: Units per PSU in the population, and units sampled from each PSU.
UNITS: Final[int] = 200
SAMPLED: Final[int] = 20
#: The stratum score's range.
Z_RANGE: Final[float] = 1.5
#: The learners' covariates.
COVARIATES: Final[tuple[str, ...]] = ("W1", "W2", "W3", "Z")
#: The true nuisances each row carries as ``oracle_<name>``, read only by :func:`oracle_curve`;
#: no fit declares them as covariates.
ORACLE: Final[tuple[str, ...]] = ("g", "q0", "effect")
#: The tail probability that declares the outcome support of config B (``q_bounds``).
Q_TAIL: Final[float] = 1e-7


@dataclass(frozen=True)
class Levers:
    """The law's levers. ``alpha``, ``sigma_c`` and ``gamma`` are the pilot's; the rest fixed."""

    alpha: float = 2.0
    sigma_c: float = 1.2
    gamma: float = 0.8
    beta: float = 1.0
    tau0: float = 1.0

    def with_levers(self, alpha: float, sigma_c: float, gamma: float) -> Levers:
        """These levers with the pilot's three replaced."""
        return replace(self, alpha=alpha, sigma_c=sigma_c, gamma=gamma)


#: The declared levers: the plan-time grid's starting values (``rows/X2/checks/grid2.py``).
LEVERS: Final[Levers] = Levers()

#: The lever targets the pilot reads at :math:`L = 31` (plan rev 6 section 5.1): the paired
#: IID/(L)-BRR SE ratio at most, the paired cluster/(L)-BRR ratio at least, and the unweighted
#: fit's standardized bias at least.
LEVER_TARGETS: Final[dict[str, float]] = {
    "iid_over_brr_at_most": 0.72,
    "cluster_over_brr_at_least": 1.15,
    "unweighted_bias_sd_at_least": 1.5,
}


def truths(levers: Levers = LEVERS) -> dict[str, float]:
    """The exact counterfactual means and ATE of the law."""
    ey0 = 0.25
    return {"ey0": ey0, "ey1": ey0 + levers.tau0, "ate": levers.tau0}


def stratum_scores(strata: int) -> np.ndarray:
    """:math:`Z_h`, equally spaced on :math:`[-1.5, 1.5]`."""
    return np.linspace(-Z_RANGE, Z_RANGE, strata)


def _sample_psus(
    rng: np.random.Generator, scores: np.ndarray, per_psu_weight: np.ndarray, levers: Levers
) -> dict[str, np.ndarray]:
    """One sample of ``len(scores)`` PSUs, each with its stratum score.

    The population units' :math:`W_1` is drawn first, the within-PSU sample is drawn from it,
    and the sampled units' remaining variables are drawn after: the other variables are
    independent of selection given :math:`W_1`, so this is the law of section 5.1 at
    :data:`SAMPLED` draws per PSU instead of :data:`UNITS`.
    """
    psus = len(scores)
    centre = rng.normal(0.0, levers.sigma_c, size=psus)
    w1_all = centre[:, None] + rng.normal(size=(psus, UNITS))
    tilt = np.exp(levers.gamma * (w1_all - w1_all.max(axis=1, keepdims=True)))
    p = tilt / tilt.sum(axis=1, keepdims=True)
    cumulative = np.cumsum(p, axis=1)
    cumulative[:, -1] = 1.0
    u = rng.random((psus, SAMPLED))
    index = np.minimum(
        (cumulative[:, None, :] < u[:, :, None]).sum(axis=2), UNITS - 1
    )  # (psus, SAMPLED)
    rows = np.arange(psus)[:, None]
    w1 = w1_all[rows, index]
    p_i = p[rows, index]
    z = np.broadcast_to(scores[:, None], (psus, SAMPLED))
    w2 = rng.normal(size=(psus, SAMPLED))
    w3 = rng.binomial(1, 0.5, size=(psus, SAMPLED)).astype(float)
    g = expit(-0.2 + 0.5 * w1 - 0.4 * w2 + 0.3 * w3 + 0.3 * z)
    a = rng.binomial(1, g).astype(float)
    effect = levers.tau0 + levers.alpha * z + levers.beta * w1
    y = 2.0 * z + effect * a + w1 + 0.5 * w2 + 0.5 * w3 + rng.normal(size=(psus, SAMPLED))
    weight = per_psu_weight[:, None] / (SAMPLED * p_i)
    return {
        "psu": np.repeat(np.arange(psus), SAMPLED),
        "Z": z.reshape(-1).copy(),
        "W1": w1.reshape(-1),
        "W2": w2.reshape(-1),
        "W3": w3.reshape(-1),
        "A": a.reshape(-1).astype(int),
        "Y": y.reshape(-1),
        "wt": weight.reshape(-1),
        "g": g.reshape(-1),
        "q0": (2.0 * z + w1 + 0.5 * w2 + 0.5 * w3).reshape(-1),
        "effect": effect.reshape(-1),
    }


def _frame(columns: dict[str, np.ndarray], stratum: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "psu": columns["psu"],
            "st": stratum[columns["psu"]],
            **{name: columns[name] for name in ("Z", "W1", "W2", "W3", "A", "Y", "wt")},
            **{f"oracle_{name}": columns[name] for name in ORACLE},
        }
    )
    return frame


def draw_stratified(
    strata: int, per_stratum: int, seed: int, levers: Levers = LEVERS
) -> pd.DataFrame:
    """One sample of ``strata`` strata of ``per_stratum`` PSUs each.

    PSU ``k`` is the ``k % per_stratum``-th PSU of stratum ``k // per_stratum``; ``st`` is its
    stratum and ``wt`` its full-sample weight. The ``oracle_*`` columns hold the true
    nuisances of each row (:data:`ORACLE`), which only :func:`oracle_curve` reads.
    """
    rng = np.random.default_rng(seed)
    stratum = np.repeat(np.arange(strata), per_stratum)
    scores = stratum_scores(strata)[stratum]
    columns = _sample_psus(rng, scores, np.full(len(stratum), 1.0 / per_stratum), levers)
    return _frame(columns, stratum)


def draw_unstratified(psus: int, seed: int, levers: Levers = LEVERS) -> pd.DataFrame:
    """One sample of ``psus`` PSUs from one stratum, :math:`Z` drawn per PSU (cell U)."""
    rng = np.random.default_rng(seed)
    scores = rng.uniform(-Z_RANGE, Z_RANGE, size=psus)
    columns = _sample_psus(rng, scores, np.full(psus, 1.0 / psus), levers)
    return _frame(columns, np.zeros(psus, dtype=int))


def oracle_curve(
    frame: pd.DataFrame, weights: np.ndarray | None = None
) -> tuple[float, np.ndarray]:
    """The weighted AIPW point and its curve at the true nuisances (the plan-time oracle).

    Returns the point :math:`\\sum w D / \\sum w` and the curve
    :math:`n\\, w_i/\\sum w\\,(D_i - \\psi)`, which sums to zero, on the package's scale.
    """
    w = frame["wt"].to_numpy() if weights is None else np.asarray(weights, dtype=float)
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy()
    g, q0, effect = (frame[f"oracle_{name}"].to_numpy() for name in ORACLE)
    h = a / g - (1.0 - a) / (1.0 - g)
    d = h * (y - q0 - effect * a) + effect
    psi = float(np.sum(w * d) / np.sum(w))
    n = len(w)
    return psi, n * w / np.sum(w) * (d - psi)


def outcome_bound(levers: Levers = LEVERS, tail: float = Q_TAIL) -> float:
    r"""The declared outcome support :math:`B` of config B: ``q_bounds = (-B, B)``.

    A conservative bound on the :math:`1 - 10^{-7}` quantile of :math:`|Y|` among sampled
    rows. Sampled :math:`W_1` is the :math:`\exp(\gamma W_1)` tilt of :math:`N(c, 1)` within a
    PSU, :math:`N(c + \gamma, 1)`, so marginally :math:`N(\gamma, 1 + \sigma_c^2)`. Given
    :math:`(Z, A, W_3)`, :math:`Y` is then normal, and :math:`B` solves
    :math:`\max P(|Y| > B \mid Z, A, W_3) = 10^{-7}` over the extreme scores
    :math:`Z = \pm 1.5`, both arms and both :math:`W_3`, which bounds the mixture's tail.
    """
    var_w1 = 1.0 + levers.sigma_c**2
    cases = []
    for z in (-Z_RANGE, Z_RANGE):
        for a in (0.0, 1.0):
            for w3 in (0.0, 1.0):
                slope = 1.0 + levers.beta * a
                mean = 2.0 * z + (levers.tau0 + levers.alpha * z) * a + 0.5 * w3
                mean += slope * levers.gamma
                sd = math.sqrt(slope**2 * var_w1 + 0.25 + 1.0)
                cases.append((mean, sd))

    def excess(bound: float) -> float:
        worst = max(norm.sf((bound - m) / s) + norm.cdf((-bound - m) / s) for m, s in cases)
        return worst - tail

    return float(brentq(excess, 1.0, 200.0, xtol=1e-10))


#: The declared support, rounded up to a tenth (the design test recomputes it).
Q_BOUND: Final[float] = 26.4


# ------------------------------------------------------------------- S2: the longitudinal law

#: The S2 levers (plan rev 6 section 5.2, as built in plan-pr2 section 11): the effect's sign change with :math:`V` and its move
#: with :math:`S`. The plan-time oracle (``rows/X2/checks/r3_s2law.py``) chose (2.0, 1.0) at 20
#: rows per PSU; at that law the outcome node separated in 16 of 30 draws' BRR half-samples
#: (V = 1 followers all with Y = 1), so the refit route withheld its interval on half the draws.
#: At (1.5, 1.0) with :data:`S2_SAMPLED` = 40 rows per PSU, a (R) BRR refit fails on about
#: 1.25% of draws (5 of 400 on a review stream) and (R) JKn on none, a share the declaration
#: names (``EXPECTED_WITHHELD_SHARE``), and the oracle ratios are IID/stratified 0.677 and
#: cluster/stratified 1.226 (plan-pr2 section 11).
S2_C_V: Final[float] = 1.5
S2_C_S: Final[float] = 1.0
#: S2's layout: :math:`L = 31` strata of two PSUs, :data:`S2_SAMPLED` rows per PSU.
S2_STRATA: Final[int] = 31
S2_PER_STRATUM: Final[int] = 2
S2_SAMPLED: Final[int] = 40
#: S2's covariates: the unit's :math:`W`, the PSU's :math:`V` and the stratum group :math:`S`.
S2_BASELINE: Final[tuple[str, ...]] = ("W", "V", "S")


@dataclass(frozen=True)
class S2Law:
    r"""The two-node binary law of ``replicate-weight-ltmle`` (X2 S2, plan rev 6 section 5.2 as built in plan-pr2 section 11).

    Per stratum :math:`h = 1..L` (equal population shares), each PSU draws
    :math:`V \sim \mathrm{Bern}(0.05 + 0.9 (h-1)/(L-1))` once, and :math:`S = 1\{h > (L+1)/2\}`.
    Each population unit draws :math:`W \sim \mathrm{Bern}(0.5)` and

    * :math:`\operatorname{logit} P(A_1=1) = -0.2 + 0.5W + 0.4V + 0.3S`;
    * :math:`\operatorname{logit} P(L_1=1) = -0.3 + 0.5W + 0.3V + 0.3S + A_1(0.4 + c_V(2V-1))`;
    * :math:`\operatorname{logit} P(A_2=1) = -0.2 + A_1 + 0.5L_1 + 0.3W + 0.4V`;
    * :math:`\operatorname{logit} P(Y=1) = -0.3 + 0.5W + 0.7L_1 + 0.3V + 0.3S
      + 0.2c_VA_1(2V-1) + A_2(0.3 + c_V(2V-1) + c_S(2S-1))`.

    Within a PSU, :data:`S2_SAMPLED` of :data:`UNITS` units are drawn with replacement with
    probability :math:`\propto e^{\gamma W}`, each weighted :math:`1/(n_h m p_i)`. Selection
    reads :math:`W`, a baseline covariate, so every node's conditional law is the population's.
    """

    c_v: float = S2_C_V
    c_s: float = S2_C_S
    gamma: float = 0.8
    strata: int = S2_STRATA
    sampled: int = S2_SAMPLED

    def p_v(self, h: np.ndarray | int) -> np.ndarray:
        """:math:`P(V=1)` of a PSU in stratum ``h`` (zero-based)."""
        return 0.05 + 0.9 * np.asarray(h, dtype=float) / (self.strata - 1)

    def s_of(self, h: np.ndarray | int) -> np.ndarray:
        """:math:`S` of stratum ``h`` (zero-based): 1 on the upper :math:`(L-1)/2` strata."""
        return (np.asarray(h) + 1 > (self.strata + 1) / 2).astype(float)

    def g1(self, w: np.ndarray, v: np.ndarray, s: np.ndarray) -> np.ndarray:
        return expit(-0.2 + 0.5 * w + 0.4 * v + 0.3 * s)

    def p_l(self, a1: np.ndarray, w: np.ndarray, v: np.ndarray, s: np.ndarray) -> np.ndarray:
        return expit(-0.3 + 0.5 * w + 0.3 * v + 0.3 * s + a1 * (0.4 + self.c_v * (2 * v - 1)))

    def g2(
        self, a1: np.ndarray, l1: np.ndarray, w: np.ndarray, v: np.ndarray, s: np.ndarray
    ) -> np.ndarray:
        del s
        return expit(-0.2 + a1 + 0.5 * l1 + 0.3 * w + 0.4 * v)

    def q2(
        self,
        a1: np.ndarray,
        l1: np.ndarray,
        a2: np.ndarray,
        w: np.ndarray,
        v: np.ndarray,
        s: np.ndarray,
    ) -> np.ndarray:
        return expit(
            -0.3
            + 0.5 * w
            + 0.7 * l1
            + 0.3 * v
            + 0.3 * s
            + 0.2 * self.c_v * a1 * (2 * v - 1)
            + a2 * (0.3 + self.c_v * (2 * v - 1) + self.c_s * (2 * s - 1))
        )

    def q1(self, a: float, w: np.ndarray, v: np.ndarray, s: np.ndarray) -> np.ndarray:
        r""":math:`Q_1 = \sum_l P(L_1 = l \mid a, W, V, S)\, q_2(a, l, a, W, V, S)`."""
        p = self.p_l(a, w, v, s)
        return p * self.q2(a, 1.0, a, w, v, s) + (1 - p) * self.q2(a, 0.0, a, w, v, s)

    def truths(self) -> dict[str, float]:
        r"""The exact means under always- and never-treat and their difference, by enumeration.

        The super-population mean over equal-share strata, :math:`V` given the stratum and
        :math:`W \sim \mathrm{Bern}(0.5)` (the population law, before selection).
        """
        h = np.arange(self.strata)
        p_v, s = self.p_v(h), self.s_of(h)
        means = {}
        for a in (0.0, 1.0):
            total = 0.0
            for v, pv in ((1.0, p_v), (0.0, 1 - p_v)):
                for w in (0.0, 1.0):
                    total += float(np.mean(pv * 0.5 * self.q1(a, w, v, s)))
            means[a] = total
        return {"ey_always": means[1.0], "ey_never": means[0.0], "ate": means[1.0] - means[0.0]}

    def draw(self, seed: int, per_stratum: int = S2_PER_STRATUM) -> pd.DataFrame:
        """One sample: ``psu``, ``st``, the variables and ``wt``; ``oracle_*`` hold the truth.

        PSU ``k`` is the ``k % per_stratum``-th PSU of stratum ``k // per_stratum``.
        """
        rng = np.random.default_rng(seed)
        psus = self.strata * per_stratum
        stratum = np.repeat(np.arange(self.strata), per_stratum)
        v_psu = rng.binomial(1, self.p_v(stratum)).astype(float)
        w_all = rng.binomial(1, 0.5, size=(psus, UNITS)).astype(float)
        tilt = np.exp(self.gamma * w_all)
        p = tilt / tilt.sum(axis=1, keepdims=True)
        cumulative = np.cumsum(p, axis=1)
        cumulative[:, -1] = 1.0
        u = rng.random((psus, self.sampled))
        index = np.minimum((cumulative[:, None, :] < u[:, :, None]).sum(axis=2), UNITS - 1)
        rows = np.arange(psus)[:, None]
        w = w_all[rows, index].reshape(-1)
        p_i = p[rows, index].reshape(-1)
        psu = np.repeat(np.arange(psus), self.sampled)
        v = v_psu[psu]
        s = self.s_of(stratum)[psu]
        a1 = rng.binomial(1, self.g1(w, v, s)).astype(float)
        l1 = rng.binomial(1, self.p_l(a1, w, v, s)).astype(float)
        a2 = rng.binomial(1, self.g2(a1, l1, w, v, s)).astype(float)
        y = rng.binomial(1, self.q2(a1, l1, a2, w, v, s)).astype(float)
        return pd.DataFrame(
            {
                "psu": psu,
                "st": stratum[psu],
                "W": w,
                "V": v,
                "S": s,
                "A1": a1.astype(int),
                "L1": l1,
                "A2": a2.astype(int),
                "Y": y,
                "wt": 1.0 / (per_stratum * self.sampled * p_i),
            }
        )

    def oracle_curve(
        self, frame: pd.DataFrame, weights: np.ndarray | None = None
    ) -> tuple[float, np.ndarray]:
        r"""The contrast's weighted efficient-curve point and curve at the true nuisances.

        The curve is :math:`n\, w_i/\sum w\,(D_i - \psi)` on the package's scale, with
        :math:`D` the always-minus-never sum of the two-node efficient curves
        (``rows/X2/checks/r3_s2law.py``).
        """
        wt = frame["wt"].to_numpy() if weights is None else np.asarray(weights, dtype=float)
        w, v, s = (frame[c].to_numpy(dtype=float) for c in ("W", "V", "S"))
        a1, l1, a2, y = (frame[c].to_numpy(dtype=float) for c in ("A1", "L1", "A2", "Y"))
        d = np.zeros(len(frame))
        for a, sign in ((1.0, 1.0), (0.0, -1.0)):
            g1 = self.g1(w, v, s) if a else 1 - self.g1(w, v, s)
            g2 = self.g2(a, l1, w, v, s) if a else 1 - self.g2(a, l1, w, v, s)
            q2 = self.q2(a, l1, a, w, v, s)
            q1 = self.q1(a, w, v, s)
            first = a1 == a
            both = first & (a2 == a)
            d += sign * (both / (g1 * g2) * (y - q2) + first / g1 * (q2 - q1) + q1)
        psi = float(np.sum(wt * d) / np.sum(wt))
        n = len(wt)
        return psi, n * wt / np.sum(wt) * (d - psi)


#: The declared S2 law.
S2_LAW: Final[S2Law] = S2Law()

__all__ = [
    "COVARIATES",
    "LEVERS",
    "LEVER_TARGETS",
    "Q_BOUND",
    "S2_BASELINE",
    "S2_LAW",
    "Levers",
    "S2Law",
    "draw_stratified",
    "draw_unstratified",
    "oracle_curve",
    "outcome_bound",
    "truths",
]
