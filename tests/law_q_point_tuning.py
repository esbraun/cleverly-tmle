r"""The point laws of ``point-mtp-tuning`` (X75 S2), by quadrature.

The implementation never enters this module (``tests/unit/test_point_mtp_tuning_design.py``
checks its imports).  Every law is the point law of :mod:`tests.law_q_point`, :math:`W \sim
N(0, 1)` truncated to ``[-2.5, 2.5]``, :math:`A \mid W \sim N(0.5 W, 1)` truncated to ``[-4, 4]``
and :math:`Y \sim \mathrm{Beta}(30 m, 30 (1 - m))` with :math:`m(a, w) = \mathrm{expit}(3 (a - s)
+ 0.3 w)`, under ``Shift(1.0, cap=c)`` with a dose-quantile cap, extended in one direction per
scenario:

* **strata** (Q2): the baseline strata :math:`S = 1\{W > -0.5\} + 1\{W > 0.5\}`, a function of
  :math:`W`.  Each stratum's parameter is the law given :math:`S = s` under the cap tuned on the
  stratum's own dose law, and the marginal row is :math:`\sum_s P(S = s) \Psi_s`.
* **missing** (Q3): the outcome is observed with probability
  :math:`\pi(a, w) = \mathrm{expit}(1.2 - 0.8 a + 0.3 w)`, so response reads the dose.  The
  parameter is the full-data one; the tuner reads every row.
* **intermediate** (Q4): a binary :math:`Z \mid A, W \sim \mathrm{Bernoulli}(\mathrm{expit}(0.6
  a + 0.2 w))` and :math:`Y \mid A, Z, W` with mean :math:`m_z(a, w) = \mathrm{expit}(3 (a - s)
  + 0.3 w + 0.8 z - 0.4)`.  The parameter at level :math:`z` is :math:`E[m_z(d(A, W), W)]`.
* **fitted** (Q6): a :class:`~cleverly.interventions.FittedPolicy` that returns
  ``Shift(delta, cap=CAP)`` with the shift chosen on each fold's training rows; the truth of
  one replicate is the mean over folds of :math:`\Phi(\delta_v)`.

The atom scenario (Q5) is :class:`tests.law_q_atoms.AtomLaw` at :data:`ATOM_LAW`.  Each curve is
written longhand: :math:`D = H \{Y - Q\} + Q(d(A), \cdot) - \Psi + \partial\Phi\,\mathrm{IF}`
with the residual's variance read from the Beta law, ``m (1 - m) / 31``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd
from scipy import optimize, stats

from tests import law_q_atoms
from tests.law_q_point import PointLawQ
from tests.law_q_point import sample as base_sample
from tests.law_q_tuned import A_RANGE, W_RANGE, Tuner, _segments, expit

#: The level of every dose-quantile cap of the base law.
LEVEL = 0.5
#: The two cut points of the baseline strata.
STRATUM_CUTS = (-0.5, 0.5)
STRATA = (0, 1, 2)
#: The Beta concentration of the outcome: its variance is ``m (1 - m) / (BETA + 1)``.
BETA = 30.0
#: Q5: one held atom at 0.5 of mass 0.25 below a cap tuned at level 0.8, A1.
ATOM_LAW = law_q_atoms.AtomLaw(((0.5, 0.25),), 0.8, mean=(0.35, 0.8))
#: Q6: the numeric cap of the fitted shift, the target mean, and the root's bracket.
FITTED_CAP = 2.0
FITTED_TARGET = 0.78
FITTED_BRACKET = (0.0, 1.5)


@cache
def base(q: float = LEVEL) -> PointLawQ:
    """The point law with a dose-quantile cap at level ``q``."""
    return PointLawQ(tuner=Tuner(q=q))


def _residual_variance(mean: np.ndarray) -> np.ndarray:
    return mean * (1.0 - mean) / (BETA + 1.0)


def _sds(law: PointLawQ, *, weight: np.ndarray | None = None) -> tuple[float, float]:
    """The SDs of :math:`D_\\Psi` and of the curve without the tuning term, by quadrature.

    ``weight`` multiplies the residual variance at each node: :math:`1 / \\pi` under a missing
    outcome.
    """
    ww, a, mass, moved = law._node()
    plug = law.m_point(ww, moved) - law.tuned_psi
    tune = law.influence(1, {"W": ww}, a) @ law.derivative(1)
    noise = law.ratio1(a, ww) ** 2 * _residual_variance(law.m_point(ww, a))
    if weight is not None:
        noise = noise * weight
    full = float(np.sum(mass * ((plug + tune) ** 2 + noise)))
    dropped = float(np.sum(mass * (plug**2 + noise)))
    return float(np.sqrt(full)), float(np.sqrt(dropped))


def dropped_ratio(law: PointLawQ, *, weight: np.ndarray | None = None) -> float:
    """The expected SE ratio of the term-dropped control: the SD without the term over the SD."""
    full, dropped = _sds(law, weight=weight)
    return dropped / full


# ---------------------------------------------------------------------------- Q1


def population_truth() -> float:
    """:math:`\\Psi_0 = \\Phi(\\theta_0)` of the base law."""
    return float(base().tuned_psi)


# ---------------------------------------------------------------------------- Q2 strata


def _w_bounds(stratum: int) -> tuple[float, float]:
    edges = (W_RANGE[0], *STRATUM_CUTS, W_RANGE[1])
    return float(edges[stratum]), float(edges[stratum + 1])


@cache
def stratum_law(stratum: int) -> PointLawQ:
    """The law given :math:`S = s`, with the base law's outcome offset."""
    return PointLawQ(tuner=Tuner(q=LEVEL), shift=base().s, w_range=_w_bounds(stratum))


@cache
def stratum_share(stratum: int) -> float:
    lo, hi = _w_bounds(stratum)
    total = stats.norm.cdf(W_RANGE[1]) - stats.norm.cdf(W_RANGE[0])
    return float((stats.norm.cdf(hi) - stats.norm.cdf(lo)) / total)


def stratum_truth(stratum: int) -> float:
    """:math:`\\Psi_s = \\Phi_s(\\theta_s)`, the stratum's mean under its own tuned cap."""
    return float(stratum_law(stratum).tuned_psi)


def marginal_truth() -> float:
    """:math:`\\sum_s P(S = s) \\Psi_s`, the mean under each stratum's own tuned cap."""
    return float(sum(stratum_share(s) * stratum_truth(s) for s in STRATA))


def pooled_tuner_truth(stratum: int) -> float:
    """The control's truth: the stratum's mean under the pooled quantile's cap."""
    return float(stratum_law(stratum).psi(theta=base().theta))


def stratum_sds(stratum: int) -> tuple[float, float]:
    """The stratum curve's SDs on the stratum law, full and without the term."""
    return _sds(stratum_law(stratum))


def sample_strata(n: int, seed: int) -> pd.DataFrame:
    """The base draw with the stratum column ``S``."""
    frame = base_sample(n, seed)
    cuts = np.asarray(STRATUM_CUTS)
    return frame.assign(S=np.searchsorted(cuts, frame["W"].to_numpy(), side="right"))


# ---------------------------------------------------------------------------- Q3 missing


def response(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """:math:`\\pi(a, w) = P(\\Delta = 1 \\mid A = a, W = w)`."""
    return expit(1.2 - 0.8 * np.asarray(a) + 0.3 * np.asarray(w))


def missing_sds() -> tuple[float, float]:
    """The SDs of the missing-outcome curve: the residual weighted by :math:`1 / \\pi`."""
    law = base()
    ww, a, _, _ = law._node()
    return _sds(law, weight=1.0 / response(a, ww))


def _respondent_cdf(x: float) -> float:
    law = base()
    w, fw = law.w_grid
    a, wa = _segments(*A_RANGE, np.full((w.size, 1), x))
    mass = fw[:, None] * law.g1(a, w[:, None]) * wa * response(a, w[:, None])
    return float(np.sum(mass * (a <= x)) / np.sum(mass))


@cache
def respondent_quantile() -> float:
    """The quantile of the respondents' dose law, the control's mis-tuned cap."""
    return float(optimize.brentq(lambda x: _respondent_cdf(x) - LEVEL, -4.0, 4.0, xtol=1e-14))


def respondent_truth() -> float:
    """The control's truth: the base mean under the respondent quantile's cap."""
    return float(base().psi(theta=(np.array([respondent_quantile()]), np.zeros(1))))


def sample_missing(n: int, seed: int) -> pd.DataFrame:
    """The base draw with the response indicator ``D`` and the unobserved outcomes blanked."""
    frame = base_sample(n, seed)
    rng = np.random.default_rng([seed, 3])
    observed = rng.uniform(size=n) < response(frame["A"].to_numpy(), frame["W"].to_numpy())
    frame = frame.assign(D=observed.astype(int))
    frame.loc[~observed, "Y"] = np.nan
    return frame


# ---------------------------------------------------------------------------- Q4 intermediate

LEVELS = (0, 1)


def intermediate_probability(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """:math:`P(Z = 1 \\mid A = a, W = w)`."""
    return expit(0.6 * np.asarray(a) + 0.2 * np.asarray(w))


def m_level(a: np.ndarray, w: np.ndarray, z: int) -> np.ndarray:
    """:math:`m_z(a, w) = E[Y \\mid A = a, Z = z, W = w]`."""
    return expit(3.0 * (np.asarray(a) - base().s) + 0.3 * np.asarray(w) + 0.8 * z - 0.4)


@dataclass(frozen=True)
class LevelLaw:
    """The base law read at intermediate level ``z``: :math:`m` replaced by :math:`m_z`."""

    z: int

    def psi(self, theta: float | None = None) -> float:
        law = base()
        cap = float(law.theta[0][0]) if theta is None else float(theta)
        w, fw = law.w_grid
        a, wa = _segments(*A_RANGE, np.full((w.size, 1), cap - 1.0))
        moved = np.where(a + 1.0 <= cap, a + 1.0, a)
        inner = law.g1(a, w[:, None]) * m_level(moved, w[:, None], self.z) * wa
        return float(np.sum(fw * inner.sum(axis=1)))

    def derivative(self) -> float:
        """:math:`\\partial\\Phi_z / \\partial\\theta` at the population quantile."""
        law = base()
        cap = float(law.theta[0][0])
        w, fw = law.w_grid
        edge = np.full(w.size, cap - 1.0)
        jump = law.g1(edge, w) * (m_level(edge + 1.0, w, self.z) - m_level(edge, w, self.z))
        return float(np.sum(fw * jump))

    def sds(self) -> tuple[float, float]:
        """The level curve's SDs, full and without the term.

        :math:`D_z = \\frac{1\\{Z = z\\}}{P(z \\mid A, W)} r \\{Y - m_z\\} + m_z(d(A), W) - \\Psi_z
        + \\partial\\Phi_z \\mathrm{IF}`; the residual's variance given :math:`(A, W)` is
        :math:`r^2 \\mathrm{Var}(Y \\mid A, z, W) / P(z \\mid A, W)`.
        """
        law = base()
        ww, a, mass, moved = law._node()
        psi = self.psi()
        plug = m_level(moved, ww, self.z) - psi
        tune = law.influence(1, {"W": ww}, a)[..., 0] * self.derivative()
        p = intermediate_probability(a, ww)
        pz = p if self.z else 1.0 - p
        noise = law.ratio1(a, ww) ** 2 * _residual_variance(m_level(a, ww, self.z)) / pz
        full = float(np.sum(mass * ((plug + tune) ** 2 + noise)))
        dropped = float(np.sum(mass * (plug**2 + noise)))
        return float(np.sqrt(full)), float(np.sqrt(dropped))


def level_truth(z: int) -> float:
    return LevelLaw(z).psi()


def sample_intermediate(n: int, seed: int) -> pd.DataFrame:
    """The base ``(W, A)`` draw with ``Z`` and an outcome drawn at ``m_Z``."""
    frame = base_sample(n, seed)
    rng = np.random.default_rng([seed, 4])
    a, w = frame["A"].to_numpy(), frame["W"].to_numpy()
    z = (rng.uniform(size=n) < intermediate_probability(a, w)).astype(int)
    mean = np.where(z == 1, m_level(a, w, 1), m_level(a, w, 0))
    y = rng.beta(BETA * mean, BETA * (1.0 - mean))
    return frame.assign(Z=z, Y=y)


# ---------------------------------------------------------------------------- Q6 fitted


def phi_shift(delta: float, cap: float = FITTED_CAP) -> float:
    """:math:`\\Phi(\\delta)`: the base mean under ``Shift(delta, cap=cap)`` (held above it)."""
    law = base()
    w, fw = law.w_grid
    a, wa = _segments(*A_RANGE, np.full((w.size, 1), cap - delta))
    moved = np.where(a + delta <= cap, a + delta, a)
    inner = law.g1(a, w[:, None]) * law.m_point(w[:, None], moved) * wa
    return float(np.sum(fw * inner.sum(axis=1)))


@cache
def population_delta() -> float:
    """:math:`\\delta(P)`, the root of :math:`\\Phi(\\delta) = \\tau`."""
    return float(
        optimize.brentq(lambda d: phi_shift(d) - FITTED_TARGET, *FITTED_BRACKET, xtol=1e-14)
    )


__all__ = [
    "ATOM_LAW",
    "FITTED_CAP",
    "FITTED_TARGET",
    "LevelLaw",
    "base",
    "dropped_ratio",
    "level_truth",
    "marginal_truth",
    "missing_sds",
    "phi_shift",
    "pooled_tuner_truth",
    "population_delta",
    "population_truth",
    "respondent_quantile",
    "respondent_truth",
    "sample_intermediate",
    "sample_missing",
    "sample_strata",
    "stratum_law",
    "stratum_sds",
    "stratum_share",
    "stratum_truth",
]
