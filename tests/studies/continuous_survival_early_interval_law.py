r"""The laws of the ``continuous-survival-early-interval`` study (X6 part (a2)), with their truths.

Each law is the registered study's base law (:mod:`tests.studies.continuous_survival_law`) with
declared changes (X6 plan-a2 rev 5, section 4.1), none of them read by the study that chose the
candidate (``continuous-survival-variance``):

* ``rare_cause1`` (cell W1): the cause-1 log hazard's intercept falls by :data:`RARE_SHIFT`, so
  that the control arm, the sparser, counts about 10.6 cause-1 events by the first quartile at
  :math:`n = 1{,}000` (the treated arm about 20); the target times are this law's event-time
  quartiles;
* ``mid_rare_cause1`` (W4): the intercept falls by :data:`MID_RARE_SHIFT`, so that at
  :math:`n = 500` the sparsest cells again count about 10.5 events by the first quartile;
* ``weibull_admin`` (W2): both cause hazards take the Weibull shape :data:`SHAPE` (a steeper early
  hazard), :math:`h_j(u \mid z, x) = k\,u^{k-1} h_j(z, x)`, and every unit is also censored at an
  administrative time drawn uniformly on :data:`ADMIN_WINDOW` (staggered entry); the target times
  are this law's event-time quartiles.  The administrative censoring starts after the first two
  times and touches the upper quartile only: starting it earlier leaves the treated arm fewer than
  seven cause-2 events by the first quartile, where the engine's refusal of an event-free risk
  would truncate the sample;
* ``base`` (W3 at :math:`n = 4{,}000`);
* ``heavier_weights`` (W5, reported): the treatment model's coefficients are
  :data:`HEAVIER_OMEGA`, nearer the bound than the variance study's V2.

The two causes share the shape, so the cumulative hazard is :math:`h\,u^k` and
:math:`F_j(t \mid z, x) = h_j / h \cdot (1 - e^{-h t^k})`; the truth is the base law's quadrature
over :math:`X_3` at :math:`t^k`.  The censoring stays independent of the arm and the covariates,
so every default censoring member holds it.  The efficient standard deviation is the base law's
closed form in the variable :math:`v = u^k` (:meth:`Law.efficiency_sd`).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

import numpy as np
import pandas as pd
from scipy import integrate, stats
from scipy.special import expit, gamma, gammainc

from tests.studies import continuous_survival_law as base

#: W1's fall in the cause-1 log-hazard intercept.
RARE_SHIFT = -1.8
#: W4's fall in the cause-1 log-hazard intercept.
MID_RARE_SHIFT = -1.0
#: The fewest events each arm and cause of a cell must expect by its first quartile, so that the
#: engine's refusal of a risk with no event there (``DataError``) stays below the failure bound
#: (at 7 expected events a Poisson count is 0 with probability 0.0009).
MIN_EXPECTED_EVENTS = 7.0
#: W2's Weibull shape of both cause hazards (below 1: the hazard is highest early).
SHAPE = 0.7
#: W2's window of the uniform administrative censoring time.
ADMIN_WINDOW = (0.4, 2.5)
#: W5's treatment-model coefficients on :math:`(X_1, X_2, X_3)` (V2's were (2, -1, 1.5)).
HEAVIER_OMEGA = (2.2, -1.2, 1.75)


@dataclass(frozen=True)
class Law:
    """One of the study's laws.

    Parameters
    ----------
    name : str
        The law's name.
    cause1_shift : float
        Added to the cause-1 log hazard's intercept.
    omega : tuple of float
        The treatment model's coefficients on :math:`(X_1, X_2, X_3)`.
    shape : float
        The Weibull shape of both cause hazards (1 keeps them constant).
    admin : tuple of float or None
        The window of the uniform administrative censoring time, or ``None``.
    times : tuple of float
        The target times.
    """

    name: str
    cause1_shift: float = 0.0
    omega: tuple[float, float, float] = base.OMEGA
    shape: float = 1.0
    admin: tuple[float, float] | None = None
    times: tuple[float, float, float] = base.TIMES

    def rates(
        self, x1: np.ndarray, x2: np.ndarray, x3: np.ndarray, z: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray]:
        """The cause-hazard scales :math:`(h_1, h_2)` given the arm and the covariates."""
        h1, h2 = base.rates(x1, x2, x3, z)
        return np.asarray(h1 * np.exp(self.cause1_shift), dtype=float), np.asarray(h2, dtype=float)

    def sample(self, n: int, seed: int | np.random.Generator) -> pd.DataFrame:
        """One draw as a frame with ``time``, ``event``, ``Z`` and ``X1`` to ``X4``."""
        rng = np.random.default_rng(seed)
        factor = rng.integers(0, 3, n)
        x1, x2 = (factor == 1).astype(float), (factor == 2).astype(float)
        x3 = rng.normal(size=n)
        w = self.omega
        z = rng.binomial(1, expit(w[0] * x1 + w[1] * x2 + w[2] * x3)).astype(float)
        h1, h2 = self.rates(x1, x2, x3, z)
        event_time = rng.exponential(1.0 / (h1 + h2)) ** (1.0 / self.shape)
        cause = np.where(rng.uniform(size=n) < h1 / (h1 + h2), 1, 2)
        censor_time = rng.exponential(1.0 / base.CENSORING_RATE, size=n)
        if self.admin is not None:
            censor_time = np.minimum(censor_time, rng.uniform(*self.admin, size=n))
        return pd.DataFrame(
            {
                "time": np.minimum(event_time, censor_time),
                "event": np.where(event_time <= censor_time, cause, 0),
                "Z": z,
                "X1": x1,
                "X2": x2,
                "X3": x3,
                "X4": (x3 < 1.0).astype(float),
            }
        )

    def risk(self, z: int, cause: int, t: float) -> float:
        """:math:`E\\,F_j(t \\mid z, X)`, by quadrature over :math:`X_3` split at 1."""
        tk = t**self.shape
        total = 0.0
        for x1, x2 in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):

            def integrand(x3: float, x1: float = x1, x2: float = x2) -> float:
                h1, h2 = self.rates(np.array(x1), np.array(x2), np.array(x3), z)
                h = h1 + h2
                hj = h1 if cause == 1 else h2
                return float(hj / h * (1.0 - np.exp(-h * tk)) * stats.norm.pdf(x3))

            for low, high in ((-12.0, 1.0), (1.0, 12.0)):
                value, _ = integrate.quad(integrand, low, high, epsabs=1e-13, epsrel=1e-12)
                total += value / 3.0
        return total

    def truth(self) -> dict[str, float]:
        """Every arm's risk of each cause at each time, and the risk differences."""
        out: dict[str, float] = {}
        for arm, z in base.ARMS.items():
            for code, cause in base.CAUSES.items():
                for t in self.times:
                    out[base.level_name(arm, cause, t)] = self.risk(z, code, t)
        for cause in base.CAUSES.values():
            for t in self.times:
                out[base.difference_name(cause, t)] = (
                    out[base.level_name("treated", cause, t)]
                    - out[base.level_name("control", cause, t)]
                )
        return out

    def restricted(self, z: int, cause: int | None, tau: float) -> float:
        r""":math:`E \int_0^\tau F_j(t \mid z, X)\,dt`, or the RMST if ``cause`` is ``None``.

        With :math:`\int_0^\tau e^{-h t^k} dt = \Gamma(1/k)\,P(1/k, h \tau^k) / (k\,h^{1/k})`
        (:math:`P` the regularized lower incomplete gamma function), each unit's restricted
        survival is closed, and :math:`\int_0^\tau F_j = (h_j / h)(\tau - \int_0^\tau S)`.
        """
        k = self.shape
        total = 0.0
        for x1, x2 in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):

            def integrand(x3: float, x1: float = x1, x2: float = x2) -> float:
                h1, h2 = self.rates(np.array(x1), np.array(x2), np.array(x3), z)
                h = float(h1 + h2)
                survival = gamma(1.0 / k) * gammainc(1.0 / k, h * tau**k) / (k * h ** (1.0 / k))
                if cause is None:
                    value = survival
                else:
                    hj = float(h1 if cause == 1 else h2)
                    value = hj / h * (tau - survival)
                return float(value * stats.norm.pdf(x3))

            for low, high in ((-12.0, 1.0), (1.0, 12.0)):
                value, _ = integrate.quad(integrand, low, high, epsabs=1e-13, epsrel=1e-12)
                total += value / 3.0
        return total

    def functional_truth(self) -> dict[str, float]:
        """The risk ratios at every time and the restricted means at every time as horizon."""
        risks = self.truth()
        out: dict[str, float] = {}
        for cause in base.CAUSES.values():
            for t in self.times:
                out[ratio_name(cause, t)] = (
                    risks[base.level_name("treated", cause, t)]
                    / risks[base.level_name("control", cause, t)]
                )
        for tau in self.times:
            for code, cause in base.CAUSES.items():
                arms = {arm: self.restricted(z, code, tau) for arm, z in base.ARMS.items()}
                for arm, value in arms.items():
                    out[rmtl_name(arm, cause, tau)] = value
                out[rmtl_difference_name(cause, tau)] = arms["treated"] - arms["control"]
            survival = {arm: self.restricted(z, None, tau) for arm, z in base.ARMS.items()}
            for arm, value in survival.items():
                out[rmst_name(arm, tau)] = value
            out[rmst_difference_name(tau)] = survival["treated"] - survival["control"]
        return out

    def censoring_survival(self, u: np.ndarray) -> np.ndarray:
        """:math:`S_c(u)`: the constant-rate survival times the administrative one."""
        out = np.exp(-base.CENSORING_RATE * u)
        if self.admin is not None:
            low, high = self.admin
            out = out * np.clip((high - u) / (high - low), 0.0, 1.0)
        return out

    def _v_rule(self, t: float, nodes: int) -> tuple[np.ndarray, np.ndarray]:
        """Gauss-Legendre nodes and weights in :math:`v = u^k` over :math:`(0, t^k)`.

        The rule is split where the administrative censoring starts, where :math:`S_c` has a
        kink.
        """
        tk = t**self.shape
        cuts = [0.0, tk]
        if self.admin is not None and self.admin[0] < t:
            cuts = [0.0, self.admin[0] ** self.shape, tk]
        points, weights = [], []
        for low, high in itertools.pairwise(cuts):
            x, w = np.polynomial.legendre.leggauss(nodes)
            points.append((high - low) / 2.0 * (x + 1.0) + low)
            weights.append((high - low) / 2.0 * w)
        return np.concatenate(points), np.concatenate(weights)

    def efficiency_sd(self, cause: int, t: float, nodes: int = 200) -> dict[str, float]:
        r""":math:`\sqrt{E D^2}` of each arm's risk of ``cause`` at ``t`` and of its difference.

        The closed form of :func:`tests.studies.continuous_survival_law.efficiency_sd` in the
        variable :math:`v = u^k`, in which each cause's cumulative hazard is :math:`h_l v`:

        .. math::

            E D_a^2 = \operatorname{Var} F_j(t \mid a, X) + E_X \frac{1}{\pi_a(X)}
            \int_0^{t^k} \sum_l h_l\, c_l(v)^2\, \frac{e^{-h v}}{S_c(v^{1/k})}\, dv,
            \qquad c_l(v) = 1\{l = j\} - \frac{h_j}{h}\left(1 - e^{-h (t^k - v)}\right).
        """
        x3, w3 = base._x3_rule(nodes)
        v, wv = self._v_rule(t, nodes)
        tk = t**self.shape
        censoring = self.censoring_survival(v ** (1.0 / self.shape))
        weights = np.concatenate([w3 / 3.0] * 3)
        martingale: dict[int, float] = {}
        level: dict[int, np.ndarray] = {}
        for z in (0, 1):
            totals, levels = [], []
            for x1, x2 in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
                h1, h2 = self.rates(np.full_like(x3, x1), np.full_like(x3, x2), x3, z)
                h = h1 + h2
                hj = h1 if cause == 1 else h2
                p1 = expit(self.omega[0] * x1 + self.omega[1] * x2 + self.omega[2] * x3)
                pi = p1 if z == 1 else 1.0 - p1
                g = (hj / h)[:, None] * (1.0 - np.exp(-h[:, None] * (tk - v[None, :])))
                terms = hj[:, None] * (1.0 - g) ** 2 + (h - hj)[:, None] * g**2
                ratio = np.exp(-h[:, None] * v[None, :]) / censoring[None, :]
                totals.append((terms * ratio) @ wv / pi)
                levels.append(hj / h * (1.0 - np.exp(-h * tk)))
            martingale[z] = float(weights @ np.concatenate(totals))
            level[z] = np.concatenate(levels)

        def variance(values: np.ndarray) -> float:
            mean = float(weights @ values)
            return float(weights @ (values - mean) ** 2)

        return {
            "treated": float(np.sqrt(variance(level[1]) + martingale[1])),
            "control": float(np.sqrt(variance(level[0]) + martingale[0])),
            "difference": float(
                np.sqrt(variance(level[1] - level[0]) + martingale[1] + martingale[0])
            ),
        }

    def expected_events(self, n: int, t: float, draws: int = 400_000, seed: int = 7) -> dict:
        """Each ``(arm, cause)``'s expected count of observed events by ``t`` among ``n`` units.

        From one fixed-seed draw of ``draws`` units; the design test reads it against
        :data:`MIN_EXPECTED_EVENTS` at each cell's first target time.
        """
        frame = self.sample(draws, seed)
        early = (frame["time"] <= t).to_numpy()
        return {
            (z, cause): float(
                n
                * np.mean(
                    early & (frame["Z"] == z).to_numpy() & (frame["event"] == cause).to_numpy()
                )
            )
            for z in (0, 1)
            for cause in (1, 2)
        }

    def event_time_quartiles(self, n: int = 2_000_000, seed: int = 2026912051) -> tuple[float, ...]:
        """The quartiles of the observed event times, from one large draw, to two decimals."""
        frame = self.sample(n, seed)
        observed = frame.loc[frame["event"] > 0, "time"].to_numpy()
        return tuple(float(v) for v in np.round(np.quantile(observed, [0.25, 0.5, 0.75]), 2))


def ratio_name(cause: str, t: float) -> str:
    """The engine's name of one cause's risk ratio at one time."""
    return f"rr_regimen[treated vs control, {cause} @ t={t:g}]"


def rmtl_name(arm: str, cause: str, tau: float) -> str:
    """The engine's name of an arm's RMTL of one cause."""
    return f"rmtl_regimen[{arm}, {cause} @ t={tau:g}]"


def rmtl_difference_name(cause: str, tau: float) -> str:
    """The engine's name of one cause's RMTL difference."""
    return f"rmtl_regimen[treated vs control, {cause} @ t={tau:g}]"


def rmst_name(arm: str, tau: float) -> str:
    """The engine's name of an arm's RMST."""
    return f"rmst_regimen[{arm} @ t={tau:g}]"


def rmst_difference_name(tau: float) -> str:
    """The engine's name of the RMST difference."""
    return f"rmst_regimen[treated vs control @ t={tau:g}]"


#: W1's target times: :meth:`Law.event_time_quartiles` of ``rare_cause1``, checked by
#: the design test.
RARE_TIMES = (0.7, 1.77, 3.75)
#: W4's target times: :meth:`Law.event_time_quartiles` of ``mid_rare_cause1``.
MID_RARE_TIMES = (0.63, 1.57, 3.25)
#: W2's target times: :meth:`Law.event_time_quartiles` of ``weibull_admin``.
WEIBULL_TIMES = (0.12, 0.36, 0.77)

LAWS: Mapping[str, Law] = {
    "base": Law("base"),
    "rare_cause1": Law("rare_cause1", cause1_shift=RARE_SHIFT, times=RARE_TIMES),
    "mid_rare_cause1": Law("mid_rare_cause1", cause1_shift=MID_RARE_SHIFT, times=MID_RARE_TIMES),
    "weibull_admin": Law("weibull_admin", shape=SHAPE, admin=ADMIN_WINDOW, times=WEIBULL_TIMES),
    "heavier_weights": Law("heavier_weights", omega=HEAVIER_OMEGA),
}


@cache
def truth(name: str) -> dict[str, float]:
    """The truths of law ``name``, keyed by the engine's parameter names."""
    return LAWS[name].truth()


@cache
def all_truths(name: str) -> dict[str, float]:
    """Every target of law ``name``: the risks and differences, then the functionals."""
    return {**truth(name), **LAWS[name].functional_truth()}


@cache
def efficiency(name: str) -> dict[str, float]:
    """The efficient standard deviation of every risk and difference of law ``name``."""
    law = LAWS[name]
    out: dict[str, float] = {}
    for code, cause in base.CAUSES.items():
        for t in law.times:
            sd = law.efficiency_sd(code, t)
            out[base.level_name("treated", cause, t)] = sd["treated"]
            out[base.level_name("control", cause, t)] = sd["control"]
            out[base.difference_name(cause, t)] = sd["difference"]
    return out


def time_index(name: str, target: str) -> int:
    """The index (0, 1 or 2) of the target time or horizon ``target`` reads in law ``name``."""
    for index, t in enumerate(LAWS[name].times):
        if target.endswith(f"@ t={t:g}]"):
            return index
    raise KeyError(target)


def kind(target: str) -> str:
    """``"risk"``, ``"difference"``, ``"ratio"``, ``"rmtl"`` or ``"rmst"``."""
    head = target.split("[", 1)[0]
    return {"cif_regimen": "risk", "ate_regimen": "difference", "rr_regimen": "ratio"}.get(
        head, head.removesuffix("_regimen")
    )


def first_quartile(name: str) -> tuple[str, ...]:
    """The six risks and differences at law ``name``'s first target time."""
    return tuple(key for key in truth(name) if time_index(name, key) == 0)
