r"""The longitudinal laws of X132 Part B's pilot P0-B (plan B section 5.1, plans repository).

Three nodes, a baseline covariate ``W`` and a time-varying ``L_t`` before each binary treatment
``A_t``, dropout ``C_t`` after each treatment (``C_t = 1`` stays), and a continuous outcome after
the last node:

- ``L_1 ~ N(0, 1)``, ``L_{t+1} = 0.5 L_t + 0.7 A_t + e``;
- ``A_t ~ Bernoulli(expit(beta_0 + beta_1 L_t + 0.6 A_{t-1}))``, ``beta_0 = -0.3``,
  ``beta_1 = 1.2`` (the prototype's law, ``prototype-B/cum.py``);
- ``C_t ~ Bernoulli(expit(2 - 0.5 L_t + 0.5 A_t))``;
- ``Y = 0.5 L_4 + A_3 + 0.3 W + e``.

=====  ===========================================================  ==============================
law    change from LB0                                              role
=====  ===========================================================  ==============================
LB0    none                                                         size, false alarm
LB1    node 2 adds ``d L_2 A_1`` (P0-B's ladder of ``d``)           per-node and cumulative
                                                                    detection, slope near 1
LB3    ``beta_0 = -1.5``                                            size with heavy weights
LB3s   ``beta_1 = 2.5``                                             redraw size on steep scores
LB4    node 2 adds ``c L_1`` (P0-B's ladder of ``c``)               cumulative detection only
=====  ===========================================================  ==============================

:func:`simulate` returns the frame and the true factors at each row's observed history, the
arrays ``treatment_probabilities=`` and ``censoring_probabilities=`` of
:meth:`~cleverly.longitudinal.LTMLE.fit` declare (an oracle fit). A row's factor after it left
holds a placeholder the fit never reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit

NODES: Final[int] = 3
N: Final[int] = 2_000
BETA_0: Final[float] = -0.3
BETA_1: Final[float] = 1.2
LAG: Final[float] = 0.6
#: P0-B's ladders: LB1's interaction ``d`` and LB4's lagged coefficient ``c``.
LB1_LADDER: Final[tuple[float, ...]] = (-1.0, -1.5, -2.0)
LB4_LADDER: Final[tuple[float, ...]] = (-1.0, -1.5, -2.0)
TREATMENT: Final[tuple[str, ...]] = tuple(f"A{t}" for t in range(1, NODES + 1))
CENSORING: Final[tuple[str, ...]] = tuple(f"C{t}" for t in range(1, NODES + 1))
TIME_VARYING: Final[tuple[str, ...]] = tuple(f"L{t}" for t in range(1, NODES + 1))
COLUMNS: Final[dict[str, Any]] = {
    "outcome": "Y",
    "treatment": list(TREATMENT),
    "baseline": ["W"],
    "time_varying": [[name] for name in TIME_VARYING],
    "censoring": list(CENSORING),
}
REGIMENS: Final[dict[str, int]] = {"always": 1, "never": 0}
#: The bounds every fit uses: low enough that no declared cumulative factor is moved.
G_BOUNDS: Final[tuple[float, float]] = (1e-6, 1.0)
#: The outcome bounds a cross-fitted fit declares: far outside ``Y``'s range under every law
#: (``|Y| < 8`` in 10^6 draws of LB0, LB3 and LB4), so no prediction is clipped.
Q_BOUNDS: Final[tuple[float, float]] = (-25.0, 25.0)


@dataclass(frozen=True)
class Law:
    """One law's constants.

    Parameters
    ----------
    name : str
        The law.
    beta_0 : float
        The treatment intercept.
    beta_1 : float
        The coefficient of ``L_t``.
    interaction : float
        LB1's ``d``: node 2's coefficient of ``L_2 A_1``.
    lagged : float
        LB4's ``c``: node 2's coefficient of ``L_1``.
    """

    name: str
    beta_0: float = BETA_0
    beta_1: float = BETA_1
    interaction: float = 0.0
    lagged: float = 0.0


def law(name: str, value: float | None = None) -> Law:
    """The constants of law ``name``; ``value`` is LB1's ``d`` or LB4's ``c``."""
    if name == "LB0":
        return Law("LB0")
    if name == "LB1":
        return Law("LB1", interaction=float(LB1_LADDER[0] if value is None else value))
    if name == "LB3":
        return Law("LB3", beta_0=-1.5)
    if name == "LB3s":
        return Law("LB3s", beta_1=2.5)
    if name == "LB4":
        return Law("LB4", lagged=float(LB4_LADDER[0] if value is None else value))
    raise ValueError(f"unknown law {name!r}")


def treatment_score(spec: Law, t: int, l_now: Any, l_first: Any, a_before: Any) -> Any:
    """``P(A_t = 1 | H_t)``."""
    eta = spec.beta_0 + spec.beta_1 * l_now + LAG * a_before
    if t == 2:
        eta = eta + spec.interaction * l_now * a_before + spec.lagged * l_first
    return expit(eta)


def retention_score(l_now: Any, a_now: Any) -> Any:
    """``P(C_t = 1 | H_t, A_t)``."""
    return expit(2.0 - 0.5 * l_now + 0.5 * a_now)


def simulate(spec: Law, n: int, seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One sample: the frame, and the true treatment and retention factors, each ``(n, 3)``."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    l_now = rng.normal(size=n)
    l_first = l_now.copy()
    a_before = np.zeros(n)
    here = np.ones(n, dtype=bool)
    columns: dict[str, np.ndarray] = {"W": w}
    g = np.full((n, NODES), 0.5)
    r = np.ones((n, NODES))
    for t in range(1, NODES + 1):
        score = treatment_score(spec, t, l_now, l_first, a_before)
        a = (rng.random(n) < score).astype(float)
        keep = retention_score(l_now, a)
        stays = rng.random(n) < keep
        g[:, t - 1] = np.where(here, score, 0.5)
        r[:, t - 1] = np.where(here, keep, 1.0)
        columns[f"L{t}"] = np.where(here, l_now, np.nan)
        columns[f"A{t}"] = np.where(here, a, np.nan)
        columns[f"C{t}"] = np.where(here, stays.astype(float), np.nan)
        here = here & stays
        l_now = 0.5 * l_now + 0.7 * a + rng.normal(size=n)
        a_before = a
    y = 0.5 * l_now + a_before + 0.3 * w + rng.normal(size=n)
    columns["Y"] = np.where(here, y, np.nan)
    order = ["W"] + [c for t in range(1, NODES + 1) for c in (f"L{t}", f"A{t}", f"C{t}")] + ["Y"]
    return pd.DataFrame({name: columns[name] for name in order}), g, r


__all__ = [
    "COLUMNS",
    "G_BOUNDS",
    "LB1_LADDER",
    "LB4_LADDER",
    "NODES",
    "Q_BOUNDS",
    "REGIMENS",
    "Law",
    "N",
    "law",
    "retention_score",
    "simulate",
    "treatment_score",
]
