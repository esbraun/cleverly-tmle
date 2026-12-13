r"""Laws and exact truths of ``cumulative-bound-rate`` (X164-F5 plan section 4).

**Law ``law5``** (X164 alarm A1, ``probes/_law5.py`` in the plans repository), five nodes, a
repeated binary outcome, :math:`W \sim N(0, 1)`, and for :math:`t = 1, \dots, 5` with
:math:`Y_0 = A_0 = 0`:

* :math:`L_t \sim \mathrm{Bern}(\mathrm{expit}(0.3 W + 0.6 Y_{t-1} - 0.4 A_{t-1} - 0.2))`;
* :math:`A_t \sim \mathrm{Bern}(g_t)`, :math:`g_t = \mathrm{clip}(\mathrm{expit}(c + 0.5 L_t
  + 0.4 A_{t-1} + s W), f, 1 - f)`;
* retention :math:`C_t \sim \mathrm{Bern}(1 - \mathrm{expit}(-3 + 0.5 L_t))`;
* :math:`Y_t \sim \mathrm{Bern}(\mathrm{expit}(-0.5 + 0.8 A_t + 0.5 L_t + 0.9 Y_{t-1}
  + 0.3 W))`.

``law5`` has :math:`c = -0.2`, :math:`s = -0.3` and :math:`f = 0.1`, the A1 law exactly: one A1 draw and one draw
here from the same seed are the same frame.  After censoring ``L``, ``A`` and ``Y`` are missing
and ``C`` is 0.

**Law ``law5_nv``** (the near-violation variant) keeps every factor but :math:`g_t`, and puts
the per-step floor at :math:`f = 0.06`, with :math:`c = 0.6` and :math:`s = -0.6`.  The plan fixes
only the floor (:math:`\delta = 0.06^5 \approx 7.8 \times 10^{-7}`); the intercept and slope are
this module's choice, and they are what make the bound bind.  Under ``law5`` the clip at 0.1 is
never met (it needs :math:`|W| > 6`).  Here the floor of :math:`1 - g_t` is met on the units with
:math:`W` below about :math:`-2.75` (:math:`L_t = 1`) or :math:`-3.6` (:math:`L_t = 0`)
while they follow ``never``, and most units follow ``never`` with a per-step probability near 0.3, so
about 0.6% of units follow ``never`` to the horizon and, among those followers, about 19% have a
true cumulative probability below the rate's bound at ``n = 8,000`` (0.0062) and 8% below it at
``n = 32,000`` (0.0027): the bound binds in every cell of this law, and the study's clipped
share records it (:data:`G_INTERCEPT`, :data:`G_SLOPE`, :data:`G_FLOOR`).  A steeper slope with
the A1 intercept does not do this: units at the floor almost never follow, so the followers keep
large cumulative probabilities.

**Truth.** A static regimen never draws from :math:`g`, so both laws share their truths.  The
mean of :math:`Y_t` under ``always`` or ``never`` is a one-dimensional integral over :math:`W`
of a recursion in :math:`P(Y_{t-1} = 1 \mid W)` and :math:`L_t`, computed here by 120-node
Gauss-Hermite quadrature (``review-probes/truth_exact.py`` of the plans repository):
:func:`truths`.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Final

import numpy as np
import pandas as pd

#: The horizon: five treatment nodes, one outcome per node.
HORIZON: Final[int] = 5
#: The laws, by name.
LAWS: Final[tuple[str, ...]] = ("law5", "law5_nv")
#: The treatment model's intercept and :math:`W` slope, by law.
G_INTERCEPT: Final[Mapping[str, float]] = {"law5": -0.2, "law5_nv": 0.6}
G_SLOPE: Final[Mapping[str, float]] = {"law5": -0.3, "law5_nv": -0.6}
#: The per-step treatment probability floor (and one minus its ceiling), by law.
G_FLOOR: Final[Mapping[str, float]] = {"law5": 0.1, "law5_nv": 0.06}
#: The regimens every fit targets, and the reference of the contrast.
REGIMENS: Final[Mapping[str, int]] = {"always": 1, "never": 0}
REFERENCE: Final[str] = "never"
#: The two estimands every gate reads, at the horizon.
NEVER: Final[str] = f"ey_regimen[never @ t={HORIZON}]"
CONTRAST: Final[str] = f"ate_regimen[always vs never @ t={HORIZON}]"
ESTIMANDS: Final[tuple[str, ...]] = (NEVER, CONTRAST)
#: Gauss-Hermite nodes of the truth.
QUADRATURE_NODES: Final[int] = 120


def expit(x: np.ndarray | float) -> np.ndarray:
    """The logistic function."""
    return np.asarray(1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float))))


def _treatment(law: str, l: np.ndarray, a_prev: np.ndarray, w: np.ndarray) -> np.ndarray:
    floor = G_FLOOR[law]
    return np.clip(
        expit(G_INTERCEPT[law] + 0.5 * l + 0.4 * a_prev + G_SLOPE[law] * w), floor, 1.0 - floor
    )


def _retention(l: np.ndarray) -> np.ndarray:
    return 1.0 - expit(-3.0 + 0.5 * l)


def draw(law: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``law`` of ``n`` rows from ``seed``.

    Parameters
    ----------
    law : str
        One of :data:`LAWS`.
    n : int
        Rows.
    seed : int
        The generator's seed (``numpy.random.default_rng``).

    Returns
    -------
    pandas.DataFrame
        ``W``, then ``L_t``, ``A_t``, ``C_t``, ``Y_t`` for each node, in the A1 column order.
    """
    if law not in LAWS:
        raise KeyError(f"no law {law!r}; the laws are {LAWS}")
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n)
    y_prev = np.zeros(n)
    a_prev = np.zeros(n)
    alive = np.ones(n, dtype=bool)
    columns: dict[str, np.ndarray] = {"W": w}
    for t in range(1, HORIZON + 1):
        l = rng.binomial(1, expit(0.3 * w + 0.6 * y_prev - 0.4 * a_prev - 0.2)).astype(float)
        a = rng.binomial(1, _treatment(law, l, a_prev, w)).astype(float)
        y = rng.binomial(1, expit(-0.5 + 0.8 * a + 0.5 * l + 0.9 * y_prev + 0.3 * w)).astype(float)
        columns[f"L{t}"] = np.where(alive, l, np.nan)
        columns[f"A{t}"] = np.where(alive, a, np.nan)
        keep = rng.binomial(1, _retention(l)).astype(bool) & alive
        columns[f"C{t}"] = np.where(alive, keep.astype(float), 0.0)
        alive = keep
        columns[f"Y{t}"] = np.where(alive, y, np.nan)
        y_prev, a_prev = y, a
    return pd.DataFrame(columns)


def roles() -> dict[str, list[str] | list[list[str]]]:
    """The column roles of a fit: treatment, baseline, time-varying and censoring nodes."""
    return {
        "treatment": [f"A{t}" for t in range(1, HORIZON + 1)],
        "baseline": ["W"],
        "time_varying": [[f"L{t}"] for t in range(1, HORIZON + 1)],
        "censoring": [f"C{t}" for t in range(1, HORIZON + 1)],
    }


def outcome_columns() -> list[str]:
    """The repeated outcome's columns, one per node."""
    return [f"Y{t}" for t in range(1, HORIZON + 1)]


def true_cumulative(law: str, frame: pd.DataFrame, regimen: str) -> np.ndarray:
    """The true cumulative probability of following ``regimen`` and staying, on its followers.

    Parameters
    ----------
    law : str
        The law ``frame`` was drawn from.
    frame : pandas.DataFrame
        A sample of :func:`draw`.
    regimen : str
        ``"always"`` or ``"never"``.

    Returns
    -------
    numpy.ndarray
        The product over the five nodes of the probability of the regimen's treatment and of
        retention, on the rows that followed the regimen and stayed to the horizon.
    """
    a_star = float(REGIMENS[regimen])
    w = frame["W"].to_numpy()
    a_prev = np.zeros(len(frame))
    cumulative = np.ones(len(frame))
    follow = np.ones(len(frame), dtype=bool)
    for t in range(1, HORIZON + 1):
        l = np.nan_to_num(frame[f"L{t}"].to_numpy())
        g = _treatment(law, l, a_prev, w)
        cumulative = cumulative * (g if a_star else 1.0 - g) * _retention(l)
        follow &= (frame[f"A{t}"].to_numpy() == a_star) & (frame[f"C{t}"].to_numpy() == 1)
        a_prev = np.full(len(frame), a_star)
    return cumulative[follow]


def _regimen_means(a: int) -> list[float]:
    """The mean of :math:`Y_t` under the static regimen ``a`` at every node, by quadrature."""
    x, weights = np.polynomial.hermite_e.hermegauss(QUADRATURE_NODES)
    weights = weights / weights.sum()
    p_y = np.zeros_like(x)
    a_prev = 0.0
    out = []
    for _ in range(HORIZON):
        total = np.zeros_like(x)
        for y_prev, p in ((1.0, p_y), (0.0, 1.0 - p_y)):
            p_l = expit(0.3 * x + 0.6 * y_prev - 0.4 * a_prev - 0.2)
            for l, p_given in ((1.0, p_l), (0.0, 1.0 - p_l)):
                total += p * p_given * expit(-0.5 + 0.8 * a + 0.5 * l + 0.9 * y_prev + 0.3 * x)
        p_y = total
        a_prev = float(a)
        out.append(float((weights * p_y).sum()))
    return out


@functools.cache
def truths() -> dict[str, float]:
    """Every regimen mean and contrast at every node, exact to quadrature (both laws)."""
    always, never = _regimen_means(1), _regimen_means(0)
    out: dict[str, float] = {}
    for t in range(1, HORIZON + 1):
        out[f"ey_regimen[always @ t={t}]"] = always[t - 1]
        out[f"ey_regimen[never @ t={t}]"] = never[t - 1]
        out[f"ate_regimen[always vs never @ t={t}]"] = always[t - 1] - never[t - 1]
    return out
