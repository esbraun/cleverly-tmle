r"""Oracle laws of the X132 Part C pilot P0-C (plan C section 5.2, plans repository).

**The survival law** (law CS of :mod:`tests.studies.continuous_survival_law` with its own
treatment and censoring coefficients). Given :math:`(A, X)` the two causes have constant
hazards :math:`h_1, h_2` (:func:`~tests.studies.continuous_survival_law.rates`), censoring has
the constant hazard :math:`c = c_0 \exp(\gamma_3 X_3 + \gamma_A A)`, and
:math:`A \sim \operatorname{Bern}\{\operatorname{expit}(\alpha + \omega \cdot X)\}`. Every time
is rounded up to a multiple of :data:`CELL` (:math:`\delta`), so events and censorings tie.

**Its exact crude censoring hazard.** With :math:`h = h_1 + h_2` and :math:`q = 1 -
e^{-(h + c)\delta}`, a unit at risk at the start of a cell has its event first in the cell with
probability :math:`h q / (h + c)` and its censoring first with :math:`c q / (h + c)`. The engine
orders an event before a tied censoring and leaves a unit out of its own censoring risk set at
its event time, so the censoring hazard of a cell is

.. math::

    \lambda = \frac{c q / (h + c)}{1 - h q / (h + c)},

the same in every cell, and the inclusive retention through cell :math:`j` is
:math:`(1 - \lambda)^j`. :func:`oracle_record` gives the record fields a fit holds, at these
values: the propensity, the retention at every grid time, before each target time and before
each row's own time at both arms, and the streamed censoring steps of
:class:`~cleverly.survival._censoring_steps.StepRecorder`. The grid is the fit's: the distinct
observed times up to the last target time.

**Variants** (:data:`SURVIVAL_LAWS`): ``"ties"`` the base law; ``"heavy"`` a near-positivity
treatment law whose 99th percentile of :math:`1/(\pi S_c)` at the last target time exceeds 50
in the median over draws at ``n = 4000`` (single draws range from about 43 to 87; plan C 5.2's
above-cap row); ``"floor"`` mild censoring with the fit's floor binding on a few percent of the
known rows (the band row); ``"censor"`` heavy censoring, where some known rows have a small
:math:`S_c` above the floor (review C, MA1); ``"coarse"`` the base law on cells of width 0.29 (eight to the
last target time) with doubled censoring, where a cell's censoring hazard is about 0.1, so a
wrong tie rule moves the cumulative members (X132 Part C's tie seam; at the base law's cells
the bias each event row adds is about its cell's hazard, 0.005, too small to see).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit

from cleverly.survival._censoring_steps import StepRecorder
from tests.studies import continuous_survival_law as cs_law

#: The width of a time cell; every time is rounded up to a multiple of it.
CELL: Final = 0.02
#: The target times of the readings (law CS's quartiles of the event times).
HORIZONS: Final[tuple[float, ...]] = cs_law.TIMES
#: The baseline covariates.
BASELINE: Final[tuple[str, ...]] = ("X1", "X2", "X3")


@dataclass(frozen=True)
class SurvivalLaw:
    """One survival variant: treatment intercept and slopes, censoring base and slopes."""

    name: str
    alpha: float
    omega: tuple[float, float, float]
    c0: float
    gamma_x3: float
    gamma_a: float
    #: A declared floor on :math:`\pi S_c` (``g_bounds``), else the default.
    floor: float | None = None
    #: The width of its time cells.
    cell: float = CELL


SURVIVAL_LAWS: Final[dict[str, SurvivalLaw]] = {
    law.name: law
    for law in (
        SurvivalLaw("ties", 0.0, (1.0, -1.0, 1.0), 0.15, 0.5, 0.5),
        SurvivalLaw("heavy", -0.5, (3.0, -1.0, 1.8), 0.45, 0.7, 0.6),
        SurvivalLaw("floor", -0.5, (2.5, -1.0, 1.6), 0.50, 0.5, 0.5, floor=0.06),
        SurvivalLaw("censor", 0.0, (1.0, -1.0, 1.0), 0.60, 0.9, 0.6),
        SurvivalLaw("coarse", 0.0, (1.0, -1.0, 1.0), 0.30, 0.5, 0.5, cell=0.29),
    )
}


def _cells(t: np.ndarray, width: float = CELL) -> np.ndarray:
    """The cell index of each time, rounded up (a time in ``((j - 1) delta, j delta]``)."""
    return np.ceil(np.round(np.asarray(t, dtype=float) / width, 9)).astype(np.int64)


def survival_draw(law: str, n: int, seed: int, *, tied: bool = True) -> dict[str, Any]:
    """One data set of a survival variant with its true per-row quantities.

    ``tied=False`` keeps the continuous times (for the timing fits, whose stored steps then
    grow past the cap as a real data set's do); the oracle record needs the tied times.
    """
    spec = SURVIVAL_LAWS[law]
    rng = np.random.default_rng(seed)
    level = rng.integers(0, 3, size=n)
    x1 = (level == 1).astype(float)
    x2 = (level == 2).astype(float)
    x3 = rng.normal(size=n)
    w = spec.omega
    p1 = expit(spec.alpha + w[0] * x1 + w[1] * x2 + w[2] * x3)
    a = rng.binomial(1, p1)
    hazards = {}
    lam = {}
    for arm in (0, 1):
        h1, h2 = cs_law.rates(x1, x2, x3, float(arm))
        c = spec.c0 * np.exp(spec.gamma_x3 * x3 + spec.gamma_a * arm)
        h = h1 + h2
        q = 1.0 - np.exp(-(h + c) * spec.cell)
        lam[arm] = (c * q / (h + c)) / (1.0 - h * q / (h + c))
        hazards[arm] = (h1, h2, c)
    h1, h2, c = (np.where(a == 1, hazards[1][k], hazards[0][k]) for k in range(3))
    event_time = rng.exponential(1.0 / (h1 + h2))
    cause = np.where(rng.random(n) < h1 / (h1 + h2), 1, 2)
    censor_time = rng.exponential(1.0 / c)
    t_cell = _cells(event_time, spec.cell)
    c_cell = _cells(censor_time, spec.cell)
    # The event comes first on a tie of cells (the engine's order), as it does in continuous
    # time when the event time is the smaller one; otherwise the earlier cell decides.
    event = (t_cell < c_cell) | ((t_cell == c_cell) & (event_time <= censor_time))
    cell = np.where(event, t_cell, c_cell)
    if not tied:
        event = event_time <= censor_time
        time_ = np.minimum(event_time, censor_time)
    else:
        time_ = cell * spec.cell
    return {
        "law": law,
        "tied": tied,
        "x": np.column_stack([x1, x2, x3]),
        "arm": a.astype(np.int64),
        "p1": p1,
        "cell": cell,
        "time": time_,
        "event": np.where(event, cause, 0).astype(np.int64),
        "lam": np.column_stack([lam[0], lam[1]]),
    }


def oracle_record(drawn: dict[str, Any], floor: float, *, cap: bool = True) -> SimpleNamespace:
    """The record a fit holds, at the true propensity and censoring retention.

    ``cap=False`` drops the per-step weights, as a fit above
    :data:`~cleverly.survival._censoring_steps.PAIR_CAP` does (the endpoint redraw).
    """
    if not drawn["tied"]:
        raise ValueError("the oracle record needs the tied times")
    a, cell, event = drawn["arm"], drawn["cell"], drawn["event"]
    width = SURVIVAL_LAWS[drawn["law"]].cell
    n = a.size
    last = _cells(np.array([HORIZONS[-1]]), width)[0]
    grid_cells = np.unique(cell[cell <= last])
    grid = grid_cells * width
    keep = 1.0 - drawn["lam"]  # (n, 2)
    retention = np.stack([keep[:, arm, None] ** grid_cells[None, :] for arm in (0, 1)])
    recorder = StepRecorder(a, drawn["time"], event, grid, drawn["p1"], floor, HORIZONS[-1])
    recorder.first(0, n, retention)
    recorder.set_edges()
    recorder.second(0, n, retention)
    steps = recorder.build()
    if not cap:
        from dataclasses import replace

        steps = replace(steps, omega=None, offsets=None)
    targets = _cells(np.asarray(HORIZONS), width)
    # Before a target time: the cells strictly before the target's own cell.
    before = np.stack([keep[:, arm, None] ** (targets[None, :] - 1) for arm in (0, 1)])
    own_cell = np.minimum(cell, last)
    at_time = {arm: keep[:, arm] ** (own_cell - 1) for arm in (0, 1)}
    rows = np.arange(n)
    stack = np.column_stack([at_time[0], at_time[1]])
    return SimpleNamespace(
        arm=a,
        p1=drawn["p1"],
        retention_before=before,
        retention_at_time=stack[rows, a],
        retention_at_time_other=stack[rows, 1 - a],
        weight_floor=float(floor),
        cross_fitted=True,
        censoring_steps=steps,
    )


def survival_floor(n: int) -> float:
    """The fit's default floor on :math:`\\pi S_c` (``g_bounds="auto"``)."""
    return float(5.0 / (np.sqrt(n) * np.log(n)))


def oracle_survival(
    drawn: dict[str, Any], seed: int, *, cap: bool = True, floor: float | None = None
) -> SimpleNamespace:
    """A stand-in fit the shipped readings take: the record at the truth and the data."""
    n = drawn["arm"].size
    if floor is None:
        floor = SURVIVAL_LAWS[drawn["law"]].floor or survival_floor(n)
    record = oracle_record(drawn, floor, cap=cap)
    data = SimpleNamespace(
        time=drawn["time"],
        event=drawn["event"].astype(float),
        names=("time", "event", "A"),
        baseline=drawn["x"],
        baseline_names=BASELINE,
        n=n,
    )
    return SimpleNamespace(
        record=record,
        data=data,
        arms=("control", "treated"),
        horizons=HORIZONS,
        backend=None,
        estimator=SimpleNamespace(random_state=seed),
        assessment_family="continuous_survival",
    )


def weight_tail(drawn: dict[str, Any], floor: float, quantile: float = 0.99) -> float:
    """The ``quantile`` of :math:`1/\\max(\\pi(A) S_c(t^-), f)` at the last target time over
    the rows still followed there (the heavy law's criterion)."""
    record = oracle_record(drawn, floor)
    pi = np.where(drawn["arm"] == 1, drawn["p1"], 1.0 - drawn["p1"])
    s = record.retention_before[drawn["arm"], np.arange(pi.size), -1]
    followed = drawn["time"] >= HORIZONS[-1]
    return float(np.quantile(1.0 / np.maximum(pi * s, floor)[followed], quantile))


def frame(drawn: dict[str, Any]) -> pd.DataFrame:
    """The data set as the estimator reads it (for the timing fits)."""
    x = drawn["x"]
    return pd.DataFrame(
        {
            "time": drawn["time"],
            "event": drawn["event"],
            "A": drawn["arm"],
            "X1": x[:, 0],
            "X2": x[:, 1],
            "X3": x[:, 2],
        }
    )
