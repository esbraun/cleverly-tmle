"""The core-seconds one fit of a default-library candidate costs, by rows and design width.

:func:`cleverly.learners.library.default_library` is the only learner code whose cost the
package states: a learner the user passes is the user's, and nothing here prices it.  Each
member's single-thread CPU time is modelled as ``c * rows**a * width**b``, optionally with a
``rows x width`` interaction on the log scale, fitted per (member, task) on the calibration
grid of the X138 probe ``p02_calibrate.py`` (cleverly-beta-plans ``rows/X138/``) and accepted
on held-out fits at 90,000 rows.  The lasso's own cross-validation is part of its member's
cost.  Prediction time is left out.

A stated cost is an estimate for planning, not a measurement: :data:`SPREAD` widens the point
estimate by the calibration's accepted error (a factor of 1.5) times a declared factor of 2 for
other hardware, which no run has measured.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

#: The default library's members, by the names :func:`default_library` gives them.
DEFAULT_MEMBERS: tuple[str, ...] = ("hist_gradient_boosting", "random_forest", "lasso")

#: The factor a stated range spans on each side of its point estimate.
SPREAD = 3.0

#: The largest training rows and design width the calibration's acceptance fits reached; a fit
#: beyond either is priced by extrapolation, and the record says so.
CALIBRATED_ROWS = 90_000
CALIBRATED_WIDTH = 355


#: A design's columns by class: ``(binary, coded, continuous)``; a mean over designs can be
#: fractional.
Shape = tuple[float, float, float]

#: Distinct values are counted up to this cap: a column with 2 is binary (a constant column
#: too), 3 to 32 coded, more than 32 continuous.
DISTINCT_CAP = 33

#: The fewest and most training rows the calibration grid reached; a fit outside is priced by
#: extrapolation, and the record says so.
CALIBRATED_MIN_ROWS = 500


def column_class(column: Any) -> int:
    """The class of one design column: 0 binary, 1 coded, 2 continuous.

    Parameters
    ----------
    column : array-like
        One column's values.

    Returns
    -------
    int
        The index into :data:`Shape`.
    """
    import numpy as np

    values = np.asarray(column).ravel()
    # A prefix with more than 32 distinct values settles the class without sorting the rest.
    if (
        values.size > 4 * DISTINCT_CAP
        and np.unique(values[: 64 * DISTINCT_CAP]).size >= DISTINCT_CAP
    ):
        return 2
    distinct = np.unique(values).size
    return 0 if distinct <= 2 else 1 if distinct < DISTINCT_CAP else 2


def design_shape(x: Any) -> Shape:
    """The ``(binary, coded, continuous)`` column counts of a design matrix.

    Parameters
    ----------
    x : array-like of shape (n, p)
        The design.

    Returns
    -------
    Shape
        The counts.
    """
    import numpy as np

    array = np.asarray(x)
    if array.ndim == 1:
        array = array[:, None]
    counts = [0, 0, 0]
    for j in range(array.shape[1]):
        counts[column_class(array[:, j])] += 1
    return float(counts[0]), float(counts[1]), float(counts[2])


def add_shapes(*shapes: Shape) -> Shape:
    """The column counts of designs stacked side by side."""
    return (
        sum(s[0] for s in shapes),
        sum(s[1] for s in shapes),
        sum(s[2] for s in shapes),
    )


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


@dataclass(frozen=True)
class Additive:
    """Form (A): a fixed cost plus a cost per column class, with a common width penalty.

    ``s = exp(f0 + f1 log n) + w**(beta - 1) * sum_j w_j exp(g0_j + g1_j log n)`` over the
    classes ``j`` in :data:`Shape` order, ``w`` the total width.

    Parameters
    ----------
    f0, f1 : float
        The fixed cost's intercept and rows exponent.
    beta : float
        The width exponent (``beta < 1``: wider designs cost less per column).
    g0, g1 : tuple of float
        Per class, the intercept and rows exponent of one column's cost.
    """

    f0: float
    f1: float
    beta: float
    g0: tuple[float, float, float]
    g1: tuple[float, float, float]

    def seconds(self, rows: float, shape: Shape) -> float:
        """Single-fit seconds at ``rows`` training rows and ``shape`` columns."""
        lr = math.log(max(rows, 1.0))
        width = max(1, sum(shape))
        per = sum(
            count * math.exp(g0 + g1 * lr)
            for count, g0, g1 in zip(shape, self.g0, self.g1, strict=True)
        )
        return math.exp(self.f0 + self.f1 * lr) + width ** (self.beta - 1.0) * per


@dataclass(frozen=True)
class Effective:
    """Form (E): the log-linear model at an effective width.

    ``log s = log c + a log n + b log W + ab log n log W`` with ``W = w_bin + rho_cod w_cod +
    rho_cont w_cont`` and ``rho_j = exp(r0_j + r1_j log n)``.

    Parameters
    ----------
    log_c, a, b, ab : float
        The log-linear coefficients.
    r0, r1 : tuple of float
        For the coded and continuous classes, the intercept and rows slope of ``log rho``.
    """

    log_c: float
    a: float
    b: float
    ab: float
    r0: tuple[float, float]
    r1: tuple[float, float]

    def seconds(self, rows: float, shape: Shape) -> float:
        """Single-fit seconds at ``rows`` training rows and ``shape`` columns."""
        lr = math.log(max(rows, 1.0))
        rho = [math.exp(r0 + r1 * lr) for r0, r1 in zip(self.r0, self.r1, strict=True)]
        width = max(1.0, shape[0] + rho[0] * shape[1] + rho[1] * shape[2])
        lw = math.log(width)
        return math.exp(self.log_c + self.a * lr + self.b * lw + self.ab * lr * lw)


@dataclass(frozen=True)
class LogLinear:
    """Form (L): the log-linear model in rows and total width, with class-share terms.

    ``log s = log c + a log n + b log w + ab log n log w + sum_j (d_j q_j + e_j q_j log n)``
    over the coded and continuous shares ``q_j = w_j / w``.

    Parameters
    ----------
    log_c, a, b : float
        The intercept and the rows and width exponents.
    ab : float, default=0.0
        The coefficient of ``log(rows) * log(width)``.
    d, e : tuple of float, default=(0.0, 0.0)
        For the coded and continuous shares, the share term and its rows slope.
    """

    log_c: float
    a: float
    b: float
    ab: float = 0.0
    d: tuple[float, float] = (0.0, 0.0)
    e: tuple[float, float] = (0.0, 0.0)

    def seconds(self, rows: float, shape: Shape) -> float:
        """Single-fit seconds at ``rows`` training rows and ``shape`` columns."""
        lr = math.log(max(rows, 1.0))
        width = max(1, sum(shape))
        lw = math.log(width)
        log_s = self.log_c + self.a * lr + self.b * lw + self.ab * lr * lw
        for share, d, e in zip((shape[1] / width, shape[2] / width), self.d, self.e, strict=True):
            log_s += share * (d + e * lr)
        return math.exp(log_s)


Form = Additive | Effective | LogLinear

#: ``(rows, factor)`` points of a thread factor, interpolated in ``log rows`` and held flat
#: outside the points.
Factor = tuple[tuple[float, float], ...]


def _factor(points: Factor, rows: float) -> float:
    if len(points) == 1 or rows <= points[0][0]:
        return points[0][1]
    if rows >= points[-1][0]:
        return points[-1][1]
    for (r0, f0), (r1, f1) in itertools.pairwise(points):
        if rows <= r1:
            t = (math.log(rows) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return math.exp((1.0 - t) * math.log(f0) + t * math.log(f1))
    return points[-1][1]  # pragma: no cover - the loop returns


@dataclass(frozen=True)
class MemberCost:
    """The fitted cost model of one default-library member on one task.

    A fit's CPU and wall seconds at ``k`` threads are either a form fitted at that ``k``
    (gradient boosting, whose cost on threads depends on the design's columns) or the
    one-thread form times a factor in the training rows (the forest and the lasso, which
    spread over trees and folds).  Between measured thread counts, the log seconds are
    interpolated in ``log k``; above the largest, CPU grows as ``k`` (an upper bound for
    threads that spin) and wall stays at the largest's, and the price is flagged as
    extrapolated.

    Parameters
    ----------
    cpu : dict
        ``k -> form`` of CPU seconds; must hold ``1``, the one-thread model, whose wall time
        is its CPU time.
    wall : dict, default={}
        ``k -> form`` of wall seconds, for the ``k > 1`` that ``cpu`` holds.
    cpu_factor, wall_factor : dict, default={}
        ``k -> Factor``: the CPU and wall time at ``k`` threads over the one-thread CPU time.
    p1 : float, default=0.0
        The prevalence multiplier ``exp(p1 logit(prevalence))``.
    """

    cpu: dict[int, Form]
    wall: dict[int, Form] = field(default_factory=dict)
    cpu_factor: dict[int, Factor] = field(default_factory=dict)
    wall_factor: dict[int, Factor] = field(default_factory=dict)
    p1: float = 0.0

    @property
    def thread_counts(self) -> tuple[int, ...]:
        """The thread counts with a model, ascending."""
        return tuple(sorted({1, *self.cpu, *self.cpu_factor}))

    def _at(self, k: int, rows: float, shape: Shape, *, wall: bool) -> float:
        if k == 1:
            return self.cpu[1].seconds(rows, shape)
        forms = self.wall if wall else self.cpu
        if k in forms:
            return forms[k].seconds(rows, shape)
        factors = self.wall_factor if wall else self.cpu_factor
        return self.cpu[1].seconds(rows, shape) * _factor(factors[k], rows)

    def seconds(
        self, rows: float, shape: Shape, threads: int = 1, prevalence: float = 0.5
    ) -> tuple[float, float, bool]:
        """The CPU and wall seconds of one fit.

        Parameters
        ----------
        rows : float
            Training rows.
        shape : Shape
            Design columns by class.
        threads : int, default=1
            The fit's native threads.
        prevalence : float, default=0.5
            The share of ones in a binary target; 0.5 for any other target.

        Returns
        -------
        tuple
            ``(cpu, wall, beyond)``: seconds, and whether ``threads`` is above every thread
            count with a model.
        """
        k = max(1, int(threads))
        counts = self.thread_counts
        scale = math.exp(self.p1 * _logit(prevalence)) if self.p1 else 1.0
        if k in counts:
            cpu, wall = self._at(k, rows, shape, wall=False), self._at(k, rows, shape, wall=True)
            return scale * cpu, scale * wall, False
        top = counts[-1]
        if k > top:
            cpu = self._at(top, rows, shape, wall=False) * k / top
            return scale * cpu, scale * self._at(top, rows, shape, wall=True), True
        lo = max(c for c in counts if c < k)
        hi = min(c for c in counts if c > k)
        t = (math.log(k) - math.log(lo)) / (math.log(hi) - math.log(lo))

        def between(wall: bool) -> float:
            a = math.log(self._at(lo, rows, shape, wall=wall))
            b = math.log(self._at(hi, rows, shape, wall=wall))
            return math.exp((1.0 - t) * a + t * b)

        return scale * between(False), scale * between(True), False

    def screened(
        self, rows: float, shape: Shape, threads: int = 1, prevalence: float = 0.5
    ) -> tuple[float, float, bool]:
        """The most a screen of a ``shape`` design can cost: the maximum over designs with
        every class count at most the full design's.

        Under form (A) the price is quasi-convex in each class count, so the maximum is at a
        corner of ``{0, full count}**3``; for (E) and (L) the full design joins the corners.

        Returns
        -------
        tuple
            As :meth:`seconds`, at the costliest corner by CPU.
        """
        corners = {
            (b, c, k)
            for b in (0, shape[0])
            for c in (0, shape[1])
            for k in (0, shape[2])
            if b + c + k > 0
        }
        corners.add(shape)
        return max(
            (self.seconds(rows, corner, threads, prevalence) for corner in corners),
            key=lambda item: item[0],
        )


#: (member, task) -> its model, fitted on the X138 calibration grid (p02: 5k to 30k rows,
#: widths 12 to 355, one thread, a 4-core cloud machine) by the form with the smaller
#: leave-one-out error, and accepted on held-out fits at 90k rows within a factor of 1.5
#: (p03; two regression members by the declared fallback form, checked on the reserve fit).
#: A pair missing here is counted with no price.
COSTS: dict[tuple[str, str], MemberCost] = {
    ("hist_gradient_boosting", "classification"): MemberCost(
        {1: LogLinear(log_c=-7.428225, a=0.438254, b=0.352247, ab=0.050266)}
    ),
    ("hist_gradient_boosting", "regression"): MemberCost(
        {1: LogLinear(log_c=-7.244510, a=0.398212, b=0.299098, ab=0.059019)}
    ),
    ("lasso", "classification"): MemberCost(
        {1: LogLinear(log_c=-15.195038, a=1.295263, b=1.646310, ab=-0.073455)}
    ),
    ("lasso", "regression"): MemberCost(
        {1: LogLinear(log_c=-7.139050, a=0.282006, b=-0.293139, ab=0.098794)}
    ),
    ("random_forest", "classification"): MemberCost(
        {1: LogLinear(log_c=-10.975623, a=1.212744, b=0.334409)}
    ),
    ("random_forest", "regression"): MemberCost(
        {1: LogLinear(log_c=-11.544011, a=1.255135, b=0.759610)}
    ),
}


def fit_seconds(
    member: str,
    task: str,
    rows: float,
    shape: Shape,
    *,
    threads: int = 1,
    prevalence: float = 0.5,
    screened: bool = False,
) -> tuple[float, float, bool] | None:
    """The modelled CPU and wall seconds of one fit, or ``None`` when unpriced.

    Parameters
    ----------
    member : str
        The default-library member's name.
    task : {"classification", "regression"}
        The fit's task.
    rows : float
        Training rows.
    shape : Shape
        Design columns by class.
    threads : int, default=1
        The fit's native threads.
    prevalence : float, default=0.5
        The share of ones in a binary target.
    screened : bool, default=False
        Price the costliest design a screen of ``shape`` can keep (:meth:`MemberCost.screened`).

    Returns
    -------
    tuple or None
        ``(cpu, wall, beyond threads)``, or ``None`` when no model covers ``(member, task)``.
    """
    model = COSTS.get((member, task))
    if model is None:
        return None
    price = model.screened if screened else model.seconds
    return price(rows, shape, threads, prevalence)


#: How the stated cost reads each default-library member.
MEMBER_WORDS: dict[str, str] = {
    "hist_gradient_boosting": "histogram gradient boosting",
    "random_forest": "random forest",
    "lasso": "lasso",
}


def duration_text(hours: float) -> str:
    """A duration in plain words: minutes under an hour, else hours, else days.

    Parameters
    ----------
    hours : float
        The duration.

    Returns
    -------
    str
        Such as ``"40 minutes"``, ``"3.2 hours"`` or ``"2.5 days"``.
    """
    if hours * 60 < 0.5:
        return "under 1 minute"
    if hours < 1.0:
        minutes = max(1, round(hours * 60))
        return f"{minutes} minute{'s' if minutes > 1 else ''}"
    if hours < 48.0:
        text = f"{hours:.2g}" if hours < 10.0 else f"{hours:.0f}"
        return f"{text} hour{'' if text == '1' else 's'}"
    return f"{hours / 24.0:.2g} days" if hours < 240.0 else f"{hours / 24.0:.0f} days"


def core_hours_text(point: float, low: float, high: float) -> str:
    """A CPU-time estimate and its range in one unit (``"about 12 core-hours (4 to 36)"``).

    Parameters
    ----------
    point : float
        The estimate, single-thread CPU hours.
    low : float
        The low end of its range.
    high : float
        The high end of its range.

    Returns
    -------
    str
        Core-minutes when the point is under an hour, else core-hours, two significant figures;
        ``"under 1 core-minute"`` below that.
    """
    if point * 60.0 < 1.0:
        return "under 1 core-minute"
    scale, unit = (60.0, "core-minutes") if point < 1.0 else (1.0, "core-hours")

    def fig(value: float) -> str:
        return f"{float(f'{value * scale:.2g}'):g}"

    return f"about {fig(point)} {unit} ({fig(low)} to {fig(high)})"


def extrapolation_notes(plan: Any) -> tuple[str, ...]:
    """The sentences that say where a record's estimate leaves the measured range.

    Parameters
    ----------
    plan : PlannedFits
        The record.

    Returns
    -------
    tuple of str
        One sentence for fits outside the measured sizes, one for threads beyond the measured
        counts and one for a design whose column classes were not read.
    """
    notes = []
    if plan.extrapolated:
        notes.append(
            f"Some fits lie outside the sizes the cost model was measured at "
            f"({CALIBRATED_MIN_ROWS:,} to {CALIBRATED_ROWS:,} training rows, up to "
            f"{CALIBRATED_WIDTH} columns), so the estimate is extrapolated."
        )
    if plan.beyond_threads:
        notes.append(
            "Some fits run on more threads than the cost model was measured at; their CPU time "
            "is scaled from the largest measured count and their wall time held at it."
        )
    if plan.shape_unknown:
        notes.append(
            "The design shape is unknown, so the estimate reads every column as continuous "
            "and its low end every column as binary."
        )
    return tuple(notes)


def cost_lines(
    plan: Any, cores: int | None, best: float | None = None
) -> tuple[str, str | None, tuple[str, ...]]:
    """The stated cost of a record's default-library fits: CPU, wall time and notes.

    Parameters
    ----------
    plan : PlannedFits
        A record whose :attr:`~cleverly.PlannedFits.default_core_hours` is set.
    cores : int or None
        The cores the fit may keep busy, or ``None`` for a record read on its own, whose text
        must not depend on the machine reading it.
    best : float or None, default=None
        The shortest wall time of the CPU range's low end on the fit's thread settings, in
        hours (:func:`cleverly._cost_check.best_wall_hours` with ``end="low"``); ``None``
        divides the low end by ``cores``.  The stated wall time runs from it to the range's
        high end, on one thread.

    Returns
    -------
    tuple
        ``(cpu, wall, notes)``: the core-hours text, the wall-time text (``None`` without
        ``cores``) and the sentences on what the estimate covers.
    """
    point, low, high = plan.default_core_hours
    cpu = core_hours_text(point, low, high)
    # The wall time spans the CPU range: its low end on every usable core, its high end on one.
    shortest = best
    if shortest is None and cores is not None:
        shortest = low / max(1, cores)
    wall = None if shortest is None else f"{duration_text(shortest)} to {duration_text(high)}"
    notes = [
        "On k busy cores the wall time is at best the CPU time divided by k, and at worst the "
        "CPU time itself, on one thread.",
        "The CPU time is an estimate for planning from a cost model of the default learner "
        "library's own members, not a measurement. Its range allows for the model's error "
        "and, as an assumption, for other hardware.",
        "At threads_per_fit=None gradient boosting fits on its OpenMP threads and the random "
        "forest and the lasso on one thread each. threads_per_fit and n_jobs use more cores "
        "and change no number.",
    ]
    members = plan.member_core_hours
    if members and point > 0.0:
        member, hours = members[0]
        notes.append(
            f"{MEMBER_WORDS.get(member, member).capitalize()} is about "
            f"{100.0 * hours / point:.0f}% of the estimate."
        )
    notes.extend(extrapolation_notes(plan))
    if plan.unpriced_fits:
        notes.append(
            f"{plan.unpriced_fits:,} default-library candidate fits have no price and are left out."
        )
    notes.append(
        "Prediction time is left out of the estimate, and so is any learner you pass other "
        "than a SuperLearner on the default library."
    )
    return cpu, wall, tuple(notes)


def serial_lines(plan: Any) -> tuple[str, tuple[str, ...]]:
    """The stated cost of a record's serial work: CPU and one sentence per piece of work.

    Parameters
    ----------
    plan : PlannedFits
        A record whose :attr:`~cleverly.PlannedFits.serial_work` is not empty.

    Returns
    -------
    tuple
        ``(cpu, notes)``: the core-hours text of the whole and a sentence per piece of work.
    """
    cpu = core_hours_text(*plan.serial_core_hours)
    notes = tuple(_serial_note(work) for work in plan.serial_work)
    return cpu, notes


def _serial_note(work: Any) -> str:
    head = (
        f"{work.name[:1].upper()}{work.name[1:]} is estimated at "
        f"{core_hours_text(*(value / 3600.0 for value in work.core_seconds))}"
    )
    if work.speedup > 1.0:
        text = (
            f"{head}; the fit's settings run it about {work.speedup:.1f} times faster than "
            f"one core, and more cores do not shorten it further. {work.why}"
        )
    else:
        text = (
            f"{head} on one core: its steps run in turn, so more cores do not shorten it. "
            f"{work.why}"
        )
    return f"{text} {work.options}" if work.options else text


def _serial_sentence(work: Any) -> str:
    low, high = (duration_text(work.wall_seconds[i] / 3600.0) for i in (1, 2))
    head = (
        f"{work.name[:1].upper()}{work.name[1:]} is estimated at "
        f"{core_hours_text(*(value / 3600.0 for value in work.core_seconds))}, a wall time of "
        f"{low if low == high else f'{low} to {high}'}"
    )
    if work.speedup > 1.0:
        text = (
            f"{head} on this fit's settings, which run it about {work.speedup:.1f} times "
            "faster than one core."
        )
    else:
        text = f"{head} on one core whatever the fit has, since its steps run in turn."
    text = f"{text} {work.why}"
    return f"{text} {work.options}" if work.options else text


def _serial_sentences(plan: Any) -> str:
    return " ".join(_serial_sentence(work) for work in plan.serial_work)


def warning_text(
    plan: Any, cores: int, best: float | None = None, *, together: float | None = None
) -> str:
    """The :class:`~cleverly.exceptions.CostWarning` message for a record over the line.

    Parameters
    ----------
    plan : PlannedFits
        The fit's record: its default-library fits are priced, its serial work is, or both.
    cores : int
        The cores the fit may keep busy.
    best : float or None, default=None
        The shortest wall time of the default-library CPU range's low end on the fit's thread
        settings, in hours.
    together : float or None, default=None
        The shortest wall time of the default-library fits and the serial work together, at
        their low ends, in hours; stated when the record has both.

    Returns
    -------
    str
        The message.
    """
    serial = _serial_sentences(plan) if plan.serial_work else ""
    if plan.default_core_hours is None:
        return f"{serial} Price a change with planned_fits() before fitting."
    cpu, wall, _ = cost_lines(plan, cores, best)
    point = plan.default_core_hours[0]
    members = plan.member_core_hours
    lead = ""
    if members and point > 0.0:
        member, hours = members[0]
        lead = (
            f" {MEMBER_WORDS.get(member, member).capitalize()} is about "
            f"{100.0 * hours / point:.0f}% of it."
        )
    caveats = extrapolation_notes(plan)
    extrapolated = f" ({' '.join(caveats)})" if caveats else ""
    both = ""
    if serial:
        both = f" {serial}"
        if together is not None:
            both += f" Together the fit takes at least {duration_text(together)}."
    return (
        f"The default learner library's {plan.priced_fits:,} planned candidate fits "
        f"are estimated at {cpu}{extrapolated}: a wall time of "
        f"{wall} (from the CPU range's low end with every core its thread settings let each "
        f"learner use busy, out of {cores}, to its high end on one thread).{lead}{both} "
        "Cheaper options: "
        "threads_per_fit= and n_jobs= use more cores and change no number; a SuperLearner "
        "whose library leaves out the random forest; or one "
        "gradient-boosting learner of your choice (CatBoost, LightGBM, or scikit-learn's "
        "HistGradientBoostingClassifier or Regressor). Price a choice with planned_fits() "
        "before fitting. Fewer folds also cost less, but change the analysis."
    )
