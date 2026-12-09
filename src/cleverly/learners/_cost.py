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

import math
from dataclasses import dataclass
from typing import Any

#: The default library's members, by the names :func:`default_library` gives them.
DEFAULT_MEMBERS: tuple[str, ...] = ("hist_gradient_boosting", "random_forest", "lasso")

#: The factor a stated range spans on each side of its point estimate.
SPREAD = 3.0

#: The largest training rows and design width the calibration's acceptance fits reached; a fit
#: beyond either is priced by extrapolation, and the record says so.
CALIBRATED_ROWS = 90_000
CALIBRATED_WIDTH = 355


@dataclass(frozen=True)
class MemberCost:
    """The fitted cost model of one default-library member on one task.

    Parameters
    ----------
    log_c : float
        The intercept, natural log of seconds.
    a : float
        The exponent of the training rows.
    b : float
        The exponent of the design width.
    ab : float, default=0.0
        The coefficient of ``log(rows) * log(width)``.
    """

    log_c: float
    a: float
    b: float
    ab: float = 0.0

    def seconds(self, rows: float, width: float) -> float:
        """Single-thread CPU seconds of one fit.

        Parameters
        ----------
        rows : float
            Training rows.
        width : float
            Design columns, at least 1.

        Returns
        -------
        float
            The modelled seconds.
        """
        lr, lw = math.log(max(rows, 1.0)), math.log(max(width, 1.0))
        return math.exp(self.log_c + self.a * lr + self.b * lw + self.ab * lr * lw)


#: (member, task) -> its model, fitted on the X138 calibration grid (p02: 5k to 30k rows,
#: widths 12 to 355, one thread, a 4-core cloud machine) by the form with the smaller
#: leave-one-out error, and accepted on held-out fits at 90k rows within a factor of 1.5
#: (p03; two regression members by the declared fallback form, checked on the reserve fit).
#: A pair missing here is counted with no price.
COSTS: dict[tuple[str, str], MemberCost] = {
    ("hist_gradient_boosting", "classification"): MemberCost(
        log_c=-7.428225, a=0.438254, b=0.352247, ab=0.050266
    ),
    ("hist_gradient_boosting", "regression"): MemberCost(
        log_c=-7.244510, a=0.398212, b=0.299098, ab=0.059019
    ),
    ("lasso", "classification"): MemberCost(log_c=-15.195038, a=1.295263, b=1.646310, ab=-0.073455),
    ("lasso", "regression"): MemberCost(log_c=-7.139050, a=0.282006, b=-0.293139, ab=0.098794),
    ("random_forest", "classification"): MemberCost(log_c=-10.975623, a=1.212744, b=0.334409),
    ("random_forest", "regression"): MemberCost(log_c=-11.544011, a=1.255135, b=0.759610),
}


def core_seconds(member: str, task: str, rows: float, width: float) -> float | None:
    """The modelled single-thread CPU seconds of one fit, or ``None`` when unpriced.

    Parameters
    ----------
    member : str
        The default-library member's name.
    task : {"classification", "regression"}
        The fit's task.
    rows : float
        Training rows.
    width : float
        Design columns.

    Returns
    -------
    float or None
        Seconds, or ``None`` when no model covers ``(member, task)``.
    """
    model = COSTS.get((member, task))
    return None if model is None else model.seconds(rows, width)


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
        "At threads_per_fit=None the random forest and the lasso fit on one thread, so the "
        "wall time sits near its one-thread end. threads_per_fit and n_jobs use more cores "
        "and change no number.",
    ]
    members = plan.member_core_hours
    if members and point > 0.0:
        member, hours = members[0]
        notes.append(
            f"{MEMBER_WORDS.get(member, member).capitalize()} is about "
            f"{100.0 * hours / point:.0f}% of the estimate."
        )
    if plan.extrapolated:
        notes.append(
            f"Some fits are larger than the cost model was checked at ({CALIBRATED_ROWS:,} "
            f"training rows, {CALIBRATED_WIDTH} columns), so the estimate is extrapolated."
        )
    if plan.unpriced_fits:
        notes.append(
            f"{plan.unpriced_fits:,} default-library candidate fits have no price and are left out."
        )
    notes.append(
        "Prediction time is left out of the estimate, and so is any learner you pass other "
        "than a SuperLearner on the default library."
    )
    return cpu, wall, tuple(notes)


def warning_text(plan: Any, cores: int, best: float | None = None) -> str:
    """The :class:`~cleverly.exceptions.CostWarning` message for a record over the line.

    Parameters
    ----------
    plan : PlannedFits
        The fit's record.
    cores : int
        The cores the fit may keep busy.
    best : float or None, default=None
        The shortest wall time of the CPU range's low end on the fit's thread settings, in
        hours.

    Returns
    -------
    str
        The message.
    """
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
    extrapolated = " (extrapolated beyond the sizes the estimate was checked at)"
    return (
        f"The default learner library's {plan.priced_fits:,} planned candidate fits "
        f"are estimated at {cpu}{extrapolated if plan.extrapolated else ''}: a wall time of "
        f"{wall} (from the CPU range's low end with every core its thread settings let each "
        f"learner use busy, out of {cores}, to its high end on one thread).{lead} "
        "Cheaper options: "
        "threads_per_fit= and n_jobs= use more cores and change no number; a SuperLearner "
        "whose library leaves out the random forest; or one "
        "gradient-boosting learner of your choice (CatBoost, LightGBM, or scikit-learn's "
        "HistGradientBoostingClassifier or Regressor). Price a choice with planned_fits() "
        "before fitting. Fewer folds also cost less, but change the analysis."
    )
