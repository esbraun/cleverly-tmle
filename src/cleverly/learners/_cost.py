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


#: (member, task) -> its model.  Filled from the X138 calibration (p02); a pair missing here is
#: counted with no price.
COSTS: dict[tuple[str, str], MemberCost] = {}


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
