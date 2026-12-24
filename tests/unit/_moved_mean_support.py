"""The limits about one end of a moved bounded mean, written apart from the package's rule.

The package reports the outer limit of an end alone. The study harnesses also read the inner one,
which no reported number checks, so their design tests compare both sides with this.
"""

from __future__ import annotations

import math
from typing import Any

from scipy import stats

from cleverly.inference import interval_reference


def moved_mean_sides(
    estimate: Any, bias: float, errors: tuple[float, float, float], end: float, level: float
) -> tuple[float, float]:
    """Both distances from one end of a moved mean, written apart from the harnesses.

    ``errors`` holds the standard errors of the estimate, the bias term and the end.
    """
    own, unit, whole = errors
    read = interval_reference(estimate, level=level, sided="one", std_error=own)
    z = float(stats.norm.ppf(level) if read.df is None else stats.t.ppf(level, read.df))
    r = (own**2 + unit**2 - whole**2) / (2.0 * own * unit)
    outer = bias * (math.exp(z * unit / bias) - 1.0)
    inner = bias * (1.0 - math.exp(-z * unit / bias))
    below, above = (outer, inner) if end < 0 else (inner, outer)
    return tuple(  # type: ignore[return-value]
        math.sqrt(d * d + q * q - 2.0 * r * d * q)
        for d, q in ((read.lower_half_width, below), (read.upper_half_width, above))
    )
