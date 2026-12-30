"""The limits about one end of a moved bounded mean, written apart from the package's rule.

The package reports the outer limit of an end alone. The study harnesses also read the inner one,
which no reported number checks, so their design tests compare both sides with this.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import optimize, stats
from scipy.special import expit, logit

from cleverly.inference import interval_reference


def farthest_move(
    psi: float,
    bias: float,
    errors: tuple[float, float, float],
    end: float,
    side: float,
    z: float,
    *,
    sign: float = 1.0,
    swap_own: bool = False,
    swap_bias: bool = False,
    symmetric: bool = False,
    tangent: bool = True,
    capped: bool = True,
    carried: bool = True,
) -> float:
    """The distance from ``psi + end * bias`` to its limit on ``side``, without a margin.

    ``errors`` holds the standard errors of the mean, of the bias term and of the end. For each
    move ``x`` of the mean, in units of ``z`` standard errors toward ``side``, the ellipse of the
    two parts lets the bias term move by at most ``y(x)`` toward ``side``, and the end moves most
    there. So one search over ``x`` finds the farthest point. The package searches over the angle.

    Each keyword drops or changes one part of the rule, for a mutation control.
    """
    own, unit, whole = errors
    implied = (whole**2 - own**2 - unit**2) / (2.0 * own * unit)
    r = sign * float(np.clip(implied, -1.0, 1.0))
    slope = 1.0 / (psi * (1.0 - psi))
    toward = side * end * (-1.0 if swap_bias else 1.0)

    def mean(x: float) -> float:
        reach = side * (-1.0 if swap_own else 1.0) * z * own * slope * abs(x)
        out, back = (abs(float(expit(logit(psi) + move)) - psi) for move in (reach, -reach))
        if x >= 0.0:
            return out
        return -min(out, back) if capped else -back

    def term(y: float) -> float:
        x = z * unit / bias * abs(y)
        if symmetric:
            return math.copysign(bias * x, y)
        more = math.e * x - 1.0 if tangent and x > 1.0 else math.expm1(x)
        less = 1.0 - math.exp(-x)
        if y >= 0.0:
            return bias * (more if toward > 0 else less)
        return -bias * (less if capped or toward > 0 else more)

    def loss(x: float) -> float:
        return -(mean(x) + term(r * x + math.sqrt((1.0 - r**2) * max(0.0, 1.0 - x**2))))

    grid = np.linspace(-1.0, 1.0, 801)
    values = [loss(x) for x in grid]
    # Each local minimum is refined: two of them can nearly tie.
    padded = np.concatenate([[np.inf], values, [np.inf]])
    lows = np.flatnonzero((padded[1:-1] <= padded[:-2]) & (padded[1:-1] <= padded[2:]))
    found = [
        optimize.minimize_scalar(
            loss,
            bounds=(grid[max(at - 1, 0)], grid[min(at + 1, 800)]),
            method="bounded",
            options={"xatol": 1e-12},
        ).fun
        for at in lows
    ]
    far = -min(*values, *map(float, found)) * max(1.0, whole / (own + unit))
    return max(far, mean(1.0) * whole / own) if carried else far


def moved_mean_sides(
    estimate: Any, bias: float, errors: tuple[float, float, float], end: float, level: float
) -> tuple[float, float]:
    """Both distances from one end of a moved mean, written apart from the harnesses.

    ``errors`` holds the standard errors of the estimate, the bias term and the end.
    """
    read = interval_reference(estimate, level=level, sided="one", std_error=errors[0])
    z = float(stats.norm.ppf(level) if read.df is None else stats.t.ppf(level, read.df))
    return tuple(  # type: ignore[return-value]
        farthest_move(estimate.psi, bias, errors, end, side, z) for side in (-1.0, 1.0)
    )
