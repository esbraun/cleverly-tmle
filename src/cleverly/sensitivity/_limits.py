"""The limits a sensitivity bound reads from the interval rule of the estimate it bounds.

:func:`~cleverly.inference.interval_reference` gives the rule at the bound's end point and
standard error. Three cases need a reading it leaves undefined or gets wrong, and the bounds
take them here, once. An estimate whose status withholds its interval still reports the bound's
plug-in limits as a guarded diagnostic. The marginal sensitivity bound of a binary mean can lie
on the edge of ``(0, 1)``, where there is no logit. The omitted-variable bound of a binary mean
moves the mean by a bias term, and its end is not itself a mean, so it reads no logit at all
(:func:`moved_mean_half_width`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from .._inference_status import UNREPORTED_INTERVAL_STATUSES
from .._typing import FloatArray
from ..inference.delta import one_sided_quantile
from ..inference.influence import IntervalReference, ParameterEstimate, interval_reference

__all__ = ["bound_limits", "moved_mean_half_width"]


def bound_limits(estimate: ParameterEstimate, **options: Any) -> IntervalReference:
    """The limits of a bound end under ``estimate``'s interval rule.

    ``options`` are those of :func:`~cleverly.inference.interval_reference`. An estimate
    whose status withholds its interval (``"constant_arm_cell_plugin"``,
    ``"out_of_range_plugin"``) gives no interval to read, and its bound's limits are a
    diagnostic that the bound's accessors refuse: they take the identity scale with the
    estimate's own reference. A marginal sensitivity bound of a binary mean is itself a mean in
    ``[0, 1]`` and reads the logit there. On the edge it has none, and its limit takes the
    identity scale, which lies past that edge and so states no less than the range. The
    omitted-variable bound of such a mean reads :func:`moved_mean_half_width` instead.
    """
    if estimate.inference in UNREPORTED_INTERVAL_STATUSES:
        estimate = replace(
            estimate,
            inference="influence_curve",
            bounds=None,
            outcome_family=None,
            skew_interval=False,
            _static_rr=False,
            components=None,
        )
    read = interval_reference(estimate, **options)
    if estimate.interval_scale == "range_logit" and not (
        np.isfinite(read.lower) and np.isfinite(read.upper)
    ):
        read = interval_reference(replace(estimate, bounds=None), **options)
    return read


#: The angles of the first pass of :func:`_farthest`, and of each finer pass around a peak.
_ANGLES = np.linspace(-np.pi, np.pi, 257)
_FINER = np.linspace(-1.0, 1.0, 33)


def _mean_distance(share: float, moved: FloatArray) -> FloatArray:
    """How far a share moves when its logit moves up by each ``moved >= 0``."""
    kept = np.exp(-moved)
    return share * (1.0 - share) * -np.expm1(-moved) / ((1.0 - share) * kept + share)


def _bias_distance(moved: FloatArray) -> FloatArray:
    """How far a positive quantity moves, relative to it, when its log moves by ``moved``.

    Past 1 the exponential continues along its tangent. A larger relative error means that the
    data hardly determine the quantity, and there the exponential would grow without bound at any
    strength of the confounder.
    """
    return np.where(moved > 1.0, math.e * moved - 1.0, np.expm1(np.minimum(moved, 1.0)))


def _farthest(distance: Callable[[FloatArray], FloatArray]) -> float:
    """The largest value of ``distance`` over the angles of a circle.

    Every local maximum of the grid is refined, because two of them can nearly tie.
    """
    values = distance(_ANGLES)
    peaks = (values >= np.roll(values, 1)) & (values >= np.roll(values, -1))
    farthest = float(np.max(values))
    for start in _ANGLES[peaks]:
        angle, step = float(start), float(_ANGLES[1] - _ANGLES[0])
        for _ in range(5):
            angles = angle + step * _FINER
            near = distance(angles)
            best = int(np.argmax(near))
            angle, step = float(angles[best]), step / 16.0
            farthest = max(farthest, float(near[best]))
    return farthest


def moved_mean_half_width(
    estimate: ParameterEstimate,
    *,
    level: float,
    std_error: float,
    bias: float,
    bias_std_error: float,
    end_std_error: float,
    end: float,
    side: float,
    margin: float = 0.0,
) -> float:
    r"""The distance from one end of the bound of a bounded mean to one of its limits.

    The end is :math:`\hat\psi \mp \hat b`, with :math:`\hat b = S \hat\sigma \hat\nu` the bias
    term. It is not a mean, so its sampling error does not shrink near the edge of the range,
    where the logit scale of the estimate would shrink it. The rule reads each part on a scale
    that suits it: the mean on the logit scale, and the positive bias term on the log scale. The
    two are correlated, by the correlation that the three standard errors imply.

    Take the ellipse of the pairs within :math:`z` standard errors of the two estimates on those
    scales, with :math:`z` the one-sided quantile of the estimate's reference. The half-width is
    the farthest that the end moves toward ``side`` over the ellipse. A part that moves the other
    way offsets the end by no more than its own shorter side allows, since a skewed scale would
    otherwise offset too much. The half-width is at least
    :math:`d\, \widehat{se}_{\rm end} / \widehat{se}_\psi`, the distance :math:`d` of the
    estimate's own one-sided limit carried to the end.

    For a mean inside its range and an end whose variance does not vanish, both are
    :math:`z\, \widehat{se}_{\rm end}` to first order, the limit of Theorem 4 of Chernozhukov et al.
    (2026). On several splits this needs errors that agree to first order (see Notes). With no bias
    term both are :math:`d`. On one split and with no ``margin`` the limit moves outward with the
    level and with the strength. The distance of an outer limit from the estimate is convex in the
    strength, so the robustness value of the limit is one number.

    Parameters
    ----------
    estimate : ParameterEstimate
        The bounded mean, on the ``"range_logit"`` interval scale.
    level : float
        The one-sided coverage of the limit, in ``(0.5, 1)``.
    std_error : float
        The estimate's own standard error, under the variance rule of ``end_std_error``.
    bias : float
        The bias term :math:`\hat b`, nonnegative, on the reported scale.
    bias_std_error : float
        Its standard error, :math:`S \widehat{se}_b`.
    end_std_error : float
        The standard error of the end.
    end : float
        ``-1`` for the lower end of the bound, ``1`` for the upper.
    side : float
        ``-1`` for the limit below that end, ``1`` for the limit above it.
    margin : float, default=0.0
        The score a stopping rule leaves, an allowance for bias. What it adds to the estimate's
        own distance is added to the half-width.

    Returns
    -------
    float
        The half-width, on the reported scale.

    Notes
    -----
    On several splits the standard errors come from the median rule, which obeys no triangle
    inequality, so the implied correlation can leave ``[-1, 1]``. A value that would shorten the
    limit past the ellipse's own range is cut there, and the limit is then longer than the
    first-order one. In the other direction the end's error exceeds the sum of the two parts', and
    the distance grows by that ratio.
    """

    def distance(extra: float) -> tuple[float, float | None]:
        read = bound_limits(estimate, level=level, sided="one", std_error=std_error, margin=extra)
        return (read.lower_half_width if side < 0 else read.upper_half_width), read.df

    own, df = distance(0.0)
    beyond = distance(margin)[0] - own if margin > 0.0 else 0.0
    if not bias > 0.0:
        return own + beyond
    z = one_sided_quantile(level, df)
    # No error in the mean leaves no multiple to carry, so the reference's own applies.
    carried = own * end_std_error / std_error if std_error > 0.0 else z * end_std_error
    if not bias_std_error > 0.0:
        return max(own, carried) + beyond
    assert estimate.bounds is not None
    low, high = estimate.bounds
    width = high - low
    share = (estimate.psi - low) / width
    # The reach of each part on its own scale: the logit of the mean, the log of the bias term.
    mean_reach = z * std_error / (width * share * (1.0 - share))
    bias_reach = z * bias_std_error / bias
    toward = side * end
    # The correlation of the two moves that carry the end toward ``side``.
    correlation, excess = 0.0, 1.0
    if std_error > 0.0:
        shared = end_std_error**2 - std_error**2 - bias_std_error**2
        correlation = min(1.0, max(-1.0, shared / (2.0 * std_error * bias_std_error)))
        excess = max(1.0, end_std_error / (std_error + bias_std_error))
    across = math.sqrt(1.0 - correlation**2)

    def moved(angles: FloatArray) -> FloatArray:
        first = np.cos(angles)
        second = correlation * first + across * np.sin(angles)
        mean = mean_reach * np.abs(first)
        up, down = _mean_distance(share, mean), _mean_distance(1.0 - share, mean)
        term = bias_reach * np.abs(second)
        more, less = _bias_distance(term), -np.expm1(-term)
        # Outward each part takes its own side, and against the end the shorter one.
        shift = np.where(first >= 0.0, up if side > 0 else down, -np.minimum(up, down))
        pull = np.where(second >= 0.0, more if toward > 0 else less, -less)
        return width * shift + bias * pull

    return max(excess * _farthest(moved), carried) + beyond
