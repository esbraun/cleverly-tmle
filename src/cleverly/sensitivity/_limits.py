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
from dataclasses import replace
from typing import Any

import numpy as np
from scipy import stats

from .._inference_status import UNREPORTED_INTERVAL_STATUSES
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
            components=None,
        )
    read = interval_reference(estimate, **options)
    if estimate.interval_scale == "range_logit" and not (
        np.isfinite(read.lower) and np.isfinite(read.upper)
    ):
        read = interval_reference(replace(estimate, bounds=None), **options)
    return read


def _log_scale_distance(scaled: float) -> float:
    """The distance of a log-scale limit of a positive quantity from it, relative to it.

    ``scaled`` is the relative standard error times the quantile, signed outward. The distance is
    ``exp(scaled) - 1`` up to ``scaled = 1`` and its tangent there, ``e * scaled - 1``, past it. A
    larger relative error means that the data hardly determine the quantity, and there the
    exponential would grow without bound at any strength of the confounder.
    """
    return math.e * scaled - 1.0 if scaled > 1.0 else math.expm1(scaled)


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
    r"""The distance from an end of an omitted-variable bound of a bounded mean to its limit.

    The end is :math:`\hat\psi \mp \hat b`, the mean moved by the bias term
    :math:`\hat b = S \hat\sigma \hat\nu`. It is not a mean of a bounded outcome: its sampling
    error does not shrink as it nears the edge of the range, and it can lie past that edge. So
    the logit scale is read at the estimate only, and MOVER joins two intervals, each with its
    own sides: the estimate's own one-sided limit, at distance :math:`d`, and the limit of the
    bias term formed on the log scale, at distance

    .. math::
        q = \hat b \{\exp(z S \widehat{se}_b / \hat b) - 1\}

    on the outer side of the end, and :math:`\hat b \{1 - \exp(-z S \widehat{se}_b / \hat b)\}`
    on the inner side. The half-width is :math:`\sqrt{d^2 + q^2 - 2 r d q}`, with :math:`r` the
    correlation that the three standard errors imply. To first order it is
    :math:`z\, \widehat{se}` of the end, the limit of Theorem 4 of Chernozhukov et al. (2026).
    With no bias term it is :math:`d`. Where the relative error
    :math:`z S \widehat{se}_b / \hat b` passes 1, the exponential continues along its tangent, so
    :math:`q` stays below :math:`e` times the symmetric distance :math:`z S \widehat{se}_b`.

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
        own distance is added to the half-width, outside the root.

    Returns
    -------
    float
        The half-width, on the reported scale.

    Notes
    -----
    On several splits the standard errors come from the median rule, which obeys no triangle
    inequality, so the implied :math:`r` can leave ``[-1, 1]``. It is cut at 1 only: a cut at
    -1 would shorten the limit.
    """

    def distance(extra: float) -> tuple[float, float | None]:
        read = bound_limits(estimate, level=level, sided="one", std_error=std_error, margin=extra)
        return (read.lower_half_width if side < 0 else read.upper_half_width), read.df

    own, df = distance(0.0)
    beyond = distance(margin)[0] - own if margin > 0.0 else 0.0
    if not (bias > 0.0 and bias_std_error > 0.0):
        return own + beyond
    z = float(stats.norm.ppf(level) if df is None else stats.t.ppf(level, df))
    outward = 1.0 if side * end > 0.0 else -1.0
    moved = outward * bias * _log_scale_distance(outward * z * bias_std_error / bias)
    correlation = 0.0
    if std_error > 0.0:
        shared = (std_error**2 + bias_std_error**2 - end_std_error**2) / 2.0
        correlation = min(1.0, shared / (std_error * bias_std_error))
    # d^2 + q^2 - 2 r d q, written so that a large q cannot cancel.
    square = (moved - correlation * own) ** 2 + (1.0 - correlation**2) * own**2
    return float(np.sqrt(max(0.0, square))) + beyond
