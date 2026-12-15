"""Bounding, link functions and the bounded-continuous-outcome transformation.

TMLE for a continuous outcome is carried out on a ``[0, 1]``-scaled version of the
outcome, using a logistic fluctuation, and the resulting estimate is mapped back
to the original scale (Gruber & van der Laan, 2010).  Doing so keeps the targeted
estimate inside the observed range of ``Y`` and makes the fluctuation step a
weighted logistic regression regardless of the outcome type.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from .._typing import CumulativeGBounds, FloatArray, GBounds
from ..exceptions import DataError, MethodConfigurationError, RefusalReason

__all__ = [
    "CUMULATIVE_BOUND_CAP",
    "OutcomeScaler",
    "bound",
    "expit",
    "logit",
    "policy_scale_refusal",
    "resolve_cumulative_g_bounds",
    "resolve_g_bounds",
    "shrink_probabilities",
]

# Largest magnitude passed to ``exp`` before ``expit`` saturates anyway.
_EXP_CLIP = 709.0

#: Largest lower bound ``g_bounds="auto"`` sets on a cumulative longitudinal mechanism
#: probability.  It is R ``ltmle``'s fixed ``gbounds`` lower value, which the rate rule
#: crosses at an effective size of 3,702.8: up to 3,702 the rule resolves to exactly this cap.
CUMULATIVE_BOUND_CAP: float = 0.01


def policy_scale_refusal(outcome: str) -> str:
    """R-f1 of X40: a continuous outcome under a modified treatment policy needs ``q_bounds``.

    Parameters
    ----------
    outcome : str
        The outcome column.

    Returns
    -------
    str
        The refusal text.
    """
    return (
        f"a continuous outcome ({outcome!r}) under a modified treatment policy needs q_bounds "
        "equal to its known support. The estimator of Díaz et al. (2023), Section 5.2, maps "
        "the outcome onto [0, 1] with known bounds, and a policy on a continuous dose moves "
        "rows toward doses where few outcomes were recorded, so the bounds must be the "
        "support the outcome can take, not the range this sample shows. Declare "
        "q_bounds=(lower, upper); the fit raises on an outcome outside them and never clips "
        "one"
    )


def bound(x: FloatArray, lower: float, upper: float) -> FloatArray:
    """Clip ``x`` into ``[lower, upper]``.

    A thin wrapper over :func:`numpy.clip` that exists so the intent reads
    clearly at call sites, where bounding is a statistical decision rather than
    a numerical convenience.
    """
    if upper < lower:
        raise ValueError(f"upper bound {upper} is below lower bound {lower}")
    return np.clip(np.asarray(x, dtype=float), lower, upper)


def expit(x: FloatArray) -> FloatArray:
    """Numerically stable inverse logit."""
    z = np.clip(np.asarray(x, dtype=float), -_EXP_CLIP, _EXP_CLIP)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)


def logit(p: FloatArray, eps: float = 1e-12) -> FloatArray:
    """Logit with the argument pulled inside ``(0, 1)`` first."""
    q = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.asarray(np.log(q / (1.0 - q)), dtype=float)


def shrink_probabilities(p: FloatArray, alpha: float) -> FloatArray:
    """Keep predicted probabilities away from the boundary of ``(0, 1)``.

    ``alpha`` follows the convention of R's ``tmle`` package: values are bounded
    into ``[1 - alpha, alpha]``, so the default ``alpha=0.9995`` maps to
    ``[0.0005, 0.9995]``.  Boundary values would make ``logit`` infinite and the
    fluctuation step degenerate.
    """
    if not 0.5 < alpha < 1.0:
        raise MethodConfigurationError(f"alpha must lie in (0.5, 1); got {alpha}")
    return bound(p, 1.0 - alpha, alpha)


#: Target groups whose clever covariate reweights one arm by the propensity **odds**
#: ``g1 / g0``, and so needs the tighter ``for_att=True`` truncation.  Every other group
#: divides by ``g`` once, like the mean family, and takes the ordinary bound.
#:
#: A named set rather than the ``group == "mean"`` test the three call sites used to
#: repeat.  That test was written when ``mean``, ``att`` and ``atc`` were the only groups,
#: where "not mean" *was* "an odds"; as groups were added they silently inherited the ATT
#: bound instead -- and a group registered through
#: :func:`~cleverly.fluctuation.register_submodel` inherited it too, with nothing saying
#: so.  The point summary reports this bound as the "ATT/ATC" one, which
#: is what it now is.
CONDITIONAL_GROUPS: frozenset[str] = frozenset({"att", "atc"})


def g_bounds_for(
    group: str, mean_bounds: tuple[float, float], conditional_bounds: tuple[float, float]
) -> tuple[float, float]:
    """Which of a fit's two truncation bounds applies to ``group``."""
    return conditional_bounds if group in CONDITIONAL_GROUPS else mean_bounds


def resolve_g_bounds(spec: GBounds, n: float, *, for_att: bool = False) -> tuple[float, float]:
    """Turn a user-facing ``g_bounds`` specification into an explicit pair.

    ``"auto"`` gives ``5 / (sqrt(n) * log(n))`` for the mean/ATE family, which is the
    sample-size default of R's ``tmle`` 2.1.1, and a fixed ``0.025`` for the ATT and ATC,
    whose influence curves are more sensitive to small ``1 - g(W)`` in the control arm.
    The ATT/ATC value is this package's choice: the pinned ``tmle`` 2.1.1 bounds its ATT
    mechanism at ``c(gbound, 1 - gbound)`` with the same sample-size ``gbound``.

    ``n`` is a float rather than a count because a weighted fit passes its *effective*
    sample size.  The rule is a bias-variance compromise -- truncate hard enough that the
    variance of ``1/g`` stays controlled, loosely enough that the truncation bias vanishes
    -- and the sample size governing both sides is the one the estimator's variance is
    really working from.  Under a design effect of 4 the row count would set a bound
    nearly three times too loose.  This is a deliberate divergence from R's ``tmle``,
    which resolves the rule at the row count whatever the weights say; it takes effect
    only for weighted fits, and is reported in the summary when it does.
    """
    if isinstance(spec, str):
        if spec != "auto":
            raise MethodConfigurationError(
                f"g_bounds must be 'auto', a float, or a pair; got {spec!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        lower = 0.025 if for_att else _auto_rate(n)
        lower = float(min(lower, 0.5 - 1e-9))
        return lower, 1.0 - lower

    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        lower = float(spec)
        if not 0.0 < lower < 0.5:
            raise MethodConfigurationError(
                f"scalar g_bounds must lie in (0, 0.5); got {lower}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        return lower, 1.0 - lower

    lower, upper = _bounds_pair(spec, "g_bounds")
    if not 0.0 < lower < upper < 1.0:
        raise MethodConfigurationError(
            f"g_bounds pair must satisfy 0 < lower < upper < 1; got {(lower, upper)}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    return lower, upper


def _auto_rate(n: float) -> float:
    """The ``g_bounds="auto"`` rate ``5 / (sqrt(n) * log(n))``, refused below ``n = 3``."""
    if n < 3:
        raise DataError(
            "g_bounds='auto' needs an effective sample size of at least 3; got "
            f"{n:.3g}. With sampling weights the effective size is the Kish size "
            "(sum w)^2 / sum w^2, which one dominant weight drives toward 1.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Trim the weights, or pass an explicit g_bounds=.",
        )
    return float(5.0 / (np.sqrt(n) * np.log(n)))


def _bounds_pair(spec: object, name: str) -> tuple[float, float]:
    """``spec`` as a pair of two finite floats, or a refusal that names the argument."""
    try:
        values = [float(value) for value in cast("tuple[float, float]", spec)]
    except (TypeError, ValueError):
        values = []
    if len(values) != 2 or not all(np.isfinite(values)):
        raise MethodConfigurationError(
            f"{name} must be a pair (lower, upper) of finite numbers; got {spec!r}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    return values[0], values[1]


def auto_g_bounds_saturated(n: float) -> bool:
    """Whether ``g_bounds="auto"`` at sample size ``n`` truncates every propensity to 0.5.

    The rule ``5 / (sqrt(n) * log(n))`` reaches its cap of one half near ``n = 15``, so a
    weighted fit whose Kish effective size falls there or below would discard the treatment
    mechanism.  Below 3 the rule is undefined.

    Parameters
    ----------
    n : float
        The (effective) sample size the bound is resolved at.

    Returns
    -------
    bool
        ``True`` when the rule is undefined or saturated at ``n``.
    """
    return bool(n < 3 or 5.0 / (np.sqrt(n) * np.log(n)) >= 0.5 - 1e-9)


def resolve_cumulative_g_bounds(
    spec: CumulativeGBounds, n: float | None = None
) -> tuple[float, float]:
    """Turn a cumulative longitudinal ``g_bounds`` specification into an explicit pair.

    ``"auto"`` gives ``(min(0.01, 5 / (sqrt(n) * log(n))), 1.0)``: the point-treatment
    rate of :func:`resolve_g_bounds`, capped at R ``ltmle``'s fixed lower value. The two
    cross at an effective size of 3,702.8, so up to 3,702 the rule returns exactly ``0.01``.
    Above it the bound shrinks with ``n``, and no R comparator exists. The rate removes the
    truncation bias and its omitted term ``(1 - g / g_b) (Q* - Q0)`` only once it falls
    below the smallest cumulative probability. A law with no floor on that probability
    stays in the binding regime, and the rule gives no double-robustness guarantee.

    The rate is the sample-size rule of Gruber et al. (2022, *Am J Epidemiol*
    191(9):1640-1651, p. 1642) for a marginal point-treatment effect, at the plain sample
    size. Its use on a cumulative probability and its reading of the Kish size are this
    package's extensions, which no published rule or theorem covers.

    A scalar is lower-only shorthand: unlike a point-treatment propensity, the
    regimen-specific cumulative probability is already for the selected path and no
    complementary arm is constructed from it, so the upper value is one.

    Parameters
    ----------
    spec : float, tuple of float, or "auto"
        The ``g_bounds`` argument of a longitudinal estimator.
    n : float, optional
        The effective sample size: the Kish size ``(sum w)^2 / sum w^2`` of the sampling
        weights, or the row count without them. ``"auto"`` needs it; an explicit bound
        ignores it.

    Returns
    -------
    tuple of float
        The ``(lower, upper)`` pair, with ``0 < lower < upper <= 1``.

    Raises
    ------
    MethodConfigurationError
        When ``spec`` is a string other than ``"auto"``, ``"auto"`` comes without ``n``,
        or a bound lies outside ``(0, 1]``.
    DataError
        When ``"auto"`` meets an effective size below 3, where the rate is undefined.
    """
    if isinstance(spec, str):
        if spec != "auto":
            raise MethodConfigurationError(
                f"cumulative g_bounds must be 'auto', a float, or a pair; got {spec!r}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if n is None:
            raise MethodConfigurationError(
                "g_bounds='auto' resolves at the effective sample size, and none was given.",
                reason=RefusalReason.INVALID_DECLARATION,
                alternative="Pass n=, or an explicit (lower, upper) pair.",
            )
        return min(CUMULATIVE_BOUND_CAP, _auto_rate(n)), 1.0

    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        lower = float(spec)
        if not 0.0 < lower < 1.0:
            raise MethodConfigurationError(
                f"scalar cumulative g_bounds must lie in (0, 1); got {lower}"
            )
        return lower, 1.0

    lower, upper = (float(v) for v in cast("tuple[float, float]", spec))
    if not 0.0 < lower < upper <= 1.0:
        raise MethodConfigurationError(
            f"cumulative g_bounds pair must satisfy 0 < lower < upper <= 1; got {(lower, upper)}"
        )
    return lower, upper


@dataclass(frozen=True)
class OutcomeScaler:
    """Maps a bounded continuous outcome onto ``[0, 1]`` and back.

    Attributes
    ----------
    lower, upper:
        The assumed support of the outcome.  Estimates are mapped back with
        ``range = upper - lower``; a *level* (a mean such as ``EY1``) maps back as
        ``lower + range * value`` while a *difference* (ATE, ATT, ATC) and every
        influence curve maps back as ``range * value`` — the location shift
        cancels in a contrast and does not affect a centred influence curve.
    """

    lower: float
    upper: float

    @property
    def range(self) -> float:
        return self.upper - self.lower

    @classmethod
    def identity(cls) -> OutcomeScaler:
        """Scaler for outcomes already on ``[0, 1]`` (binary or proportions)."""
        return cls(0.0, 1.0)

    @classmethod
    def from_outcome(
        cls,
        y: FloatArray,
        bounds: tuple[float, float] | None = None,
        *,
        pad: float = 0.1,
    ) -> OutcomeScaler:
        """Derive a scaler from the observed outcome.

        With ``bounds=None`` the observed range is widened by ``pad`` (10% by
        default) on each side, so the targeted estimate is not pinned to the
        sample extremes.  Pass ``bounds`` explicitly whenever the outcome has a
        known support -- it is the analogue of ``Qbounds`` in R's ``tmle``.
        """
        finite = np.asarray(y, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            raise DataError("cannot derive outcome bounds: no finite outcome values")

        if bounds is not None:
            lower, upper = _bounds_pair(bounds, "q_bounds")
            if upper <= lower:
                raise MethodConfigurationError(
                    f"q_bounds must satisfy lower < upper; got {(lower, upper)}",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            if finite.min() < lower or finite.max() > upper:
                raise DataError(
                    "observed outcomes fall outside q_bounds "
                    f"{(lower, upper)}: observed range "
                    f"{(float(finite.min()), float(finite.max()))}",
                    reason=RefusalReason.INVALID_DECLARATION,
                    alternative="Declare q_bounds that contain every observed outcome.",
                )
            return cls(lower, upper)

        lo, hi = float(finite.min()), float(finite.max())
        if hi == lo:
            # Degenerate outcome: widen by a unit so the scaler stays invertible.
            return cls(lo - 0.5, hi + 0.5)
        width = hi - lo
        return cls(lo - pad * width, hi + pad * width)

    def scale(self, y: FloatArray) -> FloatArray:
        """Map outcomes onto ``[0, 1]``."""
        return np.asarray((np.asarray(y, dtype=float) - self.lower) / self.range, dtype=float)

    def unscale_level(self, value: float) -> float:
        """Map a mean back onto the original outcome scale."""
        return self.lower + self.range * value

    def unscale_difference(self, value: float) -> float:
        """Map a contrast of means back onto the original outcome scale."""
        return self.range * value

    def unscale_levels(self, values: FloatArray) -> FloatArray:
        """:meth:`unscale_level` applied elementwise to an array of predictions.

        A matrix of counterfactual predictions -- one column per arm, regime or cell --
        mapped back onto the outcome's own scale.  It is the same ``lower + range * v``
        the scalar method is, and it exists because three call sites had written that
        expression out rather than call a method annotated for one mean.

        The identity scaler returns the array rather than rebuilding it.  That is an
        allocation saved and not a difference: ``0.0 + 1.0 * v`` is ``v`` for every value
        a prediction can take.
        """
        array = np.asarray(values, dtype=float)
        if self.is_identity:
            return array
        return np.asarray(self.lower + self.range * array, dtype=float)

    def unscale_influence(self, ic: FloatArray) -> FloatArray:
        """Map an influence curve back onto the original outcome scale."""
        return np.asarray(self.range * np.asarray(ic, dtype=float), dtype=float)

    @property
    def is_identity(self) -> bool:
        return self.lower == 0.0 and self.upper == 1.0
