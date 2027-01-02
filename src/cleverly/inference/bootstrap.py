"""Full-refit bootstrap inference.

The influence-curve variance is the right default: it is cheap and, when the
nuisance estimators converge fast enough, correct.  It is also asymptotic, and it
can be optimistic in exactly the situations practitioners care about -- small
samples, weak overlap, a heavily targeted fit.  R's ``tmle`` therefore offers
``B > 1`` for a bootstrap, and so does this library.

The bootstrap here is a *full refit*: every replicate re-runs the whole procedure,
nuisance fits included.  Bootstrapping only the targeting step while holding the
nuisance fits fixed would understate the variance, because the nuisance
estimation is itself a source of uncertainty.  The name states that procedure: a
targeted bootstrap is a distinct construction. docs/roadmap.md X55 holds the HAL-TMLE
bootstrap, and F2 holds a targeted bootstrap for other learners.

With clusters, whole clusters are resampled. Resampling rows would destroy the
dependence structure the cluster variance exists to account for. Each sampled
occurrence receives a distinct cluster code, including repeated draws of one source
cluster.

A replicate that cannot run is dropped rather than redrawn, and :attr:`BootstrapResult.n_failed`
counts the drops.  A cross-fitted replicate draws its own split and puts it through the same
preflight an ordinary fit does, so a resample that leaves a treatment arm or an outcome class
out of some training complement is refused there, before any learner.  Redrawing until a
replicate succeeded would select the resamples by the values the split must not read, so the
reported interval is conditional on the replicates that ran and the count says how many did.
Under a rare arm that count is worth reading: the dropped replicates are the ones the arm is
rarest in, so the surviving spread is narrower than the unconditional one.

Observation weights are resampled with their rows and renormalised within each replicate,
which is what keeps every replicate aimed at the same tilted parameter (see
:mod:`cleverly.data.weighting`).  What the bootstrap does *not* do is re-derive the
weights: a replicate inherits the numbers it was given, so if the weights came out of a
fitted selection or calibration model, these intervals condition on that fit exactly as
the influence-curve ones do.  Re-deriving the weights inside each replicate would need
the model that produced them, which the package never sees.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, TypeVar

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary

from .._cautions import Caution, merge, variance_refit
from .._support import UNCLASSIFIED, Support
from .._typing import FloatArray, IntArray
from .._warnings import suppressed as _suppressed
from .._warnings import warn as _warn
from ..exceptions import DataError, _UnidentifiedProjectionError, _WeightlessFoldError
from ..learners._keeping import KeepingError, not_kept
from ..utils.parallel import map_parallel
from ..utils.random import note_fresh_entropy
from .delta import normal_cdf, normal_quantile
from .influence import BootstrapInterval, BootstrapSummary

__all__ = [
    "BootstrapBand",
    "BootstrapInterval",
    "BootstrapResult",
    "bca_acceleration",
    "bca_interval",
    "bootstrap_band",
    "bootstrap_indices",
    "cluster_members",
    "run_bootstrap",
    "run_index_bootstrap",
    "studentized_critical_value",
]


class Resamplable(Protocol):
    """A data container the bootstrap can resample: a row count, clusters and a subset.

    :class:`~cleverly.data.CausalData` and
    :class:`~cleverly.longitudinal.LongitudinalData` both satisfy it.
    """

    @property
    def n(self) -> int: ...

    @property
    def cluster(self) -> IntArray | None: ...

    def subset(self, index: Any) -> Any: ...


_DataT = TypeVar("_DataT", bound=Resamplable)

#: One replicate's refit: each estimand's alias mapped to ``(estimate, standard error)``.
#: The standard error is the replicate fit's own influence-curve standard error on the
#: inference scale.  A studentized band divides by it, so a refit that returns a bare
#: estimate is refused with a :class:`TypeError`.
RefitFn = Callable[[Any], Mapping[str, tuple[float, float]]]
#: A refit that reads the replicate's row index of the original data instead of a
#: materialized resample.  It returns what :data:`RefitFn` returns.
IndexRefitFn = Callable[[IntArray], Mapping[str, tuple[float, float]]]
Resampling = Literal["auto", "iid", "cluster"]
#: The text a refit that breaks the :data:`RefitFn` contract is refused with.
REFIT_CONTRACT = (
    "a bootstrap refit must map each estimand to (estimate, standard error); the standard "
    "error is the replicate fit's own influence-curve standard error"
)


class _Unidentified:
    """What :func:`_run_draws` records for a replicate whose rows did not identify the terms.

    A type of its own, because a worker process returns a copy and a refit can return text.
    """


class _Weightless:
    """A refit that cannot supply all the terms of its fold average."""


@dataclass(frozen=True)
class _BootstrapDraw:
    """One reproducible draw from a resolved bootstrap design."""

    replicate: int
    seed: int
    sequence: np.random.SeedSequence


@dataclass(frozen=True)
class _BootstrapDesign:
    """Resolved bootstrap samples shared by inference and refit assessments."""

    draws: tuple[_BootstrapDraw, ...]
    resampling: Literal["iid", "cluster"]
    cluster: IntArray | None
    members: tuple[IntArray, ...] | None

    def indices(self, data: _DataT, draw: _BootstrapDraw) -> tuple[IntArray, IntArray | None]:
        """Return the row positions of one draw, and the distinct cluster occurrence codes."""
        return _bootstrap_draw(
            data.n,
            self.cluster,
            np.random.default_rng(draw.sequence),
            None if self.members is None else list(self.members),
        )

    def sample(self, data: _DataT, draw: _BootstrapDraw) -> _DataT:
        """Materialize one sample with distinct codes for cluster occurrences."""
        index, occurrence_codes = self.indices(data, draw)
        sample = data.subset(index)
        if occurrence_codes is None:
            return sample
        return replace(sample, cluster=occurrence_codes)


class _IntervalMarks(TypedDict, total=False):
    cautions: tuple[Caution, ...]
    assumptions: tuple[str, ...]
    diagnostic: bool
    withheld: bool
    boundary_node: bool
    hidden_variance: bool
    below_floor: bool
    cluster_floor: int | None


@dataclass(frozen=True)
class BootstrapResult:
    """Bootstrap draws for every estimand, plus how many replicates failed.

    Parameters
    ----------
    draws : dict of str to ndarray
        One array of replicate estimates per estimand alias.
    n_requested : int
        Replicates asked for.
    n_failed : int
        Replicates that raised and were dropped. Weak overlap can leave a resample
        with an empty treatment arm in some stratum, and a cross-fitted replicate is
        also refused by the fold preflight when its own draw leaves an arm or an
        outcome class out of a training complement. Either way the interval below is
        *conditional* on the replicates that ran, and this count is how far it is from
        the one that was asked for.
        A resample that identifies the terms after column scaling counts as a successful refit
        if the rest of the fit succeeds, so fewer draws may be dropped and a bootstrap interval
        may move or become available.
    resampling : str
        Whether rows or clusters were resampled.
    std_errors : dict of str to ndarray, default={}
        One array of replicate standard errors per estimand alias, aligned with
        ``draws``. Each entry is the replicate fit's own standard error: its influence-curve
        standard error, or the estimator's own variance where it keeps one for a studentized
        band (the continuous-time TMLE's switched variance).
        Empty for draws derived after the fit, whose replicates carry no curve.
    n_unidentified : int, default=0
        The failed replicates whose rows did not identify the working model of a
        point-treatment ``msm=`` or ``effect_modification=`` fit, or one of its targeting
        updates. They are part of ``n_failed``. When they are more than half of
        ``n_requested``, :meth:`interval` gives no interval and no standard error
        (:attr:`withheld_reason`).
    n_weightless : int, default=0
        Refits in ``n_failed`` that needed a fold average but had a validation fold with
        no positive weight. If all refits fail and this count is positive, the original
        estimate and analytic interval stand and :attr:`withheld_reason` explains why
        there is no bootstrap interval.
    cautions : dict of str to tuple of Caution, default={}
        What may make each estimand's percentile interval misleading, by estimand alias.
    assumptions : dict of str to tuple of str, default={}
        What each estimand's percentile interval assumes, by estimand alias.
    _first_success : frozenset of str or None, default=None
        Original band candidates before padding missing percentile targets.
    _marks : dict, optional
        Reporting flags from the fitted summaries, keyed by estimand.
    """

    draws: dict[str, FloatArray]
    n_requested: int
    n_failed: int
    resampling: str
    std_errors: dict[str, FloatArray] = field(default_factory=dict)
    n_unidentified: int = 0
    n_weightless: int = 0
    _first_success: frozenset[str] | None = None
    _marks: dict[str, _IntervalMarks] = field(default_factory=dict, repr=False)

    cautions: dict[str, tuple[Caution, ...]] = field(
        metadata={"interval_annotation": True},
        default_factory=dict,
        compare=False,
        repr=False,
        kw_only=True,
    )
    assumptions: dict[str, tuple[str, ...]] = field(
        metadata={"interval_annotation": True},
        default_factory=dict,
        compare=False,
        repr=False,
        kw_only=True,
    )

    def _with_marks(self, summaries: Mapping[str, BootstrapSummary | None]) -> BootstrapResult:
        marks = self._marks.copy()
        cautions = self.cautions.copy()
        assumptions = self.assumptions.copy()
        for name, summary in summaries.items():
            if summary is not None:
                cautions[name] = summary.cautions
                assumptions[name] = summary.assumptions
                marks[name] = _IntervalMarks(
                    diagnostic=summary.diagnostic,
                    withheld=summary.withheld,
                    boundary_node=summary.boundary_node,
                    hidden_variance=summary.hidden_variance,
                    below_floor=summary.below_floor,
                    cluster_floor=summary.cluster_floor,
                )
        return replace(self, _marks=marks, cautions=cautions, assumptions=assumptions)

    @property
    def withheld_reason(self) -> str | None:
        """Why the replicates give no interval, or ``None`` when they may give one.

        If no refit succeeded and a validation fold lacked weight in at least one
        required fold average, the reason gives the failure counts.

        A replicate is lost to the rank rules when its resample holds too few rows of a rare
        feature, so the replicates left are a selected set. Above half of the requested ones
        the interval is withheld. Half is a reporting policy, not a calibrated limit.
        """
        if self.n_weightless and not any(draw.size for draw in self.draws.values()):
            other = self.n_failed - self.n_weightless
            ending = f" and {other} failed for other reasons." if other else "."
            return (
                f"The bootstrap interval is withheld: none of the {self.n_requested} resamples "
                f"could be refitted; {self.n_weightless} left a validation fold without a row of "
                f"positive weight{ending}"
            )
        if 2 * self.n_unidentified <= self.n_requested:
            return None
        return (
            f"The bootstrap interval is withheld: the rows of {self.n_unidentified} of "
            f"{self.n_requested} resamples did not identify the working model's terms, which is "
            "more than half, so the replicates left are a selected set."
        )

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per estimand: the usable replicates and their mean, SD and range.

        A description of the replicate estimates, not an interval: the fitted result says
        whether they give one.

        Parameters
        ----------
        backend : str or None, default=None
            The dataframe library to return, such as ``"pandas"`` or ``"polars"``; ``None``
            uses the default one.

        Returns
        -------
        dataframe
            The columns ``estimand``, ``n_replicates``, ``mean``, ``sd``, ``min`` and
            ``max``, in ``backend``.
        """
        from ..utils.frames import frame_from_dict
        from ._summaries import replicate_rows

        return frame_from_dict(replicate_rows(self), backend=backend)

    def plot(self, name: str | None = None, **kwargs: Any) -> Any:
        """Plot the replicates of one estimand with a normal curve for comparison.

        Parameters
        ----------
        name : str or None, default=None
            The estimand alias; the first one when omitted.
        **kwargs
            Passed to :func:`cleverly.plotting.bootstrap`: ``level=``, ``units=``,
            ``title=`` and ``ax=``.

        Returns
        -------
        Figure
            A histogram of the replicates, a normal density with their mean and standard
            deviation, and the percentile limits marked.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> frame, _ = make_linear_ate(n=120, seed=0)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... )
        >>> result = study.identify(ATE()).estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     n_bootstrap=40,
        ...     random_state=0,
        ... )
        >>> fig = result.bootstrap.plot("ate")
        >>> fig.axes[0].get_ylabel()
        'Density of replicates'
        >>> plt.close(fig)
        """
        from ..plotting import bootstrap

        return bootstrap(self, name=name, **kwargs)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the replicates, laid out like a statsmodels summary.

        For the interval of one estimand, call :meth:`interval`.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds how a replicate is drawn.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._summaries import bootstrap_result_summary

        return bootstrap_result_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from .._summary import short_repr

        return short_repr(
            "BootstrapResult",
            [
                ("estimands", len(self.draws)),
                ("replicates", self.n_requested),
                ("failed", self.n_failed),
                ("resampling", self.resampling),
            ],
        )

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def interval(
        self,
        name: str,
        alpha: float = 0.05,
        *,
        interval: BootstrapInterval = "percentile",
        estimate: float | None = None,
        acceleration: float | None = None,
    ) -> BootstrapSummary:
        """The bootstrap interval and standard error for one estimand.

        The percentile interval takes ``np.quantile`` of the finite draws. It is the
        default: the point of running a bootstrap here is usually that the sampling
        distribution is skewed, and a symmetric interval would throw that information
        away. The BCa interval (:func:`bca_interval`) also corrects the median bias and
        the skew of the draws. The limits and the standard error are ``nan`` with fewer than
        two finite draws, and when :attr:`withheld_reason` states a reason.
        On a fitted result the interval retains the estimand's diagnostic, withholding,
        boundary and cluster-floor flags. Read the attached summary for the support of
        the interval method used in the fit.

        Parameters
        ----------
        name : str
            Estimand alias to summarise.
        alpha : float
            Significance level of the interval.
        interval : {"percentile", "bca"}, default="percentile"
            Which interval to compute.
        estimate : float or None, default=None
            The full-sample estimate, which the BCa bias correction compares the draws
            with. Required with ``interval="bca"``.
        acceleration : float or None, default=None
            The BCa acceleration, from :func:`bca_acceleration`. Required with
            ``interval="bca"``.

        Returns
        -------
        BootstrapSummary
            The interval and the bootstrap standard error for that estimand.

        Raises
        ------
        ValueError
            When ``alpha`` is not strictly between 0 and 1, ``interval`` is not one of the
            two, or ``"bca"`` lacks ``estimate`` or ``acceleration``.
        """
        if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must lie in (0, 1); got {alpha!r}")
        if interval not in ("percentile", "bca"):
            raise ValueError(f"interval must be 'percentile' or 'bca'; got {interval!r}")
        if interval == "bca" and (estimate is None or acceleration is None):
            raise ValueError("a BCa interval needs the full-sample estimate and acceleration")
        marks = self._marks.get(name, _IntervalMarks()).copy()
        marks["cautions"] = self.cautions.get(name, ())
        marks["assumptions"] = self.assumptions.get(name, ())
        draws = self.draws[name]
        finite = draws[np.isfinite(draws)]
        nan = float("nan")
        if finite.size < 2 or self.withheld_reason is not None:
            return BootstrapSummary(
                std_error=nan,
                ci=(nan, nan),
                ci_one_sided_lower=nan,
                ci_one_sided_upper=nan,
                n_replicates=int(finite.size),
                n_requested=self.n_requested,
                n_failed_refits=self.n_failed,
                level=1.0 - float(alpha),
                n_failed=self.n_failed,
                draws=finite,
                interval=interval,
                withheld_reason=self.withheld_reason,
                **marks,
            )
        spread = float(np.std(finite, ddof=1))
        if interval == "bca":
            assert estimate is not None and acceleration is not None
            low, high, z0 = bca_interval(finite, estimate, acceleration, alpha)
            one_lower, _, _ = bca_interval(finite, estimate, acceleration, 2.0 * alpha)
            _, one_upper, _ = bca_interval(finite, estimate, acceleration, 2.0 * alpha)
            return BootstrapSummary(
                std_error=spread,
                ci=(low, high),
                ci_one_sided_lower=one_lower,
                ci_one_sided_upper=one_upper,
                n_replicates=int(finite.size),
                n_requested=self.n_requested,
                n_failed_refits=self.n_failed,
                level=1.0 - float(alpha),
                n_failed=self.n_failed,
                draws=finite,
                interval="bca",
                z0=z0,
                acceleration=float(acceleration),
                **marks,
            )
        low, high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
        return BootstrapSummary(
            std_error=spread,
            ci=(float(low), float(high)),
            ci_one_sided_lower=float(np.quantile(finite, alpha)),
            ci_one_sided_upper=float(np.quantile(finite, 1.0 - alpha)),
            n_replicates=int(finite.size),
            n_requested=self.n_requested,
            n_failed_refits=self.n_failed,
            level=1.0 - float(alpha),
            n_failed=self.n_failed,
            draws=finite,
            **marks,
        )


def cluster_sums(curve: FloatArray, cluster: IntArray | None) -> FloatArray:
    """The influence curve summed within each resampled unit.

    A cluster bootstrap draws whole clusters, so the unit of its acceleration and of its
    influence measures is the cluster sum of the row curve.

    Parameters
    ----------
    curve : ndarray
        ``(n,)`` row influence curve.
    cluster : ndarray or None
        ``(n,)`` cluster codes, or ``None`` for independent rows.

    Returns
    -------
    ndarray
        ``curve`` for ``None``, else one sum per cluster in sorted cluster order.
    """
    values = np.asarray(curve, dtype=float).reshape(-1)
    if cluster is None:
        return values
    _, codes = np.unique(np.asarray(cluster).reshape(-1), return_inverse=True)
    return np.asarray(np.bincount(codes, weights=values), dtype=np.float64)


def bca_acceleration(influence_curve: FloatArray, cluster: IntArray | None = None) -> float:
    r"""The BCa acceleration of an estimate, from its own influence curve.

    :math:`\hat a = \sum_i D_i^3 / (6 (\sum_i D_i^2)^{3/2})`, with :math:`D_i` the
    centred curve of the resampled unit. It equals the skewness of the curve over
    :math:`6\sqrt n`, which is the infinitesimal-jackknife acceleration of Efron (1987) that
    Coyle's thesis (pp. 11-13) applies to a targeted estimate. A positive multiple of the
    curve gives the same value, so a ratio's curve on the log scale and on the ratio scale
    agree. A cluster bootstrap resamples clusters, so with ``cluster`` the curve is first
    summed within each cluster.

    Parameters
    ----------
    influence_curve : ndarray
        ``(n,)`` influence curve of the estimate.
    cluster : ndarray or None, default=None
        ``(n,)`` cluster codes when the bootstrap resamples clusters.

    Returns
    -------
    float
        The acceleration, ``0.0`` for a curve with no spread.
    """
    curve = cluster_sums(influence_curve, cluster)
    centred = curve - curve.mean()
    second = float(np.sum(centred**2))
    if second <= 0.0:
        return 0.0
    return float(np.sum(centred**3) / (6.0 * second**1.5))


def bca_bias_correction(draws: FloatArray, estimate: float) -> float:
    r"""The BCa bias correction :math:`z_0 = \Phi^{-1}(\#\{\psi^*_b < \hat\psi\} / B)`.

    A draw equal to the estimate counts for half, the usual convention for tied draws.

    Parameters
    ----------
    draws : ndarray
        The finite replicate estimates.
    estimate : float
        The full-sample estimate.

    Returns
    -------
    float
        :math:`z_0`, infinite when every draw lies on one side of the estimate.
    """
    values = np.asarray(draws, dtype=float)
    below = np.count_nonzero(values < estimate) + 0.5 * np.count_nonzero(values == estimate)
    return normal_quantile(float(below) / values.size)


#: Rounding slack on ``level (B + 1)``. A level that is an integer rank in exact arithmetic,
#: such as ``Phi(Phi^-1(0.025)) * 200 = 5``, can land a few ulp below it after the round trip.
_RANK_SLACK = 1e-9


def _lower_rank(position: float) -> int:
    """``floor(position)``, treating a position within the slack of an integer as that integer."""
    return math.floor(position + _RANK_SLACK)


def _upper_rank(position: float) -> int:
    """``ceil(position)``, treating a position within the slack of an integer as that integer."""
    return math.ceil(position - _RANK_SLACK)


def _lower_order_statistic(ordered: FloatArray, level: float) -> float:
    """The ``floor(level (B + 1))``-th order statistic, clamped to ``1 .. B``."""
    rank = min(max(_lower_rank(level * (ordered.size + 1)), 1), ordered.size)
    return float(ordered[rank - 1])


def _upper_order_statistic(ordered: FloatArray, level: float) -> float:
    """The ``ceil(level (B + 1))``-th order statistic, clamped to ``1 .. B``."""
    rank = min(max(_upper_rank(level * (ordered.size + 1)), 1), ordered.size)
    return float(ordered[rank - 1])


def bca_interval(
    draws: FloatArray, estimate: float, acceleration: float, alpha: float
) -> tuple[float, float, float]:
    r"""The two-sided BCa interval of finite bootstrap draws.

    The bias correction is :math:`z_0 = \Phi^{-1}(\#\{\psi^*_b < \hat\psi\} / B)`. Each
    limit is read at the level
    :math:`\Phi\bigl(z_0 + (z_0 + z_q) / (1 - \hat a (z_0 + z_q))\bigr)` for
    :math:`q = \alpha/2` and :math:`1 - \alpha/2`. The lower limit is the
    :math:`\lfloor \text{level}\,(B + 1) \rfloor`-th order statistic and the upper limit the
    :math:`\lceil \text{level}\,(B + 1) \rceil`-th, so each limit is a replicate value and
    the interval does not narrow by interpolation.

    Parameters
    ----------
    draws : ndarray
        The finite replicate estimates.
    estimate : float
        The full-sample estimate.
    acceleration : float
        The acceleration :math:`\hat a` (:func:`bca_acceleration`).
    alpha : float
        Significance level of the two-sided interval.

    Returns
    -------
    tuple of float
        The lower limit, the upper limit and :math:`z_0`. The limits are ``nan`` when no
        draw lies on one side of the estimate (so :math:`z_0` is infinite) or when
        :math:`1 - \hat a (z_0 + z_q)` is not positive.
    """
    ordered = np.sort(np.asarray(draws, dtype=float))
    nan = float("nan")
    z0 = bca_bias_correction(ordered, estimate)
    if not math.isfinite(z0):
        return nan, nan, z0
    levels = []
    for quantile in (alpha / 2.0, 1.0 - alpha / 2.0):
        shifted = z0 + normal_quantile(quantile)
        denominator = 1.0 - acceleration * shifted
        if denominator <= 0.0:
            return nan, nan, z0
        levels.append(normal_cdf(z0 + shifted / denominator))
    return (
        _lower_order_statistic(ordered, levels[0]),
        _upper_order_statistic(ordered, levels[1]),
        z0,
    )


@dataclass(frozen=True)
class BootstrapBand:
    r"""A studentized bootstrap sup-t band over several estimands.

    Parameters
    ----------
    critical_value : float
        The :math:`\lceil (1 - \alpha)(B + 1) \rceil`-th order statistic of the replicate
        maxima :math:`\max_j |\psi^*_{bj} - \hat\psi_j| / SE^*_{bj}`.
    bands : dict of str to tuple of float
        One joint interval per estimand alias, :math:`\hat\psi_j \pm c^* \widehat{SE}_j`.
    alpha : float
        Joint significance level.
    n_replicates : int
        Replicates whose every estimate and standard error was finite and positive.
    support : Support, default=UNCLASSIFIED
        Whether a registered row measures the band for the fit. A row that lists the
        ``bootstrap_band`` kind, with every banded estimate supported on it, makes it
        ``supported``. Every other band is ``experimental``.
    """

    critical_value: float
    bands: dict[str, tuple[float, float]]
    alpha: float
    n_replicates: int
    cautions: tuple[Caution, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    assumptions: tuple[str, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    support: Support = UNCLASSIFIED


def studentized_critical_value(
    estimates: FloatArray, draws: FloatArray, std_errors: FloatArray, alpha: float
) -> tuple[float, int]:
    r"""The studentized sup-t critical value of bootstrap draws.

    Each replicate gives :math:`T_b = \max_j |\psi^*_{bj} - \hat\psi_j| / SE^*_{bj}`, with
    :math:`SE^*_{bj}` the replicate fit's own standard error. The critical value is the
    :math:`\lceil (1 - \alpha)(B + 1) \rceil`-th order statistic of the :math:`T_b`.

    Parameters
    ----------
    estimates : ndarray
        ``(J,)`` full-sample estimates.
    draws : ndarray
        ``(B, J)`` replicate estimates.
    std_errors : ndarray
        ``(B, J)`` replicate standard errors.
    alpha : float
        Joint significance level.

    Returns
    -------
    tuple
        The critical value, and the number of replicates it read. A replicate with a
        missing estimate, missing or negative standard error is skipped. A zero standard
        error gives infinite deviation, even at the original estimate. The value
        is ``nan`` when the order statistic lies beyond the replicates read.
    """
    psi = np.asarray(estimates, dtype=float).reshape(1, -1)
    values = np.asarray(draws, dtype=float)
    scale = np.asarray(std_errors, dtype=float)
    usable = np.all(np.isfinite(values) & np.isfinite(scale) & (scale >= 0.0), axis=1)
    errors = scale[usable]
    deviations = np.divide(
        np.abs(values[usable] - psi), errors, out=np.full_like(errors, np.inf), where=errors > 0
    )
    maxima = np.sort(np.max(deviations, axis=1))
    rank = _upper_rank((1.0 - alpha) * (maxima.size + 1))
    if maxima.size == 0 or rank > maxima.size:
        return float("nan"), int(maxima.size)
    return float(maxima[rank - 1]), int(maxima.size)


def bootstrap_band(
    bootstrap: BootstrapResult,
    estimates: Mapping[str, float],
    std_errors: Mapping[str, float],
    *,
    alpha: float,
    support: Support = UNCLASSIFIED,
) -> BootstrapBand | None:
    """The studentized bootstrap sup-t band over ``estimates``.

    Parameters
    ----------
    bootstrap : BootstrapResult
        The replicate draws, with their standard errors.
    estimates : mapping of str to float
        The full-sample estimates to band, by alias. Every alias must have draws and
        replicate standard errors.
    std_errors : mapping of str to float
        The full-sample standard error of each alias.
    alpha : float
        Joint significance level.
    support : Support, default=UNCLASSIFIED
        The band's support, from :func:`~cleverly._support.band_support` with the
        ``bootstrap_band`` kind.

    Returns
    -------
    BootstrapBand or None
        One joint interval per alias. If too few usable draws remain for the rank,
        the critical value and limits are NaN. An infinite critical value gives
        a warning and no band.

    Raises
    ------
    DataError
        When the replicates give no interval (:attr:`BootstrapResult.withheld_reason`).
    """
    if bootstrap.withheld_reason is not None:
        raise DataError(bootstrap.withheld_reason)
    names = list(estimates)
    draws = np.column_stack([bootstrap.draws[name] for name in names])
    scale = np.column_stack([bootstrap.std_errors[name] for name in names])
    centre = np.array([estimates[name] for name in names], dtype=float)
    critical, used = studentized_critical_value(centre, draws, scale, alpha)
    if np.isinf(critical):
        _warn(
            "No bootstrap band because too many draws have a standard error of 0 for an estimate.",
            UserWarning,
            stacklevel=2,
        )
        return None
    bands = {
        name: (
            float(estimates[name] - critical * std_errors[name]),
            float(estimates[name] + critical * std_errors[name]),
        )
        for name in names
    }
    return BootstrapBand(
        cautions=merge(item for name in names for item in bootstrap.cautions.get(name, ())),
        assumptions=tuple(
            dict.fromkeys(note for name in names for note in bootstrap.assumptions.get(name, ()))
        ),
        critical_value=critical,
        bands=bands,
        alpha=alpha,
        n_replicates=used,
        support=support,
    )


def cluster_members(cluster: IntArray) -> list[IntArray]:
    """Row indices belonging to each cluster, in sorted cluster order.

    One stable ``argsort`` and a split, rather than a ``codes == code`` scan per
    cluster: the latter is ``O(n_clusters * n)``, which dominates a cluster bootstrap
    once there are more than a handful of clusters.
    """
    codes = np.asarray(cluster).reshape(-1)
    order = np.argsort(codes, kind="stable")
    _, starts = np.unique(codes[order], return_index=True)
    return [group.astype(np.int64) for group in np.split(order, starts[1:])]


def bootstrap_indices(
    n: int,
    cluster: IntArray | None,
    rng: np.random.Generator,
    members: list[IntArray] | None = None,
) -> IntArray:
    """Row indices for one bootstrap replicate.

    Without clusters this is an ordinary ``n``-out-of-``n`` resample.  With clusters,
    ``n_c`` clusters are drawn with replacement and every row of each drawn cluster
    is included, so the replicate has the same dependence structure as the original
    sample (and, for unbalanced clusters, a slightly different row count).

    Parameters
    ----------
    members : list of ndarray or None
        Precomputed :func:`cluster_members` output.  Building it is ``O(n log n)`` and
        does not depend on the draw, so :func:`run_bootstrap` builds it once and passes
        it to every replicate rather than paying for it thousands of times.
    """
    index, _ = _bootstrap_draw(n, cluster, rng, members)
    return index


def _bootstrap_draw(
    n: int,
    cluster: IntArray | None,
    rng: np.random.Generator,
    members: list[IntArray] | None = None,
) -> tuple[IntArray, IntArray | None]:
    """Draw rows and, for cluster samples, one code per sampled occurrence."""
    if cluster is None:
        return rng.integers(0, n, size=n, dtype=np.int64), None

    groups = cluster_members(cluster) if members is None else members
    drawn = rng.integers(0, len(groups), size=len(groups))
    selected = [groups[int(k)] for k in drawn]
    index = np.concatenate(selected).astype(np.int64)
    occurrence_codes = np.repeat(
        np.arange(len(selected), dtype=np.int64),
        [group.size for group in selected],
    )
    return index, occurrence_codes


def _working_model_records(
    replicates: int, coefficients: int, name_bytes: int, rows: int, clusters: int
) -> int:
    """Parent storage retained across all refits, independent of worker concurrency."""
    if not replicates or not coefficients:
        return 0
    # One design and collection workspace. Only a cluster design keeps row
    # indices between draws, in one owned int64 array per tuple entry.
    design = 8192
    if clusters:
        from sys import getsizeof

        design += rows * 8 + clusters * (
            getsizeof(np.empty(0, dtype=np.int64)) + np.dtype(np.intp).itemsize
        )
    # Each draw keeps its seed, containers, pairs, output columns and fresh keys.
    return design + replicates * (1024 + 320 * coefficients + name_bytes)


def _bootstrap_design(
    data: Resamplable,
    *,
    n_replicates: int,
    resampling: Resampling,
    random_state: int | None,
) -> _BootstrapDesign:
    """Resolve and draw one bootstrap design without changing inference draw order."""
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be positive; got {n_replicates}")
    if getattr(data, "replicates", None) is not None:
        # Every draw would refuse to repeat a unit of the design (X2), so each would be
        # dropped as failed: the replicate design's own refusal is the reason.
        from ..exceptions import CapabilityError
        from .replicate import BOOTSTRAP_REFUSAL

        raise CapabilityError.from_refusal(BOOTSTRAP_REFUSAL)
    if resampling not in ("auto", "iid", "cluster"):
        raise ValueError("resampling must be 'auto', 'iid', or 'cluster'")
    use_clusters = data.cluster is not None if resampling == "auto" else resampling == "cluster"
    if use_clusters and data.cluster is None:
        raise ValueError("resampling='cluster' requires the data to carry cluster ids")

    if random_state is None:
        note_fresh_entropy()
    sequences = np.random.SeedSequence(random_state).spawn(n_replicates)
    codes = data.cluster if use_clusters else None
    members = None if codes is None else cluster_members(codes)
    draws = []
    for replicate, sequence in enumerate(sequences):
        draws.append(
            _BootstrapDraw(
                replicate=replicate,
                seed=int(sequence.generate_state(1)[0]),
                sequence=sequence,
            )
        )
    return _BootstrapDesign(
        draws=tuple(draws),
        resampling="cluster" if use_clusters else "iid",
        cluster=codes,
        members=None if members is None else tuple(members),
    )


def run_bootstrap(
    data: Resamplable,
    refit: RefitFn,
    *,
    n_replicates: int,
    resampling: Resampling = "auto",
    random_state: int | None = None,
    n_jobs: int = 1,
    _targets: tuple[str, ...] | None = None,
) -> BootstrapResult:
    """Run ``n_replicates`` full-refit bootstrap replicates.

    Parameters
    ----------
    data : CausalData or LongitudinalData
        Validated study data to resample.
    refit : callable
        Maps a resampled container of the same type to a mapping of estimand name to
        ``(estimate, standard error)`` (:data:`RefitFn`).  Replicates that raise are
        dropped and counted rather than aborting the run: with weak overlap a resample
        can easily end up with an empty treatment arm in some stratum.
    n_replicates : int
        How many replicates to draw.
    resampling : {"auto", "iid", "cluster"}
        ``"auto"`` resamples clusters when the data has them, and rows otherwise.
        ``"iid"`` always resamples rows. ``"cluster"`` requires cluster ids and is
        refused without them. Any other value is refused.
    random_state : int or None
        Seed for the replicate draws.
    n_jobs : int
        Number of joblib workers.
    _targets : tuple of str or None, default=None
        Fitted names for attached percentile intervals. Otherwise use the first success.

    Returns
    -------
    BootstrapResult
        The replicate estimates and standard errors, and how many replicates failed.

    Raises
    ------
    TypeError
        When a replicate's refit returns anything but ``(estimate, standard error)`` pairs.
    """
    if n_replicates < 2:
        raise ValueError(f"n_replicates must be at least 2; got {n_replicates}")
    design = _bootstrap_design(
        data,
        n_replicates=n_replicates,
        resampling=resampling,
        random_state=random_state,
    )
    return _run_draws(
        design, lambda draw: refit(design.sample(data, draw)), n_replicates, n_jobs, _targets
    )


def run_index_bootstrap(
    data: Resamplable,
    refit: IndexRefitFn,
    *,
    n_replicates: int,
    random_state: int | None = None,
    n_jobs: int = 1,
    _targets: tuple[str, ...] | None = None,
) -> BootstrapResult:
    """Run row-resampling replicates whose refit reads the row index, not a resample.

    The draws are the ones :func:`run_bootstrap` takes for the same ``random_state`` with
    ``resampling="iid"``: replicate ``b`` reads the row index that :func:`run_bootstrap`
    would subset ``data`` with.  A refit that computes the resample's fit from the index,
    such as a frequency-weighted replicate on the distinct rows, therefore reports the
    replicates a materialized refit reports.

    Parameters
    ----------
    data : CausalData or LongitudinalData
        Validated study data. Its clusters, if any, are refused: this draw is by row.
    refit : callable
        Maps a ``(n,)`` row index, repeats kept, to a mapping of estimand name to
        ``(estimate, standard error)``. Replicates that raise are dropped and counted.
    n_replicates : int
        How many replicates to draw.
    random_state : int or None
        Seed for the replicate draws.
    n_jobs : int
        Number of joblib workers.
    _targets : tuple of str or None, default=None
        Fitted names for attached percentile intervals. Otherwise use the first success.

    Returns
    -------
    BootstrapResult
        The replicate estimates and standard errors, and how many replicates failed.

    Raises
    ------
    ValueError
        When ``data`` carries cluster ids.
    TypeError
        When a replicate's refit returns anything but ``(estimate, standard error)`` pairs.
    """
    if n_replicates < 2:
        raise ValueError(f"n_replicates must be at least 2; got {n_replicates}")
    if data.cluster is not None:
        raise ValueError("an index bootstrap resamples rows; clustered data resamples clusters")
    design = _bootstrap_design(
        data, n_replicates=n_replicates, resampling="iid", random_state=random_state
    )

    def call(draw: _BootstrapDraw) -> Mapping[str, tuple[float, float]]:
        index, _ = _bootstrap_draw(data.n, None, np.random.default_rng(draw.sequence))
        return refit(index)

    return _run_draws(design, call, n_replicates, n_jobs, _targets)


def _pair(value: Any) -> tuple[float, float]:
    """One refit entry as ``(estimate, standard error)``, or the contract's ``TypeError``."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise TypeError(f"{REFIT_CONTRACT}; got {value!r}")
    return float(value[0]), float(value[1])


def _run_draws(
    design: _BootstrapDesign,
    call: Callable[[_BootstrapDraw], Mapping[str, Any]],
    n_replicates: int,
    n_jobs: int,
    targets: tuple[str, ...] | None,
) -> BootstrapResult:
    """Run one refit per draw, drop the replicates that raise, and collect the rest."""

    def replicate(draw: _BootstrapDraw) -> Mapping[str, Any] | _Unidentified | _Weightless | None:
        try:
            with variance_refit():
                return call(draw)
        except KeepingError:
            raise  # a defect in cleverly, never a failed replicate
        except _UnidentifiedProjectionError:
            return _Unidentified()
        except _WeightlessFoldError:
            return _Weightless()
        except Exception:
            return None

    with _suppressed(), not_kept("bootstrap replicate"):
        # Replicates routinely trip positivity and convergence warnings; surfacing
        # them once per replicate would bury the real output, and recording them would
        # put a resample's warning on the main fit.
        outcomes = map_parallel(replicate, design.draws, n_jobs=n_jobs)

    # Outside the guard above: a refit that breaks the contract is a programming error, and
    # counting it as a failed replicate would report an interval from no replicates.
    successes = [
        {name: _pair(value) for name, value in row.items()}
        for row in outcomes
        if row is not None and not isinstance(row, (_Unidentified, _Weightless))
    ]
    n_failed = len(outcomes) - len(successes)
    n_unidentified = sum(isinstance(row, _Unidentified) for row in outcomes)
    n_weightless = sum(isinstance(row, _Weightless) for row in outcomes)
    if not successes and not n_weightless:
        if n_unidentified == n_failed:
            raise RuntimeError(
                f"all {n_replicates} bootstrap replicates failed: no resample identified the "
                "working model's terms. A feature is too rare to bootstrap; merge the rare level "
                "of the modifier into another, drop the term, or fit without n_bootstrap."
            )
        cause = (
            f" The rows of {n_unidentified} of them did not identify the working model's terms."
            if n_unidentified
            else ""
        )
        raise RuntimeError(
            f"all {n_replicates} bootstrap replicates failed; the fit is too unstable to "
            f"bootstrap.{cause} Check res.diagnostics.support() and consider tighter g_bounds."
        )
    if n_failed:
        cause = (
            f"; in {n_unidentified} of them the resample did not identify the working model's terms"
            if n_unidentified
            else ""
        )
        if n_weightless:
            cause += (
                f"; in {n_weightless} of them the resample left a validation fold without a row "
                "of positive weight"
            )
            other = n_failed - n_weightless - n_unidentified
            if other:
                cause += f"; {other} failed for other reasons"
            if not successes:
                cause += ". No draw is left, so the fit reports no bootstrap interval"
        _warn(
            f"{n_failed} of {n_replicates} bootstrap replicates failed and were dropped{cause}",
            UserWarning,
            stacklevel=3,
        )

    first = tuple(successes[0]) if successes else (targets or ())
    names = first if targets is None else targets
    missing = (np.nan, np.nan)
    draws = {
        name: np.array([row.get(name, missing)[0] for row in successes], dtype=float)
        for name in names
    }
    std_errors = {
        name: np.array([row.get(name, missing)[1] for row in successes], dtype=float)
        for name in names
    }
    return BootstrapResult(
        draws=draws,
        n_requested=n_replicates,
        n_failed=n_failed,
        resampling=design.resampling,
        std_errors=std_errors,
        n_unidentified=n_unidentified,
        n_weightless=n_weightless,
        _first_success=frozenset(first) if targets is not None else None,
    )
