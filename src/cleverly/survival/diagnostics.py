"""The diagnostics of a continuous-time survival fit.

:class:`~cleverly.assessment.DiagnosticsFacade` returns these reports from
``result.diagnostics.support()``, ``score_equations()`` and ``nuisance_models()`` on a
:class:`~cleverly.survival.ContinuousSurvivalResult`. Each one reads
:class:`~cleverly.survival.ContinuousSurvivalRecord` and refits nothing.
``result.diagnostics.truncation_curve()`` returns :func:`continuous_truncation_curve`, which
refits the initial hazards from the stored estimator and data. :func:`censored_pit` reads the
censored PIT of the survival and censoring curves at another bin count than the nuisance
report's, and :func:`local_calibration` tests whether they are calibrated given the covariates.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Final

import numpy as np

from .._refusal import NO_ALTERNATIVE, Refusal, RefusalReason
from .._summary import vocabulary
from ..exceptions import CapabilityError
from . import _pit
from .result import level_name

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .result import ContinuousSurvivalResult

__all__ = [
    "CensoredPIT",
    "ContinuousSurvivalNuisances",
    "ContinuousSurvivalScores",
    "ContinuousSurvivalSupport",
    "LocalCalibration",
    "NuisanceSelection",
    "RiskCalibration",
    "censored_pit",
    "continuous_truncation_curve",
    "default_regressor",
    "local_calibration",
    "nuisance_report",
    "score_report",
    "support_report",
]

#: The quantiles each probability is summarized at, as the point support report reads them.
QUANTILES: tuple[float, ...] = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
#: The thresholds of the propensity tail shares, as the point support report reads them.
THRESHOLDS: tuple[float, ...] = (0.01, 0.025, 0.05, 0.1)


@dataclass(frozen=True)
class ContinuousSurvivalSupport:
    """Overlap of the treatment and censoring fits of a continuous-time survival fit.

    The clever covariate of arm :math:`a` divides by
    :math:`\\hat\\pi(a \\mid L)\\hat S_c(u^- \\mid a, L)` at every time :math:`u` up to the
    target, bounded below by :attr:`weight_floor`. The report summarizes both factors as
    fitted and the share of cells the floor raised.

    Parameters
    ----------
    n : int
        The number of units.
    arms : tuple of str
        ``(reference, treated)``.
    horizons : tuple of float
        The target times.
    propensity_quantiles : dict of str to dict of float to float
        Quantiles of the estimated probability of the treated arm,
        :math:`\\hat\\pi(1 \\mid L)`, over every row (``"overall"``) and within each arm,
        keyed by the arm label.
    tail_mass : dict of float to dict of str to float
        The share of rows with :math:`\\hat\\pi(1 \\mid L)` below each threshold
        (``"below"``) and above one minus it (``"above"``).
    effective_sample_size : dict of str to dict of str to float
        For each arm label, its row count (``"n"``), the Kish effective sample size of the
        weights :math:`1 / \\hat\\pi(a \\mid L)` over its rows (``"effective"``), and their
        ratio (``"ratio"``).
    censoring_quantiles : dict of float to dict of float to float
        For each target time, quantiles of each row's estimated probability of remaining
        uncensored just before it under its received arm, :math:`\\hat S_c(t_k^- \\mid A, L)`.
    weight_floor : float
        The lower bound the targeting weights applied to
        :math:`\\hat\\pi(a \\mid L)\\hat S_c(u^- \\mid a, L)`.
    bounded_share : float
        The share of (unit, time) cells of each unit's received arm, while it is followed,
        that the floor raised.
    last_time_floor_share : float
        The share of (unit, arm) pairs, over both arms, below the floor at the last target
        time: the counterfactual reach of the floor. Reported and not graded.
    frozen_share : float
        The share of (unit, arm) pairs the walk held for a step to keep a survival above its
        floor.
    cross_fitted : bool
        Whether the probabilities were predicted out of fold.
    """

    n: int
    arms: tuple[str, str]
    horizons: tuple[float, ...]
    propensity_quantiles: dict[str, dict[float, float]]
    tail_mass: dict[float, dict[str, float]]
    effective_sample_size: dict[str, dict[str, float]]
    censoring_quantiles: dict[float, dict[float, float]]
    weight_floor: float
    bounded_share: float
    last_time_floor_share: float
    frozen_share: float
    cross_fitted: bool

    @property
    def severity(self) -> str:
        """``"adequate"``, ``"strain"`` or ``"serious"`` by :attr:`bounded_share`.

        The tiers are the point support report's truncation tiers
        (:data:`~cleverly.sensitivity.positivity.STRAIN_SHARE` and
        :data:`~cleverly.sensitivity.positivity.SERIOUS_SHARE`), read on the share of cells
        the floor raised. No effective-sample-size ratio is graded.
        """
        from ..sensitivity.positivity import SERIOUS_SHARE, STRAIN_SHARE

        if self.bounded_share > SERIOUS_SHARE:
            return "serious"
        if self.bounded_share > STRAIN_SHARE:
            return "strain"
        return "adequate"


@dataclass(frozen=True)
class ContinuousSurvivalScores:
    """The score equations of the targeting walk, as it ended.

    The walk stops when every target's :math:`|P_n D^*| / \\hat\\sigma` is at or below
    :attr:`cutoff`, the rule of Rytgaard and van der Laan (2024), Section 4.3.

    Parameters
    ----------
    names : tuple of str
        Each targeted risk, in the walk's order.
    standardized_score : tuple of float
        Each target's final :math:`|P_n D^*| / \\hat\\sigma`.
    cutoff : float
        The stopping bound.
    converged : bool
        Whether the walk reached the cutoff.
    steps : int
        Accepted steps.
    halvings : int
        Rejected steps.
    off_grid_share : float
        The share of random times in the window, among those where a score is not
        identically zero, at which the score equation holds to the cutoff.
    """

    names: tuple[str, ...]
    standardized_score: tuple[float, ...]
    cutoff: float
    converged: bool
    steps: int
    halvings: int
    off_grid_share: float

    @property
    def passed(self) -> bool:
        """Whether every standardized score is at or below the cutoff."""
        return bool(all(score <= self.cutoff for score in self.standardized_score))

    @property
    def worst_ratio(self) -> float:
        """The largest standardized score as a multiple of the cutoff."""
        return float(max(self.standardized_score) / self.cutoff)


@dataclass(frozen=True)
class NuisanceSelection:
    """One nuisance model's cross-validated selection.

    Parameters
    ----------
    role : str
        What the model estimates, such as ``"hazard of cause death"``.
    members : tuple of str
        The candidates.
    losses : tuple of float
        Each candidate's cross-validated loss: the negative log partial likelihood for a
        hazard and the log loss for the treatment model. ``nan`` for a one-member library,
        which is not cross-validated, and empty for a supplied treatment learner.
    chosen : str
        The selected candidate.
    """

    role: str
    members: tuple[str, ...]
    losses: tuple[float, ...]
    chosen: str


#: The level at which a licensed censored PIT reading rejects a curve.
PIT_LEVEL: Final[float] = 0.05

#: Why an in-sample fit's censored PIT shows its bins and withholds the test.
IN_SAMPLE_TEXT: Final[str] = (
    "The curves of an in-sample fit were fitted on the rows the check reads, so the held-out "
    "null of the test does not hold and the histogram reads optimistic. Refit with "
    "cross_fit=True for the test."
)
#: Why an in-sample ``longitudinal`` fit's readings are withheld: its folds are ``n_folds``.
LONGITUDINAL_IN_SAMPLE_TEXT: Final[str] = (
    "The hazards of an in-sample fit were fitted on the units the check reads, so the held-out "
    "null of the test does not hold. Refit with n_folds > 1 for the test."
)
#: Why a reading at another bin count prints no verdict.
OTHER_BINS_TEXT: Final[str] = f"the verdict is calibrated at {_pit.DEFAULT_BINS} bins"
#: Why a result built by hand gives no reading.
NO_DATA_TEXT: Final[str] = "the result holds no data, so the rows' times and statuses are unknown"

#: What a censored PIT reading cannot show, printed with every reading.
PIT_CAVEATS: Final[tuple[str, ...]] = (
    "The test reads only under the estimator's own assumption that censoring is independent "
    "of the event times given treatment and baseline covariates.",
    "It tests the fitted curves on [0, last], up to the last target time or restricted "
    "horizon (grid_end is the last observed time there), the censoring curve on [0, last) "
    "since its fit stops short of last, and it is global over the covariates: a curve equal "
    "to the true law given fewer covariates passes.",
    "The more rows are censored, the more of each row's mass the curve itself spreads and "
    "the less the test can see; with heavy early censoring any curve looks calibrated "
    "(Haider et al. 2020, footnote 24). Read the censored share and the events per merged "
    "group.",
    "An omitted interaction between covariates can leave the curve close to the law given "
    "fewer covariates, which this global test passes.",
    "The null is the calibration of the fitted curves. An efficient, correctly specified "
    "model's estimation error makes the test conservative, another learner's can move it "
    "either way, and calibration is necessary, not sufficient, for the rate the estimator "
    "needs.",
)

#: What the time-t risk table cannot show, printed with every table.
RISK_CAVEATS: Final[tuple[str, ...]] = (
    "Descriptive: no source gives a variance for the binned IPCW observed risk, so the table "
    "prints no interval and no verdict.",
    "The observed risk weighs each event by the fit's own censoring curve, the curve the "
    "censoring run of the censored PIT tests, and it is biased when that curve is wrong "
    "(Mogensen, Ishwaran and Gerds 2012, Section 6.2).",
)


@dataclass(frozen=True)
class CensoredPIT:
    """The censored PIT of one fitted curve: its histogram and the test of its bins.

    Each row spreads unit mass uniformly over an interval of :math:`[0, 1]` read off the
    fitted curve at its own time (:mod:`cleverly.survival._pit`); under a calibrated curve
    each bin's expected mass is its width. The low bins are merged until each group holds
    :data:`~cleverly.survival._pit.MERGE_EVENTS` observed occurrences, and a Wald statistic
    centred at the null compares the group masses with their widths.

    Parameters
    ----------
    curve : {"survival", "censoring"}
        The all-cause survival curve, whose occurrences are events of any cause, or the
        censoring curve, whose occurrences are censorings.
    bins : int
        The number of equal bins.
    edges : tuple of float
        The ``bins + 1`` bin edges.
    masses : tuple of float
        Each bin's mean mass over the rows; empty when the result holds no data.
    events_per_bin : tuple of int
        The observed occurrences in each bin, counted at the lower end of their intervals.
    groups : tuple of tuple of int
        The merged groups as ``(first, stop)`` bin positions, ``stop`` excluded.
    last : float
        The last target time or restricted horizon: the curves are tested on
        :math:`[0, \\text{last}]`.
    grid_end : float
        :math:`u_M`, the last observed time at or before ``last``. A row followed past it is
        read as censored there in both runs. The censoring fit stops short of ``last``, so the
        censoring run also reads a censoring at ``last`` as censored, at :math:`G(\\text{last}^-)`.
    n : int
        The rows.
    censored_share : float or None
        The share of rows censored in this run: censored before ``grid_end`` (for the
        censoring run, an event before it) or followed past it (for the censoring run, to
        ``last``).
    events : int or None
        The run's observed occurrences: events at or before ``grid_end``, or censorings
        before ``last``.
    statistic : float or None
        The Wald statistic, or ``None`` when the test is withheld.
    df : int or None
        Its degrees of freedom.
    p_value : float or None
        Its p-value.
    passed : bool or None
        ``False`` when a licensed rule rejects the curve at the 5% level, and ``None``
        otherwise: a check can show a problem but cannot certify a curve. A licensed reading
        that does not reject carries :attr:`scope_sentence`; an unlicensed one carries
        :attr:`reason`.
    in_sample : bool
        Whether the curves were fitted on the rows the check reads.
    reason : str or None
        Why the test is withheld or prints no verdict.
    scope_sentence : str or None
        The interpretation text of a licensed verdict: the covering registry row's sentence,
        with the study's measured size, power and blind spot. It is like
        :attr:`~cleverly.validation.RefutationTest.scope_sentence`, except that it is
        ``None`` when no verdict is licensed, and :attr:`reason` then carries the descriptive
        line.
    caveats : tuple of str
        What the reading cannot show.
    backend : str or None
        The dataframe backend of the fit's data, which :meth:`to_frame` returns.
    """

    curve: str
    bins: int
    edges: tuple[float, ...]
    masses: tuple[float, ...]
    events_per_bin: tuple[int, ...]
    groups: tuple[tuple[int, int], ...]
    last: float
    grid_end: float
    n: int
    censored_share: float | None
    events: int | None
    statistic: float | None
    df: int | None
    p_value: float | None
    passed: bool | None
    in_sample: bool
    reason: str | None
    scope_sentence: str | None = None
    caveats: tuple[str, ...] = PIT_CAVEATS
    backend: str | None = None

    def __repr__(self) -> str:
        """One line: the curve, its bins and the test's p-value or that it is withheld."""
        test = "withheld" if self.p_value is None else f"p = {self.p_value:.3g}"
        return f"CensoredPIT({self.curve} curve, {self.bins} bins, n = {self.n}, {test})"

    def to_frame(self) -> Any:
        """The histogram, one row per bin.

        Returns
        -------
        DataFrame
            Each bin's edges, mass, the uniform mass it is compared with, its observed
            occurrences and its merged group.
        """
        from ..utils.frames import emit_frame

        group = np.empty(self.bins, dtype=int)
        for position, (first, stop) in enumerate(self.groups):
            group[first:stop] = position
        held = bool(self.masses)
        return emit_frame(
            {
                "low": np.asarray(self.edges[:-1], dtype=float),
                "high": np.asarray(self.edges[1:], dtype=float),
                "mass": np.asarray(self.masses if held else [np.nan] * self.bins),
                "uniform": np.full(self.bins, 1.0 / self.bins),
                "events": np.asarray(self.events_per_bin if held else [0] * self.bins),
                "group": group if self.groups else np.zeros(self.bins, dtype=int),
            },
            backend=self.backend,
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot the histogram against the uniform line.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`cleverly.plotting.calibration`.

        Returns
        -------
        Figure
            One panel.
        """
        from ..plotting import calibration

        return calibration(self, **kwargs)


@dataclass(frozen=True)
class RiskCalibration:
    """Predicted against IPCW observed risk of one cause at one target time, per decile.

    The rows are binned at the deciles of their predicted risk
    :math:`\\hat F_j(t \\mid A_i, L_i)` (duplicate edges collapse, so tied rows share a bin).
    A bin's observed risk is :math:`n_b^{-1}\\sum_{i \\in b} 1(\\tilde T_i \\le t, D_i = j) /
    \\hat G(\\tilde T_i^- \\mid A_i, L_i)`, with :math:`\\hat G` the fit's censoring curve,
    which estimates the bin's mean risk when that curve is right. Descriptive: it carries no
    interval and no verdict.

    Parameters
    ----------
    horizon : float
        The target time.
    cause : str
        The cause label.
    low : tuple of float
        Each bin's smallest predicted risk.
    high : tuple of float
        Each bin's largest predicted risk.
    rows : tuple of int
        The rows in each bin.
    predicted : tuple of float
        Each bin's mean predicted risk.
    observed : tuple of float
        Each bin's IPCW observed risk; ``nan`` (undefined) in a bin with an event row at
        :math:`\\hat G(\\tilde T_i^-) = 0`, whose weight is infinite, which
        :attr:`below_floor` counts.
    events : tuple of int
        Each bin's rows with an event of the cause at or before the target time.
    largest_weight : tuple of float
        The largest weight :math:`1 / \\hat G(\\tilde T_i^-)` among those rows, ``nan`` with
        none and ``inf`` with one at :math:`\\hat G(\\tilde T_i^-) = 0`.
    below_floor : tuple of float
        The share of those rows with :math:`\\hat G(\\tilde T_i^-)` below
        :attr:`weight_floor`, ``nan`` with none.
    weight_floor : float
        The fit's floor on :math:`\\hat\\pi(a \\mid L)\\hat S_c(u^- \\mid a, L)`.
    in_sample : bool
        Whether the curves were fitted on the rows the table reads.
    passed : None
        Always ``None``: the table states no verdict.
    caveats : tuple of str
        What the table cannot show.
    backend : str or None
        The dataframe backend of the fit's data, which :meth:`to_frame` returns.
    """

    horizon: float
    cause: str
    low: tuple[float, ...]
    high: tuple[float, ...]
    rows: tuple[int, ...]
    predicted: tuple[float, ...]
    observed: tuple[float, ...]
    events: tuple[int, ...]
    largest_weight: tuple[float, ...]
    below_floor: tuple[float, ...]
    weight_floor: float
    in_sample: bool
    passed: None = None
    caveats: tuple[str, ...] = RISK_CAVEATS
    backend: str | None = None

    def __repr__(self) -> str:
        """One line: the cause, the target time and the number of bins."""
        return (
            f"RiskCalibration(cause {self.cause} at t = {self.horizon:.4g}, {len(self.rows)} bins)"
        )

    def to_frame(self) -> Any:
        """The table, one row per bin.

        Returns
        -------
        DataFrame
            Each bin's predicted range, rows, mean predicted and observed risk, events,
            largest weight and share below the floor.
        """
        from ..utils.frames import emit_frame

        return emit_frame(
            {
                name: np.asarray(getattr(self, name))
                for name in (
                    "low",
                    "high",
                    "rows",
                    "predicted",
                    "observed",
                    "events",
                    "largest_weight",
                    "below_floor",
                )
            },
            backend=self.backend,
        )


@dataclass(frozen=True)
class ContinuousSurvivalNuisances:
    """The hazard, censoring and treatment selections of a continuous-time survival fit.

    Parameters
    ----------
    rows : tuple of NuisanceSelection
        Each cause's hazard, the censoring hazard and the treatment model. A cross-fitted
        fit records the first fold's selections.
    cross_fitted : bool
        Whether the nuisances were fitted out of fold.
    n_folds : int
        The number of cross-fitting folds, ``1`` for a full-sample fit.
    grid_size : int
        The number of distinct observed times up to the last target.
    calibration : dict of str to CensoredPIT
        The censored PIT of the all-cause survival curve (``"survival"``) and of the censoring
        curve (``"censoring"``), at :data:`~cleverly.survival._pit.DEFAULT_BINS` bins
        (:func:`censored_pit`).
    risk_calibration : tuple of RiskCalibration
        The predicted against IPCW observed risk of each cause at each target time, target
        times first, then causes in cause order; empty when the result holds no data.
    """

    rows: tuple[NuisanceSelection, ...]
    cross_fitted: bool
    n_folds: int
    grid_size: int
    calibration: dict[str, CensoredPIT]
    risk_calibration: tuple[RiskCalibration, ...]

    #: The battery's row label: this fit has no outcome regression to name.
    check_label: ClassVar[str] = vocabulary.CONTINUOUS_SURVIVAL_NUISANCE_NAME


def _quantiles(values: Any) -> dict[float, float]:
    return {q: float(np.quantile(values, q)) for q in QUANTILES}


def _kish(weights: Any) -> float:
    from ..sensitivity.positivity import _kish_ess

    return _kish_ess(weights)


def support_report(result: ContinuousSurvivalResult) -> ContinuousSurvivalSupport:
    """The overlap of the treatment and censoring fits, read off the record.

    Parameters
    ----------
    result : ContinuousSurvivalResult
        A continuous-time survival fit.

    Returns
    -------
    ContinuousSurvivalSupport
        The report.
    """
    record = result.record
    p1 = np.asarray(record.p1, dtype=float)
    arm = np.asarray(record.arm)
    # Each row's censoring survival just before each target time, under its received arm.
    received_retention = np.asarray(record.retention_before)[arm, np.arange(arm.size)]
    received = np.where(arm == 1, p1, 1.0 - p1)
    labels = result.arms
    quantiles = {"overall": _quantiles(p1)}
    ess: dict[str, dict[str, float]] = {}
    for code, label in enumerate(labels):
        rows = arm == code
        quantiles[label] = _quantiles(p1[rows])
        effective = _kish(1.0 / received[rows])
        count = float(rows.sum())
        ess[label] = {"n": count, "effective": effective, "ratio": effective / count}
    return ContinuousSurvivalSupport(
        n=result.n,
        arms=labels,
        horizons=result.horizons,
        propensity_quantiles=quantiles,
        tail_mass={
            t: {"below": float(np.mean(p1 < t)), "above": float(np.mean(p1 > 1.0 - t))}
            for t in THRESHOLDS
        },
        effective_sample_size=ess,
        censoring_quantiles={
            time: _quantiles(received_retention[:, k]) for k, time in enumerate(result.horizons)
        },
        weight_floor=float(record.weight_floor),
        bounded_share=float(record.bounded_share),
        last_time_floor_share=float(record.last_time_floor_share),
        frozen_share=float(record.frozen_share),
        cross_fitted=bool(record.cross_fitted),
    )


def score_report(result: ContinuousSurvivalResult) -> ContinuousSurvivalScores:
    """The standardized scores of the targeting walk against its cutoff.

    Parameters
    ----------
    result : ContinuousSurvivalResult
        A continuous-time survival fit.

    Returns
    -------
    ContinuousSurvivalScores
        The report.
    """
    record = result.record
    single = len(result.causes) == 1
    names = tuple(
        level_name(arm, None if single else cause, time)
        for arm in result.arms
        for cause in result.causes
        for time in result.horizons
    )
    return ContinuousSurvivalScores(
        names=names,
        standardized_score=tuple(float(v) for v in record.standardized_score),
        cutoff=float(record.cutoff),
        converged=bool(record.converged),
        steps=int(record.steps),
        halvings=int(record.halvings),
        off_grid_share=float(record.off_grid_share),
    )


def nuisance_report(result: ContinuousSurvivalResult) -> ContinuousSurvivalNuisances:
    """The hazard, censoring and treatment selections on the record.

    Parameters
    ----------
    result : ContinuousSurvivalResult
        A continuous-time survival fit.

    Returns
    -------
    ContinuousSurvivalNuisances
        The report.
    """
    record = result.record
    rows = [
        NuisanceSelection(f"hazard of cause {cause}", s.names, s.losses, s.chosen_name)
        for cause, s in zip(result.causes, record.hazards, strict=True)
    ]
    c = record.censoring
    rows.append(NuisanceSelection("censoring hazard", c.names, c.losses, c.chosen_name))
    p = record.propensity
    if p is None:
        rows.append(NuisanceSelection("treatment", (), (), "the supplied treatment_learner"))
    else:
        rows.append(NuisanceSelection("treatment", p.names, p.losses, p.names[p.chosen]))
    return ContinuousSurvivalNuisances(
        rows=tuple(rows),
        cross_fitted=bool(record.cross_fitted),
        n_folds=int(record.n_folds),
        grid_size=int(record.grid_size),
        calibration=_readings(result, _pit.DEFAULT_BINS),
        risk_calibration=_risk_tables(result),
    )


def _last(result: ContinuousSurvivalResult) -> float:
    """The last target time or restricted horizon, where the fit's grid ends."""
    return float(max((*result.horizons, *result.restricted_horizons)))


def _reading(result: ContinuousSurvivalResult, curve: str, bins: int) -> CensoredPIT:
    """One run of the censored PIT on the record's arrays, with its verdict."""
    from ..validation._interpretation import (
        CENSORED_PIT_INSTRUMENT,
        censored_pit_configuration,
        resolve,
    )

    record = result.record
    in_sample = not bool(record.cross_fitted)
    withheld = CensoredPIT(
        curve=curve,
        bins=bins,
        edges=tuple(float(v) for v in np.linspace(0.0, 1.0, bins + 1)),
        masses=(),
        events_per_bin=(),
        groups=(),
        last=_last(result),
        grid_end=float(record.grid_end),
        n=int(result.n),
        censored_share=None,
        events=None,
        statistic=None,
        df=None,
        p_value=None,
        passed=None,
        in_sample=in_sample,
        reason=NO_DATA_TEXT,
        backend=result.backend,
    )
    data = result.data
    if data is None:
        return withheld
    before, through = _curve_arrays(record, curve)
    reading = _pit.pit_reading(
        np.asarray(before, dtype=float),
        np.asarray(through, dtype=float),
        np.asarray(data.time, dtype=float),
        np.asarray(data.event, dtype=int),
        float(record.grid_end),
        curve,  # type: ignore[arg-type]
        bins,
        last=_last(result),
    )
    statistic, df, p_value, reason = (
        reading.statistic,
        reading.df,
        reading.p_value,
        reading.reason,
    )
    passed: bool | None = None
    scope_sentence: str | None = None
    if in_sample:
        statistic = df = p_value = None
        reason = IN_SAMPLE_TEXT
    elif p_value is not None:
        if bins != _pit.DEFAULT_BINS:
            reason = OTHER_BINS_TEXT
        else:
            try:
                fit = censored_pit_configuration(result, curve)
            except (AttributeError, KeyError, TypeError, ValueError):
                fit = None
            resolution = resolve(CENSORED_PIT_INSTRUMENT, curve, fit)
            if resolution.licensed:
                # Fail-only (decision 2026-12-02): a non-rejection prints no verdict.
                passed = False if p_value < PIT_LEVEL else None
                scope_sentence = resolution.sentence
            else:
                reason = resolution.sentence
    return replace(
        withheld,
        masses=tuple(float(v) for v in reading.masses),
        events_per_bin=tuple(int(v) for v in reading.events_per_bin),
        groups=reading.groups,
        censored_share=1.0 - reading.observed / reading.n,
        events=reading.observed,
        statistic=statistic,
        df=df,
        p_value=p_value,
        passed=passed,
        reason=reason,
        scope_sentence=scope_sentence,
    )


def _readings(result: ContinuousSurvivalResult, bins: int) -> dict[str, CensoredPIT]:
    return {curve: _reading(result, curve, bins) for curve in ("survival", "censoring")}


def _risk_tables(result: ContinuousSurvivalResult) -> tuple[RiskCalibration, ...]:
    """The time-t risk table of each target time and cause, read off the record."""
    data = result.data
    if data is None:
        return ()
    record = result.record
    time = np.asarray(data.time, dtype=float)
    status = np.asarray(data.event, dtype=int)
    # The record's cause axis follows the event codes in order, as the engine fits them.
    codes = sorted(int(code) for code in np.unique(status) if code != 0)
    risk = np.asarray(record.risk_at_targets, dtype=float)
    retention = np.asarray(record.retention_at_time, dtype=float)
    tables = []
    for k, horizon in enumerate(result.horizons):
        for j, (code, label) in enumerate(zip(codes, result.causes, strict=True)):
            table = _pit.risk_table(
                risk[j, :, k],
                time,
                status,
                retention,
                float(horizon),
                code,
                float(record.weight_floor),
            )
            tables.append(
                RiskCalibration(
                    horizon=float(horizon),
                    cause=str(label),
                    low=tuple(float(v) for v in table.low),
                    high=tuple(float(v) for v in table.high),
                    rows=tuple(int(v) for v in table.rows),
                    predicted=tuple(float(v) for v in table.predicted),
                    observed=tuple(float(v) for v in table.observed),
                    events=tuple(int(v) for v in table.events),
                    largest_weight=tuple(float(v) for v in table.largest_weight),
                    below_floor=tuple(float(v) for v in table.below_floor),
                    weight_floor=float(record.weight_floor),
                    in_sample=not bool(record.cross_fitted),
                    backend=result.backend,
                )
            )
    return tuple(tables)


#: Why a fit that eliminates competing causes has no path readings.
ELIMINATED_PIT_REFUSAL: Final = Refusal(
    RefusalReason.IMPLEMENTATION_GAP,
    "a fit that eliminates competing causes reads censoring and the eliminated cause as one "
    "composite retention, and which clock reads the eliminated cause is not derived (X131 "
    "plan, Part C, section 2.6).",
    alternative=NO_ALTERNATIVE,
    roadmap="X91",
)
#: The longitudinal estimators the calibration readings do not take: they are not TMLEs.
NON_TMLE_PIT_REFUSAL: Final = Refusal(
    RefusalReason.API_REDIRECTION,
    "the calibration readings cover the family's TMLE estimators; sequential g-computation, "
    "IPW and the parametric g-formula are not read.",
    alternative="Fit LTMLE, SDR or IPSI on the same data and read its nuisances.",
)
#: Why a path reading of a continuous-time longitudinal fit whose visit cap falls short of some
#: unit's visits prints no verdict: every cell of ``longitudinal-calibration`` stopped its law's
#: visits below the cap, so no reading past it was measured.
PATH_CAP_TEXT: Final[str] = (
    "some unit has more visits than the fit's visit cap, past which each clock is read at the "
    "cap's window; the registered study longitudinal-calibration measured the readings with every "
    "visit inside the cap, so this reading is descriptive"
)
#: Why a path reading of a fit whose treatment is decided at more than one node prints no
#: verdict: every cell of ``longitudinal-calibration`` decided it at baseline and held it.
PATH_DECIDED_TEXT: Final[str] = (
    "the treatment is decided at more than one node; the registered study "
    "longitudinal-calibration measured the readings with a treatment decided at baseline and "
    "held, so this reading is descriptive"
)
#: What a path reading cannot show beside :data:`PIT_CAVEATS`' general points.
PATH_CAVEATS: Final[tuple[str, ...]] = (
    "The reading tests the fitted hazard against the observed-data hazard; coarsening at "
    "random is what makes that the full-data hazard, and the reading cannot check it.",
    "The global reading is blind to a covariate omitted at every step, and it can reject a "
    "fit that is correct given its own history window; the per-step test is the reading "
    "for omissions.",
    "Each clock tests its own model only, at the observed history, not under the regimen.",
    "The more units are censored, the less each clock's reading can see. A non-rejection "
    "never certifies a model.",
)
#: Why a fit with no survival curve has no censored PIT.
NO_CURVE_REFUSAL: Final = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "a censored PIT reads a fitted survival curve, which this fit does not hold.",
)


def censored_pit(result: Any, *, bins: int = _pit.DEFAULT_BINS) -> dict[str, CensoredPIT]:
    r"""Read the censored PIT of a continuous-time fit's survival and censoring curves.

    Each row spreads unit mass uniformly over an interval of :math:`[0, 1]` read off the
    fitted curve at its own time: an event row over the all-cause survival curve's jump at its
    time, :math:`[\hat S(\tilde T), \hat S(\tilde T^-)]`, and a censored row over
    :math:`[0, \hat S(\tilde T)]` (Haider et al. 2020, App. B.5). The censoring run swaps the
    roles. Under calibrated curves, and censoring independent of the event times given
    treatment and covariates, each bin's expected mass is its width, whatever ties or steps
    the curves have. A row followed past the grid's end is read as censored there. The
    censoring hazard is fitted on :math:`[0, \text{last})`, so the censoring run also reads a
    censoring at the last target time or restricted horizon as censored there. The curves
    are those the fit used: out of fold on a cross-fitted fit. No model is refitted.

    ``result.diagnostics.nuisance_models().calibration`` holds the readings at the default
    bin count. A verdict is printed only at that count and only where the registered studies
    ``survival-calibration-continuous`` and ``calibration-columns`` cover the fit: a ten-fold
    cross-fitted fit of at least 2,000 rows inside their measured covariate count, model columns
    and observed share. Elsewhere each reading
    prints its p-value with ``passed=None`` and :attr:`CensoredPIT.reason` names the difference;
    an in-sample fit withholds the test. ``passed=False`` is a rejection at the 5% level; a
    licensed reading that does not reject prints ``passed=None``, since it certifies nothing. A
    reading with a verdict carries the study's measured size, power and blind spot in
    :attr:`CensoredPIT.scope_sentence`.

    On a longitudinal or continuous-time longitudinal fit each clock (the all-cause event,
    the censoring and, in continuous time, the visits) is read along each unit's observed path:
    a unit's interval is read off the product of its fitted hazards over the steps it was at
    risk at, and the Wald test sums the rows of a unit (X131 Part C). The registered study
    ``longitudinal-calibration`` licenses a verdict on the event and censoring clocks of a
    ten-fold cross-fitted ``LTMLE`` hazard fit, and on the death and censoring clocks of a
    ten-fold cross-fitted ``ContinuousLongitudinalTMLE`` fit at its larger measured ``n``,
    inside its scope; every other reading prints a p-value with ``passed=None``.

    Parameters
    ----------
    result : ContinuousSurvivalResult, LongitudinalResult or ContinuousLongitudinalResult
        A continuous-time survival fit, or a TMLE-family fit of either longitudinal family.
    bins : int, default=10
        The number of equal bins, from 2 to 50.

    Returns
    -------
    dict of str to CensoredPIT
        One reading per curve or clock: ``"survival"`` and ``"censoring"``, and ``"visit"``
        on a continuous-time longitudinal fit. A clock the fit does not model is present and
        withheld, its reason in :attr:`CensoredPIT.reason`.

    Raises
    ------
    CapabilityError
        On a longitudinal fit with an eliminated competing event (``IMPLEMENTATION_GAP``), on a
        longitudinal fit by a method outside the TMLE family (``API_REDIRECTION``), on any
        other fit that holds no survival curve, and on a bin count that is not an integer from
        2 to 50 (``INVALID_DECLARATION``).
    """
    from .._continuous_longitudinal_family import CONTINUOUS_LONGITUDINAL_FAMILY
    from .result import ContinuousSurvivalResult

    family = getattr(result, "assessment_family", None)
    if family not in ("longitudinal", CONTINUOUS_LONGITUDINAL_FAMILY) and not isinstance(
        result, ContinuousSurvivalResult
    ):
        raise CapabilityError.from_refusal(NO_CURVE_REFUSAL)
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or not 2 <= bins <= 50:
        raise _invalid(f"bins is an integer from 2 to 50; got {bins!r}")
    if family in ("longitudinal", CONTINUOUS_LONGITUDINAL_FAMILY):
        clocks = _path_clocks(result)
        return {name: _path_pit(result, name, clock, int(bins)) for name, clock in clocks.items()}
    return _readings(result, int(bins))


#: The level at which a licensed local calibration reading rejects a curve.
LOCAL_LEVEL: Final[float] = 0.05
#: Why a reading with a regressor other than the default prints no verdict.
OTHER_REGRESSOR_TEXT: Final[str] = "the verdict is calibrated with the default regressor"
#: Why a result with no estimator gives no local reading.
NO_ESTIMATOR_TEXT: Final[str] = "the result holds no estimator, so its arms cannot be coded"
#: The decile groups of the "where" table.
WHERE_GROUPS: Final[int] = 10
#: The seed sequence's key of the local test, so its split never shares the fit's own stream.
_LOCAL_SEED_KEY: Final[int] = 131

#: What a local calibration reading cannot show, printed with every reading.
LOCAL_CAVEATS: Final[tuple[str, ...]] = (
    "The test reads only under the estimator's own assumption that censoring is independent "
    "of the event times given treatment and baseline covariates, and only through the "
    "covariates the fit received.",
    "It tests the fitted curves on [0, last], the censoring curve on [0, last) since its fit "
    "stops short of last, at ten bins: a miss that keeps every bin's "
    "local mass at 1/10 is invisible, and heavy censoring hides misses at late times.",
    "Its power is the regressor's: a pattern the regressor cannot learn from half the rows "
    "is not detected. A non-rejection never certifies a curve.",
    "The where table is descriptive and carries no interval.",
    "The null is the calibration of the fitted curves. On correctly specified cross-fitted "
    "models the test was measured to be conservative; another learner's estimation error can "
    "move it either way, and calibration is necessary, not sufficient, for the rate the "
    "estimator needs.",
)


def default_regressor() -> Any:
    """The regressor :func:`local_calibration` fits when none is given.

    A histogram gradient boosting regressor with fixed settings and early stopping off, so
    its fit is the same at every row count and thread count and the seed drives the split
    alone.

    Returns
    -------
    HistGradientBoostingRegressor
        An unfitted template, cloned once per bin.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        early_stopping=False,
    )


@dataclass(frozen=True)
class LocalCalibration:
    """The local calibration test of one fitted curve: is it calibrated given the covariates?

    The censored PIT (:class:`CensoredPIT`) compares the bin masses with their widths over all
    rows, so a curve equal to the law given fewer covariates passes it. Here each bin's mass is
    regressed on the received arm and the baseline covariates on half of the rows, and the
    other half tests whether the regression found a direction in which the masses differ from
    uniform (:func:`local_calibration`).

    Parameters
    ----------
    curve : {"survival", "censoring"}
        The all-cause survival curve or the censoring curve.
    n : int
        The rows.
    n_train : int
        The rows the regressions were fitted on.
    n_test : int
        The held-out rows the statistic averages over.
    statistic : float or None
        The studentized mean of the held-out terms, or ``None`` when the test is withheld.
    p_value : float or None
        Its one-sided p-value.
    passed : bool or None
        ``False`` when a licensed rule rejects the curve at the 5% level, and ``None``
        otherwise: a check can show a problem but cannot certify a curve. A licensed reading
        that does not reject carries :attr:`scope_sentence`; an unlicensed one carries
        :attr:`reason`.
    in_sample : bool
        Whether the curves were fitted on the rows the check reads.
    seed : int
        The root seed of the split and the regressor: the ``seed`` argument, or the fit's
        recorded ``random_state``. Passing it back as ``seed=`` repeats the reading.
    regressor : str
        The regressor, as its class name.
    default_regressor : bool
        Whether it is :func:`default_regressor`.
    covariates : tuple of str
        The regression's columns: the arm code, then the baseline covariates.
    reason : str or None
        Why the test is withheld or prints no verdict.
    where : tuple of dict or None
        The held-out rows in ten groups of rising predicted deviation from uniform, one dict
        per group (:meth:`to_frame`); ``None`` when the test is withheld before the split.
    scope_sentence : str or None
        The interpretation text of a licensed verdict, or ``None``.
    caveats : tuple of str
        What the reading cannot show.
    backend : str or None
        The dataframe backend of the fit's data, which :meth:`to_frame` returns.
    form : {"baseline", "per_step"}
        ``"baseline"``: Part B's test of a continuous-time survival fit's curves on the arm and
        the baseline covariates. ``"per_step"``: on a longitudinal or continuous-time
        longitudinal fit, the split test of each step's residual against the full observed
        history at the step; ``n``, ``n_train`` and ``n_test`` then count units (clusters
        under ``id=``), and the "where" table groups unit-steps.
    """

    curve: str
    n: int
    n_train: int
    n_test: int
    statistic: float | None
    p_value: float | None
    passed: bool | None
    in_sample: bool
    seed: int
    regressor: str
    default_regressor: bool
    covariates: tuple[str, ...]
    reason: str | None
    where: tuple[dict[str, float], ...] | None = None
    scope_sentence: str | None = None
    caveats: tuple[str, ...] = LOCAL_CAVEATS
    backend: str | None = None
    form: str = "baseline"

    def __repr__(self) -> str:
        """One line: the curve, the statistic and its p-value or that it is withheld."""
        test = (
            "withheld"
            if self.p_value is None
            else f"t = {self.statistic:.3g}, p = {self.p_value:.3g}"
        )
        return f"LocalCalibration({self.curve} curve, n = {self.n}, {test})"

    def to_frame(self) -> Any:
        """The "where" table, one row per group of held-out rows.

        Returns
        -------
        DataFrame
            Each group's rows, its mean predicted deviation from uniform, its mean predicted
            and observed mass in each bin, and its mean of each covariate and of its absolute
            value. Empty when the test was withheld before the split.
        """
        from ..utils.frames import emit_frame

        rows = self.where or ()
        keys = list(rows[0]) if rows else ["group", "rows", "deviation"]
        return emit_frame(
            {key: np.asarray([row[key] for row in rows], dtype=float) for key in keys},
            backend=self.backend,
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot the predicted bin masses of the most and least deviating held-out rows.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`cleverly.plotting.calibration`.

        Returns
        -------
        Figure
            One panel.
        """
        from ..plotting import calibration

        return calibration(self, **kwargs)


def _curve_arrays(record: Any, curve: str) -> tuple[np.ndarray, np.ndarray]:
    """Each row's curve just before and through its time: ``S`` in the survival run, ``G`` in
    the censoring run. The global and the local test read the same arrays."""
    if curve == "survival":
        return (
            np.asarray(record.survival_before_time, dtype=float),
            np.asarray(record.survival_through_time, dtype=float),
        )
    return (
        np.asarray(record.retention_at_time, dtype=float),
        np.asarray(record.retention_through_time, dtype=float),
    )


def _covariate_matrix(result: ContinuousSurvivalResult) -> np.ndarray | None:
    """The split test's covariates: the received arm's 0/1 code, then the baseline columns.

    The arm enters as the fit's own code (``estimator._arms``), never the raw treatment labels,
    so string or reordered labels read the same.  A result that holds no estimator cannot code its
    arms and gives ``None``.
    """
    data = result.data
    estimator = result.estimator
    if data is None or estimator is None:
        return None
    codes = np.asarray(estimator._arms(data.treatment)[1], dtype=float)
    baseline = np.asarray(data.baseline, dtype=float).reshape(int(result.n), -1)
    return np.column_stack([codes, baseline])


def _local_seed(result: ContinuousSurvivalResult, curve: str, seed: int | None) -> tuple[Any, int]:
    """The split's seed sequence and the root seed it came from, which reproduces it."""
    index = {"survival": 0, "censoring": 1, "visit": 2}[curve]
    if seed is None:
        state = getattr(result.estimator, "random_state", None)
        if isinstance(state, (int, np.integer)) and not isinstance(state, bool):
            seed = int(state)
        else:
            # The engine records the seed it resolved, so only a result without its estimator
            # lands here, and that result withholds the test before any split.
            seed = 0
    return np.random.SeedSequence([int(seed), _LOCAL_SEED_KEY, index]), int(seed)


def _where(
    reading: _pit.SplitReading, X: np.ndarray, covariates: tuple[str, ...]
) -> tuple[dict[str, float], ...]:
    """The held-out rows in groups of rising predicted deviation from uniform."""
    bins = reading.predicted.shape[1]
    deviation = ((reading.predicted - 1.0 / bins) ** 2).sum(axis=1)
    order = np.argsort(deviation, kind="stable")
    held = X[reading.test_rows]
    rows: list[dict[str, float]] = []
    for position, members in enumerate(np.array_split(order, WHERE_GROUPS)):
        if members.size == 0:
            continue
        row: dict[str, float] = {
            "group": float(position + 1),
            "rows": float(members.size),
            "deviation": float(deviation[members].mean()),
        }
        for k in range(bins):
            row[f"predicted_{k + 1}"] = float(reading.predicted[members, k].mean())
        for k in range(bins):
            row[f"observed_{k + 1}"] = float(reading.observed[members, k].mean())
        for j, name in enumerate(covariates):
            row[f"mean_{name}"] = float(held[members, j].mean())
            row[f"abs_mean_{name}"] = float(np.abs(held[members, j]).mean())
        rows.append(row)
    return tuple(rows)


def _local_reading(
    result: ContinuousSurvivalResult,
    curve: str,
    regressor: Any,
    seed: int | None,
    *,
    _mutation: _pit.LocalMutation | None = None,
) -> LocalCalibration:
    """One run of the local calibration test on the record's arrays, with its verdict."""
    from ..learners._fitting import seed_unset
    from ..validation._interpretation import (
        CENSORED_PIT_LOCAL_INSTRUMENT,
        censored_pit_configuration,
        resolve,
    )

    record = result.record
    data = result.data
    in_sample = not bool(record.cross_fitted)
    is_default = regressor is None
    template = default_regressor() if is_default else regressor
    sequence, root_seed = _local_seed(result, curve, seed)
    names = tuple(data.baseline_names) if data is not None else ()
    covariates = ("arm", *names)
    withheld = LocalCalibration(
        curve=curve,
        n=int(result.n),
        n_train=0,
        n_test=0,
        statistic=None,
        p_value=None,
        passed=None,
        in_sample=in_sample,
        seed=root_seed,
        regressor=type(template).__name__,
        default_regressor=is_default,
        covariates=covariates,
        reason=NO_DATA_TEXT,
        backend=result.backend,
    )
    if data is None:
        return withheld
    if in_sample:
        return replace(withheld, reason=IN_SAMPLE_TEXT)
    before, through = _curve_arrays(record, curve)
    X = _covariate_matrix(result)
    if X is None:
        return replace(withheld, reason=NO_ESTIMATOR_TEXT)
    split_seed, model_seed = sequence.spawn(2)
    template = seed_unset(template, int(model_seed.generate_state(1)[0]))
    reading = _pit.local_reading(
        np.asarray(before, dtype=float),
        np.asarray(through, dtype=float),
        np.asarray(data.time, dtype=float),
        np.asarray(data.event, dtype=int),
        float(record.grid_end),
        curve,  # type: ignore[arg-type]
        X,
        template,
        split_seed,
        last=_last(result),
        _mutation=_mutation,
    )
    if reading.n_test == 0:
        return replace(withheld, reason=reading.reason)
    passed: bool | None = None
    reason = reading.reason
    scope_sentence: str | None = None
    if reading.p_value is not None:
        if not is_default:
            reason = OTHER_REGRESSOR_TEXT
        else:
            try:
                fit = censored_pit_configuration(result, curve, local=True)
            except (AttributeError, KeyError, TypeError, ValueError):
                fit = None
            resolution = resolve(CENSORED_PIT_LOCAL_INSTRUMENT, curve, fit)
            if resolution.licensed:
                # Fail-only (decision 2026-12-02): a non-rejection prints no verdict.
                passed = False if reading.p_value < LOCAL_LEVEL else None
                scope_sentence = resolution.sentence
            else:
                reason = resolution.sentence
    return replace(
        withheld,
        n_train=reading.n_train,
        n_test=reading.n_test,
        statistic=reading.statistic,
        p_value=reading.p_value,
        passed=passed,
        reason=reason,
        where=_where(reading, X, covariates),
        scope_sentence=scope_sentence,
    )


def local_calibration(
    result: Any, *, regressor: Any = None, seed: int | None = None
) -> dict[str, LocalCalibration]:
    r"""Test whether a continuous-time fit's curves are calibrated given the covariates.

    The censored PIT (:func:`censored_pit`) is global: a curve equal to the true law given
    fewer covariates, such as one missing an interaction, passes it at any sample size (Zhao,
    Dalmasso, Izbicki and Lee 2021, Theorem 1). Under a calibrated curve, and censoring
    independent of the event times given treatment and covariates, each row's bin masses have
    mean :math:`1/B` given its covariates, not only on average. This test splits the rows in
    half, regresses each bin's mass on the received arm and the baseline covariates on one
    half, and on the other half studentizes the mean of
    :math:`(c_i - 1/B)^\top (\hat r(X_i) - 1/B)`; the p-value is one-sided (Kim and Ramdas
    2024, Lemma 2.1). It needs no model of the other curve. The curves are those the fit used:
    out of fold on a cross-fitted fit. No estimator is refitted.

    A verdict is printed only with the default regressor (``regressor=None``; an explicit
    regressor, even an equal one, prints its p-value alone) and only where the registered study
    ``survival-calibration-local`` covers the fit; elsewhere each reading prints its p-value
    with ``passed=None`` and :attr:`LocalCalibration.reason` names the difference. An in-sample
    fit, a result without its data and a result without its estimator (whose arms cannot be
    coded) withhold the test. ``passed=False`` is a rejection at the 5% level; a licensed
    reading that does not reject prints ``passed=None``.

    On a longitudinal or continuous-time longitudinal fit the test is per step
    (:attr:`LocalCalibration.form` ``"per_step"``): each at-risk step's residual
    :math:`dN - \hat\lambda` is regressed on the unit's full observed history at the step on
    one half of the units, and the unit sums of the residual times the prediction are
    studentized on the other half (X131 Part C). The registered study
    ``longitudinal-calibration`` licenses a verdict, with the default regressor, on the event
    and censoring clocks of a ten-fold cross-fitted ``LTMLE`` hazard fit and on the three clocks
    of a ten-fold cross-fitted ``ContinuousLongitudinalTMLE`` fit, inside its scope; every
    other reading prints a p-value with ``passed=None``.

    Parameters
    ----------
    result : ContinuousSurvivalResult, LongitudinalResult or ContinuousLongitudinalResult
        A continuous-time survival fit, or a TMLE-family fit of either longitudinal family.
    regressor : estimator or None, default=None
        A scikit-learn regressor, cloned once per bin; ``None`` uses
        :func:`default_regressor`.
    seed : int or None, default=None
        The split's seed. ``None`` derives it from the fit's ``random_state``, which the
        engine records after resolving it, so a repeated call reads the same split.

    Returns
    -------
    dict of str to LocalCalibration
        One reading per curve or clock, keyed as :func:`censored_pit` keys them.

    Raises
    ------
    CapabilityError
        On a longitudinal fit with an eliminated competing event (``IMPLEMENTATION_GAP``), on a
        longitudinal fit by a method outside the TMLE family (``API_REDIRECTION``), on any
        other fit that holds no survival curve, on a regressor without
        ``fit`` and ``predict``, and on a seed that is not an integer (``INVALID_DECLARATION``).
    """
    from .._continuous_longitudinal_family import CONTINUOUS_LONGITUDINAL_FAMILY
    from .result import ContinuousSurvivalResult

    family = getattr(result, "assessment_family", None)
    path = family in ("longitudinal", CONTINUOUS_LONGITUDINAL_FAMILY)
    if not path and not isinstance(result, ContinuousSurvivalResult):
        raise CapabilityError.from_refusal(NO_CURVE_REFUSAL)
    if regressor is not None:
        from sklearn.base import is_classifier

        def classifies(model: Any) -> bool:
            try:
                return bool(is_classifier(model))
            except (AttributeError, TypeError):
                return False

        if (
            isinstance(regressor, type)
            or not callable(getattr(regressor, "fit", None))
            or not callable(getattr(regressor, "predict", None))
            or classifies(regressor)
        ):
            raise _invalid(
                "regressor is an unfitted scikit-learn regressor instance with fit and predict; "
                f"got {regressor!r}"
            )
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
    ):
        raise _invalid(f"seed is a non-negative integer or None; got {seed!r}")
    if path:
        clocks = _path_clocks(result)
        return {
            name: _path_local(result, name, clock, regressor, seed)
            for name, clock in clocks.items()
        }
    return {
        curve: _local_reading(result, curve, regressor, seed) for curve in ("survival", "censoring")
    }


#: The fitted methods of the ``longitudinal`` family whose nuisances the readings take.
_PATH_METHODS: Final[frozenset[str]] = frozenset({"tmle", "sdr", "ipsi", "riesz_tmle"})


def _path_clocks(result: Any) -> dict[str, Any]:
    """The clocks of a longitudinal or continuous-time longitudinal fit, refusals first."""
    from .._continuous_longitudinal_family import CONTINUOUS_LONGITUDINAL_FAMILY
    from ._path_calibration import longitudinal_clocks

    family = getattr(result, "assessment_family", None)
    if family == CONTINUOUS_LONGITUDINAL_FAMILY:
        from ._path_calibration import continuous_longitudinal_clocks

        return continuous_longitudinal_clocks(result)
    if getattr(result, "fitted_method", "tmle") not in _PATH_METHODS:
        raise CapabilityError.from_refusal(NON_TMLE_PIT_REFUSAL)
    if getattr(result.data, "eliminated", ()):
        raise CapabilityError.from_refusal(ELIMINATED_PIT_REFUSAL)
    return longitudinal_clocks(result)


def _path_in_sample_text(result: Any) -> str:
    """Why an in-sample fit of a longitudinal family is withheld, with that family's remedy."""
    from .._continuous_longitudinal_family import CONTINUOUS_LONGITUDINAL_FAMILY

    if getattr(result, "assessment_family", None) == CONTINUOUS_LONGITUDINAL_FAMILY:
        return IN_SAMPLE_TEXT
    return LONGITUDINAL_IN_SAMPLE_TEXT


def _path_in_sample(result: Any) -> bool:
    """Whether the fit's nuisances were fitted on the rows the readings read."""
    record = getattr(result, "record", None)
    if record is not None and hasattr(record, "cross_fitted"):
        return not bool(record.cross_fitted)
    return int(result.folds.n_folds) <= 1


def _path_licence(result: Any, curve: str, clock: Any, *, step: bool) -> tuple[bool, str]:
    """Whether a registered row licenses a path reading's verdict, and the text to print.

    The text is the row's sentence when it does, and the reason the reading is descriptive
    when it does not. A fit whose treatment is decided at more than one node is descriptive
    before the registry is asked (the study held it from baseline). A result-shaped stand-in
    with no fitted estimator (the study's oracle cells) reads as an unreadable configuration.
    """
    from ..validation._interpretation import (
        PATH_PIT_INSTRUMENT,
        PATH_STEP_INSTRUMENT,
        path_calibration_configuration,
        resolve,
    )

    data: Any = getattr(result, "data", None)
    if hasattr(data, "is_held_node") and (
        sum(not data.is_held_node(time) for time in range(1, int(data.n_times) + 1)) > 1
    ):
        return False, PATH_DECIDED_TEXT
    rows = getattr(getattr(result, "record", None), "clocks", None)
    visits = getattr(data, "visit_index", None)
    if (
        rows is not None
        and visits is not None
        and np.size(visits)
        and int(np.max(visits)) > int(rows.cap)
    ):
        return False, PATH_CAP_TEXT
    estimator = getattr(result, "estimator", None)
    fit = (
        path_calibration_configuration(result, clock, step=step)
        if callable(getattr(estimator, "fit", None))
        else None
    )
    resolution = resolve(PATH_STEP_INSTRUMENT if step else PATH_PIT_INSTRUMENT, curve, fit)
    return resolution.licensed, resolution.sentence


def _path_pit(result: Any, curve: str, clock: Any, bins: int) -> CensoredPIT:
    """The censored PIT of one clock's paths, or the clock withheld with its reason."""
    n = int(result.n)
    in_sample = _path_in_sample(result)
    last = float(getattr(clock, "last_step", float("nan")))
    withheld = CensoredPIT(
        curve=curve,
        bins=bins,
        edges=tuple(float(v) for v in np.linspace(0.0, 1.0, bins + 1)),
        masses=(),
        events_per_bin=(),
        groups=(),
        last=last,
        grid_end=last,
        n=n,
        censored_share=None,
        events=None,
        statistic=None,
        df=None,
        p_value=None,
        passed=None,
        in_sample=in_sample,
        reason=clock if isinstance(clock, str) else NO_DATA_TEXT,
        caveats=PATH_CAVEATS,
        backend=getattr(result.data, "backend", None),
    )
    if isinstance(clock, str):
        return withheld
    reading = _pit.pit_reading(
        clock.before,
        clock.through,
        np.zeros_like(clock.before),
        clock.fired.astype(int),
        1.0,
        "survival",
        bins,
        groups=clock.group,
        weights=clock.weight,
    )
    statistic, df, p_value, reason = (
        reading.statistic,
        reading.df,
        reading.p_value,
        reading.reason,
    )
    passed: bool | None = None
    scope_sentence: str | None = None
    caveats = PATH_CAVEATS
    if in_sample:
        statistic = df = p_value = None
        reason = _path_in_sample_text(result)
    elif p_value is not None:
        if bins != _pit.DEFAULT_BINS:
            reason = OTHER_BINS_TEXT
        else:
            licensed, text = _path_licence(result, curve, clock, step=False)
            if licensed:
                # Fail-only (decision 2026-12-02): a non-rejection prints no verdict.
                passed = False if p_value < PIT_LEVEL else None
                scope_sentence = text
            else:
                reason = text
    if clock.notes:
        if scope_sentence is None:
            reason = "; ".join(item for item in (reason, *clock.notes) if item)
        else:
            caveats = (*caveats, *clock.notes)
    return replace(
        withheld,
        passed=passed,
        scope_sentence=scope_sentence,
        caveats=caveats,
        masses=tuple(float(v) for v in reading.masses),
        events_per_bin=tuple(int(v) for v in reading.events_per_bin),
        groups=reading.groups,
        n=reading.n,
        censored_share=1.0 - reading.observed / reading.n if reading.n else None,
        events=reading.observed,
        statistic=statistic,
        df=df,
        p_value=p_value,
        reason=reason,
    )


def _path_where(reading: _pit.SplitReading, clock: Any) -> tuple[dict[str, float], ...]:
    """The held-out unit-steps in groups of rising predicted residual, with history means.

    Each history column is averaged over the unit-steps at which it is measured, so the
    zeros that stand for a later node's values do not pull its mean.
    """
    predicted = reading.predicted[:, 0]
    order = np.argsort(predicted, kind="stable")
    held = clock.history[reading.test_rows]
    step = held[:, 0]
    rows: list[dict[str, float]] = []
    for position, members in enumerate(np.array_split(order, WHERE_GROUPS)):
        if members.size == 0:
            continue
        row: dict[str, float] = {
            "group": float(position + 1),
            "rows": float(members.size),
            "predicted": float(predicted[members].mean()),
            "observed": float(reading.observed[members, 0].mean()),
        }
        for j, name in enumerate(clock.history_names):
            measured = members[step[members] >= clock.history_step[j]]
            row[f"mean_{name}"] = float(held[measured, j].mean()) if measured.size else float("nan")
        rows.append(row)
    return tuple(rows)


def _path_local(
    result: Any,
    curve: str,
    clock: Any,
    regressor: Any,
    seed: int | None,
    *,
    _mutation: _pit.LocalMutation | None = None,
) -> LocalCalibration:
    """The per-step split test of one clock, or the clock withheld with its reason."""
    from ..learners._fitting import seed_unset

    in_sample = _path_in_sample(result)
    is_default = regressor is None
    template = default_regressor() if is_default else regressor
    sequence, root_seed = _local_seed(result, curve, seed)
    names = tuple(clock.history_names) if not isinstance(clock, str) else ()
    units = int(np.unique(clock.group).size) if not isinstance(clock, str) else int(result.n)
    withheld = LocalCalibration(
        curve=curve,
        n=units,
        n_train=0,
        n_test=0,
        statistic=None,
        p_value=None,
        passed=None,
        in_sample=in_sample,
        seed=root_seed,
        regressor=type(template).__name__,
        default_regressor=is_default,
        covariates=names,
        reason=clock if isinstance(clock, str) else None,
        caveats=PATH_CAVEATS,
        backend=getattr(result.data, "backend", None),
        form="per_step",
    )
    if isinstance(clock, str):
        return withheld
    if in_sample:
        return replace(withheld, reason=_path_in_sample_text(result))
    split_seed, model_seed = sequence.spawn(2)
    template = seed_unset(template, int(model_seed.generate_state(1)[0]))
    reading = _pit.step_test(
        clock.residual,
        clock.history,
        clock.step_group,
        template,
        split_seed,
        curve,  # type: ignore[arg-type]
        weights=clock.step_weight,
        _mutation=_mutation,
    )
    if reading.n_test == 0:
        return replace(withheld, reason=reading.reason)
    reason = reading.reason
    passed: bool | None = None
    scope_sentence: str | None = None
    caveats = PATH_CAVEATS
    if reading.p_value is not None:
        if not is_default:
            reason = OTHER_REGRESSOR_TEXT
        else:
            licensed, text = _path_licence(result, curve, clock, step=True)
            if licensed:
                # Fail-only (decision 2026-12-02): a non-rejection prints no verdict.
                passed = False if reading.p_value < LOCAL_LEVEL else None
                scope_sentence = text
            else:
                reason = text
    if clock.notes:
        if scope_sentence is None:
            reason = "; ".join(item for item in (reason, *clock.notes) if item)
        else:
            caveats = (*caveats, *clock.notes)
    return replace(
        withheld,
        passed=passed,
        scope_sentence=scope_sentence,
        caveats=caveats,
        n_train=reading.n_train,
        n_test=reading.n_test,
        statistic=reading.statistic,
        p_value=reading.p_value,
        reason=reason,
        where=_path_where(reading, clock),
    )


#: ``mechanism=True`` names a second axis a continuous-time fit does not have.
MECHANISM_REFUSAL: Final = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "a continuous-time survival fit has one floor, on pi(a | L) S_c(u- | a, L); "
    "mechanism=True is a point-treatment option",
)

#: Why a replay that does not reproduce the fit is refused.
REPLAY_REFUSAL: Final = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "the stored estimator and data do not reproduce this fit at its own floor, so no other "
    "floor can be read against it. A refit reproduces a fit bit for bit only under the same "
    "library versions and BLAS thread settings; cleverly.load warns with "
    "VersionMismatchWarning when the artifact was saved by another version.",
)

#: The multiples of the fitted floor in the default grid; the ``1`` point is the floor itself.
DEFAULT_MULTIPLES: Final[tuple[float, ...]] = (0.25, 0.5, 1.0, 2.0, 4.0)


def _invalid(text: str) -> CapabilityError:
    return CapabilityError(text, reason=RefusalReason.INVALID_DECLARATION)


def _grid(bounds: Any, fitted: float) -> list[float]:
    """The floors to evaluate: the default multiples of ``fitted``, or the caller's grid."""
    if bounds is None:
        if fitted <= 0.0:
            raise _invalid(
                "the fit's floor is 0, so the default grid of multiples of it has no points; "
                "pass bounds= with floors in (0, 1)"
            )
        return [fitted * m for m in DEFAULT_MULTIPLES if 0.0 < fitted * m < 1.0]
    if isinstance(bounds, (str, bytes)) or not isinstance(bounds, Sequence):
        bounds = [bounds] if np.isscalar(bounds) else list(bounds)
    grid: list[float] = []
    for value in bounds:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise _invalid(
                f"a continuous-time truncation floor is one number in (0, 1); got {value!r}"
            )
        floor = float(value)
        if not np.isfinite(floor) or not 0.0 < floor < 1.0:
            raise _invalid(
                f"a continuous-time truncation floor lies in (0, 1); got {floor!r}. The floor "
                "bounds pi(a | L) S_c(u- | a, L) from below"
            )
        if floor not in grid:
            grid.append(floor)
    if not grid:
        raise _invalid("bounds= names no floor; pass at least one in (0, 1)")
    return sorted(grid)


def continuous_truncation_curve(
    result: ContinuousSurvivalResult,
    bounds: Any = None,
    *,
    estimands: Sequence[str] | None = None,
) -> Any:
    r"""Rerun the targeting walk of a continuous-time fit at other floors.

    The clever covariate of arm :math:`a` divides by
    :math:`\max\{\hat\pi(a \mid L)\hat S_c(u^- \mid a, L), b\}` in every cell of both
    arms, so a floor :math:`b` moves the estimate even where it binds only counterfactual
    cells. The estimand does not depend on :math:`b`. The curve refits the initial hazards
    once from the stored estimator, at its stored seed, and refuses unless the walk at the
    fitted floor reproduces every reported estimate, standard error and record share exactly.
    It then reruns the walk at each other floor; each row equals a refit of the stored
    estimator with ``g_bounds`` set to that floor. A row at another floor reads
    ``experimental``, as such a fit does; the row at the fitted floor keeps the fit's
    settings and support.

    Parameters
    ----------
    result : ContinuousSurvivalResult
        A fit that holds its estimator and data.
    bounds : sequence of float or None
        Floors in :math:`(0, 1)`, deduplicated and sorted. ``None`` takes the fitted floor
        :math:`f` times 1/4, 1/2, 1, 2 and 4, inside :math:`(0, 1)`; the ``1`` point is
        :math:`f` exactly.
    estimands : sequence of str or None
        Reported parameters to include. ``None`` takes every reported parameter.

    Returns
    -------
    dataframe
        One row per floor and estimand in the fit's backend: ``bound``, ``estimand``,
        ``psi``, the standard error and interval, ``truncated_fraction`` (the share of
        units with any cell of :math:`\hat\pi \hat S_c(u^-)` on the grid, in either arm,
        below the floor), ``bounded_share`` (received-arm cells while followed),
        ``last_time_floor_share``, ``frozen_share``, ``converged``, ``steps``,
        ``is_fitted_bound``, ``upper_bound`` (1), ``fitted_lower_bound``,
        ``fitted_upper_bound``, ``fitted_psi``, ``delta_from_fitted``, ``scale``,
        ``level``, and ``support`` and ``support_reason`` on an experimental row.

    Raises
    ------
    CapabilityError
        When the result holds no estimator or data, a floor lies outside :math:`(0, 1)`,
        the fit's floor is 0 and ``bounds`` is omitted, an estimand was not reported, or the
        replay at the fitted floor does not reproduce the fit; and on a continuous-time
        longitudinal fit, whose node passes no adapter replays (roadmap X105 part (d)).

    Notes
    -----
    Each floor's walk rebuilds the initial hazards from the fitted models, as the fit's walk
    does, so the curve holds no more memory than its fit, and its check reads the fit's
    ``max_memory_bytes``, or the memory available when that is ``None``.
    """
    from .._continuous_longitudinal_family import refuse_continuous_longitudinal
    from ..utils.frames import emit_frame
    from .result import MEASURED_DEFAULTS

    refuse_continuous_longitudinal(result, "continuous_truncation_curve")
    estimator, data = result.estimator, result.data
    if estimator is None or data is None:
        raise _invalid(
            "truncation_curve needs the fitted estimator and the data that produced the result"
        )
    fitted = float(result.record.weight_floor)
    grid = _grid(bounds, fitted)
    if estimands is None:
        names = list(result.estimates)
    else:
        names = list(dict.fromkeys(str(name) for name in estimands))
        unknown = [name for name in names if name not in result.estimates]
        if unknown or not names:
            raise _invalid(
                f"estimands {unknown or names!r} name no parameter this fit reported; choose "
                f"from {list(result.estimates)}"
            )
    seed = estimator.random_state
    assert seed is not None  # a stored estimator carries its resolved seed
    initial = estimator._initial(
        data, int(seed), folds=estimator._fold_override, plan=estimator._plan_override
    )
    settings = {key: getattr(estimator, key) for key in MEASURED_DEFAULTS}
    replayed, record, _ = estimator._target(initial, fitted, settings=settings)
    if not _reproduces(result, replayed, record):
        raise CapabilityError.from_refusal(REPLAY_REFUSAL)
    lowest = initial.lowest
    rows: list[dict[str, Any]] = []
    for floor in grid:
        if floor == fitted:
            estimates, at = replayed, record
        else:
            estimates, at, _ = estimator._target(
                initial, floor, settings={**settings, "g_bounds": floor}
            )
        truncated = float(np.mean(lowest < floor))
        for name in names:
            estimate = estimates[name]
            reference = float(result[name].psi)
            rows.append(
                {
                    "bound": floor,
                    "estimand": name,
                    "psi": float(estimate.psi),
                    **estimate.spread_columns(pvalue=False),
                    "truncated_fraction": truncated,
                    "bounded_share": float(at.bounded_share),
                    "last_time_floor_share": float(at.last_time_floor_share),
                    "frozen_share": float(at.frozen_share),
                    "converged": bool(at.converged),
                    "steps": int(at.steps),
                    "is_fitted_bound": floor == fitted,
                    "upper_bound": 1.0,
                    "fitted_lower_bound": fitted,
                    "fitted_upper_bound": 1.0,
                    "fitted_psi": reference,
                    "delta_from_fitted": float(estimate.psi) - reference,
                    "scale": str(estimate.scale),
                    "level": 1.0 - float(estimate.alpha),
                    **(
                        {"support": "experimental", "support_reason": estimate.support.reason}
                        if estimate.support.label == "experimental"
                        else {}
                    ),
                }
            )
    del initial
    keys = list(dict.fromkeys(key for row in rows for key in row))
    return emit_frame({key: [row.get(key) for row in rows] for key in keys}, backend=result.backend)


def _reproduces(result: ContinuousSurvivalResult, estimates: Any, record: Any) -> bool:
    """Whether a replay equals the fit exactly, in every compared field."""
    fitted = result.record
    if set(estimates) != set(result.estimates):
        return False
    for name, estimate in result.estimates.items():
        replay = estimates[name]
        if replay.psi != estimate.psi or replay.plugin_std_error != estimate.plugin_std_error:
            return False
    return (
        tuple(record.initial_psi) == tuple(fitted.initial_psi)
        and record.bounded_share == fitted.bounded_share
        and record.last_time_floor_share == fitted.last_time_floor_share
        and record.frozen_share == fitted.frozen_share
        and record.off_grid_share == fitted.off_grid_share
    )
