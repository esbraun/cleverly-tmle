"""Covariate balance over time: how alike the groups look at each treatment decision.

A fit with a treatment at several time points, or with censoring over time, weights each unit
by the inverse of the probability of the path it took. Jackson (2016, *Epidemiology* 27(6),
Tables 1 and 2) states three checks of those weights for a treatment that varies over time,
each a difference in a covariate's mean between two treatment groups within the units who
share the same earlier treatments:

* **confounding** (Jackson's Diagnostics 1 and 3): covariates measured at or before a
  treatment decision, compared across that decision. Before weighting, a difference says the
  decision depended on the covariate given the earlier treatments; after weighting it should
  be close to zero.
* **feedback** (Diagnostic 2a): a covariate measured after an earlier decision, compared across
  that decision, with the weight of that decision alone. A difference says the treatment
  changed the covariate, which is why a method for time-varying treatments is needed.
* **censoring**: leaving the study treated as one more decision (Jackson's censoring check),
  compared across "censored at this time" and "still observed".

A continuous-time survival fit has one treatment at baseline and censoring in continuous time.
Its report compares the baseline covariates across the treatment, across the treatment among
the units whose status at each target time is known (weighted by treatment and censoring), and,
within each arm, among those units against the whole arm (weighted by censoring alone).

The report is a description of the data and the fitted weights, not an estimate: it carries
no interval. Each per-stratum ``confounding`` and ``censoring`` row of a discrete-time fit with
an out-of-fold or declared mechanism carries a null band (roadmap X132, Part B): the range of
its weighted difference when the exposure's labels are redrawn from their fitted law given the
history, so a difference outside the band is evidence against that law.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._refusal import RefusalReason
from .._typing import BoolArray, FloatArray, IntArray
from ..exceptions import CapabilityError, DataError
from ._balance_time_bands import TimeReference

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary
    from ..longitudinal.data import LongitudinalData
    from ..longitudinal.sequential import Mechanism

__all__ = ["BalanceOverTime", "TimeBalanceRow"]

#: The conventional size below which a difference counts as small.
DEFAULT_THRESHOLD = 0.1

Diagnostic = Literal["confounding", "feedback", "censoring", "joint"]
#: The diagnostics in report order.
DIAGNOSTICS: tuple[str, ...] = ("confounding", "feedback", "censoring", "joint")
Over = Literal["history", "time", "all"]

#: Why a survival fit with an absorbing event reports no feedback rows.
FEEDBACK_SURVIVAL_REASON = (
    "the covariates after a treatment are recorded only on units still free of the event, so "
    "a difference across that treatment mixes its effect on the covariate with its effect on "
    "survival"
)
#: The note a collaborative fit carries.
COLLABORATIVE_NOTE = (
    "The treatment model is the collaborative selection for each arm at horizon {horizon}; "
    "covariates the selection left out are not expected to balance."
)


@dataclass(frozen=True)
class TimeBalanceRow:
    """One covariate in one comparison of one diagnostic, within one stratum.

    Parameters
    ----------
    diagnostic : {"confounding", "feedback", "censoring", "joint"}
        Which check the row belongs to (see :class:`BalanceOverTime`).
    exposure : str
        What the groups differ by: a treatment column, ``"censoring at <time>"``,
        ``"eliminated causes at <time>"``, or ``"status known at <time>"``.
    exposure_node : int
        The time point of the exposure, counted from one; for the rows read at a target time of
        a continuous-time fit, the target time's position counted from one.
    exposure_time : float
        The exposure's time: the grid time of a node when the data has one, the target time of
        a continuous-time row, else ``exposure_node``. ``0.0`` for a baseline treatment of a
        continuous-time fit.
    covariate : str
        The covariate's column.
    covariate_node : int
        The time point the covariate was measured at; ``0`` for a baseline covariate.
    distance : int
        How many time points separate the covariate from the exposure.
    history : str
        The earlier treatments the stratum shares, such as ``"A1 = 1, A2 = 0"``; empty when
        there are none.
    contrast : str
        The two groups compared, in words.
    levels : str
        The two groups, without the node: ``"1 vs 0"``, which matches rows over time.
    n_units : int
        The rows in the two groups.
    mean_group : float
        The covariate's mean in the first group, with the data's weights only.
    mean_rest : float
        Its mean in the other group, with the data's weights only.
    mean_group_weighted : float
        The first group's mean under the diagnostic's weights.
    mean_rest_weighted : float
        The other group's mean under those weights.
    spread : float
        The standard deviation both differences are divided by: the pooled standard deviation
        of the two groups in the stratum, before the diagnostic's weights. ``nan`` when it is
        zero or a group has fewer than two rows.
    difference_unweighted : float
        ``mean_group - mean_rest``.
    difference_weighted : float
        ``mean_group_weighted - mean_rest_weighted``.
    smd_unweighted : float
        The unweighted difference divided by ``spread``.
    smd_weighted : float
        The weighted difference divided by ``spread``.
    person_time_unweighted : float
        The stratum's size with the data's weights, which the averages weight the unweighted
        column by.
    person_time_weighted : float
        The stratum's size under the stabilized weights, which the averages weight the weighted
        column by.
    smd_weighted_se : float, default=nan
        Under the normal reference, the null-form standard error of ``smd_weighted``; ``nan``
        otherwise.
    smd_null_low : float, default=nan
        The lower end of the row's null band: a weighted difference below it is a finding.
        ``nan`` on a row with no band.
    smd_null_high : float, default=nan
        The upper end of the row's null band.
    smd_weighted_p : float, default=nan
        The row's p-value under the null that the exposure follows its fitted law given the
        history; ``nan`` on a row with no band.
    finding : bool, default=False
        Whether ``smd_weighted`` lies strictly outside the band (``p < 0.05 / m``).
    """

    diagnostic: str
    exposure: str
    exposure_node: int
    exposure_time: float
    covariate: str
    covariate_node: int
    distance: int
    history: str
    contrast: str
    levels: str
    n_units: int
    mean_group: float
    mean_rest: float
    mean_group_weighted: float
    mean_rest_weighted: float
    spread: float
    difference_unweighted: float
    difference_weighted: float
    smd_unweighted: float
    smd_weighted: float
    person_time_unweighted: float
    person_time_weighted: float
    smd_weighted_se: float = float("nan")
    smd_null_low: float = float("nan")
    smd_null_high: float = float("nan")
    smd_weighted_p: float = float("nan")
    finding: bool = False


#: The columns of :meth:`BalanceOverTime.to_frame`, in order.
ROW_COLUMNS: tuple[str, ...] = tuple(TimeBalanceRow.__dataclass_fields__)


@dataclass(frozen=True)
class DroppedStrata:
    """The strata of one exposure that had no comparison: one of the two groups was empty.

    Parameters
    ----------
    diagnostic : str
        The diagnostic.
    exposure : str
        The exposure.
    strata : int
        The strata dropped.
    units : int
        The rows in them.
    """

    diagnostic: str
    exposure: str
    strata: int
    units: int


@dataclass(frozen=True)
class BalanceOverTime:
    """Covariate balance over time of a fit with weights that vary over time.

    ``"confounding"`` rows compare the covariates measured at or before a treatment decision
    across that decision, within the units that share the earlier treatments (Jackson 2016,
    Table 1, Diagnostic 1 before weighting and Diagnostic 3 after). ``"feedback"`` rows compare
    a covariate measured after an earlier decision across that decision (Diagnostic 2a).
    ``"censoring"`` rows compare the covariates across leaving the study at a time point and
    staying, within the units that share the treatments so far. A continuous-time survival fit
    has ``"confounding"`` rows at its baseline treatment, ``"joint"`` rows that compare the
    arms among the units whose status at a target time is known, weighted by treatment and
    censoring, and ``"censoring"`` rows that compare those units with their whole arm, weighted
    by censoring alone.

    Parameters
    ----------
    rows : tuple of TimeBalanceRow
        One row per diagnostic, exposure, stratum, comparison and covariate.
    treatments : tuple of str
        The treatment decisions compared, in time order.
    diagnostics : tuple of str
        The diagnostics with rows.
    omitted : tuple of tuple of str
        ``(diagnostic, reason)`` for each diagnostic the fit cannot report.
    dropped : tuple of DroppedStrata
        The strata with no comparison, per diagnostic and exposure.
    threshold : float
        The size an absolute standardized difference is held against.
    n : int
        The units.
    n_repeats : int
        The cross-fitting repeats the fit holds; the first one's probabilities are used.
    cross_fitted : bool
        Whether the probabilities are out-of-fold predictions; in-sample otherwise.
    limits : tuple of float or None
        The limits put on each cumulative probability before it is inverted.
    bounded_share : float
        The share of weighted rows whose cumulative probability those limits moved.
    weighted_data : bool
        Whether the data carried observation weights, which every column uses.
    family : {"longitudinal", "continuous_survival"}
        The kind of fit.
    notes : tuple of str
        Further readings of this fit's report, such as the reading of a collaborative fit.
    band_level : str or None, default=None
        The level of each null band, ``1 - 0.05 / family_size``, or ``None`` when no band is
        computed.
    family_size : int, default=0
        The per-stratum rows in the Bonferroni family: those with a null law whose stratum
        expects enough rows in both groups and whose covariate varies in the stratum.
    band_note : str or None, default=None
        Why rows carry no band, or what the bands account for.
    draws : int or None, default=None
        The redraws of each exposure's labels, or ``None`` when no redraws ran.
    resolution : float or None, default=None
        The p-value's resolution ``1 / (draws + 1)`` under redraws.
    seed : int or None, default=None
        The seed of the redraws; passing it back as ``random_state=`` replays the bands.
    reference : str or None, default=None
        The null law of the bands: ``"randomization"``, ``"normal_clustered"``,
        ``"normal_large"``, or ``"randomization_ipcw"`` (a continuous-time survival fit: the
        confounding rows redrawn, the joint and censoring rows on the normal reference in
        inverse-probability-of-censoring form); ``None`` when no band is computed.
    min_expected_count : float or None, default=None
        ``e_min``: the expected count of each group under the fitted law a stratum needs for
        its rows to join the family, or ``None`` when no row has a null law.

    Attributes
    ----------
    findings : tuple of TimeBalanceRow

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
    >>> from cleverly.datasets import make_longitudinal
    >>> from cleverly.sensitivity import covariate_balance
    >>> frame, _ = make_longitudinal(n=600, seed=0)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=LongitudinalTreatment(
    ...         outcome="Y",
    ...         treatment=["A1", "A2"],
    ...         baseline=["W1", "W2"],
    ...         time_varying=[[], ["L2"]],
    ...         censoring=["C1", "C2"],
    ...     ),
    ... )
    >>> result = study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     censoring_learner=LogisticRegression(max_iter=1000),
    ...     cross_fit=False,
    ...     random_state=0,
    ... )
    >>> balance = covariate_balance(result)
    >>> balance.treatments
    ('A1', 'A2')
    >>> frame = balance.average(over="history", diagnostic="confounding")
    >>> frame[["exposure", "covariate"]].values.tolist()
    [['A1', 'W1'], ['A1', 'W2'], ['A2', 'W1'], ['A2', 'W2'], ['A2', 'L2']]
    """

    rows: tuple[TimeBalanceRow, ...]
    treatments: tuple[str, ...]
    diagnostics: tuple[str, ...]
    omitted: tuple[tuple[str, str], ...]
    dropped: tuple[DroppedStrata, ...]
    threshold: float
    n: int
    n_repeats: int
    cross_fitted: bool
    limits: tuple[float, float] | None
    bounded_share: float
    weighted_data: bool
    family: str
    notes: tuple[str, ...] = field(default=())
    band_level: str | None = None
    family_size: int = 0
    band_note: str | None = None
    draws: int | None = None
    resolution: float | None = None
    seed: int | None = None
    reference: TimeReference | None = None
    min_expected_count: float | None = None

    @property
    def findings(self) -> tuple[TimeBalanceRow, ...]:
        """The per-stratum rows whose weighted difference lies outside its null band."""
        return tuple(row for row in self.rows if row.finding)

    def to_frame(self, backend: str | None = None) -> Any:
        """Return one row per diagnostic, exposure, stratum, comparison and covariate.

        Parameters
        ----------
        backend : {"pandas", "polars", "pyarrow"} or None, default=None
            Dataframe backend to return. ``None`` uses pandas when installed, then the first
            available backend.

        Returns
        -------
        dataframe
            The fields of :class:`TimeBalanceRow`, one column each.
        """
        from ..utils.frames import frame_from_dict

        return frame_from_dict(
            {name: [getattr(row, name) for row in self.rows] for name in ROW_COLUMNS},
            backend=backend,
        )

    def rows_of(self, diagnostic: str) -> tuple[TimeBalanceRow, ...]:
        """The rows of one diagnostic.

        Parameters
        ----------
        diagnostic : {"confounding", "feedback", "censoring", "joint"}
            The diagnostic.

        Returns
        -------
        tuple of TimeBalanceRow
            Its rows, in report order.

        Raises
        ------
        CapabilityError
            When the fit cannot report that diagnostic.
        ValueError
            When ``diagnostic`` is not one of the four.
        """
        self._check_diagnostic(diagnostic)
        return tuple(row for row in self.rows if row.diagnostic == diagnostic)

    def average(
        self,
        over: Over = "history",
        *,
        diagnostic: str | None = None,
        distances: Sequence[tuple[int, int]] | None = None,
        backend: str | None = None,
    ) -> Any:
        """Average the differences over strata, weighting each by its size.

        Jackson (2016, Table 2) averages a diagnostic over the earlier treatments, then over
        time, then over the distance between the covariate and the exposure, each stratum
        counting by its size: the data's weights for the unweighted column and the stabilized
        weights for the weighted one. The averages are of the signed differences, so strata
        that differ in opposite directions offset each other; ``smd_min`` and ``smd_max`` give
        the range of the strata's weighted standardized differences.

        Covariates are matched over time by name. A long panel's column ``"L@2"`` matches as
        ``"L"``; on a wide frame each column is its own covariate, so ``over="time"`` and
        ``over="all"`` pool a covariate only with itself.

        Parameters
        ----------
        over : {"history", "time", "all"}, default="history"
            ``"history"``: one row per exposure, comparison and covariate, averaged over the
            earlier treatments. ``"time"``: one row per distance and covariate, also averaged
            over the time points. ``"all"``: one row per covariate, also averaged over the
            distances.
        diagnostic : str or None, default=None
            One diagnostic; every diagnostic with rows when omitted.
        distances : sequence of tuple of int or None, default=None
            With ``over="all"``, ranges ``(low, high)`` of distance, both ends included, to
            average within instead of over every distance; one row per range and covariate.
        backend : {"pandas", "polars", "pyarrow"} or None, default=None
            Dataframe backend to return.

        Returns
        -------
        dataframe
            The grouping columns, then ``n_strata``, ``difference_unweighted``,
            ``difference_weighted``, ``smd_unweighted``, ``smd_weighted``, ``smd_min``,
            ``smd_max``, ``person_time_unweighted`` and ``person_time_weighted``.

        Raises
        ------
        CapabilityError
            When ``diagnostic`` is one the fit cannot report.
        ValueError
            When ``over`` or ``diagnostic`` is not one of the accepted values, or
            ``distances`` is passed without ``over="all"``.
        """
        from ..utils.frames import frame_from_dict

        if over not in ("history", "time", "all"):
            raise ValueError(f"over must be 'history', 'time' or 'all'; got {over!r}")
        if distances is not None and over != "all":
            raise ValueError("distances= applies to over='all' only")
        if diagnostic is not None:
            self._check_diagnostic(diagnostic)
        groups = averages(self.rows, over=over, diagnostic=diagnostic, distances=distances)
        if not groups:
            names = _average_keys(over, distances) + AVERAGE_COLUMNS
            return frame_from_dict({name: [] for name in names}, backend=backend)
        names = tuple(groups[0])
        return frame_from_dict(
            {name: [group[name] for group in groups] for name in names}, backend=backend
        )

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the balance over time.

        Parameters
        ----------
        detail : {"short", "full"}, default="short"
            ``"short"`` prints, per diagnostic and exposure, each covariate's difference before
            and after weighting, averaged over the earlier treatments. ``"full"`` adds the
            strata with no comparison.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``, ``notes``
            and ``reading`` hold the parts as data.
        """
        from .._summary import check_detail
        from .._summary._balance_time import balance_time_summary

        return balance_time_summary(self, check_detail(detail))

    def plot(self, **kwargs: Any) -> Any:
        """Plot the balance over time.

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.balance`: ``diagnostic=``, ``view=``,
            ``nodes=``, ``max_covariates=``, ``labels=`` and the label options.

        Returns
        -------
        Figure
            The figure.
        """
        from ..plotting import balance

        return balance(self, **kwargs)

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from .._summary import short_repr

        return short_repr(
            "BalanceOverTime",
            (
                ("treatments", len(self.treatments)),
                ("diagnostics", len(self.diagnostics)),
                ("rows", len(self.rows)),
            ),
        )

    def _check_diagnostic(self, diagnostic: str) -> None:
        if diagnostic not in DIAGNOSTICS:
            raise ValueError(f"diagnostic must be one of {DIAGNOSTICS}; got {diagnostic!r}")
        reasons = dict(self.omitted)
        if diagnostic in reasons:
            raise CapabilityError(
                f"This fit reports no {diagnostic} balance: {reasons[diagnostic]}.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative="Read the fit's confounding and censoring rows instead.",
            )
        if diagnostic not in self.diagnostics:
            allowed = ", ".join(repr(name) for name in self.diagnostics)
            raise ValueError(f"This fit's balance has no {diagnostic!r} rows; it has {allowed}.")


#: The least value a unit's own treatment or censoring factor takes in a weight: it only
#: keeps a fitted probability of zero, for an outcome the unit had, from dividing by zero.
OWN_FLOOR = 1e-9

#: The value columns of :meth:`BalanceOverTime.average`.
AVERAGE_COLUMNS: tuple[str, ...] = (
    "n_strata",
    "difference_unweighted",
    "difference_weighted",
    "smd_unweighted",
    "smd_weighted",
    "smd_min",
    "smd_max",
    "person_time_unweighted",
    "person_time_weighted",
)


def _average_keys(over: str, distances: Sequence[tuple[int, int]] | None) -> tuple[str, ...]:
    if over == "history":
        return (
            "diagnostic",
            "exposure",
            "exposure_node",
            "contrast",
            "covariate",
            "covariate_node",
        )
    if over == "time":
        return ("diagnostic", "levels", "distance", "covariate")
    if distances is not None:
        return ("diagnostic", "levels", "distance_low", "distance_high", "covariate")
    return ("diagnostic", "levels", "covariate")


def covariate_identity(name: str) -> str:
    """The name a covariate is matched by over time: a long panel's ``"L@2"`` reads ``"L"``.

    Parameters
    ----------
    name : str
        The column.

    Returns
    -------
    str
        The name without a panel's time suffix.
    """
    from ..longitudinal.panel import SEPARATOR

    head, separator, tail = name.rpartition(SEPARATOR)
    return head if separator and tail.isdigit() else name


def _mean(values: list[float], weights: list[float]) -> float:
    pairs = [(v, w) for v, w in zip(values, weights, strict=True) if np.isfinite(v) and w > 0]
    total = sum(w for _, w in pairs)
    if not pairs or total <= 0:
        return float("nan")
    return float(sum(v * w for v, w in pairs) / total)


def averages(
    rows: Sequence[TimeBalanceRow],
    *,
    over: str,
    diagnostic: str | None = None,
    distances: Sequence[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """The size-weighted averages of :meth:`BalanceOverTime.average`, as dictionaries.

    Parameters
    ----------
    rows : sequence of TimeBalanceRow
        The rows.
    over : {"history", "time", "all"}
        What to average over.
    diagnostic : str or None, default=None
        One diagnostic, or every one.
    distances : sequence of tuple of int or None, default=None
        Ranges of distance for ``over="all"``.

    Returns
    -------
    list of dict
        One dictionary per group, in first-seen order.
    """
    keys = _average_keys(over, distances)
    groups: dict[tuple[Any, ...], list[TimeBalanceRow]] = {}
    for row in rows:
        if diagnostic is not None and row.diagnostic != diagnostic:
            continue
        values: dict[str, Any] = {
            "diagnostic": row.diagnostic,
            "exposure": row.exposure,
            "exposure_node": row.exposure_node,
            "contrast": row.contrast,
            "covariate": row.covariate if over == "history" else covariate_identity(row.covariate),
            "covariate_node": row.covariate_node,
            "levels": row.levels,
            "distance": row.distance,
        }
        if distances is not None:
            ranges = [(lo, hi) for lo, hi in distances if lo <= row.distance <= hi]
            for low, high in ranges:
                key = (row.diagnostic, row.levels, low, high, values["covariate"])
                groups.setdefault(key, []).append(row)
            continue
        groups.setdefault(tuple(values[name] for name in keys), []).append(row)
    out: list[dict[str, Any]] = []
    for key, members in groups.items():
        unweighted = [row.person_time_unweighted for row in members]
        weighted = [row.person_time_weighted for row in members]
        smds = [row.smd_weighted for row in members if np.isfinite(row.smd_weighted)]
        record = dict(zip(keys, key, strict=True))
        record.update(
            n_strata=len(members),
            difference_unweighted=_mean([r.difference_unweighted for r in members], unweighted),
            difference_weighted=_mean([r.difference_weighted for r in members], weighted),
            smd_unweighted=_mean([r.smd_unweighted for r in members], unweighted),
            smd_weighted=_mean([r.smd_weighted for r in members], weighted),
            smd_min=float(min(smds)) if smds else float("nan"),
            smd_max=float(max(smds)) if smds else float("nan"),
            person_time_unweighted=float(sum(unweighted)),
            person_time_weighted=float(sum(weighted)),
        )
        out.append(record)
    return out


# ----------------------------------------------------------------------------- the cells


@dataclass
class _Exposure:
    """One comparison's inputs: the rows, their group, stratum and weights."""

    diagnostic: str
    exposure: str
    exposure_node: int
    exposure_time: float
    rows: BoolArray
    group: IntArray  # code per row; -1 where not read
    reference: int
    labels: dict[int, str]
    strata: IntArray  # stratum code per row
    history_labels: dict[int, str]
    weight: FloatArray  # inverse probability per row (unstabilized)
    stabilized: FloatArray  # the stabilized weight per row
    covariates: list[tuple[str, int, FloatArray]]
    contrast_words: dict[int, str]
    #: The distance of every row, when it does not follow from the nodes.
    fixed_distance: int | None = None
    #: ``(n, K)`` the fitted law of the exposure's group given the history, the law the bands
    #: redraw the group from; ``None`` on a row with no null law (feedback).
    law: FloatArray | None = None
    #: ``(n, K)`` each row's bounded weight denominator at each group, so the row's weight at
    #: group ``a`` is ``1 / denominators[:, a]``; ``None`` with ``law``.
    denominators: FloatArray | None = None


def _moments(values: FloatArray, weights: FloatArray) -> tuple[float, float]:
    """The weighted mean and reliability-weighted variance, as the point report computes."""
    from .balance import _weighted_moments

    if values.size == 0:
        return float("nan"), float("nan")
    return _weighted_moments(values, weights)


#: Rows per block when an exposure's covariate columns are copied into one matrix: a block of
#: the output stays in cache while every run of columns writes its part of it.
_FILL_ROWS = 512

#: The most elements of one gathered block of covariates (:func:`_cells`, the band layers'
#: range checks): 2 MB, so the reductions' passes over a block run in cache.
_GATHER_ELEMENTS = 2**18


def exposure_matrix(exposure: _Exposure) -> FloatArray:
    """The exposure's covariate columns as one C-ordered ``(n, C)`` float matrix.

    Parameters
    ----------
    exposure : _Exposure
        The comparison.

    Returns
    -------
    FloatArray
        Column ``j`` holds ``exposure.covariates[j]``'s values, unchanged.
    """
    columns = [np.asarray(column, dtype=float) for _, _, column in exposure.covariates]
    n = int(exposure.rows.shape[0])
    out = np.empty((n, len(columns)))
    runs = [
        (first, stop, columns[first][:, None] if view is None else view)
        for first, stop, view in _column_runs(columns)
    ]
    # Row blocks, every run within each: a transposed source is read in short strides and the
    # output block is written while it is in cache.
    for start in range(0, n, _FILL_ROWS):
        rows = slice(start, min(n, start + _FILL_ROWS))
        for first_column, stop_column, source in runs:
            out[rows, first_column:stop_column] = source[rows]
    return out


def _column_runs(columns: Sequence[FloatArray]) -> list[tuple[int, int, FloatArray | None]]:
    """The exposure's columns as runs: ``(first, stop, (n, stop - first) view or None)``.

    Adjacent columns that are adjacent columns of one matrix (the data's baseline block, which
    is stored transposed, or a node's time-varying block), read through the same view of it,
    form one run with a view of those columns; any other column is a run of its own (``None``).
    """
    runs: list[tuple[int, int, FloatArray | None]] = []
    position = 0
    while position < len(columns):
        owner, view, first = _column_of(columns[position])
        stop = position + 1
        if owner is None:
            runs.append((position, stop, None))
            position = stop
            continue
        while stop < len(columns):
            next_owner, next_view, index = _column_of(columns[stop])
            # The same owner, read the same way round: a square owner matches both ways.
            if (
                next_owner is not owner
                or next_view.strides != view.strides
                or index != first + stop - position
            ):
                break
            stop += 1
        runs.append((position, stop, view[:, first : first + stop - position]))
        position = stop
    return runs


class ExposureColumns:
    """An exposure's covariate columns, read in place for row gathers in F order.

    Columns that are adjacent columns of one matrix (the data's baseline block, stored
    transposed, or a node's time-varying block) form a run, held as a ``(k, n)`` view whose
    rows are the columns; any other column is a run of its own. A gather copies the values it
    reads, so every result holds the columns' values unchanged.

    Parameters
    ----------
    exposure : _Exposure
        The comparison.
    """

    def __init__(self, exposure: _Exposure) -> None:
        columns = [np.asarray(column, dtype=float) for _, _, column in exposure.covariates]
        self.columns = columns
        self._where: list[tuple[int, int]] = []  # per position: its run and row there
        self._runs: list[FloatArray] = []
        for first, stop, view in _column_runs(columns):
            run = columns[first][None, :] if view is None else view.T
            self._where.extend((len(self._runs), row) for row in range(stop - first))
            self._runs.append(run)
        self._complete: BoolArray | None = None

    @property
    def count(self) -> int:
        """The number of columns."""
        return len(self.columns)

    @property
    def complete(self) -> BoolArray:
        """Per column, whether it is finite on every row."""
        if self._complete is None:
            parts = [np.isfinite(run).all(axis=1) for run in self._runs]
            self._complete = np.concatenate(parts) if parts else np.zeros(0, dtype=bool)
        return self._complete

    def fortran(self, rows: IntArray, positions: Sequence[int]) -> FloatArray:
        """The columns at ``positions`` on ``rows``, as an F-ordered ``(rows, columns)`` copy."""
        out = np.empty((len(positions), rows.shape[0]))
        start = 0
        while start < len(positions):
            run, row = self._where[positions[start]]
            stop = start + 1
            while stop < len(positions) and self._where[positions[stop]] == (
                run,
                row + stop - start,
            ):
                stop += 1
            source = self._runs[run][row : row + stop - start]
            if source.flags.c_contiguous:
                # The rows are valid indices, so "clip" changes nothing; it only lets
                # ``np.take`` write into ``out`` without an intermediate buffer.
                np.take(source, rows, axis=1, out=out[start:stop], mode="clip")
            else:
                # ``np.take`` would first copy a strided source whole; indexing reads its rows.
                out[start:stop] = source.T[rows].T
            start = stop
        return out.T


def _column_of(column: FloatArray) -> tuple[np.ndarray | None, FloatArray, int]:
    """The float matrix ``column`` belongs to, that matrix as an ``(n, k)`` view, and the index.

    A column is either a column of an ``(n, k)`` owner or a row of a ``(k, n)`` owner; the
    view puts the column's values down its first axis either way. ``(None, column, -1)`` when
    ``column`` is no such view.
    """
    owner = column.base
    none: tuple[np.ndarray | None, FloatArray, int] = (None, column, -1)
    if (
        not isinstance(owner, np.ndarray)
        or owner.ndim != 2
        or owner.dtype != np.float64
        or column.ndim != 1
    ):
        return none
    for view in (owner, owner.T):
        if (
            column.shape[0] != view.shape[0]
            or column.strides[0] != view.strides[0]
            or view.strides[1] <= 0
        ):
            continue
        offset = column.__array_interface__["data"][0] - view.__array_interface__["data"][0]
        index, remainder = divmod(offset, view.strides[1])
        if not remainder and 0 <= index < view.shape[1]:
            return owner, view, int(index)
    return none


def _block_moments(values: FloatArray, weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """:func:`~.balance._weighted_moments` of every column of an F-ordered block, bit for bit.

    Each column of an F-ordered array is contiguous, so numpy's ``axis=0`` sum adds it in the
    same pairwise order as the one-column sum, and every product is the same elementwise
    product. The arrays summed are allocated F-ordered so that holds.
    """
    if not values.flags.f_contiguous:
        raise ValueError("the block moments need an F-ordered block")
    total = float(weights.sum())
    product = np.empty(values.shape, order="F")
    np.multiply(weights[:, None], values, out=product)
    mean = np.sum(product, axis=0) / total
    spread = total - float(np.sum(weights**2)) / total
    if spread <= 0.0:
        return mean, np.full(values.shape[1], np.nan)
    np.subtract(values, mean, out=product)
    np.square(product, out=product)
    np.multiply(weights[:, None], product, out=product)
    return mean, np.sum(product, axis=0) / spread


_Moments2 = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class _Pending:
    """A column's finite values and weights on a group, reduced only once its pair is read.

    Today's per-column pass computes a column's moments only when both groups have a finite
    row, so a column that would divide by a zero weight total on one side never gets there.
    """

    values: FloatArray
    plain: FloatArray
    weighted: FloatArray

    def moments(self) -> _Moments2:
        return _moments(self.values, self.plain), _moments(self.values, self.weighted)


def _resolved(entry: _Moments2 | _Pending) -> _Moments2:
    return entry.moments() if isinstance(entry, _Pending) else entry


def _group_moments(
    columns: ExposureColumns,
    complete: BoolArray,
    index: IntArray,
    base: FloatArray,
    weighted: FloatArray,
) -> list[_Moments2 | _Pending | None]:
    """Per covariate, the plain and weighted moments over its finite rows among ``index``.

    ``None`` where the covariate has no finite row there. The values are those of
    :func:`_moments` on the covariate's finite rows, in row order. A column with a missing
    value, and every column when a weight total is zero, is left :class:`_Pending`.
    """
    count = columns.count
    out: list[_Moments2 | _Pending | None] = [None] * count
    plain_weights = base[index]
    weights = weighted[index]
    # A zero weight total would divide by zero in the block reduction; a per-column pass meets
    # that division only on a column whose pair it reads, so those columns wait.
    blockwise = float(plain_weights.sum()) != 0.0 and float(weights.sum()) != 0.0
    step = max(1, _GATHER_ELEMENTS // max(index.size, 1))
    for start in range(0, count, step):
        stop = min(count, start + step)
        block = columns.fortran(index, range(start, stop))
        finite = complete[start:stop].copy()
        if not finite.all():
            finite |= np.isfinite(block).all(axis=0)
        if not blockwise:
            finite[:] = False
        elif finite.any():
            # A column with an infinity is reduced here too and its result discarded below,
            # so the invalid operations it meets (inf - inf) are not the caller's to hear of.
            with np.errstate(invalid="ignore"):
                raw_mean, raw_variance = _block_moments(block, plain_weights)
                weighted_mean, weighted_variance = _block_moments(block, weights)
        for offset in range(stop - start):
            if finite[offset]:
                out[start + offset] = (
                    (float(raw_mean[offset]), float(raw_variance[offset])),
                    (float(weighted_mean[offset]), float(weighted_variance[offset])),
                )
                continue
            column = block[:, offset]
            kept = np.isfinite(column)
            if kept.any():
                out[start + offset] = _Pending(
                    column[kept].copy(), plain_weights[kept], weights[kept]
                )
        del block
    return out


def _stable_order(codes: IntArray) -> IntArray:
    """``np.argsort(codes, kind="stable")``: narrow codes sort in a narrow type, the same order.

    numpy sorts 16-bit integers with a radix sort and wider ones with timsort; both are stable,
    so the permutation is the same.
    """
    if codes.size and int(codes.min()) >= 0 and int(codes.max()) < 2**15:
        return np.argsort(codes.astype(np.int16), kind="stable")
    return np.argsort(codes, kind="stable")


def _cells(exposure: _Exposure, base: FloatArray) -> tuple[list[TimeBalanceRow], DroppedStrata]:
    """Every row of one exposure, and the strata it had to drop.

    Each stratum's rows are found once, from a stable sort of the read rows by stratum, and
    each group's moments are reduced for a block of covariates at a time
    (:func:`_group_moments`). Every value is the one a per-covariate pass over full-length
    masks gives, in the same order.
    """
    rows: list[TimeBalanceRow] = []
    read = np.flatnonzero(exposure.rows & (exposure.group >= 0))
    read = read[_stable_order(exposure.strata[read])]
    dropped_strata = 0
    dropped_units = 0
    if read.size == 0:
        return rows, DroppedStrata(exposure.diagnostic, exposure.exposure, 0, 0)
    columns = ExposureColumns(exposure)
    complete = columns.complete
    weighted_base = base * exposure.weight
    stabilized_base = base * exposure.stabilized
    others = sorted(code for code in exposure.labels if code != exposure.reference)
    cuts = np.flatnonzero(np.diff(exposure.strata[read])) + 1
    for run in np.split(read, cuts):
        stratum = int(exposure.strata[run[0]])
        codes = exposure.group[run]
        reference = run[codes == exposure.reference]
        compared = False
        for code in others:
            group = run[codes == code]
            if group.size == 0 or reference.size == 0:
                continue
            compared = True
            first = _group_moments(columns, complete, group, base, weighted_base)
            rest = _group_moments(columns, complete, reference, base, weighted_base)
            both = run[(codes == code) | (codes == exposure.reference)]
            totals: dict[bytes, tuple[int, float, float]] = {}
            for position, (name, node, _) in enumerate(exposure.covariates):
                pending_one, pending_other = first[position], rest[position]
                if pending_one is None or pending_other is None:
                    continue
                one, other = _resolved(pending_one), _resolved(pending_other)
                if complete[position]:
                    kept = both
                    key = b""
                else:
                    finite = np.isfinite(columns.columns[position][both])
                    kept = both[finite]
                    key = finite.tobytes()
                if key not in totals:
                    totals[key] = (
                        int(kept.size),
                        float(base[kept].sum()),
                        float(stabilized_base[kept].sum()),
                    )
                units, person_time, person_time_weighted = totals[key]
                raw = [one[0], other[0]]
                weighted = [one[1], other[1]]
                variances = [raw[0][1], raw[1][1]]
                value = (
                    float(np.mean(variances))
                    if all(np.isfinite(v) for v in variances)
                    else float("nan")
                )
                spread = float(np.sqrt(value)) if np.isfinite(value) and value > 0 else float("nan")
                difference = raw[0][0] - raw[1][0]
                difference_weighted = weighted[0][0] - weighted[1][0]
                rows.append(
                    TimeBalanceRow(
                        diagnostic=exposure.diagnostic,
                        exposure=exposure.exposure,
                        exposure_node=exposure.exposure_node,
                        exposure_time=exposure.exposure_time,
                        covariate=name,
                        covariate_node=node,
                        distance=abs(exposure.exposure_node - node)
                        if exposure.fixed_distance is None
                        else exposure.fixed_distance,
                        history=exposure.history_labels.get(stratum, ""),
                        contrast=exposure.contrast_words[code],
                        levels=f"{exposure.labels[code]} vs {exposure.labels[exposure.reference]}",
                        n_units=units,
                        mean_group=raw[0][0],
                        mean_rest=raw[1][0],
                        mean_group_weighted=weighted[0][0],
                        mean_rest_weighted=weighted[1][0],
                        spread=spread,
                        difference_unweighted=difference,
                        difference_weighted=difference_weighted,
                        smd_unweighted=difference / spread,
                        smd_weighted=difference_weighted / spread,
                        person_time_unweighted=person_time,
                        person_time_weighted=person_time_weighted,
                    )
                )
        if not compared:
            dropped_strata += 1
            dropped_units += int(run.size)
    return rows, DroppedStrata(
        exposure.diagnostic, exposure.exposure, dropped_strata, dropped_units
    )


def _stratum_codes(matrix: IntArray, rows: BoolArray) -> IntArray:
    """One code per distinct row of ``matrix`` among ``rows``; ``-1`` elsewhere."""
    codes = np.full(matrix.shape[0], -1, dtype=np.int64)
    if not rows.any():
        return codes
    if matrix.shape[1] == 0:
        codes[rows] = 0
        return codes
    picked = np.asarray(matrix[rows], dtype=np.int64)
    low, high = picked.min(axis=0), picked.max(axis=0)
    # The spans in float first: one column's range alone can pass int64.
    widths = high.astype(float) - low.astype(float) + 1.0
    if float(np.prod(widths)) < 2.0**62:
        spans = high - low + 1
        # One mixed-radix key per row, the first column most significant: its sorted order is
        # the lexicographic order ``np.unique(axis=0)`` sorts the rows in, so the codes agree.
        key = np.zeros(picked.shape[0], dtype=np.int64)
        for column, span in zip((picked - low).T, spans, strict=True):
            key = key * span + column
        _, inverse = np.unique(key, return_inverse=True)
    else:
        _, inverse = np.unique(picked, axis=0, return_inverse=True)
    codes[rows] = np.asarray(inverse).reshape(-1)
    return codes


def _frequency(group: IntArray, strata: IntArray, rows: BoolArray, base: FloatArray) -> FloatArray:
    """Each row's weighted share of its own group within its stratum, among ``rows``."""
    share = np.ones(group.shape[0])
    for stratum in np.unique(strata[rows]):
        inside = rows & (strata == stratum)
        total = float(base[inside].sum())
        if total <= 0:
            continue
        for code in np.unique(group[inside]):
            mask = inside & (group == code)
            share[mask] = float(base[mask].sum()) / total
    return share


def _label(data: LongitudinalData, node: int, code: int) -> str:
    levels = data.treatment_levels[node - 1] if data.treatment_levels else ()
    value: Any = levels[code] if 0 <= code < len(levels) else code
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    return str(value)


def _node_time(data: LongitudinalData, node: int) -> float:
    grid = data.time_grid
    return float(grid[node - 1]) if grid is not None else float(node)


def _time_words(data: LongitudinalData, node: int) -> str:
    grid = data.time_grid
    return f"{grid[node - 1]:g}" if grid is not None else str(node)


def refuse_continuous_nodes(data: LongitudinalData) -> None:
    """Refuse a fit with a continuous or mixed treatment node: it has no groups there."""
    for node, kind in enumerate(data.node_kinds, start=1):
        if kind in ("continuous", "mixed"):
            name = data.treatment_names[min(node, len(data.treatment_names)) - 1]
            raise DataError(
                f"{name} is a continuous treatment, so there are no treatment groups to "
                "compare at that node and the balance has no rows to fill.",
                reason=RefusalReason.DIFFERENT_ESTIMAND,
                alternative="Check the density ratio of the policy with diagnostics.support().",
            )


def longitudinal_cells(
    data: LongitudinalData,
    mechanism: Mechanism,
    g_bounds: tuple[float, float],
    *,
    feedback: bool = True,
) -> tuple[list[TimeBalanceRow], list[DroppedStrata], float]:
    """The rows of every diagnostic of a fit over discrete time.

    A function of the data, the mechanism and the bounds rather than of a result, so a test
    can hand it the true probabilities.

    Parameters
    ----------
    data : LongitudinalData
        The panel.
    mechanism : Mechanism
        The treatment and retention probabilities at each unit's observed history.
    g_bounds : tuple of float
        The limits on each cumulative probability.
    feedback : bool, default=True
        Whether to compute the feedback rows.

    Returns
    -------
    rows : list of TimeBalanceRow
        Every row, confounding first, then feedback, then censoring.
    dropped : list of DroppedStrata
        The strata with no comparison.
    bounded_share : float
        The share of weighted rows whose cumulative probability ``g_bounds`` moved.
    """
    exposures, moved_share = longitudinal_exposures(data, mechanism, g_bounds, feedback=feedback)
    base = np.asarray(data.weights, dtype=float)
    rows_out: list[TimeBalanceRow] = []
    dropped: list[DroppedStrata] = []
    for exposure in exposures:
        produced, lost = _cells(exposure, base)
        rows_out.extend(produced)
        if lost.strata:
            dropped.append(lost)
    return rows_out, dropped, moved_share


def longitudinal_exposures(
    data: LongitudinalData,
    mechanism: Mechanism,
    g_bounds: tuple[float, float],
    *,
    feedback: bool = True,
) -> tuple[list[_Exposure], float]:
    """The comparisons of every diagnostic of a fit over discrete time.

    A function of the data, the mechanism and the bounds rather than of a result, so a test
    can hand it the true probabilities.

    Parameters
    ----------
    data : LongitudinalData
        The panel.
    mechanism : Mechanism
        The treatment and retention probabilities at each unit's observed history.
    g_bounds : tuple of float
        The limits on each cumulative probability.
    feedback : bool, default=True
        Whether to compute the feedback rows.

    Returns
    -------
    exposures : list of _Exposure
        Every comparison, confounding first, then feedback, then censoring, each with its
        null law and per-group denominators (X132 plan B sec. 2.7) where it has one.
    bounded_share : float
        The share of weighted rows whose cumulative probability ``g_bounds`` moved.
    """
    refuse_continuous_nodes(data)
    n, horizon = data.n, data.n_times
    lower, upper = float(g_bounds[0]), float(g_bounds[1])
    base = np.asarray(data.weights, dtype=float)
    codes = np.asarray(np.nan_to_num(data.treatment, nan=-1.0), dtype=np.int64)
    exposure_nodes = [
        node
        for node in range(1, horizon + 1)
        if np.asarray(mechanism.treatment_observed[node - 1]).ndim == 2
        and np.asarray(mechanism.treatment_observed[node - 1]).shape[1] > 0
    ]
    if data.treatment_held:
        exposure_nodes = exposure_nodes[:1]
    rows_index = np.arange(n)
    # The treatment factor of each node at each unit's observed arm, one at a node with none.
    g = np.ones((n, horizon))
    for node in exposure_nodes:
        matrix = np.asarray(mechanism.treatment_observed[node - 1], dtype=float)
        valid = codes[:, node - 1] >= 0
        safe = np.where(valid, codes[:, node - 1], 0)
        g[:, node - 1] = np.where(valid, matrix[rows_index, safe], 1.0)
    censored = bool(data.censoring_names)
    composite = np.ones((n, horizon))
    if censored:
        for node in range(1, horizon + 1):
            composite[:, node - 1] = np.asarray(mechanism.censoring_observed[node - 1], dtype=float)
    composite = np.nan_to_num(composite, nan=1.0)
    g = np.nan_to_num(g, nan=1.0)

    def at_risk(node: int) -> BoolArray:
        return np.asarray(data.uncensored_through(node - 1) & data.event_free_through(node - 1))

    def prefix_c(node: int) -> FloatArray:
        """Retention through node - 1."""
        return np.prod(composite[:, : node - 1], axis=1)

    def prefix_g(node: int) -> FloatArray:
        return np.prod(g[:, :node], axis=1)

    counted = 0
    moved = 0

    def bounded(product: FloatArray, rows: BoolArray) -> FloatArray:
        nonlocal counted, moved
        clipped = np.clip(product, lower, upper)
        counted += int(rows.sum())
        moved += int((rows & (clipped != product)).sum())
        return clipped

    def floored(factor: FloatArray, rows: BoolArray) -> FloatArray:
        # The bound clips the earlier path only (plan section 2), so a unit's own factor is
        # left as fitted; a probability of exactly zero on a row that had that outcome is held
        # at OWN_FLOOR so its weight stays finite. Rows outside ``rows`` take 1.
        return np.where(rows, np.maximum(factor, OWN_FLOOR), 1.0)

    # The stabilizing numerators: the weighted share of each unit's arm within its earlier
    # treatments, among the units at risk before the node, and the marginal retention.
    numerator_g = np.ones((n, horizon))
    for index, node in enumerate(exposure_nodes):
        risk = at_risk(node) & (codes[:, node - 1] >= 0)
        history = codes[:, [s - 1 for s in exposure_nodes[:index]]]
        strata = _stratum_codes(history, risk)
        numerator_g[:, node - 1] = _frequency(codes[:, node - 1], strata, risk, base)
    # The composite "still observed" is what every risk set and prefix reads.
    target = data.uncensored
    numerator_c = np.ones((n, horizon))
    if censored:
        for node in range(1, horizon + 1):
            risk = at_risk(node)
            total = float(base[risk].sum())
            if total > 0:
                numerator_c[:, node - 1] = float(base[risk & target[:, node - 1]].sum()) / total

    def covariates_through(node: int) -> list[tuple[str, int, FloatArray]]:
        out = [
            (name, 0, np.asarray(data.baseline[:, index], dtype=float))
            for index, name in enumerate(data.baseline_names)
        ]
        for t in range(1, node + 1):
            block = data.time_varying[t - 1]
            out.extend(
                (name, t, np.asarray(block[:, index], dtype=float))
                for index, name in enumerate(data.time_varying_names[t - 1])
            )
        return out

    def history_of(nodes: list[int], rows: BoolArray) -> tuple[IntArray, dict[int, str]]:
        matrix = codes[:, [s - 1 for s in nodes]]
        strata = _stratum_codes(matrix, rows)
        words: dict[int, str] = {}
        for stratum in np.unique(strata[rows]):
            first = int(np.flatnonzero(rows & (strata == stratum))[0])
            words[int(stratum)] = ", ".join(
                f"{data.treatment_names[min(s, len(data.treatment_names)) - 1]} = "
                f"{_label(data, s, int(codes[first, s - 1]))}"
                for s in nodes
            )
        return strata, words

    def node_name(node: int) -> str:
        return data.treatment_names[min(node, len(data.treatment_names)) - 1]

    def arm_words(node: int) -> tuple[dict[int, str], dict[int, str]]:
        levels = data.treatment_levels[node - 1] if data.treatment_levels else ()
        labels = {code: _label(data, node, code) for code in range(len(levels))}
        name = node_name(node)
        reference = labels.get(0, "0")
        words = {
            code: f"{name} = {label} vs {name} = {reference}"
            for code, label in labels.items()
            if code != 0
        }
        return labels, words

    exposures: list[_Exposure] = []
    for index, node in enumerate(exposure_nodes):
        rows = at_risk(node) & (codes[:, node - 1] >= 0)
        earlier = exposure_nodes[:index]
        strata, words = history_of(earlier, rows)
        weight = 1.0 / bounded(prefix_g(node) * prefix_c(node), rows)
        stabilized = (
            np.prod(numerator_g[:, :node], axis=1) * np.prod(numerator_c[:, : node - 1], axis=1)
        ) * weight
        labels, contrasts = arm_words(node)
        law = np.nan_to_num(np.asarray(mechanism.treatment_observed[node - 1], dtype=float))
        earlier_path = np.prod(g[:, : node - 1], axis=1) * prefix_c(node)
        denominators = np.clip(earlier_path[:, None] * law, lower, upper)
        exposures.append(
            _Exposure(
                "confounding",
                node_name(node),
                node,
                _node_time(data, node),
                rows,
                codes[:, node - 1],
                0,
                labels,
                strata,
                words,
                weight,
                stabilized,
                covariates_through(node),
                contrasts,
                law=law,
                denominators=denominators,
            )
        )
    if feedback:
        for index, node in enumerate(exposure_nodes):
            for later in range(node + 1, horizon + 1):
                block = data.time_varying_names[later - 1]
                if not block:
                    continue
                rows = at_risk(later) & (codes[:, node - 1] >= 0)
                strata, words = history_of(exposure_nodes[:index], rows)
                # The bound applies to the cumulative retention, as the plan defines; g_s stays out.
                factor_s = np.where(rows, g[:, node - 1], 1.0)
                weight = 1.0 / (floored(factor_s, rows) * bounded(prefix_c(later), rows))
                stabilized = (
                    numerator_g[:, node - 1] * np.prod(numerator_c[:, : later - 1], axis=1)
                ) * weight
                labels, contrasts = arm_words(node)
                exposures.append(
                    _Exposure(
                        "feedback",
                        node_name(node),
                        node,
                        _node_time(data, node),
                        rows,
                        codes[:, node - 1],
                        0,
                        labels,
                        strata,
                        words,
                        weight,
                        stabilized,
                        [
                            (
                                name,
                                later,
                                np.asarray(data.time_varying[later - 1][:, i], dtype=float),
                            )
                            for i, name in enumerate(block)
                        ],
                        contrasts,
                    )
                )
    if censored:
        retained = data.retained if data.eliminated else data.uncensored
        factor_of = (
            mechanism.censoring_factor_observed if data.eliminated else mechanism.censoring_observed
        )
        assert retained is not None
        for node in range(1, horizon + 1):
            earlier = [s for s in exposure_nodes if s <= node]
            risk = at_risk(node)
            strata, words = history_of(earlier, risk)
            factor = np.nan_to_num(np.asarray(factor_of[node - 1], dtype=float), nan=1.0)
            stayed = np.asarray(retained[:, node - 1], dtype=bool)
            # Group code 0: stayed under observation (the reference); 1: censored at the node.
            group = np.where(risk, np.where(stayed, 0, 1), -1)
            # Rows outside the risk set take 1, so their unused weight stays finite.
            own = np.where(risk, np.where(stayed, factor, 1.0 - factor), 1.0)
            # The bound applies to the path through A_t; the unit's own censoring outcome at t
            # multiplies in afterwards, so a small 1 - c_t is not clipped away.
            weight = 1.0 / (bounded(prefix_g(node) * prefix_c(node), risk) * floored(own, risk))
            path = np.clip(prefix_g(node) * prefix_c(node), lower, upper)
            law = np.column_stack([factor, 1.0 - factor])
            denominators = path[:, None] * np.maximum(law, OWN_FLOOR)
            share = _frequency(group, np.zeros(n, dtype=np.int64), risk, base)
            stabilized = (
                np.prod(numerator_g[:, :node], axis=1)
                * np.prod(numerator_c[:, : node - 1], axis=1)
                * share
            ) * weight
            when = _time_words(data, node)
            exposures.append(
                _Exposure(
                    "censoring",
                    f"censoring at {when}",
                    node,
                    _node_time(data, node),
                    risk,
                    group,
                    0,
                    {0: "observed", 1: "censored"},
                    strata,
                    words,
                    weight,
                    stabilized,
                    covariates_through(node),
                    {1: f"censored at {when} vs observed"},
                    law=law,
                    denominators=denominators,
                )
            )
            if data.eliminated:
                passed = risk & stayed
                competing = np.nan_to_num(
                    np.asarray(mechanism.competing_observed[node - 1], dtype=float), nan=1.0
                )
                free = np.asarray(data.uncensored[:, node - 1], dtype=bool)
                group = np.where(passed, np.where(free, 0, 1), -1)
                own = np.where(passed, np.where(free, competing, 1.0 - competing), 1.0)
                weight = 1.0 / (
                    bounded(prefix_g(node) * prefix_c(node) * factor, passed) * floored(own, passed)
                )
                path = np.clip(prefix_g(node) * prefix_c(node) * factor, lower, upper)
                law_e = np.column_stack([competing, 1.0 - competing])
                denominators_e = path[:, None] * np.maximum(law_e, OWN_FLOOR)
                share = _frequency(group, np.zeros(n, dtype=np.int64), passed, base)
                stabilized = (
                    np.prod(numerator_g[:, :node], axis=1)
                    * np.prod(numerator_c[:, : node - 1], axis=1)
                    * share
                ) * weight
                strata_e, words_e = history_of(earlier, passed)
                exposures.append(
                    _Exposure(
                        "censoring",
                        f"eliminated causes at {when}",
                        node,
                        _node_time(data, node),
                        passed,
                        group,
                        0,
                        {0: "no eliminated event", 1: "eliminated event"},
                        strata_e,
                        words_e,
                        weight,
                        stabilized,
                        covariates_through(node),
                        {1: f"eliminated event at {when} vs none"},
                        law=law_e,
                        denominators=denominators_e,
                    )
                )
    moved_share = moved / counted if counted else 0.0
    return exposures, float(moved_share)


def continuous_confounding(
    *,
    arm: IntArray,
    baseline: FloatArray,
    names: Sequence[str],
    arm_labels: tuple[str, str],
    treatment: str,
    p1: FloatArray,
    weight_floor: float,
) -> _Exposure:
    """The confounding rows' exposure of a continuous-time survival fit, with the arm's law.

    Parameters
    ----------
    arm : ndarray
        ``(n,)`` arm codes: ``0`` reference, ``1`` treated.
    baseline : ndarray
        ``(n, p)`` the baseline covariates.
    names : sequence of str
        Their names.
    arm_labels : tuple of str
        ``(reference, treated)``.
    treatment : str
        The treatment's name.
    p1 : ndarray
        ``(n,)`` the unbounded probability of the treated arm, the law the bands redraw from.
    weight_floor : float
        The lower bound on each probability before it is inverted.

    Returns
    -------
    _Exposure
        Every row in one stratum, weighted by one over the bounded probability of its arm.
    """
    n = int(arm.shape[0])
    arm = np.asarray(arm, dtype=np.int64)
    p1 = np.asarray(p1, dtype=float)
    law = np.column_stack([1.0 - p1, p1])
    denominators = np.maximum(law, weight_floor)
    weight = 1.0 / denominators[np.arange(n), arm]
    labels = {0: str(arm_labels[0]), 1: str(arm_labels[1])}
    everyone = np.ones(n, dtype=bool)
    zero = np.zeros(n, dtype=np.int64)
    share_arm = _frequency(arm, zero, everyone, np.ones(n))
    return _Exposure(
        "confounding",
        treatment,
        1,
        0.0,
        everyone,
        arm,
        0,
        labels,
        zero,
        {},
        weight,
        share_arm * weight,
        [
            (name, 0, np.asarray(baseline[:, index], dtype=float))
            for index, name in enumerate(names)
        ],
        {1: f"{treatment} = {labels[1]} vs {treatment} = {labels[0]}"},
        fixed_distance=0,
        law=law,
        denominators=denominators,
    )


def continuous_cells(
    *,
    time: FloatArray,
    event: FloatArray,
    arm: IntArray,
    baseline: FloatArray,
    names: Sequence[str],
    arm_labels: tuple[str, str],
    treatment: str,
    p1: FloatArray,
    retention_before: FloatArray,
    retention_at_time: FloatArray,
    weight_floor: float,
    horizons: Sequence[float],
) -> tuple[list[TimeBalanceRow], float]:
    """The rows of a continuous-time survival fit.

    Written over arrays rather than a result, so a test can hand it the true probabilities.

    Parameters
    ----------
    time : ndarray
        ``(n,)`` each row's observed time.
    event : ndarray
        ``(n,)`` its event code, ``0`` when censored.
    arm : ndarray
        ``(n,)`` its arm code: ``0`` reference, ``1`` treated.
    baseline : ndarray
        ``(n, p)`` the baseline covariates.
    names : sequence of str
        Their names.
    arm_labels : tuple of str
        ``(reference, treated)``.
    treatment : str
        The treatment's name.
    p1 : ndarray
        ``(n,)`` the probability of the treated arm.
    retention_before : ndarray
        ``(2, n, K)`` the probability of staying uncensored just before each target time.
    retention_at_time : ndarray
        ``(n,)`` that probability just before each row's own time, at its arm.
    weight_floor : float
        The lower bound on each product of probabilities before it is inverted.
    horizons : sequence of float
        The target times.

    Returns
    -------
    rows : list of TimeBalanceRow
        The confounding rows, then per target time the joint and the censoring rows.
    bounded_share : float
        The share of weighted rows whose product the floor raised.
    """
    n = int(time.shape[0])
    base = np.ones(n)
    arm = np.asarray(arm, dtype=np.int64)
    pi = np.where(arm == 1, p1, 1.0 - p1)
    labels = {0: str(arm_labels[0]), 1: str(arm_labels[1])}
    contrast = {1: f"{treatment} = {labels[1]} vs {treatment} = {labels[0]}"}
    covariates = [
        (name, 0, np.asarray(baseline[:, index], dtype=float)) for index, name in enumerate(names)
    ]
    everyone = np.ones(n, dtype=bool)
    zero = np.zeros(n, dtype=np.int64)
    share_arm = _frequency(arm, zero, everyone, base)
    counted = 0
    moved = 0

    def floor(product: FloatArray, rows: BoolArray) -> FloatArray:
        nonlocal counted, moved
        raised = np.maximum(product, weight_floor)
        counted += int(rows.sum())
        moved += int((rows & (raised != product)).sum())
        return raised

    out: list[TimeBalanceRow] = []
    floor(pi, everyone)
    confounding = continuous_confounding(
        arm=arm,
        baseline=baseline,
        names=names,
        arm_labels=arm_labels,
        treatment=treatment,
        p1=p1,
        weight_floor=weight_floor,
    )
    out.extend(_cells(confounding, base)[0])
    for k, horizon in enumerate(horizons):
        known = ((event > 0) & (time <= horizon)) | (time >= horizon)
        followed = time >= horizon
        retention = np.where(followed, retention_before[arm, np.arange(n), k], retention_at_time)
        weight = 1.0 / floor(pi * retention, known)
        joint = _Exposure(
            "joint",
            f"status known at {horizon:g}",
            k + 1,
            float(horizon),
            known,
            arm,
            0,
            labels,
            zero,
            {},
            weight,
            share_arm * weight,
            covariates,
            contrast,
            fixed_distance=0,
        )
        out.extend(_cells(joint, base)[0])
        # Within each arm: the status-known units, weighted by censoring alone, against the
        # whole arm.
        for code in (0, 1):
            inside = arm == code
            group_known = inside & known
            for name, node, column in covariates:
                raw_all = _moments(column[inside], base[inside])
                raw_known = _moments(column[group_known], base[group_known])
                inverse = 1.0 / np.maximum(retention[group_known], weight_floor)
                weighted_known = _moments(column[group_known], inverse)
                spread = (
                    float(np.sqrt(raw_all[1]))
                    if np.isfinite(raw_all[1]) and raw_all[1] > 0
                    else float("nan")
                )
                difference = raw_known[0] - raw_all[0]
                difference_weighted = weighted_known[0] - raw_all[0]
                out.append(
                    TimeBalanceRow(
                        diagnostic="censoring",
                        exposure=f"status known at {horizon:g}",
                        exposure_node=k + 1,
                        exposure_time=float(horizon),
                        covariate=name,
                        covariate_node=node,
                        distance=0,
                        history="",
                        contrast=f"known at {horizon:g} vs all, {treatment} = {labels[code]}",
                        levels=f"known vs all, {labels[code]}",
                        n_units=int(inside.sum()),
                        mean_group=raw_known[0],
                        mean_rest=raw_all[0],
                        mean_group_weighted=weighted_known[0],
                        mean_rest_weighted=raw_all[0],
                        spread=spread,
                        difference_unweighted=difference,
                        difference_weighted=difference_weighted,
                        smd_unweighted=difference / spread,
                        smd_weighted=difference_weighted / spread,
                        person_time_unweighted=float(inside.sum()),
                        person_time_weighted=float(inside.sum()),
                    )
                )
    share = moved / counted if counted else 0.0
    return out, float(share)


# ----------------------------------------------------------------------------- the readers


def balance_over_time(
    result: Any,
    *,
    threshold: float,
    draws: int | None = None,
    random_state: int | None = None,
) -> BalanceOverTime:
    """The balance over time of a longitudinal or continuous-time survival fit.

    Parameters
    ----------
    result : LongitudinalResult or ContinuousSurvivalResult
        The fit.
    threshold : float
        The size an absolute standardized difference is held against.
    draws : int or None, default=None
        The redraws of each exposure's labels; ``0`` gives the differences alone.
    random_state : int or None, default=None
        The seed of the redraws.

    Returns
    -------
    BalanceOverTime
        The report.
    """
    from ..survival.result import ContinuousSurvivalResult

    if isinstance(result, ContinuousSurvivalResult):
        return _continuous(result, threshold, draws=draws, random_state=random_state)
    return _longitudinal(result, threshold, draws=draws, random_state=random_state)


def _diagnostics_present(rows: Sequence[TimeBalanceRow]) -> tuple[str, ...]:
    present = {row.diagnostic for row in rows}
    return tuple(name for name in DIAGNOSTICS if name in present)


def _longitudinal(
    result: Any, threshold: float, *, draws: int | None = None, random_state: int | None = None
) -> BalanceOverTime:
    from ..riesz.assessment import regimen_balance_refusal

    refusal = regimen_balance_refusal(result)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    data = result.data
    config = result.config
    mechanism = result.mechanism
    survival = bool(getattr(data, "is_survival", False))
    exposures, bounded_share = longitudinal_exposures(
        data, mechanism, tuple(config.g_bounds), feedback=not survival
    )
    base = np.asarray(data.weights, dtype=float)
    rows = []
    dropped = []
    for exposure in exposures:
        produced, lost = _cells(exposure, base)
        rows.extend(produced)
        if lost.strata:
            dropped.append(lost)
    omitted: tuple[tuple[str, str], ...] = (
        (("feedback", FEEDBACK_SURVIVAL_REASON),) if survival else ()
    )
    notes: list[str] = []
    if getattr(result, "selection", None) is not None:
        horizon = max(config.horizons) if getattr(config, "horizons", ()) else data.n_times
        notes.append(COLLABORATIVE_NOTE.format(horizon=horizon))
    folds = getattr(result, "folds", None)
    cross_fitted = bool(folds is not None and not getattr(folds, "is_single", True))
    treatments = tuple(
        dict.fromkeys(row.exposure for row in rows if row.diagnostic == "confounding")
    )
    table = BalanceOverTime(
        rows=tuple(rows),
        treatments=treatments,
        diagnostics=_diagnostics_present(rows),
        omitted=omitted,
        dropped=tuple(dropped),
        threshold=float(threshold),
        n=int(data.n),
        n_repeats=len(result.repeats),
        cross_fitted=cross_fitted,
        limits=(float(config.g_bounds[0]), float(config.g_bounds[1])),
        bounded_share=bounded_share,
        weighted_data=bool(np.ptp(np.asarray(data.weights, dtype=float)) > 0.0),
        family="longitudinal",
        notes=tuple(notes),
    )
    return _with_time_bands(result, table, exposures, base, draws, random_state)


def _no_band_note(reason: str) -> str:
    text = reason.strip().rstrip(".")
    return f"No null band is computed: {text[:1].lower()}{text[1:]}."


def _band_omissions(
    result: Any, exposures: Sequence[_Exposure]
) -> tuple[str | None, dict[int, str]]:
    """Why the whole call, or each exposure, carries no band (X132 plan B sec. 2.7)."""
    from ..validation._weight_calibration import (
        IW_FEW_CLUSTERS,
        IW_SELECTED,
        few_effective_clusters,
    )
    from ..validation._weight_longitudinal import IW_LONGITUDINAL_IN_SAMPLE
    from ..validation._weight_refusals import weight_tools_refusal
    from .balance import WORKING_MECHANISM

    refusal = weight_tools_refusal(result, "the balance tests")
    if refusal is not None:
        return refusal.message(), {}
    if getattr(result, "selection", None) is not None:
        return f"{IW_SELECTED}, and {WORKING_MECHANISM}", {}
    cluster = result.data.cluster
    weights = result.data.weights if getattr(result.data, "is_weighted", False) else None
    if cluster is not None and few_effective_clusters(cluster, weights):
        return IW_FEW_CLUSTERS, {}
    mechanism = result.mechanism
    folds = getattr(result, "folds", None)
    in_sample = folds is None or int(getattr(folds, "n_folds", 1)) <= 1
    known_treatment = set(getattr(mechanism, "known_treatment_nodes", ()))
    known_censoring = set(getattr(mechanism, "known_censoring_nodes", ()))
    omitted: dict[int, str] = {}
    for number, exposure in enumerate(exposures):
        if exposure.law is None:
            continue
        if exposure.diagnostic == "confounding":
            declared = exposure.exposure_node in known_treatment
        else:
            declared = (
                exposure.exposure.startswith("censoring at")
                and exposure.exposure_node in known_censoring
            )
        if in_sample and not declared:
            omitted[number] = IW_LONGITUDINAL_IN_SAMPLE
            continue
        read = exposure.rows & (exposure.group >= 0)
        law = exposure.law[read]
        if law.size and not (
            np.all(np.isfinite(law))
            and np.all(law >= 0.0)
            and np.all(np.abs(law.sum(axis=1) - 1.0) <= 1e-8)
        ):
            from .balance import NOT_ON_SIMPLEX

            omitted[number] = NOT_ON_SIMPLEX
    return None, omitted


def _with_time_bands(
    result: Any,
    table: BalanceOverTime,
    exposures: Sequence[_Exposure],
    base: FloatArray,
    draws: int | None,
    random_state: int | None,
) -> BalanceOverTime:
    """The table with the null bands of its per-stratum rows (X132 plan B sec. 2.7)."""
    from dataclasses import replace

    from ..utils.random import resolve_assessment_seed
    from ._balance_bands import level_text, resolution
    from ._balance_time_bands import FEEDBACK_NO_BAND, time_bands

    whole, omitted = _band_omissions(result, exposures)
    if whole is not None:
        return replace(table, band_note=_no_band_note(whole))
    if draws == 0:
        from .balance import NO_DRAWS

        return replace(table, band_note=_no_band_note(NO_DRAWS))
    cluster = result.data.cluster
    codes = (
        None
        if cluster is None
        else np.unique(np.asarray(cluster), return_inverse=True)[1].astype(np.int64)
    )
    bands = time_bands(
        exposures,
        table.rows,
        base=base,
        cluster=codes,
        draws=draws,
        seed_of=lambda: resolve_assessment_seed(result, random_state),
        omitted=omitted,
    )
    rows = tuple(
        replace(
            row,
            smd_weighted_se=bands.se.get(index, float("nan")),
            smd_null_low=bands.low.get(index, float("nan")),
            smd_null_high=bands.high.get(index, float("nan")),
            smd_weighted_p=bands.p.get(index, float("nan")),
            finding=bands.finding.get(index, False),
        )
        for index, row in enumerate(table.rows)
    )
    sentences: list[str] = []
    if any(row.diagnostic == "feedback" for row in rows):
        sentences.append(f"{FEEDBACK_NO_BAND[:1].upper()}{FEEDBACK_NO_BAND[1:]}.")
    reasons: dict[str, list[str]] = {}
    for number, reason in omitted.items():
        reasons.setdefault(reason, []).append(exposures[number].exposure)
    for reason, names in reasons.items():
        sentences.append(f"{', '.join(names)}: no band, because {reason}.")
    sentences.extend(bands.notes)
    if bands.reference is None and bands.family == 0 and not reasons and not bands.se:
        sentences.append("No row has a null law and enough rows in its stratum for a band.")
    return replace(
        table,
        rows=rows,
        band_level=None if bands.reference is None else level_text(bands.family),
        family_size=bands.family,
        band_note=" ".join(sentences) or None,
        draws=bands.draws,
        resolution=resolution(bands.draws),
        seed=bands.seed,
        reference=bands.reference,
        min_expected_count=bands.e_min,
    )


def _continuous(
    result: Any, threshold: float, *, draws: int | None = None, random_state: int | None = None
) -> BalanceOverTime:
    data = result.data
    if data is None:
        raise CapabilityError(
            "covariate_balance reads the rows the fit read; this continuous-time survival "
            "result was built by hand and holds none.",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    record = result.record
    treatment = str(data.names[2])
    arrays: dict[str, Any] = {
        "time": np.asarray(data.time, dtype=float),
        "event": np.asarray(data.event, dtype=float),
        "arm": np.asarray(record.arm, dtype=np.int64),
        "p1": np.asarray(record.p1, dtype=float),
        "retention_before": np.asarray(record.retention_before, dtype=float),
        "retention_at_time": np.asarray(record.retention_at_time, dtype=float),
        "weight_floor": float(record.weight_floor),
        "horizons": tuple(float(h) for h in result.horizons),
        "treatment": treatment,
        "arm_labels": (str(result.arms[0]), str(result.arms[1])),
    }
    baseline = np.asarray(data.baseline, dtype=float)
    rows, bounded_share = continuous_cells(baseline=baseline, names=data.baseline_names, **arrays)
    table = BalanceOverTime(
        rows=tuple(rows),
        treatments=(treatment,),
        diagnostics=_diagnostics_present(rows),
        omitted=(),
        dropped=(),
        threshold=float(threshold),
        n=int(data.n),
        n_repeats=1,
        cross_fitted=bool(record.cross_fitted),
        limits=(float(record.weight_floor), 1.0),
        bounded_share=bounded_share,
        weighted_data=False,
        family="continuous_survival",
    )
    return _continuous_bands(result, table, baseline, arrays, draws, random_state)


def _continuous_bands(
    result: Any,
    table: BalanceOverTime,
    baseline: FloatArray,
    arrays: dict[str, Any],
    draws: int | None,
    random_state: int | None,
) -> BalanceOverTime:
    """The table with its null bands (X132 plan C sec. 2.3)."""
    from dataclasses import replace

    from ..utils.random import resolve_assessment_seed
    from ..validation._weight_calibration import IW_IN_SAMPLE
    from ._balance_bands import level_text, resolution
    from ._balance_time_ipcw import continuous_bands

    if not table.cross_fitted:
        return replace(table, band_note=_no_band_note(IW_IN_SAMPLE))
    if draws == 0:
        from .balance import NO_DRAWS

        return replace(table, band_note=_no_band_note(NO_DRAWS))
    names = tuple(result.data.baseline_names)
    confounding = continuous_confounding(
        arm=arrays["arm"],
        baseline=baseline,
        names=names,
        arm_labels=arrays["arm_labels"],
        treatment=arrays["treatment"],
        p1=arrays["p1"],
        weight_floor=arrays["weight_floor"],
    )
    bands = continuous_bands(
        table.rows,
        confounding,
        covariates=[(name, baseline[:, index]) for index, name in enumerate(names)],
        retention_at_time_other=np.asarray(result.record.retention_at_time_other, dtype=float),
        draws=draws,
        seed_of=lambda: resolve_assessment_seed(result, random_state),
        **arrays,
    )
    rows = tuple(
        replace(
            row,
            smd_weighted_se=bands.se.get(index, float("nan")),
            smd_null_low=bands.low.get(index, float("nan")),
            smd_null_high=bands.high.get(index, float("nan")),
            smd_weighted_p=bands.p.get(index, float("nan")),
            finding=bands.finding.get(index, False),
        )
        for index, row in enumerate(table.rows)
    )
    sentences = list(bands.notes)
    if bands.reference is None and bands.family == 0 and not bands.se:
        sentences.append("No row has a null law and enough rows for a band.")
    return replace(
        table,
        rows=rows,
        band_level=None if bands.reference is None else level_text(bands.family),
        family_size=bands.family,
        band_note=" ".join(sentences) or None,
        draws=bands.draws,
        resolution=resolution(bands.draws),
        seed=bands.seed,
        reference=bands.reference,
        min_expected_count=bands.e_min,
    )
