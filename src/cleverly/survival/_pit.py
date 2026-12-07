"""The censored probability integral transform (PIT) of a fitted survival or censoring curve.

Each row contributes the uniform distribution on an interval of :math:`[0, 1]`. In the survival
run an event row at :math:`\\tilde T` contributes :math:`[S(\\tilde T), S(\\tilde T^-)]`, the
curve's own jump at its time, and a censored row :math:`[0, S(\\tilde T)]` (Haider, Hoehn, Davis
and Greiner 2020, App. B.5, eqs 21-23, with a step curve's jump spread instead of placed at one
end). The censoring run swaps the roles: an observed censoring contributes
:math:`[G(\\tilde T), G(\\tilde T^-)]` and an event row :math:`[0, G(\\tilde T^-)]`, since its
censoring time is at least :math:`\\tilde T`. A row followed past the grid's end :math:`u_M` is
censored there in both runs, at :math:`[0, S(u_M)]` and :math:`[0, G(u_M)]`. Given the fit's last
time :math:`\\tau` (the ``last`` keyword), the censoring run reads every row with
:math:`\\tilde T \\ge \\tau`, a censoring at :math:`\\tau` included, at
:math:`[0, G(\\tau^-)]`, since the continuous-time censoring fit stops short of :math:`\\tau`.
Under a calibrated curve and censoring independent of the event times given the covariates,
every bin of :math:`[0, 1]` has expected mass equal to its width, whatever steps or ties the law
has.

The test merges the low bins until each group holds :data:`MERGE_EVENTS` observed occurrences
and compares the group masses with their widths by a Wald statistic whose covariance is centred
at the null. The module reads arrays only, so a study can pass the true curves.

On a fit whose hazards read a history that changes over follow-up (the ``longitudinal`` and
``continuous_longitudinal`` families, X131 Part C), each unit's interval is read off the product
of its fitted hazards along its own observed path (:func:`path_intervals`): with
:math:`\\mu_s = -\\log(1 - \\lambda_s)`, a unit-rate Poisson clock coupled to the data fires in
:math:`(M_{s-1}, M_s]` exactly when the unit's clock fires at step :math:`s`, so the interval of
the path product has the expected bin masses of the true law whatever filtration the hazards
condition on. A recurrent clock gives one interval per gap, and :func:`pit_reading` sums a
unit's rows (``groups=``) before the covariance. :func:`step_test` is the per-step split test of
the step residuals against the history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from scipy import stats

from .._typing import FloatArray, IntArray

__all__ = [
    "DEFAULT_BINS",
    "LOCAL_MIN_ROWS",
    "MERGE_EVENTS",
    "PITReading",
    "RiskTable",
    "SplitReading",
    "contributions",
    "interval_bins",
    "local_reading",
    "merge_groups",
    "null_wald",
    "path_intervals",
    "pit_reading",
    "risk_table",
    "split_rows",
    "split_test",
    "step_test",
]

#: Why the per-step test is withheld when no unit-step is at risk in a half.
NO_STEPS_TEXT: Final[str] = "no step is at risk in one half of the split"

#: The bin count of :func:`~cleverly.survival.diagnostics.censored_pit` and the one count at
#: which its verdict is calibrated.
DEFAULT_BINS: Final[int] = 10
#: The observed occurrences a group of bins collects before it closes, walking up from the
#: lowest bin (provisional: the X131 pilot fixes it before the study's declaration).
MERGE_EVENTS: Final[int] = 10
#: The pseudo-inverse of the null covariance keeps the eigenvalues above this share of the
#: largest one.
EIGEN_TOLERANCE: Final[float] = 1e-10

#: Why the test is withheld when the walk leaves fewer than two groups.
TOO_FEW_TEXT: Final[str] = "too few observed events to compare bins"
#: Why the test is withheld when every row contributes the same mass to every group.
DEGENERATE_TEXT: Final[str] = (
    "every row contributes the same mass to every group of bins, so the groups cannot be compared"
)

#: The rows the local test needs: each half of the split holds at least 100.
LOCAL_MIN_ROWS: Final[int] = 200
#: Why the local test is withheld below :data:`LOCAL_MIN_ROWS` rows.
TOO_FEW_ROWS_TEXT: Final[str] = (
    f"too few rows to split: the local test needs at least {LOCAL_MIN_ROWS}"
)
#: Why the per-step test is withheld with too few units (or clusters) to split.
TOO_FEW_UNITS_TEXT: Final[str] = (
    f"too few units (clusters under id=) to split: the per-step test needs at least "
    f"{LOCAL_MIN_ROWS}"
)
#: Why the local test is withheld when its held-out terms do not vary.
NO_DIRECTION_TEXT: Final[str] = "the regression found no direction to test"

Curve = Literal["survival", "censoring", "visit"]
#: The deliberate errors :func:`split_test` can make, for the mutation controls of the tests
#: and the study: ``"same_half"`` fits the regression on the rows it then tests, and
#: ``"permute_x"`` permutes the rows of the covariates before the split.
LocalMutation = Literal["same_half", "permute_x"]
_LOCAL_MUTATIONS: Final[frozenset[str]] = frozenset({"same_half", "permute_x"})
#: The deliberate errors :func:`pit_reading` can make, for the mutation controls of the tests
#: and the study: ``"point_event"`` reads an event at :math:`S(\tilde T)` alone;
#: ``"no_spreading"`` puts a censored row's mass at the curve's value instead of spreading
#: it; ``"censoring_through"`` reads an event row of the censoring run at
#: :math:`G(\tilde T)`; ``"past_as_event"`` reads a row past :math:`u_M` as an occurrence at
#: :math:`u_M`; ``"past_before"`` reads a row past :math:`u_M` at the curve just before
#: :math:`u_M` (in a censoring run given the last time, a row at or past it through it).
Mutation = Literal[
    "point_event", "no_spreading", "censoring_through", "past_as_event", "past_before"
]
_MUTATIONS: Final[frozenset[str]] = frozenset(
    {"point_event", "no_spreading", "censoring_through", "past_as_event", "past_before"}
)


@dataclass(frozen=True)
class PITReading:
    """One run of the censored PIT on arrays.

    Parameters
    ----------
    curve : {"survival", "censoring"}
        Which curve the run reads.
    masses : ndarray
        ``(bins,)`` each bin's mean contribution over the rows.
    events_per_bin : ndarray
        ``(bins,)`` the observed occurrences of the run (events in the survival run at or
        before :math:`u_M`, censorings in the censoring run at or before :math:`u_M` and, given
        the last time, before it), each counted in the bin of its interval's lower end.
    groups : tuple of tuple of int
        The merged groups as ``(first, stop)`` bin positions, ``stop`` excluded, lowest first.
    observed : int
        The run's observed occurrences, counted as :attr:`events_per_bin` counts them.
    n : int
        The rows read.
    statistic : float or None
        The Wald statistic, or ``None`` when the test is withheld.
    df : int or None
        Its degrees of freedom, the rank of the null covariance.
    p_value : float or None
        The upper tail of :math:`\\chi^2_{df}` at the statistic.
    reason : str or None
        Why the test is withheld, or ``None``.
    """

    curve: Curve
    masses: FloatArray
    events_per_bin: IntArray
    groups: tuple[tuple[int, int], ...]
    observed: int
    n: int
    statistic: float | None
    df: int | None
    p_value: float | None
    reason: str | None


def _bin_of(values: FloatArray, bins: int) -> IntArray:
    """The bin of each value: ``[(k - 1)/B, k/B)``, the top bin closed at 1."""
    return np.clip(np.floor(np.asarray(values, dtype=float) * bins).astype(int), 0, bins - 1)


def interval_bins(lo: FloatArray, hi: FloatArray, bins: int) -> FloatArray:
    """Each row's share of its interval in each bin.

    Parameters
    ----------
    lo : ndarray
        ``(n,)`` the lower end of each row's interval in :math:`[0, 1]`.
    hi : ndarray
        ``(n,)`` the upper end, at least ``lo``.
    bins : int
        The number of equal bins of :math:`[0, 1]`.

    Returns
    -------
    ndarray
        ``(n, bins)`` :math:`|J_i \\cap I_k| / |J_i|`; a row with an empty interval puts its
        unit mass in the bin of ``lo``. Each row sums to one.
    """
    lo = np.asarray(lo, dtype=float)
    hi = np.maximum(np.asarray(hi, dtype=float), lo)
    edges = np.linspace(0.0, 1.0, bins + 1)
    overlap = np.clip(
        np.minimum(hi[:, None], edges[None, 1:]) - np.maximum(lo[:, None], edges[None, :-1]),
        0.0,
        None,
    )
    width = overlap.sum(axis=1)
    spread = width > 0.0
    out = np.zeros_like(overlap)
    out[spread] = overlap[spread] / width[spread, None]
    point = np.flatnonzero(~spread)
    out[point, _bin_of(lo[point], bins)] = 1.0
    return out


def merge_groups(event_bins: IntArray, bins: int, m: int) -> tuple[tuple[int, int], ...]:
    """Merge the bins from the lowest up into groups of at least ``m`` occurrences.

    A group closes when it reaches ``m`` occurrences. The last group, short of ``m``, joins
    the group below it; with fewer than ``m`` occurrences in all there is one group.

    Parameters
    ----------
    event_bins : ndarray
        The bin of each observed occurrence.
    bins : int
        The number of bins.
    m : int
        The occurrences a group needs.

    Returns
    -------
    tuple of tuple of int
        Each group's ``(first, stop)`` bin positions, ``stop`` excluded, lowest first.
    """
    counts = np.bincount(np.asarray(event_bins, dtype=int), minlength=bins)
    groups: list[tuple[int, int]] = []
    start = held = 0
    for k in range(bins):
        held += int(counts[k])
        if held >= m:
            groups.append((start, k + 1))
            start, held = k + 1, 0
    if start < bins:
        if groups:
            groups[-1] = (groups[-1][0], bins)
        else:
            groups.append((0, bins))
    return tuple(groups)


def null_wald(
    contributions: FloatArray,
    widths: FloatArray,
    groups: IntArray | None = None,
    weights: FloatArray | None = None,
) -> tuple[float, int, float | None]:
    """The Wald statistic of the group masses against their widths, centred at the null.

    With :math:`z_i = c_i - w` over the first ``G - 1`` groups (the masses sum to one),
    :math:`\\hat\\Sigma_0 = n^{-1}\\sum_i z_i z_i^\\top` and :math:`d = \\bar z`, the statistic
    is :math:`n\\, d^\\top \\hat\\Sigma_0^{+} d` on :math:`r = \\mathrm{rank}\\,\\hat\\Sigma_0`
    degrees of freedom. The pseudo-inverse keeps the eigenvalues above
    :data:`EIGEN_TOLERANCE` times the largest. With ``groups``, :math:`z_i` is the sum of
    :math:`c_r - w` over the rows ``r`` of unit ``i`` and :math:`n` counts units; with
    ``weights`` (one per row, constant within a unit), each row's :math:`c_r - w` is
    multiplied by its weight first.

    Parameters
    ----------
    contributions : ndarray
        ``(n, G)`` each row's mass in each group.
    widths : ndarray
        ``(G,)`` each group's width.
    groups : ndarray or None, default=None
        ``(n,)`` each row's unit (or cluster): the rows of one unit are summed.
    weights : ndarray or None, default=None
        ``(n,)`` each row's observation weight.

    Returns
    -------
    tuple
        The statistic, its degrees of freedom, and the p-value (``None`` at zero degrees of
        freedom).
    """
    contributions = np.asarray(contributions, dtype=float)
    z = contributions[:, :-1] - np.asarray(widths, dtype=float)[None, :-1]
    if weights is not None:
        z = z * np.asarray(weights, dtype=float)[:, None]
    if groups is not None:
        _, unit = np.unique(np.asarray(groups), return_inverse=True)
        summed = np.zeros((int(unit.max()) + 1 if unit.size else 0, z.shape[1]))
        np.add.at(summed, unit, z)
        z = summed
    n = z.shape[0]
    d = z.mean(axis=0)
    sigma = z.T @ z / n
    values, vectors = np.linalg.eigh(sigma)
    top = float(values.max()) if values.size else 0.0
    keep = values > EIGEN_TOLERANCE * top if top > 0.0 else np.zeros(values.size, dtype=bool)
    rank = int(keep.sum())
    if rank == 0:
        return 0.0, 0, None
    projected = vectors[:, keep].T @ d
    statistic = float(n * np.sum(projected**2 / values[keep]))
    return statistic, rank, float(stats.chi2.sf(statistic, rank))


def _intervals(
    before: FloatArray,
    through: FloatArray,
    time: FloatArray,
    status: IntArray,
    grid_end: float,
    curve: Curve,
    mutation: Mutation | None = None,
    last: float | None = None,
) -> tuple[FloatArray, FloatArray, np.ndarray]:
    """Each row's interval in one run, and which rows are the run's observed occurrences."""
    if mutation is not None and mutation not in _MUTATIONS:
        raise ValueError(f"unknown mutation {mutation!r}")
    before = np.asarray(before, dtype=float)
    through = np.asarray(through, dtype=float)
    time = np.asarray(time, dtype=float)
    status = np.asarray(status)
    past = time > grid_end
    # The censoring fit stops short of the last time (a censoring there is no event of it), so
    # the censoring run coarsens every row at or after it to "C >= last" and reads it at
    # G(last-): the curve just before a row's own time when the grid ends at the last time, the
    # curve through the grid's end otherwise (no grid time lies between).
    coarse = last is not None and curve == "censoring"
    at_cut = before if coarse and grid_end >= float(last) else through  # type: ignore[arg-type]
    if coarse:
        past = past | (time >= float(last))  # type: ignore[arg-type]
    # The run's own occurrence: an event of any cause, or a censoring.
    occurred = status > 0 if curve == "survival" else status == 0
    if mutation == "past_as_event":
        occurred = np.where(past, curve == "survival", occurred)
        past = np.zeros_like(past)
    observed = occurred & ~past
    # Censored in this run, read at the curve: [0, S(T)] for a censored row of the survival
    # run, [0, G(T-)] for an event row of the censoring run (its censoring time is at least T),
    # and [0, S(u_M)] or [0, G(last-)] past the cut.
    reading = before if curve == "censoring" else through
    if mutation == "censoring_through" and curve == "censoring":
        reading = through
    # ``past_before`` reads the wrong curve at the cut: S(u_M-) in the survival run; in the
    # censoring run, G through the cut (the jump the fit no longer models) or, with no last
    # time, G(u_M-).
    wrong = through if coarse else before
    cut = wrong if mutation == "past_before" else at_cut
    hi = np.where(past, cut, reading)
    lo = np.zeros_like(hi)
    if mutation == "no_spreading":
        lo = hi.copy()
    lo = np.where(observed, through, lo)
    top = through if mutation == "point_event" and curve == "survival" else before
    hi = np.where(observed, top, hi)
    return lo, hi, observed


def contributions(
    before: FloatArray,
    through: FloatArray,
    time: FloatArray,
    status: IntArray,
    grid_end: float,
    curve: Curve,
    bins: int = DEFAULT_BINS,
    *,
    last: float | None = None,
) -> FloatArray:
    """Each row's mass in each bin in one run of the censored PIT.

    Parameters
    ----------
    before : ndarray
        ``(n,)`` the curve just before each row's time capped at ``grid_end``.
    through : ndarray
        ``(n,)`` the curve through that time.
    time : ndarray
        ``(n,)`` the observed times.
    status : ndarray
        ``(n,)`` the event codes, ``0`` for censored.
    grid_end : float
        :math:`u_M`: a row whose time is later is censored there in both runs.
    curve : {"survival", "censoring"}
        The run.
    bins : int, default=DEFAULT_BINS
        The number of equal bins of :math:`[0, 1]`.
    last : float or None, default=None
        The fit's last time :math:`\\tau`, as in :func:`pit_reading`: the censoring run reads
        every row with :math:`\\tilde T \\ge \\tau` as censored at :math:`G(\\tau^-)`.

    Returns
    -------
    ndarray
        ``(n, bins)`` the rows' bin masses, each row summing to one. Under a calibrated curve
        each column's mean given the covariates is ``1 / bins``.
    """
    lo, hi, _ = _intervals(before, through, time, status, grid_end, curve, None, last)
    return interval_bins(lo, hi, bins)


def pit_reading(
    before: FloatArray,
    through: FloatArray,
    time: FloatArray,
    status: IntArray,
    grid_end: float,
    curve: Curve,
    bins: int = DEFAULT_BINS,
    m: int = MERGE_EVENTS,
    *,
    groups: IntArray | None = None,
    weights: FloatArray | None = None,
    last: float | None = None,
    _mutation: Mutation | None = None,
) -> PITReading:
    """Run the censored PIT of one curve on each row's values.

    Parameters
    ----------
    before : ndarray
        ``(n,)`` the curve just before each row's time capped at ``grid_end``,
        :math:`S(\\tau_i^-)` or :math:`G(\\tau_i^-)`.
    through : ndarray
        ``(n,)`` the curve through that time, :math:`S(\\tau_i)` or :math:`G(\\tau_i)`.
    time : ndarray
        ``(n,)`` the observed times.
    status : ndarray
        ``(n,)`` the event codes, ``0`` for censored.
    grid_end : float
        :math:`u_M`: a row whose time is later is censored there in both runs.
    curve : {"survival", "censoring"}
        The run.
    bins : int, default=DEFAULT_BINS
        The number of equal bins of :math:`[0, 1]`.
    m : int, default=MERGE_EVENTS
        The occurrences a merged group needs.
    groups : ndarray or None, default=None
        ``(n,)`` each row's unit or cluster, when a unit gives several rows (the gaps of a
        recurrent clock) or units are clustered: the Wald covariance reads the unit sums
        (:func:`null_wald`). ``n`` on the reading still counts rows.
    weights : ndarray or None, default=None
        ``(n,)`` each row's observation weight, constant within a unit: the masses are
        weighted means and the Wald test reads the weighted deviations.
    last : float or None, default=None
        The fit's last time :math:`\\tau` (last target time or restricted horizon). The
        censoring fit stops short of it, so the censoring run reads every row with
        :math:`\\tilde T \\ge \\tau` as censored at :math:`G(\\tau^-)`, a censoring at
        :math:`\\tau` included. ``None`` reads a row past ``grid_end`` at :math:`G(u_M)`, and a
        censoring at ``grid_end`` as an observed one.
    _mutation : str or None
        Private: a deliberate error (:data:`Mutation`) for a mutation control.

    Returns
    -------
    PITReading
        The bin masses, the merged groups and the test.
    """
    lo, hi, observed = _intervals(before, through, time, status, grid_end, curve, _mutation, last)
    contributions = interval_bins(lo, hi, bins)
    event_bins = _bin_of(lo[observed], bins)
    bands = merge_groups(event_bins, bins, m)
    statistic: float | None = None
    df: int | None = None
    p_value: float | None = None
    reason: str | None = None
    if len(bands) < 2:
        reason = TOO_FEW_TEXT
    else:
        merged = np.stack([contributions[:, a:b].sum(axis=1) for a, b in bands], axis=1)
        widths = np.array([(b - a) / bins for a, b in bands])
        statistic, df, p_value = null_wald(merged, widths, groups, weights)
        if p_value is None:
            statistic = df = None
            reason = DEGENERATE_TEXT
    masses = (
        contributions.mean(axis=0)
        if weights is None
        else np.average(contributions, axis=0, weights=np.asarray(weights, dtype=float))
    )
    return PITReading(
        curve=curve,
        masses=masses,
        events_per_bin=np.bincount(event_bins, minlength=bins),
        groups=bands,
        observed=int(observed.sum()),
        n=int(lo.size),
        statistic=statistic,
        df=df,
        p_value=p_value,
        reason=reason,
    )


@dataclass(frozen=True)
class RiskTable:
    """The rows of one target time and cause binned at the deciles of their predicted risk.

    Parameters
    ----------
    low : ndarray
        ``(bins,)`` the smallest predicted risk in each bin.
    high : ndarray
        ``(bins,)`` the largest predicted risk in each bin.
    rows : ndarray
        ``(bins,)`` the rows in each bin.
    predicted : ndarray
        ``(bins,)`` the mean predicted risk.
    observed : ndarray
        ``(bins,)`` the IPCW observed risk
        :math:`n_b^{-1}\\sum_{i \\in b} 1(\\tilde T_i \\le t, D_i = j) / \\hat G(\\tilde T_i^-)`,
        ``nan`` in a bin with such a row at :math:`\\hat G(\\tilde T_i^-) = 0`, whose weight
        is infinite.
    events : ndarray
        ``(bins,)`` the rows with an event of the cause at or before the target time.
    largest_weight : ndarray
        ``(bins,)`` the largest :math:`1 / \\hat G(\\tilde T_i^-)` among those rows, ``nan``
        with none and ``inf`` with one at :math:`\\hat G(\\tilde T_i^-) = 0`.
    below_floor : ndarray
        ``(bins,)`` the share of those rows with :math:`\\hat G(\\tilde T_i^-)` below the
        floor, ``nan`` with none.
    """

    low: FloatArray
    high: FloatArray
    rows: IntArray
    predicted: FloatArray
    observed: FloatArray
    events: IntArray
    largest_weight: FloatArray
    below_floor: FloatArray


def risk_table(
    predicted: FloatArray,
    time: FloatArray,
    status: IntArray,
    retention: FloatArray,
    horizon: float,
    cause: int,
    floor: float,
) -> RiskTable:
    """Bin rows at the deciles of their predicted risk and weigh each bin's events.

    Duplicate decile edges collapse and empty bins are dropped, so every row tied at one
    predicted value lies in one bin and a model with few distinct risks gives fewer bins.

    Parameters
    ----------
    predicted : ndarray
        ``(n,)`` each row's predicted risk of ``cause`` by ``horizon``.
    time : ndarray
        ``(n,)`` the observed times.
    status : ndarray
        ``(n,)`` the event codes, ``0`` for censored.
    retention : ndarray
        ``(n,)`` :math:`\\hat G(\\tilde T_i^-)`, read only for rows with an event at or before
        ``horizon``.
    horizon : float
        The target time.
    cause : int
        The event code of the cause.
    floor : float
        The threshold of :attr:`RiskTable.below_floor`.

    Returns
    -------
    RiskTable
        One entry per nonempty bin, lowest predicted risk first.
    """
    predicted = np.asarray(predicted, dtype=float)
    time = np.asarray(time, dtype=float)
    status = np.asarray(status)
    retention = np.asarray(retention, dtype=float)
    edges = np.unique(np.quantile(predicted, np.arange(1, 10) / 10))
    # A row's bin counts the edges strictly below its risk, so tied rows share a bin.
    index = np.searchsorted(edges, predicted, side="left")
    event = (time <= horizon) & (status == cause)
    weight = np.zeros_like(predicted)
    # An event row at G(T-) = 0 has an infinite weight (the clipped censoring curve reaches 0
    # once a censoring jump of one or more occurs), and its bin's observed risk is undefined.
    weight[event] = np.divide(
        1.0, retention[event], out=np.full(int(event.sum()), np.inf), where=retention[event] != 0
    )
    columns: dict[str, list[float]] = {
        key: []
        for key in (
            "low",
            "high",
            "rows",
            "predicted",
            "observed",
            "events",
            "largest_weight",
            "below_floor",
        )
    }
    for b in np.unique(index):
        rows = index == b
        hits = rows & event
        columns["low"].append(float(predicted[rows].min()))
        columns["high"].append(float(predicted[rows].max()))
        columns["rows"].append(int(rows.sum()))
        columns["predicted"].append(float(predicted[rows].mean()))
        infinite = bool(np.isinf(weight[hits]).any())
        columns["observed"].append(np.nan if infinite else float(weight[rows].sum() / rows.sum()))
        columns["events"].append(int(hits.sum()))
        columns["largest_weight"].append(float(weight[hits].max()) if hits.any() else np.nan)
        columns["below_floor"].append(
            float(np.mean(retention[hits] < floor)) if hits.any() else np.nan
        )
    return RiskTable(
        low=np.array(columns["low"]),
        high=np.array(columns["high"]),
        rows=np.array(columns["rows"], dtype=int),
        predicted=np.array(columns["predicted"]),
        observed=np.array(columns["observed"]),
        events=np.array(columns["events"], dtype=int),
        largest_weight=np.array(columns["largest_weight"]),
        below_floor=np.array(columns["below_floor"]),
    )


@dataclass(frozen=True)
class SplitReading:
    r"""One run of the local calibration test on arrays.

    Parameters
    ----------
    curve : {"survival", "censoring"}
        Which curve the run reads.
    n_train : int
        The rows the regressions were fitted on.
    n_test : int
        The held-out rows the statistic averages over.
    statistic : float or None
        The studentized mean of the held-out terms, or ``None`` when the test is withheld.
    p_value : float or None
        :math:`1 - \Phi` of the statistic (one-sided), or ``None``.
    reason : str or None
        Why the test is withheld, or ``None``.
    test_rows : ndarray
        ``(n_test,)`` the positions of the held-out rows.
    predicted : ndarray
        ``(n_test, bins)`` the regressions' predicted bin masses at the held-out rows.
    observed : ndarray
        ``(n_test, bins)`` the held-out rows' bin masses.
    """

    curve: Curve
    n_train: int
    n_test: int
    statistic: float | None
    p_value: float | None
    reason: str | None
    test_rows: IntArray
    predicted: FloatArray
    observed: FloatArray


def split_rows(n: int, seed: Any) -> tuple[IntArray, IntArray]:
    """The seeded split of ``n`` rows into the training and the held-out half.

    Parameters
    ----------
    n : int
        The rows.
    seed : int or numpy.random.SeedSequence
        The split's seed.

    Returns
    -------
    tuple of ndarray
        The training rows (``ceil(n / 2)``) and the held-out rows (``floor(n / 2)``).
    """
    order = np.random.default_rng(seed).permutation(n)
    return order[n // 2 :], order[: n // 2]


def split_test(
    contributions: FloatArray,
    X: FloatArray,
    regressor: Any,
    seed: Any,
    curve: Curve,
    *,
    _mutation: LocalMutation | None = None,
) -> SplitReading:
    r"""The split studentized test that the bin masses' mean given the covariates is uniform.

    The rows are split by :func:`split_rows`. On the training half each bin's mass is
    regressed on ``X`` with a clone of ``regressor``; on the held-out half the terms
    :math:`f_i = (c_i - w)^\top (\hat r(X_i) - w)`, :math:`w = 1/B`, are averaged and
    studentized, :math:`t = \sqrt{m}\, \bar f / s_f`, and the p-value is
    :math:`1 - \Phi(t)`. Conditional on the training half the terms are independent with mean
    zero when the curve is calibrated given ``X``, so ``t`` is asymptotically standard normal
    even as the regression learns :math:`w` (Kim and Ramdas 2024, Lemma 2.1).

    Parameters
    ----------
    contributions : ndarray
        ``(n, B)`` the rows' bin masses (:func:`contributions`).
    X : ndarray
        ``(n, p)`` the covariates the curve conditions on.
    regressor : estimator
        A scikit-learn regressor, cloned once per bin.
    seed : int or numpy.random.SeedSequence
        The split's seed.
    curve : {"survival", "censoring"}
        The run, recorded on the reading.
    _mutation : str or None
        Private: a deliberate error (:data:`LocalMutation`) for a mutation control.

    Returns
    -------
    SplitReading
        The statistic, its p-value and the held-out predictions.
    """
    from sklearn.base import clone

    if _mutation is not None and _mutation not in _LOCAL_MUTATIONS:
        raise ValueError(f"unknown mutation {_mutation!r}")
    c = np.asarray(contributions, dtype=float)
    X = np.asarray(X, dtype=float)
    n, bins = c.shape
    w = 1.0 / bins
    empty = np.zeros((0, bins))
    if n < LOCAL_MIN_ROWS:
        return SplitReading(
            curve, 0, 0, None, None, TOO_FEW_ROWS_TEXT, np.zeros(0, dtype=int), empty, empty
        )
    train, test = split_rows(n, seed)
    if _mutation == "permute_x":
        # Its own stream, a child of the split's seed, so the permutation is not the split's.
        X = X[np.random.default_rng(seed).spawn(1)[0].permutation(n)]
    if _mutation == "same_half":
        train = test
    predicted = np.empty((test.size, bins))
    for k in range(bins):
        model = clone(regressor).fit(X[train], c[train, k])
        predicted[:, k] = np.asarray(model.predict(X[test]), dtype=float)
    terms = ((c[test] - w) * (predicted - w)).sum(axis=1)
    spread = float(terms.std(ddof=1))
    statistic: float | None = None
    p_value: float | None = None
    reason: str | None = None
    if spread > 0.0 and np.isfinite(spread):
        statistic = float(np.sqrt(terms.size) * terms.mean() / spread)
        p_value = float(stats.norm.sf(statistic))
    else:
        reason = NO_DIRECTION_TEXT
    return SplitReading(
        curve=curve,
        n_train=int(train.size),
        n_test=int(test.size),
        statistic=statistic,
        p_value=p_value,
        reason=reason,
        test_rows=test,
        predicted=predicted,
        observed=c[test],
    )


def local_reading(
    before: FloatArray,
    through: FloatArray,
    time: FloatArray,
    status: IntArray,
    grid_end: float,
    curve: Curve,
    X: FloatArray,
    regressor: Any,
    seed: Any,
    *,
    last: float | None = None,
    _mutation: LocalMutation | None = None,
) -> SplitReading:
    """Run the local calibration test of one curve on each row's values.

    The array-level entry point of :func:`~cleverly.survival.diagnostics.local_calibration`:
    the rows' bin masses at :data:`DEFAULT_BINS` (:func:`contributions`), then
    :func:`split_test`. A study passes the true curves here.

    Parameters
    ----------
    before : ndarray
        ``(n,)`` the curve just before each row's time capped at ``grid_end``.
    through : ndarray
        ``(n,)`` the curve through that time.
    time : ndarray
        ``(n,)`` the observed times.
    status : ndarray
        ``(n,)`` the event codes, ``0`` for censored.
    grid_end : float
        :math:`u_M`.
    curve : {"survival", "censoring"}
        The run.
    X : ndarray
        ``(n, p)`` the covariates: the received arm's code and the baseline covariates.
    regressor : estimator
        A scikit-learn regressor, cloned once per bin.
    seed : int or numpy.random.SeedSequence
        The split's seed.
    last : float or None, default=None
        The fit's last time, as in :func:`pit_reading`.
    _mutation : str or None
        Private: a deliberate error (:data:`LocalMutation`) for a mutation control.

    Returns
    -------
    SplitReading
        The statistic, its p-value and the held-out predictions.
    """
    masses = contributions(before, through, time, status, grid_end, curve, DEFAULT_BINS, last=last)
    return split_test(masses, X, regressor, seed, curve, _mutation=_mutation)


def path_intervals(
    hazards: FloatArray, at_risk: np.ndarray, last: IntArray, fired: np.ndarray
) -> tuple[FloatArray, FloatArray, IntArray]:
    r"""Each clock's interval ends from the product of its hazards along its own path.

    Row ``i`` is one clock (a unit's, or one gap of a recurrent clock) observed on ordered
    steps. Its interval is read off :math:`P_i(s) = \prod_{r \le s,\ r \text{ at risk}}
    (1 - \lambda_{ir})`: a clock that fired at step :math:`s` spreads its mass over
    :math:`[P_i(s), P_i(s - 1)]`, and a clock stopped without firing over :math:`[0, P_i(s)]`,
    with :math:`s` the last step whose hazard the clock survived (the caller decides whether
    a stop at a step counts that step's jump). With :math:`\mu = -\log(1 - \lambda)` this is
    Czado, Gneiting and Held's randomized PIT of the time-rescaled clock in expectation, and its
    bins have expected mass equal to their widths given any filtration the hazards condition on
    (X131 plan, Part C, section 2.1). For a fired clock it is the discrete time-rescaling
    theorem of Haslinger, Pipa and Brown (2010, section 2.4); the stopped clock's interval and
    the general filtration are this library's own derivation.

    Parameters
    ----------
    hazards : ndarray
        ``(n, S)`` each clock's discrete hazard at each step, read at its own history.
    at_risk : ndarray
        ``(n, S)`` bool, whether the clock is at risk at each step; a step not at risk adds no
        factor.
    last : ndarray
        ``(n,)`` the last step the clock reached: the step it fired at, or the last step whose
        jump it survived; ``-1`` for a clock stopped before its first step.
    fired : ndarray
        ``(n,)`` bool, whether the clock fired at ``last``.

    Returns
    -------
    tuple of ndarray
        ``before`` (:math:`P_i(s - 1)` for a fired clock, :math:`P_i(s)` otherwise),
        ``through`` (:math:`P_i(s)`) and ``status`` (``1`` fired, ``0`` stopped), ready for
        :func:`pit_reading` and :func:`contributions` in the ``"survival"`` orientation.
    """
    hazards = np.asarray(hazards, dtype=float)
    last = np.asarray(last, dtype=int)
    fired = np.asarray(fired, dtype=bool)
    steps = hazards.shape[1]
    if np.any(fired & (last < 0)):
        raise ValueError("a clock cannot fire before its first step")
    upto = np.arange(steps)[None, :] <= last[:, None]
    factor = np.where(np.asarray(at_risk, dtype=bool) & upto, 1.0 - hazards, 1.0)
    through = np.prod(factor, axis=1)
    before_fired = np.prod(np.where(np.arange(steps)[None, :] < last[:, None], factor, 1.0), axis=1)
    before = np.where(fired, before_fired, through)
    return before, through, fired.astype(int)


def step_test(
    residual: FloatArray,
    X: FloatArray,
    unit: IntArray,
    regressor: Any,
    seed: Any,
    curve: Curve,
    *,
    weights: FloatArray | None = None,
    _mutation: LocalMutation | None = None,
) -> SplitReading:
    r"""The per-step split test of the step residuals against the history.

    Each row is one unit-step at risk, with its residual :math:`e = dN - \hat\lambda` (or a
    segment's martingale residual) and its history ``X``. The units (or clusters) are split by
    :func:`split_rows`; on the training half's rows ``e`` is regressed on ``X`` with a clone of
    ``regressor``; on the held-out half each unit's term is
    :math:`f_i = \omega_i \sum_s e_{is} \hat h(X_{is})`, and :math:`t = \sqrt{m}\, \bar f /
    s_f`, :math:`p = 1 - \Phi(t)`. Under calibrated hazards each :math:`e_{is}` has mean zero
    given the history at its step, so the :math:`f_i` have mean zero given the training half and
    the test is the one of :func:`split_test` (Kim and Ramdas 2024, Lemma 2.1).

    Parameters
    ----------
    residual : ndarray
        ``(r,)`` each unit-step's residual.
    X : ndarray
        ``(r, p)`` each unit-step's history, with the step index among its columns.
    unit : ndarray
        ``(r,)`` each row's unit, or its cluster when units are clustered.
    regressor : estimator
        A scikit-learn regressor, cloned once.
    seed : int or numpy.random.SeedSequence
        The split's seed.
    curve : {"survival", "censoring", "visit"}
        The clock, recorded on the reading.
    weights : ndarray or None, default=None
        ``(r,)`` each row's observation weight, constant within a unit.
    _mutation : str or None
        Private: a deliberate error (:data:`LocalMutation`) for a mutation control.

    Returns
    -------
    SplitReading
        The statistic and its p-value; ``test_rows`` are the held-out rows, ``predicted`` and
        ``observed`` their :math:`\hat h` and residual as one column each.
    """
    from sklearn.base import clone

    if _mutation is not None and _mutation not in _LOCAL_MUTATIONS:
        raise ValueError(f"unknown mutation {_mutation!r}")
    e = np.asarray(residual, dtype=float)
    X = np.asarray(X, dtype=float)
    labels, index = np.unique(np.asarray(unit), return_inverse=True)
    n = labels.size
    empty = np.zeros((0, 1))
    if n < LOCAL_MIN_ROWS:
        return SplitReading(
            curve, 0, 0, None, None, TOO_FEW_UNITS_TEXT, np.zeros(0, dtype=int), empty, empty
        )
    train_units, test_units = split_rows(n, seed)
    if _mutation == "permute_x":
        X = X[np.random.default_rng(seed).spawn(1)[0].permutation(e.size)]
    if _mutation == "same_half":
        train_units = test_units
    in_train = np.zeros(n, dtype=bool)
    in_train[train_units] = True
    train = np.flatnonzero(in_train[index])
    test = np.flatnonzero(~in_train[index]) if _mutation != "same_half" else train
    if train.size == 0 or test.size == 0:
        return SplitReading(
            curve, 0, 0, None, None, NO_STEPS_TEXT, np.zeros(0, dtype=int), empty, empty
        )
    model = clone(regressor).fit(X[train], e[train])
    h = np.asarray(model.predict(X[test]), dtype=float)
    term = e[test] * h
    if weights is not None:
        term = term * np.asarray(weights, dtype=float)[test]
    held = test_units if _mutation != "same_half" else train_units
    sums = np.zeros(n)
    np.add.at(sums, index[test], term)
    terms = sums[held]
    spread = float(terms.std(ddof=1)) if terms.size > 1 else 0.0
    statistic: float | None = None
    p_value: float | None = None
    reason: str | None = None
    if spread > 0.0 and np.isfinite(spread):
        statistic = float(np.sqrt(terms.size) * terms.mean() / spread)
        p_value = float(stats.norm.sf(statistic))
    else:
        reason = NO_DIRECTION_TEXT
    return SplitReading(
        curve=curve,
        n_train=int(np.unique(index[train]).size),
        n_test=int(terms.size),
        statistic=statistic,
        p_value=p_value,
        reason=reason,
        test_rows=test,
        predicted=h[:, None],
        observed=e[test][:, None],
    )
