r"""The container of a continuous-time design with a time-varying treatment (X6 part (e)).

The data arrive in the counting-process long format of ``survival::tmerge``: one row per
interval between monitoring events ("visits").  A row starts at a visit, where the time-varying
covariates :math:`L(s)` are measured and then the treatment :math:`A(s)` is decided; both are
constant on ``(start, stop]``.  A unit's first row starts at 0 (the baseline visit), its rows
are contiguous, and only its last row carries an event code (``0`` censored).

Within one time the engine reads death first, then the visit (:math:`L(s)`, then :math:`A(s)`),
then censoring (Rytgaard, Gerds and van der Laan 2022, supplement S3.2, with one marked visit
process in place of their two monitoring processes).  So a last row of zero length with an event
code is a visit and a death at one time: the death comes first, the visit is dropped, and a
:class:`UserWarning` names the count, which :attr:`ContinuousLongitudinalData.dropped_visits`
keeps.  A last row of zero length with code 0 is a visit, then censoring: the visit is kept.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._typing import FloatArray, IntArray
from .._warnings import warn as _warn
from ..exceptions import DataError, MethodConfigurationError
from ..utils.frames import freeze_arrays

__all__ = ["ContinuousLongitudinalData"]


def dropped_visit_text(count: int) -> str:
    """The warning of a fit whose data hold a visit and a death at one time.

    Parameters
    ----------
    count : int
        The visits dropped.

    Returns
    -------
    str
        The text.
    """
    noun = "units record" if count != 1 else "unit records"
    return (
        f"{count} {noun} a visit and a death at the same time (a last row of zero length with "
        "an event code). Within one time the engine reads death first, so the death's hazard "
        "does not read the visit's covariates, and the visit is dropped."
    )


#: The tolerance of the grid map: ``ceil(t / h - GRID_TOL) * h`` keeps a time already on the grid.
GRID_TOL: float = 1e-9


def on_grid(times: Any, resolution: float) -> np.ndarray:
    """Each time mapped to the end of its cell on the grid of width ``resolution``.

    Parameters
    ----------
    times : array-like
        The times.
    resolution : float
        The grid width ``h``.

    Returns
    -------
    ndarray
        ``ceil(t / h - GRID_TOL) * h``: a time in ``(k h - h, k h]`` maps to ``k h``.
    """
    return np.ceil(np.asarray(times, dtype=float) / resolution - GRID_TOL) * resolution


def coarsened_visit_text(count: int) -> str:
    """The warning of a coarsening that drops the visits in the cell of their unit's event.

    Parameters
    ----------
    count : int
        The visits dropped.

    Returns
    -------
    str
        The text.
    """
    noun = "visits fall" if count != 1 else "visit falls"
    return (
        f"{count} {noun} in the grid cell of the unit's event. On the grid the event and the "
        "visit share one time, and the engine reads death first, so the visit is dropped."
    )


def treatment_change_text(count: int) -> str:
    """The warning of a coarsening that merges visits whose treatments differ.

    Parameters
    ----------
    count : int
        The units with a treatment change inside one grid cell.

    Returns
    -------
    str
        The text.
    """
    noun = "units change" if count != 1 else "unit changes"
    return (
        f"{count} {noun} treatment between visits inside one grid cell. The coarsened data "
        "keep the cell's last visit, so its treatment acts from the cell's end and the earlier "
        "value inside the cell is not seen; strict=True refuses such data."
    )


@dataclass(frozen=True)
class ContinuousLongitudinalData:  # numpydoc ignore=PR01
    """Units followed in continuous time, with covariates and a treatment that change at visits.

    Parameters
    ----------
    time : ndarray
        ``(n,)`` each unit's last stop: its event or censoring time.
    event : ndarray
        ``(n,)`` each unit's event code, ``0`` for censored.
    baseline : ndarray
        ``(n, p)`` the baseline covariates :math:`W`.
    unit : ndarray
        ``(V,)`` the unit of each visit, visits of one unit contiguous and in time order.
    visit_time : ndarray
        ``(V,)`` each visit's time; a unit's first visit is at 0.
    visit_index : ndarray
        ``(V,)`` the visit count :math:`k`, 0 at baseline.
    covariates : ndarray
        ``(V, q)`` the time-varying covariates :math:`L(s)` measured at each visit.
    treatment : ndarray
        ``(V,)`` the treatment :math:`A(s)` decided at each visit, as given.
    decision : ndarray
        ``(V,)`` whether the treatment may change at the visit; at any other visit it is
        carried forward.  Every baseline visit is a decision visit.
    names : tuple of str
        ``(id, start, stop, event, treatment, *baseline, *time_varying)``.
    n_baseline : int
        The number of baseline covariates.
    causes : dict of int to str or None
        The label of each nonzero event code, as declared.
    backend : str or None
        The dataframe library the frame arrived in.
    ids : ndarray
        ``(n,)`` each unit's identifier, in unit order.
    dropped_visits : int
        The visits read as coming after a death at the same time and dropped, including those
        a coarsening put in the grid cell of the unit's event.
    resolution : float or None
        The grid width the times were coarsened to (:meth:`coarsen`); ``None`` for times as
        recorded.
    treatment_changes : int
        The units whose treatment changed between visits inside one grid cell of the
        coarsening.
    """

    time: FloatArray
    event: IntArray
    baseline: FloatArray
    unit: IntArray
    visit_time: FloatArray
    visit_index: IntArray
    covariates: FloatArray
    treatment: np.ndarray
    decision: np.ndarray
    names: tuple[str, ...]
    n_baseline: int
    causes: dict[int, str] | None = None
    backend: str | None = None
    ids: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    dropped_visits: int = 0
    resolution: float | None = None
    treatment_changes: int = 0
    #: Private: one weight per unit, so a test passes a finite law's support points weighted
    #: by their mass (as X70's tests pass law (M)).  No public argument reaches it.
    _weight: FloatArray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def n(self) -> int:
        """The number of units."""
        return int(self.time.size)

    @property
    def baseline_names(self) -> tuple[str, ...]:
        """The baseline covariate names."""
        return self.names[5 : 5 + self.n_baseline]

    @property
    def time_varying_names(self) -> tuple[str, ...]:
        """The time-varying covariate names."""
        return self.names[5 + self.n_baseline :]

    @property
    def first_visit(self) -> IntArray:
        """``(n,)`` the position of each unit's baseline visit in the visit arrays."""
        return np.flatnonzero(self.visit_index == 0)

    @property
    def previous_treatment(self) -> np.ndarray:
        """``(V,)`` the treatment at the unit's previous visit; at baseline its own value."""
        out = np.array(self.treatment, copy=True)
        later = self.visit_index > 0
        out[later] = self.treatment[np.flatnonzero(later) - 1]
        return out

    @classmethod
    def from_frame(
        cls,
        data: Any,
        *,
        id: str,
        start: str,
        stop: str,
        event: str,
        treatment: str,
        baseline: Sequence[str],
        time_varying: Sequence[str],
        causes: Mapping[int, str] | None = None,
        decision: str | None = None,
        resolution: float | None = None,
        strict: bool = False,
    ) -> ContinuousLongitudinalData:
        """Validate a counting-process frame and hold its unit and visit arrays.

        Parameters
        ----------
        data : DataFrame
            A pandas or polars frame, one row per interval between visits.
        id : str
            The unit identifier column.
        start : str
            The interval's start: the visit time.
        stop : str
            The interval's end: the next visit, or the event or censoring time.
        event : str
            The event code, nonzero on a unit's last row only; ``0`` for censored.
        treatment : str
            The treatment decided at the visit.
        baseline : sequence of str
            The baseline covariates, constant within a unit; at least one.
        time_varying : sequence of str
            The covariates measured at each visit; at least one.
        causes : mapping of int to str, or None
            The label of each nonzero event code.
        decision : str or None
            A boolean (or 0/1) column marking the visits where the treatment may change.  A
            unit's first row is always one, so its mark may be missing.  ``None`` makes every
            visit a decision visit.
        resolution : float or None
            Coarsen the times to the grid of this width after validation (:meth:`coarsen`);
            ``None`` keeps them as recorded.
        strict : bool
            With ``resolution``, refuse a treatment that changes between visits inside one grid
            cell instead of warning.

        Returns
        -------
        ContinuousLongitudinalData
            The container.
        """
        from ..utils.frames import as_frame, backend_of, is_dataframe, numeric_column
        from .data import refuse_event_codes

        if not is_dataframe(data):
            raise DataError("ContinuousLongitudinalData expects a pandas or polars DataFrame")
        frame = as_frame(data)
        baseline = tuple(str(b) for b in baseline)
        time_varying = tuple(str(c) for c in time_varying)
        names = (str(id), str(start), str(stop), str(event), str(treatment), *baseline)
        names = (*names, *time_varying)
        needed = (*names, *(() if decision is None else (str(decision),)))
        missing = [name for name in needed if name not in frame.columns]
        if missing:
            raise DataError(f"columns {missing} are not in the data")
        if not baseline:
            raise DataError("ContinuousLongitudinalTMLE names at least one baseline covariate")
        if not time_varying:
            raise DataError(
                "ContinuousLongitudinalTMLE names at least one time-varying covariate; with "
                "none, ContinuousSurvivalTMLE fits a baseline treatment."
            )
        ids_raw = np.array(frame[names[0]].to_numpy())
        starts = numeric_column(frame, names[1], "start")
        stops = numeric_column(frame, names[2], "stop")
        codes = numeric_column(frame, names[3], "event")
        levels = np.array(frame[names[4]].to_numpy())
        W = np.column_stack([numeric_column(frame, b, "baseline covariate") for b in baseline])
        L = np.column_stack(
            [numeric_column(frame, c, "time-varying covariate") for c in time_varying]
        )
        declared = (
            np.ones(starts.size)
            if decision is None
            else numeric_column(frame, str(decision), "decision")
        )
        if not np.all(np.isin(declared, (0.0, 1.0)) | np.isnan(declared)):
            raise DataError(
                f"the decision column {str(decision)!r} marks each visit True or False (1 or 0), "
                "and holds another value"
            )
        for what, named, values in (
            ("start", names[1:2], starts[:, None]),
            ("stop", names[2:3], stops[:, None]),
            ("event", names[3:4], codes[:, None]),
            ("baseline covariate", baseline, W),
            ("time-varying covariate", time_varying, L),
        ):
            finite = np.isfinite(values).all(axis=0)
            bad = [name for name, good in zip(named, finite, strict=True) if not good]
            if bad:
                raise DataError(
                    f"every {what} value is a finite number, and {bad} hold missing or "
                    "non-finite values"
                )
        try:
            numeric = np.asarray(levels, dtype=float)
        except (TypeError, ValueError):
            numeric = None
        if numeric is not None and not np.all(np.isfinite(numeric)):
            raise DataError("every treatment value is a finite number")
        refuse_event_codes(codes, names[3])
        if np.any(stops < starts):
            raise DataError("every row ends at or after its start")
        # Units in order of first appearance, rows of a unit in time order.
        _, first, inverse = np.unique(ids_raw, return_index=True, return_inverse=True)
        inverse = np.asarray(inverse).reshape(-1)
        rank = np.empty(first.size, dtype=int)
        rank[np.argsort(first, kind="stable")] = np.arange(first.size)
        unit_of_row = rank[inverse]
        order = np.lexsort((starts, unit_of_row))
        unit_of_row, starts, stops = unit_of_row[order], starts[order], stops[order]
        codes, levels, W, L = codes[order], levels[order], W[order], L[order]
        declared = declared[order]
        ids_sorted = np.asarray(ids_raw)[order]
        boundaries = np.flatnonzero(np.diff(unit_of_row)) + 1
        heads = np.concatenate([[0], boundaries])
        tails = np.concatenate([boundaries - 1, [unit_of_row.size - 1]])
        last = np.zeros(unit_of_row.size, dtype=bool)
        last[tails] = True
        head = np.zeros(unit_of_row.size, dtype=bool)
        head[heads] = True
        # A visit and a death at one time: death first, the visit dropped (below).
        dropped = last & (stops == starts) & (codes != 0) & ~head
        # A unit's first row is always a decision visit and a dropped row is none, so either
        # mark may be missing, as a first one computed from the previous row is.
        if np.any(np.isnan(declared) & ~head & ~dropped):
            raise DataError(
                f"the decision column {str(decision)!r} is missing on a row after a unit's first, "
                "where it says whether the treatment may change"
            )
        marks = declared != 0.0
        if np.any(starts[heads] != 0):
            raise DataError("every unit's first row starts at 0, its baseline visit")
        following = ~head
        gap = starts[following] != stops[np.flatnonzero(following) - 1]
        if np.any(gap):
            raise DataError(
                "the rows of a unit are contiguous: each row starts where the previous one stops, "
                "with no overlap and no gap"
            )
        if np.any((stops == starts) & ~last):
            raise DataError("only a unit's last row may have zero length")
        if np.any((codes != 0) & ~last):
            raise DataError("an event code is nonzero only on a unit's last row")
        if np.any(stops[tails] <= 0):
            raise DataError("every unit is followed for a positive time")
        if W.shape[1] and np.any(np.ptp(W, axis=0) > 0):
            # Each unit's rows are contiguous from its head: a covariate changes within a unit
            # when its largest and smallest values there differ.  The first such column, then
            # the first such unit in it, is named.
            changes = np.maximum.reduceat(W, heads, axis=0) > np.minimum.reduceat(W, heads, axis=0)
            columns = np.flatnonzero(changes.any(axis=0))
            if columns.size:
                column = int(columns[0])
                u = int(np.flatnonzero(changes[:, column])[0])
                unit = ids_sorted[heads[u] : heads[u] + 1].tolist()[0]  # a Python scalar
                raise DataError(
                    f"the baseline covariate {baseline[column]!r} changes within unit "
                    f"{unit!r}; declare it under time_varying="
                )
        changed = following & np.r_[False, levels[1:] != levels[:-1]] & ~marks
        if np.any(changed):
            raise DataError(
                f"the treatment changes at {int(changed.sum())} visits that decision= marks as "
                "not a decision visit; at such a visit it is carried forward"
            )
        marks = marks | head
        count = int(dropped.sum())
        if count:
            previous = np.flatnonzero(dropped) - 1
            codes[previous] = codes[dropped]
            keep = ~dropped
            unit_of_row, starts, stops = unit_of_row[keep], starts[keep], stops[keep]
            codes, levels, W, L, marks = codes[keep], levels[keep], W[keep], L[keep], marks[keep]
            ids_sorted = ids_sorted[keep]
            _warn(dropped_visit_text(count), UserWarning)
        boundaries = np.flatnonzero(np.diff(unit_of_row)) + 1
        heads = np.concatenate([[0], boundaries])
        tails = np.concatenate([boundaries - 1, [unit_of_row.size - 1]])
        index = np.arange(unit_of_row.size) - np.repeat(heads, np.diff(np.r_[heads, starts.size]))
        event_codes = codes[tails].astype(int)
        present = sorted({int(c) for c in event_codes if c != 0})
        if not present:
            raise DataError("the event column holds no event")
        if causes is not None and set(present) - set(causes):
            raise DataError(
                f"event codes {sorted(set(present) - set(causes))} are not named by causes"
            )
        out = cls(
            time=stops[tails],
            event=event_codes,
            baseline=W[heads],
            unit=unit_of_row.astype(int),
            visit_time=starts,
            visit_index=index.astype(int),
            covariates=L,
            treatment=levels,
            decision=marks,
            names=names,
            n_baseline=len(baseline),
            causes=None if causes is None else {int(k): str(v) for k, v in causes.items()},
            backend=backend_of(frame),
            ids=ids_sorted[heads],
            dropped_visits=count,
        )
        return out if resolution is None else out.coarsen(resolution, strict=strict)

    def coarsen(self, resolution: float, *, strict: bool = False) -> ContinuousLongitudinalData:
        r"""The same units with every time mapped to the end of its cell on a grid of width h.

        A time in :math:`(kh - h, kh]` becomes :math:`kh`. The fit then targets the risk of the
        process on that grid, an :math:`O(h)` approximation of the continuous-time risk: within
        a cell censoring is read after an event, and a treatment decided inside a cell acts
        from the cell's end. Target times must lie on the grid. Per unit, in time order:

        1. Visits that map to one grid time collapse into the last of them, which keeps its
           covariates and treatment (the state at the end of the cell); the merged visit is a
           decision visit when any of them was.
        2. Visits in the cell of the unit's event (a death or a cause) are dropped: the event
           comes first at that time. :attr:`dropped_visits` counts them, with a warning.
        3. A visit in the cell of the unit's censoring is kept, then censoring (a last row of
           zero length with code 0).
        4. A unit whose treatment changes between visits inside one cell is counted in
           :attr:`treatment_changes` and warned about, or refused with ``strict=True``.

        Parameters
        ----------
        resolution : float
            The grid width ``h``, positive.
        strict : bool
            Refuse a treatment that changes between visits inside one cell, naming the first
            units, instead of warning.

        Returns
        -------
        ContinuousLongitudinalData
            The coarsened container, with :attr:`resolution` set.

        Raises
        ------
        MethodConfigurationError
            When ``resolution`` is not a positive finite number.
        DataError
            When a unit's follow-up maps to time 0, or with ``strict=True`` when a treatment
            changes inside a cell.
        """
        from dataclasses import replace

        h = float(resolution)
        if not np.isfinite(h) or h <= 0:
            raise MethodConfigurationError("resolution= is a positive finite grid width")
        end = on_grid(self.time, h)
        if np.any(end <= 0):
            raise DataError(
                f"{int(np.sum(end <= 0))} units are followed for less than "
                f"{GRID_TOL:g} of a grid cell; the coarsened follow-up must be positive"
            )
        unit = np.asarray(self.unit)
        mapped = on_grid(self.visit_time, h)
        mapped[np.asarray(self.visit_index) == 0] = 0.0
        # Step 2: a visit in the cell of its unit's event comes after the event.
        late = (np.asarray(self.event)[unit] != 0) & (self.visit_index > 0) & (mapped >= end[unit])
        dropped = int(late.sum())
        keep = ~late
        unit, mapped = unit[keep], mapped[keep]
        treatment, decision = np.asarray(self.treatment)[keep], np.asarray(self.decision)[keep]
        covariates = np.asarray(self.covariates)[keep]
        # Step 1: one group per (unit, grid time), the last visit of each kept.
        starts = np.r_[True, (unit[1:] != unit[:-1]) | (mapped[1:] != mapped[:-1])]
        heads = np.flatnonzero(starts)
        lasts = np.r_[heads[1:] - 1, unit.size - 1]
        merged = np.logical_or.reduceat(decision, heads)
        same_group = ~starts[1:]
        differs = same_group & np.asarray(treatment[1:] != treatment[:-1], dtype=bool)
        changed_units = np.unique(unit[1:][differs])
        if changed_units.size and strict:
            named = ", ".join(repr(v) for v in self.ids[changed_units[:3]].tolist())
            raise DataError(
                f"the treatment changes between visits inside one grid cell of width {h:g} for "
                f"{changed_units.size} units (first: {named}); a finer resolution= keeps them "
                "apart, and strict=False keeps each cell's last visit"
            )
        if changed_units.size:
            _warn(treatment_change_text(int(changed_units.size)), UserWarning)
        if dropped:
            _warn(coarsened_visit_text(dropped), UserWarning)
        unit = unit[lasts]
        first = np.r_[True, unit[1:] != unit[:-1]]
        unit_heads = np.flatnonzero(first)
        index = np.arange(unit.size) - np.repeat(unit_heads, np.diff(np.r_[unit_heads, unit.size]))
        return replace(
            self,
            time=end,
            unit=unit,
            visit_time=mapped[lasts],
            visit_index=index.astype(int),
            covariates=covariates[lasts],
            treatment=treatment[lasts],
            decision=merged,
            dropped_visits=int(self.dropped_visits) + dropped,
            resolution=h,
            treatment_changes=int(self.treatment_changes) + int(changed_units.size),
        )

    def baseline_view(self) -> Any:
        """The one-row-per-unit container of the baseline treatment and covariates.

        Returns
        -------
        ContinuousSurvivalData
            The unit's last stop and event code, :math:`A(0)` as the treatment, and
            :math:`(W, L(0))` as the baseline covariates.  On data with no visit after baseline
            it is the same design, which the baseline engine
            (:class:`~cleverly.survival.ContinuousSurvivalTMLE`) fits.
        """
        from .data import ContinuousSurvivalData

        first = self.first_visit
        return ContinuousSurvivalData(
            np.array(self.time, copy=True),
            np.array(self.event, copy=True),
            np.array(self.treatment[first], copy=True),
            np.column_stack([self.baseline, self.covariates[first]]),
            (
                self.names[2],
                self.names[3],
                self.names[4],
                *self.baseline_names,
                *self.time_varying_names,
            ),
            None if self.causes is None else dict(self.causes),
            self.backend,
        )


def weighted(data: ContinuousLongitudinalData, weight: Any) -> ContinuousLongitudinalData:
    """``data`` with one weight per unit, the private seam the exact-law tests use.

    Parameters
    ----------
    data : ContinuousLongitudinalData
        The container.
    weight : array-like
        ``(n,)`` positive weights.

    Returns
    -------
    ContinuousLongitudinalData
        A copy carrying the weights.
    """
    from dataclasses import replace

    w = np.asarray(weight, dtype=float)
    if w.shape != (data.n,) or not np.all(w > 0):
        raise ValueError("the private weight seam takes one positive weight per unit")
    return replace(data, _weight=w)
