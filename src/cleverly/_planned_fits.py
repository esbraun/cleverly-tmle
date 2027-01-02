"""The learner fits an ``estimate`` call would make, counted before any learner runs.

:meth:`cleverly.IdentifiedEffect.planned_fits` returns a :class:`PlannedFits`: one
:class:`PlannedFitRow` per nuisance role and scope, with the attempted top-level fits and
the candidate fits inside them.  Nothing here fits, clones into a fit, or predicts.

Two units are counted.

- A **fit** is one attempted call of ``fit`` on a role learner or its clone, made by the
  estimator.
- A **candidate fit** is one attempted ``fit`` of a base estimator.  A plain learner's fit
  is one candidate fit.  A :class:`~cleverly.learners.SuperLearner` fit is
  ``C * (V + 1)``: ``C`` library members, each fitted on ``V`` inner training folds and once
  on every row, with ``V`` the inner fold count :func:`~cleverly.learners.make_folds`
  resolves on that fit's training rows (capped by the rarer class of a classification
  target and by the cluster count).  A classification target with more than two classes is
  fitted one-vs-rest, which is the sum over the classes of ``C * (V_k + 1)``, each member
  capping its own ``V_k``.  A pipeline counts its final step, a Super Learner inside a
  library recurses, and any other meta-estimator (a grid search, a stacking or bagging
  ensemble) counts as one candidate fit with a note.

A candidate that cross-validates internally reports its fold count as ``internal_cv`` and
is not multiplied by it: a regularization path or a grid is a different unit, and its size
floats with library versions.

The engine side lives beside each engine's ``fit``, as its ``_planned_fits``, so a change to
fitting code and its count sit in one diff.  This module holds what every engine shares: the
record, the counting of one learner object, and the counting of one cross-fitted role.
"""

from __future__ import annotations

import inspect
import warnings
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ._summary import Summary
    from ._typing import BoolArray, FloatArray, IntArray, Learner
    from .learners._fitting import Task
    from .learners.crossfit import Folds

__all__ = ["PlannedFitRow", "PlannedFits", "SearchWork", "UnpricedFits"]

Bound = Literal["exact", "upper"]

#: A default-library fit size: ``(member, task, training rows, prevalence, screened)``.
SizeKey = tuple[str, str, int, float, bool]

#: A role's design columns by class over its fits: ``(narrowest, widest)`` shapes.
ShapeRange = tuple[tuple[float, float, float, float], tuple[float, float, float, float]]
FoldState = Literal["realized", "outer realized", "one draw"]

#: scikit-learn's default fold count of an estimator whose ``cv`` is ``None``.
SKLEARN_DEFAULT_CV = 5

#: The note a meta-estimator other than a Super Learner adds, by its class name.
META_NOTE = (
    "{name} is counted as one candidate fit per fit; the fits it makes inside "
    "(a search grid, the members of an ensemble) are not counted."
)


@dataclass(frozen=True)
class MemberPrice:
    """The estimated seconds of one default-library member's fits in a row.

    Parameters
    ----------
    point, low, high : float
        Single-machine CPU seconds: the estimate and its range
        (:data:`~cleverly.learners._cost.SPREAD`).
    wall, wall_low : float
        The wall seconds of the same fits run one after another, each on its priced
        threads: at the estimate and at the range's low end.
    """

    point: float = 0.0
    low: float = 0.0
    high: float = 0.0
    wall: float = 0.0
    wall_low: float = 0.0

    def __add__(self, other: MemberPrice) -> MemberPrice:
        return MemberPrice(
            self.point + other.point,
            self.low + other.low,
            self.high + other.high,
            self.wall + other.wall,
            self.wall_low + other.wall_low,
        )

    def times(self, factor: float) -> MemberPrice:
        """This price for ``factor`` copies of the fits."""
        return MemberPrice(
            self.point * factor,
            self.low * factor,
            self.high * factor,
            self.wall * factor,
            self.wall_low * factor,
        )


@dataclass(frozen=True)
class UnpricedFits:
    """Default-library fits of one member and task that the cost model refuses to price.

    Parameters
    ----------
    member : str
        The default-library member.
    task : {"classification", "regression"}
        The fits' task.
    reason : str
        Why they are not priced, as a clause after "not priced"
        (:class:`~cleverly.learners._cost.NotPriced`).
    fits : int
        The candidate fits.
    ceiling : float or None
        The most CPU seconds they can take together, or ``None`` when any of them is
        unbounded.
    """

    member: str
    task: str
    reason: str
    fits: int
    ceiling: float | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        """``(member, task, reason)``, which fits are grouped by."""
        return self.member, self.task, self.reason

    def __add__(self, other: UnpricedFits) -> UnpricedFits:
        ceiling = (
            None if self.ceiling is None or other.ceiling is None else self.ceiling + other.ceiling
        )
        return UnpricedFits(self.member, self.task, self.reason, self.fits + other.fits, ceiling)

    def times(self, factor: int) -> UnpricedFits:
        """These fits ``factor`` times over."""
        ceiling = None if self.ceiling is None else self.ceiling * factor
        return UnpricedFits(self.member, self.task, self.reason, self.fits * factor, ceiling)


def _merge_unpriced(
    into: dict[tuple[str, str, str], UnpricedFits], items: Any, times: int = 1
) -> None:
    for item in items:
        scaled = item.times(times)
        into[item.key] = into[item.key] + scaled if item.key in into else scaled


@dataclass(frozen=True)
class PlannedFitRow:
    """The fits of one nuisance role in one scope.

    Parameters
    ----------
    role : str
        The method field the role reads, such as ``"outcome_learner"``, or an engine role
        that no field names, such as ``"tuner"``.
    scope : str
        What the fit is and how often it repeats, in plain words, such as
        ``"outcome regression, per fold and repeat"``.
    learner : str
        The role's learner, named as a result summary names it.
    fits : int
        The attempted top-level fits.  For an upper row, the most the fit can make.
    candidate_fits : int
        The attempted fits of base estimators inside those fits.
    bound : {"exact", "upper"}
        ``"exact"`` when the counts are the ones the fit makes, assuming no fit raises;
        ``"upper"`` when they are the most it can make.
    why : str or None
        For an upper row, what can make the realized count smaller.
    min_fits : int or None
        For an upper row, the fewest top-level fits the fit makes when no replicate is
        dropped.  ``None`` for an exact row.
    by_candidate : tuple of tuple
        ``(name, candidate_fits)`` per base estimator, in first-seen order.
    core_seconds : tuple of float or None
        ``(point, low, high)`` CPU seconds of priced default candidates, or ``None`` when
        none has a price. The point and low estimates use the planned threads up to the
        model's limit for each learner. The high estimate uses one thread.
    unpriced_fits : int
        Default-library candidate fits the estimate leaves out: a member or task with no
        cost model, a candidate added to the default library (the density-ratio route's), or
        a role whose design width the engine does not report.
    extrapolated : bool
        Whether a priced fit is beyond the calibrated rows or width.
    priced_fits : int
        The default-library candidate fits :attr:`core_seconds` prices.
    member_prices : tuple of tuple
        ``(member, MemberPrice)``: the row's price by default-library member, largest point
        first.
    beyond_threads : bool
        Whether a priced fit uses more threads than the cost model covers.
    shape_unknown : bool
        Whether a priced fit's design columns were given without their classes, so it is
        priced with every column dense.
    unpriced_members : tuple of UnpricedFits
        The default-library fits among :attr:`unpriced_fits` that the cost model refuses,
        by member, task and reason.
    """

    role: str
    scope: str
    learner: str
    fits: int
    candidate_fits: int
    bound: Bound = "exact"
    why: str | None = None
    min_fits: int | None = None
    by_candidate: tuple[tuple[str, int], ...] = ()
    core_seconds: tuple[float, float, float] | None = None
    unpriced_fits: int = 0
    extrapolated: bool = False
    priced_fits: int = 0
    member_prices: tuple[tuple[str, MemberPrice], ...] = ()
    beyond_threads: bool = False
    shape_unknown: bool = False
    unpriced_members: tuple[UnpricedFits, ...] = ()

    def __repr__(self) -> str:
        from ._summary import short_repr

        return short_repr(
            "PlannedFitRow",
            (
                ("", self.role),
                ("fits", self.fits if self.bound == "exact" else f"at most {self.fits}"),
                ("candidate fits", self.candidate_fits),
            ),
        )


@dataclass(frozen=True)
class SerialWork:
    """Priced work of a method's own that runs on one core, outside any learner fit.

    A serial search inside the method, such as a greedy candidate selection whose steps each
    wait on the last, takes its CPU time as wall time whatever cores the fit has.  The method's
    ``_planned_fits`` prices it; :mod:`cleverly._cost_check` adds it to the best-case wall time
    undivided.

    Parameters
    ----------
    name : str
        What the work is, in plain words, such as ``"the greedy candidate selection"``.
    core_seconds : tuple of float
        ``(point, low, high)`` single-thread CPU seconds.
    why : str
        One sentence on what the price counts.
    speedup : float, default=1.0
        How many times faster than one core the work runs on the fit's settings, such as
        ``n_jobs`` workers that share part of it.  ``1.0`` for work that runs in turn.
    options : str, default=""
        One sentence on the settings that shorten the work, stated with its price; empty
        when none does.
    """

    name: str
    core_seconds: tuple[float, float, float]
    why: str
    speedup: float = 1.0
    options: str = ""

    @property
    def wall_seconds(self) -> tuple[float, float, float]:
        """``(point, low, high)`` wall seconds on the fit's settings: :attr:`core_seconds`
        over :attr:`speedup`."""
        speed = max(1.0, float(self.speedup))
        return (
            self.core_seconds[0] / speed,
            self.core_seconds[1] / speed,
            self.core_seconds[2] / speed,
        )


@dataclass(frozen=True)
class SearchWork:
    """The work of a candidate search that fits no learner, counted before it runs.

    A collaborative selection scores candidate pairs of mechanisms with its own targeting
    solves and Newton fits, which no learner row counts.  ``pairs`` is exact; the solves and
    the mechanism fits are ranges, because a restart rescores a step and fitted mechanisms
    are shared by searches that reach the same term set.

    Parameters
    ----------
    name : str
        The search, in plain words.
    pairs : int
        The distinct candidate pairs the search targets, summed over its paths.  Exact.
    solves : tuple of int
        ``(fewest, most)`` targeting solves.
    mechanism_fits : tuple of tuple
        ``(mechanism, fewest, most)`` Newton fits of each mechanism, outer folds included.
    """

    name: str
    pairs: int
    solves: tuple[int, int]
    mechanism_fits: tuple[tuple[str, int, int], ...] = ()

    def __add__(self, other: SearchWork) -> SearchWork:
        fits = {name: (low, high) for name, low, high in self.mechanism_fits}
        for name, low, high in other.mechanism_fits:
            old = fits.get(name, (0, 0))
            fits[name] = (old[0] + low, old[1] + high)
        return SearchWork(
            self.name,
            self.pairs + other.pairs,
            (self.solves[0] + other.solves[0], self.solves[1] + other.solves[1]),
            tuple((name, low, high) for name, (low, high) in fits.items()),
        )


@dataclass(frozen=True)
class PlannedFits:
    """The learner fits an ``estimate`` call would make, counted before any learner runs.

    :meth:`cleverly.IdentifiedEffect.planned_fits` returns one.  It holds names and counts,
    no learner objects.

    Parameters
    ----------
    rows : tuple of PlannedFitRow
        One row per nuisance role and scope.
    candidates : tuple of tuple
        ``(name, candidate_fits, internal_cv)`` per base estimator, across rows.
        ``internal_cv`` is the fold count of a candidate that cross-validates internally,
        read from its final step with ``cv=None`` read as scikit-learn's 5, else ``None``.
    multipliers : tuple of tuple
        ``(name, value)`` per factor the counts multiply by, such as outer folds, repeats
        and bootstrap replicates.
    searches : tuple of tuple
        ``(name, maximum, stops_early, learner_fits)`` per candidate search a method runs.
        Empty for a method that searches nothing.
    search_work : tuple
        The pairs, targeting solves and mechanism fits of each search that fits no learner,
        such as the selection of :class:`~cleverly.longitudinal.SurvivalCTMLE`, one record per
        search with ``name``, ``pairs``, ``solves`` as ``(low, high)`` and ``mechanism_fits``
        as ``(mechanism, low, high)`` per mechanism.  Empty for most methods.
    folds : {"realized", "outer realized", "one draw"}
        ``"realized"`` when an integer ``random_state`` fixes every draw the counts read,
        so they are the folds ``estimate`` uses.  ``"outer realized"`` when a split plan
        fixes the outer folds and the seeds below them are drawn fresh.  ``"one draw"``
        when the folds are drawn fresh on every fit, so fold-dependent counts describe one
        draw.
    unpreviewed : tuple of str
        The checks ``estimate`` still runs after the point where the count stops, by
        qualified function name, such as ``"fit_tuner"`` or ``"Piece.__post_init__"``: the
        fit of a tuned cap whose boundary is a learner, and each check that can refuse the
        tuned values.  Empty for most calls.
    notes : tuple of str
        Plain sentences about what the counts include and leave out.
    backend : str or None
        The dataframe backend of the study counted, which :meth:`to_frame` returns by
        default; ``None`` for pandas when installed.
    threads : tuple of tuple
        ``(member, threads)``: the native threads each priced default-library member's fits
        were priced on.
    serial_work : tuple of SerialWork
        Priced work of the method's own that runs on one core, such as a serial search.
        Empty for most methods.
    walk : tuple of WalkRow
        One row per regime and history node of a continuous-time targeting walk, with the
        rows and grid times it crosses and its priced CPU seconds
        (:class:`cleverly.survival._walk_cost.WalkRow`); empty for other methods.
    peak_bytes : int or None
        The predicted peak of the method's memory-guarded stage, in bytes above the arrays
        already held, where the method guards one before any learner runs; ``None``
        elsewhere. Adaptive TMLE reports its working-model selection here, and checks the
        working units at their selected widths again after the learners; the continuous-time
        longitudinal engine reports its memory guard's predicted peak of the fit.

    Attributes
    ----------
    total_fits : int
    total_candidate_fits : int
    exact : bool
    min_fits : int
    default_core_hours : tuple of float or None
    priced_fits : int
    unpriced_fits : int
    unpriced_members : tuple of UnpricedFits
    total_suppressed : bool
    extrapolated : bool
    beyond_threads : bool
    shape_unknown : bool
    member_hours : tuple of tuple
    member_core_hours : tuple of tuple
    serial_core_hours : tuple of float or None
    serial_wall_hours : tuple of float or None

    See Also
    --------
    cleverly.IdentifiedEffect.planned_fits : What returns this record.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import ATE, CausalStudy, PointTreatment
    >>> from cleverly.datasets import make_linear_ate
    >>> frame, _ = make_linear_ate(n=200, seed=1)
    >>> study = CausalStudy(
    ...     frame,
    ...     design=PointTreatment(
    ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
    ...     ),
    ... )
    >>> plan = study.planned_fits(
    ...     ATE(),
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(),
    ...     n_folds=5,
    ...     random_state=0,
    ...     q_bounds=(-20.0, 20.0),
    ... )
    >>> plan.total_fits, plan.exact
    (10, True)
    """

    rows: tuple[PlannedFitRow, ...]
    candidates: tuple[tuple[str, int, int | None], ...] = ()
    multipliers: tuple[tuple[str, int], ...] = ()
    searches: tuple[tuple[str, int, bool, int], ...] = ()
    search_work: tuple[SearchWork, ...] = ()
    folds: FoldState = "realized"
    unpreviewed: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    backend: str | None = None
    threads: tuple[tuple[str, int], ...] = ()
    serial_work: tuple[SerialWork, ...] = ()
    walk: tuple[Any, ...] = ()
    peak_bytes: int | None = None

    @property
    def total_fits(self) -> int:
        """The attempted top-level fits over every row, an upper bound when not :attr:`exact`."""
        return sum(row.fits for row in self.rows)

    @property
    def total_candidate_fits(self) -> int:
        """The attempted base-estimator fits over every row."""
        return sum(row.candidate_fits for row in self.rows)

    @property
    def exact(self) -> bool:
        """Whether every row is exact, so the totals are the fits ``estimate`` makes."""
        return all(row.bound == "exact" for row in self.rows)

    @property
    def min_fits(self) -> int:
        """The fewest top-level fits: an exact row's count plus an upper row's minimum."""
        return sum(row.fits if row.min_fits is None else row.min_fits for row in self.rows)

    @property
    def default_core_hours(self) -> tuple[float, float, float] | None:
        """``(point, low, high)`` CPU hours for priced default candidates only.

        The sum of the rows' :attr:`PlannedFitRow.core_seconds`, or ``None`` when no row is
        priced.  The default learner library's own candidates only: a learner you pass is left
        out, unless it is a ``SuperLearner`` on the default library. The warning uses each learner's
        estimated wall time and how many fits can run at once.
        """
        costs = [row.core_seconds for row in self.rows if row.core_seconds is not None]
        if not costs:
            return None
        return (
            sum(item[0] for item in costs) / 3600.0,
            sum(item[1] for item in costs) / 3600.0,
            sum(item[2] for item in costs) / 3600.0,
        )

    @property
    def serial_core_hours(self) -> tuple[float, float, float] | None:
        """``(point, low, high)`` CPU hours of :attr:`serial_work`, or ``None`` when empty.

        The work runs on one core, so these hours are also its wall time.
        """
        if not self.serial_work:
            return None
        return (
            sum(item.core_seconds[0] for item in self.serial_work) / 3600.0,
            sum(item.core_seconds[1] for item in self.serial_work) / 3600.0,
            sum(item.core_seconds[2] for item in self.serial_work) / 3600.0,
        )

    @property
    def serial_wall_hours(self) -> tuple[float, float, float] | None:
        """``(point, low, high)`` wall hours of :attr:`serial_work` on the fit's settings, or
        ``None`` when empty: each piece's CPU hours over its
        :attr:`~SerialWork.speedup`, which is 1 for work that runs in turn."""
        if not self.serial_work:
            return None
        return (
            sum(item.wall_seconds[0] for item in self.serial_work) / 3600.0,
            sum(item.wall_seconds[1] for item in self.serial_work) / 3600.0,
            sum(item.wall_seconds[2] for item in self.serial_work) / 3600.0,
        )

    def walk_frame(self, backend: str | None = None) -> Any:
        """Return one row per regime and history node of a continuous-time targeting walk.

        Parameters
        ----------
        backend : {"pandas", "polars", "pyarrow"} or None, default=None
            Dataframe backend to return. ``None`` uses the study's backend.

        Returns
        -------
        dataframe
            Columns ``regime``, ``node``, ``rows`` (the node's at-risk rows the walk
            crosses), ``times`` (the grid times), ``cells`` (rows times grid times),
            ``kept_share`` (the share of the node's blocks the memory budget keeps) and
            ``core_seconds``, ``core_seconds_low`` and ``core_seconds_high``.  Empty for a
            method with no such walk.
        """
        from .utils.frames import frame_from_dict

        names = ("core_seconds", "core_seconds_low", "core_seconds_high")
        return frame_from_dict(
            {
                "regime": [row.regime for row in self.walk],
                "node": [row.node for row in self.walk],
                "rows": [row.rows for row in self.walk],
                "times": [row.times for row in self.walk],
                "cells": [row.cells for row in self.walk],
                "kept_share": [row.kept_share for row in self.walk],
                **{
                    name: [row.core_seconds[i] for row in self.walk] for i, name in enumerate(names)
                },
            },
            backend=backend if backend is not None else self.backend,
        )

    @property
    def unpriced_fits(self) -> int:
        """Default-library candidate fits that :attr:`default_core_hours` leaves out."""
        return sum(row.unpriced_fits for row in self.rows)

    @property
    def unpriced_members(self) -> tuple[UnpricedFits, ...]:
        """The default-library fits the cost model refuses, by member, task and reason."""
        total: dict[tuple[str, str, str], UnpricedFits] = {}
        for row in self.rows:
            _merge_unpriced(total, row.unpriced_members)
        return tuple(total.values())

    @property
    def total_suppressed(self) -> bool:
        """Whether no total is stated because gradient boosting is unpriced.

        :attr:`default_core_hours` then holds the other members' share alone.
        """
        return any(item.member == "hist_gradient_boosting" for item in self.unpriced_members)

    @property
    def priced_fits(self) -> int:
        """The default-library candidate fits :attr:`default_core_hours` prices."""
        return sum(row.priced_fits for row in self.rows)

    @property
    def extrapolated(self) -> bool:
        """Whether a priced fit is beyond the rows or width the cost model was checked at."""
        return any(row.extrapolated for row in self.rows)

    @property
    def beyond_threads(self) -> bool:
        """Whether a priced fit uses more threads than the cost model covers."""
        return any(row.beyond_threads for row in self.rows)

    @property
    def shape_unknown(self) -> bool:
        """Whether a priced fit was priced with its design columns' classes unknown."""
        return any(row.shape_unknown for row in self.rows)

    @property
    def member_hours(self) -> tuple[tuple[str, MemberPrice], ...]:
        """``(member, MemberPrice)`` in hours over every row, largest point first."""
        total: dict[str, MemberPrice] = {}
        for row in self.rows:
            for member, price in row.member_prices:
                total[member] = total.get(member, MemberPrice()) + price.times(1 / 3600.0)
        return tuple(sorted(total.items(), key=lambda item: -item[1].point))

    @property
    def member_core_hours(self) -> tuple[tuple[str, float], ...]:
        """``(member, hours)``: the point of :attr:`default_core_hours` by member, largest first."""
        return tuple((member, price.point) for member, price in self.member_hours)

    def summary(self, *, detail: Literal["short", "full"] = "short") -> Summary:
        """Return the printed table of the planned fits.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds the multipliers, the notes and any check left to the fit.

        Returns
        -------
        Summary
            A ``str`` whose text is the printed table; a notebook renders it as HTML.
        """
        from ._summary._setup import planned_fits_summary

        return planned_fits_summary(self, detail)

    def to_frame(self, backend: str | None = None) -> Any:
        """Return one row per nuisance role and scope.

        Parameters
        ----------
        backend : {"pandas", "polars", "pyarrow"} or None, default=None
            Dataframe backend to return. ``None`` uses the study's backend
            (:attr:`backend`), else pandas when installed, then the first available backend.

        Returns
        -------
        dataframe
            Columns ``role``, ``scope``, ``learner``, ``fits``, ``candidate_fits``,
            ``bound``, ``min_fits``, ``why``, and ``core_seconds``, ``core_seconds_low`` and
            ``core_seconds_high``: the row's priced default-library CPU seconds
            (:attr:`PlannedFitRow.core_seconds`), missing where nothing is priced.
        """
        from .utils.frames import frame_from_dict

        return frame_from_dict(
            {
                "role": [row.role for row in self.rows],
                "scope": [row.scope for row in self.rows],
                "learner": [row.learner for row in self.rows],
                "fits": [row.fits for row in self.rows],
                "candidate_fits": [row.candidate_fits for row in self.rows],
                "bound": [row.bound for row in self.rows],
                "min_fits": [row.min_fits for row in self.rows],
                "why": [row.why for row in self.rows],
                **{
                    name: [
                        None if row.core_seconds is None else row.core_seconds[i]
                        for row in self.rows
                    ]
                    for i, name in enumerate(
                        ("core_seconds", "core_seconds_low", "core_seconds_high")
                    )
                },
            },
            backend=backend if backend is not None else self.backend,
        )

    def __repr__(self) -> str:
        from ._summary import short_repr

        fits = self.total_fits
        return short_repr(
            "PlannedFits",
            (
                ("fits", fits if self.exact else f"at most {fits}"),
                ("candidate fits", self.total_candidate_fits),
                ("", "exact" if self.exact else "upper bound"),
                *((work.name + " pairs", work.pairs) for work in self.search_work),
            ),
        )

    def _repr_html_(self) -> str:
        return self.summary().as_html()


# ----------------------------------------------------------------- counting one learner


@dataclass
class Count:
    """The fits and candidate fits of one role, accumulated as it is counted.

    Parameters
    ----------
    fits : int
        Attempted top-level fits.
    candidates : Counter
        Candidate fits per base-estimator name.
    internal_cv : dict
        The internal fold count of each candidate name, or ``None``.
    notes : set of str
        Sentences the record carries.
    upper : list of str
        Why a count is an upper bound; empty for an exact count.
    sizes : Counter
        Default-library candidate fits by ``(member, task, training rows, prevalence,
        screened)``, which :meth:`PlanBuilder.build` prices at the role's design shape.
    unpriced : int
        Default-library candidate fits left out of the price.
    extrapolated : bool
        Whether an already-priced fit was beyond the calibrated sizes.
    priced_fits : int
        Default-library candidate fits already priced.
    member_prices : dict
        Already-priced seconds by default-library member, carried by a row absorbed from
        another preview.
    beyond_threads : bool
        Whether a fit already priced uses more threads than the cost model covers.
    shape_unknown : bool
        Whether an already-priced fit was priced without its columns' classes.
    refused : dict
        Already-refused default-library fits by ``(member, task, reason)``, carried by a row
        absorbed from another preview.
    """

    fits: int = 0
    candidates: Counter[str] = field(default_factory=Counter)
    internal_cv: dict[str, int | None] = field(default_factory=dict)
    notes: set[str] = field(default_factory=set)
    upper: list[str] = field(default_factory=list)
    sizes: Counter[SizeKey] = field(default_factory=Counter)
    unpriced: int = 0
    extrapolated: bool = False
    priced_fits: int = 0
    member_prices: dict[str, MemberPrice] = field(default_factory=dict)
    beyond_threads: bool = False
    shape_unknown: bool = False
    refused: dict[tuple[str, str, str], UnpricedFits] = field(default_factory=dict)

    def add(self, other: Count, times: int = 1) -> None:
        """Add ``times`` copies of ``other``'s counts to this one.

        Parameters
        ----------
        other : Count
            The counts to add.
        times : int
            How many copies.
        """
        self.fits += other.fits * times
        for name, value in other.candidates.items():
            self.candidates[name] += value * times
        for name, folds in other.internal_cv.items():
            self.internal_cv.setdefault(name, folds)
        self.notes |= other.notes
        for reason in other.upper:
            if reason not in self.upper:
                self.upper.append(reason)
        # Fits multiply; rows never add, because a fit's cost is not linear in its rows.
        for key, value in other.sizes.items():
            self.sizes[key] += value * times
        self.unpriced += other.unpriced * times
        _merge_unpriced(self.refused, other.refused.values(), times)
        self.extrapolated = self.extrapolated or other.extrapolated
        self.beyond_threads = self.beyond_threads or other.beyond_threads
        self.shape_unknown = self.shape_unknown or other.shape_unknown
        for member, price in other.member_prices.items():
            self.member_prices[member] = self.member_prices.get(
                member, MemberPrice()
            ) + price.times(times)
        self.priced_fits += other.priced_fits * times

    def scaled(self, times: int) -> Count:
        """A copy with every count multiplied by ``times``.

        Parameters
        ----------
        times : int
            The factor.

        Returns
        -------
        Count
            The copy.
        """
        out = Count()
        out.add(self, times)
        return out

    @property
    def candidate_fits(self) -> int:
        """Every candidate fit."""
        return int(sum(self.candidates.values()))


def _final_step(learner: Learner) -> Learner:
    """The estimator that a pipeline's fit ends in, through nested pipelines.

    The ratio route's unit-grouped lasso (:class:`~cleverly.learners.library.UnitGroupedLogisticCV`)
    is read through to the lasso it fits, so its internal folds are the lasso's own.
    """
    from sklearn.pipeline import Pipeline

    from .learners.library import UnitGroupedLogisticCV

    while isinstance(learner, (Pipeline, UnitGroupedLogisticCV)):
        learner = learner.steps[-1][1] if isinstance(learner, Pipeline) else learner.lasso
    return learner


_TAKES_CV: dict[type, bool] = {}
# A fit's automatic preview must not populate the public planner's cache.
_preview_cv: ContextVar[dict[type, bool] | None] = ContextVar("preview_cv", default=None)


def _takes_cv(kind: type) -> bool:
    """Whether an estimator class has a ``cv`` parameter (read once per class: a long panel's
    plan step reads it thousands of times, and ``get_params`` dominated it)."""
    cache = _preview_cv.get()
    if cache is None:
        cache = _TAKES_CV
    known = cache.get(kind)
    if known is not None:
        return known
    names = getattr(kind, "_get_param_names", None)
    try:
        takes = names is not None and "cv" in names()
    except (AttributeError, TypeError, RuntimeError):  # pragma: no cover - not an estimator
        takes = False
    cache[kind] = takes
    return takes


def internal_cv(learner: Learner) -> int | None:
    """The internal fold count of a candidate's final step, or ``None`` if it has none.

    Parameters
    ----------
    learner : Learner
        A candidate.

    Returns
    -------
    int or None
        ``cv`` as an integer, ``None`` read as scikit-learn's 5, a splitter's ``n_splits``,
        or ``None`` for an estimator with no ``cv`` parameter or an iterable of splits.
    """
    final = _final_step(learner)
    if not _takes_cv(type(final)):
        return None
    cv = getattr(final, "cv", None)
    if cv is None:
        return SKLEARN_DEFAULT_CV
    if isinstance(cv, (int, np.integer)):
        return int(cv)
    splits = getattr(cv, "n_splits", None)
    return int(splits) if isinstance(splits, (int, np.integer)) else None


def _is_meta(learner: Learner) -> bool:
    """Whether a candidate wraps other estimators that it fits inside its own fit."""
    from sklearn.base import MetaEstimatorMixin

    return isinstance(learner, MetaEstimatorMixin) or any(
        hasattr(learner, name) for name in ("estimator", "estimators", "base_estimator")
    )


def needs_target(learner: Learner) -> bool:
    """Whether counting ``learner`` reads its training target, which only a Super Learner does.

    Parameters
    ----------
    learner : Learner
        A role learner.

    Returns
    -------
    bool
        ``True`` when the final step is a :class:`~cleverly.learners.SuperLearner`.
    """
    from .learners.super_learner import SuperLearner

    return isinstance(_final_step(learner), SuperLearner)


def inner_fold_count(
    n_folds: int, n: int, stratify: FloatArray | None, cluster: IntArray | None
) -> int:
    """The fold count :func:`~cleverly.learners.make_folds` resolves, without its warnings.

    Parameters
    ----------
    n_folds : int
        Folds requested.
    n : int
        Rows to split.
    stratify : ndarray or None
        The labels a stratified split balances.
    cluster : ndarray or None
        Cluster codes.

    Returns
    -------
    int
        ``min(n_folds, n or the rarer class count, the cluster count)``, at least 2.  A
        smaller cap makes the split raise, which the record notes rather than counts.
    """
    cap = n
    if stratify is not None:
        cap = int(np.unique(np.asarray(stratify), return_counts=True)[1].min())
    resolved = int(min(n_folds, cap))
    if cluster is not None:
        resolved = min(resolved, int(np.unique(cluster).size))
    return max(resolved, 2)


def count_learner(
    learner: Learner,
    target: FloatArray | None,
    *,
    groups: IntArray | None = None,
    seed_fixed: bool = True,
    nominal: bool = False,
    attempts: int = 1,
    screened: bool = False,
) -> Count:
    """The candidate fits of one fit of ``learner`` on a training target.

    Parameters
    ----------
    learner : Learner
        The learner as the estimator fits it: resolved and seeded.
    target : ndarray or None
        The training target, as the fit passes it.  Read only by a Super Learner; ``None``
        is allowed for any other learner.
    groups : ndarray or None
        The cluster codes the fit routes to the learner, or ``None``.
    seed_fixed : bool
        Whether the seed a nested Super Learner draws its inner folds from is the one the
        fit will use.  Without it a nested ensemble is counted at its nominal fold count
        and the count is an upper bound.
    nominal : bool
        Count every Super Learner at its declared ``n_folds``, with no cap and no
        realized draw: the upper bound of a fit on data not yet drawn, such as a bootstrap
        replicate.
    attempts : int
        Attempted fits of this one learner, 2 for a fit retried without weights.
    screened : bool
        Whether a covariate screen selects the learner's columns per training set, so its
        default-library fits are priced at the costliest design the screen can keep.  A
        pipeline whose earlier step selects columns counts as screened without it.

    Returns
    -------
    Count
        One fit and its candidate fits, times ``attempts``.
    """
    count = Count(fits=1)
    y = None if target is None else np.asarray(target, dtype=float).reshape(-1)
    _count_into(
        count,
        learner,
        y,
        groups,
        None,
        seed_fixed,
        nominal,
        name=None,
        seed=None,
        screened=screened,
    )
    return count.scaled(attempts) if attempts != 1 else count


def _count_into(
    count: Count,
    learner: Learner,
    y: FloatArray | None,
    groups: IntArray | None,
    prefix: str | None,
    seed_fixed: bool,
    nominal: bool,
    *,
    name: str | None,
    seed: Any,
    screened: bool = False,
) -> None:
    from .learners.super_learner import SuperLearner

    final = _final_step(learner)
    if isinstance(final, SuperLearner):
        _count_super_learner(
            count,
            final,
            y,
            groups,
            prefix,
            seed_fixed,
            nominal,
            seed=seed,
            screened=screened or _selects_columns(learner),
        )
        return
    label = name or type(final).__name__
    if prefix:
        label = f"{prefix}/{label}"
    count.candidates[label] += 1
    count.internal_cv.setdefault(label, internal_cv(final))
    if _is_meta(final):
        count.notes.add(META_NOTE.format(name=type(final).__name__))


def _count_super_learner(
    count: Count,
    ensemble: Any,
    y: FloatArray | None,
    groups: IntArray | None,
    prefix: str | None,
    seed_fixed: bool,
    nominal: bool,
    *,
    seed: Any,
    screened: bool = False,
) -> None:
    """One :meth:`SuperLearner.fit`, as ``super_learner.py`` runs it."""
    from .learners._fitting import infer_task
    from .learners.crossfit import make_folds
    from .learners.library import _resolve_library

    if y is None:  # pragma: no cover - callers pass the target of a Super Learner
        raise ValueError("a Super Learner's count reads its training target")
    own_seed = ensemble.random_state if ensemble.random_state is not None else seed
    task: Task = ensemble.task or infer_task(y)
    levels = np.unique(y)
    if task == "classification" and levels.size > 2:
        # ``_fit_one_vs_rest``: one binary ensemble per class, each capping its own folds.
        for level in levels:
            _count_super_learner(
                count,
                _with_task(ensemble, "classification"),
                (y == level).astype(float),
                groups,
                prefix,
                seed_fixed,
                nominal,
                seed=own_seed,
                screened=screened,
            )
        return
    library = _resolve_library(ensemble.library, task, random_state=ensemble.random_state)
    stratify = y if task == "classification" else None
    n_inner = (
        int(ensemble.n_folds)
        if nominal
        else inner_fold_count(int(ensemble.n_folds), y.size, stratify, groups)
    )
    nested = [entry for entry in library if needs_target(entry[1])]
    folds: Folds | None = None
    nested_nominal = nominal
    if nested and not nominal:
        if seed_fixed and isinstance(own_seed, (int, np.integer)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                folds = make_folds(
                    y.size,
                    int(ensemble.n_folds),
                    stratify=stratify,
                    cluster=groups,
                    random_state=int(own_seed),
                )
        else:
            nested_nominal = True
            count.upper.append(
                "a Super Learner inside a library draws its inner folds from a seed that is "
                "drawn afresh on every fit, so it is counted at its declared fold count"
            )
    default = bool(ensemble._follows_threads())
    for entry_name, estimator in library:
        if not needs_target(estimator):
            label = entry_name if not prefix else f"{prefix}/{entry_name}"
            count.candidates[label] += n_inner + 1
            if default:
                _size_into(
                    count,
                    entry_name,
                    task,
                    y.size,
                    n_inner,
                    prevalence=_prevalence(y),
                    screened=screened or _selects_columns(estimator),
                )
            if label not in count.internal_cv:
                count.internal_cv[label] = internal_cv(estimator)
            if _is_meta(_final_step(estimator)):
                count.notes.add(META_NOTE.format(name=type(_final_step(estimator)).__name__))
            continue
        inner_prefix = entry_name if not prefix else f"{prefix}/{entry_name}"
        if folds is not None:
            for train, _ in folds:
                _count_into(
                    count,
                    estimator,
                    y[train],
                    None,
                    inner_prefix,
                    seed_fixed,
                    False,
                    name=None,
                    seed=own_seed,
                    screened=screened,
                )
        else:
            for _ in range(n_inner):
                _count_into(
                    count,
                    estimator,
                    y,
                    None,
                    inner_prefix,
                    seed_fixed,
                    nested_nominal,
                    name=None,
                    seed=own_seed,
                    screened=screened,
                )
        # The refit on every row of the ensemble's training set.
        _count_into(
            count,
            estimator,
            y,
            None,
            inner_prefix,
            seed_fixed,
            nested_nominal,
            name=None,
            seed=own_seed,
            screened=screened,
        )


def _selects_columns(learner: Learner) -> bool:
    """Whether a pipeline step before the final one selects columns (a screen)."""
    from sklearn.feature_selection import SelectorMixin
    from sklearn.pipeline import Pipeline

    while isinstance(learner, Pipeline):
        if any(isinstance(step, SelectorMixin) for _, step in learner.steps[:-1]):
            return True
        learner = learner.steps[-1][1]
    return False


def _prevalence(y: FloatArray) -> float:
    """The share of ones in a binary target, to 0.0001; 0.5 for any other target.

    The lasso classifier's priced domain reads the rarer class's share, so a rare target
    keeps four decimals.
    """
    values = np.unique(y)
    if values.size == 0 or not np.isin(values, (0.0, 1.0)).all():
        return 0.5
    return round(float(np.mean(y)), 4)


def _size_into(
    count: Count,
    member: str,
    task: Task,
    rows: int,
    n_inner: int,
    *,
    prevalence: float = 0.5,
    screened: bool = False,
) -> None:
    """Record one default-library member's ``n_inner + 1`` fits by their training rows.

    Each inner fit trains on about ``(V - 1) / V`` of the ensemble's rows, and the refit on
    all of them.  A candidate the default library does not hold (the density-ratio route adds
    some) is counted as unpriced.
    """
    from .learners._cost import DEFAULT_MEMBERS

    if member not in DEFAULT_MEMBERS:
        count.unpriced += n_inner + 1
        return
    inner_rows = max(1, round(rows * (n_inner - 1) / n_inner))
    count.sizes[(member, task, inner_rows, prevalence, screened)] += n_inner
    count.sizes[(member, task, int(rows), prevalence, screened)] += 1


@dataclass
class Priced:
    """What :func:`_price` returns for one role's fit sizes."""

    members: dict[str, MemberPrice] = field(default_factory=dict)
    unpriced: int = 0
    refused: dict[tuple[str, str, str], UnpricedFits] = field(default_factory=dict)
    beyond: bool = False
    beyond_threads: bool = False


def _price(
    sizes: Counter[SizeKey],
    shapes: ShapeRange,
    threads: dict[str, int],
    *,
    shape_unknown: bool = False,
) -> Priced:
    """Price fit sizes over a role's design shapes.

    The point prices each fit at the mean of the narrowest and widest shape, on the member's
    priced threads.  The low end prices it at the narrowest shape divided by
    :data:`~cleverly.learners._cost.SPREAD`, the high end at the widest times it on one
    thread.  With the shape unknown (a width with no column classes), the point and high end
    read every column as dense and the low end every column as binary.  A fit the cost model
    refuses at the widest shape (:class:`~cleverly.learners._cost.NotPriced`) is counted
    unpriced, by member, task and reason.
    """
    from .learners._cost import (
        CALIBRATED_MIN_ROWS,
        CALIBRATED_WIDTH,
        SPREAD,
        NotPriced,
        fit_seconds,
    )

    narrow, wide = shapes
    if shape_unknown:
        narrow_width, wide_width = sum(narrow), sum(wide)
        middle: tuple[float, float, float, float] = (
            0.0,
            0.0,
            0.0,
            (narrow_width + wide_width) / 2.0,
        )
        narrow = (narrow_width, 0.0, 0.0, 0.0)
        wide = (0.0, 0.0, 0.0, wide_width)
    else:
        middle = cast(
            "tuple[float, float, float, float]",
            tuple((a + b) / 2.0 for a, b in zip(narrow, wide, strict=True)),
        )
    out = Priced()
    for (member, task, rows, prevalence, screened), fits in sizes.items():
        k = threads.get(member, 1)
        most = fit_seconds(
            member, task, rows, wide, threads=1, prevalence=prevalence, screened=screened
        )
        mid = fit_seconds(
            member, task, rows, middle, threads=k, prevalence=prevalence, screened=screened
        )
        least = fit_seconds(
            member, task, rows, narrow, threads=k, prevalence=prevalence, screened=screened
        )
        if (
            isinstance(most, NotPriced)
            or isinstance(mid, NotPriced)
            or isinstance(least, NotPriced)
        ):
            refused = next(item for item in (most, mid, least) if isinstance(item, NotPriced))
            out.unpriced += fits
            _merge_unpriced(
                out.refused,
                (UnpricedFits(member, task, refused.reason, 1, refused.ceiling),),
                fits,
            )
            continue
        price = MemberPrice(
            point=mid[0],
            low=least[0] / SPREAD,
            high=most[0] * SPREAD,
            wall=mid[1],
            wall_low=least[1] / SPREAD,
        ).times(fits)
        out.members[member] = out.members.get(member, MemberPrice()) + price
        out.beyond_threads = out.beyond_threads or mid[2]
        out.beyond = out.beyond or rows < CALIBRATED_MIN_ROWS or sum(wide) > CALIBRATED_WIDTH
    return out


def width_range(width: tuple[int, int]) -> ShapeRange:
    """A ``(narrowest, widest)`` width as shapes whose classes are unknown.

    :meth:`PlanBuilder.build` reads such a range as every column dense (the point and high
    end) or binary (the low end).
    """
    return (0.0, 0.0, 0.0, float(width[0])), (0.0, 0.0, 0.0, float(width[1]))


def point_shapes(data: Any) -> ShapeRange:
    """``(narrowest, widest)`` design shapes of a point-treatment fit's learners.

    The treatment model reads the mechanism covariates; the outcome model reads every
    covariate, the treatment columns and, for mediation, the mediators.  Columns are
    classed by :func:`~cleverly.learners._cost.column_class`.

    Parameters
    ----------
    data : CausalData
        The prepared data.

    Returns
    -------
    ShapeRange
        The shapes :meth:`PlanBuilder.build` prices every role at.
    """
    from .learners._cost import add_shapes, column_class

    covariates = np.asarray(data.covariates)
    classes = [column_class(covariates[:, j]) for j in range(covariates.shape[1])]

    def shape_of(kinds: list[int]) -> tuple[float, float, float, float]:
        return (
            float(kinds.count(0)),
            float(kinds.count(1)),
            float(kinds.count(2)),
            float(kinds.count(3)),
        )

    blocks = [shape_of(classes)]
    treatment = np.asarray(data.treatment)
    columns = treatment[:, None] if treatment.ndim < 2 else treatment
    blocks.append(shape_of([column_class(columns[:, j]) for j in range(columns.shape[1])]))
    mediators = getattr(data, "mediators", None)
    if mediators is not None and np.ndim(mediators) == 2:
        values = np.asarray(mediators)
        blocks.append(shape_of([column_class(values[:, j]) for j in range(values.shape[1])]))
    wide = add_shapes(*blocks)
    names = getattr(data, "mechanism_covariate_names", None)
    if names is None:
        narrow = blocks[0]
    else:
        index = {name: j for j, name in enumerate(data.covariate_names)}
        kept = [classes[index[name]] for name in names if name in index]
        # A declared empty subset fits on one constant column.
        narrow = shape_of(kept) if kept else (1.0, 0.0, 0.0, 0.0)
    if sum(narrow) > sum(wide):
        narrow = wide
    return narrow, wide


def history_shapes(data: Any) -> ShapeRange:
    """``(narrowest, widest)`` history design shapes over a longitudinal fit's nodes.

    The narrowest is the shape of the node history with the fewest columns, the widest that
    of the node design with the most, its own decision included.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Returns
    -------
    ShapeRange
        The shapes :meth:`PlanBuilder.build` prices every role at.
    """
    columns = data.column_shapes()
    times = range(1, int(data.n_times) + 1)
    narrow = min((data.history_shape(t, column_shapes=columns) for t in times), key=sum)
    wide = max(
        (data.history_shape(t, include_current=True, column_shapes=columns) for t in times),
        key=sum,
    )
    if sum(narrow) == 0:
        narrow = (1.0, 0.0, 0.0, 0.0)
    return narrow, wide


def _with_task(ensemble: Any, task: Task) -> Any:
    """A one-vs-rest member: the ensemble's settings with the task fixed."""
    from .learners.super_learner import SuperLearner

    return SuperLearner(
        library=ensemble.library,
        task=task,
        meta_learner=ensemble.meta_learner,
        n_folds=ensemble.n_folds,
        clip=ensemble.clip,
        random_state=ensemble.random_state,
        n_jobs=ensemble.n_jobs,
    )


# ----------------------------------------------------------------- counting one role


def _routed_groups(learner: Learner, groups: IntArray | None) -> IntArray | None:
    """The cluster codes :func:`~cleverly.learners.fit_learner` hands ``learner``."""
    from .learners._fitting import accepts_groups

    if groups is None or not accepts_groups(learner):
        return None
    return np.asarray(groups)


def _one_value(target: FloatArray, weights: FloatArray, rows: IntArray) -> bool:
    """Whether ``rows`` with positive weight hold one target value (``cross_fit_companion``)."""
    informative = rows[np.asarray(weights, dtype=float)[rows] > 0.0]
    return bool(np.unique(np.asarray(target, dtype=float)[informative]).size == 1)


def count_cross_fit(
    learner: Learner,
    target: FloatArray,
    folds: Folds,
    *,
    task: Task,
    weights: FloatArray,
    fit_mask: BoolArray | None = None,
    groups: IntArray | None = None,
    constant_skip: bool = False,
    seed_fixed: bool = True,
    screened: bool = False,
) -> Count:
    """The fits of one nuisance cross-fitted as ``cross_fit_companion`` fits it.

    Parameters
    ----------
    learner : Learner
        The resolved learner.
    target : ndarray
        ``(n,)`` the target before :func:`~cleverly.learners._fitting.as_target`.
    folds : Folds
        The outer split.
    task : {"regression", "classification"}
        The nuisance task.
    weights : ndarray
        ``(n,)`` the fit weights, which the constant-fold rule reads.
    fit_mask : ndarray or None
        The rows eligible for training.
    groups : ndarray or None
        Cluster codes.
    constant_skip : bool
        Whether a training fold whose positive-weight rows hold one target value takes a
        ``ConstantFit`` and fits no learner, as ``constant_folds`` does.
    seed_fixed, screened : bool
        As :func:`count_learner`.

    Returns
    -------
    Count
        The fits over the folds.
    """
    from .learners._fitting import as_target

    n = np.asarray(target).shape[0]
    mask = np.ones(n, dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    routed = _routed_groups(learner, groups)
    reads = needs_target(learner)
    out = Count()
    trains = (
        [np.flatnonzero(mask)] if folds.is_single else [train[mask[train]] for train, _ in folds]
    )
    for rows in trains:
        if constant_skip and _one_value(target, weights, rows):
            continue
        y = as_target(np.asarray(target)[rows], task) if reads else None
        out.add(
            count_learner(
                learner,
                y,
                groups=None if routed is None else routed[rows],
                seed_fixed=seed_fixed,
                screened=screened,
            )
        )
    return out


def count_nominal(
    learner: Learner, target: FloatArray, n_fits: int, *, task: Task, screened: bool = False
) -> Count:
    """``n_fits`` fits of ``learner`` at its nominal counts, with no constant-fold skip.

    A bootstrap replicate's resample and folds are not drawn ahead, so each fit's inner
    folds are counted at the Super Learner's declared ``n_folds`` and a one-vs-rest target
    at the classes of ``target``.

    Parameters
    ----------
    learner : Learner
        The resolved learner.
    target : ndarray
        The target on the original rows, which fixes the task and the classes.
    n_fits : int
        The fits to count.
    task : {"regression", "classification"}
        The nuisance task.
    screened : bool
        As :func:`count_learner`.

    Returns
    -------
    Count
        The nominal counts.
    """
    from .learners._fitting import as_target

    if n_fits <= 0:
        return Count()
    y = as_target(np.asarray(target), task) if needs_target(learner) else None
    return count_learner(learner, y, nominal=True, screened=screened).scaled(n_fits)


@dataclass
class PlanItem:
    """One row's worth of fits that a variant's search adds, before its scope is set.

    Parameters
    ----------
    role : str
        The row's role.
    what : str
        What the fits are, in plain words; the caller adds how often.
    learner : str
        The learner's printed name.
    count : Count
        The fits.
    upper : str or None
        Why the count is an upper bound, or ``None`` when it is exact.
    min_fits : int or None
        The fewest fits an upper count can realize.
    """

    role: str
    what: str
    learner: str
    count: Count
    upper: str | None = None
    min_fits: int | None = None


class FitCounter:
    """Counts the fits of a construction on its own rows, realized or at nominal counts.

    The searches of the collaborative, doubly robust and adaptive engines fit learners on
    rows they choose themselves.  One counter serves the original draw, where each fit
    reads its training rows, and a bootstrap replicate, where each fit is counted at the
    learner's nominal counts because the resample is not drawn ahead.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` the fit weights, which the constant-fold rule reads.
    groups : ndarray or None
        Cluster codes.
    seed_fixed : bool
        As :func:`count_learner`.
    nominal : bool
        Count every fit at the learner's nominal counts, with no constant-fold skip.
    """

    def __init__(
        self,
        *,
        weights: FloatArray,
        groups: IntArray | None,
        seed_fixed: bool = True,
        nominal: bool = False,
    ) -> None:
        self.weights = np.asarray(weights, dtype=float)
        self.groups = groups
        self.seed_fixed = seed_fixed
        self.nominal = nominal

    def one(
        self,
        learner: Learner,
        target: FloatArray | None,
        rows: IntArray,
        *,
        task: Task,
        route_groups: bool = True,
        stack: int = 1,
    ) -> Count:
        """One fit of ``learner`` on ``rows``.

        Parameters
        ----------
        learner : Learner
            The resolved learner.
        target : ndarray or None
            ``(n,)`` the target on every row; ``None`` when the learner reads none.
        rows : ndarray of int
            The training rows.
        task : {"regression", "classification"}
            The fit's task.
        route_groups : bool
            Whether the fit hands the cluster codes to the learner.
        stack : int
            How many copies of the units ``target`` and ``rows`` index, block after block, as
            a fit stacked over nodes does; the cluster codes are tiled to match.

        Returns
        -------
        Count
            The fit and its candidate fits.
        """
        from .learners._fitting import as_target

        reads = needs_target(learner) and target is not None
        if self.nominal:
            y = as_target(np.asarray(target), task) if reads else None
            return count_learner(learner, y, nominal=True)
        index = np.asarray(rows)
        y = as_target(np.asarray(target)[index], task) if reads else None
        groups = None if self.groups is None else np.tile(self.groups, stack)
        routed = _routed_groups(learner, groups) if route_groups else None
        return count_learner(
            learner,
            y,
            groups=None if routed is None else routed[index],
            seed_fixed=self.seed_fixed,
        )

    def cross(
        self,
        learner: Learner,
        target: FloatArray,
        folds: Folds,
        *,
        task: Task,
        fit_mask: BoolArray | None = None,
        constant_skip: bool = False,
        stack: int = 1,
    ) -> Count:
        """The fits of one nuisance cross-fitted on ``folds``, as :func:`count_cross_fit`.

        Parameters
        ----------
        learner : Learner
            The resolved learner.
        target : ndarray
            ``(n,)`` the target.
        folds : Folds
            The split.
        task : {"regression", "classification"}
            The fit's task.
        fit_mask : ndarray or None
            The rows eligible for training.
        constant_skip : bool
            As :func:`count_cross_fit`.
        stack : int
            How many copies of the units ``target`` stacks, block after block, as a pooled
            fit over nodes does.  ``folds`` then labels the stacked rows, and the weights and
            cluster codes are tiled to match.

        Returns
        -------
        Count
            The fits over the folds.
        """
        if self.nominal:
            fits = 1 if folds.is_single else folds.n_folds
            return count_nominal(learner, target, fits, task=task)
        return count_cross_fit(
            learner,
            target,
            folds,
            task=task,
            weights=np.tile(self.weights, stack),
            fit_mask=fit_mask,
            groups=None if self.groups is None else np.tile(self.groups, stack),
            constant_skip=constant_skip,
            seed_fixed=self.seed_fixed,
        )


# ----------------------------------------------------------------- building the record


@dataclass
class _Entry:
    role: str
    scope: str
    learner: str
    count: Count
    upper: list[str] = field(default_factory=list)
    min_fits: int | None = None


class PlanBuilder:
    """Collects the rows of one preview and builds the :class:`PlannedFits` record."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _Entry] = {}
        self._multipliers: dict[str, int] = {}
        self._notes: list[str] = []
        self._unpreviewed: list[str] = []
        self._searches: dict[str, tuple[int, bool, int]] = {}
        self._work: dict[str, SearchWork] = {}
        self._serial: list[SerialWork] = []

    def add(
        self,
        role: str,
        scope: str,
        learner: str,
        count: Count,
        *,
        upper: str | None = None,
        min_fits: int | None = None,
    ) -> None:
        """Add ``count`` to the row of ``(role, scope)``.

        Parameters
        ----------
        role : str
            The row's role.
        scope : str
            The row's scope.
        learner : str
            The learner's printed name.
        count : Count
            The counts to add.  A count with no fit adds nothing.
        upper : str or None
            Why the added counts are an upper bound, or ``None`` when they are exact.
        min_fits : int or None
            The fewest fits the added counts can realize, for an upper bound.
        """
        if count.fits == 0 and not count.candidates:
            return
        entry = self._entries.setdefault((role, scope), _Entry(role, scope, learner, Count()))
        entry.count.add(count)
        reasons = [*count.upper, *([] if upper is None else [upper])]
        for reason in reasons:
            if reason not in entry.upper:
                entry.upper.append(reason)
        entry.min_fits = (entry.min_fits or 0) + (count.fits if min_fits is None else min_fits)

    def multiply(self, name: str, value: int) -> None:
        """Record a multiplier, keeping the first value under each name.

        Parameters
        ----------
        name : str
            The factor, in plain words.
        value : int
            Its value.
        """
        self._multipliers.setdefault(name, int(value))

    def note(self, text: str) -> None:
        """Add a note once.

        Parameters
        ----------
        text : str
            The sentence.
        """
        if text not in self._notes:
            self._notes.append(text)

    def search(
        self,
        name: str,
        maximum: int,
        stops_early: bool,
        learner_fits: int,
        *,
        work: SearchWork | None = None,
    ) -> None:
        """Record a candidate search, adding to an earlier entry under the same name.

        Parameters
        ----------
        name : str
            The search, in plain words.
        maximum : int
            The most steps it can take, summed over every run.
        stops_early : bool
            Whether it can stop before its maximum.
        learner_fits : int
            The learner fits its steps make, already counted in the rows.
        work : SearchWork or None
            The pairs, solves and mechanism fits of a search that fits no learner.
        """
        steps, early, fits = self._searches.get(name, (0, False, 0))
        self._searches[name] = (steps + int(maximum), early or stops_early, fits + learner_fits)
        if work is not None:
            known = self._work.get(name)
            self._work[name] = replace(work, name=name) if known is None else known + work

    def serial(self, work: SerialWork) -> None:
        """Record priced work of the method's own that runs on one core.

        Parameters
        ----------
        work : SerialWork
            The work and its price.
        """
        self._serial.append(work)

    def absorb(
        self,
        plan: PlannedFits,
        scope: Callable[[str], str],
        *,
        upper: str | None = None,
        continuous: Callable[[PlannedFitRow], bool] | None = None,
    ) -> None:
        """Add every row, search and serial work of another preview, under a new scope.

        Parameters
        ----------
        plan : PlannedFits
            A preview of a fit that runs inside this one.
        scope : callable
            Maps a row's scope to the scope it takes here.
        upper : str or None
            Why the rows are an upper bound here though exact there, or ``None``.
        continuous : callable or None
            With ``upper``, whether a row keeps its fits as its minimum; a row it rejects
            has minimum 0.  ``None`` keeps every row's own minimum.
        """
        cv = {name: folds for name, _, folds in plan.candidates}
        for row in plan.rows:
            count = Count(fits=row.fits, candidates=Counter(dict(row.by_candidate)))
            count.internal_cv = {name: cv.get(name) for name in count.candidates}
            count.unpriced = row.unpriced_fits
            _merge_unpriced(count.refused, row.unpriced_members)
            count.extrapolated = row.extrapolated
            count.beyond_threads = row.beyond_threads
            count.shape_unknown = row.shape_unknown
            count.member_prices = dict(row.member_prices)
            count.priced_fits = row.priced_fits
            if row.why:
                count.upper.append(row.why)
            low = row.fits if row.min_fits is None else row.min_fits
            if upper is not None and continuous is not None and not continuous(row):
                low = 0
            self.add(row.role, scope(row.scope), row.learner, count, upper=upper, min_fits=low)
        for text in plan.notes:
            self.note(text)
        self.defer(*plan.unpreviewed)
        work = {entry.name: entry for entry in plan.search_work}
        for name, maximum, early, fits in plan.searches:
            self.search(name, maximum, early, fits, work=work.get(name))
        for serial in plan.serial_work:
            self.serial(serial)

    def absorb_rows(self, other: PlanBuilder) -> None:
        """Add every row another builder collected, under its own scope.

        Parameters
        ----------
        other : PlanBuilder
            A builder of rows that count only when none of them met a refusal.
        """
        for (role, scope), entry in other._entries.items():
            self.add(role, scope, entry.learner, entry.count, min_fits=entry.min_fits)
            own = self._entries.get((role, scope))
            if own is not None:
                own.upper.extend(why for why in entry.upper if why not in own.upper)

    def defer(self, *names: str) -> None:
        """Name checks ``estimate`` runs after the point where the preview stops.

        Parameters
        ----------
        *names : str
            The checks' function names.
        """
        for name in names:
            if name not in self._unpreviewed:
                self._unpreviewed.append(name)

    def build(
        self,
        folds: FoldState,
        shapes: dict[str, ShapeRange] | None = None,
        *,
        shape: ShapeRange | None = None,
        width: tuple[int, int] | None = None,
        threads: dict[str, int] | None = None,
    ) -> PlannedFits:
        """The record.

        Parameters
        ----------
        folds : {"realized", "outer realized", "one draw"}
            What the fold-dependent counts describe.
        shapes : dict or None
            ``role -> (narrowest, widest)`` column shapes of the designs that role's learner
            reads (:func:`point_shapes`, :func:`history_shapes`), which price its
            default-library fits.
        shape : tuple or None
            The shapes of every role ``shapes`` does not name.
        width : tuple of int or None
            ``(narrowest, widest)`` columns, for a fit that knows its width but not its
            columns' classes: priced as :func:`width_range` says, and the record says the
            design shape is unknown.  A role with no shape and no width is counted with no
            price.
        threads : dict or None
            ``member -> native threads`` of each default-library member's fits
            (:func:`~cleverly._cost_check.fit_threads`); a member it does not name is priced
            on one thread.

        Returns
        -------
        PlannedFits
            The record.
        """
        rows: list[PlannedFitRow] = []
        totals: Counter[str] = Counter()
        cv: dict[str, int | None] = {}
        notes = list(self._notes)
        member_threads = dict(threads or {})
        for entry in self._entries.values():
            count = entry.count
            for text in sorted(count.notes):
                if text not in notes:
                    notes.append(text)
            for name, value in count.candidates.items():
                totals[name] += value
            for name, inner in count.internal_cv.items():
                cv.setdefault(name, inner)
            upper = bool(entry.upper)
            members = dict(count.member_prices)
            unpriced, beyond = count.unpriced, count.extrapolated
            beyond_threads, unknown = count.beyond_threads, count.shape_unknown
            priced_fits = count.priced_fits
            refused = dict(count.refused)
            if count.sizes:
                role_shape = shape if shapes is None else shapes.get(entry.role, shape)
                role_unknown = role_shape is None and width is not None
                if role_unknown:
                    role_shape = width_range(cast("tuple[int, int]", width))
                if role_shape is None:
                    unpriced += sum(count.sizes.values())
                else:
                    priced = _price(
                        count.sizes, role_shape, member_threads, shape_unknown=role_unknown
                    )
                    for member, price in priced.members.items():
                        members[member] = members.get(member, MemberPrice()) + price
                    unpriced += priced.unpriced
                    _merge_unpriced(refused, priced.refused.values())
                    priced_fits += sum(count.sizes.values()) - priced.unpriced
                    beyond = beyond or priced.beyond
                    beyond_threads = beyond_threads or priced.beyond_threads
                    unknown = unknown or (role_unknown and bool(priced.members))
            total = sum(members.values(), MemberPrice())
            core = (total.point, total.low, total.high)
            rows.append(
                PlannedFitRow(
                    role=entry.role,
                    scope=entry.scope,
                    learner=entry.learner,
                    fits=count.fits,
                    candidate_fits=count.candidate_fits,
                    bound="upper" if upper else "exact",
                    why="; ".join(entry.upper) if upper else None,
                    min_fits=entry.min_fits if upper else None,
                    by_candidate=tuple(
                        (name, int(value)) for name, value in count.candidates.items()
                    ),
                    core_seconds=core if core[0] > 0.0 else None,
                    unpriced_fits=int(unpriced),
                    extrapolated=bool(beyond and core[0] > 0.0),
                    priced_fits=int(priced_fits),
                    member_prices=tuple(sorted(members.items(), key=lambda item: -item[1].point)),
                    beyond_threads=bool(beyond_threads and core[0] > 0.0),
                    shape_unknown=bool(unknown and core[0] > 0.0),
                    unpriced_members=tuple(refused.values()),
                )
            )
        priced_members = {m for row in rows for m, _ in row.member_prices}
        return PlannedFits(
            rows=tuple(rows),
            candidates=tuple((name, int(value), cv.get(name)) for name, value in totals.items()),
            multipliers=tuple(self._multipliers.items()),
            searches=tuple(
                (name, steps, early, fits) for name, (steps, early, fits) in self._searches.items()
            ),
            search_work=tuple(self._work.values()),
            serial_work=tuple(self._serial),
            folds=folds,
            unpreviewed=tuple(self._unpreviewed),
            notes=tuple(notes),
            threads=tuple(sorted((m, member_threads.get(m, 1)) for m in priced_members)),
        )


def qualified_names(*functions: Callable[..., Any]) -> tuple[str, ...]:
    """The qualified names of ``functions``, as :attr:`PlannedFits.unpreviewed` lists them.

    A method is named by the class that defines it, such as ``"Piece.__post_init__"``, and a
    module function by its own name.

    Parameters
    ----------
    *functions : callable
        The checks.

    Returns
    -------
    tuple of str
        One name per function, in order.
    """
    return tuple(getattr(function, "__qualname__", repr(function)) for function in functions)


def sample_weight_attempts(learner: Learner, weights: FloatArray | None) -> int:
    """Attempted fits of a tuner's boundary learner, which ``fit_tuner`` retries unweighted.

    ``fit_tuner`` calls ``fit`` with ``sample_weight`` and, on a ``TypeError``, calls it
    again without weights when the weights are absent or all one.  A learner other than a
    pipeline whose ``fit`` names neither ``sample_weight`` nor ``**kwargs`` raises that
    error, so its fit is two attempts.  A pipeline raises scikit-learn's ``ValueError``
    instead, which ``estimate`` raises.

    Parameters
    ----------
    learner : Learner
        The boundary learner.
    weights : ndarray or None
        The fit's observation weights.

    Returns
    -------
    int
        1 or 2.
    """
    from sklearn.pipeline import Pipeline

    if isinstance(learner, Pipeline):
        return 1
    try:
        signature = inspect.signature(learner.fit)
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return 1
    if "sample_weight" in signature.parameters or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values()
    ):
        return 1
    if weights is None:
        return 2
    w = np.asarray(weights, dtype=float)
    return 2 if np.allclose(w / w.mean(), 1.0) else 1


def combined(parts: Sequence[tuple[PlannedFits, int]]) -> PlannedFits | None:
    """One record that counts each part's fits its number of times.

    For a call that makes several refits of priced fits (the learner checks): every property
    that sums the rows (fits, default-library prices, members not priced) sums over the
    repeats, so the cost statement and the cost line read the whole call.

    Parameters
    ----------
    parts : sequence of (PlannedFits, int)
        Each record and how many times its fits run; a count below 1 drops the record.

    Returns
    -------
    PlannedFits or None
        The record, the first part's settings with every part's rows, or ``None`` when no
        part runs.
    """
    kept = [(record, int(times)) for record, times in parts if int(times) >= 1]
    if not kept:
        return None
    first = kept[0][0]
    notes: list[str] = []
    unpreviewed: list[str] = []
    threads: dict[str, int] = {}
    for record, _ in kept:
        for member, count in record.threads:
            threads[member] = max(threads.get(member, 1), int(count))
        notes.extend(note for note in record.notes if note not in notes)
        unpreviewed.extend(name for name in record.unpreviewed if name not in unpreviewed)
    return replace(
        first,
        rows=tuple(row for record, times in kept for _ in range(times) for row in record.rows),
        serial_work=tuple(
            work for record, times in kept for _ in range(times) for work in record.serial_work
        ),
        search_work=tuple(
            work for record, times in kept for _ in range(times) for work in record.search_work
        ),
        notes=tuple(notes),
        unpreviewed=tuple(unpreviewed),
        threads=tuple(threads.items()),
    )


def refit_plan(result: Any) -> PlannedFits:
    """The fits of one ``refit()`` of a fitted result on its own data.

    The unit a refutation multiplies by its draw count.  It prices the refit the
    noise-covariate refutation runs, ``result.estimator.refit(result.data, ...)`` with the
    fit's own seed and the recorded seed of every repeat, so the refit draws the original
    folds and its folds are ``"realized"`` even when the fit was unseeded.  A continuous-time
    fit refits at the seed its estimator records, and an adaptive TMLE fit of a trial with
    external data reruns its method at the seed its provenance records.

    Parameters
    ----------
    result : TMLEResult, LongitudinalResult, ContinuousSurvivalResult or AdaptiveTMLEResult
        A fitted result.

    Returns
    -------
    PlannedFits
        The fits of one refit.

    Raises
    ------
    CapabilityError
        If the refit refuses the result, with the record the refit raises, or if the result
        keeps no estimator to refit, with the reason code and wording of
        :func:`~cleverly.validation.refute`, or if its estimator defines no refit preview,
        as an ``implementation_gap`` that names X106.
    """
    from ._trial_family import AUGMENTED_TRIAL_FAMILY
    from .exceptions import CapabilityError, RefusalReason

    family = getattr(result, "assessment_family", None)
    if family == AUGMENTED_TRIAL_FAMILY:
        from .estimators.atmle_result import plan_trial_effect

        seed = result.provenance.random_state
        return plan_trial_effect(
            result.identified_effect, result.method.with_overrides(random_state=seed)
        )
    estimator = getattr(result, "estimator", None)
    if estimator is None:
        # ``refit()`` is a method of the estimator, so it has no refusal of its own here;
        # the refutation that refits refuses the same result with this code and wording
        # (``validation.refute._refuse_missing_estimator``).  A permanent property of the
        # result, not missing work.
        raise CapabilityError(
            "refit_plan needs the fitted estimator that produced the result",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    # Every engine the study dispatches to defines a refit preview beside its refit
    # (tests/unit/test_planned_fits_refit.py, test_every_engine_defines_a_preview_beside_its_fit).
    # An estimator fitted directly may not have one yet, and that is a gap, not a crash.
    planned_refit = getattr(estimator, "_planned_refit", None)
    if planned_refit is None:
        raise CapabilityError(
            f"{type(estimator).__name__} has no preview of its refit, so its fits cannot be "
            "counted before they run",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Refit the result and count its fits, or fit an engine that "
            "CausalStudy dispatches to.",
            roadmap="X106",
        )
    data = result.data
    if family == "continuous_survival":
        return cast("PlannedFits", planned_refit(data, random_state=estimator.random_state))
    repeats = getattr(result, "_repeats", None) or ()
    seeds = [item.seed for item in repeats]
    options: dict[str, Any] = {}
    if hasattr(result, "intermediate_value"):
        options["intermediate_value"] = result.intermediate_value
    if seeds and all(seed is not None for seed in seeds):
        options["random_state"] = seeds[0]
        options["frozen_seeds"] = seeds
    return cast("PlannedFits", planned_refit(data, **options))
