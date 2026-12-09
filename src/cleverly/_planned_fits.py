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
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._summary import Summary
    from ._typing import BoolArray, FloatArray, IntArray, Learner
    from .learners._fitting import Task
    from .learners.crossfit import Folds

__all__ = ["PlannedFitRow", "PlannedFits"]

Bound = Literal["exact", "upper"]
FoldState = Literal["realized", "outer realized", "one draw"]

#: scikit-learn's default fold count of an estimator whose ``cv`` is ``None``.
SKLEARN_DEFAULT_CV = 5

#: The note a meta-estimator other than a Super Learner adds, by its class name.
META_NOTE = (
    "{name} is counted as one candidate fit per fit; the fits it makes inside "
    "(a search grid, the members of an ensemble) are not counted."
)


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
        ``(point, low, high)``: the single-thread CPU seconds the row's default-library
        candidate fits are estimated to take (:mod:`cleverly.learners._cost`), or ``None``
        when none of them is priced.  An estimate for planning, not a count.
    unpriced_fits : int
        Default-library candidate fits the estimate leaves out: a member or task with no
        cost model, a candidate added to the default library (the density-ratio route's), or
        a role whose design width the engine does not report.
    extrapolated : bool
        Whether a priced fit is beyond the calibrated rows or width.
    member_seconds : tuple of tuple
        ``(member, seconds)``: the point estimate of :attr:`core_seconds` by default-library
        member, largest first.
    priced_fits : int
        The default-library candidate fits :attr:`core_seconds` prices.
    member_low_seconds : tuple of tuple
        ``(member, seconds)``: the low end of :attr:`core_seconds` by member, in the order of
        :attr:`member_seconds`.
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
    member_seconds: tuple[tuple[str, float], ...] = ()
    priced_fits: int = 0
    member_low_seconds: tuple[tuple[str, float], ...] = ()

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

    Attributes
    ----------
    total_fits : int
    total_candidate_fits : int
    exact : bool
    min_fits : int
    default_core_hours : tuple of float or None
    priced_fits : int
    unpriced_fits : int
    extrapolated : bool
    member_core_hours : tuple of tuple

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
    folds: FoldState = "realized"
    unpreviewed: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    backend: str | None = None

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
        """``(point, low, high)`` single-thread CPU hours of the default library's fits.

        The sum of the rows' :attr:`PlannedFitRow.core_seconds`, or ``None`` when no row is
        priced.  The default learner library's own candidates only: a learner you pass is left
        out, unless it is a ``SuperLearner`` on the default library.  On ``k`` busy cores the
        wall time is at best this divided by ``k``.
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
    def unpriced_fits(self) -> int:
        """Default-library candidate fits that :attr:`default_core_hours` leaves out."""
        return sum(row.unpriced_fits for row in self.rows)

    @property
    def priced_fits(self) -> int:
        """The default-library candidate fits :attr:`default_core_hours` prices."""
        return sum(row.priced_fits for row in self.rows)

    @property
    def extrapolated(self) -> bool:
        """Whether a priced fit is beyond the rows or width the cost model was checked at."""
        return any(row.extrapolated for row in self.rows)

    @property
    def member_core_hours(self) -> tuple[tuple[str, float], ...]:
        """``(member, hours)``: the point of :attr:`default_core_hours` by member, largest first."""
        total: defaultdict[str, float] = defaultdict(float)
        for row in self.rows:
            for member, seconds in row.member_seconds:
                total[member] += seconds / 3600.0
        return tuple(sorted(total.items(), key=lambda item: -item[1]))

    @property
    def member_low_core_hours(self) -> tuple[tuple[str, float], ...]:
        """``(member, hours)``: the low end of :attr:`default_core_hours` by member."""
        total: defaultdict[str, float] = defaultdict(float)
        for row in self.rows:
            for member, seconds in row.member_low_seconds:
                total[member] += seconds / 3600.0
        return tuple(total.items())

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
        Default-library candidate fits by ``(member, task, training rows)``, which
        :meth:`PlanBuilder.build` prices at the role's design width.
    priced : tuple of float
        ``(point, low, high)`` seconds already priced, carried by a row absorbed from
        another preview.
    unpriced : int
        Default-library candidate fits left out of the price.
    extrapolated : bool
        Whether an already-priced fit was beyond the calibrated sizes.
    member_seconds : dict
        Already-priced point seconds by default-library member.
    priced_fits : int
        Default-library candidate fits already priced.
    member_low_seconds : dict
        Already-priced low-end seconds by default-library member.
    """

    fits: int = 0
    candidates: Counter[str] = field(default_factory=Counter)
    internal_cv: dict[str, int | None] = field(default_factory=dict)
    notes: set[str] = field(default_factory=set)
    upper: list[str] = field(default_factory=list)
    sizes: Counter[tuple[str, str, int]] = field(default_factory=Counter)
    priced: tuple[float, float, float] = (0.0, 0.0, 0.0)
    unpriced: int = 0
    extrapolated: bool = False
    member_seconds: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    priced_fits: int = 0
    member_low_seconds: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))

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
        self.priced = tuple(  # type: ignore[assignment]
            mine + theirs * times for mine, theirs in zip(self.priced, other.priced, strict=True)
        )
        self.unpriced += other.unpriced * times
        self.extrapolated = self.extrapolated or other.extrapolated
        for member, seconds in other.member_seconds.items():
            self.member_seconds[member] += seconds * times
        for member, seconds in other.member_low_seconds.items():
            self.member_low_seconds[member] += seconds * times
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


def _takes_cv(kind: type) -> bool:
    """Whether an estimator class has a ``cv`` parameter (read once per class: a long panel's
    plan step reads it thousands of times, and ``get_params`` dominated it)."""
    known = _TAKES_CV.get(kind)
    if known is not None:
        return known
    names = getattr(kind, "_get_param_names", None)
    try:
        takes = names is not None and "cv" in names()
    except (AttributeError, TypeError, RuntimeError):  # pragma: no cover - not an estimator
        takes = False
    _TAKES_CV[kind] = takes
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

    Returns
    -------
    Count
        One fit and its candidate fits, times ``attempts``.
    """
    count = Count(fits=1)
    y = None if target is None else np.asarray(target, dtype=float).reshape(-1)
    _count_into(count, learner, y, groups, None, seed_fixed, nominal, name=None, seed=None)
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
) -> None:
    from .learners.super_learner import SuperLearner

    final = _final_step(learner)
    if isinstance(final, SuperLearner):
        _count_super_learner(count, final, y, groups, prefix, seed_fixed, nominal, seed=seed)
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
                _size_into(count, entry_name, task, y.size, n_inner)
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
        )


def _size_into(count: Count, member: str, task: Task, rows: int, n_inner: int) -> None:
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
    count.sizes[(member, task, inner_rows)] += n_inner
    count.sizes[(member, task, int(rows))] += 1


def _price(
    sizes: Counter[tuple[str, str, int]], widths: tuple[int, int]
) -> tuple[tuple[float, float, float], int, bool, dict[str, float], dict[str, float]]:
    """Price fit sizes at a width range.

    Returns ``((point, low, high), unpriced, beyond, point by member, low by member)``.

    The point prices each fit at the mean of the narrowest and widest design, the low end at
    the narrowest divided by :data:`~cleverly.learners._cost.SPREAD`, the high end at the
    widest times it.
    """
    from .learners._cost import CALIBRATED_ROWS, CALIBRATED_WIDTH, SPREAD, core_seconds

    narrow, wide = widths
    middle = (narrow + wide) / 2.0
    point = low = high = 0.0
    unpriced = 0
    beyond = False
    members: defaultdict[str, float] = defaultdict(float)
    lows: defaultdict[str, float] = defaultdict(float)
    for (member, task, rows), fits in sizes.items():
        mid = core_seconds(member, task, rows, middle)
        if mid is None:
            unpriced += fits
            continue
        point += fits * mid
        members[member] += fits * mid
        least = fits * cast("float", core_seconds(member, task, rows, narrow)) / SPREAD
        low += least
        lows[member] += least
        high += fits * cast("float", core_seconds(member, task, rows, wide)) * SPREAD
        beyond = beyond or rows > CALIBRATED_ROWS or wide > CALIBRATED_WIDTH
    return (point, low, high), unpriced, beyond, members, lows


def point_widths(data: Any) -> tuple[int, int]:
    """``(narrowest, widest)`` design columns of a point-treatment fit's learners.

    The treatment model reads the mechanism covariates; the outcome model reads every
    covariate, the treatment columns and, for mediation, the mediators.

    Parameters
    ----------
    data : CausalData
        The prepared data.

    Returns
    -------
    tuple of int
        The range :meth:`PlanBuilder.build` prices every role at.
    """
    wide = int(data.n_covariates)
    treatment = np.asarray(data.treatment)
    wide += 1 if treatment.ndim < 2 else int(treatment.shape[1])
    mediators = getattr(data, "mediators", None)
    if mediators is not None and np.ndim(mediators) == 2:
        wide += int(np.shape(mediators)[1])
    names = getattr(data, "mechanism_covariate_names", None)
    narrow = int(data.n_covariates) if names is None else len(names)
    return max(1, min(narrow, wide)), max(1, wide)


def history_widths(data: Any) -> tuple[int, int]:
    """``(narrowest, widest)`` history design columns over a longitudinal fit's nodes.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.

    Returns
    -------
    tuple of int
        The range :meth:`PlanBuilder.build` prices every role at.
    """
    times = range(1, int(data.n_times) + 1)
    narrow = min(data.history_width(t) for t in times)
    wide = max(data.history_width(t, include_current=True) for t in times)
    return max(1, narrow), max(1, wide)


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
    seed_fixed : bool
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
            )
        )
    return out


def count_nominal(learner: Learner, target: FloatArray, n_fits: int, *, task: Task) -> Count:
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

    Returns
    -------
    Count
        The nominal counts.
    """
    from .learners._fitting import as_target

    if n_fits <= 0:
        return Count()
    y = as_target(np.asarray(target), task) if needs_target(learner) else None
    return count_learner(learner, y, nominal=True).scaled(n_fits)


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

    def search(self, name: str, maximum: int, stops_early: bool, learner_fits: int) -> None:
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
        """
        steps, early, fits = self._searches.get(name, (0, False, 0))
        self._searches[name] = (steps + int(maximum), early or stops_early, fits + learner_fits)

    def absorb(
        self,
        plan: PlannedFits,
        scope: Callable[[str], str],
        *,
        upper: str | None = None,
        continuous: Callable[[PlannedFitRow], bool] | None = None,
    ) -> None:
        """Add every row of another preview, under a new scope.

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
            if row.core_seconds is not None:
                count.priced = row.core_seconds
            count.unpriced = row.unpriced_fits
            count.extrapolated = row.extrapolated
            count.member_seconds = defaultdict(float, row.member_seconds)
            count.member_low_seconds = defaultdict(float, row.member_low_seconds)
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
        for name, maximum, early, fits in plan.searches:
            self.search(name, maximum, early, fits)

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
        widths: dict[str, tuple[int, int]] | None = None,
        *,
        width: tuple[int, int] | None = None,
    ) -> PlannedFits:
        """The record.

        Parameters
        ----------
        folds : {"realized", "outer realized", "one draw"}
            What the fold-dependent counts describe.
        widths : dict or None
            ``role -> (narrowest, widest)`` columns of the designs that role's learner reads,
            which prices its default-library fits.
        width : tuple of int or None
            ``(narrowest, widest)`` for every role ``widths`` does not name.  A role in
            neither is counted with no price.

        Returns
        -------
        PlannedFits
            The record.
        """
        rows: list[PlannedFitRow] = []
        totals: Counter[str] = Counter()
        cv: dict[str, int | None] = {}
        notes = list(self._notes)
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
            core, unpriced, beyond = count.priced, count.unpriced, count.extrapolated
            members = defaultdict(float, count.member_seconds)
            lows = defaultdict(float, count.member_low_seconds)
            priced_fits = count.priced_fits
            if count.sizes:
                role_width = width if widths is None else widths.get(entry.role, width)
                if role_width is None:
                    unpriced += sum(count.sizes.values())
                else:
                    priced, missing, far, by_member, low_by = _price(count.sizes, role_width)
                    for member, seconds in by_member.items():
                        members[member] += seconds
                    for member, seconds in low_by.items():
                        lows[member] += seconds
                    core = tuple(  # type: ignore[assignment]
                        mine + more for mine, more in zip(core, priced, strict=True)
                    )
                    unpriced += missing
                    priced_fits += sum(count.sizes.values()) - missing
                    beyond = beyond or far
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
                    member_seconds=tuple(
                        sorted(((m, float(v)) for m, v in members.items()), key=lambda i: -i[1])
                    ),
                    member_low_seconds=tuple(
                        sorted(((m, float(lows[m])) for m in members), key=lambda i: -members[i[0]])
                    ),
                )
            )
        return PlannedFits(
            rows=tuple(rows),
            candidates=tuple((name, int(value), cv.get(name)) for name, value in totals.items()),
            multipliers=tuple(self._multipliers.items()),
            searches=tuple(
                (name, steps, early, fits) for name, (steps, early, fits) in self._searches.items()
            ),
            folds=folds,
            unpreviewed=tuple(self._unpreviewed),
            notes=tuple(notes),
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
    repeats = getattr(result, "repeats", None) or ()
    seeds = [item.seed for item in repeats]
    options: dict[str, Any] = {}
    if hasattr(result, "intermediate_value"):
        options["intermediate_value"] = result.intermediate_value
    if seeds and all(seed is not None for seed in seeds):
        options["random_state"] = seeds[0]
        options["frozen_seeds"] = seeds
    return cast("PlannedFits", planned_refit(data, **options))
