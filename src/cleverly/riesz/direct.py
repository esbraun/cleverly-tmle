"""The direct representer of a one-stage point functional, fold by fold and member by member.

For each outer fold ``l`` the stage dictionary is fitted on the training rows ``I_l^c`` (its
empirical-CDF transform and categorical levels, :mod:`cleverly.riesz.dictionary`), the
minimum-distance Lasso of each member is fitted there (:mod:`cleverly.riesz.min_distance`), and
the member's representer is evaluated on the held-out rows ``I_l`` at the observed state and at
every intervention state of the stage group. A held-out row's ``alpha`` and ``alpha_star`` come
from one fold's coefficients and scales, so no fit that predicts a row saw it (plan 2.4, 3.5).

The stage history of an arm mean is the adjustment covariates, and its cell is ``1(A = a)``: the
representer is zero off the arm at the observed state and the arm's function at the state
``A = a``. The history of a modified treatment policy is the covariates and the dose, read as a
continuous column, with cell 1: the representer at policy ``s``'s state is the fitted function
at the dose ``d_s(A, W)``. Neither reads a propensity: the moment is the functional's
intervention map ``m(W, b) = b(X*)`` and no mechanism learner runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .._planned_fits import Count, PlanItem
from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import warn as _warn
from ..data.causal_data import CausalData
from ..data.weighting import positive_rows
from ..exceptions import CapabilityError, ConvergenceWarning, DataError
from ..learners.crossfit import Folds
from . import dictionary as support
from ._moments import block_rows, row_blocks
from ._refusals import dictionary_size_refusal
from .dictionary import DictionaryKind, StageDictionary, fit_dictionary, history_kinds
from .min_distance import APPENDIX_GRID, GRID, MAX_SWEEPS, DirectFit, fit_members, low_size
from .representers import DirectRiesz
from .targeting import StageName

__all__ = [
    "DirectRepresenter",
    "MemberRepresenter",
    "PointHistory",
    "fit_point",
    "history_columns",
    "plan_dictionaries",
    "point_history",
    "stage_source",
]


def _plan_solves(strategy: DirectRiesz, paths: int, unit: str) -> PlanItem:
    """Bound coordinate-descent calls for a successful draw, across outer training sets."""
    appendix = strategy.tuning == "appendix"
    grid = APPENDIX_GRID if appendix else GRID
    cv = strategy.penalty == "cv"
    sets = 1 + strategy.inner_folds if cv else 1
    slots = sets * (len(grid) if cv else 1)
    passes = (strategy.max_iter or 10) if appendix else 1
    # The selected penalty must survive on every training set. Appendix loadings
    # cannot stop for convergence on the first pass, which has no previous iterate.
    low = paths * sets * min(2, passes)
    high = paths * slots * passes
    reasons = []
    if cv:
        reasons.append(
            "an unbounded loss can skip a loading pass"
            if appendix
            else "an unbounded loss skips that penalty and all smaller penalties"
        )
    if passes > 2:
        reasons.append(f"loading updates can stop before {passes} passes")
    scope = (
        f"direct representer optimizer calls, {slots} penalty slot{'s' if slots != 1 else ''} "
        f"per {unit} and outer fold"
    )
    return PlanItem(
        "representer",
        scope,
        "minimum-distance Lasso",
        Count(fits=high),
        upper=" and ".join(reasons) if low < high else None,
        min_fits=low if low < high else None,
    )


@dataclass(frozen=True)
class PointHistory:
    """The history of a one-stage point functional and the states its members read.

    Parameters
    ----------
    names : tuple of str
        The history column names.
    observed : ndarray of shape (n, d)
        The history at the observed state.
    declared_continuous : tuple of bool
        Columns continuous by declaration: the dose of a policy.
    levels : tuple of float
        The intervention state of each member: an arm code, or a policy component code.
    labels : tuple of str
        Each member's label.
    states : dict of float to ndarray
        The history at each member's intervention state, keyed by its level.
    cells : dict of float to ndarray
        Each member's cell indicator at the observed state, the observation indicator
        included.
    policy : bool
        Whether the members are policies, whose cell is 1 at every intervention state.
    """

    names: tuple[str, ...]
    observed: FloatArray
    declared_continuous: tuple[bool, ...]
    levels: tuple[float, ...]
    labels: tuple[str, ...]
    states: dict[float, FloatArray]
    cells: dict[float, FloatArray]
    policy: bool

    def cell_at(self, member: float, state: float) -> float | None:
        """The member's cell at another member's state: 1 or 0 for an arm, ``None`` for a policy.

        Parameters
        ----------
        member : float
            The member's level.
        state : float
            The level whose intervention state the representer is read at.

        Returns
        -------
        float or None
            ``None`` when the cell is 1 and the history moves with the state.
        """
        if self.policy:
            return None
        return 1.0 if member == state else 0.0


def history_columns(
    data: CausalData, *, policy: bool
) -> tuple[tuple[str, ...], FloatArray, tuple[bool, ...]]:
    """The stage history at the observed state: names, values and declared continuous columns.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    policy : bool
        Whether the stage is a policy's, whose history adds the dose as a continuous column.

    Returns
    -------
    tuple
        The names, the ``(n, d)`` values and which columns are continuous by declaration.
    """
    covariates = np.asarray(data.covariates, dtype=float)
    names = tuple(data.covariate_names)
    if not policy:
        return names, covariates, (False,) * len(names)
    dose = np.asarray(data.treatment, dtype=float).reshape(data.n, 1)
    return (
        (*names, str(data.treatment_name)),
        np.hstack([covariates, dose]),
        (*(False,) * len(names), True),
    )


def point_history(
    data: CausalData, shifted: FloatArray | None, labels: dict[float, str]
) -> PointHistory:
    """The history and the states of an arm mean, or of the policies of ``shifted``.

    With an outcome missing at random the cell at the observed state carries the
    observation indicator: ``1(C = 1) 1(A = a)`` for an arm and ``1(C = 1)`` for a policy,
    and the intervention state sets ``C = 1`` (plan 2.4). The moment rows stay every row,
    so the representer learned is ``1(C = 1) 1(A = a) / {g(a | W) pi(a, W)}`` and not the
    representer of the observed rows' law.

    Parameters
    ----------
    data : CausalData
        The prepared data.
    shifted : ndarray of shape (n, C) or None
        The dose each policy component assigns, or ``None`` for the arms.
    labels : dict of float to str
        Each policy component's label; ignored for the arms.

    Returns
    -------
    PointHistory
        The history at the observed state and at each member's intervention state.
    """
    names, observed, declared = history_columns(data, policy=shifted is not None)
    covariates = np.asarray(data.covariates, dtype=float)
    n = data.n
    seen = np.asarray(data.observed, dtype=float).reshape(-1)
    if shifted is None:
        codes = tuple(float(code) for code in data.arm_codes)
        a = np.asarray(data.treatment, dtype=float).reshape(-1)
        return PointHistory(
            names=names,
            observed=observed,
            declared_continuous=declared,
            levels=codes,
            labels=tuple(str(data.arm_label(code)) for code in codes),
            states=dict.fromkeys(codes, covariates),
            cells={code: (a == code) * seen for code in codes},
            policy=False,
        )
    doses = np.asarray(shifted, dtype=float)
    levels = tuple(float(c) for c in range(doses.shape[1]))
    return PointHistory(
        names=names,
        observed=observed,
        declared_continuous=declared,
        levels=levels,
        labels=tuple(labels.get(level, f"policy {int(level)}") for level in levels),
        states={level: np.hstack([covariates, doses[:, [c]]]) for c, level in enumerate(levels)},
        cells=dict.fromkeys(levels, seen * np.ones(n)),
        policy=True,
    )


def _moment_trains(folds: Folds, eligible: BoolArray | None, stage: int) -> list[IntArray]:
    """Use the same ordered moment rows for planning, lazy support and fitting."""
    trains = []
    for fold, (train, _) in enumerate(folds):
        rows = train if eligible is None else train[eligible[train]]
        if not rows.size:
            raise DataError(
                f"No positive-weight moment rows in outer training fold {fold} at stage {stage}."
            )
        trains.append(np.asarray(rows, dtype=np.int64))
    return trains


def plan_dictionaries(
    names: tuple[str, ...],
    observed: FloatArray,
    declared: tuple[bool, ...],
    folds: Folds,
    strategy: DirectRiesz,
    *,
    positive: BoolArray | None = None,
    metadata_only: bool = False,
) -> tuple[StageDictionary, ...]:
    """Each outer fold's stage dictionary, refusing an oversized one (R-D4).

    Before fitting, intersect each training split with the positive moment rows.

    Parameters
    ----------
    names : tuple of str
        The history column names.
    observed : ndarray of shape (n, d)
        The history at the observed state.
    declared : tuple of bool
        Columns continuous by declaration.
    folds : Folds
        The outer folds.
    strategy : DirectRiesz
        The declared direct representer.
    positive : ndarray of bool or None
        Positive moment rows, or None for all rows.
    metadata_only : bool
        Skip continuous support until binding to the fitted history.

    Returns
    -------
    tuple of StageDictionary
        One per outer fold, in fold order.

    Raises
    ------
    DataError
        An outer training fold has no positive moment row.
    CapabilityError
        R-D4, when the dictionary of a fold, default or declared, exceeds the solver's
        column limit.
    """
    trains = _moment_trains(folds, positive, 0)
    n_max = max(int(train.size) for train in trains)
    # Which columns are continuous, and so the dictionary's kind, is read once on the whole
    # sample, as the support key reads it: a column with three values overall and two in a
    # fold stays continuous in every fold, so every fold, the key and the status agree.
    continuous = history_kinds(
        observed,
        np.ones(observed.shape[0], dtype=bool) if positive is None else positive,
        continuous=declared,
    )
    dictionaries = []
    for train in trains:
        rows = np.zeros(observed.shape[0], dtype=bool)
        rows[train] = True
        fitted = fit_dictionary(
            strategy.dictionary,
            observed,
            rows,
            names=names,
            declared_continuous=continuous,
            n_max=n_max,
            metadata_only=metadata_only,
        )
        refusal = dictionary_size_refusal(
            "0 (paper stage 1)", fitted.n_columns, default=fitted.default
        )
        if refusal is not None:
            raise CapabilityError.from_refusal(refusal)
        dictionaries.append(fitted)
    return tuple(dictionaries)


@dataclass(frozen=True)
class MemberRepresenter:
    """One member's direct representer, out of fold, with what each fold fitted.

    Parameters
    ----------
    level : float
        The member's level: an arm code or a policy component code.
    label : str
        The member's label.
    alpha : ndarray of float
        The representer at the observed state; zero off the member's cell.
    at : dict of float to ndarray
        The representer at each member's intervention state of the stage group, keyed by that
        member's level. ``at[level]`` is this member's ``alpha_star``.
    fits : tuple of DirectFit
        The minimum-distance fit of each outer fold.
    """

    level: float
    label: str
    alpha: FloatArray
    at: dict[float, FloatArray]
    fits: tuple[DirectFit, ...]

    @property
    def alpha_star(self) -> FloatArray:
        """The representer at the member's own intervention state."""
        return self.at[self.level]


@dataclass(frozen=True)
class DirectRepresenter:
    """The direct representer of every member of a one-stage point functional.

    Parameters
    ----------
    members : tuple of MemberRepresenter
        In the order of :attr:`PointHistory.levels`.
    dictionaries : tuple of StageDictionary
        Each outer fold's stage dictionary, shared by the members.
    folds : ndarray of int
        The validation fold of each row.
    train_rows : tuple of ndarray of int
        Each outer fold's training rows, which its dictionary and fits read.
    history : PointHistory
        The stage history and the members' states.
    tuning : {"theorem", "appendix"}
        The penalty tuning.
    """

    members: tuple[MemberRepresenter, ...]
    dictionaries: tuple[StageDictionary, ...]
    folds: IntArray
    train_rows: tuple[IntArray, ...]
    history: PointHistory
    tuning: Literal["theorem", "appendix"]

    @property
    def kind(self) -> DictionaryKind:
        """The dictionary's kind, shared by every fold."""
        return self.dictionaries[0].kind

    def member(self, level: float) -> MemberRepresenter:
        """The member whose level is ``level``.

        Parameters
        ----------
        level : float
            An arm code or a policy component code.

        Returns
        -------
        MemberRepresenter
            That member.
        """
        return next(member for member in self.members if member.level == level)

    def evaluate(self, member: float, state: float | None = None) -> FloatArray:
        """The member's representer recomputed from the stored folds, fits and dictionaries.

        Each row reads the coefficients, scales and dictionary of the fold that held it out,
        so the result is the stored ``alpha`` (``state=None``) or ``at[state]`` bit for bit.

        Parameters
        ----------
        member : float
            The member's level.
        state : float or None
            ``None`` for the observed state, else the level of the intervention state.

        Returns
        -------
        ndarray of shape (n,)
            The representer at every row.
        """
        fits = {member: self.member(member).fits}
        request = (member, state)
        return _evaluate(self.dictionaries, fits, self.folds, self.history, [request])[request]

    def columns(self, fold: int, member: float, state: float | None, rows: IntArray) -> FloatArray:
        """The dictionary of ``fold`` at ``rows``, at the observed or an intervention state.

        Parameters
        ----------
        fold : int
            The outer fold whose dictionary is read.
        member : float
            The member whose cell multiplies the columns.
        state : float or None
            ``None`` for the observed state, else the level of the intervention state.
        rows : ndarray of int
            The rows, a block at a time: the dictionary is row-wise, so a block equals those
            rows of a whole evaluation.

        Returns
        -------
        ndarray of shape (len(rows), p)
            The columns, cell indicator included and unscaled.
        """
        return _columns(self.dictionaries[fold], self.history, member, state, rows)


def _columns(
    dictionary: StageDictionary,
    history: PointHistory,
    member: float,
    state: float | None,
    rows: IntArray,
    evaluated: dict[int, FloatArray] | None = None,
) -> FloatArray:
    """One fold's dictionary at ``rows``, cell included, at the observed or a member's state.

    ``evaluated`` keeps each history's evaluation of these rows, keyed by the history array's
    identity, so members whose states share one history (the arms) evaluate it once.
    """
    source = history.observed if state is None else history.states[state]
    q = None if evaluated is None else evaluated.get(id(source))
    if q is None:
        q = dictionary.evaluate(source[rows])
        if evaluated is not None:
            evaluated[id(source)] = q
    if state is None:
        return q * history.cells[member][rows][:, None]
    cell = history.cell_at(member, state)
    return q if cell is None else q * cell


def _bind_dictionaries(
    dictionaries: tuple[StageDictionary, ...], history: PointHistory, trains: list[IntArray]
) -> tuple[StageDictionary, ...]:
    """Share one observed history across folds and each private index with its representer."""
    observed = history.observed
    positions = tuple(c for c, flag in enumerate(dictionaries[0].continuous) if flag)
    source = support._Support(
        observed,
        observed.shape,
        observed.dtype.str,
        positions,
        tuple(support._column_digest(observed, c) for c in positions),
    )
    bound = []
    for fold, (dictionary, rows) in enumerate(zip(dictionaries, trains, strict=True)):
        if rows.base is not None:
            rows = trains[fold] = rows.copy()
        rows.flags.writeable = False
        knots = (
            support._Knots(source, rows, dictionary.n_train, support._rows_digest(rows))
            if positions
            else ()
        )
        bound.append(replace(dictionary, knots=knots, _metadata_only=False))
    return tuple(bound)


def _evaluate(
    dictionaries: tuple[StageDictionary, ...],
    fits: Mapping[float, tuple[DirectFit, ...]],
    folds: IntArray,
    history: PointHistory,
    requests: Sequence[tuple[float, float | None]],
) -> dict[tuple[float, float | None], FloatArray]:
    """The out-of-fold representer of each ``(member, state)``: each row from its fold.

    Each fold's held-out rows are read in blocks of :func:`~cleverly.riesz._moments.block_rows`
    rows, in row order, and each history is evaluated once per block for every request. The
    partition depends on ``p`` alone, so one request alone gives the same numbers bit for bit.
    """
    out = {request: np.zeros(history.observed.shape[0]) for request in requests}

    def evaluate_fold(fold: int) -> None:
        dictionary = dictionaries[fold]._working()
        test = np.flatnonzero(folds == fold)
        for block in row_blocks(test, block_rows(dictionary.n_columns)):
            evaluated: dict[int, FloatArray] = {}
            for member, state in requests:
                columns = _columns(dictionary, history, member, state, block, evaluated)
                out[member, state][block] = fits[member][fold].predict(columns)

    for fold in range(len(dictionaries)):
        evaluate_fold(fold)
    return out


@dataclass(frozen=True)
class _StageSource:
    """The members' dictionary on one outer fold's training rows, a block at a time.

    Each history is evaluated once per block for every member and state: an arm's history is
    the covariates at every state, so one evaluation serves every arm.
    """

    dictionary: StageDictionary
    history: PointHistory
    levels: tuple[float, ...]
    rows: IntArray
    keep: int

    @property
    def n(self) -> int:
        """The training rows."""
        return int(self.rows.shape[0])

    @property
    def p(self) -> int:
        """The dictionary's columns."""
        return int(self.dictionary.n_columns)

    @property
    def members(self) -> int:
        """The members fitted together: one per level."""
        return len(self.levels)

    @property
    def shared_observed(self) -> bool:
        """Whether every member reads one observed state: a policy's cell is ``seen``."""
        return bool(self.history.policy)

    def columns(self, local: IntArray) -> list[tuple[FloatArray, FloatArray]]:
        """Each member's dictionary at the observed and the intervention state."""
        rows = self.rows[local]
        evaluated: dict[int, FloatArray] = {}
        return [
            (
                _columns(self.dictionary, self.history, level, None, rows, evaluated),
                _columns(self.dictionary, self.history, level, level, rows, evaluated),
            )
            for level in self.levels
        ]

    def low_columns(self, local: IntArray) -> list[tuple[FloatArray, FloatArray]]:
        """Each member's appendix start ``b^low`` at both states (D13)."""
        rows = self.rows[local]
        history = self.history
        # Policy starts enter the weighted reduction without a cell multiplication.
        # Keep the row stride of the full helper's slice so the reduction order is
        # unchanged, even for an intercept alone. Only evaluate the retained terms.
        width = (
            self.dictionary.low_width
            if history.policy and self.dictionary._low_limit is not None
            else 0
        )
        intercept = None
        if self.keep == 1 and width > 1:
            ones = np.ones((len(rows), width))
            ones.flags.writeable = False
            intercept = ones[:, :1]
        out = []
        for level in self.levels:
            observed = self.dictionary.low_columns(history.observed[rows])[:, : self.keep]
            observed = observed * history.cells[level][rows][:, None]
            if intercept is not None:
                star = intercept
            elif self.keep < width:
                star = np.zeros((len(rows), width))[:, : self.keep]
                star[:] = self.dictionary.low_columns(history.states[level][rows])
            else:
                star = self.dictionary.low_columns(history.states[level][rows])[:, : self.keep]
            cell = history.cell_at(level, level)
            out.append((observed, star if cell is None else star * cell))
        return out


def stage_source(
    dictionary: StageDictionary,
    history: PointHistory,
    levels: Sequence[float],
    rows: IntArray,
) -> _StageSource:
    """The solver's view of the members' training rows (:func:`fit_members`'s ``source``).

    Parameters
    ----------
    dictionary : StageDictionary
        The outer fold's dictionary.
    history : PointHistory
        The stage history.
    levels : sequence of float
        The members' levels, in the order the fits come back.
    rows : ndarray of int
        The outer fold's training moment rows.

    Returns
    -------
    _StageSource
        ``n``, ``p``, ``members``, ``columns(rows)`` and ``low_columns(rows)`` over those rows.
    """
    return _StageSource(
        dictionary,
        history,
        tuple(float(level) for level in levels),
        np.asarray(rows, dtype=np.int64),
        low_size(dictionary.n_columns),
    )


def fit_point(
    data: CausalData,
    folds: Folds,
    strategy: DirectRiesz,
    history: PointHistory,
    dictionaries: tuple[StageDictionary, ...],
    *,
    seed: int | None,
) -> DirectRepresenter:
    """Fit every member's direct representer on each outer training fold.

    Parameters
    ----------
    data : CausalData
        The prepared data: weights and clusters.
    folds : Folds
        The outer folds, shared with the regression.
    strategy : DirectRiesz
        The tuning settings.
    history : PointHistory
        The stage history.
    dictionaries : tuple of StageDictionary
        Each fold's dictionary, from :func:`plan_dictionaries`.
    seed : int or None
        The draw's seed, from which each fold's inner folds are drawn. Every member of the
        stage shares them, so relabelling the arms or reordering the policies relabels the
        representers and changes nothing else (X155-F3).

    Returns
    -------
    DirectRepresenter
        Every member's out-of-fold representer at every state of the group.

    Raises
    ------
    DataError
        When a member's minimum-distance problem on an outer training fold has no minimizer
        at its chosen penalty, or none at any penalty of the grid on an inner fold
        (:func:`~cleverly.riesz.min_distance.bounded`).

    Warns
    -----
    ConvergenceWarning
        When a member's solve at the chosen penalty reaches
        :data:`~cleverly.riesz.min_distance.MAX_SWEEPS`, and the engine then withholds the
        interval (``riesz_score_unsolved``). If only a penalty-search solve reaches the
        limit, the warning alone does not withhold inference.
    """
    weights = np.asarray(data.weights, dtype=float)
    units = np.arange(data.n) if data.cluster is None else np.asarray(data.cluster, dtype=np.int64)
    assignment = np.asarray(folds.assignment, dtype=int)
    fits: dict[float, list[DirectFit]] = {level: [] for level in history.levels}
    trains = _moment_trains(folds, positive_rows(weights), 0)
    dictionaries = _bind_dictionaries(dictionaries, history, trains)
    stage = StageName(0, 1)
    c3 = 0.1 if strategy.c3 is None else float(strategy.c3)
    max_iter = 10 if strategy.max_iter is None else int(strategy.max_iter)

    def solve_fold(fold: int, rows: IntArray) -> None:
        dictionary = dictionaries[fold]._working(strategy.tuning)
        fitted = fit_members(
            stage_source(dictionary, history, history.levels, rows),
            weights[rows],
            units[rows],
            penalty=strategy.penalty,
            tuning=strategy.tuning,
            c2=float(strategy.c2),
            c3=c3,
            max_iter=max_iter,
            inner_folds=int(strategy.inner_folds),
            rng=np.random.default_rng([0 if seed is None else int(seed), fold]),
            where=[f"{stage.text(label)}, outer fold {fold}" for label in history.labels],
        )
        for level, fit in zip(history.levels, fitted, strict=True):
            fits[level].append(fit)

    for fold, rows in enumerate(trains):
        solve_fold(fold, rows)
    for level, label in zip(history.levels, history.labels, strict=True):
        unsolved = [fold for fold, fit in enumerate(fits[level]) if not fit.converged]
        if unsolved:
            _warn(
                f"the direct representer of {stage.text(label)} reached {MAX_SWEEPS:,} "
                "coordinate-descent sweeps without meeting its stopping rule at the chosen "
                f"penalty of outer fold(s) {unsolved}. The point estimate stands; its "
                "interval, p-value and band are withheld (riesz_score_unsolved).",
                ConvergenceWarning,
                stacklevel=2,
            )
        searching = [
            fold
            for fold, fit in enumerate(fits[level])
            if fit.converged and not fit.selection_converged
        ]
        if searching:
            _warn(
                f"the penalty search of the direct representer of {stage.text(label)} reached "
                f"{MAX_SWEEPS:,} coordinate-descent sweeps on an inner fold of outer fold(s) "
                f"{searching}, so a held-out loss of the search reads an unfinished solve. "
                "The chosen penalty's representer is solved on the whole fold. "
                "This warning alone does not withhold inference.",
                ConvergenceWarning,
                stacklevel=2,
            )
    stored = {level: tuple(fits[level]) for level in history.levels}
    requests = [(level, state) for level in history.levels for state in (None, *history.levels)]
    values = _evaluate(dictionaries, stored, assignment, history, requests)
    members = [
        MemberRepresenter(
            level,
            label,
            values[level, None],
            {state: values[level, state] for state in history.levels},
            stored[level],
        )
        for level, label in zip(history.levels, history.labels, strict=True)
    ]
    return DirectRepresenter(
        members=tuple(members),
        dictionaries=dictionaries,
        folds=assignment.copy(),
        train_rows=tuple(trains),
        history=history,
        tuning=strategy.tuning,
    )
