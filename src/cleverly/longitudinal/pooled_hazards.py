"""One censoring regression pooled over every node, as ``survtmle`` fits it.

``hazard_pooling="pooled"`` replaces the censoring model of each node with one regression
over every at-risk ``(unit, node)`` row.  The pooled design is the node's design plus one
numeric column that holds the node's grid time, as ``survtmle``'s ``glm.ctime`` reads ``t``.
A linear time column is invariant to a constant offset, because the intercept absorbs it.

Under ``survival_model="hazard"`` each cause's pseudo-hazard is pooled the same way.  Its rows
are the units at risk at a node with no event of an earlier cause there, stacked over every
node, and the same time column enters the design.

Every node's design must have the same columns, so the option needs one baseline treatment
and no time-varying covariate.  A unit keeps its fold at every node, so its stacked rows are
never split between a training fold and its held-out fold.  A node whose retention the design
declares known keeps the declared value, and its rows stay out of the pooled fit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray, Learner
from ..estimators._nuisance import cross_fit_predictions
from ..exceptions import CapabilityError, Refusal, RefusalReason
from ..learners.crossfit import Folds
from ..learners.super_learner import SuperLearnerDiagnostics
from .data import LongitudinalData
from .regimen import Plan

__all__ = [
    "HAZARD_POOLINGS",
    "HazardPooling",
    "PooledCensoring",
    "check_hazard_pooling",
    "fit_pooled_censoring",
    "hazard_pooled_mtp_refusal",
    "node_time",
    "refuse_pooled_designs",
    "stacked_design",
]

HazardPooling = Literal["node", "pooled"]

#: The accepted values of ``hazard_pooling=``.
HAZARD_POOLINGS: Final[tuple[str, ...]] = ("node", "pooled")


def check_hazard_pooling(hazard_pooling: str) -> None:
    """Refuse a ``hazard_pooling`` that is not ``"node"`` or ``"pooled"``.

    Parameters
    ----------
    hazard_pooling : str
        The declared pooling.

    Raises
    ------
    ValueError
        When the value is not one of :data:`HAZARD_POOLINGS`.
    """
    if hazard_pooling not in HAZARD_POOLINGS:
        raise ValueError(f"hazard_pooling must be 'node' or 'pooled'; got {hazard_pooling!r}")


def refuse_pooled_designs(data: LongitudinalData, mtp: Sequence[str] = ()) -> None:
    """Refuse a pooled fit on a design whose node designs differ, or beside a hazard policy.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    mtp : sequence of str, default ()
        The labels of the modified treatment policy regimens of a ``survival_model="hazard"``
        fit, empty on every other fit.  The pooled hazard fit builds no design at a shifted
        dose, so the first one is refused (H24).

    Raises
    ------
    CapabilityError
        When the design has a treatment decision at more than one node, covariates
        measured at a node after the first, or a node-1 covariate block under
        ``markov_order=``, so its node designs have different columns, or when ``mtp`` names a
        regimen.
    """
    reasons = []
    if not data.treatment_held and data.n_times > 1:
        reasons.append(f"a treatment decision at each of its {data.n_times} nodes")
    # A block at node 1 precedes the first decision and enters every node's design alike
    # (``history_design`` reads ``L_1`` at every node), so only a later block is refused.
    if any(names for names in data.time_varying_names[1:]):
        reasons.append("time-varying covariates")
    elif data.markov_order is not None and data.time_varying_names[0]:
        # Under ``markov_order=`` the window drops ``L_1`` from the nodes past ``k + 1``, so a
        # node-1 block alone also gives the nodes designs of different widths.
        reasons.append(
            f"a node-1 covariate block that the Markov order {data.markov_order} window "
            "leaves out of the later nodes"
        )
    if reasons:
        raise CapabilityError(
            "hazard_pooling='pooled' fits one regression over every node, so every node needs "
            f"the same design. This design has {' and '.join(reasons)}, so its node designs "
            "differ.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Use hazard_pooling='node'.",
        )
    if mtp:
        raise CapabilityError.from_refusal(hazard_pooled_mtp_refusal(mtp[0]))


def hazard_pooled_mtp_refusal(label: str) -> Refusal:
    """The refusal of pooled hazards beside a modified treatment policy regimen (H24).

    Parameters
    ----------
    label : str
        The policy regimen's label.

    Returns
    -------
    Refusal
        An ``api_redirection``.
    """
    return Refusal(
        RefusalReason.API_REDIRECTION,
        f"hazard_pooling='pooled' cannot take the modified treatment policy {label!r}. "
        "The pooled hazard fit predicts every regimen at its plan's treatment values "
        "and builds no design at a shifted dose.",
        "Set hazard_pooling='node', which predicts each shifted dose from its own design.",
    )


def node_time(data: LongitudinalData, time: int) -> float:
    """The grid time of node ``time``: the grid value, or the node index without a grid.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    time : int
        The node, counted from one.

    Returns
    -------
    float
        ``time_grid[time - 1]`` on a container with a grid, else ``time``.
    """
    if data.time_grid is not None:
        return float(data.time_grid[time - 1])
    return float(time)


@dataclass(frozen=True)
class PooledCensoring:
    """The pooled censoring model's out-of-fold retention at each pooled node.

    Parameters
    ----------
    nodes : tuple of int
        The pooled nodes, counted from one.
    by_plan : dict of int to dict of str to FloatArray
        Per node, the ``(n,)`` retention at each plan's arms.
    observed : dict of int to FloatArray
        Per node, the ``(n,)`` retention at the observed arms.
    diagnostics : tuple of SuperLearnerDiagnostics
        The pooled fit's diagnostics, one per fold.
    constant_folds : tuple of int
        The folds whose training rows hold one retention value.
    """

    nodes: tuple[int, ...]
    by_plan: dict[int, dict[str, FloatArray]]
    observed: dict[int, FloatArray]
    diagnostics: tuple[SuperLearnerDiagnostics, ...]
    constant_folds: tuple[int, ...]


#: Rows per block of :meth:`StackedRows.rows`.
_GATHER_ROWS: Final = 65_536


class StackedRows:
    """``(n * T, w + 1)`` node designs stacked node-major, built for the rows asked.

    Every pooled node has the same design (:func:`refuse_pooled_designs`), so the stack is one
    ``(n, w)`` node design repeated with the grid time as the last column.  Row
    ``j * n + i`` is unit ``i`` at ``nodes[j]``.  :meth:`rows` returns, byte for byte and in
    the same memory order, what indexing the materialised stack returns, so a cross-fitted
    fit builds one fold's rows at a time instead of every plan holding a whole stack.

    Parameters
    ----------
    design : FloatArray
        ``(n, w)`` design of every pooled node.
    times : FloatArray
        ``(T,)`` grid time of each pooled node.
    """

    __slots__ = ("design", "times")

    #: Rows per prediction call: :func:`~cleverly.estimators._nuisance.cross_fit_companion`
    #: predicts a stack in blocks of this many rows (each built by :meth:`block` or
    #: :meth:`rows`), so a single-fold fit never holds a whole ``(n T, w + 1)`` stack (X137
    #: part 2b, residual (c) of X168-F5).  Each row's prediction is the whole stack's when
    #: the learner's numerical library runs one thread; one that splits rows among threads by
    #: row count can move a row in its last digit (``cleverly.learners._threads``).
    predict_block: Final = 65_536

    def __init__(self, design: FloatArray, times: FloatArray) -> None:
        self.design = design
        self.times = times

    @property
    def shape(self) -> tuple[int, int]:
        """``(n * T, w + 1)`` of the stack this stands for."""
        n, width = self.design.shape
        return (n * self.times.size, width + 1)

    def _order(self) -> Literal["C", "F"]:
        """The memory order :func:`numpy.vstack` gives the stack: F when the node design is."""
        fortran = self.design.flags.f_contiguous and not self.design.flags.c_contiguous
        return "F" if fortran else "C"

    def block(self, start: int, stop: int) -> FloatArray:
        """Rows ``start`` to ``stop`` of the whole stack, as a new array in its memory order.

        Each row holds the bytes of ``rows(None)[start:stop]``, laid out as :meth:`rows`
        lays out the whole stack, so a learner that predicts row by row returns what it
        returns on the whole stack.

        Parameters
        ----------
        start, stop : int
            The stack's rows, ``0 <= start < stop <= n * T``.

        Returns
        -------
        FloatArray
            ``(stop - start, w + 1)``.
        """
        n, width = self.design.shape
        out = np.empty((stop - start, width + 1), dtype=float, order=self._order())
        first, last = start // n, (stop - 1) // n
        for position in range(first, last + 1):
            low = max(start, position * n)
            high = min(stop, (position + 1) * n)
            out[low - start : high - start, :width] = self.design[
                low - position * n : high - position * n
            ]
            out[low - start : high - start, width] = self.times[position]
        return out

    def rows(self, index: IntArray | None = None) -> FloatArray:
        """The stack at ``index``, or the whole stack for ``None``.

        Parameters
        ----------
        index : IntArray or None
            Row positions in the stack, or a boolean mask over its rows.

        Returns
        -------
        FloatArray
            A new C-ordered ``(len(index), w + 1)`` matrix, as fancy indexing returns; for
            ``None`` the stack in the memory order :func:`numpy.vstack` gives it.
        """
        n, width = self.design.shape
        if index is None:
            # One array filled block by block, in the order ``np.vstack`` of the node blocks
            # gives (F when the node design is F-ordered), so the whole stack is held once.
            whole = np.empty(self.shape, dtype=float, order=self._order())
            for position, time in enumerate(self.times):
                whole[position * n : (position + 1) * n, :width] = self.design
                whole[position * n : (position + 1) * n, width] = time
            return whole
        index = np.asarray(index)
        if index.dtype == bool:
            index = np.flatnonzero(index)
        out = np.empty((index.size, width + 1), dtype=float)
        # In blocks, so that gathering the node design's rows holds one block's copy at a time.
        for start in range(0, index.size, _GATHER_ROWS):
            block = index[start : start + _GATHER_ROWS]
            out[start : start + block.size, :width] = self.design[block % n]
            out[start : start + block.size, width] = self.times[block // n]
        return out


def stacked_design(
    data: LongitudinalData, nodes: Sequence[int], plan: Plan | None = None
) -> StackedRows:
    """``(n * len(nodes), p + 1)`` node designs stacked by node, with the grid time last.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    nodes : sequence of int
        The pooled nodes, counted from one.
    plan : Plan or None
        The plan whose arms set the treatment blocks, or ``None`` for the observed arms.

    Returns
    -------
    StackedRows
        Node ``nodes[j]``'s rows occupy rows ``j * n`` to ``(j + 1) * n``.
    """
    treatment = None if plan is None else plan.values
    design = data.history_design(nodes[0], treatment=treatment, include_current=True)
    if len(nodes) > 1:
        # One design stands for every node only where every node has the same design, which
        # :func:`refuse_pooled_designs` makes sure of; the last node is checked against it.
        last = data.history_design(nodes[-1], treatment=treatment, include_current=True)
        if last.shape != design.shape or not np.array_equal(last, design):
            raise RuntimeError(
                f"the pooled nodes {nodes[0]} and {nodes[-1]} have different designs; "
                "refuse_pooled_designs should have refused this panel"
            )
        del last
    times = np.array([node_time(data, time) for time in nodes], dtype=float)
    return StackedRows(design, times)


def fit_pooled_censoring(
    data: LongitudinalData,
    plans: Sequence[Plan],
    nodes: Sequence[int],
    at_risk: dict[int, BoolArray],
    *,
    learner: Learner,
    folds: Folds,
    n_jobs: int = 1,
    target: BoolArray | None = None,
) -> PooledCensoring:
    """Fit one retention model over the at-risk rows of ``nodes``, out of fold.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The resolved plans.
    nodes : sequence of int
        The nodes whose retention the fit estimates, counted from one.
    at_risk : dict of int to BoolArray
        Per node, the rows at risk of censoring there.
    learner : Learner
        The censoring learner.
    folds : Folds
        The unit-level split.  Each unit keeps its fold at every node.
    n_jobs : int
        Parallel jobs.
    target : BoolArray or None
        The ``(n, T)`` retention indicator the model fits, ``None`` for
        :attr:`~cleverly.longitudinal.data.LongitudinalData.uncensored`.  A fit that
        eliminates competing causes passes the censoring-only indicator for the censoring
        factor and the composite for the competing factor.

    Returns
    -------
    PooledCensoring
        The out-of-fold retention at each node.
    """
    nodes = tuple(nodes)
    count = len(nodes)
    kept = data.uncensored if target is None else target
    stayed = np.concatenate(
        [np.where(at_risk[t], kept[:, t - 1].astype(float), 0.0) for t in nodes]
    )
    fit_mask = np.concatenate([at_risk[t] for t in nodes])
    stacked_folds = Folds(np.tile(folds.assignment, count), folds.n_folds)
    groups = None if data.cluster is None else np.tile(data.cluster, count)
    observed_key = "\0observed_censoring"
    designs = {plan.label: stacked_design(data, nodes, plan) for plan in plans}
    designs[observed_key] = stacked_design(data, nodes)
    constant: list[int] = []
    predictions, diagnostics = cross_fit_predictions(
        learner,
        designs[observed_key],
        stayed,
        np.tile(data.weights, count),
        stacked_folds,
        task="classification",
        predict_designs=designs,
        fit_mask=fit_mask,
        groups=groups,
        # The panel unit of each stacked record: a share refit keeps or drops a unit at every
        # node alike.
        units=np.tile(np.arange(data.n, dtype=np.int64), count),
        clip=(0.0, 1.0),
        n_jobs=n_jobs,
        constant_folds=constant,
    )
    n = data.n
    by_plan: dict[int, dict[str, FloatArray]] = {}
    observed: dict[int, FloatArray] = {}
    for position, time in enumerate(nodes):
        rows = slice(position * n, (position + 1) * n)
        by_plan[time] = {
            plan.label: np.asarray(predictions[plan.label][rows], dtype=float) for plan in plans
        }
        observed[time] = np.asarray(predictions[observed_key][rows], dtype=float)
    return PooledCensoring(nodes, by_plan, observed, tuple(diagnostics), tuple(sorted(constant)))
