r"""The width of each in-sample regression of a longitudinal fit.

A longitudinal estimate reads several regressions, each fitted on its own rows: the node-:math:`t`
regression of a plan sees only the rows that followed the plan and stayed observed through
:math:`t`. The residuals of each one shrink by about its own columns per row
(:mod:`cleverly._design_width`), and the losses add over the nodes to at most
:math:`\max_t d_t / m_K`. So each regression is compared with the limit on the rows that fitted
it, and an estimate is as wide as the widest regression it reads.

A logistic regression also counts events. The share of its residual variance that the fit absorbs
is about :math:`d/K`, with :math:`K` the Kish size of :math:`w p (1 - p)`, and
:math:`K \gtrsim 4E` with :math:`E` the Kish size of the rarer outcome. The bound reads the
outcome and no fitted risk of the regression it judges.

The fit functions report to the :class:`WidthLog` in scope as they fit, so a count is of the rows,
the weights, the target and the design that the learner was handed. :meth:`NodeWidths.of` then
returns every ratio past its limit that one estimate reads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._design_width import (
    _TOLERANCE,
    DesignColumns,
    WidthUnit,
    _Candidate,
    _kish,
    design_columns,
)

if TYPE_CHECKING:
    from .._typing import BoolArray, FloatArray
    from .data import LongitudinalData
    from .regimen import Plan

__all__ = [
    "NodeRatio",
    "NodeWidths",
    "Role",
    "WidthLog",
    "event_units",
    "logging_widths",
    "width_log",
]

#: What a regression models. ``"outcome"``: one node of an iterated mean, or the outcome model of
#: a parametric g-formula. ``"hazard"``: one node's hazard, or the pooled one.
#: ``"continuation"``: the later hazards given an earlier node's history. ``"covariate"`` and
#: ``"treatment"``: the other models of a parametric g-formula.
Role = Literal["outcome", "hazard", "continuation", "covariate", "treatment"]


@dataclass(frozen=True)
class NodeRatio:
    """One ratio of one regression, with the estimates that read it.

    Parameters
    ----------
    role : str
        What the regression models, a :data:`Role`.
    plan : str or None
        The plan whose estimates read it. ``None`` when every plan does.
    cause : str or None
        The cause it models, ``None`` without competing causes.
    horizon : int or None
        The horizon whose estimates read it. ``None`` when every horizon from ``visit`` on does.
    visit : int or None
        The node that fits it, counted from one. ``None`` for a fit pooled over the nodes.
    ratio : _Candidate
        The columns, the units and the limit.
    lower_bound : bool
        Whether the learner may fit more columns than counted.
    """

    role: Role
    plan: str | None
    cause: str | None
    horizon: int | None
    visit: int | None
    ratio: _Candidate
    lower_bound: bool = False

    @property
    def past(self) -> bool:
        """Whether the ratio is past its limit."""
        return self.ratio.excess > 1.0 + _TOLERANCE

    def read_by(self, plans: Iterable[str], causes: Iterable[str | None], horizon: int) -> bool:
        """Whether an estimate over ``plans`` and ``causes`` at ``horizon`` reads it.

        An iterated-mean regression belongs to one plan, cause and horizon. A hazard is shared by
        the plans, and the incidence of one cause reads the hazards of all. An estimate at horizon
        ``h`` reads the hazards of nodes ``1..h`` and the continuations of nodes ``1..h - 1``,
        which hold the visits after their node.
        """
        if self.plan is not None and self.plan not in plans:
            return False
        if self.horizon is not None:
            return self.horizon == horizon and self.cause in causes
        if self.visit is None:
            return True
        return self.visit < horizon if self.role == "continuation" else self.visit <= horizon


@dataclass(frozen=True)
class NodeWidths:
    """Every ratio of an in-sample longitudinal fit.

    Parameters
    ----------
    ratios : tuple of NodeRatio
        The ratios, in the order the regressions were fitted.
    unread : str or None, default None
        The name of the error that kept a width from being read, or ``None``.
    """

    ratios: tuple[NodeRatio, ...] = ()
    unread: str | None = None

    def read(
        self, plans: Iterable[str], causes: Iterable[str | None], horizon: int
    ) -> tuple[NodeRatio, ...]:
        """Every ratio that an estimate reads.

        Parameters
        ----------
        plans : iterable of str
            The labels of the plans of the estimate.
        causes : iterable of str or None
            Its causes, ``(None,)`` without competing causes.
        horizon : int
            Its horizon.

        Returns
        -------
        tuple of NodeRatio
            In the order of the fits.
        """
        plans, causes = frozenset(plans), frozenset(causes)
        return tuple(item for item in self.ratios if item.read_by(plans, causes, horizon))

    def of(
        self, plans: Iterable[str], causes: Iterable[str | None], horizon: int
    ) -> tuple[NodeRatio, ...]:
        """Every ratio past its limit that an estimate reads (:meth:`read`)."""
        return tuple(item for item in self.read(plans, causes, horizon) if item.past)


# --------------------------------------------------------------------------------- the units


def event_units(mass: FloatArray, weights: FloatArray) -> float:
    r"""The effective count of one class of an outcome.

    With one row a person it is :math:`(\sum_i w_i y_i)^2 / \sum_i w_i^2 y_i`, the Kish size of
    the rows of the class. ``y`` may be a prediction in ``[0, 1]``. A person whose rows hold more
    of the class than one weight counts once.

    Parameters
    ----------
    mass : FloatArray
        ``(n,)`` the sum of ``w y`` over the rows of each person.
    weights : FloatArray
        ``(n,)`` the weight of each person.

    Returns
    -------
    float
        The count, zero when no row holds the class.
    """
    squares = float(np.sum(mass * np.maximum(weights, mass)))
    return float(mass.sum()) ** 2 / squares if squares > 0.0 else 0.0


def _rarest(target: FloatArray, weights: FloatArray, person: FloatArray, *, codes: bool) -> float:
    """The smallest :func:`event_units` over the classes present in ``target``."""
    classes = (
        [np.asarray(target == code, dtype=float) for code in np.unique(target[weights > 0.0])]
        if codes
        else [np.clip(target, 0.0, 1.0), 1.0 - np.clip(target, 0.0, 1.0)]
    )
    return min(event_units((weights * share).sum(axis=1), person) for share in classes)


class WidthLog:
    """Where the fit functions of one in-sample fit report their regressions.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The plans of the fit.
    transformed : bool, default False
        Whether the regressions before the last node have a transformed outcome, which has no
        events (the sequentially doubly robust recursion).
    """

    def __init__(
        self, data: LongitudinalData, plans: Sequence[Plan], *, transformed: bool = False
    ) -> None:
        self.data = data
        self.plans = {plan.label: plan for plan in plans}
        self.transformed = transformed
        self.binary = data.family == "binomial"
        self.unread: str | None = None
        self._found: dict[tuple[Any, ...], tuple[NodeRatio, ...]] = {}
        self._differ: dict[Any, bool] = {}
        groups = data.cluster if data.replicates is None else data.replicates.groups
        self._codes = (
            None
            if groups is None
            else np.unique(np.asarray(groups), return_inverse=True)[1].reshape(-1)
        )

    @property
    def widths(self) -> NodeWidths:
        """What was reported."""
        return NodeWidths(
            tuple(item for found in self._found.values() for item in found), self.unread
        )

    # ------------------------------------------------------------------------- the reports

    def outcome_node(
        self,
        plan: Plan,
        cause: str | None,
        horizon: int,
        visit: int,
        *,
        learner: Any,
        columns: int,
        rows: BoolArray,
        target: FloatArray,
    ) -> None:
        """Report node ``visit`` of an iterated mean, with its target before any node bound."""

        def read() -> Iterator[NodeRatio]:
            # A plan with a policy node draws its arms again, so its rows show no share to test.
            arms = (
                None
                if plan.has_policy
                else [plan.masks(self.data).following(node) for node in range(1, visit + 1)]
            )
            yield from self._ratios(
                "outcome",
                learner,
                columns,
                blocks=self._outcome_blocks(plan, visit),
                weights=np.where(rows, self.data.weights, 0.0)[:, None],
                target=(
                    target if self.binary and (visit == horizon or not self.transformed) else None
                ),
                arms=("plan", plan.label, visit, arms),
                key=(plan.label, cause, horizon, visit),
                plans=(plan,),
            )

        self._report(("outcome", plan.label, cause, horizon, visit), learner, read)

    def hazard(
        self,
        cause: str | None,
        visit: int | None,
        *,
        learner: Any,
        columns: int,
        rows: BoolArray,
        target: FloatArray,
    ) -> None:
        """Report one cause's hazard at node ``visit``, or over every node for ``None``.

        ``rows`` and ``target`` are ``(n,)`` at a node and ``(n, T)`` for the pooled fit.
        """

        def read() -> Iterator[NodeRatio]:
            last = self.data.n_times if visit is None else visit
            yield from self._ratios(
                "hazard",
                learner,
                columns,
                blocks=self._history_blocks(last),
                weights=np.where(rows, self.data.weights[:, None], 0.0)
                if rows.ndim == 2
                else np.where(rows, self.data.weights, 0.0)[:, None],
                target=target,
                arms=("levels", None, last, self._level_arms(last)),
                key=(None, cause, None, visit),
                plans=tuple(self.plans.values()),
            )

        self._report(("hazard", cause, visit), learner, read)

    def continuation(
        self,
        plan: str,
        cause: str | None,
        visit: int,
        *,
        learner: Any,
        columns: int,
        weights: FloatArray,
        target: FloatArray,
    ) -> None:
        """Report the continuation of node ``visit``, with its ``(n, S)`` weights and fractions.

        ``columns`` counts one indicator per later node, of which one repeats the intercept.
        """

        def read() -> Iterator[NodeRatio]:
            own = self.plans[plan]
            arms = (
                None
                if own.has_policy
                else [own.masks(self.data).at_risk(node) for node in range(1, visit + 2)]
            )
            yield from self._ratios(
                "continuation",
                learner,
                columns - 1,
                blocks=self._outcome_blocks(own, visit),
                weights=weights,
                target=target,
                arms=("continuation", plan, visit, arms),
                key=(plan, cause, None, visit),
                plans=(own,),
            )

        self._report(("continuation", plan, cause, visit), learner, read)

    def model(
        self,
        role: Role,
        visit: int,
        name: str | None,
        *,
        learner: Any,
        columns: int,
        weights: FloatArray,
        target: FloatArray | None,
        blocks: tuple[int, ...],
        plans: Sequence[Plan] | None = None,
    ) -> None:
        """Report one conditional model of a parametric g-formula.

        ``target`` holds class codes, or ``None`` for a model with no classes. ``plans`` are the
        plans whose curve reads the model's score, ``None`` for all.
        """

        def read() -> Iterator[NodeRatio]:
            for own in (None,) if plans is None else plans:
                yield from self._ratios(
                    role,
                    learner,
                    columns,
                    blocks=blocks,
                    weights=weights[:, None],
                    target=target,
                    codes=True,
                    arms=("levels", None, visit, self._level_arms(visit)),
                    key=(None if own is None else own.label, None, None, visit),
                    plans=tuple(self.plans.values()) if own is None else (own,),
                )

        self._report((role, visit, name), learner, read)

    def _report(
        self, key: tuple[Any, ...], learner: Any, read: Callable[[], Iterator[NodeRatio]]
    ) -> None:
        """File the ratios of one regression. An error is kept and never reaches the fit."""
        from .._support import donsker

        try:
            # A learner outside the Donsker classes has a reason of its own.
            if donsker(learner):
                self._found[key] = tuple(read())
        except Exception as error:
            self.unread = type(error).__name__

    # -------------------------------------------------------------------------- the ratios

    def _outcome_blocks(self, plan: Plan, visit: int) -> tuple[int, ...]:
        """The nodes whose treatment block the outcome design at ``visit`` holds."""
        from .sequential import outcome_block_nodes

        return outcome_block_nodes(self.data, plan, visit)

    def _history_blocks(self, visit: int) -> tuple[int, ...]:
        """The nodes whose treatment block the hazard design at ``visit`` holds."""
        first = self.data.window_arm_start(visit)
        return tuple(node for node in range(first, visit + 1) if not self.data.is_held_node(node))

    def _block_columns(self, nodes: Sequence[int]) -> int:
        return sum(self.data.treatment_block_width(node) for node in nodes)

    def _level_arms(self, last: int) -> list[BoolArray] | None:
        """The rows at risk at each node through ``last``, by the level of its treatment."""
        data = self.data
        if self._codes is None:
            return None
        arms: list[BoolArray] = []
        for node in range(1, last + 1):
            if data.node_kind(node) != "categorical":
                return None
            at_risk = data.uncensored_through(node) & data.event_free_through(node - 1)
            own = 0 if data.is_held_node(node) else node - 1
            codes = data.treatment[:, own]
            arms.extend(
                at_risk & (codes == code) for code in range(len(data.treatment_levels[own]))
            )
        return arms

    def _shares_differ(self, name: tuple[Any, ...], arms: Sequence[BoolArray] | None) -> bool:
        """Whether the fitted rows are shared unevenly between clusters (the cluster gate).

        The indicators are tested over every row of the data: on the fitted rows alone the last
        one is constant, and a site that closed before the visit would not show.
        """
        from ..inference.cluster import arms_vary_by_cluster

        if arms is None:
            return True
        if name not in self._differ:
            assert self._codes is not None
            sizes = np.bincount(self._codes).astype(float)
            self._differ[name] = arms_vary_by_cluster(arms, self._codes, sizes)
        return self._differ[name]

    def _ratios(
        self,
        role: Role,
        learner: Any,
        columns: int,
        *,
        blocks: Sequence[int],
        weights: FloatArray,
        target: FloatArray | None,
        arms: tuple[str, str | None, int, Sequence[BoolArray] | None],
        key: tuple[str | None, str | None, int | None, int | None],
        plans: Sequence[Plan],
        codes: bool = False,
    ) -> Iterator[NodeRatio]:
        """Every ratio of one regression, from its ``(n, S)`` weights, zero off its rows."""
        from .._support_rows import CLUSTER_WIDTH_CAP, DESIGN_WIDTH_LIMIT

        treatment = self._block_columns(blocks)
        # The product of two indicators is zero within the block of one node only.
        indicators = len(blocks) == 1 and self.data.node_kind(blocks[0]) == "categorical"
        design: DesignColumns = design_columns(learner, columns, treatment, indicators=indicators)
        weights = np.where(weights > 0.0, weights, 0.0)
        stacked = weights.shape[1] > 1
        person = weights.sum(axis=1)
        group = "plan" if role in ("outcome", "continuation") and key[0] is not None else "risk"

        def ratio(count: int, units: float, unit: str, limit: float, plan: str | None) -> NodeRatio:
            candidate = _Candidate(count, units, _unit(unit), limit)
            return NodeRatio(role, plan, *key[1:], candidate, design.lower_bound)

        def sizes(mass: FloatArray, count: int, plan: str | None, within: str) -> Iterator[Any]:
            by_row = True
            if self._codes is not None:
                differ = self._shares_differ(arms[:3], arms[3])
                by_row = not differ
                yield ratio(
                    count,
                    _kish(np.bincount(self._codes, weights=mass)),
                    f"{within}_clusters" if differ else f"{within}_equal_clusters",
                    DESIGN_WIDTH_LIMIT if differ else CLUSTER_WIDTH_CAP,
                    plan,
                )
            if by_row:
                unit = "persons" if stacked and within == group else f"{within}_rows"
                yield ratio(count, _kish(mass), unit, DESIGN_WIDTH_LIMIT, plan)

        yield from sizes(person, design.total, key[0], group)
        if design.treatment_products and treatment:
            for plan in plans:
                found = [
                    item
                    for cell in self._plan_cells(plan, blocks, weights, key[3])
                    for item in sizes(cell, design.within_arm, plan.label, "level")
                ]
                # The smallest combination of levels governs each unit.
                for unit in dict.fromkeys(item.ratio.unit for item in found):
                    yield max(
                        (item for item in found if item.ratio.unit == unit),
                        key=lambda item: item.ratio.excess,
                    )
        if target is not None:
            shaped = target if target.ndim == 2 else target[:, None]
            rarest = _rarest(shaped, weights, weights.max(axis=1), codes=codes)
            yield ratio(design.total, 4.0 * rarest, "events", DESIGN_WIDTH_LIMIT, key[0])

    def _plan_cells(
        self, plan: Plan, blocks: Sequence[int], weights: FloatArray, visit: int | None
    ) -> Iterator[FloatArray]:
        """The mass of each person on ``plan``, by combination of its levels at policy nodes.

        A learner with treatment products fits columns of its own to each combination. The nodes
        are those whose blocks the design holds. A dose has no levels to split by.
        """
        data = self.data
        masks = plan.masks(data)
        # A pooled fit holds one column a visit, and every other fit the rows of its own visit.
        followed = masks.followed[:, 1:] if visit is None else masks.followed[:, [visit]]
        mass = np.where(followed, weights, 0.0).sum(axis=1)
        split = [
            data.treatment[:, node - 1]
            for node in blocks
            if plan.is_policy_node(node) and data.node_kind(node) == "categorical"
        ]
        if not split:
            yield mass
            return
        table = np.nan_to_num(np.column_stack(split), nan=-1.0)
        _, cell = np.unique(table, axis=0, return_inverse=True)
        for code in range(int(cell.max()) + 1):
            part = np.where(cell.reshape(-1) == code, mass, 0.0)
            if part.any():
                yield part


def _unit(name: str) -> WidthUnit:
    return name  # type: ignore[return-value]


# ---------------------------------------------------------------------------------- the scope


_LOG: ContextVar[WidthLog | None] = ContextVar("cleverly_node_widths", default=None)


def width_log() -> WidthLog | None:
    """The log of the fit in scope, or ``None`` when no width is read.

    An in-sample recursion runs in the process of its fit, so no log crosses to a worker.
    """
    return _LOG.get()


@contextmanager
def logging_widths(log: WidthLog | None) -> Iterator[None]:
    """Report the regressions fitted in this block to ``log``.

    Parameters
    ----------
    log : WidthLog or None
        The log, or ``None`` to read no width, also inside an outer block.

    Yields
    ------
    None
        Nothing.
    """
    token = _LOG.set(log)
    try:
        yield
    finally:
        _LOG.reset(token)
