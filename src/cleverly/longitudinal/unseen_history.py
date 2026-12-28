r"""The share of a policy's population in treatment histories that no follower of it has.

A policy, or an odds tilt, can send a unit with treatment history :math:`h` to a level :math:`a`
that no unit following the plan received after :math:`h`.  The outcome model then extrapolates,
and no residual of the influence curve sees its error there.  This module measures how far such an
error moves the estimate: by the share of the policy's population that is there, or by the signed
terms of a fitted tilt below.

**The share.**  At node :math:`k` let :math:`W_{i,k-1}` be the fit's cumulative weight of unit
:math:`i` through the node before, without its bound and without a ratio trim, and :math:`q_k` the
plan's density.  The share through node :math:`t` is

.. math::

    U(t) = \frac1n \sum_i w_i \sum_{k \le t} W_{i,k-1}
        \sum_a q_k(a \mid H_i)\, 1\{\text{no follower holds } (h_i, a)\},

over the units at risk at :math:`k`.  The weights turn the units that hold a history into the
policy's own population, and they are what multiplies an error of the prediction in the fit.  An
estimate moves by about :math:`U(t)` times the error when the treatment and censoring models are
right.  A history that was counted has no holders at the next node, so nothing counts twice.

**A tilt of a fitted treatment model** has a second term, because the influence function also
reads the treatment that each unit received.  With factors :math:`\delta`, tilted density
:math:`q`, :math:`r_i = \delta_{A_i} / \sum_b \delta_b \hat\pi_{ib}`, and :math:`W^b` the bounded
weight, unit :math:`i` passes on

.. math::

    W q_a + W^b r (1\{A = a\} - q_a)
    \quad\text{to}\quad
    W^b [q_a + r (1\{A = a\} - q_a)]

per unit of error at level :math:`a`, depending on how much of the error the regression of the
node before passes on.  These terms have signs.  They are added within a history and level, whose
error is one number, and the larger end counts.  Nodes, histories and levels have errors of their
own, so their absolute values are added.

**A hazard fit with several treatment nodes and no covariates after baseline** evaluates the
policy at every treatment path of every unit, also at paths the unit did not take.  There the
share is the probability of the paths that lose their last holder at :math:`k`, times the unit's
own chance of no event before :math:`k` on that path under the fit's initial hazards.

:mod:`cleverly.inference.unseen_history` says when the share withholds an interval.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..inference.unseen_history import LastVisitErrors
from .hazard import (
    HazardBounds,
    InitialHazards,
    PathSlots,
    _held_cells,
    event_indicators,
    is_multinode,
    path_slots,
)
from .hazard_backward import later_covariates

if TYPE_CHECKING:
    from .data import LongitudinalData
    from .msm import MSMRegimenFit
    from .regimen import Plan
    from .sequential import Mechanism, RegimenFit

__all__ = ["UnseenHistory", "UnseenHistoryNode", "with_unseen_histories"]

#: A mean of at most this much counts as zero.  The two terms of a natural course cancel up to
#: rounding, and a standard error of zero would read that rounding as a positive share.
_ROUNDING: Final = 1e-12


def _shown(level: object) -> object:
    """A level as a reader writes it: a column with missing entries holds ``1`` as ``1.0``."""
    return int(level) if isinstance(level, float) and level.is_integer() else level


@dataclass(frozen=True)
class UnseenHistoryNode:
    """What one node adds to the share of a policy in unseen treatment histories.

    Parameters
    ----------
    time : int
        The one-based node.
    share : float
        The share of the policy's population in unseen histories through this node.
    largest : float
        The part of the share that the largest unseen history of this node holds.
    level : tuple or None
        ``(treatment, level)`` of that history at this node.  ``None`` where the node decides no
        treatment and every unit with the history was lost to follow-up, and where nothing is
        unseen.
    history : tuple of tuple
        ``(treatment, level)`` of that history at each earlier categorical node.
    """

    time: int
    share: float
    largest: float = 0.0
    level: tuple[str, object] | None = None
    history: tuple[tuple[str, object], ...] = ()

    def describe(self) -> str:
        """The largest unseen history of this node, as the fit's warning names it."""
        after = ", ".join(f"{name} = {_shown(level)}" for name, level in self.history)
        if self.level is None:
            return f"({after}), which no unit still under observation at time {self.time} has"
        name, level = self.level
        return f"{name} = {_shown(level)} at time {self.time}" + (
            f" after ({after})" if after else ""
        )


@dataclass(frozen=True)
class UnseenHistory:
    """The share of one regimen's population in unseen treatment histories, and its reach.

    Parameters
    ----------
    share : float
        The share at the fit's horizon.  With a tilt of a fitted treatment model it is the move per
        unit of error, which can be smaller than the population share.  ``nan`` where a weight it
        reads is not known, as after a fitted probability that is zero or not finite.
    shift : float
        How far an error of one standard deviation of the outcome in those histories moves the
        estimate, on the outcome's scale.  Infinite where the share is positive and the estimated
        standard deviation is zero, and where the share is ``nan``.
    nodes : tuple of UnseenHistoryNode
        One entry per node through the horizon.
    last : LastVisitErrors or None
        What the horizon's own visit adds, per unit and level, with the predictions there, for a
        contrast with another regimen that uses the same histories.  ``None`` where that visit
        adds nothing, where it decides no treatment or is a tilt of a fitted treatment model, on a
        hazard fit, on a fit without outcome regressions, and where no contrast reads it.
    """

    share: float
    shift: float
    nodes: tuple[UnseenHistoryNode, ...]
    last: LastVisitErrors | None = None

    @property
    def largest(self) -> UnseenHistoryNode:
        """The node whose largest unseen history holds the most of the policy's population."""
        return max(self.nodes, key=lambda node: node.largest)

    def last_on(self, span: float) -> LastVisitErrors | None:
        """:attr:`last`, with its predictions on an outcome scale of width ``span``."""
        return (
            None
            if self.last is None
            else replace(self.last, prediction=span * self.last.prediction)
        )


class _Visit(NamedTuple):
    """The error mass of one node, before the observation weights.

    ``unit`` holds each unit's mass where every term is non-negative, over all its unseen levels.
    At a tilt of a fitted treatment model ``signed`` holds, per unseen level, each unit's history
    key and the two ends of its term as ``(2, n)``.
    """

    node: UnseenHistoryNode
    unit: FloatArray | None
    signed: tuple[tuple[IntArray, FloatArray], ...] = ()
    #: ``(n, K)`` the terms of ``unit`` by level, with the observation weights, where a contrast
    #: can read them.
    levels: FloatArray | None = None

    def reach(self, weights: FloatArray, loading: FloatArray | None = None) -> float:
        """The move of the mean of ``weights * loading * mass`` per unit of error at this node.

        The units with a positive loading and those with a negative one can have opposite errors,
        so their parts are added in absolute value.
        """
        if self.unit is not None:
            total = weights if loading is None else weights * np.abs(loading)
            value = float(np.mean(_times(total, self.unit)))
            return 0.0 if value <= _ROUNDING else value
        sides = [weights]
        if loading is not None:
            sides = [weights * np.maximum(loading, 0.0), weights * np.minimum(loading, 0.0)]
        return float(
            sum(
                np.sum(_cell_means(keys, ends, side))
                for keys, ends in self.signed
                for side in sides
            )
        )


def _mean_weights(data: LongitudinalData, plan: Plan) -> FloatArray:
    """``(n,)`` the weights whose mean over the units forms the regimen's estimate.

    A fold-average estimate is the equal average of the folds' own means, so a unit of a small
    fold counts for more.
    """
    weights = np.asarray(data.weights, dtype=float)
    if not plan.fold_average:
        return weights / weights.mean()
    assert plan.folds is not None
    owner = np.asarray(plan.folds.assignment)
    mass = np.bincount(owner, weights=weights, minlength=plan.folds.n_folds)
    return data.n * weights / (plan.folds.n_folds * mass[owner])


def _times(weights: FloatArray, mass: FloatArray) -> FloatArray:
    """Their product, zero where the weight is, also when the mass is not known."""
    return np.where(weights != 0.0, weights * mass, 0.0)


def _cell_means(keys: IntArray, ends: FloatArray, weights: FloatArray) -> FloatArray:
    """Per history key, the larger absolute mean of the two ends of a signed term."""
    sums = [np.abs(np.bincount(keys, weights=_times(weights, end))) for end in ends]
    means = np.max(sums, axis=0) / keys.size
    return np.where(means <= _ROUNDING, 0.0, means)


def _draws(plan: Plan) -> bool:
    """Whether the regimen gives a treatment by a draw at some node.

    A policy that was resolved as the rule it equals still draws: it is one-hot at the observed
    histories only.
    """
    return bool(getattr(plan.regimen, "has_policy", False)) or plan.has_policy or plan.has_tilt


def with_unseen_histories(
    data: LongitudinalData,
    plans: Sequence[Plan],
    mechanism: Mechanism,
    fits: Mapping[str, RegimenFit],
    msm_fits: Sequence[MSMRegimenFit],
    *,
    regressions: bool = True,
    initial: InitialHazards | None = None,
    node_bounds: HazardBounds | None = None,
) -> tuple[dict[str, RegimenFit], tuple[MSMRegimenFit, ...]]:
    """The fits of one draw, each regimen that draws with its share in unseen histories.

    Parameters
    ----------
    data : LongitudinalData
        The prepared panel.
    plans : sequence of Plan
        The draw's own plans.
    mechanism : Mechanism
        The draw's mechanism.
    fits : mapping of str to RegimenFit
        The draw's fits, before any isotonic projection.
    msm_fits : sequence of MSMRegimenFit
        The projections of a working-model fit, one per cause.
    regressions : bool, default=True
        Whether the steps hold predictions of an outcome regression.  A weighted mean predicts its
        own value in an unseen history, so its errors differ between regimens.
    initial : InitialHazards or None, default=None
        The initial hazards of a ``survival_model="hazard"`` fit.
    node_bounds : HazardBounds or None, default=None
        The bounded nodes of such a fit.

    Returns
    -------
    tuple
        The fits, with :attr:`~cleverly.longitudinal.RegimenFit.unseen_history` set for each
        regimen that draws, and the projections, with those fits and the possible shift of each
        coefficient.  A draw without such a regimen gets its input back.
    """
    longest: dict[str, RegimenFit] = {}
    for fit in fits.values():
        held = longest.get(fit.regimen.label)
        if held is None or fit.horizon > held.horizon:
            longest[fit.regimen.label] = fit
    by_paths = (
        any(fit.hazard is not None for fit in longest.values())
        and is_multinode(data)
        and not later_covariates(data)
    )
    drawing = {plan.label for plan in plans if plan.label in longest and _draws(plan)}
    # Only a contrast of two means reads the last visit unit by unit.
    shared = regressions and not msm_fits and len(drawing) > 1
    visits: dict[str, list[_Visit]] = {}
    if by_paths:
        if any(_draws(plan) for plan in plans):
            assert initial is not None
            slots = path_slots(data, plans, capped=False)
            alive = _path_survival(data, slots, initial, node_bounds)
            for index, plan in enumerate(plans):
                if plan.label in longest and slots.draws[index]:
                    visits[plan.label] = _path_visits(data, plan, index, slots, alive)
    else:
        for plan in plans:
            if plan.label in drawing:
                own = [fit for fit in fits.values() if fit.regimen.label == plan.label]
                kept = {fit.horizon for fit in own if shared and fit.hazard is None}
                visits[plan.label] = _weight_visits(
                    data, plan, longest[plan.label], mechanism, kept
                )
    if not visits:
        return dict(fits), tuple(msm_fits)
    filed: dict[int, RegimenFit] = {}

    def file(fit: RegimenFit) -> RegimenFit:
        own = visits.get(fit.regimen.label)
        if own is None:
            return fit
        if id(fit) not in filed:
            nodes = tuple(visit.node for visit in own[: fit.horizon])
            share = nodes[-1].share
            shift = 0.0 if share == 0.0 else share * _outcome_sd(data, fit)
            if share != 0.0 and not shift > 0.0:
                shift = float("inf")
            last = None
            if share > 0.0 and np.isfinite(shift):
                last = _last_visit(data, fit, own[fit.horizon - 1], _outcome_sd(data, fit))
            filed[id(fit)] = replace(fit, unseen_history=UnseenHistory(share, shift, nodes, last))
        return filed[id(fit)]

    out = {key: file(fit) for key, fit in fits.items()}
    models = tuple(
        replace(
            model,
            fits=tuple(file(fit) for fit in model.fits),
            unseen_shifts=_coefficient_shifts(data, model, visits),
        )
        for model in msm_fits
    )
    return out, models


def _last_visit(
    data: LongitudinalData, fit: RegimenFit, visit: _Visit, sd: float
) -> LastVisitErrors | None:
    """What the horizon's own visit adds, unit by unit, with the fit's predictions there."""
    if visit.levels is None:
        return None
    step = fit.steps[fit.horizon - 1]
    n_levels = visit.levels.shape[1]
    mass = visit.levels.reshape(-1) / data.n
    index = np.flatnonzero(mass)
    if not index.size:
        return None
    if step.targeted_by_arm is not None:
        prediction = np.asarray(step.targeted_by_arm, dtype=float).reshape(-1)[index]
    else:
        # A label or a rule gives each unit one level, and the step holds the prediction there.
        prediction = np.asarray(step.targeted, dtype=float)[index // n_levels]
    return LastVisitErrors(index, mass[index], prediction, sd)


def _outcome_sd(data: LongitudinalData, fit: RegimenFit) -> float:
    """One standard deviation of the outcome at the fit's horizon, on the outcome's scale."""
    if data.is_survival or data.family == "binomial":
        return float(np.sqrt(max(fit.psi_scaled * (1.0 - fit.psi_scaled), 0.0)))
    outcome = data.outcome_at(fit.horizon)
    seen = data.uncensored_through(fit.horizon) & np.isfinite(outcome) & (fit.obs_weights > 0.0)
    values, weights = outcome[seen], fit.obs_weights[seen]
    centre = np.average(values, weights=weights)
    return float(np.sqrt(np.average((values - centre) ** 2, weights=weights)))


def _coefficient_shifts(
    data: LongitudinalData, model: MSMRegimenFit, visits: Mapping[str, Sequence[_Visit]]
) -> FloatArray:
    r"""``(p,)`` the possible shift of each coefficient, on the outcome's scale.

    A coefficient reads the plan ``c`` through each unit's loading
    :math:`\ell_i = (J^{-1} h_{ic}\varphi_{ic})_j`, so its shift is formed from the loadings of the
    units and not from the shares of the means.  Every cell has an error of its own.
    """
    shifts = np.zeros(len(model.model.terms))
    weighted = model.model.weighted_design
    for cell, fit in enumerate(model.fits):
        own = visits.get(fit.regimen.label, ())[: fit.horizon]
        # A mean's share can cancel at a tilt while the parts of a coefficient add, so no share is
        # read here.
        if not own:
            continue
        loadings = np.linalg.solve(model.projection.jacobian, weighted[:, cell, :].T)
        # The solve leaves rounding where a coefficient does not read the plan.
        loadings[np.abs(loadings) <= _ROUNDING * np.max(np.abs(loadings))] = 0.0
        reach = np.array(
            [sum(visit.reach(fit.obs_weights, row) for visit in own) for row in loadings]
        )
        sd = _outcome_sd(data, fit)
        known = np.isfinite(reach) & (sd > 0.0)
        shifts += np.where(reach == 0.0, 0.0, np.where(known, reach * sd, np.inf))
    return shifts


# ------------------------------------------------------------------ from the weights


def _stored_weight(fit: RegimenFit, time: int) -> FloatArray:
    """``(n,)`` the cumulative weight through node ``time`` that the fit itself reads."""
    if fit.hazard_clever is not None:
        return np.asarray(fit.hazard_clever[:, time - 1], dtype=float)
    return np.asarray(fit.steps[time - 1].clever, dtype=float)


def _raw_weights(
    data: LongitudinalData, plan: Plan, fit: RegimenFit, mechanism: Mechanism
) -> list[FloatArray]:
    """The cumulative weight through each node before the horizon, before its bound or its trim.

    Under a ratio trim the stored weight and the stored products can hold different trims, so the
    weight is formed again from the plan's densities and the untrimmed probabilities.
    """
    last = fit.horizon - 1
    if fit.ratio_trim is None:
        out = []
        for time in range(1, last + 1):
            stored = _stored_weight(fit, time)
            raw = fit.cumulative_unbounded[:, time - 1]
            moved = _ratio(fit.cumulative[:, time - 1], raw, stored != 0.0)
            out.append(np.where(stored != 0.0, stored * moved, 0.0))
        return out
    masks = plan.masks(data)
    density = np.cumprod(plan.intervention_density(data), axis=1)
    raw = mechanism._cumulative_with_unbounded(data, plan, (0.0, 1.0))[0]
    out = []
    for time in range(1, last + 1):
        below = raw[:, time - 1]
        given = density[:, time - 1]
        out.append(_ratio(given, below, masks.following(time) & (given > 0.0)))
    return out


def _ratio(top: FloatArray, below: FloatArray, read: BoolArray) -> FloatArray:
    """``top / below`` where ``read`` holds, and zero elsewhere.

    A unit with a positive share of the policy and a fitted probability of zero, or one that is
    not finite, has no weight that could be known: ``nan``, which makes the share unknown.
    """
    known = read & (below > 0.0)
    out = np.divide(top, below, out=np.zeros(read.size), where=known)
    out[read & ~known] = np.nan
    return out


def _weight_visits(
    data: LongitudinalData,
    plan: Plan,
    fit: RegimenFit,
    mechanism: Mechanism,
    kept: Collection[int] = (),
) -> list[_Visit]:
    """Each node's mass from the fit's own weights, through the fit's horizon.

    The nodes in ``kept`` hold their terms by unit and level.
    """
    if fit.policy:
        # An odds tilt's density is attached inside the fit, and a fitted policy is stitched there.
        plan = replace(plan, policy=fit.policy)
    masks = plan.masks(data)
    weights = _mean_weights(data, plan)
    positive = weights > 0.0
    raw = _raw_weights(data, plan, fit, mechanism)
    history = np.zeros(data.n, dtype=np.int64)
    decided: list[int] = []
    running = 0.0
    out = []
    for time in range(1, fit.horizon + 1):
        weight = np.ones(data.n) if time == 1 else raw[time - 2]
        decides = data.node_kind(time) == "categorical" and not data.is_held_node(time)
        if decides:
            n_levels = len(data.treatment_levels[time - 1])
            observed = np.nan_to_num(data.node_codes(time)).astype(np.int64)
            density = np.zeros((data.n, n_levels))
            if plan.is_policy_node(time):
                density = np.asarray(plan.policy_at(time), dtype=float)
            else:
                assigned = np.nan_to_num(plan.arm(time)).astype(np.int64)
                density[np.arange(data.n), assigned] = 1.0
        else:
            # A held visit, or a dose, leaves the history as it is.  Its last holders can still
            # be lost to follow-up here.
            n_levels, observed = 1, np.zeros(data.n, dtype=np.int64)
            density = np.ones((data.n, 1))
        followers = masks.following(time) & positive
        holders = np.bincount(
            (history * n_levels + observed)[followers],
            minlength=(int(history.max()) + 1) * n_levels,
        ).reshape(-1, n_levels)
        unseen = (holders[history] == 0) & (masks.at_risk(time) & positive)[:, None]
        fitted_tilt = plan.is_tilt_node(time) and time not in mechanism.known_treatment_nodes
        if fitted_tilt:
            stored = np.ones(data.n) if time == 1 else _stored_weight(fit, time - 1)
            ends = _tilt_ends(density, plan.tilt_factors(time), observed, weight, stored)
        else:
            # A level the policy gives to nobody adds nothing, whatever the weight.
            ends = np.where(density > 0.0, weight[:, None] * density, 0.0)[None]
        ends = np.where(unseen, ends, 0.0)
        levels = [level for level in range(n_levels) if unseen[:, level].any()]
        cells = {level: _cell_means(history, ends[:, :, level], weights) for level in levels}
        step = float(sum(np.sum(means) for means in cells.values()))
        running += step
        node = UnseenHistoryNode(time, running)
        if step > 0.0:
            level = max(cells, key=lambda item: float(np.max(cells[item])))
            key = int(np.argmax(cells[level]))
            row = int(np.flatnonzero((history == key) & unseen[:, level])[0])
            node = UnseenHistoryNode(
                time,
                running,
                float(cells[level][key]),
                (data.decision_name(time), data.treatment_levels[time - 1][level])
                if decides
                else None,
                tuple(_label(data, before, data.node_codes(before)[row]) for before in decided),
            )
        out.append(
            _Visit(
                node,
                None if fitted_tilt else ends[0].sum(axis=1),
                tuple((history, ends[:, :, level]) for level in levels) if fitted_tilt else (),
                _times(weights[:, None], ends[0])
                if time in kept and decides and levels and not fitted_tilt
                else None,
            )
        )
        if decides:
            decided.append(time)
            _, dense = np.unique(history * n_levels + observed, return_inverse=True)
            history = np.asarray(dense, dtype=np.int64).reshape(-1)
    return out


def _tilt_ends(
    density: FloatArray,
    factors: FloatArray,
    observed: IntArray,
    weight: FloatArray,
    stored: FloatArray,
) -> FloatArray:
    """``(2, n, K)`` what a unit passes on per unit of error at each level of a fitted tilt.

    The term of the treatment model always has the bounded weight ``stored``.  The prediction's own
    part has the raw ``weight`` where the regression of the node before passes the error on, and
    ``stored`` where it passes nothing on.
    """
    fitted = density / factors
    fitted = fitted / fitted.sum(axis=1, keepdims=True)
    ratio = factors[observed] / (fitted @ factors)
    term = -density * ratio[:, None]
    term[np.arange(density.shape[0]), observed] += ratio
    # A level the tilt gives to nobody adds nothing, whatever the weight.
    own = np.where(density > 0.0, weight[:, None] * density, 0.0)
    return np.stack(
        [
            own + stored[:, None] * term,
            stored[:, None] * (density + term),
        ]
    )


def _label(data: LongitudinalData, time: int, code: float) -> tuple[str, object]:
    """``(treatment, level)`` of one dense code at a categorical node."""
    return data.decision_name(time), data.treatment_levels[time - 1][int(code)]


# -------------------------------------------------------------------- from the paths


def _path_survival(
    data: LongitudinalData,
    slots: PathSlots,
    initial: InitialHazards,
    node_bounds: HazardBounds | None,
) -> FloatArray:
    """``(n, T, U)`` each unit's chance of no event before each node on each path.

    From the initial hazards the targeting starts at: inside the declared bounds, and with the
    cells held at zero or one that the fit holds, which count everyone at risk with the observed
    treatments, followers or not.
    """
    at_risk, events = event_indicators(data)
    empty, full, _ = _held_cells(
        at_risk,
        events,
        np.asarray(data.weights, dtype=float),
        slots.observed_cells,
        slots.n_cells,
        node_bounds,
    )
    alive = np.ones((data.n, data.n_times, slots.n_slots))
    for column in range(data.n_times - 1):
        hazards = np.array(initial.hazards[:, column], dtype=float)
        if node_bounds is not None and node_bounds.bounded[column]:
            lower = node_bounds.lower[column]
            hazards = np.clip(hazards, lower, lower + node_bounds.scale[column])
        cells = slots.cells[:, column]
        hazards[empty[column][cells]] = 0.0
        event = np.clip(hazards.sum(axis=2), 0.0, 1.0)
        event[full[column][cells]] = 1.0
        alive[:, column + 1] = alive[:, column] * (1.0 - event)
    return alive


def _path_visits(
    data: LongitudinalData, plan: Plan, index: int, slots: PathSlots, alive: FloatArray
) -> list[_Visit]:
    """Each node's mass from the policy's own treatment paths, over the whole panel."""
    masks = plan.masks(data)
    weights = _mean_weights(data, plan)
    own = np.flatnonzero(slots.owner == index)
    mass = np.asarray(slots.q[index][:, own], dtype=float)
    held: BoolArray = np.ones(mass.shape, dtype=bool)
    running = 0.0
    out = []
    for time in range(1, data.n_times + 1):
        keys = slots.cells[:, time - 1, own]
        followers = masks.following(time) & (weights > 0.0)
        holders = np.bincount(slots.observed_cells[followers, time - 1], minlength=slots.n_cells)
        # A path counts once, at the node where its history loses its last holder.
        lost = held & (holders[keys] == 0)
        held &= ~lost
        added = np.where(lost, mass * alive[:, time - 1, own], 0.0)
        unit = added.sum(axis=1)
        step = float(np.mean(weights * unit))
        step = step if step > _ROUNDING else 0.0
        running += step
        node = UnseenHistoryNode(time, running)
        if step > 0.0:
            shares = np.bincount(keys.reshape(-1), weights=(weights[:, None] * added).reshape(-1))
            key = int(np.argmax(shares))
            row, slot = np.argwhere((keys == key) & lost)[0]
            path = slots.plans[int(own[slot])].values[row]
            named = [_label(data, before, path[before - 1]) for before in range(1, time + 1)]
            node = UnseenHistoryNode(
                time, running, float(shares[key]) / data.n, named[-1], tuple(named[:-1])
            )
        out.append(_Visit(node, unit))
    return out
