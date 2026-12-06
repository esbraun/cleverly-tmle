"""The clocks of a fit whose hazards read a history that changes over follow-up (X131 Part C).

A *clock* is one process a fit models by a hazard: the all-cause event (``"survival"``), the
censoring (``"censoring"``) and, on a continuous-time longitudinal fit, the visits
(``"visit"``). Each unit's clock runs over ordered steps (the nodes of a ``longitudinal`` fit,
the grid times of a ``continuous_longitudinal`` one), with the fitted hazard read at the unit's
own observed history at each step. Two readings take a clock:

* the censored PIT of the path (:func:`~cleverly.survival._pit.path_intervals`, then
  :func:`~cleverly.survival._pit.pit_reading` with unit sums), which sees a wrong time shape,
  functional form or history window, and is blind to a covariate omitted at every step and to
  the failure of coarsening at random;
* the per-step split test of the step residuals against the full observed history
  (:func:`~cleverly.survival._pit.step_test`), which sees an omitted covariate inside that
  history.

The module turns a fit's stored, out-of-fold hazards into :class:`Clock` arrays; it fits
nothing. The derivation and the review trail are in the X131 plan, Part C (cleverly-beta-plans
``rows/X131/plan-C.md``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from .._typing import FloatArray, IntArray

__all__ = ["CLOCKS", "Clock", "longitudinal_clocks"]

#: The clocks each family reports, in order. A clock the fit does not model is present and
#: withheld with its reason.
CLOCKS: Final[dict[str, tuple[str, ...]]] = {
    "longitudinal": ("survival", "censoring"),
    "continuous_longitudinal": ("survival", "censoring", "visit"),
}

#: Why the survival clock of a fit that fits no event hazard is withheld.
NO_HAZARD_TEXT: Final[str] = "the fit models no event hazard"
#: Why the survival clock of a fit whose outcome is not a time to event is withheld.
NOT_TIME_TO_EVENT_TEXT: Final[str] = "the outcome is not a time to event"
#: Why the censoring clock of a fit that models no censoring is withheld.
NO_CENSORING_MODEL_TEXT: Final[str] = "no censoring model was fitted"
#: Why the censoring clock of a fit whose data hold no censoring is withheld.
NO_CENSORED_TEXT: Final[str] = "no unit is censored"
#: The note a collaboratively selected censoring model carries on its readings.
COLLABORATIVE_CENSORING_TEXT: Final[str] = (
    "the censoring model is the last horizon's collaboratively selected one, chosen by the "
    "outcome's penalized risk; a selection that drops a censoring covariate the outcome does "
    "not need is rejected by design"
)
#: The note every reading of a fit with several fold draws carries.
FIRST_DRAW_TEXT: Final[str] = (
    "the readings use the first fold draw's nuisances; the estimate averages draws whose "
    "nuisances differ"
)


@dataclass(frozen=True)
class Clock:
    """One clock's arrays: what both readings need, read off the fit with no refit.

    Parameters
    ----------
    name : {"survival", "censoring", "visit"}
        The clock.
    hazards : ndarray
        ``(r, S)`` each path's discrete hazard at each step, at its own history. A path is a
        unit, or one gap of a recurrent clock.
    at_risk : ndarray
        ``(r, S)`` bool, whether the path is at risk at each step.
    last : ndarray
        ``(r,)`` the last step each path reached (``-1`` before its first step).
    fired : ndarray
        ``(r,)`` bool, whether the path fired at ``last``.
    group : ndarray
        ``(r,)`` each path's unit, or its cluster when the fit's units are clustered: the
        unit sums of both readings group by it.
    weight : ndarray
        ``(r,)`` each path's observation weight (one per unit).
    residual : ndarray
        ``(q,)`` each at-risk path-step's residual, :math:`dN - \\hat\\lambda`.
    history : ndarray
        ``(q, p)`` each at-risk path-step's full observed history, with the step index first
        and the columns not yet measured at that step filled with 0.
    history_names : tuple of str
        The names of ``history``'s columns.
    history_step : ndarray
        ``(p,)`` the first step at which each column of ``history`` is measured (``0`` for the
        step index and the baseline columns).
    step_group : ndarray
        ``(q,)`` each path-step's unit or cluster.
    step_weight : ndarray
        ``(q,)`` each path-step's observation weight.
    last_step : float
        The last step's time: a node index or the last target time.
    notes : tuple of str
        What the readings of this clock must say beside their result.
    """

    name: str
    hazards: FloatArray
    at_risk: np.ndarray
    last: IntArray
    fired: np.ndarray
    group: IntArray
    weight: FloatArray
    residual: FloatArray
    history: FloatArray
    history_names: tuple[str, ...]
    history_step: IntArray
    step_group: IntArray
    step_weight: FloatArray
    last_step: float
    notes: tuple[str, ...] = ()


def _last_at_risk(at_risk: np.ndarray) -> IntArray:
    """Each row's last step at risk, ``-1`` when it is at risk at none."""
    steps = at_risk.shape[1]
    reversed_first = np.argmax(at_risk[:, ::-1], axis=1)
    last = steps - 1 - reversed_first
    return np.where(at_risk.any(axis=1), last, -1).astype(int)


def _history(data: Any) -> tuple[list[FloatArray], tuple[str, ...], IntArray]:
    """Per node ``t`` (from 1), the ``(n, p)`` full observed history at the node.

    The columns are the node index, the baseline covariates, every time-varying block and
    every treatment node, in that order; the blocks and treatments of later nodes are 0, so
    every node has the same columns and the node index says which are measured.
    """
    n, nodes = int(data.n), int(data.n_times)
    baseline = np.asarray(data.baseline, dtype=float).reshape(n, -1)
    blocks = [np.asarray(block, dtype=float).reshape(n, -1) for block in data.time_varying]
    treatment = np.nan_to_num(np.asarray(data.treatment, dtype=float).reshape(n, -1), nan=0.0)
    declared = tuple(data.treatment_names)
    width = treatment.shape[1]
    treatment_names = (
        declared
        if len(declared) == width
        else tuple(f"{declared[0] if declared else 'A'}_{k}" for k in range(1, width + 1))
    )
    names = (
        "step",
        *data.baseline_names,
        *(name for block in data.time_varying_names for name in block),
        *treatment_names,
    )
    measured = np.array(
        [
            0,
            *([0] * baseline.shape[1]),
            *(k + 1 for k, block in enumerate(blocks) for _ in range(block.shape[1])),
            *range(1, width + 1),
        ],
        dtype=int,
    )
    out: list[FloatArray] = []
    for time in range(1, nodes + 1):
        columns = [np.full((n, 1), float(time)), baseline]
        for position, block in enumerate(blocks):
            # A later block is 0, never the stored value times 0: a later value is missing
            # exactly when the unit left at this node, so its missingness would leak the event.
            columns.append(
                np.nan_to_num(block, nan=0.0) if position < time else np.zeros_like(block)
            )
        shown = np.zeros_like(treatment)
        shown[:, :time] = treatment[:, :time]
        columns.append(shown)
        out.append(np.column_stack(columns))
    return out, names, measured


def _steps(
    at_risk: np.ndarray,
    hazards: FloatArray,
    fires: np.ndarray,
    history: list[FloatArray],
    group: IntArray,
    weight: FloatArray,
) -> tuple[FloatArray, FloatArray, IntArray, FloatArray]:
    """The at-risk unit-nodes' residuals, histories, groups and weights, node-major."""
    residual, rows, groups, weights = [], [], [], []
    for t in range(at_risk.shape[1]):
        idx = np.flatnonzero(at_risk[:, t])
        residual.append(fires[idx, t].astype(float) - hazards[idx, t])
        rows.append(history[t][idx])
        groups.append(group[idx])
        weights.append(weight[idx])
    width = history[0].shape[1] if history else 0
    return (
        np.concatenate(residual) if residual else np.zeros(0),
        np.vstack(rows) if rows else np.zeros((0, width)),
        np.concatenate(groups).astype(int) if groups else np.zeros(0, dtype=int),
        np.concatenate(weights) if weights else np.zeros(0),
    )


def _observed_hazards(result: Any) -> FloatArray:
    """``(n, T)`` the all-cause initial hazard at each unit's observed treatment path."""
    data = result.data
    initial = result.initial_hazards
    if initial.observed is not None:
        hazards = np.asarray(initial.observed, dtype=float)
    else:
        observed = np.asarray(np.nan_to_num(data.treatment[:, 0], nan=0.0), dtype=np.int64)
        hazards = np.asarray(initial.hazards, dtype=float)[np.arange(data.n), :, observed, :]
    return np.clip(hazards.sum(axis=2), 0.0, 1.0)


def longitudinal_clocks(result: Any) -> dict[str, Clock | str]:
    """The two clocks of a ``longitudinal`` fit, or the reason each is withheld.

    The survival clock reads the out-of-fold initial hazards at each unit's observed path
    (``result.initial_hazards``), summed over causes; the censoring clock reads the out-of-fold
    retention at the observed history (``result.mechanism.censoring_observed``). Within a node
    the order is censoring, then the event: censoring at node ``t`` stops the survival clock
    after ``t - 1``, and an event at ``t`` stops the censoring clock after ``t``. A node whose
    retention is declared is not a step of the censoring clock; a censoring there stops it
    before the node.

    Parameters
    ----------
    result : LongitudinalResult
        A fit of the ``longitudinal`` family.

    Returns
    -------
    dict
        ``"survival"`` and ``"censoring"``, each a :class:`Clock` or the reason it is withheld.
    """
    data = result.data
    n, nodes = int(data.n), int(data.n_times)
    group = np.asarray(data.cluster, dtype=int) if data.cluster is not None else np.arange(n)
    weight = np.asarray(data.weights, dtype=float).reshape(n)
    history, names, measured = _history(data)
    notes: tuple[str, ...] = (FIRST_DRAW_TEXT,) if int(result.n_repeats) > 1 else ()
    uncensored = np.asarray(data.uncensored, dtype=bool)
    event = (
        np.zeros((n, nodes), dtype=bool)
        if data.event is None
        else np.asarray(data.event, dtype=bool)
    )
    passed = np.ones((n, nodes + 1), dtype=bool)
    np.logical_and.accumulate(uncensored, axis=1, out=passed[:, 1:])
    free = np.ones((n, nodes + 1), dtype=bool)
    free[:, 1:] = ~event
    clocks: dict[str, Clock | str] = {}

    # The survival clock: at risk at t when uncensored through t and event-free before t.
    if data.event is None:
        clocks["survival"] = NOT_TIME_TO_EVENT_TEXT
    elif result.initial_hazards is None:
        clocks["survival"] = NO_HAZARD_TEXT
    else:
        at_risk = passed[:, 1:] & free[:, :-1]
        fires = at_risk & event
        hazards = _observed_hazards(result)
        last = _last_at_risk(at_risk)
        fired = np.zeros(n, dtype=bool)
        rows = np.flatnonzero(last >= 0)
        fired[rows] = fires[rows, last[rows]]
        residual, rows_history, step_group, step_weight = _steps(
            at_risk, hazards, fires, history, group, weight
        )
        clocks["survival"] = Clock(
            name="survival",
            hazards=hazards,
            at_risk=at_risk,
            last=last,
            fired=fired,
            group=group,
            weight=weight,
            residual=residual,
            history=rows_history,
            history_names=names,
            history_step=measured,
            step_group=step_group,
            step_weight=step_weight,
            last_step=float(nodes),
            notes=notes,
        )

    # The censoring clock: at risk at a modelled node t when uncensored before t and
    # event-free before t; it fires when the unit is censored at t.
    mechanism = result.mechanism
    observed = list(getattr(mechanism, "censoring_observed", ()) or ())
    declared = set(getattr(mechanism, "known_censoring_nodes", ()) or ())
    constant = set(getattr(mechanism, "no_censoring_nodes", ()) or ())
    modelled = np.array(
        [
            bool(observed) and time not in declared and time not in constant
            for time in range(1, nodes + 1)
        ],
        dtype=bool,
    )
    if not data.censoring_names or not observed:
        clocks["censoring"] = NO_CENSORING_MODEL_TEXT
    elif not (~uncensored).any():
        clocks["censoring"] = NO_CENSORED_TEXT
    elif not modelled.any():
        clocks["censoring"] = NO_CENSORING_MODEL_TEXT
    else:
        retention = np.column_stack([np.asarray(c, dtype=float).reshape(n) for c in observed])
        hazards = np.clip(1.0 - retention, 0.0, 1.0)
        entering = passed[:, :-1] & free[:, :-1]
        at_risk = entering & modelled[None, :]
        fires = at_risk & ~uncensored
        last = _last_at_risk(at_risk)
        fired = np.zeros(n, dtype=bool)
        rows = np.flatnonzero(last >= 0)
        fired[rows] = fires[rows, last[rows]]
        residual, rows_history, step_group, step_weight = _steps(
            at_risk, hazards, fires, history, group, weight
        )
        censoring_notes = notes
        if type(getattr(result, "estimator", None)).__name__ == "SurvivalCTMLE":
            censoring_notes = (*notes, COLLABORATIVE_CENSORING_TEXT)
        clocks["censoring"] = Clock(
            name="censoring",
            hazards=hazards,
            at_risk=at_risk,
            last=last,
            fired=fired,
            group=group,
            weight=weight,
            residual=residual,
            history=rows_history,
            history_names=names,
            history_step=measured,
            step_group=step_group,
            step_weight=step_weight,
            last_step=float(nodes),
            notes=censoring_notes,
        )
    return clocks
