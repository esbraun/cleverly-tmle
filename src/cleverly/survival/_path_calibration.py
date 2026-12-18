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
from ._pit import path_intervals

__all__ = [
    "CLOCKS",
    "Clock",
    "array_clocks",
    "continuous_longitudinal_clocks",
    "longitudinal_clocks",
]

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
#: Why the visit clock of a continuous-time fit with a visit cap of 0 is withheld.
NO_VISIT_TEXT: Final[str] = "no visit is modelled before the last target time"
#: Why a continuous-time fit's clocks are withheld when its record keeps no paths.
NO_PATHS_TEXT: Final[str] = "the fit's record keeps no clock paths, or the result holds no data"
#: The window note every continuous-time reading carries.
WINDOW_TEXT: Final[str] = (
    "the hazards read the window of the last visit; a per-step rejection can be a window too "
    "short, an omitted covariate or a form error, and past the visit cap the window is the "
    "cap's"
)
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
    before : ndarray
        ``(r,)`` each path's product of :math:`1 - \\hat\\lambda` over the steps it survived
        before its last one (:func:`~cleverly.survival._pit.path_intervals`). A path is a unit,
        or one gap of a recurrent clock.
    through : ndarray
        ``(r,)`` the product through its last step.
    fired : ndarray
        ``(r,)`` bool, whether the path fired at its last step.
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
    before: FloatArray
    through: FloatArray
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
    nodes = int(data.n_times)
    notes: tuple[str, ...] = (FIRST_DRAW_TEXT,) if int(result.n_repeats) > 1 else ()
    hazards: FloatArray | str
    if data.event is None:
        hazards = NOT_TIME_TO_EVENT_TEXT
    elif result.initial_hazards is None:
        hazards = NO_HAZARD_TEXT
    else:
        hazards = _observed_hazards(result)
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
    retention: FloatArray | None = None
    if data.censoring_names and observed:
        retention = np.column_stack(
            [np.asarray(c, dtype=float).reshape(int(data.n)) for c in observed]
        )
    censoring_notes = notes
    if type(getattr(result, "estimator", None)).__name__ == "SurvivalCTMLE":
        censoring_notes = (*notes, COLLABORATIVE_CENSORING_TEXT)
    return array_clocks(
        data,
        hazards,
        retention,
        modelled,
        notes=notes,
        censoring_notes=censoring_notes,
    )


def array_clocks(
    data: Any,
    hazards: FloatArray | str,
    retention: FloatArray | None,
    modelled: np.ndarray,
    *,
    notes: tuple[str, ...] = (),
    censoring_notes: tuple[str, ...] = (),
) -> dict[str, Clock | str]:
    """The two clocks of ``longitudinal`` data from given hazard and retention arrays.

    :func:`longitudinal_clocks` passes a fit's out-of-fold arrays; a study passes the true
    ones, so the oracle readings run the same at-risk rules and history.

    Parameters
    ----------
    data : LongitudinalData
        The data.
    hazards : ndarray or str
        ``(n, T)`` the all-cause hazard at each unit's observed path, or why the survival
        clock is withheld.
    retention : ndarray or None
        ``(n, T)`` the retention at each unit's observed history, ``None`` with no model.
    modelled : ndarray
        ``(T,)`` bool, the nodes whose retention is modelled.
    notes : tuple of str
        The survival clock's notes.
    censoring_notes : tuple of str
        The censoring clock's notes.

    Returns
    -------
    dict
        ``"survival"`` and ``"censoring"``, each a :class:`Clock` or the reason it is withheld.
    """
    n, nodes = int(data.n), int(data.n_times)
    group = np.asarray(data.cluster, dtype=int) if data.cluster is not None else np.arange(n)
    weight = np.asarray(data.weights, dtype=float).reshape(n)
    history, names, measured = _history(data)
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

    def clock(
        name: str, lam: FloatArray, at_risk: np.ndarray, fires: np.ndarray, own: tuple[str, ...]
    ) -> Clock:
        last = _last_at_risk(at_risk)
        fired = np.zeros(n, dtype=bool)
        rows = np.flatnonzero(last >= 0)
        fired[rows] = fires[rows, last[rows]]
        residual, rows_history, step_group, step_weight = _steps(
            at_risk, lam, fires, history, group, weight
        )
        before, through, _ = path_intervals(lam, at_risk, last, fired)
        return Clock(
            name=name,
            before=before,
            through=through,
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
            notes=own,
        )

    # The survival clock: at risk at t when uncensored through t and event-free before t.
    if isinstance(hazards, str):
        clocks["survival"] = hazards
    else:
        at_risk = passed[:, 1:] & free[:, :-1]
        clocks["survival"] = clock(
            "survival", np.asarray(hazards, dtype=float), at_risk, at_risk & event, notes
        )

    # The censoring clock: at risk at a modelled node t when uncensored before t and
    # event-free before t; it fires when the unit is censored at t.
    if retention is None:
        clocks["censoring"] = NO_CENSORING_MODEL_TEXT
    elif not (~uncensored).any():
        clocks["censoring"] = NO_CENSORED_TEXT
    elif not np.any(modelled):
        clocks["censoring"] = NO_CENSORING_MODEL_TEXT
    else:
        lam = np.clip(1.0 - np.asarray(retention, dtype=float), 0.0, 1.0)
        at_risk = passed[:, :-1] & free[:, :-1] & np.asarray(modelled, dtype=bool)[None, :]
        clocks["censoring"] = clock(
            "censoring", lam, at_risk, at_risk & ~uncensored, censoring_notes
        )
    return clocks


def _visit_history(
    data: Any, coded: IntArray, visits: IntArray, cap: int
) -> tuple[FloatArray, tuple[str, ...], IntArray]:
    """``(q, p)`` the full observed history at each given visit, up to the cap.

    The columns are the visit count, its time, the baseline covariates, then for each visit
    ``j = 0..cap`` its covariates and its coded treatment, 0 after the visit read.
    """
    visits = np.asarray(visits, dtype=int)
    k = np.asarray(data.visit_index, dtype=int)[visits]
    unit = np.asarray(data.unit, dtype=int)[visits]
    baseline = np.asarray(data.baseline, dtype=float).reshape(int(data.n), -1)[unit]
    covariates = np.asarray(data.covariates, dtype=float)
    covariates = covariates.reshape(covariates.shape[0], -1)
    width = covariates.shape[1]
    baseline_names = tuple(data.baseline_names)
    covariate_names = tuple(data.time_varying_names)
    if len(covariate_names) != width:
        covariate_names = tuple(f"L{i + 1}" for i in range(width))
    if len(baseline_names) != baseline.shape[1]:
        baseline_names = tuple(f"W{i + 1}" for i in range(baseline.shape[1]))
    blocks = []
    names = ["step", "time", *baseline_names]
    measured = [0, 0, *([0] * baseline.shape[1])]
    for j in range(cap + 1):
        shown = k >= j
        source = np.where(shown, visits - (k - j), visits)
        values = np.where(shown[:, None], np.nan_to_num(covariates[source], nan=0.0), 0.0)
        treated = np.where(shown, np.asarray(coded, dtype=float)[source], 0.0)
        blocks.append(np.column_stack([values, treated]))
        names.extend([*(f"{name}@{j}" for name in covariate_names), f"A@{j}"])
        measured.extend([j] * (width + 1))
    history = np.column_stack(
        [
            k.astype(float),
            np.asarray(data.visit_time, dtype=float)[visits],
            baseline,
            *blocks,
        ]
    )
    return history, tuple(names), np.asarray(measured, dtype=int)


def continuous_longitudinal_clocks(result: Any) -> dict[str, Clock | str]:
    """The three clocks of a ``continuous_longitudinal`` fit, or why each is withheld.

    Reads ``record.clocks``, the paths the fit kept at its largest visit cap
    (:class:`~cleverly.survival.longitudinal.ClockRows`), and builds each segment's full
    observed history from the result's data, up to the cap.

    Parameters
    ----------
    result : ContinuousLongitudinalResult
        A continuous-time longitudinal fit.

    Returns
    -------
    dict
        ``"survival"``, ``"censoring"`` and ``"visit"``, each a :class:`Clock` or the reason
        it is withheld.
    """
    rows = getattr(result.record, "clocks", None)
    data = result.data
    names = CLOCKS["continuous_longitudinal"]
    if rows is None or data is None:
        return dict.fromkeys(names, NO_PATHS_TEXT)
    n = int(data.n)
    weight = (
        np.ones(n) if data._weight is None else np.asarray(data._weight, dtype=float).reshape(n)
    )
    notes: tuple[str, ...] = (WINDOW_TEXT,)
    if len(set(getattr(result.record, "caps", ()) or ())) > 1:
        notes = (
            *notes,
            f"the regimes' visit caps differ; the readings describe the largest cap's "
            f"({rows.cap}) fits, which only the regimes at that cap used",
        )
    out: dict[str, Clock | str] = {}
    for name in names:
        paths = getattr(rows, name)
        if name == "visit" and paths is None:
            out[name] = NO_VISIT_TEXT
            continue
        if name == "censoring" and not np.any(paths.fired):
            out[name] = NO_CENSORED_TEXT
            continue
        history, history_names, measured = _visit_history(
            data, rows.coded, paths.step_visit, int(rows.cap)
        )
        step_unit = np.asarray(data.unit, dtype=int)[paths.step_visit]
        out[name] = Clock(
            name=name,
            before=np.asarray(paths.before, dtype=float),
            through=np.asarray(paths.through, dtype=float),
            fired=np.asarray(paths.fired, dtype=bool),
            group=np.asarray(paths.unit, dtype=int),
            weight=weight[np.asarray(paths.unit, dtype=int)],
            residual=np.asarray(paths.step_residual, dtype=float),
            history=history,
            history_names=history_names,
            history_step=measured,
            step_group=step_unit,
            step_weight=weight[step_unit],
            last_step=float(result.horizons[-1]) if hasattr(result, "horizons") else float("nan"),
            notes=notes,
        )
    return out
