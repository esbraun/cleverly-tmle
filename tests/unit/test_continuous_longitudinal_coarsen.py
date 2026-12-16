"""Coarsening continuous-time longitudinal data to a grid (X171-F5).

Each rule of :meth:`ContinuousLongitudinalData.coarsen` has a witness on a hand-built design in
which the wrong rule gives a different, named value: the collapsed visit keeps the last visit's
state (the first visit's differs), a visit in the event's cell is dropped and the event row
carries the start-of-cell state (the dropped visit's covariate differs), and a visit in the
censoring cell is kept.
"""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

from cleverly.exceptions import DataError, MethodConfigurationError
from cleverly.survival import ContinuousLongitudinalTMLE
from cleverly.survival._longitudinal_data import ContinuousLongitudinalData, on_grid
from cleverly.survival._walk_cost import grid_on
from cleverly.survival._walk_cost import on_grid as horizons_on_grid

COLUMNS = {
    "id": "id",
    "start": "start",
    "stop": "stop",
    "event": "event",
    "treatment": "A",
    "baseline": ["W"],
    "time_varying": ["L"],
}


@pytest.fixture(autouse=True)
def _no_cost_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cost check off: these tests fit tiny designs (X138)."""
    from cleverly.learners import _cost

    monkeypatch.setattr(_cost, "COSTS", {})


def three_units() -> pd.DataFrame:
    """Unit a merges two visits in cell (0, 1]; unit b has a visit in its event's cell (2, 3];
    unit c is censored in the cell of its last visit (1, 2]."""
    rows = [
        # a: visits at 0.3 and 0.7 collapse to 1; treatment 0 -> 1 inside the cell; event at 2.4
        ("a", 0.0, 0.3, 0, 0, 1.0, 1.0),
        ("a", 0.3, 0.7, 0, 0, 1.0, 2.0),
        ("a", 0.7, 2.4, 1, 1, 1.0, 3.0),
        # b: the visit at 2.6 falls in the cell of the event at 2.8
        ("b", 0.0, 1.2, 0, 0, 0.0, 0.0),
        ("b", 1.2, 2.6, 0, 1, 0.0, 5.0),
        ("b", 2.6, 2.8, 2, 1, 0.0, 9.0),
        # c: the visit at 1.5 falls in the cell of the censoring at 1.8
        ("c", 0.0, 1.5, 0, 1, 2.0, 0.0),
        ("c", 1.5, 1.8, 0, 1, 2.0, 4.0),
    ]
    return pd.DataFrame(rows, columns=["id", "start", "stop", "event", "A", "W", "L"])


def coarsened(**kw: object) -> ContinuousLongitudinalData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return ContinuousLongitudinalData.from_frame(three_units(), **COLUMNS, resolution=1.0, **kw)


def visits_of(data: ContinuousLongitudinalData, unit: int) -> tuple[list[float], list[float]]:
    rows = np.asarray(data.unit) == unit
    return data.visit_time[rows].tolist(), data.covariates[rows, 0].tolist()


def test_the_grid_map_takes_each_time_to_the_end_of_its_cell() -> None:
    assert on_grid([0.0, 0.3, 1.0, 1.0000000001, 2.4], 1.0).tolist() == [0, 1, 1, 1, 3]
    assert on_grid([0.5, 0.75, 1.0], 0.25).tolist() == [0.5, 0.75, 1.0]


def test_visits_in_one_cell_collapse_into_the_last() -> None:
    data = coarsened()
    times, covariate = visits_of(data, 0)
    assert times == [0.0, 1.0]
    # The last visit's covariate 3.0, not the first's 2.0.
    assert covariate == [1.0, 3.0]
    assert data.treatment[np.asarray(data.unit) == 0].tolist() == [0, 1]
    assert data.time[0] == 3.0
    assert data.visit_index[np.asarray(data.unit) == 0].tolist() == [0, 1]


def test_a_visit_in_the_event_cell_is_dropped_and_counted() -> None:
    data = coarsened()
    times, covariate = visits_of(data, 1)
    assert times == [0.0, 2.0]
    # The event row (2, 3] carries the start-of-cell state 5.0, not the dropped visit's 9.0.
    assert covariate == [0.0, 5.0]
    assert (data.time[1], data.event[1]) == (3.0, 2)
    assert data.dropped_visits == 1


def test_a_visit_in_the_censoring_cell_is_kept() -> None:
    data = coarsened()
    times, covariate = visits_of(data, 2)
    assert times == [0.0, 2.0]
    assert covariate == [0.0, 4.0]
    assert (data.time[2], data.event[2]) == (2.0, 0)


def test_a_treatment_change_inside_a_cell_is_counted_and_warned() -> None:
    with pytest.warns(UserWarning, match="1 unit changes treatment between visits inside"):
        data = ContinuousLongitudinalData.from_frame(three_units(), **COLUMNS, resolution=1.0)
    assert data.treatment_changes == 1
    assert data.resolution == 1.0


def test_strict_refuses_a_treatment_change_inside_a_cell() -> None:
    with pytest.raises(DataError, match=r"1 units \(first: 'a'\)"):
        coarsened(strict=True)


def test_a_decision_visit_survives_the_merge() -> None:
    frame = three_units()
    frame.loc[1, "A"] = 1  # unit a decides treatment at 0.3 and carries it at 0.7
    frame["D"] = [True, True, False, True, True, True, True, False]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        data = ContinuousLongitudinalData.from_frame(frame, **COLUMNS, decision="D", resolution=1.0)
    # Unit a's cell (0, 1] merges a decision visit (0.3) with a non-decision one (0.7).
    assert data.decision[np.asarray(data.unit) == 0].tolist() == [True, True]
    # Unit c's censoring-cell visit was not a decision visit and stays one.
    assert data.decision[np.asarray(data.unit) == 2].tolist() == [True, False]


def test_coarsening_whole_day_data_changes_nothing() -> None:
    from tests.studies.continuous_time_longitudinal_law import sample_day

    columns = {**COLUMNS, "baseline": ["W1", "W2"]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        days = ContinuousLongitudinalData.from_frame(sample_day(300, 0), **columns)
        again = days.coarsen(1.0)
    assert again.resolution == 1.0
    assert (again.dropped_visits, again.treatment_changes) == (days.dropped_visits, 0)
    for f in dataclasses.fields(days):
        if f.name in ("resolution", "_weight"):
            continue
        a, b = getattr(days, f.name), getattr(again, f.name)
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and np.array_equal(a, b), f.name
        else:
            assert a == b, f.name


def test_hand_rounded_times_are_refused_and_coarsened_times_fit() -> None:
    """p08: rounding the times by hand leaves zero-length rows the container refuses; the same
    data coarsened by the helper fit."""
    from tests.studies.continuous_time_longitudinal_law import sample_ct

    frame = sample_ct(400, 3)
    columns = {**COLUMNS, "baseline": ["W1", "W2"]}
    rounded = frame.assign(start=np.ceil(frame.start), stop=np.ceil(frame.stop))
    with pytest.raises(DataError, match="only a unit's last row may have zero length"):
        ContinuousLongitudinalData.from_frame(rounded, **columns)
    est = ContinuousLongitudinalTMLE(
        [10.0, 20.0], regimens={"always": 1, "never": 0}, cross_fit=False, random_state=0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = est.fit(frame, **columns, resolution=1.0)
    assert result.record.resolution == 1.0
    label = next(iter(result.estimates.values())).support
    assert any(limit.startswith("Coarsened times: ") for limit in label.limits)
    assert result.to_dict()["record"]["resolution"] == 1.0
    assert "Coarsened times" in str(result.summary())


def test_an_off_grid_target_time_is_refused_naming_the_grid() -> None:
    est = ContinuousLongitudinalTMLE([2.5], regimens={"always": 1, "never": 0}, cross_fit=False)
    with pytest.raises(MethodConfigurationError, match="nearest grid times are 2 and 3"):
        est._planned_fits_data(coarsened())


def test_the_priced_grid_is_the_unique_cell_count() -> None:
    times = [0.1, 0.2, 0.9, 1.0, 1.1, 2.0, 2.05]
    assert grid_on(times, 1.0) == len(set(np.ceil(np.asarray(times) - 1e-9).tolist())) == 3
    assert horizons_on_grid([10.0, 20.0], 0.25)
    assert not horizons_on_grid([2.5], 1.0)


def test_a_resolution_must_be_positive() -> None:
    data = coarsened()
    with pytest.raises(MethodConfigurationError, match="positive finite grid width"):
        data.coarsen(0.0)


# ------------------------------------------------------------------ the priced walk (F5)

from cleverly.learners import _cost as _cost_module  # noqa: E402

#: The calibrated member costs, read before the autouse fixture empties them.
_COSTS = dict(_cost_module.COSTS)


def replicated(horizon: float = 2.5) -> tuple[pd.DataFrame, float]:
    """Twenty copies of :func:`three_units`, half with the treatment flipped, one cause."""
    frames = []
    for r in range(20):
        g = three_units()
        g["id"] = g["id"] + str(r)
        g["W"] = g["W"] + r * 0.01
        g["A"] = (g["A"] + r) % 2
        frames.append(g)
    frame = pd.concat(frames, ignore_index=True)
    frame["event"] = frame["event"].clip(upper=1)
    return frame, horizon


def test_the_walk_cells_are_node_rows_times_grid_times() -> None:
    frame, tau = replicated()
    est = ContinuousLongitudinalTMLE([tau], regimens={"always": 1, "never": 0}, cross_fit=False)
    plan = est.planned_fits(frame, **COLUMNS)
    assert [work.name for work in plan.serial_work] == ["the targeting walk"]
    assert "Serial CPU" in str(plan.summary())
    assert len(plan.walk_frame()) == len(plan.walk)
    # Brute force: the grid holds every exit and later visit at or before tau, and tau.
    exits = frame.groupby("id")["stop"].max()
    visits = frame.loc[frame.start > 0, "start"]
    grid = {*exits[exits <= tau], *visits[visits <= tau], tau}
    assert len(grid) == 7
    per_node = frame.groupby("id").cumcount().value_counts().sort_index().tolist()
    assert per_node == [60, 60, 40]
    for row in plan.walk:
        assert row.times == len(grid)
        assert row.cells == per_node[row.node] * len(grid)
    assert {row.regime for row in plan.walk} == {"always", "never"}


def test_the_plan_states_the_peak_the_fit_checks() -> None:
    from cleverly.survival.longitudinal import _Fit

    frame, tau = replicated()
    est = ContinuousLongitudinalTMLE([tau], regimens={"always": 1, "never": 0}, cross_fit=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        data = ContinuousLongitudinalData.from_frame(frame, **COLUMNS)
    plan = est._planned_fits_data(data)
    fit = _Fit(est, data)
    fit._preflight()
    fit._layout()
    assert plan.predicted_peak_bytes == int(fit.predicted) > 0


class _Stop(Exception):
    """Raised in place of the first learner fit."""


def _first_learner_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.survival.longitudinal import _Fit

    def stop(self: object, cap: int) -> None:
        raise _Stop

    monkeypatch.setattr(_Fit, "_fit_cap", stop)


def test_a_walk_over_the_line_warns_before_any_learner(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly import _cost_check
    from cleverly.exceptions import CostWarning

    monkeypatch.setattr(_cost_module, "COSTS", _COSTS)
    monkeypatch.setattr(_cost_check, "LINE_HOURS", 0.0)
    _first_learner_raises(monkeypatch)
    frame, tau = replicated()
    est = ContinuousLongitudinalTMLE([tau], regimens={"always": 1, "never": 0}, cross_fit=False)
    with pytest.warns(CostWarning, match="The targeting walk"), pytest.raises(_Stop):
        est.fit(frame, **COLUMNS)


def test_a_walk_under_the_line_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.exceptions import CostWarning

    monkeypatch.setattr(_cost_module, "COSTS", _COSTS)
    _first_learner_raises(monkeypatch)
    frame, tau = replicated()
    est = ContinuousLongitudinalTMLE([tau], regimens={"always": 1, "never": 0}, cross_fit=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CostWarning)
        with pytest.raises(_Stop):
            est.fit(frame, **COLUMNS)


def test_the_memory_refusal_names_its_budget_and_the_default_ceiling(monkeypatch):
    from cleverly.survival import _memory

    monkeypatch.setattr(_memory, "available_memory", lambda: 2**20)
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        _memory.check_longitudinal_memory(2**30, None)
    text = str(caught.value)
    assert "the memory available now" in text
    assert "the default ceiling of 2 GiB bounds only the blocks a walk keeps" in text
    assert caught.value.budget == 2**20
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        _memory.check_longitudinal_memory(2**30, 2**20)
    assert "max_memory_bytes=1048576" in str(caught.value)
    assert "ceiling" not in str(caught.value)
    _memory.check_longitudinal_memory(2**20, 2**20)
