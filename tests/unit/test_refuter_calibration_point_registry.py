"""The registry rows that the point-treatment refutation study licenses (X82 SP).

Each row's scope must lie inside passing size and power cells of the committed run, read from
``cells.csv`` and ``properties.csv``. A row licenses a verdict on a fit inside that scope and
leaves a fit outside it descriptive.
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import replace
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from cleverly.validation import refute
from cleverly.validation._interpretation import (
    _POINT_CELLS,
    VERDICT_EVIDENCE,
    CalibrationCell,
    FitConfiguration,
    VerdictEvidence,
    check_scope_containment,
    method_axis,
)
from tests.studies import refuter_calibration_point as study
from tests.studies import refuter_calibration_point_properties as properties
from tests.unit import _verdict_record_support as record

ARTIFACTS = study.STUDY.artifacts

#: The refit count each instrument resolves its reading at. ``refute`` resolves a
#: negative-control reading at one refit.
REFITS = {"placebo": 20, "subset": 20, "negative_control": 1}

INSTRUMENTS = {
    "placebo": "placebo",
    "subset": "subset",
    "negative_control": "negative_control_outcome",
}


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if row.study[:1] == (study.STUDY.slug,)]


@functools.cache
def _control_events(name: str, column: str = "NC", trials: int = study.SIZE_TRIALS) -> int:
    """The smallest arm event count of a binary negative control over the cell's trials.

    ``refute`` scopes a negative-control reading by the control's own event count, which
    ``cells.csv`` does not record. The draws are deterministic, so the count is recomputed:
    the valid control ``NC`` over the size trials, and the confounded control ``NCU`` over
    the power trials.
    """
    counts = []
    for trial in range(trials):
        frame = properties._draw(name, trial)
        for arm in (0.0, 1.0):
            control = frame.loc[frame["A"] == arm, column].to_numpy()
            events = int(np.count_nonzero(control > 0.5))
            counts += [events, control.size - events]
    return min(counts)


def _method(name: str, recorded: str) -> str:
    """The method axis of a cell, as the run recorded it, which the declared estimator must give.

    The axis names a ``CTMLE`` cell's strategy (``CTMLE[greedy]``), so the recorded value and
    the declared estimator's axis are compared whole.
    """
    axis = method_axis(study.estimator(study.CELLS[name], seed=0))
    assert axis == recorded
    return recorded


def _recorded_table() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS / "cells.csv", keep_default_na=False)


def _cells(table: pd.DataFrame | None = None) -> dict[str, CalibrationCell]:
    """Every property cell of the run, keyed ``family/cell``, with its recorded configuration."""
    configurations = (_recorded_table() if table is None else table).set_index("cell")
    properties_table = pd.read_csv(ARTIFACTS / "properties.csv")
    cells: dict[str, CalibrationCell] = {}
    for row in properties_table.itertuples():
        name, reading = str(row.cell).split("__", 1)
        recorded = configurations.loc[name]
        instrument = next(key for key in REFITS if reading.startswith(key))
        events = recorded["min_event_count_min"]
        if events == "":
            count = None
        elif reading == "negative_control_confounded":
            count = _control_events(name, "NCU", study.POWER_TRIALS)
        elif instrument == "negative_control":
            count = _control_events(name)
        else:
            count = int(events)
        configuration = FitConfiguration(
            method=_method(name, str(recorded["method"])),
            estimand_kind=str(recorded["estimand_kind"]),
            outcome_family=str(recorded["outcome_family"]),
            treatment_kind=str(recorded["treatment_kind"]),
            learners=tuple(str(recorded["learners"]).split(" | ")),
            cross_fitting=str(recorded["cross_fitting"]),
            inference=str(recorded["inference"]),
            known_mechanism=str(recorded["known_mechanism"]) == "True",
            n=int(recorded["n"]),
            covariates_per_row=float(recorded["covariates_per_row"]),
            min_event_count=count,
            clusters=None,
            arms=int(recorded["arms"]),
            replicates=REFITS[instrument],
            nodes=None,
            placebo_draw=study.PLACEBO_DRAW if instrument == "placebo" else None,
            **record.new_axes(
                record.recorded(study.STUDY.slug, name),
                weighted=str(recorded["weighted"]) == "True",
            ),
        )
        kind: Literal["size", "power"] = "size" if row.property == "refuter_size" else "power"
        cells[f"{row.property}/{row.cell}"] = CalibrationCell(
            kind=kind, passed=bool(row.property_passed), configuration=configuration
        )
    return cells


def _problems(row: VerdictEvidence, cells: dict[str, CalibrationCell]) -> list[str]:
    """The containment check, with the raw curve of the committed run and today's default."""
    pairs = record.carried(
        study.STUDY.slug, cells, lambda key: key.split("/", 1)[1].split("__", 1)[0]
    )
    return check_scope_containment(row, pairs)


#: Readings the study registered whose rows were withdrawn: a pilot on another law inside the
#: same scope measured the subset test's false-reject rate at 0.14 (X130 plan 2.2), so a point
#: subset test is a reading.
WITHDRAWN = frozenset({"subset"})


def test_the_study_registers_one_row_per_size_reading() -> None:
    expected = {
        (INSTRUMENTS[reading], name)
        for name, cell in study.CELLS.items()
        for reading in cell.readings
        if INSTRUMENTS[reading] not in WITHDRAWN
        # T3's placebo cells read the T2 placebo row, since without learner pins the two cells
        # license the same fits (X129 PR 4).
        and (name, reading) != ("T3", "placebo")
    }
    found = {(row.instrument, row.study[1].split("/")[1].split("__")[0]) for row in _rows()}
    assert found == expected
    assert len(_rows()) == 8


def test_the_negative_control_floors_are_the_recomputed_counts() -> None:
    # The floor is the larger of the size cell's and the power cell's minimum, so the row
    # covers no fit with fewer control events than either cell ran.
    for name, values in _POINT_CELLS.items():
        if "negative_control" in study.CELLS[name].readings and values[1] == "binomial":
            size = _control_events(name)
            power = _control_events(name, "NCU", study.POWER_TRIALS)
            assert values[-1] == max(size, power)


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.study[1]}")
def test_each_row_lies_inside_its_passing_cells(row: VerdictEvidence) -> None:
    assert _problems(row, _cells()) == []


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.study[1]}")
def test_each_row_names_cells_the_run_recorded(row: VerdictEvidence) -> None:
    cells = _cells()
    assert all(cell in cells for cell in row.study[1:])
    assert {cells[cell].kind for cell in row.study[1:]} == {"size", "power"}


def test_a_failed_size_cell_would_withdraw_the_row() -> None:
    # Deliberate-mutation control: the containment check reads the recorded verdicts.
    row = _rows()[0]
    cells = _cells()
    size = row.study[1]
    cells[size] = replace(cells[size], passed=False)
    assert _problems(row, cells) == [f"{row.instrument}/{row.rule}: no passing size cell"]


def test_a_wider_row_fails_containment() -> None:
    # A row that claimed n = 1,000, another C-TMLE strategy or a lower event floor would
    # reach fits no cell ran.
    row = _rows()[0]
    assert _problems(replace(row, scope=replace(row.scope, n_min=1000)), _cells())
    greedy = next(row for row in _rows() if row.scope.methods == frozenset({"CTMLE[greedy]"}))
    oat = replace(greedy, scope=replace(greedy.scope, methods=frozenset({"CTMLE[oat:shared]"})))
    assert _problems(oat, _cells())
    control = next(
        row
        for row in _rows()
        if row.instrument == "negative_control_outcome" and row.scope.min_event_count_min
    )
    assert control.scope.min_event_count_min is not None
    lower = replace(
        control,
        scope=replace(control.scope, min_event_count_min=control.scope.min_event_count_min - 1),
    )
    assert _problems(lower, _cells())


@pytest.mark.parametrize("axis", ["weighted", "targets", "procedures", "targeting_schemes"])
def test_a_row_dropped_or_widened_on_an_axis_of_the_fit_fails_containment(axis: str) -> None:
    for row in _rows():
        dropped = replace(row, scope=replace(row.scope, **{axis: None}))
        assert any(f"axis {axis} is unrestricted" in text for text in _problems(dropped, _cells()))
        other = True if axis == "weighted" else "another"
        wider = replace(row, scope=replace(row.scope, **{axis: getattr(row.scope, axis) | {other}}))
        assert any("has no passing size cell" in text for text in _problems(wider, _cells()))


def test_the_cells_hold_what_the_study_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    # Mutation controls on the record and not on the built cell: a builder that left a field at
    # its default would pass these rows.
    weighted = _recorded_table().assign(weighted="True")
    assert all(_problems(row, _cells(weighted)) for row in _rows())
    actual = record.recorded
    for axis in ("target", "procedure"):
        with monkeypatch.context() as patch:
            patch.setattr(
                record,
                "recorded",
                lambda *key, axis=axis: replace(actual(*key), **{axis: "another"}),
            )
            assert all(_problems(row, _cells()) for row in _rows())


def test_a_row_may_not_name_a_target_without_a_text() -> None:
    row = _rows()[0]
    unnamed = replace(row, scope=replace(row.scope, targets=frozenset({None, "unnamed"})))
    assert any("holds 'unnamed'" in text for text in _problems(unnamed, _cells()))


def test_a_placebo_row_widened_to_the_band_draw_fails_containment() -> None:
    # Deliberate-mutation control of the placebo-draw axis (X82 part J): no SP cell ran the
    # band-rank draw, so a placebo row that claimed it would reach fits no cell ran.
    placebo = next(row for row in _rows() if row.instrument == "placebo")
    assert placebo.scope.placebo_draws == frozenset({"permute"})
    assert _problems(placebo, _cells()) == []
    widened = replace(
        placebo,
        scope=replace(placebo.scope, placebo_draws=frozenset({"permute", "band_permute"})),
    )
    assert _problems(widened, _cells())
    control = next(row for row in _rows() if row.instrument == "negative_control_outcome")
    assert control.scope.placebo_draws is None
    marked = replace(control, scope=replace(control.scope, placebo_draws=frozenset({"permute"})))
    assert _problems(marked, _cells())


def _t2_placebo(n: int) -> bool | None:
    frame = study.draw_law("binomial", n, seed=7)
    result = study.fit_cell("T2", frame, seed=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(result, tests=("placebo",), n_replicates=20, random_state=11)
    return report["placebo"].passed


def test_a_covered_fit_gets_a_verdict_and_a_smaller_one_does_not() -> None:
    # T2's configuration at the calibrated n prints a verdict. Below n_min it is descriptive.
    assert _t2_placebo(2000) is not None
    assert _t2_placebo(1500) is None


def test_a_point_subset_test_is_a_reading_inside_the_old_scope() -> None:
    # T1's configuration at the calibrated n once printed a subset verdict. The rows were
    # withdrawn (X130 plan 2.2), so the record prints rho and its p-value and says why it gives
    # no verdict. The placebo on the same fit keeps its verdict, so the scope still covers it.
    frame = study.draw_law("gaussian", 2000, seed=7)
    result = study.fit_cell("T1", frame, seed=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(result, tests=("subset", "placebo"), n_replicates=20, random_state=11)
    subset = report["subset"]
    assert subset.passed is None
    assert subset.statistic is not None and np.isfinite(subset.statistic)
    assert subset.statistic_pvalue is not None
    assert (
        subset.withheld
        == "the subset test is a reading on this fit and gives no verdict (pilots on other laws)"
    )
    assert "0.14 over 1,200 data sets" in subset.scope_sentence
    assert report["placebo"].passed is not None
