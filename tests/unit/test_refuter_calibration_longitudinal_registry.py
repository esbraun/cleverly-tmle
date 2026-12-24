"""The registry rows that the longitudinal refutation study licenses (X82 SL).

Each row's scope must lie inside passing size and power cells of the committed run, read from
``cells.csv`` and ``properties.csv``. A row licenses a verdict on a fit inside that scope and
leaves a fit outside it descriptive.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import replace
from typing import Any, Literal

import pandas as pd
import pytest

from cleverly.learners import GLM
from cleverly.longitudinal import SequentialIPW
from cleverly.validation import refute
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    CalibrationCell,
    FitConfiguration,
    VerdictEvidence,
    check_scope_containment,
    fit_configuration,
)
from tests.studies.refuter_calibration_longitudinal import (
    CELLS,
    COLUMNS,
    PLACEBO_DRAW,
    REFERENCE,
    REGIMENS,
    STUDY,
    draw_end_of_study,
    draw_law,
    estimator,
    fit_cell,
)

ARTIFACTS = STUDY.artifacts

#: The refit count each instrument resolves its reading at. ``refute`` resolves a
#: negative-control reading at one refit, so its cells carry that count.
REFITS = {"placebo": 20, "subset": 20, "negative_control": 1}


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if row.study[:1] == (STUDY.slug,)]


#: The axes that ``cells.csv`` predates (X320).
DESIGN_AXES = (
    "decisions",
    "horizon",
    "survival_model",
    "regimens",
    "procedure",
    "targeting",
    "weighted",
    "target",
)


def _design(name: str) -> dict[str, Any]:
    """Those axes as the study declares cell ``name``, never as its row states them."""
    cell = CELLS[name]
    declared = estimator(cell, 0)
    treatments = COLUMNS[cell.law]["treatment"]
    if cell.estimator == "ipsi":
        kinds = [f"incremental x{tilt.delta:g}" for tilt in declared.regimens.values()]
        target = " and ".join(sorted(kinds))
    else:
        assert set(REGIMENS.values()) == {0, 1}
        kinds = ["static", "static"]
        target = "static plans that differ at every decision"
    procedures = {
        "ipw": lambda: declared.normalization,
        "gformula": lambda: f"draws={declared.n_draws}",
        "snmm": lambda: "intercept blips" if declared.blip_features is None else "feature blips",
    }
    return {
        "decisions": len(treatments),
        "horizon": len(treatments),
        "survival_model": declared.survival_model if cell.law == "survival" else None,
        "regimens": " and ".join(sorted(kinds)),
        "procedure": procedures.get(cell.estimator, lambda: None)(),
        "targeting": None,
        "weighted": "weights" in COLUMNS[cell.law],
        "target": target,
    }


@pytest.mark.parametrize("name", CELLS)
def test_a_fresh_fit_records_the_declared_design(name: str) -> None:
    cell = CELLS[name]
    result = fit_cell(name, draw_law(cell.law, 1000, 7), 3)
    recorded = fit_configuration(result, cell.estimand)
    assert {axis: getattr(recorded, axis) for axis in DESIGN_AXES} == _design(name)


def _cells() -> dict[str, CalibrationCell]:
    """Every property cell of the run, keyed ``family/cell``, with its recorded configuration."""
    configurations = pd.read_csv(ARTIFACTS / "cells.csv", keep_default_na=False).set_index("cell")
    properties = pd.read_csv(ARTIFACTS / "properties.csv")
    cells: dict[str, CalibrationCell] = {}
    for row in properties.itertuples():
        name, reading = str(row.cell).split("__", 1)
        recorded = configurations.loc[name]
        instrument = next(key for key in REFITS if reading.startswith(key))
        events = recorded["min_event_count_min"]
        configuration = FitConfiguration(
            method=str(recorded["method"]),
            estimand_kind=str(recorded["estimand_kind"]),
            # The control of law E is Gaussian, and ``refute`` scopes a control reading by it.
            outcome_family=(
                "gaussian" if instrument == "negative_control" else str(recorded["outcome_family"])
            ),
            treatment_kind=str(recorded["treatment_kind"]),
            learners=tuple(str(recorded["learners"]).split(" | ")),
            cross_fitting=str(recorded["cross_fitting"]),
            inference=str(recorded["inference"]),
            known_mechanism=str(recorded["known_mechanism"]) == "True",
            n=int(recorded["n"]),
            covariates_per_row=float(recorded["covariates_per_row"]),
            min_event_count=(
                None if instrument == "negative_control" or events == "" else int(events)
            ),
            clusters=None,
            arms=int(recorded["arms"]),
            replicates=REFITS[instrument],
            nodes=int(recorded["nodes"]),
            placebo_draw=PLACEBO_DRAW if instrument == "placebo" else None,
            # Law S censors and law E does not (the study's docstring); the recorded L1
            # fingerprints hold the censoring learner the others lack.
            coarsened=str(recorded["outcome_family"]) == "survival",
            **_design(name),
        )
        kind: Literal["size", "power"] = "size" if row.property == "refuter_size" else "power"
        cells[f"{row.property}/{row.cell}"] = CalibrationCell(
            kind=kind, passed=bool(row.property_passed), configuration=configuration
        )
    return cells


#: Readings the study registered whose rows were withdrawn: a valid SDR pipeline on another law
#: inside the same scope was rejected at 0.127 against the study law's 0.045 (X130 plan 2.2).
WITHDRAWN = frozenset({"subset"})


def test_the_study_registers_one_row_per_size_reading() -> None:
    expected = {
        (instrument, cell)
        for cell, declared in CELLS.items()
        for reading in declared.readings
        for instrument in [
            {
                "placebo": "placebo",
                "subset": "subset",
                "negative_control": "negative_control_outcome",
            }[reading]
        ]
        if instrument not in WITHDRAWN
    }
    found = {(row.instrument, row.study[1].split("/")[1].split("__")[0]) for row in _rows()}
    assert found == expected
    assert len(_rows()) == 13


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.study[1]}")
def test_each_row_lies_inside_its_passing_cells(row: VerdictEvidence) -> None:
    assert check_scope_containment(row, _cells()) == []


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.instrument}-{row.study[1]}")
def test_each_row_names_cells_the_run_recorded(row: VerdictEvidence) -> None:
    cells = _cells()
    assert all(cell in cells for cell in row.study[1:])
    kinds = {cells[cell].kind for cell in row.study[1:]}
    assert kinds == {"size", "power"}


def test_a_failed_size_cell_would_withdraw_the_row() -> None:
    # Deliberate-mutation control: the containment check reads the recorded verdicts.
    row = _rows()[0]
    cells = _cells()
    size = row.study[1]
    cells[size] = replace(cells[size], passed=False)
    assert check_scope_containment(row, cells) == [
        f"{row.instrument}/{row.rule}: no passing size cell"
    ]


def test_a_wider_row_fails_containment() -> None:
    # A row that claimed n = 500, or an in-sample fit with an adaptive learner, would reach
    # fits no cell ran.
    row = _rows()[0]
    wider = replace(row, scope=replace(row.scope, n_min=500))
    assert check_scope_containment(wider, _cells())
    assert not row.scope.in_sample_adaptive
    adaptive = replace(row, scope=replace(row.scope, in_sample_adaptive=True))
    assert check_scope_containment(adaptive, _cells())


#: The scope field of each design axis, and one value no cell ran.
UNMEASURED = {
    "decisions": 1,
    "horizons": 1,
    "survival_models": "hazard",
    "regimens": "dynamic and static",
    "procedures": "another",
    "targeting_schemes": "one_step",
    "weighted": True,
    "targets": "another",
}


@pytest.mark.parametrize("field", UNMEASURED)
@pytest.mark.parametrize("cell", ["L1", "SN1"])
def test_a_row_dropped_or_widened_on_a_design_axis_fails_containment(cell: str, field: str) -> None:
    # Deliberate-mutation controls for the axes of X320, whose loss would let the row reach
    # another survival model, design, time, regimen, setting, targeting or weighting.
    (row,) = [item for item in _rows() if item.study[1] == f"refuter_size/{cell}__placebo"]
    covered = getattr(row.scope, field)
    dropped = replace(row, scope=replace(row.scope, **{field: None}))
    assert f"placebo/t: axis {field} is unrestricted" in check_scope_containment(dropped, _cells())
    wider = replace(row, scope=replace(row.scope, **{field: covered | {UNMEASURED[field]}}))
    assert any(
        "has no passing size cell" in text for text in check_scope_containment(wider, _cells())
    )


@pytest.mark.parametrize("axis", ["target", "procedure", "weighted"])
def test_the_cells_hold_what_the_study_declares(axis: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Mutation control on the record and not on the built cell.
    module = sys.modules[__name__]
    actual = _design
    other = True if axis == "weighted" else "another"
    monkeypatch.setattr(module, "_design", lambda name: actual(name) | {axis: other})
    assert all(check_scope_containment(row, _cells()) for row in _rows())


def _ipw_placebo(n: int) -> bool | None:
    frame = draw_end_of_study(n, 7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = SequentialIPW(
            REGIMENS, reference=REFERENCE, treatment_learner=GLM(), simultaneous=False
        ).fit(frame, **COLUMNS["end_of_study"])
        report = refute(
            result,
            estimand="ate_regimen[always vs never]",
            tests=("placebo",),
            n_replicates=20,
            random_state=11,
        )
    return report["placebo"].passed


def test_a_covered_fit_gets_a_verdict_and_a_smaller_one_does_not() -> None:
    # B2's configuration at the calibrated n prints a verdict. Below n_min it is descriptive.
    assert _ipw_placebo(1000) is not None
    assert _ipw_placebo(600) is None
