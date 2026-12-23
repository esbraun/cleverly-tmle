"""The registry rows that the band-rank placebo study licenses (X82 SJ).

Each row's scope must lie inside passing size and power cells of the committed run, read from
``cells.csv`` and ``properties.csv``. A row licenses a verdict on a fit inside that scope and
leaves a fit outside it descriptive.
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest

from cleverly.validation import refute
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    CalibrationCell,
    FitConfiguration,
    VerdictEvidence,
    check_scope_containment,
    resolve,
)
from cleverly.validation.refute import RefutationTest
from tests.studies import refuter_calibration_band as study

ARTIFACTS = study.STUDY.artifacts
ROOT = Path(__file__).resolve().parents[2]


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if row.study[:1] == (study.STUDY.slug,)]


def _cells() -> dict[str, CalibrationCell]:
    """Every property cell of the run, keyed ``family/cell``, with its recorded configuration."""
    configurations = pd.read_csv(ARTIFACTS / "cells.csv", keep_default_na=False).set_index("cell")
    table = pd.read_csv(ARTIFACTS / "properties.csv")
    cells: dict[str, CalibrationCell] = {}
    for row in table.itertuples():
        name = str(row.cell).split("__", 1)[0]
        recorded = configurations.loc[name]
        events = recorded["min_event_count_min"]
        nodes = recorded["nodes"]
        configuration = FitConfiguration(
            method=str(recorded["method"]),
            estimand_kind=str(recorded["estimand_kind"]),
            outcome_family=str(recorded["outcome_family"]),
            treatment_kind=str(recorded["treatment_kind"]),
            learners=tuple(str(recorded["learners"]).split(" | ")),
            cross_fitting=str(recorded["cross_fitting"]),
            inference=str(recorded["inference"]),
            known_mechanism=str(recorded["known_mechanism"]) == "True",
            n=int(recorded["n"]),
            covariates_per_row=float(recorded["covariates_per_row"]),
            min_event_count=None if events == "" else int(events),
            clusters=None,
            arms=int(recorded["arms"]),
            replicates=int(recorded["replicates"]),
            nodes=None if nodes == "" else int(float(nodes)),
            placebo_draw=str(recorded["placebo_draw"]),
            # The historical table predates this axis. Both study.estimator branches fix
            # classifier explicitly, checked on actual fits in the public regressions below.
            ratio_route="classifier",
        )
        kind: Literal["size", "power"] = "size" if row.property == "refuter_size" else "power"
        cells[f"{row.property}/{row.cell}"] = CalibrationCell(
            kind=kind, passed=bool(row.property_passed), configuration=configuration
        )
    return cells


def test_the_study_registers_one_placebo_row_per_cell() -> None:
    found = {(row.instrument, row.study[1].split("/")[1].split("__")[0]) for row in _rows()}
    assert found == {("placebo", name) for name in study.CELLS}
    assert len(_rows()) == 2


def test_each_cell_recorded_its_declared_draw() -> None:
    configurations = pd.read_csv(ARTIFACTS / "cells.csv", keep_default_na=False).set_index("cell")
    for name, cell in study.CELLS.items():
        assert configurations.loc[name, "placebo_draw"] == cell.placebo_draw


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.study[1])
def test_each_row_lies_inside_its_passing_cells(row: VerdictEvidence) -> None:
    assert check_scope_containment(row, _cells()) == []


@pytest.mark.parametrize("row", _rows(), ids=lambda row: row.study[1])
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
    assert check_scope_containment(row, cells) == [
        f"{row.instrument}/{row.rule}: no passing size cell"
    ]


def test_a_failed_power_cell_would_withdraw_the_row() -> None:
    # The power-side twin of the size control.
    for row in _rows():
        cells = _cells()
        power = row.study[2]
        cells[power] = replace(cells[power], passed=False)
        assert check_scope_containment(row, cells) == [
            f"{row.instrument}/{row.rule}: no passing power cell"
        ]


def _row(cell: str) -> VerdictEvidence:
    return next(row for row in _rows() if row.study[1] == f"refuter_size/{cell}__placebo")


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
def test_a_row_widened_on_its_estimand_or_covariates_fails_containment(cell: str) -> None:
    # Every stated scope value has a control that can fail.
    row = _row(cell)
    assert row.scope.estimand_kinds is not None
    assert row.scope.covariates_per_row_max is not None
    kinds = replace(row.scope, estimand_kinds=row.scope.estimand_kinds | {"ate_policy"})
    assert check_scope_containment(replace(row, scope=kinds), _cells())
    wider = replace(row.scope, covariates_per_row_max=row.scope.covariates_per_row_max * 2)
    assert check_scope_containment(replace(row, scope=wider), _cells())


def test_a_lowered_event_floor_fails_containment() -> None:
    row = _row("LJ1")
    assert row.scope.min_event_count_min == 688
    lower = replace(row.scope, min_event_count_min=687)
    assert check_scope_containment(replace(row, scope=lower), _cells())


@pytest.mark.parametrize(
    "axis, widened",
    [
        ("placebo_draws", frozenset({"band_permute", "band_markov", "permute"})),
        ("nodes", frozenset({None, 2, 3})),
        ("treatment_kinds", frozenset({"continuous", "discrete"})),
    ],
)
def test_a_wider_row_fails_containment(axis: str, widened: frozenset[object]) -> None:
    # A row that claimed the unbanded draw, another node count or a discrete treatment would
    # reach fits no cell ran.
    for row in _rows():
        assert check_scope_containment(
            replace(row, scope=replace(row.scope, **{axis: widened})), _cells()
        )
    for row in _rows():
        smaller = replace(row, scope=replace(row.scope, n_min=1000))
        assert check_scope_containment(smaller, _cells())


def _pj1_placebo(n: int) -> RefutationTest:
    frame = study.draw_point(n, seed=7)
    result = study.fit_cell("PJ1", frame, seed=8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            result,
            estimand=study.CELLS["PJ1"].estimand,
            tests=("placebo",),
            n_replicates=study.REFITS,
            random_state=11,
        )
    return report["placebo"]


def test_a_covered_fit_gets_a_verdict_and_a_smaller_one_does_not() -> None:
    # PJ1's configuration at the calibrated n prints a verdict. Below n_min it is descriptive.
    covered, smaller = _pj1_placebo(2000), _pj1_placebo(1500)
    assert covered.passed is not None
    assert smaller.passed is None
    # X265: a verdict's reading says that the dose follows the band, not that it is independent.
    for test in (covered, smaller):
        assert "independent of covariates" not in test.scope_sentence
        assert "can still depend on the covariates through the band" in test.scope_sentence


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
def test_another_classifier_is_covered_and_the_sentence_names_the_measured_one(cell: str) -> None:
    """X263: the scope names no classifier, and the verdict's sentence says which one was run."""
    measured = _cells()[f"refuter_size/{cell}__placebo"].configuration
    other = replace(measured, learners=(*measured.learners[:-1], "LogisticRegression()"))
    assert other.learners != measured.learners
    for fit in (measured, other):
        resolution = resolve("placebo", "t", fit)
        assert resolution.licensed
        assert "quadratic logistic regression" in resolution.sentence
        assert "product-rate condition, which no cell measured" in resolution.sentence
    # Control: with four refits the same fit is outside the scope, whatever its classifier.
    assert not resolve("placebo", "t", replace(other, replicates=4)).licensed


def test_the_study_page_quotes_the_recorded_rejections() -> None:
    """X262: the prose under Result and the generated table give one count per size cell."""
    table = pd.read_csv(ARTIFACTS / "properties.csv").set_index("cell")
    counts = {
        cell: round(row.rejection_rate * row.replicates)
        for cell in ("PJ1", "LJ1")
        for row in [table.loc[f"{cell}__placebo"]]
    }
    page = " ".join((ROOT / study.STUDY.document).read_text(encoding="utf-8").split())
    trials = int(table.loc["LJ1__placebo"].replicates)
    assert (
        f"The size cells reject in {counts['PJ1']} (PJ1) and {counts['LJ1']} (LJ1) of {trials} "
        "trials" in page
    )


@pytest.mark.parametrize("cell", ["PJ1", "LJ1"])
def test_only_the_measured_ratio_route_is_licensed(cell: str) -> None:
    row = _row(cell)
    cells = _cells()
    assert row.scope.ratio_routes == frozenset({"classifier"})
    for routes in (None, frozenset({"classifier", "density"})):
        widened = replace(row.scope, ratio_routes=routes)
        assert check_scope_containment(replace(row, scope=widened), cells)
    for key in row.study[1:]:
        measured = cells[key].configuration
        assert resolve("placebo", "t", measured).licensed
        for route in ("density", None, "unrecognized"):
            changed = replace(measured, ratio_route=route)
            resolution = resolve("placebo", "t", changed)
            assert not resolution.licensed
            assert resolution.rung == "L0"
            # Change just size or just power. The other endpoint cannot supply its route.
            mutation = replace(cells[key], configuration=changed)
            assert check_scope_containment(row, {**cells, key: mutation})
