"""The reassignment pilot's committed record, and the registry rows it licenses.

The six ``reassignment`` rows of :data:`cleverly.validation._interpretation.VERDICT_EVIDENCE`
cite the pilot's arms as their cells. These tests recompute every gate from the committed
per-sample rows, check that each cited cell passed, and check that each row's scope lies inside
the cells it cites.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import Any

import pytest

from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    VerdictEvidence,
    check_scope_containment,
    fit_configuration,
)
from tests.studies import reassignment_pilot as pilot


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if row.study[:1] == (pilot.STUDY_ID,)]


@pytest.fixture(scope="module")
def recorded() -> dict[str, list[dict[str, Any]]]:
    return pilot.samples()


def test_the_artifact_matches_its_manifest() -> None:
    manifest = json.loads(pilot.MANIFEST.read_text(encoding="utf-8"))
    assert manifest["pilot_commit"] == pilot.PILOT_COMMIT
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((pilot.ARTIFACT / name).read_bytes()).hexdigest() == digest
    assert set(manifest["source_sha256"]) == {f"pilot/{arm}.jsonl" for arm in pilot.ARMS} | {
        "pilot/gates.json"
    }


def test_every_arm_holds_its_declared_samples(recorded: dict[str, list[dict[str, Any]]]) -> None:
    assert set(recorded) == set(pilot.ARMS)
    for arm, rows in recorded.items():
        law, n, pipeline = pilot.ARMS[arm]
        assert [row["index"] for row in rows] == list(range(len(rows))), arm
        assert {(row["law"], row["n"], row["pipeline"]) for row in rows} == {(law, n, pipeline)}
        assert all(row["status"] == "ok" for row in rows), arm


def test_the_gates_recompute_from_the_rows(recorded: dict[str, list[dict[str, Any]]]) -> None:
    record = json.loads(pilot.GATES.read_text(encoding="utf-8"))
    committed = {**record["gates"], **record["controls"], "S6": record["S6"]}
    recomputed = pilot.gates(recorded)
    assert set(recomputed) <= set(committed)
    for name, gate in recomputed.items():
        for key, value in gate.items():
            if key == "any_fails":
                continue
            assert committed[name][key] == pytest.approx(value, rel=1e-9), (name, key)


def test_a_moved_row_moves_its_gate(recorded: dict[str, list[dict[str, Any]]]) -> None:
    # Deliberate-mutation control: push three P-ok2 bias intervals above the band and the
    # witness gate's cap of two is exceeded.
    rows = {arm: [dict(row) for row in values] for arm, values in recorded.items()}
    for row in rows["C-P-ok2"][:3]:
        row["bias_lower"], row["bias_upper"] = 0.5, 0.9
    assert not pilot.gates(rows)["G2"]["passed"]


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.rule}/{row.study[1]}")
def test_each_row_cites_cells_that_ran_and_passed(row: VerdictEvidence) -> None:
    cells = pilot.cells()
    assert row.study[1:]
    for cell in row.study[1:]:
        assert cell in cells, cell
        assert cells[cell].passed, cell
    assert {cells[cell].kind for cell in row.study[1:]} == {"size", "power"}
    assert not row.exact


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.rule}/{row.study[1]}")
def test_each_row_lies_inside_its_cells(row: VerdictEvidence) -> None:
    # The SE-ratio rows also cite the in-sample P-ins arm, which shows the reading detects an
    # understated SE; their cross-fitted P-mis power cell already covers the scope.
    assert check_scope_containment(row, pilot.cells()) == []


def test_the_rows_cover_six_rules_on_two_families() -> None:
    found = {(row.rule, next(iter(row.scope.outcome_families or ()))) for row in _rows()}
    assert found == {
        (rule, family)
        for rule in ("bias_band", "se_ratio_band", "coverage_band")
        for family in ("gaussian", "binomial")
    }


def test_a_failed_size_cell_withdraws_the_row() -> None:
    row = next(row for row in _rows() if row.rule == "bias_band")
    cells = pilot.cells()
    for cell in row.study[1:]:
        if cells[cell].kind == "size":
            cells[cell] = replace(cells[cell], passed=False)
    assert f"{row.instrument}/{row.rule}: no passing size cell" in check_scope_containment(
        row, cells
    )


@pytest.mark.parametrize("arm", ["B-P-mis", "L2s-P-qg"])
def test_the_recorded_event_counts_redraw(
    arm: str, recorded: dict[str, list[dict[str, Any]]]
) -> None:
    law, n, _ = pilot.ARMS[arm]
    for row in recorded[arm][:2]:
        assert pilot.min_event_count(law, n, row["sample_seed"]) == row["min_event_count"]


@pytest.mark.parametrize("pipeline", ["P-mis", "P-ins"])
def test_a_real_fit_records_the_cells_configuration(pipeline: str) -> None:
    # The cells state the configuration by hand; a real fit of the same pipeline must agree on
    # every axis the rows' scope reads, apart from n.
    from tests.studies import _learner_assessment_laws as laws
    from tests.studies import learner_assessment_reassignment as study

    arm = {"P-mis": "C-P-mis", "P-ins": "C-P-ins"}[pipeline]
    claimed = pilot.cells()[arm].configuration
    frame = laws.draw_law("L1", 400, 7)
    actual = fit_configuration(study.fit("L1", pipeline, frame, 7), "ate")
    for axis in (
        "method",
        "estimand_kind",
        "outcome_family",
        "treatment_kind",
        "cross_fitting",
        "inference",
        "known_mechanism",
        "arms",
        "nodes",
        "targeting",
        "in_sample_adaptive",
    ):
        assert getattr(actual, axis) == getattr(claimed, axis), axis
    assert actual.covariates_per_row * actual.n == pytest.approx(claimed.covariates_per_row * 1000)
