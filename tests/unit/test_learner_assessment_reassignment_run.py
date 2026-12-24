"""The registered reassignment run, its framework mapping, and the registry rows it licenses.

The declared run of :mod:`tests.studies.learner_assessment_reassignment` is committed under
``tests/canonical/learner_assessment_reassignment/run``. These tests recompute every rule from the
committed rows with the study's own ``summarize``, map the rows onto the framework's property
rows and recompute every rule again from those, check that a moved row moves its rule
(deliberate-mutation controls), check that the six ``reassignment`` rows of the verdict registry
cite cells that held and lie inside them, and pin the primary phase's declaration.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    VerdictEvidence,
    check_scope_containment,
    fit_configuration,
)
from tests.canonical import property_smoke
from tests.studies import learner_assessment_reassignment as study
from tests.studies import learner_assessment_reassignment_properties as properties
from tests.studies import learner_assessment_reassignment_record as record
from tests.studies.evidence.manifest import read_rows


def _approx(committed: Any, recomputed: Any, where: str = "") -> None:
    """Equal, with floats to a relative 1e-9 so a library's rounding cannot fail the check."""
    if isinstance(committed, dict):
        assert isinstance(recomputed, dict) and set(committed) == set(recomputed), where
        for key in committed:
            _approx(committed[key], recomputed[key], f"{where}/{key}")
    elif isinstance(committed, list):
        assert isinstance(recomputed, list) and len(committed) == len(recomputed), where
        for index, (left, right) in enumerate(zip(committed, recomputed, strict=True)):
            _approx(left, right, f"{where}[{index}]")
    elif isinstance(committed, float) and not isinstance(committed, bool):
        assert recomputed == pytest.approx(committed, rel=1e-9, abs=1e-12), where
    else:
        assert committed == recomputed, where


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    return record.committed_verdicts()


@pytest.fixture(scope="module")
def property_rows() -> pd.DataFrame:
    return properties.generate_property_rows()


def _rows() -> list[VerdictEvidence]:
    return [row for row in VERDICT_EVIDENCE if row.study[:1] == (record.STUDY_ID,)]


# ---- the committed run -------------------------------------------------------------------------


def test_the_run_is_the_three_shards_of_one_commit() -> None:
    manifest = json.loads((record.RUN / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["study"] == "learner-assessment-reassignment"
    assert manifest["provenance"]["commit"] == record.RUN_COMMIT
    assert manifest["provenance"]["dirty"] is False
    assert set(manifest["provenance"]["module_sha256"]) == set(study.STUDY_MODULES)
    assert [shard["shard"] for shard in manifest["shards"]] == ["0/3", "1/3", "2/3"]
    for shard, branch in zip(manifest["shards"], record.RUN_BRANCHES, strict=True):
        assert shard["directory"].startswith(f"{branch}/run-checkpoints/shard-")
        assert shard["sessions"]


def test_the_rows_hash_to_the_record() -> None:
    assert record.rows_sha256() == record.RUN_ROWS_SHA256
    names = {path.name for path in record.row_files()}
    assert names == {f"{arm.name}.jsonl" for arm in study.ARMS} | {
        f"{entry.name}.jsonl" for entry in study.ENTRIES
    }


def test_a_tampered_row_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The copy stands in for the committed run. Untouched, it hashes to the record and maps;
    # one moved reading, read through an alias of the same directory, is refused.
    out = _mutable_run(tmp_path)
    monkeypatch.setattr(record, "RUN", out)
    properties.run_rows(out)

    def moved(row: dict[str, Any]) -> None:
        row["shipped"]["bias"]["estimate"] += 1e-9

    _rewrite(out / "L1-1000-P-ok2.jsonl", moved, 1)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(out, target_is_directory=True)
    except OSError as exc:
        if sys.platform != "win32" or exc.winerror != 1314:
            raise
        # Without symlink privilege, a directory junction still requires resolving the
        # alias to recognize the committed run. Keep all paths out of the command.
        subprocess.run(
            ["cmd.exe", "/d", "/c", "mklink", "/J", "alias", "run"], cwd=tmp_path, check=True
        )
    assert alias != out and alias.resolve() == out.resolve()
    with pytest.raises(RuntimeError, match="do not hash to RUN_ROWS_SHA256"):
        properties.run_rows(alias)


def test_every_arm_holds_its_declared_samples() -> None:
    samples, entries = properties.run_rows()
    for arm in study.ARMS:
        assert [row["index"] for row in samples[arm.name]] == list(range(arm.count)), arm.name
        assert {row["arm"] for row in samples[arm.name]} == {arm.name}
        assert all(row["draws"] == study.DRAWS for row in samples[arm.name]), arm.name
    for entry in study.ENTRIES:
        assert sum(len(chunk["psi"]) for chunk in entries[entry.name]) == study.ENTRY_DRAWS


def test_the_verdicts_recompute_from_the_rows(committed: dict[str, Any]) -> None:
    _approx(committed, record.recomputed_verdicts())


def test_every_rule_holds_as_declared(committed: dict[str, Any]) -> None:
    assert set(committed["rules"]) == {rule.name for rule in study.RULES}
    assert {name for name, shown in committed["rules"].items() if shown["passed"] is not True} == (
        set()
    )
    assert committed["consequences"] == {}
    for rule in study.FALSE_ALARM_RULES:
        shown = committed["rules"][rule.name]
        assert shown["withheld"] == shown["errors"] == 0, rule.name


def _mutable_run(tmp_path: Path) -> Path:
    out = tmp_path / "run"
    shutil.copytree(record.RUN, out)
    return out


def _rewrite(path: Path, change: Any, count: int) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows[:count]:
        change(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_a_moved_row_moves_its_rule(tmp_path: Path) -> None:
    # Deliberate-mutation control: push six P-ok3 bias intervals above their band and the
    # binary witness gate's cap of five is exceeded, which withdraws the binary claim.
    out = _mutable_run(tmp_path)

    def fail(row: dict[str, Any]) -> None:
        row["shipped"]["bias"] |= {"lower": 0.3, "upper": 0.9, "estimate": 0.6, "outside": True}

    _rewrite(out / "L2-4000-P-ok3.jsonl", fail, 6)
    shown = record.recomputed_verdicts(out)
    assert shown["rules"]["B2 L2-4000 P-ok3"]["fails"] == 6
    assert shown["rules"]["B2 L2-4000 P-ok3"]["passed"] is False
    assert "B2 L2-4000 P-ok3" in shown["consequences"]
    assert record.cells(shown["rules"])["L2-4000-P-ok3"].passed is False


def test_a_lost_row_leaves_its_rule_unsettled(tmp_path: Path) -> None:
    out = _mutable_run(tmp_path)
    path = out / "L1-1000-P-mis.jsonl"
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(True)[1:]))
    shown = record.recomputed_verdicts(out)
    assert shown["rules"]["G1 L1-1000"] == {"passed": None, "reason": "incomplete: 29 of 30"}
    assert record.cells(shown["rules"])["L1-1000-P-mis"].passed is False


# ---- the framework mapping ---------------------------------------------------------------------


def test_the_property_rows_recompute_every_rule(
    committed: dict[str, Any], property_rows: pd.DataFrame
) -> None:
    readings = properties.rule_readings(property_rows)
    assert set(readings) == set(committed["rules"])
    for name, shown in readings.items():
        expected = committed["rules"][name]
        assert shown.pop("consistent") is True, name
        for key, value in shown.items():
            _approx(expected[key], json.loads(json.dumps(value)), f"{name}/{key}")
    assert all(properties.rule_verdicts(property_rows).values())


def test_the_property_entries_match_the_run(
    committed: dict[str, Any], property_rows: pd.DataFrame
) -> None:
    _approx(committed["entries"], json.loads(json.dumps(properties.statuses_of(property_rows))))


def test_a_rule_cell_that_disagrees_with_its_readings_fails(property_rows: pd.DataFrame) -> None:
    # Deliberate-mutation control on the consistency check: clear one false alarm's count while
    # its reading still lies outside the band.
    rows = property_rows.copy()
    reading = (rows["cell"] == "L1-1000-P-ok2__bias") & (rows["replicate"] == 3)
    rows.loc[reading, "rejected"] = 1
    shown = properties.rule_readings(rows)["G2 L1-1000"]
    assert shown["consistent"] is False and shown["passed"] is None
    assert properties.rule_verdicts(rows)["G2 L1-1000"] is False


def test_moved_readings_and_counts_move_the_rule(property_rows: pd.DataFrame) -> None:
    # Six P-qg samples' coverage wholly below its band, with their counts: B3's cap of seven
    # holds at six and fails at eight.
    rows = property_rows.copy()
    for count, expected in ((6, True), (8, False)):
        moved = rows.copy()
        chosen = moved["replicate"] < count
        coverage = chosen & (moved["cell"] == "L2-4000-P-qg__coverage")
        moved.loc[coverage, ["estimate", "rejected"]] = [0.5, 1]
        moved.loc[chosen & (moved["cell"] == "L2-4000-P-qg__false_alarm"), "rejected"] = 1
        shown = properties.rule_readings(moved)["B3 L2-4000"]
        assert shown["consistent"] is True
        assert shown["passed"] is expected, count


def test_a_lost_entry_draw_unsettles_the_gates_it_decides(property_rows: pd.DataFrame) -> None:
    rows = property_rows.loc[
        ~((property_rows["cell"] == "L1-4000-P-qg__direct") & (property_rows["replicate"] == 0))
    ]
    shown = properties.rule_readings(rows)["G3 L1-4000"]
    assert shown["passed"] is None


def test_the_committed_property_files_regenerate(tmp_path: Path) -> None:
    summary, failure_files = property_smoke.run(
        properties,
        record.STUDY,
        generate=properties.generate_property_rows,
        output=tmp_path,
    )
    assert failure_files == ()
    regenerated = read_rows(tmp_path / "property-replicates.parquet")
    stored = read_rows(record.ARTIFACTS / "property-replicates.parquet")
    pd.testing.assert_frame_equal(regenerated, stored, check_exact=False, rtol=1e-12)
    published = pd.read_csv(record.ARTIFACTS / "properties.csv")
    fresh = pd.read_csv(tmp_path / "properties.csv")
    pd.testing.assert_frame_equal(fresh, published, check_exact=False, rtol=1e-9)
    gated = published.loc[published["property"] == record.RULE_FAMILY]
    assert set(gated["cell"]) == {cell for _, cell in properties.RULE_CELLS.values()}
    assert gated["passed"].all()
    assert summary.loc[summary["property"] == record.RULE_FAMILY, "passed"].all()


def test_the_property_cells_are_the_declared_ones(property_rows: pd.DataFrame) -> None:
    declared = {(cell.property, cell.cell): cell for cell in properties.declared_cells()}
    assert set(declared) == {
        (family, cell) for family, cells in record.PROPERTY_CELLS.items() for cell in cells
    }
    counts = property_rows.groupby(["property", "cell"]).size().to_dict()
    assert counts == {key: cell.replicates for key, cell in declared.items()}
    roles = property_rows.groupby(["property", "cell"])["role"].first().to_dict()
    assert roles == {key: cell.role for key, cell in declared.items()}


def test_the_rows_refuse_a_reading_outside_its_interval(tmp_path: Path) -> None:
    out = _mutable_run(tmp_path)

    def broken(row: dict[str, Any]) -> None:
        row["shipped"]["coverage"]["estimate"] = 2.0

    _rewrite(out / "L1-1000-P-ok2.jsonl", broken, 1)
    with pytest.raises(RuntimeError, match="L1-1000-P-ok2 sample 0: shipped coverage"):
        properties.run_rows(out)


# ---- the registry rows -------------------------------------------------------------------------


def test_the_rows_cover_three_rules_on_three_scopes() -> None:
    found = [
        (row.rule, next(iter(row.scope.outcome_families or ())), row.scope.n_min, row.scope.n_max)
        for row in _rows()
    ]
    assert sorted(found) == sorted(
        (rule, family, n_min, n_max)
        for rule in ("bias_band", "se_ratio_band", "coverage_band")
        for family, n_min, n_max in (
            ("gaussian", 1_000, 4_000),
            ("gaussian", 1_000, 1_000),
            ("binomial", 4_000, 4_000),
        )
    )
    assert not any(row.study[:1] == ("reassignment-pilot",) for row in VERDICT_EVIDENCE)


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.rule}/{row.study[1]}")
def test_each_row_narrows_the_registered_scope(row: VerdictEvidence) -> None:
    # The rows narrow the family's declared scope on size and covariates and nowhere else, and
    # cite exactly the declared cells whose size lies inside the row's range.
    family = next(iter(row.scope.outcome_families or ()))
    declared = study.REGISTERED_SCOPE[family]
    events = record.BINOMIAL_MIN_EVENTS if family == "binomial" else None
    narrowed = {
        "min_event_count_min": events,
        "n_min": row.scope.n_min,
        "n_max": row.scope.n_max,
        "covariates_per_row_max": row.scope.covariates_per_row_max,
    }
    assert row.scope == declared.__class__(**{**declared.__dict__, **narrowed})
    assert declared.n_min <= row.scope.n_min <= (row.scope.n_max or 0) <= (declared.n_max or 0)
    assert (row.scope.covariates_per_row_max or 0) <= (declared.covariates_per_row_max or 0)
    cited = study.CITED_CELLS[family]
    expected = tuple(
        arm
        for arm in (*cited["size"], *cited["power"])
        if row.scope.n_min <= study.ARMS_BY_NAME[arm].n <= (row.scope.n_max or 0)
    )
    if row.rule == "se_ratio_band":
        expected = (*expected, study.SE_RATIO_POWER_CELL)
    assert set(row.study[1:]) == set(expected)
    assert not row.exact


def _covariates(cell: Any) -> float:
    return cell.configuration.covariates_per_row * cell.configuration.n


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.rule}/{row.study[1]}")
def test_no_row_admits_more_covariates_at_a_size_than_its_cells_ran(row: VerdictEvidence) -> None:
    # Review A3-3, P6: a row's covariate bound times a size is the covariate count it admits
    # there. At every size its own family's cells ran inside its range, that count stays within
    # the cells' count, and it reaches it at one size, so the bound is not looser or tighter
    # than the cells. A box of 0.006 per row from 1,000 to 4,000 admits 24 covariates at 4,000,
    # where the cells ran 6; this test fails it.
    cells = record.cells()
    family = next(iter(row.scope.outcome_families or ()))
    bound = row.scope.covariates_per_row_max or math.inf
    counts: dict[int, float] = {}
    for cell_id in row.study[1:]:
        cell = cells[cell_id]
        if cell.configuration.outcome_family == family:
            n = cell.configuration.n
            counts[n] = min(counts.get(n, math.inf), _covariates(cell))
    assert all(bound * n <= count + 1e-9 for n, count in counts.items()), counts
    assert any(bound * n == pytest.approx(count) for n, count in counts.items()), counts
    wide = row.scope.__class__(**{**row.scope.__dict__, "covariates_per_row_max": 0.006})
    assert row.scope.n_max == 1_000 or any(
        (wide.covariates_per_row_max or 0) * n > count + 1e-9 for n, count in counts.items()
    )


def test_every_cited_cell_size_is_covered_by_a_row_of_its_family() -> None:
    # The narrowing loses no size or covariate count a cell ran: each cited cell's own fit is
    # covered by some row of every rule, except a binary cell whose smallest event count lies
    # below the bound, which is the larger of the size and power cells' smallest counts.
    cells = record.cells()
    for family, cited in study.CITED_CELLS.items():
        for arm in (*cited["size"], *cited["power"]):
            for rule in ("bias_band", "se_ratio_band", "coverage_band"):
                assert any(
                    row.rule == rule
                    and all(
                        found.startswith("minimum event count")
                        for found in row.scope.mismatches(cells[arm].configuration)
                    )
                    for row in _rows()
                ), (family, arm, rule)


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.rule}/{row.study[1]}")
def test_each_row_cites_cells_that_held_and_lies_inside_them(row: VerdictEvidence) -> None:
    cells = record.cells()
    for cell in row.study[1:]:
        assert cells[cell].passed, cell
    assert {cells[cell].kind for cell in row.study[1:]} == {"size", "power"}
    assert check_scope_containment(row, cells) == []


def test_a_failed_size_cell_withdraws_the_row(committed: dict[str, Any]) -> None:
    row = next(row for row in _rows() if row.rule == "bias_band")
    rules = {name: dict(shown) for name, shown in committed["rules"].items()}
    for name in ("G2 L1-1000", "G3 L1-1000", "G2 L1-4000", "G2 L1-4000 P-ok4", "G3 L1-4000"):
        rules[name]["passed"] = False
    assert f"{row.instrument}/{row.rule}: no passing size cell" in check_scope_containment(
        row, record.cells(rules)
    )


def test_the_event_counts_redraw() -> None:
    redrawn = {arm: record.arm_min_event_count(arm) for arm in record.RECORDED_EVENT_COUNTS}
    assert redrawn == dict(record.RECORDED_EVENT_COUNTS)
    by_kind = [
        min(redrawn[arm] or 0 for arm in study.CITED_CELLS["binomial"][kind])
        for kind in ("size", "power")
    ]
    assert by_kind == [520, 565]
    assert max(by_kind) == record.BINOMIAL_MIN_EVENTS
    assert set(record.RECORDED_EVENT_COUNTS) == set(study.CITED_CELLS["binomial"]["size"]) | set(
        study.CITED_CELLS["binomial"]["power"]
    )


def test_a_real_fit_records_the_cell_configuration() -> None:
    # The cells state the configuration by hand; a real fit of a cited binary arm's first
    # sample must agree on every axis the rows' scope reads, its event count included.
    arm = study.ARMS_BY_NAME["L2-4000-P-qg"]
    frame = study.laws.draw_law(arm.law, arm.n, study.sample_seed(arm.block, 0), slope=study.SLOPE)
    actual = fit_configuration(study.fit(arm.law, arm.pipeline, frame, 7), "ate")
    claimed = study.cell_configuration(arm.name, record.min_event_count(arm.name, 0))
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
        "weighted",
        "target",
        "procedure",
        "n",
        "covariates_per_row",
        "min_event_count",
    ):
        assert getattr(actual, axis) == getattr(claimed, axis), axis


# ---- the primary phase -------------------------------------------------------------------------


def test_the_primary_declaration() -> None:
    assert record.STUDY.slug == record.STUDY_ID
    assert dict(record.STUDY.sizes(record.PRIMARY_N)) == {"L1": 1_000, "L2": 4_000}
    assert dict(record.PRIMARY_PIPELINES) == {"L1": "P-ok2", "L2": "P-ok3"}
    assert record.STUDY.replicates == record.PRIMARY_REPLICATES == 1_000
    assert set(study.STUDY_MODULES) <= set(record.STUDY.modules)
    assert record.STUDY.seed not in {study.SEED, record.STUDY.resampling_seed}


def test_the_primary_truths_are_the_laws_exact_ates() -> None:
    for scenario in record.SCENARIOS:
        _, truths = record.draw_from_seed(scenario, 50, 1)
        assert truths["ate"] == study.laws.truth(scenario, slope=study.SLOPE)
        assert math.isfinite(truths["ate"])


def test_the_primary_seeds_are_their_own() -> None:
    declared = record.primary_seeds()
    smoke = record.primary_seeds(record.SMOKE_PRIMARY, 50)
    assert len(set(declared)) == len(declared)
    assert not set(declared) & set(smoke)
    assert not set(declared) & record.run_seeds()
    assert not any(study._prior(seed) for seed in declared)


def test_a_primary_row_has_the_shared_schema() -> None:
    frame, truths = record.draw_from_seed("L1", 300, record.primary_seeds()[0])
    rows = record.cleverly_rows(frame, truths, "L1", 0, 7)
    assert len(rows) == 1
    row: Mapping[str, Any] = rows[0]
    assert row["implementation"] == record.STUDY.implementation
    assert row["n"] == 300 and row["truth"] == truths["ate"]
    assert row["ci_lower"] < row["estimate"] < row["ci_upper"]
    assert np.isnan(row["initial_estimate"])


@pytest.mark.parametrize("row", _rows(), ids=lambda row: f"{row.rule}/{row.study[1]}")
def test_each_row_stops_at_the_sizes_its_family_ran(row: VerdictEvidence) -> None:
    # A valid pipeline's product bias can grow with n, so no row reaches past the largest n its
    # own family's cells read, nor below the smallest.
    cells = record.cells()
    family = next(iter(row.scope.outcome_families or ()))
    sizes = [
        cells[cell].configuration.n
        for cell in row.study[1:]
        if cells[cell].configuration.outcome_family == family
    ]
    assert (row.scope.n_min, row.scope.n_max) == (min(sizes), max(sizes))


def test_every_property_truth_is_declared(property_rows: pd.DataFrame) -> None:
    # A rule cell's truth is 0, or 1 for the SE-ratio count; a reading's is its band's centre
    # of no bias, a ratio of one or nominal coverage; an entry's is its law's exact ATE.
    expected = {}
    for rule in study.RULES:
        expected[record.RULE_FAMILY, record.rule_cell(rule)] = float(rule.kind == "se_ratio")
    centres = {"bias": 0.0, "se_ratio": 1.0, "coverage": 0.95, "failed_refits": 0.0}
    for arm in study.ARMS:
        for cell in record.reading_cells(arm.name):
            name = cell.split("__", 1)[1].removeprefix("plain_")
            expected[record.READING_FAMILY, cell] = centres[name]
    for entry in study.ENTRIES:
        truth = study.laws.truth(entry.law, slope=study.SLOPE)
        expected[record.ENTRY_FAMILY, record.entry_cell(entry)] = float(truth)
    found = property_rows.groupby(["property", "cell"])["truth"].agg(["min", "max"])
    assert set(found.index) == set(expected)
    for key, (low, high) in found.iterrows():
        assert low == high == expected[key], key


def test_the_run_seeds_are_distinct_across_blocks_and_entries() -> None:
    # The c1 arms reread P-mis's own samples by design, so seeds are distinct per block.
    samples = [
        study.sample_seed(block, index)
        for block, count in {arm.block: arm.count for arm in study.ARMS}.items()
        for index in range(count)
    ]
    fits = [
        study.fit_seed(block, index)
        for block, count in {arm.block: arm.count for arm in study.ARMS}.items()
        for index in range(count)
    ]
    entries = [
        study.entry_seed(entry, draw)
        for entry in study.ENTRIES
        for draw in range(study.ENTRY_DRAWS)
    ]
    every = samples + fits + entries
    assert len(set(every)) == len(every)
