"""The declared design of ``calibration-columns`` (X344), before any run.

The cells that support a cap must fit its width on every fold, the nuisance phase must give the
public reading, and every outcome of the study must lead to the caps that the declaration names.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from collections.abc import Iterable, Mapping
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tests.studies import _survival_calibration_laws as laws
from tests.studies import calibration_columns as study
from tests.studies import calibration_columns_pilot as pilot
from tests.studies import calibration_columns_properties as properties
from tests.studies import longitudinal_calibration as path_study
from tests.studies import survival_calibration_continuous as pit_study
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.failures import FAILURE_COLUMNS
from tests.studies.evidence.seeds import replicate_seed

pytestmark = pytest.mark.xdist_group("calibration_columns_design")

SUPPORT = {
    name: support
    for (_, curve), support in study.ROWS.items()
    for name in (*support.size, *support.power)
}


@cache
def _record(name: str, n: int = 800) -> Mapping[str, Any]:
    """One smoke key of a cell at few rows."""
    cell = dataclasses.replace(study.CELLS[name], n=n)
    return study.key_record(cell, 0, study.SMOKE_STREAM)


# ---- the cells ---------------------------------------------------------------------------------


def _fits_its_width(name: str) -> bool:
    record, cell = _record(name), study.CELLS[name]
    return all(
        record[f"{clock}_columns_min"] == record[f"{clock}_columns_max"] == cell.columns
        for clock in cell.clocks
    )


@pytest.mark.parametrize("name", [*SUPPORT, "K1", "K2"])
def test_a_cell_fits_the_width_it_claims_on_every_fold(name: str) -> None:
    assert _fits_its_width(name)
    # Ten folds, and one model for each cause in each.
    record = _record(name)
    causes = 2 if study.CELLS[name].law in ("Cc", "NPHc", "CWc", "CT", "CTn-d", "CTn-c") else 1
    assert (record["survival_models"], record["censoring_models"]) == (10 * causes, 10)


def test_control_a_default_library_does_not_fit_its_width() -> None:
    """It chooses one member per fold, and mostly the narrower one on a correct law."""
    assert not _fits_its_width("D1")
    assert _record("D1")["survival_columns_min"] == 8 < study.CELLS["D1"].columns == 16


def test_the_record_tells_the_members_of_the_library_apart() -> None:
    """The three counts of a one-member library, and a treatment-only model has no column."""
    counts = {
        name: tuple(_record(name)[f"survival_{terms}_models"] for terms in study.TERMS)
        for name in ("S1", "S4")
    }
    assert counts == {"S1": (0.0, 0.0, 10.0), "S4": (0.0, 10.0, 0.0)}
    for clock in study.CLOCKS:
        only = _record("T4")[f"{clock}_treatment_models"]
        assert (only > 0) == (_record("T4")[f"{clock}_columns_min"] == 0)


def test_the_widths_are_those_of_the_caps() -> None:
    """Sixteen columns at 2,000 rows and the same share at 8,000, and fourteen on the paths."""
    for (instrument, curve), support in study.ROWS.items():
        caps = {
            role: max(study.CELLS[name].columns ** 2 / study.CELLS[name].n for name in names)
            for role, names in (("size", support.size), ("power", support.power))
        }
        n = {"survival": 4000, "censoring": 8000}[curve]
        expected = 16**2 / 2000 if instrument == "censored_pit" else 14**2 / n
        assert min(caps.values()) == expected, (instrument, curve)
        for name in support.default:
            assert study.CELLS[name].library == "default"
        # The cited cells carry the gate that their place in the row needs.
        for name in (*support.size, *support.default):
            assert study.CELLS[name].role(curve) == study.SIZE and study.CELLS[name].null(curve)
        for name in support.power:
            assert study.CELLS[name].role(curve) == study.POWER
            assert not study.CELLS[name].null(curve)
        assert set(study.CELLS[support.control].roles.values()) == {study.CONTROL}


def _keys(**changed: float) -> pd.DataFrame:
    """One record of each cell with a one-member library, at its declared width.

    ``changed`` gives a cell another number of columns.
    """
    parts = []
    for cell in study.CELLS.values():
        if cell.library == "default":
            continue
        row: dict[str, Any] = {"group": cell.name}
        for clock in cell.clocks:
            two = cell.paths or laws.LAWS[cell.law].competing
            models = 20 if two and clock == "survival" else 10
            row[f"{clock}_columns_min"] = changed.get(cell.name, cell.columns)
            row[f"{clock}_columns_max"] = cell.columns
            row[f"{clock}_models"] = row[f"{clock}_{cell.library}_models"] = models
        parts.append(row)
    return pd.DataFrame(parts)


@pytest.mark.parametrize(
    ("cell", "stopped"),
    [
        ("S5", {("censored_pit", "survival"), ("censored_pit", "censoring")}),
        ("P3", {("censored_pit", "censoring")}),
        ("K2", {("path_pit", "survival"), ("path_pit", "censoring")}),
    ],
)
def test_a_cell_of_another_width_stops_the_rows_that_cite_it(
    cell: str, stopped: set[tuple[str, str]]
) -> None:
    """Every gate passes, and one key fitted fewer columns on some fold."""
    assert study.width_faults(_keys()) == []
    found = study.final_outcome(_published(), _keys(**{cell: 8.0}), primary_passed=True)
    assert {row for row, result in found.items() if result == study.STOP} == stopped
    assert set(found.values()) == {study.STOP, study.NEW}


@pytest.mark.parametrize("clock", study.CURVES)
@pytest.mark.parametrize("field", ["columns_min", "columns_max", "models", "interaction_models"])
@pytest.mark.parametrize("value", [9.0, math.nan, pd.NA], ids=["wrong", "nan", "NA"])
def test_each_field_of_one_key_is_checked_alone(clock: str, field: str, value: Any) -> None:
    right = _keys().convert_dtypes()
    wrong = right.loc[right["group"] == "S5"].copy()
    wrong[f"{clock}_{field}"] = pd.Series([value], index=wrong.index, dtype="Float64")
    records = pd.concat([right, wrong], ignore_index=True)
    assert study.width_faults(right) == []
    assert study.width_faults(records) == [f"S5__{clock}"]


@pytest.mark.parametrize("cell", ["S5", "K2"])
def test_a_cell_without_records_stops_the_rows_that_cite_it(cell: str) -> None:
    records = _keys()
    found = study.final_outcome(
        _published(), records.loc[records["group"] != cell], primary_passed=True
    )
    expected = {row for row, each in study.ROWS.items() if cell in (*each.cells, each.control)}
    assert {row for row, result in found.items() if result == study.STOP} == expected


def test_a_reading_of_another_width_earns_no_verdict() -> None:
    """Planted rows of S5 with main terms alone, whose rejection rate passes the gate."""
    keys = np.arange(3_000)
    for width, models, passes in ((32, 10, True), (16, 10, False), (32, 9, False)):
        rows = pd.DataFrame({"group": "S5", "replicate": keys})
        for curve in study.CURVES:
            rows[f"{curve}_p"] = np.where(keys < 150, 0.01, 0.5)
            rows[f"{curve}_columns_min"] = rows[f"{curve}_columns_max"] = float(width)
            rows[f"{curve}_models"] = float(models)
            for terms in study.TERMS:
                rows[f"{curve}_{terms}_models"] = float(models if terms == "interaction" else 0)
        assert (study.width_faults(rows) == []) == passes


def test_the_nuisance_phase_gives_the_reading_of_the_full_fit() -> None:
    """Statistic, degrees of freedom and p-value bit for bit, on samples where each is read.

    The test of the visits' censoring clock is withheld on most samples of 150 units.
    """
    for name, n, samples in (("D2", 300, 20), ("T1", 600, 6)):
        cell = dataclasses.replace(study.CELLS[name], n=n)
        for index in range(samples):
            frame = study.draw(cell, study.sample_seed(study.SMOKE_STREAM, "match", index))
            seed = study.fit_seed(study.SMOKE_STREAM, "match", index)
            assert study.matches_the_full_fit(cell, frame, seed), (name, index)
            readings, _ = study.nuisances(cell, frame, seed)
            assert all(reading.p_value is not None for reading in readings.values())


# ---- the draws ---------------------------------------------------------------------------------


def test_an_added_covariate_leaves_the_law_of_the_registered_study() -> None:
    for name, base in (
        ("S2", laws.draw("Cc", 500, 11)),
        ("K2", path_study.draw("CT", 500, 11).frame.reset_index(drop=True)),
    ):
        cell = dataclasses.replace(study.CELLS[name], n=500)
        frame = study.draw(cell, 11)
        pd.testing.assert_frame_equal(frame[list(base.columns)], base)
        added = frame[list(cell.added)]
        assert added.shape[1] == cell.covariates - 3
        # One value per unit, and a new one for the next unit.
        unit = frame["id"] if cell.paths else frame.index
        assert (added.groupby(np.asarray(unit)).nunique() == 1).all(axis=None)
        assert added.iloc[:, 0].nunique() == unit.nunique()


def test_a_bounded_function_reads_the_covariates_of_the_law() -> None:
    cell = dataclasses.replace(study.CELLS["K1"], n=4000)
    frame = study.draw(cell, 5)
    added = frame[list(cell.added)].to_numpy()
    assert np.abs(added).max() <= 1.0
    # Rows with nearly equal covariates have nearly equal functions, which noise would not.
    base = frame[list(laws.COVARIATES)].to_numpy()
    twin = base[:, 2] == base[0, 2]
    order = np.argsort(np.linalg.norm(base[twin] - base[0], axis=1))[:2]
    assert np.array_equal(added[twin][order[0]], added[0])
    design = np.hstack([np.ones((4000, 1)), base, added])
    assert np.linalg.matrix_rank(design) == 46


def test_a_raised_switch_moves_the_law_and_its_target_time() -> None:
    for name in ("P1", "P2", "P3", "P4", "R5", "R6", "R7", "R8"):
        cell = study.CELLS[name]
        assert cell.raised == study.RAISED[cell.law]
        law = dataclasses.replace(laws.LAWS[cell.law], size=cell.switch)
        assert laws.t80(law) == pytest.approx(cell.target_time, abs=2e-6)
        small = dataclasses.replace(cell, n=200)
        expected = laws.draw(law, 200, 3)
        pd.testing.assert_frame_equal(study.draw(small, 3)[list(expected.columns)], expected)
    for name in ("R1", "R2", "R3", "R4"):
        cell = study.CELLS[name]
        assert cell.switch == laws.SWITCH[cell.law]
        assert cell.target_time == pit_study.TARGET_TIME[cell.law]


# ---- the step-up rule --------------------------------------------------------------------------


def test_the_switches_are_those_of_the_step_up_rule() -> None:
    found = json.loads(study.PILOT_ARTIFACT.read_text(encoding="utf-8"))
    assert set(found) == set(study.BROKEN) == set(study.RAISED)
    for law, steps in found.items():
        for index, step in enumerate(steps):
            cell = pilot.step_cell(law, index)
            assert (step["switch"], step["target_time"]) == cell.raised
            assert step["rate"] == step["rejections"] / step["fits"]
            assert step["fits"] == pilot.FITS
            # The rule stops at the first step that passes, and at no other.
            assert pilot.settled(steps[: index + 1]) == (index == len(steps) - 1)
        assert pilot.chosen(steps) == study.RAISED[law]


def test_the_rule_gives_up_after_ten_raises() -> None:
    low, high = {"rate": 0.849}, {"rate": 0.85, "switch": 2.2, "target_time": 1.0}
    assert not pilot.settled([]) and not pilot.settled([low] * 10)
    assert pilot.settled([low] * 11) and pilot.chosen([low] * 11) is None
    assert pilot.settled([low, high]) and pilot.chosen([low, high]) == (2.2, 1.0)


# ---- the gates and their outcomes --------------------------------------------------------------


def _gated() -> dict[str, bool]:
    return {f"{cell.name}__{clock}": True for cell, clock, _ in study.gated_readings()}


def test_all_passing_cells_give_every_row_its_new_caps() -> None:
    assert set(study.outcome(_gated()).values()) == {study.NEW}
    # Every gated reading decides some row: the study gates nothing that no row reads.
    for name in _gated():
        assert set(study.outcome(_gated() | {name: False}).values()) != {study.NEW}, name


@pytest.mark.parametrize(
    ("red", "expected"),
    [
        ("S5__survival", {("censored_pit", "survival")}),
        ("S4__censoring", {("censored_pit", "censoring")}),
        ("D3__survival", {("censored_pit", "survival")}),
        ("P2__survival", {("censored_pit", "survival")}),
        ("P3__censoring", {("censored_pit", "censoring")}),
        ("T1__censoring", {("path_pit", "censoring")}),
        ("T2__survival", {("path_pit", "survival")}),
        ("T4__censoring", {("path_pit", "censoring")}),
    ],
)
def test_a_red_cell_gives_its_row_the_committed_caps(
    red: str, expected: set[tuple[str, str]]
) -> None:
    found = study.outcome(_gated() | {red: False})
    assert {row for row, result in found.items() if result == study.COMMITTED} == expected
    assert study.STOP not in found.values()


@pytest.mark.parametrize(("control", "test"), [("K1", "censored_pit"), ("K2", "path_pit")])
@pytest.mark.parametrize("curve", study.CURVES)
@pytest.mark.parametrize("beside", [None, "S1__survival", "T2__survival"])
def test_a_control_that_fails_on_one_curve_stops_both(
    control: str, test: str, curve: str, beside: str | None
) -> None:
    red = {f"{control}__{curve}": False} | ({beside: False} if beside else {})
    found = study.outcome(_gated() | red)
    assert {row for row, result in found.items() if result == study.STOP} == {
        (test, other) for other in study.CURVES
    }


def _published(red: Iterable[str] = ()) -> pd.DataFrame:
    """``properties.csv`` with every reading passed but those named."""
    cells = study.PROPERTY_CELLS[study.FAMILY]
    return pd.DataFrame({"cell": cells, "passed": [cell not in set(red) for cell in cells]})


@pytest.mark.parametrize(
    ("red", "expected"),
    [
        # A defect suspect: the censoring model of P1 is correct, and so is the survival one of R7.
        ("P1__censoring", {("censored_pit", "censoring")}),
        ("R7__survival", {("censored_pit", "survival")}),
        ("T2__censoring", {("path_pit", "censoring")}),
        # No row reads the visits globally, a wrong curve without a gate or the visits of a control.
        ("T1__visit", set()),
        ("R1__survival", set()),
        ("K2__visit", set()),
        ("D3__survival", {("censored_pit", "survival")}),
    ],
)
def test_a_red_published_cell_moves_the_row_of_its_curve(
    red: str, expected: set[tuple[str, str]]
) -> None:
    found = study.final_outcome(_published([red]), _keys(), primary_passed=True)
    assert {row for row, result in found.items() if result == study.COMMITTED} == expected
    assert study.STOP not in found.values()


def test_a_red_control_or_primary_outranks_a_defect_suspect() -> None:
    clean = study.final_outcome(_published(), _keys(), primary_passed=True)
    assert set(clean.values()) == {study.NEW}
    both = study.final_outcome(
        _published(["K1__survival", "P1__censoring"]), _keys(), primary_passed=True
    )
    assert both["censored_pit", "censoring"] == study.STOP
    assert both["path_pit", "censoring"] == study.NEW
    primary = study.final_outcome(_published(), _keys(), primary_passed=False)
    assert set(primary.values()) == {study.STOP}


def _planted(rates: Mapping[str, int], lost: Mapping[str, int]) -> pd.DataFrame:
    """``properties.csv`` of a run with these rejections by reading and lost fits by cell.

    The rows go through the driver's own accounting. ``_roles`` reads the role of each reading from
    a real key.
    """
    usual = {study.SIZE: 0.045, study.POWER: 0.87, study.CONTROL: 0.2, study.READING: 0.045}
    parts, records = [], []
    for cell in study.CELLS.values():
        gone = lost.get(cell.name, 0)
        for clock in cell.clocks:
            name = f"{cell.name}__{clock}"
            count = rates.get(name, round(usual[cell.role(clock)] * cell.replicates))
            rejected = (np.arange(cell.replicates - gone) < count).astype(int)
            parts.append(
                pd.DataFrame(
                    {
                        "property": study.FAMILY,
                        "cell": name,
                        "role": _roles(cell.name)[name],
                        "replicate": np.arange(gone, cell.replicates),
                        "n": cell.n,
                        "requested_replicates": cell.replicates,
                        "failed_replicates": 0,
                        "truth": study.LEVEL,
                        "estimate": 0.5,
                        "std_error": 1.0,
                        "covered": 1 - rejected,
                        "rejected": rejected,
                    }
                )
            )
        for index in range(gone):
            cells = ";".join(properties._cells_of((cell.name, index, cell.replicates, "")))
            records.append(
                dict.fromkeys(FAILURE_COLUMNS, "")
                | {"group_id": f"{cell.name}-{index}", "scenarios": cells, "replicates": str(index)}
            )
    failures = pd.DataFrame(records, columns=list(FAILURE_COLUMNS)) if records else None
    rows = pf.stamp(pd.concat(parts, ignore_index=True), failures)
    pf.reconcile(rows, failures)
    summary = properties.summarize_properties(rows)
    accounting = pf.property_accounting(
        rows, failures, summary, record=study.STUDY, module=properties
    )
    return pf.correct_properties(summary, accounting, module=properties)


@cache
def _roles(name: str) -> dict[str, str]:
    """The role that :func:`properties._fit_key` writes for each reading of a cell."""
    cell = study.CELLS[name]
    record = dict.fromkeys(study.RECORD_COLUMNS, 0.5)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "key_record", lambda *_, **__: record)
        rows = properties._fit_key((name, 0, cell.replicates, study.SMOKE_STREAM), None)
    return {row["cell"]: row["role"] for row in rows}


@pytest.mark.parametrize(
    ("rates", "lost", "red", "moved"),
    [
        ({}, {}, set(), set()),
        # A lost fit counts on either side of the gate, and of the suspect line.
        ({"S1__survival": 190}, {}, set(), set()),
        ({"S1__survival": 190}, {"S1": 9}, {"S1__survival"}, {("censored_pit", "survival")}),
        ({"P1__censoring": 88}, {}, set(), set()),
        ({"P1__censoring": 88}, {"P1": 8}, {"P1__censoring"}, {("censored_pit", "censoring")}),
        ({}, {"T1": 5}, set(), set()),
        # More than 1% of the fits lost turn every reading with a verdict, and no other.
        ({}, {"R7": 200}, {"R7__survival"}, {("censored_pit", "survival")}),
        (
            {},
            {"P1": 11},
            {"P1__survival", "P1__censoring"},
            {("censored_pit", "survival"), ("censored_pit", "censoring")},
        ),
        ({"K1__survival": 92}, {}, set(), set()),
        ({"P1__censoring": 150}, {}, {"P1__censoring"}, {("censored_pit", "censoring")}),
    ],
)
def test_lost_fits_and_suspects_reach_the_outcome(
    rates: dict[str, int], lost: dict[str, int], red: set[str], moved: set[tuple[str, str]]
) -> None:
    table = _planted(rates, lost)
    assert set(table.loc[~table["passed"].astype(bool), "cell"]) == red
    found = study.final_outcome(table, _keys(), primary_passed=True)
    assert {row for row, result in found.items() if result != study.NEW} == moved


def test_the_gates_read_the_wilson_limits() -> None:
    size, power, control = study.CELLS["S1"], study.CELLS["P1"], study.CELLS["K1"]
    assert study.reading_verdict(size, "survival", 190, 3000)["verdict"] == "pass"
    assert study.reading_verdict(size, "survival", 200, 3000)["verdict"] == "red"
    assert study.reading_verdict(power, "survival", 780, 1000)["verdict"] == "pass"
    assert study.reading_verdict(power, "survival", 770, 1000)["verdict"] == "red"
    assert study.reading_verdict(control, "survival", 95, 1000)["verdict"] == "pass"
    assert study.reading_verdict(control, "survival", 75, 1000)["verdict"] == "red"
    # The censoring model of P1 is correct, so many rejections there suggest a defect.
    assert study.reading_verdict(power, "censoring", 100, 1000)["verdict"] == "defect suspect"
    assert study.reading_verdict(power, "censoring", 60, 1000)["verdict"] == "reading"
    # The visit reading of the wide control may over-reject, as the control does.
    assert study.reading_verdict(study.CELLS["K2"], "visit", 300, 1000)["verdict"] == "reading"


def test_a_withheld_test_counts_against_its_gate() -> None:
    withheld = {
        (name, clock): study.rejects(math.nan, study.CELLS[name], clock)
        for name in ("S1", "P1", "K1", "R1")
        for clock in study.CURVES
    }
    assert withheld == {
        ("S1", "survival"): True,
        ("S1", "censoring"): True,
        ("P1", "survival"): False,
        ("P1", "censoring"): True,
        ("K1", "survival"): False,
        ("K1", "censoring"): False,
        ("R1", "survival"): False,
        ("R1", "censoring"): True,
    }


def _rates(size: float, power: float, k1: float, k2: float) -> dict[tuple[str, str], float]:
    value = {study.SIZE: size, study.POWER: power}
    return {
        (cell.name, clock): value.get(role, k1 if cell.name == "K1" else k2)
        for cell, clock, role in study.gated_readings()
    }


def test_the_joint_pass_probability_clears_ninety_percent() -> None:
    roles = [role for _, _, role in study.gated_readings()]
    assert [roles.count(r) for r in (study.SIZE, study.POWER, study.CONTROL)] == [20, 6, 4]
    # The pilots of T2 and T3 rejected 59 of 60 and 31 of 32, so .85 is low for them. The gates of
    # the primary row are not in the product: at a true coverage of .94 they pass with chance .978.
    assumed = _rates(0.05, 0.85, 0.15, 0.33)
    assert study.joint_pass_probability(assumed) == pytest.approx(0.998, abs=1e-3)
    piloted = json.loads(study.PILOT_ARTIFACT.read_text(encoding="utf-8"))
    for index, law in enumerate(study.BROKEN, start=1):
        assumed[f"P{index}", study.BROKEN[law]] = piloted[law][-1]["rate"]
    assert study.joint_pass_probability(assumed) > 0.99
    worse = assumed | {
        ("S3", "survival"): 0.055,
        ("S5", "censoring"): 0.055,
        ("P4", "censoring"): 0.80,
    }
    assert study.joint_pass_probability(worse) == pytest.approx(0.95, abs=5e-3)
    assert study.pass_probability(study.CONTROL, 1000, 0.13) > 0.999


# ---- keys, seeds and the record ----------------------------------------------------------------


def test_every_sample_seed_is_distinct() -> None:
    seeds = [
        study.sample_seed(stream, cell, index) for cell, index, _, stream in properties.payloads()
    ]
    assert len(seeds) == study.fits()
    for law, step in itertools.product(study.BROKEN, range(pilot.STEPS + 1)):
        name = pilot.step_cell(law, step).name
        seeds += [study.sample_seed(study.PILOT_STREAM, name, i) for i in range(pilot.FITS)]
    seeds += [
        study.sample_seed(study.SMOKE_STREAM, name, i) for name in study.CELLS for i in range(20)
    ]
    seeds += [
        replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, i)
        for i in range(study.PRIMARY_REPLICATES)
    ]
    assert len(set(seeds)) == len(seeds)
    assert {key[3] for key in properties.payloads(3)} == {study.SMOKE_STREAM}


def test_the_shards_hold_every_key_once() -> None:
    every = properties.payloads()
    shards = [properties.shard_payloads((index, 4)) for index in range(1, 5)]
    assert sorted(key for shard in shards for key in shard) == sorted(every)
    written = {cell for key in every for cell in properties._cells_of(key)}
    assert written == {f"{study.FAMILY}/{name}" for name in study.PROPERTY_CELLS[study.FAMILY]}


def test_a_key_writes_its_record_and_the_summary_reads_the_gates_table() -> None:
    """The verdicts of ``properties.csv`` and of ``gates.csv`` are the same function of the rows."""
    keys = [("S1", index, 40, study.SMOKE_STREAM) for index in range(2)]
    template = pd.DataFrame(
        [row for key in keys for row in properties._fit_key(key, properties._draw(key))]
    )
    record = properties.fit_records(template)
    assert list(record.columns) == list(study.RECORD_COLUMNS)
    assert record["survival_columns_max"].tolist() == [16.0, 16.0]
    assert record["survival_interaction_models"].tolist() == [10.0, 10.0]
    for count, verdict in ((0, "pass"), (200, "red")):
        rows = pd.concat(
            [template.assign(replicate=2 * i + template["replicate"]) for i in range(200)]
        )
        rejected = rows["replicate"] < count
        rows["rejected"], rows["covered"] = rejected.astype(int), (~rejected).astype(int)
        rows["requested_replicates"] = 400
        rows["record_replicate"] = rows["replicate"]
        for curve in study.CURVES:
            rows[f"record_{curve}_p"] = np.where(rejected, 0.01, 0.5)
        gates = study.gate_verdicts(properties.fit_records(rows)).set_index("reading")
        summary = properties.summarize_properties(rows).set_index("cell")
        for curve in study.CURVES:
            assert gates.loc[curve, "rejections"] == count
            assert gates.loc[curve, "verdict"] == verdict
            assert summary.loc[f"S1__{curve}", "passed"] == (verdict == "pass")


def test_the_record_declares_the_run() -> None:
    record = study.STUDY
    assert record.n == study.PRIMARY_N == 2000
    assert record.replicates == study.PRIMARY_REPLICATES
    assert record.properties_module == properties.__name__
    # A red cell is a declared result, so the run must be publishable with one.
    assert record.publication_policy == "reporting"
    frame, truth = study.draw_from_seed("C", 50, 7)
    assert len(frame) == 50 and len(frame.columns) == 11
    assert truth == {study.PRIMARY_ESTIMAND: pit_study.primary_truth()}
    assert study.CELLS[study.PRIMARY_CELL].library == "default"
