"""The run machinery of ``blip-projection``: rows, verdict wiring, pilot readings and shards.

The declaration and its numbers are ``test_blip_projection_design.py``'s; this module checks
that :mod:`tests.studies.blip_projection_properties` writes the rows the declaration names,
reads each family by its role, reads a pilot as plan 5.4 fixes, and splits the declared run
into disjoint shards, and that the ladder's ``reporting`` record holds its own streams.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.canonical import property_differential
from tests.canonical.blip_projection.regenerate import RUN
from tests.canonical.blip_projection_ladder.regenerate import RUN as LADDER_RUN
from tests.studies import blip_projection as study
from tests.studies import blip_projection_ladder as ladder
from tests.studies import blip_projection_ladder_properties as ladder_properties
from tests.studies import blip_projection_properties as properties
from tests.studies import blip_projection_sizing as sizing
from tests.studies.evidence.properties import REPLICATE_COLUMNS

pytestmark = pytest.mark.xdist_group("blip_projection_run")


@pytest.mark.parametrize(
    "key",
    [
        ("p_is", 0, 2, "property"),
        ("s_cf", 1, 2, "property"),
        ("snm_p0", 0, 2, "property"),
        ("c_later", 0, 2, "property"),
        ("q_cf", 0, 0, "pilot"),
    ],
)
def test_a_key_writes_exactly_the_cells_it_names(key: tuple[str, int, int, str]) -> None:
    rows = properties.fit_drawn(key, properties.PLAN.draw(key))
    assert sorted(f"{row['property']}/{row['cell']}" for row in rows) == sorted(
        properties.cells_of(key)
    )
    assert all(set(row) == set(REPLICATE_COLUMNS) for row in rows)
    for row in rows:
        if row["property"] == study.JOINT:
            # T against chi2_{df, 0.95}: the row's ``std_error`` is the critical value.
            assert row["covered"] == int(row["estimate"] <= row["std_error"])


def test_a_pilot_key_writes_only_its_calibration_rows() -> None:
    cells = properties.cells_of(("s_cf", 0, 0, "pilot"))
    assert len(cells) == sizing.CALIBRATION_ROWS["s_cf"] + 1
    assert all(cell.split("/", 1)[0] in properties.PILOT_FAMILIES for cell in cells)
    assert len(properties.PLAN.payloads(stage="extpilot", scenes=["p_cf"])) == sizing.R_EXTENDED


def test_a_pilot_draws_every_declared_scene_and_the_extension_only_calibration() -> None:
    """Review M4: the plain pilot reads D-*, the controls and SNM-P0 too, every row of each."""
    for scene in ("d_q", "d_r", "c_later", "c_untargeted", "snm_s", "snm_p0", "p0_paired"):
        keys = properties.PLAN.payloads(stage="pilot", scenes=[scene])
        assert len(keys) == sizing.R_PILOT
        assert set(properties.cells_of(keys[0])) == {
            f"{r.family}/{r.cell}" for r in study.READERS if r.scene == scene
        }
    assert properties._pilot_scenes("pilot", ["d_q", "snm_p0"]) == ("d_q", "snm_p0")
    assert properties._pilot_scenes("pilot", None) == study.CALIBRATION_SCENES
    # The robustness cells' extended pilot (re-review 2 minor 4); no control or SNM cell.
    assert properties._pilot_scenes("extpilot", ["d_q", "d_r"]) == ("d_q", "d_r")
    with pytest.raises(ValueError, match="extpilot stage does not read"):
        properties._pilot_scenes("extpilot", ["c_pre"])
    with pytest.raises(ValueError, match="no pilot stage"):
        properties._pilot_scenes("property", None)
    # A pilot split across runners by replicate range covers each replicate once.
    parts = [(0, 700), (700, 1400), (1400, 2000)]
    split = [properties.pilot_keys("extpilot", ["n_sl"], part) for part in parts]
    whole = properties.pilot_keys("extpilot", ["n_sl"])
    assert sorted(key for part in split for key in part) == sorted(whole)
    assert len(whole) == sizing.R_EXTENDED
    with pytest.raises(ValueError, match="FIRST < STOP"):
        properties.pilot_keys("pilot", ["n_sl"], (5, 5))


def test_the_paired_diagnostic_fits_p_cf_on_p_is_draws() -> None:
    """Review M1: P-cf's fit, P-is's draws and folds seed, under a checkpoint label of its own."""
    key = properties.PAIRED_PLAN.payloads(stage="extpilot", scenes=["p_is"])[0]
    assert key == ("p_is", 0, 0, "extpilot")
    assert {r.fit for r in properties.PAIRED_READERS} == {"p_cf"}
    assert [r.keys for r in properties.PAIRED_READERS] == [(k,) for k in study.keys_of("p_is")]
    pd.testing.assert_frame_equal(properties.PAIRED_PLAN.draw(key), properties.PLAN.draw(key))
    assert len(properties.PAIRED_PLAN.payloads(stage="extpilot")) == sizing.R_EXTENDED


def test_the_rows_cover_every_declared_cell() -> None:
    declared = {(cell.property, cell.cell) for cell in properties.declared_cells()}
    named = {
        tuple(name.split("/", 1))
        for key in properties.payloads(budget=1)
        for name in properties.cells_of(key)
    }
    assert named == declared
    assert {family: set(cells) for family, cells in properties.PROPERTY_CELLS.items()} == {
        family: {cell for f, cell in declared if f == family} for family, _ in declared
    }


def test_every_family_is_read_by_its_role() -> None:
    summary = properties.summarize_properties(property_differential.synthetic_rows(properties))
    # The synthetic bias controls sit 5 SE off: each is discriminated.
    controls = summary.loc[(summary["property"] == study.BIAS) & (summary["role"] == "control")]
    assert len(controls) == 2 and controls["passed"].all()
    assert set(summary["property"]) == {
        study.CALIBRATION,
        study.JOINT,
        study.ROBUSTNESS,
        study.BIAS,
    }


def _rows(reader: study.Reader, estimates: np.ndarray, errors: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "property": reader.family,
            "cell": reader.cell,
            "role": reader.role,
            "replicate": np.arange(len(estimates)),
            "n": study.N,
            "requested_replicates": len(estimates),
            "failed_replicates": 0,
            "truth": 0.0,
            "estimate": estimates,
            "std_error": errors,
            "covered": (np.abs(estimates) <= 1.96 * errors).astype(int),
            "rejected": (np.abs(estimates) > 1.96 * errors).astype(int),
        }
    )


def test_the_curve_control_fails_on_its_term_dropped_ratio() -> None:
    """A C-later row whose SE is a tenth of its spread passes its control; a right one fails."""
    rng = np.random.default_rng(3)
    reader = next(r for r in study.READERS if r.scene == "c_later")
    estimates = rng.normal(0.0, 0.01, 1_000)
    shrunk = properties.summarize_properties(_rows(reader, estimates, np.full(1_000, 0.001)))
    right = properties.summarize_properties(_rows(reader, estimates, np.full(1_000, 0.01)))
    assert bool(shrunk["passed"].iloc[0]) and not bool(right["passed"].iloc[0])


def test_a_calibration_row_passes_at_its_declared_size() -> None:
    rng = np.random.default_rng(5)
    reader = next(r for r in study.READERS if r.family == study.CALIBRATION)
    estimates = rng.normal(0.0, 0.01, study.R_CAL)
    summary = properties.summarize_properties(_rows(reader, estimates, np.full(study.R_CAL, 0.01)))
    assert bool(summary["passed"].iloc[0])


def _pilot(ratio: float, replicates: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for scene in ("p_cf", "p_is"):
        for reader in properties.PLAN.readers_of(scene, "pilot"):
            if reader.kind == "wald":
                statistic = rng.chisquare(len(reader.keys), replicates)
                critical = 11.0705
                frame = _rows(reader, statistic, np.full(replicates, critical))
                frame["covered"] = (statistic <= critical).astype(int)
            else:
                errors = 0.01 * ratio * np.exp(rng.normal(0.0, 0.05, replicates))
                frame = _rows(reader, rng.normal(0.0, 0.01, replicates), errors)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_a_nominal_pilot_confirms_nothing_and_stops_nothing() -> None:
    readings, cells, stops = properties.pilot_readings(_pilot(1.0, sizing.R_EXTENDED, 7))
    assert len(readings) == 12 and len(cells) == 2
    assert cells["confirmed_legs"].sum() == 0
    assert not stops["pooled_stop"] and not stops["row_stop"] and stops["partial"]
    assert stops["c_hat"] == pytest.approx(0.5, abs=0.06)


def test_a_low_pilot_is_confirmed_and_extended() -> None:
    readings, cells, _ = properties.pilot_readings(_pilot(0.85, sizing.R_EXTENDED, 8))
    calibration = readings.loc[readings["property"] == study.CALIBRATION]
    assert calibration["ratio_confirmed"].all()
    assert cells["below_extend"].all()


def test_a_pilot_read_twice_is_refused() -> None:
    rows = _pilot(1.0, 50, 9)
    with pytest.raises(ValueError, match="repeat a"):
        properties.pilot_readings(pd.concat([rows, rows], ignore_index=True))


def test_a_pilot_reads_each_gated_row_at_its_declared_size() -> None:
    """A bias row's designed pass probability is read at its pilot bias and declared R (M4)."""
    rng = np.random.default_rng(10)
    frames = []
    for reader in study.READERS:
        if reader.scene not in ("d_q", "c_pre", "c_later"):
            continue
        estimates = rng.normal(0.0, 0.01, sizing.R_PILOT)
        estimates = estimates - estimates.mean()
        if reader.role == "control" and reader.family == study.BIAS:
            estimates = estimates + 0.01
        errors = np.full(sizing.R_PILOT, 0.001 if reader.scene == "c_later" else 0.01)
        frames.append(_rows(reader, estimates, errors))
    readings, cells, stops = properties.pilot_readings(pd.concat(frames, ignore_index=True))
    by_kind = readings.set_index("cell")["kind"].value_counts().to_dict()
    assert by_kind == {"bias_positive": 4, "robustness": 1, "se_control": 3, "bias_control": 2}
    positive = readings.loc[readings["kind"].isin(["bias_positive", "robustness"])]
    assert (positive["declared_replicates"] == study.R_ROBUST).all()
    assert (positive["designed_pass"] > 0.999).all()
    assert not positive["bias_confirmed"].any()
    controls = readings.loc[readings["kind"].isin(["bias_control", "se_control"])]
    assert (controls["designed_pass"] > 0.999).all()
    assert set(stops["family_pass"]) == {
        "bias_positive",
        "robustness",
        "bias_control",
        "se_control",
    }
    assert stops["rows"] == 0
    assert set(cells["scene"]) == {"d_q", "c_pre", "c_later"}


@pytest.mark.parametrize("total", [2, 3, 4])
def test_the_shards_partition_the_run(total: int) -> None:
    every = properties.payloads(budget=10)
    shards = [properties.shard_payloads((index, total), 10) for index in range(1, total + 1)]
    joined = [key for shard in shards for key in shard]
    assert sorted(joined) == sorted(every) and len(joined) == len(set(joined))
    # Every shard carries its share of the learned cell.
    assert all(any(key[0] == "n_sl" for key in shard) for shard in shards)


def test_the_primary_checkpoints_sit_in_the_last_shard() -> None:
    first = RUN.checkpoint_files(3, (1, 3))
    last = RUN.checkpoint_files(3, (3, 3))
    whole = RUN.checkpoint_files(3, None)
    assert not any("primary" in str(path) for path in first)
    assert sum("primary" in str(path) for path in last) == 3
    middle = RUN.checkpoint_files(3, (2, 3))
    assert sorted(map(str, first + middle + last)) == sorted(map(str, whole))


def test_the_ladder_is_its_own_reporting_record() -> None:
    record = ladder.STUDY
    assert record.publication_policy == "reporting"
    assert record.seed != study.STUDY.seed and record.slug != study.STUDY.slug
    assert record.n == 1_000 and record.replicates == study.R_LADDER
    assert record.reported_scenarios == frozenset({"l_1000"})
    assert {
        study.CALIBRATION: tuple(f"{study.label_of(k)}__l_2000" for k in study.keys_of("l_2000"))
    } == ladder_properties.PROPERTY_CELLS
    for cell in ladder_properties.declared_cells():
        assert cell.role == "diagnostic" and cell.n == 2_000
        assert cell.seed == study.sample_seed("l_2000", 0, record=record)
        assert cell.dgp.truth()[cell.estimand] == pytest.approx(
            study.scene_truths("l_2000")[cell.estimand], abs=0
        )
    assert set(ladder.truth_table()["l_1000"]) == set(study.keys_of("l_1000"))
    assert LADDER_RUN.checkpoint_files(4, (2, 2))[-1].parts[1] == "primary"


def test_the_primary_draws_on_the_records_seed() -> None:
    frame, truth = study.draw_scenario(study.PRIMARY_SCENARIO, 200, 0)
    again, _ = study.draw_scenario(study.PRIMARY_SCENARIO, 200, 0)
    pd.testing.assert_frame_equal(frame, again)
    assert truth == study.truth_table()[study.PRIMARY_SCENARIO]
    assert set(truth) == set(study.STUDY.scenarios[study.PRIMARY_SCENARIO])
