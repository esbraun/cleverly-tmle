"""The declared design of X131 Part C's study (``longitudinal-calibration``), before any run.

Checks the cells, counts, gates and seeds against plan-C rev 4, section 6 (plans repository);
the wiring of the derived cells (M1 to M4 read their source cells' keys) and their mutations;
that the continuous-time cells' shortened fit reads what a full fit reads; the oracle records;
the failure accounting's rules; and pilot P0's committed summary against the rule that fixes the
power laws' sizes, or the run held as pending while it is absent.
"""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from tests.studies import _longitudinal_calibration_laws as laws
from tests.studies import longitudinal_calibration as study
from tests.studies import longitudinal_calibration_pilot as pilot
from tests.studies import longitudinal_calibration_properties as properties
from tests.studies import survival_calibration_continuous as part_a
from tests.studies import survival_calibration_local as part_b
from tests.studies.evidence import property_failures as pf

pytestmark = pytest.mark.xdist_group("longitudinal_calibration_design")

# ---- cells, counts and gates -------------------------------------------------------------------


def test_the_cells_are_the_plans() -> None:
    gated = {
        name: {
            reading: cell.role(reading)
            for reading in cell.readings()
            if cell.role(reading) != "reading"
        }
        for name, cell in study.CELLS.items()
    }
    size2 = {f"{c}_{f}": "size" for c in ("survival", "censoring") for f in ("global", "step")}
    size3 = {f"{c}_{f}": "size" for c in study.CLOCKS for f in ("global", "step")}
    assert gated["LF1"] == gated["LF5"] == gated["LO1"] == size2
    assert gated["CF1"] == gated["CO1"] == gated["CO2"] == size3
    assert gated["LF2"] == {"survival_step": "power"}
    assert gated["LF3"] == {"censoring_step": "power"}
    assert gated["LF4h"] == {"survival_global": "power"}
    assert gated["LF4c"] == {"censoring_global": "power"}
    assert gated["LF6"] == {"survival_global": "size", "survival_step": "size"}
    assert gated["LF7"] == {"censoring_global": "size", "censoring_step": "size"}
    assert gated["CF2"] == {"survival_step": "power"}
    assert gated["CF3"] == {"censoring_step": "power"}
    assert gated["CF4"] == {"visit_step": "power"}
    assert gated["CF5d"] == {"survival_global": "power"}
    assert gated["CF5c"] == {"censoring_global": "power"}
    assert gated["M1"] == {"m1_p": "power"} and gated["M2"] == {"m2_p": "power"}
    assert set(gated["M3L"]) == {"m3_survival_p", "m3_censoring_p"}
    assert set(gated["M3C"]) == {f"m3_{clock}_p" for clock in study.CLOCKS}
    for source in ("LF2", "LF3", "CF2", "CF3", "CF4"):
        assert gated[f"M4-{source}"] == {"m4_baseline_p": "control", "m4_permuted_p": "control"}
    assert gated["LC"] == {"survival_global": "size", "survival_step": "size"}
    assert gated["L1LD"] == gated["L1CT"] == {}
    replicates = {
        name: cell.replicates for name, cell in study.CELLS.items() if cell.source is None
    }
    fitted_size = {"LF1", "LF5", "LF6", "LF7", "CF1"}
    oracle_size = {"LO1", "CO1", "CO2", "LC"}
    size_cells = fitted_size | oracle_size
    assert {replicates[n] for n in fitted_size} == {3000}
    assert {replicates[n] for n in oracle_size} == {6000}
    assert {replicates[n] for n in ("L1LD", "L1CT")} == {500}
    assert all(r == 1000 for n, r in replicates.items() if n not in {*size_cells, "L1LD", "L1CT"})
    assert {name for name, c in study.CELLS.items() if c.n != study.N} == {
        "L1LD",
        "L1CT",
        "CF5d",
        "CF5c",
    }
    assert study.CELLS["L1LD"].n == study.CELLS["L1CT"].n == study.LARGE_N
    assert study.CELLS["CF5d"].n == study.DRIFT_N["CF5d"] == 4_000
    assert study.CELLS["CF5c"].n == study.DRIFT_N["CF5c"] == 8_000
    assert study.fits() == 5 * 3000 + 6000 + 9 * 1000 + 2 * 500


def test_the_derived_cells_read_their_sources() -> None:
    assert study.DERIVED == {
        "CF1": ("M2", "M3C"),
        "CF2": ("M4-CF2",),
        "CF3": ("M4-CF3",),
        "CF4": ("M4-CF4",),
        "LF1": ("M1", "M3L"),
        "LF2": ("M4-LF2",),
        "LF3": ("M4-LF3",),
    }
    for source in study.DERIVED:
        assert study.CELLS[source].source is None


def test_the_null_of_each_reading_follows_its_model() -> None:
    cells = study.CELLS
    assert not cells["LF2"].null("survival_step") and cells["LF2"].null("censoring_step")
    assert not cells["LF4h"].null("survival_global") and cells["LF4h"].null("censoring_global")
    assert not cells["CF5c"].null("censoring_global") and cells["CF5c"].null("survival_global")
    assert not cells["CF5d"].null("survival_global") and cells["CF5d"].null("censoring_global")
    assert cells["CF4"].null("survival_step") and not cells["CF4"].null("visit_step")
    assert not cells["M1"].null("m1_p")
    # LC's unit sums are a contrast P0 makes reject; LF6's censoring model is collaborative.
    assert cells["LC"].null("survival_global") and not cells["LC"].null("survival_global_unit")
    assert cells["LF6"].null("survival_step") and not cells["LF6"].null("censoring_step")
    assert study.reading_verdict(cells["LC"], "survival_global_unit", 300, 3000)["verdict"] == (
        "reading"
    )


def test_the_gates_read_the_wilson_limits() -> None:
    lf1, lf2, m1, m4 = (study.CELLS[name] for name in ("LF1", "LF2", "M1", "M4-LF2"))
    assert study.reading_verdict(lf1, "survival_global", 50, 1000)["verdict"] == "pass"
    assert study.reading_verdict(lf1, "survival_global", 60, 1000)["verdict"] == "red"
    assert study.reading_verdict(lf2, "survival_step", 777, 1000)["verdict"] == "pass"
    assert study.reading_verdict(lf2, "survival_step", 776, 1000)["verdict"] == "red"
    assert study.reading_verdict(m1, "m1_p", 920, 1000)["verdict"] == "pass"
    assert study.reading_verdict(m1, "m1_p", 910, 1000)["verdict"] == "red"
    assert study.reading_verdict(m4, "m4_baseline_p", 175, 1000)["verdict"] == "pass"
    assert study.reading_verdict(m4, "m4_baseline_p", 176, 1000)["verdict"] == "red"
    # A correctly specified clock of a power cell above the ceiling is a defect suspect.
    assert study.reading_verdict(lf2, "censoring_step", 120, 1000)["verdict"] == "defect suspect"
    assert study.reading_verdict(lf2, "censoring_step", 60, 1000)["verdict"] == "reading"


def test_a_withheld_reading_counts_on_the_unfavourable_side() -> None:
    assert study.rejects(math.nan, study.SIZE) and study.rejects(math.nan, study.CONTROL)
    assert not study.rejects(math.nan, study.POWER)
    assert study.rejects(math.nan, study.READING, null=True)
    assert not study.rejects(math.nan, study.READING, null=False)


def test_the_family_wise_pass_probability() -> None:
    assert len(study.gated_readings()) == 36 + 9 + 7 + 10
    assert study.family_pass_probability(0.05, 0.9, 0.99, 0.05) > 0.95


def test_gate_verdicts_read_the_derived_columns_of_the_source_keys() -> None:
    rows = pd.DataFrame(
        {
            "group": ["LF2"] * 4,
            "survival_step": [0.001] * 4,
            "m4_baseline_p": [0.5, 0.5, 0.01, math.nan],
            "m4_permuted_p": [0.5] * 4,
        }
    )
    gates = study.gate_verdicts(rows).set_index(["cell", "reading"])
    assert gates.loc[("M4-LF2", "m4_baseline_p"), "rejections"] == 2  # one and one withheld
    assert gates.loc[("M4-LF2", "m4_baseline_p"), "withheld"] == 1
    assert gates.loc[("LF2", "survival_step"), "rejections"] == 4


# ---- seeds, streams and keys -------------------------------------------------------------------


def test_every_sample_seed_of_the_run_and_the_pilot_is_distinct() -> None:
    seeds = [
        study.sample_seed(study.STREAMS[cell.name], cell.name, index)
        for cell in study.drawing_cells()
        for index in range(cell.replicates)
    ]
    seeds += [
        study.sample_seed(pilot.STREAM, group, index)
        for group in pilot.all_groups()
        for index in range(2 * pilot.STAGE)
    ]
    assert len(set(seeds)) == len(seeds)


def test_the_streams_are_named_and_distinct_from_parts_a_and_b() -> None:
    streams = set(study.STREAMS.values())
    assert len(streams) == len(study.drawing_cells())
    assert not streams & (set(part_a.STREAMS.values()) | set(part_b.STREAMS.values()))
    assert study.SMOKE_STREAM not in streams and study.PILOT_STREAM not in streams
    assert study.SEED not in (part_a.SEED, part_b.SEED)


def test_every_key_writes_declared_cells_and_every_cell_is_written() -> None:
    written = {
        cell.split("/", 1)[1] for key in properties.payloads() for cell in properties._cells_of(key)
    }
    assert written == set(study.PROPERTY_CELLS[study.FAMILY])


def test_the_shards_are_disjoint_and_cover_the_run() -> None:
    keys = properties.payloads()
    shards = [properties.shard_payloads((i, 3)) for i in (1, 2, 3)]
    assert sorted(shards[0] + shards[1] + shards[2]) == sorted(keys)
    assert not set(shards[0]) & set(shards[1])


def test_a_smoke_never_draws_a_declared_key() -> None:
    assert {key[3] for key in properties.payloads(budget=2)} == {study.SMOKE_STREAM}


@pytest.mark.parametrize("cell", ["LO1", "CO1", "LC"])
def test_one_oracle_key_records_every_field_and_reproduces(cell: str) -> None:
    record = study.key_record(cell, 0, study.SMOKE_STREAM)
    assert set(record) == set(study.RECORD_COLUMNS)
    again = study.key_record(cell, 0, study.SMOKE_STREAM)
    for name in study.RECORD_COLUMNS:
        if name != "seconds":
            same = record[name] == again[name]
            assert same or (isinstance(record[name], float) and math.isnan(record[name]))
    for reading in study.CELLS[cell].readings():
        assert not math.isnan(record[reading]), reading


def test_the_module_list_holds_every_study_specific_import() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))


# ---- the fits and the mutations ----------------------------------------------------------------


def test_the_continuous_time_cells_read_what_a_full_fit_reads() -> None:
    # The CT cells stop the fit after its nuisance fits; the readings must not move.
    frame = laws.draw_ct(laws.CT(), 500, 11).frame
    assert study.ct_standin_matches(frame, 5)


def test_the_continuous_time_wrong_fit_drops_l_from_the_window() -> None:
    from cleverly.survival import _longitudinal_nuisance as nuisance

    frame = laws.draw_ct(laws.CT(), 200, 3).frame
    data = study.ct_data(study.ct_estimator(study.CELLS["CF1"], 0), frame)
    coded = frame["A"].to_numpy().astype(int)
    X = nuisance.design(data, coded, np.arange(len(frame)))
    np.testing.assert_array_equal(X[:, laws.L_COLUMN], frame["L"].to_numpy())
    assert study.ct_estimator(study.CELLS["CF3"], 0).censoring_library[0].column == laws.L_COLUMN


def _ld_fit(cell: str) -> tuple[object, laws.Draw]:
    drawn = study.draw("LD", 400, 7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.fit_ltmle(study.CELLS[cell], drawn, 3), drawn


def test_m1_reads_the_never_level_and_differs_only_on_treated_units() -> None:
    result, drawn = _ld_fit("LF1")
    from cleverly.survival import _path_calibration

    own = _path_calibration.longitudinal_clocks(result)["survival"]
    mutated = study.regime_level_survival(result)
    treated = drawn.frame["A"].to_numpy() == 1
    np.testing.assert_allclose(mutated.before[~treated], own.before[~treated])
    assert not np.allclose(mutated.before[treated], own.before[treated])


def test_m2_carries_each_gap_over_from_the_units_earlier_gaps() -> None:
    from cleverly.survival import _path_calibration

    clock = _path_calibration.Clock(
        name="visit",
        before=np.array([0.9, 0.8, 0.7, 0.6]),
        through=np.array([0.5, 0.4, 0.7, 0.3]),
        fired=np.array([True, False, False, True]),
        group=np.array([0, 0, 1, 0]),
        weight=np.ones(4),
        residual=np.zeros(4),
        history=np.array([[0.0], [1.0], [0.0], [2.0]]),
        history_names=("step",),
        history_step=np.array([0]),
        step_group=np.array([0, 0, 1, 0]),
        step_weight=np.ones(4),
        last_step=20.0,
    )
    mutated = study.visit_not_reset(clock)
    np.testing.assert_allclose(mutated.before, [0.9, 0.8 * 0.5, 0.7, 0.6 * 0.5 * 0.4])
    np.testing.assert_allclose(mutated.through, [0.5, 0.4 * 0.5, 0.7, 0.3 * 0.5 * 0.4])


def test_m4_keeps_the_baseline_history_only() -> None:
    result, _ = _ld_fit("LF2")
    from cleverly.survival import _path_calibration

    clock = _path_calibration.longitudinal_clocks(result)["survival"]
    restricted = study.baseline_history(clock)
    assert restricted.history_names == ("step", "W", "A_1")
    assert restricted.history.shape == (clock.history.shape[0], 3)
    ct = study.ct_fit(study.CELLS["CF1"], laws.draw_ct(laws.CT(), 300, 2).frame, 1)
    visit = _path_calibration.continuous_longitudinal_clocks(ct)["visit"]
    assert study.baseline_history(visit).history_names == ("step", "time", "W1", "W2", "A@0")


def test_the_wrong_ld_fit_omits_every_l() -> None:
    learner = laws.OmitL(study.logistic())
    X = np.arange(12.0).reshape(2, 6)
    np.testing.assert_array_equal(learner._reduce(X), X[:, [0, 5]])


def test_the_lt_law_is_sequential_logits() -> None:
    drawn = laws.draw_lt(laws.LT(), 20_000, 1)
    first = drawn.frame.loc[drawn.frame["time"] == 1.0]
    # Among the A = 0 units with W1 near 0, cause 1 at node 1 has probability expit(-2.4).
    near = drawn.frame.loc[(drawn.frame["A"] == 0) & (drawn.frame["W1"].abs() < 0.1)]
    share = float(((near["time"] == 1.0) & (near["event"] == 1)).mean())
    assert share == pytest.approx(1 / (1 + math.exp(2.4)), abs=0.025)
    assert len(first) > 0


# ---- the failure accounting's rules ------------------------------------------------------------


def test_the_module_declares_its_rules() -> None:
    assert pf.undeclared_verdict_writers(properties) == []
    rule = pf.rule_for(properties.FAMILY, properties)
    assert rule is not None and rule in properties.PROPERTY_RULES
    assert all(clause.accountable and clause.imputation == pf.SUPPORT for clause in rule.clauses)


def test_each_gated_reading_has_exactly_one_clause() -> None:
    (rule,) = properties.PROPERTY_RULES
    for cell in study.CELLS.values():
        for reading in cell.readings():
            role = cell.role(reading)
            summary = pd.DataFrame(
                [
                    {
                        "property": properties.FAMILY,
                        "cell": f"{cell.name}__{reading}",
                        "role": "positive",
                        "replicates": 1000,
                        "failed_replicates": 0,
                        "rejection_rate": 0.5,
                    }
                ]
            )
            ctx = pf.Context(study.STUDY, pd.DataFrame(), summary)
            applying = [c for c in rule.clauses if c.applies(ctx, summary.iloc[0])]
            gated = role in (study.SIZE, study.POWER, study.CONTROL)
            assert len(applying) == (1 if gated else 0), (cell.name, reading)


# ---- pilot P0 and the declared state -----------------------------------------------------------


def test_p0_fixes_the_effects_or_the_run_is_pending() -> None:
    if not study.P0_SUMMARY.exists():
        assert study.DECLARATION_PENDING
        return
    summary = json.loads(study.P0_SUMMARY.read_text(encoding="utf-8"))
    for law, decision in summary["laws"].items():
        assert decision["selected"] is not None, law
        assert study.EFFECTS[law] == decision["selected"]
    assert set(summary["ct_caps"]) == {str(laws.VISITS)}


def test_the_primary_truth_is_the_laws() -> None:
    risk, se = study.ld_risk(1, 2_000_000, 1)
    assert risk == pytest.approx(study.PRIMARY_TRUTH, abs=4 * se)


def test_the_true_intensity_fit_runs_the_shipped_clock_pass_onto_the_oracles_paths() -> None:
    # CO2 reads the shipped pass on the true intensities; it must agree with CO1's paths up to
    # the grid's product integral.
    from cleverly.survival import _path_calibration

    drawn = laws.draw_ct(laws.CT(), 1000, 4)
    fitted = _path_calibration.continuous_longitudinal_clocks(
        study.ct_fit(study.CELLS["CO2"], drawn.frame, 1)
    )
    _, oracle = study.ct_oracle_clocks(drawn)
    for clock in study.CLOCKS:
        a, b = fitted[clock], oracle[clock]
        np.testing.assert_array_equal(a.fired, b.fired)
        np.testing.assert_array_equal(a.history, b.history)
        np.testing.assert_allclose(a.through, b.through, atol=0.01)
        np.testing.assert_allclose(a.residual, b.residual, atol=0.02)


def test_lc_has_the_per_step_tests_cluster_count() -> None:
    from cleverly.survival import _pit

    clusters = study.N // study.CLUSTER_SIZE
    assert clusters >= _pit.LOCAL_MIN_ROWS
    drawn = study.draw("LC", study.N, 1)
    assert drawn.frame["cluster"].nunique() == clusters


def test_the_gates_count_keys_whose_visit_cap_fell_short() -> None:
    rows = pd.DataFrame(
        {"group": ["CF1"] * 4, "cap": [3.0, 2.0, 3.0, 3.0], "survival_global": [0.5] * 4}
    )
    gates = study.gate_verdicts(rows).set_index(["cell", "reading"])
    assert gates.loc[("CF1", "cap_below_visits"), "rejections"] == 1
