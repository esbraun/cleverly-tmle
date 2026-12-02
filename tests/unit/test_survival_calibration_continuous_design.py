"""The declared design of the X131 study (``survival-calibration-continuous``), before any run.

Checks the cells, counts, gates and seeds against X131 plan rev 5, section 5; recomputes from the
law each law's target time, event share and expected event count; recomputes the Wilson pass
probabilities and the family-wise number; reads the committed noncentrality search of the switch
sizes (:mod:`tests.studies.survival_calibration_continuous_switch`) and recomputes one of its
pairs; and reads the pilot P0's committed summary where it exists.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.survival import _pit
from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_continuous as study
from tests.studies import survival_calibration_continuous_pilot as pilot
from tests.studies import survival_calibration_continuous_properties as properties
from tests.studies import survival_calibration_continuous_switch as switch

# ---- cells, counts and gates -------------------------------------------------------------------


def test_the_cells_are_the_plans() -> None:
    expected = {
        "F1": ("C", False, 3000, "size", "size"),
        "F2": ("Cc", False, 3000, "size", "size"),
        "F3": ("Ch", False, 3000, study.HEAVY_ROLE, study.HEAVY_ROLE),
        "O1": ("C", True, 3000, "size", "size"),
        "O2": ("Cc", True, 3000, "size", "size"),
        "O3": ("Ch", True, 3000, study.HEAVY_ROLE, study.HEAVY_ROLE),
        "D1": ("NPH", False, 1000, "power", "reading"),
        "D2": ("INT", False, 1000, "reading", "reading"),
        "D3": ("CW", False, 1000, "reading", "power"),
        "D4": ("NPHc", False, 1000, "power", "reading"),
        "D5": ("INTc", False, 1000, "reading", "reading"),
        "D6": ("CWc", False, 1000, "reading", "power"),
        "M1": ("C", False, 500, "power", "power"),
    }
    declared = {
        name: (cell.law, cell.oracle, cell.replicates, cell.survival, cell.censoring)
        for name, cell in study.CELLS.items()
    }
    assert declared == expected
    assert study.HEAVY_ROLE in (study.SIZE, study.READING)
    assert study.CELLS["M1"].mutation == "no_spreading"
    assert all(cell.mutation is None for name, cell in study.CELLS.items() if name != "M1")
    assert (study.N, study.N_FOLDS, study.BINS, study.LEVEL) == (2000, 10, 10, 0.05)
    assert (study.SIZE_CEILING, study.POWER_FLOOR, study.MUTATION_FLOOR) == (0.075, 0.75, 0.90)
    assert study.fits() == 9_000 + 6_000 + 500


def test_the_merge_threshold_is_the_shipped_constant() -> None:
    """``m`` is a module constant of ``_pit`` (plan Q3), provisional at 10 until P0 fixes it."""
    assert study.MERGE_EVENTS == _pit.MERGE_EVENTS
    assert study.MERGE_EVENTS in pilot.M_GRID
    assert pilot.M_GRID == (5, 10, 20)


def test_the_null_of_each_run_follows_its_curves_model() -> None:
    """A run's rejection rate is a size exactly when its own curve's model is correct."""
    for name, cell in study.CELLS.items():
        law = laws.LAWS[cell.law]
        for run in study.RUNS:
            if cell.role(run) == study.SIZE:
                assert cell.null(run), (name, run)
            if cell.role(run) == study.POWER and cell.mutation is None:
                assert not cell.null(run), (name, run)
        assert law.correct == (cell.null("survival") and cell.null("censoring")) or (
            cell.mutation is not None
        )


def test_the_gates_read_the_wilson_limits() -> None:
    # Size: 180 of 3000 (0.06) fails, 150 (0.05) passes.
    assert study.size_passes(150, 3000)
    assert not study.size_passes(200, 3000)
    # Power: 800 of 1000 passes the 0.75 floor, 740 fails.
    assert study.power_passes(800, 1000)
    assert not study.power_passes(740, 1000)
    # The mutation floor: 470 of 500 passes 0.90, 440 fails.
    assert study.power_passes(470, 500, study.MUTATION_FLOOR)
    assert not study.power_passes(440, 500, study.MUTATION_FLOOR)
    low, high = study.wilson(150, 3000)
    assert low < 0.05 < high


def test_a_withheld_reading_counts_on_the_unfavourable_side() -> None:
    assert study.rejects(math.nan, study.SIZE)
    assert not study.rejects(math.nan, study.POWER)
    assert not study.rejects(math.nan, study.READING)
    assert study.rejects(0.01, study.POWER) and not study.rejects(0.2, study.SIZE)


def test_gate_verdicts_read_each_cell_and_flag_a_null_d_reading() -> None:
    rows = []
    for index in range(1000):
        rows.append(
            {
                "group": "D1",
                "survival_p": 0.01 if index < 900 else 0.5,
                # A censoring false-alarm rate of 0.12: a defect suspect.
                "censoring_p": 0.01 if index < 120 else 0.5,
                "either_rejects": index < 900,
            }
        )
    verdicts = study.gate_verdicts(pd.DataFrame(rows)).set_index("reading")
    assert verdicts.loc["survival", "verdict"] == "pass"
    assert verdicts.loc["censoring", "verdict"] == "defect suspect"
    assert verdicts.loc["either", "verdict"] == "reading"


# ---- pass probabilities ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("replicates", "rate", "plan"),
    [
        (3000, 0.05, 0.9999),
        (3000, 0.055, 0.993),
        (3000, 0.06, 0.897),
        (2000, 0.05, 0.996),
        (2000, 0.055, 0.945),
        (2000, 0.06, 0.733),
        (1000, 0.05, 0.889),
    ],
)
def test_the_size_pass_probabilities_are_the_plans(
    replicates: int, rate: float, plan: float
) -> None:
    assert study.size_pass_probability(replicates, rate) == pytest.approx(plan, abs=1e-3)


def test_the_power_and_mutation_pass_probabilities_are_the_plans() -> None:
    assert study.power_pass_probability(1000, 0.85) > 0.9999
    assert study.power_pass_probability(1000, 0.80) == pytest.approx(0.967, abs=1e-3)
    assert study.power_pass_probability(500, 0.99, study.MUTATION_FLOOR) > 0.9999


def test_the_family_wise_pass_probability_is_the_plans() -> None:
    """Twelve size gates, four power gates and M1's two runs: 0.9989 at a size of 0.05 and
    0.9206 at 0.055 (the review's ``fw.py``), with power 0.85 and M1 at a rate near one."""
    gated = study.gated_readings()
    sizes = [g for g in gated if g[2] == study.SIZE]
    powers = [g for g in gated if g[2] == study.POWER and g[0] != "M1"]
    if study.HEAVY_ROLE == study.SIZE:
        assert len(sizes) == 12
    assert len(powers) == 4
    assert study.family_pass_probability(0.05, 0.85) == pytest.approx(0.9989, abs=1e-3)
    assert study.family_pass_probability(0.055, 0.85) == pytest.approx(0.9206, abs=2e-3)
    # The stop rule's premise: at a size of 0.06 the family passes with probability about 0.27.
    assert study.family_pass_probability(0.06, 0.85) == pytest.approx(0.27, abs=0.01)


# ---- the laws ----------------------------------------------------------------------------------


@pytest.mark.parametrize("law", sorted(laws.LAWS))
def test_the_target_time_and_shares_are_the_laws(law: str) -> None:
    """``t80`` is the law's 80th percentile of the observed time; the event and censored shares
    before it are the law's (Gauss-Hermite over ``(L1, L2)``, exact over ``(L3, A)``)."""
    assert laws.t80(law) == pytest.approx(study.TARGET_TIME[law], abs=2e-6)
    shares = laws.shares(law)
    assert shares["beyond"] == pytest.approx(0.2, abs=1e-9)
    assert shares["event"] == pytest.approx(study.EVENT_SHARE[law], abs=1e-4)
    assert shares["censored"] == pytest.approx(study.CENSORED_SHARE[law], abs=1e-4)


def test_the_event_shares_meet_the_plans_targets() -> None:
    """``C`` about 0.45 with about 40% censored before the cut, ``Ch`` about 0.20, the pilot's
    ``C10`` about 0.10; every law's expected event count per fit."""
    assert study.EVENT_SHARE["C"] == pytest.approx(0.45, abs=0.01)
    assert study.CENSORED_SHARE["C"] == pytest.approx(0.36, abs=0.01)
    assert study.EVENT_SHARE["Ch"] == pytest.approx(0.20, abs=0.01)
    assert study.EVENT_SHARE["C10"] == pytest.approx(0.10, abs=0.01)
    events = {law: study.expected_events(law) for law in laws.LAWS}
    assert events["C"] == pytest.approx(885.6)
    assert events["Ch"] == pytest.approx(408.6)
    assert min(events.values()) == events["C10"]


def test_the_law_draws_match_the_law() -> None:
    """A large draw of each law reads its event share and the 0.20 beyond the cut."""
    for law in ("C", "Cc", "Ch", "NPHc", "CW", "INT"):
        frame = laws.draw(law, 200_000, 20261202)
        cut = study.TARGET_TIME[law]
        event = float(((frame["time"] <= cut) & (frame["event"] > 0)).mean())
        assert event == pytest.approx(study.EVENT_SHARE[law], abs=0.005), law
        assert float((frame["time"] > cut).mean()) == pytest.approx(0.2, abs=0.005), law
    assert set(laws.draw("Cc", 1000, 1)["event"]) == {0, 1, 2}
    assert set(laws.draw("C", 1000, 1)["event"]) == {0, 1}


def test_the_switch_knots_are_the_medians() -> None:
    law = laws.Law("median")
    assert laws._survival_mean(law, laws.event_median(), "event") == pytest.approx(0.5)
    assert laws._survival_mean(law, laws.censoring_median(), "censoring") == pytest.approx(0.5)


def test_the_true_curves_are_the_laws_at_their_times() -> None:
    """The oracle's curves: each row's ``S`` and ``G`` at a time, against the cumulative
    hazards; a switch law's curve is continuous at its knot."""
    frame = laws.draw("CW", 50, 3)
    knot = laws.censoring_median()
    _, below = laws.true_curves("CW", frame, np.full(50, knot - 1e-9))
    _, above = laws.true_curves("CW", frame, np.full(50, knot + 1e-9))
    np.testing.assert_allclose(below, above, rtol=1e-6)
    survival, censoring = laws.true_curves("C", frame, np.full(50, 0.5))
    a = laws.EVENT_SCALE * np.exp(
        0.5 * frame["L1"] + 0.3 * frame["L2"] - 0.4 * frame["A"] + 0.3 * frame["L3"]
    )
    np.testing.assert_allclose(survival, np.exp(-a * 0.5**laws.SHAPE))
    c = laws.CENSORING_SCALE["C"] * np.exp(0.4 * frame["L2"] + 0.3 * frame["L1"] - 0.2 * frame["A"])
    np.testing.assert_allclose(censoring, np.exp(-c * 0.5**laws.SHAPE))


# ---- the switch sizes --------------------------------------------------------------------------


def _artifact() -> dict:
    return json.loads(study.SWITCH_ARTIFACT.read_text(encoding="utf-8"))


def test_the_switch_search_is_the_declared_method() -> None:
    method = _artifact()["method"]
    assert method == {
        "limit_n": 30_000,
        "test_n": 60_000,
        "pairs": switch.PAIRS,
        "target": 20.0,
        "step": 0.1,
        "n": study.N,
        "bins": study.BINS,
        "merge_events": study.MERGE_EVENTS,
        "score_tolerance": switch.SCORE_TOLERANCE,
        "stream": switch.STREAM,
    }
    assert switch.PAIRS >= 4


@pytest.mark.parametrize("law", sorted(switch.BROKEN_RUN))
def test_each_switch_size_is_the_first_to_reach_the_target(law: str) -> None:
    """From the stated size up in steps of 0.1, every limit fit converged, and the declared size
    is the first whose median ``lambda`` of the broken run reaches 20 (power at least 0.90 at
    its degrees of freedom)."""
    search = _artifact()["laws"][law]
    assert not search["capped"]
    assert search["chosen"] == pytest.approx(laws.SWITCH[law])
    steps = search["steps"]
    assert steps[0]["size"] == pytest.approx(laws.STATED_SWITCH[law])
    for previous, step in itertools.pairwise(steps):
        assert step["size"] == pytest.approx(previous["size"] + switch.STEP)
    run = switch.BROKEN_RUN[law]
    for step in steps:
        assert step["converged"]
        assert len(step["pairs"]) == switch.PAIRS
        assert {p["pair"] for p in step["pairs"]} == set(range(switch.PAIRS))
        median = float(np.median([p[run]["lambda"] for p in step["pairs"]]))
        assert median == pytest.approx(step["median_lambda"])
    assert all(step["median_lambda"] < switch.TARGET for step in steps[:-1])
    final = steps[-1]
    assert final["median_lambda"] >= switch.TARGET
    df = max(p[run]["df"] for p in final["pairs"])
    power = stats.ncx2.sf(stats.chi2.ppf(1 - study.LEVEL, df), df, final["median_lambda"])
    assert power >= 0.90


def test_one_switch_pair_recomputes() -> None:
    """The cheap part: pair 0 of ``CW`` at its declared size, limit fit and test sample redrawn
    from their pinned seeds."""
    law = "CW"
    size = laws.SWITCH[law]
    step = next(s for s in _artifact()["laws"][law]["steps"] if s["size"] == pytest.approx(size))
    recorded = next(p for p in step["pairs"] if p["pair"] == 0)
    again = switch.pair_lambda(law, size, 0)
    assert again["converged"]
    for run in study.RUNS:
        assert again[run]["df"] == recorded[run]["df"]
        assert again[run]["lambda"] == pytest.approx(recorded[run]["lambda"], rel=1e-4)


def test_the_declared_target_times_carry_the_declared_switch() -> None:
    for law in switch.BROKEN_RUN:
        assert laws.LAWS[law].switch == laws.SWITCH[law]
        stated = dataclasses.replace(laws.LAWS[law], size=laws.STATED_SWITCH[law])
        if laws.SWITCH[law] != laws.STATED_SWITCH[law]:
            assert laws.t80(stated) != pytest.approx(study.TARGET_TIME[law], abs=1e-4)


# ---- seeds -------------------------------------------------------------------------------------


def test_every_sample_seed_of_the_run_and_the_pilot_is_distinct() -> None:
    """Every declared key, every P0 key and a smoke's keys draw from distinct 64-bit seeds."""
    seeds = [
        study.sample_seed(stream, cell, index) for cell, index, _, stream in properties.payloads()
    ]
    for group, (_law, _oracle, count) in pilot.GROUPS.items():
        seeds += [study.sample_seed(study.PILOT_STREAM, group, i) for i in range(count)]
    seeds += [
        study.sample_seed(study.SMOKE_STREAM, cell, i) for cell in study.CELLS for i in range(20)
    ]
    for law in switch.BROKEN_RUN:
        for pair in range(switch.PAIRS):
            seeds += list(switch.pair_seeds(law, pair))
    assert len(seeds) == 24_500 + 82_000 + 20 * len(study.CELLS) + 8 * switch.PAIRS
    assert len(set(seeds)) == len(seeds)


def test_the_streams_are_named_and_distinct() -> None:
    streams = [*study.STREAMS.values(), study.PILOT_STREAM, study.SMOKE_STREAM, switch.STREAM]
    assert len(set(streams)) == len(streams)
    assert study.fit_seed("x131-F1", "F1", 0) != study.fit_seed("x131-F2", "F2", 0)


# ---- keys, shards and records ------------------------------------------------------------------


def test_every_key_writes_declared_cells_and_every_cell_is_written() -> None:
    keys = properties.payloads()
    written = {cell for key in keys for cell in properties._cells_of(key)}
    declared = {f"{study.FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[study.FAMILY]}
    assert written == declared
    assert len(keys) == sum(cell.replicates for cell in study.CELLS.values())


def test_the_shards_are_disjoint_and_cover_the_run() -> None:
    every = properties.payloads()
    shards = [properties.shard_payloads((i, 4)) for i in range(1, 5)]
    joined = [key for shard in shards for key in shard]
    assert sorted(joined) == sorted(every)
    assert len(set(joined)) == len(joined)
    fits = [sum(not study.CELLS[k[0]].oracle for k in shard) for shard in shards]
    assert max(fits) - min(fits) <= len(study.CELLS)
    with pytest.raises(ValueError):
        properties.shard_payloads((5, 4))


def test_the_pilot_chunks_are_disjoint_and_cover_each_part() -> None:
    every = pilot.shard_chunks(pilot.PARTS["all"], None)
    shards = [pilot.shard_chunks(pilot.PARTS["all"], (i, 3)) for i in range(1, 4)]
    assert sorted(c for s in shards for c in s) == sorted(every)
    keys = sum(stop - first for _, first, stop in every)
    assert keys == sum(count for _, _, count in pilot.GROUPS.values()) == 82_000


def test_one_oracle_key_records_every_field() -> None:
    (record,) = study.cell_records("O1", 0)
    assert set(record) == set(study.RECORD_COLUMNS)
    assert record["m"] == study.MERGE_EVENTS
    assert record["event_share"] == record["survival_observed_share"]
    assert 2 <= record["survival_groups"] <= study.BINS
    assert record["survival_lowest_events"] >= min(study.MERGE_EVENTS, 1)
    assert record["either_rejects"] == (
        record["survival_p"] < study.LEVEL or record["censoring_p"] < study.LEVEL
    )


def test_the_oracle_cut_is_the_draws_last_time_before_t80() -> None:
    frame = study.draw("C", 0, study.SMOKE_STREAM, "O1")
    grid_end, arrays = study.oracle_arrays("C", frame)
    times = frame["time"].to_numpy()
    assert grid_end == times[times <= study.TARGET_TIME["C"]].max()
    survival, _ = arrays["survival"]
    past = times > grid_end
    assert past.any()
    at_cut, _ = laws.true_curves("C", frame.loc[past], np.full(int(past.sum()), grid_end))
    np.testing.assert_allclose(survival[past], at_cut)


def test_the_mutation_control_sees_its_failure_on_the_true_curves() -> None:
    """M1's mutation on one oracle draw: the shipped reading accepts, the mutated one rejects
    far beyond the level in both runs (the review's noncentrality is about 1,200 and 2,000)."""
    frame = study.draw("C", 0, study.SMOKE_STREAM, "M1")
    grid_end, arrays = study.oracle_arrays("C", frame)
    t, d = frame["time"].to_numpy(), frame["event"].to_numpy()
    for run in study.RUNS:
        mutated = _pit.pit_reading(*arrays[run], t, d, grid_end, run, _mutation="no_spreading")
        assert mutated.statistic is not None and mutated.statistic > 300
    assert "no_spreading" in _pit._MUTATIONS


# ---- the pilot P0 ------------------------------------------------------------------------------


def _summary() -> dict | None:
    if not pilot.SUMMARY.exists():
        return None
    return json.loads(pilot.SUMMARY.read_text(encoding="utf-8"))


def test_the_p0_stop_rule_recomputes_and_the_heavy_decision_follows_it() -> None:
    summary = _summary()
    if summary is None:
        pytest.skip("P0 has not run")
    assert pilot.stop_rule(summary) == summary["stop_rule"]
    heavy = summary["groups"].get("oracle-Ch")
    if heavy is not None:
        m = str(study.MERGE_EVENTS)
        over = any(heavy["m"][m][run]["rate"] > 0.055 for run in study.RUNS)
        assert (study.READING if over else study.SIZE) == study.HEAVY_ROLE


def test_the_oracle_laws_merge_in_most_draws() -> None:
    """The merge path is exercised: on ``C``, ``Cc`` and ``Ch`` the true curves' readings merge
    bins in most draws in at least one run at the declared ``m``."""
    summary = _summary()
    if summary is None:
        pytest.skip("P0 has not run")
    m = str(study.MERGE_EVENTS)
    for law in ("C", "Cc", "Ch"):
        reading = summary["groups"][f"oracle-{law}"]["m"][m]
        assert max(reading[run]["merged_share"] for run in study.RUNS) > 0.5, law


def test_the_fitted_laws_merge_in_most_fits() -> None:
    summary = _summary()
    if summary is None or "fit-C" not in summary["groups"]:
        pytest.skip("pending: P0's fit part has not run")
    m = str(study.MERGE_EVENTS)
    for law in ("C", "Cc", "Ch"):
        reading = summary["groups"][f"fit-{law}"]["m"][m]
        assert max(reading[run]["merged_share"] for run in study.RUNS) > 0.5, law


# ---- the module list ---------------------------------------------------------------------------


def test_the_module_list_holds_every_study_specific_import() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))
    assert len(set(study.STUDY.modules)) == len(study.STUDY.modules)
