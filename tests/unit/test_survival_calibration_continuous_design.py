"""The declared design of the X131 study (``survival-calibration-continuous``), before any run.

Checks the cells, counts, gates and seeds against X131 plan rev 7, section 5; recomputes from the
law each law's target time, event share and expected event count; recomputes the Wilson pass
probabilities and the family-wise number; reads the committed noncentrality search of the switch
sizes (:mod:`tests.studies.survival_calibration_continuous_switch`) and recomputes one of its
pairs; reads the pilot P0's committed summary; and holds the declared state: the decisions P0
and plan Q4 to Q6 fixed (``m = 10``, the chi-square reference, F3 and O3 gated, the stop rule
overridden on the pooled oracle evidence), the primary sanity row, and the record the declared
run (``tests/canonical/survival_calibration_continuous/regenerate.py``) reads.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
from types import SimpleNamespace
from typing import ClassVar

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
from tests.studies import survival_calibration_local as local
from tests.studies.evidence import manifest, property_verdicts
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.seeds import replicate_seed


def test_primary_readers_keep_the_published_id_for_the_exact_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    published = "ate_regimen[1 vs 0 @ t=1.29545]"
    exact = "ate_regimen[1 vs 0 @ t=1.295446]"

    class Fit(dict[str, SimpleNamespace]):
        n = 100
        initial_estimates: ClassVar[dict[str, float]] = {exact: 0.12}

    fit = Fit({exact: SimpleNamespace(ci=(0.1, 0.3), psi=0.2, std_error=0.05)})
    monkeypatch.setattr(study, "fit", lambda *args: fit)
    frame, truth = pd.DataFrame(), {published: 0.18}
    for rows in (
        study.primary_rows(frame, truth, "C", 0, 42),
        local._primary_fit(("C", 0, 100), (frame, truth)),
    ):
        (row,) = rows
        assert row["estimand"] == published
        assert row["truth"] == 0.18
        assert row["estimate"] == row["inference_estimate"] == 0.2
        assert row["initial_estimate"] == 0.12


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
    """``m`` is a module constant of ``_pit`` (plan Q3), fixed at 10 by P0 (plan rev 7)."""
    assert study.MERGE_EVENTS == _pit.MERGE_EVENTS == 10
    assert study.BINS == _pit.DEFAULT_BINS == 10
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


def test_the_switch_knots_split_the_window() -> None:
    # Each knot halves its base law's occurrences before the base's t80 (events for NPH,
    # censorings for CW), so the fits, which stop at the target time, see both sides of every
    # switch; and every switch law's knot lies well inside its own window.
    for competing in (False, True):
        base = laws.Law("base", competing=competing)
        full = laws.shares(base)
        assert laws.shares(base, laws.event_knot(competing))["event"] == pytest.approx(
            0.5 * full["event"]
        )
        assert laws.shares(base, laws.censoring_knot(competing))["censored"] == pytest.approx(
            0.5 * full["censored"]
        )
    for name in ("NPH", "NPHc"):
        assert laws.event_knot(laws.LAWS[name].competing) < 0.6 * study.TARGET_TIME[name]
    for name in ("CW", "CWc"):
        assert laws.censoring_knot(laws.LAWS[name].competing) < 0.6 * study.TARGET_TIME[name]


def test_the_true_curves_are_the_laws_at_their_times() -> None:
    """The oracle's curves: each row's ``S`` and ``G`` at a time, against the cumulative
    hazards; a switch law's curve is continuous at its knot."""
    frame = laws.draw("CW", 50, 3)
    knot = laws.censoring_knot(False)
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
    """From the stated size up in steps of 0.1, every limit fit converged, and the search's size
    is the first whose median ``lambda`` of the broken run reaches 20 (power at least 0.90 at
    its degrees of freedom). The declared size is the search's, or above it by the pilot's switch
    rule: each smaller size read below the floor on 400 windowed fits in an earlier round."""
    search = _artifact()["laws"][law]
    assert not search["capped"]
    declared = laws.SWITCH[law]
    assert declared >= search["chosen"] - 1e-9
    if declared > search["chosen"] + 1e-9:
        summary = json.loads(pilot.SWITCH_SUMMARY.read_text(encoding="utf-8"))
        earlier = [r["groups"][f"win-{law}"] for r in summary["earlier_rounds"]]
        sizes = sorted(g["switch"] for g in earlier)
        steps_up = round((declared - search["chosen"]) / switch.STEP)
        assert sizes == pytest.approx([search["chosen"] + switch.STEP * k for k in range(steps_up)])
        m = str(study.MERGE_EVENTS)
        assert all(g["m"][m][switch.BROKEN_RUN[law]]["rate"] < pilot.SWITCH_FLOOR for g in earlier)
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
    seeds += [
        replicate_seed(study.STUDY, study.PRIMARY_SCENARIO, i)
        for i in range(study.PRIMARY_REPLICATES)
    ]
    for law in switch.BROKEN_RUN:
        for pair in range(switch.PAIRS):
            seeds += list(switch.pair_seeds(law, pair))
    assert len(seeds) == 24_500 + 83_600 + 20 * len(study.CELLS) + 8 * switch.PAIRS + 1_000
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
    switch_keys = sum(
        stop - first for _, first, stop in pilot.shard_chunks(pilot.PARTS["switch"], None)
    )
    assert keys == 82_000 and switch_keys == 1_600
    assert keys + switch_keys == sum(count for _, _, count in pilot.GROUPS.values())
    assert not set(pilot.PARTS["all"]) & set(pilot.PARTS["switch"])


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


def test_the_p0_stop_rule_fired_on_c_and_the_pooled_rule_overrides_it() -> None:
    """Plan rev 7: P0's oracle part read ``C`` above 0.055 at every ``m``, so the stop rule
    fired; the override pools the three independent chi-square draw sets of ``C`` at ``m =
    10`` and proceeds while the pooled point estimate and its Wilson lower limit are both at
    most 0.055 (Eric chose this on the Q6 card, 2026-12-02)."""
    summary = _summary()
    assert summary is not None
    assert summary["stop_rule"]["stop"] and summary["stop_rule"]["C"]["stop"]
    assert not summary["stop_rule"]["Cc"]["stop"]
    p0 = summary["groups"]["oracle-C"]["m"][str(study.MERGE_EVENTS)]
    assert study.POOLED_ORACLE["P0"] == (p0["survival"]["rate"], p0["censoring"]["rate"])
    assert summary["groups"]["oracle-C"]["keys"] == study.POOLED_DRAWS
    draws = study.POOLED_DRAWS * len(study.POOLED_ORACLE)
    for position, plan in enumerate((0.0543, 0.0538)):
        pooled = sum(rates[position] for rates in study.POOLED_ORACLE.values()) / 3
        assert pooled == pytest.approx(plan, abs=1e-4)
        low, high = study.wilson(round(pooled * draws), draws)
        assert pooled <= study.POOLED_CEILING
        assert low <= study.POOLED_CEILING
        assert high < 0.0562
    assert study.DECLARATION_PENDING == ""


def test_the_declared_decisions_are_p0s() -> None:
    """``m = 10``, the chi-square reference, F3 and O3 gated (``Ch`` at ``m = 10`` at most
    0.055 in both runs), D2 and D5 ungated readings (plan Q5)."""
    summary = _summary()
    assert summary is not None
    heavy = summary["groups"]["oracle-Ch"]["m"][str(study.MERGE_EVENTS)]
    assert max(heavy[run]["rate"] for run in study.RUNS) <= 0.055
    assert study.HEAVY_ROLE == study.SIZE
    assert study.CELLS["F3"].role("survival") == study.CELLS["O3"].role("censoring") == study.SIZE
    for cell in ("D2", "D5"):
        assert {study.CELLS[cell].role(run) for run in study.RUNS} == {study.READING}
    # The Wald's p-value is the chi-square tail at the statistic and its degrees of freedom.
    groups = np.random.default_rng(3).choice(4, size=400, p=[0.31, 0.19, 0.25, 0.25])
    statistic, df, p = _pit.null_wald(np.eye(4)[groups], np.full(4, 0.25))
    assert df == 3 and p is not None
    assert p == pytest.approx(float(stats.chi2.sf(statistic, df)), rel=1e-12)


def test_p0_confirms_the_switch_sizes_on_the_windowed_fits() -> None:
    """The ``switch`` part's 400 fits of each switch law, at the declared size, read the broken
    run's rejection rate at ``m`` = 10 at or above the switch rule's floor of 0.85."""
    assert pilot.SWITCH_SUMMARY.exists()
    summary = json.loads(pilot.SWITCH_SUMMARY.read_text(encoding="utf-8"))
    m = str(study.MERGE_EVENTS)
    for law, run in switch.BROKEN_RUN.items():
        group = summary["groups"][f"win-{law}"]
        assert group["keys"] == 400 and group["law"] == law
        assert group["switch"] == pytest.approx(laws.SWITCH[law]), law
        rate = group["m"][m][run]["rate"]
        assert rate >= pilot.SWITCH_FLOOR, law
        assert study.power_pass_probability(study.POWER_REPLICATES, rate) > 0.99, law


def test_p0_confirms_the_budget() -> None:
    """P0's per-fit seconds keep the declared run's budget under 20 CPU-hours."""
    summary = _summary()
    assert summary is not None
    seconds = {
        law: summary["groups"][f"fit-{law}"]["seconds_mean"]
        for law in ("C", "Cc", "Ch", "NPH", "CW")
    }
    budget = (
        3000 * (seconds["C"] + seconds["Cc"] + seconds["Ch"])
        + 1000 * (2 * seconds["NPH"] + 2 * seconds["CW"] + seconds["NPH"] + seconds["Cc"])
        + 500 * seconds["C"]
        + study.PRIMARY_REPLICATES * seconds["C"]
    )
    assert budget / 3600 < 20


# ---- the declared record -----------------------------------------------------------------------


def test_the_record_is_the_declared_runs() -> None:
    record = study.STUDY
    assert record.slug == "survival-calibration-continuous"
    assert record.publication_policy == "gated"
    assert record.reference is None
    assert record.failure_bound == {study.SUBJECT: 0.01}
    assert properties.FAILURE_BOUND == 0.01
    assert properties.PROPERTY_WITNESS is property_verdicts.SAMPLE_WITNESS
    assert record.nuisance_count == 3
    assert record.n == study.PRIMARY_N == study.N == 2000
    assert record.replicates == study.PRIMARY_REPLICATES == 1000
    assert dict(record.scenarios) == {"C": ("ate_regimen[1 vs 0 @ t=1.29545]",)}
    assert study.PRIMARY_SCENARIO in record.scenarios
    assert record.property_artifacts == (study.GATES_ARTIFACT,)
    assert dict(record.property_cells) == dict(study.PROPERTY_CELLS)
    assert record.runner_module == study.__name__
    assert record.properties_module == properties.__name__
    assert not set(study.CONFIGURATION) & manifest.RECORD_CONFIGURATION_KEYS
    assert study.CONFIGURATION["merge_events"] == 10
    assert study.CONFIGURATION["heavy_role"] == study.SIZE


def test_the_estimator_is_the_declared_fit() -> None:
    from cleverly.survival.cox import CoxHazard

    for law in laws.LAWS:
        fitted = study.estimator(law, 1)
        assert fitted.cross_fit and fitted.n_folds == 10
        for library in (fitted.hazard_library, fitted.censoring_library):
            assert len(library) == 1 and isinstance(library[0], CoxHazard)
            assert library[0].terms == "main"


def test_the_primary_truth_is_the_laws_risk_difference() -> None:
    """``E_L[F(t | 1, L) - F(t | 0, L)]`` at ``t80`` of ``C``, against a closed-form Monte Carlo
    over the baseline law (standard error about 1e-4)."""
    rng = np.random.default_rng(20261202)
    n = 1_000_000
    l1, l2 = rng.standard_normal((2, n))
    l3 = rng.binomial(1, 0.5, n).astype(float)
    t = study.TARGET_TIME["C"]
    risk = [
        float(
            np.mean(
                1.0
                - np.exp(
                    -laws.EVENT_SCALE
                    * np.exp(0.5 * l1 + 0.3 * l2 - 0.4 * a + 0.3 * l3)
                    * t**laws.SHAPE
                )
            )
        )
        for a in (0.0, 1.0)
    ]
    assert study.primary_truth() == pytest.approx(risk[1] - risk[0], abs=5e-4)
    frame, truth = study.draw_from_seed("C", 50, 7)
    assert len(frame) == 50 and truth == {study.PRIMARY_ESTIMAND: study.primary_truth()}


def test_a_smoke_never_draws_a_declared_key() -> None:
    smoke = properties.payloads(3)
    assert {key[3] for key in smoke} == {study.SMOKE_STREAM}
    assert len(smoke) == 3 * len(study.CELLS)
    assert {key[3] for key in properties.payloads()} == set(study.STREAMS.values())


def test_the_sharded_run_holds_every_checkpoint_once() -> None:
    """The declared run's shards (:mod:`tests.canonical.sharded_run`) hold every property key
    once, and the last shard also holds the primary phase."""
    from tests.canonical.survival_calibration_continuous.regenerate import RUN

    every = RUN.checkpoint_files(study.PRIMARY_REPLICATES, None)
    assert len(every) == len(set(every)) == 24_500 + study.PRIMARY_REPLICATES
    for total in (2, 4):
        shards = [
            RUN.checkpoint_files(study.PRIMARY_REPLICATES, (i, total)) for i in range(1, total + 1)
        ]
        joined = [path for shard in shards for path in shard]
        assert sorted(joined) == sorted(every)
        primary = [p for p in shards[-1] if p.parts[1] == "primary"]
        assert len(primary) == study.PRIMARY_REPLICATES
        assert all(p.parts[1] == "properties" for shard in shards[:-1] for p in shard)


# ---- the module list ---------------------------------------------------------------------------


def test_the_module_list_holds_every_study_specific_import() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))
    assert len(set(study.STUDY.modules)) == len(study.STUDY.modules)


# ---- the failure accounting's rules ------------------------------------------------------------


def _rule_rows(rejections: dict[str, tuple[int, int, int]]) -> tuple[pd.DataFrame, pf.Context]:
    """A summary of the given ``cell__reading: (survivors, rejections, lost)`` and its context."""
    summary = pd.DataFrame(
        [
            {
                "property": properties.FAMILY,
                "cell": cell,
                "role": "positive",
                "replicates": survivors,
                "failed_replicates": lost,
                "rejection_rate": hits / survivors,
            }
            for cell, (survivors, hits, lost) in rejections.items()
        ]
    )
    return summary, pf.Context(study.STUDY, pd.DataFrame(), summary)


def test_the_module_declares_its_rules() -> None:
    """The module writes ``passed`` itself, so it must declare the accounting's rules.

    Without them a lost fit has no rule, and the accounting reads the whole family's
    ``property_passed`` false (the declared run's first merge did this to all 39 rows).
    """
    assert pf.undeclared_verdict_writers(properties) == []
    rule = pf.rule_for(properties.FAMILY, properties)
    assert rule is not None and rule in properties.PROPERTY_RULES
    assert rule.group == "row"
    assert all(clause.accountable and clause.imputation == pf.SUPPORT for clause in rule.clauses)


def test_each_gated_reading_has_exactly_its_wilson_clause() -> None:
    """Every size and power reading is read by one clause and every other reading by none, and
    each clause's complete case is :func:`gate_verdicts`' verdict around its edge."""
    (rule,) = properties.PROPERTY_RULES
    for cell in study.CELLS.values():
        for reading in (*study.RUNS, "either"):
            role = study.READING if reading == "either" else cell.role(reading)
            r = cell.replicates
            low, high = study.wilson(np.arange(r + 1), r)
            floor = study.MUTATION_FLOOR if cell.mutation is not None else study.POWER_FLOOR
            # The edge: the first count at which the declared verdict changes.
            changes = high > study.SIZE_CEILING if role == study.SIZE else low >= floor
            k = int(np.argmax(changes))
            summary, ctx = _rule_rows({f"{cell.name}__{reading}": (r, k, 0)})
            row = summary.iloc[0]
            applying = [clause for clause in rule.clauses if clause.applies(ctx, row)]
            if role not in (study.SIZE, study.POWER):
                assert applying == []
                continue
            assert 0 < k < r
            assert len(applying) == 1
            for hits in range(max(0, k - 3), min(r, k + 3) + 1):
                summary, ctx = _rule_rows({f"{cell.name}__{reading}": (r, hits, 0)})
                verdicts = study.gate_verdicts(
                    pd.DataFrame(
                        {
                            "group": cell.name,
                            "survival_p": [0.01 if i < hits else 0.5 for i in range(r)],
                            "censoring_p": [0.01 if i < hits else 0.5 for i in range(r)],
                            "either_rejects": [i < hits for i in range(r)],
                        }
                    )
                ).set_index("reading")
                expected = verdicts.loc[reading, "verdict"] in ("pass", "reading")
                assert applying[0].read(ctx, summary.iloc[0]).passed is expected


def test_the_candidates_are_the_complete_case_at_no_loss_and_fill_every_split() -> None:
    (rule,) = properties.PROPERTY_RULES
    power = rule.clause("power: Wilson lower at least its floor")
    assert power.candidates is not None
    summary, ctx = _rule_rows({"D4__survival": (964, 907, 0)})
    (only,) = power.candidates(ctx, summary.iloc[0])
    assert only[1] == power.read(ctx, summary.iloc[0])
    summary, ctx = _rule_rows({"D4__survival": (964, 907, 36)})
    candidates = power.candidates(ctx, summary.iloc[0])
    assert [label for label, _ in candidates] == [f"j={j} rejected" for j in range(37)]
    worst = min(candidates, key=lambda item: item[1].slack)
    assert worst[0] == "j=0 rejected"
    assert worst[1].slack == pytest.approx(float(study.wilson(907, 1000)[0]) - study.POWER_FLOOR)


def test_the_summary_reads_the_rows_and_reproduces_the_gates() -> None:
    """``summarize_properties`` counts the rows' ``rejected``: on the committed rows it gives
    ``gates.csv``'s verdict on every reading, and a flipped ``rejected`` moves it while the
    per-fit record stays put, as the property differential's perturbations do."""
    from tests.canonical import property_differential as differential

    rows = differential.subject_rows(study.STUDY.slug)
    gates = study.gate_verdicts(properties.fit_records(rows))
    expected = {
        f"{gate.cell}__{gate.reading}": gate.verdict in ("pass", "reading")
        for gate in gates.itertuples(index=False)
    }
    summary = properties.summarize_properties(rows)
    assert dict(zip(summary["cell"], summary["passed"].astype(bool), strict=True)) == expected
    # Mutation control: every F1 survival fit rejects in the rows, not in the record.
    flipped = rows.copy()
    flipped.loc[flipped["cell"] == "F1__survival", "rejected"] = 1
    moved = properties.summarize_properties(flipped).set_index("cell")["passed"]
    assert not bool(moved["F1__survival"])
    assert study.gate_verdicts(properties.fit_records(flipped)).equals(gates)
