"""The declared design of X131 Part B's study (``survival-calibration-local``), before any run.

Checks the cells, counts, gates and seeds against plan-B rev 4, section 5 (plans repository);
recomputes from the law each Part B law's target time; recomputes the Wilson pass probabilities
and the family-wise number; holds the M2 wiring (it reads D1's fits with the rows of ``X``
permuted), the oracle seeding against the shipped path, and the failure accounting's rules; and
reads pilot P0's committed summary against the rule that fixes the interaction sizes, or holds
the run as pending while it is absent.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_continuous as part_a
from tests.studies import survival_calibration_local as study
from tests.studies import survival_calibration_local_pilot as pilot
from tests.studies import survival_calibration_local_properties as properties
from tests.studies.evidence import property_failures as pf

# ---- cells, counts and gates -------------------------------------------------------------------


def test_the_cells_are_the_plans() -> None:
    expected = {
        "F1": ("C", False, 3000, "size", "size", None, None),
        "F2": ("Cc", False, 3000, "size", "size", None, None),
        "F3": ("Ch", False, 3000, "size", "size", None, None),
        "O1": ("C", True, 3000, "size", "size", None, None),
        "O2": ("Cc", True, 3000, "size", "size", None, None),
        "O3": ("Ch", True, 3000, "size", "size", None, None),
        "D1": ("INT55", False, 1000, "power", "reading", None, None),
        "D2": ("INT55c", False, 1000, "power", "reading", None, None),
        "D3": ("CINT", False, 1000, "reading", "power", None, None),
        "D4": ("CINTc", False, 1000, "reading", "power", None, None),
        "D5": ("INT", False, 500, "reading", "reading", None, None),
        "D5c": ("INTc", False, 500, "reading", "reading", None, None),
        "D6": ("NPH", False, 1000, "reading", "reading", None, None),
        "D7": ("CW", False, 1000, "reading", "reading", None, None),
        "M1": ("C", True, 500, "power", "power", "same_half", None),
        "M2": ("INT55", False, 1000, "control", "none", "permute_x", "D1"),
        "L1": ("C", False, 500, "reading", "reading", None, None),
    }
    got = {
        name: (c.law, c.oracle, c.replicates, c.survival, c.censoring, c.mutation, c.source)
        for name, c in study.CELLS.items()
    }
    assert got == expected
    assert study.fits() == 16_500
    assert {name for name, c in study.CELLS.items() if c.n != study.N} == {"L1"}
    assert study.CELLS["L1"].n == 8_000
    assert study.CELLS["M2"].law == study.CELLS[study.M2_SOURCE].law


def test_the_null_of_each_run_follows_its_curves_model() -> None:
    nulls = {
        (name, run) for name, cell in study.CELLS.items() for run in cell.runs() if cell.null(run)
    }
    assert ("D1", "censoring") in nulls and ("D1", "survival") not in nulls
    assert ("D3", "survival") in nulls and ("D3", "censoring") not in nulls
    assert ("F2", "survival") in nulls and ("M1", "survival") not in nulls


def test_the_gates_read_the_wilson_limits() -> None:
    f1, d1, m1, m2 = (study.CELLS[name] for name in ("F1", "D1", "M1", "M2"))
    assert study.reading_verdict(f1, "survival", 186, 3000)["verdict"] == "pass"
    assert study.reading_verdict(f1, "survival", 200, 3000)["verdict"] == "red"
    assert study.reading_verdict(d1, "survival", 777, 1000)["verdict"] == "pass"
    assert study.reading_verdict(d1, "survival", 776, 1000)["verdict"] == "red"
    assert study.reading_verdict(m1, "survival", 470, 500)["verdict"] == "pass"
    assert study.reading_verdict(m2, "survival", 175, 1000)["verdict"] == "pass"
    assert study.reading_verdict(m2, "survival", 176, 1000)["verdict"] == "red"
    # A null D reading whose Wilson lower limit passes the ceiling is a defect suspect.
    assert study.reading_verdict(d1, "censoring", 120, 1000)["verdict"] == "defect suspect"
    assert study.reading_verdict(d1, "censoring", 60, 1000)["verdict"] == "reading"


def test_a_withheld_reading_counts_on_the_unfavourable_side() -> None:
    assert study.rejects(math.nan, study.SIZE) and study.rejects(math.nan, study.CONTROL)
    assert not study.rejects(math.nan, study.POWER)
    assert study.rejects(0.01, study.POWER) and not study.rejects(0.05, study.SIZE)
    # On a correctly specified run of a D cell a withheld test hides a defect, so it counts.
    assert study.rejects(math.nan, study.READING, null=True)
    assert not study.rejects(math.nan, study.READING, null=False)


@pytest.mark.parametrize(("rate", "probability"), [(0.05, 0.9999), (0.055, 0.9931), (0.06, 0.8965)])
def test_the_size_pass_probabilities_are_the_plans(rate: float, probability: float) -> None:
    assert study.size_pass_probability(3000, rate) == pytest.approx(probability, abs=6e-4)


def test_the_power_and_control_pass_probabilities_are_the_plans() -> None:
    assert study.power_pass_probability(1000, 0.85) > 0.9999
    assert study.power_pass_probability(1000, 0.80) == pytest.approx(0.9671, abs=6e-4)
    assert study.power_pass_probability(500, 0.95, study.MUTATION_FLOOR) == pytest.approx(
        0.9876, abs=6e-4
    )
    assert study.control_pass_probability(1000, 0.05) == pytest.approx(1.0, abs=1e-6)
    assert study.control_pass_probability(1000, 0.15) == pytest.approx(0.9868, abs=6e-4)


def test_the_family_wise_pass_probability_is_the_plans() -> None:
    assert len(study.gated_readings()) == 12 + 4 + 3
    assert study.family_pass_probability(0.05, 0.85, 0.95, 0.05) == pytest.approx(0.974, abs=1e-3)
    assert study.family_pass_probability(0.05, 0.85, 1.0, 0.05) == pytest.approx(0.999, abs=1e-3)


# ---- laws and target times ---------------------------------------------------------------------


@pytest.mark.parametrize("law", sorted(study.TARGET_TIME))
def test_the_target_time_is_the_laws(law: str) -> None:
    assert study.TARGET_TIME[law] == pytest.approx(laws.t80(study.law_of(law)), abs=2e-6)


def test_the_interaction_laws_carry_their_declared_sizes() -> None:
    for name, gamma in study.GAMMA.items():
        law = study.law_of(name)
        size = law.interaction if law.event == "int" else law.censoring_interaction
        assert size == gamma
    assert study.law_of("INT").interaction == laws.INTERACTION


# ---- seeds, streams and keys -------------------------------------------------------------------


def test_every_sample_seed_of_the_run_and_the_pilot_is_distinct() -> None:
    seeds = [
        study.sample_seed(study.STREAMS[cell.name], cell.name, index)
        for cell in study.drawing_cells()
        for index in range(cell.replicates)
    ]
    seeds += [
        part_a.sample_seed(pilot.PILOT_STREAM, pilot.group_name(law, gamma), index)
        for law in pilot.GATED
        for gamma in pilot.GAMMAS
        for index in range(pilot.KEYS)
    ]
    assert len(set(seeds)) == len(seeds)


def test_the_streams_are_named_and_distinct_from_part_a() -> None:
    streams = set(study.STREAMS.values())
    assert len(streams) == len(study.drawing_cells())
    assert not streams & set(part_a.STREAMS.values())
    assert study.SMOKE_STREAM not in streams and study.PILOT_STREAM not in streams
    assert study.SEED != part_a.SEED


def test_every_key_writes_declared_cells_and_every_cell_is_written() -> None:
    written = {
        cell.split("/", 1)[1] for key in properties.payloads() for cell in properties._cells_of(key)
    }
    assert written == set(study.PROPERTY_CELLS[study.FAMILY])
    assert f"{study.FAMILY}/M2__survival" in properties._cells_of(("D1", 0, 1000, "s"))


def test_the_shards_are_disjoint_and_cover_the_run() -> None:
    keys = properties.payloads()
    shards = [properties.shard_payloads((i, 2)) for i in (1, 2)]
    assert sorted(shards[0] + shards[1]) == sorted(keys)
    assert not set(shards[0]) & set(shards[1])


def test_a_smoke_never_draws_a_declared_key() -> None:
    assert {key[3] for key in properties.payloads(budget=2)} == {study.SMOKE_STREAM}


def test_one_oracle_key_records_every_field_and_reproduces() -> None:
    record = study.cell_record("O1", 0, study.SMOKE_STREAM)
    assert set(record) == set(study.RECORD_COLUMNS)
    again = study.cell_record("O1", 0, study.SMOKE_STREAM)
    for name in study.RECORD_COLUMNS:
        if name != "seconds":
            assert record[name] == again[name] or (
                isinstance(record[name], float) and math.isnan(record[name])
            )


def test_the_oracle_split_is_seeded_as_the_shipped_path_seeds_a_fit() -> None:
    from cleverly.survival import diagnostics

    class Result:
        class estimator:
            random_state = 1234

    for index, run in enumerate(study.RUNS):
        shipped, root = diagnostics._local_seed(Result, run, None)  # type: ignore[arg-type]
        split_seed, regressor = study._oracle_regressor(1234, index)
        assert root == 1234
        assert (
            shipped.spawn(2)[0].generate_state(2).tolist() == split_seed.generate_state(2).tolist()
        )
        assert (
            regressor.get_params()
            == diagnostics.default_regressor()
            .set_params(random_state=regressor.random_state)
            .get_params()
        )


def test_m2_reads_d1s_permuted_run() -> None:
    m2 = study.CELLS["M2"]
    record = {"permuted_p": 0.5, "survival_p": 0.001}
    assert study.reading_p(record, m2, "survival") == 0.5
    rows = pd.DataFrame(
        {
            "group": ["D1"] * 4,
            "survival_p": [0.001] * 4,
            "censoring_p": [0.5] * 4,
            "permuted_p": [0.5, 0.5, 0.01, math.nan],
            "either_rejects": [True] * 4,
        }
    )
    gates = study.gate_verdicts(rows).set_index("cell")
    assert gates.loc["M2", "rejections"] == 2  # one rejection and one withheld
    assert gates.loc["M2", "withheld"] == 1
    assert gates.loc["D1"].set_index("reading").loc["survival", "rejections"] == 4


def test_the_module_list_holds_every_study_specific_import() -> None:
    from tests.unit.test_study_provenance import _required_from

    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))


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
            role = study.READING if reading == "either" else cell.role(reading)
            summary = pd.DataFrame(
                [
                    {
                        "property": properties.FAMILY,
                        "cell": f"{cell.name}__{reading}",
                        "role": "positive",
                        "replicates": cell.replicates,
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


def test_p0_fixes_the_interaction_sizes_or_the_run_is_pending() -> None:
    if not study.P0_SUMMARY.exists():
        assert study.DECLARATION_PENDING
        return
    summary = json.loads(study.P0_SUMMARY.read_text(encoding="utf-8"))
    assert pilot.rule(summary) == summary["rule"]
    for law in pilot.GATED:
        decision = summary["rule"][law]
        assert "selected" in decision, (law, decision)
        assert study.GAMMA[law] == decision["selected"]
        group = summary["groups"][pilot.group_name(law, decision["selected"])]
        assert group["keys"] == pilot.KEYS and group["distinct_seeds"] == pilot.KEYS
    assert study.GAMMA["INT55"] == summary["int55"]["gamma"] == 0.55
    assert summary["int55"]["rejections"] == summary["int55"]["replicates"] == 91


def test_the_rule_selects_the_first_gamma_that_reaches_the_floor() -> None:
    def group(law: str, gamma: float, rate: float) -> dict[str, object]:
        run = pilot.GATED[law]
        return {"keys": pilot.KEYS, run: {"local": {"rate": rate}}}

    summary = {
        "groups": {
            pilot.group_name("INT55c", 0.55): group("INT55c", 0.55, 0.84),
            pilot.group_name("INT55c", 0.6): group("INT55c", 0.6, 0.86),
            pilot.group_name("CINT", 0.55): group("CINT", 0.55, 0.95),
            **{pilot.group_name("CINTc", g): group("CINTc", g, 0.5) for g in pilot.GAMMAS},
        }
    }
    verdict = pilot.rule(summary)
    assert verdict["INT55c"]["selected"] == 0.6
    assert verdict["CINT"]["selected"] == 0.55
    assert verdict["CINTc"]["redesign"] is True
    del summary["groups"][pilot.group_name("CINT", 0.55)]
    assert pilot.rule(summary)["CINT"] == {"run": "censoring", "tried": {}, "next": 0.55}


def test_the_target_times_track_the_declared_sizes() -> None:
    for name, gamma in study.GAMMA.items():
        assert study.TARGET_TIME[name] == pilot.target_time(name, gamma)


def test_the_estimator_is_part_as_fit_at_the_laws_target_time() -> None:
    est = study.estimator("CINTc", 7)
    reference = part_a.estimator("Cc", 7)
    assert est.n_folds == reference.n_folds == 10 and est.cross_fit
    assert est.random_state == 7
    assert np.allclose(est.horizons, [study.TARGET_TIME["CINTc"]])
