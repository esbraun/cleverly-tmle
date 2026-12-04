"""The declared design of the X130 Part C study (``learner-assessment-longitudinal``), before any
run.

The design is declared before the pilot reads results (X130 plan-C rev C4, section 5). This
module pins its counts, seeds, truths and budget, checks each rule of
:mod:`tests.studies._learner_assessment_longitudinal_rules` on synthetic numbers with a witness
that it can fail, recomputes the family table, asserts that each "Printed:" item of plan 5.3 has
a printed column the declared run writes (m11), and checks the driver: the declared run's wait
for the pilot, the shards, a resume from checkpoints and the pilot merge's refusals.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from cleverly.validation import _density_checks as dc
from tests.studies import _learner_assessment_longitudinal_cells as cells
from tests.studies import _learner_assessment_longitudinal_laws as laws
from tests.studies import _learner_assessment_longitudinal_rules as rules
from tests.studies import _learner_assessment_longitudinal_witnesses as witnesses
from tests.studies import learner_assessment_longitudinal as study
from tests.studies import learner_assessment_longitudinal_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.properties import REPLICATE_COLUMNS

pytestmark = pytest.mark.xdist_group("learner_assessment_longitudinal_design")

#: The SD of P-ok-IPSI's estimate at ``n = 1000``, measured on 60 smoke-stream draws
#: (``seed_of("smoke", "ipsi_sd", i)``, ``i < 60``); the IPSI truth's Monte Carlo SE is held
#: below 0.01 of it (plan 5.1).
IPSI_ESTIMATE_SD = 0.0189


# ---- counts, budget and seeds -------------------------------------------------------------------


def test_the_counts_are_the_plans() -> None:
    declared = study.DECLARED_COUNTS
    for pipeline in ("P-ok", "P-gSL", "P-gdrop"):
        assert declared[("history", pipeline)] == 200
    assert declared[("history_oracle", study.ORACLE)] == 1_000
    assert declared[("slope", "P-ok-SDR")] == rules.CAP_SETS == 4_000
    for pipeline in ("P-ok-SL", "P-ok-SDR-SL", "P-overfit", "P-overfit-last"):
        assert declared[("slope", pipeline)] == 200
    for key in (
        ("density", "P-dok"),
        ("density", "P-ddrop"),
        ("balance", "P-rok"),
        ("balance", "P-rdrop"),
    ):
        assert declared[key] == 200
    assert declared[("coverage_oracle", study.ORACLE)] == 1_000
    assert declared[("balance_oracle", study.ORACLE)] == 4_000
    assert declared[("ladder", "P-ok-SL")] == declared[("ladder", "P-ins")] == 200
    assert declared[("ladder", "P-ok-SDR")] == 100
    assert declared[("ladder", "P-ok")] == 200
    assert declared[("drift", "P-ok")] == declared[("drift", "P-slow")] == 200
    assert study.PRIMARY_REPLICATES == 1_000 and study.STUDY.replicates == 1_000
    assert set(study.DIRECT.values()) == {2_000}
    assert ("P-slow", 4_000) in study.DIRECT
    assert {name for name, n in study.DIRECT if n == study.N} == set(laws.PIPELINES)
    assert cells.LADDER == (0.7,) and cells.LADDER_REFITS == 120 and cells.SE_SCALE == 0.8
    assert study.N == 1_000


def test_the_witnesses_run_at_the_plans_counts() -> None:
    """Plan-C section 4's seed counts, each on the declared run only, one seed per task."""
    expected = {
        "T4c": 200,
        **{f"T5a {case}": 2_000 for case in witnesses.T5A_CASES},
        **{f"T5c {basis}": 60 for basis in witnesses.T5C_BASES},
        "T5e": 100,
        "T5g": 60,
        **{f"T5i {basis}": 200 for basis in witnesses.T5I_BASES},
    }
    assert {name: w.count for name, w in witnesses.WITNESSES.items()} == expected
    declared = study.DECLARED_COUNTS
    assert {p: c for (k, p), c in declared.items() if k == "witness"} == expected
    assert not any(kind == "witness" for kind, _ in study.PILOT_COUNTS)
    seeds = {
        study.data_seed(study.DECLARED, "witness", name, i) for name in expected for i in range(3)
    }
    assert len(seeds) == 3 * len(expected)
    assert study.data_seed(study.DECLARED, "witness", "T4c", 0) == study.seed_of(
        "witness", "data", "witness", "T4c", 0
    )


def test_each_witness_criterion_fails_on_its_defect() -> None:
    assert witnesses.binomial_range(2_000) == (76, 126)
    level = [{"rejected": i < 100} for i in range(2_000)]
    assert witnesses.t5a_met(level)
    assert not witnesses.t5a_met([{"rejected": i < 130} for i in range(2_000)])
    flagged = [{"flagged": i < 54} for i in range(60)]
    assert witnesses.t5c_met("default", flagged)
    assert not witnesses.t5c_met("default", [{"flagged": i < 53} for i in range(60)])
    assert not witnesses.t5c_met("own input", flagged)
    assert witnesses.t5e_met([{"fitted": 0.7, "oracle": 1.0}] * 100)
    assert not witnesses.t5e_met([{"fitted": 0.85, "oracle": 1.0}] * 100)
    good = {"window_flagged": False, "full_flagged": True, "window_line": True, "full_line": True}
    assert witnesses.t5g_met([good] * 60)
    assert not witnesses.t5g_met([{**good, "full_line": False}] + [good] * 59)
    agree = {"agree": True, "ran_to_m": True, "reported": True}
    assert witnesses.t5i_met([agree] * 200)
    assert not witnesses.t5i_met([{**agree, "agree": False}] + [agree] * 199)
    spread = [{"slope": 1.0 + 0.01 * (-1) ** i, "se": 0.021} for i in range(200)]
    assert witnesses.t4c_met(spread)
    assert not witnesses.t4c_met([{**row, "se": 0.019} for row in spread])
    found = witnesses.witness_verdicts({"T5e": [{"fitted": 0.7, "oracle": 1.0}] * 100})
    assert found["T5e"]["met"] is True and found["T4c"]["met"] is None


def test_the_pilot_counts_are_the_plans() -> None:
    pilot = study.PILOT_COUNTS
    oracle = {k: v for k, v in pilot.items() if k[1] == study.ORACLE}
    assert set(oracle.values()) == {400}
    assert pilot[("slope", "P-ok-SDR-SL")] == rules.PILOT_SDR_SL_SETS == 400
    rest = {k: v for k, v in pilot.items() if k[1] != study.ORACLE}
    del rest[("slope", "P-ok-SDR-SL")]
    assert set(rest.values()) == {40}
    assert set(study.PILOT_DIRECT.values()) == {400}
    assert {name for name, _ in study.PILOT_DIRECT} == {
        "P-ok",
        "P-ok-SL",
        "P-gSL",
        "P-gdrop",
        "P-ok-IPSI",
    }


def test_g4s_moves_to_4000_only_on_the_switch() -> None:
    switched = study.PilotRecord(None, None, "P-ok-SDR-SL", (2, 40), 0.995, {})
    stay = study.PilotRecord(None, None, "P-ok-SDR", None, 0.995, {})
    assert study.declared_counts(switched)[("slope", "P-ok-SDR-SL")] == 4_000
    assert study.declared_counts(stay)[("slope", "P-ok-SDR-SL")] == 200
    assert study.declared_counts(switched)[("slope", "P-ok-SDR")] == 4_000


def test_the_declared_run_waits_for_the_pilot(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.canonical.learner_assessment_longitudinal import regenerate

    monkeypatch.setattr(study, "PILOT_RECORD", None)
    for call in (
        lambda: properties.generate_property_artifacts(n_jobs=1),
        lambda: properties.generate_shard_rows((1, 4), n_jobs=1),
        lambda: study.draw_and_fit(replicates=study.PRIMARY_REPLICATES, n=study.N, n_jobs=1),
        lambda: regenerate.main(["--output", "/tmp/never"]),
        lambda: regenerate.main(["--shard", "1/4", "--output", "/tmp/never"]),
    ):
        with pytest.raises(SystemExit, match="follows the pilot"):
            call()
    # Mutation: with a record the gate opens.
    monkeypatch.setattr(study, "PILOT_RECORD", RECORD)
    assert study.require_pilot_record() is RECORD


def test_the_budget_is_the_plans() -> None:
    """Plan 5.5: about 51 CPU-h, plus or minus half; the pilot about 8."""
    declared = study.budget(study.DECLARED)
    assert 51 * 0.5 <= declared["total"] <= 51 * 1.5
    assert 8 * 0.5 <= study.budget(study.PILOT)["total"] <= 8 * 1.5
    assert 20 <= declared["ladder"] <= 35
    hours = [
        sum(study.key_seconds(key[0], key[1]) for key in properties.shard_payloads((k, 4))) / 3600
        for k in range(1, 5)
    ]
    assert max(hours) - min(hours) < 0.5
    measured = study.budget(study.PILOT, measured={("ladder", "P-ok-SL"): 0.0})
    assert measured["total"] < study.budget(study.PILOT)["total"]


def test_the_shards_cover_every_key_once() -> None:
    keys = properties.payloads(study.DECLARED)
    parts = [properties.shard_payloads((k, 3)) for k in range(1, 4)]
    merged = [key for part in parts for key in part]
    assert sorted(merged) == sorted(keys) and len(set(merged)) == len(merged)
    files = properties.shard_checkpoints(None)
    assert len(set(files)) == len(files) == len(keys)
    smoke = properties.payloads(study.DECLARED, budget=2)
    assert {key[4] for key in smoke} == {study.SMOKE} and max(key[3] for key in smoke) == 2
    with pytest.raises(ValueError, match="is not one of"):
        properties.shard_payloads((4, 3))


def test_every_key_writes_its_declared_cells() -> None:
    keys = properties.payloads(study.DECLARED)
    written: dict[str, set[str]] = {}
    for key in keys:
        for name in properties._cells_of(key):
            family, cell = name.split("/", 1)
            written.setdefault(family, set()).add(cell)
    assert written == {family: set(cells) for family, cells in study.PROPERTY_CELLS.items()}
    assert set(study.PROPERTY_CELLS) == set(study.FAMILIES.values())


def test_seeds_are_off_the_probes_and_distinct() -> None:
    pilot = properties.pilot_payloads()
    seeds = {study.data_seed(key[4], key[0], key[1], key[2]) for key in pilot}
    assert min(seeds) >= study.PROBE_SEED_FLOOR
    declared = [study.data_seed(study.DECLARED, *key, 0) for key in study.DECLARED_COUNTS]
    assert not seeds & set(declared)
    assert study.seed_of("t4e", 0) == study.seed_of("t4e", 0) != study.seed_of("t4e", 1)
    smoke = study.data_seed(study.SMOKE, "history", "P-ok", 0)
    assert smoke not in seeds | set(declared)
    with pytest.raises(ValueError, match="unknown stream"):
        study.seed_of("other", 1)
    # A pipeline's data sets are shared across its cells (C2 reads the ladder's P-ok-SL).
    assert study.data_seed(study.DECLARED, "slope", "P-ok-SL", 3) == study.data_seed(
        study.DECLARED, "ladder", "P-ok-SL", 3
    )
    assert study.tool_seed(study.DECLARED, "slope", "P-ok-SL", 3) != study.tool_seed(
        study.DECLARED, "ladder", "P-ok-SL", 3
    )
    # K3's companion and the direct simulations keep their own streams.
    assert study.data_seed(study.DECLARED, "k3", "P-overfit", 0) == study.seed_of(
        "k3", "data", "k3", "P-overfit", 0
    )
    assert study.draw_seed(study.DECLARED, "P-ok@1000", 7) == study.seed_of(
        "direct", "draw", "P-ok@1000", 7
    )


# ---- truths and laws ----------------------------------------------------------------------------


def test_the_static_truths_are_exact() -> None:
    assert laws.lc_static_truth(1) == pytest.approx(2.18, abs=1e-12)
    assert laws.lc_static_truth(0) == pytest.approx(0.20, abs=1e-12)
    assert laws.lm_truth() == pytest.approx(1.54, abs=1e-12)
    rng = np.random.default_rng(1)
    paths = laws._lc_paths(400_000, rng, lambda p: np.ones_like(p))
    assert paths["Y"].mean() == pytest.approx(2.18, abs=4 * paths["Y"].std() / 632)


def test_the_ipsi_truth_is_declared_with_a_small_enough_monte_carlo_se() -> None:
    truth = laws.ipsi_truth(study.seed_of("ipsi_truth", "truth"))
    assert truth["contrast_se"] < 0.01 * IPSI_ESTIMATE_SD
    assert truth["contrast"] == pytest.approx(truth["tilted"] - truth["natural"], abs=1e-9)
    assert 0.25 < truth["contrast"] < 0.40


def test_lm_stays_inside_its_q_bounds() -> None:
    frame = laws.draw_lm(1_000_000, study.seed_of("smoke", "q_bounds"))
    y = frame["Y"].to_numpy()
    tail = 2 * stats.norm.sf((laws.LM_Q_BOUNDS[1] - abs(y.mean())) / y.std())
    assert np.abs(y).max() < laws.LM_Q_BOUNDS[1] and tail < 1e-6


def test_the_reduced_treatment_design_drops_l_t_and_leaves_node_one() -> None:
    assert laws.dropped_index(3) is None
    assert laws.dropped_index(5) == 3 and laws.dropped_index(7) == 4
    x = np.arange(15.0).reshape(3, 5)
    assert laws.DropCurrentCovariate().transform(x).shape == (3, 4)
    node1 = np.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(laws.DropCurrentCovariate().transform(node1), node1)


def test_the_lm_reduction_finds_l2_by_its_design() -> None:
    node1 = np.column_stack([np.ones(4), np.zeros(4), np.arange(4.0), np.eye(4)])
    node2 = np.column_stack(
        [
            np.ones(4),
            np.zeros(4),
            [0.3, -1.2, 0.7, 2.2],
            [0.1, 0.5, -0.4, 1.3],
            np.arange(4.0),
            np.eye(4),
        ]
    )
    assert laws.l2_index(node1, "hazard") is None
    assert laws.l2_index(node2, "hazard") == 2
    assert laws.l2_index(np.zeros((2, 6)), "ratio") == 4
    assert laws.l2_index(np.zeros((2, 4)), "ratio") is None


# ---- rules with failing witnesses ---------------------------------------------------------------


def test_the_level_rules_and_their_witnesses() -> None:
    assert (
        int(stats.binom.ppf(0.005, 1000, 0.05)),
        int(stats.binom.ppf(0.995, 1000, 0.05)),
    ) == rules.NODE_RANGE
    assert rules.node_level(33) and rules.node_level(69)
    assert not rules.node_level(32) and not rules.node_level(70)
    assert rules.family_cap(243) and not rules.family_cap(244)
    assert rules.exceeds_cap(244) and not rules.exceeds_cap(243)
    assert rules.pilot_node_range() == rules.PILOT_NODE_RANGE == (7, 36)


def test_the_cap_probabilities_are_the_plans() -> None:
    assert rules.cap_probability(0.05) == pytest.approx(0.9989, abs=5e-4)
    assert rules.cap_probability(0.055) == pytest.approx(0.947, abs=2e-3)
    assert rules.cap_power(0.06) == pytest.approx(0.40, abs=0.01)
    assert rules.cap_power(0.065) == pytest.approx(0.86, abs=0.01)
    assert rules.cap_power(0.07) == pytest.approx(0.99, abs=0.01)


def test_the_separation_rule_and_its_witness() -> None:
    assert rules.separation(10, 200, 172, 200)
    assert not rules.separation(10, 200, 171, 200)
    assert not rules.separation(165, 200, 180, 200)
    assert rules.ladder_separation(10, 200, 60, 200)
    assert not rules.ladder_separation(30, 200, 40, 200)


def test_the_adaptive_caps() -> None:
    cap = rules.adaptive_cap(8)
    assert cap is not None and 70 <= cap <= 85
    assert rules.adaptive_cap_probability(cap, 8) >= 0.995
    assert rules.adaptive_cap_probability(cap - 1, 8) < 0.995
    assert rules.adaptive_cap(20) is None


def test_the_g4s_switch_and_g10_gating() -> None:
    assert rules.g4s_pipeline(0, 1) == "P-ok-SDR-SL"
    assert rules.g4s_pipeline(0, 0) == "P-ok-SDR"
    assert rules.g4s_pipeline(1, 3) == "P-ok-SDR"


def test_a_switch_that_would_sink_the_family_is_declined() -> None:
    """Impl review C1, I-m1: the switched G4s's pass probability at 4,000 from 400 pilot sets,
    and the declared response when the family would fall below 0.95."""
    # At 40 sets one flag already gives 0.83 (the review's figure); at 400 the posterior is
    # tight enough that a rate well under 5% passes and the nominal rate itself does not.
    assert rules.switched_g4s_probability(1, 40) == pytest.approx(0.827, abs=2e-3)
    assert rules.switched_g4s_probability(12) > 0.99
    assert rules.switched_g4s_probability(20) == pytest.approx(0.807, abs=2e-3)
    assert rules.switched_g4s_probability(25) < 0.5
    taken, why = rules.g4s_decision(0, 1, 12, 0.97)
    assert taken == "P-ok-SDR-SL" and why.startswith("switched")
    declined, why = rules.g4s_decision(0, 1, 25, 0.97)
    assert declined == "P-ok-SDR" and why.startswith("switch declined")
    assert rules.g4s_decision(0, 0, 25, 0.97)[0] == "P-ok-SDR"
    # Mutation: with the floor ignored (others = 1 and a near-certain pass) it switches.
    assert rules.g4s_decision(0, 1, 5, 1.0)[0] == "P-ok-SDR-SL"
    assert rules.g10_gated(0.99) and not rules.g10_gated(0.989)


def test_the_pilot_stop_rules() -> None:
    fine = {
        "P-gdrop": 40,
        "P-overfit": 35,
        "P-ddrop": 33,
        "P-rdrop": 32,
        "oracle-history": 20,
        "oracle-coverage": 7,
    }
    assert rules.pilot_stops(fine) == []
    for key, value in (
        ("P-gdrop", 31),
        ("P-overfit", 0),
        ("oracle-history", 37),
        ("oracle-coverage", 6),
    ):
        assert len(rules.pilot_stops({**fine, key: value})) == 1


def test_the_family_product_is_the_plans() -> None:
    nominal = rules.family_probabilities()
    assert rules.family_product(nominal) == pytest.approx(0.964, abs=2e-3)
    printed = rules.family_probabilities(g10=0.98)
    assert "G10" not in printed
    assert rules.family_product(printed) == pytest.approx(0.974, abs=2e-3)
    pilot = {"G2": ((40, 40), (3, 40))}
    assert rules.family_probabilities(pilot)["G2"] > 0.99


def test_the_family_table_reads_the_detection_floor() -> None:
    """Pilot review C, P2: a detection gate enters with its 172-of-200 floor."""
    record = study.PILOT_RECORD
    assert record is not None
    found = rules.family_probabilities(record.separations, g10=record.g10)
    for rule in ("G2", "G5", "G7", "G9"):
        assert found[rule] == pytest.approx(0.9992, abs=2e-4), rule
    assert rules.family_product(found) == pytest.approx(0.968, abs=1e-3)
    # Mutation: without the floor the same pilot counts read about 1 (the pilot's 0.9715).
    loose = rules.jeffreys_pass_probability(*record.separations["G7"])
    assert loose > 0.999999 > found["G7"]
    # The floor binds: a failing rate near 0.86 passes the intervals but not the floor.
    assert rules.detection_pass_probability((34, 40), (0, 40)) < 0.6
    assert rules.jeffreys_pass_probability((34, 40), (0, 40)) > 0.99


def test_the_pilot_record_is_the_committed_pilots() -> None:
    """PILOT_RECORD is the record the committed pilot gives, and its counts are the CSV's."""
    folder = study.PILOT_DIRECTORY
    verdicts = json.loads((folder / "pilot-verdicts.json").read_text())
    assert repr(study.PILOT_RECORD) == verdicts["record"]
    assert verdicts["stops"] == [] and verdicts["lost_keys"] == 0
    rows = pd.read_csv(folder / "pilot-replicates.csv")
    counts = properties.counts(rows)
    for name, value in verdicts["counts"].items():
        assert list(counts[name]) == list(value), name
    stamp = json.loads((folder / "pilot.json").read_text())
    assert stamp["complete"] and stamp["head"].startswith("712deb24")
    assert len(rows.drop_duplicates(["property", "cell", "replicate"])) == len(rows)
    # The record's figures follow from the counts by the declared rules.
    record = study.PILOT_RECORD
    assert record is not None
    assert record.c3 == rules.adaptive_cap(*counts["history P-gSL"])
    assert record.c4 == rules.adaptive_cap(*counts["slope P-ok-SL"])
    assert record.separations["G7"] == (counts["density P-ddrop"], counts["density P-dok"])


def test_the_family_rate_is_exact() -> None:
    draws = dc.family_draws(6)
    assert draws + 1 == 2400
    assert rules.family_rate(6, draws) == pytest.approx(1 - (1 - 20 / 2400) ** 6)


def test_k3_reads_the_recalibration_as_a_scale() -> None:
    row = {
        "calibration": {
            "slopes": {"regression step[t=1]": 0.6},
            "ses": {"regression step[t=1]": 0.05},
            "critical": 2.5,
        }
    }
    assert cells.k3_flagged(row, {"b": {"regression step[t=1]": 1.0}})
    assert not cells.k3_flagged(row, {"b": {"regression step[t=1]": 0.6}})


# ---- verdicts and printed columns on synthetic rows ---------------------------------------------


def _calibration(regression: bool, mechanism: bool = False) -> dict[str, Any]:
    return {
        "slopes": {
            "regression step[regimen=always, t=1]": 0.5 if regression else 1.0,
            "treatment[t=1]": 1.0,
        },
        "ses": {"regression step[regimen=always, t=1]": 0.05, "treatment[t=1]": 0.05},
        "critical": 2.5,
        "regression_flagged": regression,
        "mechanism_flagged": mechanism,
    }


def _history(flagged: bool) -> dict[str, Any]:
    return {
        "status": "ran",
        "flagged": flagged,
        "adjusted": {"treatment[t=2]": 0.01},
        "ratio": {"treatment[t=2]": 1.0},
        "draws": {"treatment[t=2]": 2399.0},
    }


@pytest.fixture(autouse=True)
def _ipsi(monkeypatch: pytest.MonkeyPatch) -> None:
    """The IPSI truth's 10^7-path Monte Carlo is the truth test's; the row tests read a stand-in."""
    stand_in = {"contrast": 0.32, "tilted": 1.0, "natural": 0.68, "contrast_se": 1e-5}
    monkeypatch.setattr(properties, "ipsi_truth", lambda: stand_in)


Samples = dict[tuple[str, str], list[dict[str, Any]]]


def _synthetic(rates: dict[str, float] | None = None, total: int = 200) -> Samples:
    """Readings at the plan's rates: each failing pipeline flagged, each valid one rarely."""
    rate = {"valid": 0.02, "failing": 0.95, **(rates or {})}
    rng = np.random.default_rng(0)

    def flags(which: str, size: int = total) -> np.ndarray:
        return rng.random(size) < rate[which]

    samples: Samples = {key: [] for key in study.counts_of(study.DECLARED)}

    def ok(key: Any, index: int, **row: Any) -> None:
        samples[key].append({"index": index, "key_seconds": 1.0, **row})

    for p, which in (("P-ok", "valid"), ("P-gSL", "valid"), ("P-gdrop", "failing")):
        for i, f in enumerate(flags(which)):
            extra = {"K1": _history(False), "K2": _history(False)} if p == "P-gdrop" else {}
            ok(
                ("history", p),
                i,
                psi=2.18,
                se=0.1,
                history=_history(bool(f)),
                calibration=_calibration(False, bool(f)),
                pit_alternative={"treatment[t=2]": 0.5},
                **extra,
            )
    for i, f in enumerate(rng.random(1000) < 0.05):
        ok(
            ("history_oracle", study.ORACLE),
            i,
            pvalues={},
            ratio={"treatment[t=2]": 1.0},
            node_rejected=bool(f),
            family_rejected=False,
            draws=2399,
        )
    k3 = {"b": {"regression step[regimen=always, t=1]": 0.5}}
    for p, which in (
        ("P-ok-SL", "valid"),
        ("P-ok-SDR-SL", "valid"),
        ("P-overfit", "failing"),
        ("P-overfit-last", "failing"),
    ):
        for i, f in enumerate(flags(which)):
            extra = {"k3": k3} if p == "P-overfit" else {}
            ok(("slope", p), i, psi=2.18, se=0.1, calibration=_calibration(bool(f)), **extra)
    for i, f in enumerate(rng.random(4000) < 0.03):
        ok(("slope", "P-ok-SDR"), i, psi=2.18, se=0.1, calibration=_calibration(bool(f)))
    for p, which in (("P-dok", "valid"), ("P-ddrop", "failing")):
        for i, f in enumerate(flags(which)):
            ok(
                ("density", p),
                i,
                psi=1.54,
                se=0.1,
                flagged=bool(f),
                values={},
                balance_flagged=False,
                balance_values={"tail_index[shift t=1]": 4.0},
                detail=["local tests: none"],
                K4=False,
            )
    for p, which in (("P-rok", "valid"), ("P-rdrop", "failing")):
        for i, f in enumerate(flags(which)):
            ok(
                ("balance", p),
                i,
                psi=1.54,
                se=0.1,
                flagged=bool(f),
                values={"tail_index[shift t=1]": 3.0},
                K5=False,
            )
    for i, f in enumerate(rng.random(1000) < 0.05):
        ok(("coverage_oracle", study.ORACLE), i, node_rejected=bool(f), family_rejected=False)
    for i, f in enumerate(rng.random(4000) < 0.05):
        ok(("balance_oracle", study.ORACLE), i, flagged=bool(f), right_at_a_flagged=True)
    for p, which in (
        ("P-ok-SL", "valid"),
        ("P-ins", "failing"),
        ("P-ok-SDR", "valid"),
        ("P-ok", "valid"),
    ):
        for i, f in enumerate(flags(which)):
            rho = 1.5 if f else 1.0
            ok(
                ("ladder", p),
                i,
                psi=2.18,
                se=0.1,
                rho=rho,
                scaled_rho=rho / 0.8,
                rung={"rho": rho, "pvalue": 1e-4 if f else 0.5},
            )
    for p in ("P-ok", "P-slow"):
        for i in range(total):
            ok(
                ("drift", p),
                i,
                flagged=False,
                values={"delta_0.5": 0.01, "delta_0.25": 0.02, "padded_share_fits": 0.0},
                detail=[
                    "RMS change of out-of-fold predictions at f = 0.5: log g[t=1] 0.1, "
                    "log cumulative weight[always] 0.3."
                ],
            )
    for key in samples:
        if key[0] == "direct":
            for i in range(5):
                ok(key, i, psi=2.1 + 0.01 * i, se=0.1)
    return samples


def _rows(samples: Samples) -> Any:
    """The property rows the loop writes for ``samples``."""
    rows = [
        row
        for (kind, pipeline), found in samples.items()
        for reading in found
        for row in properties.key_rows(kind, pipeline, reading["index"], len(found), reading)
    ]
    return pd.DataFrame(rows, columns=list(REPLICATE_COLUMNS))


RECORD = study.PilotRecord(
    c3=20, c4=20, g4s_pipeline="P-ok-SDR", g4s_pilot=None, g10=0.995, separations={}
)


def test_every_rule_holds_at_the_plans_rates() -> None:
    shown = properties.verdicts(_rows(_synthetic()), RECORD)
    assert set(shown) == {*properties.RULE_COUNTS}
    failed = {name for name, verdict in shown.items() if verdict["passed"] is not True}
    assert not failed


@pytest.mark.parametrize(
    ("rates", "rule"),
    [({"failing": 0.5}, "G2"), ({"valid": 0.4}, "G3a")],
)
def test_each_rule_fails_on_its_defect(rates: dict[str, float], rule: str) -> None:
    assert properties.verdicts(_rows(_synthetic(rates)), RECORD)[rule]["passed"] is False


def test_a_control_that_separates_fails() -> None:
    samples = _synthetic()
    for reading in samples[("history", "P-gdrop")]:
        reading["K1"] = _history(True)
    assert properties.verdicts(_rows(samples), RECORD)["K1"]["passed"] is False


def test_the_scaled_rule_fails_when_the_arithmetic_moves() -> None:
    samples = _synthetic()
    samples[("ladder", "P-ins")][0]["scaled_rho"] *= 1.01
    assert properties.verdicts(_rows(samples), RECORD)["G10'"]["passed"] is False


def test_k3_reads_the_companion_in_the_overfit_key() -> None:
    samples = _synthetic()
    rows = _rows(samples)
    assert properties.counts(rows)["K3"][1] == len(samples[("slope", "P-overfit")])
    # Mutation: a companion whose b matches no recalibration flags the rows K3 reads.
    for reading in samples[("slope", "P-overfit")]:
        reading["k3"] = {"b": {"regression step[regimen=always, t=1]": 1.0}}
    assert properties.verdicts(_rows(samples), RECORD)["K3"]["passed"] is False


def test_the_summary_writes_each_gated_verdict_on_its_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(study, "PILOT_RECORD", RECORD)
    summary = properties.summarize_properties(_rows(_synthetic({"failing": 0.5})))
    cell = summary.loc[summary["cell"] == "P-gdrop__history"]
    assert not cell["passed"].any() and set(cell["role"]) == {"positive"}
    assert summary.loc[summary["cell"] == "P-gdrop__K1", "passed"].all()
    # Without a record (a smoke) G3a and G10 gate nothing.
    monkeypatch.setattr(study, "PILOT_RECORD", None)
    assert properties.role_of(study.FAMILIES["history"], "P-gSL__history") != "positive"
    assert properties.role_of(study.FAMILIES["ladder"], "P-ins__upward") != "positive"


def test_every_printed_item_has_a_written_column() -> None:
    samples = _synthetic()
    printed = properties.printed(_rows(samples), samples, {"contrast": 0.32})
    assert set(properties.PRINTED.values()) == set(printed)
    for item, column in properties.PRINTED.items():
        assert printed[column] not in (None, {}, []), item
    frame = properties.printed_frame(_rows(samples), samples, RECORD)
    expected = {*properties.PRINTED.values(), "family", "pipelines", "rules", "ipsi_truth"}
    assert expected == set(frame["column"])
    assert all(json.loads(value) is not None for value in frame["value"])


def test_the_printed_items_are_the_plans() -> None:
    plan_items = {
        "C1": 7,
        "C2": 5,
        "C3": 4,
        "C4": 5,
        "C5": 5,
    }
    found: dict[str, int] = {}
    for item in properties.PRINTED:
        found[item.split(":")[0]] = found.get(item.split(":")[0], 0) + 1
    assert all(found[cell] == count for cell, count in plan_items.items())


def test_the_pilot_verdicts_read_the_rows() -> None:
    samples = {
        key: [reading for reading in found if reading["index"] < count]
        for key, found in _synthetic(total=400).items()
        for count in [study.counts_of(study.PILOT).get(key, 0)]
        if count
    }
    found = properties.pilot_verdicts(_rows(samples), samples)
    assert found["record"].g4s_pipeline in ("P-ok-SDR", "P-ok-SDR-SL")
    assert found["record"].separations["G2"][0][1] == 40
    assert set(found["seconds_per_key"]) == {f"{k} {p}" for k, p in samples}
    # Every synthetic key took one second, so the pilot costs one second per key.
    total = sum(study.counts_of(study.PILOT).values())
    assert found["pilot_cpu_hours"]["total"] == pytest.approx(total / 3600)


# ---- the committed truths ---------------------------------------------------------------------


def _committed_truth(family: str, cell: str) -> float:
    """The truth a committed row must carry: the law's own value on a direct simulation (LC's
    ``E[Y^always]``, LM's ``psi`` or the declared IPSI contrast), else 0, the value of a flag
    under its null."""
    if family != study.FAMILIES["direct"]:
        return 0.0
    pipeline = cell.split("__", 1)[0]
    spec = laws.PIPELINES[pipeline]
    if spec.law == "LM":
        return laws.LM_PSI
    if spec.method == "ipsi":
        # The module's autouse fixture stands in for ``properties.ipsi_truth``; read the law.
        return _declared_ipsi_contrast()
    return laws.LC_ALWAYS


@functools.cache
def _declared_ipsi_contrast() -> float:
    return float(laws.ipsi_truth(study.seed_of("ipsi_truth", "truth"))["contrast"])


def test_every_committed_property_truth_is_its_law_s_own() -> None:
    # The generic truth-binding test of ``test_method_evidence`` reads a law's ``truth()``
    # integral, and most of this study's rows read a tool's flag rather than an estimand, so
    # the binding is stated here, on every committed row.
    from tests.studies.evidence.manifest import read_rows

    rows = read_rows(study.STUDY.artifact("property-replicates.parquet"))
    for (family, cell), group in rows.groupby(["property", "cell"]):
        expected = _committed_truth(str(family), str(cell))
        assert np.allclose(group["truth"].to_numpy(dtype=float), expected, rtol=1e-12), (
            family,
            cell,
        )


def test_a_displaced_truth_is_found() -> None:
    # Deliberate mutation: each law's truth on another law's direct row must differ.
    direct = study.FAMILIES["direct"]
    truths = {
        _committed_truth(direct, cell)
        for cell in ("P-ok__n1000", "P-dok__n1000", "P-ok-IPSI__n1000")
    }
    assert len(truths) == 3
    assert _committed_truth(study.FAMILIES["history"], "P-ok__history") == 0.0


# ---- the controls the property differential cannot perturb --------------------------------------

#: The controls whose binding the property differential states as an ``unperturbed input``
#: (``tests/canonical/clause-binding-reasons.csv``): K1 and K2 read P-gdrop's fits on a basis
#: that cannot see the dropped covariate, so no perturbation of the committed rows moves them.
UNPERTURBED_CONTROLS = {
    "K1": (study.FAMILIES["history"], "P-gdrop__K1"),
    "K2": (study.FAMILIES["history"], "P-gdrop__K2"),
}


def control_witness_rows() -> list[pd.DataFrame]:
    """The rows that bind K1 and K2: the differential's rows of the study (its committed rows),
    then each control's cell flagged on every data set.

    ``clause-binding-reasons.csv`` names this function in each control's ``unperturbed input``
    reason. On the committed rows each control fails the detection rule, so it holds; with every
    data set flagged its count detects, and the control alone fails its cell.
    """
    from tests.canonical import property_differential as differential

    base = differential.subject_rows(study.STUDY.slug)
    frames = [base.copy()]
    for family, cell in UNPERTURBED_CONTROLS.values():
        flagged = base.copy()
        where = (flagged["property"] == family) & (flagged["cell"] == cell)
        flagged.loc[where, "rejected"] = 1
        flagged.loc[where, "covered"] = 0
        frames.append(flagged)
    return frames


@pytest.mark.parametrize("rule", sorted(UNPERTURBED_CONTROLS))
def test_each_unperturbed_control_is_bound_by_its_witness_rows(rule: str) -> None:
    """Each control passes on the committed rows and alone decides a failure on its flagged
    frame, and the rule agrees with the study on every frame."""
    from tests.studies.evidence import property_failures as pf

    family, cell = UNPERTURBED_CONTROLS[rule]
    clause = f"{rule} on {cell}"
    frames = control_witness_rows()
    with pf.reduced(study.STUDY) as cheap:
        assert pf.decides_both_ways(properties, cheap, frames, family, clause) == []
        # Mutation control: the passing frame alone binds nothing.
        alone = pf.decides_both_ways(properties, cheap, frames[:1], family, clause)
    assert any("not both" in problem for problem in alone), alone


# ---- the driver ---------------------------------------------------------------------------------


def test_a_resumed_loop_reuses_its_checkpoints(tmp_path: Path) -> None:
    keys = [("balance_oracle", study.ORACLE, i, 3, study.SMOKE) for i in range(3)]
    with replication.checkpoints(tmp_path), replication.recording(study.STUDY.implementation):
        first = properties.fit(keys, 1)
    files = sorted(tmp_path.rglob("*.pkl.gz"))
    assert len(files) == 3
    files[1].unlink()
    with replication.checkpoints(tmp_path), replication.recording(study.STUDY.implementation):
        again = properties.fit(keys, 1)
    assert len(sorted(tmp_path.rglob("*.pkl.gz"))) == 3
    rows, samples = properties.split(keys, again)
    assert rows.equals(properties.split(keys, first)[0])
    assert [reading["index"] for reading in samples[("balance_oracle", study.ORACLE)]] == [0, 1, 2]


def _stamp(directory: Path, **fields: Any) -> Path:
    from tests.canonical.learner_assessment_longitudinal import regenerate

    directory.mkdir(parents=True)
    record = {"key": "k", "complete": True, "shard": "?", "index": 1, "total": 2, **fields}
    (directory / regenerate.PILOT_FILE).write_text(json.dumps(record))
    return directory


def test_the_pilot_merge_refuses_a_gap_an_overlap_or_another_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.canonical import regenerate as driver
    from tests.canonical.learner_assessment_longitudinal import regenerate

    monkeypatch.setattr(driver, "digest", lambda key: "k")
    one = _stamp(tmp_path / "a", index=1)
    two = _stamp(tmp_path / "b", index=2)
    assert regenerate.pilot_merge_refusals([one, two], {}) == []
    assert "gap" in regenerate.pilot_merge_refusals([one], {})[0]
    twin = _stamp(tmp_path / "c", index=1)
    assert any("overlap" in r for r in regenerate.pilot_merge_refusals([one, twin, two], {}))
    other = _stamp(tmp_path / "d", index=2, key="other")
    assert any("another resume key" in r for r in regenerate.pilot_merge_refusals([one, other], {}))
    cut = _stamp(tmp_path / "e", index=2, complete=False)
    assert any("incomplete" in r for r in regenerate.pilot_merge_refusals([one, cut], {}))
    assert "no pilot.json" in regenerate.pilot_merge_refusals([tmp_path], {})[0]


def test_the_pilot_shards_cover_every_pilot_key_once() -> None:
    from tests.canonical.learner_assessment_longitudinal import regenerate

    keys = regenerate.pilot_keys(1.0, None)
    parts = [regenerate.pilot_keys(1.0, (k, 3)) for k in range(1, 4)]
    assert sorted(key for part in parts for key in part) == sorted(keys)
    assert {key[4] for key in keys} == {study.PILOT}
    assert {key[4] for key in regenerate.pilot_keys(0.01, None)} == {study.SMOKE}
