"""The declared design of the X130 Part C study (``learner-assessment-longitudinal``), before any
run.

The design is declared before the pilot reads results (X130 plan-C rev C4, section 5). This
module pins its counts, seeds, truths and budget, checks each rule of
:mod:`tests.studies._learner_assessment_longitudinal_rules` on synthetic numbers with a witness
that it can fail, recomputes the family table, asserts that each "Printed:" item of plan 5.3 has
a properties column the declared run writes (m11), and checks the runner's crash safety and its
refusal of a missing or duplicated key.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.validation import _density_checks as dc
from tests.studies import _learner_assessment_longitudinal_cells as cells
from tests.studies import _learner_assessment_longitudinal_laws as laws
from tests.studies import _learner_assessment_longitudinal_rules as rules
from tests.studies import _learner_assessment_longitudinal_witnesses as witnesses
from tests.studies import learner_assessment_longitudinal as study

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
    assert declared[("k3", "P-overfit")] == 200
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
    assert declared[("drift", "P-ok")] == declared[("drift", "P-slow")] == 200
    assert declared[("primary", "P-ok")] * study.CHUNK == 1_000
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


def test_the_declared_stage_waits_for_the_pilot(tmp_path: Path) -> None:
    assert study.PILOT_RECORD is None
    with pytest.raises(SystemExit, match="after the pilot"):
        study.run(tmp_path, study.DECLARED, 1)
    with pytest.raises(SystemExit, match="follow the pilot"):
        study.summarize(tmp_path)


def test_the_budget_is_the_plans() -> None:
    """Plan 5.5: about 51 CPU-h, plus or minus half; the pilot about 8."""
    declared = study.budget(study.DECLARED)
    assert 51 * 0.5 <= declared["total"] <= 51 * 1.5
    assert 8 * 0.5 <= study.budget(study.PILOT)["total"] <= 8 * 1.5
    assert 20 <= declared["ladder"] <= 35
    hours = [
        sum(study.task_seconds(t) for t in part) / 3600
        for part in study.shard_plan(study.DECLARED, 4)
    ]
    assert max(hours) - min(hours) < 0.5


def test_the_shards_cover_every_task_once() -> None:
    for stage in study.STAGES if study.PILOT_RECORD else (study.PILOT,):
        tasks = study.all_tasks(stage)
        parts = study.shard_plan(stage, 3)
        merged = sorted(task for part in parts for task in part)
        assert merged == sorted(tasks) and len(set(merged)) == len(merged)


def test_seeds_are_off_the_probes_and_distinct() -> None:
    seeds = {study.data_seed(*task) for task in study.all_tasks(study.PILOT)}
    assert min(seeds) >= study.PROBE_SEED_FLOOR
    declared = [study.data_seed(study.DECLARED, *key, 0) for key in study.DECLARED_COUNTS]
    assert not seeds & set(declared)
    assert study.seed_of("t4e", 0) == study.seed_of("t4e", 0) != study.seed_of("t4e", 1)
    assert study.seed_of("smoke", "data", "P-ok") not in seeds | set(declared)
    with pytest.raises(ValueError, match="unknown stream"):
        study.seed_of("other", 1)
    # A pipeline's data sets are shared across its cells (C2 reads the ladder's P-ok-SL).
    assert study.data_seed(study.DECLARED, "slope", "P-ok-SL", 3) == study.data_seed(
        study.DECLARED, "ladder", "P-ok-SL", 3
    )
    assert study.tool_seed(study.DECLARED, "slope", "P-ok-SL", 3) != study.tool_seed(
        study.DECLARED, "ladder", "P-ok-SL", 3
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


def _synthetic(rates: dict[str, float] | None = None, total: int = 200) -> dict[Any, list[Any]]:
    """Rows at the plan's rates: each failing pipeline flagged, each valid one rarely."""
    rate = {"valid": 0.02, "failing": 0.95, **(rates or {})}
    rng = np.random.default_rng(0)

    def flags(which: str, size: int = total) -> np.ndarray:
        return rng.random(size) < rate[which]

    rows: dict[Any, list[Any]] = {key: [] for key in study._counts(study.DECLARED)}

    def ok(key: Any, index: int, **row: Any) -> None:
        rows[key].append({"status": "ok", "index": index, "cpu_seconds": 1.0, **row})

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
    for p, which in (
        ("P-ok-SL", "valid"),
        ("P-ok-SDR-SL", "valid"),
        ("P-overfit", "failing"),
        ("P-overfit-last", "failing"),
    ):
        for i, f in enumerate(flags(which)):
            ok(("slope", p), i, psi=2.18, se=0.1, calibration=_calibration(bool(f)))
    for i, f in enumerate(rng.random(4000) < 0.03):
        ok(("slope", "P-ok-SDR"), i, psi=2.18, se=0.1, calibration=_calibration(bool(f)))
    for i in range(total):
        ok(("k3", "P-overfit"), i, b={"regression step[regimen=always, t=1]": 0.5})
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
    for p, which in (("P-ok-SL", "valid"), ("P-ins", "failing"), ("P-ok-SDR", "valid")):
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
                values={"delta_0.5": 0.01, "delta_0.25": 0.02, "padded_share_fits": 0.0},
                detail=[
                    "RMS change of out-of-fold predictions at f = 0.5: log g[t=1] 0.1, "
                    "log cumulative weight[always] 0.3."
                ],
            )
    for key in rows:
        if key[0] in ("direct", "primary"):
            for i in range(2):
                ok(key, i, draws=[{"psi": 2.1 + 0.01 * j, "se": 0.1} for j in range(5)])
    return rows


RECORD = study.PilotRecord(
    c3=20, c4=20, g4s_pipeline="P-ok-SDR", g4s_pilot=None, g10=0.995, separations={}
)


def test_every_rule_holds_at_the_plans_rates() -> None:
    shown = study.verdicts(_synthetic(), RECORD)
    assert set(shown) == {*study.RULE_COUNTS}
    failed = {name for name, verdict in shown.items() if verdict["passed"] is not True}
    assert not failed


@pytest.mark.parametrize(
    ("rates", "rule"),
    [({"failing": 0.5}, "G2"), ({"valid": 0.4}, "G3a")],
)
def test_each_rule_fails_on_its_defect(rates: dict[str, float], rule: str) -> None:
    assert study.verdicts(_synthetic(rates), RECORD)[rule]["passed"] is False


def test_a_control_that_separates_fails() -> None:
    rows = _synthetic()
    for row in rows[("history", "P-gdrop")]:
        row["K1"] = _history(True)
    assert study.verdicts(rows, RECORD)["K1"]["passed"] is False


def test_the_scaled_rule_fails_when_the_arithmetic_moves() -> None:
    rows = _synthetic()
    rows[("ladder", "P-ins")][0]["scaled_rho"] *= 1.01
    assert study.verdicts(rows, RECORD)["G10'"]["passed"] is False


def test_every_printed_item_has_a_written_column() -> None:
    printed = study.printed(_synthetic(), {"contrast": 0.32})
    assert set(study.PRINTED.values()) == set(printed)
    for item, column in study.PRINTED.items():
        assert printed[column] not in (None, {}, []), item


def test_the_printed_items_are_the_plans() -> None:
    plan_items = {
        "C1": 7,
        "C2": 5,
        "C3": 4,
        "C4": 4,
        "C5": 5,
    }
    found: dict[str, int] = {}
    for item in study.PRINTED:
        found[item.split(":")[0]] = found.get(item.split(":")[0], 0) + 1
    assert all(found[cell] == count for cell, count in plan_items.items())


# ---- the runner ---------------------------------------------------------------------------------


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    counts = {("history", "P-ok"): 3, ("balance_oracle", study.ORACLE): 2}
    monkeypatch.setattr(study, "_counts", lambda stage: dict(counts))
    calls: list[Any] = []

    def stub(task: Any) -> dict[str, Any]:
        calls.append(task)
        stage, kind, pipeline, index = task
        return {"stage": stage, "kind": kind, "pipeline": pipeline, "index": index, "status": "ok"}

    monkeypatch.setattr(study, "run_task", stub)
    return calls


def test_a_relaunch_runs_only_the_missing_rows(tmp_path: Path, tiny: list[Any]) -> None:
    study.run(tmp_path, study.PILOT, 1)
    assert len(tiny) == 5
    path = study.rows_file(tmp_path, study.PILOT, "history", "P-ok")
    text = path.read_text()
    # A kill cut the last line short: the relaunch repairs it and reruns that row only.
    path.write_text(text[: text.rfind("\n", 0, len(text) - 1) + 1] + '{"stage": "pi')
    tiny.clear()
    study.run(tmp_path, study.PILOT, 1)
    assert [task[3] for task in tiny] == [2]
    assert len(study.read_rows(path)) == 3


def test_combine_refuses_a_missing_or_duplicated_key(tmp_path: Path, tiny: list[Any]) -> None:
    shards = [tmp_path / f"s{k}" for k in range(2)]
    for k, path in enumerate(shards):
        study.run(path, study.PILOT, 1, shard=(k, 2))
    merged = study.combine(tmp_path / "all", shards)
    assert merged["stage"] == study.PILOT
    victim = next(p for p in shards[0].glob("*.jsonl"))
    rows = study.read_rows(victim)
    victim.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
    with pytest.raises(SystemExit, match="missing"):
        study.combine(tmp_path / "again", shards)
    victim.write_text("".join(json.dumps(r) + "\n" for r in rows))
    twin = shards[1] / victim.name
    twin.write_text(
        twin.read_text() + json.dumps(rows[0]) + "\n"
        if twin.exists()
        else json.dumps(rows[0]) + "\n"
    )
    with pytest.raises(SystemExit, match="comes from both"):
        study.combine(tmp_path / "third", shards)


def test_a_resume_under_other_code_is_refused(tmp_path: Path, tiny: list[Any]) -> None:
    study.run(tmp_path, study.PILOT, 1)
    manifest = tmp_path / study.MANIFEST
    record = json.loads(manifest.read_text())
    record["provenance"]["commit"] = "other"
    manifest.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="different provenance"):
        study.run(tmp_path, study.PILOT, 1)


def test_an_error_becomes_a_row() -> None:
    row = study.run_task((study.PILOT, "nonsense", "P-ok", 0))
    assert row["status"] == "error" and row["error_type"] == "ValueError"
    assert math.isfinite(row["seed"])
