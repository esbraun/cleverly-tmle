"""The declared design of the X130 Part A study (``learner-assessment-point``), before any run.

Each rule of :mod:`tests.studies._learner_assessment_rules` is checked on synthetic numbers, with
a witness that the rule can fail, and the study's cells, counts and budget are checked against
X130 plan rev 32, section 5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cleverly.validation._learner_assessment import DRIFT_TAU
from tests.studies import _learner_assessment_cells as cells
from tests.studies import _learner_assessment_rules as rules
from tests.studies import learner_assessment_point as study
from tests.studies import learner_assessment_point_properties as properties

# ---- counts and budget ------------------------------------------------------------------------


def test_the_counts_are_the_plans() -> None:
    assert dict(study.LADDER_SETS) == {"P-ok": 200, "P-ins": 200, "P-par": 100}
    assert dict(study.DRIFT_SETS) == {"P-slow": 200, "P-ok": 200, "P-mis": 50}
    assert dict(study.TUNING_SETS) == {"P-slow": 200, "P-ok": 200}
    assert dict(study.STATUS_DRAWS) == {1_000: 2_000, 4_000: 2_000}
    assert cells.LADDER == (0.7, 0.2)
    assert cells.LADDER_REFITS == 120
    assert cells.STUDY_DELTA_DRAWS == 20
    assert study.N == 1_000


def test_the_budget_table_recomputes() -> None:
    """Plan section 5's budget: the refit counts of each line."""
    ladder = sum(study.LADDER_SETS.values()) * 2 * cells.LADDER_REFITS
    assert ladder == 120_000
    drift_sets = sum(study.DRIFT_SETS.values()) + sum(study.TUNING_SETS.values())
    assert drift_sets * 2 * 40 == 68_000
    assert sum(study.TUNING_SETS.values()) * cells.STUDY_DELTA_DRAWS == 8_000
    assert sum(study.STATUS_DRAWS.values()) == 4_000


def test_every_key_writes_declared_cells_and_every_cell_is_written() -> None:
    keys = properties.payloads()
    written = {cell for key in keys for cell in properties._cells_of(key)}
    declared = {
        f"{family}/{cell}" for family, names in study.PROPERTY_CELLS.items() for cell in names
    }
    assert written == declared
    assert len(keys) == (
        sum(study.LADDER_SETS.values())
        + sum(study.DRIFT_SETS.values())
        + sum(study.TUNING_SETS.values())
        + sum(study.STATUS_DRAWS.values())
    )


def test_seeds_are_distinct_across_families_and_sets() -> None:
    seeds = [
        study.sample_seed(family, pipeline, index)
        for family in (study.LADDER_FAMILY, study.DRIFT_FAMILY, study.TUNING_FAMILY)
        for pipeline in ("P-ok", "P-slow")
        for index in range(50)
    ]
    seeds += [
        study.sample_seed(study.STATUS_FAMILY, "P-slow", i, n)
        for n in (1_000, 4_000)
        for i in range(50)
    ]
    assert len(set(seeds)) == len(seeds)
    shares = study.share_seeds("P-slow", 0)
    assert len(set(shares)) == cells.STUDY_DELTA_DRAWS


def test_drift_ships_as_one_of_the_two_declared_forms() -> None:
    assert study.DRIFT_SHIPS_AS in ("flag", "reading")
    assert study.SLOW_B in rules.SLOW_GRID or study.SLOW_B == 0.3


# ---- cell 2 -----------------------------------------------------------------------------------


def test_separation_needs_the_floor_and_disjoint_intervals() -> None:
    assert rules.separation(20, 200, 180, 200)
    # Below the 0.80 floor, however far from P-ok.
    assert not rules.separation(5, 200, 150, 200)
    # Above the floor but overlapping P-ok's interval.
    assert not rules.separation(150, 200, 170, 200)


def test_the_scaled_check_reads_the_arithmetic() -> None:
    rho = np.array([0.9, 1.1, 1.3])
    assert rules.scaled_matches(rho, rho / 0.8, 0.8)
    assert not rules.scaled_matches(rho, rho * 0.8, 0.8)


def test_ladder_readings_remove_the_chi_square_part() -> None:
    log_rho = np.random.default_rng(0).normal(0.05, 0.1, size=4_000)
    readings = rules.ladder_readings(log_rho, 120)
    assert readings["centre"] == pytest.approx(0.05, abs=0.01)
    assert readings["spread"] == pytest.approx(0.01 - 1 / 238, abs=0.002)


# ---- cell 3 -----------------------------------------------------------------------------------


def test_the_flag_rule_is_the_tools() -> None:
    tau = DRIFT_TAU
    assert study.flagged(tau + 0.2, 0.1)
    assert study.flagged(-(tau + 0.2), 0.1)
    assert not study.flagged(tau + 0.05, 0.1)


def test_drift_rules_read_only_while_a_flag() -> None:
    assert rules.drift_rules(161, 19) == {"P-slow": True, "P-ok": True}
    assert rules.drift_rules(160, 20) == {"P-slow": False, "P-ok": False}
    assert rules.drift_rules(None, 5) == {"P-slow": None, "P-ok": True}


def test_the_slope_rule_and_its_mutation_control() -> None:
    rng = np.random.default_rng(1)
    groups = ["P-slow"] * 200 + ["P-ok"] * 200
    own = np.concatenate([rng.normal(0.15, 0.42, 200), rng.normal(0.0, 0.15, 200)])
    tool = own + rng.normal(0.0, 0.06, size=400)
    assert rules.slope_rule(tool, own, groups)["passed"]
    # A sign-flipped tool fails, whatever the mean drift.
    assert not rules.slope_rule(-tool, own, groups)["passed"]
    # The control: permuted within each pipeline, the tool keeps its means and the rule passes
    # few permutations.
    assert rules.permuted_pass_share(tool, own, groups) <= rules.PERMUTED_PASS_MAX


def test_the_slope_rule_does_not_read_pipeline_means() -> None:
    """A tool with the right pipeline means and no data-set agreement fails (review M2)."""
    rng = np.random.default_rng(5)
    groups = ["P-slow"] * 200 + ["P-ok"] * 200
    own = np.concatenate([rng.normal(0.4, 0.42, 200), rng.normal(0.0, 0.15, 200)])
    tool = np.concatenate([rng.normal(0.4, 0.42, 200), rng.normal(0.0, 0.15, 200)])
    assert not rules.slope_rule(tool, own, groups)["passed"]


def test_the_smoke_stream_never_fits_a_declared_data_set() -> None:
    declared = {
        study.sample_seed(f, "P-ok", i)
        for f in (study.LADDER_FAMILY, study.DRIFT_FAMILY)
        for i in range(20)
    }
    smoke = {
        study.sample_seed(f, "P-ok", i, stream=study.SMOKE)
        for f in (study.LADDER_FAMILY, study.DRIFT_FAMILY)
        for i in range(20)
    }
    assert not declared & smoke
    assert {key[-1] for key in properties.payloads(0.01, study.SMOKE)} == {study.SMOKE}
    assert {key[-1] for key in properties.payloads()} == {study.DECLARED}


def test_the_drift_check_states_its_blind_spot_on_every_path() -> None:
    """The P-mis blind-spot row is a declaration check; this pins the sentence."""
    import inspect

    from cleverly.validation import _learner_assessment as module

    source = inspect.getsource(module._drift_check)
    returns = source.count("return LearnerCheck(")
    assert returns >= 4
    assert source.count("cannot_show=DRIFT_BLIND_SPOT") == returns
    assert "converges to the wrong function" in module.DRIFT_BLIND_SPOT


def test_the_primary_phase_is_sized_for_its_truth_row() -> None:
    assert study.PRIMARY_REPLICATES == 1_000


def test_tuning_reads_from_the_start_outward() -> None:
    order = rules.tuning_order()
    assert order[:2] == (0.29, 0.32)
    assert set(order) == set(rules.SLOW_GRID)
    assert rules.SLOW_GRID[0] == 0.2 and rules.SLOW_GRID[-1] == 0.5
    assert rules.tuned({0.29: 173, 0.32: 174, 0.26: 190}) == 0.32
    assert rules.tuned(dict.fromkeys(rules.SLOW_GRID, 150)) is None


def test_ok_tau_flags_at_most_ten() -> None:
    rng = np.random.default_rng(2)
    deltas = rng.normal(0, 0.2, size=200)
    halves = np.full(200, 0.1)
    tau = rules.ok_tau(deltas, halves)
    margins = np.abs(deltas) - halves
    assert int(np.sum(margins > tau)) <= rules.TUNING_OK_MAX
    # The next smaller margin would flag one more (the witness that tau is the least).
    assert int(np.sum(margins > tau - 1e-9)) == rules.TUNING_OK_MAX + 1


def test_slow_entry_rules() -> None:
    rng = np.random.default_rng(3)
    small = 1.25 + 0.05 + rng.normal(0, 0.1, size=2_000)
    large = 1.25 + 0.01 + rng.normal(0, 0.05, size=2_000)
    entry = rules.slow_entry_bias(small, large, np.full(2_000, 0.1), 1.25)
    assert entry["bias_outside"] and entry["bias_falls"] and entry["entry_i"]
    unbiased = rules.slow_entry_bias(
        1.25 + rng.normal(0, 0.1, 2_000), large, np.full(2_000, 0.1), 1.25
    )
    assert not unbiased["entry_i"]
    assert rules.slow_entry_sign(rng.normal(0.2, 0.3, 200), 0.05, 0.01)
    assert not rules.slow_entry_sign(rng.normal(0.2, 0.3, 200), 0.01, 0.05)


# ---- the summary on synthetic rows ------------------------------------------------------------


def _synthetic_rows(*, flip_tool: bool = False, ins_rate: float = 0.9) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    rows: list[dict[str, object]] = []

    def add(family: str, cell: str, role: str, index: int, total: int, **values: float) -> None:
        rows.append(
            properties._row(
                family,
                cell,
                role,
                index,
                total,
                truth=values["truth"],
                estimate=values["estimate"],
                std_error=values["std_error"],
                rejected=bool(values["rejected"]),
            )
        )

    for pipeline, total in study.LADDER_SETS.items():
        for index in range(total):
            for rung in study.RUNGS:
                rate = ins_rate if pipeline == "P-ins" else 0.1
                rho = float(np.exp(rng.normal(0.6 if pipeline == "P-ins" else 0.0, 0.1)))
                role = "positive" if (pipeline, rung) == ("P-ins", "top") else "diagnostic"
                add(
                    study.LADDER_FAMILY,
                    f"{pipeline}__{rung}",
                    role,
                    index,
                    total,
                    truth=1.0,
                    estimate=rho,
                    std_error=1.0,
                    rejected=rng.random() < rate,
                )
            if pipeline == "P-ok":
                add(
                    study.LADDER_FAMILY,
                    "P-ok__scaled_top",
                    "positive",
                    index,
                    total,
                    truth=1.0,
                    estimate=0.0,
                    std_error=1.0,
                    rejected=False,
                )
    for index in range(study.LADDER_SETS["P-ok"]):
        top = next(r for r in rows if r["cell"] == "P-ok__top" and r["replicate"] == index)
        scaled = next(
            r for r in rows if r["cell"] == "P-ok__scaled_top" and r["replicate"] == index
        )
        scaled["estimate"] = top["estimate"] / cells.SE_SCALE
    for pipeline, total in study.DRIFT_SETS.items():
        for index in range(total):
            delta = float(rng.normal(0.3 if pipeline == "P-slow" else 0.0, 0.2))
            add(
                study.DRIFT_FAMILY,
                f"{pipeline}__delta_half",
                "diagnostic",
                index,
                total,
                truth=0.0,
                estimate=delta,
                std_error=0.1,
                rejected=study.flagged(delta, 0.1),
            )
            if pipeline in ("P-slow", "P-ok"):
                psi = float(rng.normal(1.25, 0.1))
                add(
                    study.DRIFT_FAMILY,
                    f"{pipeline}__base",
                    "diagnostic",
                    index,
                    total,
                    truth=1.25,
                    estimate=psi,
                    std_error=0.1,
                    rejected=abs(psi - 1.25) > 0.196,
                )
            if pipeline == "P-mis":
                add(
                    study.DRIFT_FAMILY,
                    "P-mis__blind_spot",
                    "diagnostic",
                    index,
                    total,
                    truth=1.0,
                    estimate=1.0,
                    std_error=1.0,
                    rejected=False,
                )
    for pipeline, total in study.TUNING_SETS.items():
        for index in range(total):
            own = float(rng.normal(0.2 if pipeline == "P-slow" else 0.0, 0.3))
            tool = own + float(rng.normal(0, 0.05))
            add(
                study.TUNING_FAMILY,
                f"{pipeline}__tool",
                "positive",
                index,
                total,
                truth=0.0,
                estimate=-tool if flip_tool else tool,
                std_error=0.05,
                rejected=False,
            )
            add(
                study.TUNING_FAMILY,
                f"{pipeline}__study",
                "diagnostic",
                index,
                total,
                truth=0.0,
                estimate=own,
                std_error=0.07,
                rejected=False,
            )
    for n in study.STATUS_DRAWS:
        for index in range(50):
            psi = float(rng.normal(1.3, 0.1))
            row = properties._row(
                study.STATUS_FAMILY,
                f"P-slow__n{n}",
                "diagnostic",
                index,
                50,
                truth=1.25,
                estimate=psi,
                std_error=0.1,
                rejected=abs(psi - 1.25) > 0.196,
                n=n,
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_the_rules_read_synthetic_rows() -> None:
    rows = _synthetic_rows()
    assert properties.separation_holds(rows)
    assert properties.scaled_holds(rows)
    reading = properties.slope_readings(rows)
    assert reading["passed"]
    assert reading["permuted_share"] <= rules.PERMUTED_PASS_MAX


def test_each_rule_fails_on_its_defect() -> None:
    assert not properties.slope_readings(_synthetic_rows(flip_tool=True))["passed"]
    assert not properties.separation_holds(_synthetic_rows(ins_rate=0.5))
    rows = _synthetic_rows()
    scaled = rows["cell"] == "P-ok__scaled_top"
    rows.loc[scaled, "estimate"] = rows.loc[scaled, "estimate"] * 1.01
    assert not properties.scaled_holds(rows)


def test_the_summary_reads_synthetic_rows() -> None:
    summary = properties.summarize_properties(_synthetic_rows()).set_index(["property", "cell"])
    assert summary.loc[(study.LADDER_FAMILY, "P-ins__top"), "passed"]
    assert summary.loc[(study.TUNING_FAMILY, "P-slow__tool"), "passed"]
    flipped = properties.summarize_properties(_synthetic_rows(flip_tool=True))
    flipped = flipped.set_index(["property", "cell"])
    assert not flipped.loc[(study.TUNING_FAMILY, "P-slow__tool"), "passed"]


def test_the_slope_control_holds_with_unequal_spreads() -> None:
    """With P-slow's spread several times P-ok's, the robust SE keeps the control near 2.5%."""
    rng = np.random.default_rng(6)
    groups = ["P-slow"] * 200 + ["P-ok"] * 200
    own = np.concatenate([rng.normal(0.15, 0.45, 200), rng.normal(0.0, 0.05, 200)])
    tool = own + np.concatenate([rng.normal(0, 0.06, 200), rng.normal(0, 0.06, 200)])
    assert rules.slope_rule(tool, own, groups)["passed"]
    assert rules.permuted_pass_share(tool, own, groups) <= 0.06


def test_separation_counts_upward_rejections_only() -> None:
    rows = _synthetic_rows()
    ins = rows["cell"] == "P-ins__top"
    rows.loc[ins, "estimate"] = 0.5  # rejections below 1 are not the failure P-ins shows
    assert not properties.separation_holds(rows)


def drift_slope_witness_rows() -> list[pd.DataFrame]:
    """The rows that bind the drift slope clause: the tool's readings, then their sign flipped.

    ``clause-binding-reasons.csv`` names this function in the clause's ``unperturbed input``
    reason: the differential's kinds move the tool's and the study code's ``Delta(1/2)`` alike,
    so only rows built for it make the within-pipeline slope alone decide a verdict.
    """
    return [_synthetic_rows(), _synthetic_rows(flip_tool=True)]


def test_the_drift_slope_clause_is_bound_by_its_witness_rows() -> None:
    """On the witness frames the slope clause passes, then alone decides a failure, and the rule
    agrees with the study on both, as the ``unperturbed input`` reason checks."""
    from tests.studies.evidence import property_failures as pf

    frames = drift_slope_witness_rows()
    clause = "within-pipeline slope of the tool's Delta(1/2) on the study code's"
    with pf.reduced(study.STUDY) as cheap:
        assert pf.decides_both_ways(properties, cheap, frames, study.TUNING_FAMILY, clause) == []
        # Mutation control: the passing frame alone binds nothing.
        alone = pf.decides_both_ways(properties, cheap, frames[:1], study.TUNING_FAMILY, clause)
    assert any("not both" in problem for problem in alone), alone
