"""The declaration of ``cumulative-bound-rate`` (X164-F5 plan section 4) and its run machinery.

The cells, arms, replicate counts and pass lines are the plan's; the status thresholds the
calibration reads are the shipped ones; the draws are shared across arms and fold settings and
disjoint across the declared, smoke and pilot streams; the shards split the declared run; and
each gate, control and pilot stop rule fails on a deliberately broken input; and the identity
breaks under a deliberately perturbed bound.
"""

from __future__ import annotations

import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from cleverly.inference.sparse import SPARSE_INFLUENCE_THRESHOLD
from cleverly.longitudinal.estimator import _TRUNCATION_WARN_FRACTION
from cleverly.utils.bounds import CUMULATIVE_BOUND_CAP
from tests.canonical import property_differential
from tests.studies import _cumulative_bound_rate_law as law
from tests.studies import cumulative_bound_rate as study
from tests.studies import cumulative_bound_rate_pilot as pilot
from tests.studies import cumulative_bound_rate_properties as properties
from tests.studies.evidence.properties import REPLICATE_COLUMNS
from tests.unit.test_study_provenance import _required_from

pytestmark = pytest.mark.xdist_group("cumulative_bound_rate_design")


def test_the_cells_arms_and_counts_are_the_plans() -> None:
    cells = {
        name: (spec.law, spec.n, spec.arms, spec.role) for name, spec in study.CELL_SPECS.items()
    }
    three = ("auto", "old", "ref")
    assert cells == {
        "c1": ("law5", 32_000, three, "gated"),
        "c2": ("law5", 128_000, ("auto", "ref"), "gated"),
        "c4": ("law5", 8_000, three, "gated"),
        "c5": ("law5", 2_000, ("auto", "ref"), "reported"),
        "c6": ("law5_nv", 8_000, three, "floor"),
        "c7": ("law5_nv", 32_000, three, "floor"),
    }
    counts = {name: (g.cell, g.n_folds, g.replicates) for name, g in study.GROUPS.items()}
    assert counts["c1_is"] == ("c1", 1, 2000) and counts["c1_cf"] == ("c1", 5, 2000)
    assert counts["c2_is"] == ("c2", 1, 2000) and counts["c2_cf"] == ("c2", 5, 500)
    assert counts["c4_is"][2] == counts["c4_cf"][2] == 3000
    assert counts["c5_is"][2] == 2000
    assert counts["c6_is"][2] == counts["c7_is"][2] == 1000
    assert study.ARMS == {"auto": "auto", "old": (0.01, 1.0), "ref": (1e-8, 1.0)}


def test_the_pass_lines_are_the_plans() -> None:
    assert study.COVERAGE_LINE == 0.935
    assert study.SE_RATIO_BAND == (0.955, 1.07)
    assert not hasattr(study, "BIAS_LINE")  # the bias is gated only relative to ref (B1)
    assert study.RELATIVE_GATED == {
        ("c1", "ref"): ("coverage", "se_ratio", "bias"),
        ("c2", "ref"): ("bias",),
        ("c4", "old"): ("coverage", "se_ratio", "bias"),
    }
    assert study.CONTROLS == {
        ("c1", "old"): "fails_se",
        ("c1", "ref"): "passes",
    }
    assert study.IDENTITY_MIN_FITS == 100
    assert study.C1_SHOWN_BAND == (0.55, 0.90)
    assert study.ETA == {"coverage": 0.005, "se_ratio": 0.01, "bias": 0.02}
    assert (study.FLOOR_COVERAGE, study.FLOOR_SE_RATIO, study.FLOOR_WITHHELD) == (0.925, 0.9, 0.9)
    assert (study.SHOWN_COMPARATOR, study.SHOWN_MIN_FITS) == ("ref", 10)
    assert (study.SELECTIVITY_GROUP, study.SELECTIVITY_UPPER, study.SELECTIVITY_Z) == (
        "c4_is",
        0.925,
        2.0,
    )
    base = dict.fromkeys(study.ETA, 2.0)
    declared = {"c1": base, "c2": base, "c4": {**base, "coverage": 3.0}}
    assert declared == study.RELATIVE_MULTIPLIER
    assert study.multiplier("c5", "coverage") == 2.0
    assert study.CLIP_BINS == (0.0, 0.01, 0.025, 0.05)
    assert (pilot.PILOT_REPLICATES, pilot.C4_REPLICATES, pilot.C7_REPLICATES) == (400, 400, 200)
    assert pilot.FEASIBILITY_REPLICATES == 50
    assert (pilot.STOP_DIFFERENCE, pilot.STOP_REFERENCE) == (-0.03, 0.97)
    assert pilot.C7_WITHHELD_BAND == (0.85, 0.95)
    assert pilot.MULTIPLIER_STAGES == {
        "pilot": ("c1_is", "ref", ("c1", "c2")),
        "pilot_c4": ("c4_is", "old", ("c4",)),
    }


def test_the_calibration_reads_the_shipped_thresholds() -> None:
    """The declared thresholds are the ones the status applies, not copies that can drift."""
    assert study.TAU_CLIP == _TRUNCATION_WARN_FRACTION
    assert study.KISH_THRESHOLD == SPARSE_INFLUENCE_THRESHOLD
    assert study.IDENTITY_FLOOR == CUMULATIVE_BOUND_CAP


def test_the_draws_are_shared_within_a_cell_and_disjoint_across_streams() -> None:
    frame = study.draw("c5", 0, study.STREAMS["c5"])
    pd.testing.assert_frame_equal(frame, study.draw("c5", 0, study.STREAMS["c5"]))
    assert len(frame) == study.CELL_SPECS["c5"].n
    # The in-sample and 5-fold groups of a cell read one draw (the seed names the cell), and
    # every declared, pilot and smoke draw has its own seed.
    drawn = {(key[3], study.GROUPS[key[0]].cell, key[1]) for key in properties.payloads()}
    drawn |= {(key[3], study.GROUPS[key[0]].cell, key[1]) for key in properties.payloads(5)}
    for stage in pilot.STAGES:
        drawn |= {(key[3], study.GROUPS[key[0]].cell, key[1]) for key in pilot.keys(stage)}
        drawn |= {(key[3], study.GROUPS[key[0]].cell, key[1]) for key in pilot.keys(stage, 5)}
    assert len(drawn) > 12_000
    assert len({study.sample_seed(*draw) for draw in drawn}) == len(drawn)
    # The study's seeds are no other registered study's.
    from tests.studies.evidence.registry import registered

    others = {s.seed for s in registered() if s.slug != study.STUDY.slug}
    others |= {s.resampling_seed for s in registered() if s.slug != study.STUDY.slug}
    assert not {study.SEED, study.RESAMPLING_SEED} & others
    # A smoke never draws a declared sample, and caps every cell's size.
    assert {study.sample_size(cell, study.SMOKE_STREAM) for cell in study.CELL_SPECS} == {2000}
    assert {key[3] for key in properties.payloads(budget=2)} == {study.SMOKE_STREAM}
    assert {key[3] for key in properties.payloads()} == set(study.STREAMS.values())
    assert {key[3] for key in pilot.keys("pilot")} == {study.PILOT_STREAM}


def test_the_near_violation_law_has_its_floor_and_the_truth_is_shared() -> None:
    frame = law.draw("law5_nv", 4000, 1)
    for regimen in law.REGIMENS:
        assert float(np.min(law.true_cumulative("law5_nv", frame, regimen))) >= 0.06**law.HORIZON
    truths = law.truths()
    assert set(law.ESTIMANDS) <= set(truths)
    assert all(math.isfinite(value) for value in truths.values())


def test_the_shards_split_the_declared_run() -> None:
    whole = properties.payloads()
    assert len(whole) == sum(g.replicates for g in study.GROUPS.values())
    for total in (1, 3, 7):
        parts = [properties.shard_payloads((i, total)) for i in range(1, total + 1)]
        assert sorted(key for part in parts for key in part) == sorted(whole)
        assert sum(len(part) for part in parts) == len(whole)
    with pytest.raises(ValueError, match="shard"):
        properties.shard_payloads((0, 2))


def test_the_declared_cells_cover_every_cell_and_every_gate_reads_a_positive_one() -> None:
    declared = {cell.cell for cell in properties.declared_cells()}
    assert declared == set(study.PROPERTY_CELLS[study.FAMILY])
    gated = study.gated_cells()
    assert set(gated) <= declared
    assert all(set(reads) <= set(gated) for reads in gated.values())
    roles = {cell.cell: cell.role for cell in properties.declared_cells()}
    assert {cell for cell, role in roles.items() if role == "positive"} == set(gated)


def test_the_record_lists_every_module_the_run_imports() -> None:
    required = _required_from(study.STUDY.runner_module, study.STUDY.properties_module)
    assert required <= set(study.STUDY.modules), sorted(required - set(study.STUDY.modules))
    assert "tests/studies/cumulative_bound_rate_pilot.py" in study.STUDY.modules


def test_a_key_writes_exactly_the_cells_it_names() -> None:
    """A smoke key of the floor cell: every arm and estimator on one draw, one row per cell."""
    key = properties.payloads(budget=1)[
        [k[0] for k in properties.payloads(budget=1)].index("c6_is")
    ]
    rows = properties._fit_key(key, properties._draw(key))
    assert [row["cell"] for row in rows] == list(study.cells_of("c6_is"))
    assert all(set(REPLICATE_COLUMNS) <= set(row) for row in rows)
    # At the smoke size the rate is the cap, so auto and old are the same fit.
    by_cell = {row["cell"]: row for row in rows}
    for estimator in study.ESTIMATORS:
        for tag in study.ESTIMANDS:
            auto = by_cell[study.cell_name("c6_is", estimator, tag, "auto")]
            old = by_cell[study.cell_name("c6_is", estimator, tag, "old")]
            assert auto["estimate"] == old["estimate"]
            assert auto["record_bound"] == old["record_bound"] == 0.01
            assert auto["record_identity_broken"] == 0


def test_the_identity_fails_under_a_deliberately_perturbed_auto_bound() -> None:
    """The mutation control (CLAUDE.md): an exact identity is blind to a bound that does not
    move a fit, so ``auto`` is given a bound above 0.01 that binds and the identity must break;
    unperturbed, the same key keeps it on a nonzero number of applicable fits."""
    group = study.GROUPS["c4_is"]
    frame = study.draw("c4", 0, study.SMOKE_STREAM)
    kept = study.key_rows(group, 0, study.SMOKE_STREAM, frame, estimators=("ltmle",))
    assert {(r["identity_fits"], r["identity_broken"]) for r in kept} == {
        (kept[0]["identity_fits"], 0)
    }
    assert kept[0]["identity_fits"] > 0
    mutated = study.key_rows(
        group,
        0,
        study.SMOKE_STREAM,
        frame,
        estimators=("ltmle",),
        arms=("auto", "old"),
        bounds={"auto": (0.05, 1.0)},
    )
    assert mutated[0]["identity_fits"] > 0 and mutated[0]["identity_broken"] > 0


def test_the_synthetic_rows_read_through_every_gate() -> None:
    rows = property_differential.synthetic_rows(properties)
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == set(study.PROPERTY_CELLS[study.FAMILY])
    gates = study.gate_table(rows)
    assert set(gates["kind"]) == {
        study.ABSOLUTE,
        study.RELATIVE,
        study.CONTROL,
        study.FLOOR,
        study.SHOWN,
        study.IDENTITY,
        study.TRIGGER,
    }
    # The absolute bias gates nothing; the relative bias gates at C1 and C2 against ref.
    bias = gates.loc[(gates["kind"] == study.ABSOLUTE) & (gates["metric"] == "bias")]
    assert set(bias["verdict"]) <= {"reading", "trend"}
    relative = gates.loc[(gates["kind"] == study.RELATIVE) & (gates["metric"] == "bias")]
    gated = relative.loc[relative["verdict"].isin(("pass", "red"))]
    assert set(zip(gated["group"], gated["comparator"], strict=True)) == {
        ("c1_is", "ref"),
        ("c2_is", "ref"),
        ("c4_is", "old"),
    }
    c2 = relative.loc[(relative["group"] == "c2_is")]
    others = gates.loc[
        (gates["kind"] == study.RELATIVE)
        & (gates["group"] == "c2_is")
        & (gates["metric"] != "bias")
    ]
    assert set(c2["verdict"]) <= {"pass", "red"} and set(others["verdict"]) == {"reading"}
    # The paired shown-fit comparison is published and gates nothing.
    shown = gates.loc[gates["kind"] == study.SHOWN]
    assert not shown.empty and set(shown["verdict"]) <= {"reading", "trend"}
    readings = study.reading_table(rows)
    selectivity = readings.loc[readings["reading"] == "t2_selectivity"]
    assert set(selectivity["estimand"]) == set(study.ESTIMANDS)
    assert "comparator_shown_minus_withheld" in set(readings["reading"])


def _arm_rows(
    group: str, estimator: str, tag: str, arm: str, estimate: np.ndarray, se: np.ndarray
) -> pd.DataFrame:
    covered = (np.abs(estimate) <= 1.96 * se).astype(int)
    return pd.DataFrame(
        {
            "cell": study.cell_name(group, estimator, tag, arm),
            "replicate": np.arange(len(estimate)),
            "truth": 0.0,
            "estimate": estimate,
            "std_error": se,
            "covered": covered,
            "record_shown": 1,
            "record_trigger": "",
            "record_identity_fits": 30.0,
            "record_identity_broken": 0.0,
        }
    )


def _pair(scale: float, r: int = 2000) -> pd.DataFrame:
    """C1 in-sample LTMLE never: ``ref`` calibrated, ``auto`` the same draws with its SE
    multiplied by ``scale``."""
    rng = np.random.default_rng(7)
    estimate = rng.normal(0.0, 1.0, r)
    se = np.full(r, 1.0)
    return pd.concat(
        [
            _arm_rows("c1_is", "ltmle", "never5", "ref", estimate, se),
            _arm_rows("c1_is", "ltmle", "never5", "auto", estimate, scale * se),
        ],
        ignore_index=True,
    )


def _verdicts(rows: pd.DataFrame, kind: str, metric: str) -> set[str]:
    gates = study.gate_table(rows)
    chosen = gates.loc[(gates["kind"] == kind) & (gates["metric"] == metric)]
    chosen = chosen.loc[(chosen["group"] == "c1_is") & (chosen["arm"] == "auto")]
    return set(chosen["verdict"])


def test_the_absolute_and_relative_se_lines_fail_on_a_shrunken_se() -> None:
    assert _verdicts(_pair(1.0), study.ABSOLUTE, "se_ratio") == {"pass"}
    assert _verdicts(_pair(1.0), study.RELATIVE, "se_ratio") == {"pass"}
    assert _verdicts(_pair(0.92), study.ABSOLUTE, "se_ratio") == {"red"}
    assert _verdicts(_pair(0.97), study.RELATIVE, "se_ratio") == {"red"}


def test_the_floor_passes_by_withholding_and_fails_on_shown_undercoverage() -> None:
    rng = np.random.default_rng(3)
    estimate = rng.normal(0.0, 1.0, 1000)
    frame = _arm_rows("c6_is", "ltmle", "never5", "auto", estimate, np.full(1000, 0.6))
    assert not study.floor_passes(frame)[0]
    frame["record_shown"] = (np.arange(1000) < 50).astype(int)
    assert study.floor_passes(frame)[0]
    frame["record_shown"] = 1
    frame["std_error"] = 1.0
    frame["covered"] = (np.abs(estimate) <= 1.96).astype(int)
    assert study.floor_passes(frame)[0]


def test_the_identity_gate_fails_on_one_broken_fit_and_when_vacuous() -> None:
    rows = _arm_rows("c4_is", "ltmle", "never5", "auto", np.zeros(5), np.ones(5))
    group = study.GROUPS["c4_is"]
    gate = study._identity_gate(rows, group, "ltmle")[0]
    assert gate["verdict"] == "pass" and gate["replicates"] == 150
    rows.loc[2, "record_identity_broken"] = 1.0
    assert study._identity_gate(rows, group, "ltmle")[0]["verdict"] == "red"
    # Fewer applicable fits than the declared minimum: the gate read too little to pass.
    rows["record_identity_broken"] = 0.0
    rows["record_identity_fits"] = 19.0
    gate = study._identity_gate(rows, group, "ltmle")[0]
    assert gate["replicates"] == 95 and gate["verdict"] == "red"


def _control_verdicts(rows: pd.DataFrame, group: str, arm: str) -> set[str]:
    gates = study.gate_table(rows)
    chosen = gates.loc[
        (gates["kind"] == study.CONTROL) & (gates["group"] == group) & (gates["arm"] == arm)
    ]
    return set(chosen["verdict"])


def test_the_controls_are_red_when_old_passes_or_ref_fails() -> None:
    rng = np.random.default_rng(5)
    estimate = rng.normal(0.0, 1.0, 2000)
    frames = [
        _arm_rows("c1_is", "ltmle", "never5", "ref", estimate, np.full(2000, 1.0)),
        _arm_rows("c1_is", "ltmle", "never5", "old", estimate, np.full(2000, 0.89)),
        _arm_rows("c4_is", "ltmle", "never5", "old", estimate, np.full(2000, 0.85)),
    ]
    rows = pd.concat(frames, ignore_index=True)
    assert _control_verdicts(rows, "c1_is", "old") == {"pass"}
    assert _control_verdicts(rows, "c1_is", "ref") == {"pass"}
    # C4 declares no control: ref's own SE ratio is below the line at 8,000.
    assert _control_verdicts(rows, "c4_is", "old") == set()
    # An old arm that does not fail, and a reference that under-covers, are red controls.
    frames[1] = _arm_rows("c1_is", "ltmle", "never5", "old", estimate, np.full(2000, 1.0))
    frames[0] = _arm_rows("c1_is", "ltmle", "never5", "ref", estimate, np.full(2000, 0.9))
    rows = pd.concat(frames, ignore_index=True)
    assert _control_verdicts(rows, "c1_is", "old") == {"red"}
    assert _control_verdicts(rows, "c1_is", "ref") == {"red"}


def test_the_trigger_gate_is_red_on_an_unexplained_withheld_status() -> None:
    rows = _arm_rows("c1_is", "ltmle", "never5", "auto", np.zeros(5), np.ones(5))
    group = study.GROUPS["c1_is"]
    rows.loc[0, "record_trigger"] = "inherited"
    rows.loc[1, "record_trigger"] = "T2"
    assert study._trigger_gate(rows, group, "ltmle", True)[0]["verdict"] == "pass"
    rows.loc[2, "record_trigger"] = "unexplained"
    assert study._trigger_gate(rows, group, "ltmle", True)[0]["verdict"] == "red"


def _pilot_rows(auto_scale: float, ref_scale: float, r: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    frames = []
    for tag in study.ESTIMANDS:
        estimate = rng.normal(0.0, 1.0, r)
        for arm, scale in (("auto", auto_scale), ("old", auto_scale), ("ref", ref_scale)):
            frame = _arm_rows("c1_is", "ltmle", tag, arm, estimate, np.full(r, scale))
            frame["record_max_weight"] = 100.0
            frame["record_min_g"] = 0.001
            frame["record_seconds"] = 1.0
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_the_pilot_stops_on_either_rule_and_proceeds_at_calibration() -> None:
    _, decision = pilot.readings("pilot", _pilot_rows(1.0, 1.0))
    assert not decision["stopped"]
    assert decision["multipliers"] == {"coverage": 2.0, "se_ratio": 2.0, "bias": 2.0}
    assert decision["proceed"]
    assert {read["estimand"] for read in decision["bias_vs_ref"]} == set(study.ESTIMANDS)
    assert all(read["inside"] is False for read in decision["c1_shown"])  # all shown: 1.0
    _, decision = pilot.readings("pilot", _pilot_rows(0.9, 1.0))
    fired = {stop["rule"] for stop in decision["stops"] if stop["fired"]}
    assert fired == {"se_ratio_auto_minus_ref"} and not decision["proceed"]
    _, decision = pilot.readings("pilot", _pilot_rows(0.85, 0.85))
    fired = {stop["rule"] for stop in decision["stops"] if stop["fired"]}
    assert fired == {"se_ratio_ref"}


def test_the_pilot_scales_its_mcse_pair_to_the_declared_replicates() -> None:
    rows = _pilot_rows(1.0, 1.0)
    rng = np.random.default_rng(2)
    noise = rows["cell"].str.endswith("__auto")
    rows.loc[noise, "estimate"] += rng.normal(0.0, 0.3, int(noise.sum()))
    rows["covered"] = (rows["estimate"] - rows["truth"]).abs() <= 1.959964 * rows["std_error"]
    scaled = pilot.scaled_mcse_pair(rows, "c1_is", "ref")
    auto = rows.loc[rows["cell"] == study.cell_name("c1_is", "ltmle", "never5", "auto")]
    ref = rows.loc[rows["cell"] == study.cell_name("c1_is", "ltmle", "never5", "ref")]
    _, raw = study.relative(
        "coverage",
        study.metrics(auto.reset_index(drop=True))["coverage"],
        study.metrics(ref.reset_index(drop=True))["coverage"],
    )
    assert scaled["coverage"] >= raw * math.sqrt(400 / 2000) - 1e-12
    assert scaled["coverage"] < raw


def test_the_pilot_stops_on_a_failed_key() -> None:
    chosen = pilot.keys("pilot", smoke=3)
    rows = pd.DataFrame({"record_group": ["c1_is", "c1_is"], "replicate": [0, 2]})
    assert pilot.failed_keys(chosen, rows) == ["c1_is:1"]
    assert pilot.failed_keys(chosen, pd.DataFrame()) == ["c1_is:0", "c1_is:1", "c1_is:2"]


def _stage_rows(
    group: str, estimator: str, tag: str, arm: str, estimate: np.ndarray, se: np.ndarray
) -> pd.DataFrame:
    frame = _arm_rows(group, estimator, tag, arm, estimate, se)
    frame["record_max_weight"] = 100.0
    frame["record_min_g"] = 0.001
    frame["record_seconds"] = 1.0
    return frame


def test_the_c4_and_c7_stages_stop_on_their_declared_lines() -> None:
    # Evenly spaced normal quantiles: coverage at the calibrated SE is exactly 0.95.
    estimate = np.array([NormalDist().inv_cdf((i + 0.5) / 400) for i in range(400)])

    def c4(auto: float, ref: float) -> dict:
        rows = pd.concat(
            [
                _stage_rows("c4_is", "ltmle", "ate5", arm, estimate, np.full(400, scale))
                for arm, scale in (("auto", auto), ("old", 1.0), ("ref", ref))
            ],
            ignore_index=True,
        )
        return pilot.readings("pilot_c4", rows)[1]

    assert not c4(1.0, 1.0)["stopped"]
    assert not c4(0.85, 0.85)["stopped"]
    # auto's shown intervals narrower than the reference's on the same draws: published in
    # c4_shown, and no stop (the old rule 3 is withdrawn).
    decision = c4(0.85, 1.0)
    assert decision["stops"] == [] and not decision["stopped"]
    shown = decision["c4_shown"]
    assert [read["estimand"] for read in shown] == ["ate5"]
    assert shown[0]["value"] < -0.02 and shown[0]["shown"] == 400
    assert pilot.withheld_band(0.84) == "stop"
    assert pilot.withheld_band(0.90) == "warn"
    assert pilot.withheld_band(0.97) == "clear"
    frame = _stage_rows("c7_is", "ltmle", "never5", "auto", estimate[:200], np.ones(200))
    frame["record_shown"] = (np.arange(200) < 40).astype(int)  # withheld 0.80
    _, decision = pilot.readings("pilot_c7", frame)
    assert decision["stopped"] and decision["c7_withheld"][0]["band"] == "stop"
    frame["record_shown"] = (np.arange(200) < 4).astype(int)  # withheld 0.98
    _, decision = pilot.readings("pilot_c7", frame)
    assert decision["proceed"] and decision["c7_withheld"][0]["band"] == "clear"


def test_the_c7_stage_checks_every_estimator_and_fold_setting_the_floor_reads() -> None:
    chosen = pilot.keys("pilot_c7")
    assert len(chosen) == pilot.C7_REPLICATES + 3 * pilot.FEASIBILITY_REPLICATES
    both = {(key[0], key[4]) for key in chosen if key[4] == study.ESTIMATORS}
    assert {group for group, _ in both} == {"c7_is", "c7_cf", "c6_is", "c6_cf"}
    assert len({(key[0], key[1]) for key in chosen}) == len(chosen)
    assert {key[3] for key in chosen} == {study.PILOT_STREAM}


def test_the_multiplier_rule_widens_a_metric_past_half_its_eta() -> None:
    eta = study.ETA
    narrow = {name: value / 4 for name, value in eta.items()}
    assert pilot.multiplier_rule(narrow) == dict.fromkeys(eta, 2.0)
    wide = {**narrow, "bias": eta["bias"] * 0.6}
    assert pilot.multiplier_rule(wide) == {"coverage": 2.0, "se_ratio": 2.0, "bias": 3.0}


def test_the_bias_mcse_pair_reads_the_signed_bias_across_a_sign_flip() -> None:
    r"""The bias's MCSE_pair is the MCSE of the signed difference :math:`d = b_1 - b_2`.

    By the reverse triangle inequality :math:`\Delta = |b_2| - |b_1| \ge -|d|`, so a red bias
    line needs :math:`|\hat d|` above the margin and the signed difference's MCSE sets the
    false-fail rate.  Both arms biased by 0.01 SD on the same draws, on opposite sides: the
    signed difference is a constant shift, so the MCSE_pair is near zero.  The differenced
    linearizations of :math:`|b|` (the deliberate mutation) add the two arms' noise and read
    about 2 / sqrt(R)."""
    rng = np.random.default_rng(13)
    r = 2000
    e = rng.normal(0.0, 1.0, r)
    e = (e - e.mean()) / e.std(ddof=1)
    above, below = study.abs_bias(e + 0.01, 0.0), study.abs_bias(e - 0.01, 0.0)
    assert above.sign == 1.0 and below.sign == -1.0
    _, mcse = study.relative("bias", below, above)
    assert mcse < 1e-3
    mutated = np.std(below.influence - above.influence, ddof=1) / math.sqrt(r)
    assert mutated > 1.5 / math.sqrt(r)
    # Same sign: the signed and the absolute linearizations agree.
    same = study.abs_bias(e + 0.03, 0.0)
    _, signed = study.relative("bias", same, above)
    plain = np.std(same.influence - above.influence, ddof=1) / math.sqrt(r)
    assert signed == pytest.approx(plain)


def _shown_rows(auto: float, ref: float, shown: int, r: int = 3000) -> pd.DataFrame:
    estimate = np.array([NormalDist().inv_cdf((i + 0.5) / r) for i in range(r)])
    rng = np.random.default_rng(17)
    estimate = rng.permutation(estimate)
    frames = []
    for arm, scale in (("auto", auto), ("ref", ref)):
        frame = _arm_rows("c4_is", "ltmle", "never5", arm, estimate, np.full(r, scale))
        frame["record_shown"] = (np.arange(r) < shown).astype(int) if arm == "auto" else 1
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_the_shown_reading_reads_auto_against_ref_on_the_draws_auto_shows() -> None:
    group = study.GROUPS["c4_is"]

    def read(rows: pd.DataFrame) -> dict:
        return study.shown_pair_reading(rows, group, "ltmle", "never5")[0]

    level = read(_shown_rows(1.0, 1.0, 600))
    assert level["verdict"] == "reading" and level["value"] == 0.0
    assert "line would sit at" in level["line"]
    narrow = read(_shown_rows(0.85, 1.0, 600))
    assert narrow["verdict"] == "reading" and narrow["replicates"] == 600
    assert narrow["value"] < -0.02
    # Below the declared minimum the reading names no line and no margin.
    for shown in (0, 1, study.SHOWN_MIN_FITS - 1):
        few = read(_shown_rows(0.85, 1.0, shown))
        assert few["verdict"] == "reading" and few["replicates"] == shown
        assert "no line is read" in few["line"] and "MCSE_pair" not in few["line"]
    gates = study.gate_table(_shown_rows(1.0, 1.0, 600))
    assert set(gates.loc[gates["kind"] == study.SHOWN, "verdict"]) == {"reading"}
    where = {"group": "c4_is", "estimator": "ltmle", "estimand": "never5"}
    rows = study._shown_readings(_shown_rows(1.0, 0.85, 600), group, "ltmle", "never5", where)
    by = {(x["reading"], x["stratum"]): x for x in rows}
    assert by[("shown_coverage", None)]["fits"] == 600
    assert by[("shown_coverage", None)]["low"] < 0.95 < by[("shown_coverage", None)]["high"]
    status = "comparator_coverage_by_auto_status"
    on_shown, on_withheld = by[(status, "shown")], by[(status, "withheld")]
    assert on_shown["fits"] + on_withheld["fits"] == 3000
    for x in (on_shown, on_withheld):
        assert x["low"] <= x["value"] <= x["high"]
        p = x["value"]
        assert x["mcse"] == pytest.approx(math.sqrt(p * (1 - p) / x["fits"]))
    gap = by[("comparator_shown_minus_withheld", None)]
    assert gap["value"] == pytest.approx(on_shown["value"] - on_withheld["value"])
    assert gap["mcse"] == pytest.approx(math.hypot(on_shown["mcse"], on_withheld["mcse"]))


def _selectivity(rows: pd.DataFrame) -> dict:
    read = {x["estimand"]: x for x in study.t2_selectivity(rows)}
    assert set(read) == {"never5"}
    return read["never5"]


def test_t2_selectivity_flags_low_shown_coverage_and_a_status_that_shows_the_worse_draws() -> None:
    # Calibrated and shown at random: nothing refutes T2.
    clear = _selectivity(_shown_rows(1.0, 1.0, 600))
    assert clear["stratum"] == "not_refuted" and clear["high"] >= study.SELECTIVITY_UPPER
    assert clear["estimator"] == "pooled" and clear["fits"] == 600
    # Shown intervals that under-cover: the Clopper-Pearson upper bound falls below the line.
    low = _selectivity(_shown_rows(0.8, 0.8, 600))
    assert low["stratum"] == "not_selective" and low["high"] < study.SELECTIVITY_UPPER
    # auto shows exactly the draws ref misses (its own wide intervals cover them all): only the
    # gap can flag it.  Shown on the draws ref covers instead, the gap is positive and clears.
    r = 3000
    rows = _shown_rows(3.0, 1.0, 0, r)
    auto = rows["cell"].str.endswith("__auto")
    ref_rows = rows.loc[~auto].set_index("replicate")
    worst = ref_rows["estimate"].abs().sort_values(ascending=False).index[:600]
    rows.loc[auto, "record_shown"] = rows.loc[auto, "replicate"].isin(worst).astype(int)
    selects = _selectivity(rows)
    assert selects["value"] == 1.0 and selects["high"] > study.SELECTIVITY_UPPER
    assert selects["gap"] < -study.SELECTIVITY_Z * selects["gap_mcse"]
    assert selects["stratum"] == "not_selective"
    rows.loc[auto, "record_shown"] = 1 - rows.loc[auto, "record_shown"]
    assert _selectivity(rows)["stratum"] == "not_refuted"
    assert _selectivity(_shown_rows(1.0, 1.0, 0))["stratum"] == "no_shown_fits"


def test_a_reread_verifies_the_saved_rows_and_refits_on_a_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    estimate = np.linspace(-1.0, 1.0, 6)
    saved = _stage_rows("c4_is", "ltmle", "never5", "auto", estimate, np.ones(6))
    fresh = saved.iloc[:2].copy()
    fresh["record_seconds"] = 9.0  # the wall clock is not compared
    assert pilot.rows_agree(saved, fresh) == []
    moved = fresh.copy()
    moved.loc[0, "estimate"] *= 1 + 1e-6
    assert pilot.rows_agree(saved, moved) == ["estimate"]
    gone = fresh.copy()
    gone.loc[0, "replicate"] = 99
    assert pilot.rows_agree(saved, gone) == ["rows"]

    saved.to_csv(tmp_path / "pilot_c4-rows.csv.gz", index=False)
    (tmp_path / "pilot_c4-run.json").write_text('{"head": "abc123"}')
    calls: list[tuple] = []

    def fake(
        stage: str,
        output: Path,
        *,
        n_jobs: int,
        smoke: int | None = None,
        chosen: list | None = None,
        checkpoint: Path | bool | None = True,
    ) -> pd.DataFrame:
        calls.append((output, None if chosen is None else len(chosen), checkpoint))
        return refit.copy() if chosen is None else verify.copy()

    monkeypatch.setattr(pilot, "fit", fake)
    verify, refit = fresh, saved
    rows, how = pilot._rows("pilot_c4", tmp_path, n_jobs=1, smoke=None, head="def4567890")
    assert how["rows"] == "reread" and how["fitted_head"] == "abc123"
    assert calls == [(tmp_path, pilot.VERIFY_KEYS, None)] and len(rows) == len(saved)
    calls.clear()
    verify = moved
    rows, how = pilot._rows("pilot_c4", tmp_path, n_jobs=1, smoke=None, head="def4567890")
    assert how["rows"] == "refitted" and how["verify_differs"] == ["estimate"]
    assert calls[1] == (tmp_path / "refit-def45678", None, True)


def test_every_committed_property_truth_is_its_law_s_own() -> None:
    """Every committed row's truth is its estimand's exact value, and every cell has rows.

    ``test_method_evidence.py`` defers to this test: a declared cell names its group and arm, not
    a :class:`~cleverly.datasets.DGP`, and both laws share one exact truth
    (:func:`~tests.studies._cumulative_bound_rate_law.truths`, by quadrature).  A cell's tag names
    its estimand, so a row that carries another estimand's truth, or one left from another law
    family, is found here.
    """
    from tests.studies.evidence.manifest import read_row_columns

    rows = read_row_columns(
        study.STUDY.artifact("property-replicates.parquet"),
        ("property", "cell", "truth", "record_estimand"),
    )
    found = rows.groupby(["property", "cell"], observed=True).agg(
        low=("truth", "min"), high=("truth", "max"), estimands=("record_estimand", "unique")
    )
    assert {(str(p), str(c)) for p, c in found.index} == {
        (study.FAMILY, cell) for cell in study.PROPERTY_CELLS[study.FAMILY]
    }
    truths = law.truths()
    for (_, cell), row in found.iterrows():
        estimand = study.ESTIMANDS[str(cell).split("__")[2]]
        assert [str(name) for name in row["estimands"]] == [estimand], cell
        assert row["low"] == pytest.approx(truths[estimand], rel=1e-12, abs=0.0), cell
        assert row["high"] == pytest.approx(truths[estimand], rel=1e-12, abs=0.0), cell
