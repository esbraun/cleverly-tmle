"""The declared design of the X130 Part A3 study of the ``reassignment`` check, before any run.

The arms, counts, caps, family-wise level and budget are checked against the declaration in
:mod:`tests.studies.learner_assessment_reassignment`, and each rule, the printed numbers and the
runner's crash handling are checked on synthetic rows, with a witness that each can fail.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import stats

from tests.studies import learner_assessment_reassignment as study
from tests.studies._learner_assessment_rules import clopper_pearson_bounds

# ---- counts, caps and budget -------------------------------------------------------------------


def test_the_arms_are_declared() -> None:
    counts = {arm.name: arm.count for arm in study.ARMS}
    assert counts == {
        "L1-1000-P-mis": 30,
        "L1-1000-P-qg": 120,
        "L1-1000-P-ok2": 80,
        "L1-4000-P-mis": 30,
        "L1-4000-P-qg": 120,
        "L1-4000-P-ok2": 80,
        "L1-4000-P-ok4": 80,
        "L2-4000-P-mis": 30,
        "L2-4000-P-qg": 120,
        "L2-4000-P-ok3": 80,
        "L2-4000-P-ok4": 80,
        "L2-1000-P-mis": 30,
        "L2-1000-P-qg": 120,
        "L2-2000-P-mis": 30,
        "L2-2000-P-qg": 30,
        "L1-1000-P-ins": 30,
        "L1-1000-P-mis-main": 30,
        "L1-4000-P-mis-main": 30,
        "L2-4000-P-mis-main": 30,
    }
    assert study.DRAWS == 400
    assert study.ENTRY_DRAWS == 2_000
    assert {entry.name for entry in study.ENTRIES} == {
        "entry-L1-4000-P-ok2",
        "entry-L1-4000-P-ok4",
        "entry-L1-4000-P-qg",
        "entry-L1-4000-P-mis",
        "entry-L2-2000-P-mis",
    }


def test_each_rule_reads_declared_arms() -> None:
    names = {arm.name for arm in study.ARMS}
    for rule in study.RULES:
        assert set(rule.arms) <= names, rule.name
    gated = {rule.name.split()[0] for rule in study.RULES}
    assert gated == {"G1", "G2", "G3", "G4", "B1", "B2", "B3", "B4", "B5", "S6", "c1", "c2"}
    assert [rule.name for rule in study.FALSE_ALARM_RULES] == [
        "G2 L1-1000",
        "G3 L1-1000",
        "G2 L1-4000",
        "G2 L1-4000 P-ok4",
        "G3 L1-4000",
        "B2 L2-4000 P-ok3",
        "B2 L2-4000 P-ok4",
        "B3 L2-4000",
        "B5 L2-1000",
    ]


def test_the_false_alarm_family_passes_at_the_declared_rate() -> None:
    assert study.family_wise_pass(study.FALSE_ALARM_RATE) >= study.FAMILY_LEVEL
    assert study.family_wise_pass(0.02) == pytest.approx(0.962, abs=5e-4)
    # The docstring's table.
    table = {rate: round(study.family_wise_pass(rate), 3) for rate in (0.01, 0.02, 0.03, 0.05)}
    assert table == {0.01: 0.999, 0.02: 0.962, 0.03: 0.752, 0.05: 0.096}
    assert round(study.family_wise_pass(0.02, "gaussian"), 3) == 0.978
    assert round(study.family_wise_pass(0.02, "binomial"), 3) == 0.983


def test_each_cap_is_the_smallest_at_the_gate_level() -> None:
    caps = {count: study.false_alarm_cap(count) for count in (30, 80, 120)}
    assert caps == {30: 3, 80: 5, 120: 7}
    for count, cap in caps.items():
        assert stats.binom.cdf(cap, count, 0.02) >= study.GATE_LEVEL
        assert stats.binom.cdf(cap - 1, count, 0.02) < study.GATE_LEVEL  # one fewer misses it
    assert pytest.approx(0.95 ** (1 / 9)) == study.GATE_LEVEL


def test_detection_and_s6_minimums_keep_the_pilots_bound() -> None:
    assert study.detect_minimum(30) == 21
    assert clopper_pearson_bounds(21, 30)[0] == pytest.approx(0.506, abs=1e-3)


def test_every_rule_declares_its_consequence() -> None:
    assert set(study.CONSEQUENCES) == {rule.name for rule in study.RULES}
    assert "se_ratio_band" in study.CONSEQUENCES["G2 L1-4000"]
    assert "both types" in study.CONSEQUENCES["S6"]
    assert "voids the binary study" in study.CONSEQUENCES["c1 L2-4000"]


def test_the_budget_recomputes() -> None:
    hours = study.budget()
    assert hours["L1-1000-P-ok2"] == pytest.approx(80 * (1.9 * 400 + 3.5) / 3600)
    assert hours["L1-4000-P-ok2"] == pytest.approx(80 * (3.0 * 400 + 10.0) / 3600)
    assert hours["L1-4000-P-ok4"] == pytest.approx(80 * (3.0 * 400 + 10.0) / 3600)
    assert hours["entry-L1-4000-P-ok4"] == pytest.approx(2_000 * 3.0 / 3600)
    assert 115.0 <= hours["total"] <= 135.0
    doubled = study.budget({key: 2 * value for key, value in study.FIT_SECONDS.items()})
    assert doubled["total"] > 1.8 * hours["total"] - 15.0  # the expensive arms dominate


# ---- the scope it will register (review 2, R1) -----------------------------------------------


def test_every_cited_cell_lies_inside_its_familys_scope() -> None:
    for family, kinds in study.CITED_CELLS.items():
        scope = study.REGISTERED_SCOPE[family]
        for cells in kinds.values():
            for arm in cells:
                assert scope.mismatches(study.cell_configuration(arm)) == [], (family, arm)
    # Witnesses: the guard arm and the in-sample SE-ratio cell lie outside.
    binomial = study.REGISTERED_SCOPE["binomial"]
    assert binomial.mismatches(study.cell_configuration("L2-1000-P-qg"))
    for scope in study.REGISTERED_SCOPE.values():
        assert scope.mismatches(study.cell_configuration(study.SE_RATIO_POWER_CELL))


def test_the_cited_cells_are_the_gated_arms() -> None:
    by_kind = {"size": "false_alarm", "power": "detect"}
    for family, kinds in study.CITED_CELLS.items():
        for kind, cells in kinds.items():
            gated = {
                rule.arms[0]
                for rule in study.RULES
                if rule.kind == by_kind[kind] and rule.family == family
            }
            assert set(cells) <= gated, (family, kind)
    cited = {
        arm for kinds in study.CITED_CELLS.values() for cells in kinds.values() for arm in cells
    }
    for rule in study.FALSE_ALARM_RULES:
        assert rule.arms[0] in cited or rule.arms[0] in study.GUARD_ARMS, rule.name
    assert study.RULES_BY_NAME["S6"].arms[0] == study.SE_RATIO_POWER_CELL


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_rows_on_the_registered_scope_would_pass_containment(family: str) -> None:
    from cleverly.validation._interpretation import (
        CalibrationCell,
        StudyCells,
        VerdictEvidence,
        check_scope_containment,
    )

    cells = {
        arm: CalibrationCell(kind, True, study.cell_configuration(arm))  # type: ignore[arg-type]
        for kind, arms in study.CITED_CELLS[family].items()
        for arm in arms
    }
    row = VerdictEvidence(
        instrument="reassignment",
        rule="bias_band",
        rung="L2",
        theory="declared",
        scope=study.REGISTERED_SCOPE[family],
        sentence="declared",
        studies=(StudyCells("learner-assessment-reassignment", tuple(cells)),),
        exact=False,
    )
    assert check_scope_containment(row, cells) == []
    # Witness: a scope one size wider than the cells is refused.
    from dataclasses import replace

    wider = replace(row, scope=replace(row.scope, n_max=8_000))
    assert check_scope_containment(wider, cells)


# ---- seeds -------------------------------------------------------------------------------------


def _declared_seeds() -> list[int]:
    seeds = []
    for arm in study.ARMS:
        if arm.mode != "selected":
            continue
        for index in range(arm.count):
            seeds += [study.sample_seed(arm.block, index), study.fit_seed(arm.block, index)]
    for entry in study.ENTRIES:
        seeds += [study.entry_seed(entry, draw) for draw in range(study.ENTRY_DRAWS)]
    return seeds


def test_seeds_are_distinct_across_blocks_and_streams() -> None:
    declared = [
        study.sample_seed(arm.block, index)
        for arm in study.ARMS
        if arm.mode == "selected"
        for index in range(arm.count)
    ]
    assert len(set(declared)) == len(declared)
    smoke = {study.sample_seed(arm.block, 0, study.SMOKE) for arm in study.ARMS}
    assert not smoke & set(declared)
    entries = [
        study.entry_seed(entry, draw)
        for entry in study.ENTRIES
        for draw in range(study.ENTRY_DRAWS)
    ]
    assert len(set(entries)) == len(entries)
    assert not set(entries) & set(declared)


def test_no_declared_seed_repeats_an_earlier_run(monkeypatch: pytest.MonkeyPatch) -> None:
    assert not [seed for seed in _declared_seeds() if study._prior(seed)]
    # Witness: a range that holds a seed's first hash makes _seed draw again outside it.
    first = study.sample_seed("L1-1000-P-mis", 0)
    monkeypatch.setattr(study, "PRIOR_SEED_RANGES", ((first, first + 1),))
    moved = study.sample_seed("L1-1000-P-mis", 0)
    assert moved != first and not study._prior(moved)


def test_c1_reads_p_mis_own_samples() -> None:
    for arm in study.ARMS:
        if arm.mode == "main":
            twin = study.ARMS_BY_NAME[arm.name.removesuffix("-main")]
            assert (arm.block, arm.count) == (twin.block, twin.count)
    blocks = [arm.block for arm in study.ARMS if arm.mode == "selected"]
    assert len(set(blocks)) == len(blocks)


# ---- rules on synthetic rows -------------------------------------------------------------------


def _reading(estimate: float, lower: float, upper: float, band: tuple[float, float]) -> dict:
    return {
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "band": list(band),
        "carries": True,
        "outside": lower > band[1] or upper < band[0],
    }


def _row(
    index: int = 0, *, bias: float = 0.0, coverage: float = 0.95, ratio: float = 1.0
) -> dict[str, Any]:
    shipped = {
        "bias": _reading(bias, bias - 0.3, bias + 0.3, (-0.2, 0.2)),
        "coverage": _reading(coverage, coverage - 0.03, coverage + 0.03, (0.88, 0.99)),
        "se_ratio": _reading(ratio, ratio - 0.05, ratio + 0.05, (0.85, 1.15)),
    }
    plain = {
        name: {**reading, "lower": reading["estimate"] - 0.01, "upper": reading["estimate"] + 0.01}
        for name, reading in shipped.items()
    }
    for reading in plain.values():
        band = reading["band"]
        reading["outside"] = reading["lower"] > band[1] or reading["upper"] < band[0]
    return {
        "index": index,
        "status": "ok",
        "passed": None,
        "failed_refits": 0,
        "shipped": shipped,
        "plain": plain,
        "extras": {"reference mean, arm 0": 0.3, "reference mean, arm 1": 0.45 + 0.001 * index},
        "sl_weights": None,
    }


def _clean() -> dict[str, list[dict[str, Any]]]:
    rows = {}
    for arm in study.ARMS:
        if arm.pipeline == "P-mis" and arm.mode == "selected":
            rows[arm.name] = [_row(i, bias=1.5) for i in range(arm.count)]
        elif arm.pipeline == "P-ins":
            rows[arm.name] = [_row(i, ratio=0.6) for i in range(arm.count)]
        elif arm.mode == "main":
            rows[arm.name] = [_row(i, bias=0.02) for i in range(arm.count)]
        else:
            rows[arm.name] = [_row(i) for i in range(arm.count)]
    # c2 reads plain fails: give P-qg's R1 fits plain intervals outside on 10 of 120.
    for name in ("L1-1000-P-qg", "L1-4000-P-qg"):
        for row in rows[name][:10]:
            row["plain"]["coverage"].update(lower=0.85, upper=0.87, outside=True)
    return rows


ENTERED = {
    "entry-L1-4000-P-ok2": {"bias": 0.15, "se_ratio": (0.93, 1.0), "enters": True},
    "entry-L1-4000-P-ok4": {"bias": 0.05, "se_ratio": (0.95, 1.02), "enters": True},
    "entry-L1-4000-P-qg": {"bias": 0.0, "se_ratio": (0.9, 0.97), "enters": True},
    "entry-L1-4000-P-mis": {"bias": 3.2, "se_ratio": (0.95, 1.05), "enters": True},
    "entry-L2-2000-P-mis": {"bias": 0.9, "se_ratio": (0.95, 1.05), "enters": True},
}


def test_the_rules_on_clean_rows() -> None:
    out = study.verdicts(_clean(), ENTERED)
    failed = {name: shown for name, shown in out.items() if shown["passed"] is not True}
    assert failed == {}
    assert out["G4 L1-4000"]["reference"] == pytest.approx(3.2)  # from the entry
    assert out["G2 L1-1000"]["cap"] == 5 and out["G3 L1-1000"]["cap"] == 7


def test_a_false_alarm_rule_fails_one_above_its_cap() -> None:
    rows = _clean()
    for row in rows["L1-1000-P-ok2"][:6]:
        row["shipped"]["coverage"].update(lower=0.80, upper=0.86, outside=True)
    shown = study.verdicts(rows, ENTERED)["G2 L1-1000"]
    assert (shown["fails"], shown["cap"], shown["passed"]) == (6, 5, False)
    assert shown["cp"] == clopper_pearson_bounds(6, 80)
    rows["L1-1000-P-ok2"][5]["shipped"]["coverage"].update(lower=0.9, upper=0.95, outside=False)
    assert study.verdicts(rows, ENTERED)["G2 L1-1000"]["passed"] is True


def test_a_false_alarm_counts_what_the_user_sees_including_the_se_ratio() -> None:
    # F2: an SE-ratio fail alone is a user-visible passed is False.
    rows = _clean()
    for row in rows["L1-4000-P-ok4"][:6]:
        row["shipped"]["se_ratio"].update(lower=0.7, upper=0.8, outside=True)
    assert study.verdicts(rows, ENTERED)["G2 L1-4000 P-ok4"]["passed"] is False
    # ... unless the witness's entry shows its true SE ratio outside the band.
    short = {
        **ENTERED,
        "entry-L1-4000-P-ok4": {**ENTERED["entry-L1-4000-P-ok4"], "se_ratio": (0.8, 0.9)},
    }
    shown = study.verdicts(rows, short)["G2 L1-4000 P-ok4"]
    assert shown["passed"] is True and shown["se_ratio_counted"] is False


def test_withheld_and_error_samples_count_against_the_claim() -> None:
    # F3 and F8: a failed refit or an error row is a false alarm and a missed detection.
    rows = _clean()
    for row in rows["L2-4000-P-ok3"][:3]:
        row["failed_refits"] = 1
    for index in range(3, 6):
        rows["L2-4000-P-ok3"][index] = {
            "arm": "L2-4000-P-ok3",
            "index": index,
            "status": "error",
            "error_type": "CapabilityError",
            "message": "reference arm mean at 1",
        }
    shown = study.verdicts(rows, ENTERED)["B2 L2-4000 P-ok3"]
    assert (shown["fails"], shown["withheld"], shown["errors"], shown["passed"]) == (6, 6, 3, False)
    for row in rows["L1-1000-P-mis"][:10]:
        row["failed_refits"] = 2
    detect = study.verdicts(rows, ENTERED)["G1 L1-1000"]
    assert (detect["hits"], detect["passed"]) == (20, False)


def test_an_incomplete_arm_gives_no_verdict() -> None:
    # F9: the cap comes from the declared count, so a missing or repeated row is not scored.
    rows = _clean()
    rows["L1-1000-P-ok2"] = rows["L1-1000-P-ok2"][:79]
    assert study.verdicts(rows, ENTERED)["G2 L1-1000"] == {
        "passed": None,
        "reason": "incomplete: 79 of 80",
    }
    rows = _clean()
    rows["L1-1000-P-mis"] = [*rows["L1-1000-P-mis"][:29], rows["L1-1000-P-mis"][0]]
    shown = study.verdicts(rows, ENTERED)["G1 L1-1000"]
    assert shown == {"passed": None, "reason": "incomplete: 29 of 30, 1 duplicated"}


def test_detection_counts_only_right_signed_fails() -> None:
    rows = _clean()
    for row in rows["L1-1000-P-mis"][:10]:
        row["shipped"]["bias"].update(lower=-0.9, upper=-0.5, estimate=-0.7)  # wrong sign
    out = study.verdicts(rows, ENTERED)
    assert out["G1 L1-1000"]["hits"] == 20
    assert out["G1 L1-1000"]["passed"] is False


def test_keep_needs_a_third_of_the_true_bias() -> None:
    rows = _clean()
    for index, row in enumerate(rows["L2-4000-P-mis"]):
        row["shipped"]["bias"]["estimate"] = 0.35 + 0.001 * index  # mean 0.36, below 1.19 / 3
    assert study.verdicts(rows, ENTERED)["B4 L2-4000"]["passed"] is False
    no_entry = {k: v for k, v in ENTERED.items() if k != "entry-L1-4000-P-mis"}
    shown = study.verdicts(_clean(), no_entry)["G4 L1-4000"]
    assert shown["passed"] is None and "no P-mis reference" in shown["reason"]


def test_c1_shows_its_effect_only_by_failing_detection() -> None:
    rows = _clean()
    assert study.verdicts(rows, ENTERED)["c1 L2-4000"]["passed"] is True
    rows["L2-4000-P-mis-main"] = [_row(i, bias=1.5) for i in range(30)]
    assert study.verdicts(rows, ENTERED)["c1 L2-4000"]["passed"] is False
    # A withheld c1 sample counts as a hit, against the control.
    rows = _clean()
    for row in rows["L2-4000-P-mis-main"][:21]:
        row["failed_refits"] = 1
    assert study.verdicts(rows, ENTERED)["c1 L2-4000"]["passed"] is False


def test_c2_fails_to_fail_when_the_plain_reading_is_quiet() -> None:
    rows = _clean()
    for row in rows["L1-1000-P-qg"][:10]:
        row["plain"]["coverage"].update(lower=0.9, upper=0.95, outside=False)
    assert study.verdicts(rows, ENTERED)["c2 L1-1000"]["passed"] is False


def test_a_witness_that_did_not_enter_withholds_its_rule_and_names_the_claim() -> None:
    entries = {
        **ENTERED,
        "entry-L1-4000-P-ok2": {**ENTERED["entry-L1-4000-P-ok2"], "enters": False},
    }
    shown = study.verdicts(_clean(), entries)
    assert shown["G2 L1-4000"]["passed"] is None
    assert "did not enter" in shown["G2 L1-4000"]["reason"]
    line = study.claims(shown)["continuous"]
    assert line.startswith(
        "the continuous size claim rests on L1-1000-P-ok2, L1-1000-P-qg, L1-4000-P-ok4, "
        "L1-4000-P-qg"
    )
    assert "withheld: L1-4000-P-ok2 (P-ok2 did not enter at n = 4000)" in line
    rows = _clean()
    for row in rows["L2-1000-P-qg"][:8]:
        row["shipped"]["bias"].update(lower=0.25, upper=0.6, outside=True)
    binary = study.claims(study.verdicts(rows, ENTERED))["binary"]
    assert binary == "no binary size claim: L2-1000-P-qg exceeded its cap"


def test_s6_counts_p_ins_readings_below_the_band() -> None:
    rows = _clean()
    assert study.verdicts(rows, ENTERED)["S6"]["passed"] is True
    for row in rows["L1-1000-P-ins"][:10]:
        row["shipped"]["se_ratio"].update(lower=0.9, upper=1.0, outside=False)
    assert study.verdicts(rows, ENTERED)["S6"]["passed"] is False  # 20 of 30 below
    rows = _clean()
    for row in rows["L1-1000-P-ins"][:10]:
        row["failed_refits"] = 1  # withheld: a miss
    assert study.verdicts(rows, ENTERED)["S6"]["below"] == 20


def test_the_entry_rule() -> None:
    rng = np.random.default_rng(3)
    psi = rng.normal(1.0, 0.1, 2_000)
    assert study.entry_status(psi, np.full(2_000, 0.1), 1.0)["enters"] is True
    assert study.entry_status(psi, np.full(2_000, 0.1), 0.96)["enters"] is False  # bias 0.4 SD
    assert study.entry_status(psi, np.full(2_000, 0.06), 1.0)["enters"] is False  # coverage


# ---- printed numbers ---------------------------------------------------------------------------


def test_printed_computes_every_number_the_docs_may_quote() -> None:
    rows = _clean()
    for index, row in enumerate(rows["L2-4000-P-qg"]):
        row["shipped"]["bias"]["estimate"] = -0.1 + 0.001 * (index % 7)
    rows["L2-4000-P-ok3"][0]["passed"] = False
    rows["L2-4000-P-ok3"][0]["sl_weights"] = {"glm": 0.2, "basis": 0.8}
    rows["L2-4000-P-ok3"][1]["sl_weights"] = {"glm": 0.4, "basis": 0.6}
    for row in rows["L2-1000-P-mis"]:
        row["shipped"]["bias"]["estimate"] += 0.01 * row["index"]
    shown = study.printed(rows, ENTERED)
    assert shown["reference_correlation"]["L2-1000-P-mis"] == pytest.approx(1.0)
    assert shown["reference_correlation"]["L2-4000-P-mis"] is None  # a constant reading
    assert set(shown) == {
        "omissions",
        "counts",
        "detection",
        "reference_correlation",
        "pqg_drift_L2",
        "fidelity",
        "sl_weights",
        "se_ratio",
    }
    assert set(shown["omissions"]) == {"P-ok", "binary P-ins"}
    assert shown["counts"]["L2-4000-P-ok3"]["passed_false_as_shipped"] == 1
    assert {"L2-1000-P-mis", "L2-2000-P-mis", "L2-4000-P-mis"} <= set(shown["detection"])
    assert shown["detection"]["L2-2000-P-mis"]["reference"] == pytest.approx(0.9)
    assert shown["detection"]["L2-4000-P-mis"]["mean_fraction"][0] == pytest.approx(1.5 / 1.19)
    assert set(shown["reference_correlation"]) == {
        "L2-4000-P-mis",
        "L2-4000-P-qg",
        "L2-1000-P-mis",
        "L2-1000-P-qg",
        "L2-2000-P-mis",
        "L2-2000-P-qg",
    }
    drift = shown["pqg_drift_L2"]
    assert drift["difference"][0] == pytest.approx(drift["n4000"][0] - drift["n1000"][0])
    assert drift["difference"][1] < drift["difference"][0] < drift["difference"][2]
    assert shown["fidelity"]["L1-4000-P-ok4"]["entry_bias"] == pytest.approx(0.05)
    assert shown["fidelity"]["L2-4000-P-ok3"]["entry_bias"] == pytest.approx(0.053)
    assert shown["sl_weights"]["L2-4000-P-ok3"] == pytest.approx({"glm": 0.3, "basis": 0.7})


# ---- the runner --------------------------------------------------------------------------------


def test_a_cut_last_line_is_dropped_and_repaired(tmp_path: Path) -> None:
    path = tmp_path / "arm.jsonl"
    path.write_text('{"index": 0}\n{"index": 1}\n{"ind')
    assert study._read(path) == [{"index": 0}, {"index": 1}]
    study._repair(path)
    study._append(path, {"index": 2})
    assert study._done(path, "index") == {0, 1, 2}
    path.write_text('{"index": 0}\n{"ind\n{"index": 2}\n')
    with pytest.raises(json.JSONDecodeError):
        study._read(path)  # a bad line before the last one is not a cut


def test_a_raising_task_becomes_an_error_row(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("deterministic")

    monkeypatch.setattr(study, "run_sample", boom)
    arm = study.ARMS_BY_NAME["L2-4000-P-ok3"]
    row = study.guarded_sample(arm, 7)
    assert row == {
        "arm": "L2-4000-P-ok3",
        "index": 7,
        "status": "error",
        "error_type": "ValueError",
        "message": "deterministic",
    }
    assert study.withheld(row) and not study.user_fail(row)


def test_a_resume_under_other_provenance_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(study, "provenance", lambda: {"commit": "a", "versions": {"numpy": "2"}})
    study.write_manifest(tmp_path, 4, ["run"])
    study.write_manifest(tmp_path, 8, ["run", "--jobs", "8"])  # jobs may change
    manifest = json.loads((tmp_path / study.MANIFEST).read_text())
    assert [session["jobs"] for session in manifest["sessions"]] == [4, 8]
    monkeypatch.setattr(study, "provenance", lambda: {"commit": "b", "versions": {"numpy": "2"}})
    with pytest.raises(SystemExit, match="different provenance \\(commit\\)"):
        study.write_manifest(tmp_path, 4, ["run"])


def test_the_provenance_records_commit_versions_and_hashes() -> None:
    record = study.provenance()
    assert set(record) == {"commit", "dirty", "versions", "library_sha256", "module_sha256"}
    assert set(record["module_sha256"]) == set(study.STUDY_MODULES)
    assert {"python", "numpy", "scikit-learn", "cleverly"} <= set(record["versions"])


def test_an_entry_with_an_error_chunk_does_not_enter(tmp_path: Path) -> None:
    entry = study.ENTRIES[0]
    path = tmp_path / f"{entry.name}.jsonl"
    for chunk in range(study.ENTRY_DRAWS // study.ENTRY_CHUNK):
        if chunk == 3:
            row = {"entry": entry.name, "chunk": chunk, "status": "error", "error_type": "E"}
        else:
            row = {"entry": entry.name, "chunk": chunk, "status": "ok", "psi": [0.0], "se": [1.0]}
        study._append(path, row)
    status = study.entry_statuses(tmp_path)[entry.name]
    assert status["enters"] is False and status["bias"] is None


# ---- shards ------------------------------------------------------------------------------------


@pytest.mark.parametrize("shards", [1, 2, 3, 4])
def test_the_shards_partition_the_run_exactly(shards: int) -> None:
    plan = study.shard_plan(shards)
    flat = [task for part in plan for task in part]
    assert len(flat) == len(set(flat))
    assert set(flat) == set(study.all_tasks())
    assert len(flat) == sum(arm.count for arm in study.ARMS) + len(study.ENTRIES) * (
        study.ENTRY_DRAWS // study.ENTRY_CHUNK
    )
    assert study.shard_plan(shards) == plan  # deterministic
    # An arm that an entry gates runs in the shard that runs the entry.
    where = {task: index for index, part in enumerate(plan) for task in part}
    for arm in study.ARMS:
        gate = study._gate_entry(arm)
        if gate is None:
            continue
        homes = {where[("entry", gate.name, chunk)] for chunk in range(20)}
        homes |= {where[("sample", arm.name, index)] for index in range(arm.count)}
        assert len(homes) == 1, arm.name


def test_three_shards_balance_the_declared_seconds() -> None:
    hours = study.shard_hours(3)
    assert sum(hours) == pytest.approx(study.budget()["total"])
    assert max(hours) / min(hours) < 1.02
    assert max(hours) < 45.0  # about 10.5 h on 4 cores at the declared seconds


def _fake_shard(directory: Path, spec: str, files: dict[str, list[dict[str, Any]]]) -> None:
    directory.mkdir()
    manifest = {"study": "x", "provenance": {"commit": "a"}, "shard": spec, "sessions": [{}]}
    (directory / study.MANIFEST).write_text(json.dumps(manifest))
    for name, rows in files.items():
        for row in rows:
            study._append(directory / name, row)


def test_combine_merges_the_shards_and_refuses_a_bad_set(tmp_path: Path) -> None:
    rows = _clean()
    one, two = tmp_path / "s0", tmp_path / "s1"
    _fake_shard(one, "0/2", {"L1-1000-P-mis.jsonl": rows["L1-1000-P-mis"]})
    _fake_shard(two, "1/2", {"L1-1000-P-qg.jsonl": rows["L1-1000-P-qg"]})
    summary = study.combine(tmp_path / "all", [one, two])
    assert summary["rules"]["G1 L1-1000"]["passed"] is True
    assert summary["rules"]["G3 L1-1000"]["passed"] is True
    assert summary["rules"]["G2 L1-1000"]["passed"] is None  # its arm was in neither shard
    manifest = json.loads((tmp_path / "all" / study.MANIFEST).read_text())
    assert [item["shard"] for item in manifest["shards"]] == ["0/2", "1/2"]
    with pytest.raises(SystemExit, match="not 0 to N-1"):
        study.combine(tmp_path / "bad", [one])
    three = tmp_path / "s2"
    _fake_shard(three, "1/2", {"L1-1000-P-mis.jsonl": rows["L1-1000-P-mis"]})
    with pytest.raises(SystemExit, match="comes from both"):
        study.combine(tmp_path / "dup", [one, three])


def test_a_shard_directory_keeps_its_shard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(study, "provenance", lambda: {"commit": "a"})
    study.write_manifest(tmp_path, 4, ["run"], (1, 3))
    with pytest.raises(SystemExit, match="holds shard 1/3, not 2/3"):
        study.write_manifest(tmp_path, 4, ["run"], (2, 3))


def test_three_sharded_runs_combine_to_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The runner end to end with the fits replaced: each shard runs its own part, the entry it
    # gates on included, and combine sees every arm complete.
    clean = _clean()

    def entry(entry: Any, chunk: int) -> dict[str, Any]:
        rng = np.random.default_rng(chunk)
        truth = float(study.laws.truth(entry.law, slope=study.SLOPE))
        psi = (truth + 0.1 * rng.standard_normal(study.ENTRY_CHUNK)).tolist()
        se = [0.1] * study.ENTRY_CHUNK
        return {"entry": entry.name, "chunk": chunk, "status": "ok", "psi": psi, "se": se}

    def sample(arm: Any, index: int) -> dict[str, Any]:
        return {"arm": arm.name, **clean[arm.name][index]}

    def serial(tasks: Any, jobs: int) -> None:
        for function, args, out in tasks:
            study._append(out, function(*args))

    monkeypatch.setattr(study, "guarded_entry", entry)
    monkeypatch.setattr(study, "guarded_sample", sample)
    monkeypatch.setattr(study, "_run_tasks", serial)
    monkeypatch.setattr(study, "provenance", lambda: {"commit": "a"})
    shards = [tmp_path / f"shard{k}" for k in range(3)]
    for k, directory in enumerate(shards):
        study.run(directory, 1, ["run"], (k, 3))
        assert not (directory / "verdicts.json").exists()
    summary = study.combine(tmp_path / "all", shards)
    unsettled = {name: shown for name, shown in summary["rules"].items() if shown["passed"] is None}
    assert unsettled == {}
    # A resume of a finished shard schedules nothing new.
    sizes = {file.name: len(study._read(file)) for file in shards[0].glob("*.jsonl")}
    study.run(shards[0], 1, ["run"], (0, 3))
    assert {file.name: len(study._read(file)) for file in shards[0].glob("*.jsonl")} == sizes
    assert len(json.loads((shards[0] / study.MANIFEST).read_text())["sessions"]) == 2
