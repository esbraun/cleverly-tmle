"""The declared design of the X130 Part A3 study of the ``reassignment`` check, before any run.

The arms, counts, caps and budget are checked against plan A3 (rev A3-6) section 8, and each rule
of :mod:`tests.studies.learner_assessment_reassignment` is checked on synthetic rows, with a
witness that the rule can fail.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy import stats

from tests.studies import learner_assessment_reassignment as study
from tests.studies._learner_assessment_rules import clopper_pearson_bounds

# ---- counts, caps and budget -------------------------------------------------------------------


def test_the_arms_are_section_8s() -> None:
    counts = {arm.name: arm.count for arm in study.ARMS}
    assert counts == {
        "L1-1000-P-mis": 30,
        "L1-1000-P-qg": 60,
        "L1-1000-P-ok2": 80,
        "L1-4000-P-mis": 30,
        "L1-4000-P-qg": 60,
        "L1-4000-P-ok2": 40,
        "L2-4000-P-mis": 30,
        "L2-4000-P-qg": 60,
        "L2-4000-P-ok3": 80,
        "L2-4000-P-ok4": 80,
        "L2-1000-P-mis": 30,
        "L2-1000-P-qg": 30,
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
        "entry-L1-4000-P-qg",
        "entry-L1-4000-P-mis",
    }


def test_each_rule_reads_declared_arms() -> None:
    names = {arm.name for arm in study.ARMS}
    for rule in study.RULES:
        assert set(rule.arms) <= names, rule.name
    gated = {rule.name.split()[0] for rule in study.RULES}
    assert gated == {"G1", "G2", "G3", "G4", "B1", "B2", "B3", "B4", "B5", "S6", "c1", "c2"}


def test_the_caps_pass_at_the_declared_rate_and_are_the_smallest() -> None:
    caps = {count: study.false_alarm_cap(count) for count in (30, 40, 60, 80)}
    assert caps == {30: 2, 40: 3, 60: 4, 80: 4}
    for count, cap in caps.items():
        assert stats.binom.cdf(cap, count, 0.03) >= 0.9
        assert stats.binom.cdf(cap - 1, count, 0.03) < 0.9  # witness: one fewer fails the level


def test_detection_and_s6_minimums_keep_the_pilots_bound() -> None:
    assert study.DETECT_MIN == {30: 21}
    assert clopper_pearson_bounds(21, 30)[0] == pytest.approx(0.506, abs=1e-3)
    assert study.S6_MIN == 21


def test_the_budget_recomputes() -> None:
    """Section 8's budget, about 85 CPU-h, from the per-fit seconds the pilot measured."""
    hours = study.budget()
    assert hours["L1-1000-P-ok2"] == pytest.approx(80 * (1.9 * 400 + 3.5) / 3600)
    assert hours["L1-4000-P-ok2"] == pytest.approx(40 * (3.0 * 400 + 10.0) / 3600)
    assert hours["entry-L1-4000-P-ok2"] == pytest.approx(2_000 * 3.0 / 3600)
    assert 70.0 <= hours["total"] <= 95.0
    doubled = study.budget({key: 2 * value for key, value in study.FIT_SECONDS.items()})
    assert doubled["total"] > 1.8 * hours["total"] - 10.0  # the expensive arms dominate


# ---- seeds -------------------------------------------------------------------------------------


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


def _row(*, bias: float = 0.0, coverage: float = 0.95, ratio: float = 1.0) -> dict[str, Any]:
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
    return {"shipped": shipped, "plain": plain}


def _clean() -> dict[str, list[dict[str, Any]]]:
    rows = {}
    for arm in study.ARMS:
        if arm.pipeline == "P-mis":
            rows[arm.name] = [_row(bias=1.5) for _ in range(arm.count)]
        elif arm.pipeline == "P-ins":
            rows[arm.name] = [_row(ratio=0.6) for _ in range(arm.count)]
        else:
            rows[arm.name] = [_row() for _ in range(arm.count)]
    for arm in study.ARMS:
        if arm.mode == "main":
            rows[arm.name] = [_row(bias=0.02) for _ in range(arm.count)]
    return rows


ENTERED = {
    "entry-L1-4000-P-ok2": {"bias": 0.15, "se_ratio": (0.93, 1.0), "enters": True},
    "entry-L1-4000-P-qg": {"bias": 0.0, "se_ratio": (0.9, 0.97), "enters": True},
    "entry-L1-4000-P-mis": {"bias": 3.2, "se_ratio": (0.95, 1.05), "enters": True},
}


def test_the_rules_on_clean_rows() -> None:
    rows = _clean()
    # c2 reads plain fails: give P-qg's R1 fits plain intervals outside on 6 of 60.
    for name in ("L1-1000-P-qg", "L1-4000-P-qg"):
        for row in rows[name][:6]:
            row["plain"]["coverage"].update(lower=0.85, upper=0.87, outside=True)
    out = study.verdicts(rows, ENTERED)
    failed = {name: shown for name, shown in out.items() if shown["passed"] is not True}
    assert failed == {}
    assert out["G4 L1-4000"]["reference"] == pytest.approx(3.2)  # from the entry


def test_a_false_alarm_rule_fails_one_above_its_cap() -> None:
    rows = _clean()
    for row in rows["L1-1000-P-ok2"][:5]:
        row["shipped"]["coverage"].update(lower=0.80, upper=0.86, outside=True)
    assert study.verdicts(rows, ENTERED)["G2 L1-1000"] == {
        "fails": 5,
        "of": 80,
        "cap": 4,
        "cp": clopper_pearson_bounds(5, 80),
        "passed": False,
    }
    rows["L1-1000-P-ok2"][4]["shipped"]["coverage"]["carries"] = False  # no verdict, no fail
    assert study.verdicts(rows, ENTERED)["G2 L1-1000"]["passed"] is True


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
    no_entry = {k: v for k, v in ENTERED.items() if not k.endswith("P-mis")}
    assert study.verdicts(_clean(), no_entry)["G4 L1-4000"]["passed"] is None


def test_c1_shows_its_effect_only_by_failing_detection() -> None:
    rows = _clean()
    assert study.verdicts(rows, ENTERED)["c1 L2-4000"]["passed"] is True
    rows["L2-4000-P-mis-main"] = [_row(bias=1.5) for _ in range(30)]
    assert study.verdicts(rows, ENTERED)["c1 L2-4000"]["passed"] is False


def test_c2_fails_to_fail_when_the_plain_reading_is_quiet() -> None:
    assert study.verdicts(_clean(), ENTERED)["c2 L1-1000"]["passed"] is False


def test_a_witness_that_did_not_enter_withholds_its_rule() -> None:
    entries = {
        **ENTERED,
        "entry-L1-4000-P-ok2": {**ENTERED["entry-L1-4000-P-ok2"], "enters": False},
    }
    shown = study.verdicts(_clean(), entries)["G2 L1-4000"]
    assert shown["passed"] is None
    assert "did not enter" in shown["reason"]


def test_s6_counts_only_witnesses_whose_entry_ratio_is_inside_the_band() -> None:
    rows = _clean()
    assert study.verdicts(rows, ENTERED)["S6"]["passed"] is True
    for row in rows["L1-4000-P-ok2"][:4]:
        row["shipped"]["se_ratio"].update(lower=0.7, upper=0.8, outside=True)
    assert study.verdicts(rows, ENTERED)["S6"]["passed"] is False  # 4 of 40, cap 3
    short = {
        **ENTERED,
        "entry-L1-4000-P-ok2": {**ENTERED["entry-L1-4000-P-ok2"], "se_ratio": (0.8, 0.9)},
    }
    shown = study.verdicts(rows, short)["S6"]
    assert shown["passed"] is True
    assert shown["counts"]["L1-4000-P-ok2"]["counted"] is False
    rows = _clean()
    for row in rows["L1-1000-P-ins"][:10]:
        row["shipped"]["se_ratio"].update(lower=0.9, upper=1.0, outside=False)
    assert study.verdicts(rows, ENTERED)["S6"]["passed"] is False  # 20 of 30 below


def test_the_entry_rule() -> None:
    rng = np.random.default_rng(3)
    psi = rng.normal(1.0, 0.1, 2_000)
    assert study.entry_status(psi, np.full(2_000, 0.1), 1.0)["enters"] is True
    assert study.entry_status(psi, np.full(2_000, 0.1), 0.96)["enters"] is False  # bias 0.4 SD
    assert study.entry_status(psi, np.full(2_000, 0.06), 1.0)["enters"] is False  # coverage
