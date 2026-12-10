"""The design of the X132 Part C design pilot (plan C section 2.6), before it runs.

Checks the laws' design degrees of freedom and their weighting back to the population, one
record of each cheap group against the shipped code, the groups' counts and seeds, and the
summary's decisions and fallbacks on planted records.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cleverly.validation import _weight_calibration as wc
from tests.studies import _inverse_weight_designs_laws as laws
from tests.studies import inverse_weight_calibration_designs_pilot as pilot


@pytest.mark.parametrize("name", sorted(laws.REPLICATE_LAWS))
def test_each_replicate_law_has_its_declared_design_df(name: str) -> None:
    law = laws.REPLICATE_LAWS[name]
    drawn = laws.replicate_draw(name, 11)
    assert drawn["nu"] == law.nu
    assert drawn["replicates"].multipliers.shape[0] == drawn["A"].size


def test_the_case_control_weights_recover_the_population_prevalence() -> None:
    """Unmatched weights put the outcome share at q0 exactly; the weighted treated share
    falls near the population's (a nonzero witness that the weights reweight)."""
    drawn = laws.case_control_draw("cc-unmatched", 5)
    w = drawn["weights"]
    assert np.average(drawn["case"].astype(float), weights=w) == pytest.approx(
        laws.cc_prevalence(), abs=1e-12
    )
    assert abs(np.mean(drawn["case"]) - laws.cc_prevalence()) > 0.1
    assert drawn["prevalence"] == pytest.approx(laws.cc_prevalence())


def test_the_estimated_prevalence_carries_its_standard_error() -> None:
    drawn = laws.case_control_draw("cc-estimated", 5)
    q = drawn["prevalence"]
    assert drawn["se"] == pytest.approx(np.sqrt(q * (1 - q) / laws.PREVALENCE_SAMPLE))
    matched = laws.case_control_draw("cc-matched", 5)
    assert matched["prevalence"] is None
    assert np.unique(matched["sets"]).size == 500


def test_the_two_phase_law_leaves_phase_two_columns_missing_off_phase_two() -> None:
    frame = laws.two_phase_draw(2_000, 3)
    off = frame["C"] == 0
    assert frame.loc[off, ["W2", "A"]].isna().all().all()
    assert frame.loc[~off, ["W2", "A"]].notna().all().all()
    assert 0.3 < (~off).mean() < 0.55


@pytest.mark.parametrize("group", ["rep-jkn", "rep-brr", "cc-matched", "tp"])
def test_one_record_of_a_group_reads_the_shipped_code(group: str) -> None:
    spec = pilot.GROUPS[group]
    payload = json.loads(pilot.READERS[spec.kind](spec, 0, pilot.SMOKE_STREAM)["payload"])
    forms = dict(pilot.FORMS[spec.kind])
    assert set(payload["forms"]) == set(forms)
    for members in payload["forms"].values():
        assert set(members) == {"propensity[1]", "propensity[0]"}
        assert all(m["tested"] for m in members.values())
    if spec.kind == "replicate":
        assert payload["bands"]["df"] == payload["nu"]
        assert payload["bands"]["reference"] == "replicate_t"
        default = {m["groups"] for m in payload["forms"]["default"].values()}
        coarse = {m["groups"] for m in payload["forms"]["coarse"].values()}
        ceiling = max(2, payload["nu"] // wc.IW_REPLICATE_COARSE)
        assert max(coarse) <= ceiling < min(default)
        assert set(payload["controls"]) == {"null-form"}
    elif spec.kind == "two_phase":
        assert payload["bands"]["reference"] == "normal_two_phase"
        assert set(payload["bands"]["witness"]) == set(pilot.TWO_PHASE_WITNESSES)
        assert set(payload["controls"]) == {"bands-no-sampling-term"}
        control = payload["controls"]["bands-no-sampling-term"]
        assert set(control) == set(pilot.TWO_PHASE_WITNESSES)
        assert payload["bands"]["family"] == 2 + len(pilot.TWO_PHASE_WITNESSES)
        assert payload["family"] == len(payload["slopes"]) + 2
    else:
        assert payload["bands"]["reference"] == "normal_case_control"


def test_the_groups_counts_and_seeds() -> None:
    assert all(spec.keys == 10_000 for spec in pilot.GROUPS.values())
    assert {g for groups in pilot.PARTS.values() for g in groups} == set(pilot.GROUPS)
    seeds = {pilot.sample_seed(pilot.PILOT_STREAM, g, 0) for g in pilot.GROUPS}
    assert len(seeds) == len(pilot.GROUPS)
    assert pilot.sample_seed(pilot.PILOT_STREAM, "tp", 0) != pilot.sample_seed(
        pilot.SMOKE_STREAM, "tp", 0
    )
    every = pilot.shard_chunks(pilot.PARTS["case_control"], None)
    split = [
        c for i in range(1, 4) for c in pilot.shard_chunks(pilot.PARTS["case_control"], (i, 3))
    ]
    assert sorted(every) == sorted(split)


def _member(p: float, design_df: int | None = None) -> dict:
    return {"p": p, "tested": True, "reference": "x", "statistic": 1.0, "df": 9,
            "design_df": design_df, "groups": 10, "omission": None}  # fmt: skip


def _replicate(rng: np.random.Generator, hot_default: float, nu: int = 30) -> dict:
    """One planted replicate key: the default form's treated member below 0.0125 at
    ``hot_default``, the coarse form at its level."""
    forms = {}
    for form, rate in (("default", hot_default), ("coarse", 0.0125)):
        forms[form] = {
            name: _member(0.001 if rng.random() < rate else 0.5, nu)
            for name in ("propensity[1]", "propensity[0]")
        }
    bands = {"p": [0.5, 0.5, 0.001 if rng.random() < 0.03 else 0.5], "family": 3,
             "reference": "replicate_t", "df": nu}  # fmt: skip
    return {"nu": nu, "forms": forms, "bands": bands}


def _records(group: str, payloads: list[dict]) -> pd.DataFrame:
    rows = [
        {"group": group, "replicate": i, "seconds": 0.1, "payload": json.dumps(p)}
        for i, p in enumerate(payloads)
    ]
    return pd.DataFrame(rows)


def test_a_form_at_its_level_ships() -> None:
    rng = np.random.default_rng(1)
    out = pilot.summarize(_records("rep-jkn", [_replicate(rng, 0.0125) for _ in range(10_000)]))
    assert out["decisions"]["replicate member"] == "replicate_f"
    assert out["decisions"]["replicate bands (replicate_t)"] == "tested"
    assert out["stop"] == []


def test_a_twice_too_often_form_falls_back_to_the_next() -> None:
    rng = np.random.default_rng(2)
    out = pilot.summarize(_records("rep-jkn", [_replicate(rng, 0.03) for _ in range(10_000)]))
    assert not out["gates"]["rep-jkn default propensity[1] reference"]["pass"]
    assert out["decisions"]["replicate member"] == "replicate_f_coarse"


def test_bands_above_the_family_ceiling_stay_descriptive() -> None:
    rng = np.random.default_rng(3)
    payloads = [_replicate(rng, 0.0125) for _ in range(10_000)]
    for p in payloads:
        if rng.random() < 0.1:
            p["bands"]["p"][0] = 0.001
    out = pilot.summarize(_records("rep-jkn", payloads))
    assert out["decisions"]["replicate bands (replicate_t)"] == "descriptive"


def test_a_wrong_design_df_stops_the_pilot() -> None:
    rng = np.random.default_rng(4)
    payloads = [_replicate(rng, 0.0125) for _ in range(200)]
    payloads[0]["bands"]["df"] = 29
    out = pilot.summarize(_records("rep-jkn", payloads))
    assert "rep-jkn design degrees of freedom" in out["stop"]


def test_an_untested_share_above_one_percent_stops_the_pilot() -> None:
    rng = np.random.default_rng(5)
    payloads = [_replicate(rng, 0.0125) for _ in range(200)]
    for p in payloads[:5]:
        p["forms"]["default"]["propensity[1]"]["tested"] = False
    out = pilot.summarize(_records("rep-jkn", payloads))
    assert "rep-jkn default tested" in out["stop"]


def test_the_smoke_run_merges_and_summarizes(tmp_path: Path) -> None:
    """One key of every group, through the run, the merge and the summary."""
    for part in pilot.PARTS:
        pilot.run(tmp_path / "run", jobs=1, part=part, count=1, smoke=True)
    frame = pilot.merge(tmp_path / "out", [tmp_path / "run"], 1)
    assert len(frame) == len(pilot.GROUPS)
    decisions = pilot.summarize(frame)["decisions"]
    assert {f"{kind} member" for kind in pilot.PARTS} <= set(decisions)


def _case_control(rng: np.random.Generator, hot_bootstrap: float) -> dict:
    """One planted case-control key: the bootstrap form below 0.0125 at ``hot_bootstrap``,
    the sandwich form at its level."""
    forms = {}
    for form, rate in (("bootstrap", hot_bootstrap), ("sandwich", 0.0125)):
        forms[form] = {
            name: _member(0.001 if rng.random() < rate else 0.5)
            for name in ("propensity[1]", "propensity[0]")
        }
    bands = {"p": [0.5, 0.5, 0.5], "family": 3, "reference": "normal_case_control"}
    return {"forms": forms, "bands": bands}


def test_a_twice_too_often_bootstrap_ships_the_sandwich() -> None:
    rng = np.random.default_rng(6)
    out = pilot.summarize(
        _records("cc-unmatched", [_case_control(rng, 0.03) for _ in range(10_000)])
    )
    assert not out["gates"]["cc-unmatched bootstrap propensity[1] reference"]["pass"]
    assert out["decisions"]["case_control member"] == "case_control_sandwich"


def _two_phase(
    rng: np.random.Generator,
    rate: float,
    slope_se: float = 0.05,
    witness_rate: float = 0.0125,
    square_w1_rate: float | None = None,
) -> dict:
    """One planted two-phase key: its members below 0.0125 at ``rate`` and two calibration
    slopes at 1 with standard error ``slope_se``, and its two band witness rows below 0.0125 at
    ``witness_rate`` (``W1^2`` at ``square_w1_rate`` when it is given)."""
    members = {
        name: _member(0.001 if rng.random() < rate else 0.5)
        for name in ("propensity[1]", "propensity[0]")
    }
    slopes = [{"slope": 1.0, "se": slope_se}, {"slope": 1.0, "se": slope_se}]
    rates = {"W1^2": witness_rate if square_w1_rate is None else square_w1_rate}
    rates["W2^2"] = witness_rate
    witness = {k: 0.001 if rng.random() < r else 0.5 for k, r in rates.items()}
    bands = {
        "p": [0.5, 0.5, *witness.values()],
        "family": 4,
        "reference": "normal_two_phase",
        "witness": witness,
    }
    return {"forms": {"augmented": members}, "slopes": slopes, "family": 4, "bands": bands}


def test_a_two_phase_form_off_its_level_reports_numbers_only() -> None:
    rng = np.random.default_rng(7)
    out = pilot.summarize(_records("tp", [_two_phase(rng, 0.03) for _ in range(10_000)]))
    assert out["decisions"]["two_phase member"] == "numbers_only"
    assert out["stop"] == []


def test_the_two_phase_family_wise_gate_reads_the_slopes() -> None:
    """Members at their level pass; the same members with a slope that finds on every key
    fail the family-wise gate (a nonzero witness that the slopes are counted)."""
    rng = np.random.default_rng(8)
    payloads = [_two_phase(rng, 0.0125) for _ in range(10_000)]
    assert pilot.summarize(_records("tp", payloads))["decisions"]["two_phase member"] == (
        "chi_square_two_phase"
    )
    for p in payloads:
        p["slopes"][0] = {"slope": 0.5, "se": 0.05}
    out = pilot.summarize(_records("tp", payloads))
    assert not out["gates"]["tp augmented family-wise"]["pass"]
    assert out["decisions"]["two_phase member"] == "numbers_only"


def test_a_miscounted_two_phase_family_stops_the_pilot() -> None:
    rng = np.random.default_rng(9)
    payloads = [_two_phase(rng, 0.0125) for _ in range(200)]
    payloads[0]["family"] = 3
    assert "tp family counted" in pilot.summarize(_records("tp", payloads))["stop"]


@pytest.mark.parametrize(("rate", "stops"), [(0.06, False), (0.0125, True)])
def test_a_control_that_cannot_fail_stops_the_pilot(rate: float, stops: bool) -> None:
    rng = np.random.default_rng(10)
    payloads = [_replicate(rng, 0.0125) for _ in range(1_000)]
    for p in payloads[: pilot.CONTROL_KEYS]:
        p["controls"] = {
            "null-form": {
                name: _member(0.001 if rng.random() < rate else 0.5, 30)
                for name in ("propensity[1]", "propensity[0]")
            }
        }
    out = pilot.summarize(_records("rep-jkn", payloads))
    assert ("rep-jkn control null-form" in out["stop"]) is stops


BANDS = "two_phase bands (normal_two_phase, conservative on the propensity's terms)"


@pytest.mark.parametrize(("rate", "decision"), [(0.0125, "tested"), (0.0, "descriptive")])
def test_the_two_phase_bands_ship_only_when_their_witness_rows_are_at_level(
    rate: float, decision: str
) -> None:
    """Bands whose witness rows never reject are conservative, not tested: the reference gate
    on the witness rows reads them, which the family-wise ceiling alone cannot."""
    rng = np.random.default_rng(11)
    payloads = [_two_phase(rng, 0.0125, witness_rate=rate) for _ in range(10_000)]
    out = pilot.summarize(_records("tp", payloads))
    assert out["decisions"][BANDS] == decision
    assert out["stop"] == []


def test_a_two_phase_key_without_its_witness_rows_stops_the_pilot() -> None:
    rng = np.random.default_rng(12)
    payloads = [_two_phase(rng, 0.0125) for _ in range(200)]
    payloads[0]["bands"]["witness"] = {"W2^2": 0.5}
    assert "tp bands witness rows" in pilot.summarize(_records("tp", payloads))["stop"]


def test_a_control_member_without_a_p_value_does_not_fail_the_control() -> None:
    payloads = [{"controls": {"null-form": {"m": {"tested": True, "p": None}}}}]
    assert pilot._control_hits(payloads, "null-form") == [False]


def test_each_witness_row_is_gated_on_its_own() -> None:
    """``W1^2`` at twice the level fails its own gate although the two rows pooled would sit
    within the band (a nonzero witness that the gate is per row)."""
    rng = np.random.default_rng(13)
    payloads = [_two_phase(rng, 0.0125, square_w1_rate=0.025) for _ in range(10_000)]
    out = pilot.summarize(_records("tp", payloads))
    assert not out["gates"]["tp bands witness W1^2 reference"]["pass"]
    assert out["gates"]["tp bands witness W2^2 reference"]["pass"]
    assert out["decisions"][BANDS] == "descriptive"


@pytest.mark.parametrize(("rate", "stops"), [(0.2, False), (0.0125, True)])
def test_a_band_control_that_cannot_fail_stops_the_pilot(rate: float, stops: bool) -> None:
    rng = np.random.default_rng(14)
    payloads = [_two_phase(rng, 0.0125) for _ in range(1_000)]
    for p in payloads[: pilot.CONTROL_KEYS]:
        p["controls"] = {
            "bands-no-sampling-term": {
                name: {"tested": True, "p": 0.001 if rng.random() < rate else 0.5}
                for name in pilot.TWO_PHASE_WITNESSES
            }
        }
    out = pilot.summarize(_records("tp", payloads))
    assert ("tp control bands-no-sampling-term" in out["stop"]) is stops


# ---- the committed result ---------------------------------------------------------------------

P0C = (
    Path(__file__).resolve().parents[1] / "studies" / "inverse_weight_calibration_designs_p0c.json"
)


def test_the_shipped_forms_are_the_committed_pilot_s_decisions() -> None:
    """The run passed every stop gate, and each member form and band form in the code is the
    one its committed summary chose, so a switch cannot drift from the evidence."""
    from cleverly.sensitivity import _balance_bands as bb

    summary = json.loads(P0C.read_text(encoding="utf-8"))
    assert summary["stop"] == []
    decisions = summary["decisions"]
    members = {"replicate": wc._REPLICATE_FORM, "case_control": wc._CASE_CONTROL_FORM}
    members["two_phase"] = wc._TWO_PHASE_FORM
    for kind, form in members.items():
        shipped = "descriptive" if decisions[f"{kind} member"] == "numbers_only" else "gated"
        assert form == shipped, kind
    for kind, described in pilot.BAND_REFERENCES.items():
        reference = described.split(",")[0]
        assert bb.DESIGN_BAND_FORMS[reference] == decisions[f"{kind} bands ({described})"], kind
