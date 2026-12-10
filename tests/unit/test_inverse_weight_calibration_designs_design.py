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
    assert abs(np.mean(drawn["case"]) - laws.cc_prevalence()) > 0.2
    assert drawn["prevalence"] == pytest.approx(laws.cc_prevalence())


def test_the_estimated_prevalence_carries_its_standard_error() -> None:
    drawn = laws.case_control_draw("cc-estimated", 5)
    q = drawn["prevalence"]
    assert drawn["se"] == pytest.approx(np.sqrt(q * (1 - q) / 5_000))
    matched = laws.case_control_draw("cc-matched", 5)
    assert matched["prevalence"] is None
    assert np.unique(matched["sets"]).size == 500


def test_the_two_phase_law_leaves_phase_two_columns_missing_off_phase_two() -> None:
    frame = laws.two_phase_draw(2_000, 3)
    off = frame["C"] == 0
    assert frame.loc[off, ["W2", "A"]].isna().all().all()
    assert frame.loc[~off, ["W2", "A"]].notna().all().all()
    assert 0.3 < (~off).mean() < 0.55


@pytest.mark.parametrize("group", ["rep-jkn", "rep-brr", "cc-matched"])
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
    ``hot_default``, the floor-40 form at its level."""
    forms = {}
    for form, rate in (("default", hot_default), ("floor-40", 0.0125)):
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
    assert out["decisions"]["replicate member"] == "replicate_f_floor_40"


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
