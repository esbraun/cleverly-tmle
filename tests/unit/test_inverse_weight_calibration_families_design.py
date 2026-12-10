"""The design of the X132 Part C pilot P0-C (plan C section 5.2), before it runs.

Checks the oracle survival law's crude censoring hazard against a simulation of the engine's tie
rule, the variants' calibrated properties (the heavy law's weight tail, the floor law's floored
share), the stand-in record against a fit's shapes, one record of each cheap group, the groups'
counts and gates, and the summary's decisions on planted records.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.studies import _inverse_weight_families_laws as laws
from tests.studies import inverse_weight_calibration_families_pilot as pilot


def test_the_crude_censoring_hazard_is_the_engine_s_tie_rule() -> None:
    """One covariate pattern with large hazards, 400,000 units: the share censored in each of
    the first cells among those at risk there matches ``lambda``; the net hazard ``1 - exp(-c
    delta)`` and the share with event rows left in the risk set do not (mutation controls)."""
    rng = np.random.default_rng(7)
    n, h, c = 400_000, 8.0, 6.0
    t = rng.exponential(1.0 / h, size=n)
    cens = rng.exponential(1.0 / c, size=n)
    t_cell, c_cell = laws._cells(t), laws._cells(cens)
    event = (t_cell < c_cell) | ((t_cell == c_cell) & (t <= cens))
    cell = np.where(event, t_cell, c_cell)
    q = 1.0 - np.exp(-(h + c) * laws.CELL)
    lam = (c * q / (h + c)) / (1.0 - h * q / (h + c))
    net = 1.0 - np.exp(-c * laws.CELL)
    kept_events = c * q / (h + c)
    for j in range(1, 4):
        at_risk = (cell >= j) & ~((cell == j) & event)
        share = float(np.mean(~event[at_risk] & (cell[at_risk] == j)))
        se = np.sqrt(lam * (1 - lam) / at_risk.sum())
        assert abs(share - lam) < 4 * se
    assert abs(net - lam) > 8 * se
    assert abs(kept_events - lam) > 8 * se


def test_the_heavy_law_has_the_plan_s_weight_tail() -> None:
    tails = [
        laws.weight_tail(laws.survival_draw("heavy", 4_000, seed), laws.survival_floor(4_000))
        for seed in range(5)
    ]
    assert np.median(tails) > 50


def test_the_floor_law_binds_on_a_few_percent_of_the_known_rows() -> None:
    from cleverly.sensitivity import _balance_time_ipcw as ipcw
    from cleverly.sensitivity import balance_time as bt

    drawn = laws.survival_draw("floor", 2_000, 1)
    record = laws.oracle_survival(drawn, 1).record
    assert record.weight_floor == laws.SURVIVAL_LAWS["floor"].floor
    common = {
        "time": drawn["time"],
        "event": drawn["event"].astype(float),
        "arm": record.arm,
        "treatment": "A",
        "arm_labels": ("0", "1"),
        "p1": record.p1,
        "retention_before": record.retention_before,
        "retention_at_time": record.retention_at_time,
        "weight_floor": record.weight_floor,
        "horizons": laws.HORIZONS,
    }
    rows, _ = bt.continuous_cells(baseline=drawn["x"], names=laws.BASELINE, **common)
    candidates = ipcw._ipcw_candidates(
        rows,
        covariates=[(name, drawn["x"][:, i]) for i, name in enumerate(laws.BASELINE)],
        retention_at_time_other=record.retention_at_time_other,
        **common,
    )
    joint = max(c.form.share for c in candidates if c.kind == "joint")
    assert 0.02 < joint <= ipcw.FLOORED_SHARE_LIMIT


def test_the_stand_in_record_has_a_fit_s_shapes() -> None:
    drawn = laws.survival_draw("ties", 500, 3)
    record = laws.oracle_survival(drawn, 3).record
    n = drawn["arm"].size
    assert record.retention_before.shape == (2, n, len(laws.HORIZONS))
    assert record.retention_at_time.shape == record.retention_at_time_other.shape == (n,)
    assert record.censoring_steps.omega is not None
    assert laws.oracle_survival(drawn, 3, cap=False).record.censoring_steps.omega is None
    # Ties: some cells hold more than one observed time.
    assert np.unique(drawn["time"]).size < n


@pytest.mark.parametrize("group", ["cs-ties", "band-censor"])
def test_one_record_of_a_group_reads_the_shipped_code(group: str) -> None:
    spec = pilot.GROUPS[group]
    reader = pilot.READERS[spec.kind]
    payload = json.loads(reader(spec, 0, pilot.SMOKE_STREAM)["payload"])
    assert payload["family"] > 0
    if spec.kind == "survival":
        assert {"propensity[treated]", "cumulative[control]"} <= set(payload["members"])
    else:
        assert payload["reference"] == "randomization_ipcw"
        assert set(payload["any"]) == {"confounding", "joint", "censoring"}


def test_the_groups_counts_and_seeds() -> None:
    assert pilot.GROUPS["cs-heavy"].keys == 2_500 * pilot.CS_FAMILY
    assert all(pilot.GROUPS[g].keys == 10_000 for g in ("med-S", "cs-ties", "band-floor"))
    seeds = {pilot.sample_seed(pilot.PILOT_STREAM, g, 0) for g in pilot.GROUPS}
    assert len(seeds) == len(pilot.GROUPS)
    assert pilot.sample_seed(pilot.PILOT_STREAM, "cs-ties", 0) != pilot.sample_seed(
        pilot.SMOKE_STREAM, "cs-ties", 0
    )
    every = pilot.shard_chunks(pilot.PARTS["survival"], None)
    split = [c for i in range(1, 4) for c in pilot.shard_chunks(pilot.PARTS["survival"], (i, 3))]
    assert sorted(every) == sorted(split)


def _record(group: str, payload: dict) -> dict:
    return {"group": group, "replicate": 0, "payload": json.dumps(payload)}


def test_the_summary_decides_from_planted_records() -> None:
    """A reference at its level passes; a twice-too-often one fails and falls back."""
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(10_000):
        hot = rng.random() < 0.0125
        members = {
            "compatibility[0]": {"p": 0.001 if hot else 0.5, "tested": True, "finding": False,
                                 "below_level": False},
        }  # fmt: skip
        rows.append(
            _record("med-S", {"family": 18, "members": members, "any": rng.random() < 0.04})
        )
    for _ in range(10_000):
        hot = rng.random() < 0.025
        members = {
            "cumulative[treated]": {"p": 0.001 if hot else 0.5, "tested": True, "finding": hot},
        }
        rows.append(
            _record(
                "cs-ties",
                {"members": members, "any": hot, "pairs": 1, "weight_p99": 10.0, "family": 4},
            )
        )
    frame = pd.DataFrame(rows)
    out = pilot.summarize(frame)
    assert out["gates"]["med-S compatibility[0] at 0.0125"]["pass"]
    assert out["decisions"]["compatibility reference"] == "chi_square_sandwich"
    assert not out["gates"]["cs-ties cumulative[treated] at 0.0125"]["pass"]
    assert "cs-ties cumulative[treated] at 0.0125" in out["stop"]


def _band(
    rng: np.random.Generator,
    joint: float,
    censoring: float,
    confounding: float = 0.0,
    hit_p: float = 0.0005,
) -> dict:
    """One planted band key: each kind's family-wise finding at its given rate, and the
    p-values behind it (``hit_p`` on one row of a kind that finds)."""
    rows = []
    found = {}
    for kind, k, rate in (("confounding", 3, confounding), ("joint", 9, joint),
                          ("censoring", 18, censoring)):  # fmt: skip
        hit = rng.random() < rate
        found[kind] = hit
        ps = [0.5] * k
        if hit:
            ps[0] = hit_p
        rows += [{"diagnostic": kind, "p": p, "banded": True, "exposure": "A",
                  "history": "", "covariate": f"x{i}"} for i, p in enumerate(ps)]  # fmt: skip
    return {
        "family": 30,
        "tested": {"confounding": 3, "joint": 9, "censoring": 18},
        "any": found,
        "rows": rows,
    }


def test_the_band_gates_hold_each_kind_to_its_share() -> None:
    """Joint rows at four times their Bonferroni share (0.015) fail and fall back; censoring
    rows at their share pass; the stop gate reads the family that ships."""
    rng = np.random.default_rng(2)
    rows = [_record("band-censor", _band(rng, 0.06, 0.03)) for _ in range(10_000)]
    out = pilot.summarize(pd.DataFrame(rows))
    assert not out["gates"]["band-censor family-wise joint"]["pass"]
    assert out["gates"]["band-censor family-wise censoring"]["pass"]
    assert out["decisions"]["band form, joint rows"] == "descriptive"
    assert out["decisions"]["band form, censoring rows"] == "gated"
    assert out["gates"]["band-censor family-wise shipped"]["pass"]
    assert out["stop"] == []


def test_a_kind_that_fails_on_one_law_falls_back() -> None:
    rng = np.random.default_rng(3)
    rows = [_record("band-floor", _band(rng, 0.015, 0.03)) for _ in range(10_000)]
    rows += [_record("band-censor", _band(rng, 0.06, 0.03)) for _ in range(10_000)]
    out = pilot.summarize(pd.DataFrame(rows))
    assert out["gates"]["band-floor family-wise joint"]["pass"]
    assert out["decisions"]["band form, joint rows"] == "descriptive"


def test_the_shipped_family_stop_gate_reads_the_confounding_rows_alone() -> None:
    """Both kinds fall back, so three confounding rows ship at 0.05/3. A planted p-value of
    0.01 lies below 0.05/3 but not below 0.05/30, so the gate reads the shipped level: in 15%
    of keys (three times 0.05) it stops the study."""
    rng = np.random.default_rng(4)
    rows = [_record("band-censor", _band(rng, 0.2, 0.3, 0.15, hit_p=0.01)) for _ in range(10_000)]
    out = pilot.summarize(pd.DataFrame(rows))
    assert out["decisions"]["band form, joint rows"] == "descriptive"
    assert out["decisions"]["band form, censoring rows"] == "descriptive"
    assert "band-censor family-wise shipped" in out["stop"]


def _cl(tail: float, chi_tail: float) -> dict:
    regime = {
        "tested": True,
        "exact_q": 10.0,
        "endpoint_q": 30.0,
        "chi_square_q": 9.0,
        "exact_mean": 3.0,
        "endpoint_mean": 9.0,
        "endpoint_tail": tail,
        "chi_square_tail": chi_tail,
        "level": 0.003125,
        "max_hazard": 0.5,
    }
    return {"family": 16, "regimes": {"0": regime}, "seconds_fit": 1.0}


@pytest.mark.parametrize(
    ("tail", "chi_tail", "decision"),
    [
        (0.003, 0.0, "endpoint"),
        (0.0001, 0.0035, "chi_square"),
        (0.0001, 0.0062, "no_p_value"),
    ],
)
def test_the_cl_decision_reads_each_form_s_size_under_the_exact_null(
    tail: float, chi_tail: float, decision: str
) -> None:
    """A conservative endpoint falls to the chi-square only when its size holds; one twice
    too large does not pass (review P0-C, B2)."""
    out = pilot.summarize(pd.DataFrame([_record("cl-ref", _cl(tail, chi_tail))]))
    assert out["decisions"]["longitudinal above the cap"] == decision
    assert out["stop"] == []


def test_one_regime_in_five_above_one_and_a_half_times_its_level_fails_the_cl_gate() -> None:
    """The mean size passes, but 20% of the regimes run at 1.9 times their level."""
    regimes = [_cl(0.002, 0.002)["regimes"]["0"] for _ in range(8)]
    regimes += [_cl(0.006, 0.006)["regimes"]["0"] for _ in range(2)]
    payload = {"family": 16, "regimes": {str(i): r for i, r in enumerate(regimes)},
               "seconds_fit": 1.0}  # fmt: skip
    out = pilot.summarize(pd.DataFrame([_record("cl-ref", payload)]))
    gate = out["gates"]["cl-ref endpoint size under the exact null"]
    assert 0.4 * 0.003125 <= gate["tail"] <= 1.5 * 0.003125
    assert gate["share_above"] == pytest.approx(0.2)
    assert out["decisions"]["longitudinal above the cap"] == "no_p_value"
