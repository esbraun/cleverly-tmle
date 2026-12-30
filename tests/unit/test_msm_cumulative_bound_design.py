"""The design of ``msm-cumulative-bound``: its truths, its gates, its pilot and its run.

Each gate is shown a stream that passes and one that fails for the reason the gate names.  The study
itself is not run here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import betabinom, binom

from cleverly.exceptions import DataError
from tests.canonical import property_smoke
from tests.studies import _msm_cumulative_bound_law as law
from tests.studies import canonical_msm_cumulative_bound as declared
from tests.studies import msm_cumulative_bound as study
from tests.studies import msm_cumulative_bound_pilot as pilot
from tests.studies import msm_cumulative_bound_properties as properties
from tests.unit.test_study_provenance import _required_from


def test_truth() -> None:
    for key in law.STREAMS:
        np.testing.assert_allclose(
            list(law.truth(key, 80).values()), list(law.truth(key).values()), atol=1e-8, rtol=0
        )
    assert law.truth("C1")["always:S1"] == pytest.approx(0.210736, abs=1e-6)
    assert law.truth("E1")["dose"] == pytest.approx(0.109130, abs=1e-6)
    assert law.truth("C7")["W"] == pytest.approx(0.10950, abs=1e-5)
    assert law.truth("C8")["W"] == pytest.approx(0.08953, abs=1e-5)
    assert law.truth("Mix")["always"] == 0.024


def test_no_two_draws_share_a_seed() -> None:
    phases = (0, study.PILOT, study.DECLARED, 3, study.SMOKE)
    seen = [
        tuple(seed.entropy)
        for key in law.STREAMS
        for phase in phases
        for index in (0, 1)
        for seed in law.seeds(key, phase, index)
    ]
    assert len(set(seen)) == len(seen)


# ---- the gates ----------------------------------------------------------------------------------


def _rows(key: str, draws: int, phase: int = study.DECLARED, **shares: float) -> pd.DataFrame:
    """Draws of a stream split among the groups of the rule, with the coverage of both fits.

    ``caught``, ``added`` and ``reach_only`` are shares of all draws, and the rest is ``neither``.
    ``hit`` and ``reference`` are the coverages, ``hit_caught`` that of the withheld draws, and
    ``lost`` the share of draws where only the small bound covers when ``hit`` is not given.
    """
    rng = np.random.default_rng(1)
    edges = np.cumsum([shares.get(name, 0.0) for name in ("caught", "added", "reach_only")])
    u = rng.permutation((np.arange(draws) + 0.5) / draws)
    caught, added, reach_only = u < edges[0], (u >= edges[0]) & (u < edges[1]), u >= edges[1]
    reach_only &= u < edges[2]

    def cover(group: np.ndarray, rate: float) -> np.ndarray:
        """Exactly this share of the group, spread over the stream."""
        out = np.zeros(draws, bool)
        members = np.flatnonzero(group)
        ranks = (np.arange(len(members)) * 0.6180339887498949) % 1.0
        out[members[np.argsort(ranks)[: round(rate * len(members))]]] = True
        return out

    reference = cover(np.ones(draws, bool), shares.get("reference", 0.95))
    if "lost" in shares:
        hit = reference & ~cover(reference, shares["lost"])
    else:
        hit = cover(caught, shares.get("hit_caught", 0.8))
        for group in (added, reach_only, ~(caught | added | reach_only)):
            hit |= cover(group, shares.get("hit", 0.95))
    status = np.where(caught, study.TRUNCATED, "influence_curve")
    code = np.where(caught, "10111100-", "11001100-")
    shared = {
        "stream": key,
        "replicate": np.arange(draws),
        "n": law.size(key),
        "truth": 0.0,
        "psi": rng.normal(size=draws),
        "se": 1.0,
        **dict.fromkeys(study.RECORD_COLUMNS, 0),
        "phase": phase,
        "eligible": 1,
    }
    bounded = {
        **shared,
        "arm": "bounded",
        "covered": hit.astype(int),
        "ratio": np.where(caught | added, 0.9, 1.0),
        "reach": np.where(caught | reach_only, 1.0, 0.1),
        "status": status,
        "before": "influence_curve",
        "shown": (~caught).astype(int),
        "terms": [json.dumps({"t": text[:6] + "000"}) for text in code],
    }
    opened = {
        **shared,
        "arm": "open",
        "covered": reference.astype(int),
        "ratio": 1.0,
        "reach": 0.0,
        "status": "influence_curve",
        "before": "influence_curve",
        "shown": 1,
        "terms": "{}",
    }
    return pd.concat([pd.DataFrame(bounded), pd.DataFrame(opened)], ignore_index=True)


#: The shares that the design review computed for one stream of each kind.
GOOD: dict[str, dict[str, float]] = {
    "C4": {"caught": 1.0, "reference": 0.9453, "hit_caught": 0.8244},
    "I8": {"caught": 1.0, "reference": 0.9437, "hit_caught": 0.53},
    "S1": {"reference": 0.951, "lost": 0.0},
    "O": {"reference": 0.943, "lost": 0.001},
    "E1": {"caught": 0.578, "reach_only": 0.10, "hit": 0.9346, "reference": 0.9418},
    "Mix": {"caught": 0.625, "added": 0.3504, "hit": 0.9125, "hit_caught": 0.89},
}


def _kind(key: str) -> str:
    """The stream of :data:`GOOD` that stands for ``key``."""
    if key in GOOD:
        return key
    return {"C": "C4", "E": "E1", "S": "S1", "N": "S1"}[key[0]]


def _verdicts(key: str, **change: Any) -> dict[str, str]:
    table = study.gate_table(_rows(key, **{"draws": study.draws(key), **GOOD[key], **change}))
    return dict(zip(table["gate"], table["verdict"], strict=True))


@pytest.mark.parametrize("key", list(GOOD))
def test_every_gate_passes_on_a_stream_that_behaves(key: str) -> None:
    verdicts = _verdicts(key)
    assert list(verdicts) == [gate.name for gate in study.gates(key)]
    assert set(verdicts.values()) == {"pass"}


@pytest.mark.parametrize(
    ("key", "change", "red"),
    [
        ("C4", {"caught": 0.985}, {"withheld"}),
        ("C4", {"reference": 0.92}, {"reference"}),
        ("C4", {"hit_caught": 0.90}, {"miss"}),
        ("C4", {"caught": 0.0}, {"withheld", "reference", "miss"}),
        ("S1", {"caught": 0.015}, {"shown"}),
        ("S1", {"reference": 0.92}, {"coverage"}),
        ("O", {"lost": 0.02, "reference": 0.97}, {"retained"}),
        ("E1", {"caught": 0.62}, {"shown", "coverage", "reference"}),
        ("E1", {"caught": 0.1}, {"withheld"}),
        ("E1", {"hit": 0.89}, {"coverage"}),
        ("E1", {"reference": 0.92}, {"reference"}),
        ("Mix", {"added": 0.30}, {"added", "added_coverage"}),
        ("Mix", {"caught": 0.64, "added": 0.345}, {"shown", "shown_coverage"}),
        ("Mix", {"hit": 0.895}, {"shown_coverage", "added_coverage"}),
    ],
)
def test_each_gate_turns_red_for_the_reason_it_names(
    key: str, change: dict[str, float], red: set[str]
) -> None:
    """Too few draws of a group fail its count and every gate that reads its first draws."""
    assert {name for name, verdict in _verdicts(key, **change).items() if verdict == "red"} == red


def test_the_critical_counts_are_the_smallest_at_half_a_percent() -> None:
    held = [gate for key in law.STREAMS for gate in study.gates(key) if gate.null is not None]
    assert held
    for gate in held:
        above = binom.sf([gate.minimum - 1, gate.minimum - 2], gate.n, gate.null)
        assert above[0] <= 0.005 < above[1], gate


def test_a_gate_reads_the_first_draws_and_refuses_a_contradiction() -> None:
    gate = study.Gate("g", "bounded", "shown", "hit", 100, 95, 0.99, 0.5, 0.90)

    def read(events: list[bool]) -> dict[str, Any]:
        return gate.read(pd.DataFrame({"shown": True, "hit": events}))

    assert read([True] * 95 + [False] * 5)["verdict"] == "pass"
    assert read([False] * 6 + [True] * 1_000)["verdict"] == "red"
    assert read([True] * 99)["verdict"] == "red"
    late = read([True] * 100 + [False] * 12)
    assert late["conflict"] and late["verdict"] == "red"


def test_the_order_of_the_rows_changes_nothing() -> None:
    rows = _rows("E1", study.draws("E1"), **GOOD["E1"])
    mixed = rows.sample(frac=1.0, random_state=3, ignore_index=True)
    pd.testing.assert_frame_equal(study.gate_table(rows), study.gate_table(mixed))
    pd.testing.assert_frame_equal(study.reading_table(rows), study.reading_table(mixed))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("phase", study.PILOT, "mixes phases"),
        ("replicate", 1, "repeats a draw"),
        ("arm", "open", "repeats a draw"),
        ("ratio", 0.9, "status"),
        ("shown", 0, "status"),
        ("status", study.TRUNCATED, "status"),
    ],
)
def test_the_tables_refuse_rows_that_are_no_stream(column: str, value: Any, message: str) -> None:
    rows = _rows("E1", 200, reach_only=1.0)
    study.pairs(rows, "E1")
    rows.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        study.gate_table(rows)


def test_the_readings_split_the_shown_draws() -> None:
    table = study.reading_table(_rows("Mix", study.draws("Mix"), **GOOD["Mix"]))
    part = table.loc[table["part"] == "all"].set_index("group")
    assert part.loc[["added", "reach_only", "neither"], "draws"].sum() == part.loc["shown", "draws"]
    assert part.loc["shown", "draws"] + part.loc["caught", "draws"] == part.loc["all", "draws"]
    for row in part.itertuples():
        if row.draws:
            assert row.net_loss == pytest.approx((row.lost - row.gained) / row.draws)
            assert row.bounded_hits == row.both + row.gained
    assert set(table["part"]) == {"all", "first 27000", "first 29000"}


# ---- the probability of a pass ------------------------------------------------------------------

#: The rates of the design review: hits of the reference and misses of the withheld interval on the
#: controls, hits on the streams that keep their interval.
REFERENCE = {"C1": 0.9411, "C2": 0.9495, "C3": 0.9500, "C4": 0.9453, "C5": 0.9441, "C6": 0.9485}
REFERENCE |= {"C7": 0.9441, "C8": 0.9465, "I8": 0.9437, "C9": 0.9550, "E1": 0.9418, "E2": 0.9470}
MISS = {"C1": 0.171, "C2": 0.171, "C3": 0.1595, "C4": 0.1756, "C5": 0.1398, "C6": 0.21, "C7": 0.31}
MISS |= {"C8": 0.81, "I8": 0.47, "C9": 0.1555}
SHOWN = dict.fromkeys(("S1", "S2", "S3"), 0.951) | {"S4": 0.9503, "N1": 0.942, "N2": 0.9499}
SHOWN |= {"O": 0.9419, "E1": 0.9346, "E2": 0.9438}
RATES = {("Mix", "shown_coverage"): 0.9133, ("Mix", "added_coverage"): 0.9118}
RATES |= {("Mix", "withheld"): 0.6251, ("Mix", "shown"): 0.3749, ("Mix", "added"): 0.3504}
RATES |= {("E1", "shown"): 0.4217, ("E1", "withheld"): 0.5783, ("O", "retained"): 0.9985}
RATES |= {("E2", "shown"): 0.6087, ("E2", "withheld"): 0.3913}


def _rate(key: str, gate: study.Gate) -> float:
    table = {"reference": REFERENCE, "miss": MISS, "coverage": SHOWN}.get(gate.name, {})
    return RATES.get((key, gate.name), table.get(key, 0.9995))


def test_the_study_and_its_pilot_pass_when_the_claims_hold() -> None:
    """At the rates above the run passes, and a pilot at those rates lets it start."""
    whole = [0.0, 0.0]
    for key in pilot.STREAMS:
        lost = 0.0
        for gate in study.gates(key):
            rate = _rate(key, gate)
            whole[0] += binom.cdf(gate.minimum - 1, gate.n, rate)
            group = "added" if gate.group == "added" else "shown"
            share = 1.0 if gate.group == "all" else RATES.get((key, group), 1.0)
            held = int(share * study.draws(key, study.PILOT))
            hits = round(rate * held)
            lost += betabinom.cdf(gate.minimum - 1, gate.n, hits + 0.5, held - hits + 0.5)
        assert lost <= 0.02, key
        whole[1] += lost
    assert whole[0] < 0.006 and whole[1] < 0.05


def test_a_control_without_harm_and_an_edge_without_coverage_do_not_pass() -> None:
    for key in law.STREAMS:
        for gate in study.gates(key):
            if gate.null is not None:
                assert binom.sf(gate.minimum - 1, gate.n, gate.adverse) < 1e-11, (key, gate.name)


# ---- the coefficients and the ordinary stop -----------------------------------------------------


def _losses(kept: int, shared: int, own: int, before: str = "1") -> pd.DataFrame:
    """Rows of ``O`` whose second coefficient loses its interval in some draws."""
    draws = kept + shared + own
    rows = _rows("O", draws)
    text = [f"1100110{before}{before}"] * kept
    text += [f"1011011{before}0"] * shared + [f"1011010{before}0"] * own
    codes = [json.dumps({"a": f"1100110{before}{before}", "d": code}) for code in text]
    rows.loc[rows["arm"] == "bounded", "terms"] = codes
    return rows


def test_the_ordinary_stop_counts_the_losses_that_no_plan_shares() -> None:
    rows = _losses(97, 1, 2)
    table = study.term_table(rows).set_index("term")
    assert table.loc["d", ["draws", "eligible", "shown", "interval_lost"]].tolist() == [
        100,
        100,
        97,
        3,
    ]
    assert table.loc["d", "interval_chargeable"] == 2 == table.loc["d", "support_chargeable"]
    assert table.loc["d", "support_lost"] == 3 and table.loc["a", "interval_lost"] == 0
    assert table.loc["d", ["bounded_hits", "shown_hits", "withheld_hits"]].tolist() == [97, 97, 0]
    assert table.loc["d", "withheld_open_hits"] == 3
    # 2 of 200 intervals is no more than 1%, and 3 of 100 for one coefficient is.
    assert study.ordinary(rows) == {"interval": "clear", "support": "clear", "review": "stop"}
    assert study.ordinary(_losses(97, 0, 3))["interval"] == "stop"
    assert study.ordinary(_losses(99, 1, 0))["review"] == "clear"


def test_a_label_that_no_draw_held_is_unassessed() -> None:
    held = study.ordinary(_losses(100, 0, 0, before="0"))
    assert held == {"interval": "clear", "support": "unassessed", "review": "clear"}
    assert set(study.ordinary(_rows("C4", 10)).values()) == {"unassessed"}


@pytest.mark.parametrize("key", ["C4", "C3", "C8", "I8", "Mix", "O"])
def test_a_draw_writes_both_fits_and_every_coefficient(key: str) -> None:
    drawn = study.pair(key, 0, study.SMOKE)
    rows = pd.DataFrame(study.arm_rows(drawn, 1.5))
    assert set(rows.columns) == {
        "stream",
        "arm",
        "replicate",
        "n",
        "truth",
        "psi",
        "se",
        "covered",
        *study.RECORD_COLUMNS,
    }
    target = drawn["bounded"]["target"]
    for arm, fit in (("bounded", "bounded"), ("open", "reference")):
        row = rows.set_index("arm").loc[arm]
        assert row["psi"] == drawn[fit]["values"][target]["psi"]
        assert row["truth"] == law.truth(key)[law.TERMS[key]]
        assert row["covered"] == (row["low"] <= row["truth"] <= row["high"])
    table = study.term_table(rows).set_index("term")
    assert set(table.index) == set(drawn["bounded"]["values"])
    (frame,) = study.pairs(rows, key).itertuples()
    assert table.loc[target, "shown"] == frame.shown
    assert table.loc[target, "bounded_hits"] == frame.hit
    assert table.loc[target, "open_hits"] == frame.reference
    # A blip law gives the truth of the second visit's treated coefficients alone.
    assert table["known"].sum() == (4 if key in law.BLIP else len(law.terms(key)))


def test_a_row_reads_the_reported_interval_and_each_fact_of_a_coefficient() -> None:
    """A given draw whose limits, labels and plans all differ, so that no two facts agree."""
    truth = law.truth("O")["always"]
    over, under = [truth - 1.0, truth + 1.0], [truth + 1.0, truth + 2.0]
    shown = {
        "psi": 0.0,
        "se": 1.0,
        "limits": under,
        "public": over,
        "before_limits": under,
        "status": "influence_curve",
        "before": "influence_curve",
        "label": "experimental",
        "before_label": "supported",
        "eligible": True,
        "R": 0.9,
        "H": 0.1,
        "shared": False,
    }
    lost = shown | {
        "public": None,
        "status": study.TRUNCATED,
        "H": 1.0,
        "shared": True,
        "before_label": "experimental",
    }
    fit = {"history": [], "converged": [True], "warnings": []}
    fit["history"] = [
        [{"zeros": 1, "clipped": 2, "followers": 9}, {"zeros": 0, "clipped": 3, "followers": 4}]
    ]
    target, other = "msm_regimen[always]", "msm_regimen[first]"
    draw = {
        "id": 5,
        "key": "O",
        "phase": study.SMOKE,
        "bounded": fit | {"target": target, "values": {target: shown, other: lost}},
        "reference": fit | {"values": {target: shown, other: shown}},
    }
    bounded, opened = study.arm_rows(draw)
    assert (bounded["low"], bounded["high"], bounded["covered"]) == (*over, 1)
    assert (opened["low"], opened["high"], opened["covered"]) == (*under, 0)
    assert (bounded["zeros"], bounded["clipped"], bounded["followers"]) == (1, 5, 4)
    assert json.loads(bounded["terms"]) == {target: "111010010", other: "101100100"}


# ---- the pilot ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def good_pilot() -> pd.DataFrame:
    parts = []
    for key in pilot.STREAMS:
        shares = dict(GOOD[_kind(key)])
        if key == "E2":
            shares |= {"caught": 0.39, "hit": 0.9438, "reference": 0.947}
        if key in MISS:
            shares |= {"reference": REFERENCE[key], "hit_caught": 1.0 - MISS[key]}
        elif key in SHOWN and key not in REFERENCE and key != "O":
            shares["reference"] = SHOWN[key]
        parts.append(_rows(key, study.draws(key, study.PILOT), study.PILOT, **shares))
    return pd.concat(parts, ignore_index=True)


def _swap(rows: pd.DataFrame, key: str, **change: float) -> pd.DataFrame:
    new = _rows(key, study.draws(key, study.PILOT), study.PILOT, **{**GOOD[_kind(key)], **change})
    return pd.concat([rows.loc[rows["stream"] != key], new], ignore_index=True)


def test_the_pilot_declares_a_study_that_behaves(good_pilot: pd.DataFrame) -> None:
    table = pilot.decisions(good_pilot).set_index("stream")
    assert list(table.index) == [*pilot.STREAMS, "whole"]
    assert set(table["decision"]) == {"declare"}
    assert table.loc["whole", "predictive"] >= 0.95


@pytest.mark.parametrize(
    ("key", "change", "want"),
    [
        ("C4", {"reference": 0.935}, "risk"),
        ("C4", {"hit_caught": 0.93}, "risk, reopen the plan"),
        ("E1", {"hit": 0.89}, "risk, reopen the plan"),
        ("O", {"caught": 0.02}, "risk, reopen the plan"),
        ("Mix", {"added": 0.32}, "risk"),
    ],
)
def test_the_pilot_stops_for_the_reason_it_names(
    good_pilot: pd.DataFrame, key: str, change: dict[str, float], want: str
) -> None:
    table = pilot.decisions(_swap(good_pilot, key, **change)).set_index("stream")["decision"]
    assert table[key] == want and table["whole"] == "stop"
    assert set(table.drop([key, "whole"])) == {"declare"}


def test_the_pilot_refuses_a_missing_draw_and_another_phase(good_pilot: pd.DataFrame) -> None:
    lost = good_pilot.loc[~((good_pilot["stream"] == "C5") & (good_pilot["replicate"] == 7))]
    with pytest.raises(ValueError, match="C5 holds 5999 draws"):
        pilot.decisions(lost)
    failure = pd.DataFrame({"stream": ["C5"], "replicate": [7], "error": ["no fit"]})
    table = pilot.decisions(lost, failure).set_index("stream")["decision"]
    assert table["C5"] == "failed draw" and table["whole"] == "stop"
    with pytest.raises(ValueError, match="another phase"):
        pilot.decisions(good_pilot.assign(phase=study.DECLARED))


def test_the_pilot_shards_hold_every_draw_once() -> None:
    whole = pilot.blocks(pilot.STREAMS)
    assert sum(stop - start for _, start, stop in whole) == sum(
        study.draws(key, study.PILOT) for key in law.STREAMS
    )
    parts = [pilot.blocks(pilot.STREAMS, (i, 7)) for i in range(1, 8)]
    assert sorted(block for part in parts for block in part) == sorted(whole)


def test_a_pilot_run_resumes_and_a_changed_source_starts_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = []

    def pair(key: str, index: int, phase: int) -> Any:
        calls.append((key, index, phase))
        if index == 1:
            raise DataError("no fit")
        return (key, index, phase)

    given = _rows("C5", 4, study.PILOT)
    monkeypatch.setattr(study, "pair", pair)
    monkeypatch.setattr(
        study,
        "arm_rows",
        lambda draw, seconds: given.loc[given["replicate"] == draw[1]].to_dict("records"),
    )
    (tmp_path / "blocks").mkdir()
    for _ in range(2):
        pilot._fit(("C5", 0, 3), tmp_path)
    assert calls == [("C5", index, study.PILOT) for index in range(3)]
    rows, failures = pilot.read(tmp_path, [("C5", 0, 3)])
    assert set(rows["replicate"]) == {0, 2}
    assert failures["error"].tolist() == ["DataError: no fit"]
    monkeypatch.setattr(pilot, "_code", lambda: "another source")
    assert not pilot._path(("C5", 0, 3), tmp_path).exists()


# ---- the declaration ----------------------------------------------------------------------------


def test_the_record_lists_every_module_the_run_imports() -> None:
    record = declared.STUDY
    assert record.runner_module and record.properties_module
    required = _required_from(record.runner_module, record.properties_module)
    assert required <= set(record.modules), sorted(required - set(record.modules))


def test_the_run_fits_every_declared_draw_once_whatever_the_shards() -> None:
    whole = properties.payloads()
    assert len(whole) == len(set(whole)) == sum(study.draws(key) for key in law.STREAMS)
    parts = [properties.shard_payloads((i, 5)) for i in range(1, 6)]
    assert sorted(key for part in parts for key in part) == sorted(whole)
    assert {key[0] for key in parts[-1]} == set(law.STREAMS)
    with pytest.raises(ValueError, match="shard"):
        properties.shard_payloads((0, 2))


def test_the_run_and_a_smoke_draw_apart() -> None:
    assert {key[3] for key in properties.payloads()} == {study.DECLARED}
    assert {key[3] for key in properties.payloads(budget=2)} == {study.SMOKE}


def test_a_key_writes_both_arms_and_the_gates_read_them_back() -> None:
    key = ("C5", 0, 1, study.SMOKE)
    frame = properties._draw(key)
    rows = properties._fit_key(key, frame)
    assert [f"{row['property']}/{row['cell']}" for row in rows] == properties._cells_of(key)
    want = pd.DataFrame(study.arm_rows(study.pair(*key[:2], key[3])))
    got = properties.fit_records(pd.DataFrame(rows))
    pd.testing.assert_frame_equal(got[want.columns], want, check_dtype=False)
    with pytest.raises(ValueError, match="neither the declared run"):
        properties.fit_records(pd.DataFrame(rows).assign(record_phase=study.PILOT))


def _property_rows(records: pd.DataFrame) -> pd.DataFrame:
    """Rows of the gates as the property phase writes them."""
    names = [
        declared.cell_name(*pair) for pair in zip(records["stream"], records["arm"], strict=True)
    ]
    renamed = {column: f"record_{column}" for column in study.RECORD_COLUMNS}
    return records.rename(columns={"psi": "estimate", "se": "std_error", **renamed}).assign(
        property=declared.FAMILY,
        cell=names,
        role=[properties._role(name) for name in names],
        requested_replicates=records["replicate"].nunique(),
        failed_replicates=0,
        rejected=1 - records["covered"],
    )


@pytest.mark.parametrize(
    ("key", "change", "red"),
    [
        ("C4", {}, set()),
        ("C4", {"reference": 0.92}, {"C4__open"}),
        ("C4", {"hit_caught": 0.90}, {"C4__bounded"}),
        ("E1", {"hit": 0.89, "reference": 0.92}, {"E1__open", "E1__bounded"}),
        ("S1", {"caught": 0.015}, {"S1__bounded"}),
    ],
)
def test_a_red_gate_turns_its_own_property_cell_red(
    key: str, change: dict[str, float], red: set[str]
) -> None:
    rows = _property_rows(_rows(key, study.draws(key), **{**GOOD[key], **change}))
    summary = properties.summarize_properties(rows)
    assert set(summary["cell"]) == {f"{key}__bounded", f"{key}__open"}
    assert set(summary.loc[~summary["passed"].astype(bool), "cell"]) == red


def test_an_ordinary_stop_alone_turns_its_cell_red() -> None:
    rows = _rows("O", study.draws("O"), **GOOD["O"])
    assert properties.cell_verdicts(_property_rows(rows)) == {"O__bounded": True}
    lost = _losses(study.draws("O") - 400, 0, 400).loc[:, ["stream", "arm", "replicate", "terms"]]
    rows["terms"] = lost["terms"]
    assert set(study.gate_table(rows)["verdict"]) == {"pass"}
    assert properties.cell_verdicts(_property_rows(rows)) == {"O__bounded": False}


@pytest.mark.parametrize("lost", [None, 7])
def test_one_lost_draw_turns_every_gated_cell_of_its_stream_red(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost: int | None
) -> None:
    """The driver's own property step on given draws, with every fit kept or one lost."""
    draws = 1_010
    small = [
        study.Gate("withheld", "bounded", "all", "caught", 1_000, 990, 0.999, 0.98),
        study.Gate("reference", "open", "caught", "reference", 1_000, 925, 0.945, 0.91),
        study.Gate("miss", "bounded", "caught", "miss", 1_000, 105, 0.18, 0.08),
    ]
    monkeypatch.setattr(study, "gates", lambda key: small if key == "C4" else [])
    records = _rows("C4", draws, **GOOD["C4"]).to_dict("records")

    def pair(key: str, index: int, phase: int, frame: Any) -> Any:
        if index == lost:
            raise DataError("no fit")
        return index

    monkeypatch.setattr(study, "sample", lambda *key: None)
    monkeypatch.setattr(study, "pair", pair)
    monkeypatch.setattr(study, "arm_rows", lambda i: [records[i], records[i + draws]])

    def generate(*, n_jobs: int, budget: int | None = None) -> pd.DataFrame:
        return properties._fit([("C4", i, draws, study.DECLARED) for i in range(draws)], n_jobs)

    monkeypatch.setattr(properties, "generate_property_rows", generate)
    summary, files = property_smoke.run(
        properties, declared.STUDY, generate=generate, output=tmp_path
    )
    passed = dict(zip(summary["cell"], summary["passed"].astype(bool), strict=True))
    assert passed == dict.fromkeys(("C4__bounded", "C4__open"), lost is None)
    assert bool(files) == (lost is not None)
    assert set(pd.read_csv(tmp_path / "gates.csv")["verdict"]) == {"pass"}


def test_the_primary_row_is_the_small_bound_fit() -> None:
    frame, truth = declared.draw_scenario(declared.PRIMARY_SCENARIO, 2_000, 0)
    (row,) = declared.primary_rows(frame, truth, declared.PRIMARY_SCENARIO, 0, 7)
    assert row["truth"] == law.truth("C4")["never"] and row["n"] == 2_000
    assert abs(row["estimate"] - row["truth"]) < 5.0 * row["std_error"]
    assert row["ci_lower"] < row["estimate"] < row["ci_upper"]
