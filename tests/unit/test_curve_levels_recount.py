"""Synthetic historical width logs only. No draws, dispatch or estimation."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from cleverly._design_width import RegressionWidth, StudiedDesign, open_regressions
from tests.studies import curve_levels_recount as audit
from tests.studies import curve_levels_replay as replay
from tests.studies.curve_levels_replay import seed

EVENTS = ("outcome", "events", 3, 3, 31)
ROWS = ("outcome", "plan_rows", 3, 3, 31)


def item(unit: str, columns: int, units: float, visit: int = 3) -> RegressionWidth:
    return RegressionWidth(
        "outcome",
        "arm2",
        None,
        visit,
        3,
        False,
        columns,
        units,
        unit,
        0.02,
        False,
        audit.ROW,
        False,
        "",
    )


@pytest.mark.parametrize(
    ("unit", "units", "past"),
    [
        ("plan_rows", 1549, True),
        ("plan_rows", 1550, False),
        ("events", 4 * 387, True),
        ("events", 4 * 388, False),
        ("plan_rows", 0, True),
    ],
)
def test_ordinary_limit(unit: str, units: float, past: bool) -> None:
    ratio = item(unit, 31, units)
    assert audit._past((ratio,)) == ({("outcome", unit, 3, 3, 31): units} if past else {})


@pytest.mark.parametrize(
    ("units", "live", "eligible"),
    [(123.99, False, False), (123.99999995, True, False), (124, True, True)],
)
def test_exact_study_floor_survives_combining_pairs(
    units: float, live: bool, eligible: bool
) -> None:
    ratio = item("events", 31, units)
    design = StudiedDesign(31, 124, "events", "wald", "wald", "outcome", 3, 3)
    assert design.answers(ratio, "wald", "wald") is live
    observed = {EVENTS: units}
    combined = [(*EVENTS, 124), (*ROWS, 348)]
    decision = audit._decision(observed, combined)
    assert decision["answered"] is live
    assert decision["kept"] is eligible
    draws = [observed] + [{EVENTS: 124}] * 199
    assert len(draws) == 200
    assert sum(audit._kept(x, combined) for x in draws) == 199 + int(eligible)
    assert audit.derive(draws) == ([(*EVENTS, 124)], [0] if eligible else [])


@pytest.mark.parametrize("cap", audit.CAPS)
def test_deployment_perimeter(cap: audit.counts.Design) -> None:
    _, unit, visit, _, columns, minimum = cap
    for width, units, accepted in (
        (columns, minimum, True),
        (columns + 1, minimum, False),
        (columns, minimum - 1, False),
        (columns - 1, minimum + 1, True),
    ):
        x = item(unit, width, units, visit)
        assert open_regressions([x], "wald", "wald") == (() if accepted else (x,))
        audit._check_live((x,), audit._decision(audit._past((x,)), audit.CAPS))
    assert audit.dominates(cap, cap)
    for i, value in enumerate(("hazard", "other", visit + 1, 4, columns - 1, minimum + 0.001)):
        assert not audit.dominates((*cap[:i], value, *cap[i + 1 :]), cap)


def test_extension_is_an_actual_change_and_never_borrows_from_a_neighbor() -> None:
    earned = [(*EVENTS, 168), (*ROWS, 340)]
    extra = audit.proposed(earned)
    assert extra == [(*EVENTS, 168), (*ROWS, 348)]
    assert not audit.dominates(earned[0], audit.CAPS[1])
    assert not audit.dominates((*EVENTS, 123.99), audit.CAPS[1])
    assert audit.proposed([earned[0]]) == []
    for width in (23, 24, 31, 32):
        ratios = (item("events", width, 400), item("plan_rows", width, 500))
        assert open_regressions(ratios, "wald", "wald") == (() if width == 23 else ratios)
        assert audit._kept(audit._past(ratios), extra) == (width <= 31)
    for g in (
        ("outcome", "events", 2, 3, 31),
        ("outcome", "events", 3, 2, 31),
        ("hazard", "events", 3, 3, 31),
    ):
        assert not audit._kept({g: 400}, extra)


def test_integer_gate_losses_and_floor_share_only_one_budget() -> None:
    lost = [None] * 5
    assert audit._enough(lost + [{}] * 995, ())
    assert not audit._enough([*lost, None] + [{}] * 994, ())
    assert audit.derive(lost) == ([], [])
    assert not audit._enough(lost, ())
    failed = {EVENTS: 123.99999995, ROWS: 0}
    assert audit.derive([None, failed] + [{EVENTS: 124}] * 398) == ([(*EVENTS, 124)], [])
    assert audit.derive([None, failed] + [{EVENTS: 124}] * 397) == ([], [])


def test_stable_joint_ranking_and_later_node_pruning() -> None:
    # Each early extreme ranks first in a different group. Missing groups rank last.
    low_events = {EVENTS: 140}
    low_rows = {ROWS: 340}
    typical = {EVENTS: 164.9999, ROWS: 348}
    pairs, tail = audit.derive([low_events, low_rows] + [typical] * 198)
    assert tail == [0]
    assert pairs == [(*EVENTS, 164.99), (*ROWS, 340)]
    assert not audit._kept(low_events, pairs)
    earlier = ("outcome", "events", 2, 3, 15)
    later = ("outcome", "events", 3, 3, 15)
    assert audit.derive([{earlier: 300, later: 301}]) == ([(*earlier, 300)], [])


def fit(final: int, tail: bool = False) -> audit.Record:
    units = ((650, 500), (448, 432.615), (347, 160) if tail else (348, 164))
    return {
        "loss": None,
        "constants": [],
        "ratios": [
            {
                "plan": p,
                "role": "outcome",
                "visit": t,
                "horizon": 3,
                "fitted_horizon": 3,
                "cause": None,
                "cause_index": 0,
                "shared": False,
                "limit": 0.02,
                "lower_bound": False,
                "unread": None,
                "unit": u,
                "units": n,
                "columns": c,
            }
            for p in (2, 0)
            for t, (c, sizes) in enumerate(zip((7, 15, final), units, strict=True), 1)
            for u, n in zip(("plan_rows", "events"), sizes, strict=True)
        ],
    }


def _records() -> list[audit.Record]:
    # Eight identical extremes leave all four historical minima at the CSV values.
    return [
        {"index": i, "seed": seed(i), "base": fit(23, i < 8), "head": fit(31, i < 8)}
        for i in range(1600)
    ]


def test_raw_reconstruction_and_permuted_shards() -> None:
    records = _records()
    report = audit.audit(records)
    assert report == audit.audit(records[1::2] + records[::2])
    assert report["both_final"] == 1600
    assert report["blockers"] == ["deployed"]
    assert report["results"]["deployed"]["failed"] == list(range(1600))
    for name in ("historical", "former_raw", "empirical", "proposal"):
        assert report["results"][name]["failed"] == list(range(8))
        assert report["results"][name]["kept"] == 1592
    assert report["proposal"]["authorized"] is False
    assert report["proposal"]["additions"] == [(*EVENTS, 164), (*ROWS, 348)]
    assert report["ledger"][8]["deployed"]["open"] == [(*EVENTS, 164), (*ROWS, 348)]
    assert all(link["earned"] for link in report["cap_links"])
    for bad in (
        records[:-1],
        [*records[:-1], records[0]],
        [*records[:-1], {**records[-1], "seed": seed(0)}],
    ):
        with pytest.raises(ValueError, match="manifest"):
            audit.audit(bad)


def test_missing_reads_need_a_reason_and_constants_cannot_earn_empty_credit() -> None:
    rec = fit(31)
    rec["ratios"].pop()
    with pytest.raises(ValueError, match="missing historical"):
        audit._read(rec, 31)
    rec["ratios"].pop()
    rec["constants"].append({"plan": 0, "visit": 3, "reason": "constant"})
    assert len(audit._read(rec, 31)) == 10
    rec["ratios"] = []
    rec["constants"] = [
        {"plan": p, "visit": t, "reason": "constant"} for p in (0, 2) for t in (1, 2, 3)
    ]
    assert not audit._kept(audit._past(audit._read(rec, 31)), audit.CAPS)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("plan", 1),
        ("horizon", 2),
        ("fitted_horizon", 2),
        ("cause", "unrelated"),
        ("cause_index", 1),
        ("shared", True),
        ("limit", 0.05),
        ("visit", 3),
        ("role", "hazard"),
        ("unit", "events"),
        ("columns", 15),
        ("units", float("nan")),
        ("lower_bound", True),
        ("unread", "unknown"),
    ],
)
def test_invalid_read(key: str, bad: object) -> None:
    rec = fit(31)
    rec["ratios"][0][key] = bad
    with pytest.raises(ValueError, match="invalid historical"):
        audit._read(rec, 31)


def test_rounded_replay_must_not_supply_the_raw_minimum() -> None:
    items = (item("events", 15, 432.6096, 2),)
    old = audit._past(items, historical=True)
    raw = audit._past(items)
    assert audit._kept(old, audit.CAPS)
    assert not audit._kept(raw, audit.CAPS)
    assert audit.derive([raw]) == ([("outcome", "events", 2, 3, 15, 432.60)], [])


def test_changed_live_pair_stops_even_if_csv_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    pairs = audit.STUDIED_DESIGNS[audit.ROW]
    monkeypatch.setattr(audit, "STUDIED_DESIGNS", {audit.ROW: pairs[:-1]})
    with pytest.raises(ValueError, match="boundary changed"):
        audit.check_history()


def _view(width: int) -> tuple[audit.Record, list[audit.Record]]:
    catalog = [
        {**r, "columns": width, "units": 500 if r["unit"] == "plan_rows" else 400}
        for r in fit(31)["ratios"]
        if r["visit"] == 3
    ]
    return {
        "target": {"regimens": ["2", "0"], "cause": 0, "visit": 3, "statistic": "difference"},
        "plans": [2, 0],
        "kind": "wald",
        "interval": "wald",
        "reads": [0, 1, 2, 3],
        "before": {"label": "supported", "reason": "Measured.", "row": audit.ROW},
        "components": [],
    }, catalog


@pytest.mark.parametrize("width", [24, 31])
def test_proposal_uses_target_identity_and_preserves_prior_reasons(width: int) -> None:
    view, catalog = _view(width)
    extra = [(*EVENTS, 164), (*ROWS, 348)]
    for reverse in (False, True):
        live = audit._overlay(view, catalog, (), reverse=reverse)
        assert live["label"] == "experimental"
        assert live["open"] == ([2, 3, 0, 1] if reverse else [0, 1, 2, 3])
        assert f'plan "arm{0 if reverse else 2}"' in live["reason"]
        for name in ("alias", "arm2 vs arm0"):
            assert audit._overlay({**view, "name": name}, catalog, extra, reverse=reverse) == {
                "label": "supported",
                "reason": "Measured.",
                "open": [],
            }
        other = {
            **view,
            "before": {**view["before"], "label": "experimental", "reason": "Independent hold."},
        }
        assert audit._overlay(other, catalog, extra, reverse=reverse) == {
            "label": "experimental",
            "reason": "Independent hold.",
            "open": [],
        }
    for change in (
        {"kind": "derived"},
        {"interval": "bca"},
        {"before": {**view["before"], "row": "G14.survival"}},
        {"plans": [2], "target": {**view["target"], "regimens": ["2"], "statistic": "risk"}},
        {"plans": [2, 1], "target": {**view["target"], "regimens": ["2", "1"]}},
        {"target": {**view["target"], "cause": 1}},
        {"target": {**view["target"], "visit": 4}},
    ):
        neighbor = {**view, **change}
        assert audit._overlay(neighbor, catalog, extra) == audit._overlay(neighbor, catalog, ())
    for mutation in (
        {"horizon": 4, "visit": 4, "fitted_horizon": 4},
        {"role": "hazard"},
        {"shared": True},
        {"cause_index": 1},
        {"fitted_horizon": 4},
        {"horizon": 4},
        {"visit": 2},
    ):
        changed = [{**r, **mutation} for r in catalog]
        assert audit._overlay(view, changed, extra) == audit._overlay(view, changed, ())
    partial = [*catalog[:-1], {**catalog[-1], "units": 160}]
    result = audit._overlay(view, partial, extra)
    assert result["open"] == [3] and result["label"] == "experimental"
    assert 'plan "arm0"' in result["reason"]


def test_paired_loss_stops_reproduction_and_charges_every_ledger() -> None:
    records = _records()
    lost = {"loss": "failure", "constants": [], "ratios": []}
    records[50].update(base=lost, head=lost)
    report = audit.audit(records)
    assert "historical CSV reproduction" in report["blockers"]
    assert report["losses"] == 1 and report["draws"] == len(report["ledger"]) == 1600
    assert set(report["results"]) == {
        "historical",
        "former_raw",
        "empirical",
        "deployed",
        "proposal",
    }
    for name, result in report["results"].items():
        assert 50 in result["failed"]
        assert not report["ledger"][50][name]["kept"]
        assert result["kept"] + len(result["failed"]) == 1600
        assert result["share"] == result["kept"] / 1600


def _capture(width: int, tail: bool = False) -> audit.Record:
    view, catalog = _view(width)
    for r in catalog:
        r["units"] = (347 if tail else 348) if r["unit"] == "plan_rows" else (160 if tail else 164)
    live = audit._overlay(view, catalog, ())
    view["after"] = live
    view["decisions"] = {str(i): {"open": i in live["open"]} for i in view["reads"]}
    return {"views": {phase: {"alias": view} for phase in ("report", "repeat")}, "catalog": catalog}


def test_adverse_command_preserves_and_verifies_the_whole_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    records = _records()
    pairs = [{"base": _capture(23, tail), "head": _capture(31, tail)} for tail in (False, True)]

    def verified(
        root: Path, *, observe: Callable[[int, audit.Record], None] | None = None
    ) -> list[audit.Record]:
        assert root == tmp_path
        if observe:
            for i in range(len(records)):
                observe(i, pairs[int(i < 8)])
        return records

    monkeypatch.setattr(replay, "verified_draws", verified)
    blobs = {}
    for field in ("CELLS", "DESIGNS"):
        path = getattr(audit.counts, field)
        blobs[path.name] = path.read_bytes()
        copy = tmp_path / path.name
        copy.write_bytes(blobs[path.name])
        monkeypatch.setattr(audit.counts, field, copy)

    def pinned(command: list[str], *, cwd: Path) -> bytes:
        assert cwd == tmp_path and command[:2] == ["git", "show"]
        assert command[2].startswith("db5a9683934db995ba3cf55a94ab8915f22b5108:tests/studies/")
        return blobs[command[2].split("/")[-1]]

    monkeypatch.setattr(audit.subprocess, "check_output", pinned)
    out = tmp_path / "report.json"
    argv = ["recount", str(tmp_path), str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match=r"Stop registration.*deployed"):
        audit.main()
    data = out.read_bytes()
    report = json.loads(data)
    assert len(report["ledger"]) == 1600
    assert report["results"]["deployed"]["failed"] == list(range(1600))
    assert set(report["tables_sha256"]) == set(blobs)
    for row in report["ledger"]:
        views = row["views"]
        assert views["checked"] == 4
        assert {(d["phase"], d["reverse_projection"]) for d in views["changes"]} == {
            (p, r) for p in ("report", "repeat") for r in (False, True)
        }
        for d in views["changes"]:
            if row["index"] < 8:
                assert d["base"]["label"] == d["proposal"]["label"] == "experimental"
                assert d["head"] == d["proposal"] and d["base"]["reason"] != d["head"]["reason"]
                continue
            assert (
                d["base"]
                == d["proposal"]
                == {"label": "supported", "reason": "Measured.", "open": []}
            )
            assert d["head"]["label"] == "experimental" and len(d["head"]["open"]) == 4
    with pytest.raises(FileExistsError):
        audit.main()
    assert out.read_bytes() == data
    argv.append("--verify")
    with pytest.raises(SystemExit, match=r"Stop registration.*deployed"):
        audit.main()
    out.write_bytes(data[:-1] + b" ")
    with pytest.raises(ValueError, match="recount verification failed"):
        audit.main()
    out.write_bytes(data)
    for name, blob in blobs.items():
        path = tmp_path / name
        path.write_bytes(blob.replace(b"G14.competing", b"G14.mutated", 1))
        audit.check_history()
        with pytest.raises(ValueError, match=f"changed historical table {name}"):
            audit.main()
        path.write_bytes(blob)
