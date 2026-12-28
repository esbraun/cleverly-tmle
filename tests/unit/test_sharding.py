"""The CI shards between them run every test exactly once."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests import conftest as sharding


def test_every_unit_lands_in_exactly_one_shard() -> None:
    units = [f"unit-{i}" for i in range(500)] + ["study-a", "study-b"]
    for count in (1, 2, 3, 4, 6, 8):
        seen = [sharding.shard_of(unit, count) for unit in units]
        assert set(seen) <= set(range(1, count + 1))
        if count > 1:
            sizes = [seen.count(i) for i in range(1, count + 1)]
            assert min(sizes) > len(units) / count * 0.7, sizes


def test_the_hook_keeps_groups_whole_and_the_shards_partition_the_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from tests import ci_timings
    from tests.conftest import _keep_this_shard

    def make(nodeid: str, group: str | None) -> SimpleNamespace:
        marker = None if group is None else SimpleNamespace(args=(group,), kwargs={})
        return SimpleNamespace(nodeid=nodeid, get_closest_marker=lambda _name, m=marker: m)

    items = [make(f"t::{i}", f"g{i % 7}" if i % 2 else None) for i in range(200)]
    # Under CI the variable names the run's timings directory, and the hook would add this
    # test's three fake shards to it, which the verdict job reads as a fourth row of shards.
    monkeypatch.delenv(ci_timings.TIMINGS_ENV, raising=False)
    seen: list[str] = []
    for index in (1, 2, 3):
        monkeypatch.setenv(sharding.SHARD_ENV, f"{index}/3")
        part = list(items)
        config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: None))
        _keep_this_shard(config, part)  # type: ignore[arg-type]
        seen += [item.nodeid for item in part]
        groups = {i.get_closest_marker("x").args[0] for i in part if i.get_closest_marker("x")}
        for group in groups:
            members = {
                i.nodeid for i in items if (m := i.get_closest_marker("x")) and m.args[0] == group
            }
            assert members <= {i.nodeid for i in part}
    assert sorted(seen) == sorted(item.nodeid for item in items)


@pytest.mark.parametrize("value", ["0/3", "4/3", "x", "1/y", "1"])
def test_a_malformed_shard_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="CLEVERLY_TEST_SHARD"):
        sharding.parse_shard(value)


def test_an_empty_value_means_no_sharding() -> None:
    assert sharding.parse_shard("") is None
    assert sharding.parse_shard("2/3") == (2, 3)


def test_the_ci_job_shards_each_tier_and_keeps_the_old_check_name() -> None:
    from tests.conftest import ROOT

    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    job = workflow.split("\n  tests:", 1)[1].split("\n  # ", 1)[0]
    assert "CLEVERLY_TEST_SHARD: ${{ matrix.shard }}/${{ matrix.shards }}" in job
    assert "CLEVERLY_TEST_TIER: ${{ matrix.tier }}" in job
    assert "resolution: ${{ matrix.resolution }}" in job
    row = (
        r'\{"python-version": "(3\.\d+)", "resolution": "(\w+)", "tier": "(\w+)", '
        r'"shard": (\d+), "shards": (\d+)\}'
    )
    # The rows every profile runs, then the rows only the `full` profile adds (ci.yml says why).
    common, _, full_only = job.partition("needs.scope.outputs.full == 'true' &&")
    assert full_only, "the matrix names the rows the full profile adds"
    listed: dict[tuple[str, str, str], list[tuple[int, int]]] = {}
    events: dict[tuple[str, str, str], str] = {}
    for text, event in ((common, "every"), (full_only, "full")):
        for version, resolution, tier, shard, count in re.findall(row, text):
            listed.setdefault((version, resolution, tier), []).append((int(shard), int(count)))
            events[version, resolution, tier] = event
    # A pull request runs the library tier on the oldest interpreter and the once tier; the full
    # profile adds the other interpreters and the newest releases.
    assert events == {
        ("3.11", "locked", "every"): "every",
        ("3.12", "locked", "every"): "full",
        ("3.13", "latest", "every"): "full",
        ("3.13", "locked", "once"): "every",
    }
    # The library tier on every supported interpreter, the newest on the newest releases; the
    # once tier on the default interpreter, locked (ci.yml says why).
    assert set(listed) == {
        ("3.11", "locked", "every"),
        ("3.12", "locked", "every"),
        ("3.13", "latest", "every"),
        ("3.13", "locked", "once"),
    }
    # The verdict expects the groups each profile runs.
    check = workflow.split("ci_timings.py check timings", 1)[1].split("\n      - ", 1)[0]
    expected, _, conditional = check.partition("needs.scope.outputs.full == 'true' &&")
    assert set(re.findall(r"tests-(\w+)@(3\.\d+)", expected)) == {
        (tier, version) for (version, _, tier), event in events.items() if event == "every"
    }
    assert set(re.findall(r"tests-(\w+)@(3\.\d+)", conditional)) == {
        (tier, version) for (version, _, tier), event in events.items() if event == "full"
    }
    for key, shards in listed.items():
        count = shards[0][1]
        assert shards == [(index, count) for index in range(1, count + 1)], key
    verdict = workflow.split("\n  tests-verdict:", 1)[1].split("\n  # ", 1)[0]
    assert "name: tests\n" in verdict
    # The verdict waits for the shards, and for any job it also reports (the torch tests).
    needs = re.search(r"\n    needs: (\[[^\]]*\]|\S+)", verdict)
    assert needs is not None
    assert "tests" in needs.group(1).strip("[]").replace(" ", "").split(",")
    assert "ci_timings.py check" in verdict


def test_every_long_test_job_waits_for_the_static_tier() -> None:
    from tests.conftest import ROOT

    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()

    def job(name: str) -> str:
        return re.split(r"\n  (?=[\w-]+:\n|# )", workflow.split(f"\n  {name}:\n", 1)[1])[0]

    assert "CLEVERLY_TEST_TIER: static" in job("preflight")
    for name in ("tests", "torch-tests", "study-tests", "slow-tests", "property-scope"):
        assert "    needs: [scope, preflight]\n" in job(name), name
    # A failed preflight skips the shards, and a skipped shard must not read as green.
    verdict = job("tests-verdict")
    assert "    needs: [scope, preflight, tests, torch-tests, study-tests]\n" in verdict
    first = verdict.split("\n    steps:\n", 1)[1].split("\n      - ")[0]
    assert 'run: test "${{ needs.preflight.result }}" = success' in first


def test_the_balance_partitions_the_units_and_evens_the_measured_work() -> None:
    from tests import ci_timings

    costs = {"heavy": 100.0, "mid-a": 60.0, "mid-b": 40.0, **{f"u{i}": 1.0 for i in range(40)}}
    units = [*costs, "new-1", "new-2"]
    for count in (1, 2, 3, 4):
        assignment = ci_timings.balance(units, count, costs, 0.5)
        assert set(assignment) == set(units)
        assert set(assignment.values()) <= set(range(1, count + 1))
    loads = [0.0, 0.0]
    for unit, shard in ci_timings.balance(units, 2, costs, 0.5).items():
        loads[shard - 1] += costs.get(unit, 0.5)
    assert abs(loads[0] - loads[1]) <= 1.0, loads
    # The assignment depends on the set alone, not on the order the units were collected in.
    assert ci_timings.balance(reversed(units), 3, costs, 0.5) == ci_timings.balance(
        units, 3, costs, 0.5
    )


def test_the_hook_balances_from_the_table_and_still_partitions_the_items(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json
    from types import SimpleNamespace

    from tests import ci_timings
    from tests.conftest import _keep_this_shard

    def make(nodeid: str, group: str | None) -> SimpleNamespace:
        marker = None if group is None else SimpleNamespace(args=(group,), kwargs={})
        return SimpleNamespace(nodeid=nodeid, get_closest_marker=lambda _name, m=marker: m)

    items = [make(f"t::{i}", f"g{i % 7}" if i % 2 else None) for i in range(200)]
    table = tmp_path / "ci-durations.json"
    table.write_text(json.dumps({"default": 0.2, "units": {"g3": 50.0, "t::10": 30.0}}))
    monkeypatch.setattr(ci_timings, "TABLE", table)
    monkeypatch.setenv(ci_timings.TIMINGS_ENV, str(tmp_path / "timings"))
    seen: list[str] = []
    for index in (1, 2, 3):
        monkeypatch.setenv(sharding.SHARD_ENV, f"{index}/3")
        part = list(items)
        config = SimpleNamespace(hook=SimpleNamespace(pytest_deselected=lambda items: None))
        _keep_this_shard(config, part)  # type: ignore[arg-type]
        seen += [item.nodeid for item in part]
        if index == 1:
            # g3 is placed first, and the other units together cost less, so it holds shard 1.
            assert {i.get_closest_marker("x").args[0] for i in part} == {"g3"}
    assert sorted(seen) == sorted(item.nodeid for item in items)
    assert ci_timings.check_assignments([tmp_path / "timings"]) == []


def test_the_check_names_shards_that_collected_different_units(tmp_path: Path) -> None:
    from tests import ci_timings

    assert ci_timings.check_assignments([tmp_path]) == ["no shard recorded the units it collected"]
    assert ci_timings.check_assignments([tmp_path], allow_empty=True) == []
    ci_timings.write_assignment(tmp_path, "tests", "1/2", ["a", "b"])
    ci_timings.write_assignment(tmp_path, "tests", "2/2", ["b", "a"])
    assert ci_timings.check_assignments([tmp_path]) == []
    ci_timings.write_assignment(tmp_path, "tests", "2/2", ["a", "b", "c"])
    (problem,) = ci_timings.check_assignments([tmp_path])
    assert "collected different units" in problem


def test_the_merge_lists_the_slow_units_and_prices_the_rest(tmp_path: Path) -> None:
    import json

    from tests import ci_timings

    worker = {"python": "3.12.9", "shard": "1/2", "units": {"g": 3.0, "t::a": 0.25, "t::b": 0.75}}
    other = {"python": "3.12.9", "shard": "1/2", "units": {"g": 2.0}}
    elsewhere = {"python": "3.11.4", "shard": "1/2", "units": {"g": 9.0}}
    for name, record in (("w0", worker), ("w1", other), ("x", elsewhere)):
        (tmp_path / f"{name}.json").write_text(json.dumps(record))
    ci_timings.write_assignment(tmp_path, "tests", "1/2", ["g"])
    table = ci_timings.merge([tmp_path], python="3.12")
    # A group a shard split across workers sums; the default is the mean of the short units.
    assert table == {"default": 0.5, "units": {"g": 5.0}}
    assert ci_timings.merge([tmp_path])["units"] == {"g": 9.0}


def test_a_unit_is_the_group_else_the_bare_test_id() -> None:
    from types import SimpleNamespace

    from tests.conftest import scheduling_unit

    grouped = SimpleNamespace(
        nodeid="t.py::a[x]@g",
        get_closest_marker=lambda _n: SimpleNamespace(args=("g",), kwargs={}),
    )
    bare = SimpleNamespace(nodeid="t.py::b[x@y]", get_closest_marker=lambda _n: None)
    suffixed = SimpleNamespace(nodeid="t.py::c@h", get_closest_marker=lambda _n: None)
    assert scheduling_unit(grouped) == "g"  # type: ignore[arg-type]
    assert scheduling_unit(bare) == "t.py::b[x@y]"  # type: ignore[arg-type]
    assert scheduling_unit(suffixed) == "t.py::c"  # type: ignore[arg-type]


def test_the_budget_fails_a_slow_unit_unless_an_owner_allows_it(tmp_path: Path) -> None:
    import json

    from tests import ci_timings

    budget = tmp_path / "budget.json"
    records = tmp_path / "timings"
    records.mkdir()
    allowed = {"allowed": {"seconds": 100, "owner": "someone"}}
    budget.write_text(json.dumps({"unit_seconds": 50, "growth": 2.0, "over_budget": allowed}))
    record = {"python": "3.13.1", "shard": "1/2", "units": {"quick": 10.0, "allowed": 150.0}}
    (records / "w0.json").write_text(json.dumps(record))
    assert ci_timings.check_budget([records], budget) == []
    # Units sum over a shard's workers; the allowance cannot grow past twice its record.
    (records / "w1.json").write_text(json.dumps({**record, "units": {"allowed": 60.0}}))
    (problem,) = ci_timings.check_budget([records], budget)
    assert "allowed took 210 s" in problem and "someone" in problem
    (records / "w1.json").write_text(json.dumps({**record, "units": {"slow": 51.0}}))
    (problem,) = ci_timings.check_budget([records], budget)
    assert problem.startswith("slow took 51 s")


def test_the_committed_budget_names_an_owner_for_each_allowance() -> None:
    import json

    from tests import ci_timings

    budget = json.loads(ci_timings.BUDGET.read_text(encoding="utf-8"))
    assert 0 < budget["unit_seconds"] <= 1800 and budget["growth"] <= 2.0
    for unit, entry in budget["over_budget"].items():
        assert entry["owner"].strip(), unit
        assert entry["seconds"] > budget["unit_seconds"], unit


def test_the_check_names_a_shard_or_a_row_that_did_not_report(tmp_path: Path) -> None:
    from tests import ci_timings

    ci_timings.write_assignment(tmp_path, "tests-once", "1/3", ["a"])
    ci_timings.write_assignment(tmp_path, "tests-once", "3/3", ["a"])
    (problem,) = ci_timings.check_assignments([tmp_path])
    assert "shards [2] of 3 did not report" in problem
    ci_timings.write_assignment(tmp_path, "tests-once", "2/3", ["a"])
    assert ci_timings.check_assignments([tmp_path]) == []
    (problem,) = ci_timings.check_assignments([tmp_path], expect=["tests-every@3.11"])
    assert problem == "tests-every on 3.11: no shard reported"
