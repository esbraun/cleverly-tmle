"""The CI memory gate (``tests/memory_budget.py``): which tests it exempts and which it fails."""

from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests import memory_budget as budget

#: A listed parametrized family, by its ``[`` prefix key.
FAMILY = "tests/unit/test_band_rerun.py::test_every_planned_study_smokes_on_the_smoke_stream["
#: A listed single test.
SINGLE = (
    "tests/unit/test_few_cluster_adaptive_design.py::test_the_l2_truth_agrees_across_resolutions"
)
RM18 = "tests/unit/test_rm18_comparator_density_diagnostic.py"
REFITS = (
    f"{RM18}::test_one_refit_reproduces_its_committed_rows",
    f"{RM18}::test_one_committed_analytic_row_retargets_again",
)


def test_only_the_two_live_rm18_refits_share_the_lock_without_an_exemption() -> None:
    path = Path(__file__).parents[2] / RM18
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tests = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for nodeid in REFITS:
        function = tests[nodeid.split("::")[1]]
        assert not function.decorator_list and not function.args.args
    assert frozenset(REFITS) == budget._LOCK_ONLY


@pytest.mark.parametrize(
    ("nodeid", "locked"),
    [
        *((nodeid, True) for nodeid in REFITS),
        *((f"{nodeid}@rm18", True) for nodeid in REFITS),
        (f"{REFITS[0]}_again", False),
        (f"{REFITS[1]}[a@b]", False),
        (SINGLE, True),
        (f"{FAMILY}any]@band_rerun", True),
        ("elsewhere/test_x.py::test_y", False),
    ],
)
def test_lock_spans_the_test_and_pool_release_without_reporting(
    monkeypatch: pytest.MonkeyPatch, nodeid: str, locked: bool
) -> None:
    events: list[str] = []

    def acquire() -> Mock:
        events.append("lock")
        return Mock(close=lambda: events.append("close"))

    monkeypatch.setattr(budget, "_lock", acquire)
    monkeypatch.setattr(budget, "release_arrow_pool", lambda: events.append("release"))
    hook = budget.Recorder(None).pytest_runtest_protocol(Mock(nodeid=nodeid), None)
    next(hook)
    events.append("test")
    with pytest.raises(StopIteration):
        next(hook)
    assert events == (["lock", "test", "release", "close"] if locked else ["test", "release"])


def test_the_listed_keys_are_the_ones_read() -> None:
    assert FAMILY in budget.HEAVY and SINGLE in budget.HEAVY
    # Every listed test needs more than the limit; a key under it would be a stale exemption.
    assert all(rise > budget.LIMIT_MIB for rise in budget.HEAVY.values())


@pytest.mark.parametrize(
    ("nodeid", "listed"),
    [
        (SINGLE, True),
        (f"{SINGLE}@few_cluster_adaptive_design", True),
        (f"{FAMILY}longitudinal-repeated-sdr]", True),
        (f"{FAMILY}longitudinal-repeated-sdr]@band_rerun", True),
        # A family key covers its cases only, not a test whose name it starts.
        (FAMILY.removesuffix("[") + "_again", False),
        # A single key is exact: a case of it or a longer name is another test.
        (f"{SINGLE}[x]", False),
        (f"{SINGLE}_too", False),
        # An ``@`` inside a parameter id is not a group suffix.
        ("elsewhere/test_x.py::test_y[a@b]", False),
    ],
)
def test_a_listed_test_is_known_with_or_without_its_group(nodeid: str, listed: bool) -> None:
    assert budget.heavy(nodeid) is listed


#: The other node ids name no real test: a path under ``tests/`` would read as a reference to
#: one, which ``test_documentation_links.py`` checks.


def _reading(nodeid: str, rise: int) -> budget.Reading:
    return budget.Reading("gw0", nodeid, 1_000, 1_000 + rise, 1_000)


@pytest.mark.parametrize("refit", REFITS)
def test_each_rm18_refit_still_has_to_meet_the_limit(refit: str) -> None:
    for nodeid in (refit, f"{refit}@rm18"):
        assert not budget.heavy(nodeid)
        at = _reading(nodeid, budget.LIMIT_MIB)
        over = _reading(nodeid, budget.LIMIT_MIB + 1)
        assert budget.check([at, over]) == [over]


def test_the_gate_fails_an_unlisted_test_over_the_limit_and_no_other() -> None:
    limit = budget.LIMIT_MIB
    readings = [
        _reading("elsewhere/test_a.py::test_at_the_limit", limit),
        _reading("elsewhere/test_a.py::test_over_the_limit", limit + 1),
        _reading(SINGLE, 10 * limit),
        _reading(f"{FAMILY}any]@band_rerun", 10 * limit),
    ]
    assert [r.nodeid for r in budget.check(readings)] == [
        "elsewhere/test_a.py::test_over_the_limit"
    ]


def test_the_readings_skip_a_line_a_dying_worker_cut_short(tmp_path: Path) -> None:
    (tmp_path / "gw0.tsv").write_text(
        "1\telsewhere/test_a.py::test_one\t100\t900\t120\n1\telsewhere/test_a.py::test_t",
        encoding="utf-8",
    )
    (readings,) = budget.read(tmp_path)
    assert (readings.worker, readings.rise, readings.kept) == ("gw0", 800, 20)
