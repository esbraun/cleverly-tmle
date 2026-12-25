"""The CI memory gate (``tests/memory_budget.py``): which tests it exempts and which it fails."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests import memory_budget as budget

#: A listed parametrized family, by its ``[`` prefix key.
FAMILY = "tests/unit/test_band_rerun.py::test_every_planned_study_smokes_on_the_smoke_stream["
#: A listed single test.
SINGLE = (
    "tests/unit/test_few_cluster_adaptive_design.py::test_the_l2_truth_agrees_across_resolutions"
)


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


def test_a_guarded_test_takes_turns_and_keeps_the_limit() -> None:
    (guarded, *_) = budget.GUARDED
    assert budget.takes_turns(guarded) and budget.takes_turns(SINGLE)
    assert not budget.takes_turns(f"{guarded}_too")
    # The turn is no exemption: a test over the limit belongs in ``HEAVY``.
    assert not budget.heavy(guarded)
    assert all(need <= budget.LIMIT_MIB for need in budget.GUARDED.values())


#: The other node ids name no real test: a path under ``tests/`` would read as a reference to
#: one, which ``test_documentation_links.py`` checks.


def _reading(nodeid: str, rise: int) -> budget.Reading:
    return budget.Reading("gw0", nodeid, 1_000, 1_000 + rise, 1_000)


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
