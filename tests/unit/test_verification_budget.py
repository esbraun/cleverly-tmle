"""The fast tier's subset of a budgeted study (:mod:`tests.studies.evidence.verification`)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tests.studies import few_cluster_arm_means as arm_means
from tests.studies import few_cluster_arm_means_properties as arm_means_properties
from tests.studies.evidence import verification
from tests.studies.evidence.manifest import read_rows

#: A ladder of six counts, ``a6`` to ``a11``, in groups of two arms: one gated, one reported.
LADDER = (6, 7, 8, 9, 10, 11)


def _budget(
    floor: int, *, below: int = 1, above: int = 1, stride: int = 3
) -> verification.VerificationBudget:
    return verification.VerificationBudget(
        below=below,
        above=above,
        stride=stride,
        place=lambda cell: ("a", int(cell.split("_")[0].removeprefix("a"))),
        ladders=lambda: {"a": LADDER},
        floors=lambda published: {"a": floor},
    )


def _published(
    red: frozenset[str] = frozenset(),
) -> tuple[pd.DataFrame, dict[str, tuple[tuple[str, ...], ...]]]:
    cells = [
        (f"a{count}_{arm}", role)
        for count in LADDER
        for arm, role in (("g", "positive"), ("d", verification.DIAGNOSTIC))
    ]
    published = pd.DataFrame(
        {
            "property": "fam",
            "cell": [cell for cell, _ in cells],
            "role": [role for _, role in cells],
            "passed": [cell not in red for cell, _ in cells],
            "property_passed": True,
        }
    )
    groups: dict[str, tuple[tuple[str, ...], ...]] = {
        "fam": tuple((f"a{count}_g", f"a{count}_d") for count in LADDER)
    }
    return published, groups


def _counts(cells: frozenset[tuple[str, str]]) -> set[int]:
    return {int(cell.split("_")[0].removeprefix("a")) for _, cell in cells}


def test_the_floor_s_window_is_kept_in_whole_groups() -> None:
    published, groups = _published()
    cells = verification.select(published, groups, _budget(8, stride=10**6))
    # 8 is at position 2, so one count each side keeps 7, 8 and 9; the stride keeps the first rest.
    assert _counts(cells) == {6, 7, 8, 9}
    assert ("fam", "a8_d") in cells, "a reported arm of a kept group is kept with it"


def test_a_floor_above_the_ladder_keeps_its_top() -> None:
    published, groups = _published()
    cells = verification.select(published, groups, _budget(40, stride=10**6))
    assert _counts(cells) == {6, 11}


def test_a_red_cell_is_kept_at_or_above_the_floor_and_not_under_the_window() -> None:
    published, groups = _published(red=frozenset({"a7_g", "a10_g"}))
    cells = verification.select(published, groups, _budget(9, above=0, stride=10**6))
    # 8 and 9 by the window, 10 for its red cell, and 6, the first of the rest, by the stride.
    # 7 is red under the window: it says only that the floor is above 7, which 8 decides.
    assert _counts(cells) == {6, 8, 9, 10}


def test_the_stride_takes_every_kth_remaining_group() -> None:
    published, groups = _published()
    cells = verification.select(published, groups, _budget(11, below=0, above=0, stride=2))
    # 11 is kept; of 6, 7, 8, 9, 10 the stride keeps 6, 8 and 10.
    assert _counts(cells) == {6, 8, 10, 11}


def test_a_reported_cell_alone_is_never_kept_for_itself() -> None:
    published, _ = _published()
    cells = verification.select(published, {"fam": ()}, _budget(11, below=0, above=0, stride=10**6))
    assert ("fam", "a11_g") in cells
    assert ("fam", "a11_d") not in cells


def test_the_arm_means_stride_reaches_every_fit_estimand_law_and_count() -> None:
    """Of the whole grid, with no cell near a floor and none red, the stride alone reaches each."""
    declared = arm_means_properties.declared_cells()
    published = pd.DataFrame(
        {
            "property": [cell.property for cell in declared],
            "cell": [cell.cell for cell in declared],
            "role": [cell.role for cell in declared],
            "passed": True,
            "property_passed": True,
        }
    )
    budget = dataclasses.replace(
        verification.VERIFICATION_BUDGETS["few-cluster-arm-means"],
        below=-1,
        above=-1,
        floors=lambda published: dict.fromkeys(arm_means.LADDERS, 0),
    )
    kept = verification.select(published, arm_means_properties.PROPERTY_GROUPS, budget)
    parsed = [arm_means.parse(cell)[:4] for cell in published["cell"]]
    reached = [arm_means.parse(cell)[:4] for _, cell in kept]
    for axis in range(4):
        assert {key[axis] for key in reached} == {key[axis] for key in parsed}, axis
    # Mutation: a stride that shares the estimands' factor 3 keeps a third of them.
    nine = verification.select(
        published, arm_means_properties.PROPERTY_GROUPS, dataclasses.replace(budget, stride=9)
    )
    assert len({arm_means.parse(cell)[1] for _, cell in nine}) < len({key[1] for key in parsed})


def _rows() -> pa.Table:
    return pa.table(
        {
            "property": ["fam", "fam", "fam", "other", "fam"],
            "cell": ["a", "b", "a", "a", "c"],
            "replicate": [0, 0, 1, 0, 0],
            "estimate": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )


@pytest.mark.parametrize("parts", [1, 2])
def test_read_cells_reads_the_rows_of_the_pairs_in_file_order(tmp_path: Path, parts: int) -> None:
    table = _rows()
    path = tmp_path / "property-replicates.parquet"
    if parts == 1:
        pq.write_table(table, path)
    else:
        pq.write_table(table.slice(0, 3), tmp_path / "property-replicates.part-001.parquet")
        pq.write_table(table.slice(3), tmp_path / "property-replicates.part-002.parquet")
    kept = frozenset({("fam", "a"), ("fam", "c")})
    got = verification.read_cells(path, kept)
    whole = read_rows(path) if parts == 1 else None
    assert got["estimate"].tolist() == [0.1, 0.3, 0.5]
    assert list(got.index) == [0, 1, 2]
    if whole is not None:
        pd.testing.assert_frame_equal(got, verification.within(whole, kept))
    assert verification.read_cells(path, frozenset({("other", "b")})).empty


def test_within_keeps_the_pairs_and_not_their_crossings() -> None:
    frame = _rows().to_pandas()
    got = verification.within(frame, frozenset({("other", "a")}))
    assert got["estimate"].tolist() == [0.4]


def test_the_all_cells_switch_lifts_the_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    record = arm_means.STUDY
    monkeypatch.delenv(verification.ALL_CELLS_ENV, raising=False)
    assert verification.budget_of(record) is verification.VERIFICATION_BUDGETS[record.slug]
    monkeypatch.setenv(verification.ALL_CELLS_ENV, "1")
    assert verification.budget_of(record) is None


def test_a_pull_request_touching_a_budgeted_study_runs_the_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(verification, "scope_paths", lambda: ("tests/studies/evidence/", "x.py"))
    assert verification.touches_budgeted(["tests/studies/evidence/manifest.py"])
    assert verification.touches_budgeted(["x.py"])
    assert not verification.touches_budgeted(["x.pyc", "docs/index.md"])


def test_read_cells_reads_the_columns_it_is_given(tmp_path: Path) -> None:
    path = tmp_path / "property-replicates.parquet"
    pq.write_table(_rows(), path)
    kept = frozenset({("fam", "b")})
    got = verification.read_cells(path, kept, ["property", "cell", "estimate"])
    assert list(got.columns) == ["property", "cell", "estimate"]
    assert got["estimate"].tolist() == [0.2]
    assert verification.read_cells(path, frozenset(), ["property", "cell"]).empty
