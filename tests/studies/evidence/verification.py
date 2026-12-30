"""The cells the fast tier recomputes for a study too large to recompute whole.

The fast tier recomputes each study's property summary from its committed rows, and several
checks then perturb, account or screen those rows.  The declared run of ``few-cluster-arm-means``
holds about 29 million rows: one summary takes about 9 GB and 50 minutes on one thread, and the failure
accounting of ``omitted-variable-bound-plugin-se`` took eight minutes of a shard.  A study listed in
:data:`VERIFICATION_BUDGETS` is therefore recomputed on a declared subset of its cells
(:func:`verified_cells`), and the ``verification`` CI job recomputes it on every cell, with
:data:`ALL_CELLS_ENV` set.

The subset is chosen for what a wrong verdict would cost.

| part | why |
| --- | --- |
| every gated cell from ``below`` ladder counts under its family's floor to ``above`` counts over it | the published floor is the smallest count from which every count passes, so the floor's count and the one under it decide it |
| every red cell at or above its family's floor | a red cell there is owned, accounted and reported, and a wrong one changes a claim; a red cell under the window only says the floor is higher, which the window already checks, and the stride samples it |
| every ``stride``-th remaining group, in the grid's order | a defect in shared code reaches cells far from the floor too; a stride coprime with the grid's factors reaches every fit, law, estimand and count |

A study without a published floor (``omitted-variable-bound-plugin-se``) has no window: its
subset is every red cell and the stride.

Each part is taken in whole groups (``PROPERTY_GROUPS``): a cell's verdict reads the arms of its
group and no other cell, so a group's summary rows are the same in the subset as in the whole.
The columns that read more than a group (:attr:`VerificationBudget.joint_columns`) are left to the
job that recomputes every cell.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from tests.studies.evidence import ci_scope
from tests.studies.evidence.manifest import read_rows_table, row_parts
from tests.studies.evidence.registry import StudyRecord

#: Set to ``1`` to recompute every cell of a budgeted study, as the ``verification`` CI job does.
ALL_CELLS_ENV = "CLEVERLY_VERIFY_ALL_CELLS"

#: The role of a reported cell, which carries no verdict.
DIAGNOSTIC = "diagnostic"


@dataclass(frozen=True)
class VerificationBudget:
    """How the fast tier subsets one study's property cells.

    A study without a published floor gives none of ``place``, ``ladders`` and ``floors``; its
    subset is then its red cells and the stride.

    Parameters
    ----------
    stride : int
        One group in ``stride`` of the rest is kept, in the order of ``PROPERTY_GROUPS``.
    below : int
        The ladder positions under a family's floor whose gated cells are kept.
    above : int
        The ladder positions over a family's floor, besides the floor's own, whose gated cells
        are kept.
    place : Callable or None
        ``(ladder family, count)`` of a cell name.
    ladders : Callable or None
        Each ladder family's counts, ascending.
    floors : Callable or None
        Each ladder family's published floor, read from the committed summary.
    joint_columns : tuple of str
        The summary columns that read more than a cell's group, which the fast tier does not
        compare.
    """

    stride: int
    below: int = 0
    above: int = 0
    place: Callable[[str], tuple[str, int]] | None = None
    ladders: Callable[[], Mapping[str, Sequence[int]]] | None = None
    floors: Callable[[pd.DataFrame], Mapping[str, int]] | None = None
    joint_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        ladder = (self.place, self.ladders, self.floors)
        if any(part is None for part in ladder) and any(part is not None for part in ladder):
            raise ValueError("a floor window needs place, ladders and floors together")


def _arm_means_place(cell: str) -> tuple[str, int]:
    from tests.studies import few_cluster_arm_means as study

    fit, _, _, clusters, _ = study.parse(cell)
    return study.FITS[fit], clusters


def _arm_means_ladders() -> Mapping[str, Sequence[int]]:
    from tests.studies import few_cluster_arm_means as study

    return study.LADDERS


def _arm_means_floors(published: pd.DataFrame) -> Mapping[str, int]:
    from tests.studies import few_cluster_arm_means as study
    from tests.studies import few_cluster_arm_means_properties as properties
    from tests.studies.few_cluster_floor import accounting_failures

    # The route reads each cell's failure accounting: a cell that lost more fits than its
    # bound allows fails every role, whatever its clauses read.
    lost = accounting_failures(study.STUDY.artifacts)
    return {family: route.floor for family, route in properties.routes(published, lost).items()}


#: The budgeted studies, by slug.  ``few-cluster-arm-means`` has 984 groups of 4,836 cells, of
#: 6,000 replicates each.  Its window keeps each fit's floor count and the count under it, and
#: with the 52 red cells at or above a floor that is 841 cells.  Of the rest, a stride of 7 keeps
#: one group in seven, for 1,411 cells in all (15.7 million rows and 29 minutes of a summary when
#: the window was five counts and every red was kept, which held a CI shard past its limit).  Seven is
#: the largest stride coprime with the study's 3 estimands per fit, 4 laws and 5 arms per group
#: whose groups alone reach each of the 10 fits, 6 estimands, 4 laws and 19 counts: 9 keeps two
#: estimands, 10 misses three counts and 11 misses one.  The few-cluster rule is group-local, so
#: no column is joint.  The declaration lives here and not in the property module, whose bytes
#: the declared run recorded.
VERIFICATION_BUDGETS: Mapping[str, VerificationBudget] = {
    "few-cluster-arm-means": VerificationBudget(
        below=1,
        above=0,
        stride=7,
        place=_arm_means_place,
        ladders=_arm_means_ladders,
        floors=_arm_means_floors,
    ),
    # 80 independent cells, 10 to a scenario, of 10,000 replicates each; no floor.  The two red
    # cells and one cell in seven are kept, 14 cells in all.  Seven is coprime with a scenario's
    # 10 cells and reaches each of the 8 scenarios, 3 parameters, 2 bounds and 3 cell kinds.
    # The failure accounting of every cell took 8 minutes of a CI shard.
    "omitted-variable-bound-plugin-se": VerificationBudget(stride=7),
    # 139 independent cells, 3.4 million rows, none red and no floor.  One summary takes about
    # four minutes and the mutation controls eight, near the budget of one CI unit.  One cell in
    # three is kept, 47 in all, and they reach each of the eight families.
    "in-sample-design-width-longitudinal": VerificationBudget(stride=3),
    # 109 pairs of readings, 9.6 million rows, none red and no floor.  The interval screen of every
    # pair takes 11 minutes and 5.8 GB.  One pair in four is kept, 28 in all (2.2 million rows), and
    # they reach each of the nine fit families, both layouts, and each kind of gate and control.
    "projection-thin-cells": VerificationBudget(stride=4),
    # 22 groups of readings, 4 million rows, no floor.  One group in two is kept (2 million rows), and
    # they reach each design, estimator and kind of gate and control.
    "replicate-thin-projections": VerificationBudget(stride=2),
}


def budget_of(record: StudyRecord) -> VerificationBudget | None:
    """The study's budget, or ``None`` when the fast tier recomputes every cell."""
    if os.environ.get(ALL_CELLS_ENV) == "1":
        return None
    return VERIFICATION_BUDGETS.get(record.slug)


def _published(record: StudyRecord) -> pd.DataFrame:
    from tests.studies.evidence import property_verdicts

    return property_verdicts.read_property_table(record)


_VERIFIED: dict[tuple[str, str], frozenset[tuple[str, str]]] = {}


def verified_cells(record: StudyRecord) -> frozenset[tuple[str, str]]:
    """The ``(property, cell)`` pairs the fast tier recomputes for a budgeted study.

    Parameters
    ----------
    record : StudyRecord
        A study in :data:`VERIFICATION_BUDGETS`.

    Returns
    -------
    frozenset of tuple
        Whole groups: near a floor, red, or on the stride.
    """
    key = (record.slug, str(record.artifacts))
    if key not in _VERIFIED:
        _VERIFIED[key] = select(
            _published(record),
            getattr(record.properties(), "PROPERTY_GROUPS", {}),
            VERIFICATION_BUDGETS[record.slug],
        )
    return _VERIFIED[key]


def within(frame: pd.DataFrame, cells: frozenset[tuple[str, str]]) -> pd.DataFrame:
    """The rows of ``frame`` whose ``(property, cell)`` is in ``cells``, with a default index.

    Parameters
    ----------
    frame : pandas.DataFrame
        A frame with ``property`` and ``cell`` columns.
    cells : frozenset of tuple
        ``(property, cell)`` pairs.

    Returns
    -------
    pandas.DataFrame
        The kept rows, in order.
    """
    keys = pd.Series(
        list(zip(frame["property"].astype(str), frame["cell"].astype(str), strict=True)),
        dtype=object,
        index=frame.index,
    )
    return frame.loc[keys.isin(cells)].reset_index(drop=True)


def select(
    published: pd.DataFrame,
    groups: Mapping[str, Sequence[Sequence[str]]],
    budget: VerificationBudget,
) -> frozenset[tuple[str, str]]:
    """The cells :func:`verified_cells` keeps, from the committed summary and the groups.

    Parameters
    ----------
    published : pandas.DataFrame
        The committed ``properties.csv``.
    groups : Mapping
        The module's ``PROPERTY_GROUPS``.
    budget : VerificationBudget
        The study's budget.

    Returns
    -------
    frozenset of tuple
        ``(property, cell)`` pairs, in whole groups.
    """
    place, ladders_of, floors_of = budget.place, budget.ladders, budget.floors
    ladders = ladders_of() if ladders_of is not None else {}
    floors = floors_of(published) if floors_of is not None else {}
    rows = {(str(row.property), str(row.cell)): row for row in published.itertuples()}

    def near_floor(cell: str) -> bool:
        if place is None:
            return False
        family, count = place(cell)
        ladder = list(ladders[family])
        # The floor's position: the first count at or above it, past the top when above it.
        at = next((i for i, value in enumerate(ladder) if value >= floors[family]), len(ladder))
        return -budget.below <= ladder.index(count) - at <= budget.above

    def at_or_above_floor(cell: str) -> bool:
        # Without a floor every red cell is owned and reported, so every red cell is kept.
        if place is None:
            return True
        family, count = place(cell)
        return count >= floors[family]

    def kept(family: str, cell: str) -> bool:
        row = rows.get((family, cell))
        if row is None or row.role == DIAGNOSTIC:
            return False
        red = not (bool(row.passed) and bool(row.property_passed))
        return near_floor(cell) or (red and at_or_above_floor(cell))

    units = [
        [(family, str(cell)) for cell in members]
        for family, declared in groups.items()
        for members in declared
    ]
    chosen = [any(kept(family, cell) for family, cell in unit) for unit in units]
    rest = [index for index, keep in enumerate(chosen) if not keep]
    for index in rest[:: budget.stride]:
        chosen[index] = True
    grouped = {key for unit in units for key in unit}
    # A published cell in no declared group is its own unit, and kept by the same rules.
    alone = [key for key in rows if key not in grouped]
    out = {key for unit, keep in zip(units, chosen, strict=True) if keep for key in unit}
    out |= {key for key in alone if kept(*key)}
    out |= set(alone[:: budget.stride])
    return frozenset(out)


def read_cells(
    path: Path,
    cells: frozenset[tuple[str, str]],
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The rows of ``cells`` of a row file, whole or in parts, as :func:`read_rows` reads them.

    Each part's kept rows are found from its two key columns alone, and the frame is then
    built one column at a time, as :func:`read_rows` builds a file in parts. The
    process holds the frame and one column's kept rows, not the kept rows twice: a whole read
    of ``few-cluster-arm-means`` (15.7 million kept rows of 29) reached 9.5 GB in CI.

    Parameters
    ----------
    path : pathlib.Path
        The row file.
    cells : frozenset of tuple
        ``(property, cell)`` pairs.
    columns : Sequence of str or None
        The columns to read, ``property`` and ``cell`` among them; every column by default.

    Returns
    -------
    pandas.DataFrame
        The rows, in the file's order, with a default index.
    """
    parts = row_parts(path)
    schema = pq.read_schema(parts[0])
    names = schema.names if columns is None else list(columns)
    masks = [_kept_rows(part, cells) for part in parts]
    out: dict[str, pd.Series] = {}
    for name in names:
        pieces = [
            pq.read_table(part, columns=[name]).filter(mask)
            for part, mask in zip(parts, masks, strict=True)
        ]
        column = (
            pa.concat_tables(pieces) if pieces else pa.schema([schema.field(name)]).empty_table()
        )
        del pieces
        out[name] = read_rows_table(column.replace_schema_metadata(None))[name]
        del column
        pa.default_memory_pool().release_unused()
    return pd.DataFrame(out, copy=False)


def _kept_rows(part: Path, cells: frozenset[tuple[str, str]]) -> pa.BooleanArray:
    """Which rows of one part are in ``cells``, from its two key columns alone."""
    keys = pq.read_table(part, columns=["property", "cell"]).combine_chunks()
    # A separator neither key holds: property names are identifiers.
    text = pa.large_string()
    joined = pc.binary_join_element_wise(
        keys.column("property").cast(text), keys.column("cell").cast(text), pa.scalar("\x1f", text)
    )
    wanted = pa.array([f"{family}\x1f{cell}" for family, cell in sorted(cells)], joined.type)
    return pc.is_in(joined, value_set=wanted).combine_chunks()


#: The paths whose change can move a budgeted study's recomputed verdicts, besides the study's
#: artifacts and recorded modules.
SHARED_PATHS: tuple[str, ...] = (
    "src/cleverly/",
    "tests/studies/evidence/",
    "tests/conftest.py",
    "pyproject.toml",
    "uv.lock",
    "tests/parallel.py",
    # The tests that recompute.
    "tests/unit/test_interval_audit.py",
    "tests/unit/test_method_evidence.py",
    ".github/actions/",
    ".github/workflows/verification.yml",
)

#: The shared paths that also run the job on a pull request: the workflow, which only its own
#: run can check.
PULL_REQUEST_PATHS: tuple[str, ...] = (".github/workflows/verification.yml",)


def scope_paths(*, shared: bool) -> tuple[str, ...]:
    """The repository paths whose change runs the ``verification`` job.

    Parameters
    ----------
    shared : bool
        ``False`` for a pull request, which recomputes the budgeted studies it changes
        (:func:`~tests.studies.evidence.ci_scope.own_paths`). ``True`` for the weekly run on
        ``main``, which adds what the studies share: :data:`SHARED_PATHS` and every recorded
        module.

    Returns
    -------
    tuple of str
        Directory prefixes ending in ``/`` and whole files; empty when no budgeted study is
        registered, since the job then has nothing to recompute.
    """
    from tests.studies.evidence.registry import registered

    records = [record for record in registered() if record.slug in VERIFICATION_BUDGETS]
    if not records:
        return ()
    paths = list(SHARED_PATHS if shared else PULL_REQUEST_PATHS)
    for record in records:
        paths.extend(ci_scope.own_paths(record))
        if shared:
            paths.extend(record.modules)
    return tuple(dict.fromkeys(paths))


def main(argv: Sequence[str] | None = None) -> None:
    """Print ``run=true`` or ``run=false`` for the changed paths on standard input, one a line."""
    parser = argparse.ArgumentParser(description=(main.__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--shared", action="store_true", help="count the code every study shares (the weekly run)"
    )
    shared = parser.parse_args(argv).shared
    changed = [line.strip() for line in sys.stdin if line.strip()]
    run = ci_scope.touches(changed, scope_paths(shared=shared))
    print(f"run={'true' if run else 'false'}")


__all__: Sequence[str] = (
    "ALL_CELLS_ENV",
    "PULL_REQUEST_PATHS",
    "SHARED_PATHS",
    "VERIFICATION_BUDGETS",
    "VerificationBudget",
    "budget_of",
    "read_cells",
    "scope_paths",
    "select",
    "verified_cells",
    "within",
)


if __name__ == "__main__":
    main()
