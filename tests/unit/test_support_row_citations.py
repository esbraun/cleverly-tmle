"""Each cell a support row cites names a measurement of one of the row's evidence studies.

``SupportRow.cells`` is the provenance of a row: the study cells that license it. Nothing else
reads the citations, so a renamed or mistyped cell would go stale silently (X182-F2). A citation
resolves when it is a scenario or an estimand of an evidence study, a ``cell`` or a
``property/cell`` of the study's committed ``properties.csv``, or a stem of one of those that
ends at a ``_`` or ``/`` boundary, such as ``interval_calibration`` or
``interval_calibration/logit``. A citation of the form ``<slug>:<cell>`` is read in
that study alone.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from functools import cache

from cleverly._support import SupportRow, registered_rows
from tests.studies.evidence.registry import StudyRecord, registered


@cache
def _records() -> dict[str, StudyRecord]:
    return {record.slug: record for record in registered()}


@cache
def _names(slug: str) -> frozenset[str]:
    """Every name a citation may resolve to in one study."""
    record = _records()[slug]
    names = set(record.scenarios)
    for estimands in record.scenarios.values():
        names.update(estimands)
    path = record.artifacts / "properties.csv"
    if path.exists():
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                names.update((row["property"], row["cell"], f"{row['property']}/{row['cell']}"))
    return frozenset(names)


def _resolves(citation: str, names: frozenset[str]) -> bool:
    # A stem ends at a ``_`` or ``/`` boundary, so ``a`` or ``ey`` names nothing.
    return citation in names or any(
        name.startswith(citation) and name[len(citation)] in "_/"
        for name in names
        if len(name) > len(citation)
    )


def _unresolved(row: SupportRow) -> list[str]:
    missing = []
    for citation in row.cells:
        slug, sep, cell = citation.partition(":")
        if sep and slug in _records():
            slugs: tuple[str, ...] = (slug,)
        else:
            slugs, cell = row.evidence, citation
        if not any(_resolves(cell, _names(slug)) for slug in slugs):
            missing.append(citation)
    return missing


def test_every_row_citation_names_a_cell_of_its_evidence() -> None:
    unresolved = {row.id: cells for row in registered_rows() if (cells := _unresolved(row))}
    assert not unresolved, unresolved


def test_a_prefixed_citation_names_a_study_of_the_row() -> None:
    outside = {
        (row.id, citation)
        for row in registered_rows()
        for citation in row.cells
        if (slug := citation.partition(":")[0]) in _records() and slug not in row.evidence
    }
    assert not outside, sorted(outside)


def test_a_misnamed_citation_fails_to_resolve() -> None:
    # Mutation control: the rule rejects the stale T32 citation of X182-F2, a real scenario of
    # another study, a real cell read in the wrong study through a prefix, a stem that stops
    # inside a name, and a harness role suffix.
    row = next(row for row in registered_rows() if row.id == "T32")
    assert _unresolved(row) == []
    for wrong in (
        "known_g__cvtmle",
        "three_arm_guard_none",
        "fold-evaluated-cvtmle:ate__known_g",
        "a",
        "noise_control",
    ):
        assert _unresolved(replace(row, cells=(wrong,))) == [wrong]
