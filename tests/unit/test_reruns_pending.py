"""The ledger of studies whose committed run predates a result-determining change.

``tests/canonical/reruns-pending.md`` states the rules.  A row is pinned to the manifest it
describes, so a regeneration fails it until the row goes, and the label it puts on a page
cannot stay behind or appear without a row.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.canonical.reruns_pending import LABEL, LEDGER, ROOT, Pending, pending
from tests.documents import pipe_table
from tests.studies.evidence.document import _section
from tests.studies.evidence.registry import StudyRecord, registered

PAGES = ROOT / "docs" / "technical-reference" / "method-evidence"
GRID = PAGES / "validation-grid.md"
GRID_COLUMNS = (
    "family",
    "method in `cleverly`",
    "canonical implementation compared",
    "estimands validated",
    "accuracy vs known truth",
    "`cleverly` vs canonical",
    "theory properties",
    "study design and headline results",
    "limitations",
)
#: The marker a listed section opens its note with.
MARKER = f"**{LABEL}.**"
ROWS = tuple(pending().values())


def _text(document: Path, anchor: str) -> str:
    lines = document.read_text(encoding="utf-8").splitlines()
    start, stop = _section(lines, anchor, document)
    return "\n".join(lines[start:stop])


def _record(entry: Pending) -> StudyRecord | None:
    return next(
        (
            record
            for record in registered()
            if record.artifact("manifest.json").parent.name == entry.manifest
        ),
        None,
    )


def _listed_sections() -> set[tuple[str, str]]:
    return {(entry.document, entry.anchor) for entry in ROWS}


@pytest.mark.parametrize("entry", ROWS, ids=[entry.manifest for entry in ROWS])
def test_a_row_pins_the_committed_manifest(entry: Pending) -> None:
    assert entry.path.exists(), f"{entry.manifest} has no manifest.json"
    assert entry.current, (
        f"{entry.manifest} was regenerated: remove its row from {LEDGER.name} and its "
        f"{LABEL!r} note in the change that registers the regeneration"
    )


@pytest.mark.parametrize("entry", ROWS, ids=[entry.manifest for entry in ROWS])
def test_a_row_names_the_section_of_its_study_and_an_owner(entry: Pending) -> None:
    assert entry.owner.strip() and entry.moved.strip()
    record = _record(entry)
    if record is not None:
        assert (entry.document, entry.anchor) == (Path(record.document).name, record.anchor), (
            f"{entry.manifest}'s row names another study's section"
        )
    _text(PAGES / entry.document, entry.anchor)


@pytest.mark.parametrize("entry", ROWS, ids=[entry.manifest for entry in ROWS])
def test_a_listed_section_says_its_rerun_is_pending(entry: Pending) -> None:
    section = _text(PAGES / entry.document, entry.anchor)
    assert MARKER in section, f"{entry.document}#{entry.anchor} must open a note with {MARKER}"
    assert LEDGER.name in section, f"{entry.document}#{entry.anchor} must link {LEDGER.name}"


def test_no_other_section_says_a_rerun_is_pending() -> None:
    listed = _listed_sections()
    for record in registered():
        key = (Path(record.document).name, record.anchor)
        if key in listed:
            continue
        assert MARKER not in _text(record.document_path, record.anchor), (
            f"{record.slug}'s section says {MARKER} but {LEDGER.name} lists no run of it"
        )


def test_a_listed_grid_row_says_its_rerun_is_pending() -> None:
    names = {record.name for entry in ROWS if (record := _record(entry)) is not None}
    rows = pipe_table(GRID, GRID_COLUMNS)
    for row in rows:
        method = row["method in `cleverly`"]
        said = LABEL.casefold() in row["limitations"].casefold()
        assert said == (method in names), (
            f"the grid row of {method} {'must' if method in names else 'must not'} say "
            f"{LABEL!r} in its limitations"
        )


def test_a_regenerated_manifest_fails_its_row(tmp_path: Path) -> None:
    """The pin is what retires a row, so a moved manifest must read as not current."""
    entry = ROWS[0]
    copy = tmp_path / "tests" / "canonical" / entry.manifest
    copy.mkdir(parents=True)
    (copy / "manifest.json").write_bytes(entry.path.read_bytes() + b"\n")

    class Moved(Pending):
        @property
        def path(self) -> Path:
            return copy / "manifest.json"

    moved = Moved(**{name: getattr(entry, name) for name in Pending.__dataclass_fields__})
    assert entry.current and not moved.current
