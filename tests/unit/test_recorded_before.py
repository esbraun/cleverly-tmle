"""The ledger of studies whose committed run predates a change that gives no reason to rerun.

``tests/canonical/recorded-before.md`` states the rules.  A row is pinned to the manifest it
describes, so a regeneration fails it until the row goes.  Its note on the method-evidence page
cannot stay behind or appear without a row, and a study is never both dated and pending.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from tests.canonical.recorded_before import LEDGER, MARKER, Dated, dated, is_dated
from tests.canonical.reruns_pending import PAGES, ROOT, pending, section
from tests.studies.evidence.registry import registered

ROWS = tuple(dated().values())
IDS = [entry.manifest for entry in ROWS]


def _paragraphs(document: Path, anchor: str) -> list[tuple[range, str]]:
    """Each blank-line paragraph of the section ``anchor`` names, with its line range."""
    lines = document.read_text(encoding="utf-8").splitlines()
    start, stop = section(document, anchor)
    found: list[tuple[range, str]] = []
    first: int | None = None
    for index in range(start + 1, stop + 1):
        blank = index == stop or not lines[index].strip()
        if blank and first is not None:
            found.append((range(first, index), "\n".join(lines[first:index])))
            first = None
        elif not blank and first is None:
            first = index
    return found


def _note(entry: Dated) -> tuple[range, str] | None:
    return next(
        (
            (lines, text)
            for lines, text in _paragraphs(entry.page, entry.anchor)
            if text.lstrip().startswith(MARKER)
        ),
        None,
    )


@pytest.mark.parametrize("entry", ROWS, ids=IDS)
def test_a_row_pins_the_committed_manifest(entry: Dated) -> None:
    assert entry.path.exists(), f"{entry.manifest} has no manifest.json"
    assert entry.current, (
        f"{entry.manifest} was regenerated: remove its row from {LEDGER.name}, and its "
        f"{MARKER}** note, in the change that registers the regeneration"
    )


@pytest.mark.parametrize("entry", ROWS, ids=IDS)
def test_a_row_names_its_own_section_and_says_why_it_stands(entry: Dated) -> None:
    for field in ("change", "moved", "stands"):
        assert getattr(entry, field).strip(), f"{entry.manifest} leaves {field!r} empty"
    record = next(
        (
            record
            for record in registered()
            if record.artifact("manifest.json").parent.name == entry.manifest
        ),
        None,
    )
    assert record is not None, f"{entry.manifest} is no registered study"
    assert (entry.document, entry.anchor) == (Path(record.document).name, record.anchor), (
        f"{entry.manifest}'s row names another study's section"
    )


@pytest.mark.parametrize("entry", ROWS, ids=IDS)
def test_a_listed_section_holds_its_note(entry: Dated) -> None:
    note = _note(entry)
    assert note is not None, f"{entry.document}#{entry.anchor} has no {MARKER}** note"
    assert LEDGER.name in note[1], f"{entry.document}#{entry.anchor}'s note must link {LEDGER.name}"


def test_no_method_evidence_page_has_a_note_without_a_row() -> None:
    notes: dict[str, list[range]] = {}
    for entry in ROWS:
        if (note := _note(entry)) is not None:
            notes.setdefault(entry.document, []).append(note[0])
    for page in sorted(PAGES.glob("*.md")):
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines()):
            if MARKER in line:
                assert any(number in lines for lines in notes.get(page.name, [])), (
                    f"{page.name}:{number + 1} has a {MARKER}** note that no row of "
                    f"{LEDGER.name} lists"
                )


def test_a_study_is_never_both_dated_and_pending() -> None:
    both = set(dated()) & set(pending())
    assert not both, (
        f"{sorted(both)} wait on a rerun, which supersedes their {LEDGER.name} rows: remove them"
    )


def test_a_regenerated_manifest_fails_its_row(tmp_path: Path) -> None:
    """The pin is what retires a row, so a moved manifest must read as not current."""
    study = "continuous_survival_bootstrap_cross_fitted"
    committed = ROOT / "tests" / "canonical" / study / "manifest.json"
    entry = Dated(
        manifest=study,
        sha256=hashlib.sha256(committed.read_bytes()).hexdigest(),
        document="continuous-survival-bootstrap-cross-fitted.md",
        anchor="continuous-time-survival-full-refit-bootstrap-cross-fitted",
        change="a witness change",
        moved="a witness row",
        stands="a witness reason",
    )
    copy = tmp_path / "manifest.json"
    copy.write_bytes(entry.path.read_bytes() + b"\n")

    class Moved(Dated):
        @property
        def path(self) -> Path:
            return copy

    moved = Moved(**{field.name: getattr(entry, field.name) for field in dataclasses.fields(entry)})
    assert entry.current and not moved.current


def test_a_pending_study_is_dated() -> None:
    for manifest in pending():
        assert is_dated(manifest)
    assert not is_dated("a-directory-no-ledger-lists")
