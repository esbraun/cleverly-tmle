"""The ledger of studies whose committed run predates a result-determining change.

``tests/canonical/reruns-pending.md`` states the rules.  A row is pinned to the manifest it
describes, so a regeneration fails it until the row goes.  The label it puts on the pages, the
grid and the runtime limits cannot stay behind or appear without a row.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from cleverly._reruns_pending import RERUNS_PENDING, pending_limits
from cleverly.survival.longitudinal_result import (
    LONGITUDINAL_DEFAULTS,
    continuous_longitudinal_support,
)
from cleverly.survival.result import MEASURED_DEFAULTS, continuous_survival_support
from cleverly.validation import _interpretation
from tests.canonical.reruns_pending import (
    LABEL,
    LEDGER,
    MARKER,
    PAGES,
    ROOT,
    Pending,
    pending,
    section,
)
from tests.documents import pipe_table
from tests.studies.evidence.registry import StudyRecord, registered

DOCS = ROOT / "docs"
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
ROADMAP = DOCS / "roadmap.md"
FIXES = ("order", "fix", "owners or item")
#: Pages that state the ledger's rules rather than cite a listed study.
RULE_PAGES = frozenset({DOCS / "development" / "method-benchmarking.md"})
#: Pages that link a listed study's page and need no label, each with the reason.
EXEMPT: dict[str, str] = {
    "roadmap.md": "the X6 contract names its evidence studies, and fix 5 links the ledger",
    "roadmap-delivered.md": "a history of delivered items, true of the runs it names",
    "references.md": "a bibliography entry that names the study, with no result",
    "technical-reference/mediation.md": "it cites the families study for law S, which no "
    "continuous-time engine fits",
    "technical-reference/point-treatment-tmle.md": "it cites the families study for law L1, "
    "which no continuous-time engine fits",
}
ROWS = tuple(pending().values())


def _text(document: Path, anchor: str) -> list[str]:
    lines = document.read_text(encoding="utf-8").splitlines()
    start, stop = section(document, anchor)
    return lines[start:stop]


def _record(entry: Pending) -> StudyRecord | None:
    return next(
        (
            record
            for record in registered()
            if record.artifact("manifest.json").parent.name == entry.manifest
        ),
        None,
    )


def _reader_pages() -> list[Path]:
    return sorted(
        path
        for path in DOCS.rglob("*.md")
        if "_build" not in path.parts and PAGES not in path.parents
    )


def _cites(text: str) -> bool:
    pages = "|".join(re.escape(Path(entry.document).stem) for entry in ROWS)
    return bool(pages) and re.search(rf"method-evidence/({pages})\.md", text) is not None


@pytest.mark.parametrize("entry", ROWS, ids=[entry.manifest for entry in ROWS])
def test_a_row_pins_the_committed_manifest(entry: Pending) -> None:
    assert entry.path.exists(), f"{entry.manifest} has no manifest.json"
    assert entry.current, (
        f"{entry.manifest} was regenerated: remove its row from {LEDGER.name}, and its "
        f"{LABEL!r} notes, in the change that registers the regeneration"
    )


@pytest.mark.parametrize("entry", ROWS, ids=[entry.manifest for entry in ROWS])
def test_a_row_names_its_section_and_a_fix_that_owns_it(entry: Pending) -> None:
    assert entry.moved.strip()
    record = _record(entry)
    if record is not None:
        assert (entry.document, entry.anchor) == (Path(record.document).name, record.anchor), (
            f"{entry.manifest}'s row names another study's section"
        )
    fixes = {row["order"]: row for row in pipe_table(ROADMAP, FIXES)}
    order = entry.owner.removeprefix("fix ").strip()
    assert entry.owner.startswith("fix ") and order in fixes, (
        f"{entry.manifest}'s owner {entry.owner!r} is no fix of the roadmap's Fixes table"
    )
    assert LEDGER.name in fixes[order]["owners or item"], (
        f"fix {order} of the roadmap must name {LEDGER.name}"
    )


def test_each_row_has_a_section_of_its_own() -> None:
    sections = [(entry.document, entry.anchor) for entry in ROWS]
    assert len(sections) == len(set(sections)), (
        "two rows share a section, so removing one would leave the other's note describing both"
    )


@pytest.mark.parametrize("entry", ROWS, ids=[entry.manifest for entry in ROWS])
def test_a_listed_section_opens_with_its_note(entry: Pending) -> None:
    lines = _text(PAGES / entry.document, entry.anchor)
    opening = next(line for line in lines[1:] if line.strip())
    assert opening.startswith(MARKER), (
        f"{entry.document}#{entry.anchor} must open with a {MARKER} note"
    )
    paragraph = "\n".join(lines[1 : next(i for i in range(2, len(lines)) if not lines[i].strip())])
    assert LEDGER.name in paragraph, (
        f"{entry.document}#{entry.anchor}'s note must link {LEDGER.name}"
    )


def test_no_method_evidence_page_says_rerun_pending_outside_a_listed_section() -> None:
    listed: dict[str, list[tuple[int, int]]] = {}
    for entry in ROWS:
        listed.setdefault(entry.document, []).append(section(PAGES / entry.document, entry.anchor))
    for page in sorted(PAGES.glob("*.md")):
        if page == GRID:
            continue
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines()):
            if LABEL.casefold() in line.casefold():
                assert any(a <= number < b for a, b in listed.get(page.name, [])), (
                    f"{page.name}:{number + 1} says {LABEL!r} with no row in {LEDGER.name}"
                )


def test_a_listed_grid_row_says_its_rerun_is_pending() -> None:
    names = {record.name for entry in ROWS if (record := _record(entry)) is not None}
    for row in pipe_table(GRID, GRID_COLUMNS):
        method = row["method in `cleverly`"]
        said = LABEL.casefold() in " ".join(row.values()).casefold()
        assert said == (method in names), (
            f"the grid row of {method} {'must' if method in names else 'must not'} say {LABEL!r}"
        )
        if said:
            assert LABEL.casefold() in row["limitations"].casefold()


def test_a_page_citing_a_listed_study_says_its_rerun_is_pending() -> None:
    for page in _reader_pages():
        name = page.relative_to(DOCS).as_posix()
        text = page.read_text(encoding="utf-8")
        said = LABEL.casefold() in text.casefold()
        if page in RULE_PAGES:
            continue
        if name in EXEMPT:
            assert _cites(text), f"{name} is exempt but cites no listed study: drop it from EXEMPT"
            assert not said, f"{name} is exempt and must not say {LABEL!r}"
            continue
        assert said == _cites(text), (
            f"{name} {'cites a listed study and must' if _cites(text) else 'cites none and must not'}"
            f" say {LABEL!r}"
        )


def test_the_runtime_list_is_the_ledger() -> None:
    slugs = {record.slug for entry in ROWS if (record := _record(entry)) is not None}
    assert set(RERUNS_PENDING) == slugs


def test_a_supported_label_from_a_listed_study_states_the_pending_rerun() -> None:
    support = continuous_survival_support(
        scale="difference",
        event_share=0.6,
        n=1_000,
        causes=2,
        cross_fitted=True,
        settings=MEASURED_DEFAULTS,
        variance_rel_sd=0.05,
    )
    assert support.label == "supported"
    for study in support.evidence:
        expected = pending_limits((study,))
        assert (study in RERUNS_PENDING) == bool(expected)
        assert set(expected) <= set(support.limits), f"{study} is listed but not stated"
    longitudinal = continuous_longitudinal_support(
        scale="difference",
        n=1_000,
        causes=2,
        cross_fitted=True,
        settings=LONGITUDINAL_DEFAULTS,
        event_share=0.15,
        variance_rel_sd=0.15,
        followers={"always": 100, "never": 60},
        past_cap={"always": (4, 0.05), "never": (4, 0.1)},
        last=30.0,
        bounded_share=0.0,
        jump_bounded=False,
        visit_bounded=False,
    )
    assert longitudinal.label == "supported"
    assert set(pending_limits(longitudinal.evidence)) <= set(longitudinal.limits)
    assert pending_limits(("canonical-tmle",)) == ()


def test_a_licensed_verdict_from_a_listed_study_states_the_pending_rerun() -> None:
    rows = [
        row
        for row in _interpretation.VERDICT_EVIDENCE
        if row.study and row.study[0] in RERUNS_PENDING
    ]
    assert rows, "no verdict row names a listed study, so this test reads nothing"
    for row in rows:
        reading = _interpretation.resolve(row.instrument, row.rule, None, evidence=[_always(row)])
        assert reading.licensed
        assert reading.sentence.startswith(row.sentence)
        assert pending_limits(row.study[:1])[0] in reading.sentence
    other = next(
        row
        for row in _interpretation.VERDICT_EVIDENCE
        if row.study and row.study[0] not in RERUNS_PENDING and row.rung in ("L2", "L3")
    )
    assert (
        _interpretation.resolve(
            other.instrument, other.rule, None, evidence=[_always(other)]
        ).sentence
        == other.sentence
    )


class _Everything:
    """A scope that covers any fit."""

    def covers(self, fit: object) -> bool:
        return True


def _always(row: _interpretation.VerdictEvidence) -> _interpretation.VerdictEvidence:
    """``row`` with a scope that covers any fit, so :func:`resolve` licenses it."""
    return dataclasses.replace(row, scope=_Everything())  # type: ignore[arg-type]
