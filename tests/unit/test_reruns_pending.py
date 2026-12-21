"""The ledger of studies whose committed run predates a result-determining change.

``tests/canonical/reruns-pending.md`` states the rules.  A row is pinned to the manifest it
describes, so a regeneration fails it until the row goes.  The label it puts on the pages, the
grid and the runtime limits cannot stay behind or appear without a row.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path

import pytest

import cleverly._reruns_pending as reruns_pending_module
from cleverly._reruns_pending import RERUNS_PENDING, pending_limits
from cleverly.survival.longitudinal_result import (
    LONGITUDINAL_DEFAULTS,
    continuous_longitudinal_support,
)
from cleverly.survival.result import (
    CONTINUOUS_SURVIVAL_STUDY,
    IN_SAMPLE_N,
    MEASURED_DEFAULTS,
    continuous_survival_support,
)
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
    "architecture-invariants.md": (
        "cites the categorical incremental study as the evidence a support row points to, an "
        "invariant of the label wiring that no recorded result of the study changes"
    ),
    "references.md": (
        "a bibliography entry that names the known stochastic policies section, not a claim "
        "drawn from a recorded result"
    ),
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


#: A link to a method-evidence page, capturing the page's stem.
EVIDENCE_LINK = re.compile(r"method-evidence/([\w-]+)\.md")
LISTED = frozenset(Path(entry.document).stem for entry in ROWS)


def _reader_pages() -> list[Path]:
    """The Markdown pages and the example notebooks a reader sees."""
    return sorted(
        path
        for pattern in ("*.md", "*.ipynb")
        for path in DOCS.rglob(pattern)
        if "_build" not in path.parts
        and ".ipynb_checkpoints" not in path.parts
        and PAGES not in path.parents
    )


def _read(page: Path) -> str:
    """A page's text: a notebook's Markdown cells, each its own paragraph."""
    text = page.read_text(encoding="utf-8")
    if page.suffix != ".ipynb":
        return text
    cells = json.loads(text)["cells"]
    return "\n\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")


def _cites(text: str) -> bool:
    return any(match.group(1) in LISTED for match in EVIDENCE_LINK.finditer(text))


def _paragraphs(text: str) -> list[str]:
    """Blank-line paragraphs, with each table row its own paragraph."""
    found: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        if lines and all(line.lstrip().startswith("|") for line in lines):
            found.extend(lines)
        else:
            found.append(block)
    return found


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


def _opening_note(document: Path, anchor: str) -> range:
    """The lines of the paragraph that opens the section ``anchor`` names."""
    lines = document.read_text(encoding="utf-8").splitlines()
    heading, _ = section(document, anchor)
    start = next(i for i in range(heading + 1, len(lines)) if lines[i].strip())
    stop = next((i for i in range(start, len(lines)) if not lines[i].strip()), len(lines))
    return range(start, stop)


def test_no_method_evidence_page_says_rerun_pending_outside_a_listed_note() -> None:
    # Only a listed section's opening note may say it, so a note left in a nested section after
    # its row goes (the concrete phase sits inside the main study's section) still fails.
    notes: dict[str, list[range]] = {}
    for entry in ROWS:
        notes.setdefault(entry.document, []).append(
            _opening_note(PAGES / entry.document, entry.anchor)
        )
    for page in sorted(PAGES.glob("*.md")):
        if page == GRID:
            continue
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines()):
            if LABEL.casefold() in line.casefold():
                assert any(number in note for note in notes.get(page.name, [])), (
                    f"{page.name}:{number + 1} says {LABEL!r} outside the opening note of a "
                    f"section {LEDGER.name} lists"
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
        text = _read(page)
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


def test_each_rerun_pending_paragraph_names_listed_studies_only() -> None:
    # A page that cites two studies cannot keep a note naming one whose row has gone: every
    # method-evidence link from the label on names a listed study, and at least one does.
    for page in _reader_pages():
        if page in RULE_PAGES:
            continue
        name = page.relative_to(DOCS).as_posix()
        for paragraph in _paragraphs(_read(page)):
            at = paragraph.casefold().find(LABEL.casefold())
            if at < 0:
                continue
            stems = [match.group(1) for match in EVIDENCE_LINK.finditer(paragraph)]
            after = [match.group(1) for match in EVIDENCE_LINK.finditer(paragraph, at)]
            assert set(stems) & LISTED, (
                f"{name}: a {LABEL!r} paragraph links no listed study: {paragraph[:120]!r}"
            )
            assert set(after) <= LISTED, (
                f"{name}: a {LABEL!r} paragraph names {sorted(set(after) - LISTED)}, which "
                f"{LEDGER.name} does not list"
            )


def test_a_regenerated_manifest_fails_its_row(tmp_path: Path) -> None:
    """The pin is what retires a row, so a moved manifest must read as not current."""
    # A row pinned to a committed manifest as it stands, so the check runs with the ledger empty.
    study = "continuous_survival_bootstrap_cross_fitted"
    committed = ROOT / "tests" / "canonical" / study / "manifest.json"
    entry = Pending(
        manifest=study,
        sha256=hashlib.sha256(committed.read_bytes()).hexdigest(),
        document="continuous-survival-bootstrap-cross-fitted.md",
        anchor="continuous-time-survival-full-refit-bootstrap-cross-fitted",
        moved="a witness row",
        owner="fix 5",
    )
    copy = tmp_path / "manifest.json"
    copy.write_bytes(entry.path.read_bytes() + b"\n")

    class Moved(Pending):
        @property
        def path(self) -> Path:
            return copy

    moved = Moved(**{field.name: getattr(entry, field.name) for field in dataclasses.fields(entry)})
    assert entry.current and not moved.current


def test_the_runtime_list_is_the_ledger() -> None:
    slugs = {record.slug for entry in ROWS if (record := _record(entry)) is not None}
    assert set(RERUNS_PENDING) == slugs


def test_registered_rows_disclose_pending_runs_in_their_evidence() -> None:
    from cleverly._support import registered_rows

    for row in registered_rows():
        expected = pending_limits(row.evidence)
        assert set(expected) <= set(row.limits), row.id
        assert tuple(text for text in row.limits if "its rerun is pending" in text) == expected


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
    # The in-sample label rests on the variance study's in-sample cell alone.
    in_sample = continuous_survival_support(
        scale="level",
        event_share=0.6,
        n=IN_SAMPLE_N,
        causes=2,
        cross_fitted=False,
        settings=MEASURED_DEFAULTS,
        variance_rel_sd=0.05,
        donsker_nuisances=True,
    )
    assert in_sample.label == "supported"
    assert set(pending_limits(in_sample.evidence)) <= set(in_sample.limits)


def test_an_experimental_label_states_the_pending_rerun_of_the_study_it_quotes() -> None:
    # Its limits quote the main study, which is not among its evidence (X6).
    support = continuous_survival_support(
        scale="difference",
        event_share=0.6,
        n=1_000,
        causes=2,
        cross_fitted=True,
        settings={**MEASURED_DEFAULTS, "n_folds": 5},
        variance_rel_sd=0.05,
    )
    assert support.label == "experimental"
    assert set(pending_limits((CONTINUOUS_SURVIVAL_STUDY,))) <= set(support.limits)


def test_a_licensed_verdict_from_a_listed_study_states_the_pending_rerun(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No verdict row may cite a listed study at a given moment (the Fix-21 reruns cleared the
    # last one), so the check also lists the first verdict row's study for its own duration: the
    # wiring from the list to the licensed sentence is read whether or not a row is pending.
    cited = [row for row in _interpretation.VERDICT_EVIDENCE if row.study]
    assert cited, "no verdict row names a study, so this test reads nothing"
    if not any(row.study[0] in RERUNS_PENDING for row in cited):
        monkeypatch.setattr(
            reruns_pending_module,
            "RERUNS_PENDING",
            {**RERUNS_PENDING, cited[0].study[0]: "a witness change"},
        )
    listed = reruns_pending_module.RERUNS_PENDING
    rows = [row for row in cited if row.study[0] in listed]
    assert rows
    for row in rows:
        assert pending_limits(row.study[:1])
        reading = _interpretation.resolve(row.instrument, row.rule, None, evidence=[_always(row)])
        assert reading.licensed
        assert reading.sentence.startswith(row.sentence)
        assert pending_limits(row.study[:1])[0] in reading.sentence
    other = next(
        row
        for row in _interpretation.VERDICT_EVIDENCE
        if row.study and row.study[0] not in listed and row.rung in ("L2", "L3")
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
