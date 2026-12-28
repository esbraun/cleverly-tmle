"""The roadmap lists each open item once, in the table that orders it.

``docs/roadmap.md`` keeps one contract section per open item and one table row per item: a main
roadmap item in a topic table under "Main roadmap", a future investigation in the "Future
investigations" table. A section with no row is work nobody ranks; a row with no section points at
nothing. A delivered item leaves both, and ``docs/roadmap-delivered.md`` says where its record is.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.documents import READER_FACING

ROOT = Path(__file__).resolve().parents[2]
ROADMAP = ROOT / "docs" / "roadmap.md"

#: A contract heading: ``### X91. Survival targets ...``.
CONTRACT = re.compile(r"^### ([A-Z]+\d+[a-z]?)\. ", re.MULTILINE)
#: The item link that opens a table row: ``| [X91](#x91-...)``, with its anchor.
ROW = re.compile(r"^\| \[([A-Z]+\d+[a-z]?)\]\(#([^)]*)\)", re.MULTILINE)
#: The item link in the last cell of a future-investigations row.
FUTURE_ROW = re.compile(r"\| \[([A-Z]+\d+)\]\(#[^)]*\) \|$", re.MULTILINE)


def section(text: str, heading: str) -> str:
    """The body of the level-2 section ``heading``, up to the next level-2 heading."""
    start = text.index(f"\n## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def test_every_main_item_has_one_row_and_one_contract() -> None:
    text = ROADMAP.read_text(encoding="utf-8")
    contracts = CONTRACT.findall(section(text, "Detailed implementation contracts"))
    links = ROW.findall(section(text, "Main roadmap"))
    for item, anchor in links:
        assert anchor.startswith(item.lower() + "-"), (
            f"{item} links another item's contract: #{anchor}"
        )
    rows = [item for item, _ in links]
    assert len(rows) == len(set(rows)), (
        f"items listed twice: {sorted({r for r in rows if rows.count(r) > 1})}"
    )
    assert set(contracts) == set(rows), (
        f"contract with no row: {sorted(set(contracts) - set(rows))}; "
        f"row with no contract: {sorted(set(rows) - set(contracts))}"
    )


def test_every_future_investigation_has_one_row_and_one_contract() -> None:
    text = ROADMAP.read_text(encoding="utf-8")
    contracts = CONTRACT.findall(section(text, "Future investigation contracts"))
    rows = FUTURE_ROW.findall(section(text, "Future investigations"))
    assert len(rows) == len(set(rows))
    assert set(contracts) == set(rows), (
        f"contract with no row: {sorted(set(contracts) - set(rows))}; "
        f"row with no contract: {sorted(set(rows) - set(contracts))}"
    )


# ---------------------------------------------------------------- removed items stay removed
#
# A delivered item leaves the roadmap, and every refusal, docstring and page that named it as
# the owner of a gap must move with it. The generic check reads every place a text names a
# roadmap item as the owner of something and requires the item to have a heading, so a
# removal needs no hand-kept tuple of removed IDs.

SRC = ROOT / "src" / "cleverly"
DELIVERED = ROOT / "docs" / "roadmap-delivered.md"

_ID = r"[XFRP]\d+[a-z]?"
#: Every form in which a text names a roadmap item as the owner of something.
OWNER_FORMS = (
    re.compile(rf"\b({_ID}) in (?:``)?(?:docs/roadmap\.md|the roadmap)\b"),
    re.compile(rf"\broadmap ``({_ID})``"),
    re.compile(rf"\broadmap ({_ID})\b"),
    re.compile(rf"\bdocs/roadmap\.md ({_ID})\b"),
    re.compile(r"roadmap\.md#([xfrp]\d+[a-z]?)-"),
)


def roadmap_headings() -> set[str]:
    """The ID of every heading in ``docs/roadmap.md``, and the stem of every red-cell owner.

    A red-cell owner such as ``X20-bootstrap`` is a row of the roadmap's owner table, not an
    item, and a text that names it by its stem ("roadmap X20") resolves to that row.
    """
    text = ROADMAP.read_text(encoding="utf-8")
    owners = re.findall(rf"^\| `({_ID})-[^`]*` \|", section(text, "Red-cell owners"), re.MULTILINE)
    return set(re.findall(rf"^#{{2,4}} ({_ID})\. ", text, re.MULTILINE)) | set(owners)


def unresolved_ids(text: str, headings: set[str]) -> list[str]:
    """Each roadmap ID that ``text`` names as an owner and that has no heading.

    A link to the roadmap at a pinned commit names the item as it stood then, so absolute
    URLs are dropped first.
    """
    text = re.sub(r"https?://\S+", "", text)
    found = []
    for form in OWNER_FORMS:
        for match in form.finditer(text):
            raw = match.group(1)
            item = raw[0].upper() + raw[1:]
            if item not in headings:
                found.append(f"{item}: {match.group(0)!r}")
    return found


def reader_text(path: Path) -> str:
    """A page's source text; a notebook's cell sources, without stored outputs."""
    if path.suffix == ".ipynb":
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        return "\n\n".join("".join(cell["source"]) for cell in cells)
    return path.read_text(encoding="utf-8")


def pages() -> list[Path]:
    """Every reader-facing page except the delivered list, which names removed items."""
    return [path for path in READER_FACING if path != DELIVERED]


def test_every_roadmap_item_a_source_names_as_an_owner_has_a_heading() -> None:
    headings = roadmap_headings()
    problems = [
        f"{path.relative_to(ROOT)}: {item}"
        for path in sorted(SRC.rglob("*.py"))
        for item in unresolved_ids(path.read_text(encoding="utf-8"), headings)
    ]
    assert not problems, "\n".join(problems)


def test_every_roadmap_item_a_page_names_as_an_owner_has_a_heading() -> None:
    headings = roadmap_headings()
    problems = [
        f"{path.relative_to(ROOT)}: {item}"
        for path in pages()
        for item in unresolved_ids(reader_text(path), headings)
    ]
    assert not problems, "\n".join(problems)


#: The headings the self-tests resolve against, so they do not depend on the live roadmap.
SYNTHETIC_HEADINGS = {"X53", "F5", "X82"}


@pytest.mark.parametrize(
    "line",
    [
        "the gap is tracked (P1 in docs/roadmap.md).",
        "vector treatment (P1 in ``docs/roadmap.md``).",
        "P1 in the roadmap is the condition that reopens it",
        "An ``IMPLEMENTATION_GAP`` record with roadmap ``P1``.",
        "| refused | `implementation_gap`, roadmap P1 |",
        # Split, so the documentation-link test does not read a citation of a removed item.
        "docs/roadmap.md" + " P1 tracks the point estimate.",
        "refuses under P1 (see ../roadmap.md#p1-ep-learner), because",
    ],
)
def test_the_generic_check_sees_each_form_of_a_removed_item(line: str) -> None:
    assert unresolved_ids(line, SYNTHETIC_HEADINGS)


@pytest.mark.parametrize(
    "line",
    [
        "X53 in docs/roadmap.md tracks this.",
        "open (roadmap X53).",
        "refuses under F5 (see ../roadmap.md#f5-other-refused-c-tmle-and-dr-tmle-compositions).",
        "An ``IMPLEMENTATION_GAP`` record with roadmap ``X82``.",
    ],
)
def test_the_generic_check_passes_an_item_with_a_heading(line: str) -> None:
    assert not unresolved_ids(line, SYNTHETIC_HEADINGS)
