"""The prose report reads what a reader reads, and each of its rules can fire.

Nothing here judges the documentation's prose: ``python -m tests.prose`` is advice to a writer, and
:mod:`tests.prose` says why no check enforces it.  These tests keep the scanner from reporting a
clean tree because it reads nothing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests import prose
from tests.documents import NOTEBOOKS, READER_FACING, ROOT, reader_facing
from tests.notebooks import code_cells

#: A floor on the set, so a glob that stopped matching cannot report success over nothing.  Well
#: under the count at the time of writing, because this is a guard and not a census.
_EXPECTED_DOCUMENTS = 40


def test_the_scan_reaches_something() -> None:
    """Every assertion below passes on an empty set, so the set is checked first."""
    assert len(READER_FACING) >= _EXPECTED_DOCUMENTS, (
        f"only {len(READER_FACING)} reader-facing sources found; check documents.READER_FACING"
    )
    suffixes = {path.suffix for path in READER_FACING}
    assert suffixes == {".md", ".rst", ".ipynb"}, (
        f"the scan reaches {sorted(suffixes)}; a format dropped here is a format nothing reads"
    )
    assert NOTEBOOKS, "no notebook in the reader-facing set; check documents.reader_facing"


def test_the_scan_drops_a_generated_or_autosaved_copy(tmp_path: Path) -> None:
    """Jupyter's checkpoint of the published notebook is not a second published notebook.

    ``.ipynb_checkpoints`` is a dot-directory, and ``Path.glob`` walks one like any other.  An
    unfiltered scan therefore grew a second notebook the moment somebody opened the first, and
    failed the fast tier on an untracked file.  The copies are checked beside the build output
    because a build directory reaches this set the same way.
    """
    (tmp_path / "README.md").write_text("# root\n", encoding="utf-8")
    published = tmp_path / "docs" / "examples"
    published.mkdir(parents=True)
    (published / "notebook.ipynb").write_text("{}\n", encoding="utf-8")
    (published / "guide.md").write_text("# guide\n", encoding="utf-8")
    for directory in ("_build", "generated", ".ipynb_checkpoints"):
        copy = published / directory
        copy.mkdir()
        (copy / "notebook.ipynb").write_text("{}\n", encoding="utf-8")
        (copy / "guide.md").write_text("# guide\n", encoding="utf-8")

    found = {path.relative_to(tmp_path).as_posix() for path in reader_facing(tmp_path)}

    assert found == {"README.md", "docs/examples/notebook.ipynb", "docs/examples/guide.md"}


@pytest.mark.parametrize("ancestor", ("_build", "generated", ".ipynb_checkpoints"))
def test_an_excluded_name_above_the_repository_does_not_empty_the_scan(
    tmp_path: Path, ancestor: str
) -> None:
    """Exclusions apply to repository-relative directories, not checkout ancestors."""
    root = tmp_path / ancestor / "repository"
    (root / "docs").mkdir(parents=True)
    (root / "README.md").write_text("# root\n", encoding="utf-8")
    (root / "docs" / "guide.md").write_text("# guide\n", encoding="utf-8")

    found = {path.relative_to(root).as_posix() for path in reader_facing(root)}

    assert found == {"README.md", "docs/guide.md"}


def test_the_scanner_sees_what_it_should_and_ignores_what_it_should_not() -> None:
    """A deliberate mutation, because a scanner that matches nothing reports a clean tree.

    This is the control the Vale rule never had: its em-dash token could not match, so it
    reported ``0 errors`` over the whole repository on a configuration that could not fail.
    """
    caught = prose.prose_lines("An em dash — here.\nA flag -- here.\n")
    assert [n for n, line in caught if any(d in line for d in prose.DASHES)] == [1, 2]

    exempt = prose.prose_lines("```bash\ngit diff main -- docs\n```\nA span `--` and ``a -- b``.\n")
    assert not [line for _, line in exempt if any(d in line for d in prose.DASHES)]

    assert prose.TRANSITION_RE.search("The identity holds. Thus, the sign is fixed.")
    assert not prose.TRANSITION_RE.search("The estimator is robust, efficient and consistent.")
    assert not prose.INTENSIFIER_RE.search(
        "row leverage, a robust and efficient estimator, a significant power gain"
    ), "the intensifier list must never reach a statistical term of art"


def test_the_notebook_reader_skips_code_and_output() -> None:
    """Markdown cells in, code cells and stored outputs out.

    A rendered dataframe draws its rules with hyphens, and ``----------  --  ---`` in the TWINS
    notebook contains the spaced double hyphen this scanner looks for.
    """
    for notebook in NOTEBOOKS:
        code = code_cells(json.loads(notebook.read_text(encoding="utf-8")))
        assert code, notebook
        assert any(cell.get("outputs") for cell in code), notebook
        text = prose.markdown_cells(notebook)
        assert "import " not in text, "a code cell reached the markdown-only text"


def test_a_cell_boundary_ends_a_paragraph(tmp_path: Path) -> None:
    """Two adjacent markdown cells are two paragraphs, as the rendered page shows them.

    Jupyter stores a cell's last line without a newline.  Joining cells with one newline made the
    last paragraph of one cell and the first paragraph of the next a single paragraph, and the
    scanner then reported an eight-sentence paragraph that no reader sees.
    """
    four = "One. Two. Three. Four."
    notebook = tmp_path / "cells.ipynb"
    notebook.write_text(
        json.dumps(
            {
                "cells": [
                    {"cell_type": "markdown", "source": ["# Title\n", "\n", four]},
                    {"cell_type": "code", "source": "print(1)", "outputs": []},
                    {"cell_type": "markdown", "source": [four]},
                    {"cell_type": "markdown", "source": [four]},
                ]
            }
        ),
        encoding="utf-8",
    )

    lines = prose.prose_lines(prose.markdown_cells(notebook))
    counts = [len(prose.sentences(text)) for _, text in prose.paragraphs(lines)]

    assert counts == [4, 4, 4]


@pytest.mark.parametrize("rule", prose.RULES)
def test_each_rule_is_reachable(rule: str) -> None:
    """A rule nothing can trigger is a rule that reports a clean tree forever."""
    samples = {
        "clause-dash": "A clause — and another.",
        "empty-transition": "The identity holds. Thus, the sign is fixed.",
        "empty-intensifier": "This is a crucial step.",
        "paragraph-length": " ".join(f"Sentence number {n} here." for n in range(1, 9)),
        "unlinked-claim": "A collaborative fit refuses the interval at every strategy.",
    }
    lines = prose.prose_lines(samples[rule])
    if rule == "unlinked-claim":
        assert prose.unlinked_claims("docs/user-guide/page.md", samples[rule])
    elif rule == "paragraph-length":
        found = [len(prose.sentences(text)) for _, text in prose.paragraphs(lines)]
        assert found and max(found) > prose.PARAGRAPH_SENTENCES
    else:
        matched = any(
            (any(d in line for d in prose.DASHES) if rule == "clause-dash" else False)
            or (prose.TRANSITION_RE.search(line) if rule == "empty-transition" else False)
            or (prose.INTENSIFIER_RE.search(line) if rule == "empty-intensifier" else False)
            for _, line in lines
        )
        assert matched, f"{rule} matched nothing in its own sample"


@pytest.mark.parametrize(
    "sentence",
    [
        "The simulation study of this method has not run yet.",
        "Two comparisons are planned and have not run.",
        "Every estimate is labelled experimental.",
        "C-TMLE refuses clusters at every setting except the derivative strategy.",
        "Only the parametric pair reports an interval, and others give no interval.",
    ],
)
def test_unlinked_claim_reports_a_claim_with_no_owner_link(sentence: str) -> None:
    assert prose.unlinked_claims("docs/user-guide/page.md", sentence) == [sentence]


def test_unlinked_claim_spares_a_linked_paragraph_and_other_readers() -> None:
    """A link to the owning page clears the paragraph; contributor and reference pages are out."""
    claim = "C-TMLE refuses clusters at every setting except the derivative strategy."
    # Built from parts so the link test, which also reads this file, sees no link to resolve.
    target = "../technical-reference/collaborative-tmle.md"
    linked = f"{claim} [Collaborative TMLE]" + f"({target}) says why."
    site = f"{claim} [The grid](https://example.org/technical-reference/grid.html) lists it."
    assert prose.unlinked_claims("docs/examples/page.ipynb", linked) == []
    assert prose.unlinked_claims("README.md", site) == []
    assert prose.unlinked_claims("docs/technical-reference/page.md", claim) == []
    assert prose.unlinked_claims("docs/development/page.md", claim) == []
    # A refusal that runs "before any learner" names when it runs, not what it covers.
    assert (
        prose.unlinked_claims("docs/user-guide/page.md", "It is refused before any learner.") == []
    )


#: C0 control characters other than tab, line feed and carriage return.  A backslash escape
#: that a shell heredoc collapsed leaves one behind: ``\beta`` becomes a backspace and ``eta``.
_CONTROL = re.compile("[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]")


def _control_characters(text: str) -> list[int]:
    # ``str.splitlines`` splits on a vertical tab and a form feed, so it would hide them.
    return [number for number, line in enumerate(text.split("\n"), 1) if _CONTROL.search(line)]


def test_no_source_holds_a_control_character() -> None:
    """A collapsed escape renders as broken math, and Sphinx does not warn about it."""
    sources = [*READER_FACING, *ROOT.glob("src/**/*.py"), *ROOT.glob("tests/**/*.py")]
    found = {
        str(path.relative_to(ROOT)): lines
        for path in sources
        if (lines := _control_characters(path.read_text(encoding="utf-8")))
    }
    assert not found, f"control characters at these lines: {found}"


def test_the_control_character_scan_sees_a_collapsed_escape() -> None:
    """The scan must find the defect it exists for."""
    assert _control_characters("$\x08eta_s$") == [1]
    assert _control_characters("$\\beta_s$\tand a tab") == []
