r"""Every relative link in the documentation resolves, file and anchor.

**This is the same kind of check as** :class:`tests.unit.test_registry.TestEvidenceManifest`: two things that
have to agree, kept in agreement by a test rather than by care.  The documentation is the argument
this repository makes -- ``docs/architecture-invariants.md`` states each standing decision beside
the evidence that supports it and the condition that would reopen it -- so a link that silently
stops resolving turns a cited decision into an unsupported one.

**And it fails silently, which is why it needs a test.**  A wrong anchor renders as an ordinary
link: it is only on the click that the reader lands at the top of the page instead of at the
section, and the page is long enough that this reads as the section having been deleted.  Four
were found this way, and two of them had been wrong since the section they pointed at was
renamed.

Two kinds of mistake are checked, and a third is refused rather than checked:

* a relative **path** that does not exist -- a moved or renamed file;
* a **fragment** naming no heading in the destination -- a renamed heading, or a slug guessed
  rather than derived;
* and a heading whose slug this module cannot derive *exactly* is a test failure asking for the
  heading to be reworded, rather than a check that is skipped.  See :func:`slug`.

**Source files are checked too, and the reason is a link this module once missed.**  A
restructure deleted ``docs/roadmap.md``'s *Current limitations* section while a docstring in
:mod:`tests.unit.test_oracle_reductions` still linked to that anchor, and the whole sweep passed
green: the globs below used to cover ``*.md`` alone, so a markdown link inside a Python docstring
was invisible to exactly the check written to catch it.  :data:`SOURCES` closes that.  It reaches
only ``[text](target)`` forms -- prose that names ``docs/roadmap.md`` in double backticks is still
unchecked, and there is a lot of it -- so this is one hole closed rather than the class solved.
"""

from __future__ import annotations

import ast
import functools
import importlib
import json
import re
import unicodedata
from pathlib import Path

import pytest

from cleverly.exceptions import Refusal
from tests.documents import DOCUMENTS, NOTEBOOKS, ROOT
from tests.studies.evidence.checkout import omitted

#: Study files a lean checkout leaves out: committed, so a link to one is sound. Empty in a full
#: checkout, CI's included.
LEFT_OUT = frozenset(omitted(ROOT))

#: Every Python file that may carry a cross-reference in a docstring or comment.  These are not
#: link *destinations* -- nothing anchors into a module -- but they are link *sources*, and a
#: reference that rots here rots as silently as one in a document.
SOURCES = sorted(
    {
        *ROOT.glob("src/**/*.py"),
        *ROOT.glob("tests/**/*.py"),
    }
)

#: A fenced block, so a link *inside* an example is not read as a link.  Several documents quote
#: markdown, and a command line carrying ``](`` is not a cross-reference.
FENCE = re.compile(r"^\s*(```|~~~)")

#: ``[text](target)`` with no whitespace in the target, which is the only form used here.
LINK = re.compile(r"\]\(([^)\s]+)\)")

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")


def slug(heading: str) -> str:
    """GitHub's own anchor rule, for the subset of it this repository stays inside.

    Lowercase, drop inline markup, drop everything that is not alphanumeric, a space, a hyphen or
    an underscore, then hyphenate the spaces.

    **Underscores are kept**, and getting that wrong is what made a first version of this check
    report two correct links as broken: ``### Reporting `R_Q` and `R_g` separately`` anchors at
    ``reporting-r_q-and-r_g-separately``, because an underscore inside a word is not emphasis.
    Emphasis in this repository's headings is written with ``*``.
    """
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = re.sub(r"`|\*\*|\*|~~", "", text)
    kept = "".join(c for c in text.lower() if c.isalnum() or c in " -_")
    return kept.strip().replace(" ", "-")


def ambiguous(heading: str) -> list[str]:
    """Characters whose slug this module cannot derive, so a heading must not carry them.

    **One class, and it is narrower than the obvious guess.**  Superscripts and subscripts are
    *not* here -- ``²`` and ``₀`` are category ``No``, and ``str.isalnum`` is true of both, so
    :func:`slug` keeps them exactly as GitHub does and ``O(T² n)`` needs no rewording.  What
    cannot be derived is a **combining mark**: ``D̂`` is ``D`` followed by ``U+0302``, which is not
    alphanumeric, so :func:`slug` drops it and GitHub keeps it.

    Rather than encode a guess, a heading carrying one fails this module and is reworded -- the
    notation belongs in the section's first line, where it can be written however it reads best
    and no anchor depends on it.  ``P₀D̂`` was exactly this case, and the one link to it had
    guessed ``#evaluating-pd-...``, which is what the guess looks like when it is wrong.
    """
    return [c for c in heading if unicodedata.combining(c) != 0]


def headings(text: str) -> list[str]:
    """Every heading outside a fenced block."""
    out: list[str] = []
    fenced = False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        found = HEADING.match(line)
        if found:
            out.append(found.group(2))
    return out


def links(text: str) -> list[str]:
    """Every link target outside a fenced block."""
    out: list[str] = []
    fenced = False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            out.extend(LINK.findall(line))
    return out


def readable(path: Path) -> str:
    """The markdown a reader sees: a notebook's markdown cells, or a document's whole text."""
    if path.suffix != ".ipynb":
        return path.read_text(encoding="utf-8")
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    markdown = ("".join(cell["source"]) for cell in cells if cell["cell_type"] == "markdown")
    return "\n".join(markdown)


#: A published notebook is a link source and a link destination like any Markdown page.  The
#: examples are notebooks, and a Markdown page links into them by heading.
LINKED = sorted({*DOCUMENTS, *NOTEBOOKS})

ANCHORS = {path: {slug(head) for head in headings(readable(path))} for path in LINKED}


def test_there_are_documents_to_check() -> None:
    """The negative control: a glob that stopped matching would make every test below vacuous."""
    assert len(DOCUMENTS) > 10
    assert len(SOURCES) > 10
    assert ROOT / "docs" / "roadmap.md" in ANCHORS
    # The document this module's own rationale rests on: standing decisions live here, and a
    # rename that quietly emptied it would leave every cited decision unsupported.
    assert ROOT / "docs" / "architecture-invariants.md" in ANCHORS


@pytest.mark.parametrize("path", LINKED, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_heading_has_a_derivable_anchor(path: Path) -> None:
    """No heading carries a character whose anchor this module has to guess at.

    A policy rather than a limitation: the alternative is a check that skips the headings most
    likely to be linked wrongly, which is where the guessing happens.
    """
    offenders = {head: ambiguous(head) for head in headings(readable(path))}
    carrying = {head: found for head, found in offenders.items() if found}

    assert not carrying, (
        f"{path.relative_to(ROOT)} has heading(s) whose GitHub anchor cannot be derived here: "
        f"{carrying}. Move the notation into the section's first line and give the heading a "
        "plain-text title"
    )


def unresolved(path: Path, targets: list[str]) -> list[str]:
    """Both halves of each target: the file exists, and the fragment names one of its headings."""
    broken: list[str] = []
    for target in targets:
        if target.startswith(("http://", "https://", "mailto:", "#!")):
            continue
        relative, _, fragment = target.partition("#")
        destination = (path.parent / relative).resolve() if relative else path
        if relative and not destination.exists():
            broken.append(f"{target} -- no such file")
            continue
        if not fragment:
            continue
        known = ANCHORS.get(destination)
        if known is None:
            # A fragment into a file outside the documentation set -- source, or a directory.
            # Not this module's to adjudicate, and the path itself was checked above.
            continue
        if fragment not in known:
            broken.append(f"{target} -- no heading anchors at #{fragment}")
    return broken


@pytest.mark.parametrize("path", LINKED, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_relative_link_resolves(path: Path) -> None:
    """Both halves of a target: the file exists, and the fragment names one of its headings."""
    broken = unresolved(path, links(readable(path)))
    assert not broken, f"{path.relative_to(ROOT)}: " + "; ".join(broken)


#: Table columns whose job is to send the reader somewhere.  A cell in one of them is a promise
#: that a click lands on the explanation, so prose such as "this section", or a section named in
#: quotes beside a link to its page, is a dead end however true it is.
NAVIGATION_COLUMNS = frozenset({"where to read", "read more", "page", "guide", "read"})

#: The pages a reader of the site or the repository front page clicks through.  ``CLAUDE.md``
#: routes agents to files by path, which is what its reader needs, so it is not one of them.
PUBLISHED = [
    path for path in DOCUMENTS if path == ROOT / "README.md" or path.is_relative_to(ROOT / "docs")
]

#: A table row, and the header separator that marks the row above it as the header.
TABLE_ROW = re.compile(r"^\|.*\|\s*$")
TABLE_RULE = re.compile(r"^\|(\s*:?-{3,}:?\s*\|)+\s*$")

#: A link to a page, then a section of it named in quotes: the section named instead of linked.
QUOTED_SECTION = re.compile(r'\]\([^)]*\),? (?:and )?"')


def cells(row: str) -> list[str]:
    """The cells of one Markdown table row, an escaped ``\\|`` kept inside its cell."""
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", row.strip()[1:-1])]


def navigation_cells(text: str) -> list[tuple[int, str, str]]:
    """``(line, column header, cell)`` for each body cell of a navigation column."""
    lines = text.splitlines()
    found: list[tuple[int, str, str]] = []
    fenced = False
    index = 0
    while index < len(lines):
        line = lines[index]
        if FENCE.match(line):
            fenced = not fenced
        header = (
            not fenced
            and TABLE_ROW.match(line)
            and index + 1 < len(lines)
            and TABLE_RULE.match(lines[index + 1])
        )
        if not header:
            index += 1
            continue
        names = [name.lower() for name in cells(line)]
        columns = [k for k, name in enumerate(names) if name in NAVIGATION_COLUMNS]
        index += 2
        while index < len(lines) and TABLE_ROW.match(lines[index]):
            row = cells(lines[index])
            # A short row reports its missing navigation cell as empty instead of skipping it.
            found.extend((index + 1, names[k], row[k] if k < len(row) else "") for k in columns)
            index += 1
    return found


def dead_ends(text: str, name: str = "") -> list[str]:
    """Each navigation cell that carries no link, links its own page's top, or quotes a section.

    ``name`` is the page's file name, so a link back to the page itself with no section counts as
    the "this page" it stands for.
    """
    out: list[str] = []
    for line, column, cell in navigation_cells(text):
        targets = LINK.findall(cell)
        if not targets:
            out.append(f"line {line}, {column!r}: {cell!r} links nowhere")
        elif any(target in {"#", name} for target in targets if target):
            out.append(f"line {line}, {column!r}: {cell!r} links its own page with no section")
        elif QUOTED_SECTION.search(cell):
            out.append(f"line {line}, {column!r}: {cell!r} names a section in quotes; link it")
    return out


def test_the_navigation_cell_check_reports_dead_ends() -> None:
    """The negative control: each kind of dead end is caught, and a linked cell passes."""
    page = "\n".join(
        [
            "| method | where to read |",
            "| --- | --- |",
            "| `A` | this section |",
            # Split at ``](`` so the source-link sweep does not read these as real links.
            "| `B` | [estimands]" + '(estimands.md), "Known regimes" |',
            "| `C` | [known regimes]" + "(estimands.md#known-regimes) |",
            "| `D` | [this page]" + "(methods.md) |",
            "| `E` |",
            "",
            "```text",
            "| method | page |",
            "| --- | --- |",
            "| fenced | not a table |",
            "```",
        ]
    )
    reported = dead_ends(page, "methods.md")
    assert len(reported) == 4, reported
    assert "this section" in reported[0]
    assert "quotes" in reported[1]
    assert "its own page" in reported[2]
    assert "links nowhere" in reported[3]


def test_the_navigation_cell_check_finds_tables() -> None:
    """A pattern that stopped matching would pass every page, so the sweep must find cells."""
    found = sum(len(navigation_cells(readable(path))) for path in PUBLISHED)
    assert found > 100, f"only {found} navigation cells matched; check TABLE_ROW and TABLE_RULE"


@pytest.mark.parametrize("path", PUBLISHED, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_navigation_cell_links_its_target(path: Path) -> None:
    """Every cell of a "where to read" style column links where it sends the reader.

    :func:`test_every_relative_link_resolves` catches a link that points nowhere; this catches a
    link that was never written.  The methods table of the user guide once answered six rows
    with "this section", and the capability map named twenty sections in quotes beside a link to
    their page, half of them on a page the section had since left.
    """
    found = dead_ends(readable(path), path.name)
    assert not found, f"{path.relative_to(ROOT)}: " + "; ".join(found)


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_documentation_link_in_source_resolves(path: Path) -> None:
    """The same two halves, for links written inside docstrings and comments.

    **Narrowed to targets naming a markdown file on purpose.**  ``]( `` is not rare in Python --
    ``handlers[name](arg)`` matches :data:`LINK` and means nothing -- so an unfiltered sweep would
    report call expressions as broken documentation.  The filter costs the ability to catch a link
    to a non-markdown path and buys a check that does not cry wolf.
    """
    targets = [target for target in links(path.read_text(encoding="utf-8")) if ".md" in target]
    broken = unresolved(path, targets)
    assert not broken, f"{path.relative_to(ROOT)}: " + "; ".join(broken)


#: A link into this repository's own source on GitHub, as the technical reference writes them.
#: The branch is part of the pattern rather than a capture: a link pinned to a tag or a commit is
#: a deliberate snapshot and is not claiming to track the tree this test runs against.
REPOSITORY_SOURCE = re.compile(
    r"^https://github\.com/esbraun/cleverly-tmle/(?:blob|tree)/main/(?P<path>[^#?]+)"
)


def repository_targets(text: str) -> list[str]:
    """The repository-relative path of every ``blob/main`` or ``tree/main`` link in ``text``."""
    return [
        found.group("path").rstrip("/")
        for found in (REPOSITORY_SOURCE.match(target) for target in links(text))
        if found is not None
    ]


def test_the_source_link_sweep_finds_something() -> None:
    """The negative control, and it is not hypothetical.

    The technical reference is built almost entirely out of these links, so a pattern that stopped
    matching would report every one of them as fine.
    """
    found = sum(len(repository_targets(path.read_text(encoding="utf-8"))) for path in DOCUMENTS)
    assert found > 20, f"only {found} repository source links matched; check REPOSITORY_SOURCE"


@pytest.mark.parametrize("path", DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_repository_source_link_resolves(path: Path) -> None:
    """A link naming a file in this repository names one that exists.

    **Why this is separate from :func:`test_every_relative_link_resolves`.**  That check skips
    anything beginning ``https://``, which is right for a DOI and wrong for a link into this tree:
    the technical reference cites its own modules and tests by absolute URL so the rendered site
    resolves them, and thirty-odd such links were invisible to the sweep written to catch exactly
    the failure they are prone to.  A renamed module leaves them pointing at a GitHub 404, which
    reads to a reader as the implementation having been deleted rather than moved -- the same
    silent rot the fragment check exists for, one level out.

    Only ``main`` is checked.  A link pinned to a tag or a commit is a snapshot of something that
    was true then, and asserting it against the working tree would be asserting the wrong thing.
    """
    broken = [
        target
        for target in repository_targets(path.read_text(encoding="utf-8"))
        if not (ROOT / target).exists() and target not in LEFT_OUT
    ]
    assert not broken, (
        f"{path.relative_to(ROOT)}: no such path in this repository: {broken}. "
        f"A blob/main link is a claim about the current tree; update it or pin it to a commit"
    )


#: The roadmap item id in a prose citation, which is the form the runtime refusal messages
#: use.  ``LINK`` cannot see these: a refusal is a sentence a user reads in an exception, not
#: a rendered link, so it names the file and the item rather than anchoring into it.
ROADMAP_CITATION = re.compile(r"docs/roadmap\.md ([A-Z]+\d+)")

#: ``### F13. Longitudinal simulated-confounding replay`` and its siblings, keyed by item id.
ROADMAP_ITEMS = {
    head.split(".", 1)[0]: head
    for head in headings((ROOT / "docs" / "roadmap.md").read_text(encoding="utf-8"))
    if "." in head
}


def rule_texts(rule: object) -> list[str]:
    """Every string a fit-wide refusal rule can return, inline or by named constant.

    A rule returns either a literal, which is one of its code constants, or a module-level
    constant, which is a global it loads by name.  Reading both means a citation added in
    either form is covered without a hand-written list.
    """
    code = rule.__code__  # type: ignore[attr-defined]
    module = importlib.import_module(rule.__module__)  # type: ignore[attr-defined]
    found = [constant for constant in code.co_consts if isinstance(constant, str)]
    for name in code.co_names:
        value = getattr(module, name, None)
        if isinstance(value, str):
            found.append(value)
        elif isinstance(value, Refusal):
            found.append(value.message())
            if value.roadmap is not None:
                found.append(f"docs/roadmap.md {value.roadmap}")
    # A rule that builds its record inline names the item as a ``roadmap=`` literal, which
    # the compiled code holds as a short string beside the other constants.
    found.extend(
        f"docs/roadmap.md {constant}"
        for constant in code.co_consts
        if isinstance(constant, str) and re.fullmatch(r"[A-Z]+\d+", constant)
    )
    return found


def test_every_roadmap_item_a_refusal_cites_exists() -> None:
    """A refusal that cites a roadmap item cites one the roadmap still declares.

    ``simulated_confounding`` refuses seven compositions by naming the artifact each one needs
    and the roadmap item that tracks it.  The citation is prose, so
    :func:`test_every_documentation_link_in_source_resolves` does not see it, and renaming an
    item leaves the user an id that resolves to nothing.  This pull request renamed ``F14`` to
    ``X8``, which is the rot in question.

    Driven off :data:`~cleverly.sensitivity._simulated_confounding_request._FIT_WIDE_RULES`
    rather than a list, so a rule that cites a new item is checked the day it is added.
    """
    from cleverly.sensitivity._simulated_confounding_request import (
        _FIT_WIDE_RULES,
        _INTERMEDIATE_REFUSAL,
        _MISSING_OUTCOME_REFUSAL,
        _MISSING_TREATMENT_REFUSAL,
    )

    cited = {
        item
        for _name, rule in _FIT_WIDE_RULES
        for text in rule_texts(rule)
        for item in ROADMAP_CITATION.findall(text)
    }
    # X82 part F made these three stops depend on the grid, so they left the fit-wide
    # table.  Their citations still reach the user.
    for refusal in (_MISSING_OUTCOME_REFUSAL, _MISSING_TREATMENT_REFUSAL, _INTERMEDIATE_REFUSAL):
        cited.update(ROADMAP_CITATION.findall(refusal.message()))
    # The longitudinal rule hands a longitudinal result to its own ordered table.
    from cleverly.sensitivity._simulated_confounding_longitudinal import LONGITUDINAL_RULES

    for _name, rule in LONGITUDINAL_RULES:
        for text in rule_texts(rule):
            cited.update(ROADMAP_CITATION.findall(text))

    # The negative control.  A rule table read through the wrong attribute, or a citation
    # reworded past ``ROADMAP_CITATION``, would make the assertion below vacuously true.
    # The floor is four: the rules cite X82, F12, F13 and F15, because RM43 moved the
    # F8, F9, F10 and F11 citations into one row, and X82 absorbed X47 and X48.
    assert len(cited) >= 4, f"only {sorted(cited)} matched; check ROADMAP_CITATION"
    missing = sorted(item for item in cited if item not in ROADMAP_ITEMS)
    assert not missing, (
        f"refusal messages cite roadmap item(s) docs/roadmap.md does not declare: {missing}. "
        f"Declared items are {sorted(ROADMAP_ITEMS)}"
    )


def test_the_plugin_limit_refusal_cites_a_roadmap_item_that_exists() -> None:
    """The plug-in bound's refused limits name the item that holds the missing derivation.

    Read from the text the caller receives: a source scan reads each line, and a citation split
    across two string literals would pass it.  A learner clause carries the stem's F26 sentence
    and the record names F26.  A fold clause carries neither, because F26 does not track a
    declared model that failed a numerical check.
    """
    from cleverly.sensitivity._mechanism_stack import _refusal

    learner = _refusal(
        "other_learner", "the treatment learner is Forest, not LogisticRegression", learner=True
    )
    cited = ROADMAP_CITATION.findall(learner.text)
    assert cited == ["F26"]
    assert set(cited) <= set(ROADMAP_ITEMS)
    assert learner.roadmap == "F26"

    fold = _refusal("singular", "the information matrix of the mechanism in fold 0 is singular")
    assert ROADMAP_CITATION.findall(fold.text) == []
    assert fold.roadmap is None


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: str(p.relative_to(ROOT)))
def test_every_roadmap_item_cited_in_source_exists(path: Path) -> None:
    """The same check one level out, for any prose citation in any module or test.

    The rule table is where these citations live today.  The habit is not confined to it,
    and a citation written into a docstring rots exactly as quietly.
    """
    missing = sorted(
        {
            item
            for item in ROADMAP_CITATION.findall(path.read_text(encoding="utf-8"))
            if item not in ROADMAP_ITEMS
        }
    )
    assert not missing, (
        f"{path.relative_to(ROOT)} cites roadmap item(s) that do not exist: {missing}"
    )


#: ``tests/<path>.py::<Name>``: a test module and a class or function it defines.
TEST_REFERENCE = re.compile(r"(tests/[\w/]+\.py)::(\w+)")

#: A ``:class:`` role on a ``Test`` class inside a test module, which names a class of that module.
LOCAL_TEST_CLASS = re.compile(r":class:`(Test\w+)`")


@functools.cache
def defined_names(path: Path) -> frozenset[str]:
    """Every class and function name that ``path`` defines, at any depth."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return frozenset(
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    )


def test_every_named_test_exists() -> None:
    """A reference to a test names a class or function that the test module defines.

    RM16 found three references to test classes that a rename had removed: two to
    ``TestTheReportedCurveIsNotAlwaysCentred`` and one to
    ``TestTheExtraEquationsAreIllConditionedWhereTheMechanismIsRight``.  The link sweep above
    reads ``[text](target)`` forms only, so it saw neither kind.  The count assertion is the
    negative control: a pattern that stopped matching would report every reference as fine.
    """
    broken: list[str] = []
    checked = 0
    for path in [*SOURCES, *DOCUMENTS]:
        for found in TEST_REFERENCE.finditer(path.read_text(encoding="utf-8")):
            module, name = found.groups()
            checked += 1
            target = ROOT / module
            if not target.exists() or name not in defined_names(target):
                broken.append(f"{path.relative_to(ROOT)}: {found.group(0)}")
    for path in SOURCES:
        if path.relative_to(ROOT).parts[0] != "tests":
            continue
        text = path.read_text(encoding="utf-8")
        names = defined_names(path)
        for found in LOCAL_TEST_CLASS.finditer(text):
            checked += 1
            if found.group(1) not in names:
                broken.append(f"{path.relative_to(ROOT)}: {found.group(0)}")
    assert checked > 20, f"only {checked} test references matched; check the patterns"
    assert not broken, "references to tests that do not exist: " + "; ".join(broken)


#: A repository path cited in backticks on a reader-facing page: it starts ``tests/`` or
#: ``src/cleverly/``, ends in one of a closed list of extensions, and is followed by the closing
#: backtick, a ``:line`` or ``::Name`` suffix, a closing parenthesis or a space.  A dotted name
#: such as ``tests/parallel.available_cores()`` carries no listed extension and is not read.
CITED_PATH = re.compile(
    r"`(?P<path>(?:tests|src/cleverly)/[^`\s:()]*?"
    r"\.(?:py|R|csv|md|json|parquet|gz|txt|toml|yml|yaml|ipynb))(?=[`:) ])"
)

#: A candidate carrying one of these is a placeholder, not a path.
PLACEHOLDER = re.compile(r"[<>*{}]|\.\.\.")

#: ``(page, path)`` citations that name no file of this repository, each with its reason.
CITED_PATH_EXEMPTIONS = {
    (
        "docs/references.md",
        "tests/testthat/test-double-robustness.R",
    ): "a path inside the external R package the entry cites",
}


def missing_cited_paths(page: Path, relative: str) -> tuple[int, list[str]]:
    """Count the repository paths ``page`` cites in backticks, and list the missing ones.

    Parameters
    ----------
    page : Path
        The page to read.
    relative : str
        The page's path from the repository root, which the exemptions are keyed by.

    Returns
    -------
    tuple of (int, list of str)
        How many citations were checked, and ``line: path`` for each that names no file.
    """
    checked = 0
    missing: list[str] = []
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), start=1):
        for found in CITED_PATH.finditer(line):
            cited = found.group("path")
            if PLACEHOLDER.search(cited) or (relative, cited) in CITED_PATH_EXEMPTIONS:
                continue
            checked += 1
            if not (ROOT / cited).exists() and cited not in LEFT_OUT:
                missing.append(f"{number}: {cited}")
    return checked, missing


def test_every_cited_repository_path_in_the_docs_exists() -> None:
    """A page that cites a test, study or artifact in backticks cites one that exists.

    A method-evidence page cited ``tests/e2e/test_ltmle_targeting_slow.py`` as the measurement
    behind a limitation, and no such file existed; the link sweeps read ``[text](target)`` forms
    only, so a backticked path was invisible to them.  Docstrings are out of scope: some hashed
    reference sources cite paths, and their bytes cannot change without a rerun.  The count is
    the negative control.
    """
    checked = 0
    missing: list[str] = []
    for page in DOCUMENTS:
        relative = page.relative_to(ROOT).as_posix()
        count, found = missing_cited_paths(page, relative)
        checked += count
        missing += [f"{relative}:{entry}" for entry in found]
    assert checked > 1500, f"only {checked} cited paths matched; check CITED_PATH"
    assert missing == [], f"these cited repository paths do not exist: {missing}"


def test_the_cited_path_check_reports_a_missing_file(tmp_path: Path) -> None:
    """A copy of a real page with one cited path renamed to a missing file is reported."""
    relative = "docs/technical-reference/method-evidence/ordinary-end-of-study-longitudinal-tmle.md"
    text = (ROOT / relative).read_text(encoding="utf-8")
    original = "`tests/unit/test_datasets_longitudinal.py`"
    assert text.count(original) == 1, f"the mutation target {original} moved"
    copy = tmp_path / "page.md"
    copy.write_text(text.replace(original, "`tests/unit/test_no_such_module.py`"), "utf-8")
    assert missing_cited_paths(ROOT / relative, relative)[1] == []
    checked, missing = missing_cited_paths(copy, relative)
    assert checked > 0
    assert missing == [f"{_line_of(text, original)}: tests/unit/test_no_such_module.py"]


def _line_of(text: str, needle: str) -> int:
    return text[: text.index(needle)].count("\n") + 1


#: A citation of the private planning repository or of its decision trail.  The technical
#: reference states what a study fixed and why; the plan id, its revision and section, the
#: planning repository, a design-review label and the person who decided are not evidence a
#: reader can open.  Case-sensitive as written.
PRIVATE_PLAN = re.compile(
    r"cleverly-beta-plans|plans repo|[Pp]lan X[0-9]+|\bX[0-9]+[a-z]? plan\b"
    r"|X[0-9]+(-[A-Z0-9]+)?-plan\.md|\bP[0-9] plan\b|plan amendment|amendments? rev"
    r"|repo owner|owner.s decision|\bthe owner (decided|chose|amended)|\bowner (accepted|set)\b"
    r"|decision E[0-9]|design review|\bTRACKER\b|_x[0-9]+/"
)

TECHNICAL_REFERENCE = sorted((ROOT / "docs" / "technical-reference").rglob("*.md"))


def private_plan_citations(page: Path) -> list[str]:
    """``line: match`` for each citation of the private plans on ``page``."""
    return [
        f"{number}: {found.group(0)}"
        for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), start=1)
        for found in PRIVATE_PLAN.finditer(line)
    ]


def test_no_technical_reference_page_cites_the_private_plans() -> None:
    """No technical-reference page cites the planning repository or its decision trail.

    Forty-one pages cited a plan id, an amendment revision, a design-review label or the person
    and date of a decision, which a reader of this repository cannot open.  The roadmap and the
    contributor pages are out of scope; they may name plans.
    """
    assert len(TECHNICAL_REFERENCE) > 100
    found = [
        f"{page.relative_to(ROOT)}:{entry}"
        for page in TECHNICAL_REFERENCE
        for entry in private_plan_citations(page)
    ]
    assert found == [], f"these pages cite the private plans: {found}"


@pytest.mark.parametrize(
    "phrase", ["The X11 plan fixed", "in the plans repository", "the owner chose"]
)
def test_the_private_plan_check_reports_a_planted_citation(tmp_path: Path, phrase: str) -> None:
    """A citation written into a copy of a clean page is reported, and the clean copy is not."""
    source = TECHNICAL_REFERENCE[0]
    clean = tmp_path / "clean.md"
    clean.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    assert private_plan_citations(clean) == []
    planted = tmp_path / "planted.md"
    planted.write_text(clean.read_text(encoding="utf-8") + f"\n{phrase} the cells.\n", "utf-8")
    assert len(private_plan_citations(planted)) == 1
