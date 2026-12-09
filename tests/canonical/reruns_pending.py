"""The ledger of studies whose committed run predates a result-determining change.

``tests/canonical/reruns-pending.md`` holds the rows and states the rules;
``tests/unit/test_reruns_pending.py`` enforces them.  A test that refits a committed row asks
:func:`is_pending` whether to expect the refit to fail.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tests.documents import pipe_table

__all__ = ["LABEL", "LEDGER", "MARKER", "Pending", "is_pending", "pending", "section"]

ROOT: Final = Path(__file__).resolve().parents[2]
LEDGER: Final = ROOT / "tests" / "canonical" / "reruns-pending.md"
#: The method-evidence pages a row's ``section`` names.
PAGES: Final = ROOT / "docs" / "technical-reference" / "method-evidence"
#: The words every listed study's section, its grid row and each page citing it carry.
LABEL: Final = "Rerun pending"
#: The opening of the note a listed section starts with.
MARKER: Final = f"**{LABEL}.**"
COLUMNS: Final = ("manifest", "sha256", "section", "moved", "owner")
_HEADING: Final = re.compile(r"^(#+) (.*)$")


@dataclass(frozen=True)
class Pending:
    """One row of the ledger.

    Parameters
    ----------
    manifest : str
        The study's directory under ``tests/canonical``.
    sha256 : str
        The digest of its ``manifest.json`` when the change merged.
    document : str
        The method-evidence page, under ``docs/technical-reference/method-evidence``.
    anchor : str
        The heading, at any level, of the part of the page that describes the run.
    moved : str
        Which results the change moves.
    owner : str
        The fix of the roadmap's Fixes table that owns the regeneration, as ``fix <order>``.
    """

    manifest: str
    sha256: str
    document: str
    anchor: str
    moved: str
    owner: str

    @property
    def path(self) -> Path:
        """The pinned ``manifest.json``."""
        return ROOT / "tests" / "canonical" / self.manifest / "manifest.json"

    @property
    def current(self) -> bool:
        """Whether the committed manifest is still the one the row pinned."""
        return hashlib.sha256(self.path.read_bytes()).hexdigest() == self.sha256


def pending() -> dict[str, Pending]:
    """Every row of the ledger, keyed by its study directory."""
    rows: dict[str, Pending] = {}
    for row in pipe_table(LEDGER, COLUMNS):
        document, _, anchor = row["section"].strip("`").partition("#")
        entry = Pending(
            manifest=row["manifest"].strip("`"),
            sha256=row["sha256"].strip("`"),
            document=document,
            anchor=anchor,
            moved=row["moved"],
            owner=row["owner"],
        )
        if entry.manifest in rows:
            raise ValueError(f"{LEDGER.name} lists {entry.manifest} twice")
        rows[entry.manifest] = entry
    return rows


def is_pending(manifest: str) -> bool:
    """Whether the study in ``tests/canonical/<manifest>`` waits on its regeneration."""
    return manifest in pending()


def _slug(heading: str) -> str:
    kept = "".join(c for c in heading.casefold() if c.isalnum() or c in " -_")
    return kept.strip().replace(" ", "-")


def section(document: Path, anchor: str) -> tuple[int, int]:
    """The half-open line range under the heading ``anchor`` names, at any level.

    The range ends at the next heading of the same or a higher level.
    """
    lines = document.read_text(encoding="utf-8").splitlines()
    for start, line in enumerate(lines):
        match = _HEADING.match(line)
        if match and _slug(match.group(2)) == anchor:
            level = len(match.group(1))
            stop = next(
                (
                    index
                    for index in range(start + 1, len(lines))
                    if (other := _HEADING.match(lines[index])) and len(other.group(1)) <= level
                ),
                len(lines),
            )
            return start, stop
    raise LookupError(f"{document} has no heading {anchor!r}")
