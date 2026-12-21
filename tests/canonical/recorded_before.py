"""The ledger of studies whose committed run predates a change that gives no reason to rerun.

``tests/canonical/recorded-before.md`` holds the rows and states the rules;
``tests/unit/test_recorded_before.py`` enforces them.  A test that refits a committed row asks
:func:`is_dated` whether the refit may differ.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tests.canonical.reruns_pending import PAGES, ROOT, is_pending
from tests.documents import pipe_table

__all__ = ["LEDGER", "MARKER", "Dated", "dated", "is_dated"]

LEDGER: Final = ROOT / "tests" / "canonical" / "recorded-before.md"
#: The opening of the note a listed section holds.
MARKER: Final = "**Recorded before"
COLUMNS: Final = ("manifest", "sha256", "section", "change", "moved", "stands")


@dataclass(frozen=True)
class Dated:
    """One row of the ledger.

    Parameters
    ----------
    manifest : str
        The study's directory under ``tests/canonical``.
    sha256 : str
        The digest of its ``manifest.json`` when the row was written.
    document : str
        The method-evidence page, under ``docs/technical-reference/method-evidence``.
    anchor : str
        The heading, at any level, of the part of the page that describes the run.
    change : str
        The change the committed run predates.
    moved : str
        Which results the change can move.
    stands : str
        Why the result stands.
    """

    manifest: str
    sha256: str
    document: str
    anchor: str
    change: str
    moved: str
    stands: str

    @property
    def path(self) -> Path:
        """The pinned ``manifest.json``."""
        return ROOT / "tests" / "canonical" / self.manifest / "manifest.json"

    @property
    def page(self) -> Path:
        """The method-evidence page the row's section is on."""
        return PAGES / self.document

    @property
    def current(self) -> bool:
        """Whether the committed manifest is still the one the row pinned."""
        return hashlib.sha256(self.path.read_bytes()).hexdigest() == self.sha256


def dated() -> dict[str, Dated]:
    """Every row of the ledger, keyed by its study directory."""
    rows: dict[str, Dated] = {}
    for row in pipe_table(LEDGER, COLUMNS):
        document, _, anchor = row["section"].strip("`").partition("#")
        entry = Dated(
            manifest=row["manifest"].strip("`"),
            sha256=row["sha256"].strip("`"),
            document=document,
            anchor=anchor,
            change=row["change"],
            moved=row["moved"],
            stands=row["stands"],
        )
        if entry.manifest in rows:
            raise ValueError(f"{LEDGER.name} lists {entry.manifest} twice")
        rows[entry.manifest] = entry
    return rows


def is_dated(manifest: str) -> bool:
    """Whether the committed run of ``tests/canonical/<manifest>`` predates the code.

    True for a study waiting on its rerun and for one whose result stands. A refit test marks a
    dated study as a non-strict expected failure; only :func:`is_pending` drives a strict one.
    """
    return is_pending(manifest) or manifest in dated()
