"""The ledger of studies whose committed run predates a result-determining change.

``tests/canonical/reruns-pending.md`` holds the rows and states the rules;
``tests/unit/test_reruns_pending.py`` enforces them.  A test that refits a committed row asks
:func:`is_pending` whether to expect the refit to fail.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tests.documents import pipe_table

__all__ = ["LABEL", "LEDGER", "Pending", "is_pending", "pending"]

ROOT: Final = Path(__file__).resolve().parents[2]
LEDGER: Final = ROOT / "tests" / "canonical" / "reruns-pending.md"
#: The words every listed study's section and grid row carries, and no other section does.
LABEL: Final = "Rerun pending"
COLUMNS: Final = ("manifest", "sha256", "section", "moved", "owner")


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
        The page's level-one section that describes the run.
    moved : str
        Which results the change moves.
    owner : str
        The roadmap row that owns the regeneration.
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
