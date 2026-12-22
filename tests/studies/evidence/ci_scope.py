"""Which registered studies a change edits, for the heavy re-verifications of CI.

A pull request re-verifies the studies it changes, and `main` re-verifies the rest
(Eric, 2026-12-22). The two heavy checks are the property differential
(``tests/canonical/property_differential.py``) and the every-cell recomputation
(:mod:`~tests.studies.evidence.verification`). A change to code that every study shares, such as
this package or ``src/cleverly``, does not run them on the pull request. The fast tier still
recomputes every study's verdicts there, the ``full`` profile runs the whole differential on
``main`` daily, and the ``verification`` workflow recomputes every cell weekly after such a change.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from tests.studies.evidence.registry import ROOT, StudyRecord

#: Recorded modules that every study shares: a change to one is not a change to a study.
SHARED_PREFIXES: tuple[str, ...] = ("src/", "tests/studies/evidence/")
SHARED_FILES: frozenset[str] = frozenset({"tests/conftest.py"})


def own_paths(record: StudyRecord) -> tuple[str, ...]:
    """The repository paths that make up one study.

    Parameters
    ----------
    record : StudyRecord
        The study.

    Returns
    -------
    tuple of str
        Its artifact directory, ending in ``/``, its property module and each module it records
        that is not shared (:data:`SHARED_PREFIXES`), such as its laws and its runner's helpers.
    """
    paths = [f"{record.artifacts.relative_to(ROOT).as_posix()}/"]
    if record.property_cells:
        source = record.properties().__file__
        if source is not None:
            paths.append(Path(source).resolve().relative_to(ROOT).as_posix())
    paths.extend(
        module
        for module in record.modules
        if not module.startswith(SHARED_PREFIXES) and module not in SHARED_FILES
    )
    return tuple(dict.fromkeys(paths))


def touches(changed: Iterable[str], paths: Sequence[str]) -> bool:
    """Whether a changed path is one of ``paths`` or lies under one that ends in ``/``.

    Parameters
    ----------
    changed : Iterable of str
        Repository-relative changed paths.
    paths : Sequence of str
        Whole files, and directories ending in ``/``.

    Returns
    -------
    bool
        ``True`` on the first match.
    """
    files = {path for path in paths if not path.endswith("/")}
    directories = tuple(path for path in paths if path.endswith("/"))
    return any(path in files or path.startswith(directories) for path in changed)


__all__ = ["SHARED_FILES", "SHARED_PREFIXES", "own_paths", "touches"]
