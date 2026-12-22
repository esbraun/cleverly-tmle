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

import functools
from collections.abc import Iterable, Sequence

from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.study_imports import (
    imported_modules,
    module_path,
    study_specific_imports,
)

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
        Its artifact directory, ending in ``/``, each module it records that is not shared
        (:data:`SHARED_PREFIXES`), and each ``tests`` module its runner and property modules
        import (:func:`~tests.studies.evidence.study_imports.study_specific_imports`). The
        imports count too because a manifest may omit a module, with the gap declared. Data a
        module reads from outside its artifact directory, such as a pilot's table, does not
        count: the fast tier and the runs on ``main`` cover a change to it.
    """
    return _own_paths(
        f"{record.artifacts.relative_to(ROOT).as_posix()}/",
        record.modules,
        (record.runner_module, record.properties_module),
    )


@functools.cache
def _own_paths(
    artifacts: str, modules: tuple[str, ...], entry_points: tuple[str, ...]
) -> tuple[str, ...]:
    sources = [path for name in entry_points if (path := module_path(name)) is not None]
    reached = sorted(study_specific_imports(sources, _imports))
    return (
        artifacts,
        *dict.fromkeys(
            module
            for module in (*modules, *reached)
            if not module.startswith(SHARED_PREFIXES) and module not in SHARED_FILES
        ),
    )


@functools.cache
def _imports(path: str) -> frozenset[str]:
    return frozenset(imported_modules(path))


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
