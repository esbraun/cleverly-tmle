"""Whether this checkout holds every committed study file.

A lean checkout (``.lean-checkout``, applied with ``git sparse-checkout``) leaves out the bulky
row data of the validation studies. Some study code asks whether a committed file exists and takes
another branch when it does not, so a run or a generated page could differ in a lean checkout
without an error. The code that writes evidence therefore calls :func:`refuse_partial` first.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from tests.studies.evidence.registry import ROOT

__all__ = ["omitted", "refuse_partial"]


def _git(root: Path, *arguments: str) -> str:
    """Git's output, or ``""`` when git or the repository is not there (an unpacked sdist)."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *arguments],
            capture_output=True,
            encoding="utf-8",
            errors="surrogateescape",
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout if done.returncode == 0 else ""


def omitted(directory: Path, *, root: Path = ROOT) -> tuple[str, ...]:
    """The tracked files under ``directory`` that this checkout leaves out, relative to ``root``."""
    if _git(root, "config", "--type=bool", "core.sparseCheckout").strip() != "true":
        return ()
    if not directory.resolve().is_relative_to(root.resolve()):
        return ()
    listed = _git(root, "ls-files", "-t", "-z", "--", str(directory.resolve()))
    names = (entry[2:] for entry in listed.split("\0") if entry.startswith("S "))
    return tuple(name for name in names if not (root / name).exists())


def refuse_partial(directory: Path, *, root: Path = ROOT) -> None:
    """Raise ``RuntimeError`` when this checkout leaves out a tracked file under ``directory``."""
    missing = omitted(directory, root=root)
    if missing:
        place = directory.resolve().relative_to(root.resolve()).as_posix()
        raise RuntimeError(
            f"this lean checkout leaves out {len(missing)} committed files under {place}, "
            f"such as {missing[0]}, and evidence is never written from a partial record. Bring "
            f"them back first: git sparse-checkout add '{place}/**'"
        )
