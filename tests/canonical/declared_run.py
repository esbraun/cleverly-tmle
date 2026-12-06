"""The declared run form of a registered regeneration: a guard, a scratch output, a log, a copy.

:func:`tests.canonical.regenerate.main` writes its artifacts before :func:`write_manifest`
records ``git status``.  A run into the study directory therefore records
``cleverly_worktree_clean: false`` even from a clean pushed commit.  The declared run form
closes that gap.  It writes the artifacts, the manifest and a ``run.log`` into a scratch
``--output`` outside the repository, and it copies them into the study directory afterwards.

A **declared run** passes no ``--replicates``.  It takes ``--output``, ``--jobs`` and ``--fresh``
and refuses every other flag.  It refuses to start unless RM18 rule R6 holds (through
:func:`tests.diagnostics.rm18_shared.refusals`: a clean tree, ``HEAD`` equal to its upstream,
and ``cleverly`` imported from this tree's ``src``) and every thread variable is 1.  It refuses
no library version: the manifest records the versions of the run.  A study may declare the stack
it was run on; a run on another stack then warns, names each difference in ``run.log``, and
records them in the manifest (:func:`tests.studies.evidence.manifest.declared_stack`).  The copy
happens whenever the driver wrote a manifest, so a gated study whose verdict fails still
publishes the run, and the run then stops with the driver's error.

A declared run keeps its scratch directory and its checkpoints until its PR merges, for audit.
The driver prints both paths, and the implementer records them in the row's progress file.  A
crashed declared run resumes from them: run it again with a new empty ``--output``, and
``run.log`` records what it reused.  ``--fresh`` discards them first.

A **smoke run** passes a ``--replicates`` other than the declared primary budget.  It goes to
the shared driver unchanged, which then skips the property study.  It refuses an ``--output``
inside the repository, so it cannot overwrite a committed artifact.

The two RM30 learned-rule studies and ``canonical-multi-arm-drtmle`` (RM18 Design SL) use this
form.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from tests.canonical.regenerate import (
    OPTIONAL_ARTIFACT_NAMES,
    PROPERTY_FAILURE_FILES,
    RUN_NOTES,
    Reference,
    artifact_names_of,
)
from tests.canonical.regenerate import main as regenerate
from tests.diagnostics.rm18_shared import THREAD_VARIABLES, note, refusals, run_log
from tests.parallel import available_cores
from tests.studies.evidence.manifest import (
    declared_stack,
    provenance,
    remove_row_file,
    row_file_exists,
    row_parts,
    stack_differences,
)
from tests.studies.evidence.registry import ROOT

#: What a declared run writes beside the study's artifacts.
RECORD_FILES = ("manifest.json", "run.log")


def thread_refusals() -> list[str]:
    """Each thread variable that is not 1, as RM18 rule R6 requires of a declared run."""
    return [
        f"{name} is {os.environ.get(name, 'unset')}, not 1 (rule R6)"
        for name in THREAD_VARIABLES
        if os.environ.get(name) != "1"
    ]


def outside(output: Path, kind: str) -> Path:
    """``output`` resolved, or a refusal when it lies inside the repository."""
    resolved = output.resolve()
    if resolved.is_relative_to(ROOT.resolve()):
        raise SystemExit(
            f"refused: a {kind} run writes to a scratch --output outside the repository, "
            f"not {resolved}"
        )
    return resolved


def publish_run(
    study: Any,
    properties: ModuleType,
    *,
    here: Path,
    output: Path,
    arguments: Sequence[str],
    title: str,
    reference: Reference | None = None,
    warnings: Sequence[str] = (),
) -> None:
    """Run the shared driver into the scratch ``output`` and copy the record into ``here``.

    The driver writes its artifacts and manifest into ``output``, outside the repository, so the
    provenance the manifest records sees the tree as the run found it.  ``run_log`` then closes
    its block, and every artifact, the manifest and the log are copied into ``here``.  A driver
    error after the manifest exists is a failed verdict of a gated study: the record is copied
    and the error is raised again.  A driver error before the manifest exists copies nothing.
    Each of ``warnings`` is a note in ``run.log``.
    """
    # A study's property artifacts, such as ``cells.csv``, are part of its record too. The SL
    # and SD runs of ``refuter-calibration-longitudinal`` lost theirs before this line read them.
    names = (
        *artifact_names_of(study.STUDY),
        *study.STUDY.extra_artifacts,
        *study.STUDY.property_artifacts,
        *RECORD_FILES,
    )
    invoked = list(sys.argv)
    sys.argv = ["regenerate", *arguments, "--output", str(output)]
    failure: BaseException | None = None
    RUN_NOTES.clear()
    try:
        with run_log(output, title, argv=invoked):
            try:
                regenerate(study, properties, here=here, reference=reference)
            finally:
                for line in (*(f"warning: {text}" for text in warnings), *RUN_NOTES):
                    note(line)
    except RuntimeError as error:
        if not (output / "manifest.json").exists():
            raise
        failure = error
    missing = [name for name in names if not row_file_exists(output / name)]
    if missing:
        raise RuntimeError(f"the run wrote no {missing} to {output}; nothing is copied")
    here.mkdir(parents=True, exist_ok=True)
    # The failure records and their accounting exist only when a fit failed: the comparator's
    # (RM39 part a2) and the property phase's (part b2).  One left in ``here`` by an earlier run
    # would outlive this run's manifest.
    every_optional = (*OPTIONAL_ARTIFACT_NAMES, *PROPERTY_FAILURE_FILES)
    optional = [name for name in every_optional if (output / name).exists()]
    for name in every_optional:
        if name not in optional:
            (here / name).unlink(missing_ok=True)
    names = (*names, *optional)
    copied = 0
    for name in names:
        # A row file published in parts replaces the file or the parts an earlier run left.
        remove_row_file(here / name)
        for part in row_parts(output / name):
            shutil.copyfile(part, here / part.name)
            copied += 1
    print(f"copied {copied} files from {output} to {here}", flush=True)
    if failure is not None:
        raise failure


def declared(
    study: ModuleType,
    properties: ModuleType,
    *,
    here: Path,
    arguments: Sequence[str],
    reference: Reference | None = None,
    flag_rule: str | None = None,
    stack: Mapping[str, str] | None = None,
) -> None:
    """A declared run: the guard, the scratch output, the run log and the copy.

    ``flag_rule`` names the study's own declared rule in the refusal of an extra flag, as RM30
    names its rule L11.  ``stack`` is the study's declared stack, keyed as the manifest keys its
    versions.  A run on another stack is not refused: it prints a warning for each difference,
    notes it in ``run.log``, and the manifest records it.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--fresh", action="store_true")
    known, unknown = parser.parse_known_args(list(arguments))
    if unknown:
        cited = "" if flag_rule is None else f" ({flag_rule})"
        raise SystemExit(
            f"refused: a declared run takes --output, --jobs and --fresh only, not {unknown}{cited}"
        )
    if known.output is None:
        raise SystemExit("refused: a declared run needs a scratch --output outside the repository")
    output = outside(known.output, "declared")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refused: the scratch --output {output} is not empty")
    refused = refusals(False) + thread_refusals()
    if refused:
        raise SystemExit("refused:\n  " + "\n  ".join(refused))
    output.mkdir(parents=True, exist_ok=True)
    differences = {} if stack is None else stack_differences(stack, provenance())
    warnings = [
        f"{name} is {found['ran']}, not the declared {found['declared']}"
        for name, found in differences.items()
    ]
    for line in warnings:
        print(f"warning: {line}", file=sys.stderr, flush=True)
    with contextlib.nullcontext() if stack is None else declared_stack(stack):
        publish_run(
            study,
            properties,
            here=here,
            output=output,
            arguments=(
                "--jobs",
                str(known.jobs),
                "--keep-cache",
                *(("--fresh",) if known.fresh else ()),
            ),
            title=f"{study.STUDY.slug} declared run",
            reference=reference,
            warnings=warnings,
        )


def run(
    study: ModuleType,
    properties: ModuleType,
    *,
    here: Path,
    reference: Reference | None = None,
) -> None:
    """Regenerate one registered study under the declared run form, or smoke it into scratch."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--replicates", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    known, rest = parser.parse_known_args(sys.argv[1:])
    if known.replicates is None:
        forwarded = [] if known.output is None else ["--output", str(known.output)]
        declared(study, properties, here=here, arguments=[*rest, *forwarded], reference=reference)
        return
    if known.replicates == study.PRIMARY_REPLICATES:
        raise SystemExit(
            "refused: a declared run passes no --replicates, and a smoke run passes a count "
            f"other than the declared {study.PRIMARY_REPLICATES}"
        )
    if known.output is None:
        raise SystemExit("refused: a smoke run needs a scratch --output outside the repository")
    output = outside(known.output, "smoke")
    sys.argv = ["regenerate", "--replicates", str(known.replicates), "--output", str(output), *rest]
    regenerate(study, properties, here=here, reference=reference)
