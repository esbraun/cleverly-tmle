"""Fit parts of the X158-F2 property cells on cloud runners, then hand them to the declared run.

The declared run of this study (``regenerate.py`` beside this file) fits every property cell and
runs the R ``npcausal`` reference, which runs only on a local machine.  The X158-F2 cells take
about 33 core-hours, so cloud runners fit them first, in parts, and the declared run reuses
their fits.  A part is a set of configurations of
:mod:`tests.studies.stratified_incremental_msm_properties`, optionally cut to a replicate range:

=====================  ===================================================================
part                   configurations
=====================  ===================================================================
``continuous``         ``continuous_identity``, ``continuous_logit`` (the regenerated cells)
``calibration_n2000``  ``dose_identity_n2000``, ``dose_logit_n2000``
``calibration_n8000``  ``dose_identity_n8000``, ``dose_logit_n8000``
``wrong_outcome``      ``dose_wrong_identity``, ``dose_wrong_logit``
=====================  ===================================================================

``--part P --output DIR`` fits the part into ``DIR``: one checkpoint per fit under
``DIR/checkpoints`` (named as the declared run names it), ``run.log`` and ``part.json`` (the
part, its configurations and range, the commit, the declared run's resume key, each
invocation's runtime, whether every fit is done).  ``--configurations`` narrows a part to some
of its configurations and ``--replicates START:STOP`` to a range of replicate ids, so one part
can be split across runners; each replicate's seed is a function of its key, so a split changes
no row.  A part keeps the declared guards (a clean tree, ``HEAD`` equal to its pushed upstream,
``cleverly`` from this tree, every thread variable 1).  A stopped part resumes when run again
into the same ``DIR``; ``--fresh`` discards it.  ``--smoke K`` fits the first ``K`` replicates of
each configuration without the guards, for a smoke run.

``--into-scratch DIR [DIR ...]`` refuses unless every part is a complete declared part under
this checkout's resume key (the same commit and tree), then copies their checkpoints into the
scratch directory the declared run keys by that resume key.  The declared run that follows
(``python -m tests.canonical.npcausal_stratified_incremental.regenerate --output OUT``) then
prints ``properties: reusing N checkpointed replicates`` and fits only the rest.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import filecmp
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tests.canonical import regenerate as driver
from tests.canonical.declared_run import outside, thread_refusals
from tests.canonical.sharded_run import machine
from tests.diagnostics.rm18_shared import refusals, run_log
from tests.parallel import available_cores
from tests.studies import canonical_stratified_incremental_msm as study
from tests.studies import stratified_incremental_msm_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.properties import payload_cell, payload_replicate
from tests.studies.evidence.registry import StudyRecord

#: Each part's configurations.
PARTS: dict[str, tuple[str, ...]] = {
    "continuous": ("continuous_identity", "continuous_logit"),
    "calibration_n2000": ("dose_identity_n2000", "dose_logit_n2000"),
    "calibration_n8000": ("dose_identity_n8000", "dose_logit_n8000"),
    "wrong_outcome": ("dose_wrong_identity", "dose_wrong_logit"),
}
PART_FILE = "part.json"
PART_CHECKPOINTS = "checkpoints"
PART_OUTPUTS = (PART_FILE, PART_CHECKPOINTS, "run.log")
#: The label of the study's property loop, which names its checkpoints.
PROPERTY_LABEL = "properties"


def run_record() -> StudyRecord:
    """The record the declared run declares, as the shared driver builds it."""
    base = study.STUDY
    return dataclasses.replace(
        base,
        replicates=study.PRIMARY_REPLICATES,
        n=base.n,
        scenario_n=driver._declared_sizes(base, base.n),
    )


def run_key() -> dict[str, Any]:
    """The declared run's resume key at this checkout."""
    return driver.run_key(run_record(), driver.reference_environment(study))


def run_scratch(key: dict[str, Any]) -> Path:
    """The scratch directory the declared run keys by ``key``."""
    return driver.runs_root() / study.STUDY.slug / driver.digest(key)[:12]


def _span(text: str | None) -> range | None:
    if text is None:
        return None
    start, stop = (int(part) for part in text.split(":"))
    if not 0 <= start < stop:
        raise SystemExit(f"refused: --replicates {text} is not START:STOP with 0 <= START < STOP")
    return range(start, stop)


def checkpoint_files(
    configurations: tuple[str, ...], span: range | None, budget: int | None
) -> list[Path]:
    """The checkpoint of every fit of a part, relative to a checkpoint root."""
    return [
        replication.checkpoint_file(
            study.STUDY.implementation, PROPERTY_LABEL, payload_cell(key), payload_replicate(key)
        )
        for key in properties._payloads(budget, configurations=configurations, replicates=span)
    ]


def _read_stamp(directory: Path) -> dict[str, Any]:
    stamp = directory / PART_FILE
    if not stamp.exists():
        raise SystemExit(f"refused: {directory} holds no {PART_FILE}; it is not a part's output")
    return dict(json.loads(stamp.read_text(encoding="utf-8")))


def _write_stamp(directory: Path, value: dict[str, Any]) -> None:
    temporary = directory / f".{PART_FILE}.tmp"
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, directory / PART_FILE)


def fit_part(arguments: argparse.Namespace) -> None:
    """Fit one part into its ``--output``, resuming from what that directory holds."""
    smoke = arguments.smoke is not None
    output = outside(arguments.output, "smoke" if smoke else "declared")
    if not smoke:
        refused = refusals(False) + thread_refusals()
        if refused:
            raise SystemExit("refused:\n  " + "\n  ".join(refused))
    configurations = PARTS[arguments.part]
    if arguments.configurations:
        unknown = sorted(set(arguments.configurations) - set(configurations))
        if unknown:
            raise SystemExit(f"refused: part {arguments.part} holds no configuration {unknown}")
        configurations = tuple(c for c in configurations if c in arguments.configurations)
    span = _span(arguments.replicates)
    key = run_key()
    identity = {
        "part": arguments.part,
        "configurations": list(configurations),
        "replicates": None if span is None else [span.start, span.stop],
        "smoke": arguments.smoke,
        "key": driver.digest(key),
    }
    if arguments.fresh and output.exists():
        for name in PART_OUTPUTS:
            path = output / name
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
    held = sorted(path.name for path in output.iterdir()) if output.exists() else []
    runs: list[dict[str, Any]] = []
    if held:
        strangers = sorted(set(held) - set(PART_OUTPUTS))
        if strangers or not (output / PART_FILE).exists():
            raise SystemExit(f"refused: the part's --output {output} holds {strangers or held}")
        written = _read_stamp(output)
        if {name: written.get(name) for name in identity} != identity:
            raise SystemExit(
                f"refused: {output} holds part {written['part']} {written['configurations']} "
                f"at commit {written['head']} under another key or range; pass --fresh to "
                "discard it"
            )
        runs = list(written["runs"])
    output.mkdir(parents=True, exist_ok=True)
    expected = checkpoint_files(configurations, span, arguments.smoke)
    record: dict[str, Any] = {
        **identity,
        "slug": study.STUDY.slug,
        "declared": not smoke,
        "head": key["git"]["head"],
        "run_key": driver.canonical(key),
        "fits": len(expected),
        "machine": machine(),
        "complete": False,
        "runs": runs,
    }
    _write_stamp(output, record)
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    clock = time.perf_counter()
    print(f"part {arguments.part} {list(configurations)}: {len(expected)} fits into {output}")
    with (
        run_log(output, f"{study.STUDY.slug} part {arguments.part}", argv=list(sys.argv)),
        replication.checkpoints(output / PART_CHECKPOINTS),
        replication.recording(study.STUDY.implementation, witness=properties.PROPERTY_WITNESS),
    ):
        properties.generate_property_rows(
            n_jobs=arguments.jobs,
            budget=arguments.smoke,
            configurations=configurations,
            replicates=span,
        )
    runs.append({"started": started, "seconds": round(time.perf_counter() - clock, 1)})
    missing = [path for path in expected if not (output / PART_CHECKPOINTS / path).exists()]
    record.update(complete=not missing, runs=runs)
    _write_stamp(output, record)
    print(f"part {arguments.part} wrote {output}; complete: {not missing}", flush=True)


def into_scratch(directories: Sequence[Path]) -> None:
    """Copy complete declared parts' checkpoints into the declared run's scratch."""
    key = run_key()
    digest = driver.digest(key)
    reasons = []
    stamps = [_read_stamp(directory) for directory in directories]
    for directory, stamp in zip(directories, stamps, strict=True):
        if not stamp["declared"]:
            reasons.append(f"{directory} is a smoke part")
        if not stamp["complete"]:
            reasons.append(f"{directory} is incomplete")
        if stamp["key"] != digest:
            fields = sorted(
                name
                for name in {*stamp["run_key"], *key}
                if stamp["run_key"].get(name) != driver.canonical(key).get(name)
            )
            reasons.append(f"{directory} ran under another resume key: {fields}")
    if reasons:
        raise SystemExit("refused: " + "; ".join(reasons))
    scratch = run_scratch(key)
    scratch.mkdir(parents=True, exist_ok=True)
    driver._claim_scratch(scratch, key, fresh=False)
    root = scratch / driver.CHECKPOINTS
    copied = kept = 0
    for directory, stamp in zip(directories, stamps, strict=True):
        span = None if stamp["replicates"] is None else range(*stamp["replicates"])
        for path in checkpoint_files(tuple(stamp["configurations"]), span, None):
            source, target = directory / PART_CHECKPOINTS / path, root / path
            if target.exists():
                if not filecmp.cmp(source, target, shallow=False):
                    raise SystemExit(f"refused: {target} differs from {source}")
                kept += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied += 1
    print(f"copied {copied} checkpoints ({kept} already there) into {root}", flush=True)


def main(argv: Sequence[str]) -> None:
    """Fit a part (``--part``) or hand complete parts to the declared run (``--into-scratch``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=sorted(PARTS))
    parser.add_argument("--configurations", nargs="+", default=None)
    parser.add_argument("--replicates", default=None, help="START:STOP of the replicate ids")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--smoke", type=int, default=None, help="fit the first K replicates")
    parser.add_argument("--into-scratch", nargs="+", type=Path, default=None)
    arguments = parser.parse_args(list(argv))
    if (arguments.part is None) == (arguments.into_scratch is None):
        parser.error("name one --part, or --into-scratch with the parts' directories")
    if arguments.into_scratch is not None:
        into_scratch(arguments.into_scratch)
        return
    if arguments.output is None:
        parser.error("a part needs a scratch --output outside the repository")
    if arguments.smoke is not None and arguments.smoke < 2:
        parser.error("--smoke takes at least 2 replicates")
    fit_part(arguments)


if __name__ == "__main__":
    main(sys.argv[1:])
