"""Regenerate ``adaptive-iptw-repeats`` (X81 (a)) under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard`` and ``--merge``, and nothing else.
:mod:`tests.canonical.declared_run` describes the guard (a clean tree, ``HEAD`` equal to its
upstream, every thread variable 1), the run log and the copy into this directory.  A smoke
passes ``--replicates`` other than the declared 1,000 and a scratch ``--output``; it skips the
property phase.

**Sharded run.**  The declared run may split across machines, as
``continuous-time-longitudinal``'s does.  ``--shard i/k`` fits shard ``i`` of ``k``: the
``i``-th contiguous block of the ``pd_repeats`` replicates, and in the last shard also every key
of ``p_correct_repeats``, ``vl1_repeats`` and ``repeat_stability`` and the primary's 1,000
replicates (:func:`~tests.studies.adaptive_iptw_repeats_properties.shard_payloads`).  At
``k = 4`` each shard holds 1,600 ``pd_repeats`` replicates.  A shard keeps the declared guards,
writes its checkpoints, ``run.log`` and ``shard.json`` (the shard, its resume key and commit,
the machine, each invocation's runtime, whether every key is fitted) into its own ``--output``,
and copies nothing into this directory.  A stopped shard resumes when run again into the same
``--output``.  ``--merge D1 ... Dk`` refuses unless every shard is complete, every shard ran at
this commit under this run's resume key (one tree, declaration and library versions), and the
shards hold every key exactly once.  It joins their checkpoints in the scratch the shared driver
keys by the run and runs the declared run from them, which fits nothing and writes the
artifacts and the manifest as an unsharded run does; the manifest adds
``generated_with.shards``.  A key's seeds are a function of the key alone, so the split changes
no row.  A smoke shard (``--replicates m``) caps every property cell at ``m``, and its merge,
a smoke run, skips the property phase.

The sizing stage ran first, on its own, because it sets the calibration family's count
(:mod:`tests.studies.adaptive_iptw_repeats_sizing`): stage 1 declared ``R_CAL`` = 6,400.

The study has no comparator, so no reference process runs.  The design test holds the budget.

**Red-row reading** (declared before any run):
:data:`tests.studies.adaptive_iptw_repeats.RED_READING`.

* A red primary row blocks the merge and gets a diagnosis.
* Every red calibration row is a defect suspect: at the ``R`` the sizing rule returns, a red
  row's 99% SE-ratio interval cannot contain 1.
* A red positive bias row is a finite-sample red only when the 99% interval of its standardized
  bias contains the design-predicted ``b`` (about 0), the other rows of its scene agree with
  their own ``b``, and the diagnosis finds no defect.
* A level-set-breaking control that does not fail is a defect suspect in the instrument.
* No margin, sample size, replicate count, law, learner, fold count or seed moves after a verdict
  is seen.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import os
import platform
import re
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tests.canonical import regenerate as driver
from tests.canonical.declared_run import outside, run, thread_refusals
from tests.diagnostics.rm18_shared import refusals, run_log
from tests.parallel import available_cores
from tests.studies import adaptive_iptw_repeats, adaptive_iptw_repeats_properties
from tests.studies.evidence import replication
from tests.studies.evidence.manifest import merged_shards
from tests.studies.evidence.registry import StudyRecord

#: The flags a declared run takes.
FLAGS = ("--output", "--jobs", "--fresh", "--shard", "--merge")


# ------------------------------------------------------------------------- the sharded run

HERE = Path(__file__).resolve().parent
#: The shards of the declared run: four 4-core cloud machines (X81 plan 5.1, "Where it runs").
SHARDS = 4
#: What a shard writes into its ``--output``, and nothing else.
SHARD_FILE = "shard.json"
SHARD_CHECKPOINTS = "checkpoints"
SHARD_OUTPUTS = (SHARD_FILE, SHARD_CHECKPOINTS, "run.log")
#: The checkpoint label of the primary loop (``replication.fit_primary``).
PRIMARY_LABEL = "primary"


def parse_shard(text: str) -> tuple[int, int]:
    """``(index, total)`` of ``--shard i/k``, with ``k`` at least 2."""
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", text)
    if match is None:
        raise SystemExit(f"refused: --shard takes i/k, such as 1/{SHARDS}, not {text!r}")
    index, total = int(match.group(1)), int(match.group(2))
    if total < 2 or not 1 <= index <= total:
        raise SystemExit(f"refused: --shard {text} is not one of 1/k to k/k with k of 2 or more")
    return index, total


def run_record(replicates: int) -> StudyRecord:
    """The record a run at ``replicates`` declares, as the shared driver builds it."""
    base = adaptive_iptw_repeats.STUDY
    return dataclasses.replace(
        base, replicates=replicates, n=base.n, scenario_n=driver._declared_sizes(base, base.n)
    )


def run_key(replicates: int) -> dict[str, Any]:
    """The shared driver's resume key of a run: declaration, commit, tree, sizes and versions."""
    return driver.run_key(
        run_record(replicates), driver.reference_environment(adaptive_iptw_repeats)
    )


def run_scratch(key: dict[str, Any]) -> Path:
    """The scratch directory the shared driver keys by ``key``, where its checkpoints sit."""
    return driver.runs_root() / adaptive_iptw_repeats.STUDY.slug / driver.digest(key)[:12]


def _budget(replicates: int) -> int | None:
    """The property cap of a run: none at the declared count, the smoke's count otherwise."""
    return None if replicates == adaptive_iptw_repeats.PRIMARY_REPLICATES else replicates


def checkpoint_files(replicates: int, shard: tuple[int, int] | None) -> list[Path]:
    """The checkpoint of every key of the run or of one shard, under a checkpoint root.

    The property keys are :func:`~tests.studies.adaptive_iptw_repeats_properties.shard_payloads`;
    the primary's replicates sit in the last shard.
    """
    implementation = adaptive_iptw_repeats.STUDY.implementation
    files = [
        replication.checkpoint_file(implementation, label, cell, replicate)
        for label, cell, replicate in adaptive_iptw_repeats_properties.shard_checkpoints(
            shard, _budget(replicates)
        )
    ]
    if shard is None or shard[0] == shard[1]:
        files += [
            replication.checkpoint_file(
                implementation, PRIMARY_LABEL, adaptive_iptw_repeats.PRIMARY_SCENARIO, replicate
            )
            for replicate in range(replicates)
        ]
    return files


def _arguments(argv: Sequence[str], smoke: bool) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--fresh", action="store_true")
    if smoke:
        parser.add_argument("--replicates", type=int)
    known, unknown = parser.parse_known_args(list(argv))
    if unknown:
        raise SystemExit(f"refused: a declared run takes {', '.join(FLAGS)} only, not {unknown}")
    if known.output is None:
        raise SystemExit("refused: a run needs a scratch --output outside the repository")
    if not smoke:
        known.replicates = adaptive_iptw_repeats.PRIMARY_REPLICATES
    elif known.replicates == adaptive_iptw_repeats.PRIMARY_REPLICATES:
        raise SystemExit(
            "refused: a declared run passes no --replicates, and a smoke run passes a count "
            f"other than the declared {adaptive_iptw_repeats.PRIMARY_REPLICATES}"
        )
    known.declared = not smoke
    return known


def _guard(smoke: bool) -> None:
    """The declared run's guards (rule R6): a clean pushed tree and every thread variable 1."""
    if smoke:
        return
    refused = refusals(False) + thread_refusals()
    if refused:
        raise SystemExit("refused:\n  " + "\n  ".join(refused))


def machine() -> dict[str, Any]:
    """The CPU model and the BLAS kernel this process runs, which the resume key does not hold."""
    import numpy  # noqa: F401  (loads the BLAS that threadpoolctl reports)
    from threadpoolctl import threadpool_info

    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    blas = sorted(
        " ".join(
            str(part)
            for part in (info["internal_api"], info["version"], info.get("architecture"))
            if part
        )
        for info in threadpool_info()
        if info["user_api"] == "blas"
    )
    return {"cpu": cpu, "blas": blas}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def shard_run(shard: tuple[int, int], argv: Sequence[str], *, smoke: bool) -> None:
    """Fit one shard's keys into its own ``--output``; copy nothing into the repository.

    The output holds the shard's checkpoints, ``run.log`` and ``shard.json``, which names the
    shard, the resume key it ran under (its commit among it), the machine and each
    invocation's runtime, and says whether every key is fitted.  A stopped shard resumes when
    run again into the same ``--output``; ``--fresh`` discards what the output holds first.
    """
    known = _arguments(argv, smoke)
    output = outside(known.output, "smoke" if smoke else "declared")
    _guard(smoke)
    key = run_key(known.replicates)
    label = f"{shard[0]}/{shard[1]}"
    stamp = output / SHARD_FILE
    if known.fresh and output.exists():
        for name in SHARD_OUTPUTS:
            path = output / name
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
    held = sorted(path.name for path in output.iterdir()) if output.exists() else []
    runs: list[dict[str, Any]] = []
    if held:
        strangers = sorted(set(held) - set(SHARD_OUTPUTS))
        if strangers or not stamp.exists():
            raise SystemExit(f"refused: the shard's --output {output} holds {strangers or held}")
        written = json.loads(stamp.read_text(encoding="utf-8"))
        if written["shard"] != label or written["key"] != driver.digest(key):
            raise SystemExit(
                f"refused: {output} holds shard {written['shard']} at commit {written['head']} "
                f"under another resume key; pass --fresh to discard it"
            )
        runs = list(written["runs"])
    output.mkdir(parents=True, exist_ok=True)
    expected = checkpoint_files(known.replicates, shard)
    record = {
        "slug": adaptive_iptw_repeats.STUDY.slug,
        "shard": label,
        "index": shard[0],
        "total": shard[1],
        "replicates": known.replicates,
        "declared": known.declared,
        "head": key["git"]["head"],
        "key": driver.digest(key),
        "run_key": driver.canonical(key),
        "keys": len(expected),
        "machine": machine(),
        "complete": False,
        "runs": runs,
        "seconds": sum(entry["seconds"] for entry in runs),
    }
    _write_json(stamp, record)
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    clock = time.perf_counter()
    title = f"{adaptive_iptw_repeats.STUDY.slug} shard {label}"
    print(f"shard {label}: {len(expected)} keys into {output}", flush=True)
    with (
        run_log(output, title, argv=list(sys.argv)),
        replication.checkpoints(output / SHARD_CHECKPOINTS),
        replication.recording(
            adaptive_iptw_repeats.STUDY.implementation,
            witness=adaptive_iptw_repeats_properties.PROPERTY_WITNESS,
        ),
    ):
        adaptive_iptw_repeats_properties.generate_shard_rows(
            shard, n_jobs=known.jobs, budget=_budget(known.replicates)
        )
        if shard[0] == shard[1]:
            adaptive_iptw_repeats.draw_and_fit(
                replicates=known.replicates, n=adaptive_iptw_repeats.PRIMARY_N, n_jobs=known.jobs
            )
    runs.append({"started": started, "seconds": round(time.perf_counter() - clock, 1)})
    missing = [path for path in expected if not (output / SHARD_CHECKPOINTS / path).exists()]
    record.update(
        complete=not missing, runs=runs, seconds=round(sum(entry["seconds"] for entry in runs), 1)
    )
    _write_json(stamp, record)
    print(f"shard {label} wrote {output}; complete: {not missing}", flush=True)


def _shard_record(directory: Path) -> dict[str, Any]:
    stamp = directory / SHARD_FILE
    if not stamp.exists():
        raise SystemExit(f"refused: {directory} holds no {SHARD_FILE}; it is not a shard's output")
    return dict(json.loads(stamp.read_text(encoding="utf-8")))


def merge_refusals(
    directories: Sequence[Path], key: dict[str, Any], replicates: int, *, declared: bool
) -> list[str]:
    """Why the shards in ``directories`` do not make one run under ``key``, if they do not.

    Every shard must be complete, at this run's resume key (one commit, one tree, one
    declaration, one stack), one of the same ``k`` shards, and the shards must hold every key
    of the run exactly once.
    """
    records = [_shard_record(directory) for directory in directories]
    out = []
    heads = sorted({record["head"] for record in records})
    if len(heads) > 1:
        out.append(f"the shards ran at different commits: {heads}")
    if key["git"]["head"] not in heads:
        out.append(f"the shards ran at {heads}, and this merge runs at {key['git']['head']}")
    for directory, record in zip(directories, records, strict=True):
        if record["key"] != driver.digest(key):
            fields = sorted(
                name
                for name in {*record["run_key"], *driver.canonical(key)}
                if record["run_key"].get(name) != driver.canonical(key).get(name)
            )
            out.append(f"shard {record['shard']} in {directory} ran under another key: {fields}")
        if not record["complete"]:
            out.append(f"shard {record['shard']} in {directory} is incomplete")
        if record["declared"] != declared:
            kind = "declared" if record["declared"] else "smoke"
            out.append(f"shard {record['shard']} in {directory} is a {kind} shard")
    totals = sorted({int(record["total"]) for record in records})
    if len(totals) > 1:
        out.append(f"the shards split the run in different ways: {totals}")
    total = totals[-1]
    indexes = [int(record["index"]) for record in records]
    doubled = sorted({index for index in indexes if indexes.count(index) > 1})
    if doubled:
        out.append(f"the shards overlap: shard {doubled} of {total} is given twice")
    gaps = sorted(set(range(1, total + 1)) - set(indexes))
    if gaps:
        out.append(f"the shards leave a gap: shard {gaps} of {total} is missing")
    if out:
        return out
    held: dict[Path, Path] = {}
    for directory, record in zip(directories, records, strict=True):
        for path in checkpoint_files(replicates, (int(record["index"]), total)):
            source = directory / SHARD_CHECKPOINTS / path
            if not source.exists():
                out.append(f"shard {record['shard']} in {directory} misses the checkpoint {path}")
                break
            held[path] = source
    every = checkpoint_files(replicates, None)
    if not out and set(held) != set(every):
        out.append(f"the shards hold {len(held)} of the run's {len(every)} keys")
    return out


def merge_run(directories: Sequence[Path], argv: Sequence[str], *, smoke: bool) -> None:
    """Build the one record from complete shards, as an unsharded run writes it.

    The shards' checkpoints are joined in the scratch the shared driver keys by this run's
    resume key, and the run is then the unsharded declared run (or smoke run) resumed from
    them: it fits nothing, and reads, gates and publishes as a single run does.  Each key's
    seeds are a function of the key, so the artifacts are those of an unsharded run on the same
    draws; the manifest adds ``generated_with.shards``, each shard's name, commit, runtime and
    machine.
    """
    known = _arguments(argv, smoke)
    _guard(smoke)
    key = run_key(known.replicates)
    reasons = merge_refusals(directories, key, known.replicates, declared=known.declared)
    if reasons:
        raise SystemExit("refused: " + "; ".join(reasons))
    scratch = run_scratch(key)
    if scratch.exists() and any(scratch.iterdir()):
        if not known.fresh:
            raise SystemExit(f"refused: the run's scratch {scratch} is not empty; pass --fresh")
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    driver._claim_scratch(scratch, key, fresh=False)
    root = scratch / driver.CHECKPOINTS
    held = sorted(
        ((_shard_record(path), path) for path in directories), key=lambda pair: pair[0]["index"]
    )
    for record, directory in held:
        shard = (int(record["index"]), int(record["total"]))
        for path in checkpoint_files(known.replicates, shard):
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / SHARD_CHECKPOINTS / path, target)
    records = [record for record, _ in held]
    shards = [
        {
            "shard": record["shard"],
            "commit": record["head"],
            "seconds": record["seconds"],
            "invocations": len(record["runs"]),
            "machine": record["machine"],
        }
        for record in records
    ]
    machines = {json.dumps(record["machine"], sort_keys=True) for record in records}
    if len(machines) > 1:
        # Not refused: rounding can differ between CPU generations, so the merged rows may
        # not equal an unsharded run's on one machine.
        print(
            "warning: the shards ran on different machines: "
            + "; ".join(f"{record['shard']}: {record['machine']}" for record in records),
            file=sys.stderr,
            flush=True,
        )
    print(f"merging {len(records)} shards through {scratch}", flush=True)
    forwarded = [argument for argument in argv if argument != "--fresh"]
    sys.argv = [sys.argv[0], *forwarded]
    with merged_shards(shards):
        run(adaptive_iptw_repeats, adaptive_iptw_repeats_properties, here=HERE)


def main(argv: Sequence[str]) -> None:
    """A declared run, one shard of it (``--shard i/k``), or the merge of its shards.

    A run that passes ``--replicates`` is a smoke run and is refused none of the declared
    guards; the shared driver refuses its declared count.
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shard", default=None)
    parser.add_argument("--merge", nargs="+", type=Path, default=None)
    known, rest = parser.parse_known_args(list(argv))
    smoke = any(argument.startswith("--replicates") for argument in rest)
    if known.shard is not None and known.merge is not None:
        raise SystemExit("refused: a run is a shard or a merge, not both")
    if known.shard is not None:
        shard_run(parse_shard(known.shard), rest, smoke=smoke)
    elif known.merge is not None:
        merge_run(known.merge, rest, smoke=smoke)
    else:
        sys.argv = [sys.argv[0], *rest]
        run(adaptive_iptw_repeats, adaptive_iptw_repeats_properties, here=HERE)


if __name__ == "__main__":
    main(sys.argv[1:])
