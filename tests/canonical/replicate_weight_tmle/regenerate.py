"""Regenerate ``replicate-weight-tmle`` (X2 S1) under the declared run form.

**Declared and sized.** The pilot (``python -m tests.studies.replicate_weight_tmle_pilot``) is
committed beside this file (``pilot-*``) and read: every gated cell is ``sized``,
:data:`tests.studies.replicate_weight_tmle.SIZED_REPLICATES` holds its counts, the levers stay
as declared, and :data:`tests.studies.replicate_weight_tmle.PILOT_READ` is set. The manifest
records each pilot file's hash (``configuration.pilot_files``).

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs``, ``--fresh``, ``--shard`` and ``--merge``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard (a clean tree, ``HEAD`` equal to its upstream, every thread variable 1), the
run log and the copy into this directory. A smoke passes ``--replicates`` other than the
declared 1,000 and a scratch ``--output``; it skips the property phase.

**Sharded run** (design review 3, S2). The declared run splits across
:data:`~tests.studies.replicate_weight_tmle.SHARDS` machines. ``--shard i/k`` fits the property
keys of shard ``i``'s cells (:data:`~tests.studies.replicate_weight_tmle.SHARD_PLAN`) into its own
``--output``: its checkpoints, its rows, its failure records when a fit failed, ``run.log`` and
``shard.json`` (the shard, its resume key and commit, the machine, its runtime, and whether every
key is fitted). A crashed shard resumes when run again into the same ``--output``. A draw's
seed is a function of its cell, replicate and stream, and the shards hold disjoint cells, so
their seed streams are disjoint. ``--merge D1 ... Dk`` refuses unless every shard is complete,
at this commit and resume key, and the shards hold every key once; it then joins their
checkpoints in the scratch the shared driver keys by this run's resume key, and the declared
run reads them, fitting only the primary (0.2 CPU-h), so its artifacts are those of an unsharded
run on the same draws. The manifest adds ``generated_with.shards``. A smoke shard passes
``--replicates N`` (``N`` draws per cell on the ``"shard-smoke"`` stream), and a smoke merge
writes the merged property rows and their summary into its ``--output``
(``tests/unit/test_replicate_weight_shards.py``).

The record declares no comparator. The R ``survey`` 4.5 comparator of the variance arithmetic
(plan rev 6 section 5.1) is a later, non-blocking X2 PR, which adds its runner and declares it
pending; no reference process runs here.

**Red-row reading** (declared before any run):
:data:`tests.studies.replicate_weight_tmle.RED_READING`. An arm's *reference* is the oracle
Monte Carlo's SE ratio for its layout and type (``pilot-oracle.csv``), with its class's fit
allowance ``a`` (:data:`tests.studies.replicate_weight_tmle.FIT_ALLOWANCES`), declared before
the pilot from the design reviews' probes. It replaces the guide's "contains 1": this law's
oracle ratio is 0.97 to 0.99 at the declared df, and in-sample fits move (L) on A15 below it.
The reference holds no fit of the arm, so an arm's own defect cannot move it.

* A red G0 row is a finite-sample red only when the 99% interval of its SE ratio meets
  ``[oracle (1 - a), oracle (1 + a)]``, the upper end of its exact coverage interval is at or
  above 0.95, and the diagnosis finds no defect. It then goes to ``reporting`` with an owner row.
* A red G0 row of a cell the pilot routed to ``power_fallback`` (it missed the sizing rule at
  ``R_CAP`` on power alone, every fit factor inside its allowance) that is a finite-sample red
  by the clause above is a power-shortfall red: it is reported with its designed predictive
  pass and is not a defect suspect. An interval wholly outside the allowance band stays a
  defect suspect, and the df-floor clause reads the row as any other. The gate stays a gate
  (design reviews 3 and 4, S1). In a fallback cell, each arm whose own designed pass is below
  0.5 (with its identity rows) is reporting-only from the start (``G0_REPORTING_ONLY``, keyed
  by arm, design reviews 4 and 5). Only the inside-the-band requirement is waived: the row is
  still red, and a defect suspect, when its interval lies wholly outside the allowance band or
  wholly outside [0.93, 1.07], or when G1 or G2 fails, and the df-floor clause reads its
  intervals as it reads any other row's.
* A red df-15 row that is a calibration failure (SE-ratio interval wholly below 0.93 or wholly
  below the reference's lower 99% bound ``oracle (1 - a) - 2.576 se_oracle``, or the coverage
  interval's lower end below 0.90), with green df-31 and df-63 rows of the same arm, sets
  ``REPLICATE_DF_FLOOR`` to 31, with no rerun. No other row moves the floor.
* A red (R) arm with green (L) arms on its cell, and no defect, withdraws that type's (R) row.
  On A31m, which has no (L) positive, the comparison is A31's (L) arms.
* A red control, or any other red row, is a defect suspect. The Fay ``(1 - rho)`` swap and the
  A31m refit-path witness are controls that read red on a constant or refit-path defect without
  the reading.
* No margin, sample size, replicate count, law, lever, learner, fold count, seed, allowance or
  reference moves after a verdict is seen.

**Primary.** The primary fits 1,000 replications, in the unsharded run or in the merge.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import platform
import re
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tests.canonical import regenerate as driver
from tests.canonical.declared_run import outside, run, thread_refusals
from tests.diagnostics.rm18_shared import refusals, run_log
from tests.parallel import available_cores
from tests.studies import replicate_weight_tmle as study
from tests.studies import replicate_weight_tmle_properties as properties
from tests.studies.evidence import property_failures, replication
from tests.studies.evidence.manifest import merged_shards, write_csv
from tests.studies.evidence.registry import StudyRecord

HERE = Path(__file__).resolve().parent
#: The flags a declared run takes.
FLAGS = ("--output", "--jobs", "--fresh", "--shard", "--merge")
#: What a shard writes into its ``--output``, and nothing else.
SHARD_FILE = "shard.json"
SHARD_ROWS = "rows.csv.gz"
SHARD_FAILURES = "failures.csv"
SHARD_CHECKPOINTS = "checkpoints"
SHARD_OUTPUTS = (SHARD_FILE, SHARD_ROWS, SHARD_FAILURES, SHARD_CHECKPOINTS, "run.log")
#: The checkpoint label of the property loop (``replication.fit_properties``).
PROPERTY_LABEL = "properties"
#: A smoke shard's stream, apart from the declared ``"property"`` stream.
SMOKE_STREAM = "shard-smoke"
#: What a smoke merge writes into its ``--output``.
MERGED_ROWS = "property-replicates.csv.gz"
MERGED_FAILURES = "property-failures.csv"
MERGED_SUMMARY = "properties.csv"
MERGED_FILE = "merge.json"


def parse_shard(text: str) -> tuple[int, int]:
    """``(index, total)`` of ``--shard i/k``, with ``k`` the declared :data:`study.SHARDS`."""
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", text)
    if match is None:
        raise SystemExit(f"refused: --shard takes i/k, such as 1/{study.SHARDS}, not {text!r}")
    index, total = int(match.group(1)), int(match.group(2))
    if total != study.SHARDS or not 1 <= index <= total:
        raise SystemExit(
            f"refused: --shard {text} is not one of the declared 1/{study.SHARDS} to "
            f"{study.SHARDS}/{study.SHARDS}"
        )
    return index, total


def run_record() -> StudyRecord:
    """The record the declared run declares, as the shared driver builds it."""
    base = study.STUDY
    return dataclasses.replace(
        base,
        replicates=study.PRIMARY_REPLICATES,
        n=study.PRIMARY_N,
        scenario_n=driver._declared_sizes(base, study.PRIMARY_N),
    )


def driver_key() -> dict[str, Any]:
    """The shared driver's resume key of the declared run: its scratch holds the checkpoints."""
    return driver.run_key(run_record(), driver.reference_environment(study))


def shard_key(budget: int | None, stream: str) -> dict[str, Any]:
    """The resume key a shard runs under: the driver's, with the smoke budget and stream."""
    return {**driver_key(), "property_budget": budget, "property_stream": stream}


def checkpoint_files(budget: int | None, stream: str, shard: int | None) -> list[Path]:
    """The checkpoint of every property key of the run or of one shard, under a root."""
    return [
        replication.checkpoint_file(
            study.STUDY.implementation,
            PROPERTY_LABEL,
            properties._cell_of(key),
            properties._replicate_of(key),
        )
        for key in properties.keys(budget, stream, shard=shard)
    ]


def _arguments(argv: Sequence[str], smoke: bool) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--fresh", action="store_true")
    if smoke:
        parser.add_argument("--replicates", type=int)
    known, unknown = parser.parse_known_args(list(argv))
    if unknown:
        raise SystemExit(f"refused: a sharded run takes {', '.join(FLAGS)} only, not {unknown}")
    if known.output is None:
        raise SystemExit("refused: a run needs a scratch --output outside the repository")
    known.budget = known.replicates if smoke else None
    known.stream = SMOKE_STREAM if smoke else "property"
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
    """The CPU model and the BLAS kernel, which the resume key does not hold."""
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
        " ".join(str(part) for part in (info["internal_api"], info["version"]) if part)
        for info in threadpool_info()
        if info["user_api"] == "blas"
    )
    return {"cpu": cpu, "blas": blas}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def shard_run(shard: tuple[int, int], argv: Sequence[str], *, smoke: bool) -> None:
    """Fit one shard's property keys into its own ``--output``; copy nothing into the repository."""
    known = _arguments(argv, smoke)
    output = outside(known.output, "smoke" if smoke else "declared")
    _guard(smoke)
    key = shard_key(known.budget, known.stream)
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
                "under another resume key; pass --fresh to discard it"
            )
        runs = list(written["runs"])
    output.mkdir(parents=True, exist_ok=True)
    expected = checkpoint_files(known.budget, known.stream, shard[0])
    record = {
        "slug": study.STUDY.slug,
        "shard": label,
        "index": shard[0],
        "total": shard[1],
        "cells": list(study.shard_cells(shard[0])),
        "budget": known.budget,
        "stream": known.stream,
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
    print(f"shard {label}: {len(expected)} keys into {output}", flush=True)
    with (
        run_log(output, f"{study.STUDY.slug} shard {label}", argv=list(sys.argv)),
        replication.checkpoints(output / SHARD_CHECKPOINTS),
        replication.recording(
            study.STUDY.implementation, witness=properties.PROPERTY_WITNESS
        ) as recorded,
    ):
        rows = properties.generate_property_rows(
            n_jobs=known.jobs, budget=known.budget, stream=known.stream, shard=shard[0]
        )
        write_csv(rows, output / SHARD_ROWS, compression={"method": "gzip", "mtime": 0})
        (output / SHARD_FAILURES).unlink(missing_ok=True)
        if recorded.failures is not None:
            write_csv(recorded.failures, output / SHARD_FAILURES)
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
    directories: Sequence[Path],
    key: dict[str, Any],
    budget: int | None,
    stream: str,
    *,
    declared: bool,
) -> list[str]:
    """Why the shards in ``directories`` do not make one run under ``key``, if they do not.

    Every shard must be complete, at this run's resume key (one commit, one tree, one
    declaration, one stack, one budget and stream), one of the declared shards, and the shards
    must hold every property key of the run exactly once.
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
    if totals != [study.SHARDS]:
        out.append(f"the shards split the run as {totals}, not the declared {study.SHARDS}")
    indexes = [int(record["index"]) for record in records]
    doubled = sorted({index for index in indexes if indexes.count(index) > 1})
    if doubled:
        out.append(f"the shards overlap: shard {doubled} of {study.SHARDS} is given twice")
    gaps = sorted(set(range(1, study.SHARDS + 1)) - set(indexes))
    if gaps:
        out.append(f"the shards leave a gap: shard {gaps} of {study.SHARDS} is missing")
    if out:
        return out
    held: set[Path] = set()
    for directory, record in zip(directories, records, strict=True):
        for path in checkpoint_files(budget, stream, int(record["index"])):
            if not (directory / SHARD_CHECKPOINTS / path).exists():
                out.append(f"shard {record['shard']} in {directory} misses the checkpoint {path}")
                break
            held.add(path)
    every = checkpoint_files(budget, stream, None)
    if not out and held != set(every):
        out.append(f"the shards hold {len(held)} of the run's {len(every)} keys")
    return out


def _join(directories: Sequence[Path], root: Path, budget: int | None, stream: str) -> list[Any]:
    """Copy every shard's checkpoints under ``root``, in shard order; return the shard records."""
    held = sorted(
        ((_shard_record(path), path) for path in directories), key=lambda pair: pair[0]["index"]
    )
    for record, directory in held:
        for path in checkpoint_files(budget, stream, int(record["index"])):
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(directory / SHARD_CHECKPOINTS / path, target)
    return [
        {
            "shard": record["shard"],
            "commit": record["head"],
            "seconds": record["seconds"],
            "invocations": len(record["runs"]),
            "machine": record["machine"],
        }
        for record, _ in held
    ]


def merge_run(directories: Sequence[Path], argv: Sequence[str], *, smoke: bool) -> None:
    """Build the one record from complete shards, as an unsharded run writes it.

    A declared merge joins the checkpoints in the scratch the shared driver keys by this run's
    resume key, and the declared run then reads them: it fits the primary and no property key.
    A smoke merge reads the joined checkpoints into the merged property rows and their summary.
    """
    known = _arguments(argv, smoke)
    _guard(smoke)
    key = shard_key(known.budget, known.stream)
    reasons = merge_refusals(directories, key, known.budget, known.stream, declared=known.declared)
    if reasons:
        raise SystemExit("refused: " + "; ".join(reasons))
    if smoke:
        output = outside(known.output, "smoke")
        if output.exists() and any(output.iterdir()):
            raise SystemExit(f"refused: the merge's --output {output} is not empty")
        root = output / SHARD_CHECKPOINTS
        shards = _join(directories, root, known.budget, known.stream)
        with (
            replication.checkpoints(root),
            replication.recording(
                study.STUDY.implementation, witness=properties.PROPERTY_WITNESS
            ) as recorded,
        ):
            rows = properties.generate_property_rows(
                n_jobs=known.jobs, budget=known.budget, stream=known.stream
            )
        write_csv(rows, output / MERGED_ROWS, compression={"method": "gzip", "mtime": 0})
        if recorded.failures is not None:
            write_csv(recorded.failures, output / MERGED_FAILURES)
        stamped = property_failures.stamp(rows, property_failures.frame(recorded))
        # A smoke's few draws can resample to a zero spread; its summary is a smoke's.
        with np.errstate(divide="ignore", invalid="ignore"):
            summary = properties.summarize_properties(stamped)
        write_csv(summary, output / MERGED_SUMMARY)
        _write_json(output / MERGED_FILE, {"shards": shards, "keys": len(rows)})
        print(f"merged {len(shards)} shards into {output}", flush=True)
        return
    scratch = driver.runs_root() / study.STUDY.slug / driver.digest(driver_key())[:12]
    if scratch.exists() and any(scratch.iterdir()):
        if not known.fresh:
            raise SystemExit(f"refused: the run's scratch {scratch} is not empty; pass --fresh")
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    driver._claim_scratch(scratch, driver_key(), fresh=False)
    shards = _join(directories, scratch / driver.CHECKPOINTS, known.budget, known.stream)
    machines = {json.dumps(entry["machine"], sort_keys=True) for entry in shards}
    if len(machines) > 1:
        print(
            "warning: the shards ran on different machines: "
            + "; ".join(f"{entry['shard']}: {entry['machine']}" for entry in shards),
            file=sys.stderr,
            flush=True,
        )
    print(f"merging {len(shards)} shards through {scratch}", flush=True)
    forwarded = [argument for argument in argv if argument != "--fresh"]
    sys.argv = [sys.argv[0], *forwarded]
    with merged_shards(shards):
        run(study, properties, here=HERE)


def main(argv: Sequence[str]) -> None:
    """A declared run, one shard of it (``--shard i/k``), or the merge of its shards.

    A run that passes ``--replicates`` is a smoke run, refused none of the declared guards.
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
        run(study, properties, here=HERE)


if __name__ == "__main__":
    main(sys.argv[1:])
