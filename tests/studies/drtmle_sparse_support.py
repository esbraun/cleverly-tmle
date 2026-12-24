"""X314 development runs. Registration is deliberately unavailable from this CLI.

Run smoke, then pilot in the same external output root. Snapshot the two phase
directories excluding *.tmp. Resume with the same arguments plus --resume.
Only the parent writes checkpoints. A caught fit failure stops the phase and
is evidence to review, never a missing job for a replacement draw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import platform
import subprocess
import sys
import time
import zlib
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from functools import cache
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS, available_cores
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

# Scenario zero must stay the eventual registered primary. The remaining
# settings are properties and controls, with their own named streams.
PRIMARY_SCENARIO = "Dprimary"
PRIMARY_ESTIMANDS = ("EY1", "ATE")
PRIMARY_AUDIT_FILE = "primary-audit.csv.gz"
PRIMARY_READINGS_FILE = "primary-readings.csv"
# (sample size, provisional registered R)
PROVISIONAL = {
    "Dprimary": (8000, 1200),
    "Dnegative": (8000, 1200),
    "S4000": (4000, 3200),
    "S": (8000, 4400),
    "S16000": (16000, 3200),
    "SW": (8000, 4400),
    "D": (8000, 4400),
    "W": (8000, 4400),
    "DA": (8000, 3200),
    "L": (4000, 3200),
}
CELLS = PROVISIONAL.copy()
EXTENSION = {"ext_smoke": 2, "extension": 6400}
EXTENSION_CELLS = ("D", "W")
DEVELOPMENT = {"smoke": 2, "pilot": 400}
PRIMARY_N, PRIMARY_REPLICATES = CELLS[PRIMARY_SCENARIO]
FAMILY = "sparse_support"
PROPERTY_CELLS = {
    FAMILY: tuple(
        f"{cell}__{target}"
        for cell in CELLS
        if cell != PRIMARY_SCENARIO
        for target in PRIMARY_ESTIMANDS
    )
}
CONFIGURATION = {
    "cells": {cell: {"n": n, "replicates": count} for cell, (n, count) in CELLS.items()},
    "fit": "DRTMLE, univariate reductions, ten foldwise splits except in-sample L",
    "paired_bypass_draws": 20,
}
# Provisional until pilot interpretation and a fresh design review.
STUDY = PRIMARY = StudyRecord(
    name="DR-TMLE sparse support",
    slug="drtmle-sparse-support",
    artifacts=ROOT / "tests/canonical/drtmle-sparse-support",
    document="docs/technical-reference/method-evidence/drtmle-sparse-support.md",
    anchor="drtmle-sparse-support",
    scenarios={PRIMARY_SCENARIO: PRIMARY_ESTIMANDS},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=314202612,
    failure_bound={"cleverly": 0.0},
    modules=(
        "tests/studies/drtmle_sparse_support.py",
        "tests/studies/drtmle_sparse_support_properties.py",
        "tests/studies/drtmle_sparse_support_laws.py",
        "tests/studies/drtmle_sparse_support_readings.py",
        "tests/studies/drtmle_sparse_support_metrics.py",
        "tests/studies/drtmle_sparse_support_sizing.py",
        "tests/studies/drtmle_one_wrong.py",
        "tests/studies/sparse_arm_support_laws.py",
        "tests/studies/cluster_mass_concentration_laws.py",
        "tests/studies/clustered_longitudinal_laws.py",
        "tests/studies/clustered_crossfit_ltmle.py",
        "tests/studies/clustered_few_cluster_tmle.py",
        "tests/studies/clustered_unequal_laws.py",
        "tests/studies/few_cluster_floor_ltmle.py",
        "tests/studies/few_cluster_floor.py",
        "tests/studies/canonical_clustered_tmle.py",
        "tests/studies/canonical_ltmle_crossfit.py",
        "tests/studies/canonical_ltmle.py",
        "tests/studies/canonical_cvtmle.py",
        "tests/studies/canonical_tmle.py",
        "tests/studies/fractional_glm.py",
        "tests/studies/point_study_helpers.py",
        "tests/conftest.py",
        "tests/ci_timings.py",
        "tests/memory_budget.py",
        "tests/tiers.py",
    ),
    runner_module="tests.studies.drtmle_sparse_support",
    properties_module="tests.studies.drtmle_sparse_support_properties",
    property_cells=PROPERTY_CELLS,
    extra_artifacts=(PRIMARY_AUDIT_FILE, PRIMARY_READINGS_FILE),
    property_artifacts=("sparse-support-readings.csv",),
    publication_policy="gated",
)
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@dataclass(frozen=True)
class Job:
    phase: str
    cell: str
    draw: int
    draw_seed: int
    fold_seed: int

    @property
    def filename(self) -> str:
        return f"{self.cell}-{self.draw:05d}.json"

    def metadata(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "setting": "S" if self.cell in ("S4000", "S16000") else self.cell,
            "n": CELLS[self.cell][0],
            "draw": self.draw,
            "draw_seed": self.draw_seed,
            "fold_seed": self.fold_seed,
            "check_bypass": self.draw < 20,
        }


def historical_seeds() -> set[int]:
    """Reserve the F18 child fingerprints and actual sklearn fold integers.

    sparse_arm_support.replicate_seeds passes the first child directly to
    default_rng, not as an integer. Reserve its first state word as well.
    """
    root = zlib.crc32(b"sparse-arm-support|DRTMLE_scale")
    taken = {root}
    for i in range(800):
        sample, fold = np.random.SeedSequence([root, i]).spawn(2)
        taken.add(int(sample.generate_state(1)[0]))
        taken.add(int(fold.generate_state(1)[0]) % (2**31 - 1))
    return taken


def full_schedule() -> tuple[dict[str, list[Job]], dict[str, dict[str, int]]]:
    """Reserve all planned keys before fitting, independent of worker order.

    Replay the entire provisional reservation before the independent extension.
    Only then may registration grow. New primary samples have a fixed public
    replay contract, so a collision there must halt for review.
    """
    used = historical_seeds() | {0}
    primary = [
        replicate_seed(PRIMARY, "Dprimary", i) for i in range(PROVISIONAL[PRIMARY_SCENARIO][1])
    ]
    if len(set(primary)) != len(primary) or used.intersection(primary):
        raise ValueError("primary seed collision")
    used.update(primary)

    def reserve(phase: str, cell: str, role: str, draw: int) -> int:
        for attempt in range(100):
            seed = stream_seed(
                PRIMARY,
                "X314",
                phase.ljust(10),
                cell.ljust(10),
                role.ljust(10),
                f"{draw:06d}",
                f"{attempt:02d}",
            )
            if seed not in used:
                used.add(seed)
                return seed
        raise ValueError(f"seed collision for {phase}/{cell}/{role}/{draw}")

    jobs: dict[str, list[Job]] = {phase: [] for phase in (*DEVELOPMENT, "registered")}
    boot = {
        phase: {key: reserve(phase, key, "bootstrap", 0) for key in PROVISIONAL} for phase in jobs
    }
    for i in range(max(r for _, r in PROVISIONAL.values())):
        for phase, queue in jobs.items():
            for cell, (_, count) in PROVISIONAL.items():
                if i >= DEVELOPMENT.get(phase, count):
                    continue
                seed = (
                    primary[i]
                    if phase == "registered" and cell == "Dprimary"
                    else reserve(phase, cell, "sample", i)
                )
                queue.append(Job(phase, cell, i, seed, reserve(phase, cell, "fold", i)))

    for phase, count in EXTENSION.items():
        names = list(EXTENSION_CELLS)
        if phase == "extension":
            names.extend(f"pool_{cell}" for cell in EXTENSION_CELLS)
        boot[phase] = {name: reserve(phase, name, "bootstrap", 0) for name in names}
        jobs[phase] = [
            Job(phase, cell, i, reserve(phase, cell, "sample", i), reserve(phase, cell, "fold", i))
            for i in range(count)
            for cell in EXTENSION_CELLS
        ]

    phase = "registered"
    jobs[phase] = [j for j in jobs[phase] if j.cell in CELLS and j.draw < CELLS[j.cell][1]]
    for i in range(PROVISIONAL[PRIMARY_SCENARIO][1], CELLS[PRIMARY_SCENARIO][1]):
        seed = replicate_seed(PRIMARY, PRIMARY_SCENARIO, i)
        if seed in used:
            raise ValueError("expanded primary seed collision")
        used.add(seed)
        primary.append(seed)
    for i in range(max(r for _, r in CELLS.values())):
        for cell, (_, count) in CELLS.items():
            if PROVISIONAL[cell][1] <= i < count:
                seed = primary[i] if cell == PRIMARY_SCENARIO else reserve(phase, cell, "sample", i)
                jobs[phase].append(Job(phase, cell, i, seed, reserve(phase, cell, "fold", i)))
    return jobs, boot


def schedule() -> tuple[dict[str, list[Job]], dict[str, dict[str, int]]]:
    jobs, boot = full_schedule()
    for phase in EXTENSION:
        del jobs[phase], boot[phase]
    return jobs, boot


@cache
def _index_schedule(cells: tuple, development: tuple) -> dict:
    """Index once per design in the parent process, outside worker fit loops."""
    jobs, boot = schedule()
    return {
        phase: ({(job.cell, job.draw): job for job in queue}, boot[phase])
        for phase, queue in jobs.items()
    }


def phase_jobs(phase: str) -> tuple[dict[tuple[str, int], Job], dict[str, int]]:
    """Return the phase's jobs and bootstrap seeds, shared by both study loops."""
    return _index_schedule(tuple(CELLS.items()), tuple(DEVELOPMENT.items()))[phase]


def _encode(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def _digest(value: Any) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def _write(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(path)
    data = _encode(value)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def _read(path: Path) -> dict:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or raw != _encode(value):
        raise ValueError(f"invalid or noncanonical checkpoint: {path}")
    return value


def _environment(workers: int) -> dict:
    if any(os.environ.get(k) != "1" for k in THREADS):
        raise RuntimeError(f"set each of {THREADS} to 1 before starting Python")
    if not 1 <= workers <= available_cores():
        raise ValueError("workers outside available CPU budget")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain"):
        raise RuntimeError("a clean checkout is required")
    return {
        "commit": git("rev-parse", "HEAD"),
        "python": sys.version,
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": sorted([d.name, d.version] for d in distributions()),
        "threads": {k: os.environ[k] for k in THREADS},
        "workers": workers,
    }


def draw_job(job: Job) -> tuple[pd.DataFrame, list[str]]:
    from tests.studies.drtmle_sparse_support_laws import draw

    meta = job.metadata()
    return draw(meta["setting"], meta["n"], job.draw_seed)


def fit_job(job: Job, sample: tuple[pd.DataFrame, list[str]]) -> dict:
    from tests.studies.drtmle_sparse_support_laws import fit_sample

    meta = job.metadata()
    result = fit_sample(meta["setting"], sample, job.fold_seed, check_bypass=meta["check_bypass"])
    if meta.keys() & result.keys():
        raise ValueError("fit overwrote draw identifiers")
    row = meta | result
    _validate(job, row)
    return row


def _fit(job: Job) -> dict:
    return fit_job(job, draw_job(job))


def _validate(job: Job, row: dict) -> None:
    from tests.studies.drtmle_sparse_support_metrics import validate_row

    meta = job.metadata()
    if _encode({k: row[k] for k in meta}) != _encode(meta):
        raise ValueError(f"wrong metadata: {job.filename}")
    validate_row(row)


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Expose the registered seed replay contract independently of the fold schedule."""
    from tests.studies.drtmle_sparse_support_laws import draw, truths

    if scenario != PRIMARY_SCENARIO:
        raise KeyError(scenario)
    return draw(scenario, n, seed)[0], truths(scenario)


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(job: Job, audit: dict) -> list[dict[str, Any]]:
    """Both SEs are level-scale. Preserve the fitted range-logit and MOVER limits."""
    _validate(job, audit)
    encoded = _encode(audit).decode().rstrip()
    rows = []
    for name in PRIMARY_ESTIMANDS:
        x = audit[name]
        rows.append(
            {
                "implementation": STUDY.implementation,
                "scenario": job.cell,
                "replicate": job.draw,
                "n": audit["n"],
                "estimand": name,
                "truth": x["truth"],
                "estimate": x["point"],
                "inference_estimate": x["point"],
                "std_error": x["se"],
                "ci_lower": x["lower"],
                "ci_upper": x["upper"],
                "inference_scale": "identity",
                "covered": int(x["lower"] <= x["truth"] <= x["upper"]),
                "initial_estimate": math.nan,
                "audit": encoded,
            }
        )
    return rows


def _primary_draw(key: tuple[str, int, Job]) -> tuple[pd.DataFrame, list[str]]:
    return draw_job(key[2])


def _primary_fit(
    key: tuple[str, int, Job], sample: tuple[pd.DataFrame, list[str]]
) -> list[dict[str, Any]]:
    job = key[2]
    return primary_rows(job, fit_job(job, sample))


def _primary_jobs(replicates: int) -> list[Job]:
    if replicates == PRIMARY_REPLICATES:
        phase = "registered"
    elif replicates == DEVELOPMENT["smoke"]:
        phase = "smoke"
    else:
        raise ValueError("expected the full primary budget or the two-draw smoke")
    jobs, _ = phase_jobs(phase)
    return [jobs[PRIMARY_SCENARIO, i] for i in range(replicates)]


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    if n != PRIMARY_N:
        raise ValueError("undeclared primary sample size")
    outcomes = replication.fit_primary(
        [(job.cell, job.draw, job) for job in _primary_jobs(replicates)],
        _primary_fit,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: key[2].draw_seed,
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    if len(built) != replicates * len(PRIMARY_ESTIMANDS):
        raise ValueError("incomplete primary draws")
    return replication.result(outcomes, built.loc[:, [*REPLICATE_COLUMNS, "audit"]])


def extra_artifacts(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Replay both rows from each complete paired audit, including restored checkpoints."""
    from tests.studies.drtmle_sparse_support_metrics import summarize

    jobs = _primary_jobs(rows["replicate"].nunique())
    expected = []
    audits = []
    records = []
    for job, (_, pair) in zip(jobs, rows.groupby("replicate", sort=True), strict=True):
        encoded = pair["audit"].iloc[0]
        record = json.loads(encoded)
        expected.extend(primary_rows(job, record))
        records.append(record)
        audits.append({"scenario": job.cell, "replicate": job.draw, "audit": encoded})
    keys = ["replicate", "estimand"]
    pd.testing.assert_frame_equal(
        rows.sort_values(keys, ignore_index=True),
        pd.DataFrame(expected).sort_values(keys, ignore_index=True),
        check_exact=True,
        check_dtype=False,
        check_like=True,
    )
    phase = jobs[0].phase
    _, seeds = phase_jobs(phase)
    report = summarize(
        PRIMARY_SCENARIO, records, phase=phase, bootstrap_seed=seeds[PRIMARY_SCENARIO]
    )
    reading = {
        "setting": PRIMARY_SCENARIO,
        "phase": phase,
        "readings": _encode(report).decode().rstrip(),
    }
    return {
        PRIMARY_AUDIT_FILE: pd.DataFrame(audits),
        PRIMARY_READINGS_FILE: pd.DataFrame([reading]),
    }


def _restore(
    directory: Path,
    jobs: list[Job],
    run: str,
    *,
    collect: Callable[[Job, dict], None] | None = None,
) -> list[Job]:
    expected = {job.filename for job in jobs}
    if len(expected) != len(jobs):
        raise ValueError("duplicate job")
    allowed = expected | {"manifest.json", "summary.json"}
    for path in directory.iterdir():
        if (
            path.is_symlink()
            or not path.is_file()
            or (
                path.name not in allowed
                and not (path.suffix == ".tmp" and path.with_suffix(".json").name in allowed)
            )
        ):
            raise ValueError(f"unexpected checkpoint or previous failure: {path}")

    missing = []
    for job in jobs:
        path = directory / job.filename
        if not path.exists():
            missing.append(job)
            continue
        entry = _read(path)
        row = entry["row"]
        if entry["run"] != run or entry["sha256"] != _digest(row):
            raise ValueError(f"checkpoint provenance or digest mismatch: {path}")
        _validate(job, row)
        if collect is not None:
            if set(entry) != {"row", "run", "sha256"}:
                raise ValueError("unexpected checkpoint fields")
            collect(job, entry)
    if missing and (directory / "summary.json").exists():
        raise ValueError("incomplete draw set with a finished summary")
    return missing


def _execute(directory: Path, jobs: list[Job], run: str, workers: int) -> None:
    """Bound submissions so an exception cannot launch the rest of the study."""
    start = time.monotonic()
    queue = iter(jobs)
    completed = 0
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        pending = {}
        while True:
            while len(pending) < workers and (job := next(queue, None)) is not None:
                pending[pool.submit(_fit, job)] = job
            if not pending:
                return
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                try:
                    row = future.result()
                    _validate(job, row)
                    _write(
                        directory / job.filename, {"run": run, "row": row, "sha256": _digest(row)}
                    )
                except Exception as error:
                    _write(
                        directory / "failure.json",
                        {"run": run, "job": job.metadata(), "error": type(error).__name__},
                    )
                    raise
                completed += 1
                print(
                    f"{job.filename} {completed}/{len(jobs)} elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )


def _aggregate(directory: Path, jobs: list[Job], boot: dict[str, int], run: str) -> dict:
    from tests.studies.drtmle_sparse_support_metrics import summarize

    if _restore(directory, jobs, run):
        raise ValueError("missing checkpoints")
    phase = jobs[0].phase
    summaries = {}
    checksums = {}
    for cell in CELLS:
        rows = []
        for job in jobs:
            if job.cell == cell:
                entry = _read(directory / job.filename)
                rows.append(entry["row"])
                checksums[job.filename] = entry["sha256"]
        summaries[cell] = summarize(cell, rows, phase=phase, bootstrap_seed=boot[cell])
    result = {"run": run, "draws_sha256": _digest(checksums), "summaries": summaries}
    if phase == "pilot":
        from tests.studies.drtmle_sparse_support_sizing import power

        result["power"] = power(summaries)
    return result


def _phase(
    root: Path,
    phase: str,
    jobs: list[Job],
    boot: dict[str, int],
    environment: dict,
    *,
    resume: bool,
    verify_only: bool = False,
) -> None:
    manifest = {
        "phase": phase,
        "environment": environment,
        "seed": PRIMARY.seed,
        "bootstrap": boot,
        "schedule_sha256": _digest([job.metadata() for job in jobs]),
        "draws_per_cell": DEVELOPMENT[phase],
        "cells": list(CELLS),
    }
    _run_phase(root / phase, manifest, jobs, _aggregate, resume=resume, verify_only=verify_only)


def _run_phase(
    directory: Path,
    manifest: dict,
    jobs: list[Job],
    aggregate: Callable[[Path, list[Job], dict[str, int], str], dict],
    *,
    resume: bool,
    verify_only: bool = False,
) -> None:
    phase = manifest["phase"]
    environment = manifest["environment"]
    boot = manifest["bootstrap"]
    run = _digest(manifest)
    path = directory / "manifest.json"
    summary = directory / "summary.json"
    if directory.is_symlink():
        raise ValueError("symlinked phase directory")
    if resume or verify_only:
        if _digest(_read(path)) != run:
            raise ValueError(f"{phase} run provenance mismatch")
    else:
        directory.mkdir()
        _write(path, manifest)
    missing = _restore(directory, jobs, run)
    if verify_only and (missing or not summary.is_file()):
        raise ValueError("complete smoke required before pilot")
    print(f"{phase}: reused {len(jobs) - len(missing)}/{len(jobs)}", flush=True)
    if missing:
        _execute(directory, missing, run, environment["workers"])
    try:
        result = aggregate(directory, jobs, boot, run)
        if summary.exists():
            if _encode(result) != summary.read_bytes():
                raise ValueError(f"{phase} summary mismatch")
        else:
            _write(summary, result)
    except Exception as error:
        if not verify_only and not summary.exists():
            _write(
                directory / "failure.json",
                {"run": run, "stage": "summary", "error": type(error).__name__},
            )
        raise
    print(f"{phase}: complete ({len(jobs)} draws)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=DEVELOPMENT, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if root.is_relative_to(ROOT):
        parser.error("use a dedicated directory outside the checkout")
    environment = _environment(args.workers)
    root.mkdir(parents=True, exist_ok=True)
    allowed = {"smoke"} if args.phase == "pilot" else set()
    if args.resume:
        allowed.add(args.phase)
    if any(p.name not in allowed for p in root.iterdir()):
        parser.error("unexpected output contents (use --resume for a partial phase)")
    jobs, boot = schedule()
    if args.phase == "pilot":
        _phase(
            root, "smoke", jobs["smoke"], boot["smoke"], environment, resume=True, verify_only=True
        )
    _phase(root, args.phase, jobs[args.phase], boot[args.phase], environment, resume=args.resume)


if __name__ == "__main__":
    main()
