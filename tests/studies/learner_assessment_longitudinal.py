"""Declared evidence for the X130 Part C learner checks on longitudinal fits.

The study ``learner-assessment-longitudinal`` validates the readings ``cleverly`` prints about a
user's nuisance learners on a longitudinal TMLE fit: the history test of a binary node
mechanism, the sequential-regression slopes, the per-node coverage and balance checks of a
continuous node, the subsample ladder and the drift check. It validates the tools, not the
learners (X130 plan-C rev C4, section 5, plans repository).

**Status.** Declared, not run and not registered. The laws, pipelines, cells, counts, seeds and
rules are fixed here and in :mod:`tests.studies._learner_assessment_longitudinal_rules`, and
:mod:`tests.unit.test_learner_assessment_longitudinal_design` pins them. The pilot (plan 5.4)
runs first, with its stop rules, and its record (:data:`PILOT_RECORD`) is filled before the
declared run: the declared stage refuses to start while the record is empty. The registry
entry, the committed artifacts and the evidence page follow the run.

**The laws** (:mod:`tests.studies._learner_assessment_longitudinal_laws`). LC, end of study,
``T = 3``, binary treatment, monotone censoring, linear-Gaussian, with ``E[Y^always] = 2.18``,
``E[Y^never] = 0.20`` exactly and the IPSI target (odds x2 against the natural course) by a
declared Monte Carlo on stream ``ipsi_truth``. LM, ``T = 2``, continuous nodes, under
``Shift(0.5, cap=None)`` at both nodes, ``psi = 1.54`` exactly. ``n = 1000``.

**The pipelines** (plan 5.2): P-ok, P-ok-SDR, P-ok-SDR-SL, P-ok-IPSI, P-ok-SL, P-gSL, P-gdrop,
P-gdrop-IPSI, P-overfit, P-overfit-last, P-ins, P-slow on LC; P-dok, P-ddrop, P-rok, P-rdrop on
LM; and the oracles, the true node mechanisms, densities and ratios fed to ``_density_checks``.

**Cells** (plan 5.3; :mod:`tests.studies._learner_assessment_longitudinal_cells`).

- C1, the history test: P-ok, P-gSL and P-gdrop, 200 each, with K1 and K2 on P-gdrop's fits;
  1,000 oracle data sets of the six node models. G1, G2, G3a gated; G3 printed.
- C2, the slopes: C1's P-ok and P-gSL fits, P-ok-SL (the ladder's data sets), P-overfit and
  P-overfit-last, 200 each, P-ok-SDR on 4,000 (G4s) and P-ok-SDR-SL on 200 (4,000 when the
  pilot switches G4s to it); K3's 200 companion fits on stream ``k3``. G4a, G4s, G5 gated; G4
  printed.
- C3, continuous nodes: P-dok and P-ddrop (density, with K4), P-rok and P-rdrop (balance, with
  K5), 200 each; 1,000 coverage-oracle and 4,000 balance-oracle data sets, with K6. G6, G7, G8,
  G9 gated.
- C4, the ladder at the 0.7 rung, 120 refits: P-ok-SL and P-ins, 200 each, P-ok-SDR on 100. G10
  gated by the pilot; G10' exact.
- C5, drift: P-ok and P-slow, 200 each. Printed.
- The direct simulations, 2,000 draws per pipeline at ``n = 1000`` and P-slow's at 4,000: each
  pipeline's status. The primary phase: P-ok's ``always`` against ``never`` on 1,000 draws.
- The unit witnesses of plan-C section 4 that the fast suite runs on fewer seeds (T4(c), T5(a),
  T5(c), T5(e), T5(g), T5(i)), at their declared counts on stream ``witness``
  (:mod:`tests.studies._learner_assessment_longitudinal_witnesses`). Each criterion is read at
  that count into the properties column ``witnesses``; they are not items of the family table.

**Red reading** (declared before the run). A red rule is a defect suspect until diagnosed. A
defect is fixed and the study re-runs under a fresh declaration. A red with no defect goes to
``reporting`` with an owner, and the docs state the measured rates. No threshold, count, law,
pipeline or seed moves after a verdict is seen.

**Running.** ``python -m tests.studies.learner_assessment_longitudinal run --stage pilot --out
DIR --jobs N [--shard K/N]`` runs the pilot; ``pilot-verdicts --out DIR`` reads its stop rules
and the figures the record takes; the same ``run`` with ``--stage declared`` runs the study
once the record is filled. Each task appends one line to ``<stage>-<kind>-<pipeline>.jsonl``
(fsync'd); a relaunch repairs a cut last line and runs only the indices not yet written.
``combine --out DIR SHARD...`` merges shards and refuses a missing or duplicated key. ``smoke``
times each pipeline and cell on the smoke stream and prints the budget at the measured speeds.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from tests.studies import _learner_assessment_longitudinal_cells as cells
from tests.studies import _learner_assessment_longitudinal_laws as laws
from tests.studies import _learner_assessment_longitudinal_rules as rules
from tests.studies import _learner_assessment_longitudinal_witnesses as witnesses
from tests.studies._learner_assessment_rules import rejection_interval
from tests.studies.evidence.registry import ROOT

STUDY = "learner-assessment-longitudinal"
#: The study's seed root. Every declared data set, tool draw and refit seed derives from it.
SEED = 20271331
N = 1_000
#: Seeds below this are the probes' and the unit tests' (each of them used small integers), so
#: a stream seed that lands there is re-drawn and no stream reuses a probe seed.
PROBE_SEED_FLOOR = 100_000

PILOT = "pilot"
DECLARED = "declared"
STAGES = (PILOT, DECLARED)
#: The labelled streams (plan 5.3, "Seeds").
STREAMS = ("pilot", "primary", "cells", "k3", "ipsi_truth", "direct", "smoke", "t4e", "witness")

#: The kinds of task, each one data set (or one chunk of draws) of one cell.
KINDS = (
    "history",
    "history_oracle",
    "slope",
    "k3",
    "density",
    "balance",
    "coverage_oracle",
    "balance_oracle",
    "ladder",
    "drift",
    "direct",
    "primary",
    "witness",
)

#: The oracle's pipeline label.
ORACLE = "oracle"
#: Draws per chunk of a direct simulation or of the primary phase.
CHUNK = 50
DIRECT_DRAWS = 2_000
PRIMARY_DRAWS = 1_000
#: P-slow's second size.
SLOW_N = 4_000

#: Data sets per (kind, pipeline) of the declared run (plan 5.3). G4s's P-ok-SDR-SL entry moves
#: to 4,000 when the pilot switches G4s to it (:func:`declared_counts`).
DECLARED_COUNTS: Mapping[tuple[str, str], int] = {
    ("history", "P-ok"): 200,
    ("history", "P-gSL"): 200,
    ("history", "P-gdrop"): 200,
    ("history_oracle", ORACLE): 1_000,
    ("slope", "P-ok-SL"): 200,
    ("slope", "P-ok-SDR"): 4_000,
    ("slope", "P-ok-SDR-SL"): 200,
    ("slope", "P-overfit"): 200,
    ("slope", "P-overfit-last"): 200,
    ("k3", "P-overfit"): 200,
    ("density", "P-dok"): 200,
    ("density", "P-ddrop"): 200,
    ("balance", "P-rok"): 200,
    ("balance", "P-rdrop"): 200,
    ("coverage_oracle", ORACLE): 1_000,
    ("balance_oracle", ORACLE): 4_000,
    ("ladder", "P-ok-SL"): 200,
    ("ladder", "P-ins"): 200,
    ("ladder", "P-ok-SDR"): 100,
    ("drift", "P-ok"): 200,
    ("drift", "P-slow"): 200,
    ("primary", "P-ok"): PRIMARY_DRAWS // CHUNK,
    # The unit witnesses at their declared seed counts (plan-C section 4), one seed per task.
    **{("witness", name): witness.count for name, witness in witnesses.WITNESSES.items()},
}
#: The direct simulations: every pipeline at ``n = 1000``, and P-slow at 4,000.
DIRECT_PIPELINES: tuple[str, ...] = tuple(laws.PIPELINES)
DIRECT: Mapping[tuple[str, int], int] = {
    **{(name, N): DIRECT_DRAWS for name in DIRECT_PIPELINES},
    ("P-slow", SLOW_N): DIRECT_DRAWS,
}

#: The pilot's data sets per (kind, pipeline) (plan 5.4).
PILOT_COUNTS: Mapping[tuple[str, str], int] = {
    ("history", "P-ok"): 40,
    ("history", "P-gSL"): 40,
    ("history", "P-gdrop"): 40,
    ("history_oracle", ORACLE): 400,
    ("slope", "P-ok-SL"): 40,
    ("slope", "P-ok-SDR"): 40,
    # 400, not 40 (impl review C1, I-m1): the switch reads the first 40, and the switched
    # G4s's pass probability reads all 400.
    ("slope", "P-ok-SDR-SL"): rules.PILOT_SDR_SL_SETS,
    ("slope", "P-overfit"): 40,
    ("slope", "P-overfit-last"): 40,
    ("k3", "P-overfit"): 40,
    ("density", "P-dok"): 40,
    ("density", "P-ddrop"): 40,
    ("balance", "P-rok"): 40,
    ("balance", "P-rdrop"): 40,
    ("coverage_oracle", ORACLE): 400,
    ("balance_oracle", ORACLE): 400,
    ("ladder", "P-ok-SL"): 40,
    ("ladder", "P-ins"): 40,
}
PILOT_DIRECT_DRAWS = 400
PILOT_DIRECT: Mapping[tuple[str, int], int] = {
    (name, N): PILOT_DIRECT_DRAWS for name in ("P-ok", "P-ok-SL", "P-gSL", "P-gdrop", "P-ok-IPSI")
}


@dataclass(frozen=True)
class PilotRecord:
    """The figures the pilot sets, filled from :func:`pilot_verdicts` before the declaration.

    Parameters
    ----------
    c3 : int or None
        G3a's cap (``None``: printed).
    c4 : int or None
        G4a's cap (``None``: printed).
    g4s_pipeline : str
        G4s's pipeline by the declared switch.
    g4s_pilot : tuple of int or None
        P-ok-SDR-SL's pilot count ``(x, n)`` when G4s switched to it.
    g10 : float
        G10's predictive pass probability.
    separations : mapping
        Each separation gate's pilot counts, ``(failing, total), (valid, total)``.
    """

    c3: int | None
    c4: int | None
    g4s_pipeline: str
    g4s_pilot: tuple[int, int] | None
    g10: float
    separations: Mapping[str, tuple[tuple[int, int], tuple[int, int]]]


#: The pilot's record; ``None`` until the pilot ran. The declared stage refuses to start without
#: it.
PILOT_RECORD: PilotRecord | None = None


def declared_counts(record: PilotRecord | None = PILOT_RECORD) -> dict[tuple[str, str], int]:
    """The declared run's counts, with G4s's pipeline at 4,000 by the pilot's switch."""
    counts = dict(DECLARED_COUNTS)
    if record is not None and record.g4s_pipeline == "P-ok-SDR-SL":
        counts[("slope", "P-ok-SDR-SL")] = rules.CAP_SETS
    return counts


# ---- seeds -------------------------------------------------------------------------------------


def seed_of(stream: str, *labels: str | int) -> int:
    """The seed of ``labels`` on ``stream``: a hash under :data:`SEED`, off the probes' range."""
    if stream not in STREAMS:
        raise ValueError(f"unknown stream {stream!r}")
    attempt = 0
    while True:
        parts = (stream, *labels, *(("retry", attempt) * bool(attempt)))
        digest = hashlib.blake2b("\x1f".join(map(str, parts)).encode(), digest_size=8).digest()
        sequence = np.random.SeedSequence(entropy=SEED, spawn_key=(int.from_bytes(digest, "big"),))
        seed = int(sequence.generate_state(1)[0] % (2**31 - 1))
        if seed >= PROBE_SEED_FLOOR:
            return seed
        attempt += 1


def _stream(stage: str, kind: str) -> str:
    if stage == PILOT:
        return "pilot"
    if kind == "k3":
        return "k3"
    if kind == "direct":
        return "direct"
    if kind == "primary":
        return "primary"
    if kind == "witness":
        return "witness"
    return "cells"


def data_seed(stage: str, kind: str, pipeline: str, index: int) -> int:
    """The data set's seed. A pipeline's data sets are shared across its cells, so C2 reads
    P-ok-SL on the ladder's data sets (plan 5.3, C2)."""
    group = (
        kind if kind in ("k3", "direct", "primary", "witness") or pipeline == ORACLE else "cells"
    )
    return seed_of(_stream(stage, kind), "data", group, pipeline, index)


def tool_seed(stage: str, kind: str, pipeline: str, index: int) -> int:
    """The tool's own ``random_state`` on that data set."""
    return seed_of(_stream(stage, kind), "tool", kind, pipeline, index)


# ---- tasks -------------------------------------------------------------------------------------

#: A unit of work: ``(stage, kind, pipeline, index)``; a direct task's pipeline is
#: ``"<pipeline>@<n>"`` and its index a chunk.
Task = tuple[str, str, str, int]


def _counts(stage: str) -> dict[tuple[str, str], int]:
    if stage == PILOT:
        counts = dict(PILOT_COUNTS)
        direct = PILOT_DIRECT
    else:
        counts = declared_counts()
        direct = DIRECT
    for (pipeline, n), draws in direct.items():
        counts[("direct", f"{pipeline}@{n}")] = draws // CHUNK
    return counts


def all_tasks(stage: str) -> list[Task]:
    """Every task of ``stage``."""
    return [
        (stage, kind, pipeline, index)
        for (kind, pipeline), count in sorted(_counts(stage).items())
        for index in range(count)
    ]


def run_task(task: Task) -> dict[str, Any]:
    """One task's row; an exception becomes an error row (a failure is reported, not hidden)."""
    stage, kind, pipeline, index = task
    identity = {"stage": stage, "kind": kind, "pipeline": pipeline, "index": index}
    seed = data_seed(stage, kind, pipeline, index)
    tool = tool_seed(stage, kind, pipeline, index)
    try:
        row = _dispatch(stage, kind, pipeline, index, seed, tool)
    except Exception as error:  # a failed fit is a row, never a crash
        return {
            **identity,
            "status": "error",
            "error_type": type(error).__name__,
            "message": str(error)[:500],
            "seed": seed,
        }
    return {**identity, "status": "ok", "seed": seed, "tool_seed": tool, **row}


def _dispatch(
    stage: str, kind: str, pipeline: str, index: int, seed: int, tool: int
) -> dict[str, Any]:
    if kind == "history":
        return cells.history_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "history_oracle":
        return cells.history_oracle(N, seed, tool_seed=tool)
    if kind == "slope":
        return cells.slope_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "k3":
        return cells.recalibration_sample(N, seed)
    if kind == "density":
        return cells.density_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "balance":
        return cells.balance_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "coverage_oracle":
        return cells.coverage_oracle(N, seed, tool_seed=tool)
    if kind == "balance_oracle":
        return cells.balance_oracle(N, seed)
    if kind == "ladder":
        return cells.ladder_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "drift":
        return cells.drift_sample(pipeline, N, seed, tool_seed=tool)
    if kind == "primary":
        draws = [
            cells.primary_sample(N, seed_of("primary", "draw", index * CHUNK + j))
            for j in range(CHUNK)
        ]
        return {"draws": draws}
    if kind == "witness":
        return witnesses.WITNESSES[pipeline].sample(seed)
    if kind == "direct":
        name, n = pipeline.split("@")
        draws = [
            cells.direct_sample(
                name, int(n), seed_of(_stream(stage, kind), "draw", pipeline, index * CHUNK + j)
            )
            for j in range(CHUNK)
        ]
        return {"draws": draws}
    raise ValueError(f"unknown kind {kind!r}")


# ---- budget ------------------------------------------------------------------------------------

#: Declared seconds per fit at ``n = 1000`` (plan 5.5, the probe rates scaled to ``T = 3``).
FIT_SECONDS: Mapping[str, float] = {
    "P-ok": 0.7,
    "P-ok-SDR": 0.7,
    "P-ok-SDR-SL": 2.3,
    "P-ok-IPSI": 0.7,
    "P-ok-SL": 3.6,
    "P-gSL": 4.5,
    "P-gdrop": 0.7,
    "P-gdrop-IPSI": 0.7,
    "P-overfit": 1.0,
    "P-overfit-last": 1.0,
    "P-ins": 0.4,
    "P-slow": 1.0,
    "P-dok": 1.5,
    "P-ddrop": 1.5,
    "P-rok": 1.5,
    "P-rdrop": 1.5,
}
#: Fits per task beyond the base fit, and tool seconds per task beyond its fits.
EXTRA_FITS: Mapping[str, int] = {"ladder": cells.LADDER_REFITS, "drift": 80}
TOOL_SECONDS: Mapping[str, float] = {
    "history": 1.5,
    "history_oracle": 0.2,
    "slope": 0.1,
    "k3": 0.1,
    "density": 1.0,
    "balance": 0.1,
    "coverage_oracle": 0.3,
    "balance_oracle": 0.02,
    "ladder": 0.5,
    "drift": 0.5,
    "direct": 0.0,
    "primary": 0.0,
}


def task_seconds(task: Task, rates: Mapping[str, float] | None = None) -> float:
    """The CPU seconds of one task at the declared (or the given) seconds per fit."""
    _, kind, pipeline, _ = task
    rate = dict(FIT_SECONDS if rates is None else {**FIT_SECONDS, **rates})
    if kind in ("history_oracle", "coverage_oracle", "balance_oracle"):
        return TOOL_SECONDS[kind]
    if kind == "k3":
        return rate["P-overfit"] + TOOL_SECONDS[kind]
    if kind == "primary":
        return CHUNK * rate["P-ok"]
    if kind == "witness":
        return witnesses.WITNESSES[pipeline].seconds
    if kind == "direct":
        name, n = pipeline.split("@")
        return CHUNK * rate[name] * int(n) / N
    return rate[pipeline] * (1 + EXTRA_FITS.get(kind, 0)) + TOOL_SECONDS[kind]


def budget(stage: str = DECLARED, rates: Mapping[str, float] | None = None) -> dict[str, float]:
    """CPU-hours per kind and in total."""
    hours: dict[str, float] = {}
    for task in all_tasks(stage):
        hours[task[1]] = hours.get(task[1], 0.0) + task_seconds(task, rates) / 3600.0
    hours["total"] = sum(hours.values())
    return hours


def shard_plan(stage: str, shards: int) -> list[list[Task]]:
    """Split ``stage`` into ``shards`` parts of about equal declared seconds, deterministically:
    tasks largest first onto the least-loaded shard (ties to the lowest)."""
    if shards < 1:
        raise ValueError("shards must be at least 1")
    plan: list[list[Task]] = [[] for _ in range(shards)]
    load = [0.0] * shards
    for task in sorted(all_tasks(stage), key=lambda t: (-task_seconds(t), t)):
        target = min(range(shards), key=lambda k: (load[k], k))
        plan[target].append(task)
        load[target] += task_seconds(task)
    return [sorted(part) for part in plan]


# ---- the crash-safe runner -----------------------------------------------------------------------

MANIFEST = "manifest.json"
STUDY_MODULES: tuple[str, ...] = (
    "tests/studies/learner_assessment_longitudinal.py",
    "tests/studies/_learner_assessment_longitudinal_cells.py",
    "tests/studies/_learner_assessment_longitudinal_laws.py",
    "tests/studies/_learner_assessment_longitudinal_rules.py",
    "tests/studies/_learner_assessment_longitudinal_witnesses.py",
)
PACKAGES = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl")


def _pin_threads() -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)


def _git(*arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip()


def provenance() -> dict[str, Any]:
    """What a run's rows depend on: the commit, the versions and the module hashes."""
    library = hashlib.sha256()
    for path in sorted((ROOT / "src" / "cleverly").rglob("*.py")):
        library.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        library.update(path.read_bytes())
    versions = {"python": platform.python_version()}
    for package in (*PACKAGES, "cleverly"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "absent"
    return {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": _git("status", "--porcelain", "--", "src", "tests/studies") != "",
        "versions": versions,
        "library_sha256": library.hexdigest(),
        "module_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in STUDY_MODULES
        },
    }


def write_manifest(
    out: Path, stage: str, jobs: int, argv: Sequence[str], shard: tuple[int, int]
) -> dict[str, Any]:
    """Write or extend ``out/manifest.json``; stop if a resume's provenance, stage or shard
    differs."""
    record = provenance()
    spec = f"{shard[0]}/{shard[1]}"
    session = {
        "started": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": list(argv),
        "jobs": jobs,
        "cpus": os.cpu_count(),
    }
    path = out / MANIFEST
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["provenance"] != record:
            changed = sorted(k for k in record if manifest["provenance"].get(k) != record[k])
            raise SystemExit(
                f"{path} records a different provenance ({', '.join(changed)}); resume only "
                "under the code and versions that started the run, or start a fresh directory"
            )
        if manifest.get("shard") != spec or manifest.get("stage") != stage:
            raise SystemExit(
                f"{path} holds {manifest.get('stage')} shard {manifest.get('shard')}, not "
                f"{stage} {spec}; give each stage and shard its own directory"
            )
        manifest["sessions"].append(session)
    else:
        manifest = {
            "study": STUDY,
            "stage": stage,
            "shard": spec,
            "provenance": record,
            "sessions": [session],
        }
    path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def _repair(path: Path) -> None:
    """Drop a last line a kill cut short, so appended rows start on their own line."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def read_rows(path: Path) -> list[dict[str, Any]]:
    """The rows of a JSONL file, skipping a cut last line; a bad earlier line still raises."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for position, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if position == len(lines) - 1:
                break
            raise
    return rows


def _append(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def rows_file(out: Path, stage: str, kind: str, pipeline: str) -> Path:
    """The JSONL file of one (stage, kind, pipeline)."""
    return out / f"{stage}-{kind}-{pipeline.replace('@', '_at_')}.jsonl"


def _run_tasks(tasks: Iterable[tuple[Task, Path]], jobs: int) -> None:
    pending = list(tasks)
    if jobs <= 1:
        for task, path in pending:
            _append(path, run_task(task))
        return
    with ProcessPoolExecutor(max_workers=jobs, initializer=_pin_threads) as pool:
        futures = {pool.submit(run_task, task): path for task, path in pending}
        for future in as_completed(futures):
            _append(futures[future], future.result())


def run(
    out: Path,
    stage: str,
    jobs: int,
    argv: Sequence[str] = (),
    shard: tuple[int, int] = (0, 1),
) -> None:
    """Run this shard of ``stage``; resumable and crash-safe.

    The declared stage refuses to start before the pilot's record is filled (plan 5.4: the pilot
    comes before the declaration).
    """
    if stage == DECLARED and PILOT_RECORD is None:
        raise SystemExit(
            "the declared stage runs after the pilot: fill PILOT_RECORD from pilot-verdicts first"
        )
    out.mkdir(parents=True, exist_ok=True)
    write_manifest(out, stage, jobs, argv, shard)
    mine = shard_plan(stage, shard[1])[shard[0]]
    done: dict[Path, set[int]] = {}
    tasks = []
    for task in mine:
        path = rows_file(out, *task[:3])
        if path not in done:
            _repair(path)
            done[path] = {int(row["index"]) for row in read_rows(path)}
        if task[3] not in done[path]:
            tasks.append((task, path))
    _run_tasks(tasks, jobs)


def combine(out: Path, shard_dirs: Sequence[Path]) -> dict[str, Any]:
    """Merge the shards' rows into ``out``; refuse a missing or duplicated key.

    Every shard must record one stage, the same provenance, and be ``0`` to ``N - 1`` of one
    ``N`` exactly once.
    """
    manifests = [json.loads((path / MANIFEST).read_text(encoding="utf-8")) for path in shard_dirs]
    specs = [manifest["shard"] for manifest in manifests]
    stages = {manifest["stage"] for manifest in manifests}
    counts = {int(spec.split("/")[1]) for spec in specs}
    if len(stages) != 1 or len(counts) != 1:
        raise SystemExit(f"the shards {specs} are not one stage's 0 to N-1 of one N")
    total = counts.pop()
    if sorted(int(spec.split("/")[0]) for spec in specs) != list(range(total)):
        raise SystemExit(f"the shards {specs} are not 0 to N-1 of one N, each once")
    if any(manifest["provenance"] != manifests[0]["provenance"] for manifest in manifests):
        raise SystemExit("the shards record different provenance; combine only one run's shards")
    stage = stages.pop()
    out.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[int, dict[str, Any]]] = {}
    owner: dict[tuple[str, int], Path] = {}
    for path in shard_dirs:
        for file in sorted(path.glob("*.jsonl")):
            for row in read_rows(file):
                key = (file.name, int(row["index"]))
                if key in owner:
                    raise SystemExit(
                        f"{file.name} row {key[1]} comes from both {owner[key]} and {path}"
                    )
                owner[key] = path
                merged.setdefault(file.name, {})[key[1]] = row
    missing = [
        f"{rows_file(out, *task[:3]).name}#{task[3]}"
        for task in all_tasks(stage)
        if task[3] not in merged.get(rows_file(out, *task[:3]).name, {})
    ]
    if missing:
        raise SystemExit(f"{len(missing)} declared rows are missing, first {missing[:5]}")
    for name, rows in merged.items():
        text = "".join(json.dumps(rows[i]) + "\n" for i in sorted(rows))
        (out / name).write_text(text, encoding="utf-8")
    combined = {
        "study": STUDY,
        "stage": stage,
        "shard": "0/1",
        "provenance": manifests[0]["provenance"],
        "shards": [
            {"shard": spec, "directory": str(path), "sessions": manifest["sessions"]}
            for spec, path, manifest in zip(specs, shard_dirs, manifests, strict=True)
        ],
    }
    (out / MANIFEST).write_text(json.dumps(combined, indent=1) + "\n", encoding="utf-8")
    return combined


# ---- reading the rows --------------------------------------------------------------------------


def load(out: Path, stage: str) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Every (kind, pipeline)'s rows of ``stage`` under ``out``, errors included."""
    return {
        (kind, pipeline): read_rows(rows_file(out, stage, kind, pipeline))
        for (kind, pipeline) in _counts(stage)
    }


def _ok(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row.get("status") == "ok"]


def _count(rows: Sequence[Mapping[str, Any]], read: Callable[[Mapping[str, Any]], bool]) -> int:
    return int(sum(bool(read(row)) for row in _ok(rows)))


def _upward(row: Mapping[str, Any]) -> bool:
    rung = row.get("rung") or {}
    return bool(rung.get("rho", 0.0) > 1.0 and rung.get("pvalue", 1.0) < rules.LEVEL)


def _k3_count(rows: Mapping[tuple[str, str], list[dict[str, Any]]]) -> tuple[int, int]:
    companions = {int(row["index"]): row for row in _ok(rows[("k3", "P-overfit")])}
    study = [row for row in _ok(rows[("slope", "P-overfit")]) if int(row["index"]) in companions]
    flagged = sum(cells.k3_flagged(row, companions[int(row["index"])]) for row in study)
    return int(flagged), len(study)


def counts(rows: Mapping[tuple[str, str], list[dict[str, Any]]]) -> dict[str, tuple[int, int]]:
    """Each rule's count and total from the rows: ``name -> (count, total)``."""
    found: dict[str, tuple[int, int]] = {}

    def put(name: str, key: tuple[str, str], read: Callable[[Mapping[str, Any]], bool]) -> None:
        found[name] = (_count(rows.get(key, []), read), len(_ok(rows.get(key, []))))

    for pipeline in ("P-ok", "P-gSL", "P-gdrop"):
        put(f"history {pipeline}", ("history", pipeline), lambda r: r["history"]["flagged"])
        put(
            f"slope {pipeline}",
            ("history", pipeline),
            lambda r: r["calibration"]["regression_flagged"],
        )
    put("K1", ("history", "P-gdrop"), lambda r: r["K1"]["flagged"])
    put("K2", ("history", "P-gdrop"), lambda r: r["K2"]["flagged"])
    put("oracle history node", ("history_oracle", ORACLE), lambda r: r["node_rejected"])
    put("oracle history family", ("history_oracle", ORACLE), lambda r: r["family_rejected"])
    for pipeline in ("P-ok-SL", "P-ok-SDR", "P-ok-SDR-SL", "P-overfit", "P-overfit-last"):
        put(
            f"slope {pipeline}",
            ("slope", pipeline),
            lambda r: r["calibration"]["regression_flagged"],
        )
    found["K3"] = _k3_count(rows)
    for pipeline in ("P-dok", "P-ddrop"):
        put(f"density {pipeline}", ("density", pipeline), lambda r: r["flagged"])
    put("K4", ("density", "P-ddrop"), lambda r: r["K4"])
    for pipeline in ("P-rok", "P-rdrop"):
        put(f"balance {pipeline}", ("balance", pipeline), lambda r: r["flagged"])
    put("K5", ("balance", "P-rdrop"), lambda r: r["K5"])
    put("oracle coverage node", ("coverage_oracle", ORACLE), lambda r: r["node_rejected"])
    put("oracle coverage family", ("coverage_oracle", ORACLE), lambda r: r["family_rejected"])
    put("oracle balance", ("balance_oracle", ORACLE), lambda r: r["flagged"])
    put("K6", ("balance_oracle", ORACLE), lambda r: r["right_at_a_flagged"])
    for pipeline in ("P-ok-SL", "P-ins", "P-ok-SDR"):
        put(f"ladder {pipeline}", ("ladder", pipeline), _upward)
    return found


def verdicts(
    rows: Mapping[tuple[str, str], list[dict[str, Any]]], record: PilotRecord
) -> dict[str, dict[str, Any]]:
    """Each declared rule's verdict (plan 5.3): gated rules and gated-to-fail controls."""
    c = counts(rows)

    def sep(valid: str, failing: str) -> bool:
        return rules.separation(*c[valid], *c[failing])

    shown: dict[str, dict[str, Any]] = {
        "G1": {"passed": rules.node_level(c["oracle history node"][0]), "gated": True},
        "G2": {"passed": sep("history P-gSL", "history P-gdrop"), "gated": True},
        "K1": {"passed": not sep("history P-gSL", "K1"), "gated": True},
        "K2": {"passed": not sep("history P-gSL", "K2"), "gated": True},
        "G4s": {
            "passed": rules.family_cap(c[f"slope {record.g4s_pipeline}"][0]),
            "gated": True,
            "pipeline": record.g4s_pipeline,
        },
        "G5": {"passed": sep("slope P-ok-SL", "slope P-overfit"), "gated": True},
        "K3": {"passed": not sep("slope P-ok-SL", "K3"), "gated": True},
        "G6": {"passed": rules.node_level(c["oracle coverage node"][0]), "gated": True},
        "G7": {"passed": sep("density P-dok", "density P-ddrop"), "gated": True},
        "K4": {"passed": not sep("density P-dok", "K4"), "gated": True},
        "G8": {"passed": rules.family_cap(c["oracle balance"][0]), "gated": True},
        "G9": {"passed": sep("balance P-rok", "balance P-rdrop"), "gated": True},
        "K5": {"passed": not sep("balance P-rok", "K5"), "gated": True},
        "K6": {"passed": rules.exceeds_cap(c["K6"][0]), "gated": True},
    }
    for name, cap, key in (
        ("G3a", record.c3, "history P-gSL"),
        ("G4a", record.c4, "slope P-ok-SL"),
    ):
        shown[name] = {
            "passed": None if cap is None else bool(c[key][0] <= cap),
            "gated": cap is not None,
            "cap": cap,
        }
    shown["G10"] = {
        "passed": rules.ladder_separation(*c["ladder P-ok-SL"], *c["ladder P-ins"]),
        "gated": rules.g10_gated(record.g10),
    }
    ladder = [
        row
        for key in (("ladder", "P-ok-SL"), ("ladder", "P-ins"))
        for row in _ok(rows.get(key, []))
    ]
    shown["G10'"] = {
        "passed": bool(ladder)
        and all(
            math.isclose(row["scaled_rho"], row["rho"] / cells.SE_SCALE, rel_tol=1e-9)
            for row in ladder
        ),
        "gated": True,
    }
    for name, verdict in shown.items():
        verdict["counts"] = {k: v for k, v in c.items() if _rule_reads(name, k)}
    return shown


#: The counts each rule reads, for its verdict's record.
RULE_COUNTS: Mapping[str, tuple[str, ...]] = {
    "G1": ("oracle history node",),
    "G2": ("history P-gSL", "history P-gdrop"),
    "G3a": ("history P-gSL",),
    "K1": ("history P-gSL", "K1"),
    "K2": ("history P-gSL", "K2"),
    "G4a": ("slope P-ok-SL",),
    "G4s": ("slope P-ok-SDR", "slope P-ok-SDR-SL"),
    "G5": ("slope P-ok-SL", "slope P-overfit"),
    "K3": ("slope P-ok-SL", "K3"),
    "G6": ("oracle coverage node",),
    "G7": ("density P-dok", "density P-ddrop"),
    "K4": ("density P-dok", "K4"),
    "G8": ("oracle balance",),
    "G9": ("balance P-rok", "balance P-rdrop"),
    "K5": ("balance P-rok", "K5"),
    "K6": ("K6",),
    "G10": ("ladder P-ok-SL", "ladder P-ins"),
    "G10'": (),
}


def _rule_reads(rule: str, key: str) -> bool:
    return key in RULE_COUNTS.get(rule, ())


# ---- the printed readings ----------------------------------------------------------------------


def _rate(count: tuple[int, int]) -> dict[str, float]:
    x, n = count
    if n == 0:
        return {"count": 0, "total": 0}
    interval = rejection_interval(x, n)
    return {
        "count": x,
        "total": n,
        "rate": interval.estimate,
        "lower": interval.lower,
        "upper": interval.upper,
    }


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    found = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if not found.size:
        return {}
    return {f"q{int(q * 100)}": float(np.quantile(found, q)) for q in (0.1, 0.5, 0.9)}


def _direct_status(rows: Sequence[Mapping[str, Any]], truth: float | None) -> dict[str, float]:
    draws = [d for row in _ok(rows) for d in row["draws"]]
    if not draws:
        return {}
    psi = np.array([d["psi"] for d in draws])
    se = np.array([d["se"] for d in draws])
    found = {
        "draws": float(psi.size),
        "mean": float(psi.mean()),
        "se_ratio": float(np.mean(se) / np.std(psi, ddof=1)),
    }
    if truth is not None:
        found["bias"] = float(psi.mean() - truth)
        found["coverage"] = float(np.mean(np.abs(psi - truth) <= 1.959964 * se))
    return found


def _movement(detail: Sequence[str], share: str) -> dict[str, float]:
    line = next(
        (
            d
            for d in detail
            if d.startswith(f"RMS change of out-of-fold predictions at f = {share}")
        ),
        "",
    )
    body = line.split(":", 1)[1] if ":" in line else ""
    found = {}
    for part in body.rstrip(".").split(", "):
        match = re.match(r"\s*(.+) ([0-9.eE+-]+)$", part)
        if match:
            found[match.group(1)] = float(match.group(2))
    return found


def printed(
    rows: Mapping[tuple[str, str], list[dict[str, Any]]],
    ipsi: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Every "Printed:" reading of plan 5.3, by its properties column (:data:`PRINTED`)."""
    c = counts(rows)
    history = {p: _ok(rows.get(("history", p), [])) for p in ("P-ok", "P-gSL", "P-gdrop")}
    oracle = _ok(rows.get(("history_oracle", ORACLE), []))

    def direct(name: str, n: int = N) -> list[dict[str, Any]]:
        return rows.get(("direct", f"{name}@{n}"), [])

    def truth(name: str) -> float | None:
        spec = laws.PIPELINES[name]
        if spec.method == "ipsi":
            return None if ipsi is None else float(ipsi["contrast"])
        return laws.lc_truth(name)

    out: dict[str, Any] = {
        "c1_ok_count": _rate(c["history P-ok"]),
        "c1_oracle_family": {
            **_rate(c["oracle history family"]),
            "exact": rules.family_rate(6, int(oracle[0]["draws"])) if oracle else None,
        },
        "c1_gdrop_slope_flag_rate": _rate(
            (
                sum(r["calibration"]["mechanism_flagged"] for r in history["P-gdrop"]),
                len(history["P-gdrop"]),
            )
        ),
        "c1_gsl_mechanism_slope_rate": _rate(
            (
                sum(r["calibration"]["mechanism_flagged"] for r in history["P-gSL"]),
                len(history["P-gSL"]),
            )
        ),
        "c1_ratio_quantiles": {
            **{
                p: {
                    node: _quantiles([r["history"]["ratio"].get(node, np.nan) for r in rs])
                    for node in (rs[0]["history"]["ratio"] if rs else {})
                }
                for p, rs in history.items()
            },
            ORACLE: {
                node: _quantiles([r["ratio"][node] for r in oracle])
                for node in (oracle[0]["ratio"] if oracle else {})
            },
        },
        "c1_ipsi_bias": {
            name: _direct_status(direct(name), truth(name))
            for name in ("P-ok-IPSI", "P-gdrop-IPSI")
        },
        "c1_pit_alternative_rates": {
            p: _rate(
                (
                    sum(
                        min(r["pit_alternative"].values(), default=1.0)
                        * max(len(r["pit_alternative"]), 1)
                        <= rules.LEVEL
                        for r in rs
                    ),
                    len(rs),
                )
            )
            for p, rs in history.items()
        },
    }
    slope_rows = {
        p: _ok(rows.get(("slope", p), []))
        for p in ("P-ok-SL", "P-ok-SDR", "P-ok-SDR-SL", "P-overfit", "P-overfit-last")
    }

    def per_node(rs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        names = rs[0]["calibration"]["slopes"] if rs else {}
        return {
            name: {
                "mean_slope": float(np.mean([r["calibration"]["slopes"][name] for r in rs])),
                "slope_sd": float(np.std([r["calibration"]["slopes"][name] for r in rs], ddof=1))
                if len(rs) > 1
                else float("nan"),
                "mean_se": float(np.mean([r["calibration"]["ses"][name] for r in rs])),
            }
            for name in names
            if name.startswith("regression")
        }

    out.update(
        {
            "c2_ok_count": _rate(c["slope P-ok"]),
            "c2_sdr_sl_count": _rate(c["slope P-ok-SDR-SL"]),
            "c2_overfit_last_slopes": per_node(slope_rows["P-overfit-last"]),
            "c2_ok_sl_slopes": per_node(slope_rows["P-ok-SL"]),
            "c2_se_against_spread": {
                **{p: per_node(rs) for p, rs in slope_rows.items()},
                **{p: per_node(rs) for p, rs in history.items()},
            },
        }
    )
    density = {p: _ok(rows.get(("density", p), [])) for p in ("P-dok", "P-ddrop")}
    balance = {p: _ok(rows.get(("balance", p), [])) for p in ("P-rok", "P-rdrop")}
    tails: dict[str, list[float]] = {}
    for p, rs in [*balance.items(), ("P-dok", density["P-dok"])]:
        for r in rs:
            values = r.get("values") if p != "P-dok" else r.get("balance_values")
            for key, value in (values or {}).items():
                if "tail_index" in key:
                    tails.setdefault(f"{p} {key}", []).append(value)
    out.update(
        {
            "c3_valid_rates": {
                "P-dok density": _rate(c["density P-dok"]),
                "P-rok balance": _rate(c["balance P-rok"]),
                "P-dok balance": _rate(
                    (sum(r["balance_flagged"] for r in density["P-dok"]), len(density["P-dok"]))
                ),
            },
            "c3_hill_rates": {key: float(np.mean(np.asarray(v) < 2.5)) for key, v in tails.items()},
            "c3_local_tests": {
                p: [line for r in rs for line in r.get("detail", []) if "local" in line.lower()][
                    :20
                ]
                for p, rs in density.items()
            },
            "c3_oracle_family": _rate(c["oracle coverage family"]),
        }
    )
    ladder = {p: _ok(rows.get(("ladder", p), [])) for p in ("P-ok-SL", "P-ins", "P-ok-SDR")}
    out.update(
        {
            "c4_rates": {
                p: {
                    "upward": _rate((sum(_upward(r) for r in rs), len(rs))),
                    "downward": _rate(
                        (
                            sum(
                                (r.get("rung") or {}).get("rho", 1.0) < 1.0
                                and (r.get("rung") or {}).get("pvalue", 1.0) < rules.LEVEL
                                for r in rs
                            ),
                            len(rs),
                        )
                    ),
                }
                for p, rs in ladder.items()
            },
            "c4_log_rho": {
                p: _quantiles([math.log(r["rho"]) for r in rs if r["rho"] > 0])
                for p, rs in ladder.items()
            },
            "c4_se_ratio": {
                p: _direct_status(direct(p), truth(p)).get("se_ratio") for p in ("P-ok-SL", "P-ins")
            },
            "c4_sdr": _rate(c["ladder P-ok-SDR"]),
        }
    )
    drift = {p: _ok(rows.get(("drift", p), [])) for p in ("P-ok", "P-slow")}
    out.update(
        {
            "c5_delta": {
                p: {
                    share: _quantiles([r["values"].get(f"delta_{share}", np.nan) for r in rs])
                    for share in ("0.5", "0.25")
                }
                for p, rs in drift.items()
            },
            "c5_beyond_tau": {
                p: float(np.mean([abs(r["values"].get("delta_0.5", 0.0)) > 0.1 for r in rs]))
                if rs
                else None
                for p, rs in drift.items()
            },
            "c5_padding": {
                p: float(sum(r["values"].get("padded_share_fits", 0.0) for r in rs))
                for p, rs in drift.items()
            },
            "c5_movement": {
                p: {
                    share: _movement(rs[0]["detail"], share) if rs else {}
                    for share in ("0.5", "0.25")
                }
                for p, rs in drift.items()
            },
            "c5_slow_direct": {
                str(n): _direct_status(direct("P-slow", n), laws.lc_truth("P-slow"))
                for n in (N, SLOW_N)
            },
            "status": {
                f"{name}@{n}": _direct_status(direct(name, n), truth(name)) for (name, n) in DIRECT
            },
            "witnesses": witnesses.witness_verdicts(
                {name: _ok(rows.get(("witness", name), [])) for name in witnesses.WITNESSES}
            ),
        }
    )
    return out


#: Each "Printed:" item of plan 5.3 and its properties column (m11).
PRINTED: Mapping[str, str] = {
    "C1: the calibration slope's flag rate on P-gdrop": "c1_gdrop_slope_flag_rate",
    "C1: P-gSL's mechanism-slope rates": "c1_gsl_mechanism_slope_rate",
    "C1: per-node S / S* for P-ok, P-gSL and the oracle": "c1_ratio_quantiles",
    "C1: P-gdrop-IPSI's bias against P-ok-IPSI's": "c1_ipsi_bias",
    "C1: the randomized-PIT alternative's rates": "c1_pit_alternative_rates",
    "C1: G3, P-ok's count": "c1_ok_count",
    "C1: the oracle's family count against its exact rate": "c1_oracle_family",
    "C2: P-overfit-last's per-node slopes": "c2_overfit_last_slopes",
    "C2: P-ok-SL's per-node slopes": "c2_ok_sl_slopes",
    "C2: the slope SE against its spread, per pipeline": "c2_se_against_spread",
    "C2: G4, P-ok's count": "c2_ok_count",
    "C2: P-ok-SDR-SL's count beside G4s": "c2_sdr_sl_count",
    "C3: the valid pipelines' flag rates": "c3_valid_rates",
    "C3: the Hill reading's rate on every fitted ratio": "c3_hill_rates",
    "C3: the local tests": "c3_local_tests",
    "C3: the coverage oracle's family count": "c3_oracle_family",
    "C4: rates in both directions": "c4_rates",
    "C4: log rho": "c4_log_rho",
    "C4: the direct-simulation SE ratio": "c4_se_ratio",
    "C4: P-ok-SDR on 100 data sets": "c4_sdr",
    "C5: Delta(1/2) and Delta(1/4)": "c5_delta",
    "C5: the share beyond DRIFT_TAU": "c5_beyond_tau",
    "C5: the padding counts": "c5_padding",
    "C5: the movement entries": "c5_movement",
    "C5: P-slow's direct simulation at both sizes": "c5_slow_direct",
    "Each pipeline's status": "status",
    "Section 4: each unit witness at its declared seed count": "witnesses",
}


def summarize(out: Path, record: PilotRecord | None = PILOT_RECORD) -> dict[str, Any]:
    """The verdicts, the family table and the printed readings of the declared rows."""
    if record is None:
        raise SystemExit("summarize reads the declared rows, which follow the pilot's record")
    rows = load(out, DECLARED)
    ipsi = laws.ipsi_truth(seed_of("ipsi_truth", "truth"))
    probabilities = rules.family_probabilities(
        record.separations, g10=record.g10, g4s_switched=record.g4s_pilot
    )
    return {
        "rules": verdicts(rows, record),
        "family": {"items": probabilities, "product": rules.family_product(probabilities)},
        "printed": printed(rows, ipsi),
        "ipsi_truth": ipsi,
    }


# ---- the pilot ---------------------------------------------------------------------------------


def pilot_verdicts(out: Path) -> dict[str, Any]:
    """The pilot's stop rules and the figures the record takes (plan 5.4)."""
    rows = load(out, PILOT)
    c = counts(rows)
    stops = rules.pilot_stops(
        {
            "P-gdrop": c["history P-gdrop"][0],
            "P-overfit": c["slope P-overfit"][0],
            "P-ddrop": c["density P-ddrop"][0],
            "P-rdrop": c["balance P-rdrop"][0],
            "oracle-history": c["oracle history node"][0],
            "oracle-coverage": c["oracle coverage node"][0],
        }
    )
    separations = {
        "G2": (c["history P-gdrop"], c["history P-gSL"]),
        "G5": (c["slope P-overfit"], c["slope P-ok-SL"]),
        "G7": (c["density P-ddrop"], c["density P-dok"]),
        "G9": (c["balance P-rdrop"], c["balance P-rok"]),
    }
    g10 = rules.jeffreys_pass_probability(c["ladder P-ins"], c["ladder P-ok-SL"])
    first = sum(
        bool(r["calibration"]["regression_flagged"])
        for r in _ok(rows.get(("slope", "P-ok-SDR-SL"), []))
        if int(r["index"]) < rules.PILOT_SETS
    )
    others = rules.family_product(rules.family_probabilities(separations, g10=g10))
    others /= rules.cap_probability(rules.LEVEL)  # G4s's nominal item, replaced if switched
    g4s, g4s_reason = rules.g4s_decision(
        c["slope P-ok-SDR"][0],
        first,
        c["slope P-ok-SDR-SL"][0],
        others,
        c["slope P-ok-SDR-SL"][1],
    )
    record = PilotRecord(
        c3=rules.adaptive_cap(c["history P-gSL"][0], c["history P-gSL"][1]),
        c4=rules.adaptive_cap(c["slope P-ok-SL"][0], c["slope P-ok-SL"][1]),
        g4s_pipeline=g4s,
        g4s_pilot=c["slope P-ok-SDR-SL"] if g4s == "P-ok-SDR-SL" else None,
        g10=g10,
        separations=separations,
    )
    probabilities = rules.family_probabilities(separations, g10=g10, g4s_switched=record.g4s_pilot)
    product = rules.family_product(probabilities)
    if product < 0.95:
        stops.append(f"the family product is {product:.3f} below 0.95 (plan 5.3, the rule)")
    ipsi_truth = laws.ipsi_truth(seed_of("ipsi_truth", "truth"))
    direct = {
        name: _direct_status(
            rows.get(("direct", f"{name}@{N}"), []),
            None if laws.PIPELINES[name].method == "ipsi" else laws.lc_truth(name),
        )
        for name, _ in PILOT_DIRECT
    }
    direct["P-ok-IPSI"]["bias"] = (
        direct["P-ok-IPSI"].get("mean", float("nan")) - ipsi_truth["contrast"]
    )
    return {
        "stops": stops,
        "record": record,
        "g4s": g4s_reason,
        "family": {"items": probabilities, "product": product},
        "counts": c,
        "direct": direct,
        "timing": {
            f"{kind} {pipeline}": float(np.median([r["cpu_seconds"] for r in _ok(rs)]))
            for (kind, pipeline), rs in rows.items()
            if _ok(rs) and "cpu_seconds" in _ok(rs)[0]
        },
    }


# ---- smoke -------------------------------------------------------------------------------------


def smoke(draws: int = 2) -> dict[str, Any]:
    """Each pipeline's seconds per fit, and ``draws`` samples of each cell, from the smoke
    stream; it never touches a declared seed."""
    measured: dict[str, float] = {}
    for name in laws.PIPELINES:
        frame = laws.draw(laws.PIPELINES[name].law, N, seed_of("smoke", "data", name))
        times = []
        for _ in range(2):
            start = time.process_time()
            laws.fit(name, frame, seed_of("smoke", "fit", name))
            times.append(time.process_time() - start)
        measured[name] = min(times)
    samples: dict[str, list[float]] = {}
    for kind, pipeline in sorted(PILOT_COUNTS):
        for index in range(draws):
            seed = seed_of("smoke", "data", kind, pipeline, index)
            tool = seed_of("smoke", "tool", kind, pipeline, index)
            start = time.process_time()
            _dispatch(PILOT, kind, pipeline, index, seed, tool)
            samples.setdefault(f"{kind} {pipeline}", []).append(time.process_time() - start)
    return {
        "fit_seconds": measured,
        "task_seconds": {k: float(np.median(v)) for k, v in samples.items()},
        "budget_declared": budget(DECLARED),
        "budget_measured": budget(DECLARED, measured),
        "pilot_declared": budget(PILOT),
        "pilot_measured": budget(PILOT, measured),
    }


# ---- command line ------------------------------------------------------------------------------


def _parse_shard(text: str) -> tuple[int, int]:
    index, _, count = text.partition("/")
    shard = (int(index), int(count))
    if not 0 <= shard[0] < shard[1]:
        raise argparse.ArgumentTypeError(f"--shard must be K/N with 0 <= K < N; got {text!r}")
    return shard


def main(argv: Sequence[str] | None = None) -> None:
    """``run --stage S --out DIR --jobs N [--shard K/N]``, ``combine --out DIR SHARD...``,
    ``pilot-verdicts --out DIR``, ``summarize --out DIR``, ``plan --stage S [--shards N]`` or
    ``smoke [--draws R]``."""
    parser = argparse.ArgumentParser(prog="learner_assessment_longitudinal")
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--stage", choices=STAGES, required=True)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    runner.add_argument("--shard", type=_parse_shard, default=(0, 1))
    joiner = commands.add_parser("combine")
    joiner.add_argument("--out", type=Path, required=True)
    joiner.add_argument("shards", type=Path, nargs="+")
    for name in ("pilot-verdicts", "summarize"):
        commands.add_parser(name).add_argument("--out", type=Path, required=True)
    planner = commands.add_parser("plan")
    planner.add_argument("--stage", choices=STAGES, default=DECLARED)
    planner.add_argument("--shards", type=int, default=4)
    commands.add_parser("smoke").add_argument("--draws", type=int, default=2)
    arguments = parser.parse_args(argv)
    _pin_threads()
    if arguments.command == "run":
        command = list(sys.argv if argv is None else argv)
        run(arguments.out, arguments.stage, arguments.jobs, command, arguments.shard)
    elif arguments.command == "combine":
        combine(arguments.out, arguments.shards)
    elif arguments.command in ("pilot-verdicts", "summarize"):
        reader = pilot_verdicts if arguments.command == "pilot-verdicts" else summarize
        print(json.dumps(reader(arguments.out), indent=1, default=str))
    elif arguments.command == "plan":
        for index, part in enumerate(shard_plan(arguments.stage, arguments.shards)):
            hours = sum(task_seconds(task) for task in part) / 3600.0
            print(f"shard {index}/{arguments.shards}: {hours:.1f} CPU-h at the declared seconds")
    else:
        print(json.dumps(smoke(arguments.draws), indent=1, default=str))


if __name__ == "__main__":
    main()
