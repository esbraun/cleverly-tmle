"""Run the declared supplement of ``learner-assessment-dose`` (X130 Part B, review B3, B1).

The design is :mod:`tests.studies.learner_assessment_dose_supplement`: it replays the 1,000
committed coverage and balance keys on their committed seeds, records the readings the declared
run dropped, and fits Q-ok's coverage cell at ``n = 4,000``. A declared run passes ``--output``
(an empty scratch directory outside the repository) and optionally ``--jobs``, and nothing
else::

    uv run --extra dev python -m tests.canonical.learner_assessment_dose.supplement \
        --output /tmp/lad-supplement --jobs 4

It refuses to start unless the tree is clean, ``HEAD`` equals its upstream, ``cleverly`` is
imported from this tree's ``src`` and every thread variable is 1 (RM18 rule R6, as
:mod:`tests.canonical.declared_run`). Finished keys are kept, one file per key, under
``~/.cache/cleverly/runs/learner-assessment-dose-supplement/<commit>/checkpoints/``; a stopped
run started again with a new empty ``--output`` reuses them and ``run.log`` says how many.

Budget: about 0.4 CPU-hours, from the smoke's seconds per key with ``OMP_NUM_THREADS=1`` on a
cloud container (Intel Xeon at 2.3 GHz): the 1,000 replayed keys at 0.57 to 0.85 s (about 0.2
CPU-hours) and the 200 keys at ``n = 4,000`` at 3.6 s (about 0.2 CPU-hours). That is about 6
minutes of wall time on 4 cores, plus setup.

The run writes into ``--output``: ``readings.parquet`` (every value of every check of every key,
:data:`~tests.studies.learner_assessment_dose_supplement.READING_COLUMNS`), ``rows.parquet`` (the
n = 4,000 cell's rows), ``summary.csv`` (the quoted rates), ``replay.csv`` (each replayed key's
miss count), ``manifest.json`` and ``run.log``. When every replayed row matches the committed
row it copies them into ``tests/canonical/learner_assessment_dose/supplement/``. A replay miss
or a lost key copies nothing: the run writes ``replay-miss.json`` or ``failures.json`` and exits
non-zero, and the study takes a complete rerun. No rerun buys a reading.

Smoke: ``--smoke --output DIR`` replays two committed keys of each replayed pipeline on their
declared seeds and fits two n = 4,000 keys on the ``supplement_smoke`` stream, with no guard,
and prints the replay result and the seconds per key. It never writes into the repository.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from tests.canonical.declared_run import outside, thread_refusals
from tests.diagnostics.rm18_shared import refusals, run_log
from tests.parallel import available_cores
from tests.studies import learner_assessment_dose as study
from tests.studies import learner_assessment_dose_supplement as supplement
from tests.studies.evidence.manifest import provenance, write_rows
from tests.studies.evidence.registry import ROOT

HERE = Path(__file__).resolve().parent
#: Where a declared run's record is copied.
DESTINATION = HERE / "supplement"
SLUG = f"{study.STUDY.slug}-supplement"
MODE = "declared_supplement"
#: The modules whose bytes determine the supplement's results; the manifest hashes each.
MODULES = (
    "tests/studies/learner_assessment_dose_supplement.py",
    "tests/canonical/learner_assessment_dose/supplement.py",
    *study.STUDY.modules,
)
RECORD = (
    "readings.parquet",
    "rows.parquet",
    "summary.csv",
    "replay.csv",
    "manifest.json",
    "run.log",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint_directory(commit: str) -> Path:
    """The run's checkpoint directory, a function of the code commit only."""
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return root / "cleverly" / "runs" / SLUG / commit[:12] / "checkpoints"


def _key_file(directory: Path, key: supplement.Key) -> Path:
    return directory / ("__".join(str(part) for part in key) + ".json")


def _run_key(key: supplement.Key) -> dict[str, Any]:
    try:
        return supplement.fit_key(key)
    except Exception:
        return {"key": list(key), "error": traceback.format_exc()}


def fit_all(
    keys: Sequence[supplement.Key], *, jobs: int, checkpoints: Path | None
) -> tuple[list[dict[str, Any]], int]:
    """Fit every key, reusing and writing per-key checkpoints; returns outcomes and reuse count."""
    outcomes: dict[supplement.Key, dict[str, Any]] = {}
    if checkpoints is not None:
        checkpoints.mkdir(parents=True, exist_ok=True)
        for key in keys:
            path = _key_file(checkpoints, key)
            if path.exists():
                outcomes[key] = json.loads(path.read_text())
    reused = len(outcomes)
    todo = [key for key in keys if key not in outcomes]
    done = reused
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        futures = {pool.submit(_run_key, key): key for key in todo}
        for future in as_completed(futures):
            key = futures[future]
            outcome = future.result()
            outcomes[key] = outcome
            done += 1
            if checkpoints is not None and "error" not in outcome:
                _key_file(checkpoints, key).write_text(json.dumps(outcome))
            if done % 50 == 0 or done == len(keys):
                print(f"keys done: {done} of {len(keys)}", flush=True)
    return [outcomes[key] for key in keys], reused


def evaluate(
    outcomes: Sequence[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[dict[str, Any]]]:
    """The readings, the n = 4,000 rows, the replay table, the misses and the lost keys."""
    committed = supplement.committed_rows()
    readings, rows, replay, misses, lost = [], [], [], [], []
    for outcome in outcomes:
        key = tuple(outcome["key"])
        if "error" in outcome:
            lost.append(outcome)
            continue
        readings += outcome["readings"]
        if key[0] == "replay":
            found = supplement.replay_misses(key, outcome["rows"], committed)
            misses += found
            replay.append(
                {
                    "family": key[1],
                    "pipeline": key[2],
                    "replicate": key[3],
                    "rows": len(outcome["rows"]),
                    "misses": len(found),
                    "seconds": outcome["seconds"],
                }
            )
        else:
            rows += outcome["rows"]
    return (
        pd.DataFrame(readings, columns=list(supplement.READING_COLUMNS)),
        pd.DataFrame(rows),
        pd.DataFrame(replay),
        misses,
        lost,
    )


def _write_tables(
    output: Path, readings: pd.DataFrame, rows: pd.DataFrame, replay: pd.DataFrame
) -> None:
    write_rows(readings, output / "readings.parquet")
    write_rows(rows, output / "rows.parquet")
    supplement.summarize(readings).to_csv(output / "summary.csv", index=False, lineterminator="\n")
    replay.to_csv(output / "replay.csv", index=False, lineterminator="\n")


def smoke(output: Path, jobs: int) -> None:
    """Replay a few committed keys, fit two n = 4,000 keys, and print the seconds per key."""
    keys = supplement.supplement_keys(smoke=True)
    start = time.perf_counter()
    outcomes, _ = fit_all(keys, jobs=jobs, checkpoints=None)
    readings, rows, replay, misses, lost = evaluate(outcomes)
    output.mkdir(parents=True, exist_ok=True)
    _write_tables(output, readings, rows, replay)
    seconds = pd.DataFrame(
        [
            {"kind": o["key"][0], "pipeline": o["key"][2], "seconds": o.get("seconds")}
            for o in outcomes
        ]
    )
    print(seconds.groupby(["kind", "pipeline"])["seconds"].mean().to_string(), flush=True)
    print(f"wall seconds: {time.perf_counter() - start:.1f}", flush=True)
    print(f"replayed keys: {len(replay)}, misses: {len(misses)}, lost keys: {len(lost)}")
    for line in misses:
        print(f"miss: {line}", flush=True)
    for outcome in lost:
        print(f"lost: {outcome['key']}\n{outcome['error']}", flush=True)
    print(supplement.summarize(readings).to_string(index=False), flush=True)
    if misses or lost:
        raise SystemExit(1)


def declared(output: Path, jobs: int) -> None:
    """The declared supplement: the guard, the fits, the replay, the record and the copy."""
    refused = refusals(False) + thread_refusals()
    if refused:
        raise SystemExit("refused:\n  " + "\n  ".join(refused))
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refused: the scratch --output {output} is not empty")
    output.mkdir(parents=True, exist_ok=True)
    record = provenance()
    checkpoints = checkpoint_directory(str(record["cleverly_commit"]))
    print(f"run scratch: {checkpoints.parent}", flush=True)
    keys = supplement.supplement_keys()
    started = datetime.datetime.now(datetime.UTC)
    with run_log(output, f"{SLUG} declared run"):
        wall = time.perf_counter()
        outcomes, reused = fit_all(keys, jobs=jobs, checkpoints=checkpoints)
        print(f"reused {reused} checkpointed keys", flush=True)
        readings, rows, replay, misses, lost = evaluate(outcomes)
        if lost:
            (output / "failures.json").write_text(json.dumps(lost, indent=2) + "\n")
            raise SystemExit(f"{len(lost)} keys lost; nothing is copied (see failures.json)")
        if misses:
            (output / "replay-miss.json").write_text(json.dumps(misses, indent=2) + "\n")
            raise SystemExit(
                f"{len(misses)} replay misses; the run is not the declared one and nothing is "
                "copied (see replay-miss.json)"
            )
        _write_tables(output, readings, rows, replay)
        baseline = study.STUDY.artifacts / "property-replicates.parquet"
        manifest = {
            "mode": MODE,
            "slug": study.STUDY.slug,
            "generated_with": record,
            "started": started.isoformat(),
            "wall_seconds": round(time.perf_counter() - wall, 1),
            "key_cpu_seconds": round(sum(float(o["seconds"]) for o in outcomes), 1),
            "jobs": jobs,
            "reused_checkpoints": reused,
            "baseline": {
                "property-replicates.parquet": _sha(baseline),
                "manifest.json": _sha(study.STUDY.artifacts / "manifest.json"),
            },
            "replayed": {f"{f}/{p}": total for (f, p), total in supplement.REPLAYED.items()},
            "replay_rule": supplement.REPLAY_RULE,
            "replayed_rows": int(replay["rows"].sum()),
            "replay_misses": 0,
            "large_cell": {
                "pipeline": supplement.LARGE_PIPELINE,
                "n": supplement.LARGE_N,
                "data_sets": supplement.LARGE_SETS,
                "stream": supplement.STREAM,
            },
            "module_sha256": {name: _sha(ROOT / name) for name in MODULES},
            "sha256": {
                name: _sha(output / name)
                for name in ("readings.parquet", "rows.parquet", "summary.csv", "replay.csv")
            },
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name in RECORD:
        shutil.copyfile(output / name, DESTINATION / name)
    print(f"copied {len(RECORD)} files from {output} to {DESTINATION}", flush=True)


def main(arguments: Sequence[str]) -> None:
    """Parse the command line and run the declared supplement or its smoke."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--smoke", action="store_true")
    known, unknown = parser.parse_known_args(list(arguments))
    if unknown:
        raise SystemExit(
            f"refused: the supplement takes --output, --jobs and --smoke, not {unknown}"
        )
    if known.smoke:
        smoke(outside(known.output, "smoke"), known.jobs)
    else:
        declared(outside(known.output, "declared"), known.jobs)


if __name__ == "__main__":
    main(sys.argv[1:])
