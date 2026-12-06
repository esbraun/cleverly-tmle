"""Run the X130 Part C study (``learner-assessment-longitudinal``): its pilot, then its declared run.

Both stages run through one property loop
(:func:`tests.studies.learner_assessment_longitudinal_properties.fit`, over
:func:`tests.studies.evidence.replication.fit_properties`), which checkpoints every key, so a
stopped run resumes where it stopped and a split run joins its shards without changing a row.
The design is :mod:`tests.studies.learner_assessment_longitudinal` (X130 plan-C rev C4,
section 5).

**The pilot** (plan 5.4) comes first. It runs the pilot's counts on stream ``pilot`` under the
declared run's guards (a clean pushed tree, every thread variable 1) into a scratch
``--output``, and writes ``pilot-verdicts.json`` there: the stop rules, the figures
``PILOT_RECORD`` takes, the family table, the direct simulations, the measured seconds per key
and the pilot's and the declared run's CPU-hours at those seconds::

    python -m tests.canonical.learner_assessment_longitudinal.regenerate --pilot \
        --output /tmp/longitudinal-pilot --jobs 4

``--shard i/k`` runs shard ``i`` of ``k`` (the ``i``-th contiguous block of every cell's keys)
into its own ``--output``; ``--pilot-merge D1 ... Dk --output DIR`` refuses unless every shard
is complete, ran at one commit under one resume key and the shards hold every key once, then
joins their checkpoints into ``DIR`` and writes the verdicts there. ``--fresh`` discards a
directory's earlier pilot; a directory that holds another pilot or another commit's is refused.
``--scale s`` with ``s < 1`` is the pilot's smoke: that share of every count (at least two keys
per cell) on the ``smoke`` stream, without the guards.

**The declared run** refuses to start while ``PILOT_RECORD`` is empty. Its flags are
``blip-projection``'s (:mod:`tests.canonical.sharded_run`): ``--output``, ``--jobs``,
``--fresh``, ``--shard i/k`` and ``--merge``. The primary phase (P-ok's ``always`` against
``never`` on 1,000 draws, a sanity row) fits in the last shard. The property phase writes the
rows, ``properties.csv`` and ``printed.csv`` (each printed reading of plan 5.3, the rules'
verdicts with their counts, the family table and the IPSI truth).

Budget. About 55 CPU-hours for the declared run and 7.1 for the pilot at the declared seconds
per fit (``budget`` in the study module); the pilot's verdicts restate both at the measured
seconds.

Failure bounds. The primary phase carries the record's ``failure_bound`` of 0.01. The property
phase carries ``FAILURE_BOUND = 0``: its gated rows read binomial counts, interval pairs and an
identity with no candidate value for a lost data set, so any loss there is red.

Smoke. ``--property-smoke s --output DIR`` runs the declared property phase at share ``s`` on
the ``smoke`` stream, with one injected failure, through the shared driver's property step, and
writes the summary, ``printed.csv``, the failure files and each kind's seconds per key into
``DIR``; it also fits two primary draws on the ``smoke_primary`` stream.

Red-cell reading (declared before any run). A red gated rule (G1, G2, G3a and G4a when the
pilot capped them, G4s, G5 to G9, G10 when the pilot gated it, G10') or a control that does not
fail as required (K1 to K6) is a defect suspect until diagnosed. A defect is fixed and the study
re-runs under a fresh declaration. A red with no defect goes to ``reporting`` with an owner, and
the docs state the measured rates. No threshold, count, law, pipeline, learner or seed moves
after a verdict is seen. No rerun buys a pass.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import shutil
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from tests.canonical import property_smoke
from tests.canonical import regenerate as driver
from tests.canonical.declared_run import outside
from tests.canonical.sharded_run import ShardedRun, machine, parse_shard
from tests.diagnostics.rm18_shared import run_log
from tests.parallel import available_cores
from tests.studies import learner_assessment_longitudinal as study
from tests.studies import learner_assessment_longitudinal_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import stream_seed

RUN = ShardedRun(study, properties, Path(__file__).resolve().parent)

#: Primary smoke draws.
PRIMARY_SMOKE_REPLICATES = 2
#: What a pilot writes into its ``--output``.
PILOT_FILE = "pilot.json"
PILOT_CHECKPOINTS = "checkpoints"
PILOT_VERDICTS = "pilot-verdicts.json"
PILOT_ROWS = "pilot-replicates.csv"
PILOT_FAILURES = "pilot-failures.csv"
PILOT_OUTPUTS = (PILOT_FILE, PILOT_CHECKPOINTS, PILOT_VERDICTS, PILOT_ROWS, PILOT_FAILURES)


# ---- the pilot ---------------------------------------------------------------------------------


def pilot_key(scale: float) -> dict[str, Any]:
    """The pilot's resume key: the declared run's (declaration, commit, tree, versions), its
    stage and its scale."""
    return {"stage": "pilot", "scale": repr(scale), **RUN.run_key(study.PRIMARY_REPLICATES)}


def pilot_keys(scale: float, shard: tuple[int, int] | None) -> list[properties.Key]:
    """The pilot's keys, or one shard's: the shard's contiguous block of every cell's keys."""
    keys = properties.pilot_payloads(scale)
    if shard is None:
        return keys
    index, total = shard
    return [key for key in keys if key[2] * total // key[3] == index - 1]


def pilot_checkpoints(scale: float, shard: tuple[int, int] | None) -> list[Path]:
    """Every checkpoint of the pilot or of one shard, under a checkpoint root."""
    return [
        replication.checkpoint_file(
            study.STUDY.implementation,
            properties.PILOT_LABEL,
            properties._cell_of(key),
            properties._replicate_of(key),
        )
        for key in pilot_keys(scale, shard)
    ]


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _fit_pilot(
    keys: Sequence[properties.Key], root: Path, jobs: int
) -> tuple[pd.DataFrame, properties.Samples, pd.DataFrame | None]:
    with (
        replication.checkpoints(root),
        replication.recording(
            study.STUDY.implementation, witness=properties.PROPERTY_WITNESS
        ) as recorded,
    ):
        values = properties.fit(keys, jobs, label=properties.PILOT_LABEL)
    rows, samples = properties.split(keys, values)
    return rows, samples, recorded.failures


def _verdicts(
    output: Path, rows: pd.DataFrame, samples: properties.Samples, failures: pd.DataFrame | None
) -> dict[str, Any]:
    rows.to_csv(output / PILOT_ROWS, index=False)
    if failures is not None:
        failures.to_csv(output / PILOT_FAILURES, index=False)
    found = properties.pilot_verdicts(rows, samples)
    found["lost_keys"] = 0 if failures is None else len(failures)
    _write_json(output / PILOT_VERDICTS, found)
    return found


def _pilot_arguments(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--shard", default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    known, unknown = parser.parse_known_args(list(argv))
    if unknown:
        raise SystemExit(
            "refused: a pilot takes --output, --jobs, --fresh, --shard and --scale only, "
            f"not {unknown}"
        )
    if not 0.0 < known.scale <= 1.0:
        raise SystemExit(f"refused: --scale is a share in (0, 1], not {known.scale}")
    return known


def pilot_run(argv: Sequence[str]) -> None:
    """Fit the pilot, or one shard of it, into ``--output``; write the verdicts when whole."""
    known = _pilot_arguments(argv)
    smoke = known.scale < 1.0
    shard = None if known.shard is None else parse_shard(known.shard)
    output = outside(known.output, "smoke" if smoke else "pilot")
    RUN._guard(smoke)
    key = pilot_key(known.scale)
    label = "whole" if shard is None else f"{shard[0]}/{shard[1]}"
    stamp = output / PILOT_FILE
    if known.fresh and output.exists():
        for name in PILOT_OUTPUTS:
            path = output / name
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
    held = sorted(path.name for path in output.iterdir()) if output.exists() else []
    runs: list[dict[str, Any]] = []
    if held:
        strangers = sorted(set(held) - set(PILOT_OUTPUTS) - {"run.log"})
        if strangers or not stamp.exists():
            raise SystemExit(f"refused: the pilot's --output {output} holds {strangers or held}")
        written = json.loads(stamp.read_text(encoding="utf-8"))
        if written["shard"] != label or written["key"] != driver.digest(key):
            raise SystemExit(
                f"refused: {output} holds pilot shard {written['shard']} at commit "
                f"{written['head']} under another resume key; pass --fresh to discard it"
            )
        runs = list(written["runs"])
    output.mkdir(parents=True, exist_ok=True)
    keys = pilot_keys(known.scale, shard)
    record: dict[str, Any] = {
        "slug": study.STUDY.slug,
        "stage": "pilot",
        "shard": label,
        "index": None if shard is None else shard[0],
        "total": None if shard is None else shard[1],
        "scale": known.scale,
        "head": key["git"]["head"],
        "key": driver.digest(key),
        "run_key": driver.canonical(key),
        "keys": len(keys),
        "machine": machine(),
        "complete": False,
        "runs": runs,
    }
    _write_json(stamp, record)
    started = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    clock = time.perf_counter()
    print(f"pilot {label}: {len(keys)} keys into {output}", flush=True)
    with run_log(output, f"{study.STUDY.slug} pilot {label}", argv=list(sys.argv)):
        rows, samples, failures = _fit_pilot(keys, output / PILOT_CHECKPOINTS, known.jobs)
        if shard is None:
            found = _verdicts(output, rows, samples, failures)
            print(json.dumps({k: found[k] for k in ("stops", "g4s", "family")}, default=str))
    runs.append({"started": started, "seconds": round(time.perf_counter() - clock, 1)})
    missing = [
        path
        for path in pilot_checkpoints(known.scale, shard)
        if not (output / PILOT_CHECKPOINTS / path).exists()
    ]
    record.update(complete=not missing, runs=runs, lost_keys=len(missing))
    _write_json(stamp, record)
    print(f"pilot {label} wrote {output}; complete: {not missing}", flush=True)


def pilot_merge_refusals(directories: Sequence[Path], key: dict[str, Any]) -> list[str]:
    """Why the pilot shards in ``directories`` do not make one pilot under ``key``, if not."""
    out = []
    records = []
    for directory in directories:
        stamp = directory / PILOT_FILE
        if not stamp.exists():
            out.append(f"{directory} holds no {PILOT_FILE}; it is not a pilot shard's output")
            continue
        records.append((directory, json.loads(stamp.read_text(encoding="utf-8"))))
    if out:
        return out
    for directory, record in records:
        if record["key"] != driver.digest(key):
            out.append(f"shard {record['shard']} in {directory} ran under another resume key")
        if not record["complete"]:
            out.append(f"shard {record['shard']} in {directory} is incomplete")
        if record["total"] is None:
            out.append(f"{directory} holds a whole pilot, not a shard")
    if out:
        return out
    totals = sorted({int(record["total"]) for _, record in records})
    if len(totals) > 1:
        return [f"the shards split the pilot in different ways: {totals}"]
    indexes = [int(record["index"]) for _, record in records]
    doubled = sorted({index for index in indexes if indexes.count(index) > 1})
    if doubled:
        out.append(f"the shards overlap: shard {doubled} of {totals[0]} is given twice")
    gaps = sorted(set(range(1, totals[0] + 1)) - set(indexes))
    if gaps:
        out.append(f"the shards leave a gap: shard {gaps} of {totals[0]} is missing")
    return out


def pilot_merge(directories: Sequence[Path], argv: Sequence[str]) -> None:
    """Join complete pilot shards into ``--output`` and write the pilot's verdicts there."""
    known = _pilot_arguments(argv)
    smoke = known.scale < 1.0
    output = outside(known.output, "smoke" if smoke else "pilot")
    RUN._guard(smoke)
    key = pilot_key(known.scale)
    reasons = pilot_merge_refusals(directories, key)
    if reasons:
        raise SystemExit("refused: " + "; ".join(reasons))
    if output.exists() and any(output.iterdir()):
        if not known.fresh:
            raise SystemExit(f"refused: the merge's --output {output} is not empty; pass --fresh")
        shutil.rmtree(output)
    root = output / PILOT_CHECKPOINTS
    for directory in directories:
        record = json.loads((directory / PILOT_FILE).read_text(encoding="utf-8"))
        shard = (int(record["index"]), int(record["total"]))
        for path in pilot_checkpoints(known.scale, shard):
            source = directory / PILOT_CHECKPOINTS / path
            if not source.exists():
                raise SystemExit(f"refused: shard {record['shard']} misses the checkpoint {path}")
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    keys = pilot_keys(known.scale, None)
    _write_json(
        output / PILOT_FILE,
        {
            "slug": study.STUDY.slug,
            "stage": "pilot",
            "shard": "merged",
            "shards": [str(path) for path in directories],
            "head": key["git"]["head"],
            "key": driver.digest(key),
            "keys": len(keys),
            "complete": True,
            "runs": [],
        },
    )
    with run_log(output, f"{study.STUDY.slug} pilot merge", argv=list(sys.argv)):
        # Every key has its checkpoint, so the loop fits nothing; it reads the values back.
        rows, samples, failures = _fit_pilot(keys, root, 1)
        found = _verdicts(output, rows, samples, failures)
    print(json.dumps({k: found[k] for k in ("stops", "g4s", "family")}, default=str))


# ---- the declared run's smoke ------------------------------------------------------------------


def smoke_primary(replicates: int) -> pd.DataFrame:
    """The primary rows of ``replicates`` draws on the ``smoke_primary`` stream."""
    rows = []
    for scenario in study.SCENARIOS:
        for replicate in range(replicates):
            seed = stream_seed(study.STUDY, "smoke_primary", scenario, replicate)
            frame, truths = study.draw_from_seed(scenario, study.PRIMARY_N, seed)
            rows += study.cleverly_rows(frame, truths, scenario, replicate, seed)
    return pd.DataFrame(rows).loc[:, list(REPLICATE_COLUMNS)]


@contextlib.contextmanager
def _smoke_hook(scale: float) -> Any:
    original = properties.generate_property_artifacts

    def generate(*, n_jobs: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
        return original(n_jobs=1, scale=scale)

    properties.generate_property_artifacts = generate
    try:
        yield
    finally:
        properties.generate_property_artifacts = original


def smoke(scale: float, output: Path) -> pd.DataFrame:
    """The property smoke and the primary smoke; returns the property summary."""
    keys = properties.payloads(study.DECLARED, scale=scale)
    with (
        property_smoke.instrumented(
            properties, "_fit_key", group_of=lambda args: str(args[0][0]), fail=(keys[0],)
        ) as timings,
        _smoke_hook(scale),
    ):

        def generate(*, n_jobs: int) -> pd.DataFrame:
            raise AssertionError("the study publishes through generate_property_artifacts")

        summary, failure_files = property_smoke.run(
            properties, study.STUDY, generate=generate, output=output
        )
    smoke_primary(PRIMARY_SMOKE_REPLICATES).to_csv(output / "primary-smoke.csv", index=False)
    frame = property_smoke.timing_frame(timings, list(study.KINDS))
    frame.to_csv(output / "timings.csv", index=False)
    print(f"failure files: {failure_files}", flush=True)
    print(frame.to_string(index=False), flush=True)
    return summary


# ---- the command line --------------------------------------------------------------------------


def main(argv: Sequence[str]) -> None:
    """The pilot, its merge, the declared property smoke, or the declared run and its shards."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-merge", nargs="+", type=Path, default=None)
    parser.add_argument("--property-smoke", type=float, default=None)
    known, rest = parser.parse_known_args(list(argv))
    if known.pilot and known.pilot_merge is not None:
        raise SystemExit("refused: a pilot run is a shard or a merge, not both")
    if known.pilot:
        pilot_run(rest)
    elif known.pilot_merge is not None:
        pilot_merge(known.pilot_merge, rest)
    elif known.property_smoke is not None:
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument("--output", type=Path, required=True)
        smoke(known.property_smoke, outside(options.parse_args(rest).output, "smoke"))
    else:
        if not any(argument.startswith("--replicates") for argument in rest):
            study.require_pilot_record()
        RUN.main(rest)


if __name__ == "__main__":
    main(sys.argv[1:])
