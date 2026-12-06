"""Run the X130 Part D study (``learner-assessment-families``): its screen, its pilot, then its
declared run.

Every stage runs through one property loop
(:func:`tests.studies.learner_assessment_families_properties.fit`, over
:func:`tests.studies.evidence.replication.fit_properties`), which checkpoints every key, so a
stopped run resumes where it stopped and a split run joins its shards without changing a row.
The design is :mod:`tests.studies.learner_assessment_families` (X130 plan-D rev D3, section 5).

**The screen** (plan 5.4, "C-S3 screen") comes first: each P-se-CS candidate's direct simulation
at ``R = 200`` on stream ``screen``. It writes ``screen-verdicts.json``, whose ``record`` fills
``SCREEN_RECORD`` (the candidate with the smallest SE ratio below 0.90, or none)::

    python -m tests.canonical.learner_assessment_families.regenerate --screen \
        --output /tmp/families-screen --jobs 4

**The pilot** (plan 5.4) follows, and refuses to start while ``SCREEN_RECORD`` is empty. It runs
the pilot's counts with the screened candidate on stream ``pilot`` under the declared run's
guards (a clean pushed tree, every thread variable 1) into a scratch ``--output``, and writes
``pilot-verdicts.json`` there: the stop rules, the figures ``PILOT_RECORD`` takes, the family
table, the direct simulations with their nuisance errors and M2's labels, the pseudo-regression
slopes' SE against their spread, the measured seconds per key and the pilot's and the declared
run's CPU-hours at those seconds::

    python -m tests.canonical.learner_assessment_families.regenerate --pilot \
        --output /tmp/families-pilot --jobs 4

For either stage, ``--shard i/k`` runs shard ``i`` of ``k`` (the ``i``-th contiguous block of
every cell's keys) into its own ``--output``; ``--screen-merge`` or ``--pilot-merge D1 ... Dk
--output DIR`` refuses unless every shard is complete, ran at one commit under one resume key
and the shards hold every key once, then joins their checkpoints into ``DIR`` and writes the
verdicts there. ``--fresh`` discards a directory's earlier stage; a directory that holds another
stage or another commit's is refused. ``--scale s`` with ``s < 1`` is the stage's smoke: that
share of every count (at least two keys per cell) on the ``smoke`` stream, without the guards.

**The declared run** refuses to start while ``PILOT_RECORD`` is empty. Its flags are
``blip-projection``'s (:mod:`tests.canonical.sharded_run`): ``--output``, ``--jobs``,
``--fresh``, ``--shard i/k`` and ``--merge``. The primary phase (P-ok-M's ``ide`` on 1,000
draws, which is P-ok-M's direct simulation) fits in the last shard. The property phase writes the
rows, ``properties.csv`` and ``printed.csv`` (each printed reading of plan 5.3, the rules'
verdicts with their counts, G9's entry and the family table).

Budget (``budget`` in the study module, at the declared seconds per fit). The declared run is
about 70 CPU-hours without the screened candidate and about 104 with a candidate at 5 s per fit
(plan 5.5: about 105, plus or minus half); the pilot about 13 without and 19.6 with the
candidate, and the screen about 0.8 (plan: about 20.5 for both). The pilot's verdicts restate
these at the measured seconds.

Failure bounds. The primary phase carries the record's ``failure_bound`` of 0.01. The property
phase carries ``FAILURE_BOUND = 0``: its gated rows read binomial counts, interval pairs and an
identity with no candidate value for a lost data set, so any loss there is red.

Smoke. ``--property-smoke s --output DIR`` runs the declared property phase at share ``s`` on
the ``smoke`` stream, with one injected failure, through the shared driver's property step, and
writes the summary, ``printed.csv``, the failure files and each cell's seconds per key into
``DIR``; it also fits two primary draws on the ``smoke_primary`` stream.

Red-cell reading (declared before any run). A red gated rule (G1, G2, G3a when the pilot capped
it, G4 when the pilot gated it, G4', G5, G6, G7a when capped, G8, G9 when the pilot gated it
and its entry confirmed the candidate, G9', G10, G11a when capped) or a control that does not
fail as required (K1 to K4, K6, and K5 or K5' by the pilot's response) is a defect suspect until
diagnosed. A defect is fixed and the study re-runs under a fresh declaration. A red with no
defect goes to ``reporting`` with an owner, and the docs state the measured rates. No threshold,
count, law, pipeline, learner or seed moves after a verdict is seen. No rerun buys a pass.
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
from tests.studies import learner_assessment_families as study
from tests.studies import learner_assessment_families_properties as properties
from tests.studies.evidence import replication
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import stream_seed

RUN = ShardedRun(study, properties, Path(__file__).resolve().parent)

#: Primary smoke draws.
PRIMARY_SMOKE_REPLICATES = 2
#: What the screen's or the pilot's ``--output`` holds, by stage.
CHECKPOINTS = "checkpoints"


def stage_files(stage: str) -> dict[str, str]:
    """The files one stage writes into its ``--output``."""
    return {
        "stamp": f"{stage}.json",
        "verdicts": f"{stage}-verdicts.json",
        "rows": f"{stage}-replicates.csv",
        "failures": f"{stage}-failures.csv",
    }


def stage_outputs(stage: str) -> tuple[str, ...]:
    """Every name one stage may hold in its ``--output``."""
    return (*stage_files(stage).values(), CHECKPOINTS)


# ---- the screen and the pilot ------------------------------------------------------------------


def stage_key(stage: str, scale: float) -> dict[str, Any]:
    """A stage's resume key: the declared run's (declaration, commit, tree, versions), its stage,
    its scale and, for the pilot, the screened candidate."""
    key = {"stage": stage, "scale": repr(scale), **RUN.run_key(study.PRIMARY_REPLICATES)}
    if stage == study.PILOT:
        key["candidate"] = study.chosen_candidate()
    return key


def stage_keys(stage: str, scale: float, shard: tuple[int, int] | None) -> list[properties.Key]:
    """A stage's keys, or one shard's: the shard's contiguous block of every cell's keys."""
    keys = properties.stage_payloads(stage, scale)
    if shard is None:
        return keys
    index, total = shard
    return [key for key in keys if key[2] * total // key[3] == index - 1]


def stage_checkpoints(stage: str, scale: float, shard: tuple[int, int] | None) -> list[Path]:
    """Every checkpoint of a stage or of one shard, under a checkpoint root."""
    return [
        replication.checkpoint_file(
            study.STUDY.implementation,
            properties.STAGE_LABELS[stage],
            properties._cell_of(key),
            properties._replicate_of(key),
        )
        for key in stage_keys(stage, scale, shard)
    ]


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _fit_stage(
    stage: str, keys: Sequence[properties.Key], root: Path, jobs: int
) -> tuple[pd.DataFrame, properties.Samples, pd.DataFrame | None]:
    with (
        replication.checkpoints(root),
        replication.recording(
            study.STUDY.implementation, witness=properties.PROPERTY_WITNESS
        ) as recorded,
    ):
        values = properties.fit(keys, jobs, label=properties.STAGE_LABELS[stage])
    rows, samples = properties.split(keys, values)
    return rows, samples, recorded.failures


def _verdicts(
    stage: str,
    output: Path,
    rows: pd.DataFrame,
    samples: properties.Samples,
    failures: pd.DataFrame | None,
) -> dict[str, Any]:
    files = stage_files(stage)
    rows.to_csv(output / files["rows"], index=False)
    if failures is not None:
        failures.to_csv(output / files["failures"], index=False)
    if stage == study.SCREEN:
        found = properties.screen_verdicts(rows, samples)
    else:
        found = properties.pilot_verdicts(rows, samples)
    found["lost_keys"] = 0 if failures is None else len(failures)
    _write_json(output / files["verdicts"], found)
    return found


def _summary(stage: str, found: dict[str, Any]) -> str:
    keys = ("record",) if stage == study.SCREEN else ("stops", "record", "family")
    return json.dumps({k: found[k] for k in keys}, default=str)


def _stage_arguments(stage: str, argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--shard", default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    known, unknown = parser.parse_known_args(list(argv))
    if unknown:
        raise SystemExit(
            f"refused: a {stage} takes --output, --jobs, --fresh, --shard and --scale only, "
            f"not {unknown}"
        )
    if not 0.0 < known.scale <= 1.0:
        raise SystemExit(f"refused: --scale is a share in (0, 1], not {known.scale}")
    if stage == study.PILOT and known.scale >= 1.0:
        study.require_screen_record()
    return known


def stage_run(stage: str, argv: Sequence[str]) -> None:
    """Fit the screen or the pilot, or one shard of it, into ``--output``; write the verdicts
    when whole."""
    known = _stage_arguments(stage, argv)
    smoke = known.scale < 1.0
    shard = None if known.shard is None else parse_shard(known.shard)
    output = outside(known.output, "smoke" if smoke else stage)
    RUN._guard(smoke)
    key = stage_key(stage, known.scale)
    label = "whole" if shard is None else f"{shard[0]}/{shard[1]}"
    files = stage_files(stage)
    stamp = output / files["stamp"]
    if known.fresh and output.exists():
        for name in stage_outputs(stage):
            path = output / name
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
    held = sorted(path.name for path in output.iterdir()) if output.exists() else []
    runs: list[dict[str, Any]] = []
    if held:
        strangers = sorted(set(held) - set(stage_outputs(stage)) - {"run.log"})
        if strangers or not stamp.exists():
            raise SystemExit(f"refused: the {stage}'s --output {output} holds {strangers or held}")
        written = json.loads(stamp.read_text(encoding="utf-8"))
        if written["shard"] != label or written["key"] != driver.digest(key):
            raise SystemExit(
                f"refused: {output} holds {stage} shard {written['shard']} at commit "
                f"{written['head']} under another resume key; pass --fresh to discard it"
            )
        runs = list(written["runs"])
    output.mkdir(parents=True, exist_ok=True)
    keys = stage_keys(stage, known.scale, shard)
    record: dict[str, Any] = {
        "slug": study.STUDY.slug,
        "stage": stage,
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
    print(f"{stage} {label}: {len(keys)} keys into {output}", flush=True)
    with run_log(output, f"{study.STUDY.slug} {stage} {label}", argv=list(sys.argv)):
        rows, samples, failures = _fit_stage(stage, keys, output / CHECKPOINTS, known.jobs)
        if shard is None:
            print(_summary(stage, _verdicts(stage, output, rows, samples, failures)), flush=True)
    runs.append({"started": started, "seconds": round(time.perf_counter() - clock, 1)})
    missing = [
        path
        for path in stage_checkpoints(stage, known.scale, shard)
        if not (output / CHECKPOINTS / path).exists()
    ]
    record.update(complete=not missing, runs=runs, lost_keys=len(missing))
    _write_json(stamp, record)
    print(f"{stage} {label} wrote {output}; complete: {not missing}", flush=True)


def merge_refusals(stage: str, directories: Sequence[Path], key: dict[str, Any]) -> list[str]:
    """Why the shards in ``directories`` do not make one stage under ``key``, if not."""
    out = []
    records = []
    name = stage_files(stage)["stamp"]
    for directory in directories:
        stamp = directory / name
        if not stamp.exists():
            out.append(f"{directory} holds no {name}; it is not a {stage} shard's output")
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
            out.append(f"{directory} holds a whole {stage}, not a shard")
    if out:
        return out
    totals = sorted({int(record["total"]) for _, record in records})
    if len(totals) > 1:
        return [f"the shards split the {stage} in different ways: {totals}"]
    indexes = [int(record["index"]) for _, record in records]
    doubled = sorted({index for index in indexes if indexes.count(index) > 1})
    if doubled:
        out.append(f"the shards overlap: shard {doubled} of {totals[0]} is given twice")
    gaps = sorted(set(range(1, totals[0] + 1)) - set(indexes))
    if gaps:
        out.append(f"the shards leave a gap: shard {gaps} of {totals[0]} is missing")
    return out


def stage_merge(stage: str, directories: Sequence[Path], argv: Sequence[str]) -> None:
    """Join complete shards of a stage into ``--output`` and write its verdicts there."""
    known = _stage_arguments(stage, argv)
    smoke = known.scale < 1.0
    output = outside(known.output, "smoke" if smoke else stage)
    RUN._guard(smoke)
    key = stage_key(stage, known.scale)
    reasons = merge_refusals(stage, directories, key)
    if reasons:
        raise SystemExit("refused: " + "; ".join(reasons))
    if output.exists() and any(output.iterdir()):
        if not known.fresh:
            raise SystemExit(f"refused: the merge's --output {output} is not empty; pass --fresh")
        shutil.rmtree(output)
    files = stage_files(stage)
    root = output / CHECKPOINTS
    for directory in directories:
        record = json.loads((directory / files["stamp"]).read_text(encoding="utf-8"))
        shard = (int(record["index"]), int(record["total"]))
        for path in stage_checkpoints(stage, known.scale, shard):
            source = directory / CHECKPOINTS / path
            if not source.exists():
                raise SystemExit(f"refused: shard {record['shard']} misses the checkpoint {path}")
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    keys = stage_keys(stage, known.scale, None)
    _write_json(
        output / files["stamp"],
        {
            "slug": study.STUDY.slug,
            "stage": stage,
            "shard": "merged",
            "shards": [str(path) for path in directories],
            "head": key["git"]["head"],
            "key": driver.digest(key),
            "keys": len(keys),
            "complete": True,
            "runs": [],
        },
    )
    with run_log(output, f"{study.STUDY.slug} {stage} merge", argv=list(sys.argv)):
        # Every key has its checkpoint, so the loop fits nothing; it reads the values back.
        rows, samples, failures = _fit_stage(stage, keys, root, 1)
        found = _verdicts(stage, output, rows, samples, failures)
    print(_summary(stage, found))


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

    properties.generate_property_artifacts = generate  # type: ignore[assignment]
    try:
        yield
    finally:
        properties.generate_property_artifacts = original


def cell_groups() -> list[str]:
    """Each (kind, pipeline) of the declared run, as the smoke's timing groups."""
    return [f"{kind} {pipeline}" for kind, pipeline in study.counts_of(study.DECLARED)]


def smoke(scale: float, output: Path) -> pd.DataFrame:
    """The property smoke and the primary smoke; returns the property summary."""
    keys = properties.payloads(study.DECLARED, scale=scale)
    with (
        property_smoke.instrumented(
            properties,
            "_fit_key",
            group_of=lambda args: f"{args[0][0]} {args[0][1]}",
            fail=(keys[0],),
        ) as timings,
        _smoke_hook(scale),
    ):

        def generate(*, n_jobs: int) -> pd.DataFrame:
            raise AssertionError("the study publishes through generate_property_artifacts")

        summary, failure_files = property_smoke.run(
            properties, study.STUDY, generate=generate, output=output
        )
    smoke_primary(PRIMARY_SMOKE_REPLICATES).to_csv(output / "primary-smoke.csv", index=False)
    frame = property_smoke.timing_frame(timings, cell_groups())
    frame.to_csv(output / "timings.csv", index=False)
    print(f"failure files: {failure_files}", flush=True)
    print(frame.to_string(index=False), flush=True)
    return summary


# ---- the command line --------------------------------------------------------------------------


def main(argv: Sequence[str]) -> None:
    """The screen, the pilot, their merges, the declared property smoke, or the declared run and
    its shards."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--screen", action="store_true")
    parser.add_argument("--screen-merge", nargs="+", type=Path, default=None)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--pilot-merge", nargs="+", type=Path, default=None)
    parser.add_argument("--property-smoke", type=float, default=None)
    known, rest = parser.parse_known_args(list(argv))
    chosen = [
        flag
        for flag, value in (
            ("--screen", known.screen),
            ("--screen-merge", known.screen_merge is not None),
            ("--pilot", known.pilot),
            ("--pilot-merge", known.pilot_merge is not None),
            ("--property-smoke", known.property_smoke is not None),
        )
        if value
    ]
    if len(chosen) > 1:
        raise SystemExit(f"refused: pass one of {chosen}, not several")
    if known.screen:
        stage_run(study.SCREEN, rest)
    elif known.screen_merge is not None:
        stage_merge(study.SCREEN, known.screen_merge, rest)
    elif known.pilot:
        stage_run(study.PILOT, rest)
    elif known.pilot_merge is not None:
        stage_merge(study.PILOT, known.pilot_merge, rest)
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
