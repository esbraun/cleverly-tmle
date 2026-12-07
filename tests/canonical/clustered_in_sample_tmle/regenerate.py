"""Regenerate the ``clustered-in-sample-tmle`` evidence under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container. Laws, the fit, the grid, arms,
margins, seeds and replicate counts are those of :mod:`tests.studies.clustered_in_sample_tmle`
and :mod:`tests.studies.clustered_in_sample_properties`, fixed before any run and recomputed by
``tests/unit/test_clustered_in_sample_design.py``. The properties module states the gated rule,
the reported calibration reading and the declared red-cell readings.

**State: declared, not registered.** The record is not yet in
:func:`tests.studies.evidence.registry.registered`. The registration change adds it, the study
page, its descriptions and the support row, after the declared run's artifacts are committed
here.

A smoke passes ``--property-smoke N --output <scratch>``. It draws ``N`` replicates of every
``(law, J)`` on the ``smoke`` stream and two primary replicates on ``smoke_primary``, none of
which a declared run draws, and runs the shared driver's property step on them
(:mod:`tests.canonical.property_smoke`): the rows, ``summarize_properties``, one injected
recordable failure and its accounting. It writes ``timings.csv`` (seconds per fit for each
``(law, J)``) and ``primary-smoke.csv`` into the output. The shared driver's own smoke form
(``--replicates``) is not used: it draws the declared primary seeds.

A pilot passes ``--pilot --output <scratch>``. It draws
:data:`~tests.studies.clustered_in_sample_properties.PILOT_REPLICATES` replicates of every law
at :data:`~tests.studies.clustered_in_sample_properties.PILOT_COUNTS` on the ``pilot`` stream
and writes ``pilot-summary.csv``, the readings the design test sizes the log ratios and the
cluster-randomized law from. The committed copy sits beside this file.

A rate smoke passes ``--rate-smoke N --jobs J --output <scratch>``. It fits ``N`` replicates
of every ``(law, J)`` on the ``smoke`` stream with ``J`` workers under the driver's checkpoints
and prints keys per minute and the checkpoint-file count, which the run brief's wall estimate
reads.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from tests.canonical import property_smoke
from tests.canonical.declared_run import outside, run
from tests.studies import clustered_in_sample_properties, clustered_in_sample_tmle
from tests.studies.evidence import replication
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import stream_seed

#: Primary smoke draws.
PRIMARY_SMOKE_REPLICATES = 2


def smoke_primary(replicates: int) -> pd.DataFrame:
    """The primary rows of ``replicates`` draws on the ``smoke_primary`` stream."""
    study = clustered_in_sample_tmle
    rows = []
    for scenario in study.STUDY.scenarios:
        for replicate in range(replicates):
            seed = stream_seed(study.STUDY, "smoke_primary", scenario, replicate)
            frame, truth = study.draw_from_seed(scenario, study.PRIMARY_N, seed)
            rows += study.cleverly_rows(frame, truth, scenario, replicate)
    return pd.DataFrame(rows).loc[:, list(REPLICATE_COLUMNS)]


def smoke(replicates: int, output: Path) -> pd.DataFrame:
    """The property smoke and the primary smoke; returns the property summary."""
    study, properties = clustered_in_sample_tmle, clustered_in_sample_properties
    order = [f"{law}/J{clusters}" for law in study.LAWS for clusters in study.CLUSTER_COUNTS]
    first = properties.keys(replicates, stream=properties.SMOKE_STREAM)[0]
    with property_smoke.instrumented(
        properties,
        "_cell_rows",
        group_of=lambda key: f"{key[0][1]}/J{key[0][2]}",
        fail=(first,),
    ) as timings:

        def generate(*, n_jobs: int) -> pd.DataFrame:
            del n_jobs
            return properties.generate_property_rows(
                n_jobs=1, budget=replicates, stream=properties.SMOKE_STREAM
            )

        summary, failure_files = property_smoke.run(
            properties, study.STUDY, generate=generate, output=output
        )
    primary = smoke_primary(PRIMARY_SMOKE_REPLICATES)
    primary.to_csv(output / "primary-smoke.csv", index=False)
    frame = property_smoke.timing_frame(timings, order)
    frame.to_csv(output / "timings.csv", index=False)
    print(f"failure files: {failure_files}", flush=True)
    print(frame.to_string(index=False), flush=True)
    return summary


def pilot(output: Path, n_jobs: int) -> None:
    """Write the pilot readings."""
    summary = clustered_in_sample_properties.pilot_summary(n_jobs=n_jobs)
    summary.to_csv(output / "pilot-summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


def rate_smoke(replicates: int, output: Path, n_jobs: int) -> None:
    """Time ``replicates`` keys of every ``(law, J)`` with checkpoints, and print the rate."""
    properties = clustered_in_sample_properties
    keys = len(properties.keys(replicates, stream=properties.SMOKE_STREAM))
    root = output / "checkpoints"
    started = time.perf_counter()
    with replication.checkpoints(root):
        properties.generate_property_rows(
            n_jobs=n_jobs, budget=replicates, stream=properties.SMOKE_STREAM
        )
    seconds = time.perf_counter() - started
    files = sum(1 for path in root.rglob("*") if path.is_file())
    print(
        f"keys {keys} jobs {n_jobs} seconds {seconds:.1f} "
        f"keys/min {60 * keys / seconds:.0f} checkpoint files {files}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--property-smoke", type=int, default=None)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--rate-smoke", type=int, default=None)
    known, rest = parser.parse_known_args(sys.argv[1:])
    if known.pilot or known.rate_smoke is not None:
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument("--output", type=Path, required=True)
        options.add_argument("--jobs", type=int, default=1)
        arguments = options.parse_args(rest)
        if known.pilot:
            pilot(outside(arguments.output, "pilot"), arguments.jobs)
        else:
            rate_smoke(known.rate_smoke, outside(arguments.output, "smoke"), arguments.jobs)
    elif known.property_smoke is None:
        run(
            clustered_in_sample_tmle,
            clustered_in_sample_properties,
            here=Path(__file__).resolve().parent,
        )
    else:
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument("--output", type=Path, required=True)
        arguments = options.parse_args(rest)
        smoke(known.property_smoke, outside(arguments.output, "smoke"))
