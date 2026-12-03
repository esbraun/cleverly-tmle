"""Regenerate the reassignment study's framework evidence under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else. :mod:`tests.canonical.declared_run`
describes the guard (a clean tree whose ``HEAD`` equals its upstream, every thread variable 1),
the run log, the checkpoints a crashed run resumes from, and the copy into this directory. The
study has no comparator, so the run starts no container. The design is
:mod:`tests.studies.learner_assessment_reassignment_record`.

The primary phase fits P-ok2 on L1 at ``n = 1000`` and P-ok3 on L2 at ``n = 4000``, 1,000 draws of
each from the record's own seed stream. The property phase fits nothing: it maps the committed
rows of the declared reassignment run (``run/``, commit ``59462249``) onto the framework's
property rows, and refuses rows that do not hash to the record's ``RUN_ROWS_SHA256``.

Smoke. ``python -m tests.canonical.learner_assessment_reassignment.regenerate --smoke R --output
DIR`` runs the property phase through the shared driver's own property step and fits ``R`` primary
draws of each scenario on the ``smoke_primary`` stream (disjoint from the declared one), timing
each fit, and writes the property summary, ``primary-smoke.csv`` and ``timings.csv`` into ``DIR``.

Red-cell reading (declared before the primary runs). The primary rows gate nothing: a bias or
coverage outside its margin is printed on the evidence page and diagnosed, and moves no verdict of
the reassignment run. A red rule of the property phase would mean the committed run's verdicts
changed, which a regeneration from the same rows cannot do; it is a defect of this mapping. No
count, law, pipeline or seed moves after a verdict is seen.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from tests.canonical import property_smoke
from tests.canonical.declared_run import outside, run
from tests.studies import (
    learner_assessment_reassignment_properties,
    learner_assessment_reassignment_record,
)
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import stream_seed


def smoke_primary(replicates: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``replicates`` primary draws per scenario on the smoke stream, and each fit's seconds."""
    record = learner_assessment_reassignment_record
    rows, timings = [], []
    for scenario in record.SCENARIOS:
        for replicate in range(replicates):
            seed = stream_seed(record.STUDY, record.SMOKE_PRIMARY, scenario, replicate)
            frame, truths = record.draw_from_seed(scenario, record.STUDY.n_of(scenario), seed)
            start = time.process_time()
            rows += record.cleverly_rows(frame, truths, scenario, replicate, seed)
            timings.append({"scenario": scenario, "seconds": time.process_time() - start})
    primary = pd.DataFrame(rows).loc[:, list(REPLICATE_COLUMNS)]
    seconds = (
        pd.DataFrame(timings)
        .groupby("scenario", as_index=False)["seconds"]
        .agg(["count", "mean", "max"])
    )
    return primary, seconds


def smoke(replicates: int, output: Path) -> pd.DataFrame:
    """The property step and the primary smoke; returns the property summary."""
    record = learner_assessment_reassignment_record
    properties = learner_assessment_reassignment_properties
    summary, failure_files = property_smoke.run(
        properties, record.STUDY, generate=properties.generate_property_rows, output=output
    )
    primary, seconds = smoke_primary(replicates)
    primary.to_csv(output / "primary-smoke.csv", index=False)
    seconds.to_csv(output / "timings.csv", index=False)
    print(f"failure files: {failure_files}", flush=True)
    print(seconds.to_string(index=False), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--smoke", type=int, default=None)
    known, rest = parser.parse_known_args(sys.argv[1:])
    if known.smoke is None:
        run(
            learner_assessment_reassignment_record,
            learner_assessment_reassignment_properties,
            here=Path(__file__).resolve().parent,
        )
    else:
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument("--output", type=Path, required=True)
        arguments = options.parse_args(rest)
        smoke(known.smoke, outside(arguments.output, "smoke"))
