"""Regenerate the X130 Part B learner-assessment evidence under the declared run form.

The study is declared and not yet registered. A registered study's fast-suite checks read its
committed manifest and rows, so the study is registered in ``tests/studies/evidence/registry.py``
with its evidence page in the commit that adds the run's artifacts, as
``learner-assessment-point`` was; the run itself reads only this module. A declared run passes
``--output`` (an empty scratch directory outside the repository) and optionally ``--jobs`` and
``--fresh``, and nothing else::

    uv run --extra dev python -m tests.canonical.learner_assessment_dose.regenerate \
        --output /tmp/learner-assessment-dose --jobs 4

Budget. About 33 CPU-hours (ladder 22.7, drift 4.6, direct simulation 4.8, the rest 0.7), from
the property smoke's rates on a 4-core cloud container;
``tests/unit/test_learner_assessment_dose_design.py`` recomputes it.

Failure bounds. The primary phase (the sanity row on D1) carries the record's
``failure_bound`` of 0.01, Part A's: a lost primary fit is accounted against it like any
estimator row. The property phase carries ``FAILURE_BOUND = 0``: its gated rows read binomial
counts and interval pairs with no candidate value for a lost data set, so any loss there is red.
:mod:`tests.canonical.declared_run` describes the guard, the run log and the copy into this
directory. The study has no comparator, so the run starts no container. The design is
:mod:`tests.studies.learner_assessment_dose` (X130 plan-B rev B3, section 5).

Smoke. ``python -m tests.canonical.learner_assessment_dose.regenerate --property-smoke 0.01
--output DIR`` runs the property phase on the ``smoke`` seed stream (disjoint from the declared
one) at the given share of every declared count (at least two data sets per pipeline), with one
injected failure, and writes the property summary, the failure files and each family's seconds
per key into ``DIR``. It also fits two primary draws on the ``smoke_primary`` stream.

Red-cell reading (declared before any run).

* A red gated row (G1 to G9, G5') or a control that does not fail as required (C1 to C6) is a
  defect suspect until diagnosed. A defect is fixed and the study re-runs under a fresh
  declaration. A red with no defect goes to ``reporting`` with an owner, and the docs state the
  measured rates.
* The diagnostic rows (the ladder's other rungs, the drift readings, the balance readings of B1's
  fits, Q-ratio-int, the tail-index warning's rate on learned ratios, Q-ok-M's drift and
  overfit-gap readings, the direct simulations) gate nothing; the evidence page prints them.
* No threshold, count, law, pipeline, learner, fold count or seed moves after a verdict is seen.
  No rerun buys a pass.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from tests.canonical import property_smoke
from tests.canonical.declared_run import outside, run
from tests.studies import learner_assessment_dose, learner_assessment_dose_properties
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import stream_seed

#: Primary smoke draws.
PRIMARY_SMOKE_REPLICATES = 2


def smoke_primary(replicates: int) -> pd.DataFrame:
    """The primary rows of ``replicates`` draws on the ``smoke_primary`` stream."""
    study = learner_assessment_dose
    rows = []
    for scenario in study.SCENARIOS:
        for replicate in range(replicates):
            seed = stream_seed(study.STUDY, "smoke_primary", scenario, replicate)
            frame, truths = study.draw_from_seed(scenario, study.PRIMARY_N, seed)
            rows += study.cleverly_rows(frame, truths, scenario, replicate, seed)
    return pd.DataFrame(rows).loc[:, list(REPLICATE_COLUMNS)]


def smoke(scale: float, output: Path) -> pd.DataFrame:
    """The property smoke and the primary smoke; returns the property summary."""
    study, properties = learner_assessment_dose, learner_assessment_dose_properties
    keys = properties.payloads(scale, study.SMOKE)
    order = list(study.PROPERTY_CELLS)
    with property_smoke.instrumented(
        properties, "_fit_key", group_of=lambda args: str(args[0][0]), fail=(keys[0],)
    ) as timings:

        def generate(*, n_jobs: int) -> pd.DataFrame:
            return properties.generate_property_rows(n_jobs=1, scale=scale, stream=study.SMOKE)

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--property-smoke", type=float, default=None)
    known, rest = parser.parse_known_args(sys.argv[1:])
    if known.property_smoke is None:
        run(
            learner_assessment_dose,
            learner_assessment_dose_properties,
            here=Path(__file__).resolve().parent,
        )
    else:
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument("--output", type=Path, required=True)
        arguments = options.parse_args(rest)
        smoke(known.property_smoke, outside(arguments.output, "smoke"))
