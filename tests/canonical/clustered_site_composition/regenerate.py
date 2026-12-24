"""Regenerate the ``clustered-site-composition`` evidence under the declared run form.

A declared run passes ``--output`` (an empty scratch directory outside the repository) and
optionally ``--jobs`` and ``--fresh``, and nothing else (:mod:`tests.canonical.declared_run`).
The record has no comparator, so the run starts no container. The law, the designs, the arms,
the gated rule and the declared reading of a red cell are those of
:mod:`tests.studies.clustered_site_composition` and
:mod:`tests.studies.clustered_site_composition_properties`, fixed before any run and checked by
``tests/unit/test_clustered_site_composition_design.py``.

**State: declared, not run.**

A smoke passes ``--property-smoke N --output <scratch>``. It draws ``N`` replicates of every
design on the ``smoke`` stream, which a declared run never draws, and runs the shared driver's
property step on them with one injected failure (:mod:`tests.canonical.property_smoke`). It
writes ``timings.csv``, the seconds per fit of each design.

``pilot-readings.csv`` holds the readings of the exploratory pilots that sized the study. They
drew from their own generators, on none of this study's seeds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from tests.canonical import property_smoke
from tests.canonical.declared_run import outside, run
from tests.studies import clustered_site_composition, clustered_site_composition_properties


def smoke(replicates: int, output: Path) -> pd.DataFrame:
    """Run the property step on ``replicates`` smoke draws of every design."""
    study, properties = clustered_site_composition, clustered_site_composition_properties
    original = properties.generate_property_artifacts
    first = properties.keys(replicates, stream=properties.SMOKE_STREAM)[0]
    with property_smoke.instrumented(
        properties, "_cell_rows", group_of=lambda key: key[0][1].cell("ate"), fail=(first,)
    ) as timings:

        def generate(*, n_jobs: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
            del n_jobs
            return original(n_jobs=1, budget=replicates, stream=properties.SMOKE_STREAM)

        properties.generate_property_artifacts = generate
        try:
            summary, failure_files = property_smoke.run(
                properties, study.STUDY, generate=properties.generate_property_rows, output=output
            )
        finally:
            properties.generate_property_artifacts = original
    frame = property_smoke.timing_frame(timings, [design.cell("ate") for design in study.DESIGNS])
    frame.to_csv(output / "timings.csv", index=False)
    print(f"failure files: {failure_files}", flush=True)
    print(frame.to_string(index=False), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--property-smoke", type=int, default=None)
    known, rest = parser.parse_known_args(sys.argv[1:])
    if known.property_smoke is None:
        run(
            clustered_site_composition,
            clustered_site_composition_properties,
            here=Path(__file__).resolve().parent,
        )
    else:
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument("--output", type=Path, required=True)
        arguments = options.parse_args(rest)
        smoke(known.property_smoke, outside(arguments.output, "smoke"))
