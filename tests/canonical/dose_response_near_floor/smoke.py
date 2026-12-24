"""A pre-run smoke of the near-floor record's property phase, with a capped budget per arm.

``regenerate.py --replicates 2`` exercises the driver up to the manifest and skips the property
phase, which is this record's evidence.  This script drives the shared driver's own property
phase (:func:`tests.canonical.regenerate._property_artifacts`): the fits, the stamp, the
reconciliation, the corrected summary and the interval table.  It then checks that every
published number is recomputed from the files on disk.  Its draws are the declared run's first
ones, its output is disposable, and nothing is read off its coverage.

Run it from the repository root::

    python -m tests.canonical.dose_response_near_floor.smoke --output <scratch> --jobs 4
"""

from __future__ import annotations

import argparse
import functools
import types
from pathlib import Path

import pandas as pd

from tests.canonical import regenerate as driver
from tests.parallel import available_cores
from tests.studies import dose_response_near_floor as study
from tests.studies import dose_response_near_floor_properties as props
from tests.studies.evidence.manifest import read_rows


def check(out: Path) -> None:
    """Recompute ``properties.csv`` and the interval table from the rows ``out`` holds."""
    rows = read_rows(out / "property-replicates.parquet")
    declared = {(family, cell) for family, cells in study.PROPERTY_CELLS.items() for cell in cells}
    found = set(zip(rows["property"], rows["cell"], strict=True))
    if found != declared:
        raise SystemExit(f"cells {sorted(found ^ declared)} differ from the declaration")
    for name, table in (
        (study.INTERVALS, props.interval_table(rows)),
        ("properties.csv", props.summarize_properties(rows)),
    ):
        published = pd.read_csv(out / name, keep_default_na=True)
        columns = [column for column in table.columns if column in published.columns]
        if name == study.INTERVALS and columns != list(published.columns):
            raise SystemExit(f"{name}: columns differ")
        recomputed = pd.read_csv(_round_trip(table.loc[:, columns]), keep_default_na=True)
        pd.testing.assert_frame_equal(
            recomputed, published.loc[:, columns], check_dtype=False, rtol=1e-9, atol=1e-12
        )


def _round_trip(table: pd.DataFrame):  # type: ignore[no-untyped-def]
    from io import StringIO

    return StringIO(table.to_csv(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--budget", type=int, default=4)
    arguments = parser.parse_args(argv)
    if arguments.budget < 2:
        raise SystemExit("refused: a spread needs at least two replicates per arm")
    out = arguments.output.resolve()
    if out.is_relative_to(study.ROOT.resolve()):
        raise SystemExit("refused: --output must lie outside the repository")
    out.mkdir(parents=True, exist_ok=True)
    shim = types.SimpleNamespace(
        **{name: getattr(props, name) for name in dir(props) if not name.startswith("__")}
    )
    shim.generate_property_artifacts = functools.partial(
        props.generate_property_artifacts, budget=arguments.budget
    )
    names = ("property-replicates.parquet", "properties.csv", study.INTERVALS)
    driver._property_artifacts(
        shim,  # type: ignore[arg-type]
        argparse.Namespace(skip_properties=False, jobs=arguments.jobs),
        study.STUDY.artifacts,
        {name: out / name for name in names},
        study.STUDY,
    )
    check(out)
    print("smoke: every published number is recomputed from the files", flush=True)


if __name__ == "__main__":
    main()
