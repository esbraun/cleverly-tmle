"""The sizing pilots of the ``riesz-point`` draft (R1 plan 5.1, 5.2).

A pilot, not a result. :data:`PILOT_DRAWS` draws of law NA per rung on the stream
``riesz-point-pilot`` (``stream_seed(STUDY, "riesz-point-pilot", n, r)``, fit seed under
``"riesz-point-pilot-fit"``), disjoint from every declared stream and never pooled into it:

- at n = 2,000, the four calibration rows (A-both and D-both, ``ate`` and ``rr``);
- at n = 1,000, 2,000 and 4,000, D-Qwrong and C-additive on the same draws, for the paired
  gate's pass probability and the detection check's power.

Each unit (one rung and draw) appends one JSON line: every cell's estimate, reported SE and
coverage on its inference scale, its raw error, each direct fit's ``c1`` per fold and member,
and the CPU seconds of each fit. :func:`summarize` writes :data:`DRAWS_CSV` (one row per unit,
cell and estimand) and :data:`SELECTIONS_CSV` (the ``c1`` counts over the grid), which
``test_riesz_point_design`` reads to size R, the paired gate and the detection check::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.riesz_point_pilot --raw <scratch dir> --jobs <cores> \\
        [--first R --last R] [--summarize | --count]

Expected cost (one timed unit per rung, 5.7 check): about 2.4 CPU-h for 3 x 1,200 units (plan
5.7: 15.5).
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.studies import _riesz_laws as laws
from tests.studies import riesz_point as study
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence.seeds import stream_seed

STREAM: Final = "riesz-point-pilot"
FIT_STREAM: Final = "riesz-point-pilot-fit"
PILOT_DRAWS: Final = 1_200
RUNGS: Final[tuple[int, ...]] = study.GATED_RUNGS
DRAWS_CSV: Final = Path(__file__).with_name("riesz_point_pilot_draws.csv.gz")
SELECTIONS_CSV: Final = Path(__file__).with_name("riesz_point_pilot_selections.csv")


def arms_at(n: int) -> tuple[str, ...]:
    """The arms a pilot unit at ``n`` fits."""
    paired = ("D-Qwrong", "C-additive")
    return ("A-both", "D-both", *paired) if n == study.CALIBRATION_N else paired


def estimands_of(arm: str) -> tuple[str, ...]:
    """The estimands the pilot reads off ``arm``."""
    if arm in ("A-both", "D-both"):
        return study.CALIBRATION_ESTIMANDS
    return study.SEPARATION_ESTIMANDS


def unit_key(unit: tuple[int, int]) -> str:
    """A unit's key: ``<n>:<replicate>``."""
    return f"{unit[0]}:{unit[1]}"


def one(unit: tuple[int, int]) -> dict[str, Any]:
    """Fit one pilot unit and return its readings."""
    n, replicate = unit
    frame = study.LAW.draw(n, stream_seed(study.STUDY, STREAM, n, replicate))
    seed = stream_seed(study.STUDY, FIT_STREAM, n, replicate)
    cells: dict[str, Any] = {}
    for arm in arms_at(n):
        result, seconds = tools.timed(partial(tools.fit_arm, study.ARMS[arm], frame, seed))
        readings = {}
        for e in estimands_of(arm):
            row = tools.inference_row(
                result.estimates[e], study.TRUTHS[e], laws.ARM_ESTIMANDS[e] == "log"
            )
            row["raw_error"] = float(result.estimates[e].psi) - study.TRUTHS[e]
            readings[e] = row
        c1 = (
            {
                str(m.level): [float(f.c1) for f in m.fits]
                for m in result.stacks[0][0].direct.members
            }
            if study.ARMS[arm].direct
            else {}
        )
        cells[arm] = {"readings": readings, "c1": c1, "seconds": seconds}
    return {"unit": unit_key(unit), "n": n, "replicate": replicate, "cells": cells}


def summarize(raw: Path) -> pd.DataFrame:
    """Write :data:`DRAWS_CSV` and :data:`SELECTIONS_CSV`; return the draws table."""
    records = tools.read_raw(raw)
    rows: list[dict[str, Any]] = []
    counts: Counter[tuple[Any, ...]] = Counter()
    for record in records.values():
        for arm, entry in record["cells"].items():
            for e, reading in entry["readings"].items():
                rows.append(
                    {
                        "n": record["n"],
                        "replicate": record["replicate"],
                        "arm": arm,
                        "estimand": e,
                        **reading,
                        "seconds": entry["seconds"],
                    }
                )
            for member, values in entry["c1"].items():
                for value in values:
                    counts[(record["n"], arm, member, value)] += 1
    table = pd.DataFrame(rows).sort_values(["n", "arm", "estimand", "replicate"], ignore_index=True)
    table.to_csv(DRAWS_CSV, index=False, float_format="%.10g")
    pd.DataFrame(
        [
            {"n": n, "arm": arm, "member": member, "c1": c1, "count": count}
            for (n, arm, member, c1), count in sorted(counts.items())
        ]
    ).to_csv(SELECTIONS_CSV, index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=PILOT_DRAWS - 1)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--count", action="store_true")
    arguments = parser.parse_args()
    if arguments.count:
        print(len(tools.read_raw(arguments.raw)))
    elif arguments.summarize:
        print(summarize(arguments.raw).groupby(["n", "arm", "estimand"]).size().to_string())
    else:
        units = [(n, r) for r in range(arguments.first, arguments.last + 1) for n in RUNGS]
        tag = f"pilot_{arguments.first}_{arguments.last}"
        tools.run_units(units, one, unit_key, arguments.raw, arguments.jobs, tag)


if __name__ == "__main__":
    main()
