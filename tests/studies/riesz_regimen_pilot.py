"""The sizing pilot of the ``riesz-regimen`` draft (R1 plan 5.1, 5.4).

A pilot, not a result. :data:`PILOT_DRAWS` draws of law RL per rung on the stream
``riesz-regimen-pilot`` (``stream_seed(STUDY, "riesz-regimen-pilot", n, r)``, fit seed under
``"riesz-regimen-pilot-fit"``), disjoint from every declared stream and never pooled into it.
Each draw fits every ladder arm with one fit seed, so the arms share the outer folds:

- at n = 1,000, 2,000 and 4,000, A-both, D-both and A-Qwrong on every estimand, for the bias
  cells' pass probabilities and the paired direct-over-analytic SE ratio, and D-Qwrong, whose
  bias shows why it is not a bias positive;
- at n = 2,000, C-invalid, A-both's contrast read with the plug-in-only SE;
- at n = 4,000, the both-wrong control C-bothwrong.

Draws :data:`PILOT_DRAWS` to ``PILOT_DRAWS + EXTENSION_DRAWS - 1`` at n = 2,000 are the
coverage extension: they fit A-both and D-both only (and C-invalid), and confirm the
calibration rows' coverage on draws the sizing never read.

Each unit (one rung and draw) appends one JSON line: every arm's estimate, reported SE and
coverage per estimand, its mutation readings (:func:`tests.studies.riesz_regimen.mutation_readings`),
C-invalid's reading, each direct fit's ``c1`` per regimen, node and fold, whether every solve
met its tolerance, and the CPU seconds of each fit. A stopped run resumes. :func:`summarize`
writes :data:`DRAWS_CSV` (one row per unit, arm and estimand, with the oracle term ``L``
regenerated from the draw's seed) and :data:`SELECTIONS_CSV` (the ``c1`` counts over the grid),
which ``test_riesz_regimen_design`` reads to size R::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.riesz_regimen_pilot --raw <scratch dir> --jobs <cores> \\
        [--first R --last R] [--rungs N ...] [--summarize | --count]

``--first 1200 --last 3199 --rungs 2000`` runs the extension. Cost: see ``SECONDS`` in the
design test; about 2.8 CPU-h for the ladder and 0.7 for the extension.
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.studies import _riesz_regimen_law as law
from tests.studies import riesz_regimen as study
from tests.studies import riesz_study_tools as tools
from tests.studies.evidence.seeds import stream_seed

STREAM: Final = "riesz-regimen-pilot"
FIT_STREAM: Final = "riesz-regimen-pilot-fit"
PILOT_DRAWS: Final = 1_200
EXTENSION_DRAWS: Final = 2_000
RUNGS: Final[tuple[int, ...]] = study.LADDER
#: The arms every ladder unit fits: the study's ladder arms and the pilot-only D-Qwrong.
PILOT_ARMS: Final[tuple[str, ...]] = (*study.LADDER_ARMS, *study.PILOT_ONLY_ARMS)
INVALID: Final = "C-invalid"
DRAWS_CSV: Final = Path(__file__).with_name("riesz_regimen_pilot_draws.csv.gz")
SELECTIONS_CSV: Final = Path(__file__).with_name("riesz_regimen_pilot_selections.csv")


def unit_key(unit: tuple[int, int]) -> str:
    """A unit's key: ``<n>:<replicate>``."""
    return f"{unit[0]}:{unit[1]}"


def draw(n: int, replicate: int) -> pd.DataFrame:
    """Pilot draw ``replicate`` at ``n``, regenerated from its seed."""
    return law.draw(n, stream_seed(study.STUDY, STREAM, n, replicate))


def arms(n: int, replicate: int) -> tuple[str, ...]:
    """The arms unit ``(n, replicate)`` fits."""
    if replicate >= PILOT_DRAWS:
        return study.CORRECT_ARMS
    if n == study.CONTROL_N:
        return (*PILOT_ARMS, study.CONTROL_ARM)
    return PILOT_ARMS


def one(unit: tuple[int, int]) -> dict[str, Any]:
    """Fit one pilot unit and return its readings."""
    n, replicate = unit
    frame = draw(n, replicate)
    seed = stream_seed(study.STUDY, FIT_STREAM, n, replicate)
    cells: dict[str, Any] = {}
    for name in arms(n, replicate):
        result, seconds = tools.timed(partial(study.fit_arm, study.ARMS[name], frame, seed))
        cells[name] = {
            "readings": {e: study.reading(result, e) for e in study.ESTIMANDS},
            "mutations": {e: study.mutation_readings(result, e) for e in study.ESTIMANDS},
            "c1": study.c1_selections(result),
            "solved": study.solved(result),
            "seconds": seconds,
        }
        if name == "A-both" and n == study.CALIBRATION_N:
            cells[INVALID] = {
                "readings": {
                    study.CONTROL_ESTIMAND: study.plugin_only_row(result, study.CONTROL_ESTIMAND)
                },
                "c1": {},
                "solved": study.solved(result),
                "seconds": 0.0,
            }
    return {"unit": unit_key(unit), "n": n, "replicate": replicate, "cells": cells}


def summarize(raw: Path) -> pd.DataFrame:
    """Write :data:`DRAWS_CSV` and :data:`SELECTIONS_CSV`; return the draws table."""
    records = tools.read_raw(raw)
    rows: list[dict[str, Any]] = []
    counts: Counter[tuple[Any, ...]] = Counter()
    for record in records.values():
        n, replicate = int(record["n"]), int(record["replicate"])
        oracle = study.oracle(draw(n, replicate))
        for arm, entry in record["cells"].items():
            mutations = entry.get("mutations", {})
            for e, reading in entry["readings"].items():
                rows.append(
                    {
                        "n": n,
                        "replicate": replicate,
                        "arm": arm,
                        "estimand": e,
                        **reading,
                        **mutations.get(e, {}),
                        "oracle": oracle[e]["oracle"],
                        "solved": bool(entry["solved"]),
                        "seconds": entry["seconds"],
                    }
                )
            if replicate >= PILOT_DRAWS:
                continue
            for where, values in entry["c1"].items():
                regimen, node = where.split(":")
                for value in values:
                    counts[(n, arm, regimen, node, value)] += 1
    table = pd.DataFrame(rows).sort_values(["n", "arm", "estimand", "replicate"], ignore_index=True)
    table.to_csv(DRAWS_CSV, index=False, float_format="%.10g")
    pd.DataFrame(
        [
            {"n": n, "arm": arm, "regimen": regimen, "node": node, "c1": c1, "count": count}
            for (n, arm, regimen, node, c1), count in sorted(counts.items())
        ]
    ).to_csv(SELECTIONS_CSV, index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=PILOT_DRAWS - 1)
    parser.add_argument("--rungs", type=int, nargs="+", default=list(RUNGS))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--count", action="store_true")
    arguments = parser.parse_args()
    if arguments.count:
        print(len(tools.read_raw(arguments.raw)))
    elif arguments.summarize:
        print(summarize(arguments.raw).groupby(["n", "arm", "estimand"]).size().to_string())
    else:
        units = [
            (n, r) for r in range(arguments.first, arguments.last + 1) for n in arguments.rungs
        ]
        tag = f"pilot_{arguments.first}_{arguments.last}"
        tools.run_units(units, one, unit_key, arguments.raw, arguments.jobs, tag)


if __name__ == "__main__":
    main()
