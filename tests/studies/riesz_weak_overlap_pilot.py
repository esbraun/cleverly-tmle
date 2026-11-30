"""The threshold pilot of the ``riesz-weak-overlap`` draft (R1 plan 5.5).

A pilot, not a result. :data:`PILOT_DRAWS` draws per rung (moderate, weak, severe; n = 2,000)
on the stream ``riesz-weak-overlap-pilot`` (fit seed under ``"riesz-weak-overlap-pilot-fit"``),
disjoint from every declared stream. Each unit fits both arms and appends one JSON line with
each arm's three extreme-representer statistics, its ATE estimate, reported SE, coverage and
CPU seconds. :func:`summarize` writes :data:`DRAWS_CSV` (one row per unit and arm), from which
:func:`~tests.studies.riesz_weak_overlap.thresholds_from_pilot` fixes the thresholds and the
design test reads the response gates' pass probabilities::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.riesz_weak_overlap_pilot --raw <scratch dir> --jobs <cores>
    python -m tests.studies.riesz_weak_overlap_pilot --raw <scratch dir> --summarize
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.studies import _riesz_laws as laws
from tests.studies import riesz_study_tools as tools
from tests.studies import riesz_weak_overlap as study
from tests.studies.evidence.seeds import stream_seed

STREAM: Final = "riesz-weak-overlap-pilot"
FIT_STREAM: Final = "riesz-weak-overlap-pilot-fit"
PILOT_DRAWS: Final = 200
DRAWS_CSV: Final = Path(__file__).with_name("riesz_weak_overlap_pilot_draws.csv")


def unit_key(unit: tuple[str, int]) -> str:
    """``<rung>:<replicate>``."""
    return f"{unit[0]}:{unit[1]}"


def one(unit: tuple[str, int]) -> dict[str, Any]:
    """Fit both arms on one pilot draw and return their readings."""
    rung, replicate = unit
    frame = laws.overlap_law(rung).draw(study.N, stream_seed(study.STUDY, STREAM, rung, replicate))
    seed = stream_seed(study.STUDY, FIT_STREAM, rung, replicate)
    arms = {}
    for arm in study.ARMS:
        result, seconds = tools.timed(partial(study.fit, arm, frame, seed))
        arms[arm] = {
            **tools.inference_row(
                result.estimates[study.ESTIMAND], study.TRUTHS[rung][study.ESTIMAND], False
            ),
            **tools.overlap_statistics(result),
            "seconds": seconds,
        }
    return {"unit": unit_key(unit), "rung": rung, "replicate": replicate, "arms": arms}


def summarize(raw: Path) -> pd.DataFrame:
    """Write :data:`DRAWS_CSV` and return it."""
    rows = [
        {"rung": record["rung"], "replicate": record["replicate"], "arm": arm, **reading}
        for record in tools.read_raw(raw).values()
        for arm, reading in record["arms"].items()
    ]
    table = pd.DataFrame(rows).sort_values(["rung", "arm", "replicate"], ignore_index=True)
    table.to_csv(DRAWS_CSV, index=False, float_format="%.10g")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=PILOT_DRAWS - 1)
    parser.add_argument("--summarize", action="store_true")
    arguments = parser.parse_args()
    if arguments.summarize:
        print(summarize(arguments.raw).groupby(["rung", "arm"]).size().to_string())
    else:
        units = [
            (rung, r)
            for r in range(arguments.first, min(arguments.last, PILOT_DRAWS - 1) + 1)
            for rung in study.RUNGS
        ]
        tag = f"pilot_{arguments.first}_{arguments.last}"
        tools.run_units(units, one, unit_key, arguments.raw, arguments.jobs, tag)


if __name__ == "__main__":
    main()
