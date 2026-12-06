"""The threshold pilot of the ``riesz-weak-overlap`` study (R1 plan 5.5).

A pilot, not a result. :data:`PILOT_DRAWS` draws per rung (moderate, weak, severe; n = 2,000)
on the stream ``riesz-weak-overlap-pilot`` (fit seed under ``"riesz-weak-overlap-pilot-fit"``),
disjoint from every declared stream. Each unit fits both arms and appends one JSON line with
each arm's three study statistics, its ATE estimate, reported SE, coverage and
CPU seconds, and the library's shipped tail flag (``Tails``; plan rev 9, 5.5), which the
response gate reads. The moderate rung is extended to 1,200 draws (:data:`DRAWS`, plan rev 7, 5.5),
which sizes the coverage floor; the thresholds read the first 200 draws of each rung.
:func:`summarize` writes :data:`DRAWS_CSV` (one row per unit and arm, with the oracle term
``L`` regenerated from the draw's seed), from which
:func:`~tests.studies.riesz_weak_overlap.thresholds_from_pilot` fixes the thresholds and the
design test reads the response and coverage gates' pass probabilities::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.riesz_weak_overlap_pilot --raw <scratch dir> --jobs <cores>
    python -m tests.studies.riesz_weak_overlap_pilot --raw <scratch dir> --jobs <cores> \\
        --rungs moderate --first 200 --last 1199   # the moderate extension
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
#: The draws per rung: the moderate rung is extended to 1,200 draws on the same stream (plan
#: rev 7, 5.5), which sizes the coverage floor; the thresholds read the first 200 per rung.
DRAWS: Final[dict[str, int]] = {"moderate": 1_200, "weak": PILOT_DRAWS, "severe": PILOT_DRAWS}
DRAWS_CSV: Final = Path(__file__).with_name("riesz_weak_overlap_pilot_draws.csv")


def unit_key(unit: tuple[str, int]) -> str:
    """``<rung>:<replicate>``."""
    return f"{unit[0]}:{unit[1]}"


def draw(rung: str, replicate: int) -> pd.DataFrame:
    """Pilot draw ``replicate`` of ``rung``, regenerated from its seed."""
    return laws.overlap_law(rung).draw(study.N, stream_seed(study.STUDY, STREAM, rung, replicate))


def one(unit: tuple[str, int]) -> dict[str, Any]:
    """Fit both arms on one pilot draw and return their readings."""
    rung, replicate = unit
    frame = draw(rung, replicate)
    seed = stream_seed(study.STUDY, FIT_STREAM, rung, replicate)
    arms = {}
    for arm in study.ARMS:
        result, seconds = tools.timed(partial(study.fit, arm, frame, seed))
        arms[arm] = {
            **tools.inference_row(
                result.estimates[study.ESTIMAND], study.TRUTHS[rung][study.ESTIMAND], False
            ),
            **tools.overlap_statistics(result),
            **tools.library_tails(result),
            "seconds": seconds,
        }
    return {"unit": unit_key(unit), "rung": rung, "replicate": replicate, "arms": arms}


def summarize(raw: Path) -> pd.DataFrame:
    """Write :data:`DRAWS_CSV` and return it."""
    rows = []
    for record in tools.read_raw(raw).values():
        rung, replicate = record["rung"], int(record["replicate"])
        oracle = tools.arm_oracle(
            laws.overlap_law(rung), draw(rung, replicate), study.TRUTHS[rung]
        )[study.ESTIMAND]
        for arm, reading in record["arms"].items():
            rows.append(
                {"rung": rung, "replicate": replicate, "arm": arm, **reading, "oracle": oracle}
            )
    table = pd.DataFrame(rows).sort_values(["rung", "arm", "replicate"], ignore_index=True)
    table.to_csv(DRAWS_CSV, index=False, float_format="%.10g")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=PILOT_DRAWS - 1)
    parser.add_argument("--rungs", nargs="+", default=list(study.RUNGS))
    parser.add_argument("--summarize", action="store_true")
    arguments = parser.parse_args()
    if arguments.summarize:
        print(summarize(arguments.raw).groupby(["rung", "arm"]).size().to_string())
    else:
        units = [
            (rung, r)
            for r in range(arguments.first, arguments.last + 1)
            for rung in arguments.rungs
            if r < DRAWS[rung]
        ]
        tag = f"pilot_{arguments.first}_{arguments.last}"
        tools.run_units(units, one, unit_key, arguments.raw, arguments.jobs, tag)


if __name__ == "__main__":
    main()
