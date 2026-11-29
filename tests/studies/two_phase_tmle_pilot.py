"""The sizing pilot of ``two-phase-tmle`` (X7 study S1).

A pilot, not a result. Each draw of a family at n = 4,000 fits all seven arms once and records
each arm's estimate, reported SE, coverage, smallest sampling probability and CPU seconds.
:func:`summarize` writes ``two_phase_tmle_pilot.csv``: per family and arm, the draws, the SE
ratio (mean reported SE over the SD of the estimate; the truth is constant), its bootstrap SD and
the spread constant ``c = SD * sqrt(2 P)`` that implies, the SD of the estimate in efficient
units (``k``, which the noise control's power reads), the coverage, the standardized bias
against the full-data truth (which the booster's bias control reads), the smallest sampling
probability seen and the mean CPU seconds of one arm's fit.
``test_two_phase_tmle_design`` reads the CSV and applies
:func:`~tests.studies.two_phase_tmle_properties.calibration_count` and
:func:`~tests.studies.two_phase_tmle_properties.booster_bias_gated`, whose results are set before
the declared run.

Every draw comes from ``stream_seed(PILOT_RECORD, "se_ratio_pilot", family, r)`` and its fit
seed from the same tuple under ``"se_ratio_pilot_fit"``. :data:`PILOT_RECORD` is the study's
record at :data:`PILOT_SEED`; the design test checks its seeds against the declared ones. An
extension for a cell the rule names runs draws from :data:`PILOT_DRAWS` on. The run appends one
JSON line per draw, so a stopped run resumes; a line cut short is skipped and its draw is run
again::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.two_phase_tmle_pilot --raw <scratch dir> --family <family> \\
        --jobs <cores> [--first R --last R] [--summarize | --count]

``--first`` and ``--last`` select a range of draws, so the pilot can be split across machines;
``--summarize`` reads every ``*.jsonl`` file in ``--raw`` for both families (``--family`` is then
ignored).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _two_phase_tmle_law as law
from tests.studies import two_phase_tmle as study
from tests.studies.evidence.schema import reported_inference
from tests.studies.evidence.seeds import stream_seed

#: The pilot's seed, distinct from the record's own seeds.
PILOT_SEED = 20271703
PILOT_RECORD = replace(study.STUDY, seed=PILOT_SEED, resampling_seed=PILOT_SEED + 1)
STREAM = "se_ratio_pilot"
FIT_STREAM = "se_ratio_pilot_fit"

#: The pilot's draws per family (plan Section 5, S1).
PILOT_DRAWS = 400

PILOT_CSV = Path(__file__).with_name("two_phase_tmle_pilot.csv")
#: The bootstrap of each pilot SE ratio.
BOOTSTRAP_REPLICATES = 2_000
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def sample_seed(family: str, replicate: int) -> int:
    """The pilot's sample seed of one draw."""
    return stream_seed(PILOT_RECORD, STREAM, family, replicate)


def fit_seed(family: str, replicate: int) -> int:
    """The pilot's fit seed of one draw."""
    return stream_seed(PILOT_RECORD, FIT_STREAM, family, replicate)


def one(job: tuple[str, int]) -> dict[str, Any]:
    """Fit every arm on one pilot draw and return each arm's readings."""
    family, replicate = job
    frame = law.draw(family, law.N, sample_seed(family, replicate))
    readings = {}
    for arm in law.ARMS:
        start = time.process_time()
        result, pi_min = law.fit(arm, family, frame, fit_seed(family, replicate))
        seconds = time.process_time() - start
        estimate = result.estimates[law.ESTIMAND[family]]
        std_error, low, high = reported_inference(estimate)
        readings[arm] = {
            "estimate": float(estimate.psi),
            "std_error": std_error,
            "covered": int(low <= law.TRUTH[family] <= high),
            "pi_min": pi_min,
            "seconds": seconds,
        }
    return {"family": family, "replicate": replicate, "readings": readings}


def read_raw(raw: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Every complete line of every ``*.jsonl`` file under ``raw``, by family and replicate."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(raw.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
                key = (str(record["family"]), int(record["replicate"]))
            except (json.JSONDecodeError, KeyError):
                continue
            out[key] = record
    return out


def run(raw: Path, family: str, jobs: int, first: int, last: int) -> None:
    """Fit every draw of ``family`` in ``[first, last]`` not yet in ``raw``, appending each."""
    if family not in law.FAMILIES:
        raise SystemExit(f"--family must be one of {law.FAMILIES}")
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the pilot")
    raw.mkdir(parents=True, exist_ok=True)
    done = read_raw(raw)
    todo = [(family, r) for r in range(first, last + 1) if (family, r) not in done]
    target = raw / f"pilot_{family}_{first}_{last}.jsonl"
    with Pool(jobs) as pool, target.open("a") as handle:
        for record in pool.imap_unordered(one, todo):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


def summarize(raw: Path) -> pd.DataFrame:
    """The pilot table, written to :data:`PILOT_CSV`."""
    records = read_raw(raw)
    rows = []
    for family in law.FAMILIES:
        drawn = [r for (f, _), r in sorted(records.items()) if f == family]
        if not drawn:
            continue
        for arm in law.ARMS:
            read = [r["readings"][arm] for r in drawn]
            estimates = np.array([x["estimate"] for x in read])
            errors = np.array([x["std_error"] for x in read])
            spread = float(np.std(estimates, ddof=1))
            draws = len(read)
            rng = np.random.default_rng(stream_seed(PILOT_RECORD, "pilot_bootstrap", family, arm))
            boot = np.empty(BOOTSTRAP_REPLICATES)
            for b in range(BOOTSTRAP_REPLICATES):
                pick = rng.integers(0, draws, size=draws)
                boot[b] = float(np.mean(errors[pick])) / float(np.std(estimates[pick], ddof=1))
            ratio_sd = float(np.std(boot, ddof=1))
            rows.append(
                {
                    "cell": study.cell_label(arm, family),
                    "family": family,
                    "arm": arm,
                    "draws": draws,
                    "se_ratio": float(np.mean(errors)) / spread,
                    "se_ratio_bootstrap_sd": ratio_sd,
                    "implied_c": ratio_sd * float(np.sqrt(2.0 * draws)),
                    "estimate_sd": spread,
                    "efficiency_k": spread * np.sqrt(law.N) / study.EFFICIENT_SD[family],
                    "coverage": float(np.mean([x["covered"] for x in read])),
                    "standardized_bias": (float(np.mean(estimates)) - law.TRUTH[family]) / spread,
                    "pi_min": float(np.nanmin([x["pi_min"] for x in read]))
                    if arm != "complete_case"
                    else float("nan"),
                    "mean_seconds": float(np.mean([x["seconds"] for x in read])),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(PILOT_CSV, index=False, float_format="%.6f")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--family", choices=law.FAMILIES, default=None)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=PILOT_DRAWS - 1)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--count", action="store_true")
    arguments = parser.parse_args()
    if arguments.count:
        print(len(read_raw(arguments.raw)))
    elif arguments.summarize:
        print(summarize(arguments.raw).to_string(index=False))
    elif arguments.family is None:
        raise SystemExit("a pilot run needs --family")
    else:
        run(arguments.raw, arguments.family, arguments.jobs, arguments.first, arguments.last)


if __name__ == "__main__":
    main()
