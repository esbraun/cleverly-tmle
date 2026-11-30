"""The sizing pilot of ``two-phase-tmle`` (X7 study S1).

A pilot, not a result. Each draw of a family at n = 4,000 fits all seven arms once and records
each arm's estimate, reported SE, coverage, harness readings (``pi_min`` and the sampling
tilt's state, :data:`~tests.studies._two_phase_tmle_law.HARNESS`) and CPU seconds. An arm whose
fit raises is recorded as failed, with its error class and message, and the draw's other arms
go on. :func:`summarize` writes ``two_phase_tmle_pilot.csv``: per family and arm, the draws, the
SE ratio (mean reported SE over the SD of the estimate; the truth is constant), its bootstrap SD
and the spread constant ``c = SD * sqrt(2 P)`` that implies, the SE ratio on the first
:data:`PILOT_DRAWS` draws (the plug-in reading, reported), the SD of the estimate in efficient
units (``k``, which the noise control's power reads), the coverage, the standardized bias
against the full-data truth (which the booster's bias control reads), the smallest sampling
probability seen, the tilt's lower-bound hits (the share of draws with any free row at the
bound, and the mean and largest share of free rows there; the share of draws with a sampled row
at the bound, and the most such rows in one draw), the share of draws whose tilt ran to
``MAX_TILT_STEPS``, the largest tilt score over its tolerance, the failure rate beside
:data:`~tests.studies.two_phase_tmle.FAILURE_BOUND` and the mean CPU seconds of one arm's fit.
``test_two_phase_tmle_design`` reads the CSV and applies
:func:`~tests.studies.two_phase_tmle_properties.calibration_count`,
:func:`~tests.studies.mtp_study_tools.confirmed_departures`,
:func:`~tests.studies.mtp_study_tools.bias_departures` and
:func:`~tests.studies.two_phase_tmle_properties.booster_bias_gated`, whose results are set before
the declared run.

The pilot runs :data:`EXTENDED_PILOT_DRAWS` draws per family, unconditionally: the first
:data:`PILOT_DRAWS` are the declared pilot, and draws 400 to 1,999 its one extension, on the
same stream (``mtp_study_tools``, "Sizing at target, and the pilot's exit"). Every draw comes
from ``stream_seed(PILOT_RECORD, "se_ratio_pilot", family, r)`` and its fit seed from the same
tuple under ``"se_ratio_pilot_fit"``. :data:`PILOT_RECORD` is the study's record at
:data:`PILOT_SEED`; the design test checks its seeds against the declared ones. The run appends
one JSON line per draw, so a stopped run resumes; a line cut short is skipped and its draw is
run again::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\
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

from cleverly.estimators.two_phase import MAX_TILT_STEPS
from tests.studies import _two_phase_tmle_law as law
from tests.studies import two_phase_tmle as study
from tests.studies.evidence.schema import reported_inference
from tests.studies.evidence.seeds import stream_seed
from tests.studies.mtp_study_tools import EXTENDED_PILOT_DRAWS

#: The pilot's seed, distinct from the record's own seeds.
PILOT_SEED = 20271703
PILOT_RECORD = replace(study.STUDY, seed=PILOT_SEED, resampling_seed=PILOT_SEED + 1)
STREAM = "se_ratio_pilot"
FIT_STREAM = "se_ratio_pilot_fit"

#: The declared pilot's draws per family (plan Section 5, S1); the pilot runs on to
#: :data:`~tests.studies.mtp_study_tools.EXTENDED_PILOT_DRAWS` unconditionally.
PILOT_DRAWS = 400

PILOT_CSV = Path(__file__).with_name("two_phase_tmle_pilot.csv")
#: The bootstrap of each pilot SE ratio.
BOOTSTRAP_REPLICATES = 2_000
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def sample_seed(family: str, replicate: int) -> int:
    """The pilot's sample seed of one draw."""
    return stream_seed(PILOT_RECORD, STREAM, family, replicate)


def fit_seed(family: str, replicate: int) -> int:
    """The pilot's fit seed of one draw."""
    return stream_seed(PILOT_RECORD, FIT_STREAM, family, replicate)


def one(job: tuple[str, int]) -> dict[str, Any]:
    """Fit every arm on one pilot draw and return each arm's readings, or its failure."""
    family, replicate = job
    frame = law.draw(family, law.N, sample_seed(family, replicate))
    readings: dict[str, Any] = {}
    for arm in law.ARMS:
        start = time.process_time()
        try:
            result, harness = law.fit(arm, family, frame, fit_seed(family, replicate))
        except Exception as error:
            readings[arm] = {
                "failed": True,
                "error": type(error).__name__,
                "message": str(error),
                "seconds": time.process_time() - start,
            }
            continue
        seconds = time.process_time() - start
        estimate = result.estimates[law.ESTIMAND[family]]
        std_error, low, high = reported_inference(estimate)
        readings[arm] = {
            "failed": False,
            "estimate": float(estimate.psi),
            "std_error": std_error,
            "covered": int(low <= law.TRUTH[family] <= high),
            **harness,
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


def _nan_stat(values: list[float], how: Any) -> float:
    finite = [value for value in values if np.isfinite(value)]
    return float(how(finite)) if finite else float("nan")


def arm_summary(read: list[dict[str, Any]], first: int = PILOT_DRAWS) -> dict[str, Any]:
    """The failure rate and the tilt's readings of one arm's pilot draws, in draw order."""
    kept = [x for x in read if not x["failed"]]
    shares = [float(x["bound_share"]) for x in kept]
    steps = [float(x["tilt_steps"]) for x in kept]
    tilted = [value for value in steps if np.isfinite(value)]
    bounded = [value for value in shares if np.isfinite(value)]
    sampled = [
        float(x["sampled_at_bound"]) for x in kept if np.isfinite(float(x["sampled_at_bound"]))
    ]
    return {
        "failures": len(read) - len(kept),
        "failure_rate": (len(read) - len(kept)) / len(read),
        "failure_errors": ";".join(sorted({x["error"] for x in read if x["failed"]})),
        "bound_hit_share": float(np.mean([v > 0 for v in bounded])) if bounded else float("nan"),
        "bound_share_mean": _nan_stat(shares, np.mean),
        "bound_share_max": _nan_stat(shares, np.max),
        "sampled_bound_hit_share": float(np.mean([v > 0 for v in sampled]))
        if sampled
        else float("nan"),
        "sampled_at_bound_max": _nan_stat(sampled, np.max),
        "step_cap_share": float(np.mean([v >= MAX_TILT_STEPS for v in tilted]))
        if tilted
        else float("nan"),
        "tilt_score_max": _nan_stat([float(x["tilt_score"]) for x in kept], np.max),
        "pi_min": _nan_stat([float(x["pi_min"]) for x in kept], np.min),
        "se_ratio_first": _ratio([x for x in kept if x["replicate"] < first]),
    }


def _ratio(kept: list[dict[str, Any]]) -> float:
    if len(kept) < 2:
        return float("nan")
    estimates = np.array([x["estimate"] for x in kept])
    return float(np.mean([x["std_error"] for x in kept])) / float(np.std(estimates, ddof=1))


def summarize(raw: Path) -> pd.DataFrame:
    """The pilot table, written to :data:`PILOT_CSV`."""
    records = read_raw(raw)
    rows = []
    for family in law.FAMILIES:
        drawn = [r for (f, _), r in sorted(records.items()) if f == family]
        if not drawn:
            continue
        for arm in law.ARMS:
            read = [{**r["readings"][arm], "replicate": r["replicate"]} for r in drawn]
            kept = [x for x in read if not x["failed"]]
            estimates = np.array([x["estimate"] for x in kept])
            errors = np.array([x["std_error"] for x in kept])
            spread = float(np.std(estimates, ddof=1))
            draws = len(kept)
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
                    "coverage": float(np.mean([x["covered"] for x in kept])),
                    "standardized_bias": (float(np.mean(estimates)) - law.TRUTH[family]) / spread,
                    **arm_summary(read),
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
    parser.add_argument("--last", type=int, default=EXTENDED_PILOT_DRAWS - 1)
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
