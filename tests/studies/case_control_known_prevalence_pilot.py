"""The sizing pilot of ``case-control-known-prevalence`` (X7 study S2).

A pilot, not a result. Each sample of a design at n1 = 2,000 cases fits every arm of the design
once and records each target's estimate (``rr`` on the log scale), reported SE, coverage and
the arm's CPU seconds. An arm whose fit raises is recorded as failed, with its error class and
message, and the sample's other arms go on. :func:`summarize` writes
``case_control_known_prevalence_pilot.csv``: per design, arm and target, the draws, the SE
ratio, its bootstrap SD and the spread constant it implies, the SE ratio on the first
:data:`PILOT_DRAWS` draws (the plug-in reading, reported), the SD of the estimate in set-curve
units (``k``), the coverage, the standardized bias, the arm's failure rate beside
:data:`~tests.studies.case_control_known_prevalence.FAILURE_BOUND` and the mean CPU seconds.
``test_case_control_known_prevalence_design`` reads the CSV and applies
:func:`~tests.studies.case_control_known_prevalence_properties.calibration_count`,
:func:`~tests.studies.mtp_study_tools.confirmed_departures`,
:func:`~tests.studies.mtp_study_tools.bias_departures` and
:func:`~tests.studies.case_control_known_prevalence_properties.design_ii_bias_gated`, whose
results are set before the declared run.

The pilot runs :data:`~tests.studies.mtp_study_tools.EXTENDED_PILOT_DRAWS` draws per design,
unconditionally: the first :data:`PILOT_DRAWS` are the declared pilot and the rest its one
extension, on the same stream. Every sample comes from ``stream_seed(PILOT_RECORD,
"se_ratio_pilot", design, r)`` and its fit seed from the same tuple under
``"se_ratio_pilot_fit"``. The run appends one JSON line per draw and resumes::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\
    python -m tests.studies.case_control_known_prevalence_pilot --raw <scratch dir> \\
        --design <design> --jobs <cores> [--first R --last R] [--summarize | --count]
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

from tests.studies import _case_control_known_prevalence_law as law
from tests.studies import case_control_known_prevalence as study
from tests.studies.evidence.schema import reported_inference
from tests.studies.evidence.seeds import stream_seed
from tests.studies.mtp_study_tools import EXTENDED_PILOT_DRAWS

#: The pilot's seed, distinct from the record's own seeds.
PILOT_SEED = 20271723
PILOT_RECORD = replace(study.STUDY, seed=PILOT_SEED, resampling_seed=PILOT_SEED + 1)
STREAM = "se_ratio_pilot"
FIT_STREAM = "se_ratio_pilot_fit"

#: The declared pilot's draws per design (plan Section 5, S2); the pilot runs on to
#: :data:`~tests.studies.mtp_study_tools.EXTENDED_PILOT_DRAWS` unconditionally.
PILOT_DRAWS = 400

PILOT_CSV = Path(__file__).with_name("case_control_known_prevalence_pilot.csv")
#: The bootstrap of each pilot SE ratio.
BOOTSTRAP_REPLICATES = 2_000
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def sample_seed(design: str, replicate: int) -> int:
    """The pilot's sample seed of one draw."""
    return stream_seed(PILOT_RECORD, STREAM, design, replicate)


def fit_seed(design: str, replicate: int) -> int:
    """The pilot's fit seed of one draw."""
    return stream_seed(PILOT_RECORD, FIT_STREAM, design, replicate)


def one(job: tuple[str, int]) -> dict[str, Any]:
    """Fit every arm on one pilot sample and return each arm's readings per target, or its failure."""
    design, replicate = job
    frame = law.draw(design, law.N1, sample_seed(design, replicate))
    kind, _ = law.DESIGNS[design]
    readings: dict[str, Any] = {}
    for arm in law.ARMS[kind]:
        start = time.process_time()
        try:
            result = law.fit(arm, design, frame, fit_seed(design, replicate))
        except Exception as error:
            failed = {
                "failed": True,
                "error": type(error).__name__,
                "message": str(error),
                "seconds": time.process_time() - start,
            }
            readings.update({f"{arm}:{target}": failed for target in law.TARGETS})
            continue
        seconds = time.process_time() - start
        for target in law.TARGETS:
            estimate = result.estimates[target]
            std_error, low, high = reported_inference(estimate)
            readings[f"{arm}:{target}"] = {
                "failed": False,
                "estimate": study.inference_value(target, estimate),
                "std_error": std_error,
                "covered": int(low <= law.TRUTH[target] <= high),
                "seconds": seconds,
            }
    return {"design": design, "replicate": replicate, "readings": readings}


def read_raw(raw: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Every complete line of every ``*.jsonl`` file under ``raw``, by design and replicate."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(raw.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
                key = (str(record["design"]), int(record["replicate"]))
            except (json.JSONDecodeError, KeyError):
                continue
            out[key] = record
    return out


def run(raw: Path, design: str, jobs: int, first: int, last: int) -> None:
    """Fit every draw of ``design`` in ``[first, last]`` not yet in ``raw``."""
    if design not in law.DESIGNS:
        raise SystemExit(f"--design must be one of {tuple(law.DESIGNS)}")
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the pilot")
    raw.mkdir(parents=True, exist_ok=True)
    done = read_raw(raw)
    todo = [(design, r) for r in range(first, last + 1) if (design, r) not in done]
    target = raw / f"pilot_{design}_{first}_{last}.jsonl"
    with Pool(jobs) as pool, target.open("a") as handle:
        for record in pool.imap_unordered(one, todo):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


def summarize(raw: Path) -> pd.DataFrame:
    """The pilot table, written to :data:`PILOT_CSV`."""
    records = read_raw(raw)
    rows = []
    for design, (kind, _) in law.DESIGNS.items():
        drawn = [r for (f, _), r in sorted(records.items()) if f == design]
        if not drawn:
            continue
        for arm in law.ARMS[kind]:
            for target in law.TARGETS:
                read = [
                    {**r["readings"][f"{arm}:{target}"], "replicate": r["replicate"]} for r in drawn
                ]
                kept = [x for x in read if not x["failed"]]
                first = [x for x in kept if x["replicate"] < PILOT_DRAWS]
                estimates = np.array([x["estimate"] for x in kept])
                errors = np.array([x["std_error"] for x in kept])
                spread = float(np.std(estimates, ddof=1))
                draws = len(kept)
                cell = study.cell_label(arm, design, target)
                rng = np.random.default_rng(stream_seed(PILOT_RECORD, "pilot_bootstrap", cell))
                boot = np.empty(BOOTSTRAP_REPLICATES)
                for b in range(BOOTSTRAP_REPLICATES):
                    pick = rng.integers(0, draws, size=draws)
                    boot[b] = float(np.mean(errors[pick])) / float(np.std(estimates[pick], ddof=1))
                ratio_sd = float(np.std(boot, ddof=1))
                truth = law.log_scale(target, law.TRUTH[target])
                rows.append(
                    {
                        "cell": cell,
                        "design": design,
                        "arm": arm,
                        "target": target,
                        "draws": draws,
                        "se_ratio": float(np.mean(errors)) / spread,
                        "se_ratio_bootstrap_sd": ratio_sd,
                        "implied_c": ratio_sd * float(np.sqrt(2.0 * draws)),
                        "estimate_sd": spread,
                        "efficiency_k": spread * np.sqrt(law.N1) / study.SET_SD[design, target],
                        "se_ratio_first": float(np.mean([x["std_error"] for x in first]))
                        / float(np.std([x["estimate"] for x in first], ddof=1)),
                        "coverage": float(np.mean([x["covered"] for x in kept])),
                        "standardized_bias": (float(np.mean(estimates)) - truth) / spread,
                        "failures": len(read) - len(kept),
                        "failure_rate": (len(read) - len(kept)) / len(read),
                        "failure_errors": ";".join(
                            sorted({x["error"] for x in read if x["failed"]})
                        ),
                        "mean_seconds": float(np.mean([x["seconds"] for x in read])),
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(PILOT_CSV, index=False, float_format="%.6f")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--design", choices=tuple(law.DESIGNS), default=None)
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
    elif arguments.design is None:
        raise SystemExit("a pilot run needs --design")
    else:
        run(arguments.raw, arguments.design, arguments.jobs, arguments.first, arguments.last)


if __name__ == "__main__":
    main()
