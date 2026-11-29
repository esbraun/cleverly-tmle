"""The pilot of ``torch-mlp-learners`` (X94 S-a, design review S1).

Before the run, the gated ``mlp`` calibration cells and the ``oracle`` precondition cells are
read on pilot draws at the declared n = 2,000, with the declared fits of
:func:`tests.studies._torch_mlp_law.fit`. Each pilot draw takes its sample, folds and network
seeds from streams labelled ``"pilot"`` (:func:`pilot_seeds`), which no declared phase reads,
so the pilot shares no seed with any declared run whatever its size.

The committed summary :data:`SUMMARY` holds one row per law and arm: the draws, the bias
against the exact truth 0.5, the SD of the estimates, the bias over the SD, the mean reported
SE, the SE ratio, its delta-method SE, the Wald coverage, the mean untargeted plug-in bias of
the ``mlp`` fits, and the mean CPU seconds per fit. The design test reads it
(``tests/unit/test_torch_mlp_learners_design.py``).

Run ``python -m tests.studies.torch_mlp_learners_pilot run --arm ARM --start S --draws D --out
FILE --jobs J`` per block (one thread per process), and ``python -m
tests.studies.torch_mlp_learners_pilot summarize FILE...`` to write the summary. The per-draw
rows are not committed.
"""

from __future__ import annotations

import argparse
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _torch_mlp_law as law
from tests.studies.evidence.seeds import stream_seed
from tests.studies.torch_mlp_learners import STUDY

#: The pilot draws per law: ``mlp`` about 400 (S1), ``oracle`` extended past the reviewer's 1,000.
DRAWS = {"mlp": 400, "oracle": 4_000}
SUMMARY = Path(__file__).with_name("torch_mlp_learners_pilot.csv")
PILOT = "pilot"


def pilot_seeds(target: str, arm: str, draw: int) -> tuple[int, int, law.LearnerSeeds]:
    """The sample seed, fold seed and network seeds of one pilot draw, on the pilot streams."""
    sample = stream_seed(STUDY, "property_sample", PILOT, target, arm, draw)
    fold = stream_seed(STUDY, "fold_partition", PILOT, target, arm, draw)
    seeds = law.LearnerSeeds(
        **{
            slot: stream_seed(STUDY, "learner_seed", PILOT, target, slot, draw)
            for slot in law.LEARNER_SLOTS
        }
    )
    return sample, fold, seeds


def _initialize() -> None:
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    warnings.simplefilter("ignore")
    from cleverly.learners import set_thread_limit

    set_thread_limit(1)


def record(job: tuple[str, str, int]) -> dict[str, Any]:
    """One pilot fit."""
    arm, target, draw = job
    sample, fold, seeds = pilot_seeds(target, arm, draw)
    frame = law.draw(target, law.N, sample)  # type: ignore[arg-type]
    began = time.process_time()
    result = law.fit(frame, arm, target, fold, seeds if arm == "mlp" else None)  # type: ignore[arg-type]
    seconds = time.process_time() - began
    estimate = result[law.ESTIMAND]
    low, high = estimate.ci
    return {
        "arm": arm,
        "law": target,
        "draw": draw,
        "estimate": float(estimate.psi),
        "std_error": float(estimate.std_error),
        "covered": int(low <= law.TRUTH <= high),
        "initial_estimate": law.untargeted_ate(result) if arm == "mlp" else np.nan,
        "cpu_seconds": seconds,
    }


def run(arm: str, start: int, draws: int, out: Path, jobs: int) -> None:
    """Fit draws ``start`` to ``start + draws - 1`` of ``arm`` on both laws, writing as it goes."""
    work = [(arm, target, d) for d in range(start, start + draws) for target in law.LAWS]
    rows: list[dict[str, Any]] = []
    with Pool(jobs, initializer=_initialize) as pool:
        for row in pool.imap_unordered(record, work):
            rows.append(row)
            if len(rows) % 20 == 0:
                pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(rows).to_csv(out, index=False)


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per law and arm."""
    out = []
    for (arm, target), group in rows.groupby(["arm", "law"], sort=True):
        draws = len(group)
        sd = float(group["estimate"].std(ddof=1))
        mean_se = float(group["std_error"].mean())
        ratio = mean_se / sd
        # The delta-method SE of mean(SE) / SD, with the SE's own spread and its correlation.
        se_cv = float(group["std_error"].std(ddof=1)) / mean_se
        centred = group["estimate"] - group["estimate"].mean()
        kurtosis = float(np.mean(centred**4) / np.mean(centred**2) ** 2)
        ratio_se = ratio * float(np.sqrt((se_cv**2 + (kurtosis - 1.0) / 4.0) / draws))
        bias = float(group["estimate"].mean()) - law.TRUTH
        out.append(
            {
                "arm": arm,
                "law": target,
                "draws": draws,
                "bias": bias,
                "sd": sd,
                "bias_over_sd": bias / sd,
                "mean_se": mean_se,
                "se_ratio": ratio,
                "se_ratio_se": ratio_se,
                "coverage": float(group["covered"].mean()),
                "initial_bias": float(group["initial_estimate"].mean()) - law.TRUTH,
                "cpu_seconds": float(group["cpu_seconds"].mean()),
            }
        )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    go = sub.add_parser("run")
    go.add_argument("--arm", choices=sorted(DRAWS), required=True)
    go.add_argument("--start", type=int, default=0)
    go.add_argument("--draws", type=int, required=True)
    go.add_argument("--out", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    done = sub.add_parser("summarize")
    done.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "run":
        run(args.arm, args.start, args.draws, args.out, args.jobs)
    else:
        rows = pd.concat([pd.read_csv(f) for f in args.files], ignore_index=True)
        summarize(rows).to_csv(SUMMARY, index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
