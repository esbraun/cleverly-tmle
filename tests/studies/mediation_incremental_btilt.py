"""The b-tilt check of ``mediation-incremental`` (plan X5 2.3 (IPSI) and 8, PR 2 step 3).

A pre-pilot check, not a result.  The IPSI ``b`` tilt keeps the multi-column, unweighted form
while its columns carry the density ratios ``q / r`` and ``g_delta / h`` that made the static
study weight its tilts.  The rule, fixed in the plan before this check: on law ``S`` at
n = 2000, with the study's correctly specified learners and oracle ``h`` and ``r``
(:data:`~tests.studies._mediation_incremental_law.ORACLE_HR`), :data:`DRAWS` draws, each fitted
once and read twice on the same folds and initial fits, by the TMLE and by the one-step
estimator (:func:`~tests.studies._mediation_incremental_law.one_step`).  If any IPSI effect's
TMLE coverage of its truth falls below the one-step's by more than 3 paired Monte Carlo SE,
:data:`RULE_Z`, the ``b`` tilt becomes one weighted tilt per block before any engine pilot.
The blocks are read too, and reported, but only the six effects decide.

Each draw is ``stream_seed(mediation_static.STUDY, "x5i-btilt", "S", "oracle_hr", r)``, a
stream no other run draws, and the fit seed is the same labels under ``"x5i-btilt-fit"``.  The
run appends one JSON line per draw, so a stopped run resumes; a cut-short line is skipped and
its draw run again.  A refused fit has no one-step arm either, so it leaves both arms and is
counted.  ``--shard i --shards k`` runs the draws whose index is ``i`` modulo ``k``::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python -m tests.studies.mediation_incremental_btilt run \\
        --raw <scratch dir> --jobs <cores> [--shard i --shards k]
    python -m tests.studies.mediation_incremental_btilt summarize --raw <dir> [<dir> ...]

``summarize`` writes :data:`CHECK_CSV` beside this module, one row per block and effect, and
prints the decision.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.studies import _mediation_incremental_law as law
from tests.studies import mediation_static as static_study
from tests.studies.evidence.seeds import stream_seed

#: The draws of the check (plan 2.3).
DRAWS = 2_000
LAW = "S"
CELL = law.ORACLE_HR
STREAM = "x5i-btilt"
#: The rule's bar: TMLE coverage below the one-step's by more than this many paired MC SE.
RULE_Z = 3.0
LEVEL = 0.95
CHECK_CSV = Path(__file__).with_name("mediation_incremental_btilt.csv")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def seeds(replicate: int) -> tuple[int, int]:
    """The sample seed and the fit seed of one draw."""
    record = static_study.STUDY
    sample = stream_seed(record, STREAM, LAW, CELL, replicate)
    fit = stream_seed(record, f"{STREAM}-fit", LAW, CELL, replicate) % (2**31)
    return sample, fit


def labels() -> tuple[str, ...]:
    """The blocks, then the effects."""
    return (*law.block_names(), *law.effect_names())


def _with_effects(psi: np.ndarray, influence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blocks followed by effects, for the estimates and their influence curves."""
    contrasts = []
    for j in range(len(law.DELTAS)):
        natural, shifted, mediator = 0, 1 + 2 * j, 2 + 2 * j
        contrasts += [(mediator, natural), (shifted, mediator), (shifted, natural)]
    estimates = [*psi, *(psi[i] - psi[k] for i, k in contrasts)]
    curves = [influence[:, i] - influence[:, k] for i, k in contrasts]
    return np.array(estimates), np.column_stack([influence, *curves])


def one_draw(replicate: int) -> dict[str, Any]:
    """Fit one draw and read it by the TMLE and the one-step estimator."""
    sample, fit_seed = seeds(replicate)
    target = law.LAWS[LAW]
    frame = target.draw(law.N, sample)
    start = time.process_time()
    record: dict[str, Any] = {"replicate": replicate}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result, estimator = law.fit(target, frame, CELL, seed=fit_seed)
            onestep = law.one_step(result, estimator)
    except Exception as error:  # a refusal leaves both arms
        record["error"] = f"{type(error).__name__}: {error}"
        record["cpu"] = time.process_time() - start
        return record
    n = law.N
    arms = {
        "tmle": (np.asarray(result.targeting.psi), np.asarray(result.targeting.influence)),
        "onestep": onestep,
    }
    for arm, (psi, influence) in arms.items():
        estimates, curves = _with_effects(psi, influence)
        se = curves.std(axis=0, ddof=0) / np.sqrt(n)
        record[arm] = {"estimate": estimates.tolist(), "se": se.tolist()}
    record["passes"] = int(result.targeting.passes)
    record["codes"] = result.targeting.codes
    record["cpu"] = time.process_time() - start
    return record


def read_raw(raws: list[Path]) -> dict[int, dict[str, Any]]:
    """Every complete line under ``raws``, keyed by replicate."""
    out: dict[int, dict[str, Any]] = {}
    for raw in raws:
        for path in sorted(raw.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[int(record["replicate"])] = record
    return out


def run(raw: Path, jobs: int, shard: int, shards: int, draws: int = DRAWS) -> None:
    """Fit every draw of this shard not yet in ``raw``, appending each line as it finishes."""
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the check")
    raw.mkdir(parents=True, exist_ok=True)
    done = read_raw([raw])
    todo = [r for r in range(draws) if r % shards == shard and r not in done]
    target = raw / f"btilt-shard{shard}of{shards}.jsonl"
    with Pool(jobs) as pool, target.open("a") as handle:
        for record in pool.imap_unordered(one_draw, todo):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


def summarize(raws: list[Path], *, draws: int = DRAWS, write: bool = True) -> pd.DataFrame:
    """The check's table, one row per block and effect, and the rule's reading on each effect.

    Columns: kept and refused draws; each arm's coverage, mean error over the empirical SD,
    and mean reported SE over the empirical SD; the paired coverage difference (TMLE minus
    one-step), its paired MC SE and its z; and, on an effect, whether the rule fires.
    """
    records = read_raw(raws)
    missing = sorted(set(range(draws)) - set(records))
    if missing:
        raise SystemExit(f"{len(missing)} draws are missing, the first {missing[:5]}")
    kept = [records[r] for r in range(draws) if "error" not in records[r]]
    refused = draws - len(kept)
    reference = law.truth(law.LAWS[LAW])
    truths = np.concatenate([reference, law.effects(reference)])
    z = norm.ppf(0.5 + LEVEL / 2)
    effects = set(law.effect_names())
    rows = []
    for k, name in enumerate(labels()):
        cover = {}
        row: dict[str, Any] = {"label": name, "kept": len(kept), "refused": refused}
        for arm in ("tmle", "onestep"):
            estimate = np.array([r[arm]["estimate"][k] for r in kept])
            se = np.array([r[arm]["se"][k] for r in kept])
            sd = float(estimate.std(ddof=1))
            cover[arm] = (np.abs(estimate - truths[k]) <= z * se).astype(float)
            row[f"{arm}_coverage"] = float(cover[arm].mean())
            row[f"{arm}_bias_over_sd"] = float((estimate.mean() - truths[k]) / sd)
            row[f"{arm}_se_over_sd"] = float(se.mean() / sd)
        difference = cover["tmle"] - cover["onestep"]
        paired_se = float(difference.std(ddof=1) / np.sqrt(len(kept)))
        row["coverage_difference"] = float(difference.mean())
        row["paired_mc_se"] = paired_se
        row["z"] = float(difference.mean() / paired_se) if paired_se > 0 else 0.0
        row["fires"] = bool(name in effects and row["z"] < -RULE_Z)
        rows.append(row)
    table = pd.DataFrame(rows)
    if write:
        table.to_csv(CHECK_CSV, index=False, float_format="%.6g")
    return table


def decision(table: pd.DataFrame) -> str:
    """The rule's reading: ``"weighted"`` when any effect fires, else ``"unweighted"``."""
    return "weighted" if bool(table["fires"].any()) else "unweighted"


def main(argv: list[str] | None = None) -> None:
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    go = sub.add_parser("run")
    go.add_argument("--raw", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    go.add_argument("--shard", type=int, default=0)
    go.add_argument("--shards", type=int, default=1)
    read = sub.add_parser("summarize")
    read.add_argument("--raw", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    if args.mode == "run":
        run(args.raw, args.jobs, args.shard, args.shards)
        return
    table = summarize(args.raw)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"b-tilt check: {decision(table)}")


if __name__ == "__main__":
    main()
