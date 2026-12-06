"""The b-tilt check of ``mediation-incremental`` (plan X5 2.3 (IPSI) and 8, PR 2 step 3).

A pre-pilot check, not a result.  The IPSI ``b`` tilt keeps the multi-column, unweighted form
while its columns carry the density ratios ``q / r`` and ``g_delta / h`` that made the static
study weight its tilts.  The rule, fixed before any draw (plan 2.3, as amended by design review
btilt-1): on law ``S`` at n = 2000, with the study's correctly specified learners and oracle
``h`` and ``r`` (:data:`~tests.studies._mediation_incremental_law.ORACLE_HR`), :data:`DRAWS`
draws, each with one set of initial fits read twice, by the TMLE and by the one-step estimator
on the same folds and fits.  If any IPSI row's TMLE coverage of its truth (the 5 blocks, which
the study gates beside the 6 effects, and a shared error can cancel in a contrast) falls below
the one-step's by more than :data:`RULE_Z` paired Monte Carlo SE, the ``b`` tilt becomes one
weighted tilt per block before any engine pilot.

A refused targeting loop still has its one-step arm.  The rule is read twice: once on the draws
the TMLE kept, and once with each refused draw counted as a TMLE miss; it fires if either
reading fires.  Each arm's absolute coverage is reported beside it as context, not a second
rule.  A draw with no initial fit has neither arm, so it leaves both readings; it is counted and
listed in the decision JSON.

The rule is relative, so the run also has a positive control (:func:`control_draw`): the
static functional on law ``S``, cell ``oracle_hr``, :data:`CONTROL_DRAWS` draws, the pooled
multi-column tilts of mutation M20 against the static one-step estimator on the same fits.
M20 is the defect the static diagnosis found (``iie`` coverage about 0.91 at a nominal 0.95),
so the control passes only if the same rule fires on the static ``iie``.  A firing check row
decides ``"weighted"`` whatever the control shows; with no check row firing, a control that does
not fire means this harness could not see a defect of that size, and the decision is then
``"weighted"`` too, with no rerun (:func:`decision`).

The streams are ``x5i-btilt`` and, for the control, ``x5i-btilt-control``, each with a
``-fit`` stream for the folds; no other run draws them.  ``mediation-incremental`` has no study
record yet, so the labels are hashed under ``mediation_static.STUDY``'s seed, which keeps them
disjoint from every static stream (:func:`~tests.studies.evidence.seeds.stream_seed`).  The run
appends one JSON line per draw, so a stopped run resumes; a cut-short line is skipped and its
draw run again, and a duplicate line must agree with the first.  ``--shard i --shards k`` runs
the draws whose index is ``i`` modulo ``k``::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python -m tests.studies.mediation_incremental_btilt run \\
        --raw <scratch dir> --jobs <cores> [--shard i --shards k]
    python -m tests.studies.mediation_incremental_btilt summarize --raw <dir> [<dir> ...]

``run`` fits the check's draws and the control's.  ``summarize`` writes :data:`CHECK_CSV` (one
row per reading and label, the control's rows first) and :data:`DECISION_JSON` beside this
module, and prints the decision.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import warnings
from importlib.metadata import version
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from tests.studies import _mediation_incremental_law as law
from tests.studies import _mediation_static_law as static
from tests.studies import mediation_static as static_study
from tests.studies.evidence.seeds import stream_seed

#: The draws of the check (plan 2.3) and of its positive control.
DRAWS = 2_000
CONTROL_DRAWS = 2_000
LAW = "S"
CELL = law.ORACLE_HR
STREAM = "x5i-btilt"
CONTROL_STREAM = "x5i-btilt-control"
#: The control's row: the static indirect effect, M20's failing row.
CONTROL_LABEL = "iie"
#: The rule's bar: TMLE coverage below the one-step's by more than this many paired MC SE.
RULE_Z = 3.0
LEVEL = 0.95
CHECK_CSV = Path(__file__).with_name("mediation_incremental_btilt.csv")
DECISION_JSON = Path(__file__).with_name("mediation_incremental_btilt.json")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def seeds(stream: str, replicate: int) -> tuple[int, int]:
    """The sample seed and the fit seed of one draw of ``stream``."""
    record = static_study.STUDY
    sample = stream_seed(record, stream, LAW, CELL, replicate)
    fit = stream_seed(record, f"{stream}-fit", LAW, CELL, replicate) % (2**31)
    return sample, fit


def labels() -> tuple[str, ...]:
    """The incremental blocks, then the effects."""
    return (*law.block_names(), *law.effect_names())


def control_labels() -> tuple[str, ...]:
    """The static blocks, then the effects."""
    return (*static.block_names(), *static.effect_names(static.LAWS[LAW]))


def _with_effects(
    psi: np.ndarray, influence: np.ndarray, contrasts: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Blocks followed by effects, for the estimates and their influence curves."""
    estimates = [*psi, *(psi[i] - psi[k] for i, k in contrasts)]
    curves = [influence[:, i] - influence[:, k] for i, k in contrasts]
    return np.array(estimates), np.column_stack([influence, *curves])


def _arm(psi: Any, influence: Any, contrasts: Any) -> dict[str, list[float]]:
    estimates, curves = _with_effects(np.asarray(psi), np.asarray(influence), contrasts)
    # Every draw has unit weights, so the plain SD of the curve is the engine's SE.
    se = curves.std(axis=0, ddof=0) / np.sqrt(curves.shape[0])
    return {"estimate": estimates.tolist(), "se": se.tolist()}


def one_draw(replicate: int) -> dict[str, Any]:
    """One draw of the check: initial fits, then the one-step and the TMLE on them."""
    sample, fit_seed = seeds(STREAM, replicate)
    target = law.LAWS[LAW]
    frame = target.draw(law.N, sample)
    start = time.process_time()
    record: dict[str, Any] = {"mode": "check", "replicate": replicate}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fits = law.initial(target, frame, CELL, seed=fit_seed)
            record["onestep"] = _arm(*fits.one_step(), law.contrasts())
        except Exception as error:  # no initial fit: neither arm exists
            record["error"] = f"{type(error).__name__}: {error}"
            record["cpu"] = time.process_time() - start
            return record
        try:
            # The check read the pooled form, which shipped when it ran (50fb21e7).
            targeting = fits.target(submodel="pooled")
            record["tmle"] = _arm(targeting.psi, targeting.influence, law.contrasts())
            record["passes"] = int(targeting.passes)
            record["codes"] = targeting.codes
        except Exception as error:  # a refused loop: a TMLE miss in the second reading
            record["tmle_error"] = f"{type(error).__name__}: {error}"
    record["cpu"] = time.process_time() - start
    return record


def control_draw(replicate: int) -> dict[str, Any]:
    """One draw of the positive control: static M20 against the static one-step."""
    sample, fit_seed = seeds(CONTROL_STREAM, replicate)
    target = static.LAWS[LAW]
    frame = target.draw(static.N, sample)
    start = time.process_time()
    record: dict[str, Any] = {"mode": "control", "replicate": replicate}
    contrasts = tuple(static.EFFECTS.values())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            estimator = static.engine(target, CELL, seed=fit_seed)
            result = estimator.fit(static.mediation_data(target, frame))
            data = result.data
            untargeted = static._mediation_targeting.target_static(
                data,
                estimator._outcome(data),
                result.nuisance,
                static.BLOCKS,
                bound=result.targeting.bound,
                alpha=estimator.submodel_alpha,
                tol=min(estimator.tol, 1e-12),
                targeted=False,
            )
            correction = untargeted.influence.mean(axis=0)
            record["onestep"] = _arm(
                untargeted.psi + correction, untargeted.influence - correction, contrasts
            )
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            record["cpu"] = time.process_time() - start
            return record
        try:
            pooled = static.pooled_arm(result, estimator).targeting
            record["tmle"] = _arm(pooled.psi, pooled.influence, contrasts)
        except Exception as error:
            record["tmle_error"] = f"{type(error).__name__}: {error}"
    record["cpu"] = time.process_time() - start
    return record


def read_raw(raws: list[Path]) -> dict[tuple[str, int], dict[str, Any]]:
    """Every complete line under ``raws``, keyed by mode and replicate."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for raw in raws:
        for path in sorted(raw.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (record.get("mode", "check"), int(record["replicate"]))
                if key in out:
                    first = {k: v for k, v in out[key].items() if k != "cpu"}
                    again = {k: v for k, v in record.items() if k != "cpu"}
                    if first != again:
                        raise SystemExit(f"two lines of {key} disagree")
                out[key] = record
    return out


def _task(task: tuple[str, int]) -> dict[str, Any]:
    mode, replicate = task
    return control_draw(replicate) if mode == "control" else one_draw(replicate)


def run(raw: Path, jobs: int, shard: int, shards: int) -> None:
    """Fit every draw of this shard not yet in ``raw``, appending each line as it finishes."""
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the check")
    raw.mkdir(parents=True, exist_ok=True)
    done = read_raw([raw])
    every = [("control", r) for r in range(CONTROL_DRAWS)] + [("check", r) for r in range(DRAWS)]
    todo = [t for i, t in enumerate(every) if i % shards == shard and t not in done]
    target = raw / f"btilt-shard{shard}of{shards}.jsonl"
    with Pool(jobs) as pool, target.open("a") as handle:
        for record in pool.imap_unordered(_task, todo):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


def _rows(
    records: list[dict[str, Any]], names: tuple[str, ...], truths: np.ndarray, reading: str
) -> list[dict[str, Any]]:
    """One reading's rows: ``"kept"`` drops refused TMLE draws, ``"refused_as_miss"`` keeps
    them as TMLE misses."""
    z = norm.ppf(0.5 + LEVEL / 2)
    usable = [r for r in records if "onestep" in r]
    if reading == "kept":
        usable = [r for r in usable if "tmle" in r]
    if len(usable) < 2:
        raise SystemExit(f"the {reading} reading has {len(usable)} usable draws")
    rows = []
    for k, name in enumerate(names):
        row: dict[str, Any] = {
            "reading": reading,
            "label": name,
            "draws": len(records),
            "used": len(usable),
            "no_initial_fit": sum("onestep" not in r for r in records),
            "tmle_refused": sum("tmle_error" in r for r in records),
        }
        cover = {}
        for arm in ("tmle", "onestep"):
            has = [r for r in usable if arm in r]
            estimate = np.array([r[arm]["estimate"][k] for r in has])
            se = np.array([r[arm]["se"][k] for r in has])
            sd = float(estimate.std(ddof=1))
            hit = {
                r["replicate"]: float(abs(e - truths[k]) <= z * s)
                for r, e, s in zip(has, estimate, se, strict=True)
            }
            cover[arm] = np.array([hit.get(r["replicate"], 0.0) for r in usable])
            row[f"{arm}_coverage"] = float(cover[arm].mean())
            row[f"{arm}_bias_over_sd"] = float((estimate.mean() - truths[k]) / sd)
            row[f"{arm}_se_over_sd"] = float(se.mean() / sd)
        difference = cover["tmle"] - cover["onestep"]
        paired_se = float(difference.std(ddof=1) / np.sqrt(len(usable)))
        row["tmle_only_misses"] = int(np.sum(difference < 0))
        row["onestep_only_misses"] = int(np.sum(difference > 0))
        row["coverage_difference"] = float(difference.mean())
        row["paired_mc_se"] = paired_se
        row["z"] = float(difference.mean() / paired_se) if paired_se > 0 else 0.0
        row["fires"] = bool(row["z"] < -RULE_Z)
        rows.append(row)
    return rows


def summarize(
    raws: list[Path],
    *,
    draws: int = DRAWS,
    control_draws: int = CONTROL_DRAWS,
    write: bool = True,
) -> pd.DataFrame:
    """The check's table: the control's two readings, then the check's, one row per label.

    Columns: the draws, those used, those with no initial fit and those whose TMLE refused;
    each arm's coverage, mean error over its empirical SD and mean SE over its empirical SD;
    the discordant misses of each arm; the paired coverage difference (TMLE minus one-step),
    its paired MC SE and its z; and whether the rule fires on the row.
    """
    records = read_raw(raws)
    out = []
    for mode, count, names, truths in (
        (
            "control",
            control_draws,
            control_labels(),
            np.concatenate(
                [static.truth(static.LAWS[LAW]), static.effects(static.truth(static.LAWS[LAW]))]
            ),
        ),
        (
            "check",
            draws,
            labels(),
            np.concatenate([law.truth(law.LAWS[LAW]), law.effects(law.truth(law.LAWS[LAW]))]),
        ),
    ):
        missing = [r for r in range(count) if (mode, r) not in records]
        if missing:
            raise SystemExit(f"{len(missing)} {mode} draws are missing, the first {missing[:5]}")
        mine = [records[(mode, r)] for r in range(count)]
        for reading in ("kept", "refused_as_miss"):
            out += [{"mode": mode, **row} for row in _rows(mine, names, truths, reading)]
    table = pd.DataFrame(out)
    if write:
        table.to_csv(CHECK_CSV, index=False, float_format="%.6g")
        errors = sorted(
            {
                (mode, r, rec.get("error") or rec.get("tmle_error"))
                for (mode, r), rec in records.items()
                if "error" in rec or "tmle_error" in rec
            }
        )
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        DECISION_JSON.write_text(
            json.dumps(
                {
                    "decision": decision(table),
                    "control_detects": control_detects(table),
                    "head": head,
                    "versions": {
                        name: version(name) for name in ("numpy", "scipy", "scikit-learn")
                    },
                    "draws": draws,
                    "control_draws": control_draws,
                    "streams": [STREAM, CONTROL_STREAM],
                    "refusals": [list(item) for item in errors],
                },
                indent=2,
            )
            + "\n"
        )
    return table


def control_detects(table: pd.DataFrame) -> bool:
    """Whether the rule fires on the control's ``iie`` in both readings."""
    rows = table[(table["mode"] == "control") & (table["label"] == CONTROL_LABEL)]
    return bool(len(rows) == 2 and rows["fires"].all())


def decision(table: pd.DataFrame) -> str:
    """The step-3 decision.

    ``"weighted"`` when the rule fires on any check row in either reading, whatever the
    control shows: a firing check is evidence by itself.  ``"unweighted"`` only when no check
    row fires and the control detects.  ``"control failed"`` when nothing fires and the control
    does not detect: the harness could not have seen the defect, and the decision is then
    taken as ``"weighted"``, the conservative branch, with no rerun on a new stream.
    """
    check = table[table["mode"] == "check"]
    if bool(check["fires"].any()):
        return "weighted"
    return "unweighted" if control_detects(table) else "control failed"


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
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.to_string(index=False))
    print(f"b-tilt check: {decision(table)}")


if __name__ == "__main__":
    main()
