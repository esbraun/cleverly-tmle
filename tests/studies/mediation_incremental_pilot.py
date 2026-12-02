"""The engine pilot of ``mediation-incremental`` (plan X5 5.4 and 8, PR 2 step 4).

A pilot, not a result.  On each of :data:`PILOT_DRAWS` draws of ``S`` and of ``S0`` it fits
the truth cell and every robustness cell of
:data:`~tests.studies.mediation_incremental.CELLS` on the same draw and the same folds, with
the study's correctly specified learners and each cell's declared wrong versions (plan 5.4),
under the shipped weighted per-block ``b`` tilt.  Two second estimators share a cell's initial
fits: ``g1+no_g_tilt`` re-targets the ``g1`` cell without the ``g`` tilt (mutation M12, the
untilted arm of ``g_targeting_necessity``), and ``b3+plug_in`` reads the ``b3`` cell's
untargeted plug-in (``targeting_necessity``).  Every fit records each block's and effect's
estimate and reported SE, the targeting loop's passes and its inner codes, or its refusal.

The ``calibration`` mode runs the extended truth-cell pilot of plan 5.1 on the IPSI
calibration family: the truth cell of ``S`` and ``S0``, :data:`CALIBRATION_PILOT_DRAWS` draws
each, on its own stream.

:func:`summarize` writes :data:`PILOT_CSV` beside this module, one row per law, cell and label:
the kept and refused draws; the mean error over the own SD with its 99% interval; the own SD
over the efficient SD; the mean minus the truth cell's on the same draws, over the own SD, with
its 99% interval; the mean reported SE over the own SD and the coverage; and the loop's passes
(median, p90, p99, maximum), its inner codes and the mean CPU seconds of a fit.

Every pilot draw comes from ``sample_seed("x5i-pilot/<root>", law, "pilot", r)`` and its fit
seed from the same labels under ``"x5i-pilot-fit/<root>"``, shared by every cell of the draw;
the calibration pilot reads ``"x5i-calpilot/<root>"`` with tag ``"truth"``.  The root is the
declared :data:`~tests.studies.mediation_incremental.PILOT_SEED_ROOT`.  The run appends one JSON
line per draw, so a stopped run resumes; a cut-short line is skipped and its draw run again.
``--shard i --shards k`` runs the draws whose index is ``i`` modulo ``k``::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \\
    NUMEXPR_NUM_THREADS=1 python -m tests.studies.mediation_incremental_pilot run \\
        --raw <scratch dir> --jobs <cores> [--shard i --shards k]
    ... python -m tests.studies.mediation_incremental_pilot calibration --raw <dir> --jobs <cores>
    python -m tests.studies.mediation_incremental_pilot summarize --raw <dir> [<dir> ...]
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
from tests.studies import mediation_incremental as study

PILOT_DRAWS = 1_000
CALIBRATION_PILOT_DRAWS = 4_000
LAWS = ("S", "S0")
PILOT_CSV = Path(__file__).with_name("mediation_incremental_pilot.csv")
CALIBRATION_CSV = Path(__file__).with_name("mediation_incremental_pilot_calibration.csv")
#: The second estimators on a cell's fits: name, parent cell.
CHILDREN = {"g1+no_g_tilt": "g1", "b3+plug_in": "b3"}
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def rooted(label: str) -> str:
    """A pilot stream label under the declared fresh seed root."""
    return f"{label}/{study.PILOT_SEED_ROOT}"


def seeds(stream: str, name: str, tag: str, replicate: int) -> tuple[int, int]:
    """The sample and fit seed of one pilot draw."""
    return (
        study.sample_seed(rooted(stream), name, tag, replicate),
        study.fit_seed(rooted(stream), name, tag, replicate),
    )


def labels() -> tuple[str, ...]:
    """The blocks, then the effects, in the engine's names."""
    return (*law.block_names(), *law.effect_names())


def _readings(psi: Any, influence: Any) -> dict[str, list[float]]:
    psi = np.asarray(psi)
    estimates = [*psi, *(psi[i] - psi[k] for i, k in law.contrasts())]
    if influence is None:
        se = [float("nan")] * len(estimates)
    else:
        curves = np.column_stack(
            [influence, *(influence[:, i] - influence[:, k] for i, k in law.contrasts())]
        )
        # Unit-weight draws: the plain SD of each curve is the engine's SE.
        se = (curves.std(axis=0, ddof=0) / np.sqrt(curves.shape[0])).tolist()
    return {
        label: [float(e), float(s)] for label, e, s in zip(labels(), estimates, se, strict=True)
    }


def _record(targeting: Any) -> dict[str, Any]:
    return {
        "readings": _readings(targeting.psi, targeting.influence),
        "passes": int(targeting.passes),
        "codes": targeting.codes,
    }


def fit_cells(name: str, cells: tuple[str, ...], frame: pd.DataFrame, seed: int) -> dict[str, Any]:
    """Fit every cell on one draw, with its children; a refusal is recorded, never raised."""
    model = law.LAWS[name]
    out: dict[str, Any] = {}
    for cell in cells:
        start = time.process_time()
        children = [child for child, parent in CHILDREN.items() if parent == cell]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fits = law.initial(model, frame, cell, seed=seed)
                out[cell] = _record(fits.target())
            except Exception as error:
                out[cell] = {"error": f"{type(error).__name__}: {error}"[:300]}
                fits = None
            out[cell]["seconds"] = time.process_time() - start
            for child in children:
                begin = time.process_time()
                try:
                    if fits is None:
                        raise RuntimeError("the parent cell's initial fits refused")
                    if child.endswith("+no_g_tilt"):
                        out[child] = _record(fits.target(mutation="no_g_tilt"))
                    else:
                        untargeted = fits.target(targeted=False)
                        out[child] = {"readings": _readings(untargeted.psi, None)}
                except Exception as error:
                    out[child] = {"error": f"{type(error).__name__}: {error}"[:300]}
                out[child]["seconds"] = time.process_time() - begin
    return out


def pilot_cells(name: str) -> tuple[str, ...]:
    """The cells fitted on each pilot draw of ``name``, the truth cell first."""
    return ("truth", *study.CELLS[name])


def one(task: tuple[str, str, int]) -> dict[str, Any]:
    """Fit one draw: an engine-pilot draw of every cell, or a calibration-pilot draw."""
    mode, name, replicate = task
    if mode == "calpilot":
        sample, fit = seeds(study.STREAMS["calibration_pilot"], name, "truth", replicate)
        cells: tuple[str, ...] = ("truth",)
    else:
        sample, fit = seeds(study.STREAMS["pilot"], name, "pilot", replicate)
        cells = pilot_cells(name)
    frame = law.LAWS[name].draw(law.N, sample)
    return {
        "mode": mode,
        "law": name,
        "replicate": replicate,
        "fits": fit_cells(name, cells, frame, fit),
    }


def tasks(mode: str, draws: int, shard: int, shards: int) -> list[tuple[str, str, int]]:
    """``(mode, law, replicate)`` of this shard."""
    every = [(mode, name, r) for r in range(draws) for name in LAWS]
    return [task for index, task in enumerate(every) if index % shards == shard]


def read_raw(raws: list[Path]) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Every complete line under ``raws``, keyed by mode, law and replicate."""
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for raw in raws:
        for path in sorted(raw.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out[(record["mode"], record["law"], int(record["replicate"]))] = record
    return out


def run(raw: Path, jobs: int, todo: list[tuple[str, str, int]], tag: str) -> None:
    """Fit every task not yet in ``raw``, appending each line as it finishes."""
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the pilot")
    raw.mkdir(parents=True, exist_ok=True)
    done = read_raw([raw])
    keyed = [task for task in todo if task not in done]
    with Pool(jobs) as pool, (raw / f"{tag}.jsonl").open("a") as handle:
        for record in pool.imap_unordered(one, keyed):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


# ----------------------------------------------------------------------- the table


def _quantiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {
            "passes_median": np.nan,
            "passes_p90": np.nan,
            "passes_p99": np.nan,
            "passes_max": np.nan,
        }
    array = np.asarray(values, dtype=float)
    return {
        "passes_median": float(np.median(array)),
        "passes_p90": float(np.quantile(array, 0.90)),
        "passes_p99": float(np.quantile(array, 0.99)),
        "passes_max": float(array.max()),
    }


def summarize(
    raws: list[Path], *, mode: str = "pilot", draws: int = PILOT_DRAWS, write: bool = True
) -> pd.DataFrame:
    """The pilot's table, one row per law, cell and label (module docstring)."""
    records = read_raw(raws)
    z99 = norm.ppf(0.995)
    z95 = norm.ppf(0.975)
    rows = []
    for name in LAWS:
        mine = [records.get((mode, name, r)) for r in range(draws)]
        missing = sum(record is None for record in mine)
        if missing:
            raise SystemExit(f"{missing} {mode} draws of {name} are missing")
        truths = study.truths(name)
        efficient = study.efficient_sds(name)
        cells = ("truth",) if mode == "calpilot" else (*pilot_cells(name), *CHILDREN)
        for cell in cells:
            if cell in CHILDREN and CHILDREN[cell] not in study.CELLS[name]:
                continue
            fits = [record["fits"].get(cell, {"error": "missing"}) for record in mine]  # type: ignore[index]
            kept = [i for i, fit in enumerate(fits) if "readings" in fit]
            codes: dict[str, int] = {}
            for i in kept:
                for tilt, tally in fits[i].get("codes", {}).items():
                    for code, count in tally.items():
                        key = f"{tilt}:{code}"
                        codes[key] = codes.get(key, 0) + count
            for label in labels():
                if len(kept) < 2:
                    rows.append(
                        {
                            "law": name,
                            "cell": cell,
                            "label": label,
                            "kept": len(kept),
                            "refused": draws - len(kept),
                        }
                    )
                    continue
                estimate = np.array([fits[i]["readings"][label][0] for i in kept])
                se = np.array([fits[i]["readings"][label][1] for i in kept])
                sd = float(estimate.std(ddof=1))
                error = estimate - truths[label]
                row: dict[str, Any] = {
                    "law": name,
                    "cell": cell,
                    "label": label,
                    "kept": len(kept),
                    "refused": draws - len(kept),
                    "bias_over_sd": float(error.mean() / sd),
                    "bias_low_99": float((error.mean() - z99 * sd / np.sqrt(len(kept))) / sd),
                    "bias_high_99": float((error.mean() + z99 * sd / np.sqrt(len(kept))) / sd),
                    "sd_over_efficient": sd / efficient[label],
                    "se_over_sd": float(np.mean(se) / sd) if np.all(np.isfinite(se)) else np.nan,
                    "coverage": float(np.mean(np.abs(error) <= z95 * se))
                    if np.all(np.isfinite(se))
                    else np.nan,
                }
                if mode == "pilot" and cell != "truth":
                    base = [records[(mode, name, r)]["fits"]["truth"] for r in range(draws)]
                    paired = [i for i in kept if "readings" in base[i]]
                    gap = np.array(
                        [
                            fits[i]["readings"][label][0] - base[i]["readings"][label][0]
                            for i in paired
                        ]
                    )
                    spread = float(gap.std(ddof=1)) / np.sqrt(len(paired))
                    row["minus_truth_over_sd"] = float(gap.mean() / sd)
                    row["minus_truth_low_99"] = float((gap.mean() - z99 * spread) / sd)
                    row["minus_truth_high_99"] = float((gap.mean() + z99 * spread) / sd)
                row.update(_quantiles([fits[i]["passes"] for i in kept if "passes" in fits[i]]))
                row["codes"] = ";".join(f"{k}={v}" for k, v in sorted(codes.items()))
                row["seconds"] = float(np.mean([fit.get("seconds", np.nan) for fit in fits]))
                rows.append(row)
    table = pd.DataFrame(rows)
    if write:
        target = CALIBRATION_CSV if mode == "calpilot" else PILOT_CSV
        table.to_csv(target, index=False, float_format="%.6g")
    return table


def main(argv: list[str] | None = None) -> None:
    """The command line of the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    for mode in ("run", "calibration"):
        go = sub.add_parser(mode)
        go.add_argument("--raw", type=Path, required=True)
        go.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
        go.add_argument("--shard", type=int, default=0)
        go.add_argument("--shards", type=int, default=1)
    read = sub.add_parser("summarize")
    read.add_argument("--raw", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    if args.mode == "run":
        todo = tasks("pilot", PILOT_DRAWS, args.shard, args.shards)
        run(args.raw, args.jobs, todo, f"pilot-shard{args.shard}of{args.shards}")
    elif args.mode == "calibration":
        todo = tasks("calpilot", CALIBRATION_PILOT_DRAWS, args.shard, args.shards)
        run(args.raw, args.jobs, todo, f"calpilot-shard{args.shard}of{args.shards}")
    else:
        records = read_raw(args.raw)
        if any(key[0] == "pilot" for key in records):
            summarize(args.raw)
        if any(key[0] == "calpilot" for key in records):
            summarize(args.raw, mode="calpilot", draws=CALIBRATION_PILOT_DRAWS)


if __name__ == "__main__":
    main()
