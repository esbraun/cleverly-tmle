r"""The sizing pilot of ``ovb-limit-plain``: what each limit is expected to cover.

A pilot, not a result. It reads the study's own harness on 4,000 draws of every cell, from
streams that the run does not read. The design test
(``tests/unit/test_ovb_limit_plain_design.py``) computes from its summary the probability that
every gate of the declared run passes.

The share of 4,000 draws that a limit covers has a Monte Carlo error of 0.0034, which is large
beside the distance of some cells from their gate. So the summary also holds a smoother reading of
the same draws. Let :math:`G` be how far the limit lies beyond the target, in standard errors of
the end. The limit covers when :math:`G \ge 0`, and :math:`G` is close to normal, so its mean
:math:`m`, its standard deviation :math:`s` and its skewness :math:`\gamma` give

.. math::

    P(G \ge 0) \approx \Phi(m / s) + \phi(x) \frac{\gamma}{6} (x^2 - 1), \qquad x = -m / s,

the first term of an Edgeworth expansion (:func:`expected_coverage`). Its error is about two thirds
of the share's. It comes from a bootstrap over draws and is stored beside it. The design test
checks the expansion against the shares, pooled over the cells.

The samples come from the stream ``"pilot_sample"`` and the folds from ``"pilot_fold"``. The pilot
writes one file per block of draws and skips a block that it has, so a stopped pilot resumes. Run
it as::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 python -m tests.studies.ovb_limit_plain_pilot \
        --raw <scratch dir> --jobs <cores> [--cells C5 ...]
    python -m tests.studies.ovb_limit_plain_pilot --raw <scratch dir> --summarize
"""

from __future__ import annotations

import argparse
import math
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from tests.studies import ovb_limit_plain as study
from tests.studies.evidence.manifest import write_csv
from tests.studies.evidence.seeds import stream_seed
from tests.studies.ovb_limit_plain_properties import sample_seed

#: The draws of each cell.
PILOT_DRAWS = dict.fromkeys(study.CELLS, 4_000)
#: The draws of each adaptive law whose nuisance errors are read at n = 8,000.
NUISANCE_DRAWS = 200
#: The draws in one file.
BLOCK = 100
PILOT_CSV = Path(__file__).with_name("ovb_limit_plain_pilot.csv")
NUISANCE_CSV = Path(__file__).with_name("ovb_limit_plain_pilot_nuisances.csv")

#: The limits whose coverage the summary reads: the column suffix of each.
LIMITS = (*(f"{level:g}" for level in study.EVERY_LEVEL), "old")
BOOTSTRAPS = 400


def _one(key: tuple[str, int]) -> list[dict[str, Any]]:
    cell, replicate = key
    frame = study.draw(cell, study.CELLS[cell].n, sample_seed(cell, replicate, "pilot_sample"))
    fold_seed = stream_seed(study.STUDY, "pilot_fold", cell, replicate)
    reading = study.measured(cell, frame, fold_seed)
    rows = []
    for (estimand, end, strength), read in reading.ends.items():
        limits = {f"{level:g}": limit for level, limit in read.limits.items()} | {"old": read.old}
        rows.append(
            {
                "study_cell": cell,
                "cell": f"{cell}_{estimand}_{end}__{strength}",
                "replicate": replicate,
                "error": read.center - read.target,
                "std_error": read.std_error,
                "refused": int(reading.refusals[estimand] is not None),
                "scope_fault": study.scope_fault(cell, reading.labels[estimand], reading.events),
                "error_alpha": reading.errors[0],
                "error_q": reading.errors[1],
                **{
                    f"gap_{name}": study.ENDS[end]
                    * (limits.get(name, math.nan) - read.target)
                    / read.std_error
                    for name in LIMITS
                },
            }
        )
    return rows


def _nuisance(key: tuple[str, int]) -> dict[str, Any]:
    """The nuisance errors of an adaptive cell's fit at n = 8,000."""
    cell, replicate = key
    seed = sample_seed(cell, replicate, "pilot_nuisance_sample")
    frame = study.draw(cell, study.LARGE_N, seed)
    result = study.fit(
        cell, frame, stream_seed(study.STUDY, "pilot_nuisance_fold", cell, replicate)
    )
    alpha, q = study.nuisance_errors(cell, frame, result)
    return {"study_cell": cell, "replicate": replicate, "error_alpha": alpha, "error_q": q}


def expected_coverage(mean: Any, spread: Any, skew: Any) -> Any:
    """``P(G >= 0)`` for a nearly normal ``G`` with these first three moments."""
    x = -np.asarray(mean) / np.asarray(spread)
    return stats.norm.cdf(-x) + stats.norm.pdf(x) * np.asarray(skew) / 6.0 * (x**2 - 1.0)


def _moments(weights: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The weighted mean, standard deviation and skewness of ``gap``, one per row of weights."""
    first, second, third = (weights @ gap**power for power in (1, 2, 3))
    variance = second - first**2
    skew = (third - 3.0 * first * second + 2.0 * first**3) / variance**1.5
    return first, np.sqrt(variance), skew


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    """One row per property cell: its bias, SE ratio and the coverage of each limit."""
    rng = np.random.default_rng(stream_seed(study.STUDY, "pilot_bootstrap"))
    out = []
    for cell, every in records.groupby("cell", sort=False):
        kept = every.loc[every["refused"] == 0]
        error = kept["error"].to_numpy(dtype=float)
        spread = float(np.std(error, ddof=1))
        row: dict[str, Any] = {
            "cell": cell,
            "draws": len(every),
            "refused": int(every["refused"].sum()),
            "in_scope": int((kept["scope_fault"].fillna("") == "").sum()),
            "bias": float(np.mean(error)) / spread,
            "se_ratio": float(kept["std_error"].mean()) / spread,
        }
        draws = len(kept)
        weights = rng.multinomial(draws, np.full(draws, 1.0 / draws), size=BOOTSTRAPS) / draws
        for name in LIMITS:
            gap = kept[f"gap_{name}"].to_numpy(dtype=float)
            if np.isnan(gap).all():
                held = dict.fromkeys(("covered", "mean", "spread", "skew", "error"), math.nan)
            else:
                mean, scale, skew = _moments(np.full((1, draws), 1.0 / draws), gap)
                again = expected_coverage(*_moments(weights, gap))
                held = {
                    "covered": float((gap >= 0.0).sum()),
                    "mean": float(mean[0]),
                    "spread": float(scale[0]),
                    "skew": float(skew[0]),
                    "error": float(np.std(again, ddof=1)),
                }
            row |= {f"{key}_{name}": value for key, value in held.items()}
        out.append(row)
    return pd.DataFrame(out)


def summarize_nuisances(records: pd.DataFrame, large: pd.DataFrame) -> pd.DataFrame:
    """The nuisance errors of every cell, and of the adaptive cells at n = 8,000."""
    held = records.drop_duplicates(["study_cell", "replicate"])
    parts = [(held, {name: spec.n for name, spec in study.CELLS.items()})]
    parts.append((large, dict.fromkeys(study.CELLS, study.LARGE_N)))
    out = []
    for frame, sizes in parts:
        for cell, group in frame.groupby("study_cell", sort=False):
            n = sizes[str(cell)]
            product = float((group["error_alpha"] * group["error_q"]).mean())
            out.append(
                {
                    "study_cell": cell,
                    "n": n,
                    "draws": len(group),
                    "mean_error_alpha": float(group["error_alpha"].mean()),
                    "largest_error_alpha": float(group["error_alpha"].max()),
                    "mean_error_q": float(group["error_q"].mean()),
                    "root_n_error_product": math.sqrt(n) * product,
                }
            )
    return pd.DataFrame(out)


def _blocks(raw: Path, name: str, draws: int) -> list[tuple[Path, range]]:
    return [
        (raw / f"{name}-{start:06d}.parquet", range(start, min(start + BLOCK, draws)))
        for start in range(0, draws, BLOCK)
    ]


def _write(rows: list[dict[str, Any]], path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(temporary)
    temporary.replace(path)


def main() -> None:
    """Fit the pilot's draws, or summarize them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--draws", type=int, default=None, help="cap the draws, for a smoke")
    parser.add_argument("--cells", nargs="+", default=list(study.CELLS), choices=study.CELLS)
    parser.add_argument("--summarize", action="store_true")
    arguments = parser.parse_args()
    adaptive = [cell for cell in arguments.cells if study.CELLS[cell].adaptive]
    plan = {cell: arguments.draws or PILOT_DRAWS[cell] for cell in arguments.cells}
    fits = [
        (path, _one, cell, held)
        for cell in plan
        for path, held in _blocks(arguments.raw, cell, plan[cell])
    ]
    larger = [
        (path, _nuisance, cell, held)
        for cell in adaptive
        for path, held in _blocks(
            arguments.raw,
            f"nuisance-{cell}",
            min(NUISANCE_DRAWS, arguments.draws or NUISANCE_DRAWS),
        )
    ]
    if arguments.summarize:
        records, large = (
            pd.concat([pd.read_parquet(path) for path, *_ in part], ignore_index=True)
            for part in (fits, larger)
        )
        write_csv(summarize(records), PILOT_CSV)
        write_csv(summarize_nuisances(records, large), NUISANCE_CSV)
        return
    arguments.raw.mkdir(parents=True, exist_ok=True)
    with Pool(arguments.jobs) as pool:
        for path, work, cell, held in (*fits, *larger):
            if path.exists():
                continue
            found = pool.map(work, [(cell, replicate) for replicate in held], chunksize=1)
            _write([row for part in found for row in (part if work is _one else [part])], path)
            print(path.name, flush=True)


if __name__ == "__main__":
    main()
