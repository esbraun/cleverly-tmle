"""Provisional X335 driver. Use separate folders for smoke, sizing and study draws.

python -m tests.diagnostics.x335_fold_covariance.run study OUT --smoke
python -m tests.diagnostics.x335_fold_covariance.run sizing OUT --smoke

``--jobs`` spreads the draws of one cell over processes, each of which restores the law after
each fit. The draws do not depend on it. Run the same command again to resume. The sizing mode
writes recommendations only. Final counts need a separate declaration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import binom

from tests.studies._learned_regimen_fold_covariance_law import draw
from tests.studies.learned_regimen_fold_covariance import CELLS, GATED, counts, summarize

CONTROLS = ("N1", "N2")


def chance(
    name: str, rows: list[dict[str, Any]], size: int, *, smoke: bool = False
) -> tuple[float, float]:
    """Average sizing error into both legs as in the design simulation."""
    shown = [r for r in rows if r["shown"]]
    error = np.array([r["estimate"] - r["truth"] for r in shown])
    se = np.array([r["se"] for r in shown])
    m = len(shown)
    if m < 2 or np.ptp(error) == 0:
        return 0.0, 0.0
    c = np.mean([r["covered"] for r in shown])
    ratio = se.mean() / error.std(ddof=1)
    influence = se / se.mean() - (error - error.mean()) ** 2 / (2 * error.var())
    relative = influence.std(ddof=1)
    return pass_chance(name, c, ratio, relative, m, size, smoke=smoke), float(relative)


def pass_chance(
    name: str,
    c: float,
    ratio: float,
    relative: float,
    m: int,
    size: int,
    *,
    smoke: bool = False,
    conservative: bool = True,
) -> float:
    """Read pilot statistics with the same simulation for sizing and the design test.

    A conservative P1 or P2 ships and reads red. ``conservative=False`` leaves it out, which gives
    the chance of a green row. The ratio of U8 gates nothing, and U10's is declared red.
    """
    rng = np.random.default_rng(335)
    draws = 400 if smoke else 400000
    r = ratio * (1 + relative / np.sqrt(m) * rng.standard_normal(draws))
    p = np.clip(c + np.sqrt(c * (1 - c) / m) * rng.standard_normal(draws), 0, 1)
    hits = rng.binomial(size, p)
    # Invert the same two exact binomial tails without a size-long grid.
    if name == "N1":
        return float(np.mean(binom.cdf(hits, size, 0.92) <= 0.005))
    cover = binom.sf(hits - 1, size, 0.90 if name == "primary" else 0.92) <= 0.005
    seen = r * (1 + relative / np.sqrt(size) * rng.standard_normal(draws))
    half = 2.5758 * relative / np.sqrt(size) * seen
    if name == "N2":
        return float(np.mean(seen - half > 1.07))
    if name == "primary":
        return float(np.mean(cover & (seen - half >= 0.80) & (seen + half <= 1.20)))
    inside = (seen - half >= 0.93) & (seen + half <= 1.07)
    if name.startswith("P"):
        cover &= binom.cdf(hits, size, 0.98) <= 0.005
        if conservative:
            inside |= (seen - half > 1) & (seen - half <= 1.07)
    return float(np.mean(cover & (inside | (name in ("U8", "U10")))))


#: The step of a recommended size and its largest value, the largest pilot of a cell as well.
STEP, MOST = 1000, 64000


def recommend(
    name: str, rows: list[dict[str, Any]], size: int, *, share: float
) -> tuple[int, float]:
    """The smallest size, in steps of ``STEP``, whose chance to miss is at most ``share``.

    A pilot whose reading leaves no such size gets ``MOST``. More pilot draws, not more study
    draws, then raise the chance.
    """
    grid = range(size, MOST + 1, STEP)
    low, high = 0, len(grid) - 1
    probability = chance(name, rows, grid[high])[0]
    if 1 - probability > share:
        return grid[high], probability
    while low < high:
        middle = (low + high) // 2
        if 1 - chance(name, rows, grid[middle])[0] <= share:
            high = middle
        else:
            low = middle + 1
    return grid[high], chance(name, rows, grid[high])[0]


def run_cell(folder: Path, name: str, mode: str, smoke: bool, jobs: int = 1) -> dict[str, Any]:
    sizing = mode == "sizing"
    stream = f"smoke-{mode}" if smoke else mode
    path = folder / f"{stream}-{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if any((r["cell"], r["mode"], r["replicate"]) != (name, stream, i) for i, r in enumerate(rows)):
        raise ValueError("inconsistent replication stream")
    size = CELLS[name].draws
    target = 2 if smoke else size // 2 if sizing else size
    while True:
        # A chunk is written whole, so a stopped run resumes after its last full chunk.
        with path.open("a", encoding="utf-8") as file, Parallel(n_jobs=jobs) as pool:
            while len(rows) < target:
                chunk = range(len(rows), min(len(rows) + 16 * jobs, target))
                new = pool(delayed(draw)(name, stream, i) for i in chunk)
                file.write("".join(json.dumps(row, default=float) + "\n" for row in new))
                file.flush()
                rows.extend(new)
        if not sizing:
            return summarize(name, rows) if not smoke else dict(counts(rows), smoke=True)
        report = counts(rows)
        if name in CONTROLS:
            # A control keeps its declared size. The design test counts its chance to fail.
            probability, spread = chance(name, rows, size, smoke=smoke)
            return dict(report, provisional=size, pass_chance=probability, relative_spread=spread)
        readings = [r["covered"] for r in rows if r["shown"]]
        if not smoke and (not readings or np.mean(readings) < 0.927):
            return dict(report, diagnose_first=True)
        size = CELLS[name].draws
        probability, spread = chance(name, rows, size, smoke=smoke)
        # Split the aggregate miss budget evenly for sizing.
        share = 0.10 / len(GATED)
        if not smoke:
            size, probability = recommend(name, rows, size, share=share)
        if smoke or 1 - probability <= share or target >= MOST:
            return dict(
                report,
                provisional=size,
                pass_chance=probability,
                relative_spread=spread,
                smoke=smoke,
            )
        target = min(2 * target, MOST)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sizing", "study"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cell", choices=CELLS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--jobs", type=int, default=1, help="processes over the draws of a cell")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    names = GATED if args.mode == "sizing" else tuple(CELLS)
    if args.cell:
        if args.cell not in (*names, *CONTROLS):
            parser.error("cell outside sizing pilot")
        names = (args.cell,)
    results = {}
    for name in names:
        result = run_cell(args.folder, name, args.mode, args.smoke, args.jobs)
        results[name] = result
        print(name, result, flush=True)
        stem = ("smoke-" if args.smoke else "") + args.mode + "-" + name
        (args.folder / f"{stem}.json").write_text(json.dumps(result, default=float, indent=2))
    if names == GATED and all("pass_chance" in r for r in results.values()):
        print("sum of misses", sum(1 - r["pass_chance"] for r in results.values()))


if __name__ == "__main__":
    # Worker processes import ``draw`` by name, which ``__main__`` does not have.
    from tests.diagnostics.x335_fold_covariance import run

    run.main()
