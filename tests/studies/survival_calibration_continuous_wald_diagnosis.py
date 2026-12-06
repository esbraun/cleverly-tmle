r"""Why the censored PIT's Wald over-rejects on true curves: a P0 diagnosis (not a registered run).

The P0 oracle part read the shipped test at about 0.055 to 0.057 on law ``C`` at ``n = 2000``
(X131 plan rev 5, section 5 stop rule). This pilot reads the same statistic ``W`` (null-centred
covariance, pseudo-inverse, merged groups, :func:`~cleverly.survival._pit.pit_reading`'s
construction) on oracle draws of ``C``, ``Cc``, ``Ch`` and ``C10`` at ``m = 10`` (and ``m = 20``
on ``C``) under four calibrations:

1. ``chi2``: ``chi^2_r``, as shipped (computed directly since b266f2be7, which leaves the
   results unchanged);
2. ``f``: ``W (n - r) / (r (n - 1))`` against ``F(r, n - r)``, a conservative scaling of the
   null-centred statistic (not Hotelling's conversion, which centres at the mean);
3. ``boot``: a studentized nonparametric bootstrap, :data:`RESAMPLES` row resamples, ``W* = n
   (b* - b)' S*^+ (b* - b)`` with ``S*`` the resample's covariance centred at its own mean ``b*``,
   the same groups and rank rule, ``p = (1 + #{W* >= W}) / (B + 1)``;
4. ``boot_null``: the same with ``S*`` centred at the null widths ``w``.

(1) and (2) read :data:`DRAWS` draws per law; (3) and (4) the first :data:`BOOT_DRAWS` of them.
The draws come from :data:`SEED`, a root no other study or pilot holds. Each record also keeps
``W``, ``r`` and the seconds of each calibration, for the distribution check (mean of ``W``
against ``r``, variance against ``2r``) and the cost to a user.

Run ``python -m tests.studies.survival_calibration_continuous_wald_diagnosis --jobs 4 --output
DIR``; it writes ``DIR/records.parquet`` and :data:`SUMMARY` beside this module.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats

from cleverly.survival import _pit
from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_continuous as study

#: The diagnosis's own seed root.
SEED: Final[int] = 2026120241
DRAWS: Final[int] = 20_000
BOOT_DRAWS: Final[int] = 5_000
RESAMPLES: Final[int] = 499
#: ``law -> merge thresholds`` read.
CASES: Final[dict[str, tuple[int, ...]]] = {"C": (10, 20), "Cc": (10,), "Ch": (10,), "C10": (10,)}
CHUNK: Final[int] = 250
SUMMARY: Final[Path] = Path(__file__).with_name(
    "survival_calibration_continuous_wald_diagnosis.json"
)


def _seed(label: str, law: str, index: int) -> np.random.SeedSequence:
    digest = study._digest("wald-diagnosis", label, law, index)
    return np.random.SeedSequence(entropy=SEED, spawn_key=(digest,))


def merged_contributions(
    before: np.ndarray,
    through: np.ndarray,
    time_: np.ndarray,
    status: np.ndarray,
    grid_end: float,
    run: _pit.Curve,
    m: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Each row's mass in each merged group and the groups' widths, as ``pit_reading`` builds
    them."""
    lo, hi, observed = _pit._intervals(before, through, time_, status, grid_end, run)
    contributions = _pit.interval_bins(lo, hi, study.BINS)
    groups = _pit.merge_groups(_pit._bin_of(lo[observed], study.BINS), study.BINS, m)
    merged = np.stack([contributions[:, a:b].sum(axis=1) for a, b in groups], axis=1)
    widths = np.array([(b - a) / study.BINS for a, b in groups])
    return merged, widths


def _pinv_quadratic(sigma: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``d' sigma^+ d`` for a stack of covariances, keeping eigenvalues above 1e-10 the largest."""
    values, vectors = np.linalg.eigh(sigma)
    top = values.max(axis=-1, keepdims=True)
    keep = values > _pit.EIGEN_TOLERANCE * np.where(top > 0, top, np.inf)
    projected = np.einsum("bij,bi->bj", vectors, d)
    inverse = np.divide(1.0, values, out=np.zeros_like(values), where=keep)
    return np.sum(projected**2 * inverse, axis=-1)


def bootstrap_p(
    merged: np.ndarray, widths: np.ndarray, statistic: float, rng: np.random.Generator
) -> tuple[float, float]:
    """The two studentized bootstrap p-values (own-mean and null centring) of ``statistic``."""
    n = merged.shape[0]
    z = merged[:, :-1] - widths[None, :-1]
    k = z.shape[1]
    zbar = z.mean(axis=0)
    picks = rng.integers(0, n, size=(RESAMPLES, n))
    offsets = (np.arange(RESAMPLES)[:, None] * n + picks).ravel()
    counts = np.bincount(offsets, minlength=RESAMPLES * n).reshape(RESAMPLES, n) / n
    means = counts @ z
    outer = (z[:, :, None] * z[:, None, :]).reshape(n, k * k)
    second = (counts @ outer).reshape(RESAMPLES, k, k)
    own = second - means[:, :, None] * means[:, None, :]
    d = means - zbar[None, :]
    w_own = n * _pinv_quadratic(own, d)
    w_null = n * _pinv_quadratic(second, d)
    return (
        float((1 + np.sum(w_own >= statistic)) / (RESAMPLES + 1)),
        float((1 + np.sum(w_null >= statistic)) / (RESAMPLES + 1)),
    )


def draw_records(law: str, index: int) -> list[dict[str, Any]]:
    """Every reading of one draw: both runs at each ``m`` of the law."""
    frame = laws.draw(
        law, study.N, int(_seed("sample", law, index).generate_state(1, np.uint64)[0])
    )
    time_ = frame["time"].to_numpy(dtype=float)
    status = frame["event"].to_numpy(dtype=int)
    grid_end, arrays = study.oracle_arrays(law, frame)
    rng = np.random.default_rng(_seed("bootstrap", law, index))
    rows = []
    for m in CASES[law]:
        for run in study.RUNS:
            start = time.perf_counter()
            merged, widths = merged_contributions(*arrays[run], time_, status, grid_end, run, m)
            statistic, r, p = _pit.null_wald(merged, widths)
            shipped = time.perf_counter() - start
            n = merged.shape[0]
            row: dict[str, Any] = {
                "law": law,
                "draw": index,
                "m": m,
                "run": run,
                "groups": merged.shape[1],
                "W": statistic,
                "r": r,
                "p_chi2": np.nan if p is None else float(stats.chi2.sf(statistic, r)),
                "p_f": np.nan
                if r == 0
                else float(stats.f.sf(statistic * (n - r) / (r * (n - 1)), r, n - r)),
                "p_boot": np.nan,
                "p_boot_null": np.nan,
                "seconds_shipped": shipped,
                "seconds_boot": np.nan,
            }
            if index < BOOT_DRAWS and r > 0:
                start = time.perf_counter()
                row["p_boot"], row["p_boot_null"] = bootstrap_p(merged, widths, statistic, rng)
                row["seconds_boot"] = time.perf_counter() - start
            rows.append(row)
    return rows


def chunk_records(law: str, first: int, stop: int) -> pd.DataFrame:
    return pd.DataFrame([row for i in range(first, stop) for row in draw_records(law, i)])


def run(output: Path, jobs: int, draws: int = DRAWS) -> pd.DataFrame:
    """Every chunk, checkpointed under ``output/chunks`` and skipped when present."""
    (output / "chunks").mkdir(parents=True, exist_ok=True)
    todo = []
    for law in CASES:
        for first in range(0, draws, CHUNK):
            path = output / "chunks" / f"{law}__{first:05d}.parquet"
            if not path.exists():
                todo.append((law, first, min(first + CHUNK, draws), path))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(chunk_records, law, a, b): path for law, a, b, path in todo}
        for future, path in futures.items():
            future.result().to_parquet(path, index=False)
    frame = pd.concat(
        [pd.read_parquet(p) for p in sorted((output / "chunks").glob("*.parquet"))],
        ignore_index=True,
    )
    frame.to_parquet(output / "records.parquet", index=False)
    return frame


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Rates at 5% per law, ``m``, run and calibration; on ``C`` the distribution check."""
    out: dict[str, Any] = {"seed": SEED, "resamples": RESAMPLES, "cases": {}}
    for (law, m, run_), rows in records.groupby(["law", "m", "run"], sort=True):
        entry: dict[str, Any] = {"draws": len(rows)}
        for column in ("p_chi2", "p_f", "p_boot", "p_boot_null"):
            p = rows[column].dropna().to_numpy()
            k = int(np.sum(p < study.LEVEL))
            low, high = (float(v) for v in study.wilson(k, len(p)))
            entry[column] = {"draws": len(p), "rate": k / len(p), "wilson": [low, high]}
        p = rows["p_chi2"].dropna().to_numpy()
        entry["chi2_rate_01"] = float(np.mean(p < 0.01))
        entry["chi2_rate_10"] = float(np.mean(p < 0.10))
        entry["mean_W"] = float(rows["W"].mean())
        entry["mean_r"] = float(rows["r"].mean())
        entry["var_W"] = float(rows["W"].var())
        entry["two_r"] = float(2 * rows["r"].mean())
        mode = int(rows["r"].mode().iloc[0])
        at = rows.loc[rows["r"] == mode, "W"]
        entry["modal_r"] = {
            "r": mode,
            "share": float(len(at) / len(rows)),
            "mean_W": float(at.mean()),
            "var_W": float(at.var()),
        }
        entry["seconds_shipped_median"] = float(rows["seconds_shipped"].median())
        entry["seconds_boot_median"] = float(rows["seconds_boot"].median())
        out["cases"][f"{law}/m{m}/{run_}"] = entry
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=DRAWS)
    arguments = parser.parse_args(argv)
    records = run(arguments.output, arguments.jobs, arguments.draws)
    summary = summarize(records)
    text = json.dumps(summary, indent=1, sort_keys=True) + "\n"
    if arguments.draws == DRAWS:
        SUMMARY.write_text(text, encoding="utf-8")
    (arguments.output / "summary.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
