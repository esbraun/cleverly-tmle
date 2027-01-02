"""The sizing pilot of ``learned-rule-fold-covariance``: fresh package fits of every gated setting.

A pilot, not a result. It fits each gated setting of
:mod:`tests.studies.learned_rule_fold_covariance` on draws that no declared run reads, and
:func:`summarize` writes ``learned_rule_fold_covariance_pilot.csv``, one row per
cell those settings feed:

- ``draws`` and ``covered``, the binomial count behind the coverage, and ``failed``, the draws
  whose fit or check raised;
- ``se_ratio``, the mean reported standard error over the SD of the error, and
  ``log_ratio_sd``, the SD of one draw's contribution to its logarithm, so that the standard error
  of the logarithm at ``R`` draws is ``log_ratio_sd / sqrt(R)``;
- ``standardized_bias``, ``curve_coverage`` and ``copied_share``, and the mean CPU ``seconds`` of
  one draw of the setting.

``tests/unit/test_learned_rule_fold_covariance_design.py`` reads the file and computes each cell's
chance to pass at the declared count, with the pilot's own error averaged in.

The pilot fits :data:`PILOT_DRAWS` draws of each setting under :data:`PILOT_SEED`. It writes parts
of :data:`CHUNK` draws, each complete once it exists, so a stopped run resumes, and ``--shard i/k``
takes every ``k``-th part::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.learned_rule_fold_covariance_pilot --parts <dir> --jobs 4 --shard 1/4
    python -m tests.studies.learned_rule_fold_covariance_pilot --parts <dir> --summarize
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from dataclasses import replace
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cleverly.utils.quantiles import beta_quantile
from tests.studies import _learned_rule_fold_covariance_law as law
from tests.studies import learned_rule_fold_covariance as study
from tests.studies import learned_rule_fold_covariance_properties as properties
from tests.studies.evidence.registry import ROOT
from tests.studies.evidence.seeds import stream_seed

#: The pilot's seed, distinct from the record's.
PILOT_SEED = 20332083
PILOT_RECORD = replace(study.STUDY, seed=PILOT_SEED, resampling_seed=PILOT_SEED + 1)

#: The draws of each gated setting. The settings whose coverage sits closest to the floor in the
#: numpy pilots take 12,000: with 4,000, the pilot's own error alone gives them a chance of about
#: 0.05 each to miss at any declared count. The EP rule costs 20 CPU-seconds a fit.
PILOT_DRAWS = {
    setting: {
        "ep_learner": 1_500,
        "no_effect": 12_000,
        "weak_effect": 12_000,
        "constant_effect": 12_000,
        "no_effect_500_rows": 12_000,
    }.get(setting, 8_000)
    for setting, family in study.FAMILY_OF.items()
    if family not in study.REPORTED
}

#: The draws of one part.
CHUNK = 25

PILOT_CSV = Path(__file__).with_name("learned_rule_fold_covariance_pilot.csv")
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
KEPT = [
    "property",
    "cell",
    "replicate",
    "truth",
    "estimate",
    "std_error",
    "covered",
    "curve_std_error",
    "copied",
    "withheld",
    "setting",
    "seconds",
    "error",
]


def sample_seed(setting: str, replicate: int) -> int:
    """The pilot's sample seed of one draw."""
    return stream_seed(PILOT_RECORD, "pilot_sample", setting, replicate)


def fold_seed(setting: str, replicate: int) -> int:
    """The pilot's fold seed of one draw."""
    return stream_seed(PILOT_RECORD, "pilot_folds", setting, replicate)


def parts(shard: tuple[int, int] = (1, 1)) -> list[tuple[str, int]]:
    """The ``(setting, first draw)`` of every part of one shard."""
    every = [
        (setting, start)
        for setting, draws in PILOT_DRAWS.items()
        for start in range(0, draws, CHUNK)
    ]
    return every[shard[0] - 1 :: shard[1]]


@cache
def code_version() -> str:
    """The git ids of the package and of the study's law, which every part must share."""
    names = ("src/cleverly", "tests/studies/_learned_rule_fold_covariance_law.py")
    out = subprocess.run(
        ["git", "rev-parse", *(f"HEAD:{name}" for name in names)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return "-".join(line[:12] for line in out.stdout.split())


def part_path(directory: Path, setting: str, start: int) -> Path:
    """Where one part is kept."""
    return directory / f"{setting}-{start:05d}.parquet"


def fit_part(task: tuple[Path, str, int]) -> str:
    """Fit one part and write its rows, unless it exists.

    A draw whose fit or check raises writes a row for each of its cells with the error and no
    numbers, so it counts as failed, as it does in the declared run.
    """
    directory, setting, start = task
    path = part_path(directory, setting, start)
    if path.exists():
        return path.name
    stop = min(start + CHUNK, PILOT_DRAWS[setting])
    rows = []
    for replicate in range(start, stop):
        clock = time.process_time()
        frame = law.draw(law.CELLS[setting], sample_seed(setting, replicate))
        try:
            fitted = law.measured(law.CELLS[setting], frame, fold_seed(setting, replicate))
        except Exception as error:
            rows += [
                {"setting": setting, "replicate": replicate, "error": repr(error)}
                | dict(zip(("property", "cell"), name.split("/"), strict=True))
                for name in properties.cells_of(setting)
            ]
            continue
        seconds = time.process_time() - clock
        rows += [
            row | {"setting": setting, "seconds": seconds, "error": ""}
            for row in properties.draw_rows(setting, fitted, (replicate, PILOT_DRAWS[setting]))
        ]
    out = pd.DataFrame(rows).reindex(columns=KEPT).assign(code=code_version())
    temporary = path.with_suffix(".tmp")
    out.to_parquet(temporary, index=False)
    os.replace(temporary, path)
    return path.name


def read_cell(group: pd.DataFrame) -> dict[str, float]:
    """The pilot reading of one cell's rows, over the draws that did not fail."""
    failed = int((group["error"] != "").sum())
    group = group.loc[group["error"] == ""]
    error = (group["estimate"] - group["truth"]).to_numpy(dtype=float)
    spread = float(np.std(error, ddof=1))
    std_error = group["std_error"].to_numpy(dtype=float)
    centred = error - error.mean()
    contribution = std_error / std_error.mean() - centred**2 / (2.0 * np.mean(centred**2))
    half = law.base.CRITICAL * group["curve_std_error"].to_numpy(dtype=float)
    return {
        "draws": len(group),
        "failed": failed,
        "covered": int(group["covered"].sum()),
        "coverage": float(group["covered"].mean()),
        "se_ratio": float(std_error.mean() / spread),
        "log_ratio_sd": float(np.std(contribution, ddof=1)),
        "standardized_bias": float(error.mean() / spread),
        "curve_coverage": float(
            np.mean(
                (np.abs(error) <= half + law.COPIED_TOLERANCE) & (group.get("withheld", 0) == 0)
            )
        ),
        "copied_share": float(group["copied"].mean()),
        **({"withheld_count": int(group["withheld"].sum())} if "withheld" in group else {}),
        "seconds": float(group["seconds"].mean()),
    }


def summarize(directory: Path) -> pd.DataFrame:
    """The reading of every cell, from a complete set of parts.

    Raises
    ------
    FileNotFoundError
        When a part is missing.
    ValueError
        When the parts ran different code.
    """
    missing = [part for part in parts() if not part_path(directory, *part).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} parts are missing, the first {missing[0]}")
    batches = [pd.read_parquet(part_path(directory, *part)) for part in parts()]
    if len({"withheld" in batch for batch in batches}) > 1:
        raise ValueError("mixed pilot schemas")
    rows = pd.concat(batches)
    if rows["code"].nunique() != 1:
        raise ValueError(f"the parts ran different code: {sorted(rows['code'].unique())}")
    return pd.DataFrame(
        [
            {"property": family, "cell": cell, **read_cell(group)}
            for (family, cell), group in rows.groupby(["property", "cell"], sort=True)
        ]
    )


def chance_to_pass(row: pd.Series, draws: int) -> float:
    """The chance that one gated cell passes at ``draws``, with the pilot's own error averaged in.

    A withheld draw is a miss for the floor and is left out of the upper end, as in the gates. The
    pilot's withheld share is held fixed.

    Parameters
    ----------
    row : Series
        The cell's row of :data:`PILOT_CSV`.
    draws : int
        The declared draws of the cell.

    Returns
    -------
    float
        The chance that the coverage leg passes, from the beta-binomial law of the declared count
        given the pilot's, less the chance that the SE-ratio leg misses, from the normal law of
        the logarithm of the ratio. The two misses are added, so the value is a lower bound.
    """
    family, cell = str(row["property"]), str(row["cell"])
    floor, ceiling = study.STUDY.margins.calibration_coverage
    low, high = np.log(study.STUDY.margins.calibration_se_ratio)
    level = 1.0 - study.STUDY.margins.confidence_level
    counts = np.arange(draws + 1)
    lower = beta_quantile(level / 2, np.maximum(counts, 1e-9), draws - counts + 1)
    issued = draws * (1.0 - float(row.get("withheld_count", 0)) / float(row["draws"]))
    upper = beta_quantile(1 - level / 2, counts + 1, np.maximum(issued - counts, 1e-9))
    ratio = study.reads_se_ratio(family, cell)
    passes = lower >= floor
    if family == study.SETTLED:
        passes &= upper <= ceiling
    if family == study.NECESSITY:
        passes = np.ones(draws + 1, dtype=bool) if ratio else upper < floor
    missed = float(row["draws"] - row["covered"])
    predicted = stats.betabinom(draws, row["covered"] + 0.5, missed + 0.5)
    chance = float(predicted.pmf(counts)[passes].sum())
    if ratio:
        spread = float(row["log_ratio_sd"])
        half = stats.norm.ppf(1 - level / 2) * spread / np.sqrt(draws)
        law_of = stats.norm(np.log(row["se_ratio"]), spread * np.sqrt(1 / draws + 1 / row["draws"]))
        if family == study.NECESSITY:
            chance -= float(law_of.cdf(high + half))
        else:
            chance -= 1.0 - float(max(law_of.cdf(high - half) - law_of.cdf(low + half), 0.0))
    return max(chance, 0.0)


def main() -> None:
    """Fit one shard's parts, or summarize them all."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--shard", default="1/1")
    parser.add_argument("--summarize", action="store_true")
    arguments = parser.parse_args()
    if arguments.summarize:
        summarize(arguments.parts).to_csv(
            PILOT_CSV, index=False, float_format="%.6g", lineterminator="\n"
        )
        return
    unset = [name for name in THREAD_VARIABLES if os.environ.get(name) != "1"]
    if unset:
        raise SystemExit(f"refused: set {', '.join(unset)} to 1")
    index, total = (int(piece) for piece in arguments.shard.split("/"))
    arguments.parts.mkdir(parents=True, exist_ok=True)
    tasks = [(arguments.parts, *part) for part in parts((index, total))]
    start = time.time()
    with Pool(arguments.jobs, maxtasksperchild=20) as pool:
        for done, name in enumerate(pool.imap_unordered(fit_part, tasks), start=1):
            print(f"{done}/{len(tasks)} {name} {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
