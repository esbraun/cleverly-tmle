"""Why ``hazard_fitted__ey0_t1__auto`` of ``outcome-floor-targeting`` is red.

The interval of the untreated risk at the first visit is too short: an SE ratio of .949 and a coverage of
.9275 in 6,400 declared samples. Two readings on fresh seeds separate the floor, the fit and the events.

``oracle``
    The mean of the efficient influence curve at the true hazard and the true propensity, with the
    standard deviation of the curve as its standard error. Nothing is fitted and nothing is clipped, so a
    short interval here is a property of the law and the size. It also counts the first-visit events
    of an arm, raw and effective (the squared sum of their weights over the sum of squares).
``fits``
    The declared fit at 20,000 rows under three floors on the same samples, and at 80,000 rows. The
    pair at 1e-9 clips nothing, so a difference from it is the work of the floor.

``python -m tests.diagnostics.x337_outcome_floor.red_cell --output DIR --part PART`` writes
``red-cell-oracle.csv`` in about two minutes on four cores, or ``red-cell-fits.csv`` and
``red-cell-floors.csv`` in about 35. The committed copies stand beside this module.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tests.studies import outcome_floor_targeting as study
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import ratio_intervals
from tests.studies.outcome_floor_targeting_law import Survival, _covariate, expit

ORACLE_SEED: Final[int] = 777
FITS_SEED: Final[int] = 888
#: Rows and samples of each oracle reading.
ORACLE: Final[tuple[tuple[int, int], ...]] = ((20_000, 20_000), (80_000, 8_000), (320_000, 3_000))
#: Rows, samples and floors of each reading of the declared fit.
FITS: Final[tuple[tuple[int, int, tuple[str, ...]], ...]] = (
    (20_000, 300, (study.AUTO, study.TINY, study.FIXED)),
    (80_000, 1_600, (study.AUTO,)),
)
Z: Final[float] = 1.959963984540054
CELL: Final[study.Cell] = study.CELLS["hazard_fitted"]


def oracle_sample(n: int, index: int) -> list[dict[str, Any]]:
    """Both first-visit risks of one sample at the true nuisances."""
    law = CELL.law
    assert isinstance(law, Survival)
    rng = np.random.default_rng([ORACLE_SEED, n, index])
    w = _covariate(n, rng)
    share = expit(w)
    a = rng.random(n) < share
    y = rng.random(n) < law.hazard(1, a, w)
    rows = []
    for arm, name in ((1, "ey1_t1"), (0, "ey0_t1")):
        risk = law.hazard(1, arm, w)
        weight = (a == arm) / (share if arm else 1.0 - share)
        curve = weight * (y - risk) + risk
        weights = weight[y & (a == arm)]
        rows.append(
            {
                "target": name,
                "n": n,
                "floor": "none",
                "estimate": curve.mean(),
                "std_error": curve.std() / n**0.5,
                "events": len(weights),
                "effective": weights.sum() ** 2 / max(float((weights**2).sum()), 1e-300),
            }
        )
    return rows


def fitted_sample(n: int, index: int, floors: tuple[str, ...]) -> list[dict[str, Any]]:
    """Every risk of one sample under each floor."""
    warnings.filterwarnings("ignore")
    frame = CELL.law.draw(n, np.random.default_rng([FITS_SEED, n, index]))
    events = {f"ey{arm}": int(((frame["a"] == arm) & (frame["y1"] == 1)).sum()) for arm in (0, 1)}
    return [
        {
            "target": target,
            "n": n,
            "floor": floor,
            "index": index,
            "estimate": row["estimate"],
            "std_error": row["std_error"],
            "events": events.get(target[:3], np.nan),
        }
        for (target, floor), row in study.fit_sample(CELL, frame, floors).items()
    ]


def covers(target: str, estimate: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Whether the 95% interval of each row holds the truth: on the logit scale for a risk."""
    truth = CELL.truths[target]
    if target.startswith("ate"):
        return np.asarray(np.abs(estimate - truth) <= Z * error)
    gap = np.abs(np.log(estimate / (1 - estimate)) - np.log(truth / (1 - truth)))
    return np.asarray(gap <= Z * error / (estimate * (1 - estimate)))


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """The calibration of each target, size and floor, with 99% intervals."""
    out = []
    for (n, floor, target), own in rows.groupby(["n", "floor", "target"], sort=False):
        estimate, error = own["estimate"].to_numpy(float), own["std_error"].to_numpy(float)
        ratio = ratio_intervals(own, replicates=2_000, confidence_level=0.99, seed=ORACLE_SEED)
        covered = int(covers(target, estimate, error).sum())
        limits = clopper_pearson(covered, len(own), confidence_level=0.99)
        row = {
            "target": target,
            "n": n,
            "floor": floor,
            "samples": len(own),
            "se_ratio": error.mean() / estimate.std(ddof=1),
            "se_ratio_low": ratio["se_ratio"].low,
            "se_ratio_high": ratio["se_ratio"].high,
            "coverage": covered / len(own),
            "coverage_low": limits.low,
            "coverage_high": limits.high,
        }
        row |= {name: own[name].mean() for name in ("events", "effective") if name in own}
        out.append(row)
    return pd.DataFrame(out)


def floor_effect(rows: pd.DataFrame) -> pd.DataFrame:
    """The largest difference of a floor from ``auto`` on the same samples, in standard errors."""
    sizes = rows.loc[rows.groupby("n")["floor"].transform("nunique") > 1]
    wide = sizes.pivot_table(
        index=["target", "index"], columns="floor", values=["estimate", "std_error"]
    )
    own = wide["std_error"][study.AUTO]
    out = []
    for floor in (study.TINY, study.FIXED):
        gap = (wide["estimate"][floor] - wide["estimate"][study.AUTO]).abs() / own
        change = (wide["std_error"][floor] / own - 1).abs()
        for target in dict.fromkeys(sizes["target"]):
            out.append(
                {
                    "target": target,
                    "floor": floor,
                    "samples": len(gap[target]),
                    "largest_estimate_change": gap[target].max(),
                    "largest_std_error_change": change[target].max(),
                }
            )
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Diagnose the red cell of outcome-floor-targeting."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--part", choices=("oracle", "fits"), required=True)
    known = parser.parse_args()
    known.output.mkdir(parents=True, exist_ok=True)
    tasks: list[Any]
    if known.part == "oracle":
        tasks = [delayed(oracle_sample)(n, i) for n, count in ORACLE for i in range(count)]
    else:
        tasks = [delayed(fitted_sample)(n, i, f) for n, count, f in FITS for i in range(count)]
    drawn = Parallel(known.jobs)(tasks)
    rows = pd.DataFrame([row for sample in drawn for row in sample])
    summary(rows).to_csv(known.output / f"red-cell-{known.part}.csv", index=False)
    if known.part == "fits":
        floor_effect(rows).to_csv(known.output / "red-cell-floors.csv", index=False)


if __name__ == "__main__":
    main()
