r"""The reading of X94 S-c from its committed draws: the joint learner's interval is conservative.

S-c (:mod:`tests.studies.deep_ltmle_crossfit`) was piloted and extended to 1,600 draws at
n = 2,000 and T = 5 (:mod:`tests.studies.deep_ltmle_crossfit_pilot`, parts under
``tests/canonical/deep_ltmle_crossfit/pilot/n2000``), and a confirming arm ran on the first 120 of
those draws (:mod:`tests.studies.deep_ltmle_crossfit_confirm`, parts under
``.../confirm/n2000``).  The declared property run did not follow (Eric, 2026-12-02): J, the
default joint fit, reports an SE 8 to 16% above its spread, beyond the conservative reading of
the study guide, so no outcome of that run gives the joint fit a calibrated row, and joint fits
read ``experimental``.

This module reads the committed draws into two tables that the documents quote:

* ``reading.csv``: per arm and target over the 1,600 pilot draws, the SE ratio (mean SE over the
  SD of the estimates), the median SE over the SD, a 99% bootstrap interval of the SE ratio
  (:data:`BOOTSTRAP` resamples of draws, seed :data:`BOOTSTRAP_SEED`), coverage with its exact
  99% interval, bias, failed fits, and for each mutation control the paired shift against its
  host in Monte Carlo SEs (``shift_z``).
* ``confirm-reading.csv``: the same SE-ratio and coverage columns for J and JG over the confirming
  draws, and ``max_gap``, the largest absolute gap between the refitted J and the committed J.

``python -m tests.diagnostics.x94_sc.reading`` rewrites both; ``tests/unit/test_x94_sc_reading.py``
recomputes them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cleverly.utils.quantiles import beta_quantile
from tests.studies import deep_ltmle_crossfit as study
from tests.studies import deep_ltmle_crossfit_confirm as confirm
from tests.studies import deep_ltmle_crossfit_pilot as pilot

HERE = Path(__file__).resolve().parent
READING = HERE / "reading.csv"
CONFIRM_READING = HERE / "confirm-reading.csv"
BOOTSTRAP = 2_000
BOOTSTRAP_SEED = 2026120294
LEVEL = 0.99
COLUMNS = (
    "arm",
    "target",
    "draws",
    "failed",
    "se_ratio",
    "se_ratio_lower",
    "se_ratio_upper",
    "median_se_ratio",
    "coverage",
    "coverage_lower",
    "coverage_upper",
    "bias",
    "shift_z",
)


def _exact(covered: int, trials: int) -> tuple[float, float]:
    alpha = 1.0 - LEVEL
    lower = 0.0 if covered == 0 else float(beta_quantile(alpha / 2, covered, trials - covered + 1))
    upper = (
        1.0
        if covered == trials
        else float(beta_quantile(1 - alpha / 2, covered + 1, trials - covered))
    )
    return lower, upper


def _ratio_interval(
    estimate: np.ndarray, se: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    index = rng.integers(0, len(estimate), size=(BOOTSTRAP, len(estimate)))
    ratios = se[index].mean(axis=1) / estimate[index].std(axis=1, ddof=1)
    alpha = 1.0 - LEVEL
    lower, upper = np.quantile(ratios, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper)


def summarize(rows: pd.DataFrame, *, shifts: bool) -> pd.DataFrame:
    """One row per arm and target of ``rows``; see the module docstring."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    wide = rows.pivot_table(index=["replicate", "target"], columns="arm", values="estimate")
    out = []
    for (arm, target), group in rows.groupby(["arm", "target"], sort=True):
        fitted = group[group["estimate"].notna()].sort_values("replicate")
        estimate = fitted["estimate"].to_numpy(float)
        se = fitted["std_error"].to_numpy(float)
        sd = float(np.std(estimate, ddof=1))
        covered = int(fitted["covered"].sum())
        lower, upper = _ratio_interval(estimate, se, rng)
        cover_lower, cover_upper = _exact(covered, len(fitted))
        shift = np.nan
        if shifts and arm in study.CONTROL_BASE:
            paired = (wide[arm] - wide[study.CONTROL_BASE[arm]]).xs(target, level="target").dropna()
            shift = float(paired.mean() / (paired.std(ddof=1) / np.sqrt(len(paired))))
        out.append(
            {
                "arm": arm,
                "target": target,
                "draws": len(group),
                "failed": int(group["estimate"].isna().sum()),
                "se_ratio": float(se.mean() / sd),
                "se_ratio_lower": lower,
                "se_ratio_upper": upper,
                "median_se_ratio": float(np.median(se) / sd),
                "coverage": covered / len(fitted),
                "coverage_lower": cover_lower,
                "coverage_upper": cover_upper,
                "bias": float(estimate.mean() - fitted["truth"].iloc[0]),
                "shift_z": shift,
            }
        )
    return pd.DataFrame(out, columns=list(COLUMNS))


def pilot_reading() -> pd.DataFrame:
    rows = pilot.load_rows()
    pilot.check_rows(rows)
    return summarize(rows, shifts=True)


def confirm_reading() -> pd.DataFrame:
    paths = sorted((confirm.CONFIRM_HOME / f"n{study.PRIMARY_N}").glob("part-r*.csv.gz"))
    rows = pd.concat([pd.read_csv(path) for path in paths])
    committed = pilot.load_rows()
    keys = ["replicate", "arm", "target"]
    refit = rows[rows["arm"] == "J"].merge(committed, on=keys, suffixes=("", "_pilot"))
    expected = rows["replicate"].nunique() * len(study.TARGETS)
    if len(refit) != expected:
        raise RuntimeError(f"the J refit pairs {len(refit)} rows with the pilot, not {expected}")
    if not refit["estimate"].notna().all():
        raise RuntimeError("a J refit failed, so its gap to the pilot cannot be read")
    table = summarize(rows, shifts=False).drop(columns=["shift_z"])
    table["max_gap"] = float((refit["estimate"] - refit["estimate_pilot"]).abs().max())
    return table


def main() -> None:
    pilot_reading().to_csv(READING, index=False)
    confirm_reading().to_csv(CONFIRM_READING, index=False)


if __name__ == "__main__":
    main()
