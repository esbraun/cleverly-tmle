"""Probes of the one-pass DR-TMLE projection behind the third ``projection-methods`` run.

:data:`ROWS` (``projection_methods_rerun.parquet``) holds one row per draw and coefficient of the
probes in :data:`PROBES`, fitted by the study's own
:func:`~tests.studies.projection_methods.fit_group` on streams that no declared run reads.  The
design test reads every pass probability of the third run from these rows, refits the first draw of
each probe against its rows, and compares the committed pilot summary of ``dr_known_three_4k``
with them.  A declared run does not read this file.

Run from the repository root with ``OMP_NUM_THREADS=1``::

    python -m tests.studies.projection_methods_rerun --jobs 4

The replicate rows of a run hold the plug-in standard error of every draw, also of a draw whose
interval the fit withholds, so the gated coverage is that of the plug-in interval.  After a
declared run, ``--issued`` fits the calibration draws again and writes :data:`ISSUED`: how many
intervals each coefficient withholds and why, and the coverage of the intervals a user gets.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cleverly._inference_status import supplies_inference
from tests.studies import projection_methods as study
from tests.studies import projection_methods_properties as properties

ROWS = Path(__file__).with_name("projection_methods_rerun.parquet")
ISSUED = Path(__file__).with_name("projection_methods_issued.csv")

#: The stream and the number of draws of each group's probe, from draw 0.
PROBES: dict[str, tuple[str, int]] = {
    "dr_slow_64k": ("ladder_probe", 1_000),
    "dr_slow_16k": ("ladder_probe", 1_000),
    "dr_slow_4k": ("ladder_probe", 2_400),
    "dr_known_4k": ("pilot", 10_000),
    study.THREE: ("pilot", 10_000),
    "dr_glm_4k": ("glm4k_probe", 5_000),
    "dr_both_4k": ("smoke", 1_500),
}

#: The bytes of the probe files. Commit ``f35641e0`` is the last that changed a fit of
#: the library before they ran and before the declared run.
DIGESTS: dict[str, str] = {
    "tests/studies/projection_methods_rerun.parquet": (
        "25f98d6e19fbf6ee88d52519266a06d4e0560f14f9ab5c669ac1871e6cc78368"
    ),
    "tests/studies/dr_known_three_4k/summary.csv": (
        "3bd2de380a04f6019fdae8dce7ce5a383a0f158dafb4abf9b46e7f661865aa57"
    ),
    "tests/studies/dr_known_three_4k/correlations.csv": (
        "213404bd461b29643c4985b6e6ff4f044667453a8b1791ea8ee32c54da0cbe56"
    ),
}

COLUMNS = (
    "group",
    "stream",
    "replicate",
    "term",
    "estimate",
    "truth",
    "std_error",
    "inference",
    "inflated_se",
)


def probe_rows(label: str, stream: str, replicate: int) -> list[dict[str, Any]]:
    """One draw of a group on ``stream``: a row per coefficient, with the interval's status."""
    group = study.GROUP_BY_LABEL[label]
    seed = properties.sample_seed(label, replicate, stream)
    frame, truths = study.draw_from_seed(label, group.n, seed)
    fold = properties.fold_seed(label, replicate, stream)
    fitted = study.fit_group(group, frame, random_state=fold)
    inflated = fitted["controls"].get("inflated_se", {})
    return [
        {
            "group": label,
            "stream": stream,
            "replicate": replicate,
            "term": term,
            "estimate": float(estimate.psi),
            "truth": float(truths[group.name(term)]),
            "std_error": float(estimate.plugin_std_error),
            "inference": str(estimate.inference),
            "inflated_se": inflated.get(term, math.nan),
            "covered": estimate.plugin_interval[0]
            <= truths[group.name(term)]
            <= estimate.plugin_interval[1],
        }
        for term, estimate in fitted["estimates"].items()
    ]


def summary(rows: pd.DataFrame, *, se: str = "std_error") -> pd.DataFrame:
    """Each coefficient's SE ratio, standardized bias and coverage, with their errors.

    The error of the SE ratio is the delta-method one from the draws, which allows an SE that
    varies with the estimate and errors with heavy tails.  The coverage is that of the normal
    quantile.  A fit that few rows decide reads a Student ``t``, which is wider, so the study's
    coverage is this one or higher.
    """
    out = []
    for (group, term), cell in rows.groupby(["group", "term"], sort=False):
        error = (cell["estimate"] - cell["truth"]).to_numpy()
        width = cell[se].to_numpy()
        draws, sd = len(error), float(error.std(ddof=1))
        ratio = float(width.mean()) / sd
        centred = (error - error.mean()) / sd
        influence = ratio * (width / width.mean() - 1.0 - (centred**2 - 1.0) / 2.0)
        bias = float(error.mean()) / sd
        out.append(
            {
                "group": group,
                "term": term,
                "draws": draws,
                "se_ratio": ratio,
                "se_ratio_se": float(influence.std(ddof=1)) / math.sqrt(draws),
                "standardized_bias": bias,
                "standardized_bias_se": math.sqrt((1.0 + bias**2 / 2.0) / draws),
                "coverage": float(np.mean(np.abs(error) <= study.CRITICAL * width)),
            }
        )
    return pd.DataFrame(out).set_index(["group", "term"])


def issued(jobs: int) -> pd.DataFrame:
    """Per calibration coefficient: the draws, the withheld intervals by status, the coverage.

    ``covered_issued`` is the coverage among reported intervals, and ``issued_and_covered`` counts
    a withheld interval as a miss.
    """
    keys = [
        (label, group.stream, r)
        for label, group in study.GROUP_BY_LABEL.items()
        if group.arms
        for r in range(group.replicates)
    ]
    done = Parallel(n_jobs=jobs)(delayed(probe_rows)(*key) for key in keys)
    rows = pd.DataFrame([row for part in done for row in part])
    rows["issued"] = rows["inference"].map(supplies_inference)
    out = []
    for (group, term), cell in rows.groupby(["group", "term"], sort=False):
        held = cell.loc[~cell["issued"], "inference"].value_counts().sort_index()
        out.append(
            {
                "group": group,
                "term": term,
                "draws": len(cell),
                "withheld": int((~cell["issued"]).sum()),
                "statuses": "; ".join(f"{name}: {count}" for name, count in held.items()),
                "covered_plugin": float(cell["covered"].mean()),
                "covered_issued": float(cell.loc[cell["issued"], "covered"].mean()),
                "issued_and_covered": float((cell["issued"] & cell["covered"]).mean()),
            }
        )
    return pd.DataFrame(out)


def main(jobs: int) -> None:
    """Fit every probe and write :data:`ROWS`."""
    keys = [(label, stream, r) for label, (stream, draws) in PROBES.items() for r in range(draws)]
    done = Parallel(n_jobs=jobs)(delayed(probe_rows)(*key) for key in keys)
    rows = pd.DataFrame([row for part in done for row in part]).loc[:, list(COLUMNS)]
    rows.to_parquet(ROWS, index=False, compression="zstd")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--issued", action="store_true")
    arguments = parser.parse_args()
    if arguments.issued:
        issued(arguments.jobs).to_csv(ISSUED, index=False, lineterminator="\n")
    else:
        main(arguments.jobs)
