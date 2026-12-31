"""Why log-ratio projections lose intervals in the partial rerun of ``few-cluster-point-estimands``.

The rerun (X392) turned 48 positives below the package's entries red. The earlier record ran at
``871dbf76``, before X319, X336 and X343 withheld coefficients that few clusters, or rows of one
outcome value, decide. This diagnostic separates those changes from X392. It fits the same fresh
draws, 400 of each law and count that holds a red positive, with three versions of the library:

- ``record``: ``871dbf76``, the version of the earlier record.
- ``before``: ``828d34e3``, the last version without X392.
- ``after``: ``42b7b1aa``, the version of the rerun.

``fit`` runs one version, the one on ``PYTHONPATH``::

    PYTHONPATH=CHECKOUT/src:CHECKOUT python run.py fit --version after --output DIR

``read`` joins the three on the draw and writes ``reading.csv``, one row for each estimate of a fit::

    python -m tests.diagnostics.x392_withheld_intervals.run read --output DIR

The draws come from the stream ``x392-diagnosis``, which no study reads. The reading changes no verdict.
It cannot say which of the three earlier changes withheld an interval, because they share one status.
"""

from __future__ import annotations

import argparse
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OPTION = "projection_log_ratio"
STREAM = "x392-diagnosis"
DRAWS = 400
VERSIONS = ("record", "before", "after")
FITS = (
    "tmle_in_sample_known",
    "tmle_stacked_known",
    "tmle_in_sample_estimated",
    "tmle_stacked_estimated",
)
#: Every law and count of the rerun that holds a red positive.
DESIGNS = (
    *((law, 6) for law in ("equal10", "equal10_arms", "equal10_crd", "equal10_share")),
    *((law, 6) for law in ("unequal_arms", "unequal_informative", "unequal_share")),
    *((law, 7) for law in ("equal10_arms", "equal10_share", "unequal_arms")),
    *((law, 7) for law in ("unequal_informative", "unequal_share")),
    *((law, 8) for law in ("equal10_share", "unequal_arms", "unequal_share")),
    ("unequal_share", 9),
)
KEY = ["fit", "law", "clusters", "replicate", "estimand"]
COLUMNS = [*KEY, "estimate", "std_error", "status", "low", "high"]


def _std_error(estimate: Any) -> float:
    """The reported standard error, or the diagnostic one where no interval is reported."""
    for name in ("std_error", "plugin_std_error"):
        try:
            return float(getattr(estimate, name))
        except (AttributeError, TypeError, ValueError):
            continue
    return float("nan")


def one(law: str, clusters: int, replicate: int) -> list[tuple[Any, ...]]:
    """The estimates of the four fits of one draw. A lost fit is one row without an estimand."""
    from tests.studies import few_cluster_point_estimands as study

    warnings.simplefilter("ignore")
    seed = study.draw_seed(law, OPTION, clusters, replicate, STREAM)
    frame = study.draw(law, clusters, OPTION, seed)
    out: list[tuple[Any, ...]] = []
    for fit in FITS:
        key = (fit, law, clusters, replicate)
        try:
            result = study.fit_result(fit, OPTION, law, frame, clusters)
        except (ValueError, np.linalg.LinAlgError) as error:
            out.append((*key, "", np.nan, np.nan, type(error).__name__, np.nan, np.nan))
            continue
        for name, estimate in result.estimates.items():
            shown = bool(estimate.supplies_inference)
            low, high = estimate.ci if shown else (np.nan, np.nan)
            numbers = (float(estimate.psi), _std_error(estimate))
            out.append((*key, name, *numbers, str(estimate.inference), float(low), float(high)))
    return out


def reading(folder: Path) -> pd.DataFrame:
    """One row per estimate of a fit: shown and covering intervals of the three versions."""
    from tests.studies import few_cluster_point_estimands as study

    frames = {}
    for version in VERSIONS:
        frame = pd.DataFrame(
            pickle.loads((folder / f"{version}.pkl").read_bytes()), columns=COLUMNS
        )
        frames[version] = frame.loc[frame["estimand"] != ""].set_index(KEY)
    kept = frames["record"].index
    for frame in frames.values():
        kept = kept.intersection(frame.index)
    summary = pd.read_csv(study.STUDY.artifacts / "properties.csv")
    summary = summary.loc[summary["role"] == "positive"].set_index("cell")
    rows = []
    for (fit, law, clusters, name), index in kept.to_frame(index=False).groupby(
        ["fit", "law", "clusters", "estimand"]
    ):
        at = pd.MultiIndex.from_frame(index[KEY])
        cell = study.cell_name(fit, OPTION, name, law, clusters, study.floor.REFERENCE_ARM)
        truth = float(summary.loc[cell, "truth"])
        now = {version: frame.loc[at] for version, frame in frames.items()}
        shown = {version: frame["low"].notna() for version, frame in now.items()}
        hits = {
            version: (frame["low"] <= truth) & (truth <= frame["high"])
            for version, frame in now.items()
        }
        gone = shown["record"] & ~shown["after"]
        after = now["after"]
        rows.append(
            {
                "fit": fit,
                "estimand": name,
                "law": law,
                "clusters": clusters,
                "red": not bool(summary.loc[cell, "passed"]),
                "draws": len(at),
                **{f"shown_{version}": int(shown[version].sum()) for version in VERSIONS},
                **{f"hits_{version}": int(hits[version].sum()) for version in VERSIONS},
                "withheld_since_record": int(gone.sum()),
                "of_few_deciding_units": int(
                    (after.loc[gone, "status"] == "few_deciding_units_plugin").sum()
                ),
                "lost_by_x392": int((shown["before"] & ~shown["after"]).sum()),
                "gained_by_x392": int((~shown["before"] & shown["after"]).sum()),
                "std_errors_moved_by_x392": int(
                    (
                        now["before"]["std_error"].fillna(-1.0) != after["std_error"].fillna(-1.0)
                    ).sum()
                ),
                "points_moved_by_x392": int((now["before"]["estimate"] != after["estimate"]).sum()),
                "standardized_bias": float(
                    (after["estimate"].mean() - truth) / after["estimate"].std()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "read"))
    parser.add_argument("--version", choices=VERSIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.step == "read":
        reading(args.output).to_csv(HERE / "reading.csv", index=False, lineterminator="\n")
        return
    from joblib import Parallel, delayed

    tasks = [(law, count, draw) for draw in range(DRAWS) for law, count in DESIGNS]
    done = Parallel(args.jobs, batch_size=8)(delayed(one)(*task) for task in tasks)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{args.version}.pkl").write_bytes(pickle.dumps([r for d in done for r in d]))


if __name__ == "__main__":
    main()
