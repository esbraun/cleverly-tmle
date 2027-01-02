"""The SE-ratio pilot of the ``learned-rule-ep-declared`` study (plan 5.2; design review S2).

A pilot, not a result: it fixes the SE ratios that each arm's calibration ``R`` is computed
from, before the declared run.  Each gated calibration cell is fitted :data:`REPLICATES` times
on the ``pilot`` stream of :data:`tests.studies.learned_rule_ep_declared.STREAMS`, whose sample
labels (``pilot_sample``) and fold labels (``pilot_fold_partition``) are disjoint from the
declared run's, through the declared run's own row path
(:func:`~tests.studies.learned_rule_ep_declared_properties.generate_property_rows`).  Every
pilot replicate refits and compares its fold rules (:func:`~tests.studies.learned_rule_ep_declared.verified`).

The committed output is :data:`PILOT_CSV`, one row per gated cell with its SE ratio, the
ratio's bootstrap standard error, the coverage and the standardized bias.  Every cell draws its
own samples, so the cells' errors are independent and the label correlations are the identity.
:func:`declared_replicates` returns X32a's ``R`` of each arm
(:func:`tests.studies.repeated_sizing.calibration_replicates`) at a family-wise pass of
:data:`ARM_FAMILY_PASS` per arm, so the two arms together reach 0.95, which the declaration commit
was to write into :data:`tests.studies.learned_rule_ep_declared.BUDGETED_R` where larger.  The
pilot is written by::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    python -m tests.studies.learned_rule_ep_declared_pilot --raw <scratch dir> --jobs 16

which keeps the raw rows in ``<scratch dir>/pilot-rows.parquet`` and writes the CSV.  The
first pilot alone gave no budget up to 50,000 replications (its two or three cells per arm
inflate the heterogeneity bound).  A second pilot on the independent ``pilot_2`` stream is
pooled with it, and the CSV then summarizes both::

    python -m tests.studies.learned_rule_ep_declared_pilot --raw <scratch dir> --jobs 16 \\
        --stream pilot_2 --pool tests/studies/learned_rule_ep_declared_pilot/pilot-rows.parquet
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import learned_rule_ep_declared as study
from tests.studies import learned_rule_ep_declared_properties as properties
from tests.studies import repeated_sizing
from tests.studies.evidence.seeds import stream_seed

#: The stream the pilot draws from.
STREAM = "pilot"

#: Draws of each gated cell (plan 5.2).
REPLICATES = study.PILOT_DRAWS

#: Bootstrap resamples of each ratio's standard error.
BOOTSTRAP = 400

#: Each arm's family-wise pass: the two arms are sized separately, so each takes the square
#: root of the study's 0.95, and the two together pass with probability at least 0.95.
ARM_FAMILY_PASS = repeated_sizing.FAMILY_WISE_PASS ** (1 / len(study.CURVES))

#: The committed summary.
PILOT_CSV = Path(__file__).with_name("learned_rule_ep_declared_pilot.csv")

COLUMNS = ("cell", "arm", "replicates", "se_ratio", "se_ratio_se", "coverage", "standardized_bias")


def pilot_rows(
    *,
    replicates: int = REPLICATES,
    n_jobs: int = STUDY_JOBS,
    cells: Sequence[str] | None = None,
    stream: str = STREAM,
) -> pd.DataFrame:
    """Fit the pilot draws of each gated cell on a pilot stream."""
    if stream not in study.PILOT_STREAMS:
        raise ValueError(f"{stream!r} is not a pilot stream ({study.PILOT_STREAMS})")
    return properties.generate_property_rows(
        n_jobs=n_jobs,
        budget=replicates,
        stream=stream,
        cells=tuple(cells or study.POSITIVE_CELLS),
    ).assign(stream=stream)


def pooled(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The pilot rows of independent pilot streams, pooled; a stream may appear once."""
    rows = pd.concat(frames, ignore_index=True)
    streams = [str(s) for frame in frames for s in frame["stream"].unique()]
    if len(streams) != len(set(streams)) or not set(streams) <= set(study.PILOT_STREAMS):
        raise ValueError(f"the pooled pilots must be distinct pilot streams: {streams}")
    return rows


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    """The per-cell pilot summary of the gated cells."""
    summary = []
    for cell in study.POSITIVE_CELLS:
        group = rows.loc[(rows["cell"] == cell) & (rows["role"] == "positive")]
        if group.empty:
            continue
        error = group["estimate"].to_numpy(float) - group["truth"].to_numpy(float)
        se = group["std_error"].to_numpy(float)
        sd = float(np.std(error, ddof=1))
        rng = np.random.default_rng(stream_seed(study.STUDY, STREAM, "bootstrap", cell))
        index = rng.integers(0, len(group), (BOOTSTRAP, len(group)))
        resampled = se[index].mean(axis=1) / error[index].std(axis=1, ddof=1)
        summary.append(
            {
                "cell": cell,
                "arm": f"__{cell.rsplit('__', 1)[-1]}",
                "replicates": len(group),
                "se_ratio": float(se.mean() / sd),
                "se_ratio_se": float(resampled.std(ddof=1)),
                "coverage": float(group["covered"].mean()),
                "standardized_bias": float(np.mean(error) / sd),
            }
        )
    result = pd.DataFrame(summary, columns=list(COLUMNS))
    if "withheld" in rows:
        counts = rows.loc[rows["role"] == "positive"].groupby("cell")["withheld"].sum()
        result["withheld_replicates"] = result["cell"].map(counts)
    return result


def independent(labels: Sequence[str]) -> np.ndarray:
    """The label correlations: every cell draws its own samples."""
    return np.eye(len(labels))


def point_reading_pass(summary: pd.DataFrame, replicates: Mapping[str, int]) -> dict[str, float]:
    """Each arm's family pass at ``replicates`` with every cell at its pilot ratio (no spread).

    The declaration's reading where X32a's rule gives no budget
    (:data:`tests.studies.learned_rule_ep_declared.BUDGETED_R`).
    """
    out = {}
    for arm, group in summary.groupby("arm"):
        curve = str(arm).removeprefix("__")
        groups = repeated_sizing.calibration_groups(
            dict(zip(group["cell"], group["se_ratio"], strict=True)),
            int(group["replicates"].min()),
            independent,
        )
        out[curve] = repeated_sizing.calibration_family_pass_probability(
            study.STUDY.margins, replicates[curve], groups, 0.0
        )
    return out


def declared_replicates(summary: pd.DataFrame) -> dict[str, int]:
    """X32a's calibration ``R`` of each arm from the pilot, at :data:`ARM_FAMILY_PASS`."""
    out = {}
    for arm, group in summary.groupby("arm"):
        out[str(arm).removeprefix("__")] = repeated_sizing.calibration_replicates(
            study.STUDY.margins,
            dict(zip(group["cell"], group["se_ratio"], strict=True)),
            int(group["replicates"].min()),
            independent,
            family_pass=ARM_FAMILY_PASS,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--cells", nargs="*", default=None)
    parser.add_argument("--stream", default=STREAM, choices=study.PILOT_STREAMS)
    parser.add_argument(
        "--pool", type=Path, nargs="*", default=(), help="raw rows of earlier pilot streams"
    )
    arguments = parser.parse_args()
    arguments.raw.mkdir(parents=True, exist_ok=True)
    rows = pilot_rows(
        replicates=arguments.replicates,
        n_jobs=arguments.jobs,
        cells=arguments.cells,
        stream=arguments.stream,
    )
    name = (
        "pilot-rows.parquet" if arguments.stream == STREAM else f"{arguments.stream}-rows.parquet"
    )
    rows.to_parquet(arguments.raw / name)
    earlier = [pd.read_parquet(path) for path in arguments.pool]
    earlier = [f if "stream" in f else f.assign(stream=STREAM) for f in earlier]
    rows = pooled([*earlier, rows])
    summary = summarize(rows)
    summary.to_csv(PILOT_CSV, index=False, float_format="%.6g")
    print(f"wrote {PILOT_CSV}", flush=True)
    print(f"calibration R from the pilot: {declared_replicates(summary)}", flush=True)


if __name__ == "__main__":
    main()
