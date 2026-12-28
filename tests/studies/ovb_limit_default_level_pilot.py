r"""The sizing pilot of ``ovb-limit-default-level``: what the default strengths change.

A pilot, not a result. The two studies behind the ``ovb_limit`` rows stored 4,000 draws of each
bound end at the measured strengths and none at the default ones. This pilot reads both strengths
on the same draws, so each change is paired: the change in standardized bias
(:math:`\Delta b`, in SDs of the end's error) and the ratio of the two SE ratios (:math:`\rho`).
It reads no change in coverage, whose own error at 400 draws is 0.011.

It also reads how many of its standard errors each limit lies from its center. That multiple is not
always the normal quantile, because a limit follows the interval rule of its estimate. On the logit
scale it also moves with the error, which lowers the coverage of an upper limit. So the pilot stores
the line of the multiple on the studentized error :math:`t`, as ``intercept + slope * t``.

:func:`expected_coverage` then carries the stored draws of an end to the default strengths: it
shifts each stored error by :math:`\Delta b` SDs, scales each stored standard error by
:math:`\rho`, and reads the coverage of a limit at each level's line. The design test pools that
with the pilot's own coverage, which matters for S5 and S7, whose upper ends run close to the gates
and so have more pilot draws. It
(``tests/unit/test_ovb_limit_default_level_design.py``) computes the probability that every gate
passes from those numbers. The draws rise if it is below 0.90; no gate moves.

The samples come from ``stream_seed(STUDY, "pilot_sample", cell, r)`` and the folds from
``"pilot_fold"``, streams that the run does not read. Run it as::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 python -m tests.studies.ovb_limit_default_level_pilot \
        --raw <scratch dir> --jobs <cores> [--cells O1 ...] [--draws 400]
    python -m tests.studies.ovb_limit_default_level_pilot --raw <scratch dir> --summarize
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies import _learned_rule_ovb_limits_law as rules
from tests.studies import (
    learned_rule_ovb_limits,
    learned_rule_ovb_limits_properties,
    ovb_limit_coverage,
    ovb_limit_coverage_properties,
)
from tests.studies import ovb_limit_default_level as study
from tests.studies.evidence.manifest import read_rows, write_csv
from tests.studies.evidence.registry import StudyRecord
from tests.studies.evidence.seeds import replicate_seed, stream_seed

#: The draws of each cell. The upper ends of S7 and of S5 at ``z = 0`` cover least in the stored
#: draws, close to the gates, so their cells read more.
PILOT_DRAWS = {**dict.fromkeys(study.CELLS, 400), "S5": 4_000, "S7": 8_000}
#: The most property draws of a cell that the seed root is checked for, so that a larger run
#: keeps the root and this pilot.
MOST_DRAWS = {**dict.fromkeys(study.CELLS, 24_000), "S5": 40_000, "S7": 80_000}
PILOT_CSV = Path(__file__).with_name("ovb_limit_default_level_pilot.csv")

#: The files with the stored draws of each end at the measured strengths.
STORED = (ovb_limit_coverage.STUDY, learned_rule_ovb_limits.STUDY)


def sample_seed(cell: str, replicate: int) -> int:
    """The sample seed of one pilot draw."""
    return stream_seed(study.STUDY, "pilot_sample", cell, replicate)


#: The cells that draw from one law, with the cells of the two studies that drew from it.
LAWS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "response": (("O1",), ("O1",)),
    "mediated": (("O2",), ("O2",)),
    "complete": (("O3", "O4"), ("O3", "O4")),
    "shift": (("O5",), ("O5",)),
    "non_exceptional": (
        ("S1", "S2", "S3", "S6", "S7"),
        ("S1", "S2", "S3", "S6", "S7", "S9", "S10"),
    ),
    "strata": (("S4",), ("S4",)),
    "intermediate": (("S5",), ("S5",)),
}


def earlier_seeds(cell: str) -> set[int]:
    """Every sample seed that the study behind ``cell`` drew that cell from."""
    if cell in ovb_limit_coverage.CELLS:
        record = ovb_limit_coverage.STUDY
        labels: tuple[str, ...] = ("interval_calibration", cell)
        property_draws = ovb_limit_coverage_properties.PROPERTY_REPLICATES
        primary = ovb_limit_coverage.PRIMARY_REPLICATES
    else:
        record = learned_rule_ovb_limits.STUDY
        labels = (learned_rule_ovb_limits.CALIBRATION_FAMILY, cell)
        property_draws = learned_rule_ovb_limits_properties.PROPERTY_REPLICATES
        primary = learned_rule_ovb_limits.PRIMARY_REPLICATES if cell in record.scenarios else 0
    seeds = {stream_seed(record, "property_sample", *labels, r) for r in range(property_draws)}
    return seeds | {replicate_seed(record, cell, r) for r in range(primary)}


def own_seeds(record: StudyRecord, cell: str) -> list[int]:
    """Every sample seed this study reads for ``cell``: its pilot, property and primary draws.

    The property draws are counted to :data:`MOST_DRAWS`.
    """
    seeds = [stream_seed(record, "pilot_sample", cell, r) for r in range(PILOT_DRAWS[cell])]
    seeds += [stream_seed(record, "property_sample", cell, r) for r in range(MOST_DRAWS[cell])]
    if cell in record.scenarios:
        seeds += [replicate_seed(record, cell, r) for r in range(study.PRIMARY_REPLICATES)]
    return seeds


def repeated_law(record: StudyRecord) -> str | None:
    """The first law of which this study would read one sample twice, or an earlier one again."""
    for law, (cells, earlier) in LAWS.items():
        own = [seed for cell in cells for seed in own_seeds(record, cell)]
        if len(set(own)) != len(own):
            return law
        if set(own) & set().union(*(earlier_seeds(cell) for cell in earlier)):
            return law
    return None


def _one(key: tuple[str, int]) -> list[dict[str, Any]]:
    cell, replicate = key
    frame = study.draw(cell, study.PRIMARY_N, sample_seed(cell, replicate))
    fold_seed = stream_seed(study.STUDY, "pilot_fold", cell, replicate)
    return [
        {
            "end": f"{cell}_{label}_{end}",
            "strength": strength,
            "replicate": replicate,
            "target": read.target,
            "error": read.center - read.target,
            "std_error": read.std_error,
            "refused": int(reading.refusal is not None),
            "scope_fault": reading.scope_fault,
            **{
                f"covered_{level:g}": int(rules.ENDS[end] * (limit - read.target) >= 0.0)
                for level, limit in read.limits.items()
            },
            **{
                f"multiple_{level:g}": rules.ENDS[end] * (limit - read.center) / read.std_error
                for level, limit in read.limits.items()
            },
        }
        for label, reading in study.measured(cell, frame, fold_seed).items()
        for (strength, end), read in reading.ends.items()
    ]


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    """One row per bound end: each strength's reading, and the paired changes."""
    out = []
    for end, every in records.groupby("end", sort=False):
        kept = every.loc[every["refused"] == 0]
        row: dict[str, Any] = {
            "end": end,
            "draws": int(every["replicate"].nunique()),
            "refused": int(every.loc[every["strength"] == "default", "refused"].sum()),
        }
        first = kept.loc[kept["strength"] == "default"]
        row["in_scope"] = int((first["scope_fault"].fillna("") == "").sum())
        scaled = {}
        for strength, group in kept.groupby("strength"):
            group = group.sort_values("replicate")
            error = group["error"].to_numpy(dtype=float)
            spread = float(np.std(error, ddof=1))
            scaled[strength] = error / spread
            row[f"bias_{strength}"] = float(np.mean(error)) / spread
            row[f"se_ratio_{strength}"] = float(group["std_error"].mean()) / spread
            row[f"spread_{strength}"] = spread
            row[f"target_{strength}"] = float(group["target"].mean())
            for level in study.READS[str(strength)]:
                row[f"covered_{strength}_{level:g}"] = int(group[f"covered_{level:g}"].sum())
                studentized = error / group["std_error"].to_numpy(dtype=float)
                slope, intercept = np.polyfit(studentized, group[f"multiple_{level:g}"], 1)
                row[f"intercept_{strength}_{level:g}"] = float(intercept)
                row[f"slope_{strength}_{level:g}"] = float(slope)
        change = scaled["default"] - scaled["measured"]
        row["bias_change"] = float(np.mean(change))
        row["bias_change_se"] = float(np.std(change, ddof=1)) / np.sqrt(len(change))
        row["se_ratio_factor"] = row["se_ratio_default"] / row["se_ratio_measured"]
        out.append(row)
    return pd.DataFrame(out)


def stored_draws() -> dict[str, pd.DataFrame]:
    """The reported draws of each bound end that the two studies committed."""
    out = {}
    for record in STORED:
        rows = read_rows(record.artifact("property-replicates.parquet"))
        rows = rows.loc[
            (rows["property"] == "interval_calibration")
            & ~rows["cell"].str.endswith("inflated_se_control")
        ]
        if "withheld" in rows.columns:
            rows = rows.loc[rows["withheld"] == 0]
        for cell, group in rows.groupby("cell"):
            end = str(cell).split("__", 1)[0]
            if end in study.END_NAMES:
                out[end] = group
    return out


def expected_coverage(
    end: str,
    stored: pd.DataFrame,
    intercept: float,
    slope: float = 0.0,
    *,
    bias_change: float = 0.0,
    factor: float = 1.0,
) -> float:
    """The coverage of a limit ``intercept + slope * t`` standard errors out, over stored draws.

    Parameters
    ----------
    end : str
        The bound end.
    stored : pandas.DataFrame
        Its stored draws.
    intercept, slope : float
        How many standard errors the limit lies from its center, as a line in the studentized
        error ``t``.
    bias_change : float
        The change in standardized bias.
    factor : float
        What the SE ratio is multiplied by.

    Returns
    -------
    float
        The share of draws covered.
    """
    side = rules.ENDS[end.rsplit("_", 1)[1]]
    error = (stored["estimate"] - stored["truth"]).to_numpy(dtype=float)
    shifted = error + bias_change * float(np.std(error, ddof=1))
    std_error = factor * stored["std_error"].to_numpy(dtype=float)
    multiple = intercept + slope * shifted / std_error
    return float(np.mean(side * shifted >= -multiple * std_error))


def main() -> None:
    """Fit the pilot's draws, or summarize them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--draws", type=int, default=None, help="cap the draws, for a smoke")
    parser.add_argument("--cells", nargs="+", default=list(study.CELLS), choices=study.CELLS)
    parser.add_argument("--csv", type=Path, default=PILOT_CSV)
    parser.add_argument("--summarize", action="store_true")
    arguments = parser.parse_args()
    if arguments.summarize:
        records = pd.concat(
            [pd.read_csv(arguments.raw / f"{cell}.csv") for cell in study.CELLS],
            ignore_index=True,
        )
        write_csv(summarize(records), arguments.csv)
        return
    arguments.raw.mkdir(parents=True, exist_ok=True)
    with Pool(arguments.jobs) as pool:
        for cell in arguments.cells:
            keys = [(cell, replicate) for replicate in range(PILOT_DRAWS[cell])]
            keys = keys[: arguments.draws]
            rows = [row for part in pool.imap(_one, keys, chunksize=4) for row in part]
            pd.DataFrame(rows).to_csv(arguments.raw / f"{cell}.csv", index=False)
            print(cell, len(rows), flush=True)


if __name__ == "__main__":
    main()
