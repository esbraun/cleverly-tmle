r"""The pilot of ``replicate-weight-tmle`` (X2 S1): levers, R, the withheld-refit rule, timings.

Run it from the repository root, single-threaded, into a scratch directory::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python -m tests.studies.replicate_weight_tmle_pilot --output DIR --jobs J

It fits :data:`~tests.studies.replicate_weight_tmle.PILOT_DRAWS` draws of every cell on the
``"pilot"`` stream (``--draws`` and ``--cells`` narrow it for a smoke; ``--stream`` keeps a
smoke apart from the declared pilot) and writes, into ``--output``:

=========================  ===================================================================
file                       contents
=========================  ===================================================================
``pilot-rows.csv.gz``      every property row, with each key's CPU seconds
``pilot-failures.csv``     the recorded failures of lost keys (only when a key raised)
``pilot-summary.csv``      the family's summary and verdicts on the pilot draws
``pilot-levers.csv``       the three lever targets at :math:`L = 31` and whether each is met
``pilot-withheld.csv``     each (R) arm's draws with a withheld refit, the share's exact 99%
                           upper end, and whether the arm stays a declared positive
``pilot-sizing.csv``       each gated cell's kurtosis and G0 pass probability, the family at
                           every R from 5,600 to 8,000 by 400, the sized R, G1 at the pilot's
                           coverage, and each control's power at the sized R
``pilot-timing.csv``       mean CPU seconds per key by cell and part, and the run's CPU-hours
=========================  ===================================================================

**What the pilot decides** (plan rev 6 section 5.1). The levers stay at
:data:`~tests.studies.replicate_weight_laws.LEVERS` when ``pilot-levers.csv`` meets every
target; otherwise the declaration moves them (the plan's next grid point is
:math:`(\alpha, \sigma_c) = (2.5, 1.5)`) and the pilot runs again. R is the sized count of
``pilot-sizing.csv``. An (R) arm whose withheld share's upper end exceeds 0.015 in a cell
leaves that cell's positives. The commit that reads the pilot copies these files into
``tests/canonical/replicate_weight_tmle/``, sets the levers, R and
:data:`~tests.studies.replicate_weight_tmle.PILOT_READ`, and the design test recomputes every
decision from the committed files.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy import stats

from tests.parallel import available_cores
from tests.studies import replicate_weight_laws as laws
from tests.studies import replicate_weight_tmle as study
from tests.studies import replicate_weight_tmle_properties as properties
from tests.studies.evidence import property_failures, replication
from tests.studies.evidence.inference import clopper_pearson

#: The files the pilot writes.
PILOT_FILES: Final[tuple[str, ...]] = (
    "pilot-rows.csv.gz",
    "pilot-summary.csv",
    "pilot-levers.csv",
    "pilot-withheld.csv",
    "pilot-sizing.csv",
    "pilot-timing.csv",
)
#: The cells the lever targets read.
LEVER_CELLS: Final[tuple[str, ...]] = ("A31", "B31")


def _summary_row(summary: pd.DataFrame, cell: str) -> pd.Series | None:
    found = summary.loc[summary["cell"] == cell]
    return None if found.empty else found.iloc[0]


def levers(summary: pd.DataFrame) -> pd.DataFrame:
    """The lever targets (:data:`~tests.studies.replicate_weight_laws.LEVER_TARGETS`) on the pilot."""
    targets = laws.LEVER_TARGETS
    out = []
    for name in LEVER_CELLS:
        for arm, target, side in (
            ("iid_control", targets["iid_over_brr_at_most"], "at_most"),
            ("cluster_ic_witness", targets["cluster_over_brr_at_least"], "at_least"),
        ):
            row = _summary_row(summary, study.cell_name(name, arm))
            value = math.nan if row is None else float(row["paired_se_ratio"])
            met = value <= target if side == "at_most" else value >= target
            out.append(
                {
                    "target": f"{name} {arm} paired ratio",
                    "value": value,
                    "threshold": target,
                    "side": side,
                    "met": bool(met),
                }
            )
    row = _summary_row(summary, study.cell_name("UW", study.UNWEIGHTED_ARM))
    value = math.nan if row is None else abs(float(row["standardized_bias"]))
    target = targets["unweighted_bias_sd_at_least"]
    out.append(
        {
            "target": "UW |bias|/SD",
            "value": value,
            "threshold": target,
            "side": "at_least",
            "met": bool(value >= target),
        }
    )
    frame = pd.DataFrame(out)
    return frame


def withheld(rows: pd.DataFrame, confidence_level: float = 0.99) -> pd.DataFrame:
    """Each (R) arm's draws with at least one withheld refit, and the declared-positive rule."""
    out = []
    refits = rows.loc[rows["cell"].str.contains("__refit_")]
    for cell, group in refits.groupby("cell", sort=True):
        draws = len(group)
        hit = int(((group["withheld"] == 1) | (group["failed_refits"] > 0)).sum())
        upper = clopper_pearson(hit, draws, confidence_level=confidence_level).high
        out.append(
            {
                "cell": cell,
                "draws": draws,
                "draws_with_withheld_refit": hit,
                "withheld_refits": int(group["failed_refits"].sum()),
                "share": hit / draws,
                "share_ci_upper": upper,
                "declared_positive": bool(upper <= study.WITHHELD_SHARE_CEILING),
            }
        )
    return pd.DataFrame(out)


def kurtosis(rows: pd.DataFrame) -> dict[str, float]:
    """Each gated cell's largest Pearson kurtosis of a positive arm's estimate."""
    out: dict[str, float] = {}
    positives = rows.loc[rows["role"] == study.POSITIVE]
    for cell, group in positives.groupby("cell"):
        name = str(cell).split("__", 1)[0]
        value = float(stats.kurtosis(group["estimate"].to_numpy(), fisher=False))
        out[name] = max(out.get(name, -math.inf), value)
    return out


def _control_power(row: pd.Series, draws: int, replicates: int) -> float:
    """A paired control's power at ``replicates``: the pilot's ratio and its CI scaled by root R."""
    arm = properties.arm_of(str(row["cell"]))
    _, side, threshold = study.CONTROLS[arm]
    z = stats.norm.ppf(0.995)
    ratio = float(row["paired_se_ratio"])
    sd = (float(row["paired_se_ratio_ci_upper"]) - float(row["paired_se_ratio_ci_lower"])) / (2 * z)
    sd *= math.sqrt(draws / replicates)
    if not math.isfinite(ratio):
        return math.nan
    if sd == 0:
        # A deterministic mutation (Fay or JKn constants) has the same ratio on every draw.
        return float(ratio < threshold if side == "below" else ratio > threshold)
    if not (math.isfinite(sd) and sd > 0):
        return math.nan
    if side == "below":
        return float(stats.norm.cdf((threshold - z * sd - ratio) / sd))
    return float(stats.norm.sf((threshold + z * sd - ratio) / sd))


def sizing(rows: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """The family-wise sizing off the pilot, and each control's power at the sized R."""
    measured = kurtosis(rows)
    kurt = {name: measured.get(name, 3.5) for name in study.GATED_CELLS}
    sized = study.sized_replicates(kurt)
    out: list[dict[str, Any]] = []
    for r in range(study.PROPERTY_REPLICATES, study.R_CAP + 1, study.R_STEP):
        out.append(
            {
                "kind": "family",
                "item": "family of ten",
                "replicates": r,
                "value": study.family_pass(r, kurt),
            }
        )
    for name in study.GATED_CELLS:
        out.append(
            {
                "kind": "cell",
                "item": name,
                "replicates": sized,
                "value": study.cell_pass(study.CELLS[name], sized, kurt[name]),
                "kurtosis": kurt[name],
            }
        )
    out.append({"kind": "sized", "item": "R", "replicates": sized, "value": float(sized)})
    family = summary.loc[summary["property"] == properties.FAMILY]
    for _, row in family.iterrows():
        cell = str(row["cell"])
        draws = int(row["replicates"])
        if row["role"] == study.POSITIVE:
            spec = properties.cell_of_name(cell)
            nu = study.declared_df(spec, properties.arm_of(cell))
            out.append(
                {
                    "kind": "g0_plug_in",
                    "item": cell,
                    "replicates": sized,
                    "value": study.g0_pass(
                        sized,
                        nu,
                        kurt[spec.name],
                        bootstrap=cell.endswith("bootstrap"),
                        centre=float(row["se_ratio"]),
                    ),
                }
            )
            out.append(
                {
                    "kind": "g1",
                    "item": cell,
                    "replicates": sized,
                    "value": study.g1_pass(sized, float(row["coverage"])),
                }
            )
        elif row["role"] == study.CONTROL and properties.arm_of(cell) in study.CONTROLS:
            out.append(
                {
                    "kind": "control_power",
                    "item": cell,
                    "replicates": sized,
                    "value": _control_power(row, draws, sized),
                }
            )
    return pd.DataFrame(out)


def timing(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean CPU seconds per key by cell and part, and the declared run's CPU-hours."""
    keyed = rows.loc[rows["cpu_seconds"] > 0]
    out = []
    total = 0.0
    for (cell, part), group in keyed.groupby([keyed["cell"].str.split("__").str[0], "part"]):
        seconds = float(group["cpu_seconds"].mean())
        spec = study.CELLS[str(cell)]
        hours = seconds * spec.replicates / 3600.0
        total += hours
        out.append(
            {
                "cell": cell,
                "part": part,
                "keys": len(group),
                "mean_seconds": seconds,
                "run_cpu_hours": hours,
            }
        )
    out.append(
        {
            "cell": "all",
            "part": "property phase",
            "keys": len(keyed),
            "mean_seconds": math.nan,
            "run_cpu_hours": total,
        }
    )
    return pd.DataFrame(out)


def run_pilot(
    output: Path,
    *,
    draws: int = study.PILOT_DRAWS,
    n_jobs: int = 1,
    cells: Sequence[str] | None = None,
    stream: str = "pilot",
) -> dict[str, pd.DataFrame]:
    """Fit the pilot and write its files into ``output``."""
    output.mkdir(parents=True, exist_ok=True)
    with replication.recording(
        study.IMPLEMENTATION, witness=properties.PROPERTY_WITNESS
    ) as recorded:
        rows = properties.generate_property_rows(
            n_jobs=n_jobs, budget=draws, stream=stream, timed=True, cells=cells
        )
    records = property_failures.frame(recorded)
    rows = property_failures.stamp(rows, records)
    if records is not None:
        records.to_csv(output / "pilot-failures.csv", index=False)
    summary = properties.summarize_properties(rows)
    tables = {
        "pilot-rows.csv.gz": rows,
        "pilot-summary.csv": summary,
        "pilot-levers.csv": levers(summary),
        "pilot-withheld.csv": withheld(rows),
        "pilot-sizing.csv": sizing(rows, summary),
        "pilot-timing.csv": timing(rows),
    }
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False)
    return tables


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=study.PILOT_DRAWS)
    parser.add_argument("--jobs", type=int, default=available_cores())
    parser.add_argument("--cells", type=lambda text: tuple(text.split(",")), default=None)
    parser.add_argument("--stream", default="pilot")
    arguments = parser.parse_args(argv)
    if arguments.stream == "property":
        raise SystemExit("refused: the pilot never reads the declared run's property stream")
    tables = run_pilot(
        arguments.output,
        draws=arguments.draws,
        n_jobs=arguments.jobs,
        cells=arguments.cells,
        stream=arguments.stream,
    )
    sized = tables["pilot-sizing.csv"]
    r = int(sized.loc[sized["kind"] == "sized", "replicates"].iloc[0])
    hours = float(tables["pilot-timing.csv"]["run_cpu_hours"].iloc[-1])
    levers_met = bool(tables["pilot-levers.csv"]["met"].all())
    print(
        f"pilot written to {arguments.output}: sized R {r}, levers met {levers_met}, "
        f"property phase {hours:.1f} CPU-h at the declared counts"
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
