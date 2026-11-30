r"""The pilot of ``replicate-weight-tmle`` (X2 S1): levers, R, the withheld-refit rule, timings.

Run it from the repository root, single-threaded, into a scratch directory::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python -m tests.studies.replicate_weight_tmle_pilot --output DIR --jobs J

It fits :data:`~tests.studies.replicate_weight_tmle.PILOT_DRAWS` draws of every cell on the
``"pilot"`` stream (``--draws`` and ``--cells`` narrow it for a smoke; ``--stream`` keeps a
smoke apart from the declared pilot), runs the oracle Monte Carlo
(:data:`~tests.studies.replicate_weight_tmle.ORACLE_DRAWS` draws per layout, no fits, on the
``"<stream>-oracle"`` stream; ``--oracle-draws`` narrows it), and writes, into ``--output``:

=========================  ===================================================================
file                       contents
=========================  ===================================================================
``pilot-rows.csv.gz``      every property row, with each key's CPU seconds and, on a gated
                           positive row, the oracle point and SE on the same draw
``pilot-failures.csv``     the recorded failures of lost keys (only when a key raised)
``pilot-summary.csv``      the family's summary and verdicts on the pilot draws
``pilot-levers.csv``       the three lever targets at :math:`L = 31` and whether each is met
``pilot-withheld.csv``     each (R) arm's draws with a withheld refit, its allowance, and
                           whether the arm stays a declared positive
``pilot-oracle.csv``       each layout and type's oracle SE ratio, its SE and influence SD
``pilot-centres.csv``      each gated positive's plug-in SE-ratio centre: the oracle ratio
                           times the arm's paired fit factors, with its SE
``pilot-sizing.csv``       each gated cell's sized R, its G0 pass and ``extend`` flag, each
                           counted arm's G0 pass, the family's false-red chance, G1 at the
                           pilot's coverage, and each control's power, all at the sized R
``pilot-timing.csv``       mean CPU seconds per key by cell and part, and the declared run's
                           property-phase CPU-hours at the sized counts
=========================  ===================================================================

**What the pilot decides** (plan rev 6 section 5.1; design review B1, S2, S3). The levers
stay at :data:`~tests.studies.replicate_weight_laws.LEVERS` when ``pilot-levers.csv`` meets
every target; otherwise the declaration moves them (the plan's next grid point is
:math:`(\alpha, \sigma_c) = (2.5, 1.5)`) and the pilot runs again. Each gated cell's R is
:func:`~tests.studies.replicate_weight_tmle.size_cells` at the plug-in centres; a cell flagged
``extend`` cannot reach its target by the cap, and its arms' pilot is extended before the
declaration. An (R) arm whose withheld count exceeds its allowance leaves that cell's
positives. The plug-in centres are also the red reading's references. The commit that reads
the pilot copies these files into ``tests/canonical/replicate_weight_tmle/``, sets the levers,
:data:`~tests.studies.replicate_weight_tmle.SIZED_REPLICATES` and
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
    "pilot-oracle.csv",
    "pilot-centres.csv",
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


def withheld(rows: pd.DataFrame) -> pd.DataFrame:
    """Each (R) arm's draws with a withheld refit, and the declared-positive rule (review S3).

    An arm stays a positive unless its count exceeds
    :func:`~tests.studies.replicate_weight_tmle.withheld_allowance` at its draws: the one-sided
    99% binomial quantile at :data:`~tests.studies.replicate_weight_tmle.WITHHELD_RATE`.
    """
    out = []
    refits = rows.loc[rows["cell"].str.contains("__refit_")]
    for cell, group in refits.groupby("cell", sort=True):
        draws = len(group)
        hit = int(((group["withheld"] == 1) | (group["failed_refits"] > 0)).sum())
        allowance = study.withheld_allowance(draws)
        out.append(
            {
                "cell": cell,
                "draws": draws,
                "draws_with_withheld_refit": hit,
                "withheld_refits": int(group["failed_refits"].sum()),
                "share": hit / draws,
                "share_ci_upper": clopper_pearson(hit, draws, confidence_level=0.99).high,
                "allowance": allowance,
                "declared_positive": bool(hit <= allowance),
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


# ------------------------------------------------------------------------------ oracle


def _oracle_chunk(layout: str, start: int, stop: int, stream: str) -> pd.DataFrame:
    np.seterr(all="ignore")
    return study.oracle_draws(layout, start, stop, stream)


def oracle_monte_carlo(
    draws: int = study.ORACLE_DRAWS, n_jobs: int = 1, stream: str = "oracle", chunk: int = 2_000
) -> pd.DataFrame:
    """Every layout's oracle Monte Carlo draws (no fits), in chunks over ``n_jobs``."""
    from joblib import Parallel, delayed

    tasks = [
        (layout, start, min(start + chunk, draws))
        for layout in study.LAYOUTS
        for start in range(0, draws, chunk)
    ]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_oracle_chunk)(layout, start, stop, stream) for layout, start, stop in tasks
    )
    return pd.concat(parts, ignore_index=True)


def with_oracle(rows: pd.DataFrame, stream: str) -> pd.DataFrame:
    """The pilot rows with each gated positive row's oracle point and SE on its own draw.

    The oracle reads the same frame and, for a bootstrap arm, the same Rao-Wu seed as the fit,
    so the paired fit factors of :func:`centres` hold the draw's noise in common.
    """
    out = rows.copy()
    out["oracle_estimate"] = math.nan
    out["oracle_std_error"] = math.nan
    positive = out["role"] == study.POSITIVE
    names = out["cell"].str.split("__").str[0]
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        mask = positive & (names == name)
        if not mask.any():
            continue
        types = tuple(sorted({study.arm_type(arm) for arm in cell.arm_names(study.POSITIVE)}))
        templates = study._templates(cell, types)
        values: dict[int, tuple[float, dict[str, float]]] = {}
        for replicate in sorted(set(out.loc[mask, "replicate"].astype(int))):
            frame = study.draw(cell, study.draw_seed(name, replicate, stream))
            seed = study.stream_seed(study.STUDY, stream, name, replicate, "bootstrap")
            values[replicate] = study.oracle_values(cell, frame, seed, types, templates)
        for index in out.index[mask]:
            psi, ses = values[int(out.at[index, "replicate"])]
            out.at[index, "oracle_estimate"] = psi
            out.at[index, "oracle_std_error"] = ses[
                study.arm_type(properties.arm_of(out.at[index, "cell"]))
            ]
    return out


def _factors(group: pd.DataFrame) -> tuple[float, float]:
    se_factor = float(group["std_error"].mean() / group["oracle_std_error"].mean())
    var_factor = float(group["estimate"].var(ddof=1) / group["oracle_estimate"].var(ddof=1))
    return se_factor, var_factor


def centres(rows: pd.DataFrame, oracle: pd.DataFrame, resamples: int = 500) -> pd.DataFrame:
    """Each gated positive arm's plug-in SE-ratio centre (review B1).

    The centre is the oracle Monte Carlo's ratio for the arm's layout and type, times the
    paired factor ``mean(SE) / mean(SE_oracle)``, over the root of the paired factor
    ``Var(psi) / Var(psi_oracle)``, both on the arm's shown pilot draws. Its SE combines a
    bootstrap of the pilot draws with the oracle ratio's own SE.
    """
    rng = np.random.default_rng(study.RESAMPLING_SEED)
    table = oracle.set_index(["layout", "type"])
    out = []
    shown = rows.loc[(rows["role"] == study.POSITIVE) & np.isfinite(rows["std_error"])]
    for cell_name, group in shown.groupby("cell", sort=True):
        name, arm = str(cell_name).split("__", 1)
        if name not in study.GATED_CELLS:
            continue
        group = group.dropna(subset=["oracle_std_error", "oracle_estimate"])
        kind = study.arm_type(arm)
        entry = table.loc[(study.layout_of(name), kind)]
        se_factor, var_factor = _factors(group)
        boot = []
        values = group.reset_index(drop=True)
        for _ in range(resamples):
            pick = values.iloc[rng.integers(0, len(values), len(values))]
            a, v = _factors(pick)
            boot.append(a / math.sqrt(v))
        factor = se_factor / math.sqrt(var_factor)
        centre = float(entry["ratio"]) * factor
        relative = math.hypot(
            float(np.std(boot, ddof=1)) / factor, float(entry["ratio_se"]) / float(entry["ratio"])
        )
        out.append(
            {
                "cell": name,
                "arm": arm,
                "type": kind,
                "draws": len(group),
                "oracle_ratio": float(entry["ratio"]),
                "se_factor": se_factor,
                "var_factor": var_factor,
                "centre": centre,
                "centre_se": centre * relative,
                "influence_sd": float(entry["influence_sd"]),
                "identity_of": study.identical_to(study.CELLS[name], arm) or "",
            }
        )
    return pd.DataFrame(out)


def _nested(frame: pd.DataFrame, column: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for _, row in frame.iterrows():
        out.setdefault(str(row["cell"]), {})[str(row["arm"])] = float(row[column])
    return out


def sized_from(
    rows: pd.DataFrame, centre_table: pd.DataFrame, withheld_table: pd.DataFrame
) -> tuple[
    dict[str, int], dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, float]
]:
    """The sizing the pilot reads: R per cell, the centres, the influence SDs and kurtoses.

    An (R) arm the withheld rule withdraws leaves its cell's sizing, as it leaves its positives.
    """
    withdrawn = set(withheld_table.loc[~withheld_table["declared_positive"].astype(bool), "cell"])
    kept = centre_table.loc[
        [
            f"{c}__{a}" not in withdrawn
            for c, a in zip(centre_table["cell"], centre_table["arm"], strict=True)
        ]
    ]
    measured = kurtosis(rows)
    kurt = {name: measured.get(name, 3.5) for name in study.GATED_CELLS}
    centre_map = _nested(kept, "centre")
    spread = _nested(kept, "influence_sd")
    present = set(rows["cell"].str.split("__").str[0])
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        if name not in present:
            # A smoke narrowed by ``--cells``: the absent cell keeps its planned centres.
            centre_map[name] = dict(study.PLANNED_CENTRES[name])
            continue
        missing = [arm for arm in study.sized_arms(cell) if arm not in centre_map.get(name, {})]
        for arm in missing:
            if f"{name}__{arm}" not in withdrawn:
                raise ValueError(f"the pilot has no centre for {name}__{arm}")
            # A withdrawn arm is not gated: it passes vacuously.
            centre_map.setdefault(name, {})[arm] = 1.0
    return study.size_cells(centre_map, kurt, spread), centre_map, spread, kurt


def sizing(
    rows: pd.DataFrame,
    summary: pd.DataFrame,
    centre_table: pd.DataFrame,
    withheld_table: pd.DataFrame,
) -> pd.DataFrame:
    """Each cell's sized R and G0 pass, the family's false-red chance, G1, and control power."""
    sized, centre_map, spread, kurt = sized_from(rows, centre_table, withheld_table)
    out: list[dict[str, Any]] = []
    for name in study.GATED_CELLS:
        cell = study.CELLS[name]
        value = study.cell_pass(cell, sized[name], centre_map[name], kurt[name], spread.get(name))
        out.append(
            {
                "kind": "cell",
                "item": name,
                "replicates": sized[name],
                "value": value,
                "kurtosis": kurt[name],
                "extend": bool(value < study.CELL_TARGET),
            }
        )
        for arm in study.sized_arms(cell):
            sd = study.arm_sd(
                cell, arm, sized[name], kurt[name], spread.get(name, {}).get(arm, math.nan)
            )
            out.append(
                {
                    "kind": "g0_plug_in",
                    "item": study.cell_name(name, arm),
                    "replicates": sized[name],
                    "value": study.g0_pass_at(centre_map[name][arm], sd),
                }
            )
    out.append(
        {
            "kind": "family_false_red",
            "item": "family of ten",
            "replicates": sum(sized.values()),
            "value": study.family_false_red(sized, centre_map, kurt, spread),
        }
    )
    family = summary.loc[summary["property"] == properties.FAMILY]
    for _, row in family.iterrows():
        label = str(row["cell"])
        name = label.split("__", 1)[0]
        draws = int(row["replicates"])
        r = sized.get(name, study.CELLS[name].replicates)
        if row["role"] == study.POSITIVE and name in sized:
            out.append(
                {
                    "kind": "g1",
                    "item": label,
                    "replicates": r,
                    "value": study.g1_pass(r, float(row["coverage"])),
                }
            )
        elif row["role"] == study.CONTROL and properties.arm_of(label) in study.CONTROLS:
            out.append(
                {
                    "kind": "control_power",
                    "item": label,
                    "replicates": r,
                    "value": _control_power(row, draws, r),
                }
            )
    return pd.DataFrame(out)


def timing(rows: pd.DataFrame, sized: dict[str, int] | None = None) -> pd.DataFrame:
    """Mean CPU seconds per key by cell and part, and the declared run's CPU-hours at ``sized``.

    The total is the declared run's property phase at the sized counts (each other cell at its
    declared count), without the pilot or the margin (review N3).
    """
    sized = {} if sized is None else sized
    keyed = rows.loc[rows["cpu_seconds"] > 0]
    out = []
    total = 0.0
    for (cell, part), group in keyed.groupby([keyed["cell"].str.split("__").str[0], "part"]):
        seconds = float(group["cpu_seconds"].mean())
        spec = study.CELLS[str(cell)]
        replicates = sized.get(str(cell), spec.replicates)
        hours = seconds * replicates / 3600.0
        total += hours
        out.append(
            {
                "cell": cell,
                "part": part,
                "keys": len(group),
                "mean_seconds": seconds,
                "replicates": replicates,
                "run_cpu_hours": hours,
            }
        )
    out.append(
        {
            "cell": "all",
            "part": "property phase",
            "keys": len(keyed),
            "mean_seconds": math.nan,
            "replicates": math.nan,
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
    oracle_draws: int = study.ORACLE_DRAWS,
) -> dict[str, pd.DataFrame]:
    """Fit the pilot, run the oracle Monte Carlo, and write the pilot's files into ``output``."""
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
    rows = with_oracle(rows, stream)
    oracle = study.oracle_summary(oracle_monte_carlo(oracle_draws, n_jobs, f"{stream}-oracle"))
    summary = properties.summarize_properties(rows)
    withheld_table = withheld(rows)
    centre_table = centres(rows, oracle)
    sizing_table = sizing(rows, summary, centre_table, withheld_table)
    cells_sized = sizing_table.loc[sizing_table["kind"] == "cell"]
    sized = dict(zip(cells_sized["item"], cells_sized["replicates"].astype(int), strict=True))
    tables = {
        "pilot-rows.csv.gz": rows,
        "pilot-summary.csv": summary,
        "pilot-levers.csv": levers(summary),
        "pilot-withheld.csv": withheld_table,
        "pilot-oracle.csv": oracle,
        "pilot-centres.csv": centre_table,
        "pilot-sizing.csv": sizing_table,
        "pilot-timing.csv": timing(rows, sized),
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
    parser.add_argument("--oracle-draws", type=int, default=study.ORACLE_DRAWS)
    arguments = parser.parse_args(argv)
    if arguments.stream == "property":
        raise SystemExit("refused: the pilot never reads the declared run's property stream")
    tables = run_pilot(
        arguments.output,
        draws=arguments.draws,
        n_jobs=arguments.jobs,
        cells=arguments.cells,
        stream=arguments.stream,
        oracle_draws=arguments.oracle_draws,
    )
    sized = tables["pilot-sizing.csv"]
    per_cell = sized.loc[sized["kind"] == "cell"]
    false_red = float(sized.loc[sized["kind"] == "family_false_red", "value"].iloc[0])
    hours = float(tables["pilot-timing.csv"]["run_cpu_hours"].iloc[-1])
    levers_met = bool(tables["pilot-levers.csv"]["met"].all())
    counts = ", ".join(
        f"{c} {int(r)}" for c, r in zip(per_cell["item"], per_cell["replicates"], strict=True)
    )
    print(
        f"pilot written to {arguments.output}: R {counts}; family false red {false_red:.3f}; "
        f"levers met {levers_met}; property phase {hours:.1f} CPU-h at the sized counts"
    )


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
