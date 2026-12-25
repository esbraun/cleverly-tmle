"""The size pilot of ``outcome-floor-targeting``: it is no part of the evidence.

The pilot draws the cells of :data:`tests.studies.outcome_floor_targeting.CELLS` from
``PILOT_SEED`` and reads them with the study's own gates. It answers four questions before the study is declared.

* Do the declared sizes pass every gate with probability :data:`TARGET` together, at the values the
  pilot shows (:func:`pass_table`)? The sum of the failure probabilities bounds the chance that any gate fails.
* Does the rule act where it is read (:func:`design_table`)? In ``near_20000`` and each tree hazard cell but
  ``tree_1000`` at least 95% of fits must have a pair under the cap. In the two cells that walk by small
  steps at least 95% must end before the limit of 20,000 steps. The other walks stop after 20 iterations,
  which is no fault of a step size, so their share is only shown. The converged share must not lie .02 or
  more below that at ``fixed``, unless the one-sided 95% limit of the difference allows none.
* Do the controls fail?
* What does a sample cost (:func:`cost_table`)?

Each sample is written to its own file, so a stopped pilot resumes in the same ``--output``::

    python -m tests.studies.outcome_floor_targeting_pilot run --output <dir> --jobs 4
    python -m tests.studies.outcome_floor_targeting_pilot merge <dir> [<dir> ...]
    python -m tests.studies.outcome_floor_targeting_pilot report

``--shard i/k`` runs every sample ``r`` with ``r % k == i - 1``. ``merge`` refuses a missing sample and
writes :data:`PILOT_ROWS`, which the design test and the study's own guard read. Every sample carries a
digest of its cell's design (:func:`cell_design`), so samples of another law, size or step are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from tests.studies import outcome_floor_targeting as study
from tests.studies.evidence import replication
from tests.studies.evidence.inference import Interval, student_interval
from tests.studies.evidence.registry import ROOT

PILOT_ROWS: Final[Path] = ROOT / "tests" / "studies" / "outcome_floor_targeting_pilot.csv.gz"
#: The least probability that every gate of the study passes.
TARGET: Final[float] = 0.90

#: The samples of each cell. Two thousand give a standardized bias an error of .022, and three hundred
#: give the tree hazard cells the shares of :func:`design_table`.
SAMPLES: Final[Mapping[str, int]] = {
    "cost": 2_000,
    "cost_fitted": 2_000,
    "rare": 2_000,
    "hazard": 1_000,
    "hazard_fitted": 1_000,
    "tree_1000": 300,
    "tree_2000": 300,
    "tree_4000": 300,
    "tree_early": 300,
    "tree_onestep": 300,
    "tree_causes": 300,
    "cost_visits": 2_000,
    "msm_arm": 1_000,
    "near_4000": 300,
    "near_20000": 300,
    "near_fixed": 1_000,
    "pricing_2": 400,
    "pricing_5": 400,
    "visits_tree": 100,
    "visits_near": 100,
    "visits_fixed": 100,
}
#: The samples that also carry the slow control of ``hazard``: about 200 seconds a fit.
FEW: Final[Mapping[tuple[str, str], int]] = {("hazard", study.FIXED): 30}

#: The rates the plan assumes for events that the pilot is too small to see.
ASSUMED: Final[Mapping[str, float]] = {"runaway": 0.002, "converged_runaway": 0.00025}
#: The share of fits of a tree hazard cell that must have a pair under the cap, or end before the limit.
SHARE: Final[float] = 0.95
#: The difference of the converged shares below which the gate or the law is settled first.
CONVERGED_FLAG: Final[float] = -0.02
#: The cells whose walk takes small steps up to a limit that the step size decides.
SMALL_STEPS: Final[tuple[str, ...]] = ("tree_onestep", "tree_causes")
#: The cell that reads the lower floor beside the tree hazard cells.
MEMORIZING: Final[str] = "near_20000"
#: The cell that keeps a known runaway for the likelihood check, where the pair stays at the cap.
AT_CAP: Final[str] = "tree_1000"

Key = tuple[str, int]


def _readings(key: Key) -> tuple[str, ...]:
    cell = study.CELLS[key[0]]
    return tuple(
        reading
        for reading in cell.readings
        if key[1] < FEW.get((cell.name, reading), SAMPLES[cell.name])
    )


def keys(shard: tuple[int, int] = (1, 1)) -> list[Key]:
    """The samples of one shard, the slow controls of ``hazard`` first."""
    index, total = shard
    own = [
        (name, r) for name, count in SAMPLES.items() for r in range(count) if r % total == index - 1
    ]
    slow = [(name, r) for (name, _), count in FEW.items() for r in range(count)]
    return [key for key in slow if key in own] + [key for key in own if key not in slow]


def cell_design(cell: study.Cell) -> str:
    """A digest of what a sample of ``cell`` is: its law with every setting, n, seed and floors."""
    own = (cell.name, cell.code, cell.n, repr(cell.law), cell.readings, study.PILOT_SEED)
    floors = [(name, study.laws.ALPHA[name]) for name in cell.floors]
    return hashlib.sha256(repr((own, floors)).encode()).hexdigest()[:12]


def _path(root: Path, key: Key) -> Path:
    return root / key[0] / f"{key[1]:05d}.json"


def pilot_sample(key: Key) -> dict[str, Any]:
    """The rows and the seconds of one sample. An error that a study records is kept by name."""
    name, index = key
    cell = study.CELLS[name]
    frame = cell.law.draw(cell.n, study.sample_rng(name, index, study.PILOT_SEED))
    start = time.perf_counter()
    try:
        found = study.fit_sample(cell, frame, _readings(key))
    except Exception as error:
        if not study.recordable(error):
            raise
        return {"seconds": time.perf_counter() - start, "error": repr(error), "rows": []}
    rows = [
        {"cell": study.property_cell(name, target, reading), "replicate": index, **row}
        for (target, reading), row in found.items()
    ]
    # The run loses a sample whose row breaks these rules, so the pilot does too.
    truths = [cell.truths[target] for target, _ in found]
    broken = replication.invalid_rows(pd.DataFrame(rows).assign(truth=truths))
    if broken:
        return {"seconds": time.perf_counter() - start, "error": f"invalid: {broken}", "rows": []}
    return {"seconds": time.perf_counter() - start, "error": "", "rows": rows}


def _sample(root: Path, key: Key) -> dict[str, Any]:
    """A held sample, refused when its cell has changed since."""
    sample = dict(json.loads(_path(root, key).read_text(encoding="utf-8")))
    if sample["design"] != cell_design(study.CELLS[key[0]]):
        raise SystemExit(f"refused: {_path(root, key)} was drawn from another design of its cell")
    return sample


def _write(task: tuple[str, Key]) -> None:
    root, key = task
    path = _path(Path(root), key)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    sample = {**pilot_sample(key), "design": cell_design(study.CELLS[key[0]])}
    partial.write_text(json.dumps(sample), encoding="utf-8")
    partial.replace(path)


def run(root: Path, *, n_jobs: int, shard: tuple[int, int] = (1, 1)) -> None:
    """Fit every sample of a shard that ``root`` does not hold yet."""
    held = [key for key in keys(shard) if _path(root, key).exists()]
    for key in held:
        _sample(root, key)
    todo = [key for key in keys(shard) if key not in set(held)]
    print(f"{len(todo)} of {len(keys(shard))} samples to fit", flush=True)
    tasks = (delayed(_write)((str(root), key)) for key in todo)
    pool = Parallel(n_jobs=n_jobs, batch_size=1, return_as="generator_unordered")
    for done, _ in enumerate(pool(tasks), start=1):
        if done % 100 == 0 or done == len(todo):
            print(f"{done} of {len(todo)}", flush=True)


def merge(roots: Sequence[Path]) -> pd.DataFrame:
    """Every pilot row, from the directories of all shards. A lost sample is one row with its error."""
    records: list[dict[str, Any]] = []
    for key in keys():
        held = [root for root in roots if _path(root, key).exists()]
        if len(held) != 1:
            raise SystemExit(f"{len(held)} files hold the sample {key}")
        sample = _sample(held[0], key)
        rows = sample["rows"] or [{"cell": f"{key[0]}__error__auto", "replicate": key[1]}]
        own = {name: sample[name] for name in ("seconds", "error", "design")}
        records += [{**row, **own} for row in rows]
    frame = pd.DataFrame(records)
    frame["seconds"] = frame["seconds"].round(3)
    return frame


def committed() -> pd.DataFrame:
    """The committed pilot rows, with the columns the study's gates read."""
    frame = pd.read_csv(PILOT_ROWS, float_precision="round_trip", dtype={"error": str})
    frame["error"] = frame["error"].fillna("")
    return frame


def _study_rows(pilot: pd.DataFrame) -> pd.DataFrame:
    """The pilot rows of returned samples as property rows."""
    rows = pilot.loc[pilot["error"] == ""].copy()
    truths = {
        study.property_cell(cell.name, *pair): cell.truths[pair[0]]
        for cell in study.CELLS.values()
        for pair in study.readings_of(cell)
    }
    rows["truth"] = rows["cell"].map(truths)
    return rows


# ---- the chance of a pass ------------------------------------------------------------------------


def _exact(gate: str, rate: float, size: int, limits: tuple[float, float], level: float) -> float:
    """The chance that a binomial count of ``size`` draws passes a gate on its exact interval."""
    counts = np.arange(size + 1)
    weight = stats.binom.pmf(counts, size, rate)
    near = counts[weight > 1e-12]
    tail = (1.0 - level) / 2.0
    lower = np.where(near > 0, stats.beta.ppf(tail, near, size - near + 1), 0.0)
    upper = np.where(near < size, stats.beta.ppf(1.0 - tail, near + 1, size - near), 1.0)
    passed = [
        study.verdict(gate, Interval(float(low), float(high)), limits)
        for low, high in zip(lower, upper, strict=True)
    ]
    return float(min(1.0, weight[near] @ np.asarray(passed, dtype=float)))


def _normal(gate: str, value: float, se: float, z: float, limits: tuple[float, float]) -> float:
    """The chance that a normal estimate passes a gate on its interval of ``z`` standard errors."""
    if not se > 0.0:
        return float(study.verdict(gate, Interval(value, value), limits))
    grid = np.linspace(-6.0, 6.0, 4_001)
    weight = stats.norm.pdf(grid)
    centre = value + se * grid
    passed = [
        study.verdict(gate, Interval(float(c - z * se), float(c + z * se)), limits) for c in centre
    ]
    return float(weight @ np.asarray(passed, dtype=float) / weight.sum())


#: The gates read at one-sided limits.
ONE_SIDED: Final[frozenset[str]] = frozenset({"runaway", "converged_runaway", "converged_share"})


def pass_probability(row: Mapping[str, Any], pilot: int, size: int) -> float:
    """The chance that a gate passes at ``size`` samples, at what ``pilot`` samples show.

    A rate is binomial at the pilot's rate, with half an event added to a coverage and the assumed
    rate as a floor for a runaway. Every other statistic is normal, with the pilot's standard error scaled
    by the root of the sizes.
    """
    gate, value = str(row["gate"]), float(row["value"])
    limits = (float(row["limit_low"]), float(row["limit_high"]))
    level = 0.98 if gate in ONE_SIDED else 0.99
    if gate in study.RATE_GATES:
        if gate in ASSUMED:
            rate = max(value, ASSUMED[gate])
        else:
            rate = (value * pilot + 0.5) / (pilot + 1.0)
        return _exact(gate, rate, size, limits, level)
    z = float(stats.norm.ppf(0.5 + level / 2.0))
    se = (float(row["ci_upper"]) - float(row["ci_lower"])) / (2.0 * z)
    if not math.isfinite(se):
        return 0.0
    return _normal(gate, value, se * math.sqrt(pilot / size), z, limits)


#: The multiples of a declared size that :func:`pass_table` tries.
GROWTH: Final[tuple[float, ...]] = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)


def pass_table(pilot: pd.DataFrame) -> pd.DataFrame:
    """Each gate with its chance to pass at the declared size, and the size that gives .998."""
    rows = _study_rows(pilot)
    counts = rows.groupby("cell")["replicate"].nunique()
    out = []
    for row in study.gate_table(rows).to_dict("records"):
        cell, _, reading = study.split_name(str(row["cell"]))
        held, size = int(counts[row["cell"]]), cell.samples(reading)
        chance = {round(size * g): 0.0 for g in GROWTH}
        needed: float = math.nan
        for tried in chance:
            chance[tried] = pass_probability(row, held, tried)
            if chance[tried] >= 0.998:
                needed = tried
                break
        own = {"pilot": held, "size": size, "probability": chance[size], "needed": needed}
        out.append({**{str(k): v for k, v in row.items()}, **own})
    # The primary phase reads the shared truth gates on the samples of one cell.
    for target in study.ARMS:
        name = study.property_cell(study.PRIMARY_CELL, target)
        group = rows.loc[rows["cell"] == name]
        size = study.PRIMARY_REPLICATES
        gates = (
            study._bias_gate(name, "primary_bias", group, study.POLICY_BIAS_BAND),
            study._rate_gate(
                name, "primary_coverage", group["covered"].to_numpy(int),
                (study.STUDY.margins.coverage_floor, math.nan), 0.99,
            ),
        )  # fmt: skip
        for gate in gates:
            record = {
                "gate": gate.gate, "cell": gate.cell, "value": gate.value,
                "ci_lower": gate.interval.low, "ci_upper": gate.interval.high,
                "limit_low": gate.limits[0], "limit_high": gate.limits[1], "passed": gate.passed,
            }  # fmt: skip
            chance_now = pass_probability(record, len(group), size)
            own = {"pilot": len(group), "size": size, "probability": chance_now, "needed": math.nan}
            out.append({**record, **own})
    return pd.DataFrame(out)


def study_probability(table: pd.DataFrame) -> float:
    """A lower bound of the chance that every gate passes: 1 minus the sum of the failures."""
    return float(1.0 - (1.0 - table["probability"]).sum())


def design_table(pilot: pd.DataFrame) -> pd.DataFrame:
    """What the pilot must show at each cell that reads a floor under the cap, and whether it does."""
    rows = _study_rows(pilot)
    near = rows.loc[rows["cell"] == study.property_cell(MEMORIZING, "ey0")]
    under = float((near["lower"] < study.OUTCOME_FLOOR_CAP).mean())
    out: list[dict[str, Any]] = [
        {"cell": MEMORIZING, "share_under_cap": under, "passed": under >= SHARE}
    ]
    for cell in study.CELLS.values():
        if cell.kind != "stability":
            continue
        name = study.property_cell(cell.name, study.FIT)
        fits = rows.loc[rows["cell"] == name].set_index("replicate")
        fixed_name = study.property_cell(cell.name, study.FIT, study.FIXED)
        fixed = rows.loc[rows["cell"] == fixed_name].set_index("replicate").loc[fits.index]
        under = float((fits["lower"] < study.OUTCOME_FLOOR_CAP).mean())
        ended = 1.0 - float(max(fits["limited"].mean(), fixed["limited"].mean()))
        change = (fits["converged"] - fixed["converged"]).to_numpy(float)
        moved = float(change.mean())
        worse = student_interval(change, confidence_level=0.90).high < 0.0
        out.append(
            {
                "cell": cell.name,
                "share_under_cap": under,
                "share_ended": ended,
                "converged": float(fits["converged"].mean()),
                "converged_difference": moved,
                "converged_disagree": float((fits["converged"] != fixed["converged"]).mean()),
                "runaway": float(fits["runaway"].mean()),
                "runaway_fixed": float(fixed["runaway"].mean()),
                "passed": (under >= SHARE or cell.name == AT_CAP)
                and (ended >= SHARE or cell.name not in SMALL_STEPS)
                and not (moved <= CONVERGED_FLAG and worse),
            }
        )
    return pd.DataFrame(out)


def cost_table(pilot: pd.DataFrame) -> pd.DataFrame:
    """The CPU-hours of each cell at its declared size, from the seconds of the pilot's samples."""
    seen = pilot.assign(name=pilot["cell"].str.split("__").str[0])
    readings = seen.assign(reading=seen["cell"].str.split("__").str[-1])
    out = []
    for cell in study.CELLS.values():
        own = readings.loc[readings["name"] == cell.name]
        per = own.groupby("replicate").agg(seconds=("seconds", "first"), k=("reading", "nunique"))
        full = float(per.loc[per["k"] == per["k"].max(), "seconds"].mean())
        few = min(cell.samples(reading) for reading in cell.readings)
        rest = float(per.loc[per["k"] == per["k"].min(), "seconds"].mean())
        hours = (few * full + (cell.kept - few) * rest) / 3600.0
        out.append({"cell": cell.name, "seconds": full, "seconds_auto": rest, "hours": hours})
    first = next(row for row in out if row["cell"] == study.PRIMARY_CELL)
    hours = study.PRIMARY_REPLICATES * float(first["seconds"]) / 3600.0
    out.append({**first, "cell": "primary phase", "hours": hours})
    return pd.DataFrame(out)


def undeclared_sizes() -> str | None:
    """Why the study may not run yet, or ``None``: the pilot must confirm every declared size."""
    if not PILOT_ROWS.exists():
        return "refused: the size pilot has no committed rows, so the sizes are provisional"
    pilot = committed()
    held = {
        (str(c).split("__")[0], str(d)) for c, d in zip(pilot["cell"], pilot["design"], strict=True)
    }
    other = held ^ {(cell.name, cell_design(cell)) for cell in study.CELLS.values()}
    if other:
        return f"refused: the pilot has another design at {sorted({name for name, _ in other})}"
    if (pilot["error"] != "").any():
        return "refused: a pilot sample was lost, and the study allows no lost sample"
    design = design_table(pilot)
    if not design["passed"].all():
        return f"refused: the pilot misses at {list(design.loc[~design['passed'], 'cell'])}"
    chance = study_probability(pass_table(pilot))
    if chance < TARGET:
        return f"refused: the declared sizes pass with probability {chance:.3f}, under {TARGET}"
    return None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run")
    start.add_argument("--output", type=Path, required=True)
    start.add_argument("--jobs", type=int, default=1)
    start.add_argument("--shard", default="1/1")
    join = commands.add_parser("merge")
    join.add_argument("roots", type=Path, nargs="+")
    commands.add_parser("report")
    known = parser.parse_args(argv)
    if known.command == "run":
        index, total = (int(part) for part in known.shard.split("/"))
        run(known.output, n_jobs=known.jobs, shard=(index, total))
        return
    if known.command == "merge":
        frame = merge(known.roots)
        # Seven digits read every gate; the file is committed.
        frame.to_csv(
            PILOT_ROWS, index=False, float_format="%.7g", compression={"method": "gzip", "mtime": 0}
        )
        print(f"{len(frame)} rows in {PILOT_ROWS}")
        return
    pilot = committed()
    table, cost = pass_table(pilot), cost_table(pilot)
    with pd.option_context(
        "display.width", 200, "display.max_columns", 30, "display.max_rows", 500
    ):
        print(design_table(pilot).to_string(index=False))
        print(table.to_string(index=False))
        print(study.reading_table(_study_rows(pilot)).to_string(index=False))
        print(cost.to_string(index=False))
    print(f"every gate passes with probability {study_probability(table):.3f} or more")
    print(f"CPU-hours: {cost['hours'].sum():.1f}")
    print(undeclared_sizes() or "the declared sizes are confirmed")


if __name__ == "__main__":
    main()

__all__ = [
    "PILOT_ROWS",
    "SAMPLES",
    "cost_table",
    "design_table",
    "pass_probability",
    "pass_table",
    "undeclared_sizes",
]
