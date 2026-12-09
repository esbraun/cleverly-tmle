r"""The pilot of ``cumulative-bound-rate`` (X164-F5 plan section 4), run before the declared run.

Two stages, each on :data:`~tests.studies.cumulative_bound_rate.PILOT_STREAM`, so no pilot draw
is a draw of the declared run:

* ``pilot``: :data:`PILOT_REPLICATES` keys of cell C1 (``law5`` at 32,000), LTMLE in sample,
  the three arms on each draw.  It reads the two stop rules and the multiplier rule.
* ``pilot_c7``: :data:`C7_REPLICATES` keys of cell C7 (``law5_nv`` at 32,000), LTMLE in sample,
  the three arms.  It reads run time and feasibility (failed keys, the largest weight, the
  withheld share) and stops nothing.

**Stop rules** (``pilot``; each estimand; the study stops if any fires):

1. the paired ``auto`` minus ``ref`` SE-ratio difference has a one-sided 95% upper bound,
   :math:`\Delta + 1.645\,\mathrm{MCSE}_\mathrm{pair}`, below :data:`STOP_DIFFERENCE`;
2. the ``ref`` arm's own SE ratio has a one-sided 95% upper bound,
   :math:`q + 1.645\,\mathrm{MCSE}`, below :data:`STOP_REFERENCE`: the law under-covers even
   without truncation.

**Multiplier rule** (``pilot``): a relative metric whose pilot :math:`\mathrm{MCSE}_\mathrm{pair}`
(``auto`` against ``ref``, the larger over the two estimands) exceeds half its ``eta``
(:data:`~tests.studies.cumulative_bound_rate.ETA`) takes the multiplier 3 instead of 2.  The
declared run reads :data:`~tests.studies.cumulative_bound_rate.RELATIVE_MULTIPLIER`; when the
pilot's multipliers differ from it, ``proceed`` is false and the row commits the rule's values
before the declared run starts.  The runner changes nothing.

``python -m tests.studies.cumulative_bound_rate_pilot --stage pilot --output DIR [--jobs J]``
fits a stage into ``DIR``, checkpointing every key under ``DIR/checkpoints`` and resuming from
it when run again into the same ``DIR``.  It writes ``<stage>-rows.csv.gz``,
``<stage>-readings.csv`` and ``<stage>-run.json`` (the stops, the multipliers and ``proceed``).
``--smoke R`` fits ``R`` keys of the stage on the smoke stream at the smoke size instead, for a
check of the machinery; its readings decide nothing.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import cumulative_bound_rate as study
from tests.studies import cumulative_bound_rate_properties as properties
from tests.studies.evidence.replication import fit_properties, recording

#: The keys of each stage, the fit group they fit, and its estimators.
PILOT_REPLICATES: Final[int] = 400
C7_REPLICATES: Final[int] = 200
STAGES: Final[Mapping[str, tuple[str, int]]] = {
    "pilot": ("c1_is", PILOT_REPLICATES),
    "pilot_c7": ("c7_is", C7_REPLICATES),
}
PILOT_ESTIMATORS: Final[tuple[str, ...]] = ("ltmle",)
STOP_Z: Final[float] = 1.645
STOP_DIFFERENCE: Final[float] = -0.03
STOP_REFERENCE: Final[float] = 0.97
#: The multiplier a metric takes when its pilot MCSE_pair exceeds ``eta / 2``.
WIDE_MULTIPLIER: Final[float] = 3.0
BASE_MULTIPLIER: Final[float] = 2.0

Key = tuple[str, int, int, str]


def cells(stage: str) -> tuple[str, ...]:
    """The cells a key of ``stage`` writes: LTMLE, each estimand and arm."""
    group = study.GROUPS[STAGES[stage][0]]
    return tuple(
        study.cell_name(group.name, estimator, tag, arm)
        for estimator in PILOT_ESTIMATORS
        for tag in study.ESTIMANDS
        for arm in group.spec.arms
    )


def keys(stage: str, smoke: int | None = None) -> list[Key]:
    """The keys of ``stage``: the pilot stream's, or ``smoke`` keys on the smoke stream."""
    if stage not in STAGES:
        raise ValueError(f"no pilot stage {stage!r}; expected one of {sorted(STAGES)}")
    group, count = STAGES[stage]
    stream = study.PILOT_STREAM
    if smoke is not None:
        count, stream = smoke, study.SMOKE_STREAM
    return [(group, index, count, stream) for index in range(count)]


def _draw(key: Key) -> pd.DataFrame:
    group, index, _requested, stream = key
    return study.draw(study.GROUPS[group].cell, index, stream)


def _fit_key(key: Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    group, index, requested, stream = key
    records = study.key_rows(study.GROUPS[group], index, stream, frame, estimators=PILOT_ESTIMATORS)
    return [properties.row(record, requested) for record in records]


def _stage_of(key: Key) -> str:
    return next(stage for stage, (group, _) in STAGES.items() if group == key[0])


def _cells_of(key: Key) -> list[str]:
    return [f"{study.FAMILY}/{cell}" for cell in cells(_stage_of(key))]


def fit(stage: str, output: Path, *, n_jobs: int, smoke: int | None = None) -> pd.DataFrame:
    """Fit ``stage`` into ``output``, resuming from ``output/checkpoints``."""
    chosen = keys(stage, smoke)
    with recording(study.STUDY.implementation, witness=properties.PROPERTY_WITNESS) as recorded:
        outcomes = fit_properties(
            chosen,
            _fit_key,
            draw=_draw,
            cells_of=_cells_of,
            cell_of=lambda key: _cells_of(key)[0],
            replicate_of=lambda key: int(key[1]),
            n_jobs=n_jobs,
            label=f"pilot/{stage}",
            checkpoint=output / "checkpoints",
        )
    failures = recorded.failures
    if failures is not None and len(failures):
        failures.to_csv(output / f"{stage}-failures.csv", index=False)
    return pd.DataFrame([row for records in outcomes for row in records])


def _arm(rows: pd.DataFrame, group: str, tag: str, arm: str) -> pd.DataFrame:
    chosen = rows.loc[rows["cell"] == study.cell_name(group, "ltmle", tag, arm)]
    return chosen.sort_values("replicate", ignore_index=True)


def readings(stage: str, rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The stage's per-arm readings and, at ``pilot``, the stops and the multipliers.

    Returns
    -------
    tuple
        One reading per estimand and arm (coverage, SE ratio, standardized bias, each with its
        MCSE; shown share, largest weight, seconds per fit), and the decision: ``stops`` (each
        rule's reading and whether it fired), ``mcse_pair`` and ``multipliers`` per metric, and
        ``proceed``, which is true when no rule fired and the multipliers equal the declared
        ones.  ``pilot_c7`` decides nothing, and its ``proceed`` is true.
    """
    group = STAGES[stage][0]
    arms = study.GROUPS[group].spec.arms
    out: list[dict[str, Any]] = []
    for tag in study.ESTIMANDS:
        for arm in arms:
            frame = _arm(rows, group, tag, arm)
            if len(frame) < 2:
                continue
            found = study.metrics(frame)
            out.append(
                {
                    "estimand": tag,
                    "arm": arm,
                    "fits": len(frame),
                    **{name: metric.value for name, metric in found.items()},
                    **{f"{name}_mcse": metric.mcse for name, metric in found.items()},
                    "shown_share": float(frame["record_shown"].astype(int).mean()),
                    "max_weight": float(frame["record_max_weight"].max()),
                    "min_g_hat_cum": float(frame["record_min_g"].min()),
                    "seconds_per_fit": float(frame["record_seconds"].mean()),
                }
            )
    decision: dict[str, Any] = {"stage": stage, "proceed": True}
    if stage != "pilot":
        return pd.DataFrame(out), decision
    stops: list[dict[str, Any]] = []
    mcse_pair = dict.fromkeys(study.ETA, 0.0)
    for tag in study.ESTIMANDS:
        auto, ref = study.paired(_arm(rows, group, tag, "auto"), _arm(rows, group, tag, "ref"))
        if len(auto) < 2:
            continue
        mine, theirs = study.metrics(auto), study.metrics(ref)
        for name in study.ETA:
            _, mcse = study.relative(name, mine[name], theirs[name])
            mcse_pair[name] = max(mcse_pair[name], mcse)
        delta, mcse = study.relative("se_ratio", mine["se_ratio"], theirs["se_ratio"])
        upper = delta + STOP_Z * mcse
        stops.append(
            {
                "rule": "se_ratio_auto_minus_ref",
                "estimand": tag,
                "value": delta,
                "mcse": mcse,
                "upper": upper,
                "line": STOP_DIFFERENCE,
                "fired": bool(upper < STOP_DIFFERENCE),
            }
        )
        reference = theirs["se_ratio"]
        upper = reference.value + STOP_Z * reference.mcse
        stops.append(
            {
                "rule": "se_ratio_ref",
                "estimand": tag,
                "value": reference.value,
                "mcse": reference.mcse,
                "upper": upper,
                "line": STOP_REFERENCE,
                "fired": bool(upper < STOP_REFERENCE),
            }
        )
    multipliers = multiplier_rule(mcse_pair)
    stopped = any(stop["fired"] for stop in stops)
    matches = all(multipliers[name] == study.RELATIVE_MULTIPLIER[name] for name in study.ETA)
    decision |= {
        "stops": stops,
        "stopped": stopped,
        "mcse_pair": mcse_pair,
        "multipliers": multipliers,
        "declared_multipliers": dict(study.RELATIVE_MULTIPLIER),
        "multipliers_match": matches,
        "proceed": bool(not stopped and matches),
    }
    return pd.DataFrame(out), decision


def multiplier_rule(mcse_pair: Mapping[str, float]) -> dict[str, float]:
    """The declared rule: 3 for a metric whose pilot MCSE_pair exceeds ``eta / 2``, else 2."""
    return {
        name: WIDE_MULTIPLIER
        if math.isfinite(mcse_pair[name]) and mcse_pair[name] > study.ETA[name] / 2
        else BASE_MULTIPLIER
        for name in study.ETA
    }


def _commit() -> dict[str, Any]:
    """The commit the stage ran at, and whether the tree was clean."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    return {"head": git("rev-parse", "HEAD"), "clean": not git("status", "--porcelain")}


def run(stage: str, output: Path, *, n_jobs: int = STUDY_JOBS, smoke: int | None = None) -> dict:
    """Fit and read ``stage`` into ``output``; the decision, as ``<stage>-run.json`` holds it."""
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows = fit(stage, output, n_jobs=n_jobs, smoke=smoke)
    seconds = time.perf_counter() - started
    rows.to_csv(output / f"{stage}-rows.csv.gz", index=False)
    table, decision = readings(stage, rows)
    table.to_csv(output / f"{stage}-readings.csv", index=False)
    expected = len(keys(stage, smoke))
    fitted = int(rows["replicate"].nunique()) if len(rows) else 0
    decision |= {
        "smoke": smoke is not None,
        "keys": expected,
        "fitted_keys": fitted,
        "failed_keys": expected - fitted,
        "jobs": n_jobs,
        "seconds": round(seconds, 1),
        **_commit(),
    }
    (output / f"{stage}-run.json").write_text(json.dumps(decision, indent=2, default=float) + "\n")
    return decision


def main(argv: Sequence[str]) -> int:
    """The command line; exits 0 when the stage says proceed, 3 when it stops or the
    multipliers differ from the declared ones."""
    parser = argparse.ArgumentParser(prog="python -m tests.studies.cumulative_bound_rate_pilot")
    parser.add_argument("--stage", required=True, choices=sorted(STAGES))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--smoke", type=int, default=None)
    known = parser.parse_args(list(argv))
    decision = run(known.stage, known.output, n_jobs=known.jobs, smoke=known.smoke)
    print(json.dumps(decision, indent=2, default=float))
    return 0 if decision["proceed"] else 3


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
