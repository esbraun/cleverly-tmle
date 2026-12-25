"""Fit the constants of the baselines' memory guard from its records (X137 part D2).

``python -m tests.diagnostics.x137_baseline_memory.fit FILE_OR_DIR`` reads the records :mod:`.run`
wrote (a directory, searched for ``*.json``, or the committed ``records.jsonl``) and prints
:data:`cleverly.longitudinal._baseline_memory.CONSTANTS` and the settings beside it.

Only the :data:`.cases.FIT` cells set a number:

- ``CONSTANTS``: for each estimator and phase, the linear program of
  :func:`tests.diagnostics.x141_p3_memory.structural_fit.fit_phase` over the phase's own traced
  peaks. A cell's largest phase also covers its resident peak, raised by ``RUN_NOISE``, over the
  margin. That peak holds the memory that LAPACK allocates outside the trace. A term that carries
  less than 1% of every cell's prediction is dropped and the program run again. Each kept term prints with the cell that sets it: the active constraint to which it
  contributes most.
- ``BOOTSTRAP_SHARE``: the least multiple of 0.05 of a replicate's largest phase that, beside the
  kept records, covers the traced peak of the bootstrap in this process.
- ``WORKER_SHARE``: the least multiple of 0.05, from ``BASELINE_MARGIN`` up, of a replicate's
  largest phase that a busy worker holds, beside the idle baselines and ``BUSY_WORKER_BYTES``, on the records with workers.

``FACTOR`` is the largest prediction over a resident peak of at least :data:`GATE` bytes, over
every cell, rounded up to a quarter.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from cleverly.estimators._memory import HELPER_BYTES, WORKER_BYTES
from cleverly.longitudinal import _baseline_memory as guard
from tests.diagnostics.x141_p3_memory.structural_fit import fit_phase

from .cases import CHECK, ESTIMATORS, FIT

#: The least resident peak that the upper limit applies to: below it allocator noise sets the ratio.
GATE = 64 * 2**20

#: How far over a resident peak its constraint lies. The peak of one fit differs between processes:
#: repeats of the interaction fits under a policy fell in two groups up to 13% apart, and a record
#: holds one run.
RUN_NOISE = 1.15

#: The least share of some fit cell's prediction that a kept term carries.
IDLE = 0.01

Constants = dict[str, dict[str, dict[str, float]]]


def records(source: Path) -> list[dict[str, Any]]:
    """The records of a directory of ``*.json`` files or of one ``.jsonl`` file."""
    if source.is_dir():
        return [json.loads(path.read_text()) for path in sorted(source.rglob("*.json"))]
    return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]


def fitted(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records of the fit cells."""
    return [row for row in rows if row["cell"] in FIT]


def counts(record: dict[str, Any]) -> guard.BaselineCounts:
    """The counts the guard read for the record's fit."""
    values = dict(record["counts"])
    return guard.BaselineCounts(**{**values, "horizons": tuple(values["horizons"])})


def readings(
    rows: Iterable[dict[str, Any]], estimator: str, phase: str
) -> list[tuple[str, dict[str, float], float]]:
    """Each peak of one estimator's phase: the cell, the phase's terms, the bytes.

    The bytes are the traced peak, or on the cell's largest phase the resident peak over
    :data:`~cleverly.longitudinal._baseline_memory.BASELINE_MARGIN` and times :data:`RUN_NOISE`
    where that is more, less the terms that take no constant (:data:`~cleverly.longitudinal._baseline_memory.COUNTED`).
    """
    rows = list(rows)
    resident = {
        r["cell"]: RUN_NOISE * r["whole"] / guard.BASELINE_MARGIN
        for r in rows
        if r["mode"] == "resident"
    }
    out = []
    for record in rows:
        c, phases = counts(record), record["phases"]
        if record["mode"] == "traced" and c.estimator == estimator and phase in phases:
            peak = float(phases[phase])
            if phase == max(phases, key=lambda name: phases[name]):
                peak = max(peak, resident.get(record["cell"], 0.0))
            terms = guard.phase_terms(c, phase)
            peak -= sum(terms.pop(name, 0.0) for name in guard.COUNTED)
            out.append((record["cell"], terms, peak))
    return out


def fit_constants(rows: list[tuple[str, dict[str, float], float]]) -> dict[str, float]:
    """One phase's constants, refitted without the terms the program leaves idle: those that carry
    less than :data:`IDLE` of every cell's prediction, a zero constant among them."""
    names = [name for name in rows[0][1] if any(terms[name] > 0.0 for _, terms, _ in rows)]
    while True:
        values = fit_phase(rows, names)
        sums = [sum(v * t[k] for k, v in zip(names, values, strict=True)) for _, t, _ in rows]
        kept = [
            name
            for name, value in zip(names, values, strict=True)
            if any(value * t[name] >= IDLE * s for (_, t, _), s in zip(rows, sums, strict=True))
        ]
        if kept == names:
            return dict(zip(names, values.tolist(), strict=True))
        names = kept


def setters(
    rows: list[tuple[str, dict[str, float], float]], constants: dict[str, float]
) -> dict[str, str]:
    """For each constant, the cell whose peak sets it: of the readings the prediction meets
    (within the rounding of the constants), the one to which the term contributes most."""
    out = {}
    for name in constants:
        best = (0.0, "none")
        for cell, terms, peak in rows:
            predicted = sum(constants[k] * terms[k] for k in constants)
            if predicted <= 1.02 * peak:
                best = max(best, (constants[name] * terms[name] / predicted, cell))
        out[name] = f"{best[1]} ({best[0]:.0%} of its prediction)"
    return out


def _up(value: float, step: int = 20) -> float:
    """``value`` rounded up to a multiple of ``1 / step``."""
    return math.ceil(value * step - 1e-9) / step


def bootstrap_share(rows: Iterable[dict[str, Any]]) -> float:
    """The share of a replicate's largest phase that covers each traced bootstrap."""
    share = 0.0
    for record in rows:
        if record["mode"] == "traced" and "bootstrap" in record["phases"]:
            c = counts(record)
            above = record["phases"]["bootstrap"] - guard._records(c)
            share = max(share, above / guard.replicate_bytes(c))
    return _up(share)


def worker_share(rows: Iterable[dict[str, Any]]) -> float:
    """The share of a replicate's largest phase that covers each busy worker, at least the margin:
    a worker runs a whole replicate, and the prediction multiplies only this process by it."""
    share = guard.BASELINE_MARGIN
    for record in rows:
        c = counts(record)
        started = guard.started_workers(c)
        if record["children"] and started > 1:
            above = record["children"] - started * WORKER_BYTES - HELPER_BYTES
            each = above / min(started, c.bootstrap)
            share = max(share, (each - guard.BUSY_WORKER_BYTES) / guard.replicate_bytes(c))
    return _up(share)


def measured(record: dict[str, Any]) -> float:
    """The record's whole peak: this process, and its workers."""
    return float(record["whole"] + record["children"])


def ratio(record: dict[str, Any]) -> float:
    """The guard's prediction over the record's peak."""
    return guard.baseline_prediction(counts(record)).predicted / measured(record)


def worst(rows: Iterable[dict[str, Any]]) -> float:
    """The largest prediction over a resident peak of at least :data:`GATE` bytes."""
    return max(
        ratio(record)
        for record in rows
        if record["mode"] == "resident" and measured(record) >= GATE
    )


#: The counts the refusal states the measured bounds of.
RANGE = (
    *("n", "n_times", "width", "parameters", "regimens", "levels", "policies"),
    *("causes", "n_horizons", "cells", "jobs"),
)
DRAWS = ("n_draws", "n_derivative_draws", "labels")


def measured_range(rows: Iterable[dict[str, Any]], estimator: str) -> dict[str, tuple[int, int]]:
    """The bounds of each count over one estimator's fit cells."""
    cells = [c for c in map(counts, rows) if c.estimator == estimator]
    names = RANGE + (DRAWS if estimator == "parametric_gformula" else ())
    return {
        name: (
            min(guard.range_value(c, name) for c in cells),
            max(guard.range_value(c, name) for c in cells),
        )
        for name in names
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    every = records(args.source)
    rows = fitted(every)
    constants: Constants = {}
    for estimator in ESTIMATORS:
        constants[estimator] = {}
        for phase in guard.PHASES[estimator]:
            read = readings(rows, estimator, phase)
            constants[estimator][phase] = fit_constants(read)
            print(f"{estimator} {phase}")
            for name, cell in setters(read, constants[estimator][phase]).items():
                print(f"    {name:14s} {constants[estimator][phase][name]:12.2f}  set by {cell}")
    guard.CONSTANTS = constants
    guard.BOOTSTRAP_SHARE = bootstrap_share(rows)
    guard.WORKER_SHARE = worker_share(rows)
    for record in sorted(every, key=lambda row: (row["cell"] in CHECK, row["cell"])):
        c = counts(record)
        phases = guard.baseline_prediction(c).phases
        low = " LOW" if ratio(record) < 1.0 else ""
        if record["mode"] == "traced":
            short = [
                name
                for name, peak in record["phases"].items()
                if name != "other" and guard.BASELINE_MARGIN * phases[name] < peak
            ]
            low += f" LOW IN {short}" if short else ""
        print(
            f"{'check' if record['cell'] in CHECK else 'fit':5s} {record['cell']:32s} "
            f"{record['mode']:8s} {measured(record) / 2**20:8.1f} MiB  {ratio(record):5.2f}{low}"
        )
    print("CONSTANTS =", json.dumps(constants, indent=4))
    print("RANGE =", {estimator: measured_range(rows, estimator) for estimator in ESTIMATORS})
    print("BOOTSTRAP_SHARE =", guard.BOOTSTRAP_SHARE)
    print("WORKER_SHARE =", guard.WORKER_SHARE)
    print("MARGIN =", guard.BASELINE_MARGIN)
    print("FACTOR =", np.ceil(worst(every) * 4) / 4)


if __name__ == "__main__":
    main()
