"""Fit the direct Riesz phase's coefficients from the calibration records (X141 part 2, 2b).

``python -m tests.diagnostics.x141_riesz_memory.fit DIR`` reads every ``DIR/*.json`` that
:mod:`.run` wrote and fits :data:`cleverly.riesz._memory.COEFFICIENTS` to the terms of
:func:`cleverly.riesz._memory.terms`, with each stage fit's counts read as the guard reads them
(:func:`counts`).

The coefficients are found by a linear program that keeps every reading at or under its
prediction before the margin and minimizes the largest ratio of a prediction to its reading over the
readings of at least :data:`SETTING` bytes, the ratio ``FACTOR`` bounds; the margin is then the least multiple of 0.05,
at least :data:`FLOOR`, that lifts every reading to its prediction, and ``FACTOR`` the largest
margined prediction over a reading at least :data:`SETTING` bytes, rounded up to a quarter.
A reading is the larger of a stage fit's resident peak above its entry (``phases[*].above``)
and its traced peak (``phases[*].traced``): a later stage reuses pages an earlier one freed,
so its resident increment can read near zero while ``tracemalloc`` still sees its arrays.
Readings under :data:`SETTING` bound the prediction from below only: at a few MiB the
allocator's reuse, not the fit, decides the reading.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

from cleverly.riesz import _memory as riesz_memory
from cleverly.riesz._memory import StageCounts
from cleverly.riesz._moments import CACHE_BYTES

#: The point guard's margin, the floor of the phase's own.
FLOOR = 1.35

#: The inner folds of every cell (``DirectRiesz.inner_folds``' default).
INNER = 5

#: The least reading that sets ``FACTOR``.
SETTING = 64 * 2**20

TERMS = tuple(riesz_memory.COEFFICIENTS)


def counts(record: dict[str, Any], phase: dict[str, Any]) -> StageCounts:
    """One stage fit's counts, as the guard reads them before the fit."""
    p = int(max(phase["columns"]))
    n_train = int(max(phase["n_train"]))
    return StageCounts(
        n=int(phase["rows"] or record["n"]),
        p=p,
        n_train=n_train,
        members=int(phase["members"]),
        inner_folds=INNER,
        tuning=str(record["tuning"]),
        # As the guards read it: whether a stage's Gram is singular is known only once fitted.
        program=True,
        cache_threshold=CACHE_BYTES,
    )


def terms(record: dict[str, Any], phase: dict[str, Any]) -> np.ndarray:
    """The terms of one stage fit, in bytes, before their coefficients."""
    values = riesz_memory.terms(counts(record, phase))
    return np.array([values[key] for key in TERMS])


def readings(directory: Path) -> list[tuple[str, np.ndarray, float]]:
    """Each stage fit's name, terms and peak above entry."""
    out = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("error"):
            print("skipped", record["cell"], record["error"])
            continue
        for k, phase in enumerate(record["phases"]):
            peak = max(float(phase["above"]), float(phase.get("traced", 0)))
            out.append((f"{record['cell']}#{k}", terms(record, phase), peak))
    return out


def fit(rows: list[tuple[str, np.ndarray, float]]) -> tuple[np.ndarray, float, float]:
    """The coefficients, ``MARGIN`` and ``FACTOR``."""
    a = np.array([t for _, t, _ in rows])
    b = np.array([max(peak, 1.0) for *_, peak in rows])
    setting = b >= SETTING
    k = a.shape[1]
    # Variables (x, t): minimize the largest unmargined ratio t over the setting readings,
    # subject to every reading lying at or under its prediction before the margin, so the
    # margin is left whole for what the grid did not measure. Each row is divided by its
    # reading, so the program compares ratios, not bytes.
    r = a / b[:, None]
    result = linprog(
        np.r_[np.zeros(k), 1.0],
        A_ub=np.vstack(
            [
                np.hstack([r[setting], -np.ones((int(setting.sum()), 1))]),
                np.hstack([-r, np.zeros((r.shape[0], 1))]),
            ]
        ),
        b_ub=np.r_[np.zeros(int(setting.sum())), -np.ones(r.shape[0])],
        bounds=[(0, None)] * (k + 1),
        method="highs",
    )
    if result.status != 0:
        raise RuntimeError(result.message)
    # Second, at that largest ratio, the least sum of ratios over every reading, so the
    # readings the first program leaves free are not over-predicted for nothing.
    worst = float(result.x[-1]) * (1 + 1e-6)
    result = linprog(
        r.sum(0),
        A_ub=np.vstack([r[setting], -r]),
        b_ub=np.r_[np.full(int(setting.sum()), worst), -np.ones(r.shape[0])],
        bounds=[(0, None)] * k,
        method="highs",
    )
    if result.status != 0:
        raise RuntimeError(result.message)
    x = np.ceil(result.x * 100) / 100
    unmargined = a @ x
    margin = max(FLOOR, math.ceil(float(np.max(b / unmargined)) * 20) / 20)
    factor = math.ceil(float(np.max(margin * unmargined[setting] / b[setting])) * 4) / 4
    return x, margin, factor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = readings(args.directory)
    x, margin, factor = fit(rows)
    print("coefficients", dict(zip(TERMS, x.tolist(), strict=True)))
    print(f"MARGIN = {margin}\nFACTOR = {factor}")
    for (name, _terms, peak), predicted in zip(
        rows, margin * (np.array([r[1] for r in rows]) @ x), strict=True
    ):
        print(
            f"{name:40s} peak {peak / 2**20:9.1f} MiB  predicted {predicted / 2**20:9.1f}  ratio {predicted / max(peak, 1):6.2f}"
        )


if __name__ == "__main__":
    main()
