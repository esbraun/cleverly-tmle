"""Fit the direct Riesz phase's coefficients from the calibration records (X141 part 2, 2b).

``python -m tests.diagnostics.x141_riesz_memory.fit DIR`` reads every ``DIR/*.json`` that
:mod:`.run` wrote and fits the phase's shape (plan section 3, "Memory guard"), in bytes, with
``p`` a stage's widest outer fold, ``m`` its members, ``K`` the inner folds, ``n`` its rows:

=============  ==============================================================================
term           what it counts
=============  ==============================================================================
``problems``   ``16 p^2`` per live problem: its unpacked ``G`` and its ``Boundedness`` basis;
               ``6 m`` live problems on the appendix route, one on the theorem route
``triangles``  ``4 p^2`` per packed triangle, ``K + 1`` per member
``transient``  ``p^2``: the larger of ``eigh``'s and ``lstsq``'s workspaces
``program``    ``16 p^2`` where the stage reaches ``linprog``: its ``A_ub`` and HiGHS's copies
``block``      one block of both states per member, at most ``BLOCK_BYTES``, and the kept
               cache, ``16 m n p``
``rows``       ``8 n (m + 1)``: the per-row vectors, the history and its states
``fixed``      1 MiB: the stage's Python objects and the allocator's arenas
=============  ==============================================================================

Each coefficient is the least that keeps every reading at or under its margined prediction,
found by a linear program that minimizes the sum of the predictions over the readings (as
``tests/diagnostics/x169_f2_memory/fit.py``); the margin is then the least multiple of 0.05,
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

#: The point guard's margin, the floor of the phase's own.
FLOOR = 1.35

#: The inner folds of every cell (``DirectRiesz.inner_folds``' default).
INNER = 5

#: The least reading that sets ``FACTOR``.
SETTING = 32 * 2**20

TERMS = ("problems", "triangles", "transient", "program", "block", "rows", "fixed")


def terms(record: dict[str, Any], phase: dict[str, Any]) -> np.ndarray:
    """The terms of one stage fit, in bytes, before their coefficients."""
    p = float(max(phase["columns"]))
    m = float(phase["members"])
    n = float(phase["rows"] or record["n"])
    live = 6.0 * m if record["tuning"] == "appendix" else 1.0
    cached = phase["calls"]["cached"] > 0
    rows = float(max(phase["n_train"]))
    block = m * min(float(record["block_bytes"]), 16.0 * rows * p) + (
        16.0 * m * n * p if cached else 0.0
    )
    program = 16.0 * p * p if phase["calls"]["linprog"] else 0.0
    return np.array(
        [
            16.0 * p * p * live,
            4.0 * p * p * (INNER + 1) * m,
            p * p,
            program,
            block,
            8.0 * n * (m + 1),
            float(2**20),
        ]
    )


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
    result = linprog(
        (a / b[:, None]).sum(0),
        A_ub=-a,
        b_ub=-b / FLOOR,
        bounds=[(0, None)] * a.shape[1],
        method="highs",
    )
    if result.status != 0:
        raise RuntimeError(result.message)
    x = np.ceil(result.x * 100) / 100
    unmargined = a @ x
    margin = max(FLOOR, math.ceil(float(np.max(b / unmargined)) * 20) / 20)
    setting = b >= SETTING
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
