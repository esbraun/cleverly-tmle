"""Fit the direct Riesz phase's coefficients from the calibration records (X141 part 2, 2b).

``python -m tests.diagnostics.x141_riesz_memory.fit`` reads the committed ``records.jsonl``
(or, given a directory, every ``*.json`` that :mod:`.run` wrote there; ``--pack`` then writes
them to ``records.jsonl``) and fits :data:`cleverly.riesz._memory.COEFFICIENTS` to the terms of
:func:`cleverly.riesz._memory.terms`, with each stage fit's counts read as the guard reads them
(:func:`counts`).

The coefficients are found by a linear program that keeps every reading at or under its
prediction before the margin and minimizes the largest ratio of a prediction to its reading
over the readings of at least :data:`SETTING` bytes. The terms the code allocates in full
(:data:`cleverly.riesz._memory.EXACT`) keep a coefficient of at least 1, and ``program`` at least
the linear program's own largest reading over its ``16 p^2`` term (``program.jsonl``, written
by :mod:`.program`): the grid's fits reach the program only on a narrow node. The margin is the least
multiple of 0.05, at least :data:`FLOOR`, that lifts every cell's readings to their prediction
when the program is fitted without that cell (leave one cell out), and ``FACTOR`` the largest
margined prediction over a reading of at least :data:`SETTING` bytes, rounded up to a quarter,
with the program left out as the guard leaves it out before the first learner.

Each reading's counts are the ones the run saw, not the guard's conservative ones: the linear
program's term counts only where a stage ran ``linprog``, and the block cache only where the
stage kept it (``calls``). The guard counts both always where they can happen.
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

#: The point guard's margin, the floor of the phase's own.
FLOOR = 1.35

#: The inner folds of a record that predates ``inner_folds`` in the record
#: (``DirectRiesz.inner_folds``' default).
INNER = 5

#: The least reading that sets ``FACTOR``.
SETTING = 64 * 2**20

TERMS = tuple(riesz_memory.COEFFICIENTS)


def counts(record: dict[str, Any], phase: dict[str, Any]) -> StageCounts:
    """One stage fit's counts, as the run saw them: the program where ``linprog`` ran, the
    cache where the stage kept it. The history is built before the stage, outside the
    reading, so it is 0 here."""
    p = int(max(phase["columns"]))
    n_train = int(max(phase["n_train"]))
    calls = phase.get("calls", {})
    return StageCounts(
        n=int(phase["rows"] or record["n"]),
        p=p,
        n_train=n_train,
        members=int(phase["members"]),
        inner_folds=int(record.get("inner_folds", INNER)),
        tuning=str(record["tuning"]),
        program=int(calls.get("linprog", 0)) > 0,
        # A threshold that keeps the cache exactly where the run kept it.
        cache_threshold=2**62 if int(calls.get("cached", 0)) > 0 else 0,
        shared=bool(record.get("policy", False)),
    )


def terms(record: dict[str, Any], phase: dict[str, Any]) -> np.ndarray:
    """The terms of one stage fit, in bytes, before their coefficients."""
    values = riesz_memory.terms(counts(record, phase))
    return np.array([values[key] for key in TERMS])


#: The linear program's own records (:mod:`.program`).
PROGRAM = Path(__file__).parent / "program.jsonl"

#: The committed records: one ``run.py`` record a line, sorted by cell.
RECORDS = Path(__file__).parent / "records.jsonl"


def records(path: Path = RECORDS) -> list[dict[str, Any]]:
    """The records of a directory of ``run.py`` outputs, or of a ``records.jsonl`` file."""
    if path.is_dir():
        found = [json.loads(item.read_text()) for item in sorted(path.glob("*.json"))]
    else:
        found = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted(found, key=lambda record: record["cell"])


def readings(path: Path = RECORDS) -> list[tuple[str, np.ndarray, float]]:
    """Each stage fit's name (``cell#index``), terms and peak above entry."""
    out = []
    for record in records(path):
        if record.get("error"):
            print("skipped", record["cell"], record["error"])
            continue
        for k, phase in enumerate(record["phases"]):
            peak = max(float(phase["above"]), float(phase.get("traced", 0)))
            out.append((f"{record['cell']}#{k}", terms(record, phase), peak))
    return out


def program_floor(path: Path = PROGRAM) -> float:
    """The ``program`` coefficient the linear program alone needs: the largest reading of
    :mod:`.program` over its ``16 p^2`` term, rounded up to a hundredth."""
    readings = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not readings or not all(int(r["linprog"]) == 1 for r in readings):
        raise RuntimeError("every program record must run the linear program once")
    ratio = max(float(r["above"]) / (16.0 * float(r["p"]) ** 2) for r in readings)
    return math.ceil(ratio * 100 - 1e-9) / 100


def floor(key: str) -> float:
    """A term's least coefficient: the linear program's own reading for ``program``, 1 for
    another term the code allocates in full, 0 otherwise."""
    if key == "program":
        return program_floor()
    return 1.0 if key in riesz_memory.EXACT else 0.0


def coefficients(rows: list[tuple[str, np.ndarray, float]]) -> np.ndarray:
    """The two linear programs' coefficients, rounded up to a hundredth."""
    a = np.array([t for _, t, _ in rows])
    b = np.array([max(peak, 1.0) for *_, peak in rows])
    setting = b >= SETTING
    k = a.shape[1]
    floors = [(floor(key), None) for key in TERMS]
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
        bounds=[*floors, (0, None)],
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
        bounds=floors,
        method="highs",
    )
    if result.status != 0:
        raise RuntimeError(result.message)
    # Rounded up to a hundredth, past a solver's last-digit noise on a value at its bound.
    return np.ceil(result.x * 100 - 1e-9) / 100 + 0.0


def upfront(a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Each reading's prediction as the guard makes it before the first learner: no program
    term, and the reserved part instead (:func:`cleverly.riesz._memory.program_allowance`, its
    columns read from the ``32 p^2`` transient term)."""
    guard = a.copy()
    guard[:, TERMS.index("program")] = 0.0
    columns = np.rint(np.sqrt(a[:, TERMS.index("transient")] / 32.0)).astype(int)
    reserved = np.array([riesz_memory.program_allowance(int(p)) for p in columns], dtype=float)
    return guard @ x + reserved


def fit(rows: list[tuple[str, np.ndarray, float]]) -> tuple[np.ndarray, float, float]:
    """The coefficients, ``MARGIN`` (leave one cell out) and ``FACTOR``."""
    x = coefficients(rows)
    a = np.array([t for _, t, _ in rows])
    b = np.array([max(peak, 1.0) for *_, peak in rows])
    cells = sorted({name.split("#")[0] for name, _, _ in rows})
    worst = 0.0
    for cell in cells:
        held = np.array([name.split("#")[0] == cell for name, _, _ in rows])
        if held.all():
            continue
        others = coefficients([row for row, out in zip(rows, held, strict=True) if not out])
        worst = max(worst, float(np.max(b[held] / (a[held] @ others))))
    margin = max(FLOOR, math.ceil(worst * 20) / 20)
    setting = b >= SETTING
    if not setting.any():
        raise RuntimeError(f"no reading reaches {SETTING:,} bytes, so FACTOR is not measured")
    # The factor is the check before the first learner's, which leaves the program out
    # (:func:`cleverly.riesz._memory.check_program` prices it when it runs).
    factor = math.ceil(float(np.max(margin * upfront(a, x)[setting] / b[setting])) * 4) / 4
    return x, margin, factor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, nargs="?", default=RECORDS)
    parser.add_argument(
        "--pack", action="store_true", help="write the directory's records to records.jsonl"
    )
    args = parser.parse_args()
    if args.pack:
        found = [record for record in records(args.path) if not record.get("error")]
        RECORDS.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in found))
    rows = readings(args.path)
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
