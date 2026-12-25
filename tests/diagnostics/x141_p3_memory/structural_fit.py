"""Fit the ``StructuralNestedMean`` guard's constants from its records (X141 part 3).

``python -m tests.diagnostics.x141_p3_memory.structural_fit FILE_OR_DIR`` reads the records
:mod:`.structural_run` wrote (a directory of ``*.json``, or the committed ``structural.jsonl``)
and fits :data:`cleverly.longitudinal._structural_memory.DRAW` and ``BAND``.

Each phase has its own linear program over its traced readings. A reading is the phase's peak
above the fit's entry: a draw's (``fit_draw``, with the draws before it kept) and the band's
(``bands``, where the fit built its band: a fit whose intervals are withheld returns from the
phase without a buffer, which :data:`BUILT` tells). The program keeps every reading at or under its prediction before the margin and
minimizes the largest ratio of a prediction to its reading over the readings of at least
:data:`SETTING` bytes; at that ratio, a second program minimizes the sum of ratios. ``MARGIN``
is then the least multiple of 0.05, at least :data:`FLOOR`, that lifts every resident-set
reading (``--resident`` and ``--tree`` records' ``whole``) to the margined prediction;
``WORKER_SHARE`` the least multiple of 0.05 of the widest history design (``8 n w``) a busy
worker holds that, beside the idle baseline (``WORKER_BYTES`` a started process,
``HELPER_BYTES``), covers each ``--tree`` record's workers (``children``); and ``FACTOR`` the largest margined prediction, workers included on a ``--tree``
record, over a whole peak of at least :data:`SETTING` bytes, rounded up to a quarter.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

from cleverly.estimators._memory import HELPER_BYTES, WORKER_BYTES
from cleverly.longitudinal import _structural_memory as guard

from .structural_cases import HELD

#: The longitudinal guards' margin, the floor of this family's.
FLOOR = 1.35

#: The least reading that sets the worst ratio and ``FACTOR``.
SETTING = 16 * 2**20

#: The least share of its buffer term a band phase allocates when it builds the band. The term is
#: twice the buffer, so a built band allocates at least half of it, and a phase that returns
#: without one allocates next to nothing.
BUILT = 0.25


def records(source: Path) -> list[dict[str, Any]]:
    """The records of a directory of ``*.json`` or of one ``.jsonl`` file."""
    if source.is_dir():
        return [json.loads(path.read_text()) for path in sorted(source.glob("*.json"))]
    return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]


def fitted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records the constants, the margin and the worker share are fitted on: every record but
    the held-out cells (``HELD``)."""
    return [row for row in rows if row["cell"] not in HELD]


def counts(record: dict[str, Any], **changes: Any) -> guard.StructuralCounts:
    """The counts the guard read for the record's fit."""
    return dataclasses.replace(guard.StructuralCounts(**record["counts"]), **changes)


def readings(rows: list[dict[str, Any]], phase: str) -> list[tuple[str, dict[str, float], float]]:
    """Each traced reading of ``phase`` (``"draw"`` or ``"band"``): name, terms, bytes."""
    out = []
    for record in rows:
        if record["mode"] != "traced":
            continue
        draws = [p for p in record["phases"] if p["phase"] == "fit_draw"]
        if phase == "draw":
            for index, p in enumerate(draws):
                terms = guard.draw_terms(counts(record, repeats=index + 1))
                peak = p["entry"] - record["entry"] + p["above"]
                out.append((f"{record['cell']}#draw{index}", terms, float(peak)))
        else:
            for p in record["phases"]:
                if p["phase"] == "bands":
                    terms = guard.band_terms(counts(record))
                    if p["above"] < BUILT * terms["band"]:
                        continue
                    peak = p["entry"] - record["entry"] + p["above"]
                    out.append((f"{record['cell']}#band", terms, float(peak)))
    return out


def fit_phase(rows: list[tuple[str, dict[str, float], float]], names: list[str]) -> np.ndarray:
    """One phase's constants, in the order of ``names``."""
    a = np.array([[terms[name] for name in names] for _, terms, _ in rows])
    b = np.array([max(peak, 1.0) for *_, peak in rows])
    setting = b >= SETTING
    k = a.shape[1]
    r = a / b[:, None]
    first = linprog(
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
    if first.status != 0:
        raise RuntimeError(first.message)
    worst = float(first.x[-1]) * (1 + 1e-6)
    second = linprog(
        r.sum(0),
        A_ub=np.vstack([r[setting], -r]),
        b_ub=np.r_[np.full(int(setting.sum()), worst), -np.ones(r.shape[0])],
        bounds=[(0, None)] * k,
        method="highs",
    )
    if second.status != 0:
        raise RuntimeError(second.message)
    # Rounded up, so every reading stays covered.
    return np.ceil(second.x * 100) / 100


def unmargined(record: dict[str, Any], draw: dict[str, float], band: dict[str, float]) -> float:
    """The record's larger phase under the constants, before the margin."""
    c = counts(record)
    return max(
        sum(draw[k] * v for k, v in guard.draw_terms(c).items()),
        sum(band[k] * v for k, v in guard.band_terms(c).items()),
    )


def least_margin(
    rows: list[dict[str, Any]], draw: dict[str, float], band: dict[str, float]
) -> float:
    """The least multiple of 0.05, at least :data:`FLOOR`, that lifts every resident-set peak to
    the margined larger phase."""
    return max(
        [FLOOR]
        + [
            math.ceil(r["whole"] / unmargined(r, draw, band) * 20) / 20
            for r in rows
            if r["mode"] in ("resident", "tree")
        ]
    )


def started(record: dict[str, Any]) -> int:
    """The fold workers the record's fit started."""
    return guard.started_workers(counts(record))


def least_share(rows: list[dict[str, Any]]) -> float:
    """The least multiple of 0.05 of the widest history design that, beside the idle baseline,
    covers each ``--tree`` record's busy workers."""
    share = 0.0
    for record in rows:
        if record["mode"] == "tree" and started(record) > 1:
            c = counts(record)
            above = record["children"] - started(record) * WORKER_BYTES - HELPER_BYTES
            share = max(share, above / (guard.busy_workers(c) * 8.0 * c.n * c.width))
    return math.ceil(share * 20 - 1e-9) / 20


def measured(record: dict[str, Any]) -> float:
    """The record's whole peak: this process, and its workers on a ``--tree`` record."""
    return float(record["whole"] + (record.get("children") or 0))


def predicted(
    record: dict[str, Any],
    draw: dict[str, float],
    band: dict[str, float],
    margin: float,
    share: float,
) -> float:
    """The margined prediction of what the record measured: the workers on a ``--tree``
    record only, as a traced or resident record measures this process alone."""
    phase = unmargined(record, draw, band)
    workers = 0.0
    if record["mode"] == "tree" and started(record) > 1:
        c = counts(record)
        workers = (
            started(record) * WORKER_BYTES
            + HELPER_BYTES
            + guard.busy_workers(c) * share * 8.0 * c.n * c.width
        )
    return margin * phase + workers


def worst(
    rows: list[dict[str, Any]],
    draw: dict[str, float],
    band: dict[str, float],
    margin: float,
    share: float,
) -> float:
    """The largest margined prediction over a whole peak of at least :data:`SETTING` bytes."""
    return max(
        predicted(r, draw, band, margin, share) / measured(r)
        for r in rows
        if measured(r) >= SETTING
    )


def measured_range(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """The bounds of each count of ``STRUCTURAL_RANGE`` over the records."""
    values: dict[str, list[int]] = {name: [] for name in guard.STRUCTURAL_RANGE}
    for record in rows:
        c = counts(record)
        for name in values:
            value = guard.started_workers(c) if name == "jobs" else getattr(c, name)
            values[name].append(int(value))
    return {name: (min(v), max(v)) for name, v in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    every = records(args.source)
    rows = fitted(every)
    constants = {}
    for phase, names in (("draw", list(guard.DRAW)), ("band", list(guard.BAND))):
        x = fit_phase(readings(rows, phase), names)
        constants[phase] = dict(zip(names, x.tolist(), strict=True))
        print(phase, constants[phase])
    draw, band = constants["draw"], constants["band"]
    margin = least_margin(rows, draw, band)
    share = least_share(rows)
    for record in every:
        value = predicted(record, draw, band, margin, share)
        print(
            f"{'held ' if record['cell'] in HELD else ''}{record['cell']:18s} {record['mode']:8s} whole {measured(record) / 2**20:8.1f} MiB"
            f"  predicted {value / 2**20:8.1f}  ratio {value / measured(record):5.2f}"
        )
    factor = math.ceil(worst(every, draw, band, margin, share) * 4) / 4
    print(f"MARGIN = {margin}\nWORKER_SHARE = {share}\nFACTOR = {factor}")
    print("RANGE =", measured_range(rows))


if __name__ == "__main__":
    main()
