"""Fit the ``StructuralNestedMean`` guard's constants from its records (X141 part 3).

``python -m tests.diagnostics.x141_p3_memory.structural_fit FILE_OR_DIR`` reads the records
:mod:`.structural_run` wrote (a directory of ``*.json``, or the committed ``structural.jsonl``)
and fits :data:`cleverly.longitudinal._structural_memory.DRAW` and ``BAND``.

Each phase has its own linear program over its traced readings. A reading is the phase's peak
above the fit's entry: a draw's (``fit_draw``, with the draws before it kept) and the band's
(``bands``). The program keeps every reading at or under its prediction before the margin and
minimizes the largest ratio of a prediction to its reading over the readings of at least
:data:`SETTING` bytes; at that ratio, a second program minimizes the sum of ratios. ``MARGIN``
is then the least multiple of 0.05, at least :data:`FLOOR`, that lifts every resident-set
reading (``--resident`` records' ``whole``) to the margined prediction, and ``FACTOR`` the
largest margined prediction over a traced or resident whole peak of at least :data:`SETTING`
bytes, rounded up to a quarter.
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

from cleverly.longitudinal import _structural_memory as guard

#: The longitudinal guards' margin, the floor of this family's.
FLOOR = 1.35

#: The least reading that sets the worst ratio and ``FACTOR``.
SETTING = 16 * 2**20


def records(source: Path) -> list[dict[str, Any]]:
    """The records of a directory of ``*.json`` or of one ``.jsonl`` file."""
    if source.is_dir():
        return [json.loads(path.read_text()) for path in sorted(source.glob("*.json"))]
    return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    rows = records(args.source)
    constants = {}
    for phase, names in (("draw", list(guard.DRAW)), ("band", list(guard.BAND))):
        x = fit_phase(readings(rows, phase), names)
        constants[phase] = dict(zip(names, x.tolist(), strict=True))
        print(phase, constants[phase])

    def unmargined(record: dict[str, Any]) -> float:
        c = counts(record)
        draw = sum(constants["draw"][k] * v for k, v in guard.draw_terms(c).items())
        band = sum(constants["band"][k] * v for k, v in guard.band_terms(c).items())
        return max(draw, band)

    resident = [r for r in rows if r["mode"] == "resident"]
    margin = max([FLOOR] + [math.ceil(r["whole"] / unmargined(r) * 20) / 20 for r in resident])
    factor = 0.0
    for record in rows:
        predicted = margin * unmargined(record)
        ratio = predicted / max(record["whole"], 1)
        if record["whole"] >= SETTING:
            factor = max(factor, ratio)
        print(
            f"{record['cell']:18s} {record['mode']:8s} whole {record['whole'] / 2**20:8.1f} MiB"
            f"  predicted {predicted / 2**20:8.1f}  ratio {ratio:5.2f}"
        )
    print(f"MARGIN = {margin}\nFACTOR = {math.ceil(factor * 4) / 4}")


if __name__ == "__main__":
    main()
