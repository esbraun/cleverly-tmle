"""Fit the ``BlipProjection`` guard's constants from its records (X141 part 3).

``python -m tests.diagnostics.x141_p3_memory.blip_fit FILE_OR_DIR`` reads the records
:mod:`.blip_run` wrote (a directory of ``*.json``, or the committed ``blip.jsonl``) and fits
:data:`cleverly.longitudinal._blip_memory.BLIP`.

A traced record holds one reading per phase: its peak above the fit's entry. Each reading is
matched to the phase of :func:`~cleverly.longitudinal._blip_memory.phases` it measures: the
retention (``fit_prefix_retention``), a node's stage A (``_fit_node``, and the guard's pre-pass
``_stage_a_counts``), a node's reading (``_read_node``, which holds ``target_prefix``: the
node's pre-node phase where it has one, else its stage A) and the end (``_estimates`` and
``_bands``). One linear program over every reading keeps each one at or under its prediction
before the margin and minimizes the largest ratio of a prediction to its reading over the
readings of at least :data:`SETTING` bytes; at that ratio, a second program minimizes the sum
of ratios.

``MARGIN`` is then the least multiple of 0.05, at least :data:`FLOOR`, that lifts every
resident-set reading (``--resident`` records' ``whole``) to the margined prediction;
``WORKER_SHARE`` the least share of the largest phase that, with the shared baseline, covers
each ``--tree`` record's children; and ``FACTOR`` the largest margined prediction over a traced
or resident whole peak of at least :data:`SETTING` bytes, rounded up to a quarter.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linprog

from cleverly.estimators._memory import HELPER_BYTES, WORKER_BYTES
from cleverly.longitudinal import _blip_memory as guard

#: The longitudinal guards' margin, the floor of this family's.
FLOOR = 1.35

#: The least reading that sets the worst ratio and ``FACTOR``.
SETTING = 16 * 2**20


def records(source: Path) -> list[dict[str, Any]]:
    """The records of a directory of ``*.json`` or of one ``.jsonl`` file."""
    if source.is_dir():
        return [json.loads(path.read_text()) for path in sorted(source.glob("*.json"))]
    return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]


def counts(record: dict[str, Any]) -> guard.BlipCounts:
    """The counts the guard read for the record's fit."""
    values = dict(record["counts"])
    values["nodes"] = tuple(guard.NodeCounts(**node) for node in values["nodes"])
    return guard.BlipCounts(**values)


def terms(record: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Each phase's terms for the record's counts, read by the current model."""
    return guard.phases(counts(record))


def _phase(record: dict[str, Any], reading: dict[str, Any]) -> str | None:
    """The modelled phase a traced reading measures, or ``None`` for one the model leaves to
    the phases around it (the features, read before any learner)."""
    name, node = reading["phase"], reading["node"]
    if name == "fit_prefix_retention":
        return "retention"
    if name in ("fit_node", "stage_a_counts"):
        return f"A{node}"
    if name in ("read_node", "target_prefix"):
        return (
            f"P{node}"
            if any(n["time"] == node and n["prefixed"] for n in record["counts"]["nodes"])
            else f"A{node}"
        )
    if name in ("estimates", "bands"):
        return "final"
    return None


#: Lower bounds of the constants of terms whose size is known: a node's stage A is at least the
#: longitudinal guard's draw of its fit, unmargined.
LOWER = {"A_draw": 1.0}

#: Readings that a larger phase's prediction covers but that set no ratio: the guard's pre-pass
#: and the reading of a node without a pre-node stage, both under their node's stage A.
COVERED = ("stage_a_counts",)


def _sets(record: dict[str, Any], reading: dict[str, Any]) -> bool:
    if reading["phase"] in COVERED:
        return False
    if reading["phase"] in ("read_node", "target_prefix"):
        return _phase(record, reading) != f"A{reading['node']}"
    return True


def readings(rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, float], float]]:
    """Each traced reading: its name, the terms of its phase, and its bytes above entry.

    A reading that sets no ratio (:data:`COVERED`, and a node's reading without a pre-node
    stage) is named with a trailing ``~``; :func:`fit` keeps it covered."""
    out = []
    for record in rows:
        if record["mode"] != "traced":
            continue
        phases = terms(record)
        for reading in record["phases"]:
            phase = _phase(record, reading)
            if phase is None:
                continue
            peak = reading["entry"] - record["entry"] + reading["above"]
            name = f"{record['cell']}#{reading['phase']}{reading['node'] or ''}"
            if not _sets(record, reading):
                name += "~"
            out.append((name, phases[phase], float(peak)))
    return out


def fit(rows: list[tuple[str, dict[str, float], float]], names: list[str]) -> np.ndarray:
    """The constants, in the order of ``names``."""
    a = np.array([[terms.get(name, 0.0) for name in names] for _, terms, _ in rows])
    b = np.array([max(peak, 1.0) for *_, peak in rows])
    setting = (b >= SETTING) & np.array([not name.endswith("~") for name, *_ in rows])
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
        bounds=[(LOWER.get(name, 0.0), None) for name in names] + [(0, None)],
        method="highs",
    )
    if first.status != 0:
        raise RuntimeError(first.message)
    worst = float(first.x[-1]) * (1 + 1e-6)
    second = linprog(
        r.sum(0),
        A_ub=np.vstack([r[setting], -r]),
        b_ub=np.r_[np.full(int(setting.sum()), worst), -np.ones(r.shape[0])],
        bounds=[(LOWER.get(name, 0.0), None) for name in names],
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
    names = list(guard.BLIP)
    constants = dict(zip(names, fit(readings(rows), names).tolist(), strict=True))
    print("BLIP", constants)

    def largest(record: dict[str, Any]) -> float:
        return max(
            sum(constants[k] * v for k, v in phase.items()) for phase in terms(record).values()
        )

    resident = [r for r in rows if r["mode"] == "resident"]
    margin = max([FLOOR] + [math.ceil(r["whole"] / largest(r) * 20) / 20 for r in resident])
    share = 0.0
    for record in rows:
        if record["mode"] != "tree":
            continue
        started = min(record["counts"]["jobs"], record["counts"]["folds"])
        above = record["children"] - started * WORKER_BYTES - HELPER_BYTES
        share = max(share, above / (started * largest(record)))
    share = math.ceil(share * 20) / 20
    factor = 0.0
    for record in rows:
        started = min(record["counts"]["jobs"], record["counts"]["folds"])
        workers = (
            started * (share * largest(record) + WORKER_BYTES) + HELPER_BYTES
            # A traced or resident record measures this process alone; a --tree record adds
            # the workers' resident sets.
            if started > 1 and record["mode"] == "tree"
            else 0.0
        )
        predicted = margin * largest(record) + workers
        whole = record["whole"] + (record["children"] or 0)
        ratio = predicted / max(whole, 1)
        if whole >= SETTING:
            factor = max(factor, ratio)
        print(
            f"{record['cell']:18s} {record['mode']:8s} whole {whole / 2**20:8.1f} MiB"
            f"  predicted {predicted / 2**20:8.1f}  ratio {ratio:5.2f}"
        )
    print(
        f"BLIP_MARGIN = {margin}\nWORKER_SHARE = {share}\nBLIP_FACTOR = {math.ceil(factor * 4) / 4}"
    )


if __name__ == "__main__":
    main()
