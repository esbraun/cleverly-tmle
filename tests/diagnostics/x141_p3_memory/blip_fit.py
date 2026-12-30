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

from .blip_cases import HELD

#: The longitudinal guards' margin, the floor of this family's.
FLOOR = 1.35

#: The least reading that sets the worst ratio and ``FACTOR``.
SETTING = 16 * 2**20


def records(source: Path) -> list[dict[str, Any]]:
    """The records of a directory of ``*.json`` or of one ``.jsonl`` file."""
    if source.is_dir():
        return [json.loads(path.read_text()) for path in sorted(source.glob("*.json"))]
    return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]


def fitted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records the constants, the margin and the worker share are fitted on: every record but
    the held-out cells (``HELD``)."""
    return [row for row in rows if row["cell"] not in HELD]


def counts(record: dict[str, Any]) -> guard.BlipCounts:
    """The counts the guard read for the record's fit."""
    values = dict(record["counts"])
    values["nodes"] = tuple(guard.NodeCounts(**node) for node in values["nodes"])
    # The grid's first records predate the count; only the eliminate cells eliminate a cause.
    values.setdefault("eliminated", record["settings"]["outcome"] == "eliminate")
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
    if name == "evaluate":
        return f"A{min(n['time'] for n in record['counts']['nodes'])}"
    return None


#: Lower bounds of the constants of terms whose size is known: a node's stage A is at least the
#: longitudinal guard's draw of its fit, unmargined.
LOWER = {"A_draw": 1.0}

#: Readings that a larger phase's prediction covers but that set no ratio: the features before
#: any learner and the guard's pre-pass, under stage A of the first declared node and of their
#: node, and the reading of a node without a pre-node stage, under its stage A.
COVERED = ("evaluate", "stage_a_counts")


def started(record: dict[str, Any]) -> int:
    """The worker processes the record's fit started."""
    return guard.started_workers(counts(record))


def busy(record: dict[str, Any]) -> int:
    """The workers of the record's fit that held a fold at once."""
    return guard.busy_workers(counts(record))


def _sets(record: dict[str, Any], reading: dict[str, Any]) -> bool:
    if reading["phase"] in COVERED:
        return False
    # With workers the fold fits run outside the traced process: covered, setting nothing.
    if started(record) > 1:
        return False
    if reading["phase"] in ("read_node", "target_prefix"):
        return _phase(record, reading) != f"A{reading['node']}"
    return True


def readings(rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, float], float]]:
    """Each traced reading: its name, the terms of its phase, and its bytes above entry.

    A reading that sets no ratio (:data:`COVERED`, a node's reading without a pre-node stage,
    and every reading of a fit with workers) is named with a trailing ``~``; :func:`fit` keeps
    it covered."""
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


def largest(record: dict[str, Any], constants: dict[str, float]) -> float:
    """The record's largest phase under ``constants``, before the margin."""
    return max(sum(constants[k] * v for k, v in phase.items()) for phase in terms(record).values())


def least_margin(rows: list[dict[str, Any]], constants: dict[str, float]) -> float:
    """The least multiple of 0.05, at least :data:`FLOOR`, that lifts every resident-set peak of
    this process (``--resident`` and ``--tree`` records' ``whole``) to the margined phase."""
    return max(
        [FLOOR]
        + [
            math.ceil(r["whole"] / largest(r, constants) * 20) / 20
            for r in rows
            if r["mode"] in ("resident", "tree")
        ]
    )


def least_share(rows: list[dict[str, Any]], constants: dict[str, float]) -> float:
    """The least multiple of 0.05 of the largest phase that, beside the shared baseline, covers
    each ``--tree`` record's workers."""
    share = 0.0
    for record in rows:
        if record["mode"] == "tree":
            above = record["children"] - started(record) * WORKER_BYTES - HELPER_BYTES
            share = max(share, above / (busy(record) * largest(record, constants)))
    return math.ceil(share * 20) / 20


def measured(record: dict[str, Any]) -> float:
    """The record's whole peak: this process, and its workers on a ``--tree`` record."""
    return float(record["whole"] + (record["children"] or 0))


def predicted(
    record: dict[str, Any], constants: dict[str, float], margin: float, share: float
) -> float:
    """The margined prediction of what the record measured: the workers on a ``--tree``
    record only, as a traced or resident record measures this process alone."""
    phase = largest(record, constants)
    workers = 0.0
    if started(record) > 1 and record["mode"] == "tree":
        workers = started(record) * WORKER_BYTES + HELPER_BYTES + busy(record) * share * phase
    return margin * phase + workers


def worst(
    rows: list[dict[str, Any]], constants: dict[str, float], margin: float, share: float
) -> float:
    """The largest prediction over a whole peak of at least :data:`SETTING` bytes, among the
    records that measure every process: a traced or resident record of a fit with workers
    does not."""
    return max(
        predicted(r, constants, margin, share) / measured(r)
        for r in rows
        if measured(r) >= SETTING and (started(r) == 1 or r["mode"] == "tree")
    )


def measured_range(rows: list[dict[str, Any]]) -> dict[str, tuple[int, int]]:
    """The bounds of each count of :data:`~cleverly.longitudinal._blip_memory.BLIP_RANGE`
    over the records."""
    values: dict[str, list[int]] = {name: [] for name in guard.BLIP_RANGE}
    for record in rows:
        c = counts(record)
        values["n"].append(c.n)
        values["nodes"].append(len(c.nodes))
        values["time"].append(max(node.time for node in c.nodes))
        values["width"].append(c.width)
        values["folds"].append(c.folds)
        values["jobs"].append(guard.started_workers(c))
        values["levels"].append(max(node.levels for node in c.nodes))
        values["slots"].append(max(node.slots for node in c.nodes))
        values["features"].append(max(node.features for node in c.nodes))
        values["causes"].append(c.causes)
    return {name: (min(v), max(v)) for name, v in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    every = records(args.source)
    rows = fitted(every)
    names = list(guard.BLIP)
    constants = dict(zip(names, fit(readings(rows), names).tolist(), strict=True))
    print("BLIP", constants)
    margin = least_margin(rows, constants)
    share = least_share(rows, constants)
    for record in every:
        ratio = predicted(record, constants, margin, share) / measured(record)
        print(
            f"{'held ' if record['cell'] in HELD else ''}{record['cell']:18s} {record['mode']:8s} whole {measured(record) / 2**20:8.1f} MiB"
            f"  ratio {ratio:5.2f}"
        )
    factor = math.ceil(worst(every, constants, margin, share) * 4) / 4
    print(f"BLIP_MARGIN = {margin}\nWORKER_SHARE = {share}\nBLIP_FACTOR = {factor}")
    print("BLIP_RANGE =", measured_range(rows))


if __name__ == "__main__":
    main()
