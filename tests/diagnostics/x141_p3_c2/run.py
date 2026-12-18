"""X141 part 3, C2: one censored ``BlipProjection`` fit, measured, on whichever commit is imported.

``python -m tests.diagnostics.x141_p3_c2.run CELL --mode {time,trace} --label LABEL --out FILE``
fits the C2 cell ``CELL`` (``k4-n30000``, ``k8-n100000``, ...: :func:`cell`) once in this
process and appends one JSON line to ``FILE``. The cell is the part 3 calibration's centre
(``tests/diagnostics/x141_p3_memory/blip_cases.py``: three nodes, all declared, a binary
treatment, ten baseline columns, censoring after each treatment, an end-of-study outcome, ten
folds, one worker, GLM learners) with ``k`` features per node at ``n`` units.

The same file measures main and the candidate: run it with ``PYTHONPATH=<commit>/src:<this
checkout>`` so that ``cleverly`` comes from the commit measured and ``tests`` from this checkout.
The record names the ``cleverly`` it imported, so a run on the wrong commit shows.

``--mode plan`` records the guard's prediction from the planned-fit preview without fitting
(the candidate only). ``--mode time`` runs without ``tracemalloc``: it records the fit's wall seconds, the process's
``VmHWM`` (reset just before the fit through ``/proc/self/clear_refs``, so it is the fit's own
peak, the frame included) and the resident set at the start of the fit. ``--mode trace`` starts
``tracemalloc`` before the fit and wraps ``target_prefix``: at each call's entry it reads the
current traced size, resets the peak, and records the increment, the peak above that entry, per
node. It also records each pre-node solve's shape ``(r, n)`` (``solve_stacked`` on the
candidate, ``solve_fluctuation`` on main, its design ``(n r, r)``), and, on the candidate, the
memory guard's prediction and each node's ``P_run`` terms (``rows/X141/p3/plan.md`` sections 3
and 6).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import subprocess
import time
import tracemalloc
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

#: The terms of the stage ``target_prefix`` builds, from ``prefix_terms`` (plan section 3).
P_RUN = ("P_q", "P_kq", "P_tq", "P_ktq")


def cell(name: str) -> Any:
    """``k<features>-n<units>[-K<folds>]``: the centre with those features, units and folds."""
    from tests.diagnostics.x141_p3_memory.blip_cases import CENTRE

    features, units, *rest = name.split("-")
    folds = int(rest[0][1:]) if rest else CENTRE.folds
    return replace(CENTRE, name=name, features=int(features[1:]), n=int(units[1:]), folds=folds)


def _status(key: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) * 1024
    return -1


def _reset_peak() -> None:
    with contextlib.suppress(OSError):  # not Linux
        Path("/proc/self/clear_refs").write_text("5")


def _commit(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _install_trace(record: dict[str, Any]) -> None:
    """Wrap ``target_prefix`` (increments) and the pre-node solve (shapes)."""
    import numpy as np

    from cleverly.longitudinal import _prefix, blip

    increments: dict[str, int] = {}
    solves: list[list[int]] = []
    record["prefix_increments"] = increments
    record["solves"] = solves
    original = blip.target_prefix

    def target_prefix(*args: Any, **kwargs: Any) -> Any:
        current, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        result = original(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
        key = str(result.time)
        increments[key] = max(increments.get(key, 0), peak - current)
        return result

    blip.target_prefix = target_prefix
    if hasattr(_prefix, "solve_stacked"):
        stacked = _prefix.solve_stacked

        def solve(outcome: Any, *args: Any, **kwargs: Any) -> Any:
            solves.append(list(np.shape(outcome)))
            return stacked(outcome, *args, **kwargs)

        _prefix.solve_stacked = solve
    else:
        dense = _prefix.solve_fluctuation

        def solve(outcome: Any, initial: Any, submodel: Any, *args: Any, **kwargs: Any) -> Any:
            rows, r = np.shape(submodel.observed)
            solves.append([int(r), int(rows // max(r, 1))])
            return dense(outcome, initial, submodel, *args, **kwargs)

        _prefix.solve_fluctuation = solve


def _install_guard(record: dict[str, Any]) -> None:
    """On the candidate, record the guard's prediction and each node's ``P_run`` terms."""
    try:
        from cleverly.longitudinal import _blip_memory
    except ImportError:
        return
    original = _blip_memory.blip_prediction

    def predict(counts: Any) -> Any:
        prediction = original(counts)
        record["predicted"] = int(prediction.predicted)
        record["p_run"] = {
            str(node.time): sum(
                _blip_memory.BLIP[name] * value
                for name, value in _blip_memory.prefix_terms(counts, node).items()
                if name in P_RUN
            )
            for node in counts.nodes
            if node.prefixed
        }
        record["components"] = {str(node.time): node.components for node in counts.nodes}
        return prediction

    # ``check_blip`` and the preview's note both call ``blip_prediction`` through the module.
    _blip_memory.blip_prediction = predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cell")
    parser.add_argument("--mode", choices=("time", "trace", "plan"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="max_memory_bytes on the candidate, for a cell whose prediction exceeds the memory "
        "available (the 300k and 1M cells); main has no guard",
    )
    args = parser.parse_args()

    import cleverly
    from tests.diagnostics.x141_p3_memory.blip_cases import estimator, frame

    source = Path(cleverly.__file__).resolve().parents[2]
    chosen = cell(args.cell)
    record: dict[str, Any] = {
        "cell": args.cell,
        "mode": args.mode,
        "label": args.label,
        "cleverly": str(Path(cleverly.__file__).resolve()),
        "commit": _commit(source),
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }
    data, keywords = frame(chosen, args.seed)
    fitted = estimator(chosen)
    if args.budget is not None and hasattr(fitted, "max_memory_bytes"):
        fitted.max_memory_bytes = args.budget
    record["budget"] = args.budget
    _install_guard(record)
    if args.mode == "plan":
        # The guard's prediction alone, from the planned-fit preview (no learner): the 1M
        # cell's gate (plan section 6).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            notes = fitted._planned_fits(data, **keywords).notes
        record["notes"] = [note for note in notes if "predicted to need" in note]
        with open(args.out, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps({k: record.get(k) for k in ("cell", "label", "predicted")}))
        return
    if args.mode == "trace":
        _install_trace(record)
        tracemalloc.start()
    _reset_peak()
    record["rss_start"] = _status("VmRSS")
    start = time.perf_counter()
    error = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted.fit(data, **keywords)
    except Exception as caught:
        error = f"{type(caught).__name__}: {caught}"[:500]
    record["wall"] = time.perf_counter() - start
    record["vmhwm"] = _status("VmHWM")
    record["peak_above_start"] = record["vmhwm"] - record["rss_start"]
    record["maxrss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if args.mode == "trace":
        record["traced_peak"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    record["error"] = error
    with open(args.out, "a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps({k: record[k] for k in ("cell", "label", "wall", "vmhwm", "error")}))


if __name__ == "__main__":
    main()
