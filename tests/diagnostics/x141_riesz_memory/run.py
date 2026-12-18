"""Run one calibration cell of the direct Riesz phase and write its record (X141 part 2, 2b).

``python -m tests.diagnostics.x141_riesz_memory.run CELL [--out DIR]`` fits the cell of
:data:`.cases.CELLS` in this process and writes ``DIR/CELL.json``. Run each cell in a fresh
process, one at a time, with ``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` and
``MKL_NUM_THREADS`` set as the brief says: the record holds the resident set, which another
process or a reused allocator would blur.

The record's ``phases`` hold one entry per Riesz stage fit (``fit_point``, or each node's
``_fit_stage``): the resident set at entry and the peak above it, read by resetting the
kernel's high-water mark (``/proc/self/clear_refs``) at entry and reading ``VmHWM`` at exit;
``tracemalloc``'s peak above its entry (``traced``), which pages an earlier stage freed cannot
hide but which misses LAPACK's and HiGHS's own workspaces (only where ``Cell.traced``: it
slows the solver's Python loops about fourfold, and a wide cell's one stage reads well
without it);
with each outer fold's columns and training rows, the members, the inner folds, whether the
block cache was kept and how many times ``linprog`` and ``eigh`` ran. ``whole`` is the fit's
``VmHWM`` above the resident set before it. Times are wall seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any

from .cases import CELLS, effect, method


def _status(key: str) -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    raise KeyError(key)


def _stage(stage: Any) -> str:
    if stage is None:
        return ""
    fields = getattr(stage, "__dict__", None) or {
        name: getattr(stage, name) for name in getattr(stage, "__slots__", ())
    }
    return ",".join(f"{k}={v}" for k, v in fields.items())


def _reset_peak() -> None:
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")


class _Counter:
    def __init__(self) -> None:
        self.calls = {"linprog": 0, "eigh": 0, "blocks": 0, "cached": 0}


def _install(phases: list[dict[str, Any]], counter: _Counter) -> None:
    """Wrap the stage fits, the dictionaries' planner and the solver's calls."""
    import numpy as np

    from cleverly.riesz import _moments, engine, longitudinal, min_distance

    def phase(fit: Any, kind: str) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            dictionaries = kwargs.get("dictionaries", args[5] if kind == "node" else args[4])
            folds = args[3] if kind == "node" else args[1]
            before = dict(counter.calls)
            entry = _status("VmRSS")
            tracing = tracemalloc.is_tracing()
            traced_entry = tracemalloc.get_traced_memory()[0] if tracing else 0
            if tracing:
                tracemalloc.reset_peak()
            _reset_peak()
            start = time.perf_counter()
            out = fit(*args, **kwargs)
            wall = time.perf_counter() - start
            peak = _status("VmHWM")
            traced = tracemalloc.get_traced_memory()[1] - traced_entry if tracing else 0
            phases.append(
                {
                    "kind": kind,
                    "stage": _stage(kwargs.get("stage")),
                    "entry": entry,
                    "above": peak - entry,
                    "traced": traced,
                    "wall": wall,
                    "columns": [int(d.n_columns) for d in dictionaries],
                    "n_train": [int(d.n_train) for d in dictionaries],
                    "folds": len(dictionaries),
                    "rows": int(np.asarray(folds.assignment).shape[0])
                    if hasattr(folds, "assignment")
                    else None,
                    "members": len(out.members),
                    "calls": {k: counter.calls[k] - before[k] for k in counter.calls},
                }
            )
            return out

        return wrapped

    engine.fit_point = phase(engine.fit_point, "point")
    longitudinal._fit_stage = phase(longitudinal._fit_stage, "node")

    linprog, eigh = min_distance.linprog, min_distance.np.linalg.eigh

    def counted_linprog(*args: Any, **kwargs: Any) -> Any:
        counter.calls["linprog"] += 1
        return linprog(*args, **kwargs)

    def counted_eigh(*args: Any, **kwargs: Any) -> Any:
        counter.calls["eigh"] += 1
        return eigh(*args, **kwargs)

    min_distance.linprog = counted_linprog
    np.linalg.eigh = counted_eigh
    init = _moments.Blocks.__init__

    def blocks(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        counter.calls["blocks"] += 1
        counter.calls["cached"] += int(self.cached)

    _moments.Blocks.__init__ = blocks  # type: ignore[method-assign]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=sorted(CELLS))
    parser.add_argument("--out", type=Path, default=Path("x141-riesz-memory"))
    args = parser.parse_args()
    cell = CELLS[args.cell]
    phases: list[dict[str, Any]] = []
    counter = _Counter()
    identified = effect(cell)
    chosen = method(cell)
    _install(phases, counter)
    import numpy as np

    from cleverly.riesz import _moments

    if not cell.cache:
        _moments.cached = lambda *args, **kwargs: False  # type: ignore[assignment]
    if cell.traced:
        tracemalloc.start()
    before = _status("VmRSS")
    _reset_peak()
    start = time.perf_counter()
    error = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            identified.estimate(chosen)
        except Exception as exc:  # recorded, not raised
            error = f"{type(exc).__name__}: {str(exc)[:400]}"
    wall = time.perf_counter() - start
    record = {
        "cell": cell.name,
        "family": cell.family,
        "n": cell.n,
        "d": cell.d,
        "tuning": cell.tuning,
        "policy": cell.family == "policy",
        "members": cell.members,
        "declared_columns": cell.columns,
        "nodes": cell.nodes,
        "inner_folds": int(cell.options.get("inner_folds", 5)),
        "cache": cell.cache,
        "before": before,
        "whole": _status("VmHWM") - before,
        "wall": wall,
        "error": error,
        "phases": phases,
        "block_bytes": _moments.BLOCK_BYTES,
        "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{cell.name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("cell", "whole", "wall", "error")}))


if __name__ == "__main__":
    main()
