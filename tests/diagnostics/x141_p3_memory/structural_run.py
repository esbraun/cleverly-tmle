"""Run one ``StructuralNestedMean`` calibration cell and write its record (X141 part 3).

``python -m tests.diagnostics.x141_p3_memory.structural_run CELL [--out DIR] [--resident | --tree]``
fits the cell of :data:`.structural_cases.CELLS` and writes ``DIR/CELL.json``. Run each cell in
a fresh process with one BLAS thread.

Traced mode (the default) runs under ``tracemalloc`` and records, per phase, the peak above the
phase's entry and what the phase leaves behind: the nuisances (``_fit_nuisances``), the
residuals (``_build_stage``), the solve (``_solve``), the estimates (``_estimates``), each
draw (``_fit_draw``) and the band (``_bands``). ``whole`` is the fit's peak above its entry.
``--resident`` records the same phases from the kernel's high-water mark instead
(``/proc/self/clear_refs`` reset at each phase's entry, ``VmHWM`` at its exit).
``--tree`` adds, to a resident run, the largest summed resident set of the fit's worker
processes (``children``), sampled each 50 ms.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import platform
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any

from .structural_cases import CELLS, estimator, frame


def _status(key: str) -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    raise KeyError(key)


def _reset_peak() -> None:
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")


class _Meter:
    """Peak above entry and retained bytes, traced or from the resident set."""

    def __init__(self, traced: bool) -> None:
        self.traced = traced

    def current(self) -> int:
        return tracemalloc.get_traced_memory()[0] if self.traced else _status("VmRSS")

    def enter(self) -> int:
        if self.traced:
            tracemalloc.reset_peak()
        else:
            _reset_peak()
        return self.current()

    def peak(self) -> int:
        return tracemalloc.get_traced_memory()[1] if self.traced else _status("VmHWM")


def _install(meter: _Meter, phases: list[dict[str, Any]], stack: list[list[int]]) -> None:
    """Wrap each phase. Phases nest (a draw holds the nuisances), and each one resets the
    peak at its entry, so a phase passes its absolute peak to the phase around it: ``stack``
    holds the largest absolute peak each open phase's inner phases reached."""
    from cleverly.longitudinal import structural

    def wrap(owner: Any, name: str) -> None:
        original = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            stack[-1][0] = max(stack[-1][0], meter.peak())
            entry = meter.enter()
            stack.append([entry])
            start = time.perf_counter()
            out = original(*args, **kwargs)
            peak = max(meter.peak(), stack.pop()[0])
            stack[-1][0] = max(stack[-1][0], peak)
            phases.append(
                {
                    "phase": name.lstrip("_"),
                    "entry": entry,
                    "above": peak - entry,
                    "retained": meter.current() - entry,
                    "wall": round(time.perf_counter() - start, 2),
                }
            )
            return out

        setattr(owner, name, wrapped)

    for name in ("_fit_nuisances", "_build_stage", "_solve"):
        wrap(structural, name)
    for name in ("_fit_draw", "_estimates", "_bands"):
        wrap(structural.StructuralNestedMean, name)


def _capture(counts: list[Any]) -> None:
    """Record the counts the guard reads, and skip its check: a cell measures the fit."""
    from cleverly.longitudinal import _structural_memory

    def check(budget: Any, fit_counts: Any) -> Any:
        counts.append(fit_counts)
        return _structural_memory.structural_prediction(fit_counts)

    _structural_memory.check_structural = check


class _Tree:
    """The largest summed resident set of this process's children, sampled each 50 ms."""

    def __init__(self) -> None:
        import threading

        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import psutil

        me = psutil.Process()
        while not self._stop.wait(0.05):
            total = 0
            for child in me.children(recursive=True):
                with contextlib.suppress(psutil.Error):
                    total += child.memory_info().rss
            self.peak = max(self.peak, total)

    def __enter__(self) -> _Tree:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cell")
    parser.add_argument("--out", default="records/structural")
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--tree", action="store_true")
    args = parser.parse_args()
    cell = CELLS[args.cell]
    data, keywords = frame(cell)
    model = estimator(cell)
    meter = _Meter(traced=not (args.resident or args.tree))
    phases: list[dict[str, Any]] = []
    counts: list[Any] = []
    _capture(counts)
    if meter.traced:
        tracemalloc.start()
    entry_rss = _status("VmRSS")
    entry = meter.enter()
    stack = [[entry]]
    _install(meter, phases, stack)
    start = time.perf_counter()
    tree = _Tree() if args.tree else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tree if tree is not None else contextlib.nullcontext():
            result = model.fit(data, **keywords)
    record = {
        "cell": cell.name,
        "mode": "tree" if args.tree else "resident" if args.resident else "traced",
        "children": None if tree is None else tree.peak,
        "settings": {k: v for k, v in vars(cell).items() if k != "name"},
        "counts": dataclasses.asdict(counts[0]),
        "entry": entry,
        "whole": max(meter.peak(), stack[0][0]) - entry,
        "retained": meter.current() - entry,
        "rss_entry": entry_rss,
        "wall": round(time.perf_counter() - start, 2),
        "estimates": len(result.estimates),
        "phases": phases,
        "machine": {"cpus": os.cpu_count(), "python": platform.python_version()},
        "threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cell.name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("cell", "mode", "whole", "retained", "wall")}))


if __name__ == "__main__":
    main()
