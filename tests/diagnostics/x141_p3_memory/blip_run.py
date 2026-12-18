"""Run one ``BlipProjection`` calibration cell and write its record (X141 part 3).

``python -m tests.diagnostics.x141_p3_memory.blip_run CELL [--out DIR] [--resident]`` fits the
cell of :data:`.blip_cases.CELLS` and writes ``DIR/CELL.json``. Run each cell in a fresh
process with one BLAS thread; a cell with ``jobs > 1`` alone.

Traced mode (the default) runs under ``tracemalloc`` and records, per phase, the peak above the
phase's entry and what the phase leaves behind: the features (``_evaluate``), the retention
(``fit_prefix_retention``), each node's stage A (``_fit_node``), its reading with the pre-node
stage (``_read_node``, which holds ``target_prefix``), the estimates (``_estimates``) and the
band (``_bands``), and the guard's pre-pass of each node's stage-A checks (``_stage_a_counts``).
The record keeps the counts the guard read (``counts``) and each phase's terms before their
constants (``terms``), which ``blip_fit.py`` fits against. ``whole`` is the fit's peak above its entry. ``--resident`` records the same
phases from the kernel's high-water mark (``/proc/self/clear_refs`` reset at each phase's
entry, ``VmHWM`` at its exit); with ``jobs > 1`` it misses the workers, whose peaks
``--tree`` adds by sampling every child's resident set each 50 ms.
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

from cleverly.longitudinal import _blip_memory

from .blip_cases import CELLS, estimator, frame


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


def _capture_counts(captured: dict[str, Any]) -> None:
    """Keep the counts the guard reads, and admit every cell: the calibration measures fits
    the guard may refuse on this machine."""
    from cleverly.longitudinal import _blip_memory

    def check(budget: Any, counts: Any) -> Any:
        del budget
        captured["counts"] = counts
        return _blip_memory.blip_prediction(counts)

    _blip_memory.check_blip = check  # type: ignore[assignment]


def _install(meter: _Meter, phases: list[dict[str, Any]], stack: list[list[int]]) -> None:
    """Wrap each phase. Phases nest (a node's reading holds its pre-node stage), and each one
    resets the peak at its entry, so a phase passes its absolute peak to the phase around it:
    ``stack`` holds the largest absolute peak each open phase's inner phases reached."""
    from cleverly.longitudinal import blip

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
            node = next((getattr(a, "time", None) for a in args if hasattr(a, "slots")), None)
            if node is None and name == "target_prefix":
                node = int(args[6])
            phases.append(
                {
                    "phase": name.lstrip("_"),
                    "node": node,
                    "entry": entry,
                    "above": peak - entry,
                    "retained": meter.current() - entry,
                    "wall": round(time.perf_counter() - start, 2),
                }
            )
            return out

        setattr(owner, name, wrapped)

    for name in ("target_prefix", "fit_prefix_retention", "_read_node"):
        wrap(blip, name)
    for name in ("_evaluate", "_stage_a_counts", "_fit_node", "_estimates", "_bands"):
        wrap(blip.BlipProjection, name)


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
    parser.add_argument("--out", default="records/blip")
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--tree", action="store_true")
    args = parser.parse_args()
    cell = CELLS[args.cell]
    data, keywords = frame(cell)
    model = estimator(cell)
    meter = _Meter(traced=not (args.resident or args.tree))
    phases: list[dict[str, Any]] = []
    if meter.traced:
        tracemalloc.start()
    entry_rss = _status("VmRSS")
    entry = meter.enter()
    stack = [[entry]]
    captured: dict[str, Any] = {}
    _capture_counts(captured)
    _install(meter, phases, stack)
    start = time.perf_counter()
    tree = _Tree() if args.tree else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if tree is not None:
            with tree:
                result = model.fit(data, **keywords)
        else:
            result = model.fit(data, **keywords)
    record = {
        "cell": cell.name,
        "mode": "tree" if args.tree else "resident" if args.resident else "traced",
        "settings": {k: v for k, v in vars(cell).items() if k != "name"},
        "children": None if tree is None else tree.peak,
        "entry": entry,
        "whole": max(meter.peak(), stack[0][0]) - entry,
        "retained": meter.current() - entry,
        "rss_entry": entry_rss,
        "wall": round(time.perf_counter() - start, 2),
        "estimates": len(result.estimates),
        "phases": phases,
        "counts": dataclasses.asdict(captured["counts"]),
        "terms": _blip_memory.phases(captured["counts"]),
        "machine": {"cpus": os.cpu_count(), "python": platform.python_version()},
        "threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cell.name}.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: record[k] for k in ("cell", "mode", "whole", "retained", "wall")}))


if __name__ == "__main__":
    main()
