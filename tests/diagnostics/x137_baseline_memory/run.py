"""Run one calibration cell of the baselines' memory guard and write its record (X137 part D2).

``python -m tests.diagnostics.x137_baseline_memory.run CELL [--out DIR] [--resident]`` fits the
cell of :data:`.cases.CELLS` and writes ``DIR/CELL.json``. Run each cell in a fresh process with
one BLAS thread.

The traced mode (the default) runs under ``tracemalloc`` and records the peak of each phase of
:mod:`cleverly.longitudinal._baseline_memory` above the fit's entry, without the phases inside it:
``models`` (the mechanism, and the g-formula's models), ``simulation`` (one regimen each),
``cells`` (the recursion), ``band`` and ``bootstrap``. ``other`` is the peak outside all of them.
``--resident`` records the whole fit's peak from the kernel's high-water mark instead, with the
largest summed resident set of its worker processes (``children``), sampled each 50 ms.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import json
import os
import platform
import time
import tracemalloc
import warnings
from pathlib import Path
from typing import Any

from cleverly.utils.frames import available_backends
from tests.diagnostics.x141_p3_memory.structural_run import _Meter, _status, _Tree

from .cases import CELLS, estimator, frame


class _Phases:
    """The largest peak seen while each phase was the innermost one."""

    def __init__(self, meter: _Meter) -> None:
        self.meter = meter
        self.peaks: dict[str, int] = {}
        self.stack = ["other"]

    def _close(self) -> None:
        """Give the peak since the last boundary to the innermost phase, and start again."""
        name = self.stack[-1]
        self.peaks[name] = max(self.peaks.get(name, 0), self.meter.peak())
        self.meter.enter()

    def wrap(self, owner: Any, name: str, phase: str) -> None:
        """Record ``owner.name`` as ``phase``; inside a bootstrap, everything is ``bootstrap``."""
        original = getattr(owner, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            self._close()
            self.stack.append("bootstrap" if "bootstrap" in self.stack else phase)
            try:
                return original(*args, **kwargs)
            finally:
                self._close()
                self.stack.pop()

        setattr(owner, name, wrapped)


def _install(phases: _Phases) -> None:
    # The package exports a function under each module's name.
    engine = importlib.import_module("cleverly.longitudinal.estimator")
    gformula = importlib.import_module("cleverly.longitudinal.gformula")
    phases.wrap(engine, "fit_mechanism", "models")
    phases.wrap(gformula, "fit_models", "models")
    phases.wrap(gformula, "_simulate_plan", "simulation")
    phases.wrap(engine, "_run_baseline", "cells")
    phases.wrap(engine, "_run_gformula", "cells")
    phases.wrap(engine._SequentialEstimator, "_bands", "band")
    phases.wrap(engine, "run_bootstrap", "bootstrap")


def _capture(counts: list[Any]) -> None:
    """Record the counts the guard reads, and skip its check: a cell measures the fit."""
    from cleverly.longitudinal import _baseline_memory

    def check(budget: Any, fit_counts: Any) -> None:
        counts.append(fit_counts)

    _baseline_memory.check_baseline = check  # type: ignore[assignment]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cell")
    parser.add_argument("--out", default="records")
    parser.add_argument("--resident", action="store_true")
    args = parser.parse_args()
    cell = CELLS[args.cell]
    # The first policy frame imports every dataframe backend. That is the process's memory and not
    # the fit's: the guard reads the memory available after it.
    available_backends()
    data, keywords = frame(cell)
    model = estimator(cell)
    meter = _Meter(traced=not args.resident)
    counts: list[Any] = []
    _capture(counts)
    phases = _Phases(meter)
    if meter.traced:
        _install(phases)
        tracemalloc.start()
    entry = meter.enter()
    tree = _Tree() if args.resident else None
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with tree if tree is not None else contextlib.nullcontext():
            result = model.fit(data, **keywords)
    phases._close()
    record = {
        "cell": cell.name,
        "mode": "resident" if args.resident else "traced",
        "counts": dataclasses.asdict(counts[0]),
        "whole": max(phases.peaks.values()) - entry,
        "phases": {name: peak - entry for name, peak in phases.peaks.items()},
        "children": 0 if tree is None or cell.jobs == 1 else tree.peak,
        "wall": round(time.perf_counter() - start, 2),
        "estimates": len(result.estimates),
        "status": str(result.inference_status),
        "band": result.simultaneous is not None,
        "rss_entry": _status("VmRSS"),
        "machine": {"cpus": os.cpu_count(), "python": platform.python_version()},
        "threads": os.environ.get("OPENBLAS_NUM_THREADS"),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{cell.name}.json").write_text(json.dumps(record) + "\n")
    print(json.dumps({k: record[k] for k in ("cell", "mode", "whole", "children", "wall")}))


if __name__ == "__main__":
    main()
