"""X141 part 2, C2: one direct Riesz fit, measured, on whichever commit is imported.

``python -m tests.diagnostics.x141_p2_c2.run CELL --mode {time,plan} --label LABEL --out FILE``
fits the C2 cell ``CELL`` (:data:`CELLS`, ``rows/X141/p2/plan.md`` section 6) once in this
process and appends one JSON line to ``FILE``. The fixtures are the part 2 calibration's
(:mod:`tests.diagnostics.x141_riesz_memory.cases`): a binary treatment on the default
dictionary, a shift policy on a dose, and ``RieszLTMLE`` with two nodes, with GLM learners and
ten outer folds.

The same file measures main and the candidate: run it with ``PYTHONPATH=<commit>/src:<this
checkout>`` so that ``cleverly`` comes from the commit measured and ``tests`` from this
checkout. The record names the ``cleverly`` it imported and its commit.

``--mode plan`` records the guard's prediction from the planned-fit preview without fitting
(the candidate only). ``--mode time`` records the fit's wall seconds, the representer's own
seconds (``engine.fit_point`` on a point fit), the process's ``VmHWM`` reset just before the
fit (``/proc/self/clear_refs``), so it is the fit's own peak, the resident set at the start of
the fit, and each planned dictionary's columns. ``--no-cache`` forbids the appendix tuning's
block cache (``cleverly.riesz._moments._NO_CACHE``, the candidate only).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import time
import warnings
from pathlib import Path
from typing import Any

from tests.diagnostics.x141_riesz_memory.cases import Cell, effect, method

#: The C2 cells (plan section 6). Names read ``<family>-n<rows>-d<covariates>[-appendix]``.
CELLS: dict[str, Cell] = {
    cell.name: cell
    for cell in (
        Cell("arm-n2000-d3", "arm", 2_000),
        Cell("arm-n8000-d3", "arm", 8_000),
        Cell("arm-n30000-d3", "arm", 30_000),
        Cell("arm-n100000-d3", "arm", 100_000),
        Cell("arm-n400000-d3", "arm", 400_000),
        Cell("arm-n1000000-d3", "arm", 1_000_000),
        Cell("arm-n1000000-d2", "arm", 1_000_000, d=2),
        Cell("policy-n100000-d2", "policy", 100_000, d=2, members=1),
        Cell("arm-n30000-d3-appendix", "arm", 30_000, tuning="appendix"),
        Cell("ltmle-n30000-d3", "ltmle", 30_000, nodes=2),
    )
}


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


def _effect(cell: Cell) -> Any:
    """The cell's effect; a policy cell reads one shift of a dose (``cases`` reads two)."""
    if cell.family != "policy":
        return effect(cell)
    import numpy as np
    import pandas as pd
    from scipy.special import expit

    import cleverly
    from cleverly.interventions import Shift, Support

    # ``cases.point_effect``'s policy law, with one shift.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(cell.n, cell.d))
    names = [f"x{j}" for j in range(cell.d)]
    a = 2 + 0.4 * np.tanh(x[:, 0]) + rng.uniform(-1.4, 1.4, size=cell.n)
    y = rng.binomial(1, expit(0.5 * a + 0.3 * x[:, 1]))
    frame = pd.DataFrame(x, columns=names).assign(a=a, y=y)
    design = cleverly.PointTreatment(
        outcome="y",
        treatment="a",
        adjustment=names,
        treatment_kind="continuous",
        treatment_support=Support(-1.0, 7.0),
    )
    study = cleverly.CausalStudy(frame, design=design)
    return study.identify(cleverly.ModifiedTreatmentPolicy([Shift(0.5, cap=None)]))


def _install_timer(record: dict[str, Any]) -> None:
    """Time the point representer's fit (``engine.fit_point``) and record its columns."""
    from cleverly.riesz import engine

    original = engine.fit_point
    record["representer_wall"] = 0.0

    def timed(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            record["representer_wall"] += time.perf_counter() - start

    engine.fit_point = timed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cell", choices=sorted(CELLS))
    parser.add_argument("--mode", choices=("time", "plan"), required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help="max_memory_bytes, for a cell whose prediction exceeds the memory available",
    )
    args = parser.parse_args()

    import cleverly

    source = Path(cleverly.__file__).resolve().parents[2]
    cell = CELLS[args.cell]
    record: dict[str, Any] = {
        "cell": args.cell,
        "mode": args.mode,
        "label": args.label,
        "no_cache": args.no_cache,
        "budget": args.budget,
        "cleverly": str(Path(cleverly.__file__).resolve()),
        "commit": _commit(source),
        "threads": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    if args.no_cache:
        from cleverly.riesz import _moments

        _moments._NO_CACHE = True
    identified = _effect(cell)
    chosen = method(cell)
    if args.budget is not None:
        chosen = chosen.with_overrides(max_memory_bytes=args.budget)
    if args.mode == "plan":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = identified.planned_fits(chosen)
        notes = [str(note) for note in plan.notes if "predicted to need" in str(note)]
        record["notes"] = notes
        found = [re.search(r"\(([\d,]+) bytes\)", note) for note in notes]
        record["predicted"] = next(
            (int(m.group(1).replace(",", "")) for m in found if m is not None), None
        )
        with open(args.out, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps({k: record.get(k) for k in ("cell", "label", "predicted")}))
        return
    if cell.family != "ltmle":
        _install_timer(record)
    _reset_peak()
    record["rss_start"] = _status("VmRSS")
    start = time.perf_counter()
    error = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            identified.estimate(chosen)
    except Exception as caught:
        error = f"{type(caught).__name__}: {caught}"[:500]
    record["wall"] = time.perf_counter() - start
    record["vmhwm"] = _status("VmHWM")
    record["peak_above_start"] = record["vmhwm"] - record["rss_start"]
    record["error"] = error
    with open(args.out, "a") as handle:
        handle.write(json.dumps(record) + "\n")
    print(json.dumps({k: record.get(k) for k in ("cell", "label", "wall", "vmhwm", "error")}))


if __name__ == "__main__":
    main()
