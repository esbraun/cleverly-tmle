r"""The pilot of ``cumulative-bound-omission`` (X340), run before the declared run.

It fits the cells of :data:`tests.studies.cumulative_bound_omission.CELLS` on the pilot stream,
so no pilot draw is a draw of the declared run, and writes each cell's gates and readings.

Rules declared before the pilot (:func:`decisions`):

* a cell with a ``reference`` gate is declared only if the open fit covers at least
  :data:`REFERENCE_FLOOR` over all draws.  This concerns the law and not the rule.  If it does
  not, the law gets more rows and a new pilot on a new stream;
* the coverage of the shown intervals never moves a cell.  In a ``kept`` or ``edge`` cell a value
  under .925 reopens the plan;
* a cell whose shares miss a line of its gates, or whose control covers too well, goes back to the
  design review.  A share is read as it stands, and a coverage at its point estimate.

``python -m tests.studies.cumulative_bound_omission_pilot --output DIR [--jobs J] [--cells ...]``
fits blocks of :data:`BLOCK` draws and writes one file per block, so a second call into the same
``DIR`` fits only what is missing.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Final

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import cumulative_bound_omission as study

STREAM: Final = "x340-pilot"
BLOCK: Final = 25
REFERENCE_FLOOR: Final = 0.943

#: The draws of each cell, by its role, with the cells that take another number.
DRAWS: Final[Mapping[str, int]] = {
    "clipped": 2_000,
    "kept": 2_000,
    "edge": 4_000,
    "auto": 200,
    "derived": 1_000,
    "reported": 500,
}


def draws(cell: study.Cell) -> int:
    """The pilot draws of ``cell``."""
    return DRAWS[cell.role]


def _block(cell: str, start: int, stop: int, stream: str, output: Path) -> Path:
    """Fit draws ``start`` to ``stop - 1`` of ``cell`` and write them as one file."""
    path = output / "blocks" / f"{cell}-{start:05d}.parquet"
    if not path.exists():
        spec = study.CELLS[cell]
        records: list[dict[str, Any]] = []
        for index in range(start, stop):
            records += study.key_records(spec, index, stream, study.draw(spec, index, stream))
        partial = path.with_suffix(".partial")
        pd.DataFrame(records).to_parquet(partial)
        partial.replace(path)
    return path


def fit(output: Path, cells: Sequence[str], jobs: int, stream: str = STREAM) -> pd.DataFrame:
    """Every pilot row of ``cells``, from the files of ``output`` where they exist."""
    (output / "blocks").mkdir(parents=True, exist_ok=True)
    keys = [
        (name, start, min(start + BLOCK, draws(study.CELLS[name])))
        for name in cells
        for start in range(0, draws(study.CELLS[name]), BLOCK)
    ]
    # The longest fits first, so that no worker ends on one of them alone.
    keys.sort(key=lambda key: -study.CELLS[key[0]].n)
    with ProcessPoolExecutor(jobs) as pool:
        running = [pool.submit(_block, *key, stream, output) for key in keys]
        for done, future in enumerate(as_completed(running), start=1):
            future.result()
            if done % 50 == 0:
                print(f"{done} of {len(keys)} blocks", flush=True)
    return pd.concat(
        [
            pd.read_parquet(output / "blocks" / f"{name}-{start:05d}.parquet")
            for name, start, _ in keys
        ],
        ignore_index=True,
    )


#: The gates that read shares, whose verdict in the pilot decides as it stands.
SHARE_GATES: Final = frozenset({"withheld", "old_line", "kept", "selection", "derived"})


def decisions(rows: pd.DataFrame) -> pd.DataFrame:
    """What the declared rules say of each cell: ``declare``, ``more rows``, ``design review`` or
    ``reopen the plan``."""
    gates = study.gate_table(rows)
    out = []
    for name in (name for name in study.CELLS if name in set(rows["cell"])):
        role, frame = study.CELLS[name].role, study.pairs(rows, name)
        shown = frame.loc[frame["withheld"] == 0]
        verdict = "declare"
        if role in ("clipped", "kept", "edge") and frame["covered_open"].mean() < REFERENCE_FLOOR:
            verdict = "more rows"
        own = gates.loc[gates["cell"] == name] if len(gates) else gates
        red = set(own.loc[own["verdict"] == "red", "gate"]) if len(own) else set()
        control = frame.loc[frame["level_ratio"] >= study.CUT] if role == "derived" else frame
        gap = float((control["covered"] - control["covered_open"]).mean())
        if red & SHARE_GATES or (
            role in ("clipped", "derived")
            and not (
                control["covered"].mean() < study.CONTROL_CEILING and gap < -study.CONTROL_LOSS
            )
        ):
            verdict = "design review"
        if role in ("kept", "edge") and shown["covered"].mean() < study.COVERAGE_FLOOR:
            verdict = "reopen the plan"
        out.append({"cell": name, "role": role, "draws": len(frame), "decision": verdict})
    return pd.DataFrame(out)


def main(argv: Sequence[str]) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(prog="python -m tests.studies.cumulative_bound_omission_pilot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--cells", nargs="*", default=list(study.CELLS), choices=list(study.CELLS))
    given = parser.parse_args(list(argv))
    rows = fit(given.output, given.cells, given.jobs)
    rows.to_parquet(given.output / "rows.parquet")
    for name, table in (
        ("gates", study.gate_table(rows)),
        ("readings", study.reading_table(rows)),
        ("decisions", decisions(rows)),
    ):
        table.to_csv(given.output / f"{name}.csv", index=False)
        print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    for library in ("OMP", "OPENBLAS", "MKL"):
        os.environ.setdefault(f"{library}_NUM_THREADS", "1")
    sys.exit(main(sys.argv[1:]))
