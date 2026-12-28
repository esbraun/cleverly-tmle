r"""The pilot of ``cumulative-bound-omission`` (X340), run before the declared run.

It fits the cells of :data:`tests.studies.cumulative_bound_omission.CELLS` on a stream of its own,
so no pilot draw is a draw of the declared run, and writes each cell's gates and readings.

Rules declared before the pilot (:func:`decisions`).  A cell is declared when none applies:

* ``more rows``: in a cell with a ``reference`` gate the open fit covers less than
  :data:`REFERENCE_FLOOR` over all draws (cell ``k4``: :data:`FEW_CLUSTER_FLOOR`).  This concerns the law and not the rule.  A true coverage
  of .946 clears the floor with probability .99, and the declared gate passes a true .938 with .91;
* ``design review``: a share misses the line of its gate, the control covers too well, or a fit
  raised;
* ``reopen the plan``: the shown intervals of a ``kept`` or ``edge`` cell cover less than
  :data:`SHOWN_FLOOR`, or those of ``k4`` or ``b1``, or the ones of ``k4`` with a ratio under the
  cut, less than :data:`~tests.studies.cumulative_bound_omission.PRICE_FLOOR`.

A changed cell gets a new pilot on a new ``--stream``.

``python -m tests.studies.cumulative_bound_omission_pilot --output DIR [--jobs J] [--cells ...]
[--stream S]`` fits blocks of :data:`BLOCK` draws and writes one file per block, so a second call
into the same ``DIR`` fits only what is missing.  A file's name holds a digest of the cell, the
stream, the draws and the code, so no call reads a block that another design wrote.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Final

import pandas as pd

import cleverly
from tests.parallel import STUDY_JOBS
from tests.studies import cumulative_bound_omission as study

STREAM: Final = "x340-pilot"
BLOCK: Final = 25
REFERENCE_FLOOR: Final = 0.938
#: A shown coverage at the cut is .937 in theory, so a value under this one is no chance reading.
SHOWN_FLOOR: Final = 0.92
#: The floor of the open fit of ``k4``, which covers about .935 at 30 clusters.
FEW_CLUSTER_FLOOR: Final = 0.915

#: The draws of each cell, by its role, with the cells that take another number.
DRAWS: Final[Mapping[str, int]] = {
    "clipped": 4_000,
    "kept": 4_000,
    "edge": 6_000,
    "auto": 200,
    "derived": 1_000,
    "price": 6_000,
    "reported": 500,
}


def draws(cell: study.Cell) -> int:
    """The pilot draws of ``cell``."""
    return DRAWS[cell.role]


@functools.cache
def _code() -> str:
    """A digest of the library's source and the study's modules."""
    root = Path(cleverly.__file__).parent
    study_files = sorted(Path(__file__).parent.glob("*cumulative_bound_*.py"))
    # The cell-mean learners of most cells live beside another law.
    others = [Path(__file__).parents[1] / "discrete_law_hazard_time_varying.py"]
    # The law and the fit of k4 are those of another study.
    others += [
        Path(__file__).with_name(f"{name}.py")
        for name in (
            "few_cluster_longitudinal_designs",
            "few_cluster_floor",
            "clustered_panel_laws",
        )
    ]
    digest = hashlib.sha256()
    for path in [*sorted(root.rglob("*.py")), *study_files, *others]:
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def _path(cell: str, start: int, stop: int, stream: str, output: Path) -> Path:
    """The file of a block, whose name changes with everything that decides its rows."""
    text = "\x1f".join((repr(study.CELLS[cell]), stream, str(start), str(stop), _code()))
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return output / "blocks" / f"{cell}-{start:05d}-{digest}.parquet"


def _block(cell: str, start: int, stop: int, stream: str, output: Path) -> None:
    """Fit draws ``start`` to ``stop - 1`` of ``cell`` and write them as one file.

    A draw whose fit raises is left out of the rows and recorded in a ``.failures.json`` beside
    them.
    """
    path = _path(cell, start, stop, stream, output)
    if path.exists():
        return
    spec = study.CELLS[cell]
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index in range(start, stop):
        try:
            records += study.key_records(spec, index, stream, study.draw(spec, index, stream))
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            failures.append({"cell": cell, "replicate": index, "error": text[:300]})
    path.with_suffix(".failures.json").write_text(json.dumps(failures), encoding="utf-8")
    partial = path.with_suffix(".partial")
    pd.DataFrame(records).to_parquet(partial)
    partial.replace(path)


def fit(
    output: Path, cells: Sequence[str], jobs: int, stream: str = STREAM
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pilot rows of ``cells`` and their failures, from the files of ``output`` that exist."""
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
            if done % 50 == 0 or done == len(keys):
                print(f"{done} of {len(keys)} blocks", flush=True)
    paths = [_path(*key, stream, output) for key in keys]
    failures = [
        failure
        for path in paths
        for failure in json.loads(path.with_suffix(".failures.json").read_text(encoding="utf-8"))
    ]
    rows = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    return rows, pd.DataFrame(failures, columns=["cell", "replicate", "error"])


#: The gates that read shares, whose verdict in the pilot decides as it stands.
SHARE_GATES: Final = frozenset({"withheld", "old_line", "kept", "selection", "derived", "decision"})


def decisions(rows: pd.DataFrame, failures: pd.DataFrame | None = None) -> pd.DataFrame:
    """What the declared rules say of each cell: ``declare``, or every reason not to."""
    gates = study.gate_table(rows) if len(rows) else pd.DataFrame()
    failed = {} if failures is None else failures["cell"].value_counts().to_dict()
    out: list[dict[str, Any]] = []
    fitted = set(rows["cell"]) if len(rows) else set()
    for name in failed.keys() - fitted:
        lost = {"draws": 0, "failures": failed[name], "decision": "design review"}
        out.append({"cell": name, "role": study.CELLS[name].role, **lost})
    for name in (name for name in study.CELLS if name in fitted):
        role, frame = study.CELLS[name].role, study.pairs(rows, name)
        shown = frame.loc[frame["withheld"] == 0]
        own = gates.loc[gates["cell"] == name] if len(gates) else gates
        red = set(own.loc[own["verdict"] == "red", "gate"]) if len(own) else set()
        control = frame.loc[frame["level_ratio"] >= study.CUT] if role == "derived" else frame
        gap = float((control["covered"] - control["covered_open"]).mean())
        reasons = []
        priced = study.CELLS[name].floor == study.PRICE_FLOOR
        least = FEW_CLUSTER_FLOOR if priced else REFERENCE_FLOOR
        if role in ("clipped", "kept", "edge") and frame["covered_open"].mean() < least:
            reasons.append("more rows")
        covers = control["covered"].mean() >= study.CONTROL_CEILING or gap >= -study.CONTROL_LOSS
        if red & SHARE_GATES or failed.get(name) or (role in ("clipped", "derived") and covers):
            reasons.append("design review")
        least = study.PRICE_FLOOR if priced or role == "price" else SHOWN_FLOOR
        apart = priced or role == "price"
        added = shown.loc[shown["ratio"] < study.CUT, "covered"] if apart else shown["covered"]
        if apart and added.empty and "design review" not in reasons:
            # The cell exists to measure these draws.
            reasons.append("design review")
        if role in ("kept", "edge", "price") and min(shown["covered"].mean(), added.mean()) < least:
            reasons.append("reopen the plan")
        out.append(
            {
                "cell": name,
                "role": role,
                "draws": len(frame),
                "failures": failed.get(name, 0),
                "decision": ", ".join(reasons) or "declare",
            }
        )
    return pd.DataFrame(out)


def main(argv: Sequence[str]) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(prog="python -m tests.studies.cumulative_bound_omission_pilot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--cells", nargs="*", default=list(study.CELLS), choices=list(study.CELLS))
    parser.add_argument("--stream", default=STREAM, help="the name of the draws")
    given = parser.parse_args(list(argv))
    rows, failures = fit(given.output, given.cells, given.jobs, given.stream)
    print(f"stream {given.stream}, code {_code()[:12]}, {len(failures)} failures")
    rows.assign(stream=given.stream, code=_code()[:12]).to_parquet(given.output / "rows.parquet")
    if rows.empty:
        print(decisions(rows, failures).to_string(index=False))
        return 1
    for name, table in (
        ("gates", study.gate_table(rows)),
        ("readings", study.reading_table(rows)),
        ("failures", failures),
        ("decisions", decisions(rows, failures)),
    ):
        table.assign(stream=given.stream, code=_code()[:12]).to_csv(
            given.output / f"{name}.csv", index=False
        )
        print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    for library in ("OMP", "OPENBLAS", "MKL"):
        os.environ.setdefault(f"{library}_NUM_THREADS", "1")
    sys.exit(main(sys.argv[1:]))
