r"""The pilot of ``msm-cumulative-bound`` (X338), run before the declared run.

It fits every gated stream of :mod:`tests.studies.msm_cumulative_bound` in the pilot's own phase of
the seeds, so no pilot draw is a draw of the declared run.

Rules declared before the pilot (:func:`decisions`).  The study is declared when every stream and the
whole study read ``declare``.  Otherwise a stream reads each reason that applies:

* ``failed draw``: a fit raised.
* ``risk``: the gates of the stream together pass the declared run with a probability under
  :data:`LEAST`, at the pilot's rates or under their posterior.  The whole study has the same line.
* ``reopen the plan``: the shown intervals cover less than :data:`SHOWN_FLOOR`, a control loses at
  most :data:`CONTROL_LOSS` of coverage on the withheld draws, or the ordinary stop holds.

A stop for ``risk`` goes to a diagnosis.  No law, size, threshold or seed changes to pass a red one.

``python -m tests.studies.msm_cumulative_bound_pilot --output DIR [--jobs J] [--streams ...]
[--shard i/k]`` fits blocks of :data:`BLOCK` draws and writes one file per block, so a second call
into the same ``DIR`` fits only what is missing.  A file's name holds a digest of the stream, the
draws and the code, so no call reads a block that another design wrote.  A shard writes its blocks
and no table.  Copy the ``blocks`` of every shard into one ``DIR`` and call without ``--shard`` for
the tables, which fits nothing then.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Final

import pandas as pd

import cleverly
from tests.canonical.sharded_run import parse_shard
from tests.parallel import STUDY_JOBS
from tests.studies import _msm_cumulative_bound_law as law
from tests.studies import msm_cumulative_bound as study
from tests.studies.canonical_msm_cumulative_bound import STUDY

BLOCK: Final = 50
#: The least probability that a stream, and the whole study, passes the declared run.
LEAST: Final = 0.90
SHOWN_FLOOR: Final = 0.90
CONTROL_LOSS: Final = 0.03
STREAMS: Final = tuple(key for key in law.STREAMS if study.draws(key, study.PILOT))

#: The study's modules that decide a row beside those that the run's record names.
_OWN: Final = ("tests/studies/msm_cumulative_bound_pilot.py",)

Block = tuple[str, int, int]


@functools.cache
def _code() -> str:
    """A digest of the library's source and of every study module that a run imports."""
    root = Path(cleverly.__file__).parent
    top = Path(__file__).parents[2]
    digest = hashlib.sha256()
    for path in [*sorted(root.rglob("*.py")), *(top / name for name in (*STUDY.modules, *_OWN))]:
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def _path(block: Block, output: Path) -> Path:
    """The file of a block, whose name changes with everything that decides its rows."""
    key, start, stop = block
    seeds = [seed.entropy for seed in law.seeds(key, study.PILOT, 0)]
    text = "\x1f".join((key, str(start), str(stop), str(seeds), _code()))
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return output / "blocks" / f"{key}-{start:06d}-{digest}.parquet"


def blocks(streams: Sequence[str], shard: tuple[int, int] = (1, 1)) -> list[Block]:
    """The blocks of the streams, or every ``k``-th of them for one shard of ``k``."""
    every = [
        (key, start, min(start + BLOCK, study.draws(key, study.PILOT)))
        for key in streams
        for start in range(0, study.draws(key, study.PILOT), BLOCK)
    ]
    index, total = shard
    return every[index - 1 :: total]


def _fit(block: Block, output: Path) -> None:
    """Fit the draws of a block and write them as one file.

    A draw whose fit raises is left out of the rows and recorded in a ``.failures.json`` beside
    them.
    """
    path = _path(block, output)
    if path.exists():
        return
    key, start, stop = block
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index in range(start, stop):
        begun = time.process_time()
        try:
            draw = study.pair(key, index, study.PILOT)
            records += study.arm_rows(draw, time.process_time() - begun)
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            failures.append({"stream": key, "replicate": index, "error": text[:300]})
    path.with_suffix(".failures.json").write_text(json.dumps(failures), encoding="utf-8")
    partial = path.with_suffix(".partial")
    pd.DataFrame(records).to_parquet(partial)
    partial.replace(path)


def fit(output: Path, chosen: Sequence[Block], jobs: int) -> None:
    """Fit the blocks that ``output`` does not hold yet."""
    (output / "blocks").mkdir(parents=True, exist_ok=True)
    left = [block for block in chosen if not _path(block, output).exists()]
    print(f"{len(left)} of {len(chosen)} blocks to fit", flush=True)
    if not left:
        return
    with ProcessPoolExecutor(jobs) as pool:
        running = [pool.submit(_fit, block, output) for block in left]
        for done, future in enumerate(as_completed(running), start=1):
            future.result()
            if done % 50 == 0 or done == len(left):
                print(f"{done} of {len(left)} blocks", flush=True)


def read(output: Path, chosen: Sequence[Block]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of the blocks, and their failures."""
    paths = [_path(block, output) for block in chosen]
    failures = [
        failure
        for path in paths
        for failure in json.loads(path.with_suffix(".failures.json").read_text(encoding="utf-8"))
    ]
    rows = pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
    return rows, pd.DataFrame(failures, columns=["stream", "replicate", "error"])


def _joint(gates: pd.DataFrame) -> dict[str, float]:
    """The least probability that every gate passes, whatever their dependence."""
    return {
        name: max(0.0, 1.0 - math.fsum(1.0 - value for value in gates[name]))
        for name in ("plug_in", "predictive")
    }


def decisions(rows: pd.DataFrame, failures: pd.DataFrame | None = None) -> pd.DataFrame:
    """What the declared rules say of each stream and of the whole study.

    Raises
    ------
    ValueError
        When a stream misses a pilot draw that no failure records, or holds one of another phase.
    """
    failed = {} if failures is None else failures["stream"].value_counts().to_dict()
    gates = study.gate_table(rows)
    ordinary = study.ordinary(rows)
    out: list[dict[str, Any]] = []
    for key in STREAMS:
        own = rows.loc[rows["stream"] == key]
        if set(own["phase"]) - {study.PILOT}:
            raise ValueError(f"{key} holds a draw of another phase")
        frame = study.pairs(rows, key)
        lost = failed.get(key, 0)
        if len(frame) + lost != study.draws(key, study.PILOT):
            raise ValueError(f"{key} holds {len(frame)} draws and {lost} failures")
        shown, caught = frame.loc[frame["shown"]], frame.loc[frame["caught"]]
        joint = _joint(gates.loc[gates["stream"] == key])
        reasons = []
        if lost:
            reasons.append("failed draw")
        if min(joint.values()) < LEAST:
            reasons.append("risk")
        reopen = len(shown) > 0 and shown["hit"].mean() < SHOWN_FLOOR
        if key.startswith(("C", "I")):
            loss = (caught["reference"].mean() - caught["hit"].mean()) if len(caught) else 0.0
            reopen |= loss <= CONTROL_LOSS
        if key == "O":
            reopen |= "stop" in ordinary.values() or ordinary["interval"] == "unassessed"
        if reopen:
            reasons.append("reopen the plan")
        out.append(
            {
                "stream": key,
                "draws": len(frame),
                "failures": lost,
                "shown": len(shown),
                "caught": len(caught),
                **joint,
                "decision": ", ".join(reasons) or "declare",
            }
        )
    whole = _joint(gates)
    every = all(row["decision"] == "declare" for row in out)
    out.append(
        {
            "stream": "whole",
            "draws": sum(row["draws"] for row in out),
            "failures": sum(row["failures"] for row in out),
            "shown": sum(row["shown"] for row in out),
            "caught": sum(row["caught"] for row in out),
            **whole,
            "decision": "declare" if every and min(whole.values()) >= LEAST else "stop",
        }
    )
    return pd.DataFrame(out)


def tables(rows: pd.DataFrame, failures: pd.DataFrame) -> Mapping[str, pd.DataFrame]:
    """The tables of a complete pilot."""
    return {
        "gates": study.gate_table(rows),
        "readings": study.reading_table(rows),
        "terms": study.term_table(rows),
        "ordinary": pd.DataFrame([study.ordinary(rows)]),
        "failures": failures,
        "decisions": decisions(rows, failures),
    }


def main(argv: Sequence[str]) -> int:
    """The command line."""
    parser = argparse.ArgumentParser(prog="python -m tests.studies.msm_cumulative_bound_pilot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=STUDY_JOBS)
    parser.add_argument("--streams", nargs="*", default=list(STREAMS), choices=list(STREAMS))
    parser.add_argument("--shard", type=parse_shard, default=None, help="i/k")
    given = parser.parse_args(list(argv))
    print(f"code {_code()[:12]}", flush=True)
    chosen = blocks(given.streams, given.shard or (1, 1))
    fit(given.output, chosen, given.jobs)
    rows, failures = read(given.output, chosen)
    print(
        f"{len(rows) // 2} draws, {len(failures)} failures, {rows['seconds'].sum() / 7200:.2f} CPU h"
    )
    if given.shard or set(given.streams) != set(STREAMS):
        return 0
    rows.assign(code=_code()[:12]).to_parquet(given.output / "rows.parquet")
    for name, table in tables(rows, failures).items():
        table.assign(code=_code()[:12]).to_csv(given.output / f"{name}.csv", index=False)
        print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    for library in ("OMP", "OPENBLAS", "MKL"):
        os.environ.setdefault(f"{library}_NUM_THREADS", "1")
    sys.exit(main(sys.argv[1:]))
