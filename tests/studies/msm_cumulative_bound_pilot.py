r"""The pilot of ``msm-cumulative-bound`` (X338), run before the declared run.

It fits every gated stream of :mod:`tests.studies.msm_cumulative_bound` in the pilot's own phase of
the seeds, so no pilot draw is a draw of the declared run.

Rules declared before the pilot (:func:`decisions`).  The study is declared when every stream and the
whole study read ``declare``.  Otherwise a stream reads each reason that applies:

* ``failed draw``: a fit raised.
* ``risk``: the gates of the stream together pass the declared run with a probability under
  :data:`LEAST`, at the pilot's rates or under their posterior.  The whole study has the same line.
* ``reopen the plan``: the shown intervals cover less than .90 in a stream with a gate on shown
  draws, a control loses at most .03 of coverage on the withheld draws, or the ordinary stop holds.
  A control has no gate on shown draws.  Its gate ``withheld`` limits their number, and the readings
  report their coverage.

A stop for ``risk`` goes to a diagnosis.  No law, size, threshold or seed changes to pass a red one.

``python -m tests.studies.msm_cumulative_bound_pilot --output DIR --shard i/k [--jobs J]`` fits one
shard in blocks of :data:`BLOCK` draws.  A block is a row file and, written last, a record that names
its draws, failures, code and row digest.  A block without a sound record is fitted again.  A shard
stops sending blocks at its limits (:class:`Limits`) and then returns 3.  The same command resumes it.

``python -m tests.studies.msm_cumulative_bound_pilot --output DIR --collect`` reads the blocks of every
shard, copied into one ``DIR``.  It fits nothing, refuses a missing or foreign block, and returns 0
for ``declare`` and 1 for a stop.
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
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice, product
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
#: The columns of a row, with the full record of its fit.
COLUMNS: Final = (
    *("stream", "arm", "replicate", "n", "truth", "psi", "se", "covered"),
    *study.RECORD_COLUMNS,
    "detail",
)
#: The least probability that a stream, and the whole study, passes the declared run.
LEAST: Final = 0.90
#: The least shown coverage and the most of the loss that a control may show, in hundredths, so
#: that a count on the line is read as on the line.
SHOWN_FLOOR: Final = 90
CONTROL_LOSS: Final = 3
STREAMS: Final = tuple(key for key in law.STREAMS if study.draws(key, study.PILOT))

#: The study's modules that decide a row beside those that the run's record names.
_OWN: Final = ("tests/studies/msm_cumulative_bound_pilot.py",)

Block = tuple[str, int, int]


@dataclass(frozen=True)
class Limits:
    """Where a shard stops sending blocks."""

    #: Hours of this call, with room left for the longest block so far.
    hours: float = 7.0
    #: CPU hours of the shard's finished blocks over all its calls, with room left for one block of
    #: each worker.
    cpu_hours: float = 21.0
    #: The sum of the peak memory of this call's workers, in GB.
    memory: float = 12.0
    #: Draws of the shard whose fit raised.  A complete shard above it returns 3 too.
    failures: int = 5


PAIR_FACTS: Final = ("shown", "caught", "hit", "reference")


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


def _record(block: Block, output: Path) -> dict[str, Any] | None:
    """The record of a finished block, or ``None``.

    A block is finished when its record names it, its code and the digest of its rows, and when each
    of its draws is there once, as two rows or as a failure.
    """
    path = _path(block, output)
    try:
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (record["block"], record["code"], record["rows"]) != (list(block), _code(), digest):
            return None
        rows = pd.read_parquet(path, columns=["stream", "arm", "replicate"])
        held = [tuple(row) for row in rows.itertuples(index=False)]
        for lost in record["failures"]:
            held += [(lost["stream"], arm, lost["replicate"]) for arm in study.ARMS]
        {name: record[name] + 0.0 for name in ("cpu", "elapsed", "memory", "worker")}
    except (OSError, ValueError, KeyError, TypeError):
        return None
    key, start, stop = block
    return (
        record if sorted(held) == sorted(product((key,), study.ARMS, range(start, stop))) else None
    )


def _peak() -> float:
    """The peak memory of this process in GB."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def _fit(block: Block, output: Path) -> dict[str, Any]:
    """Fit the draws of a block, write the rows and then the record that makes the block count.

    A draw whose fit raises is left out of the rows and named in the record.
    """
    if (held := _record(block, output)) is not None:
        return held
    key, start, stop = block
    begun, cpu = time.monotonic(), time.process_time()
    records: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index in range(start, stop):
        before = time.process_time()
        try:
            draw = study.pair(key, index, study.PILOT)
            records += study.arm_rows(draw, time.process_time() - before)
        except Exception as error:
            text = f"{type(error).__name__}: {error}"
            failures.append({"stream": key, "replicate": index, "error": text[:300]})
    path = _path(block, output)
    partial = path.with_suffix(".partial")
    pd.DataFrame(records, columns=list(COLUMNS)).to_parquet(partial, compression="zstd")
    partial.replace(path)
    record = {
        "block": list(block),
        "code": _code(),
        "rows": hashlib.sha256(path.read_bytes()).hexdigest(),
        "failures": failures,
        "cpu": time.process_time() - cpu,
        "elapsed": time.monotonic() - begun,
        "memory": _peak(),
        "worker": os.getpid(),
    }
    partial.write_text(json.dumps(record), encoding="utf-8")
    partial.replace(path.with_suffix(".json"))
    return record


def fit(output: Path, chosen: Sequence[Block], jobs: int, limits: Limits = Limits()) -> str:
    """Fit the blocks that ``output`` does not hold yet, and say which limit stopped it, if any."""
    (output / "blocks").mkdir(parents=True, exist_ok=True)
    begun = time.monotonic()
    done = [record for block in chosen if (record := _record(block, output)) is not None]
    left = [block for block in chosen if _record(block, output) is None]
    print(f"{len(left)} of {len(chosen)} blocks to fit", flush=True)
    #: The peak of each worker of this call.
    peaks: dict[int, float] = {}
    longest = max((record["elapsed"] for record in done), default=0.0)

    def reached() -> str:
        if sum(len(record["failures"]) for record in done) > limits.failures:
            return "failures"
        cpu = sum(record["cpu"] for record in done)
        if cpu + jobs * longest >= 3600 * limits.cpu_hours:
            return "CPU time"
        if time.monotonic() - begun + longest > 3600 * limits.hours:
            return "time"
        if sum(peaks.values()) > limits.memory:
            return "memory"
        return ""

    waiting = iter(left)
    stop = reached()
    with ProcessPoolExecutor(jobs) as pool:
        running = {
            pool.submit(_fit, block, output) for block in ([] if stop else islice(waiting, jobs))
        }
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                record = future.result()
                done.append(record)
                peaks[record["worker"]] = record["memory"]
                longest = max(longest, record["elapsed"])
            stop = reached()
            for block in [] if stop else islice(waiting, len(finished)):
                running.add(pool.submit(_fit, block, output))
            if len(done) % 20 == 0 or not running:
                cpu = sum(record["cpu"] for record in done) / 3600
                print(f"{len(done)} of {len(chosen)} blocks, {cpu:.2f} CPU h", flush=True)
    failures = sum(len(record["failures"]) for record in done)
    print(
        f"peak memory of a worker {max(peaks.values(), default=0.0):.2f} GB, {failures} failed draws",
        flush=True,
    )
    # Too many failures stop a complete shard too.  The other limits then have nothing to stop.
    return stop if stop == "failures" or len(done) < len(chosen) else ""


def read(output: Path, chosen: Sequence[Block]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows of the blocks, and their failures.

    Raises
    ------
    ValueError
        When a block has no sound record (:func:`_record`).
    """
    records = [_record(block, output) for block in chosen]
    if None in records:
        raise ValueError(f"no finished block {chosen[records.index(None)]}")
    failures = [failure for record in records if record for failure in record["failures"]]
    parts = [pd.read_parquet(_path(block, output), columns=list(COLUMNS[:-1])) for block in chosen]
    rows = pd.concat([part for part in parts if len(part)] or parts[:1], ignore_index=True)
    return rows, pd.DataFrame(failures, columns=["stream", "replicate", "error"])


#: The pairs of a stream whose every fit raised.
NO_DRAWS: Final = pd.DataFrame({name: pd.Series(dtype=bool) for name in PAIR_FACTS})


def _joint(gates: pd.DataFrame) -> dict[str, float]:
    """The least probability that every gate passes, whatever their dependence."""
    if not len(gates):
        return {"plug_in": 0.0, "predictive": 0.0}
    return {
        name: max(0.0, 1.0 - math.fsum(1.0 - value for value in gates[name]))
        for name in ("plug_in", "predictive")
    }


def decisions(rows: pd.DataFrame, failures: pd.DataFrame | None = None) -> pd.DataFrame:
    """What the declared rules say of each stream and of the whole study.

    Raises
    ------
    ValueError
        When a stream does not hold each pilot draw once, as a pair or as a failure, or when a row
        belongs to another phase or stream.
    """
    lost = pd.DataFrame(columns=["stream", "replicate"]) if failures is None else failures
    if strangers := (set(rows["stream"]) | set(lost["stream"])) - set(STREAMS):
        raise ValueError(f"the pilot has no stream {sorted(strangers)}")
    if set(rows["phase"]) - {study.PILOT}:
        raise ValueError("a row belongs to another phase")
    gates = study.gate_table(rows)
    ordinary = study.ordinary(rows)
    out: list[dict[str, Any]] = []
    for key in STREAMS:
        gone = lost.loc[lost["stream"] == key, "replicate"].tolist()
        held = rows.loc[rows["stream"] == key]
        frame = study.pairs(rows, key) if len(held) else NO_DRAWS
        if sorted([*frame.index, *gone]) != list(range(study.draws(key, study.PILOT))):
            raise ValueError(f"{key} does not hold each pilot draw once")
        shown, caught = frame.loc[frame["shown"]], frame.loc[frame["caught"]]
        joint = _joint(gates.loc[gates["stream"] == key] if len(gates) else gates)
        reasons = []
        if gone:
            reasons.append("failed draw")
        if min(joint.values()) < LEAST:
            reasons.append("risk")
        judged = any(gate.group == "shown" for gate in study.gates(key))
        reopen = judged and 100 * int(shown["hit"].sum()) < SHOWN_FLOOR * len(shown)
        if key.startswith(("C", "I")):
            lead = int(caught["reference"].sum()) - int(caught["hit"].sum())
            reopen |= 100 * lead <= CONTROL_LOSS * len(caught)
        if key == "O":
            reopen |= "stop" in ordinary.values() or ordinary["interval"] == "unassessed"
        if reopen:
            reasons.append("reopen the plan")
        out.append(
            {
                "stream": key,
                "draws": len(frame),
                "failures": len(gone),
                "shown": len(shown),
                "caught": len(caught),
                **joint,
                "decision": ", ".join(reasons) or "declare",
            }
        )
    # A stream without a fit has no gates to add to the sum.
    whole = _joint(gates if all(row["draws"] for row in out) else gates.iloc[:0])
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
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--shard", type=parse_shard, help="i/k")
    task.add_argument("--collect", action="store_true", help="read every shard and decide")
    given = parser.parse_args(list(argv))
    print(f"code {_code()[:12]}", flush=True)
    if given.shard:
        stop = fit(given.output, blocks(STREAMS, given.shard), given.jobs)
        print(f"stopped by its limit on {stop}" if stop else "shard complete", flush=True)
        return 3 if stop else 0
    rows, failures = read(given.output, blocks(STREAMS))
    # Every table is built before the first is written.
    built = tables(rows, failures)
    rows.assign(code=_code()[:12]).to_parquet(given.output / "rows.parquet", compression="zstd")
    for name, table in built.items():
        table.assign(code=_code()[:12]).to_csv(given.output / f"{name}.csv", index=False)
        print(table.to_string(index=False))
    return int(built["decisions"]["decision"].iloc[-1] != "declare")


if __name__ == "__main__":
    for library in ("OMP", "OPENBLAS", "MKL"):
        os.environ.setdefault(f"{library}_NUM_THREADS", "1")
    sys.exit(main(sys.argv[1:]))
