r"""Pilot P0 of ``survival-calibration-continuous``, on its own seed stream (plan rev 5, section 5).

P0 fixes the merge threshold ``m`` and the F3 decision before the declaration and confirms the
switch sizes. It draws no declared sample: every key takes
:func:`~tests.studies.survival_calibration_continuous.sample_seed` on
:data:`~tests.studies.survival_calibration_continuous.PILOT_STREAM` (a smoke on
:data:`~tests.studies.survival_calibration_continuous.SMOKE_STREAM`), streams no declared cell
reads.

=============  ======  ========================================================================
group          keys    what it reads
=============  ======  ========================================================================
``fit-C``,     400     a fit of the law, read by both runs at every ``m`` of :data:`M_GRID`:
``fit-Cc``,    each    the false-alarm rate of each run and of either run, the merged groups
``fit-Ch``,            and the lowest group's events, the observed shares, the seconds per fit
``fit-C10``
``oracle-C``,  20,000  the same readings on the true curves (no fit), the Wald and merge
``oracle-Cc``, each    machinery's own size; the stop rule reads these
``oracle-Ch``,
``oracle-C10``
``fit-NPH``,   200     the switch sizes' power at ``m`` = 10 and the grid, which confirmed the
``fit-CW``     each    noncentrality search; superseded by the ``switch`` part below
``win-NPH``,   400     part ``switch`` (2026-12-07): each switch law's broken-run power at the
``win-NPHc``,  each    declared size on the windowed fits (Fix-21), with its size recorded
``win-CW``,
``win-CWc``
=============  ======  ========================================================================

``C10`` is ``C`` with an event share of about 0.10, a pilot-only law.

**The stop rule** (plan section 5). If the oracle rate on ``C`` or ``Cc`` exceeds 0.055 at
every ``m``, no declaration is made: the thread diagnoses the Wald and the merge within the row
and repeats P0.

**The switch rule** (2026-12-07). The noncentrality search's lambda overstates a fitted
test's power (the registered run read 0.88 to 0.97 where lambda near 24 predicts 0.95), so each
switch law's size is confirmed on 400 fits of the ``switch`` part: the broken run's rejection
rate at ``m`` = 10 must reach :data:`SWITCH_FLOOR`. A law below it steps up by
:data:`~tests.studies.survival_calibration_continuous_switch.STEP` and its group runs again
into a fresh directory, until it reaches the floor. The committed :data:`SWITCH_SUMMARY` holds
the confirming run of each law; the design test checks it against
:data:`~tests.studies._survival_calibration_laws.SWITCH`.

**Running.** ``python -m tests.studies.survival_calibration_continuous_pilot run --output DIR
--jobs J [--part oracle|fits|all] [--shard i/k] [--count K] [--smoke]``. The keys of each group
are cut into chunks (:data:`CHUNK`); a finished chunk is written to ``DIR/chunks/`` atomically
and a rerun into the same ``DIR`` skips it, so a stopped run resumes where it stopped. A shard
takes a contiguous block of every group's chunks. ``merge --output OUT DIR1 ... DIRk`` joins
the shards' chunks into ``OUT/p0-records.parquet`` and refuses a missing or doubled chunk;
``summary --output OUT`` writes ``p0-summary.json`` there, the summary the design test reads
once it is committed beside this module as :data:`SUMMARY`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_continuous as study

#: The merge thresholds P0 compares.
M_GRID: Final[tuple[int, ...]] = (5, 10, 20)
#: ``group -> (law, oracle, keys)``.
GROUPS: Final[Mapping[str, tuple[str, bool, int]]] = {
    **{f"oracle-{law}": (law, True, 20_000) for law in ("C", "Cc", "Ch", "C10")},
    **{f"fit-{law}": (law, False, 400) for law in ("C", "Cc", "Ch", "C10")},
    "fit-NPH": ("NPH", False, 200),
    "fit-CW": ("CW", False, 200),
    **{f"win-{law}": (law, False, 400) for law in ("NPH", "NPHc", "CW", "CWc")},
}
#: The ``switch`` part's groups, which confirm the switch sizes on the windowed fits.
_SWITCH_GROUPS: Final[tuple[str, ...]] = ("win-NPH", "win-NPHc", "win-CW", "win-CWc")
_ORACLE_GROUPS: Final[tuple[str, ...]] = tuple(g for g in GROUPS if GROUPS[g][1])
_FIT_GROUPS: Final[tuple[str, ...]] = tuple(
    g for g in GROUPS if not GROUPS[g][1] and g not in _SWITCH_GROUPS
)
#: The parts a run may take: the oracle groups (no fit), the fit groups, or both.
PARTS: Final[Mapping[str, tuple[str, ...]]] = {
    "oracle": _ORACLE_GROUPS,
    "fits": _FIT_GROUPS,
    "all": (*_ORACLE_GROUPS, *_FIT_GROUPS),
    "switch": _SWITCH_GROUPS,
}
#: Keys per checkpoint chunk.
CHUNK: Final[Mapping[bool, int]] = {True: 500, False: 5}
#: The committed summary, once P0 has run.
SUMMARY: Final[Path] = Path(__file__).with_name("survival_calibration_continuous_p0.json")
#: The committed summary of the ``switch`` part's confirming runs.
SWITCH_SUMMARY: Final[Path] = Path(__file__).with_name(
    "survival_calibration_continuous_p0_switch.json"
)
#: The broken run's rejection rate at ``m`` = 10 each switch law's size must reach.
SWITCH_FLOOR: Final[float] = 0.85
#: The stop rule's ceiling on the oracle rate of ``C`` and ``Cc``.
STOP_CEILING: Final[float] = 0.055


def chunks(group: str, count: int | None = None) -> list[tuple[str, int, int]]:
    """``(group, first, stop)`` of every chunk of one group, ``count`` keys at most."""
    _law, oracle, total = GROUPS[group]
    total = total if count is None else min(total, count)
    size = CHUNK[oracle]
    return [(group, first, min(first + size, total)) for first in range(0, total, size)]


def shard_chunks(
    groups: Iterable[str], shard: tuple[int, int] | None, count: int | None = None
) -> list[tuple[str, int, int]]:
    """The chunks of one shard: a contiguous block of every group's chunks."""
    index, total = (1, 1) if shard is None else shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    out = []
    for group in groups:
        every = chunks(group, count)
        out += [c for i, c in enumerate(every) if i * total // len(every) == index - 1]
    return out


def chunk_path(directory: Path, chunk: tuple[str, int, int]) -> Path:
    group, first, stop = chunk
    return directory / "chunks" / f"{group}__{first:05d}-{stop:05d}.parquet"


def run_chunk(chunk: tuple[str, int, int], stream: str) -> pd.DataFrame:
    """Every record of one chunk: each key read at every ``m`` of :data:`M_GRID`."""
    group, first, stop = chunk
    law, oracle, _ = GROUPS[group]
    rows: list[dict[str, Any]] = []
    for index in range(first, stop):
        rows += study.key_records(group, law, index, stream, oracle=oracle, ms=M_GRID)
    return pd.DataFrame(rows, columns=list(study.RECORD_COLUMNS))


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial, index=False)
    os.replace(partial, path)


def run(
    output: Path,
    *,
    jobs: int,
    part: str = "all",
    shard: tuple[int, int] | None = None,
    count: int | None = None,
    smoke: bool = False,
) -> int:
    """Run the unfinished chunks of a part (of one shard) into ``output``; returns chunks run."""
    stream = study.SMOKE_STREAM if smoke else study.PILOT_STREAM
    todo = [
        c for c in shard_chunks(PARTS[part], shard, count) if not chunk_path(output, c).exists()
    ]
    total = len(shard_chunks(PARTS[part], shard, count))
    log = output / "run.log"
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def note(text: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")

    note(f"start part={part} shard={shard} stream={stream} todo={len(todo)} of {total}")
    done = total - len(todo)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run_chunk, c, stream): c for c in todo[: 2 * jobs]}
        queue = list(todo[2 * jobs :])
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                c = pending.pop(future)
                _write(future.result(), chunk_path(output, c))
                done += 1
                note(f"done {done}/{total} {c[0]} {c[1]}-{c[2]} {time.time() - started:.0f}s")
                if queue:
                    nxt = queue.pop(0)
                    pending[pool.submit(run_chunk, nxt, stream)] = nxt
    note(f"finished {done}/{total}")
    return len(todo)


def merge(output: Path, directories: Sequence[Path], *, part: str = "all") -> pd.DataFrame:
    """Join every shard's chunks; refuse a missing or doubled chunk."""
    found: dict[str, Path] = {}
    for directory in directories:
        for path in sorted((directory / "chunks").glob("*.parquet")):
            if path.name in found:
                raise SystemExit(f"refused: chunk {path.name} in {found[path.name]} and {path}")
            found[path.name] = path
    expected = {chunk_path(Path("."), c).name for c in shard_chunks(PARTS[part], None)}
    missing = sorted(expected - set(found))
    if missing:
        raise SystemExit(f"refused: {len(missing)} chunks missing, first {missing[0]}")
    frame = pd.concat(
        [pd.read_parquet(found[name]) for name in sorted(expected)], ignore_index=True
    )
    output.mkdir(parents=True, exist_ok=True)
    _write(frame, output / "p0-records.parquet")
    return frame


# ---- the summary ------------------------------------------------------------------------------


def _rate(k: int, r: int) -> dict[str, float]:
    low, high = (float(v) for v in study.wilson(k, r))
    return {"rejections": k, "replicates": r, "rate": k / r, "wilson_low": low, "wilson_high": high}


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Per group and ``m``: each run's and either run's rejection rate, the merge, the shares.

    A withheld reading counts as a rejection here (the size side), and its count is reported.
    """
    out: dict[str, Any] = {"m_grid": list(M_GRID), "bins": study.BINS, "groups": {}}
    for group, rows in records.groupby("group", sort=True):
        law, oracle, declared = GROUPS[str(group)]
        entry: dict[str, Any] = {"law": law, "oracle": oracle, "declared": declared, "m": {}}
        if law in laws.SWITCH:
            entry["switch"] = laws.LAWS[law].switch
        fits = rows.loc[rows["m"] == M_GRID[0]]
        entry["keys"] = len(fits)
        entry["seconds_mean"] = float(fits["seconds"].mean())
        entry["seconds_median"] = float(fits["seconds"].median())
        entry["event_share_mean"] = float(fits["event_share"].mean())
        entry["censoring_share_mean"] = float(fits["censoring_observed_share"].mean())
        for m, at in rows.groupby("m", sort=True):
            r = len(at)
            reading: dict[str, Any] = {}
            for run in study.RUNS:
                p = at[f"{run}_p"].to_numpy(dtype=float)
                withheld = int(np.isnan(p).sum())
                k = int(np.sum(np.isnan(p) | (p < study.LEVEL)))
                groups = at[f"{run}_groups"].to_numpy(dtype=int)
                lowest = at[f"{run}_lowest_events"].to_numpy(dtype=int)
                reading[run] = {
                    **_rate(k, r),
                    "withheld": withheld,
                    "merged_share": float(np.mean(groups < study.BINS)),
                    "groups_median": float(np.median(groups)),
                    "groups_min": int(groups.min()),
                    "lowest_events_median": float(np.median(lowest)),
                    "lowest_events_p10": float(np.quantile(lowest, 0.1)),
                    "observed_share_min": float(at[f"{run}_observed_share"].min()),
                    "observed_share_max": float(at[f"{run}_observed_share"].max()),
                }
            reading["either"] = _rate(int(at["either_rejects"].sum()), r)
            entry["m"][str(int(m))] = reading
        out["groups"][str(group)] = entry
    out["stop_rule"] = stop_rule(out)
    return out


def stop_rule(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The P0 stop rule on the oracle groups of ``C`` and ``Cc``: stop when, on either law,
    every ``m``'s rate of either run exceeds :data:`STOP_CEILING`."""
    verdict: dict[str, Any] = {}
    for law in ("C", "Cc"):
        group = summary["groups"].get(f"oracle-{law}")
        if group is None:
            verdict[law] = None
            continue
        over = {
            m: any(group["m"][m][run]["rate"] > STOP_CEILING for run in study.RUNS)
            for m in group["m"]
        }
        verdict[law] = {
            "over_at": sorted(m for m, v in over.items() if v),
            "stop": all(over.values()),
        }
    verdict["stop"] = any(v is not None and v["stop"] for k, v in verdict.items() if k != "stop")
    return verdict


def _shard(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", text)
    if match is None:
        raise SystemExit(f"refused: --shard takes i/k, not {text!r}")
    return int(match.group(1)), int(match.group(2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="survival_calibration_continuous_pilot")
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--part", choices=sorted(PARTS), default="all")
    go.add_argument("--shard", type=_shard, default=None)
    go.add_argument("--count", type=int, default=None)
    go.add_argument("--smoke", action="store_true")
    join = commands.add_parser("merge")
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--part", choices=sorted(PARTS), default="all")
    join.add_argument("directories", type=Path, nargs="+")
    report = commands.add_parser("summary")
    report.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.command == "run":
        if not arguments.smoke and arguments.count is not None:
            raise SystemExit("refused: --count caps a smoke; pass --smoke")
        run(
            arguments.output,
            jobs=arguments.jobs,
            part=arguments.part,
            shard=arguments.shard,
            count=arguments.count,
            smoke=arguments.smoke,
        )
    elif arguments.command == "merge":
        merge(arguments.output, arguments.directories, part=arguments.part)
    else:
        records = pd.read_parquet(arguments.output / "p0-records.parquet")
        summary = summarize(records)
        text = json.dumps(summary, indent=1, sort_keys=True) + "\n"
        (arguments.output / "p0-summary.json").write_text(text, encoding="utf-8")
        sys.stdout.write(json.dumps(summary["stop_rule"]) + "\n")


if __name__ == "__main__":
    main()


__all__ = [
    "GROUPS",
    "M_GRID",
    "PARTS",
    "SUMMARY",
    "SWITCH_FLOOR",
    "SWITCH_SUMMARY",
    "chunks",
    "merge",
    "run",
    "shard_chunks",
    "stop_rule",
    "summarize",
]
