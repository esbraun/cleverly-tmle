r"""Pilot P0 of ``survival-calibration-local``, on its own seed stream (X131 plan B, section 5).

P0 fixes the interaction size of each Part B power law before the declaration. Each key draws
one sample of :data:`~tests.studies.survival_calibration_continuous.N` rows, fits it as Part A's
study does (ten-fold cross-fitted main-terms Cox hazards, a main-terms logistic treatment
model, the target time the law's 80th percentile of the observed time) and reads the shipped
:func:`cleverly.survival.diagnostics.local_calibration` with its default regressor, beside Part
A's global censored PIT on the same curves.

============  =====  ========================================================================
law           gated  construction (:func:`tests.studies._survival_calibration_laws.interaction_law`)
============  =====  ========================================================================
``INT55c``    survival   ``INTc`` with the event interaction ``gamma L1 L2``
``CINT``      censoring  ``C`` with ``gamma_c L1 L2`` added to the censoring ``eta_c``
``CINTc``     censoring  ``CINT`` with ``Cc``'s competing cause
============  =====  ========================================================================

**The rule** (plan section 5, "Interaction sizes"). Each law takes 200 fits at ``gamma`` 0.55
and keeps it when the gated run rejects at 5% in at least 0.85 of them (170 of 200); otherwise
the next of 0.6, 0.7 and 0.8 is fitted 200 times, and the first that reaches 0.85 is selected.
If 0.8 reads below 0.85, the thread redesigns that law before the declaration. A withheld
reading counts as no rejection. ``INT55`` is not refitted: its gamma stays 0.55 on the Part B
pilot's 91 of 91 rejections (``rows/X131/pilot-b/`` in the plans repository), which the summary
copies as :data:`INT55_READING` so the design test reads every law's rule from one file.

**Running.** ``python -m tests.studies.survival_calibration_local_pilot run --output DIR --jobs J
[--gamma G] [--laws L ...] [--shard i/k] [--smoke --count K]``. A finished chunk of
:data:`CHUNK` keys is written to ``DIR/chunks/`` atomically and a rerun into the same ``DIR``
skips it, so a stopped run resumes where it stopped. ``merge --output OUT DIR1 ... DIRk`` joins
every shard's chunks into ``OUT/p0-records.parquet`` and refuses a doubled chunk or a group with
a missing chunk; ``summary --output OUT`` writes ``p0-summary.json`` there and prints, per law,
the selected gamma or the next one to run. The summary is committed beside this module as
:data:`SUMMARY`.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import sys
import time
import warnings
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from cleverly.survival import ContinuousSurvivalTMLE, _pit
from cleverly.survival.cox import CoxHazard
from cleverly.survival.diagnostics import local_calibration
from tests.studies import _survival_calibration_laws as laws
from tests.studies import survival_calibration_continuous as part_a

#: The interaction sizes the rule tries, in order.
GAMMAS: Final[tuple[float, ...]] = (0.55, 0.6, 0.7, 0.8)
#: Each law's gated run.
GATED: Final[Mapping[str, str]] = {"INT55c": "survival", "CINT": "censoring", "CINTc": "censoring"}
#: Fits per law and gamma.
KEYS: Final[int] = 200
#: The rule's floor on the gated run's rejection rate (170 of 200).
RULE_FLOOR: Final[float] = 0.85
#: ``INT55``'s reading at gamma 0.55 in the Part B pilot, which P0 does not refit.
INT55_READING: Final[Mapping[str, Any]] = {
    "gamma": 0.55,
    "run": "survival",
    "rejections": 91,
    "replicates": 91,
    "source": "cleverly-beta-plans rows/X131/pilot-b/ (fINT055a, fINT055b)",
}
#: Keys per checkpoint chunk.
CHUNK: Final[int] = 5
#: The pilot's seed streams; neither is a declared cell's.
PILOT_STREAM: Final[str] = "x131b-p0"
SMOKE_STREAM: Final[str] = "x131b-smoke"
#: The committed summary, once P0 has run.
SUMMARY: Final[Path] = Path(__file__).with_name("survival_calibration_local_p0.json")
#: The record's columns.
RECORD_COLUMNS: Final[tuple[str, ...]] = (
    "stream",
    "group",
    "law",
    "gamma",
    "index",
    "sample_seed",
    "fit_seed",
    "seconds",
    "target_time",
    *(
        f"{run}_{field}"
        for run in part_a.RUNS
        for field in ("local_t", "local_p", "local_reason", "global_p", "observed_share")
    ),
)


def group_name(law: str, gamma: float) -> str:
    """The group of one law at one gamma, such as ``CINT@0.55``."""
    return f"{law}@{gamma:g}"


def parse_group(group: str) -> tuple[str, float]:
    law, gamma = group.split("@")
    return law, float(gamma)


@functools.cache
def target_time(law: str, gamma: float) -> float:
    """The law's 80th percentile of the observed time, rounded as Part A declares it."""
    return round(laws.t80(laws.interaction_law(law, gamma)), 6)


def estimator(law: str, gamma: float, seed: int) -> ContinuousSurvivalTMLE:
    """Part A's study fit of one law, at the law's own target time."""
    competing = laws.INTERACTION_LAWS[law].get("competing", False)
    return ContinuousSurvivalTMLE(
        (target_time(law, gamma),),
        causes={1: "1", 2: "2"} if competing else None,
        cross_fit=True,
        n_folds=part_a.N_FOLDS,
        hazard_library=(CoxHazard("main"),),
        censoring_library=(CoxHazard("main"),),
        treatment_learner=part_a.treatment_model(),
        random_state=seed,
    )


def key_record(group: str, index: int, stream: str) -> dict[str, Any]:
    """One key: draw, fit, and both runs' local and global readings."""
    law, gamma = parse_group(group)
    sample_seed = part_a.sample_seed(stream, group, index)
    fit_seed = part_a.fit_seed(stream, group, index)
    frame = laws.draw(laws.interaction_law(law, gamma), part_a.N, sample_seed)
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator(law, gamma, fit_seed).fit(
            frame,
            time="time",
            event="event",
            treatment=laws.TREATMENT,
            baseline=list(laws.COVARIATES),
        )
        readings = dict(zip(part_a.RUNS, local_calibration(result), strict=True))
    row: dict[str, Any] = {
        "stream": stream,
        "group": group,
        "law": law,
        "gamma": gamma,
        "index": index,
        "sample_seed": sample_seed,
        "fit_seed": fit_seed,
        "target_time": target_time(law, gamma),
    }
    time_ = frame["time"].to_numpy(dtype=float)
    status = frame["event"].to_numpy(dtype=int)
    grid_end = float(result.record.grid_end)
    for run in part_a.RUNS:
        local = readings[run]
        before, through = part_a.fit_arrays(result, run)
        reading = _pit.pit_reading(before, through, time_, status, grid_end, run)
        row[f"{run}_local_t"] = np.nan if local.statistic is None else float(local.statistic)
        row[f"{run}_local_p"] = np.nan if local.p_value is None else float(local.p_value)
        row[f"{run}_local_reason"] = local.reason or ""
        row[f"{run}_global_p"] = np.nan if reading.p_value is None else float(reading.p_value)
        row[f"{run}_observed_share"] = reading.observed / reading.n
    row["seconds"] = time.perf_counter() - started
    return row


def chunks(group: str, count: int | None = None) -> list[tuple[str, int, int]]:
    """``(group, first, stop)`` of every chunk of one group, ``count`` keys at most."""
    total = KEYS if count is None else min(KEYS, count)
    return [(group, first, min(first + CHUNK, total)) for first in range(0, total, CHUNK)]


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
    return directory / "chunks" / f"{group}__{first:03d}-{stop:03d}.parquet"


def run_chunk(chunk: tuple[str, int, int], stream: str) -> pd.DataFrame:
    group, first, stop = chunk
    rows = [key_record(group, index, stream) for index in range(first, stop)]
    frame = pd.DataFrame(rows, columns=list(RECORD_COLUMNS))
    # A 64-bit seed above 2**63 would otherwise make the column int64 in one chunk and uint64 in
    # another, and the merge would round both to float64.
    frame["sample_seed"] = frame["sample_seed"].astype(np.uint64)
    frame["fit_seed"] = frame["fit_seed"].astype(np.int64)
    return frame


def check_records(frame: pd.DataFrame) -> None:
    """Refuse records of mixed streams, or whose seeds are not the ones their keys derive."""
    streams = set(frame["stream"])
    if len(streams) != 1:
        raise SystemExit(f"refused: records from several streams {sorted(streams)}")
    if frame["sample_seed"].dtype != np.uint64:
        raise SystemExit(f"refused: sample_seed is {frame['sample_seed'].dtype}, not uint64")
    for row in frame.itertuples(index=False):
        sample = part_a.sample_seed(row.stream, row.group, int(row.index))
        fit = part_a.fit_seed(row.stream, row.group, int(row.index))
        if int(row.sample_seed) != sample or int(row.fit_seed) != fit:
            raise SystemExit(f"refused: the seeds of {row.group} key {row.index} do not match")


def _write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial, index=False)
    os.replace(partial, path)


def run(
    output: Path,
    *,
    jobs: int,
    gamma: float = GAMMAS[0],
    law_names: Sequence[str] = tuple(GATED),
    shard: tuple[int, int] | None = None,
    count: int | None = None,
    smoke: bool = False,
) -> int:
    """Run the unfinished chunks of the named laws at one gamma into ``output``."""
    if gamma not in GAMMAS:
        raise SystemExit(f"refused: gamma {gamma:g} is not one of {GAMMAS}")
    unknown = sorted(set(law_names) - set(GATED))
    if unknown:
        raise SystemExit(f"refused: unknown laws {unknown}")
    stream = SMOKE_STREAM if smoke else PILOT_STREAM
    groups = [group_name(law, gamma) for law in law_names]
    every = shard_chunks(groups, shard, count)
    todo = [c for c in every if not chunk_path(output, c).exists()]
    output.mkdir(parents=True, exist_ok=True)
    log = output / "run.log"
    started = time.time()

    def note(text: str) -> None:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")

    note(f"start groups={groups} shard={shard} stream={stream} todo={len(todo)} of {len(every)}")
    done = len(every) - len(todo)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run_chunk, c, stream): c for c in todo[: 2 * jobs]}
        queue = list(todo[2 * jobs :])
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                c = pending.pop(future)
                _write(future.result(), chunk_path(output, c))
                done += 1
                note(f"done {done}/{len(every)} {c[0]} {c[1]}-{c[2]} {time.time() - started:.0f}s")
                if queue:
                    nxt = queue.pop(0)
                    pending[pool.submit(run_chunk, nxt, stream)] = nxt
    note(f"finished {done}/{len(every)}")
    return len(todo)


def merge(output: Path, directories: Sequence[Path], count: int | None = None) -> pd.DataFrame:
    """Join every shard's chunks; refuse a doubled chunk, or a group missing one of its chunks.

    ``count`` caps each group's keys, as a smoke's ``run --count`` did.
    """
    found: dict[str, Path] = {}
    for directory in directories:
        for path in sorted((directory / "chunks").glob("*.parquet")):
            if path.name in found:
                raise SystemExit(f"refused: chunk {path.name} in {found[path.name]} and {path}")
            found[path.name] = path
    groups = sorted({name.split("__")[0] for name in found})
    expected = {chunk_path(Path("."), c).name for g in groups for c in chunks(g, count)}
    missing = sorted(expected - set(found))
    if missing:
        raise SystemExit(f"refused: {len(missing)} chunks missing, first {missing[0]}")
    extra = sorted(set(found) - expected)
    if extra:
        raise SystemExit(
            f"refused: {len(extra)} chunks outside the declared keys, first {extra[0]}"
        )
    frame = pd.concat([pd.read_parquet(found[n]) for n in sorted(expected)], ignore_index=True)
    check_records(frame)
    output.mkdir(parents=True, exist_ok=True)
    _write(frame, output / "p0-records.parquet")
    return frame


# ---- the summary ------------------------------------------------------------------------------


def _rate(k: int, r: int) -> dict[str, float]:
    low, high = (float(v) for v in part_a.wilson(k, r))
    return {"rejections": k, "replicates": r, "rate": k / r, "wilson_low": low, "wilson_high": high}


def rule(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Per law: the selected gamma, the next gamma to run, or a redesign."""
    verdict: dict[str, Any] = {}
    for law, run in GATED.items():
        tried: dict[str, float] = {}
        decision: dict[str, Any] = {"redesign": True}
        for gamma in GAMMAS:
            entry = summary["groups"].get(group_name(law, gamma))
            if entry is None or entry["keys"] < KEYS:
                decision = {"next": gamma}
                break
            rate = entry[run]["local"]["rate"]
            tried[f"{gamma:g}"] = rate
            if rate >= RULE_FLOOR:
                decision = {"selected": gamma}
                break
        verdict[law] = {"run": run, "tried": tried, **decision}
    verdict["INT55"] = {"run": "survival", "selected": INT55_READING["gamma"], "pilot": True}
    return verdict


def summarize(records: pd.DataFrame) -> dict[str, Any]:
    """Per group: each run's local and global rejection rates, the local ``t``, shares, cost.

    A withheld local reading counts as no rejection (the power side) and is counted.
    """
    check_records(records)
    out: dict[str, Any] = {
        "stream": str(records["stream"].iloc[0]),
        "keys_per_group": KEYS,
        "rule_floor": RULE_FLOOR,
        "gammas": list(GAMMAS),
        "int55": dict(INT55_READING),
        "groups": {},
    }
    for group, rows in records.groupby("group", sort=True):
        law, gamma = parse_group(str(group))
        r = len(rows)
        entry: dict[str, Any] = {
            "law": law,
            "gamma": gamma,
            "keys": r,
            "target_time": float(rows["target_time"].iloc[0]),
            "seconds_mean": float(rows["seconds"].mean()),
            "distinct_seeds": int(rows["sample_seed"].nunique()),
        }
        for run in part_a.RUNS:
            p = rows[f"{run}_local_p"].to_numpy(dtype=float)
            t = rows[f"{run}_local_t"].to_numpy(dtype=float)
            g = rows[f"{run}_global_p"].to_numpy(dtype=float)
            share = rows[f"{run}_observed_share"].to_numpy(dtype=float)
            entry[run] = {
                "local": {
                    **_rate(int(np.sum(p < part_a.LEVEL)), r),
                    "withheld": int(np.isnan(p).sum()),
                    "t_mean": float(np.nanmean(t)),
                    "t_sd": float(np.nanstd(t, ddof=1)),
                    "t_min": float(np.nanmin(t)),
                },
                "global": _rate(int(np.sum(g < part_a.LEVEL)), r),
                "observed_share_min": float(share.min()),
                "observed_share_max": float(share.max()),
            }
        out["groups"][str(group)] = entry
    out["rule"] = rule(out)
    return out


def _shard(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"([0-9]+)/([0-9]+)", text)
    if match is None:
        raise SystemExit(f"refused: --shard takes i/k, not {text!r}")
    return int(match.group(1)), int(match.group(2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="survival_calibration_local_pilot")
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run")
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--gamma", type=float, default=GAMMAS[0])
    go.add_argument("--laws", nargs="+", default=list(GATED))
    go.add_argument("--shard", type=_shard, default=None)
    go.add_argument("--count", type=int, default=None)
    go.add_argument("--smoke", action="store_true")
    join = commands.add_parser("merge")
    join.add_argument("--output", type=Path, required=True)
    join.add_argument("--count", type=int, default=None)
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
            gamma=arguments.gamma,
            law_names=arguments.laws,
            shard=arguments.shard,
            count=arguments.count,
            smoke=arguments.smoke,
        )
    elif arguments.command == "merge":
        merge(arguments.output, arguments.directories, arguments.count)
    else:
        records = pd.read_parquet(arguments.output / "p0-records.parquet")
        summary = summarize(records)
        text = json.dumps(summary, indent=1, sort_keys=True) + "\n"
        (arguments.output / "p0-summary.json").write_text(text, encoding="utf-8")
        sys.stdout.write(json.dumps(summary["rule"], indent=1) + "\n")


if __name__ == "__main__":
    main()


__all__ = [
    "GAMMAS",
    "GATED",
    "INT55_READING",
    "KEYS",
    "RULE_FLOOR",
    "SUMMARY",
    "check_records",
    "chunks",
    "estimator",
    "key_record",
    "merge",
    "rule",
    "run",
    "shard_chunks",
    "summarize",
    "target_time",
]
