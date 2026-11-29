"""Measured test durations, and the balanced CI shards and parts built from them.

CI splits the fast tier across runners (``CLEVERLY_TEST_SHARD``) and the property differential
across parts (``PROPERTY_DIFFERENTIAL_PART``). A run's wall time is its slowest runner, so the
split should give each runner the same work. A hash of the unit name spreads the *number* of
units evenly, not their *time*: on main (2026-11-29) the eight 3.12 shards ran 22 to 37 minutes
and the six differential parts 28 to 52. This module records what each unit took and assigns
units from those measurements.

Three pieces live here:

- ``tests.conftest.TimingRecorder``, a pytest plugin registered when :data:`TIMINGS_ENV` names
  a directory. Each process (each xdist worker) writes the seconds its scheduling units took to
  one JSON file there. CI uploads the directory as an artifact.
- :func:`balance`, the assignment: the units are placed longest first, each on the shard with
  the least measured work so far. A unit the table does not list costs the table's ``default``.
- ``python -m tests.ci_timings merge DIR... [--out FILE]`` merges downloaded artifacts into
  :data:`TABLE`, the committed table that :func:`balance` reads.

The module uses the standard library alone, so the verdict jobs run its ``check`` without
installing anything.

The assignment depends on the set of units a run collects, not on the unit alone, so every
shard of one interpreter must collect the same units. They do, since they run one checkout in
one environment. CI checks it anyway: each shard writes the digest of the units it saw
(:func:`digest`), and the ``tests`` verdict job fails when two shards of one interpreter differ.
A stale table only unbalances the shards. It never drops or repeats a unit.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import platform
import statistics
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

#: The committed table of measured seconds per scheduling unit.
TABLE = ROOT / "tests" / "ci-durations.json"

#: A directory to write this run's durations into. Unset, nothing is recorded.
TIMINGS_ENV = "CLEVERLY_TEST_TIMINGS"

#: The committed time budget: the limits and the units allowed past them, each with an owner.
BUDGET = ROOT / "tests" / "ci-budget.json"

#: Units below this many seconds are left out of :data:`TABLE` and cost its ``default``.
#: Tens of thousands of sub-second tests would otherwise make the table megabytes long.
LISTED_SECONDS = 5.0


def load_table(path: Path | None = None) -> tuple[dict[str, float], float] | None:
    """The committed seconds per unit and the default cost, or None when there is no table."""
    path = TABLE if path is None else path
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    units = {str(unit): float(seconds) for unit, seconds in data["units"].items()}
    return units, float(data["default"])


def balance(
    units: Iterable[str], count: int, costs: Mapping[str, float], default: float
) -> dict[str, int]:
    """Assign each unit a 1-based shard of ``count``, longest first onto the lightest shard.

    The order is by cost, then by name, and ties between shards go to the lower index, so every
    process that collects the same units computes the same assignment.

    Parameters
    ----------
    units : iterable of str
        The scheduling units of the run. Repeats are ignored.
    count : int
        The number of shards, at least one.
    costs : mapping
        Measured seconds per unit.
    default : float
        The cost of a unit ``costs`` does not list.

    Returns
    -------
    dict
        Each unit and its shard, from one to ``count``.
    """
    if count < 1:
        raise ValueError(f"needs at least one shard, not {count}")
    ordered = sorted(set(units), key=lambda unit: (-costs.get(unit, default), unit))
    heap = [(0.0, index) for index in range(count)]
    out: dict[str, int] = {}
    for unit in ordered:
        load, index = heapq.heappop(heap)
        out[unit] = index + 1
        heapq.heappush(heap, (load + costs.get(unit, default), index))
    return out


def digest(units: Iterable[str]) -> str:
    """A short digest of a set of unit names, equal across processes that collected the same."""
    return hashlib.sha256("\n".join(sorted(set(units))).encode()).hexdigest()[:16]


def write_assignment(directory: Path, kind: str, shard: str, units: Iterable[str]) -> None:
    """Record the digest of the units a shard collected, for the verdict job's comparison."""
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": kind,
        "python": platform.python_version(),
        "shard": shard,
        "digest": digest(units),
    }
    name = f"assignment-{kind}-{shard.replace('/', 'of')}-{os.getpid()}.json"
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def check_assignments(
    directories: Iterable[Path],
    *,
    allow_empty: bool = False,
    expect: Iterable[str] = (),
) -> list[str]:
    """Problems with the shards' digests.

    Two shards of one kind and interpreter that differ are a problem, and so is a kind whose
    shards ``1`` to ``N`` did not all report. ``expect`` names ``kind@minor`` pairs that must be
    present, such as ``tests-once@3.13``. No digest at all is a problem too, unless
    ``allow_empty``: a job whose shards all skipped their tests, such as the differential on a
    pull request outside its paths, writes none.
    """
    seen: dict[tuple[str, str], dict[str, set[str]]] = {}
    for directory in directories:
        for path in sorted(directory.rglob("assignment-*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            minor = ".".join(str(record["python"]).split(".")[:2])
            by_digest = seen.setdefault((record["kind"], minor), {})
            by_digest.setdefault(record["digest"], set()).add(record["shard"])
    problems = [] if seen or allow_empty else ["no shard recorded the units it collected"]
    for pair in expect:
        kind, _, minor = pair.partition("@")
        if (kind, minor) not in seen:
            problems.append(f"{kind} on {minor}: no shard reported")
    for (kind, minor), by_digest in sorted(seen.items()):
        if len(by_digest) > 1:
            shards = "; ".join(f"{d}: {sorted(s)}" for d, s in sorted(by_digest.items()))
            problems.append(f"{kind} on {minor}: the shards collected different units ({shards})")
        reported = set().union(*by_digest.values())
        counts = {shard.partition("/")[2] for shard in reported}
        if len(counts) != 1:
            problems.append(f"{kind} on {minor}: shards of different counts {sorted(reported)}")
            continue
        count = int(counts.pop())
        missing = sorted(set(range(1, count + 1)) - {int(s.partition("/")[0]) for s in reported})
        if missing:
            problems.append(f"{kind} on {minor}: shards {missing} of {count} did not report")
    return problems


def _recorded(directories: Iterable[Path]) -> dict[tuple[str, str], dict[str, float]]:
    """Seconds per unit, summed over each shard's workers, by interpreter and ``tier shard``."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    for directory in directories:
        for path in sorted(directory.rglob("*.json")):
            if path.name.startswith("assignment-"):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            shard = f"{record.get('tier', 'all')} {record.get('shard', '')}"
            key = (str(record.get("python", "")), shard)
            units = out.setdefault(key, {})
            for unit, seconds in record["units"].items():
                units[unit] = units.get(unit, 0.0) + float(seconds)
    return out


def check_budget(directories: Iterable[Path], budget_path: Path | None = None) -> list[str]:
    """Units that broke the committed budget (:data:`BUDGET`).

    A unit runs on one worker, so it is the floor of its shard's time. A unit past
    ``unit_seconds`` fails unless ``over_budget`` lists it with an owner, and a listed unit fails
    when it passes ``growth`` times its recorded seconds, so an allowance cannot grow silently.
    """
    budget = json.loads((BUDGET if budget_path is None else budget_path).read_text("utf-8"))
    limit = float(budget["unit_seconds"])
    growth = float(budget["growth"])
    allowed: dict[str, dict[str, Any]] = budget["over_budget"]
    problems = []
    for (python, shard), units in sorted(_recorded(directories).items()):
        for unit, seconds in sorted(units.items()):
            entry = allowed.get(unit)
            if entry is None and seconds > limit:
                problems.append(
                    f"{unit} took {seconds:.0f} s on {python} shard {shard}, past the {limit:.0f} s "
                    "a unit may take: make it faster, split it, or list it in "
                    "tests/ci-budget.json with an owner"
                )
            elif entry is not None and seconds > growth * float(entry["seconds"]):
                problems.append(
                    f"{unit} took {seconds:.0f} s on {python} shard {shard}, past {growth:g} times "
                    f"its allowance of {entry['seconds']} s (owner: {entry['owner']})"
                )
    return problems


def merge(directories: Iterable[Path], python: str | None = None) -> dict[str, Any]:
    """Merge recorded files into a table: the units of at least :data:`LISTED_SECONDS`.

    A unit recorded in several files (several interpreters, or a group a shard split across
    workers) keeps the largest sum per file group of one interpreter; with ``python`` given,
    only that interpreter's files count. The default is the mean of the unlisted units.
    """
    by_python: dict[str, dict[str, float]] = {}
    for directory in directories:
        for path in sorted(directory.rglob("*.json")):
            if path.name.startswith("assignment-"):
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            minor = ".".join(str(record["python"]).split(".")[:2])
            if python is not None and minor != python:
                continue
            units = by_python.setdefault(minor, {})
            for unit, seconds in record["units"].items():
                units[unit] = units.get(unit, 0.0) + float(seconds)
    merged: dict[str, float] = {}
    for units in by_python.values():
        for unit, seconds in units.items():
            merged[unit] = max(merged.get(unit, 0.0), seconds)
    small = [seconds for seconds in merged.values() if seconds < LISTED_SECONDS]
    return {
        "default": round(statistics.fmean(small), 3) if small else 0.5,
        "units": {
            unit: round(seconds, 1)
            for unit, seconds in sorted(merged.items())
            if seconds >= LISTED_SECONDS
        },
    }


def main(argv: list[str] | None = None) -> int:
    """``merge`` artifacts into the table, ``check`` the shards' digests or the ``budget``."""
    parser = argparse.ArgumentParser(prog="python -m tests.ci_timings")
    sub = parser.add_subparsers(dest="command", required=True)
    merging = sub.add_parser("merge", help="merge downloaded timing artifacts into the table")
    merging.add_argument("directories", nargs="+", type=Path)
    merging.add_argument("--out", type=Path, default=TABLE)
    merging.add_argument("--python", default=None, help="only this interpreter, e.g. 3.12")
    checking = sub.add_parser("check", help="fail when two shards collected different units")
    checking.add_argument("directories", nargs="+", type=Path)
    checking.add_argument("--allow-empty", action="store_true")
    checking.add_argument(
        "--expect", nargs="*", default=[], help="kind@minor pairs, e.g. tests-once@3.13"
    )
    budgeting = sub.add_parser("budget", help="fail when a unit broke the committed budget")
    budgeting.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args(argv)
    if args.command == "merge":
        table = merge(args.directories, args.python)
        args.out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{len(table['units'])} units listed, default {table['default']} s -> {args.out}")
        return 0
    if args.command == "budget":
        problems = check_budget(args.directories)
        for problem in problems:
            print(problem, file=sys.stderr)
        if not problems:
            print("every unit kept within the budget")
        return 1 if problems else 0
    problems = check_assignments(args.directories, allow_empty=args.allow_empty, expect=args.expect)
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print("every shard of each interpreter collected the same units")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
