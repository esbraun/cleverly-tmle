"""Per-test memory of a pytest run: the resident set before, at its peak during, and after.

Loaded with ``-p tests.memory_report`` and written only when ``CLEVERLY_MEMORY_REPORT`` names a
directory. Each process (every xdist worker, or the main one) appends one tab-separated line
per test to ``<dir>/<worker>.tsv``: the time the test ended, the node id, and the resident set
in MiB before setup, at its peak over setup, call and teardown, and after teardown. The peak
comes from ``VmHWM``, which writing ``5`` to ``/proc/self/clear_refs`` resets before each test,
so it is the test's own high-water mark and not the process's. Linux only; elsewhere the plugin
writes nothing. ``python -m tests.memory_report <dir>`` prints the largest peaks and the
largest growths a test left behind.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

ENV = "CLEVERLY_MEMORY_REPORT"


def _status(key: str) -> int | None:
    try:
        with open("/proc/self/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith(key):
                    return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def _reset_peak() -> None:
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as handle:
            handle.write("5")
    except OSError:
        pass


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Iterator[None]:
    directory = os.environ.get(ENV)
    before = _status("VmRSS:") if directory else None
    if before is not None:
        _reset_peak()
    yield
    if directory is None or before is None:
        return
    peak, after = _status("VmHWM:"), _status("VmRSS:")
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    Path(directory).mkdir(parents=True, exist_ok=True)
    with open(Path(directory) / f"{worker}.tsv", "a", encoding="utf-8") as handle:
        handle.write(f"{time.time():.0f}\t{item.nodeid}\t{before}\t{peak}\t{after}\n")


def _report(directory: Path, top: int = 30) -> None:
    rows = []
    for path in sorted(directory.glob("*.tsv")):
        for line in path.read_text(encoding="utf-8").splitlines():
            stamp, nodeid, before, peak, after = line.split("\t")
            rows.append((path.stem, int(stamp), nodeid, int(before), int(peak), int(after)))
    if not rows:
        print("no memory records")
        return
    print(f"largest per-test peaks (MiB, resident set of the worker), of {len(rows)} tests:")
    for worker, _, nodeid, before, peak, after in sorted(rows, key=lambda r: -r[4])[:top]:
        print(f"  {peak:6d} peak  {peak - before:+6d} over start  {worker}  {nodeid}")
    print("largest growth a test left behind (after teardown less before setup, MiB):")
    for worker, _, nodeid, before, _peak, after in sorted(rows, key=lambda r: r[3] - r[5])[:top]:
        print(f"  {after - before:+6d}  ({after:6d} after)  {worker}  {nodeid}")
    print("largest resident set each worker reached (MiB):")
    for worker in sorted({r[0] for r in rows}):
        mine = [r for r in rows if r[0] == worker]
        biggest = max(mine, key=lambda r: r[4])
        print(f"  {worker}: {biggest[4]} at {biggest[2]}; {mine[-1][5]} at the end")


if __name__ == "__main__":  # pragma: no cover - a shell entry point
    _report(Path(sys.argv[1]))
