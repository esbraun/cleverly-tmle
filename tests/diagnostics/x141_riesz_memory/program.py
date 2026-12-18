"""Measure the boundedness test's linear program alone (X141 part 2, implementation review 5).

``python -m tests.diagnostics.x141_riesz_memory.program P K [--out FILE]`` builds a singular
``p x p`` Gram of rank ``k``, sets the penalty between the two certificates of
:class:`cleverly.riesz.min_distance.Boundedness` so that the test reaches its linear program
(``_ratio``), and appends one record to ``FILE``: the resident peak above the call's entry
(``VmHWM`` after a ``clear_refs`` reset), and whether ``linprog`` ran. Run each cell in a fresh
process with one BLAS thread.

The program's memory depends only on ``p`` and the rank ``k``: its dense ``2p x (k + 1)``
constraints, scipy's conversion of them and HiGHS's own copies. The grid's fits reach it only on
a narrow longitudinal node, so :mod:`.fit` floors the ``program`` coefficient at the largest of
these readings over its ``16 p^2`` term (``k <= p``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

#: The cells: columns up to the dictionary limit, and ranks from 0.3 to 0.99 of them.
CELLS = (
    *((p, round(share * p)) for p in (500, 1_000, 2_000, 3_000) for share in (0.3, 0.6, 0.9)),
    (500, 495),
    (1_000, 990),
    (2_000, 1_980),
    (4_096, 2_458),
    (4_096, 3_686),
)

#: The committed records.
RECORDS = Path(__file__).parent / "program.jsonl"


def _status(key: str) -> int:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(key + ":"):
                return int(line.split()[1]) * 1024
    raise KeyError(key)


def measure(p: int, k: int) -> dict[str, object]:
    """One cell's record."""
    from cleverly.riesz import min_distance

    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(p, k)))
    gram = (q * rng.uniform(0.5, 2.0, k)) @ q.T
    moment = rng.normal(size=p)
    del q
    test = min_distance.Boundedness(gram, moment)
    outside = np.abs(test._outside)
    low, high = float(outside @ outside) / float(outside.sum()), float(outside.max())
    penalties = np.full(p, (low * high) ** 0.5)
    calls: list[int] = []
    solve = min_distance.linprog

    def counted(*args: object, **kwargs: object) -> object:
        calls.append(1)
        return solve(*args, **kwargs)

    min_distance.linprog = counted  # type: ignore[assignment]
    entry = _status("VmRSS")
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")
    start = time.perf_counter()
    bounded = bool(test(penalties))
    return {
        "p": p,
        "k": k,
        "linprog": len(calls),
        "bounded": bounded,
        "above": _status("VmHWM") - entry,
        "wall": round(time.perf_counter() - start, 2),
        "threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("p", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("--out", type=Path, default=RECORDS)
    args = parser.parse_args()
    record = measure(args.p, args.k)
    with args.out.open("a") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
