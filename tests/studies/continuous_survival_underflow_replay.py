"""A/B replay: which committed continuous-time fits the narrowed underflow refusal moves.

Exploratory, not a study.  The engine used to refuse a fit when any unit's initial survival at
either arm fell below ``SURVIVAL_UNDERFLOW`` by the grid's end.  It now computes such a *deep*
pair's clever covariate by a recurrence that holds no survival and refuses only a unit whose
survival at the arm it received underflows by its own observed time
(``cleverly.survival._targeting``).  A fit with no deep pair must stay bit for bit, and only
the fits that refused on underflow may move.  This module refits chosen replicates of the four
registered continuous-time studies and size trials of the continuous-survival refuter study,
through each study's own draw and fit, and writes each estimate and standard error, or the
failure.  Run it on the base tree and on the branch, then compare the two at ``rtol 0``::

    python -m tests.studies.continuous_survival_underflow_replay run --write A --jobs 4
    python -m tests.studies.continuous_survival_underflow_replay compare A B

Run the base side from an export of the base commit, with this file copied into it and
``PYTHONPATH=<export>/src:<export>``.  The keys are those of
:mod:`tests.studies.continuous_survival_jump_bound_replay` (``--per-cell`` replicates spread over
each primary cell, and six per reported cell of ``continuous-time-survival``); every fit the
committed records lost to the underflow refusal, or that fails on it when refitted
(:data:`MOVED`); the fits the jump bound recovered (:data:`JUMP_BOUND_RECOVERED`), which sit
nearest the threshold; and refuter size trials (:data:`REFUTER_TRIALS`), whose rows are each
reading's statistic and p-value.  ``compare`` sorts every fit as the jump-bound replay does.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleverly.utils.parallel import map_parallel
from tests.studies import continuous_survival_jump_bound_replay as jump_bound

#: The primary and reported fits that fail on the underflow refusal: ``(slug, cell, replicate)``.
MOVED: tuple[tuple[str, str, int], ...] = (
    ("continuous-survival-variance", "v3_half_n", 4272),
    ("continuous-survival-functionals", "functionals_cf_1k", 10023),
    ("continuous-time-survival", "positivity_4k", 283),
    ("continuous-time-survival", "positivity_4k", 292),
)

#: The ``v3_half_n`` fits the jump bound recovered, each expected identical.
JUMP_BOUND_RECOVERED: tuple[tuple[str, str, int], ...] = tuple(
    ("continuous-survival-variance", "v3_half_n", r)
    for r in (657, 1209, 2184, 3179, 4433, 4586, 5932)
)

#: The refuter size trial lost at subset refit 8 (465), and three beside it.
REFUTER_TRIALS: tuple[int, ...] = (463, 464, 465, 466)
REFUTER = "refuter-calibration-continuous-survival"


def keys(per_cell: int) -> list[tuple[str, str, int, str]]:
    """Every ``(slug, cell, replicate, kind)`` to refit; ``kind`` adds "refuter"."""
    out = jump_bound.keys(per_cell)
    from tests.studies import continuous_survival_properties as properties

    reported = set(properties.REPORTED_CELLS)
    for slug, cell, r in (*MOVED, *JUMP_BOUND_RECOVERED):
        kind = "reported" if cell in reported else "primary"
        if (slug, cell, r, kind) not in out:
            out.append((slug, cell, r, kind))
    out.extend((REFUTER, "size", t, "refuter") for t in REFUTER_TRIALS)
    return out


def _refuter(trial: int) -> list[dict[str, Any]]:
    from tests.studies import refuter_calibration_continuous_survival as study

    base = {"study": REFUTER, "scenario": "size", "replicate": trial}
    try:
        readings, result, _ = study.trial_readings("size", study.draw_trial("size", trial), trial)
    except Exception as error:
        from cleverly.validation._failures import recordable

        if not recordable(error):
            raise
        message = f"{type(error).__name__}: {str(error).split('. ')[0]}"
        return [{**base, "estimand": "", "estimate": np.nan, "std_error": np.nan,
                 "failure": message}]  # fmt: skip
    rows = [
        {**base, "estimand": name, "estimate": float(result[name].psi),
         "std_error": float(result[name].std_error), "failure": ""}
        for name in study.ESTIMANDS.values()
    ]  # fmt: skip
    rows.extend(
        {**base, "estimand": key, "estimate": reading.statistic, "std_error": reading.pvalue,
         "failure": ""}
        for key, reading in readings.readings.items()
    )  # fmt: skip
    return rows


def refit(slug: str, cell: str, replicate: int, kind: str) -> list[dict[str, Any]]:
    """One fit's rows: each estimate and standard error, or one row naming the failure."""
    if kind == "refuter":
        return _refuter(replicate)
    return jump_bound.refit(slug, cell, replicate, kind)


def run(write: Path, per_cell: int, n_jobs: int) -> None:
    """Refit every key and write ``rows.csv`` and ``meta.json`` under ``write``."""
    import cleverly

    write.mkdir(parents=True, exist_ok=True)
    chosen = keys(per_cell)
    started = time.time()
    outcomes = map_parallel(refit, chosen, n_jobs=n_jobs)
    rows = pd.DataFrame([row for rows in outcomes for row in rows], columns=jump_bound.COLUMNS)
    rows.to_csv(write / "rows.csv", index=False)
    meta = {
        "cleverly_file": cleverly.__file__,
        "keys": len(chosen),
        "per_cell": per_cell,
        "seconds": round(time.time() - started, 1),
        "python": sys.version.split()[0],
    }
    (write / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    """Run one side, or compare two."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    side = commands.add_parser("run")
    side.add_argument("--write", type=Path, required=True)
    side.add_argument("--per-cell", type=int, default=40)
    side.add_argument("--jobs", type=int, default=1)
    both = commands.add_parser("compare")
    both.add_argument("side_a", type=Path)
    both.add_argument("side_b", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.write, args.per_cell, args.jobs)
        return
    table = jump_bound.compare(args.side_a, args.side_b)
    pd.set_option("display.width", 200)
    print(table.groupby(["study", "outcome"]).size().to_string())
    unusual = table.loc[table["outcome"] != "identical"]
    print(unusual.to_string(index=False))


if __name__ == "__main__":
    main()
