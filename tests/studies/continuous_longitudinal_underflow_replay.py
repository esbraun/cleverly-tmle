"""A/B replay: whether the longitudinal engine's underflow fix moves a continuous-time longitudinal fit.

Exploratory, not a study.  The continuous-time longitudinal TMLE used to read a node's value
:math:`Z^p_k(u)` as the visit value wherever the segment's product-limit survival was zero, and
as a quotient of two subnormal numbers where it was subnormal.  It now computes the value of
such a *deep* cell by the backward recurrence of
:mod:`cleverly.survival._longitudinal_targeting`.  It keeps the visit value only after a certain
exit, and keeps every cell whose survival is above ``SURVIVAL_UNDERFLOW`` as it was.  A fit that
evaluates no deep cell must stay bit for bit.

This module refits chosen replicates of the registered ``continuous_time_longitudinal`` study
through its own draws and fits, and writes each estimate and standard error, or the failure.
The keys are ``--per-cell`` replicates spread over each primary cell, and the engine's secondary
fits (``mechanism_correct``, ``outcome_correct``, ``both_wrong``) in the first ``--secondary``
spread replicates below their counts.  ``ltmle_daily`` is the discrete-time engine and is
left out.  Each fit also records, in ``probe.csv``, the smallest positive node survival any
evaluation read and the count of deep cells.  A deep cell is one below ``SURVIVAL_UNDERFLOW``
with no certain exit at or before it (``f <= 2**-48``), the fix's own mask, counted here
without the library so both sides count alike.  Run it on the base tree and on the branch, then
compare the two at ``rtol 0``::

    python -m tests.studies.continuous_longitudinal_underflow_replay run --write A --jobs 4
    python -m tests.studies.continuous_longitudinal_underflow_replay compare A B

Run the base side from an export of the base commit, with this file copied into it and
``PYTHONPATH=<export>/src:<export>``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cleverly.utils.parallel import map_parallel
from tests.studies import continuous_survival_jump_bound_replay as jump_bound

SLUG = "continuous-time-longitudinal"
#: The engine's secondary cells refitted in the spread's replicates below their counts.
SECONDARY_CELLS = ("mechanism_correct", "outcome_correct", "both_wrong")
#: The fix's thresholds, restated so the base tree counts with the same mask.
UNDERFLOW = 1e-250
CERTAIN = 2.0**-48


def _install_probe() -> dict[str, float]:
    """Wrap ``node_curves`` once per process and return the counts it adds to.

    The counts live on the targeting module, which every task in a worker process shares.  A
    module global here would not do: run as ``__main__``, this module's functions reach loky's
    workers pickled by value, each task with its own copy of the global, and only the task that
    installed the wrapper would see its counts.
    """
    from cleverly.survival import _longitudinal_targeting as targeting

    found = getattr(targeting, "_replay_counts", None)
    if found is not None:
        return found
    counts: dict[str, float] = {}
    original = targeting.node_curves

    def counted(problem: Any, state: Any) -> Any:
        parts = original(problem, state)
        survival = parts.survival
        factor = 1.0 - state.exits.sum(axis=0)
        certain = np.maximum.accumulate(factor <= CERTAIN, axis=-1)
        deep = (survival < UNDERFLOW) & ~certain
        counts["deep_cells"] += int(deep.sum())
        positive = survival[survival > 0]
        if positive.size:
            counts["min_survival"] = min(counts["min_survival"], float(positive.min()))
        if parts.bin_survival is not None:
            lam = state.continuation
            bin_factor = 1.0 - lam.sum(axis=0)
            bin_certain = np.maximum.accumulate(bin_factor <= CERTAIN, axis=-1)
            bins = parts.bin_survival
            counts["deep_bins"] += int(((bins < UNDERFLOW) & ~bin_certain).sum())
        counts["calls"] += 1
        return parts

    targeting.node_curves = counted
    targeting._replay_counts = counts  # type: ignore[attr-defined]
    return counts


def keys(per_cell: int, secondary: int) -> list[tuple[str, int, str]]:
    """Every ``(scenario, replicate, kind)``: ``kind`` is "primary" or a secondary cell."""
    from tests.studies import continuous_time_longitudinal as study

    out: list[tuple[str, int, str]] = []
    for cell in study.CELLS:
        total = jump_bound._committed_replicates(SLUG, cell)
        spread = np.unique(np.linspace(0, total - 1, per_cell).round().astype(int))
        out.extend((cell, int(r), "primary") for r in spread)
        if cell != "day_cf":
            continue
        for name in SECONDARY_CELLS:
            count = study.SECONDARY[name][1]
            chosen = [int(r) for r in spread if r < count][:secondary]
            out.extend((f"day_cf/{name}", r, name) for r in chosen)
    return out


def refit(scenario: str, replicate: int, kind: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One fit's rows and its probe reading."""
    from cleverly.validation._failures import recordable
    from tests.studies import continuous_time_longitudinal as study

    counts = _install_probe()
    counts.update(calls=0, deep_cells=0, deep_bins=0, min_survival=np.inf)
    base = {"study": SLUG, "scenario": scenario, "replicate": replicate}
    started = time.perf_counter()
    rows: list[dict[str, Any]]
    if kind == "primary":
        try:
            frame, truth = study.draw_scenario(scenario, study.PRIMARY_N, replicate)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = study.fit(frame, scenario)
            found = study.result_rows(result, truth, scenario, replicate, frame)
            rows = [
                {**base, "estimand": row["estimand"], "estimate": row["estimate"],
                 "std_error": row["std_error"], "failure": ""}
                for row in found
            ]  # fmt: skip
        except Exception as error:
            if not recordable(error):
                raise
            message = f"{type(error).__name__}: {str(error).split('. ')[0]}"
            rows = [{**base, "estimand": "", "estimate": np.nan, "std_error": np.nan,
                     "failure": message}]  # fmt: skip
    else:
        table = study._secondary(kind, replicate, pd.DataFrame())
        rows = [
            {**base, "estimand": name, "estimate": values.get("estimate", np.nan),
             "std_error": values.get("std_error", np.nan), "failure": values.get("error", "")}
            for name, values in sorted(table.items())
        ]  # fmt: skip
    probe = {**base, **counts, "seconds": round(time.perf_counter() - started, 1)}
    return rows, probe


def run(write: Path, per_cell: int, secondary: int, n_jobs: int) -> None:
    """Refit every key and write ``rows.csv``, ``probe.csv`` and ``meta.json`` under ``write``."""
    import cleverly

    write.mkdir(parents=True, exist_ok=True)
    chosen = keys(per_cell, secondary)
    started = time.time()
    outcomes = map_parallel(refit, chosen, n_jobs=n_jobs)
    rows = pd.DataFrame([row for found, _ in outcomes for row in found], columns=jump_bound.COLUMNS)
    rows.to_csv(write / "rows.csv", index=False)
    probes = pd.DataFrame([probe for _, probe in outcomes])
    probes.to_csv(write / "probe.csv", index=False)
    meta = {
        "cleverly_file": cleverly.__file__,
        "keys": len(chosen),
        "per_cell": per_cell,
        "secondary": secondary,
        "seconds": round(time.time() - started, 1),
        "python": sys.version.split()[0],
    }
    (write / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    unread = probes.loc[probes["calls"] == 0, ["scenario", "replicate"]]
    if len(unread):
        raise RuntimeError(f"The probe read no node evaluation in {len(unread)} fit(s):\n{unread}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run one side, or compare two."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    side = commands.add_parser("run")
    side.add_argument("--write", type=Path, required=True)
    side.add_argument("--per-cell", type=int, default=40)
    side.add_argument("--secondary", type=int, default=10)
    side.add_argument("--jobs", type=int, default=1)
    both = commands.add_parser("compare")
    both.add_argument("side_a", type=Path)
    both.add_argument("side_b", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        # Call ``run`` on the module imported by name, so that loky pickles ``refit`` by reference.
        from tests.studies import continuous_longitudinal_underflow_replay as replay

        replay.run(args.write, args.per_cell, args.secondary, args.jobs)
        return
    table = jump_bound.compare(args.side_a, args.side_b)
    pd.set_option("display.width", 200)
    print(table.groupby(["study", "outcome"]).size().to_string())
    unusual = table.loc[table["outcome"] != "identical"]
    print(unusual.to_string(index=False))
    for side in (args.side_a, args.side_b):
        probe = pd.read_csv(side / "probe.csv")
        print(
            f"{side}: fits {len(probe)}, unprobed {int((probe['calls'] == 0).sum())}, deep cells {int(probe['deep_cells'].sum())}, "
            f"deep bins {int(probe['deep_bins'].sum())}, "
            f"smallest survival {probe['min_survival'].min():.3g}"
        )


if __name__ == "__main__":
    main()
