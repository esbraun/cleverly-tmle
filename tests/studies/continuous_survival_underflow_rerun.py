"""The targeted rerun of the continuous-time fits the narrowed underflow refusal moves.

Exploratory tooling for ``docs/development/testing-strategy.md`` "Targeted reruns": it plans,
fits and analyses the replacement fits, and installs nothing into ``tests/canonical/``.

**Bounded change.**  The engine used to refuse a fit when any initial survival fell below
``SURVIVAL_UNDERFLOW`` by the grid's end; it now computes those deep pairs and refuses only a
unit whose survival at its received arm underflows by its own time.  A fit with no deep pair
runs the old expressions bit for bit, so only fits the committed records lost can move.  The
committed records name every such fit before any replacement is fitted (:data:`KEYS`): the
variance study's ``v3_half_n`` replicate 4272 and the functionals study's replicate 10023, both
committed on a combined jump of one or more and refused on underflow once the jump bound
landed; ``continuous-time-survival``'s reported cell ``positivity_4k`` replicates 283 and 292;
and the refuter study's size trial 465, lost at subset refit 8.  The bootstrap studies' keys are
named by :mod:`tests.studies.continuous_survival_bootstrap_screen`.

**Reusable evidence.**  ``plan`` pins :data:`BASELINE`, checks that each key is a recorded
failure of its study and that every committed artifact of the study hashes as its manifest
says, and writes the plan before any fit.

**Fit.**  ``fit`` refits each key through its study's own draw and fit at its committed seed
(fresh estimators per key), timing it, and refits :data:`WITNESSES`, unaffected neighbours whose
committed rows the refit must reproduce within :data:`REPLAY_TOLERANCE` (declared before any
fit), as the replay witness and the runtime yardstick on this machine.

**Analysis.**  ``analyse`` splices the replacement rows into the committed rows and recomputes,
with the code the fast suite and the regeneration driver use, each study's summaries, its
truth-performance verdicts after the failure accounting, the reported cells' summary and the
refuter's property verdicts, and lists every verdict and count that changed::

    python -m tests.studies.continuous_survival_underflow_rerun plan --write DIR
    python -m tests.studies.continuous_survival_underflow_rerun fit --write DIR --jobs 4
    python -m tests.studies.continuous_survival_underflow_rerun analyse --write DIR

The record of the run at 04f068f2 (its plan, replacement rows, witnesses, seconds, the bootstrap
leg, the screen's validation and the analysis) is committed beside this module as
``continuous_survival_underflow_rerun.json``.  Installing the composites into the studies'
artifacts needs a generation mode and its validator in ``tests/unit/test_method_evidence.py``,
as ``band_rerun`` and ``seed_repair`` have; until then the committed records stand unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: The commit whose committed artifacts the rerun inherits.
BASELINE = "249ed4ce9710435f5010d6ee30b220bd7d507e80"
#: ``abs(new - committed) <= REPLAY_TOLERANCE * max(1, abs(committed))`` for a witness's rows.
REPLAY_TOLERANCE = 1e-9

VARIANCE = "continuous-survival-variance"
FUNCTIONALS = "continuous-survival-functionals"
CONTINUOUS = "continuous-time-survival"
REFUTER = "refuter-calibration-continuous-survival"
#: ``which -> (slug, cell)`` of the bootstrap studies, whose withheld fits b1 2894 and b2 543
#: lost only underflow refits (``continuous_survival_bootstrap_screen.EXPECTED``).
BOOTSTRAP = {
    "b1": ("continuous-survival-bootstrap", "b1_in_sample"),
    "b2": ("continuous-survival-bootstrap-cross-fitted", "b2_cross_fitted"),
}
#: The withheld bootstrap fits the rerun replaces, ``(which, replicate)``.
BOOTSTRAP_KEYS = (("b1", 2894), ("b2", 543))

#: ``(slug, cell, replicate, kind)``: every key the change can move, from the committed records.
KEYS: tuple[tuple[str, str, int, str], ...] = (
    (VARIANCE, "v3_half_n", 4272, "primary"),
    (FUNCTIONALS, "functionals_cf_1k", 10023, "primary"),
    (CONTINUOUS, "positivity_4k", 283, "reported"),
    (CONTINUOUS, "positivity_4k", 292, "reported"),
    (REFUTER, "size", 465, "property"),
)

#: Unaffected neighbours of each key, refitted as replay witnesses and runtime yardsticks.
WITNESSES: tuple[tuple[str, str, int, str], ...] = (
    (VARIANCE, "v3_half_n", 4271, "primary"),
    (VARIANCE, "v3_half_n", 4273, "primary"),
    (FUNCTIONALS, "functionals_cf_1k", 10022, "primary"),
    (FUNCTIONALS, "functionals_cf_1k", 10024, "primary"),
    (CONTINUOUS, "positivity_4k", 282, "reported"),
    (CONTINUOUS, "positivity_4k", 284, "reported"),
    (REFUTER, "size", 464, "property"),
)

ROW_KEYS = ["scenario", "replicate", "estimand"]
VALUES = ["estimate", "std_error"]


def _record(slug: str) -> Any:
    from tests.studies.evidence.registry import registered

    return next(r for r in registered() if r.slug == slug)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _recorded(slug: str, cell: str, replicate: int, kind: str) -> str:
    """The committed failure of a key, or the empty string when none is recorded."""
    artifacts = _record(slug).artifacts
    if kind == "primary":
        frame = pd.read_csv(artifacts / "failures.csv")
        hit = frame.loc[(frame["scenarios"] == cell) & (frame["replicates"] == replicate)]
    elif kind == "reported":
        frame = pd.read_csv(artifacts / "reported-replicates.csv", keep_default_na=False)
        hit = frame.loc[(frame["scenario"] == cell) & (frame["replicate"] == replicate)]
        hit = hit.loc[hit["failure"] != ""].rename(columns={"failure": "message"})
    else:
        frame = pd.read_csv(artifacts / "property-failures.csv")
        hit = frame.loc[frame["replicates"] == replicate]
    return "" if hit.empty else str(hit["message"].iloc[0])


def plan(write: Path) -> dict[str, Any]:
    """Check the keys and the inherited artifacts, and write ``plan.json``."""
    write.mkdir(parents=True, exist_ok=True)
    studies: dict[str, Any] = {}
    for slug in dict.fromkeys(key[0] for key in KEYS):
        record = _record(slug)
        manifest = json.loads((record.artifacts / "manifest.json").read_text())
        hashes = {name: _sha256(record.artifacts / name) for name in manifest["sha256"]}
        mismatched = [name for name, value in hashes.items() if value != manifest["sha256"][name]]
        studies[slug] = {
            "generated_with": manifest["generated_with"],
            "artifact_sha256": hashes,
            "mismatched": mismatched,
        }
    keys = []
    for slug, cell, replicate, kind in KEYS:
        recorded = _recorded(slug, cell, replicate, kind)
        keys.append({"study": slug, "cell": cell, "replicate": replicate, "kind": kind,
                     "recorded_failure": recorded})  # fmt: skip
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    out = {
        "baseline": BASELINE,
        "planned_at": head,
        "replay_tolerance": REPLAY_TOLERANCE,
        "keys": keys,
        "witnesses": [list(key) for key in WITNESSES],
        "studies": studies,
        "ok": all(k["recorded_failure"] for k in keys)
        and not any(s["mismatched"] for s in studies.values()),
    }
    (write / "plan.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def _fit_one(slug: str, cell: str, replicate: int, kind: str) -> dict[str, Any]:
    """One key's rows and seconds, through its study's own code."""
    started = time.perf_counter()
    if kind == "property":
        from tests.studies import refuter_calibration_continuous_survival_properties as P

        try:
            rows = P._replicate(cell, replicate, P._draw(cell, replicate))
            failure = ""
        except Exception as error:
            from cleverly.validation._failures import recordable

            if not recordable(error):
                raise
            rows, failure = [], f"{type(error).__name__}: {str(error).split('. ')[0]}"
    elif kind == "reported":
        from tests.studies import continuous_survival_properties as properties

        rows = properties._reported(cell, replicate)
        failure = str(rows[0]["failure"] or "")
    else:
        from tests.studies import continuous_survival_jump_bound_replay as replay

        module = __import__(replay.STUDIES[slug], fromlist=["_replicate"])
        record = _record(slug)
        full = (cell, replicate, record.sizes(record.n)[cell])
        try:
            rows = module._replicate(full, module._draw(full))
            failure = ""
        except Exception as error:
            from cleverly.validation._failures import recordable

            if not recordable(error):
                raise
            rows, failure = [], f"{type(error).__name__}: {str(error).split('. ')[0]}"
    return {
        "study": slug, "cell": cell, "replicate": replicate, "kind": kind,
        "seconds": round(time.perf_counter() - started, 2), "failure": failure,
        "rows": pd.DataFrame(rows).to_dict(orient="records"),
    }  # fmt: skip


def fit(write: Path, n_jobs: int) -> None:
    """Fit every key and witness; write ``fits.json`` and ``environment.json``."""
    import importlib.metadata

    from cleverly.utils.parallel import map_parallel

    chosen = [*KEYS, *WITNESSES]
    out = map_parallel(_fit_one, chosen, n_jobs=n_jobs)
    for result, key in zip(out, chosen, strict=True):
        result["role"] = "replacement" if key in KEYS else "witness"
    (write / "fits.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    environment = {
        "commit": head,
        "python": sys.version.split()[0],
        **{name: importlib.metadata.version(name)
           for name in ("numpy", "scipy", "pandas", "scikit-learn")},
    }  # fmt: skip
    (write / "environment.json").write_text(json.dumps(environment, indent=1) + "\n")


def _replay_misses(committed: pd.DataFrame, new: pd.DataFrame) -> list[str]:
    merged = committed.merge(new, on=ROW_KEYS, suffixes=("_c", "_n"), how="outer")
    misses = []
    for column in VALUES:
        c, n = merged[f"{column}_c"].astype(float), merged[f"{column}_n"].astype(float)
        bad = ~(np.abs(n - c) <= REPLAY_TOLERANCE * np.maximum(1.0, np.abs(c)))
        bad &= ~(c.isna() & n.isna())
        misses.extend(f"{column} {row}" for row in merged.loc[bad, ROW_KEYS].values.tolist())
    return misses


def _primary(slug: str, fits: list[dict[str, Any]]) -> dict[str, Any]:
    """Splice a primary study's replacement rows and recompute its truth verdicts."""
    from tests.studies.evidence import failures
    from tests.studies.evidence.manifest import read_rows
    from tests.studies.evidence.performance import independent_performance_tests, summarize
    from tests.studies.evidence.schema import REPLICATE_COLUMNS

    record = _record(slug)
    rows = read_rows(record.artifact("replicates.parquet"))
    recorded = failures.read(record.artifact(failures.FAILURES))
    report: dict[str, Any] = {"witness_misses": [], "keys": []}
    added = []
    for result in fits:
        new = pd.DataFrame(result["rows"])
        mine = rows.loc[
            (rows["scenario"] == result["cell"]) & (rows["replicate"] == result["replicate"])
        ]
        if result["role"] == "witness":
            report["witness_misses"] += _replay_misses(
                mine[ROW_KEYS + VALUES], new[ROW_KEYS + VALUES]
            )
            continue
        assert mine.empty, "a replaced key already has committed rows"
        added.append(new.loc[:, list(REPLICATE_COLUMNS)])
        same = (recorded["scenarios"].astype(str) == result["cell"]) & (
            recorded["replicates"].astype(str) == str(result["replicate"])
        )
        assert same.sum() == 1, "a replaced key is not one recorded failure"
        recorded = recorded.loc[~same]
        report["keys"].append({"cell": result["cell"], "replicate": result["replicate"],
                               "rows": len(new), "failure": result["failure"]})  # fmt: skip
    combined = pd.concat([rows, *added], ignore_index=True).sort_values(
        ["scenario", "replicate", "estimand", "implementation"], ignore_index=True
    )
    summary = summarize(combined, truth_varies=record.truth_varies_by_replicate)
    performance = independent_performance_tests(combined, record=record)
    accounting = failures.truth_accounting(
        combined, recorded if len(recorded) else None, record=record
    )
    performance = failures.correct_performance(performance, accounting)
    old = pd.read_csv(record.artifact("performance-tests.csv"))
    report["verdict_changes"] = _changes(
        old, performance, ["implementation", "scenario", "estimand"]
    )
    old_summary = pd.read_csv(record.artifact("summary.csv"))
    report["coverage_moves"] = _moves(old_summary, summary, "coverage")
    report["failures_left"] = len(recorded)
    return report


def _changes(old: pd.DataFrame, new: pd.DataFrame, keys: list[str]) -> list[dict[str, Any]]:
    merged = old.merge(new, on=keys, suffixes=("_old", "_new"))
    flipped = merged.loc[merged["passed_old"].astype(bool) != merged["passed_new"].astype(bool)]
    return flipped[[*keys, "passed_old", "passed_new"]].to_dict(orient="records")


def _moves(old: pd.DataFrame, new: pd.DataFrame, column: str) -> dict[str, float]:
    keys = [k for k in ("implementation", "scenario", "estimand") if k in old.columns]
    merged = old.merge(new, on=keys, suffixes=("_old", "_new"))
    delta = (merged[f"{column}_new"] - merged[f"{column}_old"]).abs()
    return {
        "rows": len(merged),
        "largest": float(delta.max()),
        "moved": int((delta > 0).sum()),
    }


def _reported(fits: list[dict[str, Any]]) -> dict[str, Any]:
    from tests.studies import continuous_survival_properties as properties

    record = _record(CONTINUOUS)
    rows = pd.read_csv(record.artifact(properties.REPLICATES_FILE), keep_default_na=False,
                       na_values=[""])  # fmt: skip
    report: dict[str, Any] = {"witness_misses": [], "keys": []}
    for result in fits:
        new = pd.DataFrame(result["rows"])
        mask = (rows["scenario"] == result["cell"]) & (rows["replicate"] == result["replicate"])
        if result["role"] == "witness":
            report["witness_misses"] += _replay_misses(
                rows.loc[mask, ROW_KEYS + VALUES], new[ROW_KEYS + VALUES]
            )
            continue
        rows = pd.concat([rows.loc[~mask], new.loc[:, list(rows.columns)]], ignore_index=True)
        report["keys"].append({"cell": result["cell"], "replicate": result["replicate"],
                               "failure": result["failure"]})  # fmt: skip
    rows = rows.sort_values(["scenario", "replicate", "estimand"], ignore_index=True)
    new_cells = properties.summarize_cells(rows)
    old_cells = pd.read_csv(record.artifact(properties.CELLS_FILE))
    cell = new_cells.loc[new_cells["scenario"] == "positivity_4k"]
    before = old_cells.loc[old_cells["scenario"] == "positivity_4k"]
    report["positivity_4k"] = {
        "fits": [int(before["fits"].iloc[0]), int(cell["fits"].iloc[0])],
        "coverage_range_before": [float(before["coverage"].min()), float(before["coverage"].max())],
        "coverage_range_after": [float(cell["coverage"].min()), float(cell["coverage"].max())],
    }
    return report


def _property(fits: list[dict[str, Any]]) -> dict[str, Any]:
    from tests.studies import refuter_calibration_continuous_survival_properties as P
    from tests.studies.evidence.manifest import read_rows

    record = _record(REFUTER)
    rows = read_rows(record.artifact("property-replicates.parquet"))
    report: dict[str, Any] = {"witness_misses": [], "keys": []}
    added = []
    for result in fits:
        new = pd.DataFrame(result["rows"])
        mine = rows.loc[rows["replicate"] == result["replicate"]]
        if result["role"] == "witness":
            keys = ["cell", "replicate"]
            merged = mine.merge(new, on=keys, suffixes=("_c", "_n"))
            bad = ~np.isclose(merged["estimate_n"], merged["estimate_c"], rtol=REPLAY_TOLERANCE,
                              atol=REPLAY_TOLERANCE, equal_nan=True)  # fmt: skip
            report["witness_misses"] += merged.loc[bad, keys].values.tolist()
            report["witness_rows"] = [len(mine), len(new)]
            continue
        assert mine.empty
        added.append(new.loc[:, list(rows.columns)])
        report["keys"].append({"trial": result["replicate"], "rows": len(new),
                               "failure": result["failure"]})  # fmt: skip
    combined = pd.concat([rows, *added], ignore_index=True)
    # The replaced trial was each touched cell's one recorded failure.
    touched = set().union(*(set(frame["cell"]) for frame in added)) if added else set()
    combined.loc[combined["cell"].isin(touched), "failed_replicates"] = 0
    new_summary = P.summarize_properties(combined)
    old_summary = pd.read_csv(record.artifact("properties.csv"))
    merged = old_summary.merge(new_summary, on=["property", "cell"], suffixes=("_old", "_new"))
    flips = merged.loc[merged["passed_old"].astype(bool) != merged["passed_new"].astype(bool)]
    report["verdict_changes"] = flips[["property", "cell"]].values.tolist()
    size = merged.loc[merged["property"] == "refuter_size"]
    report["size_cells"] = {
        row["cell"]: {
            "replicates": [int(row["replicates_old"]), int(row["replicates_new"])],
            "rejection_rate": [row["rejection_rate_old"], row["rejection_rate_new"]],
            "passed": [bool(row["passed_old"]), bool(row["passed_new"])],
        }
        for _, row in size.iterrows()
    }
    return report


def analyse(write: Path) -> dict[str, Any]:
    """Splice and recompute every study; write ``analysis.json``."""
    fits = json.loads((write / "fits.json").read_text())
    by_study: dict[str, list[dict[str, Any]]] = {}
    for result in fits:
        by_study.setdefault(result["study"], []).append(result)
    report: dict[str, Any] = {}
    for slug in (VARIANCE, FUNCTIONALS):
        report[slug] = _primary(slug, by_study[slug])
    report[CONTINUOUS] = _reported(by_study[CONTINUOUS])
    report[REFUTER] = _property(by_study[REFUTER])
    for which, replicate in BOOTSTRAP_KEYS:
        path = write / f"boot_{which}_{replicate}.csv"
        if not path.exists():
            continue
        slug, cell = BOOTSTRAP[which]
        new = pd.read_csv(path)
        fits.append({"study": slug, "cell": cell, "replicate": replicate, "role": "replacement",
                     "seconds": float(new["seconds"].iloc[0])})  # fmt: skip
        result = {"cell": cell, "replicate": replicate, "role": "replacement", "failure": "",
                  "rows": new.to_dict(orient="records")}  # fmt: skip
        report[slug] = _primary(slug, [result])
        report[slug]["failed_refits"] = float(new["failed_refits"].iloc[0])
    report["seconds"] = {
        f"{r['study']}/{r['cell']}/{r['replicate']}": [r["role"], r["seconds"]] for r in fits
    }
    (write / "analysis.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    """Plan, fit or analyse."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "fit", "analyse"):
        command = commands.add_parser(name)
        command.add_argument("--write", type=Path, required=True)
        if name == "fit":
            command.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "plan":
        out = plan(args.write)
        print(json.dumps({"ok": out["ok"], "keys": out["keys"]}, indent=1))
    elif args.command == "fit":
        fit(args.write, args.jobs)
    else:
        print(json.dumps(analyse(args.write), indent=1, default=str))


if __name__ == "__main__":
    main()
