"""The targeted rerun of the continuous-time fits the narrowed underflow refusal moves.

The targeted rerun of ``docs/development/testing-strategy.md`` "Targeted reruns": it plans,
fits and analyses the replacement fits, and installs them into the studies' committed records
as composites of generation mode :data:`MODE`.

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
leg with each refit's full rows, the screen's validation and the analysis) is committed beside
this module as ``continuous_survival_underflow_rerun.json``.

**Install.**  ``install-plan`` writes :data:`PLAN_PATH` from the baseline artifacts: each
study's manifest digest, its replaced keys and the digest of every row outside them, and the
record's digest.  ``install-check`` is the control: rebuilt with nothing added, every artifact
the composite writes hashes as committed.  ``install``, from a clean commit, splices each
replaced key's recorded rows into its row file, drops its recorded failure, and rebuilds every
artifact those rows determine with the regeneration's own steps (summary, performance tests,
failure accounting, the property summary and its accounting, the variance study's long rows,
candidates, ship rule and floors, the reported cells).  A per-cell targeting record folds the
added fit in (:func:`merge_readings`), the refuter's cell configurations widen their event
ranges by the added trial, and a failure file left with no failure is removed, as a
regeneration removes it.  The bootstrap studies' calibration, early-time and paired tables read
per-fit intervals that no committed artifact holds, so they keep the baseline's bytes
(:data:`CARRIED_TABLES`); none carries a verdict.  The manifest keeps the baseline's
provenance fields, embeds the baseline manifest, and attributes each artifact to the replaced
rows, the analysis, the baseline, or its removal.  ``tests/unit/test_method_evidence.py`` holds
each composite to the plan (:func:`validate_composite_manifest`), the carried rows to their
baseline digest, and the replaced rows to the record::

    python -m tests.studies.continuous_survival_underflow_rerun install-plan
    python -m tests.studies.continuous_survival_underflow_rerun install-check --write DIR
    python -m tests.studies.continuous_survival_underflow_rerun install --jobs 4
"""

from __future__ import annotations

import argparse
import copy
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


# --------------------------------------------------------------------------------- install

#: The generation mode of a study whose committed artifacts this rerun's composite replaced.
MODE = "targeted_underflow_rerun"
ROOT = Path(__file__).resolve().parents[2]
#: The committed record of the run: its plan, replacement rows, witnesses and analysis.
RECORD_PATH = Path(__file__).with_suffix(".json")
#: The baseline digests the composites are held to, written from the baseline artifacts
#: before any composite exists (``install --plan``).
PLAN_PATH = ROOT / "tests/canonical/underflow-rerun-plan.json"

B1, B2 = BOOTSTRAP["b1"][0], BOOTSTRAP["b2"][0]
#: ``slug -> (study module, properties module, kind)`` of every study the composite replaces.
INSTALLED: dict[str, tuple[str, str, str]] = {
    VARIANCE: ("continuous_survival_variance", "continuous_survival_variance_properties", "primary"),
    FUNCTIONALS: ("continuous_survival_functionals", "continuous_survival_functionals_properties",
                  "primary"),
    CONTINUOUS: ("continuous_survival", "continuous_survival_properties", "reported"),
    REFUTER: ("refuter_calibration_continuous_survival",
              "refuter_calibration_continuous_survival_properties", "property"),
    B1: ("continuous_survival_bootstrap", "continuous_survival_bootstrap_properties", "primary"),
    B2: ("continuous_survival_bootstrap_cross_fitted", "continuous_survival_bootstrap_properties",
         "primary"),
}  # fmt: skip
#: The row file that holds each kind's replaced rows.
ROW_FILES = {
    "primary": "replicates.parquet",
    "reported": "reported-replicates.csv",
    "property": "property-replicates.parquet",
}
#: Extra tables whose per-fit inputs (the bootstrap and Wald intervals of every fit) no
#: committed artifact holds, so no composite can add a fit to them: they keep the baseline's
#: bytes and read the baseline's fits.  Neither carries a verdict.
CARRIED_TABLES: dict[str, tuple[str, ...]] = {
    B1: ("calibration.csv", "early-time.csv", "paired-wald.csv"),
    B2: ("calibration.csv",),
}
#: The record's sections, each with its own producer (``record["producers"]``): ``primary``
#: holds the four studies' replacement fits, ``bootstrap`` the bootstrap leg's fits.
SECTIONS = ("primary", "bootstrap")
#: The owner of an artifact the composite writes or keeps.
REPLACED, ANALYSIS, BASELINE_OWNER, REMOVED = "composite_rows", "analysis", "baseline", "removed"
#: The manifest fields the composite keeps from the baseline.
HISTORICAL = (
    "generated_with",
    "study_module_sha256",
    "reference_sha256",
    "configuration",
    "study",
    "slug",
    "schema_version",
)


def digest(raw: bytes) -> str:
    """The SHA-256 of ``raw``, in hex."""
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value: Any) -> bytes:
    """The bytes a composite manifest or the plan is written as."""
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def replacements(record: dict[str, Any], slug: str) -> list[tuple[str, int, pd.DataFrame]]:
    """Each replaced key of ``slug`` with the full rows its refit returned, from the record."""
    out = [
        (str(entry["cell"]), int(entry["replicate"]), pd.DataFrame(entry["rows"]))
        for entry in record["replacements"]
        if entry["study"] == slug
    ]
    for which, replicate in BOOTSTRAP_KEYS:
        if BOOTSTRAP[which][0] == slug:
            rows = record["bootstrap"][f"{which}/{replicate}"]["rows"]
            out.append((BOOTSTRAP[which][1], replicate, pd.DataFrame(rows)))
    return out


def read_row_file(kind: str, path: Path) -> pd.DataFrame:
    """A row file as the regeneration wrote it."""
    from tests.studies.evidence.manifest import read_rows

    if kind == "reported":
        return pd.read_csv(path, keep_default_na=False, na_values=[""])
    return read_rows(path)


def key_mask(kind: str, rows: pd.DataFrame, keys: Sequence[Sequence[Any]]) -> pd.Series:
    """The rows of the replaced keys: a property trial reads every cell of its trial."""
    mask = pd.Series(False, index=rows.index)
    for cell, replicate in keys:
        hit = rows["replicate"].astype(int) == int(replicate)
        if kind != "property":
            hit &= rows["scenario"].astype(str) == str(cell)
        mask |= hit
    return mask


#: Columns a kind's rows take from the failure records rather than from their fits: a
#: replaced trial that was a cell's one recorded failure moves every row of the cell.
STAMPED = {"property": ("failed_replicates",)}


def carried_digest(kind: str, rows: pd.DataFrame, keys: Sequence[Sequence[Any]]) -> str:
    """The digest of the CSV text of every row outside the replaced keys.

    Every column counts but the ones the failure records stamp (:data:`STAMPED`).
    """
    from tests.studies.evidence.manifest import csv_text

    kept = rows.loc[~key_mask(kind, rows, keys)].drop(columns=list(STAMPED.get(kind, ())))
    return digest(csv_text(kept.reset_index(drop=True)))


def build_install_plan() -> dict[str, Any]:
    """The baseline each composite is held to; refuses a tree that is not the baseline."""
    record_raw = RECORD_PATH.read_bytes()
    record = json.loads(record_raw)
    studies: dict[str, Any] = {}
    for slug, (_, _, kind) in INSTALLED.items():
        artifacts = _record(slug).artifacts
        raw = (artifacts / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        if "generation_mode" in manifest:
            raise RuntimeError(f"{slug}: the committed manifest is not the baseline's")
        for name, value in manifest["sha256"].items():
            if _sha256(artifacts / name) != value:
                raise RuntimeError(f"{slug}: {name} does not hash as its manifest says")
        keys = [[cell, replicate] for cell, replicate, _ in replacements(record, slug)]
        rows = read_row_file(kind, artifacts / ROW_FILES[kind])
        studies[slug] = {
            "kind": kind,
            "manifest_sha256": digest(raw),
            "row_file": ROW_FILES[kind],
            "keys": keys,
            "baseline_key_rows": int(key_mask(kind, rows, keys).sum()),
            "carried_rows_sha256": carried_digest(kind, rows, keys),
            "carried_tables": list(CARRIED_TABLES.get(slug, ())),
        }
    return {
        "baseline_commit": BASELINE,
        "mode": MODE,
        "record": {"path": RECORD_PATH.relative_to(ROOT).as_posix(), "sha256": digest(record_raw)},
        "studies": studies,
    }


def merge_readings(committed: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    """A per-cell targeting record with the added fits folded in.

    ``added`` is the study's own record of the added fits alone.  A count adds, a maximum
    takes the larger, and every mean or share is the fit-weighted mean of the two.
    """
    out = committed.copy()
    for _, row in added.iterrows():
        (index,) = out.index[out["scenario"] == row["scenario"]]
        old, new = float(out.at[index, "fits"]), float(row["fits"])
        for column in out.columns.drop("scenario"):
            before, after = out.at[index, column], row[column]
            if column == "fits" or column.startswith("fits_with"):
                value: Any = before + after
            elif column.startswith("max_"):
                value = max(before, after)
            else:
                value = (before * old + after * new) / (old + new)
            out.at[index, column] = value
    return out


def _targeting(slug: str) -> Any:
    from tests.studies import continuous_survival, continuous_survival_bootstrap

    return continuous_survival_bootstrap if slug in (B1, B2) else continuous_survival


def _rebuild_primary(
    slug: str, study: Any, added: list[tuple[str, int, pd.DataFrame]], n_jobs: int
) -> dict[str, Any]:
    """The primary artifacts with the replaced fits spliced in, as the regeneration writes."""
    from tests.canonical.regenerate import _TEXT_COLUMNS
    from tests.studies.evidence import failures
    from tests.studies.evidence.comparison import empty_equivalence
    from tests.studies.evidence.manifest import read_rows
    from tests.studies.evidence.performance import independent_performance_tests, summarize
    from tests.studies.evidence.schema import REPLICATE_COLUMNS, validate_replicates

    record = study.STUDY
    here = record.artifacts
    committed = read_rows(here / "replicates.parquet")
    recorded = failures.read(here / failures.FAILURES)
    for cell, replicate, _ in added:
        assert recorded is not None
        same = (recorded["scenarios"].astype(str) == cell) & (
            recorded["replicates"].astype(str) == str(replicate)
        )
        if same.sum() != 1:
            raise RuntimeError(f"{slug}: {cell}/{replicate} is not one recorded failure")
        recorded = recorded.loc[~same].reset_index(drop=True)
    if recorded is not None and recorded.empty:
        recorded = None
    new = [rows.loc[:, list(REPLICATE_COLUMNS)] for _, _, rows in added]
    rows = pd.concat([committed, *new], ignore_index=True)
    for column in REPLICATE_COLUMNS:
        if column not in _TEXT_COLUMNS:
            rows[column] = pd.to_numeric(rows[column], errors="raise")
    rows = rows.loc[:, list(REPLICATE_COLUMNS)].sort_values(
        ["scenario", "replicate", "estimand", "implementation"], ignore_index=True
    )
    validate_replicates(rows, record=record, failures=recorded)
    summaries = summarize(rows, truth_varies=record.truth_varies_by_replicate)
    performance = independent_performance_tests(rows, record=record, n_jobs=n_jobs)
    accounting = failures.truth_accounting(rows, recorded, record=record, n_jobs=n_jobs)
    performance = failures.correct_performance(performance, accounting)
    paired_accounting = failures.paired_accounting(rows, recorded, record=record, n_jobs=n_jobs)
    paired = failures.correct_paired(empty_equivalence(), paired_accounting)
    full = pd.concat([pd.DataFrame(), *(frame for _, _, frame in added)], ignore_index=True)
    extra = _extra(slug, study, here, full)
    accounting = pd.concat(
        [
            frame
            for frame in (
                accounting,
                paired_accounting,
                failures.hook_accounting(study, recorded, extra, record=record),
            )
            if not frame.empty
        ]
        or [pd.DataFrame(columns=list(failures.ACCOUNTING_COLUMNS))],
        ignore_index=True,
    )
    out: dict[str, Any] = {
        "replicates.parquet": ("rows", rows),
        "summary.csv": ("csv", summaries),
        "performance-tests.csv": ("csv", performance),
        "equivalence.csv": ("csv", paired),
        failures.FAILURES: None if recorded is None else ("csv", recorded),
        failures.ACCOUNTING: None if recorded is None else ("csv", accounting),
    }
    for name, frame in extra.items():
        carried = name in CARRIED_TABLES.get(slug, ())
        out[name] = ("baseline", None) if carried else ("csv", frame)
    return out


def _extra(slug: str, study: Any, here: Path, full: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The study's extra tables with the added fits, or the baseline's where none can add."""
    readings = pd.read_csv(here / study.READINGS_FILE)
    added = _targeting(slug).targeting_readings(full) if len(full) else readings.iloc[0:0]
    frames = {study.READINGS_FILE: merge_readings(readings, added)}
    if slug == VARIANCE:
        from tests.studies import continuous_survival_variance_readings as variance

        long = pd.read_csv(here / study.VARIANCE_ROWS_FILE)
        if len(full):
            long = pd.concat([long, variance.long_rows(full)], ignore_index=True).sort_values(
                ["scenario", "estimand", "replicate"], ignore_index=True
            )
        candidates = variance.candidate_readings(long)
        frames |= {
            study.VARIANCE_ROWS_FILE: long,
            study.CANDIDATES_FILE: candidates,
            study.SHIP_FILE: variance.ship_rule(candidates),
            study.FLOORS_FILE: variance.floors(candidates),
        }
    for name in CARRIED_TABLES.get(slug, ()):
        frames[name] = pd.read_csv(here / name)
    if set(frames) != set(study.STUDY.extra_artifacts):
        raise RuntimeError(f"{slug}: the extra tables are {sorted(frames)}")
    return frames


def _rebuild_reported(added: list[tuple[str, int, pd.DataFrame]]) -> dict[str, Any]:
    """The reported fits with each replaced key's rows put in its rows' place."""
    from tests.studies import continuous_survival_properties as properties

    here = _record(CONTINUOUS).artifacts
    rows = read_row_file("reported", here / properties.REPLICATES_FILE)
    for cell, replicate, new in added:
        mask = key_mask("reported", rows, [(cell, replicate)])
        if sorted(rows.loc[mask, "estimand"]) != sorted(new["estimand"]):
            raise RuntimeError(f"{cell}/{replicate}: the refit returned other estimands")
        # The committed rows hold a key's estimands in their own order; the refit's follow it.
        new = new.set_index("estimand").loc[rows.loc[mask, "estimand"]].reset_index()
        for column in rows.columns:
            rows.loc[mask, column] = new[column].to_numpy()
    return {
        properties.REPLICATES_FILE: ("csv", rows),
        properties.CELLS_FILE: ("csv", properties.summarize_cells(rows)),
    }


def _merge_configurations(committed: pd.DataFrame, added: pd.DataFrame) -> pd.DataFrame:
    """The cell configurations with the added trials' event-count and share ranges."""
    out = committed.copy()
    ranged = [c for c in out.columns if c.endswith(("_min", "_max"))]
    for _, row in added.iterrows():
        hit = (out["cell"] == row["cell"]) & (out["law"] == row["law"])
        (index,) = out.index[hit]
        for column in ranged:
            pick = min if column.endswith("_min") else max
            out.at[index, column] = pick(out.at[index, column], row[column])
    return out


def _rebuild_property(
    study: Any, properties: Any, added: list[tuple[str, int, pd.DataFrame]], n_jobs: int
) -> dict[str, Any]:
    """The property artifacts with the replaced trials, through the regeneration's own steps."""
    from tests.studies.evidence import property_failures
    from tests.studies.evidence.manifest import read_rows
    from tests.studies.evidence.properties import REPLICATE_COLUMNS as PROPERTY_COLUMNS

    record = study.STUDY
    here = record.artifacts
    committed = read_rows(here / "property-replicates.parquet")
    records = property_failures.read(here / property_failures.PROPERTY_FAILURES)
    witnesses_path = here / property_failures.PROPERTY_WITNESSES
    witnesses = read_rows(witnesses_path) if witnesses_path.exists() else None
    for _, replicate, _ in added:
        assert records is not None
        same = records["replicates"].astype(str) == str(replicate)
        if same.sum() != 1:
            raise RuntimeError(f"trial {replicate} is not one recorded property failure")
        records = records.loc[~same].reset_index(drop=True)
    if records is not None and records.empty:
        records, witnesses = None, None
    rows = committed
    for _, replicate, refit in added:
        # The rows run trial by trial; a trial's rows go before the first row of a later trial.
        later = rows.index[rows["replicate"] > replicate]
        cut = int(later[0]) if len(later) else len(rows)
        rows = pd.concat(
            [rows.iloc[:cut], refit.loc[:, list(PROPERTY_COLUMNS)], rows.iloc[cut:]],
            ignore_index=True,
        )
    # The stamp is the one writer of ``failed_replicates``.  With no record left it writes
    # nothing, and the rows read as a run that lost no trial reads: every count zero.
    rows = property_failures.stamp(rows, records)
    if records is None:
        rows = rows.assign(failed_replicates=0)
    exhausted = property_failures.exhausted(rows, records)
    kept, kept_records, aside, aside_accounting = property_failures.set_aside(
        rows, records, {family for family, _ in exhausted},
        bound=float(properties.FAILURE_BOUND),
    )  # fmt: skip
    property_failures.reconcile(
        kept, kept_records, derived=getattr(properties, "DERIVED_CELLS", None)
    )
    summary = properties.summarize_properties(kept)
    accounting = property_failures.property_accounting(
        kept, kept_records, summary, record=record, module=properties,
        witnesses=witnesses, n_jobs=n_jobs,
    )  # fmt: skip
    if not aside.empty:
        summary = pd.concat([summary, aside], ignore_index=True)
        accounting = pd.concat([accounting, aside_accounting], ignore_index=True)
    summary = property_failures.correct_properties(summary, accounting, module=properties)
    full = pd.concat([pd.DataFrame(), *(frame for _, _, frame in added)], ignore_index=True)
    cells = pd.read_csv(here / properties.CELLS_FILE, keep_default_na=False, na_values=[""])
    if len(full):
        cells = _merge_configurations(cells, properties.cell_configurations(full))
    failed = records is None
    return {
        "property-replicates.parquet": ("rows", rows),
        "properties.csv": ("csv", summary),
        properties.CELLS_FILE: ("csv", cells),
        property_failures.PROPERTY_FAILURES: None if failed else ("csv", records),
        property_failures.PROPERTY_ACCOUNTING: None if failed else ("csv", accounting),
        property_failures.PROPERTY_WITNESSES: None if failed else ("witnesses", witnesses),
    }


def rebuild(slug: str, added: list[tuple[str, int, pd.DataFrame]], n_jobs: int) -> dict[str, Any]:
    """Every artifact the replaced keys determine: ``name -> (form, frame)`` or ``None``.

    ``None`` removes a failure file that no failure is left to fill.  With ``added`` empty,
    the result rebuilds the committed artifacts, the control :func:`check_rebuild` runs.
    """
    import importlib

    study_name, properties_name, kind = INSTALLED[slug]
    study = importlib.import_module(f"tests.studies.{study_name}")
    if kind == "primary":
        return _rebuild_primary(slug, study, added, n_jobs)
    if kind == "reported":
        return _rebuild_reported(added)
    properties = importlib.import_module(f"tests.studies.{properties_name}")
    return _rebuild_property(study, properties, added, n_jobs)


def write_artifact(form: str, frame: pd.DataFrame, path: Path) -> None:
    """Write one artifact as the regeneration writes it."""
    from tests.studies.evidence import property_failures
    from tests.studies.evidence.manifest import write_csv, write_rows

    if form == "rows":
        write_rows(frame, path)
    elif form == "witnesses":
        write_rows(frame, path, dtype=property_failures.WITNESS_DTYPE)
    elif path.name.endswith(".csv.gz"):
        write_csv(frame, path, compression={"method": "gzip", "mtime": 0})
    else:
        write_csv(frame, path)


def check_rebuild(scratch: Path, n_jobs: int, slugs: Sequence[str] = ()) -> dict[str, list[str]]:
    """The control: rebuilt with nothing added, every artifact hashes as committed."""
    out: dict[str, list[str]] = {}
    for slug in slugs or list(INSTALLED):
        artifacts = _record(slug).artifacts
        manifest = json.loads((artifacts / "manifest.json").read_text())
        directory = scratch / slug
        directory.mkdir(parents=True, exist_ok=True)
        misses = []
        for name, value in rebuild(slug, [], n_jobs).items():
            if value is None:
                if name in manifest["sha256"]:
                    misses.append(f"{name}: removed")
                continue
            form, frame = value
            if form == "baseline":
                continue
            write_artifact(form, frame, directory / name)
            if _sha256(directory / name) != manifest["sha256"].get(name):
                misses.append(name)
        out[slug] = misses
        print(slug, misses, flush=True)
    return out


def _record_directories() -> list[str]:
    return [_record(slug).artifacts.relative_to(ROOT).as_posix() for slug in INSTALLED]


def _clean_head() -> str:
    """HEAD, refusing a tree that is not HEAD with the six records at the baseline or HEAD's.

    A reinstall restores the six records to :data:`BASELINE` first
    (``git checkout BASELINE -- <records>``), so those paths may differ from HEAD while their
    bytes are the baseline's; every other path must be clean.
    """
    directories = _record_directories()
    status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                            check=True, cwd=ROOT).stdout  # fmt: skip
    other = [
        line for line in status.splitlines()
        if not any(line[3:].startswith(directory + "/") for directory in directories)
    ]  # fmt: skip
    if other:
        raise RuntimeError("install runs from a clean worktree, so its producer is a commit")
    if len(other) != len(status.splitlines()):
        # Every file the baseline holds under the records, and no other, at its bytes.
        listed = subprocess.run(["git", "ls-tree", "-r", BASELINE, "--", *directories],
                                capture_output=True, text=True, check=True, cwd=ROOT).stdout  # fmt: skip
        blobs = {line.split("\t", 1)[1]: line.split()[2] for line in listed.splitlines()}
        tracked = subprocess.run(["git", "ls-files", "--others", "--cached", "--exclude-standard",
                                  "--", *directories], capture_output=True, text=True,
                                 check=True, cwd=ROOT).stdout.split()  # fmt: skip
        present = {path for path in tracked if (ROOT / path).exists()}
        hashed = subprocess.run(
            ["git", "hash-object", "--", *sorted(present)],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout
        if present != set(blobs) or dict(zip(sorted(present), hashed.split(), strict=True)) != {
            path: blobs[path] for path in sorted(present)
        }:
            raise RuntimeError("the six records differ from HEAD and from the baseline")

    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True, cwd=ROOT).stdout.strip()  # fmt: skip


#: Why each study's keys were replaced, and what the selection covers.
REASONS = dict.fromkeys(
    INSTALLED,
    "the underflow refusal narrowed to the received arm by the unit's own time (X131); "
    "the replaced keys were recorded failures of that refusal",
)
for _slug in (B1, B2):
    REASONS[_slug] += (
        ". The selection is the fit the record withheld; a kept fit may have lost up to 1% of "
        "its refits to the same refusal, which its committed rows do not show and the "
        "bootstrap screen (tests/studies/continuous_survival_bootstrap_screen.py) has not yet "
        "identified, so this record's accounting is complete for withheld fits only"
    )


def install(n_jobs: int) -> dict[str, Any]:
    """Write each study's composite artifacts and manifest into ``tests/canonical/``."""
    plan_raw = PLAN_PATH.read_bytes()
    plan = json.loads(plan_raw)
    record_raw = RECORD_PATH.read_bytes()
    if digest(record_raw) != plan["record"]["sha256"]:
        raise RuntimeError("the record changed after the plan was written")
    record = json.loads(record_raw)
    head = _clean_head()
    report: dict[str, Any] = {}
    for slug, entry in plan["studies"].items():
        artifacts = _record(slug).artifacts
        baseline_raw = (artifacts / "manifest.json").read_bytes()
        if digest(baseline_raw) != entry["manifest_sha256"]:
            raise RuntimeError(f"{slug}: the committed manifest is not the plan's baseline")
        baseline = json.loads(baseline_raw)
        added = replacements(record, slug)
        owners: dict[str, str] = {}
        for name, value in rebuild(slug, added, n_jobs).items():
            path = artifacts / name
            if value is None:
                if name in baseline["sha256"]:
                    path.unlink()
                    owners[name] = REMOVED
                continue
            form, frame = value
            if form == "baseline":
                owners[name] = BASELINE_OWNER
                continue
            write_artifact(form, frame, path)
            owners[name] = REPLACED if name == entry["row_file"] else ANALYSIS
        for name in baseline["sha256"]:
            owners.setdefault(name, BASELINE_OWNER)
        manifest = copy.deepcopy(baseline)
        manifest["sha256"] = {
            name: _sha256(artifacts / name)
            for name, owner in sorted(owners.items())
            if owner != REMOVED
        }
        manifest["generation_mode"] = MODE
        manifest["composite"] = {
            "baseline": {
                "commit": BASELINE,
                "manifest_utf8": baseline_raw.decode(),
                "manifest_sha256": entry["manifest_sha256"],
            },
            "operation_plan": {
                "path": PLAN_PATH.relative_to(ROOT).as_posix(),
                "sha256": digest(plan_raw),
            },
            "replacement": {
                "reason": REASONS[slug],
                "keys": entry["keys"],
                "producers": record["producers"],
                "record": plan["record"],
                "replay_tolerance": record["plan"]["replay_tolerance"],
                "witness_misses": record["analysis"][slug]["witness_misses"],
            },
            "analysis": {"cleverly_commit": head, "cleverly_worktree_clean": True},
            "artifact_attribution": dict(sorted(owners.items())),
            "carried_rows_sha256": entry["carried_rows_sha256"],
        }
        (artifacts / "manifest.json").write_bytes(json_bytes(manifest))
        report[slug] = dict(sorted(owners.items()))
    return report


def validate_composite_manifest(manifest: dict[str, Any], plan_raw: bytes) -> None:
    """The fast tier's gate on an underflow-rerun composite.

    The embedded baseline is the plan's, no historical field is restamped, every artifact the
    composite keeps hashes as the baseline's, the keys are the plan's, and the producer of the
    replacement rows is the committed record the plan hashes, and each section's producer
    (:data:`SECTIONS`) is a clean commit or says why not.
    """
    if manifest.get("generation_mode") != MODE:
        raise ValueError("not an underflow-rerun composite")
    plan = json.loads(plan_raw)
    entry = plan["studies"][manifest["slug"]]
    section = manifest["composite"]
    baseline_raw = str(section["baseline"]["manifest_utf8"]).encode()
    baseline = json.loads(baseline_raw)
    if (
        section["baseline"]
        != {
            "commit": plan["baseline_commit"],
            "manifest_utf8": baseline_raw.decode(),
            "manifest_sha256": entry["manifest_sha256"],
        }
        or digest(baseline_raw) != entry["manifest_sha256"]
    ):
        raise ValueError("the embedded baseline is not the plan's")
    for name in HISTORICAL:
        if manifest.get(name) != baseline.get(name):
            raise ValueError(f"historical field restamped: {name}")
    if section["operation_plan"] != {
        "path": PLAN_PATH.relative_to(ROOT).as_posix(),
        "sha256": digest(plan_raw),
    }:
        raise ValueError("the operation plan attribution changed")
    owners = section["artifact_attribution"]
    if set(owners) < set(baseline["sha256"]) or set(manifest["sha256"]) != {
        name for name, owner in owners.items() if owner != REMOVED
    }:
        raise ValueError("artifact attribution or coverage differs")
    for name, owner in owners.items():
        if owner == BASELINE_OWNER and manifest["sha256"][name] != baseline["sha256"][name]:
            raise ValueError(f"a baseline artifact changed: {name}")
        if owner == REPLACED and name != entry["row_file"]:
            raise ValueError(f"{name} is not the plan's row file")
    if [owners[name] for name in entry["carried_tables"]] != [BASELINE_OWNER] * len(
        entry["carried_tables"]
    ):
        raise ValueError("a carried table lost its baseline owner")
    replacement = section["replacement"]
    if replacement["keys"] != entry["keys"] or replacement["record"] != plan["record"]:
        raise ValueError("the replacement keys or record differ from the plan")
    producers = replacement["producers"]
    if set(producers) != set(SECTIONS):
        raise ValueError(f"the replacement producers are not one per section of {SECTIONS}")
    for section, producer in producers.items():
        if producer.get("cleverly_worktree_clean") is not True and not producer.get(
            "worktree_note"
        ):
            raise ValueError(
                f"the {section} producer is not a clean commit and says nothing of why"
            )
    if replacement["witness_misses"]:
        raise ValueError("a witness missed its committed rows")
    analysis = section["analysis"]
    if analysis.get("cleverly_worktree_clean") is not True or (
        len(str(analysis.get("cleverly_commit", ""))) != 40
    ):
        raise ValueError("the analysis producer is not a clean commit")
    if section["carried_rows_sha256"] != entry["carried_rows_sha256"]:
        raise ValueError("the carried rows receipt is not the baseline's")


def main(argv: Sequence[str] | None = None) -> None:
    """Plan, fit, analyse, or plan, check and install the composites."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "fit", "analyse"):
        command = commands.add_parser(name)
        command.add_argument("--write", type=Path, required=True)
        if name == "fit":
            command.add_argument("--jobs", type=int, default=1)
    commands.add_parser("install-plan")
    check = commands.add_parser("install-check")
    check.add_argument("--write", type=Path, required=True)
    check.add_argument("--slug", action="append", default=[])
    for name in ("install-check", "install"):
        command = check if name == "install-check" else commands.add_parser(name)
        command.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "plan":
        out = plan(args.write)
        print(json.dumps({"ok": out["ok"], "keys": out["keys"]}, indent=1))
    elif args.command == "fit":
        fit(args.write, args.jobs)
    elif args.command == "analyse":
        print(json.dumps(analyse(args.write), indent=1, default=str))
    elif args.command == "install-plan":
        PLAN_PATH.write_bytes(json_bytes(build_install_plan()))
    elif args.command == "install-check":
        print(json.dumps(check_rebuild(args.write, args.jobs, args.slug), indent=1))
    else:
        print(json.dumps(install(args.jobs), indent=1))


if __name__ == "__main__":
    main()
