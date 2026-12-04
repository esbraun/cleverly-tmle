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
and the refuter study's size trial 465, lost at subset refit 8.  A bootstrap fit moves only
through refits the old refusal took, and the bootstrap screen
(:mod:`tests.studies.continuous_survival_bootstrap_screen`, results in :data:`SCREEN_RESULTS`)
ran every refit's initial pass, where that refusal was raised: the bootstrap keys
(:data:`BOOTSTRAP_KEYS`) are every fit it found with an underflow refit, 33 of
``continuous-survival-bootstrap`` and 19 of its cross-fitted record.  Two are fits the records
withheld (b1 2894 and b2 543); the other 50 are fits the records kept with 1 to 5 refits fewer.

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
this module as ``continuous_survival_underflow_rerun.json``, with one producer per section
(:data:`SECTIONS`).

**Bootstrap leg.**  ``fit-bootstrap`` refits each bootstrap key through its study's own draw and
fit at its committed seed with all 500 refits, at one commit that contains #996
(:data:`REQUIRED_COMMIT`), with ``engine._drawn_replicate`` wrapped as a pass-through that
records each refit's seed, row-index sha256, refusal reason and jump-bound flag
(:func:`captured`).  The queue runs the drift gate first: #986's witnesses b1 2893 and b2 542,
and per study the first clean fit after its first and last key (:data:`BOOTSTRAP_WITNESSES`),
each of which must reproduce its committed rows (:func:`compare_rows`, :data:`WITNESS_CLOSE`,
:data:`WITNESS_EXACT`; ``wald_*`` moves by design); a miss stops the run.  The keys follow,
longest first.  Each fit is written through a ``.part`` file and the run resumes from the fits
written; ``run.json`` holds the resume key (HEAD, versions, thread variables) and refuses a dirty
tree, a thread variable other than 1 or a HEAD without #996.  ``merge-bootstrap`` runs the
controls declared before any fit, and any miss stops it: (a) every refit drew the screen's seed
and row index (:func:`index_misses`); (b) no refit gave the old refusal, a memory refusal refits
its key alone, a fit that crosses 5 failed refits stops for a new plan, and every other refusal
is reported with its disposition (:func:`refusal_findings`); (c) each key's point fit is the
committed one (:data:`POINT_COLUMNS`); (d) the witness replay.  It also decides whether the
targeting record's jump-bounded readings take the exact correction or are carried
(:func:`readings_mode`): nothing committed holds a kept fit's old bounded flags, so it checks
only that no kept fit's implied old count is negative and that b1 2894 and b2 543 count as many
bounded refits as #986's record.  ``analyse`` runs the controls again and splices each study's
keys in together, and ``record`` writes the leg into the committed record; both run after the six
records are restored to :data:`BASELINE`, so that b1 2894 and b2 543 take the withheld path and
every change is measured against the baseline.

The runner's sequence, from a full-history clone (#986's rows are read with ``git show``)
at a clean HEAD that contains :data:`REQUIRED_COMMIT`, with ``DIR`` outside the tree::

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:.
    git worktree add CKPT origin/claude/x131-bootstrap-screen-ckpt
    python -m tests.studies.continuous_survival_underflow_rerun fit-bootstrap --write DIR --jobs 14
    # only if merge-bootstrap names a memory refusal, per named fit:
    python -m tests.studies.continuous_survival_underflow_rerun fit-bootstrap --write DIR \
        --jobs 1 --alone b1/<replicate>
    python -m tests.studies.continuous_survival_underflow_rerun merge-bootstrap DIR --screen-fits CKPT
    git checkout 249ed4ce9710435f5010d6ee30b220bd7d507e80 -- \
        tests/canonical/continuous_survival_variance tests/canonical/continuous_survival_functionals \
        tests/canonical/continuous_survival tests/canonical/refuter_calibration_continuous_survival \
        tests/canonical/continuous_survival_bootstrap \
        tests/canonical/continuous_survival_bootstrap_cross_fitted
    python -m tests.studies.continuous_survival_underflow_rerun analyse --write DIR
    python -m tests.studies.continuous_survival_underflow_rerun record --write DIR
    git commit tests/studies/continuous_survival_underflow_rerun.json -m "..."
    python -m tests.studies.continuous_survival_underflow_rerun install-plan
    git commit tests/canonical/underflow-rerun-plan.json -m "..."
    python -m tests.studies.continuous_survival_underflow_rerun install-check --write CHECK --jobs 4
    python -m tests.studies.continuous_survival_underflow_rerun install --jobs 4
    git add <the six record directories> && git commit -m "..."

Each ``git commit <path>`` commits that path alone: the restored records stay staged, and
``install`` allows only the six record directories to differ from HEAD, so the record and the
plan must be committed before it.  ``install-check`` prints the gaps it tolerates; they go in
the pull request.

**Install.**  The six records are first restored to :data:`BASELINE`
(``git checkout BASELINE -- <records>``).  ``install-plan`` writes :data:`PLAN_PATH` from the
baseline artifacts: each study's manifest digest, its replaced keys and the digest of every row
outside them, and the record's digest.  ``install-check`` is the control: rebuilt with nothing
added, every artifact the composite writes agrees with the committed one cell by cell, every
non-float cell exactly and every float cell within a relative 1e-12, and every other artifact
hashes as committed.  Exact bytes were dropped for
:data:`ROUNDING_TABLES` alone, ``performance-tests.csv`` and ``failure-accounting.csv``: their
Clopper-Pearson coverage bounds (``tests/studies/evidence/inference.py`` ``clopper_pearson``,
through SciPy's inverse incomplete beta) and the worst cases built on them move in the last
digit between machines.  On this rerun's machine the baseline's two tables of both bootstrap
studies rebuild up to 1.2e-16 away with the code of be3c4095 (the first install), 438dfd81 and
21c40225 (#995) alike, under the baseline's SciPy 1.18.1 and with numpy 2.5.4 or 2.5.5, and
``scipy.stats.beta.ppf`` alone reproduces the gap, so no commit moves them.  Every other rebuilt
artifact stays byte-exact.  The install still writes the freshly rebuilt bytes.

``install``, from a clean commit, splices each replaced key's recorded rows into its row file, drops a withheld key's
recorded failure or a kept key's committed rows (:func:`splice_primary`), and rebuilds every
artifact those rows determine with the regeneration's own steps (summary, performance tests,
failure accounting, the property summary and its accounting, the variance study's long rows,
candidates, ship rule and floors, the reported cells).  A per-cell targeting record folds the
added fit in (:func:`merge_readings`), the refuter's cell configurations widen their event
ranges by the added trial, and a failure file left with no failure is removed, as a
regeneration removes it.  A kept bootstrap fit adds no fit to its targeting record: it moves
only the jump-bounded readings, by the bounded flags of the refits it had lost, when the record's
``bootstrap_readings`` mode is ``corrected``, and none when it is ``carried``
(:func:`correct_readings`).  The bootstrap studies' calibration, early-time and paired tables
read per-fit intervals that no committed artifact holds, so they keep the baseline's bytes and,
for the replaced fits, the declared run's readings (:data:`CARRIED_TABLES`); none carries a
verdict.  The manifest keeps the baseline's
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
import contextlib
import copy
import functools
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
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
#: ``which -> (slug, cell)`` of the bootstrap studies.
BOOTSTRAP = {
    "b1": ("continuous-survival-bootstrap", "b1_in_sample"),
    "b2": ("continuous-survival-bootstrap-cross-fitted", "b2_cross_fitted"),
}
#: The bootstrap screen's merged results (:mod:`tests.studies.continuous_survival_bootstrap_screen`
#: at fc869eb7d): ``fits.csv``, ``flagged-refits.csv``, ``merge.json`` and the merge's log.
SCREEN_RESULTS = Path(__file__).with_name("continuous_survival_bootstrap_screen_results")
#: A key's tag: the record withheld its bootstrap, or kept the fit with fewer refits.
WITHHELD, KEPT = "withheld", "kept"


def bootstrap_keys(fits: pd.DataFrame | None = None) -> dict[tuple[str, int], str]:
    """Every fit the screen found with an underflow refit: ``(which, replicate) -> tag``.

    ``fits`` is the screen's ``fits.csv``, the committed one by default.  A fit the screen
    read as withheld (more than 1% failed refits) is :data:`WITHHELD`, any other :data:`KEPT`.
    """
    frame = pd.read_csv(SCREEN_RESULTS / "fits.csv") if fits is None else fits
    which_of = {slug: which for which, (slug, _) in BOOTSTRAP.items()}
    hit = frame.loc[frame["underflow_refits"] > 0]
    return {
        (which_of[str(study)], int(fit)): WITHHELD if bool(withheld) else KEPT
        for study, fit, withheld in zip(hit["study"], hit["fit"], hit["withheld"], strict=True)
    }


#: The bootstrap fits the rerun replaces: every fit the screen found with an underflow refit.
BOOTSTRAP_KEYS = bootstrap_keys()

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


#: The committed rows of one bootstrap fit: a kept key's replace path requires exactly these.
KEY_ROWS = {"continuous-survival-bootstrap": 12, "continuous-survival-bootstrap-cross-fitted": 18}


def splice_primary(
    rows: pd.DataFrame,
    recorded: pd.DataFrame | None,
    added: Sequence[tuple[str, int, pd.DataFrame]],
    key_rows: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[tuple[str, int], str]]:
    """A primary study's rows and failures with each replaced key's refit rows put in.

    A key that is one recorded failure with no committed rows takes the withheld path: its
    failure is dropped and its rows are added.  A key with no recorded failure takes the
    replace path, open only where ``key_rows`` is given: it must hold exactly ``key_rows``
    committed rows, which are dropped before its refit rows are added.  Anything else
    refuses.  Returns the rows sorted as the regeneration writes them, the failures left
    (``None`` when none is), and each key's path.
    """
    from tests.studies.evidence.schema import REPLICATE_COLUMNS

    paths: dict[tuple[str, int], str] = {}
    for cell, replicate, new in added:
        mine = (rows["scenario"].astype(str) == cell) & (rows["replicate"] == replicate)
        same = (
            pd.Series(False, index=[])
            if recorded is None
            else (recorded["scenarios"].astype(str) == cell)
            & (recorded["replicates"].astype(str) == str(replicate))
        )
        if int(same.sum()) == 1 and not mine.any():
            assert recorded is not None
            recorded = recorded.loc[~same].reset_index(drop=True)
            paths[(cell, replicate)] = WITHHELD
        elif not same.any() and key_rows is not None and int(mine.sum()) == key_rows:
            if len(new) != key_rows:
                raise RuntimeError(f"{cell}/{replicate}: the refit has {len(new)} rows")
            rows = rows.loc[~mine]
            paths[(cell, replicate)] = KEPT
        else:
            raise RuntimeError(
                f"{cell}/{replicate} is neither one recorded failure nor a kept fit of "
                f"{key_rows} rows ({int(same.sum())} failures, {int(mine.sum())} rows)"
            )
    if recorded is not None and recorded.empty:
        recorded = None
    new_rows = [frame.loc[:, list(REPLICATE_COLUMNS)] for _, _, frame in added]
    combined = pd.concat([rows, *new_rows], ignore_index=True).sort_values(
        ["scenario", "replicate", "estimand", "implementation"], ignore_index=True
    )
    return combined, recorded, paths


def check_tags(
    slug: str,
    paths: dict[tuple[str, int], str],
    keys: dict[tuple[str, int], str] | None = None,
) -> None:
    """Refuse a bootstrap key whose splice path is not its screen tag (:data:`BOOTSTRAP_KEYS`).

    Against the baseline records, a withheld key is one recorded failure and a kept key holds
    its rows; a key that takes the other path means the records are not the baseline's.
    """
    if slug not in KEY_ROWS:
        return
    which = next(w for w, (s, _) in BOOTSTRAP.items() if s == slug)
    cell = BOOTSTRAP[which][1]
    tagged = BOOTSTRAP_KEYS if keys is None else keys
    tags = {(cell, r): tag for (w, r), tag in tagged.items() if w == which}
    wrong = [key for key, path in paths.items() if tags.get(key) != path]
    if wrong:
        raise RuntimeError(
            f"{slug}: {wrong} do not take the path of their screen tag; restore the six "
            f"records to {BASELINE} first"
        )


def _primary(slug: str, fits: list[dict[str, Any]]) -> dict[str, Any]:
    """Splice a primary study's replacement rows and recompute its truth verdicts, once for
    all of the study's keys, against the baseline records (:func:`check_tags`)."""
    from tests.studies.evidence import failures
    from tests.studies.evidence.manifest import read_rows
    from tests.studies.evidence.performance import independent_performance_tests, summarize

    record = _record(slug)
    rows = read_rows(record.artifact("replicates.parquet"))
    recorded = failures.read(record.artifact(failures.FAILURES))
    report: dict[str, Any] = {"witness_misses": [], "keys": []}
    added = []
    for result in fits:
        new = pd.DataFrame(result["rows"])
        if result["role"] == "witness":
            mine = rows.loc[
                (rows["scenario"] == result["cell"]) & (rows["replicate"] == result["replicate"])
            ]
            if slug in KEY_ROWS:
                report["witness_misses"] += result["misses"]
            else:
                report["witness_misses"] += _replay_misses(
                    mine[ROW_KEYS + VALUES], new[ROW_KEYS + VALUES]
                )
            continue
        added.append((result["cell"], int(result["replicate"]), new))
        report["keys"].append({"cell": result["cell"], "replicate": result["replicate"],
                               "rows": len(new), "failure": result["failure"]})  # fmt: skip
    combined, recorded, paths = splice_primary(rows, recorded, added, KEY_ROWS.get(slug))
    check_tags(slug, paths)
    for key in report["keys"]:
        key["path"] = paths[(key["cell"], int(key["replicate"]))]
    summary = summarize(combined, truth_varies=record.truth_varies_by_replicate)
    performance = independent_performance_tests(combined, record=record)
    accounting = failures.truth_accounting(combined, recorded, record=record)
    performance = failures.correct_performance(performance, accounting)
    old = pd.read_csv(record.artifact("performance-tests.csv"))
    report["verdict_changes"] = _changes(
        old, performance, ["implementation", "scenario", "estimand"]
    )
    old_summary = pd.read_csv(record.artifact("summary.csv"))
    report["coverage_moves"] = _moves(old_summary, summary, "coverage")
    report["failures_left"] = 0 if recorded is None else len(recorded)
    if slug in KEY_ROWS:
        report["failed_refits"] = {
            str(result["replicate"]): float(result["failed_refits"])
            for result in fits
            if result["role"] == "replacement"
        }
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
    """Splice and recompute every study a leg in ``write`` refitted; write ``analysis.json``.

    ``fits.json`` (``fit``) holds the four studies' keys.  ``bootstrap.json``
    (``merge-bootstrap``) holds the bootstrap keys and witnesses: :func:`check_bootstrap`
    runs its controls again, and each bootstrap study's keys are spliced in together, so its
    verdicts are computed once with every key in place.
    """
    report: dict[str, Any] = {}
    seconds: dict[str, Any] = {}
    if (write / "fits.json").exists():
        fits = json.loads((write / "fits.json").read_text())
        by_study: dict[str, list[dict[str, Any]]] = {}
        for result in fits:
            by_study.setdefault(result["study"], []).append(result)
        for slug in (VARIANCE, FUNCTIONALS):
            report[slug] = _primary(slug, by_study[slug])
        report[CONTINUOUS] = _reported(by_study[CONTINUOUS])
        report[REFUTER] = _property(by_study[REFUTER])
        seconds |= {
            f"{r['study']}/{r['cell']}/{r['replicate']}": [r["role"], r["seconds"]] for r in fits
        }
    if (write / "bootstrap.json").exists():
        leg = json.loads((write / "bootstrap.json").read_text())
        stops = check_bootstrap(leg)
        if stops:
            raise SystemExit("refused: " + "; ".join(stops))
        for which, (slug, cell) in BOOTSTRAP.items():
            results = []
            for name, entry in leg["entries"].items():
                if name.split("/")[0] != which:
                    continue
                results.append({
                    "cell": cell, "replicate": int(name.split("/")[1]), "role": entry["role"],
                    "failure": entry["failure"], "failed_refits": entry["failed_refits"],
                    "rows": entry["rows"], "misses": entry["misses"],
                })  # fmt: skip
                seconds[f"{slug}/{cell}/{name.split('/')[1]}"] = [entry["role"], entry["seconds"]]
            report[slug] = _primary(slug, results)
    report["seconds"] = seconds
    (write / "analysis.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    return report


# --------------------------------------------------------------------------- bootstrap leg

#: #986's replay witnesses, refitted again as the drift gate beside the screen's new ones.
DRIFT_WITNESSES = (("b2", 542), ("b1", 2893))
#: The commit the bootstrap leg requires its HEAD to contain: X139's fix of the held-pair
#: retry stall in ``_chunked._Walker.trial`` (cleverly-tmle #996, squash-merged to main).
REQUIRED_COMMIT = "5947e94d4d7c6c99aaf75ebc282d7a07509eb090"
#: ``abs(new - reference) <= REPLAY_TOLERANCE * max(1, abs(reference))`` on these columns of a
#: bootstrap witness, where its reference rows hold them.  ``wald_*`` moves by design (the
#: risk Wald interval's t quantile) and is not compared.
WITNESS_CLOSE = (
    "estimate",
    "inference_estimate",
    "initial_estimate",
    "std_error",
    "ci_lower",
    "ci_upper",
    "bca_lower",
    "bca_upper",
    # The truth is the law's numerical integral, not a fit output: it is recomputed on each
    # machine and its last digit follows the libraries' rounding (b2:86 read 1e-17 apart).
    "truth",
)
#: Columns a bootstrap witness must reproduce exactly, where its reference rows hold them.
WITNESS_EXACT = ("covered", "n", "failed_refits", "jump_bounded_refits")
#: The point fit, built before ``_bootstrap``: a key's refit reproduces it within
#: :data:`REPLAY_TOLERANCE`.
POINT_COLUMNS = ("estimate", "inference_estimate", "initial_estimate", "truth", "n")
#: The columns every bootstrap witness's reference must hold (the committed row schema's).
WITNESS_REQUIRED = (
    "estimate",
    "inference_estimate",
    "initial_estimate",
    "std_error",
    "ci_lower",
    "ci_upper",
    "covered",
    "truth",
    "n",
)
#: The reason a refit refused for memory starts with; such a key is refitted alone.
MEMORY_REFUSAL = "ContinuousSurvivalMemoryError"
#: The targeting-record columns the jump-bounded correction moves.
JUMP_COLUMNS = ("mean_jump_bounded_refits", "fits_with_jump_bounded_refits")


def new_witnesses(fits: pd.DataFrame | None = None) -> tuple[tuple[str, int], ...]:
    """Per bootstrap study (``b2`` first), the first fit the screen read with no underflow and
    no other refusal after the study's first key, and the same after its last key."""
    frame = pd.read_csv(SCREEN_RESULTS / "fits.csv") if fits is None else fits
    keys = bootstrap_keys(frame)
    out = []
    for which in ("b2", "b1"):
        slug = BOOTSTRAP[which][0]
        clean = frame.loc[
            (frame["study"] == slug)
            & (frame["underflow_refits"] == 0)
            & (frame["other_refusals"] == 0),
            "fit",
        ].astype(int)
        mine = sorted(replicate for w, replicate in keys if w == which)
        for anchor in (mine[0], mine[-1]):
            out.append((which, int(clean.loc[clean > anchor].min())))
    return tuple(out)


def bootstrap_queue(
    keys: dict[tuple[str, int], str], witnesses: Sequence[tuple[str, int]]
) -> list[tuple[str, int, str]]:
    """``(which, replicate, role)`` in run order: the witnesses (the drift gate) first, then
    the keys longest first, every ``b2`` fit (1,400 s alone) before any ``b1`` fit (500 s)."""
    longest = sorted(keys, key=lambda key: (key[0] != "b2", key[1]))
    return [(w, r, "witness") for w, r in witnesses] + [(w, r, "replacement") for w, r in longest]


def _index_sha256(index: Any) -> str:
    return hashlib.sha256(np.ascontiguousarray(index).tobytes()).hexdigest()


@contextlib.contextmanager
def captured(found: list[dict[str, Any]]) -> Iterator[None]:
    """Record every bootstrap refit of the fits run inside, passing each through unchanged.

    ``engine._drawn_replicate`` is wrapped: the wrapper draws the refit's row index as the
    refit does (:func:`engine._replicate_index`), calls the original with the same arguments
    and returns its result as it is, after appending the refit's seed, the sha256 of its row
    index, its refusal reason (empty for a refit that fitted) and whether the jump bound acted.
    The study's engine runs its refits on one process (``n_jobs=1``), so every call passes
    through this process.
    """
    from cleverly.survival import engine

    original = engine._drawn_replicate

    def recorded(estimator: Any, data: Any, sequence: Any, seed: int) -> Any:
        index = engine._replicate_index(data, sequence)
        out = original(estimator, data, sequence, seed)
        _, reason, bounded = out
        found.append({
            "refit": len(found), "seed": int(seed), "index_sha256": _index_sha256(index),
            "reason": reason or "", "bounded": bool(bounded),
        })  # fmt: skip
        return out

    engine._drawn_replicate = recorded  # type: ignore[assignment]
    try:
        yield
    finally:
        engine._drawn_replicate = original  # type: ignore[assignment]


def fit_bootstrap_key(which: str, replicate: int, role: str) -> dict[str, Any]:
    """One bootstrap fit through its study's own draw and fit at its committed seed, with
    every refit captured (:func:`captured`), its seconds and the process's peak RSS."""
    import resource

    from cleverly.validation._failures import recordable
    from tests.studies import continuous_survival_bootstrap_screen as screen
    from tests.studies.continuous_survival_bootstrap import N_BOOTSTRAP

    module, cell, _ = screen._study(which)
    record = module.STUDY
    key = (cell, replicate, record.sizes(record.n)[cell])
    found: list[dict[str, Any]] = []
    started = time.perf_counter()
    with captured(found):
        try:
            rows = module._replicate(key, module._draw(key))
            failure = ""
        except Exception as error:
            if not recordable(error):
                raise
            rows, failure = [], f"{type(error).__name__}: {str(error).split('. ')[0]}"
    if len(found) != N_BOOTSTRAP:
        raise RuntimeError(f"{which}:{replicate}: {len(found)} refits passed the capture")
    return {
        "which": which, "replicate": replicate, "role": role, "failure": failure,
        "seconds": round(time.perf_counter() - started, 2),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "refits": found, "rows": rows,
    }  # fmt: skip


def _leg_paths(write: Path, which: str, replicate: int) -> tuple[Path, Path]:
    return write / f"boot_{which}_{replicate}.csv", write / f"refits_{which}_{replicate}.json"


def _write_atomic(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(text)
    partial.replace(path)


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False, cwd=ROOT)


def run_key() -> dict[str, Any]:
    """The bootstrap leg's resume key; refuses a dirty tree, a thread variable other than 1,
    or a HEAD that does not contain :data:`REQUIRED_COMMIT`."""
    import importlib.metadata
    import os
    import platform

    from tests.studies import continuous_survival_bootstrap_screen as screen

    if _git("status", "--porcelain").stdout.strip():
        raise SystemExit("refused: the tree is not clean")
    wrong = [name for name in screen.THREAD_VARIABLES if os.environ.get(name) != "1"]
    if wrong:
        raise SystemExit(f"refused: set {', '.join(wrong)} to 1")
    if _git("merge-base", "--is-ancestor", REQUIRED_COMMIT, "HEAD").returncode != 0:
        raise SystemExit(f"refused: HEAD does not contain {REQUIRED_COMMIT} (#996)")
    versions = {"python": platform.python_version()} | {
        name: importlib.metadata.version(name) for name in screen.VERSIONED
    }
    return {
        "head": _git("rev-parse", "HEAD").stdout.strip(),
        "required_commit": REQUIRED_COMMIT,
        "versions": versions,
        "threads": {name: os.environ[name] for name in screen.THREAD_VARIABLES},
    }


#: The commit whose record holds #986's bootstrap leg (its witnesses b1 2893 and b2 542 and
#: its replacements b1 2894 and b2 543, every column of each row).
RECORD_986 = "9c7be6ae2b1335b602c66e3c2354b9403bedd355"
#: The fits #986's bootstrap leg ran: the drift gate's two witnesses and the withheld keys.
FITS_986 = (*DRIFT_WITNESSES, ("b1", 2894), ("b2", 543))


@functools.cache
def _record_986() -> dict[str, Any]:
    shown = _git("show", f"{RECORD_986}:{RECORD_PATH.relative_to(ROOT).as_posix()}")
    if shown.returncode != 0:
        raise SystemExit(f"refused: the record at {RECORD_986} is not readable")
    return dict(json.loads(shown.stdout))


def _rows_986(which: str, replicate: int) -> pd.DataFrame:
    """One fit's rows in #986's record, read at :data:`RECORD_986`."""
    return pd.DataFrame(_record_986()["bootstrap"][f"{which}/{replicate}"]["rows"])


def _reference_rows(which: str, replicate: int) -> pd.DataFrame:
    """A bootstrap fit's reference rows: #986's record for the fits it ran (every column), the
    committed row file for any other fit."""
    from tests.studies.evidence.manifest import read_rows

    if (which, replicate) in FITS_986:
        return _rows_986(which, replicate)
    slug, cell = BOOTSTRAP[which]
    rows = read_rows(_record(slug).artifact("replicates.parquet"))
    return rows.loc[(rows["scenario"] == cell) & (rows["replicate"] == replicate)]


def compare_rows(
    reference: pd.DataFrame,
    new: pd.DataFrame,
    close: Sequence[str],
    exact: Sequence[str],
    required: Sequence[str] = (),
) -> list[str]:
    """Where ``new`` departs from ``reference``, row by estimand.

    ``close`` columns must agree within :data:`REPLAY_TOLERANCE` (relative above 1), ``exact``
    columns exactly; a column ``reference`` does not hold is not compared unless it is in
    ``required``, which ``reference`` must hold.  A row present on one side only is a miss.
    """
    missing = [c for c in required if c not in reference.columns]
    if missing:
        return [f"the reference rows hold no {', '.join(missing)}"]
    if reference.empty or new.empty:
        return [f"{len(reference)} reference rows, {len(new)} refit rows"]
    merged = reference.merge(new, on="estimand", suffixes=("_c", "_n"), how="outer", indicator=True)
    misses = [f"{e}: on one side only" for e in merged.loc[merged["_merge"] != "both", "estimand"]]
    merged = merged.loc[merged["_merge"] == "both"]
    for column in [*close, *exact]:
        if column not in reference.columns:
            continue
        if column not in new.columns:
            misses.append(f"the refit rows hold no {column}")
            continue
        c, n = merged[f"{column}_c"].astype(float), merged[f"{column}_n"].astype(float)
        if column in close:
            bad = ~(np.abs(n - c) <= REPLAY_TOLERANCE * np.maximum(1.0, np.abs(c)))
        else:
            bad = n != c
        bad &= ~(c.isna() & n.isna())
        misses.extend(f"{column} {e}: {a!r} -> {b!r}" for e, a, b in
                      zip(merged.loc[bad, "estimand"], c[bad], n[bad], strict=True))  # fmt: skip
    return misses


def index_misses(
    refits: Sequence[dict[str, Any]],
    screened: Sequence[dict[str, Any]],
    flagged: Sequence[dict[str, Any]],
) -> list[str]:
    """Control a: every refit drew the screen's seed and row index.

    ``screened`` is the fit's per-refit rows in the screen's per-fit JSON, ``flagged`` its
    rows of ``flagged-refits.csv``.  Both are compared refit by refit, the flagged refits
    separately, so a capture that drew other resamples, or none, misses.
    """
    misses = []
    if len(refits) != len(screened):
        misses.append(f"{len(refits)} refits captured, {len(screened)} screened")
    for mine, theirs in zip(refits, screened, strict=False):
        for field in ("seed", "index_sha256"):
            if mine[field] != theirs[field]:
                misses.append(f"refit {mine['refit']}: {field} differs from the screen")
    by_refit = {int(row["refit"]): row for row in refits}
    for row in flagged:
        mine = by_refit.get(int(row["refit"]))
        if mine is None or (mine["seed"], mine["index_sha256"]) != (
            int(row["seed"]),
            row["index_sha256"],
        ):
            misses.append(f"flagged refit {row['refit']}: not drawn as the screen drew it")
    return misses


def refusal_findings(
    refits: Sequence[dict[str, Any]], flagged: set[int], failed_refits: float | None
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Control b: every refused refit's disposition.

    Returns the stops (an old-refusal message; more than ``WITHHELD_ABOVE`` failed refits,
    which turns a fit the record kept into a lost one, with no install path; a count of
    refusals that is not the fit's own ``failed_refits``), the memory refusals, which refit
    their key alone, and one report row per refused refit: a flagged refit refused by a
    current rule, or a pre-existing refusal at a refit the screen, which stopped at
    targeting, did not see.
    """
    from tests.studies.continuous_survival_bootstrap_screen import OLD_REFUSAL, WITHHELD_ABOVE

    refused = [row for row in refits if row["reason"]]
    stops = [f"refit {row['refit']}: the old refusal" for row in refused
             if OLD_REFUSAL in row["reason"]]  # fmt: skip
    memory = [f"refit {row['refit']}: {row['reason']}" for row in refused
              if row["reason"].startswith(MEMORY_REFUSAL)]  # fmt: skip
    if len(refused) > WITHHELD_ABOVE:
        stops.append(f"{len(refused)} refits failed, above {WITHHELD_ABOVE}: replan")
    if failed_refits is not None and float(failed_refits) != len(refused):
        stops.append(f"{len(refused)} refusals captured, the fit counted {failed_refits}")
    report = [
        {
            "refit": row["refit"],
            "reason": row["reason"],
            "flagged": row["refit"] in flagged,
            "disposition": "current rule at a flagged refit"
            if row["refit"] in flagged
            else "pre-existing at a refit past the screen",
        }
        for row in refused
    ]
    return stops, memory, report


def readings_mode(entries: dict[str, dict[str, Any]]) -> tuple[str, list[str]]:
    """``corrected`` or ``carried``: whether the jump-bounded readings take the exact correction.

    A kept fit's count before the change is its new count less the ``bounded`` flags of its
    flagged refits, which holds when every other refit is unchanged.  Nothing committed holds a
    kept fit's old flags or old count, so that assumption is not checked.  What is checked: no
    kept fit's implied old count is negative, and the withheld fits b1 2894 and b2 543, whose
    500 refits #986's record ran, count as many bounded refits as that record.  A miss carries
    :data:`JUMP_COLUMNS` at the baseline's values, as ``mean_seconds`` is.
    """
    misses = []
    for name, entry in entries.items():
        if entry["role"] != "replacement" or not entry["rows"]:
            continue
        count = float(entry["rows"][0]["jump_bounded_refits"])
        if entry["tag"] == KEPT and count - entry["flagged_bounded"] < 0:
            misses.append(f"{name}: implied count {count - entry['flagged_bounded']}")
        which, replicate = name.split("/")
        if (which, int(replicate)) in FITS_986:
            old = float(_rows_986(which, int(replicate))["jump_bounded_refits"].iloc[0])
            if old != count:
                misses.append(f"{name}: {count} bounded refits, {old} in #986's record")
    return ("carried" if misses else "corrected"), misses


def check_entry(name: str, entry: dict[str, Any], reference: pd.DataFrame) -> list[str]:
    """Controls b to d on one merged entry; each miss is a stop."""
    stops = [f"{name}: {s}" for s in entry["stops"]]
    if entry["memory"]:
        stops.append(f"{name}: refused for memory; refit it alone with --alone {name} --jobs 1")
    new = pd.DataFrame(entry["rows"])
    if entry["role"] == "witness":
        stops += [f"{name}: drift {m}" for m in entry["misses"]]
        recheck = compare_rows(reference, new, WITNESS_CLOSE, WITNESS_EXACT, WITNESS_REQUIRED)
        if recheck != entry["misses"]:
            stops.append(f"{name}: the recorded witness misses are not the rows'")
    else:
        if entry["failure"]:
            stops.append(f"{name}: the fit failed: {entry['failure']}")
        stops += [
            f"{name}: point fit {m}" for m in compare_rows(reference, new, POINT_COLUMNS, (),
                                                           POINT_COLUMNS)
        ]  # fmt: skip
    return stops


def check_bootstrap(leg: dict[str, Any]) -> list[str]:
    """Every control on a merged leg, from ``bootstrap.json`` and the committed rows alone.

    Control a (index identity) needs the screen's per-fit JSONs; ``merge-bootstrap`` runs it
    and its misses are kept in ``leg["index_misses"]``, which must be empty.
    """
    stops = [f"index: {m}" for m in leg["index_misses"]]
    for name, entry in leg["entries"].items():
        which, replicate = name.split("/")
        stops += check_entry(name, entry, _reference_rows(which, int(replicate)))
    planned = {f"{w}/{r}" for w, r, _ in bootstrap_queue(BOOTSTRAP_KEYS, BOOTSTRAP_WITNESSES)}
    if set(leg["entries"]) != planned:
        stops.append("the leg's fits are not the planned keys and witnesses")
    return stops


#: The drift gate: #986's two witnesses and the screen's four new ones.
BOOTSTRAP_WITNESSES = (*DRIFT_WITNESSES, *new_witnesses())


def _screen_fit(screen_fits: Path, which: str, replicate: int) -> dict[str, Any]:
    """The screen's per-fit JSON (``claude/x131-bootstrap-screen-ckpt``, gzipped or not)."""
    import gzip

    name = f"{which}_{replicate}.json"
    found = sorted(screen_fits.glob(f"**/fits/{name}")) + sorted(
        screen_fits.glob(f"**/fits/{name}.gz")
    )
    if len(found) != 1:
        raise SystemExit(f"refused: {len(found)} screen files for {which}:{replicate}")
    raw = found[0].read_bytes()
    text = gzip.decompress(raw) if found[0].suffix == ".gz" else raw
    return json.loads(text)


def fit_bootstrap(write: Path, n_jobs: int, alone: str | None = None) -> dict[str, Any]:
    """Run the bootstrap leg's queue into ``write``, resuming from the keys already written.

    Each fit writes ``boot_{which}_{replicate}.csv`` and ``refits_{which}_{replicate}.json``
    through a ``.part`` file; a fit with both files is done.  ``run.json`` holds the resume
    key (:func:`run_key`), the seconds, and any drift-gate miss, which stops the run.
    ``alone`` refits one fit again on its own (after a memory refusal), at ``n_jobs=1``.
    ``write`` lies outside the worktree, which must stay clean.  On a drift miss no queued fit
    starts; the fits already running finish and are not written.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    key = run_key()
    state_path = write / "run.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if {name: state.get(name) for name in key} != key:
            raise SystemExit(f"refused: {write} was written under another resume key")
    else:
        if write.exists() and any(write.iterdir()):
            raise SystemExit(f"refused: {write} holds files and no run.json")
        write.mkdir(parents=True, exist_ok=True)
        state = {**key, "seconds": 0.0, "drift_misses": {}}
    if state["drift_misses"]:
        raise SystemExit(f"refused: the drift gate missed: {state['drift_misses']}")
    queue = bootstrap_queue(BOOTSTRAP_KEYS, BOOTSTRAP_WITNESSES)
    if alone is not None:
        if n_jobs != 1:
            raise SystemExit("refused: a fit refitted alone runs at --jobs 1")
        queue = [item for item in queue if f"{item[0]}/{item[1]}" == alone]
        if not queue:
            raise SystemExit(f"refused: {alone} is not in the queue")
        for path in _leg_paths(write, *queue[0][:2]):
            path.unlink(missing_ok=True)
    todo = [item for item in queue if not all(p.exists() for p in _leg_paths(write, *item[:2]))]
    _write_atomic(state_path, json.dumps(state, indent=1) + "\n")
    print(f"{len(queue)} fits, {len(todo)} to run into {write}", flush=True)
    started = time.perf_counter()
    stop = False
    # A fresh process per fit: no state crosses fits, and its peak RSS is the fit's own.
    with ProcessPoolExecutor(max_workers=n_jobs, max_tasks_per_child=1) as pool:
        futures = {pool.submit(fit_bootstrap_key, *item): item for item in todo}
        for future in as_completed(futures):
            result = future.result()
            name = f"{result['which']}/{result['replicate']}"
            rows = pd.DataFrame(result.pop("rows"))
            if result["role"] == "witness":
                reference = _reference_rows(result["which"], result["replicate"])
                misses = compare_rows(
                    reference, rows, WITNESS_CLOSE, WITNESS_EXACT, WITNESS_REQUIRED
                )
                if misses:
                    state["drift_misses"][name] = misses
                    stop = True
            csv_path, refits_path = _leg_paths(write, result["which"], result["replicate"])
            _write_atomic(refits_path, json.dumps(result, indent=1) + "\n")
            _write_atomic(csv_path, rows.to_csv(index=False, lineterminator="\n"))
            print(f"done {name} ({result['role']}): {result['seconds']} s, "
                  f"{result['peak_rss_mb']} MB, failure {result['failure']!r}", flush=True)  # fmt: skip
            if stop:
                for pending in futures:
                    pending.cancel()
                break
    state["seconds"] = round(state["seconds"] + time.perf_counter() - started, 1)
    _write_atomic(state_path, json.dumps(state, indent=1) + "\n")
    if stop:
        raise SystemExit(f"stopped: the drift gate missed: {state['drift_misses']}")
    return state


def merge_bootstrap(write: Path, screen_fits: Path) -> dict[str, Any]:
    """Check a complete leg against every control and write ``bootstrap.json``.

    Every planned fit must be present once, written under ``run.json``'s key.  Control a
    compares every refit with the screen's per-fit JSON under ``screen_fits`` and with
    ``flagged-refits.csv``; controls b to d run through :func:`check_bootstrap`.  Any miss
    stops before ``bootstrap.json`` is written; the findings go to ``controls.json``.
    """
    from tests.studies.continuous_survival_bootstrap import FIT_COLUMNS, INTERVAL_COLUMNS
    from tests.studies.evidence.schema import REPLICATE_COLUMNS

    state = json.loads((write / "run.json").read_text())
    if state["drift_misses"]:
        raise SystemExit(f"refused: the drift gate missed: {state['drift_misses']}")
    flagged_frame = pd.read_csv(SCREEN_RESULTS / "flagged-refits.csv")
    which_of = {slug: which for which, (slug, _) in BOOTSTRAP.items()}
    flagged_frame["which"] = flagged_frame["study"].map(which_of)
    entries: dict[str, Any] = {}
    index: list[str] = []
    kept = [*REPLICATE_COLUMNS, *INTERVAL_COLUMNS, *FIT_COLUMNS]
    for which, replicate, role in bootstrap_queue(BOOTSTRAP_KEYS, BOOTSTRAP_WITNESSES):
        name = f"{which}/{replicate}"
        csv_path, refits_path = _leg_paths(write, which, replicate)
        if not (csv_path.exists() and refits_path.exists()):
            raise SystemExit(f"refused: {name} has not run")
        result = json.loads(refits_path.read_text())
        # A failed fit writes no rows; ``round_trip`` reads each float back as it was written.
        rows = (
            pd.read_csv(csv_path, float_precision="round_trip")
            if csv_path.stat().st_size > 1
            else pd.DataFrame()
        )
        flagged = flagged_frame.loc[
            (flagged_frame["which"] == which) & (flagged_frame["fit"] == replicate)
        ].to_dict(orient="records")
        screened = _screen_fit(screen_fits, which, replicate)["rows"]
        index += [f"{name} {m}" for m in index_misses(result["refits"], screened, flagged)]
        flagged_ids = {int(row["refit"]) for row in flagged}
        failed = None if rows.empty else float(rows["failed_refits"].iloc[0])
        stops, memory, refusals = refusal_findings(result["refits"], flagged_ids, failed)
        reference = _reference_rows(which, replicate)
        entries[name] = {
            "role": role,
            "tag": BOOTSTRAP_KEYS.get((which, replicate), ""),
            "failure": result["failure"],
            "seconds": result["seconds"],
            "peak_rss_mb": result["peak_rss_mb"],
            "failed_refits": failed,
            "flagged_bounded": sum(
                r["bounded"] for r in result["refits"] if r["refit"] in flagged_ids
            ),
            "flagged_refits": [r for r in result["refits"] if r["refit"] in flagged_ids],
            "refusals": refusals,
            "refits_sha256": digest(refits_path.read_bytes()),
            "stops": stops,
            "memory": memory,
            "misses": compare_rows(reference, rows, WITNESS_CLOSE, WITNESS_EXACT, WITNESS_REQUIRED)
            if role == "witness"
            else [],
            "rows": rows.loc[:, [c for c in kept if c in rows.columns]].to_dict(orient="records"),
        }
    mode, mode_misses = readings_mode(entries)
    information = {
        f"{which}/{replicate}": compare_rows(
            _rows_986(which, replicate),
            pd.DataFrame(entries[f"{which}/{replicate}"]["rows"]),
            WITNESS_CLOSE,
            WITNESS_EXACT,
        )
        for which, replicate in FITS_986
        if (which, replicate) in BOOTSTRAP_KEYS
    }
    leg = {
        "producer": {
            "commit": state["head"],
            "required_commit": state["required_commit"],
            **state["versions"],
            "threads": state["threads"],
            "cleverly_worktree_clean": True,
        },
        "seconds": state["seconds"],
        "index_misses": index,
        "readings": mode,
        "readings_misses": mode_misses,
        "replacements_against_986": information,
        "entries": entries,
    }
    stops = check_bootstrap(leg)
    (write / "controls.json").write_text(json.dumps({"stops": stops}, indent=1) + "\n")
    if stops:
        raise SystemExit("stopped: " + "; ".join(stops))
    (write / "bootstrap.json").write_text(json.dumps(leg, indent=1, default=float) + "\n")
    return leg


def write_record(write: Path) -> dict[str, Any]:
    """The committed record with the bootstrap leg of ``write`` in place of #986's.

    The bootstrap section, its producer and the bootstrap studies' analysis come from
    ``bootstrap.json`` and ``analysis.json``; everything else is kept.  ``install-plan``
    then hashes the new record.
    """
    record = json.loads(RECORD_PATH.read_bytes())
    leg = json.loads((write / "bootstrap.json").read_text())
    analysis = json.loads((write / "analysis.json").read_text())
    if check_bootstrap(leg):
        raise SystemExit("refused: the leg fails its controls")
    record["producers"]["bootstrap"] = leg["producer"]
    record["bootstrap"] = {
        name: {key: value for key, value in entry.items() if key not in ("stops", "memory")}
        for name, entry in leg["entries"].items()
    }
    record["bootstrap_readings"] = {"mode": leg["readings"], "misses": leg["readings_misses"]}
    record["bootstrap_against_986"] = leg["replacements_against_986"]
    screen = json.loads((SCREEN_RESULTS / "merge.json").read_text())
    record["bootstrap_screen"] = {
        "path": SCREEN_RESULTS.relative_to(ROOT).as_posix(),
        "head": screen["head"],
        "fits_sha256": _sha256(SCREEN_RESULTS / "fits.csv"),
    }
    for slug, _ in BOOTSTRAP.values():
        record["analysis"][slug] = analysis[slug]
    RECORD_PATH.write_text(json.dumps(record, indent=1, default=float) + "\n")
    return record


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
    for name, entry in record["bootstrap"].items():
        which, replicate = name.split("/")
        if entry["role"] == "replacement" and BOOTSTRAP[which][0] == slug:
            out.append((BOOTSTRAP[which][1], int(replicate), pd.DataFrame(entry["rows"])))
    return out


def jump_corrections(record: dict[str, Any], slug: str) -> dict[tuple[str, int], int] | None:
    """Each kept key's bounded flags on its flagged refits, or ``None`` where the record
    carries the jump-bounded readings (``record["bootstrap_readings"]``, :func:`readings_mode`)."""
    which = next(w for w, (s, _) in BOOTSTRAP.items() if s == slug)
    kept = {
        (BOOTSTRAP[which][1], int(name.split("/")[1])): int(entry["flagged_bounded"])
        for name, entry in record["bootstrap"].items()
        if name.split("/")[0] == which and entry["role"] == "replacement"
        and entry["tag"] == KEPT
    }  # fmt: skip
    if not kept:
        return {}
    return kept if record["bootstrap_readings"]["mode"] == "corrected" else None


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


def correct_readings(
    committed: pd.DataFrame,
    kept: pd.DataFrame,
    corrections: dict[tuple[str, int], int] | None,
) -> pd.DataFrame:
    """A bootstrap targeting record with each kept fit's refits replaced.

    A kept fit is already one of the record's fits, so no count of fits moves, and its
    point-fit readings and ``mean_seconds`` (a runtime reading) keep the baseline's values.
    Its refits move :data:`JUMP_COLUMNS` only, through the refits it lost: its count before
    is its new ``jump_bounded_refits`` less ``corrections[(cell, replicate)]``, the bounded
    flags of its flagged refits, which assumes every other refit is unchanged
    (:func:`readings_mode` says what is checked).  With ``corrections`` ``None``, the record's
    ``carried`` mode, those two columns keep the baseline's values too.
    """
    out = committed.copy()
    if corrections is None or kept.empty:
        return out
    fits = kept.drop_duplicates(["scenario", "replicate"])
    for scenario, group in fits.groupby("scenario", sort=True):
        (index,) = out.index[out["scenario"] == scenario]
        new = group["jump_bounded_refits"].astype(float).to_numpy()
        lost = np.array([corrections[(str(scenario), int(r))] for r in group["replicate"]])
        before = new - lost
        if (before < 0).any():
            raise RuntimeError(f"{scenario}: a kept fit's count before the change is negative")
        total = float(out.at[index, "fits"])
        out.at[index, "mean_jump_bounded_refits"] += float(lost.sum()) / total
        out.at[index, "fits_with_jump_bounded_refits"] += int(((before == 0) & (new > 0)).sum())
    return out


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
    slug: str,
    study: Any,
    added: list[tuple[str, int, pd.DataFrame]],
    n_jobs: int,
    corrections: dict[tuple[str, int], int] | None,
) -> dict[str, Any]:
    """The primary artifacts with the replaced fits spliced in, as the regeneration writes.

    A withheld key replaces its recorded failure and a kept bootstrap key its committed rows
    (:func:`splice_primary`); each bootstrap key's path must be its screen tag.
    """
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
    rows, recorded, paths = splice_primary(committed, recorded, added, KEY_ROWS.get(slug))
    check_tags(slug, paths)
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
    full = pd.concat(
        [pd.DataFrame(), *(f for c, r, f in added if paths[(c, r)] == WITHHELD)],
        ignore_index=True,
    )
    kept = pd.concat(
        [pd.DataFrame(), *(f for c, r, f in added if paths[(c, r)] == KEPT)], ignore_index=True
    )
    extra = _extra(slug, study, here, full, kept, corrections)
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


def _extra(
    slug: str,
    study: Any,
    here: Path,
    full: pd.DataFrame,
    kept: pd.DataFrame | None = None,
    corrections: dict[tuple[str, int], int] | None = None,
) -> dict[str, pd.DataFrame]:
    """The study's extra tables with the added fits, or the baseline's where none can add.

    ``full`` holds the rows of the fits added in place of a recorded failure, ``kept`` those
    of the kept fits whose rows were replaced (:func:`correct_readings`).
    """
    readings = pd.read_csv(here / study.READINGS_FILE)
    if kept is not None and len(kept):
        readings = correct_readings(readings, kept, corrections)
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


def rebuild(
    slug: str,
    added: list[tuple[str, int, pd.DataFrame]],
    n_jobs: int,
    corrections: dict[tuple[str, int], int] | None = None,
) -> dict[str, Any]:
    """Every artifact the replaced keys determine: ``name -> (form, frame)`` or ``None``.

    ``None`` removes a failure file that no failure is left to fill.  With ``added`` empty,
    the result rebuilds the committed artifacts, the control :func:`check_rebuild` runs.
    ``corrections`` are a bootstrap study's jump-bounded corrections (:func:`jump_corrections`).
    """
    import importlib

    study_name, properties_name, kind = INSTALLED[slug]
    study = importlib.import_module(f"tests.studies.{study_name}")
    if kind == "primary":
        return _rebuild_primary(slug, study, added, n_jobs, corrections)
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


#: The rebuilt tables whose float cells may differ in the last digit between machines: the
#: Clopper-Pearson coverage bounds and the worst cases built on them.  Every other rebuilt
#: artifact must be byte-exact.
ROUNDING_TABLES = ("performance-tests.csv", "failure-accounting.csv")
#: A rebuilt float cell of :data:`ROUNDING_TABLES` agrees with its committed cell when
#: ``abs(a - b) <= max(REBUILD_RELATIVE * max(abs(a), abs(b)), REBUILD_ABSOLUTE)``.
REBUILD_RELATIVE = 1e-12
REBUILD_ABSOLUTE = 1e-15
_INTEGER = re.compile(r"[+-]?\d+")


def _float_text(text: str) -> float | None:
    """The value of a cell whose text is a float literal; ``None`` for any other text."""
    if _INTEGER.fullmatch(text):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _table_cells(path: Path, form: str) -> pd.DataFrame:
    """An artifact's cells as text: a CSV as written, a row file through ``repr``."""
    from tests.studies.evidence.manifest import read_rows

    if form in ("rows", "witnesses"):
        frame = read_rows(path)
        return frame.astype(object).map(
            lambda value: repr(float(value)) if isinstance(value, float | np.floating)
            else str(value)
        )  # fmt: skip
    compression = "gzip" if path.name.endswith(".gz") else None
    return pd.read_csv(path, dtype=str, keep_default_na=False, compression=compression)


def rebuilt_departure(committed: Path, rebuilt: Path, form: str) -> tuple[bool, float]:
    """Whether a rebuilt artifact agrees with the committed one, and its largest float gap.

    Identical bytes agree, and any other artifact than :data:`ROUNDING_TABLES` must have them.
    One of those is compared cell by cell: the columns, the
    row count, every cell whose text is not a float literal (an integer, a flag, a name, an
    empty cell), and every row file's dtypes must be equal exactly, and a float cell within
    :data:`REBUILD_RELATIVE` (:data:`REBUILD_ABSOLUTE` near zero).  The gap is the largest
    ``abs(a - b) / max(abs(a), abs(b), 1e-3)`` over the float cells that differ, so a gap of at
    most :data:`REBUILD_RELATIVE` agrees.
    """
    if _sha256(committed) == _sha256(rebuilt):
        return True, 0.0
    if committed.name not in ROUNDING_TABLES:
        return False, float("inf")
    if form in ("rows", "witnesses"):
        from tests.studies.evidence.manifest import read_rows

        if list(read_rows(committed).dtypes) != list(read_rows(rebuilt).dtypes):
            return False, float("inf")
    old, new = _table_cells(committed, form), _table_cells(rebuilt, form)
    if list(old.columns) != list(new.columns) or old.shape != new.shape:
        return False, float("inf")
    agree, largest = True, 0.0
    differ = old.to_numpy() != new.to_numpy()
    for a_text, b_text in zip(old.to_numpy()[differ], new.to_numpy()[differ], strict=True):
        a, b = _float_text(str(a_text)), _float_text(str(b_text))
        if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
            return False, float("inf")
        # Relative to the larger value, or to the scale below which the absolute floor rules.
        gap = abs(a - b) / max(abs(a), abs(b), REBUILD_ABSOLUTE / REBUILD_RELATIVE)
        largest = max(largest, gap)
        agree &= gap <= REBUILD_RELATIVE
    return agree, largest


def check_rebuild(scratch: Path, n_jobs: int, slugs: Sequence[str] = ()) -> dict[str, list[str]]:
    """The control: rebuilt with nothing added, every artifact agrees with the committed one.

    A rebuilt :data:`ROUNDING_TABLES` table agrees cell by cell up to last-digit rounding and
    every other rebuilt artifact byte for byte (:func:`rebuilt_departure`); every artifact not
    rebuilt must hash as the manifest says.  Each rebuilt artifact that differs at all is printed with its largest
    float gap; a miss names its artifact.
    """
    out: dict[str, list[str]] = {}
    for slug in slugs or list(INSTALLED):
        artifacts = _record(slug).artifacts
        manifest = json.loads((artifacts / "manifest.json").read_text())
        directory = scratch / slug
        directory.mkdir(parents=True, exist_ok=True)
        misses, rebuilt = [], set()
        for name, value in rebuild(slug, [], n_jobs).items():
            if value is None:
                if name in manifest["sha256"]:
                    misses.append(f"{name}: removed")
                continue
            form, frame = value
            if form == "baseline":
                continue
            rebuilt.add(name)
            write_artifact(form, frame, directory / name)
            if name not in manifest["sha256"]:
                misses.append(f"{name}: not in the manifest")
                continue
            agree, largest = rebuilt_departure(artifacts / name, directory / name, form)
            if largest:
                print(f"{slug} {name}: largest relative difference {largest:.1e}", flush=True)
            if not agree:
                misses.append(name)
        for name, value in manifest["sha256"].items():
            if name not in rebuilt and _sha256(artifacts / name) != value:
                misses.append(f"{name}: not rebuilt and not as the manifest hashes it")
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
    REASONS[_slug] = (
        "the underflow refusal narrowed to the received arm by the unit's own time (X131). "
        "The replaced keys are every fit the bootstrap screen "
        "(tests/studies/continuous_survival_bootstrap_screen.py, results in "
        "tests/studies/continuous_survival_bootstrap_screen_results/) found with an underflow "
        "refit: the fit the record withheld and every fit it kept that had lost 1 to 5 of its "
        "500 refits to that refusal, all refitted at one commit. "
        f"{', '.join(CARRIED_TABLES[_slug])} read per-fit intervals that no committed artifact "
        "holds, so for the replaced fits they keep the declared run's readings; none carries a "
        "verdict. In targeting-readings.csv a kept fit keeps its baseline mean_seconds, and its "
        "jump-bounded readings are corrected by the bounded flags of the refits it had lost or "
        "carried at the baseline's values, as the record's bootstrap_readings mode says. The "
        "correction assumes the fit's other refits are unchanged, which nothing committed can "
        "show; the record checks only that no implied old count is negative and that b1 2894 "
        "and b2 543 count as many bounded refits as #986's record, and carries on a miss. "
        "Records fit before #996 may contain rare "
        "stalled bootstrap refits, and the slice checks found none in about 2,500 refits per "
        "bootstrap study; the inherited fits are not claimed to match main exactly"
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
        corrections = jump_corrections(record, slug) if slug in KEY_ROWS else {}
        owners: dict[str, str] = {}
        for name, value in rebuild(slug, added, n_jobs, corrections).items():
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
    """Plan, fit, analyse, run and merge the bootstrap leg, write the record, or plan, check
    and install the composites."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "fit", "analyse"):
        command = commands.add_parser(name)
        command.add_argument("--write", type=Path, required=True)
        if name == "fit":
            command.add_argument("--jobs", type=int, default=1)
    leg = commands.add_parser("fit-bootstrap")
    leg.add_argument("--write", type=Path, required=True)
    leg.add_argument("--jobs", type=int, default=1)
    leg.add_argument("--alone", help="refit one fit (b1/<replicate>) on its own, at --jobs 1")
    merged = commands.add_parser("merge-bootstrap")
    merged.add_argument("write", type=Path)
    merged.add_argument("--screen-fits", type=Path, required=True,
                        help="a checkout of claude/x131-bootstrap-screen-ckpt")  # fmt: skip
    written = commands.add_parser("record")
    written.add_argument("--write", type=Path, required=True)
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
    elif args.command == "fit-bootstrap":
        print(json.dumps(fit_bootstrap(args.write, args.jobs, args.alone), indent=1))
    elif args.command == "merge-bootstrap":
        leg = merge_bootstrap(args.write, args.screen_fits)
        print(json.dumps({k: v for k, v in leg.items() if k != "entries"}, indent=1))
    elif args.command == "record":
        write_record(args.write)
    elif args.command == "install-plan":
        PLAN_PATH.write_bytes(json_bytes(build_install_plan()))
    elif args.command == "install-check":
        print(json.dumps(check_rebuild(args.write, args.jobs, args.slug), indent=1))
    else:
        print(json.dumps(install(args.jobs), indent=1))


if __name__ == "__main__":
    main()
