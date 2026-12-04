"""The targeted rerun of the slope cells a grown calibration family moves (X132 Part B).

X132 adds inverse-weight members to the calibration family of ``nuisance_models()`` and of
``learners()``'s calibration check (``NuisanceDiagnostics._family_size``). The slope rule's
critical value is Bonferroni over that family, so each slope flag of a learner-assessment study
moves, and nothing else does. This module rebuilds exactly those rows and keeps every other
published byte, under the procedure of ``docs/development/testing-strategy.md`` "Targeted
reruns" and the record of ``docs/development/method-benchmarking.md`` "Targeted regeneration
record".

**Selection** (:data:`SPECS`, declared before any fit): every key of a kind whose readings
include the slope rule, on a fit whose family grew. ``learner-assessment-longitudinal``: every
``history`` and ``slope`` key (5,400). ``learner-assessment-families``: the ``history`` keys of
law L1 (C-P1, 600), the point fits whose family grew in X132 Part A; laws S and CS keep their
slopes until X132 Part C. A key is replaced whole: every row it writes is refitted, and only
its moved cells (:attr:`Spec.moved`) may differ from the committed row.

**Plan.** ``plan --write`` pins each study's baseline (commit, manifest digest, artifact
digests, the digest of the carried rows) and its keys and witnesses in :data:`PLAN_PATH`
before any fit.

**Fit.** ``fit --output DIR`` refits the selected keys and the replay witnesses through each
study's own ``_fit_key`` at their committed seeds, one file per key, resuming from the files
written. The run refuses a dirty tree, a ``HEAD`` other than its first one, or a thread
variable other than 1.

**Analysis.** ``analyse --output DIR`` holds every witness row, and every row of a selected
key outside its moved cells, to the committed row: discrete fields exactly, numeric fields
within :data:`REPLAY_TOLERANCE`. One miss stops the study, which then takes a complete rerun.
It splices the moved rows, recomputes ``properties.csv`` through the regeneration driver's
steps, and ``printed.csv``'s columns that read the replaced keys (:attr:`Spec.recomputed`;
the others are carried), writes the slope readings sidecar and the composite manifest of mode
:data:`MODE`. Before any of that it reruns the same analysis on the committed rows and refuses
unless it reproduces the committed ``properties.csv`` and ``printed.csv``. ``--install`` copies
the result into ``tests/canonical``::

    python -m tests.studies.evidence.family_regen plan --write
    python -m tests.studies.evidence.family_regen fit --output DIR --jobs 4
    python -m tests.studies.evidence.family_regen analyse --output DIR [--install]

No threshold, count, law, pipeline, learner or seed moves; a red verdict is published as it
reads.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import math
import os
import pickle
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tests.studies.evidence import property_failures
from tests.studies.evidence.manifest import (
    csv_text,
    provenance,
    read_rows,
    write_csv,
    write_rows,
)
from tests.studies.evidence.registry import ROOT

MODE = "targeted_family_regeneration"
PLAN_PATH = ROOT / "tests/canonical/family-regen-plan.json"
#: Declared before any fit, as the band and seed-repair reruns declare theirs.
REPLAY_TOLERANCE = 1e-9
EXACT_FIELDS = (
    "property",
    "cell",
    "role",
    "replicate",
    "n",
    "requested_replicates",
    "failed_replicates",
    "covered",
    "rejected",
)
NUMERIC_FIELDS = ("truth", "estimate", "std_error")
_INDEX = ("property", "cell", "replicate")
#: The fields a moved cell's row may change: its flag.
MOVED_FIELDS = ("covered", "rejected", "estimate")
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
#: The sidecar of each regenerated study: every slope and its SE, so a later family change
#: recomputes the flags without a refit (plan-B 1.1 item 4).
SIDECAR = "family_regen/slope-readings.parquet"
RECORD = "family_regen/record.json"
DECLARED = "declared"

Key = tuple[str, str, int, int, str]


@dataclass(frozen=True)
class Spec:
    """One study's targeted rerun."""

    slug: str
    study: str
    properties: str
    directory: str
    reason: str
    #: Whether a declared ``(kind, pipeline)`` is replaced.
    selected: Callable[[str, str], bool]
    #: Whether a cell of a replaced key may move.
    moved: Callable[[str], bool]
    #: How many keys of each unselected ``(kind, pipeline)`` replay as witnesses.
    witnesses: Callable[[str, str], int]
    #: ``printed.csv`` columns recomputed from the spliced rows and the replaced keys' readings.
    recomputed: tuple[str, ...]
    #: Of those, the columns that may differ from the committed value.
    moving: tuple[str, ...]

    def modules(self) -> tuple[Any, Any]:
        return importlib.import_module(self.study), importlib.import_module(self.properties)

    @property
    def path(self) -> Path:
        return ROOT / self.directory


def _longitudinal_witnesses(kind: str, pipeline: str) -> int:
    if kind in ("ladder", "drift"):
        return 1
    if kind in ("direct", "witness"):
        return 2
    return 10


def _families_witnesses(kind: str, pipeline: str) -> int:
    if kind in ("ladder", "drift"):
        return 1
    if kind == "direct":
        return 2
    return 5


_L1 = ("P-ok-L1", "P-gSL-L1", "P-gdrop-L1")

SPECS: Mapping[str, Spec] = {
    spec.slug: spec
    for spec in (
        Spec(
            slug="learner-assessment-longitudinal",
            study="tests.studies.learner_assessment_longitudinal",
            properties="tests.studies.learner_assessment_longitudinal_properties",
            directory="tests/canonical/learner_assessment_longitudinal",
            reason=(
                "X132 Part B adds the per-node and cumulative inverse-weight members to the "
                "longitudinal calibration family; every slope flag reads its critical value"
            ),
            selected=lambda kind, pipeline: kind in ("history", "slope"),
            moved=lambda cell: cell.endswith("__slope") or cell == "P-overfit__K3",
            witnesses=_longitudinal_witnesses,
            recomputed=(
                "c1_gdrop_slope_flag_rate",
                "c1_gsl_mechanism_slope_rate",
                "c1_pit_alternative_rates",
                "c1_ok_count",
                "c2_overfit_last_slopes",
                "c2_ok_sl_slopes",
                "c2_se_against_spread",
                "c2_ok_count",
                "c2_sdr_sl_count",
                "c3_oracle_family",
                "c4_sdr",
                "family",
                "pipelines",
                "rules",
                "ipsi_truth",
            ),
            moving=(
                "c1_gdrop_slope_flag_rate",
                "c1_gsl_mechanism_slope_rate",
                "c2_ok_count",
                "c2_sdr_sl_count",
                "rules",
            ),
        ),
        Spec(
            slug="learner-assessment-families",
            study="tests.studies.learner_assessment_families",
            properties="tests.studies.learner_assessment_families_properties",
            directory="tests/canonical/learner_assessment_families",
            reason=(
                "X132 Part A adds the inverse-weight members to a point fit's calibration "
                "family; law L1's slope flags read its critical value"
            ),
            selected=lambda kind, pipeline: kind == "history" and pipeline in _L1,
            moved=lambda cell: cell in {f"{p}__slope" for p in _L1},
            witnesses=_families_witnesses,
            recomputed=(
                "c_p1_slope_rate_gdrop",
                "c_p1_errors",
                "c_p1_ok_count",
                "c_p1_k5",
                "labels",
                "family",
                "rules",
            ),
            moving=("c_p1_slope_rate_gdrop", "rules"),
        ),
    )
}


# ---- keys and digests ---------------------------------------------------------------------------


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def declared_keys(spec: Spec) -> list[Key]:
    _, properties = spec.modules()
    return list(properties.payloads(DECLARED))


def selected_keys(spec: Spec) -> list[Key]:
    return [key for key in declared_keys(spec) if spec.selected(key[0], key[1])]


def witness_keys(spec: Spec) -> list[Key]:
    return [
        key
        for key in declared_keys(spec)
        if not spec.selected(key[0], key[1]) and key[2] < spec.witnesses(key[0], key[1])
    ]


def key_cells(spec: Spec, key: Key) -> list[tuple[str, str, int]]:
    """The ``(property, cell, replicate)`` of every row ``key`` writes."""
    study, _ = spec.modules()
    family = study.FAMILIES[key[0]]
    return [(family, cell, int(key[2])) for cell in study.cell_names(key[0], key[1])]


def keys_digest(keys: Sequence[Key]) -> str:
    return digest(json.dumps(sorted(list(k) for k in keys)).encode())


def _row_index(rows: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [rows["property"], rows["cell"], rows["replicate"].astype(int)]
    )


def carried_mask(spec: Spec, rows: pd.DataFrame) -> pd.Series:
    """True on every row no selected key writes."""
    replaced = {cell for key in selected_keys(spec) for cell in key_cells(spec, key)}
    return pd.Series(~_row_index(rows).isin(list(replaced)), index=rows.index)


def carried_digest(spec: Spec, rows: pd.DataFrame) -> str:
    return digest(csv_text(rows.loc[carried_mask(spec, rows)].reset_index(drop=True)))


def _committed_rows(spec: Spec) -> pd.DataFrame:
    return read_rows(spec.path / "property-replicates.parquet")


# ---- the plan -----------------------------------------------------------------------------------


def _git(*arguments: str) -> str:
    import subprocess

    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def build_plan() -> dict[str, Any]:
    """The plan of every study, read from the committed artifacts before any fit."""
    studies = {}
    for slug, spec in SPECS.items():
        manifest_path = spec.path / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        if "generation_mode" in manifest:
            raise RuntimeError(f"{slug}: the committed manifest is already a composite")
        for name, expected in manifest["sha256"].items():
            found = digest((spec.path / name).read_bytes())
            if found != expected:
                raise RuntimeError(f"{slug}: {name} does not hash as its manifest says")
        rows = _committed_rows(spec)
        selected = selected_keys(spec)
        witnesses = witness_keys(spec)
        studies[slug] = {
            "baseline": {
                "commit": _git("log", "-1", "--format=%H", "--", str(manifest_path)),
                "manifest_sha256": digest(manifest_path.read_bytes()),
                "artifact_sha256": dict(manifest["sha256"]),
                "property_csv_sha256": digest(csv_text(rows)),
                "carried_property_rows_sha256": carried_digest(spec, rows),
            },
            "selection": {
                "reason": spec.reason,
                "keys": len(selected),
                "keys_sha256": keys_digest(selected),
                "by_cell": _by_cell(selected),
                "moved_cells": sorted(
                    {c[1] for k in selected for c in key_cells(spec, k) if spec.moved(c[1])}
                ),
            },
            "witnesses": {
                "keys": len(witnesses),
                "keys_sha256": keys_digest(witnesses),
                "by_cell": _by_cell(witnesses),
            },
            "printed": {"recomputed": list(spec.recomputed), "moving": list(spec.moving)},
        }
    return {
        "mode": MODE,
        "replay_tolerance": REPLAY_TOLERANCE,
        "exact_fields": list(EXACT_FIELDS),
        "numeric_fields": list(NUMERIC_FIELDS),
        "moved_fields": list(MOVED_FIELDS),
        "studies": studies,
    }


def _by_cell(keys: Sequence[Key]) -> dict[str, int]:
    out: dict[str, int] = {}
    for key in keys:
        name = f"{key[0]}/{key[1]}"
        out[name] = out.get(name, 0) + 1
    return out


def read_plan() -> dict[str, Any]:
    return json.loads(PLAN_PATH.read_bytes())


# ---- the fit ------------------------------------------------------------------------------------


def _key_file(output: Path, slug: str, key: Key) -> Path:
    kind, pipeline, index, _, _ = key
    name = f"{kind}__{pipeline}__{index}".replace("/", "_").replace(" ", "_")
    return output / slug / "keys" / f"{name}.pkl.gz"


def _fit_one(task: tuple[str, Key, str]) -> tuple[str, Key, float]:
    slug, key, out = task
    _, properties = SPECS[slug].modules()
    start = time.process_time()
    rows, sample = properties._fit_key(key, None)
    seconds = time.process_time() - start
    path = _key_file(Path(out), slug, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with gzip.open(partial, "wb") as handle:
        pickle.dump({"key": key, "rows": rows, "sample": sample, "seconds": seconds}, handle)
    partial.replace(path)
    return slug, key, seconds


def run_key() -> dict[str, Any]:
    return {key: value for key, value in provenance().items() if key != "cleverly_version"}


def _guard(output: Path, smoke: bool = False) -> dict[str, Any]:
    bad = [name for name in THREAD_VARIABLES if os.environ.get(name) != "1"]
    if bad:
        raise SystemExit(f"refused: set {', '.join(bad)} to 1")
    found = run_key()
    if not found["cleverly_worktree_clean"] and not smoke:
        raise SystemExit("refused: the tree is dirty")
    marker = output / "run.json"
    if marker.exists():
        earlier = json.loads(marker.read_bytes())
        if earlier != found:
            raise SystemExit(f"refused: {marker} records another run: {earlier}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
    return found


def fit(output: Path, jobs: int, slugs: Sequence[str], smoke: int | None = None) -> None:
    _guard(output, smoke is not None)
    plan = read_plan() if smoke is None else None
    tasks = []
    for slug in slugs:
        spec = SPECS[slug]
        selected, witnesses = selected_keys(spec), witness_keys(spec)
        if plan is not None and (
            keys_digest(selected) != plan["studies"][slug]["selection"]["keys_sha256"]
            or keys_digest(witnesses) != plan["studies"][slug]["witnesses"]["keys_sha256"]
        ):
            raise SystemExit(f"refused: {slug}'s keys differ from the plan")
        if smoke is not None:
            selected = [k for k in selected if k[2] < smoke]
            witnesses = [k for k in witnesses if k[2] < 1]
        # Witnesses first, so a replay miss shows before the long part of the run.
        for key in [*witnesses, *selected]:
            if not _key_file(output, slug, key).exists():
                tasks.append((slug, key, str(output)))
    total = len(tasks)
    log = output / "run.log"
    with log.open("a") as handle:
        handle.write(f"{_now()} start todo={total} jobs={jobs}\n")
    done = 0
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for slug, key, _seconds in pool.map(_fit_one, tasks, chunksize=1):
            done += 1
            if done % 50 == 0 or done == total:
                with log.open("a") as handle:
                    handle.write(f"{_now()} done {done}/{total} {slug} {key[0]}/{key[1]}\n")
    with log.open("a") as handle:
        handle.write(f"{_now()} finished {total}/{total}\n")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


# ---- the analysis -------------------------------------------------------------------------------


def _load(output: Path, slug: str, keys: Sequence[Key]) -> list[dict[str, Any]]:
    found = []
    missing = []
    for key in keys:
        path = _key_file(output, slug, key)
        if not path.exists():
            missing.append(key)
            continue
        with gzip.open(path, "rb") as handle:
            found.append(pickle.load(handle))
    if missing:
        raise SystemExit(f"refused: {slug} lacks {len(missing)} keys, first {missing[0]}")
    return found


def _close(new: Any, old: Any) -> bool:
    if isinstance(new, float) or isinstance(old, float):
        a, b = float(new), float(old)
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        return abs(a - b) <= REPLAY_TOLERANCE * max(1.0, abs(b))
    return bool(new == old)


def replay_misses(
    spec: Spec, fitted: Sequence[dict[str, Any]], committed: pd.DataFrame, *, selected: bool
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The replay misses of the fitted keys' rows, and the moved rows (selected keys only)."""
    indexed = committed.set_index(["property", "cell", "replicate"])
    misses: list[dict[str, Any]] = []
    moved: list[dict[str, Any]] = []
    for entry in fitted:
        cells = key_cells(spec, entry["key"])
        written = [(r["property"], r["cell"], int(r["replicate"])) for r in entry["rows"]]
        if written != cells:
            misses.append({"key": list(entry["key"]), "reason": "cells differ"})
            continue
        for row in entry["rows"]:
            where = (row["property"], row["cell"], int(row["replicate"]))
            if where not in indexed.index:
                misses.append({"key": list(entry["key"]), "cell": row["cell"], "reason": "new"})
                continue
            old = indexed.loc[where].to_dict()
            free = MOVED_FIELDS if selected and spec.moved(row["cell"]) else ()
            # property, cell and replicate are the index; every other field is compared.
            compared = [f for f in (*EXACT_FIELDS, *NUMERIC_FIELDS) if f not in _INDEX]
            fields = [f for f in compared if f not in free]
            differ = [f for f in fields if not _close(row[f], old[f])]
            if differ:
                misses.append(
                    {
                        "key": list(entry["key"]),
                        "cell": row["cell"],
                        "fields": {f: [old[f], row[f]] for f in differ},
                    }
                )
            if free and int(row["rejected"]) != int(old["rejected"]):
                moved.append(
                    {
                        "cell": row["cell"],
                        "replicate": int(row["replicate"]),
                        "rejected": [int(old["rejected"]), int(row["rejected"])],
                    }
                )
    return misses, moved


def splice(spec: Spec, committed: pd.DataFrame, fitted: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """The committed rows with each moved cell's flag fields from the refit."""
    rows = committed.copy()
    position = pd.Series(range(len(rows)), index=_row_index(rows))
    for entry in fitted:
        for row in entry["rows"]:
            if not spec.moved(row["cell"]):
                continue
            at = int(position[(row["property"], row["cell"], int(row["replicate"]))])
            for field in MOVED_FIELDS:
                rows.iloc[at, rows.columns.get_loc(field)] = row[field]
    return rows


def summary(spec: Spec, rows: pd.DataFrame) -> pd.DataFrame:
    """``properties.csv`` through the regeneration driver's steps for a run with no failure
    (``tests/canonical/regenerate.py``, the property phase)."""
    study, properties = spec.modules()
    rows = property_failures.stamp(rows, None)
    found = properties.summarize_properties(rows)
    accounting = property_failures.property_accounting(
        rows, None, found, record=study.STUDY, module=properties, witnesses=None
    )
    return property_failures.correct_properties(found, accounting, module=properties)


def _samples(fitted: Sequence[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for entry in fitted:
        kind, pipeline, index = entry["key"][:3]
        out.setdefault((kind, pipeline), []).append({"index": index, **entry["sample"]})
    for found in out.values():
        found.sort(key=lambda reading: reading["index"])
    return out


def printed(
    spec: Spec, rows: pd.DataFrame, fitted: Sequence[dict[str, Any]], committed: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """``printed.csv``: the recomputed columns from ``rows`` and the refits' readings, every
    other column carried; and the recomputed columns outside :attr:`Spec.moving` that differ
    from the committed value (replay misses)."""
    study, properties = spec.modules()
    fresh = properties.printed_frame(rows, _samples(fitted), study.require_pilot_record())
    fresh = fresh.set_index("column")
    out = committed.copy()
    misses = []
    for at, column in enumerate(committed["column"]):
        if column not in spec.recomputed:
            continue
        value = fresh.loc[column, "value"]
        if column not in spec.moving and not _same_json(value, committed["value"].iloc[at]):
            misses.append(column)
        out.iloc[at, out.columns.get_loc("value")] = value
    return out, misses


def _same_json(new: str, old: str) -> bool:
    def walk(a: Any, b: Any) -> bool:
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(walk(a[k], b[k]) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(walk(x, y) for x, y in zip(a, b, strict=True))
        if isinstance(a, float) or isinstance(b, float):
            if a is None or b is None:
                return a is b
            return _close(a, b)
        return bool(a == b)

    return walk(json.loads(new), json.loads(old))


def slope_readings(fitted: Sequence[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for entry in fitted:
        calibration = entry["sample"].get("calibration") or {}
        for name, slope in (calibration.get("slopes") or {}).items():
            rows.append(
                {
                    "kind": entry["key"][0],
                    "pipeline": entry["key"][1],
                    "replicate": int(entry["key"][2]),
                    "slope": name,
                    "estimate": float(slope),
                    "std_error": float(calibration["ses"][name]),
                    "family": int(calibration["family"]),
                    "critical": float(calibration["critical"]),
                }
            )
    return pd.DataFrame(rows)


def analyse(output: Path, slugs: Sequence[str], install: bool) -> dict[str, Any]:
    plan_bytes = PLAN_PATH.read_bytes()
    plan = json.loads(plan_bytes)
    marker = json.loads((output / "run.json").read_bytes())
    report: dict[str, Any] = {}
    for slug in slugs:
        spec = SPECS[slug]
        entry = plan["studies"][slug]
        manifest_path = spec.path / "manifest.json"
        if digest(manifest_path.read_bytes()) != entry["baseline"]["manifest_sha256"]:
            raise SystemExit(f"refused: {slug}'s committed manifest is not the plan's baseline")
        committed = _committed_rows(spec)
        committed_printed = pd.read_csv(spec.path / "printed.csv", dtype=str, keep_default_na=False)
        if (
            digest(_csv_bytes(committed_printed))
            != entry["baseline"]["artifact_sha256"]["printed.csv"]
        ):
            raise SystemExit(f"refused: {slug}: printed.csv does not round-trip")
        # The analysis must reproduce the committed analysis from the committed rows.
        baseline_summary = summary(spec, committed)
        if (
            digest(_csv_bytes(baseline_summary))
            != entry["baseline"]["artifact_sha256"]["properties.csv"]
        ):
            raise SystemExit(f"refused: {slug}: the analysis does not reproduce properties.csv")
        selected = _load(output, slug, selected_keys(spec))
        witnesses = _load(output, slug, witness_keys(spec))
        witness_misses, _ = replay_misses(spec, witnesses, committed, selected=False)
        key_misses, moved = replay_misses(spec, selected, committed, selected=True)
        if witness_misses or key_misses:
            report[slug] = {"witness_misses": witness_misses[:50], "key_misses": key_misses[:50]}
            (output / f"{slug}-replay-miss.json").write_text(json.dumps(report[slug], indent=2))
            raise SystemExit(
                f"stop: {slug} replay missed ({len(witness_misses)} witness rows, "
                f"{len(key_misses)} selected rows); the study takes a complete rerun"
            )
        rows = splice(spec, committed, selected)
        if carried_digest(spec, rows) != entry["baseline"]["carried_property_rows_sha256"]:
            raise SystemExit(f"refused: {slug}: a carried row moved")
        new_summary = summary(spec, rows)
        new_printed, printed_misses = printed(spec, rows, selected, committed_printed)
        if printed_misses:
            raise SystemExit(f"stop: {slug}: printed columns {printed_misses} moved")
        changed = _changed_verdicts(baseline_summary, new_summary)
        target = output / slug / "artifacts"
        target.mkdir(parents=True, exist_ok=True)
        (target / "family_regen").mkdir(exist_ok=True)
        write_rows(rows, target / "property-replicates.parquet")
        write_csv(new_summary, target / "properties.csv")
        write_csv(new_printed, target / "printed.csv")
        write_rows(slope_readings(selected), target / SIDECAR)
        seconds = sum(e["seconds"] for e in selected) + sum(e["seconds"] for e in witnesses)
        record = {
            "mode": MODE,
            "plan_sha256": digest(plan_bytes),
            "baseline": {
                **entry["baseline"],
                "generated_with": json.loads(manifest_path.read_bytes())["generated_with"],
            },
            "selection": entry["selection"],
            "replacement": {
                **marker,
                "module_sha256": _module_hashes(spec),
                "command": "python -m tests.studies.evidence.family_regen fit",
                "fit_failures": 0,
                "cpu_seconds": round(seconds, 1),
            },
            "replay": {
                "witness_keys": len(witnesses),
                "selected_keys": len(selected),
                "misses": 0,
                "moved_flags": _moved_counts(moved),
            },
            "analysis": {
                "runtime": run_key(),
                "changed_verdicts": changed,
                "printed_recomputed": list(spec.recomputed),
            },
            "composite_property_csv_sha256": digest(csv_text(rows)),
            "carried_property_rows_sha256": entry["baseline"]["carried_property_rows_sha256"],
        }
        _write_json(target / RECORD, record)
        manifest = json.loads(manifest_path.read_bytes())
        for name in ("property-replicates.parquet", "properties.csv", "printed.csv"):
            manifest["sha256"][name] = digest((target / name).read_bytes())
        manifest["generation_mode"] = MODE
        manifest["composite"] = {
            "record": RECORD,
            "record_sha256": digest((target / RECORD).read_bytes()),
            "sidecar": SIDECAR,
            "sidecar_sha256": digest((target / SIDECAR).read_bytes()),
            "plan_sha256": digest(plan_bytes),
            "composite_property_csv_sha256": record["composite_property_csv_sha256"],
            "carried_property_rows_sha256": record["carried_property_rows_sha256"],
        }
        _write_json(target / "manifest.json", manifest)
        log = (spec.path / "run.log").read_text(encoding="utf-8").rstrip("\n")
        lines = [
            log,
            "",
            f"targeted family regeneration ({MODE}) at {marker['cleverly_commit']}",
            f"replaced keys: {len(selected)}; witnesses: {len(witnesses)}; replay misses: 0",
            f"moved flags: {json.dumps(_moved_counts(moved), sort_keys=True)}",
            f"changed verdicts: {json.dumps(changed, sort_keys=True)}",
            *(
                f"sha256 {name}: {manifest['sha256'][name]}"
                for name in ("printed.csv", "properties.csv", "property-replicates.parquet")
            ),
            f"sha256 manifest.json: {digest((target / 'manifest.json').read_bytes())}",
            "",
        ]
        (target / "run.log").write_text("\n".join(lines), encoding="utf-8")
        report[slug] = {"changed_verdicts": changed, "moved_flags": _moved_counts(moved)}
        if install:
            for path in target.rglob("*"):
                if path.is_file():
                    destination = spec.path / path.relative_to(target)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
    _write_json(output / "analysis.json", report)
    return report


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "x.csv"
        write_csv(frame, path)
        return path.read_bytes()


def _changed_verdicts(before: pd.DataFrame, after: pd.DataFrame) -> list[dict[str, Any]]:
    keys = ["property", "cell"]
    joined = before.merge(after, on=keys, suffixes=("_before", "_after"))
    out = []
    for column in ("passed", "property_passed"):
        if f"{column}_before" not in joined:
            continue
        flips = joined[joined[f"{column}_before"] != joined[f"{column}_after"]]
        out += [
            {"property": r.property, "cell": r.cell, "column": column}
            for r in flips.itertuples(index=False)
        ]
    return out


def _moved_counts(moved: Sequence[dict[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for item in moved:
        found = out.setdefault(item["cell"], {"to_rejected": 0, "to_covered": 0})
        found["to_rejected" if item["rejected"][1] else "to_covered"] += 1
    return out


def _module_hashes(spec: Spec) -> dict[str, str]:
    study, _ = spec.modules()
    names = [
        *study.STUDY.modules,
        "tests/studies/evidence/family_regen.py",
    ]
    return {name: digest((ROOT / name).read_bytes()) for name in names}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# ---- the fast suite's check ---------------------------------------------------------------------


def validate(slug: str) -> list[str]:
    """Findings against an installed composite: the manifest names the plan, the record and
    the sidecar by digest, and the committed rows outside the replaced keys are the baseline's
    rows."""
    spec = SPECS[slug]
    manifest = json.loads((spec.path / "manifest.json").read_bytes())
    findings = []
    composite = manifest.get("composite", {})
    if manifest.get("generation_mode") != MODE:
        return [f"{slug}: the manifest is not a {MODE} composite"]
    plan_bytes = PLAN_PATH.read_bytes()
    if composite.get("plan_sha256") != digest(plan_bytes):
        findings.append(f"{slug}: the plan changed after the run")
    for name in ("record", "sidecar"):
        if digest((spec.path / composite[name]).read_bytes()) != composite[f"{name}_sha256"]:
            findings.append(f"{slug}: {composite[name]} does not hash as the manifest says")
    rows = _committed_rows(spec)
    if digest(csv_text(rows)) != composite["composite_property_csv_sha256"]:
        findings.append(f"{slug}: the rows are not the composite's rows")
    baseline = json.loads(plan_bytes)["studies"][slug]["baseline"]
    if carried_digest(spec, rows) != baseline["carried_property_rows_sha256"]:
        findings.append(f"{slug}: a row outside the replaced keys moved")
    return findings


# ---- the command line ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="family_regen")
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("plan")
    go.add_argument("--write", action="store_true")
    go = commands.add_parser("fit")
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--study", choices=sorted(SPECS), action="append")
    go.add_argument("--smoke", type=int, default=None, help="replicates per cell, a smoke")
    go = commands.add_parser("analyse")
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--study", choices=sorted(SPECS), action="append")
    go.add_argument("--install", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.command == "plan":
        plan = build_plan()
        text = json.dumps(plan, indent=2, sort_keys=True) + "\n"
        if arguments.write:
            PLAN_PATH.write_text(text, encoding="utf-8")
        print(text if not arguments.write else f"wrote {PLAN_PATH}")
        return
    slugs = arguments.study or sorted(SPECS)
    if arguments.command == "fit":
        fit(arguments.output, arguments.jobs, slugs, arguments.smoke)
        return
    print(json.dumps(analyse(arguments.output, slugs, arguments.install), sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
