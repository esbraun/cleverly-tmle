"""The targeted reruns of the slope cells a grown calibration family moves (X132 Parts B, C).

X132 adds inverse-weight members to the calibration family of ``nuisance_models()`` and of
``learners()``'s calibration check (``NuisanceDiagnostics._family_size``). The slope rule's
critical value is Bonferroni over that family, so each slope flag of a learner-assessment study
moves; no other cell of these studies reads anything X132 changes. The source also moved
between the baseline runs and this rerun for other rows (the record gives the audit range), so
the reuse boundary rests on the replay below, not on the code audit alone. This module rebuilds
exactly those rows and keeps every other published byte, under the procedure of ``docs/development/testing-strategy.md`` "Targeted
reruns" and the record of ``docs/development/method-benchmarking.md`` "Targeted regeneration
record".

**Stages** (:data:`STAGES`). Stage ``B`` (X132 Part B) reruns from each study's single-producer
baseline; stage ``C`` (X132 Part C) reruns from stage B's installed composite, which its plan
pins by digest, and keeps stage B's record and sidecar beside its own.

**Selection** (each stage's specs, declared before any fit): every key of a kind whose readings
include the slope rule, on a fit whose family grew. Stage B: ``learner-assessment-longitudinal``,
every ``history`` and ``slope`` key (5,400); ``learner-assessment-families``, the ``history``
keys of law L1 (C-P1, 600), the point fits whose family grew in X132 Part A. Stage C:
``learner-assessment-families``, the ``history`` keys of law S (C-M1), 600, whose mediation
family grew in X132 Part C; law CS, which Fix-21's window fit moved, is regenerated in full on
Part C's code instead and gives stage C no witnesses. A key is replaced
whole: every row it writes is refitted, and only its moved cells (:attr:`Spec.moved`) may differ
from the committed row.

**Plan.** ``plan --stage S --write`` pins each study's baseline (commit, manifest digest,
artifact digests, the digest of the carried rows) and its keys and witnesses in the stage's
plan file before any fit.

**Fit.** ``fit --output DIR`` refits the selected keys and the replay witnesses through each
study's own ``_fit_key`` at their committed seeds, one file per key, resuming from the files
written. The run refuses a dirty tree, a ``HEAD`` other than its first one, or a thread
variable other than 1.

**Analysis.** ``analyse --output DIR`` holds every witness row, and every row of a selected
key outside its moved cells, to the committed row: discrete fields exactly, numeric fields
within :data:`REPLAY_TOLERANCE`. A moved cell is replayed too: its flag recomputed from the
refit's slopes and SEs at the old family (the slopes alone) must be the committed flag, the
printed columns recomputed from those old-family readings and the committed rows must be the
committed columns, and a flag may only move from flagged to not flagged (the critical value
only grows). One miss stops the run, which then takes a complete rerun of the study.
It splices the moved rows, recomputes ``properties.csv`` through the regeneration driver's
steps, and ``printed.csv``'s columns that read the replaced keys (:attr:`Spec.recomputed`;
the others are carried), writes the slope readings sidecar and the composite manifest of mode
:data:`MODE`. Before any of that it reruns the same analysis on the committed rows and refuses
unless it reproduces the committed ``properties.csv`` and reads the committed ``printed.csv``
back to its bytes. ``--install`` copies every study's result into ``tests/canonical`` once all
of them pass; ``--smoke`` analyses the keys a smoke fitted, without the checks that need every
key, and never installs::

    python -m tests.studies.evidence.family_regen plan --stage C --write
    python -m tests.studies.evidence.family_regen fit --stage C --output DIR --jobs 4
    python -m tests.studies.evidence.family_regen analyse --stage C --output DIR [--install]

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
    #: ``(column, entry)`` of carried ``printed.csv`` values that read the replaced keys'
    #: samples and not the family: recomputed from the refits and held to the committed entry.
    replayed: tuple[tuple[str, str], ...] = ()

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
    return 10


_L1 = ("P-ok-L1", "P-gSL-L1", "P-gdrop-L1")

_SPECS_B: Mapping[str, Spec] = {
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
            # No families rule reads a slope cell, so the rules column is held, not moved.
            moving=("c_p1_slope_rate_gdrop",),
        ),
    )
}


_S = ("P-ok-M", "P-hSL", "P-hdrop")


def _families_witnesses_c(kind: str, pipeline: str) -> int:
    """Stage C's witnesses: law CS's keys are left out, as Fix-21's window fit moved every
    continuous-time fit and law CS's full regeneration (on Part C's code) replaces them."""
    return 0 if "-CS" in pipeline else _families_witnesses(kind, pipeline)


_SPECS_C: Mapping[str, Spec] = {
    spec.slug: spec
    for spec in (
        Spec(
            slug="learner-assessment-families",
            study="tests.studies.learner_assessment_families",
            properties="tests.studies.learner_assessment_families_properties",
            directory="tests/canonical/learner_assessment_families",
            reason=(
                "X132 Part C adds the inverse-weight members to the mediation calibration "
                "family; law S's slope flags read its critical value (law CS, on Fix-21's "
                "reruns-pending ledger, is regenerated in full on Part C's code instead)"
            ),
            selected=lambda kind, pipeline: kind == "history" and pipeline in _S,
            moved=lambda cell: cell in {f"{p}__slope" for p in _S},
            witnesses=_families_witnesses_c,
            recomputed=(
                "c_m1_slope_rate_hdrop",
                "c_m1_h_error",
                "c_m1_pseudo",
                "c_m1_ok_count",
                "labels",
                "family",
                "rules",
            ),
            # The pseudo-regression slopes' flag rates read the same critical value; every
            # committed S slope flag is 0, and a flag can only clear, so none moves.
            moving=("c_m1_slope_rate_hdrop", "c_m1_pseudo"),
            replayed=(
                *(("c_m1_ratio", p) for p in ("P-ok-M", "P-hSL", "P-hdrop")),
                ("c_m2_se_ratio", "P-ok-M (C-M1's fits)"),
            ),
        ),
    )
}


@dataclass(frozen=True)
class Stage:
    """One targeted rerun: its specs, its plan, and the record and sidecar it installs."""

    name: str
    specs: Mapping[str, Spec]
    plan_path: Path
    #: The record of the rerun, beside the study's artifacts.
    record: str
    #: Every slope and its SE, so a later family change recomputes the flags without a refit
    #: (plan-B 1.1 item 4).
    sidecar: str
    #: The stage whose installed composite is this stage's baseline; ``None`` for a
    #: single-producer baseline.
    after: str | None = None

    def read_plan(self) -> dict[str, Any]:
        return json.loads(self.plan_path.read_bytes())


STAGES: Mapping[str, Stage] = {
    stage.name: stage
    for stage in (
        Stage(
            "B",
            _SPECS_B,
            ROOT / "tests/canonical/family-regen-plan.json",
            "family_regen/record.json",
            "family_regen/slope-readings.parquet",
        ),
        Stage(
            "C",
            _SPECS_C,
            ROOT / "tests/canonical/family-regen-plan-C.json",
            "family_regen/record-C.json",
            "family_regen/slope-readings-C.parquet",
            after="B",
        ),
    )
}


def stages_of(slug: str) -> list[Stage]:
    """The stages that rerun ``slug``, in order."""
    return [stage for stage in STAGES.values() if slug in stage.specs]


def _composites(manifest: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Every installed stage's composite entry, by stage (stage B's carries no name)."""
    entries = [*manifest.get("composite_history", [])]
    if "composite" in manifest:
        entries.append(manifest["composite"])
    names = [entry.get("stage", "B") for entry in entries]
    if len(set(names)) != len(names):
        raise ValueError(f"the manifest names a stage twice: {names}")
    return dict(zip(names, entries, strict=True))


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


def build_plan(stage: Stage) -> dict[str, Any]:
    """The plan of every study of ``stage``, read from the committed artifacts before any fit."""
    studies = {}
    for slug, spec in stage.specs.items():
        manifest_path = spec.path / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        installed = _composites(manifest)
        if stage.after is None and "generation_mode" in manifest:
            raise RuntimeError(f"{slug}: the committed manifest is already a composite")
        if stage.after is not None and (
            manifest.get("generation_mode") != MODE
            or manifest["composite"].get("stage", "B") != stage.after
        ):
            raise RuntimeError(f"{slug}: the committed manifest is not stage {stage.after}'s")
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
                "generated_with": manifest["generated_with"],
                "study_module_sha256": manifest["study_module_sha256"],
                "artifact_sha256": dict(manifest["sha256"]),
                "property_csv_sha256": digest(csv_text(rows)),
                "carried_property_rows_sha256": carried_digest(spec, rows),
                **(
                    {}
                    if stage.after is None
                    else {"after": {"stage": stage.after, **installed[stage.after]}}
                ),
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
        "stage": stage.name,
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


# ---- the fit ------------------------------------------------------------------------------------


def _key_file(output: Path, slug: str, key: Key) -> Path:
    kind, pipeline, index, _, _ = key
    name = f"{kind}__{pipeline}__{index}".replace("/", "_").replace(" ", "_")
    return output / slug / "keys" / f"{name}.pkl.gz"


def _fit_one(task: tuple[str, str, Key, str]) -> tuple[str, Key, float]:
    stage, slug, key, out = task
    _, properties = STAGES[stage].specs[slug].modules()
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


def run_key(stage: Stage) -> dict[str, Any]:
    """The provenance a resumed fit must match: the tree, the runtime, the machine and the
    hash of every module that determines a refit's result."""
    from tests.canonical.sharded_run import machine

    found = {key: value for key, value in provenance().items() if key != "cleverly_version"}
    found["machine"] = machine()
    found["stage"] = stage.name
    found["module_sha256"] = {slug: _module_hashes(spec) for slug, spec in stage.specs.items()}
    return found


def _guard(stage: Stage, output: Path, smoke: bool = False) -> dict[str, Any]:
    bad = [name for name in THREAD_VARIABLES if os.environ.get(name) != "1"]
    if bad:
        raise SystemExit(f"refused: set {', '.join(bad)} to 1")
    found = run_key(stage)
    if not found["cleverly_worktree_clean"] and not smoke:
        raise SystemExit("refused: the tree is dirty")
    found["smoke"] = smoke
    marker = output / "run.json"
    if marker.exists():
        earlier = json.loads(marker.read_bytes())
        if earlier != found:
            raise SystemExit(f"refused: {marker} records another run: {earlier}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
    return found


def fit(
    stage: Stage, output: Path, jobs: int, slugs: Sequence[str], smoke: int | None = None
) -> None:
    _guard(stage, output, smoke is not None)
    plan = stage.read_plan() if smoke is None else None
    tasks = []
    for slug in slugs:
        spec = stage.specs[slug]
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
                tasks.append((stage.name, slug, key, str(output)))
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


def _load(
    output: Path, slug: str, keys: Sequence[Key], *, partial: bool = False
) -> list[dict[str, Any]]:
    found = []
    missing = []
    for key in keys:
        path = _key_file(output, slug, key)
        if not path.exists():
            missing.append(key)
            continue
        with gzip.open(path, "rb") as handle:
            entry = pickle.load(handle)
        if tuple(entry["key"]) != tuple(key):
            raise SystemExit(f"refused: {path} holds {entry['key']}, not {key}")
        found.append(entry)
    if missing and not partial:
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
    spec: Spec,
    rows: pd.DataFrame,
    fitted: Sequence[dict[str, Any]],
    committed: pd.DataFrame,
    moving: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """``printed.csv``: the recomputed columns from ``rows`` and the refits' readings, every
    other column carried; and the recomputed columns outside ``moving`` (default
    :attr:`Spec.moving`) that differ from the committed value (replay misses)."""
    moving = spec.moving if moving is None else tuple(moving)
    study, properties = spec.modules()
    fresh = properties.printed_frame(rows, _samples(fitted), study.require_pilot_record())
    fresh = fresh.set_index("column")
    out = committed.copy()
    misses = []
    for at, column in enumerate(committed["column"]):
        if column not in spec.recomputed:
            continue
        value = fresh.loc[column, "value"]
        if column not in moving and not _same_json(value, committed["value"].iloc[at]):
            misses.append(column)
        out.iloc[at, out.columns.get_loc("value")] = value
    held = committed.set_index("column")["value"]
    for column, part in spec.replayed:
        new = json.loads(fresh.loc[column, "value"]).get(part)
        old = json.loads(held[column]).get(part)
        if not _same_json(json.dumps(new), json.dumps(old)):
            misses.append(f"{column}[{part}]")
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


def _at_family(calibration: Mapping[str, Any], family: int) -> dict[str, Any]:
    """A slope reading recomputed at ``family``: its critical value and its flags."""
    from cleverly.validation.nuisance import _critical_value

    slopes, ses = calibration["slopes"], calibration["ses"]
    critical = float(_critical_value(family)) if slopes else float("nan")

    def hit(name: str) -> bool:
        return bool(abs(slopes[name] - 1.0) > critical * ses.get(name, math.inf))

    out = {**calibration, "family": family, "critical": critical}
    if "regression_flagged" in calibration:
        out["regression_flagged"] = any(hit(n) for n in slopes if n.startswith("regression"))
        out["mechanism_flagged"] = any(hit(n) for n in slopes if not n.startswith("regression"))
    if "flagged" in calibration:
        out["flagged"] = sorted(n for n in slopes if hit(n))
    return out


def at_old_family(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A refit's entry with its slope reading at the family before X132: the slopes alone."""
    calibration = entry["sample"]["calibration"]
    old = _at_family(calibration, len(calibration["slopes"]))
    return {**entry, "sample": {**entry["sample"], "calibration": old}}


def old_family_misses(
    spec: Spec, fitted: Sequence[dict[str, Any]], committed: pd.DataFrame
) -> list[dict[str, Any]]:
    """The moved cells whose flag at the old family is not the committed flag, or whose new
    flag is set where the old one was not (the critical value only grows)."""
    study, properties = spec.modules()
    indexed = committed.set_index(["property", "cell", "replicate"])["rejected"]
    misses = []
    for entry in fitted:
        kind, pipeline, index = entry["key"][:3]
        old = properties.flags(kind, pipeline, at_old_family(entry)["sample"])
        new = properties.flags(kind, pipeline, entry["sample"])
        names = study.cell_names(kind, pipeline)
        for cell, was, now in zip(names, old, new, strict=False):
            if not spec.moved(cell):
                continue
            committed_flag = bool(indexed.loc[(study.FAMILIES[kind], cell, int(index))])
            if bool(was) != committed_flag or (now and not was):
                misses.append(
                    {
                        "key": list(entry["key"]),
                        "cell": cell,
                        "committed": committed_flag,
                        "old_family": bool(was),
                        "new_family": bool(now),
                    }
                )
    return misses


def earlier_sidecar_misses(
    spec: Spec, stage: Stage, witnesses: Sequence[dict[str, Any]]
) -> tuple[int, list[dict[str, Any]]]:
    """The witnesses an earlier stage replaced, held to that stage's sidecar: every slope's
    estimate and SE within :data:`REPLAY_TOLERANCE`, its family and critical value. Returns
    the keys compared and the misses."""
    manifest = json.loads((spec.path / "manifest.json").read_bytes())
    readings = [
        read_rows(spec.path / entry["sidecar"])
        for name, entry in _composites(manifest).items()
        if name != stage.name
    ]
    if not readings:
        return 0, []
    earlier = pd.concat(readings).set_index(["kind", "pipeline", "replicate", "slope"])
    compared, misses = 0, []
    for entry in witnesses:
        fresh = slope_readings([entry])
        if fresh.empty:
            continue
        index = pd.MultiIndex.from_frame(fresh[["kind", "pipeline", "replicate", "slope"]])
        if not index.isin(earlier.index).all():
            continue
        compared += 1
        old = earlier.loc[index]
        for field in ("estimate", "std_error", "family", "critical"):
            for (key, new_value), old_value in zip(
                zip(index, fresh[field], strict=True), old[field], strict=True
            ):
                if not _close(float(new_value), float(old_value)):
                    misses.append(
                        {"key": list(key), "field": field, "values": [old_value, new_value]}
                    )
    return compared, misses


def slope_readings(fitted: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Every slope of every replaced key with its SE, family and critical value, and for K3's
    keys the recalibration companion ``b`` of each slope."""
    rows = []
    for entry in fitted:
        sample = entry["sample"]
        calibration = sample.get("calibration") or {}
        companion = (sample.get("k3") or {}).get("b") or {}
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
                    "k3_b": float(companion.get(name, math.nan)),
                }
            )
    return pd.DataFrame(rows)


RUNTIME_FIELDS = ("python", "numpy", "scipy", "pandas", "scikit_learn", "joblib")


def runtime_differences(baseline: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
    """Each runtime field where the refit differs from the baseline run, and both machines."""
    subject = baseline.get("subject", {})
    shards = baseline.get("shards") or []
    return {
        "versions": {
            name: [subject.get(name), run.get(name)]
            for name in (*RUNTIME_FIELDS, "dependency_lock_sha256")
            if subject.get(name) != run.get(name)
        },
        "baseline_machines": sorted(
            {json.dumps(shard.get("machine"), sort_keys=True) for shard in shards}
        ),
        "refit_machine": run.get("machine"),
    }


def audit_range(baseline_commit: str, head: str) -> dict[str, Any]:
    """The source change between the baseline run's commit and the refit's commit."""
    try:
        stat = _git("diff", "--shortstat", baseline_commit, head, "--", "src", "tests/studies")
    except Exception as error:
        stat = f"unavailable: {type(error).__name__}"
    return {"from": baseline_commit, "to": head, "shortstat": stat}


def analyse(
    stage: Stage, output: Path, slugs: Sequence[str], install: bool, smoke: bool = False
) -> dict[str, Any]:
    if install and smoke:
        raise SystemExit("refused: a smoke never installs")
    plan_bytes = stage.plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    marker = json.loads((output / "run.json").read_bytes())
    if not smoke:
        here = run_key(stage)
        if marker.get("smoke") or not marker["cleverly_worktree_clean"]:
            raise SystemExit("refused: the fit was a smoke or ran on a dirty tree")
        if not here["cleverly_worktree_clean"] or here["module_sha256"] != marker["module_sha256"]:
            raise SystemExit(
                "refused: the analysis tree is dirty or its modules differ from the fit's"
            )
    report: dict[str, Any] = {}
    targets: list[tuple[Spec, Path]] = []
    for slug in slugs:
        spec = stage.specs[slug]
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
        selected = _load(output, slug, selected_keys(spec), partial=smoke)
        witnesses = _load(output, slug, witness_keys(spec), partial=smoke)
        witness_misses, _ = replay_misses(spec, witnesses, committed, selected=False)
        sidecar_compared, sidecar_misses = earlier_sidecar_misses(spec, stage, witnesses)
        key_misses, moved = replay_misses(spec, selected, committed, selected=True)
        flag_misses = old_family_misses(spec, selected, committed)
        old_printed_misses: list[str] = []
        if not smoke:
            # Every recomputed column, the moving ones included, from the committed rows and
            # the old-family readings must be the committed column.
            _, old_printed_misses = printed(
                spec, committed, [at_old_family(e) for e in selected], committed_printed, ()
            )
        if witness_misses or key_misses or flag_misses or old_printed_misses or sidecar_misses:
            found = {
                "witness_misses": witness_misses[:50],
                "earlier_sidecar_misses": sidecar_misses[:50],
                "key_misses": key_misses[:50],
                "old_family_misses": flag_misses[:50],
                "old_family_printed_misses": old_printed_misses,
            }
            (output / f"{slug}-replay-miss.json").write_text(json.dumps(found, indent=2))
            raise SystemExit(
                f"stop: {slug} replay missed ({len(witness_misses)} witness rows, "
                f"{len(key_misses)} selected rows, {len(flag_misses)} old-family flags, "
                f"{len(sidecar_misses)} earlier-sidecar readings, "
                f"printed {old_printed_misses}); the study takes a complete rerun"
            )
        rows = splice(spec, committed, selected)
        if carried_digest(spec, rows) != entry["baseline"]["carried_property_rows_sha256"]:
            raise SystemExit(f"refused: {slug}: a carried row moved")
        new_summary = summary(spec, rows)
        new_printed, printed_misses = printed(spec, rows, selected, committed_printed)
        if printed_misses and not smoke:
            raise SystemExit(f"stop: {slug}: printed columns {printed_misses} moved")
        changed = _changed_verdicts(baseline_summary, new_summary)
        target = output / slug / "artifacts"
        target.mkdir(parents=True, exist_ok=True)
        (target / "family_regen").mkdir(exist_ok=True)
        write_rows(rows, target / "property-replicates.parquet")
        write_csv(new_summary, target / "properties.csv")
        write_csv(new_printed, target / "printed.csv")
        write_rows(slope_readings(selected), target / stage.sidecar)
        seconds = sum(e["seconds"] for e in selected) + sum(e["seconds"] for e in witnesses)
        baseline_manifest = json.loads(manifest_path.read_bytes())
        generated_with = baseline_manifest["generated_with"]
        record = {
            "mode": MODE,
            "stage": stage.name,
            "plan_sha256": digest(plan_bytes),
            "baseline": {**entry["baseline"]},
            "selection": entry["selection"],
            "replacement": {
                **marker,
                "command": f"python -m tests.studies.evidence.family_regen fit --stage {stage.name}",
                # Any exception in a refit stops the run, so a published run lost no key.
                "fit_failures": 0,
                "cpu_seconds": round(seconds, 1),
                "fit_log": (output / "run.log").read_text(encoding="utf-8").splitlines(),
                "runtime_differences": runtime_differences(generated_with, marker),
                "audit_range": audit_range(
                    generated_with["subject"]["cleverly_commit"], marker["cleverly_commit"]
                ),
            },
            "replay": {
                "witness_keys": len(witnesses),
                "selected_keys": len(selected),
                "misses": 0,
                "old_family_flag_misses": 0,
                "old_family_printed_misses": 0,
                "earlier_sidecar_keys": sidecar_compared,
                "earlier_sidecar_misses": 0,
                "moved_flags": _moved_counts(moved),
            },
            "analysis": {
                "runtime": {k: v for k, v in run_key(stage).items() if k != "module_sha256"},
                "changed_verdicts": changed,
                "printed_recomputed": list(spec.recomputed),
                "printed_moving": list(spec.moving),
                "pilot_record_note": (
                    "the pilot record's caps and switches were derived at the old family; "
                    "they are not re-derived"
                ),
            },
            "composite_property_csv_sha256": digest(csv_text(rows)),
            "carried_property_rows_sha256": entry["baseline"]["carried_property_rows_sha256"],
        }
        _write_json(target / stage.record, record)
        manifest = dict(baseline_manifest)
        manifest["sha256"] = dict(baseline_manifest["sha256"])
        for name in ("property-replicates.parquet", "properties.csv", "printed.csv"):
            manifest["sha256"][name] = digest((target / name).read_bytes())
        if "composite" in baseline_manifest:
            manifest["composite_history"] = [
                *baseline_manifest.get("composite_history", []),
                baseline_manifest["composite"],
            ]
        manifest["generation_mode"] = MODE
        manifest["composite"] = {
            "stage": stage.name,
            "record": stage.record,
            "record_sha256": digest((target / stage.record).read_bytes()),
            "sidecar": stage.sidecar,
            "sidecar_sha256": digest((target / stage.sidecar).read_bytes()),
            "plan_sha256": digest(plan_bytes),
            "composite_property_csv_sha256": record["composite_property_csv_sha256"],
            "carried_property_rows_sha256": record["carried_property_rows_sha256"],
        }
        _write_json(target / "manifest.json", manifest)
        log = (spec.path / "run.log").read_text(encoding="utf-8").rstrip("\n")
        lines = [
            log,
            "",
            f"targeted family regeneration ({MODE}, stage {stage.name}) at "
            f"{marker['cleverly_commit']}",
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
        targets.append((spec, target))
    _write_json(output / "analysis.json", report)
    # Every study passed: only now does anything enter the tree.
    if install:
        for spec, target in targets:
            for path in target.rglob("*"):
                if path.is_file():
                    destination = spec.path / path.relative_to(target)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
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
    """Findings against an installed composite. Every installed stage: the manifest names its
    plan, record and sidecar by digest, the record matches the plan and replayed with no miss,
    and a chained stage's baseline is the earlier stage's composite. The manifest keeps the
    first baseline's historical fields; the latest stage's untouched artifact hashes are its
    baseline's, and the committed rows outside its replaced keys are its baseline's rows."""
    manifest = json.loads(
        (next(iter(stages_of(slug))).specs[slug].path / "manifest.json").read_bytes()
    )
    if manifest.get("generation_mode") != MODE:
        return [f"{slug}: the manifest is not a {MODE} composite"]
    findings: list[str] = []
    installed = _composites(manifest)
    stages = [stage for stage in stages_of(slug) if stage.name in installed]
    if [stage.name for stage in stages] != list(installed):
        findings.append(f"{slug}: the installed stages {list(installed)} are not a known order")
        return findings
    first = stages[0].read_plan()["studies"][slug]["baseline"]
    if manifest["generated_with"] != first["generated_with"]:
        findings.append(f"{slug}: the historical producer was restamped")
    if manifest["study_module_sha256"] != first["study_module_sha256"]:
        findings.append(f"{slug}: the historical module hashes were restamped")
    for stage in stages:
        findings += _stage_findings(slug, stage, installed)
    latest = stages[-1]
    spec = latest.specs[slug]
    composite = installed[latest.name]
    baseline = latest.read_plan()["studies"][slug]["baseline"]
    replaced = {"property-replicates.parquet", "properties.csv", "printed.csv"}
    for name, expected in baseline["artifact_sha256"].items():
        if name not in replaced and manifest["sha256"].get(name) != expected:
            findings.append(f"{slug}: {name} is not the baseline's")
    for name, expected in manifest["sha256"].items():
        if digest((spec.path / name).read_bytes()) != expected:
            findings.append(f"{slug}: {name} does not hash as the manifest says")
    rows = _committed_rows(spec)
    if digest(csv_text(rows)) != composite["composite_property_csv_sha256"]:
        findings.append(f"{slug}: the rows are not the composite's rows")
    if carried_digest(spec, rows) != baseline["carried_property_rows_sha256"]:
        findings.append(f"{slug}: a row outside the replaced keys moved")
    return findings


def _stage_findings(slug: str, stage: Stage, installed: Mapping[str, Any]) -> list[str]:
    spec = stage.specs[slug]
    composite = installed[stage.name]
    plan_bytes = stage.plan_path.read_bytes()
    entry = json.loads(plan_bytes)["studies"][slug]
    baseline = entry["baseline"]
    findings = []
    where = f"{slug} stage {stage.name}"
    if composite.get("plan_sha256") != digest(plan_bytes):
        findings.append(f"{where}: the plan changed after the run")
    for name in ("record", "sidecar"):
        if digest((spec.path / composite[name]).read_bytes()) != composite[f"{name}_sha256"]:
            findings.append(f"{where}: {composite[name]} does not hash as the manifest says")
    if stage.after is not None:
        earlier = installed.get(stage.after)
        if earlier is None or baseline.get("after") != {"stage": stage.after, **earlier}:
            findings.append(f"{where}: its baseline is not stage {stage.after}'s composite")
        elif baseline["property_csv_sha256"] != earlier["composite_property_csv_sha256"]:
            findings.append(f"{where}: its baseline rows are not stage {stage.after}'s rows")
    try:
        record = json.loads((spec.path / composite["record"]).read_bytes())
        replay = record["replay"]
    except (OSError, ValueError, KeyError) as error:
        return [*findings, f"{where}: its record does not read ({type(error).__name__})"]
    if record["selection"] != entry["selection"] or record["baseline"] != baseline:
        findings.append(f"{where}: the record's selection or baseline is not the plan's")
    if (
        replay.get("earlier_sidecar_misses", 0)
        or replay["misses"]
        or replay["old_family_flag_misses"]
        or replay["old_family_printed_misses"]
        or replay["selected_keys"] != entry["selection"]["keys"]
        or replay["witness_keys"] != entry["witnesses"]["keys"]
    ):
        findings.append(f"{where}: the record does not show a complete replay with no miss")
    return findings


# ---- the command line ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="family_regen")
    commands = parser.add_subparsers(dest="command", required=True)
    slugs = sorted({slug for stage in STAGES.values() for slug in stage.specs})
    go = commands.add_parser("plan")
    go.add_argument("--stage", choices=sorted(STAGES), required=True)
    go.add_argument("--write", action="store_true")
    go = commands.add_parser("fit")
    go.add_argument("--stage", choices=sorted(STAGES), required=True)
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--jobs", type=int, default=1)
    go.add_argument("--study", choices=slugs, action="append")
    go.add_argument("--smoke", type=int, default=None, help="replicates per cell, a smoke")
    go = commands.add_parser("analyse")
    go.add_argument("--stage", choices=sorted(STAGES), required=True)
    go.add_argument("--output", type=Path, required=True)
    go.add_argument("--study", choices=slugs, action="append")
    go.add_argument("--install", action="store_true")
    go.add_argument("--smoke", action="store_true", help="analyse a smoke's keys; never installs")
    arguments = parser.parse_args(argv)
    stage = STAGES[arguments.stage]
    if arguments.command == "plan":
        plan = build_plan(stage)
        text = json.dumps(plan, indent=2, sort_keys=True) + "\n"
        if arguments.write:
            stage.plan_path.write_text(text, encoding="utf-8")
        print(text if not arguments.write else f"wrote {stage.plan_path}")
        return
    chosen = arguments.study or sorted(stage.specs)
    unknown = [slug for slug in chosen if slug not in stage.specs]
    if unknown:
        raise SystemExit(f"refused: stage {stage.name} does not rerun {unknown}")
    if arguments.command == "fit":
        fit(stage, arguments.output, arguments.jobs, chosen, arguments.smoke)
        return
    report = analyse(stage, arguments.output, chosen, arguments.install, arguments.smoke)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1:])
