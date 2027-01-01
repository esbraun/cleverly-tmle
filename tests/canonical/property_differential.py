"""The all-study property differential and its clause binding (RM39b2 rev 3 section 8, R3-2).

Each declared rule restates a verdict that a study's own ``summarize_properties`` computes.
The differential perturbs every committed study's property rows, summarizes them with the
study's own code, and requires the declared rules to give the same ``passed`` and
``property_passed`` on every verdict row.  ``longitudinal_sdr_properties`` runs on both its
committed rows and synthetic rows built from its declared cells: its committed rows make no
perturbation decide the ``P_D`` two-size clause alone, and its synthetic rows do.  The three
X40 modules run on synthetic rows until their declared runs commit their rows.

| subject | rows |
| --- | --- |
| every registered study with a committed ``property-replicates.parquet`` | the committed rows |
| :data:`SYNTHETIC_MODULES` | :func:`synthetic_rows`, from the module's declared cells |

A property module may declare the differential's size (:func:`declared_subset`): a replicate cap
``DIFFERENTIAL_BUDGET`` and a function ``differential_cells()`` naming the ``family/cell``
replication cells it reads, which must form whole groups of the module's rule. The subset
applies to the subject's rows, committed or synthetic, and to the kinds and the cost it is
sized by. A study with thousands of cells uses it, because every extra-column kind of every
cell summarizes every row (``docs/development/method-benchmarking.md``, "The property
differential").

The perturbations are
:data:`~tests.studies.evidence.property_failures.PERTURBATIONS`, the graded kinds of
:func:`~tests.studies.evidence.property_failures.binding_perturbations`, and a scaling, a shift
and a floor per extra column and per cell
(:func:`~tests.studies.evidence.property_failures.extra_perturbations`).  Each summary runs with
the study record replaced by a copy whose ``bootstrap_replicates`` is
:data:`DIFFERENTIAL_BOOTSTRAP`.  The rule and the module read the same summary columns, so the
agreement does not depend on the bootstrap count.

The clause binding requires that each clause which applies on a subject decides a verdict alone
under some perturbation of *that* subject.  A rule that dropped such a clause would then
disagree with the study, so the differential binds it.  Many clauses read a per-module
threshold, such as an efficiency band, so a witness in one study says nothing about the
threshold of another.  :data:`BINDINGS` names one perturbation for each subject and each
``(property, clause)`` it uses.  A pair that its subject cannot decide alone has a row in
:data:`REASONS` instead, with a reason in :data:`REASON_CHECKS` that this module verifies.
``--bindings`` searches the subjects, and ``--write`` rewrites the witness table.

The RM39b2 remediation measured the pass at 5,797 cases, about 6,400 CPU-seconds and about 30
minutes on four workers, against a fast-tier budget of about 120 seconds.  So it runs as the
``property-differential`` job of ``.github/workflows/ci.yml``.  Its file name is not a test file
name, so the fast tier does not collect it.  In December 2026 its timed groups took about 81,000 CPU-seconds,
about 40% of a full CI run, so the job runs in parts on several runners: :data:`PART_ENV` selects
a part, and :func:`parts` gives each worker group to exactly one part.  A pull request runs the
subjects of the studies it changes (:func:`changed_subjects`), and the ``full`` profile runs every
subject on ``main``.  The cases of a subject run in :func:`shards` worker groups of about
:data:`SHARD_COST` work each, each kind in the group that :func:`shard_of` names, so that a large
subject's thousand kinds do not queue on one worker.
``tests/unit/test_method_evidence.py`` checks that :data:`SUBJECTS` lists every committed
study, and that :data:`BINDINGS` names only subjects, perturbations and clauses that exist.

Usage::

    pytest -q -n auto --dist loadgroup tests/canonical/property_differential.py
    PROPERTY_DIFFERENTIAL_PART=1/4 pytest -q -n auto --dist loadgroup tests/canonical/property_differential.py
    python -m tests.canonical.property_differential --scope origin/main
    python -m tests.canonical.property_differential --bindings DIR --subjects SLUG ...
    python -m tests.canonical.property_differential --write DIR
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib
import io
import json
import math
import os
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from scipy.stats import norm

from cleverly._support_rows import EXEMPT_STUDIES
from tests import ci_timings
from tests.studies.evidence import ci_scope, property_failures
from tests.studies.evidence.manifest import (
    read_rows,
    row_count,
    row_file_committed,
    row_parts,
    row_schema,
)
from tests.studies.evidence.property_verdicts import DIAGNOSTIC_ROLE
from tests.studies.evidence.registry import ROOT, StudyRecord, registered

#: The bootstrap count of every differential summary (rev 3 R3-2).
DIFFERENTIAL_BOOTSTRAP = property_failures.DIFFERENTIAL_BOOTSTRAP

#: The property modules that run on :func:`synthetic_rows`: each module with no committed rows
#: (``mtp_density_tails_properties``, ``variable_importance_properties``), and
#: ``longitudinal_sdr_properties``, whose committed rows leave the clause ``P_D large-size bias
#: bound under the small`` without a binding witness. The three X40 studies (``mtp-boundaries``,
#: ``mtp-pricing`` and ``mtp-tuning``), the three X39 long-horizon studies,
#: ``boundary-node-ltmle``, ``few-cluster-fold-variance``, the five few-cluster floor and
#: arm-mean studies, ``few-cluster-adaptive-learners``, ``adaptive-iptw-regime-missing-crossfit``
#: and ``adaptive-iptw-repeats`` bind to their committed rows, so they are subjects by slug; the
#: floor and arm-mean studies read their declared subset of those rows (:func:`declared_subset`).
SYNTHETIC_MODULES = (
    "tests.studies.blip_projection_properties",
    "tests.studies.longitudinal_sdr_properties",
    "tests.studies.mediation_static_properties",
    "tests.studies.mtp_density_tails_properties",
    "tests.studies.replicate_weight_tmle_properties",
    "tests.studies.variable_importance_properties",
)

#: The seed root of :func:`synthetic_rows`, and a control cell's bias in standard errors.
SYNTHETIC_SEED = 20_261_016
SYNTHETIC_CONTROL_BIAS = 5.0

#: The clause-binding witnesses: for each subject and each ``(property, clause)`` it uses, one
#: perturbation of that subject under which the clause alone decides a verdict.
BINDINGS = Path(__file__).with_name("clause-bindings.csv")
BINDING_COLUMNS = ("subject", "property", "clause", "perturbation")

#: The pairs that their subject cannot decide alone, each with a reason of :data:`REASON_CHECKS`.
REASONS = Path(__file__).with_name("clause-binding-reasons.csv")
REASON_COLUMNS = ("subject", "property", "clause", "reason")

_STUDIES = {record.slug: record for record in registered()}

#: Every subject of the differential: each committed study's slug, then each synthetic module.
SUBJECTS = (
    *(
        slug
        for slug, record in _STUDIES.items()
        if row_file_committed(record.artifact("property-replicates.parquet"))
    ),
    *SYNTHETIC_MODULES,
)

#: Committed subjects that gate no verdict, each with its reason: every published row is
#: diagnostic and passes once computed, so no perturbation can move one and
#: :func:`test_the_perturbations_reach_a_threshold` has nothing to reach.  Pinned by
#: :func:`test_each_reporting_subject_is_exempt_and_only_diagnostic`.
REPORTING_SUBJECTS: dict[str, str] = {
    "blip-projection-ladder": "the reporting record of the learned cell at n = 1,000 and 2,000",
}

#: The perturbations every subject runs, before its extra-column kinds.
KINDS = (*property_failures.PERTURBATIONS, *property_failures.binding_perturbations())

#: The estimated work per worker group of a subject, in committed rows times perturbations.
#: A case's cost grows with its subject's rows, every perturbation of a subject summarizes all
#: of them, and the cases of one ``xdist_group`` run on one worker.  A subject of a million rows
#: and a thousand kinds held in one group would run for hours on one core, so its kinds are
#: split into :func:`shards` groups instead, each kind in the group :func:`shard_of` names.
#: One group of this size takes about two minutes on a CI core.  A subject whose kinds cost
#: more per row than that (its summary reads many small cells) declares
#: ``DIFFERENTIAL_COST_FACTOR``, the measured ratio, and :func:`estimated_cost` scales by it.
SHARD_COST = 25_000_000

#: The CI job splits the worker groups into parts, one runner each: ``i/N`` runs part ``i`` of
#: ``N``, counted from one.  Unset, a run holds every group.  :func:`part_of` assigns each
#: group to exactly one part, so the parts of one ``N`` hold every case between them.
PART_ENV = "PROPERTY_DIFFERENTIAL_PART"

#: The subjects a run holds, separated by commas: on a pull request, those of the studies it
#: changes (:func:`changed_subjects`).  Unset, a run holds every subject.
SUBJECTS_ENV = "PROPERTY_DIFFERENTIAL_SUBJECTS"

#: The CPU-seconds one part should hold, about 40 minutes on a four-core runner.  A part of 75
#: to 81 minutes was a pull request's slowest job when seven parts held every subject
#: (2026-12-22), and the time of one part differs by half between runners.
PART_SECONDS = 10_000

#: The files whose change is a change to the differential itself, which runs every subject.
INSTRUMENT_PATHS = ("tests/canonical/property_differential.py",)


def selected() -> tuple[str, ...]:
    """The subjects this run holds, under :data:`SUBJECTS_ENV`, in the order of :data:`SUBJECTS`.

    Returns
    -------
    tuple of str
        Every subject when the variable is unset or empty.

    Raises
    ------
    ValueError
        When it names something that is not a subject, which would otherwise pass unchecked.
    """
    named = {name for name in os.environ.get(SUBJECTS_ENV, "").split(",") if name}
    unknown = sorted(named - set(SUBJECTS))
    if unknown:
        raise ValueError(f"{SUBJECTS_ENV} names no subject: {unknown}")
    return tuple(subject for subject in SUBJECTS if not named or subject in named)


def changed_subjects(changed: Iterable[str], rows: Iterable[str] = ()) -> tuple[str, ...]:
    """The subjects of the studies a change edits.

    Parameters
    ----------
    changed : Iterable of str
        The repository-relative changed paths.
    rows : Iterable of str
        The subjects whose rows of :data:`BINDINGS` or :data:`REASONS` changed.

    Returns
    -------
    tuple of str
        Every subject when the change edits the differential itself (:data:`INSTRUMENT_PATHS`).
        Otherwise each subject in ``rows``, and each one whose study's own paths
        (:func:`~tests.studies.evidence.ci_scope.own_paths`) the change touches.
    """
    changed, rows = list(changed), set(rows)
    if ci_scope.touches(changed, INSTRUMENT_PATHS):
        return SUBJECTS
    out = []
    for subject in SUBJECTS:
        module, record = subject_of(subject)
        paths = [*ci_scope.own_paths(record), f"{module.__name__.replace('.', '/')}.py"]
        if subject in rows or ci_scope.touches(changed, paths):
            out.append(subject)
    return tuple(out)


def _changed_rows(base: str) -> set[str]:
    """The subjects whose binding or reason rows differ from those of the commit ``base``."""
    out: set[str] = set()
    for path, columns in ((BINDINGS, BINDING_COLUMNS), (REASONS, REASON_COLUMNS)):
        name = path.relative_to(ROOT).as_posix()
        shown = subprocess.run(
            ["git", "show", f"{base}:{name}"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        out |= _moved_subjects(shown.stdout, path.read_text(encoding="utf-8"), columns)
    return out


def _moved_subjects(before: str, after: str, columns: tuple[str, ...]) -> set[str]:
    """The subjects of the rows that only one of two CSV texts holds."""
    old, new = (
        set(
            pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
            .loc[:, list(columns)]
            .itertuples(index=False, name=None)
        )
        for text in (before, after)
    )
    return {row[0] for row in old ^ new}


def part_count(subjects: Iterable[str]) -> int:
    """How many parts of about :data:`PART_SECONDS` the subjects fill; zero for no subject."""
    held = set(subjects)
    seconds = sum(cost for group, cost in group_costs().items() if group.rpartition("#")[0] in held)
    return math.ceil(seconds / PART_SECONDS)


@functools.cache
def kind_count(subject: str) -> int:
    """How many perturbations a subject runs, the length of :func:`kinds`.

    Read from the row file's numeric columns and its ``property`` and ``cell`` columns only,
    and dropped once counted, so that collection holds no subject's rows.  It sizes the groups
    and the parts, and nothing else reads it.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.

    Returns
    -------
    int
        At least ``len(KINDS)``.
    """
    if _declares_subset(subject):
        return len(kinds(subject))
    if subject in SYNTHETIC_MODULES:
        return len(KINDS)
    path = _STUDIES[subject].artifact("property-replicates.parquet")
    numeric = [
        field.name
        for field in row_schema(path)
        if pa.types.is_integer(field.type) or pa.types.is_floating(field.type)
    ]
    rows = read_rows(path, columns=["property", "cell", *numeric])
    return len(KINDS) + len(property_failures.extra_perturbations(rows))


@functools.cache
def estimated_cost(subject: str) -> int:
    """A subject's estimated work, in committed rows times :func:`kind_count`, times the
    subject module's ``DIFFERENTIAL_COST_FACTOR`` when it declares one.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.

    Returns
    -------
    int
        At least one.
    """
    if _declares_subset(subject):
        module, _ = subject_of(subject)
        factor = getattr(module, "DIFFERENTIAL_COST_FACTOR", 1)
        return max(1, len(subject_rows(subject)) * kind_count(subject) * factor)
    if subject in SYNTHETIC_MODULES:
        return len(KINDS)
    path = _STUDIES[subject].artifact("property-replicates.parquet")
    return max(1, row_count(path) * kind_count(subject))


@functools.cache
def shards(subject: str) -> int:
    """How many worker groups a subject's kinds are split into: one per :data:`SHARD_COST`.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.

    Returns
    -------
    int
        At least one, and one for a :data:`SYNTHETIC_MODULES` subject.
    """
    return max(1, math.ceil(estimated_cost(subject) / SHARD_COST))


def shard_of(subject: str, kind: str) -> int:
    """The worker group of a subject that judges a kind, the same in every process.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    kind : str
        A :func:`kinds` entry, or any other :func:`judge` kind.

    Returns
    -------
    int
        From zero to ``shards(subject) - 1``.
    """
    return zlib.crc32(kind.encode()) % shards(subject)


def group_name(subject: str, shard: int) -> str:
    """The ``xdist_group`` of one shard of a subject.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    shard : int
        From zero to ``shards(subject) - 1``.

    Returns
    -------
    str
        ``subject#shard``.
    """
    return f"{subject}#{shard}"


def group_costs() -> dict[str, float]:
    """The cost of each worker group, in CI seconds where they were measured.

    A group :data:`tests.ci_timings.TABLE` lists costs its measured seconds. Any other group,
    such as a new subject's, costs its estimated work (:func:`estimated_cost` over
    :func:`shards`) times the seconds per unit of estimated work of the measured groups. With no
    group measured, each costs its estimated work.

    Returns
    -------
    dict
        Each :func:`group_name` and its cost.
    """
    estimated = {
        group_name(subject, shard): estimated_cost(subject) / shards(subject)
        for subject in SUBJECTS
        for shard in range(shards(subject))
    }
    table = ci_timings.load_table()
    measured = {} if table is None else {g: table[0][g] for g in estimated if g in table[0]}
    if not measured:
        return estimated
    rate = sum(measured.values()) / sum(estimated[group] for group in measured)
    return {group: measured.get(group, cost * rate) for group, cost in estimated.items()}


@functools.cache
def parts(count: int) -> dict[str, int]:
    """Assign every worker group to one of ``count`` parts of about equal work.

    The groups are placed longest first (:func:`group_costs`), each on the part with the least
    work so far, and ties go by name, so every process computes the same assignment.

    Parameters
    ----------
    count : int
        The number of parts, at least one.

    Returns
    -------
    dict
        Each :func:`group_name` and its part, from one to ``count``.
    """
    if count < 1:
        raise ValueError(f"{PART_ENV} needs at least one part, not {count}")
    held = set(selected())
    costs = {g: cost for g, cost in group_costs().items() if g.rpartition("#")[0] in held}
    out = ci_timings.balance(costs, count, costs, 0.0)
    timings = os.environ.get(ci_timings.TIMINGS_ENV, "").strip()
    part = os.environ.get(PART_ENV, "").strip()
    if timings and part:
        ci_timings.write_assignment(
            Path(timings),
            "property-differential",
            part,
            (f"{group}={index}" for group, index in out.items()),
        )
    return out


def part_of(group: str) -> bool:
    """Whether this run holds a worker group, under :data:`SUBJECTS_ENV` and :data:`PART_ENV`.

    Parameters
    ----------
    group : str
        A :func:`group_name`.

    Returns
    -------
    bool
        True when :func:`selected` holds the group's subject, and :data:`PART_ENV` is unset or
        names the group's part.
    """
    if group.rpartition("#")[0] not in selected():
        return False
    value = os.environ.get(PART_ENV, "").strip()
    if not value:
        return True
    index, _, count = value.partition("/")
    try:
        part, total = int(index), int(count)
    except ValueError as error:
        raise ValueError(f"{PART_ENV}={value!r} is not of the form i/N") from error
    if not 1 <= part <= total:
        raise ValueError(f"{PART_ENV}={value!r} names no part of {total}")
    return parts(total)[group] == part


def subject_of(subject: str) -> tuple[ModuleType, StudyRecord]:
    """The property module and the study record of a subject.

    Parameters
    ----------
    subject : str
        A slug of :data:`SUBJECTS`, or a module of :data:`SYNTHETIC_MODULES`.

    Returns
    -------
    tuple
        The module and its record.
    """
    if subject in SYNTHETIC_MODULES:
        module = importlib.import_module(subject)
        return module, module.STUDY
    record = _STUDIES[subject]
    return record.properties(), record


#: A copy of the record with :data:`DIFFERENTIAL_BOOTSTRAP` bootstrap replicates, patched into
#: every loaded study module (:func:`~tests.studies.evidence.property_failures.reduced`).
reduced = property_failures.reduced


@functools.cache
def _declares_subset(subject: str) -> bool:
    """Whether a subject's property module declares a differential size."""
    module, _ = subject_of(subject)
    return hasattr(module, "DIFFERENTIAL_BUDGET")


def declared_subset(module: ModuleType, rows: pd.DataFrame) -> pd.DataFrame:
    """The rows the differential reads of a module that declares its size; else ``rows``.

    ``DIFFERENTIAL_BUDGET`` keeps replicates below it and caps each cell's
    ``requested_replicates`` at it, so a cell keeps its shape at a smaller size, and its
    ``failed_replicates`` counts the lost replicates below it.
    ``differential_cells()`` keeps those ``family/cell`` cells. The module names whole groups,
    so every pair and group its rule reads is complete.

    Parameters
    ----------
    module : module
        The property module.
    rows : pandas.DataFrame
        Its committed or synthetic rows.

    Returns
    -------
    pandas.DataFrame
        The subset, with a fresh index.
    """
    budget = getattr(module, "DIFFERENTIAL_BUDGET", None)
    if budget is None:
        return rows
    names = rows["property"].astype(str) + "/" + rows["cell"].astype(str)
    kept = rows.loc[names.isin(module.differential_cells()) & (rows["replicate"] < budget)]
    kept = kept.assign(requested_replicates=kept["requested_replicates"].clip(upper=budget))
    # A stamp counts the losses of the whole cell. The subset lost the ids below the budget, and a gap
    # larger than the stamp stays unexplained.
    count = kept.groupby(["property", "cell"], observed=True)["replicate"].transform("size")
    lost = (kept["requested_replicates"] - count).clip(lower=0)
    kept = kept.assign(failed_replicates=np.minimum(kept["failed_replicates"], lost))
    return kept.reset_index(drop=True)


def synthetic_rows(module: ModuleType) -> pd.DataFrame:
    """Rows built from a module's declared cells, through its own ``generate_property_rows``.

    The module's ``fit_properties`` (or ``fit_property_rows``, which then builds the frame of
    those rows) is replaced by a function that returns, for each key, one
    row per cell the key fills, at the declared budget.  Each row's truth is zero and its
    estimate a seeded normal draw with standard error ``n ** -0.5``, centred on zero in a
    positive cell and on :data:`SYNTHETIC_CONTROL_BIAS` standard errors in a control, or on
    the centre that the module's ``SYNTHETIC_CENTRES`` names.  The
    module's own code then derives its calibration controls and orders the rows, so the rows
    have the shape a run publishes.  They are no run's output: the differential reads only
    whether a rule and the module agree on them.

    Parameters
    ----------
    module : module
        A property module that declares ``declared_cells`` and fits through ``fit_properties``
        or ``fit_property_rows``.
        It may also declare ``synthetic_scale(cell)``, the standard deviation of a cell's
        estimates when the default ``n ** -0.5`` is not its efficiency bound over ``sqrt(n)``,
        ``synthetic_columns(cell, rng)``, the extra row columns of a cell, and
        ``synthetic_centre(cell, columns, centre, scale)``, a row's centre given its extra
        columns. A module that declares its size (:func:`declared_subset`) is generated at
        ``budget=DIFFERENTIAL_BUDGET``, and only the keys that fill a cell of its
        ``differential_cells()`` are built.

    Returns
    -------
    pandas.DataFrame
        The rows.
    """
    declared = {(cell.property, cell.cell): cell for cell in module.declared_cells()}
    critical = float(norm.ppf(1.0 - module.STUDY.margins.alpha / 2.0))
    # A control that must reach an exact alternative target is centred on it, so that its
    # clauses can each decide a verdict alone.  The module names those cells in
    # ``SYNTHETIC_CENTRES``, as ``property/cell`` to centre.
    centres: dict[str, float] = dict(getattr(module, "SYNTHETIC_CENTRES", {}))
    budget = getattr(module, "DIFFERENTIAL_BUDGET", None)
    subset = None if budget is None else module.differential_cells()

    def fit_properties(
        keys: Any, fit_one: Any, *, cells_of: Any, replicate_of: Any, **options: Any
    ) -> list[list[dict[str, Any]]]:
        controls = {name for names in (options.get("derived") or {}).values() for name in names}
        counts: dict[str, int] = {}
        for key in keys:
            for name in cells_of(key):
                counts[name] = counts.get(name, 0) + 1
        out = []
        for key in keys:
            replicate = replicate_of(key)
            rows = []
            for name in cells_of(key):
                if name in controls or (subset is not None and name not in subset):
                    continue
                family, cell = name.split("/", 1)
                spec = declared[(family, cell)]
                rng = np.random.default_rng(
                    [SYNTHETIC_SEED, property_failures.cell_key(family, cell), replicate]
                )
                scale = float(spec.n) ** -0.5
                spread = getattr(module, "synthetic_scale", None)
                if spread is not None:
                    scale = float(spread(spec))
                centre = SYNTHETIC_CONTROL_BIAS * scale if spec.role == "control" else 0.0
                centre = centres.get(name, centre)
                extras = getattr(module, "synthetic_columns", None)
                # A module whose control reads its extra columns, such as a coverage loss on
                # the draws a flag marks, centres each row on them, so its columns come first.
                centred = getattr(module, "synthetic_centre", None)
                early = None
                if centred is not None:
                    early = {} if extras is None else extras(spec, rng)
                    centre = float(centred(spec, early, centre, scale))
                estimate = rng.normal(centre, scale)
                std_error = scale * rng.uniform(0.9, 1.1)
                if early is None:
                    early = {} if extras is None else extras(spec, rng)
                rows.append(
                    {
                        **early,
                        "property": family,
                        "cell": cell,
                        "role": spec.role,
                        "replicate": replicate,
                        "n": spec.n,
                        "requested_replicates": counts[name],
                        "failed_replicates": 0,
                        "truth": 0.0,
                        "estimate": estimate,
                        "std_error": std_error,
                        "covered": int(abs(estimate) <= critical * std_error),
                        "rejected": int(abs(estimate) > critical * std_error),
                    }
                )
            out.append(rows)
        return out

    def fit_property_rows(
        keys: Any, fit_one: Any, *, columns: Any, sort_by: Any, **options: Any
    ) -> pd.DataFrame:
        values = fit_properties(keys, fit_one, **options)
        rows = pd.DataFrame([row for value in values for row in value])
        rows = rows.reindex(columns=list(columns))
        return rows if sort_by is None else rows.sort_values(list(sort_by), ignore_index=True)

    # A module fits through one of the two loops; each is replaced while the rows are built.
    replaced = {
        name: getattr(module, name)
        for name in ("fit_properties", "fit_property_rows")
        if hasattr(module, name)
    }
    for name, fake in (
        ("fit_properties", fit_properties),
        ("fit_property_rows", fit_property_rows),
    ):
        if name in replaced:
            setattr(module, name, fake)
    # A module that refuses a declared run while its pilot tables are placeholders
    # (``require_recorded_pilots``) fits nothing here, so the guard has nothing to protect.
    guard = getattr(module, "require_recorded_pilots", None)
    if guard is not None:
        setattr(module, "require_recorded_pilots", lambda what: None)  # noqa: B010
    try:
        sized = {} if budget is None else {"budget": budget}
        rows: pd.DataFrame = module.generate_property_rows(n_jobs=1, **sized)
    finally:
        for name, original in replaced.items():
            setattr(module, name, original)
        if guard is not None:
            setattr(module, "require_recorded_pilots", guard)  # noqa: B010
    return rows


@functools.lru_cache(maxsize=4)
def subject_rows(subject: str) -> pd.DataFrame:
    """A subject's property rows, read or built once per process while they are recent.

    The cache holds a few subjects, because a worker runs groups of many subjects and the
    largest row files hold over a million rows each.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.

    Returns
    -------
    pandas.DataFrame
        The committed rows, or :func:`synthetic_rows`.
    """
    module, record = subject_of(subject)
    if subject in SYNTHETIC_MODULES:
        with reduced(record):
            return declared_subset(module, synthetic_rows(module))
    path = record.artifact("property-replicates.parquet")
    parts = row_parts(path)
    if len(parts) > 1 and getattr(module, "DIFFERENTIAL_BUDGET", None) is not None:
        # The subset keeps or drops each row alone, so a file in parts is read a part at a
        # time: the declared run of few-cluster-arm-means holds tens of millions of rows.
        kept = [declared_subset(module, read_rows(part)) for part in parts]
        return pd.concat(kept, ignore_index=True)
    return declared_subset(module, read_rows(path))


def kinds(subject: str) -> tuple[str, ...]:
    """Every perturbation a subject runs: :data:`KINDS`, then its extra-column kinds.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.

    Returns
    -------
    tuple of str
        The :func:`~tests.studies.evidence.property_failures.perturbed` kinds.
    """
    return (*KINDS, *property_failures.extra_perturbations(subject_rows(subject)))


@dataclasses.dataclass(frozen=True)
class Judgement:
    """One perturbation of one subject, read by the study and by the rules.

    Parameters
    ----------
    wrong : pandas.DataFrame
        The verdict rows where the rules and the study disagree.
    used : frozenset of tuple
        The ``(property, clause)`` pairs that apply.
    decisive : frozenset of tuple
        The pairs that alone decide a verdict.
    moved : bool
        Whether some verdict is red, so the perturbation reached a threshold.
    implied : frozenset of tuple
        For each ``implied by`` reason of the subject, as ``(property, clause, other)``, the
        rows where the clause applies: ``(property, clause, other, role, cell, problem)``.
        ``problem`` is empty when the row agrees with the reason, ``"refuted"`` when the
        clause fails and the other passes, and ``"other does not apply"`` when only the clause
        applies.  :func:`implied_by` reads it.
    inputs : frozenset of tuple
        For each ``unperturbed input`` reason of the subject, the clause's complete-case
        reading on each row it applies to, as ``(property, clause, cell, slack, passed)``,
        the slack as its ``repr``.  :func:`unperturbed_input` reads it.
    """

    wrong: pd.DataFrame
    used: frozenset[tuple[str, str]]
    decisive: frozenset[tuple[str, str]]
    moved: bool
    implied: frozenset[tuple[str, str, str, str, str, str]] = frozenset()
    inputs: frozenset[tuple[str, str, str, str, bool]] = frozenset()


@functools.cache
def judge(subject: str, kind: str) -> Judgement:
    """Summarize one perturbation with the study's code and read it with the rules.

    Cached per process, so a witness or a binding check that a worker already ran as a
    differential case costs nothing more.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    kind : str
        A :func:`kinds` entry.

    Returns
    -------
    Judgement
        The disagreements and the clause binding.
    """
    module, record = subject_of(subject)
    rows = subject_rows(subject)
    with reduced(record) as cheap:
        moved = property_failures.perturbed(rows, kind, alpha=cheap.margins.alpha)
        summary = module.summarize_properties(moved)
        ctx = property_failures.module_context(cheap, moved, summary, {}, module)
        wrong = property_failures.differential(summary, ctx, module=module)
        used, decisive = property_failures.clause_binding(summary, ctx, module=module)
        implied = _implied_rows(subject, module, summary, ctx)
        inputs = frozenset(
            reading
            for family, clause_name, _ in _reasons_of(subject, "unperturbed input")
            for reading in property_failures.clause_readings(
                module, family, clause_name, summary, ctx
            )
        )
    red = ~(summary["passed"].astype(bool) & summary["property_passed"].astype(bool))
    return Judgement(wrong, frozenset(used), frozenset(decisive), bool(red.any()), implied, inputs)


@functools.cache
def _reasons_of(subject: str, reason: str) -> tuple[tuple[str, str, str], ...]:
    """The ``(property, clause, argument)`` of each reason of one code that a subject states."""
    if not REASONS.exists():
        return ()
    return tuple(
        (family, clause, argument)
        for name, family, clause, why in read_reasons(REASONS).itertuples(index=False, name=None)
        for code, _, argument in [why.partition(": ")]
        if name == subject and code == reason
    )


@functools.cache
def _implied_reasons(subject: str) -> tuple[tuple[str, str, str], ...]:
    """The ``(property, clause, other)`` of each ``implied by`` reason of a subject."""
    if not REASONS.exists():
        return ()
    out = []
    for name, family, clause, why in read_reasons().itertuples(index=False, name=None):
        code, _, argument = why.partition(": ")
        if name == subject and code == "implied by":
            module, _ = subject_of(subject)
            rule = property_failures.rule_for(family, module)
            assert rule is not None, f"{REASONS.name}: {subject} has no rule for {family}"
            rule.clause(clause)
            rule.clause(argument)
            out.append((family, clause, argument))
    return tuple(out)


def _implied_rows(
    subject: str, module: ModuleType, summary: pd.DataFrame, ctx: Any
) -> frozenset[tuple[str, str, str, str, str, str]]:
    """Read each ``implied by`` reason of a subject on one summary (see :class:`Judgement`)."""
    out: set[tuple[str, str, str, str, str, str]] = set()
    for family, clause_name, argument in _implied_reasons(subject):
        rule = property_failures.rule_for(family, module)
        assert rule is not None, (subject, family)
        clause, other = rule.clause(clause_name), rule.clause(argument)
        for _, row in summary.loc[summary["property"] == family].iterrows():
            if not clause.applies(ctx, row):
                continue
            if not other.applies(ctx, row):
                problem = "other does not apply"
            elif not clause.read(ctx, row).passed and other.read(ctx, row).passed:
                problem = "refuted"
            else:
                problem = ""
            key = (family, clause_name, argument, str(row["role"]), str(row["cell"]), problem)
            out.add(key)
    return frozenset(out)


def read_bindings(path: Path = BINDINGS) -> pd.DataFrame:
    """The committed clause-binding witnesses.

    Parameters
    ----------
    path : pathlib.Path
        The table.

    Returns
    -------
    pandas.DataFrame
        One row per subject and ``(property, clause)``, with :data:`BINDING_COLUMNS`.
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return table.loc[:, list(BINDING_COLUMNS)]


def read_reasons(path: Path = REASONS) -> pd.DataFrame:
    """The pairs that their subject cannot decide alone, and why.

    Parameters
    ----------
    path : pathlib.Path
        The table.

    Returns
    -------
    pandas.DataFrame
        One row per subject and ``(property, clause)``, with :data:`REASON_COLUMNS`.
    """
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    return table.loc[:, list(REASON_COLUMNS)]


def _pairs(table: pd.DataFrame, subject: str) -> set[tuple[str, str]]:
    chosen = table.loc[table["subject"] == subject, ["property", "clause"]]
    return set(chosen.itertuples(index=False, name=None))


def fixed_at_size(subject: str, family: str, clause_name: str, argument: str = "") -> list[str]:
    """Check that a proportion clause gives one verdict at every count its rows can reach.

    An S2 or S3 clause reads a Clopper-Pearson interval of ``j`` successes in ``R``
    replicates.  No perturbation changes ``R``.  So when the clause gives the same verdict
    for every ``j`` from 0 to ``R`` on every row it applies to, no perturbation can make it
    decide a verdict, and a rule that dropped it agrees with the study on every input of
    that size.  The root-n control's ``coverage resolves`` is such a clause at ``R`` of 800
    or more: the 99 per cent interval is then narrower than the gap between the coverage
    floor and the nominal level, so it lies clear of one of them at every count.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    family : str
        The property.
    clause_name : str
        The clause, an S2 or S3 proportion clause.
    argument : str
        Unused.

    Returns
    -------
    list of str
        The rows where the verdict changes with the count, as ``cell: R``.  Empty when the
        reason holds.
    """
    return [
        f"{cell}: {size}"
        for _, cell, size, counts in counts_that_move(subject, family, clause_name)
    ]


def counts_that_move(
    subject: str, family: str, clause_name: str
) -> list[tuple[str, str, int, list[int]]]:
    """Each row of a proportion clause whose verdict depends on its success count.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    family : str
        The property.
    clause_name : str
        An S2 or S3 clause.

    Returns
    -------
    list of tuple
        ``(role, cell, R, counts)``, where ``counts`` are the success counts at which the
        clause gives the verdict it does not give on the committed rows.
    """
    module, record = subject_of(subject)
    rows = subject_rows(subject)
    with reduced(record) as cheap:
        summary = module.summarize_properties(rows)
        ctx = property_failures.module_context(cheap, rows, summary, {}, module)
        rule = property_failures.rule_for(family, module)
        assert rule is not None, (subject, family)
        clause = rule.clause(clause_name)
        prefix = {"S2": "coverage", "S3": "rejection"}[clause.statistic]
        level = ctx.margins.confidence_level
        moving: list[tuple[str, str, int, list[int]]] = []
        applying = summary.loc[summary["property"] == family]
        assert not applying.empty, (subject, family)
        for _, row in applying.iterrows():
            if not clause.applies(ctx, row):
                continue
            size = int(row["replicates"])
            committed = clause.read(ctx, row).passed
            counts = []
            for count in range(size + 1):
                interval = property_failures.clopper_pearson(count, size, confidence_level=level)
                moved = row.copy()
                moved[f"{prefix}_ci_lower"] = interval.low
                moved[f"{prefix}_ci_upper"] = interval.high
                if clause.read(ctx, moved).passed != committed:
                    counts.append(count)
            if counts:
                moving.append((str(row["role"]), str(row["cell"]), size, counts))
    return moving


def same_module(subject: str, family: str, clause_name: str, argument: str) -> list[str]:
    """Check that another subject of the same property module binds the pair.

    A clause reads the thresholds of its module and of its study record.  Two subjects that
    run one module with one record share every threshold, and differ only in their rows.  So
    a witness of the other subject binds the thresholds this subject reads.  The committed and
    the synthetic rows of ``longitudinal_sdr_properties`` are such a pair.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    family : str
        The property.
    clause_name : str
        The clause.
    argument : str
        The other subject.

    Returns
    -------
    list of str
        The failed conditions.  Empty when the reason holds.
    """
    problems: list[str] = []
    module, record = subject_of(subject)
    other_module, other_record = subject_of(argument)
    if other_module is not module or other_record is not record:
        problems.append(f"{argument} runs another module or record")
    witnesses = read_bindings()
    named = witnesses.loc[
        (witnesses["subject"] == argument)
        & (witnesses["property"] == family)
        & (witnesses["clause"] == clause_name)
    ]
    if named.empty:
        problems.append(f"{argument} has no witness of the pair")
    for kind in named["perturbation"]:
        if (family, clause_name) not in judge(argument, kind).decisive:
            problems.append(f"{argument} {kind} does not decide the pair")
    return problems


def unmoved(subject: str, family: str, clause_name: str, argument: str) -> list[str]:
    """Check that no kind moves the rows a clause reads, and that a control binds its threshold.

    A count clause can read a cell whose estimates all sit at the truth with no spread, such as
    the pooled G and T draws of ``mtp-density-tails``, none of which warns.  Every kind moves a
    cell toward its truth or by a multiple of its own spread, or copies a positive cell into its
    control, so no kind moves that cell, and its clause never decides a verdict alone.  The
    threshold it reads is then bound by ``argument``, a clause of the same family over the same
    threshold whose witness of this subject decides it.  The check reads every kind of the
    binding search: :func:`kinds`, the targeted grid and the composed kinds.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    family : str
        The property.
    clause_name : str
        The clause.
    argument : str
        The control clause, of the same family, that binds the threshold.

    Returns
    -------
    list of str
        The failed conditions.  Empty when the reason holds.
    """
    problems: list[str] = []
    module, record = subject_of(subject)
    rows = subject_rows(subject)
    with reduced(record) as cheap:
        summary = module.summarize_properties(rows)
        ctx = property_failures.module_context(cheap, rows, summary, {}, module)
        rule = property_failures.rule_for(family, module)
        assert rule is not None, (subject, family)
        clause = rule.clause(clause_name)
        applying = summary.loc[summary["property"] == family]
        cells = sorted(
            str(row["cell"]) for _, row in applying.iterrows() if clause.applies(ctx, row)
        )
        if not cells:
            problems.append(f"{clause_name} applies to no row")
        read = (rows["property"] == family) & rows["cell"].isin(cells)
        committed = rows.loc[read, "estimate"].to_numpy(dtype=float)
        searched = (
            *kinds(subject),
            *property_failures.targeted_perturbations(),
            *property_failures.composed_perturbations(),
        )
        for kind in searched:
            moved = property_failures.perturbed(rows, kind, alpha=cheap.margins.alpha)
            if not np.array_equal(moved.loc[read, "estimate"].to_numpy(dtype=float), committed):
                problems.append(f"{kind} moves {', '.join(cells)}")
    witnesses = read_bindings()
    named = witnesses.loc[
        (witnesses["subject"] == subject)
        & (witnesses["property"] == family)
        & (witnesses["clause"] == argument)
    ]
    if named.empty:
        problems.append(f"{argument} has no witness of {subject}")
    for kind in named["perturbation"]:
        if (family, argument) not in judge(subject, kind).decisive:
            problems.append(f"{kind} does not decide {argument}")
    return problems


#: The mean-error factors that :func:`implied_by` sweeps, from a sign flip to three times.
IMPLIED_SWEEP = tuple(float(value) for value in np.linspace(-3.0, 3.0, 41))


def implied_sweep(subject: str, family: str, clause_name: str, argument: str) -> tuple[str, ...]:
    """The kinds that :func:`implied_by` reads: :data:`KINDS`, then the role sweeps.

    The sweeps move each role where the clause applies on the committed rows: its mean error
    over :data:`IMPLIED_SWEEP` with ``centre/<role>/<c>``, and its spread with
    ``spread_role/<role>/<g>``.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    family : str
        The property.
    clause_name : str
        The clause.
    argument : str
        The other clause, of the same family.

    Returns
    -------
    tuple of str
        The :func:`judge` kinds.
    """
    roles = sorted(
        {
            role
            for name, clause, other, role, _, _ in judge(subject, "none").implied
            if (name, clause, other) == (family, clause_name, argument)
        }
    )
    return (
        *KINDS,
        *(f"centre/{role}/{c:g}" for role in roles for c in IMPLIED_SWEEP),
        *(f"spread_role/{role}/{g:g}" for role in roles for g in property_failures.ROLE_SPREADS),
    )


def implied_by(
    subject: str, family: str, clause_name: str, argument: str, shard: int | None = None
) -> list[str]:
    """Check that another clause of the same rows fails wherever this one fails.

    Two bias clauses of one row can read the same centre against two thresholds, such as a
    discrimination margin and a both-wrong floor, or a margin from the truth and an
    equivalence to an alternative truth.  When the other clause's threshold is the stricter
    one in this module, this clause never fails alone, so no perturbation makes it decide.
    The check reads every :func:`implied_sweep` kind.  A row where this clause fails and the
    other passes refutes the reason.  Each kind is read through :func:`judge`, so the CI job
    spreads the sweep over the subject's worker groups and reuses the judgements that the
    differential already made.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    family : str
        The property.
    clause_name : str
        The clause.
    argument : str
        The other clause, of the same family.
    shard : int or None
        Read only the kinds that :func:`shard_of` gives this shard.  None reads every kind.

    Returns
    -------
    list of str
        The refuting rows, as ``kind cell``.  Empty when the reason holds.
    """
    if (family, clause_name, argument) not in _implied_reasons(subject):
        raise ValueError(
            f"{subject}: ({family}, {clause_name}, implied by {argument}) is not a reason of "
            f"{REASONS.name}; judge() reads only the stated reasons"
        )
    problems: list[str] = []
    for kind in implied_sweep(subject, family, clause_name, argument):
        if shard is not None and shard_of(subject, kind) != shard:
            continue
        for name, clause, other, _, cell, problem in sorted(judge(subject, kind).implied):
            if (name, clause, other) != (family, clause_name, argument) or not problem:
                continue
            if problem == "refuted":
                problems.append(f"{kind} {cell}")
            else:
                problems.append(f"{kind} {cell}: {argument} does not apply")
    return problems


def witness_frames(argument: str) -> list[pd.DataFrame]:
    """The rows an ``unperturbed input`` reason names, from its ``module:function`` argument.

    Parameters
    ----------
    argument : str
        ``package.module:function``; the function takes no argument and returns a sequence of
        replication-row frames of the subject's property module.

    Returns
    -------
    list of pandas.DataFrame
        The frames.
    """
    name, _, function = argument.partition(":")
    if not function:
        raise ValueError(f"{argument!r} is not module:function")
    return list(getattr(importlib.import_module(name), function)())


def unperturbed_input(
    subject: str, family: str, clause_name: str, argument: str, *, shard: int | None = None
) -> list[str]:
    """Check that no kind moves a clause's reading, and that rows built for it bind it.

    A clause can read an input that no kind perturbs, such as a share of rows keyed on a text
    column (the withheld limits of ``learned-rule-ovb-limits``) over a row count that no kind
    changes.  It then never decides a verdict under a perturbation, although its threshold is
    live.  The check reads the clause's complete-case reading on every row it applies to under
    every kind of :func:`kinds`, which must equal the reading on the committed rows.  The
    binding search reads the targeted and composed kinds besides, and writes a witness for a
    pair that any of them decides, which :data:`REASONS` then may not hold.  The threshold is
    bound by ``argument``, a ``module:function`` whose frames make the clause pass on one and
    alone decide a failure on another, with the rule agreeing with the study on each
    (:func:`~tests.studies.evidence.property_failures.decides_both_ways`).

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.
    family : str
        The property.
    clause_name : str
        The clause.
    argument : str
        The ``module:function`` of the frames (:func:`witness_frames`).
    shard : int or None
        Read only the kinds that :func:`shard_of` gives this shard, and the frames on shard 0.
        None reads every kind and the frames.

    Returns
    -------
    list of str
        The failed conditions.  Empty when the reason holds.
    """
    if (family, clause_name, argument) not in _reasons_of(subject, "unperturbed input"):
        raise ValueError(
            f"{subject}: ({family}, {clause_name}, unperturbed input: {argument}) is not a "
            f"reason of {REASONS.name}; judge() reads only the stated reasons"
        )
    problems: list[str] = []

    def readings(kind: str) -> set[tuple[str, str, str, str, bool]]:
        return {item for item in judge(subject, kind).inputs if item[:2] == (family, clause_name)}

    committed = readings("none")
    if not committed:
        problems.append(f"{clause_name} applies to no row")
    for kind in kinds(subject):
        if shard is not None and shard_of(subject, kind) != shard:
            continue
        if readings(kind) != committed:
            problems.append(f"{kind} moves {clause_name}")
    if shard in (None, 0):
        module, record = subject_of(subject)
        with reduced(record) as cheap:
            problems.extend(
                property_failures.decides_both_ways(
                    module, cheap, witness_frames(argument), family, clause_name
                )
            )
    return problems


#: Each reason a pair can carry in :data:`REASONS`, as ``code`` or ``code: argument``, and the
#: function that verifies it.
REASON_CHECKS: dict[str, Callable[..., list[str]]] = {
    "fixed at size": fixed_at_size,
    "same module as": same_module,
    "implied by": implied_by,
    "unmoved and bound by": unmoved,
    "unperturbed input": unperturbed_input,
}

#: The reasons that read every kind of their subject, so they run once per shard of it.
SHARDED_REASONS = frozenset({"implied by", "unperturbed input"})


def candidates_at_no_loss(subject: str) -> tuple[int, int, list[tuple[Any, ...]]]:
    """Read each clause's candidates on the complete case, where no replicate is lost.

    With ``k = 0`` every candidate set holds the complete case alone, so each candidate must
    give the complete-case value and verdict (F18).  A candidate that reads another scale or
    another set of rows than the summary, such as log-scale SEs under a ratio cell, differs
    here.  The check covers every statistic type of every clause a subject uses.

    Parameters
    ----------
    subject : str
        A :data:`SUBJECTS` entry.

    Returns
    -------
    tuple
        The number of candidates read, the number of accountable clause verdicts judged, and
        each candidate that differs as
        ``(property, cell, clause, statistic, label, complete case, candidate)``.  A clause
        built by :func:`property_failures.unaccountable_clause` has no candidate set, so a
        subject whose clauses are all of that kind reads none.
    """
    module, record = subject_of(subject)
    rows = subject_rows(subject).copy()
    # A subject with committed failures stamps its rows with the replicates it lost, and
    # ``Context.k`` reads that stamp.  The candidates then fill the lost replicates, and they
    # bound the complete case without equalling it.  Renumber the surviving replicates and
    # restamp them as the requested set, so that ``k = 0`` holds for every cell.
    cells = rows.groupby(["property", "cell"])["replicate"]
    rows["replicate"] = cells.cumcount()
    rows["requested_replicates"] = cells.transform("size")
    rows["failed_replicates"] = 0
    wrong: list[tuple[Any, ...]] = []
    read = 0
    accountable = 0
    with reduced(record) as cheap:
        summary = module.summarize_properties(rows)
        ctx = property_failures.module_context(cheap, rows, summary, {}, module)
        for family in sorted(set(summary["property"].astype(str))):
            rule = property_failures.rule_for(family, module)
            if rule is None:
                continue
            for cell, judged in property_failures._judged(rule, family, summary, ctx).items():
                selected = (summary["property"] == family) & (summary["cell"] == cell)
                row = summary.loc[selected].iloc[0]
                # A cell stamped with recorded failures fills its lost values, so its candidates
                # are at k > 0 and differ from the complete case by design.  The fast tier
                # recomputes that cell's accounting from the records instead.  Zeroing the stamp
                # reads the candidates of the same cell at k = 0, where each is the complete case.
                row = row.copy()
                row["failed_replicates"] = 0
                for clause, value in judged:
                    accountable += clause.accountable
                    if clause.candidates is None:
                        continue
                    for label, candidate in clause.candidates(ctx, row):
                        read += 1
                        # A cell with no readable draw, such as a refused candidate, has no
                        # slack on either side; the verdicts must still agree.
                        both_nan = math.isnan(candidate.slack) and math.isnan(value.slack)
                        same = candidate.passed == value.passed and (
                            both_nan
                            or math.isclose(
                                candidate.slack, value.slack, rel_tol=1e-9, abs_tol=1e-12
                            )
                        )
                        if not same:
                            name = (family, cell, clause.name, clause.statistic, label)
                            wrong.append((*name, value.slack, candidate.slack))
    return read, accountable, wrong


# ---- the CI job ------------------------------------------------------------------------------


def _param(*values: Any, group: str) -> list[Any]:
    """One case on a worker group, or none when :data:`PART_ENV` gives the group to another run."""
    return [pytest.param(*values, marks=pytest.mark.xdist_group(group))] if part_of(group) else []


def _by_kind(subject: str, *values: Any, kind: str = "none") -> list[Any]:
    """One case of a subject, on the group that judges ``kind``, so that its judgement is reused."""
    return _param(subject, *values, group=group_name(subject, shard_of(subject, kind)))


def _subject_kinds() -> list[Any]:
    return [
        case
        for subject in selected()
        for kind in KINDS
        for case in _by_kind(subject, kind, kind=kind)
    ]


def _subject_shards() -> list[Any]:
    return [
        case
        for subject in selected()
        for shard in range(shards(subject))
        for case in _param(subject, shard, group=group_name(subject, shard))
    ]


def _by_subject() -> list[Any]:
    return [case for subject in selected() for case in _by_kind(subject)]


def test_the_rules_agree_with_the_study_on_each_perturbation(subject: str, kind: str) -> None:
    """F10: a rule missing a conjunct, or reading a moved threshold, disagrees somewhere."""
    judged = judge(subject, kind)
    assert judged.wrong.empty, judged.wrong.to_string()


def test_the_rules_agree_with_the_study_on_each_extra_column(subject: str, shard: int) -> None:
    """L10: a scaling, a shift and a floor of each extra column in each cell, such as a count.

    Each shard judges the extra-column kinds that :func:`shard_of` gives it, so the shards of a
    subject judge every kind once between them.
    """
    extra = property_failures.extra_perturbations(subject_rows(subject))
    wrong = {kind: judge(subject, kind).wrong for kind in extra if shard_of(subject, kind) == shard}
    disagreeing = {kind: frame.to_string() for kind, frame in wrong.items() if not frame.empty}
    assert disagreeing == {}


def test_the_perturbations_reach_a_threshold(subject: str) -> None:
    """A perturbation set that moved no verdict of a subject would test no clause of it."""
    if subject_rows(subject).empty:
        _, record = subject_of(subject)
        published = pd.read_csv(record.artifact("properties.csv"))
        assert published.empty, f"{subject} publishes verdicts without property rows"
        return
    if subject in REPORTING_SUBJECTS:
        return
    # ``se_low`` and ``bias`` move most subjects; a subject whose cells are readings with no
    # standard error, such as a calibration slope, is moved by another kind of the set.
    assert any(judge(subject, kind).moved for kind in KINDS if kind != "none")


def test_each_reporting_subject_is_exempt_and_only_diagnostic() -> None:
    """A :data:`REPORTING_SUBJECTS` entry is a committed subject that gates no verdict.

    Each one must be a subject, sit in ``EXEMPT_STUDIES`` and publish only diagnostic rows, so an
    entry cannot outlive the record it excuses or excuse a study that gates a verdict.
    """
    for subject in REPORTING_SUBJECTS:
        assert subject in SUBJECTS, subject
        assert subject in EXEMPT_STUDIES, subject
        _, record = subject_of(subject)
        published = pd.read_csv(record.artifact("properties.csv"))
        assert not published.empty, subject
        assert (published["role"] == DIAGNOSTIC_ROLE).all(), subject


def test_each_clause_a_subject_uses_has_its_own_binding_witness(subject: str) -> None:
    """Rev 3 section 8, per subject: a witness of the subject, or a verified reason."""
    if subject_rows(subject).empty:
        return
    covered = _pairs(read_bindings(), subject) | _pairs(read_reasons(), subject)
    used = judge(subject, "none").used
    assert sorted(used - covered) == [], "unbound clauses: no witness of this subject"


def test_each_candidate_at_no_loss_reproduces_the_complete_case(subject: str) -> None:
    """F18 for every statistic type: at ``k = 0`` each candidate is the complete case."""
    read, accountable, wrong = candidates_at_no_loss(subject)
    assert wrong == []
    if accountable:
        assert read > 0


def _table(path: Path, columns: tuple[str, ...]) -> list[tuple[str, ...]] | None:
    if not path.exists():
        return None
    table = pd.read_csv(path, dtype=str, keep_default_na=False).loc[:, list(columns)]
    return list(table.itertuples(index=False, name=None))


def _witnesses() -> list[Any]:
    # A witness runs on the group that judges its kind.
    rows = _table(BINDINGS, BINDING_COLUMNS)
    if rows is None:
        return [None]
    # Computing a shard reads the subject's data. In a lean checkout only the selected
    # studies are present, so filtering later in part_of is too late.
    held = set(selected())
    return [
        case for row in rows if row[0] in held for case in _param(row, group=_witness_group(row))
    ]


def _witness_group(row: tuple[str, ...]) -> str:
    return group_name(row[0], shard_of(row[0], row[3]))


def _reasons() -> list[Any]:
    # A reason judges ``none`` on the group that judges ``none``.  An ``implied by`` or an
    # ``unperturbed input`` reason reads more kinds, and each shard of its subject reads the
    # kinds it judges.
    rows = _table(REASONS, REASON_COLUMNS)
    if rows is None:
        return [pytest.param(None, None)]
    cases: list[Any] = []
    held = set(selected())
    for row in rows:
        subject = row[0]
        if subject not in held:
            continue
        if row[3].partition(": ")[0] in SHARDED_REASONS:
            for shard in range(shards(subject)):
                cases.extend(_param(row, shard, group=group_name(subject, shard)))
        else:
            cases.extend(_param(row, None, group=group_name(subject, shard_of(subject, "none"))))
    return cases


def test_each_binding_witness_decides_its_clause(witness: tuple[str, ...] | None) -> None:
    """The witness makes the clause decide a verdict alone, and the study agrees there."""
    assert witness is not None, f"{BINDINGS} does not exist"
    subject, family, clause, kind = witness
    judged = judge(subject, kind)
    assert (family, clause) in judged.decisive
    assert judged.wrong.empty, judged.wrong.to_string()


def test_each_stated_reason_holds(reason: tuple[str, ...] | None, shard: int | None) -> None:
    """A pair without a witness of its subject carries a reason, and the reason is checked.

    An ``implied by`` or ``unperturbed input`` reason runs once per shard of its subject, each
    case reading the kinds of its shard, so that the shards read every kind between them.
    """
    assert reason is not None, f"{REASONS} does not exist"
    subject, family, clause, why = reason
    code, _, argument = why.partition(": ")
    assert (family, clause) not in judge(subject, "none").decisive
    if code == "implied by":
        assert implied_by(subject, family, clause, argument, shard=shard) == []
    elif code == "unperturbed input":
        assert unperturbed_input(subject, family, clause, argument, shard=shard) == []
    else:
        assert REASON_CHECKS[code](subject, family, clause, argument) == []


def _reason_id(value: Any) -> str:
    if isinstance(value, tuple):
        return "/".join(value[:3])
    return f"shard{value}" if isinstance(value, int) else "all"


#: Each parametrized test's argument names, its cases and its ``ids``. The cases are built by
#: :func:`pytest_generate_tests` when pytest collects this file, and not when another module
#: imports it: they read the committed rows of every subject (:func:`kind_count`), which took
#: about 190 MB, and fast-tier tests import this module for its helpers.
CASES: dict[str, tuple[tuple[str, ...], Callable[[], list[Any]], Any]] = {
    "test_the_rules_agree_with_the_study_on_each_perturbation": (
        ("subject", "kind"),
        _subject_kinds,
        None,
    ),
    "test_the_rules_agree_with_the_study_on_each_extra_column": (
        ("subject", "shard"),
        _subject_shards,
        None,
    ),
    "test_the_perturbations_reach_a_threshold": (("subject",), _by_subject, None),
    "test_each_clause_a_subject_uses_has_its_own_binding_witness": (
        ("subject",),
        _by_subject,
        None,
    ),
    "test_each_candidate_at_no_loss_reproduces_the_complete_case": (
        ("subject",),
        _by_subject,
        None,
    ),
    "test_each_binding_witness_decides_its_clause": (
        ("witness",),
        _witnesses,
        lambda witness: "missing" if witness is None else "/".join(witness[:3]),
    ),
    "test_each_stated_reason_holds": (("reason", "shard"), _reasons, _reason_id),
}


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize each test of :data:`CASES` with its cases."""
    case = CASES.get(metafunc.function.__name__)
    if case is not None:
        names, cases, ids = case
        metafunc.parametrize(names if len(names) > 1 else names[0], cases(), ids=ids)


def test_an_unmoved_reason_fails_where_a_kind_moves_the_cell() -> None:
    """Mutation control of :func:`unmoved`: the C draws all warn against a truth of 0.

    Centring the positives on the truth moves that cell, so the reason refuses the C clause,
    whose control binds it as the G and T control binds the G and T clause.
    """
    problems = unmoved(
        "mtp-density-tails",
        "cluster_warning",
        "at least 26 of 30 C draws warn",
        "gap-disabled helper misses the C clause",
    )
    assert any(problem.endswith("moves C__n_20000") for problem in problems), problems


def test_an_unperturbed_reason_fails_where_a_kind_moves_the_clause(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation control of :func:`unperturbed_input`'s committed-rows half (r4 review m2).

    On the synthetic ``longitudinal_sdr_properties`` rows, ``coverage/0.5`` moves the
    coverage clause of ``interval_calibration`` and leaves the bias clause of
    ``root_n_and_efficiency`` where it was. The kinds are cut to that one and the frames'
    check is stubbed, so the case reads only the readings ``judge`` stores.
    """
    subject = "tests.studies.longitudinal_sdr_properties"
    witness = "tests.example:frames"
    moved = ("interval_calibration", "coverage in calibration band")
    kept = ("root_n_and_efficiency", "bias equivalent")
    table = tmp_path / REASONS.name
    pd.DataFrame(
        [[subject, *pair, f"unperturbed input: {witness}"] for pair in (moved, kept)],
        columns=list(REASON_COLUMNS),
    ).to_csv(table, index=False)
    monkeypatch.setattr(sys.modules[__name__], "REASONS", table)
    monkeypatch.setattr(sys.modules[__name__], "kinds", lambda name: ("coverage/0.5",))
    monkeypatch.setattr(sys.modules[__name__], "witness_frames", lambda argument: [])
    monkeypatch.setattr(property_failures, "decides_both_ways", lambda *arguments: [])
    for cached in (judge, _reasons_of, _implied_reasons):
        cached.cache_clear()
    try:
        assert unperturbed_input(subject, *moved, witness) == [f"coverage/0.5 moves {moved[1]}"]
        assert unperturbed_input(subject, *kept, witness) == []
        with pytest.raises(ValueError, match="is not a reason"):
            unperturbed_input(subject, "power", "rejection floor", witness)
    finally:
        for cached in (judge, _reasons_of, _implied_reasons):
            cached.cache_clear()


# ---- the binding search ------------------------------------------------------------------------

#: The statistic types that the targeted kinds move: an SE ratio (S4, S5), a spread ratio (S9)
#: and an RMSE ratio (S13).  A proportion or a bias reads ``covered``, ``rejected`` or the
#: centre, which the two-point kinds keep.
TARGETED_STATISTICS = frozenset({"S4", "S5", "S9", "S13"})


def _targetable(subject: str, pair: tuple[str, str]) -> bool:
    module, _ = subject_of(subject)
    rule = property_failures.rule_for(pair[0], module)
    return rule is not None and rule.clause(pair[1]).statistic in TARGETED_STATISTICS


def _count_kinds(subject: str, pairs: set[tuple[str, str]]) -> list[str]:
    """``coverage_role`` kinds at the counts where a proportion clause changes its verdict.

    A coverage share of the graded grid can miss a narrow window of counts, such as the
    counts at which a root-n control's interval reaches both the floor and nominal.  This
    reads the window off :func:`counts_that_move` and sets the role's coverage inside it.
    """
    module, _ = subject_of(subject)
    out: list[str] = []
    for family, clause_name in sorted(pairs):
        rule = property_failures.rule_for(family, module)
        if rule is None or rule.clause(clause_name).statistic != "S2":
            continue
        for role, _, size, counts in counts_that_move(subject, family, clause_name):
            middle = counts[len(counts) // 2]
            for count in dict.fromkeys((middle, counts[0], counts[-1])):
                out.append(f"coverage_role/{role}/{count / size:.12g}")
    return out


def _search(subject: str, out: Path) -> None:
    started = time.perf_counter()
    found: dict[str, str] = {}
    used: set[tuple[str, str]] = set()
    # A search that stopped part way resumes from its partial file: each kind it judged keeps
    # its result, so a rerun judges only the kinds after it.
    partial = out / f"{subject}.partial.json"
    done: dict[str, Any] = json.loads(partial.read_text()) if partial.exists() else {}

    def run(kind: str) -> None:
        if kind in done:
            pairs, decisive = done[kind]
        else:
            judged = judge(subject, kind)
            if not judged.wrong.empty:
                raise AssertionError(f"{subject} {kind}: {judged.wrong.to_string()}")
            pairs = sorted(judged.used)
            decisive = sorted(judged.decisive)
            done[kind] = [pairs, decisive]
            partial.write_text(json.dumps(done))
        used.update(tuple(pair) for pair in pairs)
        for family, clause in decisive:
            found.setdefault(f"{family}\x1f{clause}", kind)

    for kind in kinds(subject):
        run(kind)
    reasoned = _pairs(read_reasons(), subject) if REASONS.exists() else set()

    def missing() -> set[tuple[str, str]]:
        return {pair for pair in used - reasoned if f"{pair[0]}\x1f{pair[1]}" not in found}

    targeted = 0
    for kind in property_failures.targeted_perturbations():
        if not any(_targetable(subject, pair) for pair in missing()):
            break
        run(kind)
        targeted += 1
    for kind in property_failures.composed_perturbations():
        if not missing():
            break
        run(kind)
        targeted += 1
    for kind in _count_kinds(subject, missing()):
        if not missing():
            break
        run(kind)
        targeted += 1
    elapsed = time.perf_counter() - started
    record = {
        "subject": subject,
        "seconds": elapsed,
        "targeted": targeted,
        "used": sorted(f"{family}\x1f{clause}" for family, clause in used),
        "found": found,
    }
    (out / f"{subject}.json").write_text(json.dumps(record, indent=1))
    partial.unlink(missing_ok=True)
    print(
        f"{subject}: {elapsed:.1f}s, {len(found)} of {len(used)} clauses bound, "
        f"{targeted} targeted kinds",
        flush=True,
    )


def _write(directory: Path, subjects: list[str] | None = None, *, prior: Path = BINDINGS) -> int:
    records = [json.loads(path.read_text()) for path in sorted(directory.glob("*.json"))]
    selected = set(SUBJECTS if subjects is None else subjects)
    if not selected or not selected.issubset(SUBJECTS):
        raise ValueError("Unknown or empty selection")
    records = [r for r in records if r["subject"] in selected]
    missing = sorted(selected - {record["subject"] for record in records})
    if missing:
        print(f"no search result for {missing}", file=sys.stderr)
        return 1
    reasons = read_reasons() if REASONS.exists() else pd.DataFrame(columns=list(REASON_COLUMNS))
    reasoned = {
        (subject, f"{family}\x1f{clause}")
        for subject, family, clause, _ in reasons.itertuples(index=False, name=None)
    }
    rows: list[list[str]] = []
    unbound: list[str] = []
    for record in sorted(records, key=lambda record: record["subject"]):
        subject = record["subject"]
        for pair in record["used"]:
            if pair in record["found"]:
                rows.append([subject, *pair.split("\x1f"), record["found"][pair]])
            elif (subject, pair) not in reasoned:
                unbound.append(f"{subject}: {pair.replace(chr(31), ' | ')}")
    if subjects is not None:
        # Preserve other registered subjects, discarding superseded synthetic entries.
        kept = read_bindings(prior)
        order = {s: i for i, s in enumerate(kept.subject.unique())}
        rows.extend(kept[kept.subject.isin(set(SUBJECTS) - selected)].values.tolist())
        rows.sort(key=lambda row: order.get(row[0], len(order)))
    pd.DataFrame(rows, columns=list(BINDING_COLUMNS)).to_csv(
        BINDINGS, index=False, lineterminator="\n"
    )
    print(f"{len(rows)} witnesses written to {BINDINGS}")
    if unbound:
        print("unbound clauses:", *unbound, sep="\n  ", file=sys.stderr)
        return 1
    return 0


def _print_scope(base: str | None) -> None:
    """Print the CI job's ``subjects=`` and ``parts=``, of the change since ``base`` or of all."""
    if base is None:
        subjects = SUBJECTS
    else:
        listed = subprocess.run(
            ["git", "diff", "--name-only", "--no-renames", base, "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        subjects = changed_subjects(listed.stdout.splitlines(), _changed_rows(base))
    # Every subject is the empty selection, so the variable stays short.
    print(f"subjects={'' if subjects == SUBJECTS else ','.join(subjects)}")
    print(f"parts={json.dumps(list(range(1, part_count(subjects) + 1)))}")


def main(argv: list[str] | None = None) -> int:
    """Print the CI job's scope, search the subjects for clause-binding witnesses, or write the table from a search.

    Parameters
    ----------
    argv : list of str or None
        The command-line arguments.

    Returns
    -------
    int
        Zero when every used clause has a witness.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bindings", type=Path, help="search and write one JSON per subject")
    parser.add_argument("--subjects", nargs="*", default=None, help="the subjects to search")
    parser.add_argument("--write", type=Path, help="write clause-bindings.csv from a search")
    parser.add_argument(
        "--scope", metavar="BASE", help="print the subjects and parts of the change since BASE"
    )
    parser.add_argument("--every", action="store_true", help="print the parts of every subject")
    arguments = parser.parse_args(argv)
    if arguments.write is not None:
        return _write(arguments.write, arguments.subjects)
    if arguments.every or arguments.scope is not None:
        _print_scope(arguments.scope)
        return 0
    if arguments.bindings is None:
        parser.error("give --bindings DIR or --write DIR")
    arguments.bindings.mkdir(parents=True, exist_ok=True)
    for subject in arguments.subjects or SUBJECTS:
        _search(subject, arguments.bindings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
