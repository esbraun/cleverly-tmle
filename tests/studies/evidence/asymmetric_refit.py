"""The refit audit of PR 3: which committed rows take MOVER or the skew-widened t, and by how much.

The screen (:mod:`tests.studies.evidence.asymmetric_audit`) recomputes every committed difference
whose arms its replicate records, and reads every other row under symmetric widenings.  It cannot
tell a continuous estimate from a binary one, and it cannot bound a MOVER difference whose arms
were not recorded, because MOVER narrows one side.  This module refits, under the shipped package,
the keys the committed rows came from, and records how each estimate's interval is formed.  The
screen then reads the records (:func:`tests.studies.evidence.asymmetric_audit.screen_row`).

**Scope refit.**  For every study in :func:`targets` it captures the study's own keys and committed
seeds without fitting, as the band rerun does (:func:`tests.studies.evidence.band_rerun.capture`
for the property phase; ``fit_primary`` swapped for a recorder for the primary loop), and refits
replicate 0 of every property cell and primary scenario.  A recorder inside each worker logs every
:class:`~cleverly.inference.ParameterEstimate` whose interval or test is read, and every call of
:func:`~cleverly.inference.skew_widened_ci` (the working-model and effect-curve paths), with the
interval scale, the degrees of freedom, the acceleration, MOVER's arms and the shipped and normal
limits.  A sensitivity bound forms its limits through
:func:`~cleverly.sensitivity._limits.bound_limits`, which none of those paths sees, so the
recorder also wraps that function where the bounds bind it (:data:`BOUND_MODULES`) and logs each
read about a bound end with its standard error. The omitted-variable bound of a bounded mean reads
:func:`~cleverly.sensitivity._limits.moved_mean_half_width` instead, which it wraps too.  A registered row reads the two-sided interval at
:data:`ROW_ALPHA` about the end, and the per-side ratio of a t quantile, a MOVER multiple or a
logit slope depends on the level, so a read at another level (the one-sided limits of
:func:`~cleverly.sensitivity.omitted_variable_bounds`) is also logged at :data:`ROW_ALPHA`, and
:func:`match` reads a bound row only at its row's alpha.  Each written row is matched to the
logged estimates by its estimate and standard error, and its estimate and standard error are held
to the committed row at :data:`REPLAY_TOLERANCE`
(``replay`` = ``ok``, ``mismatch`` or ``absent``).  A row that matches no logged estimate is
``own``: the study formed that interval itself, so the shipped default does not reach its
committed verdict.  A mismatch is recorded, not a stop: the screen judges each one
(:func:`tests.studies.evidence.asymmetric_audit.replay_shifts`) and applies the R_a bound to the
committed row when the refit sits within a quarter of a sampling deviation of it.  The R_a
refits read the scope records whatever their replay, so a scope run with mismatches resumes at
the R_a stage.

**R_a refits.**  Every group whose replicate-0 estimate takes ``mover`` or ``skew_t``, and that the
screen does not already recompute exactly, is refitted on its first :data:`REFIT_REPLICATES`
replicates.  Each refit gives, per side, the shipped half-width over the normal half-width.  The
screen widens the observed spread of each side's ratio by :data:`INFLATION` (plan 9.8's factor
``c``), takes the :data:`QUANTILE` quantiles, and judges each committed verdict at both ends of
both sides (narrowing and widening), with the study's own rule.

**Settle refits.**  The R_a bound is conservative, so a study it lists ``moved`` has only possibly
moved.  For each such study still unsettled (:func:`settle_targets`), the ``settle`` stage
refits *every* replicate of each group its screen row names in ``bound_flips``
(:func:`settle_groups`), and the screen then judges those groups' committed verdicts on the refitted shipped interval of each
replicate instead of on the bound's corners.  The settle checkpoints sit under their own stage
label and never reuse the R_a refits: a checkpoint does not record the code that wrote it, and
the R_a refits hold 20 replicates of groups whose settle run holds hundreds.

Outputs, one directory per study under :data:`AUDIT_DIR`: ``scope.csv``, ``refits.csv``,
``settle.csv`` and ``capture.json``.  Commands, each resumable from ``--cache`` and skipping a
study whose output exists::

    python -m tests.studies.evidence.asymmetric_refit scope --jobs N --cache DIR [slug ...]
    python -m tests.studies.evidence.asymmetric_refit project [slug ...]
    python -m tests.studies.evidence.asymmetric_refit refits --jobs N --cache DIR [slug ...]
    python -m tests.studies.evidence.asymmetric_refit project --settle [slug ...]
    python -m tests.studies.evidence.asymmetric_refit settle --jobs N --cache DIR [slug ...]

``project`` fits nothing: it prints each study's R_a keys and their CPU-hours projected from the
scope stage's seconds per key; with ``--settle``, each study's settle keys projected from the
refits stage's seconds per key.  A fitting command exits 1 when a study crashed or a key failed;
replay mismatches are counted in ``capture.json`` and judged by the screen.

Every fitting command refuses to start unless each of
:data:`~tests.studies.evidence.band_rerun.THREAD_VARIABLES` is ``1``.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.studies.evidence import band_rerun, replication
from tests.studies.evidence.manifest import read_rows, row_file_exists
from tests.studies.evidence.registry import ROOT, StudyRecord

#: One directory per audited study.
AUDIT_DIR = ROOT / "tests" / "canonical" / "asymmetric-refit"
SCOPE_FILE = "scope.csv"
REFITS_FILE = "refits.csv"
SETTLE_FILE = "settle.csv"
CAPTURE_FILE = "capture.json"
#: The record file each fitting stage writes.
STAGE_FILES = {"scope": SCOPE_FILE, "refits": REFITS_FILE, "settle": SETTLE_FILE}

#: Replicates refitted per remaining group (plan 9.8's ``R_a``).
REFIT_REPLICATES = 20
#: The inflation of each side's observed spread (plan 9.8's ``c``).
INFLATION = 1.5
#: The quantile of each side's ratio that bounds it, on either end.
QUANTILE = 0.99
#: The interval scales PR 3 introduced.
NEW_SCALES = frozenset({"mover", "skew_t"})
#: The replay rule of the refits, as the band rerun's.
REPLAY_TOLERANCE = band_rerun.REPLAY_TOLERANCE
#: The matching tolerance of a row to a logged estimate, relative.
MATCH_TOLERANCE = 1e-10
#: The two-sided alpha of the row interval a sensitivity bound's read is matched to, unless
#: the study's ``margins.alpha`` says otherwise (:func:`logging`).
ROW_ALPHA = 0.05
#: The recorder's version, written into each stage's ``capture.json`` entry.  2: the recorder
#: logs every :func:`~cleverly.sensitivity._limits.bound_limits` read (0ad3cef7).  A stage entry
#: with no version was written by version 1.
RECORDER_VERSION = 2
#: The first recorder version that sees a sensitivity bound's reads; the screen reads the
#: records of a bound-end study only from this version on
#: (:data:`~asymmetric_audit.BOUND_END_STUDIES`).
BOUND_RECORDER = 2
#: The modules whose bounds form their limits through ``bound_limits``, each binding the name
#: at import, so each is wrapped where it reads it.
BOUND_MODULES = ("cleverly.sensitivity.omitted_variable", "cleverly.sensitivity.marginal")
#: The module whose bound of a bounded mean forms its limits through ``moved_mean_half_width``.
MOVED_MODULE = "cleverly.sensitivity.omitted_variable"

RECORD_COLUMNS = (
    "stage",
    "phase",
    "group",
    "replicate",
    "estimate",
    "std_error",
    "committed_estimate",
    "committed_std_error",
    "replay",
    "scale",
    "effective_df",
    "acceleration",
    "alpha",
    "shipped_lower",
    "shipped_upper",
    "normal_lower",
    "normal_upper",
    "minuend",
    "minuend_se",
    "subtrahend",
    "subtrahend_se",
    "correlation",
)

CONTRAST_COLUMNS = (
    *RECORD_COLUMNS,
    "shared_rows",
    "no_gap",
    "curve_se",
    "curve_df",
    "added_variance",
)


# ---------------------------------------------------------------------------- the recorder

_LOG: list[dict[str, Any]] = []
#: The row alpha a bound read is re-read at in this process, set by :func:`logging`.
_ROW = [ROW_ALPHA]
_GUARD = [False]
_INSTALLED = [False]
#: What :func:`install` replaced, as ``(owner, name, original)``, for :func:`uninstall`.
_REPLACED: list[tuple[Any, str, Any]] = []


def _z(alpha: float) -> float:
    from scipy import stats

    return float(stats.norm.ppf(1.0 - alpha / 2.0))


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _estimate_entry(estimate: Any, original: Callable[..., Any]) -> dict[str, Any]:
    """The log entry of one :class:`~cleverly.inference.ParameterEstimate`."""
    psi, alpha = _float(estimate.psi), float(estimate.alpha)
    entry: dict[str, Any] = {
        "psi": psi,
        "std_error": _float(estimate.std_error),
        "scale": estimate.interval_scale,
        "effective_df": _float(estimate.effective_df),
        "acceleration": _float(estimate.acceleration),
        "alpha": alpha,
    }
    try:
        se = float(estimate._plugin_std_error())
        margin = float(estimate._residual_margin(estimate.rule_widened))
        low, high = original(estimate, widen=estimate.rule_widened)
    except Exception:  # an estimate that cannot form an interval still records its scale
        se, margin, low, high = (float("nan"),) * 4
    half = _z(alpha) * se + margin
    entry.update(
        plugin_se=se,
        shipped_lower=_float(low),
        shipped_upper=_float(high),
        normal_lower=psi - half,
        normal_upper=psi + half,
    )
    arms = estimate._difference_arms()
    if arms is not None:
        first, second = (arm._record for arm in arms)
        if first is not None and second is not None:
            entry.update(shared_rows=first.shared(second), no_gap=first.identical(second))
        entry.update(
            curve_se=np.sqrt(estimate._default_variance()),
            curve_df=_float(estimate.small_sample_df),
            added_variance=estimate._added,
        )
    if arms is not None:
        from cleverly.inference import implied_correlation

        minuend, subtrahend = arms
        entry.update(
            minuend=_float(minuend.psi),
            minuend_se=float(minuend._plugin_std_error()),
            subtrahend=_float(subtrahend.psi),
            subtrahend_se=float(subtrahend._plugin_std_error()),
            correlation=implied_correlation(
                estimate._default_variance(),
                estimate._arm_variance(minuend),
                estimate._arm_variance(subtrahend),
            ),
        )
    return entry


def _read_alpha(read: Any) -> float:
    """The two-sided alpha of an :class:`~cleverly.inference.IntervalReference`."""
    level = float(read.level)
    return 1.0 - level if read.sided == "two" else 2.0 * (1.0 - level)


def _bound_entry(read: Any) -> dict[str, Any]:
    """The log entry of one read of a bound end (:func:`~cleverly.inference.interval_reference`):
    its point, its standard error and its shipped and normal limits at the read's alpha."""
    psi, se, alpha = float(read.psi), float(read.std_error), _read_alpha(read)
    half = _z(alpha) * se + float(read.margin)
    return {
        "source": "bound",
        "psi": psi,
        "std_error": se,
        "plugin_se": se,
        "scale": str(read.interval_scale),
        "effective_df": _float(read.df),
        "acceleration": _float(read.acceleration),
        "alpha": alpha,
        "shipped_lower": float(read.lower),
        "shipped_upper": float(read.upper),
        "normal_lower": psi - half,
        "normal_upper": psi + half,
    }


def _moved_entry(
    half_width: Any, reader: Any, estimate: Any, alpha: float, options: Any
) -> dict[str, Any]:
    """The log entry of the limits about a moved bounded mean at two-sided ``alpha``.

    :func:`~cleverly.sensitivity._limits.moved_mean_half_width` returns a distance, so the end is
    rebuilt as the estimate moved by the bias term. That is the package's end on one split,
    which every bound-end study fits. ``reader`` is the unwrapped
    :func:`~cleverly.sensitivity._limits.bound_limits`, which gives the reference's df.
    """
    psi = float(estimate.psi) + float(options["end"]) * float(options["bias"])
    se = float(options["end_std_error"])
    shared = {**options, "level": 1.0 - alpha / 2.0}
    below = float(half_width(estimate, **{**shared, "side": -1.0}))
    above = float(half_width(estimate, **{**shared, "side": 1.0}))
    half = _z(alpha) * se + float(options.get("margin", 0.0))
    own = reader(estimate, level=shared["level"], sided="one", std_error=options["std_error"])
    return {
        "source": "bound",
        "psi": psi,
        "std_error": se,
        "plugin_se": se,
        "scale": str(estimate.interval_scale),
        "effective_df": _float(own.df),
        "acceleration": _float(None),
        "alpha": alpha,
        "shipped_lower": psi - below,
        "shipped_upper": psi + above,
        "normal_lower": psi - half,
        "normal_upper": psi + half,
    }


def install() -> None:
    """Log every interval or test the package forms, in this process (idempotent)."""
    if _INSTALLED[0]:
        return
    from cleverly.inference import delta
    from cleverly.inference.influence import ParameterEstimate

    interval = ParameterEstimate._wald_interval
    test = ParameterEstimate._plugin_wald_test
    skew = delta.skew_widened_ci

    def log_estimate(estimate: Any) -> None:
        if _GUARD[0]:
            return
        _GUARD[0] = True
        try:
            _LOG.append(_estimate_entry(estimate, interval))
        except Exception:  # the recorder never changes a fit
            pass
        finally:
            _GUARD[0] = False

    def logged_interval(self: Any, *, widen: bool) -> tuple[float, float]:
        log_estimate(self)
        return interval(self, widen=widen)

    def logged_test(self: Any, null: float | None) -> Any:
        log_estimate(self)
        return test(self, null)

    def logged_skew(psi: float, se: float, alpha: float, **options: Any) -> tuple[float, float]:
        low, high = skew(psi, se, alpha, **options)
        if not _GUARD[0]:
            half = _z(alpha) * float(se) + float(options.get("margin", 0.0))
            _LOG.append(
                {
                    "psi": float(psi),
                    "std_error": float(se),
                    "plugin_se": float(se),
                    "scale": "skew_t",
                    "effective_df": _float(options.get("df")),
                    "acceleration": _float(options.get("acceleration")),
                    "alpha": float(alpha),
                    "shipped_lower": float(low),
                    "shipped_upper": float(high),
                    "normal_lower": float(psi) - half,
                    "normal_upper": float(psi) + half,
                }
            )
        return low, high

    from cleverly.sensitivity import _limits

    bound = _limits.bound_limits

    def logged_bound(estimate: Any, **options: Any) -> Any:
        read = bound(estimate, **options)
        # A ratio's spread is not on the row's scale, so its rows read ``own``.  That is harmless
        # only while ``log`` is not one of NEW_SCALES.
        if _GUARD[0] or estimate.scale == "ratio":
            return read
        _GUARD[0] = True
        try:
            _LOG.append(_bound_entry(read))
            if abs(_read_alpha(read) - _ROW[0]) > 1e-12:
                again = bound(estimate, **{**options, "sided": "two", "level": 1.0 - _ROW[0]})
                _LOG.append(_bound_entry(again))
        except Exception:  # the recorder never changes a fit
            pass
        finally:
            _GUARD[0] = False
        return read

    moved = _limits.moved_mean_half_width

    def logged_moved(estimate: Any, **options: Any) -> float:
        half_width = moved(estimate, **options)
        if _GUARD[0]:
            return half_width
        _GUARD[0] = True
        try:
            read = 2.0 * (1.0 - float(options["level"]))
            _LOG.append(_moved_entry(moved, bound, estimate, read, options))
            if abs(read - _ROW[0]) > 1e-12:
                _LOG.append(_moved_entry(moved, bound, estimate, _ROW[0], options))
        except Exception:  # the recorder never changes a fit
            pass
        finally:
            _GUARD[0] = False
        return half_width

    replacements: list[tuple[Any, str, Any]] = [
        (importlib.import_module(name), "bound_limits", logged_bound) for name in BOUND_MODULES
    ]
    replacements.append(
        (importlib.import_module(MOVED_MODULE), "moved_mean_half_width", logged_moved)
    )
    replacements += [
        (ParameterEstimate, "_wald_interval", logged_interval),
        (ParameterEstimate, "_plugin_wald_test", logged_test),
        (delta, "skew_widened_ci", logged_skew),
    ]
    for owner, attribute, logged in replacements:
        _REPLACED.append((owner, attribute, owner.__dict__[attribute]))
        setattr(owner, attribute, logged)
    _INSTALLED[0] = True


def uninstall() -> None:
    """Restore what :func:`install` replaced, so a test process leaves the package as it was."""
    while _REPLACED:
        owner, attribute, original = _REPLACED.pop()
        setattr(owner, attribute, original)
    _INSTALLED[0] = False


@contextlib.contextmanager
def logging(alpha: float = ROW_ALPHA) -> Iterator[list[dict[str, Any]]]:
    """The entries logged inside the block (the recorder installed first), each bound read
    also re-read at the row ``alpha``."""
    install()
    start = len(_LOG)
    held: list[dict[str, Any]] = []
    before, _ROW[0] = _ROW[0], float(alpha)
    try:
        yield held
    finally:
        _ROW[0] = before
        held.extend(_LOG[start:])
        del _LOG[start:]


@dataclass(frozen=True)
class Logged:
    """A study worker whose value is its rows and the log of the intervals it read.

    Parameters
    ----------
    fit_one : Callable
        The study's ``fit_one(key, drawn)``.
    rows_at : int or None
        The position of the rows in the worker's value, as the study declares it.
    alpha : float, default=ROW_ALPHA
        The study's row alpha, at which each bound read is also re-read.
    """

    fit_one: Callable[[Any, Any], Any]
    rows_at: int | None
    alpha: float = ROW_ALPHA

    def __call__(self, key: Any, drawn: Any) -> dict[str, Any]:
        with logging(self.alpha) as log:
            try:
                value = self.fit_one(key, drawn)
            except Exception as error:  # every failure is reported, none stops the audit
                return {"rows": [], "log": [], "error": f"{type(error).__name__}: {error}",
                        "trace": traceback.format_exc(limit=8)}  # fmt: skip
        try:
            rows = band_rerun.rows_of(value, self.rows_at)
        except Exception as error:
            return {"rows": [], "log": list(log), "error": f"rows: {error}", "trace": ""}
        return {"rows": rows, "log": list(log), "error": None, "trace": ""}


# ---------------------------------------------------------------------------- capture


@dataclass
class Job:
    """One fitting call: its keys, the positions selected, and how to fit them."""

    phase: str
    label: str
    keys: list[Any]
    selected: list[int]
    fit_one: Callable[[Any, Any], Any]
    rows_at: int | None
    cell_of: Callable[[Any], str]
    replicate_of: Callable[[Any], int]
    draw: Callable[[Any], Any] | None
    seed_of: Callable[[Any], int | None] | None
    names_of: Callable[[Any], set[str]]


class _Captured(Exception):
    """Stops a study's primary loop once its ``fit_primary`` call is recorded."""


def _first(key: Sequence[Any]) -> str:
    return str(key[0])


def _second(key: Sequence[Any]) -> int:
    return int(key[1])


def owned_scenarios(
    scenarios: Mapping[str, tuple[str, ...]], owner: Callable[[str], str] | None
) -> dict[str, tuple[str, ...]]:
    """Each fitted scenario to the scenarios its key writes: itself, and every declared scenario
    whose ``owner`` (the study module's ``owner(scenario)``, when it defines one) names it."""
    out: dict[str, list[str]] = {}
    for scenario in scenarios:
        fitted = scenario if owner is None else str(owner(scenario))
        out.setdefault(fitted, []).append(scenario)
    return {fitted: tuple(written) for fitted, written in out.items()}


@dataclass(frozen=True)
class _ScenarioGroups:
    """The ``scenario/estimand`` groups a primary key writes: each estimand of each scenario
    its fit writes.

    Parameters
    ----------
    cell_of : Callable
        The key's cell.
    scenarios : Mapping
        Each declared scenario's estimands.
    owners : Mapping or None, default=None
        Each fitted scenario to the scenarios its key writes (:func:`owned_scenarios`);
        ``None`` when each key writes its own scenario only.
    """

    cell_of: Callable[[Any], str]
    scenarios: Mapping[str, tuple[str, ...]]
    owners: Mapping[str, tuple[str, ...]] | None = None

    def __call__(self, key: Any) -> set[str]:
        # A key that fits several scenarios on one draw names its cell ``a;b``
        # (``canonical_cde_tmle``, ``canonical_point_survival``): it writes each one's groups.
        # A key can also write a reported scenario of another name (``mtp-policy-variance``
        # publishes ``<twin>_policy`` from the twin's fit), which the study's ``owner`` names.
        return {
            f"{written}/{estimand}"
            for scenario in str(self.cell_of(key)).split(";")
            for written in (
                (scenario,) if self.owners is None else self.owners.get(scenario, (scenario,))
            )
            for estimand in self.scenarios.get(written, ())
        }


def capture_primary(record: StudyRecord) -> list[Job]:
    """The study's ``fit_primary`` call, recorded without a fit; empty when it makes none."""
    module = record.runner()
    jobs: list[Job] = []
    scenarios = {str(s): tuple(e) for s, e in record.scenarios.items()}
    owner = getattr(module, "owner", None)
    owners = owned_scenarios(scenarios, owner) if callable(owner) else None

    def recorder(keys: Sequence[Any], fit_one: Any, **options: Any) -> Any:
        cell_of = options.get("cell_of") or _first
        jobs.append(
            Job(
                "primary",
                "primary",
                list(keys),
                [],
                fit_one,
                options.get("rows_at", 2),
                cell_of,
                options.get("replicate_of") or _second,
                options.get("draw"),
                options.get("seed_of"),
                _ScenarioGroups(cell_of, scenarios, owners),
            )
        )
        raise _Captured

    replicates = getattr(module, "PRIMARY_REPLICATES", record.replicates)
    n = getattr(module, "PRIMARY_N", record.n)
    with (
        band_rerun.swapped("fit_primary", replication.fit_primary, recorder),
        contextlib.suppress(_Captured),
    ):
        module.draw_and_fit(replicates=replicates, n=n, n_jobs=1)
    return jobs


def capture_properties(record: StudyRecord) -> list[Job]:
    """Every ``fit_properties`` call of the study's property phase, without a fit."""
    path = record.artifacts / "property-replicates.parquet"
    if not row_file_exists(path):
        return []
    rows = read_rows(path)
    index = band_rerun.committed_index(rows)
    cells = {f"{p}/{c}" for p, c in zip(rows["property"], rows["cell"], strict=True)}
    jobs = []
    for call in band_rerun.capture(record, cells, index):
        jobs.append(
            Job(
                "property",
                call.label,
                call.keys,
                [],
                call.options["fit_one"],
                call.options.get("rows_at"),
                call.options["cell_of"],
                call.replicate_of,
                call.options.get("draw"),
                call.options.get("seed_of"),
                call.written,
            )
        )
    return jobs


def select(
    job: Job,
    *,
    replicates: int | None,
    names: set[str] | None = None,
    selected: Mapping[str, set[int]] | None = None,
) -> list[int]:
    """The positions of the keys that hold the first ``replicates`` replicates of each named
    group (every group the job writes when ``names`` is ``None``; every replicate when
    ``replicates`` is ``None``)."""
    by_name: dict[str, list[tuple[int, int]]] = {}
    for position, key in enumerate(job.keys):
        replicate = int(job.replicate_of(key))
        for name in job.names_of(key):
            if selected is not None and replicate not in selected.get(name, set()):
                continue
            if names is None or name in names:
                by_name.setdefault(name, []).append((replicate, position))
    chosen: set[int] = set()
    for items in by_name.values():
        if selected is not None or replicates is None:
            chosen.update(position for _, position in items)
            continue
        first = set(sorted({replicate for replicate, _ in items})[:replicates])
        chosen.update(position for replicate, position in items if replicate in first)
    return sorted(chosen)


# ---------------------------------------------------------------------------- matching


def _close(a: float, b: float, tolerance: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tolerance * max(1.0, abs(b))


def match(
    row: Mapping[str, Any], log: Sequence[Mapping[str, Any]], *, alpha: float = ROW_ALPHA
) -> dict[str, Any]:
    """The logged estimate a written row reports, by its estimate and standard error.

    Returns the entry, with ``scale`` the sorted ``+``-joined scales when several entries of
    different scales match, ``own`` when none does, and ``failed`` for a row with no estimate.
    A read of a sensitivity bound end counts only at the row's ``alpha``: the recorder logs
    each such read at :data:`ROW_ALPHA` too, and a row at another alpha raises, since its
    ratios were never read.  Every other entry matches as before.
    """
    estimate, se = _float(row.get("estimate")), _float(row.get("std_error"))
    if not (math.isfinite(estimate) and math.isfinite(se)):
        return {"scale": "failed"}
    hits = [
        entry
        for entry in log
        if _close(estimate, entry["psi"], MATCH_TOLERANCE)
        and (
            _close(se, entry["std_error"], MATCH_TOLERANCE)
            or _close(se, entry.get("plugin_se", float("nan")), MATCH_TOLERANCE)
        )
    ]
    bound = [entry for entry in hits if entry.get("source") == "bound"]
    if bound:
        at = [entry for entry in bound if abs(float(entry["alpha"]) - alpha) <= 1e-12]
        if not at:
            raise ValueError(
                f"a bound row at alpha {alpha} matches reads at "
                f"{sorted({float(entry['alpha']) for entry in bound})} only"
            )
        hits = [entry for entry in hits if entry.get("source") != "bound"] + at
    if not hits:
        return {"scale": "own"}
    scales = sorted({str(entry["scale"]) for entry in hits})
    chosen = next((entry for entry in hits if entry["scale"] in NEW_SCALES), hits[0])
    return {**chosen, "scale": "+".join(scales)}


def _group(phase: str, row: Mapping[str, Any]) -> str:
    if phase == "property":
        return f"{row['property']}/{row['cell']}"
    return f"{row['scenario']}/{row['estimand']}"


def committed_rows(record: StudyRecord) -> dict[tuple[str, str, int], tuple[float, float]]:
    """``(phase, group, replicate)`` to the committed ``(estimate, std_error)``."""
    out: dict[tuple[str, str, int], tuple[float, float]] = {}
    path = record.artifacts / "replicates.parquet"
    if row_file_exists(path):
        rows = read_rows(path)
        rows = rows.loc[rows["implementation"] == record.implementation]
        for row in rows.itertuples():
            out[("primary", f"{row.scenario}/{row.estimand}", int(row.replicate))] = (
                float(row.estimate),
                float(row.std_error),
            )
    path = record.artifacts / "property-replicates.parquet"
    if row_file_exists(path):
        rows = read_rows(path)
        rows = rows.loc[rows["role"] == "positive"]
        for row in rows.itertuples():
            out[("property", f"{row.property}/{row.cell}", int(row.replicate))] = (
                float(row.estimate),
                float(row.std_error),
            )
    return out


def records(
    stage: str,
    job: Job,
    values: Sequence[Mapping[str, Any]],
    committed: Mapping[tuple[str, str, int], tuple[float, float]],
    *,
    alpha: float = ROW_ALPHA,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The audit records of one job's fitted keys, and the messages of its failed keys.

    ``alpha`` is the study's row alpha (``margins.alpha``), at which a bound row is matched.
    """
    out: list[dict[str, Any]] = []
    errors: list[str] = []
    for value in values:
        if value.get("error"):
            errors.append(f"{job.phase}/{job.label}: {value['error']}\n{value.get('trace', '')}")
            continue
        for row in value["rows"]:
            if job.phase == "property" and row.get("role", "positive") != "positive":
                continue
            group = _group(job.phase, row)
            replicate = int(row["replicate"])
            entry = match(row, value["log"], alpha=alpha)
            estimate, se = _float(row.get("estimate")), _float(row.get("std_error"))
            before = committed.get((job.phase, group, replicate))
            if before is None:
                replay = "absent"
            else:
                same = _close(estimate, before[0], REPLAY_TOLERANCE) and _close(
                    se, before[1], REPLAY_TOLERANCE
                )
                replay = "ok" if same else "mismatch"
            out.append(
                {
                    "stage": stage,
                    "phase": job.phase,
                    "group": group,
                    "replicate": replicate,
                    "estimate": estimate,
                    "std_error": se,
                    "committed_estimate": np.nan if before is None else before[0],
                    "committed_std_error": np.nan if before is None else before[1],
                    "replay": replay,
                    **{
                        name: entry.get(name, np.nan)
                        for name in CONTRAST_COLUMNS[9:]
                        if name != "scale"
                    },
                    "scale": entry["scale"],
                }
            )
    return out, errors


# ---------------------------------------------------------------------------- driver


def targets() -> list[str]:
    """The studies the audit refits: every screen row the shipped intervals may move and the
    screen cannot recompute (``widening_flips`` or ``unpaired`` not empty)."""
    from tests.studies.evidence import asymmetric_audit

    screen = asymmetric_audit.read_screen()
    chosen = screen.loc[
        (screen["disposition"] != "current")
        & ((screen["widening_flips"] != "") | (screen["unpaired"] != ""))
    ]
    return sorted(chosen["study"])


def stale_stages(slug_or_dir: str | Path, version: int) -> list[str]:
    """The stages whose committed records a recorder older than ``version`` wrote: each stage
    with a record file whose ``capture.json`` entry records an older version, or none."""
    directory = AUDIT_DIR / slug_or_dir if isinstance(slug_or_dir, str) else slug_or_dir
    path = directory / CAPTURE_FILE
    captured = json.loads(path.read_text()) if path.exists() else {}
    return [
        stage
        for stage, name in STAGE_FILES.items()
        if record_path(directory, name) is not None
        and int(captured.get(stage, {}).get("recorder", 1)) < version
    ]


def settle_groups(
    slug: str, screen: pd.DataFrame | None = None, *, remaining: set[str] | None = None
) -> set[str]:
    """The groups the settle stage refits: each group the study's screen row names in
    ``bound_flips``, with its ``@corner`` (or ``@unbounded``, ``@settled``) stripped, and every
    remaining group of each flagged property family.

    A property verdict can move because another cell of its family moves (the study's own
    rule compares cells), so settling the flagged cell alone could leave the cell that moves it
    on its bound.  ``remaining`` defaults to :func:`remaining_groups`.
    """
    from tests.studies.evidence import asymmetric_audit

    screen = asymmetric_audit.read_screen() if screen is None else screen
    row = screen.loc[screen["study"] == slug]
    if row.empty:
        return set()
    flips = str(row.iloc[0]["bound_flips"])
    flagged = {flip.rsplit("@", 1)[0] for flip in flips.split(";") if flip}
    if not flagged:
        return flagged
    cells = _property_cells(slug)
    families = {name.split("/", 1)[0] for name in flagged if name in cells}
    if not families:
        return flagged
    remaining = remaining_groups(slug) if remaining is None else remaining
    return flagged | {
        name for name in remaining if name in cells and name.split("/", 1)[0] in families
    }


def _property_cells(slug: str) -> set[str]:
    """The study's committed positive property cells, ``property/cell``."""
    path = band_rerun.record_for(slug).artifacts / "property-replicates.parquet"
    if not row_file_exists(path):
        return set()
    rows = read_rows(path)
    rows = rows.loc[rows["role"] == "positive"]
    return {f"{p}/{c}" for p, c in zip(rows["property"], rows["cell"], strict=True)}


def settle_targets(screen: pd.DataFrame | None = None) -> list[str]:
    """The studies that still need settling: every screen row ``moved`` with a ``bound_flips``
    entry, less a study a full refit already moved (a ``@settled`` flip) and a study approved
    for regeneration (:data:`~asymmetric_audit.REGENERATE`)."""
    from tests.studies.evidence import asymmetric_audit

    screen = asymmetric_audit.read_screen() if screen is None else screen
    chosen = screen.loc[(screen["disposition"] == "moved") & (screen["bound_flips"] != "")]
    return sorted(
        str(row.study)
        for row in chosen.itertuples()
        if row.study not in asymmetric_audit.REGENERATE
        and not any(flip.endswith("@settled") for flip in str(row.bound_flips).split(";"))
    )


def stage_selection(
    slug: str, stage: str, *, output: Path = AUDIT_DIR
) -> tuple[set[str] | None, int | None]:
    """``(names, replicates)``: the groups a stage refits (``None`` for every group) and the
    replicates of each (``None`` for every replicate)."""
    if stage == "scope":
        return None, 1
    if stage == "refits":
        return remaining_groups(slug, read_records(output / slug, SCOPE_FILE)), REFIT_REPLICATES
    if stage == "settle":
        return settle_groups(slug), None
    raise ValueError(f"no fitting stage {stage!r}")


def _fit(record: StudyRecord, job: Job, *, jobs: int, cache: Path | None, stage: str) -> list[Any]:
    outcomes = replication.fit_replicates(
        [job.keys[i] for i in job.selected],
        Logged(job.fit_one, job.rows_at, record.margins.alpha),
        n_jobs=jobs,
        label=f"{stage}-{job.phase}-{job.label}",
        implementation=record.implementation,
        cell_of=job.cell_of,
        replicate_of=job.replicate_of,
        draw=job.draw,
        seed_of=job.seed_of,
        checkpoint=None if cache is None else cache / record.slug / stage,
    )
    return [value for value in outcomes.fitted if value is not None]


#: A record file larger than this is committed gzip-compressed as ``<name>.gz`` (GitHub
#: refuses files over 100 MB; one settle file of 240,000 keys is about 150 MB as text).
COMPRESS_BYTES = 50_000_000


def record_path(directory: Path, name: str) -> Path | None:
    """The record file ``name`` in ``directory``, plain or as ``<name>.gz``, or ``None``."""
    for path in (directory / name, directory / f"{name}.gz"):
        if path.exists():
            return path
    return None


def _write(frame: pd.DataFrame, path: Path) -> None:
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, lineterminator="\n", float_format="%.17g")
    packed = path.with_name(f"{path.name}.gz")
    packed.unlink(missing_ok=True)
    if temporary.stat().st_size <= COMPRESS_BYTES:
        temporary.replace(path)
        return
    # mtime=0 keeps the compressed bytes a function of the text alone.
    with temporary.open("rb") as source, gzip.GzipFile(packed, "wb", mtime=0) as target:
        target.write(source.read())
    temporary.unlink()
    path.unlink(missing_ok=True)


def read_records(slug_or_dir: str | Path, name: str) -> pd.DataFrame | None:
    """A study's committed scope or refit records, plain or gzip-compressed, or ``None``."""
    directory = AUDIT_DIR / slug_or_dir if isinstance(slug_or_dir, str) else slug_or_dir
    path = record_path(directory, name)
    if path is None:
        return None
    return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"scale": str})


def remaining_groups(slug: str, scope: pd.DataFrame | None = None) -> set[str]:
    """The groups the R_a refits read: each group whose scope record takes a new scale, less
    the differences the screen recomputes exactly."""
    from tests.studies.evidence import asymmetric_audit

    scope = read_records(slug, SCOPE_FILE) if scope is None else scope
    if scope is None:
        return set()
    taking = {
        str(group)
        for group, scale in zip(scope["group"], scope["scale"], strict=True)
        if set(str(scale).split("+")) & NEW_SCALES
    }
    return taking - asymmetric_audit.exact_groups(slug)


def run_study(
    slug: str,
    *,
    stage: str,
    jobs: int,
    cache: Path | None,
    output: Path = AUDIT_DIR,
    selected: Mapping[str, set[int]] | None = None,
) -> dict[str, Any]:
    """Refit one study's scope (``stage="scope"``), remaining groups (``"refits"``) or flagged
    groups on every replicate (``"settle"``)."""
    band_rerun.require_threads()
    record = band_rerun.record_for(slug)
    started = time.perf_counter()
    property_jobs = capture_properties(record)
    primary_jobs = capture_primary(record)
    captured = time.perf_counter() - started
    if selected is None:
        names, replicates = stage_selection(slug, stage, output=output)
    else:
        names, replicates = set(selected), None
    committed = committed_rows(record)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    fitted = 0
    for job in [*property_jobs, *primary_jobs]:
        job.selected = select(job, replicates=replicates, names=names, selected=selected)
        if not job.selected:
            continue
        values = _fit(record, job, jobs=jobs, cache=cache, stage=stage)
        fitted += len(job.selected)
        out, failed = records(stage, job, values, committed, alpha=record.margins.alpha)
        rows.extend(
            row
            for row in out
            if selected is None or row["replicate"] in selected.get(row["group"], set())
        )
        errors.extend(failed)
    columns = RECORD_COLUMNS if selected is None else CONTRAST_COLUMNS
    frame = pd.DataFrame(rows, columns=list(columns))
    frame = frame.sort_values(["phase", "group", "replicate"], kind="stable")
    name = STAGE_FILES[stage] if selected is None else "contrast.csv"
    summary: dict[str, Any] = {
        "study": slug,
        "stage": stage,
        "property_calls": [job.label for job in property_jobs],
        "primary_captured": bool(primary_jobs),
        "keys_fitted": fitted,
        "rows": len(frame),
        "replay_mismatch": int((frame["replay"] == "mismatch").sum()),
        "replay_absent": int((frame["replay"] == "absent").sum()),
        "failed_keys": len(errors),
        "jobs": jobs,
        "seconds_capture": round(captured, 2),
        "seconds_fit": round(time.perf_counter() - started - captured, 2),
        "recorder": RECORDER_VERSION,
    }
    if errors:
        (output / slug).mkdir(parents=True, exist_ok=True)
        (output / slug / f"{stage}-errors.txt").write_text("\n".join(errors), encoding="utf-8")
    if stage == "refits" and not names:
        summary["rows"] = 0
    if stage == "settle":
        summary["groups"] = sorted(names or ())
    if names:
        written: set[str] = set()
        for job in [*property_jobs, *primary_jobs]:
            for key in job.keys:
                written |= job.names_of(key)
        unselected = sorted(names - written)
        if unselected:  # a group no captured key writes: the screen will read it as missing
            summary["unselected_groups"] = unselected
            print(f"{slug}: no captured key writes {unselected}", flush=True)
    _write(frame, output / slug / name)
    capture_path = output / slug / CAPTURE_FILE
    previous = json.loads(capture_path.read_text()) if capture_path.exists() else {}
    previous[stage] = summary
    capture_path.write_text(json.dumps(previous, indent=2, sort_keys=True) + "\n")
    return summary


def project(slug: str, *, output: Path = AUDIT_DIR, stage: str = "refits") -> dict[str, Any]:
    """The keys one fitting stage refits for one study and their projected CPU seconds;
    nothing is fitted.

    The R_a keys (``stage="refits"``) are projected from the scope stage's seconds per key, and
    the settle keys (``"settle"``) from the refits stage's, which fitted the same groups.
    """
    record = band_rerun.record_for(slug)
    captured = json.loads((output / slug / CAPTURE_FILE).read_text())
    timed = captured["scope"]
    if stage == "settle" and captured.get("refits", {}).get("keys_fitted"):
        timed = captured["refits"]
    names, replicates = stage_selection(slug, stage, output=output)
    keys = 0
    if names:
        for job in [*capture_properties(record), *capture_primary(record)]:
            keys += len(select(job, replicates=replicates, names=names))
    per_key = timed["seconds_fit"] * timed["jobs"] / max(1, timed["keys_fitted"])
    return {
        "study": slug,
        "stage": stage,
        "remaining_groups": len(names or ()),
        "refit_keys": keys,
        "cpu_seconds_per_key": round(per_key, 2),
        "projected_cpu_hours": round(keys * per_key / 3600.0, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run a stage over the chosen studies, skipping studies whose output exists."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("scope", "refits", "settle", "project", "targets"))
    parser.add_argument("studies", nargs="*")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=AUDIT_DIR)
    parser.add_argument("--force", action="store_true", help="refit a study whose output exists")
    parser.add_argument(
        "--settle", action="store_true", help="with project or targets: the settle stage's"
    )
    arguments = parser.parse_args(argv)
    settling = arguments.stage == "settle" or arguments.settle
    chosen = arguments.studies or (settle_targets() if settling else targets())
    if arguments.stage == "targets":
        print("\n".join(chosen))
        return 0
    if arguments.stage == "project":
        stage = "settle" if settling else "refits"
        rows = [project(slug, output=arguments.output, stage=stage) for slug in chosen]
        for row in rows:
            print(json.dumps(row, sort_keys=True), flush=True)
        total = sum(row["projected_cpu_hours"] for row in rows)
        label = "settle" if settling else "R_a"
        print(f"projected {label} CPU-hours: {total:.2f}", flush=True)
        return 0
    name = STAGE_FILES[arguments.stage]
    status = 0
    for slug in chosen:
        if record_path(arguments.output / slug, name) is not None and not arguments.force:
            print(f"{slug}: {name} exists, skipped", flush=True)
            continue
        if arguments.stage == "settle" and not settle_groups(slug):
            print(f"{slug}: the screen flags no group to settle, skipped", flush=True)
            continue
        if (
            arguments.stage == "refits"
            and read_records(arguments.output / slug, SCOPE_FILE) is None
        ):
            print(f"{slug}: no scope records; run the scope stage first", flush=True)
            status = 1
            continue
        try:
            summary = run_study(
                slug,
                stage=arguments.stage,
                jobs=arguments.jobs,
                cache=arguments.cache,
                output=arguments.output,
            )
        except Exception:
            print(f"{slug}: CRASH\n{traceback.format_exc()}", flush=True)
            status = 1
            continue
        print(json.dumps(summary, sort_keys=True), flush=True)
        if summary["failed_keys"]:
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
