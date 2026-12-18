"""X141 C1: rerun an adaptive TMLE study with every selection checked against the dense code.

``python -m tests.canonical.atmle_equivalence run {trial,selective} --record DIR <arguments>``
runs the study's ``regenerate.py`` with ``<arguments>`` (a declared run's ``--output`` and
``--jobs``, or a smoke run's ``--replicates`` and ``--output``). Inside every replicate each
call of ``select_working_model`` and ``WorkingDictionary.fit`` is also computed by the dense
``bcf54f01`` code (``tests/unit/_atmle_dense_reference.py`` and
``tests/unit/_atmle_dense_basis_reference.py``) on the same inputs. The hook returns the
candidate's result, or raises the candidate's error, and records one comparison per call, so
the study's values are the candidate's; its timing columns include the reference's seconds.
Records are JSON lines in ``DIR``, one file per worker process, one line per replicate.
``python -m tests.canonical.atmle_equivalence summarize {trial,selective} DIR [DIR ...]`` reads
them back, from one directory or from every shard's.

``python -m tests.canonical.atmle_equivalence shard {trial,selective} --record DIR --shard i/k
--output OUT --jobs J`` fits only the primary replicates whose replicate number is ``i - 1``
modulo ``k``, with the hook, so ``k`` machines share a study's records. It runs no declared run,
properties or controls, writes nothing into the repository, and resumes from its checkpoints
when run again. ``compare COMMITTED ROWS...`` diffs the shards' replicate rows against a
committed ``replicates.parquet``.

The workers are loky processes, so the hook travels with the replicate function: the study's
``_primary`` is replaced by :class:`HookedPrimary`, which pickles by reference to this module
(``python -m`` runs it under its importable name, not as ``__main__``), and each worker installs
the hook on its first replicate. The record directory reaches the
workers through ``CLEVERLY_ATMLE_EQUIVALENCE``. The run log notes the hashes of this module
and of the two reference modules.

The declared rule (``rows/X141/plan.md`` section 5, C1):

- A dictionary call matches when the kept and dropped column sets and the names are identical
  and the kept columns' values (``phi``, ``psi`` at the observed arm and at both arms, and the
  ``columns=`` subsets) agree to ``1e-12`` relative.
- A selection call matches when the grids agree to ``1e-12`` relative, the penalty index and
  the selected set are identical, and the coefficients agree to ``1e-8`` norm-relative.
- A call where the candidate raises matches only if the reference raises the same class.
- A replicate matches when it raised nothing and every call matches; the run matches when
  every expected replicate was recorded and matches (``summarize``'s ``match``).

A study control that replaces ``select_working_model`` itself (the K2 and K4 mutations of
``_atmle_laws``) leaves only its dictionary calls compared. A mismatching selection call saves
its inputs under ``DIR/mismatch/`` for a one-call replay.

Each selection call also records the work of its penalty paths (``counts``: the homotopy's
knots, bails, restarts and failed rebuilds, the grid points accepted raw, polished or solved by
the fallback, feature-sign steps, allocations and factorizations, and the Newton and refinement
calls), and ``non_unique``, the accepted points where the lasso solution may be non-unique: the
Gram block of the equicorrelation set ``E`` (the active columns, and every column with
``|r_j| >= lambda - max(1e-9 lambda, tolerance)``) has rank below ``|E|`` (Tibshirani 2013,
Lemma 2), by pivoted Cholesky at ``1e-12`` of its largest diagonal entry (X141 F2 plan
section 7, step 5). The summary adds both over the calls.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import runpy
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

ENVIRONMENT = "CLEVERLY_ATMLE_EQUIVALENCE"
COEFFICIENT_TOLERANCE = 1e-8
VALUE_TOLERANCE = 1e-12
HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
REFERENCES = (
    ROOT / "tests" / "unit" / "_atmle_dense_reference.py",
    ROOT / "tests" / "unit" / "_atmle_dense_basis_reference.py",
)
STUDIES = {
    "trial": "tests/canonical/adaptive_tmle_trial/regenerate.py",
    "selective": "tests/canonical/adaptive_tmle_selective/regenerate.py",
}
#: The solver functions whose calls each selection call counts: the semismooth Newton fallback
#: and its support refinement.
COUNTED = ("_newton", "_refine")
#: The path counters (``atmle._PathCounts``) each selection call adds over its paths.
PATH_COUNTERS = (
    "knots",
    "bails",
    "restarts",
    "raw_accepts",
    "polished_accepts",
    "fallback_solves",
    "polish_steps",
    "allocations",
    "factorizations",
    "rebuild_failures",
)
#: Every counter of a selection call: the paths', the functions' and the non-unique points.
COUNTERS = (*PATH_COUNTERS, *COUNTED, "non_unique")
#: The equicorrelation threshold and the rank tolerance of the non-unique flag.
EQUICORRELATION = 1e-9
RANK_TOLERANCE = 1e-12

#: The replicate the current process is fitting, and its comparisons so far.
_CURRENT: dict[str, Any] = {"key": None, "calls": []}
_COUNTS: dict[str, int] = dict.fromkeys(COUNTERS, 0)
_SHIPPED: dict[str, Any] = {}
#: The mismatching calls whose inputs one process saves: enough to diagnose, bounded on disk.
DUMPS = 20
#: Attempts and seconds between them for a record line whose file is held by a reader.
WRITE_ATTEMPTS = 10
WRITE_WAIT = 0.5
_DUMPED = {"count": 0}


def module_hashes() -> dict[str, str]:
    """The sha256 of this module and of the two reference modules."""
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (HERE, *REFERENCES)
    }


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    scale = float(np.linalg.norm(right))
    return float(np.linalg.norm(left - right)) / (scale if scale > 0.0 else 1.0)


def _value_relative(left: Any, right: Any) -> float | None:
    """The largest entry gap relative to the largest entry, or ``None`` for a shape mismatch."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape:
        return None
    if not left.size:
        return 0.0
    scale = float(np.max(np.abs(right)))
    return float(np.max(np.abs(left - right))) / (scale if scale > 0.0 else 1.0)


def _index(selection: Any) -> int:
    where = np.flatnonzero(selection.grid == selection.penalty)
    return int(where[0]) if where.size else -1


def _risk_gap(risk: Any) -> float | None:
    """The relative gap between the smallest risk and the next distinct value."""
    values = np.unique(np.asarray(risk, dtype=float))
    if values.size < 2:
        return None
    return float((values[1] - values[0]) / max(abs(values[0]), 1e-300))


def compare_selections(candidate: Any, reference: Any) -> dict[str, Any]:
    """One selection call's comparison, with ``match`` as the declared rule."""
    index = [_index(candidate), _index(reference)]
    grid = _value_relative(candidate.grid, reference.grid)
    record: dict[str, Any] = {
        "kind": "selection",
        "grid_size": [int(candidate.grid.size), int(reference.grid.size)],
        "grid_relative": grid,
        "index": index,
        "selected_equal": bool(np.array_equal(candidate.selected, reference.selected)),
        "selected": [int(candidate.selected.size), int(reference.selected.size)],
        "kkt": [float(candidate.kkt), float(reference.kkt)],
        "inexact": int(getattr(candidate, "inexact", 0)),
        "worst": float(getattr(candidate, "worst", 0.0)),
        "risk_gap": [_risk_gap(candidate.risk), _risk_gap(reference.risk)],
    }
    reasons = []
    if grid is None:
        reasons.append("grid shape")
    elif grid > VALUE_TOLERANCE:
        reasons.append("grid values")
    if np.shape(candidate.coef) != np.shape(reference.coef):
        record["coef_relative"] = None
        reasons.append("coefficient shape")
    else:
        record["coef_relative"] = _relative(np.asarray(candidate.coef), np.asarray(reference.coef))
        if record["coef_relative"] > COEFFICIENT_TOLERANCE:
            reasons.append("coefficients")
    if grid is not None:
        record["risk_relative"] = _relative(candidate.risk, reference.risk)
        # Both codes' risks at both chosen indices: a near-tie shows as two close values.
        record["risk_at"] = [
            [float(candidate.risk[i]) if i >= 0 else None for i in index],
            [float(reference.risk[i]) if i >= 0 else None for i in index],
        ]
    if index[0] != index[1]:
        reasons.append("penalty index")
    if not record["selected_equal"]:
        reasons.append("selected set")
    record["reasons"] = reasons
    record["match"] = not reasons
    return record


def compare_dictionaries(
    candidate: Any, reference: Any, covariates: Any, treatment: Any
) -> dict[str, Any]:
    """One dictionary fit's comparison: identical column sets and names, equal values."""
    reasons = []
    for name in ("phi_keep", "psi_keep", "phi_unsupported", "psi_unsupported"):
        if not np.array_equal(getattr(candidate, name), getattr(reference, name)):
            reasons.append(name)
    if tuple(candidate.names) != tuple(reference.names):
        reasons.append("names")
    w = np.asarray(covariates, dtype=float)
    a = np.asarray(treatment, dtype=float)
    values: dict[str, float | None] = {
        "phi": _value_relative(candidate.phi(w), reference.phi(w)),
        "psi": _value_relative(candidate.psi(w, a), reference.psi(w, a)),
        "psi_0": _value_relative(candidate.psi(w, 0.0), reference.psi(w, 0.0)),
        "psi_1": _value_relative(candidate.psi(w, 1.0), reference.psi(w, 1.0)),
    }
    # The columns= path the working units use, on every other kept column.
    phi_columns = np.arange(0, candidate.phi_keep.size, 2)
    psi_columns = np.arange(0, candidate.psi_keep.size, 2)
    values["phi_columns"] = _value_relative(
        candidate.phi(w, phi_columns), reference.phi(w)[:, phi_columns]
    )
    values["psi_columns"] = _value_relative(
        candidate.psi(w, a, psi_columns), reference.psi(w, a)[:, psi_columns]
    )
    for name, gap in values.items():
        if gap is None or gap > VALUE_TOLERANCE:
            reasons.append(f"{name} values")
    return {
        "kind": "dictionary",
        "phi_kept": [int(candidate.phi_keep.size), int(reference.phi_keep.size)],
        "psi_kept": [int(candidate.psi_keep.size), int(reference.psi_keep.size)],
        "values_relative": values,
        "reasons": reasons,
        "match": not reasons,
    }


def _refused(kind: str, candidate: BaseException, reference: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {"kind": kind, "candidate_error": repr(candidate)}
    if isinstance(reference, BaseException):
        entry["reference_error"] = repr(reference)
        entry["match"] = type(reference) is type(candidate)
    else:
        entry["reference_error"] = None
        entry["match"] = False
    entry["reasons"] = [] if entry["match"] else ["candidate refused"]
    return entry


def _reference_refused(kind: str, reference: BaseException) -> dict[str, Any]:
    return {
        "kind": kind,
        "match": False,
        "reasons": ["reference refused"],
        "reference_error": repr(reference),
    }


def _record(entry: dict[str, Any], started: float) -> None:
    entry["seconds"] = time.perf_counter() - started
    _CURRENT["calls"].append(entry)


def _save_inputs(arrays: dict[str, Any]) -> str | None:
    """Save a mismatching call's inputs, at most :data:`DUMPS` per process; never raises."""
    directory = os.environ.get(ENVIRONMENT)
    if not directory or _DUMPED["count"] >= DUMPS:
        return None
    try:
        folder = Path(directory) / "mismatch"
        folder.mkdir(exist_ok=True)
        key = "-".join(str(part) for part in (_CURRENT["key"] or ["unkeyed"]))
        path = folder / f"{key}-{len(_CURRENT['calls'])}-{os.getpid()}.npz"
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})
    except Exception as error:  # a full disk must not lose the call's record
        return f"not saved: {error!r}"
    _DUMPED["count"] += 1
    return str(path)


def non_unique(
    gram: Any, linear: Any, penalty: float, solution: Any, tolerance: float = 0.0
) -> bool:
    """Whether the lasso solution at ``solution`` may be non-unique.

    The solution is unique when the columns of the equicorrelation set ``E`` are linearly
    independent (Tibshirani 2013, Lemma 2), so the flag is ``rank(G_EE) < |E|``, with the rank
    from pivoted Cholesky stopped at a pivot of :data:`RANK_TOLERANCE` times the largest
    diagonal entry. ``E`` holds the active columns and every column whose ``|r_j|`` is within
    ``max(EQUICORRELATION * penalty, tolerance)`` of the penalty: an accepted point meets the
    optimality conditions only to the path's ``tolerance``, so ``|r_j|`` of an active column
    can sit that far from the penalty. The active block alone is always full rank under the
    homotopy's pivot rule, so it would say nothing.
    """
    import scipy.linalg

    gram = np.asarray(gram, dtype=float)
    point = np.asarray(solution, dtype=float)
    correlation = np.asarray(linear, dtype=float) - gram @ point
    margin = max(EQUICORRELATION * penalty, tolerance)
    equal = np.flatnonzero((point != 0.0) | (np.abs(correlation) >= penalty - margin))
    if not equal.size:
        return False
    block = gram[np.ix_(equal, equal)]
    tolerance = RANK_TOLERANCE * float(np.max(np.diag(block)))
    _, _, rank, _ = scipy.linalg.lapack.dpstrf(block, tol=tolerance, lower=1)
    return int(rank) < equal.size


def _path_counting(path: Callable[..., Any]) -> Callable[..., Any]:
    """``_RLoss.path``, adding each path's counts and non-unique points to ``_COUNTS``."""

    def counted(problem: Any, grid: Any) -> Any:
        before = dataclasses.asdict(problem.counts)
        out = path(problem, grid)
        after = dataclasses.asdict(problem.counts)
        for name in PATH_COUNTERS:
            _COUNTS[name] += after[name] - before[name]
        for penalty, coef in zip(np.asarray(grid, dtype=float), out, strict=True):
            if penalty > 0.0 and problem.usable.size:
                standardized = np.asarray(coef)[problem.usable] * problem.scale
                _COUNTS["non_unique"] += non_unique(
                    problem.gram, problem.linear, float(penalty), standardized, problem.tolerance()
                )
        return out

    return counted


def _counting(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    def counted(*args: Any, **kwargs: Any) -> Any:
        _COUNTS[name] += 1
        return function(*args, **kwargs)

    return counted


def install() -> None:
    """Wrap the two functions, the path and the counted solver functions in this process;
    idempotent."""
    if _SHIPPED:
        return
    import cleverly.estimators.atmle as atmle
    from tests.unit import _atmle_dense_basis_reference as dense_basis
    from tests.unit import _atmle_dense_reference as dense

    # Another copy of this module may have hooked this process already: a class defined in
    # ``__main__`` travels to a loky worker by value, with fresh module globals in every task.
    # Each copy wraps the shipped functions that the first copy saved, never the wrappers
    # themselves, so the hook cannot nest one layer deeper per replicate.
    shipped = getattr(atmle.select_working_model, "x141_shipped", None)
    _SHIPPED.update(
        shipped
        or dict(
            select_working_model=atmle.select_working_model,
            WorkingDictionary=atmle.WorkingDictionary,
            path=atmle._RLoss.path,
            _in_order=atmle._in_order,
            **{name: getattr(atmle, name) for name in COUNTED},
        )
    )
    shipped_select = _SHIPPED["select_working_model"]
    shipped_dictionary = _SHIPPED["WorkingDictionary"]

    def select(
        basis: Any,
        multiplier: Any,
        response: Any,
        n_unpenalized: int,
        inner: Any,
        workers: int = 1,
    ) -> Any:
        if workers > 1:
            _refuse_workers()
        before = dict(_COUNTS)
        candidate: Any
        try:
            candidate = shipped_select(basis, multiplier, response, n_unpenalized, inner)
        except Exception as error:
            candidate = error
        counts = {name: _COUNTS[name] - before[name] for name in COUNTERS}
        started = time.perf_counter()
        matrix = np.asarray(basis)
        reference: Any
        try:
            reference = dense.select_working_model(
                matrix, multiplier, response, n_unpenalized, inner
            )
        except Exception as error:  # the reference refusing is recorded
            reference = error
        if isinstance(candidate, Exception):
            entry = _refused("selection", candidate, reference)
        elif isinstance(reference, Exception):
            entry = _reference_refused("selection", reference)
        else:
            entry = compare_selections(candidate, reference)
        entry["non_unique"] = counts.pop("non_unique")
        entry["counts"] = counts
        if not entry["match"]:
            entry["inputs"] = _save_inputs(
                {
                    "basis": matrix,
                    "multiplier": multiplier,
                    "response": response,
                    "n_unpenalized": n_unpenalized,
                    "inner": inner,
                }
            )
        _record(entry, started)
        if isinstance(candidate, Exception):
            raise candidate
        return candidate

    class Dictionary:
        """``WorkingDictionary`` as ``_select`` calls it, with the dense fit beside it."""

        @classmethod
        def fit(cls, basis: Any, *args: Any, fitted: Any = None, **options: Any) -> Any:
            candidate: Any
            try:
                candidate = shipped_dictionary.fit(basis, *args, fitted=fitted, **options)
            except Exception as error:
                candidate = error
            started = time.perf_counter()
            reference: Any
            try:
                reference = dense_basis.WorkingDictionary.fit(
                    basis if fitted is None else fitted, *args, **options
                )
            except Exception as error:
                reference = error
            if isinstance(candidate, Exception):
                entry = _refused("dictionary", candidate, reference)
            elif isinstance(reference, Exception):
                entry = _reference_refused("dictionary", reference)
            else:
                try:
                    entry = compare_dictionaries(candidate, reference, args[0], args[1])
                except Exception as error:
                    entry = {
                        "kind": "dictionary",
                        "match": False,
                        "reasons": ["comparison raised"],
                        "comparison_error": repr(error),
                    }
            _record(entry, started)
            if isinstance(candidate, Exception):
                raise candidate
            return candidate

    select.x141_shipped = dict(_SHIPPED)  # type: ignore[attr-defined]
    atmle.select_working_model = select
    atmle.WorkingDictionary = Dictionary  # type: ignore[assignment,misc]
    atmle._RLoss.path = _path_counting(_SHIPPED["path"])  # type: ignore[method-assign]
    for name in COUNTED:
        setattr(atmle, name, _counting(name, _SHIPPED[name]))
    # The hook wraps the functions in this process only, so a fit whose selections or fold
    # paths run in worker processes would leave it blind; such a fit is refused.
    atmle._in_order = _refuse_workers


def _refuse_workers(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError(
        "the X141 equivalence hook sees this process only; fit with n_jobs=1 so no selection "
        "or fold path runs in a worker process"
    )


def uninstall() -> None:
    """Put the shipped functions back (for tests)."""
    if not _SHIPPED:
        return
    import cleverly.estimators.atmle as atmle

    for name, value in _SHIPPED.items():
        setattr(atmle._RLoss if name == "path" else atmle, name, value)
    _SHIPPED.clear()


def begin(key: Any) -> list[dict[str, Any]]:
    """Start recording a replicate; returns its list of calls."""
    _CURRENT["key"], _CURRENT["calls"] = list(key), []
    return _CURRENT["calls"]


class HookedPrimary:
    """The study's ``_primary`` with the hook installed and one record line per replicate."""

    def __call__(self, record: Any, key: Any, frame: Any, cells: Any = None) -> Any:
        from tests.studies import adaptive_tmle_trial

        install()
        begin(key)
        error = None
        try:
            original = getattr(adaptive_tmle_trial, "_unhooked_primary", None)
            original = adaptive_tmle_trial._primary if original is None else original
            return original(record, key, frame, cells)
        except BaseException as caught:
            error = repr(caught)
            raise
        finally:
            _write(record, error)


def line_matches(error: str | None, calls: list[dict[str, Any]]) -> bool:
    """The replicate rule: nothing raised and every call matches."""
    return error is None and all(call["match"] for call in calls)


def _write(record: Any, error: str | None) -> None:
    directory = os.environ.get(ENVIRONMENT)
    if not directory:
        raise RuntimeError(f"{ENVIRONMENT} names no record directory in this worker")
    line = {
        "study": getattr(record, "slug", None),
        "key": _CURRENT["key"],
        "written_ns": time.time_ns(),
        "error": error,
        "calls": _CURRENT["calls"],
        "match": line_matches(error, _CURRENT["calls"]),
    }
    path = Path(directory) / f"{os.getpid()}.jsonl"
    # The leading newline ends a line a crash left torn, so the torn text cannot swallow this
    # record. A reader holding the file (a share-mode clash on Windows) is waited out.
    text = "\n" + json.dumps(line) + "\n"
    for attempt in range(WRITE_ATTEMPTS):
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            return
        except OSError as failure:
            if attempt + 1 == WRITE_ATTEMPTS:
                print(
                    f"X141 C1: {path.name} held ({failure!r}); writing {line['key']} to a new file",
                    file=sys.stderr,
                )
                break
            time.sleep(WRITE_WAIT)
    # A file still held after every attempt: write a new one; a failure there (a full disk)
    # raises, because the replicate is checkpointed and would never be recorded again.
    fresh = Path(directory) / f"{os.getpid()}-{time.time_ns()}.jsonl"
    with fresh.open("a", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _reference_seconds(directory: Path) -> float:
    try:
        lines = list(records(directory))
    except Exception:  # the note must never replace the run's own outcome
        return float("nan")
    return sum(call.get("seconds", 0.0) for line in lines for call in line["calls"])


def _run(study: str, record_dir: Path, arguments: list[str]) -> None:
    from tests.canonical import declared_run
    from tests.studies import adaptive_tmle_trial

    record_dir = record_dir.resolve()
    record_dir.mkdir(parents=True, exist_ok=True)
    os.environ[ENVIRONMENT] = str(record_dir)
    adaptive_tmle_trial._unhooked_primary = adaptive_tmle_trial._primary  # type: ignore[attr-defined]
    adaptive_tmle_trial._primary = HookedPrimary()
    shipped = declared_run.regenerate

    def noted(*args: Any, **kwargs: Any) -> Any:
        # publish_run clears RUN_NOTES before it calls regenerate and writes the run log from
        # them after it returns, so the note is added once it has returned or raised.
        try:
            return shipped(*args, **kwargs)
        finally:
            hashes = ", ".join(
                f"{path} sha256 {digest}" for path, digest in module_hashes().items()
            )
            declared_run.RUN_NOTES.append(
                f"X141 C1 equivalence hook ({hashes}); records in {record_dir}; the timing "
                f"columns include {_reference_seconds(record_dir):.0f} s of reference fits"
            )

    declared_run.regenerate = noted
    script = ROOT / STUDIES[study]
    sys.argv = [str(script), *arguments]
    runpy.run_path(str(script), run_name="__main__")


def parse_shard(text: str) -> tuple[int, int]:
    """``"i/k"`` as ``(i, k)``, with ``1 <= i <= k``."""
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise SystemExit(f"refused: --shard takes i/k, not {text!r}") from None
    if not 1 <= index <= count:
        raise SystemExit(f"refused: --shard {text}: need 1 <= i <= k")
    return index, count


def in_shard(key: Any, index: int, count: int) -> bool:
    """Whether the key ``(scenario, replicate, n)`` belongs to shard ``index`` of ``count``.

    By replicate (:func:`tests.studies.evidence.replication.in_shard`), so every shard holds
    every scenario's share and the shards cost alike.
    """
    from tests.studies.evidence import replication

    return replication.in_shard(int(key[1]), (index, count))


def declared_keys(study: str, shard: tuple[int, int] | None = None) -> list[tuple[Any, ...]]:
    """The declared run's primary keys ``(slug, scenario, replicate, n)``, or one shard's."""
    module = _study_module(study)
    record = module.STUDY
    sizes = record.sizes(record.n)
    return [
        (record.slug, scenario, replicate, sizes[scenario])
        for replicate in range(int(record.replicates))
        for scenario in record.scenarios
        if shard is None or in_shard((scenario, replicate), *shard)
    ]


def _commit() -> tuple[str, bool]:
    import subprocess

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return git("rev-parse", "HEAD"), git("status", "--porcelain") == ""


def _drop_unrecorded(study: str, record_dir: Path, checkpoints: Path) -> int:
    """Delete each checkpoint whose replicate has no record line, so it is fitted again.

    A checkpoint copied without its record (a snapshot taken between a replicate's record and
    its checkpoint, or a torn record line) would otherwise be reused and never recorded.
    """
    from tests.studies.evidence import replication

    record = _study_module(study).STUDY
    recorded = {tuple(line["key"][:2]) for line in records(record_dir)}
    dropped = 0
    for scenario in record.scenarios:
        for replicate in range(int(record.replicates)):
            if (scenario, replicate) in recorded:
                continue
            path = checkpoints / replication.checkpoint_file(
                record.implementation, "primary", scenario, replicate
            )
            if path.exists():
                path.unlink()
                dropped += 1
    return dropped


def _shard(study: str, record_dir: Path, shard: str, output: Path, jobs: int) -> None:
    """Fit shard ``i/k`` of the study's declared primary replicates with the hook installed.

    Only the primary loop runs: the hook records nothing in the study's other phases. Each
    replicate is checkpointed under ``output/checkpoints``, so the same command resumes after a
    stop; a reused replicate keeps the record line it wrote when it was fitted. ``output``
    receives ``rows.parquet`` (the shard's replicate rows), ``failures.csv`` when a fit failed,
    and ``shard.json`` (the shard, commit, stack, timings and the shard's own summary).

    The first launch writes ``shard-start.json`` with the commit; a relaunch on another commit or
    a dirty tree is refused. Before fitting, a checkpoint whose replicate has no record line is
    deleted, so the replicate is fitted and recorded again.
    """
    from tests.diagnostics.rm18_shared import _installed_digest
    from tests.studies import adaptive_tmle_trial
    from tests.studies.evidence import replication

    index, count = parse_shard(shard)
    unset = [name for name in THREADS if os.environ.get(name) != "1"]
    if unset:
        raise SystemExit(f"refused: set {', '.join(unset)} to 1, as the declared run does")
    module = _study_module(study)
    record_dir, output = record_dir.resolve(), output.resolve()
    record_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    commit, clean = _commit()
    if not clean:
        raise SystemExit("refused: the code checkout has uncommitted changes")
    start = output / "shard-start.json"
    if start.exists():
        first = json.loads(start.read_text(encoding="utf-8"))
        if first["commit"] != commit or first["shard"] != [index, count] or first["study"] != study:
            raise SystemExit(
                f"refused: {output} holds {first['study']} shard {first['shard']} at "
                f"{first['commit']}, not {study} shard {[index, count]} at {commit}"
            )
    else:
        start.write_text(
            json.dumps({"study": study, "shard": [index, count], "commit": commit}) + "\n",
            encoding="utf-8",
        )
    dropped = _drop_unrecorded(study, record_dir, output / "checkpoints")
    if dropped:
        print(f"X141 C1: refitting {dropped} checkpointed replicates that have no record line")
    os.environ[ENVIRONMENT] = str(record_dir)
    if not hasattr(adaptive_tmle_trial, "_unhooked_primary"):
        adaptive_tmle_trial._unhooked_primary = adaptive_tmle_trial._primary  # type: ignore[attr-defined]
    adaptive_tmle_trial._primary = HookedPrimary()
    shipped = replication.fit_primary
    kept: dict[str, int] = {}

    def sharded(keys: Any, *args: Any, **kwargs: Any) -> Any:
        mine = [key for key in keys if in_shard(key, index, count)]
        kept["keys"] = len(mine)
        return shipped(mine, *args, **kwargs)

    replication.fit_primary = sharded
    started = time.time()
    try:
        with replication.checkpoints(output / "checkpoints"):
            phase = module.draw_and_fit(
                replicates=int(module.STUDY.replicates), n=int(module.STUDY.n), n_jobs=jobs
            )
    finally:
        replication.fit_primary = shipped
    phase.rows.to_parquet(output / "rows.parquet", index=False)
    if phase.failures is not None and len(phase.failures):
        phase.failures.to_csv(output / "failures.csv", index=False)
    digest, distributions = _installed_digest()
    verdict = summarize(record_dir, study=study, shard=(index, count))
    note = {
        "study": study,
        "shard": [index, count],
        "keys": kept.get("keys"),
        "rows": len(phase.rows),
        "failures": 0 if phase.failures is None else len(phase.failures),
        "commit": commit,
        "installed_distributions": [digest, distributions],
        "jobs": jobs,
        "wall_seconds": round(time.time() - started, 1),
        "modules": module_hashes(),
        "dropped_checkpoints": dropped,
        "complete": verdict["complete"],
        "match": verdict["match"],
        "missing_keys": verdict["missing_keys"][:20],
    }
    (output / "shard.json").write_text(json.dumps(note, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(note))


#: The thread variables a declared run requires to be 1.
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _study_module(study: str) -> Any:
    if study == "trial":
        from tests.studies import adaptive_tmle_trial as module
    else:
        from tests.studies import adaptive_tmle_selective as module  # type: ignore[no-redef]
    return module


#: The end-to-end tolerance: a gap above this many committed standard errors flags a key.
ROW_TOLERANCE = 1e-10


def compare_rows(rows: Any, committed: Any, tolerance: float = ROW_TOLERANCE) -> dict[str, Any]:
    """The shards' replicate rows against a committed ``replicates.parquet``, by key.

    End-to-end evidence beside the per-call rule. Each gap is scaled by the committed row's
    ``std_error``, the scale on which an estimate or interval bound can move, so a bound near
    zero does not turn rounding into a large relative gap. ``over_tolerance`` lists the keys
    with a scaled gap above ``tolerance``, largest first, for attribution.
    """
    columns = ["estimate", "std_error", "ci_lower", "ci_upper"]
    key = ["scenario", "replicate", "n"]
    for name, frame in (("rows", rows), ("committed", committed)):
        if frame.duplicated(key).any():
            raise SystemExit(f"refused: {name} repeat a (scenario, replicate, n) key")
    joined = rows.merge(committed, on=key, how="outer", suffixes=("", "_committed"), indicator=True)
    both = joined[joined["_merge"] == "both"].reset_index(drop=True)
    scale = np.maximum(np.abs(both["std_error_committed"].to_numpy(dtype=float)), 1e-300)
    scaled = np.zeros(len(both))
    largest: dict[str, float | None] = {}
    for column in columns:
        gap = np.abs(
            both[column].to_numpy(dtype=float) - both[f"{column}_committed"].to_numpy(dtype=float)
        )
        largest[column] = float(np.max(gap / scale)) if len(both) else None
        scaled = np.maximum(scaled, gap / scale)
    order = np.argsort(-scaled, kind="stable")
    over = [
        [
            str(both.loc[i, "scenario"]),
            int(both.loc[i, "replicate"]),
            int(both.loc[i, "n"]),
            float(scaled[i]),
        ]
        for i in order
        if scaled[i] > tolerance
    ]
    return {
        "rows": len(rows),
        "committed": len(committed),
        "joined": len(both),
        "only_in_rows": int((joined["_merge"] == "left_only").sum()),
        "only_in_committed": int((joined["_merge"] == "right_only").sum()),
        "tolerance": tolerance,
        "largest_gap_in_standard_errors": largest,
        "over_tolerance": over,
        "identical": bool(len(both)) and not scaled.any(),
    }


def records(
    directory: Path | list[Path],
    conflicts: list[Any] | None = None,
    broken: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Each replicate's latest record (a replicate rerun after a restart is written again).

    A replicate written more than once with different verdicts is appended to ``conflicts``. A
    line that does not decode (one being written, or cut short by a crash) is skipped and its
    file named in ``broken``; its replicate then counts as missing unless written again.
    """
    directories = [directory] if isinstance(directory, Path) else list(directory)
    paths = [path for each in directories for path in sorted(each.glob("*.jsonl"))]
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for path in paths:
        for text in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not text.strip():
                continue
            try:
                line = json.loads(text)
                key = (line["study"], *line["key"])
            except (ValueError, KeyError, TypeError):
                if broken is not None:
                    broken.append(path.name)
                continue
            earlier = latest.get(key)
            if earlier is not None and conflicts is not None and earlier["match"] != line["match"]:
                conflicts.append(line["key"])
            if earlier is None or line.get("written_ns", 0) >= earlier.get("written_ns", 0):
                latest[key] = line
    yield from latest.values()


def summarize(
    directory: Path | list[Path],
    expected: int | None = None,
    *,
    study: str | None = None,
    shard: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """The run's verdict: ``match`` needs every expected replicate recorded and matching.

    With ``study``, the records must hold exactly the declared run's keys (or ``shard``'s), each
    under the study's slug: ``missing_keys`` and ``unexpected_keys`` list the differences.
    Without it, ``expected`` is a bare count, as the tests use.
    """
    conflicts: list[Any] = []
    broken: list[str] = []
    lines = list(records(directory, conflicts, broken))
    mismatched = [line for line in lines if not line["match"]]
    calls = [call for line in lines for call in line["calls"]]
    selections = [call for call in calls if call["kind"] == "selection" and "index" in call]
    gaps = [c["risk_gap"][0] for c in selections if c["risk_gap"][0] is not None]
    missing: list[list[Any]] = []
    unexpected: list[list[Any]] = []
    if study is not None:
        declared = set(declared_keys(study, shard))
        seen = {(line["study"], *line["key"]) for line in lines}
        missing = [list(key) for key in sorted(declared - seen, key=str)]
        unexpected = [list(key) for key in sorted(seen - declared, key=str)]
        expected = len(declared)
    complete = expected is not None and len(lines) == expected and not missing and not unexpected
    return {
        "replicates": len(lines),
        "expected": expected,
        "complete": complete,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "replicates_failed": sum(line["error"] is not None for line in lines),
        "replicates_mismatched": len(mismatched),
        "match": complete and not mismatched,
        "conflicting_duplicates": conflicts,
        "broken_lines": broken,
        "calls": len(calls),
        "selection_calls": sum(call["kind"] == "selection" for call in calls),
        "dictionary_calls": sum(call["kind"] == "dictionary" for call in calls),
        "largest_coef_relative": max(
            (c["coef_relative"] for c in selections if c.get("coef_relative") is not None),
            default=0.0,
        ),
        "largest_value_relative": max(
            (
                gap
                for c in calls
                if c["kind"] == "dictionary"
                for gap in c.get("values_relative", {}).values()
                if gap is not None
            ),
            default=0.0,
        ),
        "smallest_risk_gap": min(gaps, default=None),
        "inexact_solutions": sum(c.get("inexact", 0) for c in selections),
        "solver_paths": {
            name: sum(c.get("counts", {}).get(name, 0) for c in calls)
            for name in (*PATH_COUNTERS, *COUNTED)
        },
        "non_unique_calls": sum(bool(c.get("non_unique", 0)) for c in calls),
        "non_unique_points": sum(c.get("non_unique", 0) for c in calls),
        "reference_seconds": sum(call.get("seconds", 0.0) for call in calls),
        "mismatches": [
            {
                "key": line["key"],
                "error": line["error"],
                "calls": [call for call in line["calls"] if not call["match"]],
            }
            for line in mismatched
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("study", choices=sorted(STUDIES))
    run.add_argument("--record", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("study", choices=sorted(STUDIES))
    summary.add_argument("directory", type=Path, nargs="+", help="record directories")
    summary.add_argument(
        "--expected",
        type=int,
        default=None,
        help="check a bare replicate count instead of the declared keys (tests, smokes)",
    )
    summary.add_argument("--output", type=Path, default=None, help="write UTF-8 JSON here")
    summary.add_argument("--shard", default=None, help="i/k: check only that shard's declared keys")
    shard = commands.add_parser("shard")
    shard.add_argument("study", choices=sorted(STUDIES))
    shard.add_argument("--record", type=Path, required=True)
    shard.add_argument("--shard", required=True, help="i/k: shard i of k, by replicate")
    shard.add_argument("--output", type=Path, required=True)
    shard.add_argument("--jobs", type=int, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("committed", type=Path, help="a committed replicates.parquet")
    compare.add_argument("rows", type=Path, nargs="+", help="the shards' rows.parquet files")
    compare.add_argument("--output", type=Path, default=None, help="write UTF-8 JSON here")
    known, rest = parser.parse_known_args(argv)
    if known.command == "run":
        _run(known.study, known.record, rest)
        return
    if rest:
        parser.error(f"unrecognized arguments: {rest}")
    if known.command == "shard":
        _shard(known.study, known.record, known.shard, known.output, known.jobs)
        return
    if known.command == "compare":
        import pandas as pd

        rows = pd.concat([pd.read_parquet(path) for path in known.rows], ignore_index=True)
        _emit(compare_rows(rows, pd.read_parquet(known.committed)), known.output)
        return
    if known.expected is not None:
        _emit(summarize(known.directory, known.expected), known.output)
        return
    part = None if known.shard is None else parse_shard(known.shard)
    _emit(summarize(known.directory, study=known.study, shard=part), known.output)


def _emit(value: dict[str, Any], output: Path | None) -> None:
    text = json.dumps(value, indent=1)
    if output is None:
        print(text)
    else:
        output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    # Run as the importable module, so :class:`HookedPrimary` pickles by reference to it and
    # each worker keeps one hook state across its replicates.
    from tests.canonical import atmle_equivalence

    atmle_equivalence.main()
