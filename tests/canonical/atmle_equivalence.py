"""X141 C1: rerun an adaptive TMLE study with every selection checked against the dense code.

``python -m tests.canonical.atmle_equivalence run {trial,selective} --record DIR <arguments>``
runs the study's ``regenerate.py`` with ``<arguments>`` (a declared run's ``--output`` and
``--jobs``, or a smoke run's ``--replicates`` and ``--output``). Inside every replicate each
call of ``select_working_model`` and ``WorkingDictionary.fit`` is also computed by the dense
``bcf54f01`` code (``tests/unit/_atmle_dense_reference.py`` and
``tests/unit/_atmle_dense_basis_reference.py``) on the same inputs. The hook is read-only: it
returns the candidate's result and records one comparison per call. Records are JSON lines in
``DIR``, one file per worker process, one line per replicate.
``python -m tests.canonical.atmle_equivalence summarize DIR`` reads them back.

The workers are loky processes, so the hook travels with the replicate function: the study's
``_primary`` is replaced by :class:`HookedPrimary`, which pickles by reference to this module,
and each worker installs the hook on its first replicate. The record directory reaches the
workers through ``CLEVERLY_ATMLE_EQUIVALENCE``. The run log notes this module's hash.

A replicate matches when every call agrees: identical kept dictionary columns, the same grid
size, the same penalty index, identical selected sets, and coefficients within ``1e-8``
norm-relative (``rows/X141/plan.md`` section 5, C1). A study control that replaces
``select_working_model`` itself (the K2 unpenalized mutation of ``_atmle_laws``) leaves only
its dictionary calls compared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

ENVIRONMENT = "CLEVERLY_ATMLE_EQUIVALENCE"
COEFFICIENT_TOLERANCE = 1e-8
HERE = Path(__file__).resolve()
STUDIES = {
    "trial": "tests/canonical/adaptive_tmle_trial/regenerate.py",
    "selective": "tests/canonical/adaptive_tmle_selective/regenerate.py",
}

#: The replicate the current process is fitting, and its comparisons so far.
_CURRENT: dict[str, Any] = {"key": None, "calls": []}
_INSTALLED = False


def module_hash() -> str:
    return hashlib.sha256(HERE.read_bytes()).hexdigest()


def _relative(left: np.ndarray, right: np.ndarray) -> float:
    scale = float(np.linalg.norm(right))
    return float(np.linalg.norm(left - right)) / (scale if scale > 0.0 else 1.0)


def _index(selection: Any) -> int:
    where = np.flatnonzero(selection.grid == selection.penalty)
    return int(where[0]) if where.size else -1


def compare_selections(candidate: Any, reference: Any) -> dict[str, Any]:
    """One selection call's comparison, with ``match`` as the declared rule."""
    same_grid = candidate.grid.size == reference.grid.size
    coef = _relative(np.asarray(candidate.coef), np.asarray(reference.coef))
    index = [_index(candidate), _index(reference)]
    record: dict[str, Any] = {
        "kind": "selection",
        "grid_size": [int(candidate.grid.size), int(reference.grid.size)],
        "index": index,
        "selected_equal": bool(np.array_equal(candidate.selected, reference.selected)),
        "selected": [int(candidate.selected.size), int(reference.selected.size)],
        "coef_relative": coef,
        "risk_relative": _relative(candidate.risk, reference.risk) if same_grid else None,
        "kkt": [float(candidate.kkt), float(reference.kkt)],
        "inexact": int(getattr(candidate, "inexact", 0)),
        "worst": float(getattr(candidate, "worst", 0.0)),
    }
    record["match"] = bool(
        same_grid
        and index[0] == index[1]
        and record["selected_equal"]
        and coef <= COEFFICIENT_TOLERANCE
    )
    return record


def compare_dictionaries(candidate: Any, reference: Any) -> dict[str, Any]:
    """One dictionary fit's comparison: identical kept effect and bias columns."""
    phi = bool(np.array_equal(candidate.phi_keep, reference.phi_keep))
    psi = bool(np.array_equal(candidate.psi_keep, reference.psi_keep))
    return {
        "kind": "dictionary",
        "phi_kept": [int(candidate.phi_keep.size), int(reference.phi_keep.size)],
        "psi_kept": [int(candidate.psi_keep.size), int(reference.psi_keep.size)],
        "phi_equal": phi,
        "psi_equal": psi,
        "match": phi and psi,
    }


def _record(entry: dict[str, Any], started: float) -> None:
    entry["seconds"] = time.perf_counter() - started
    _CURRENT["calls"].append(entry)


def install() -> None:
    """Wrap the two functions in this process; idempotent."""
    global _INSTALLED
    if _INSTALLED:
        return
    import cleverly.estimators.atmle as atmle
    from tests.unit import _atmle_dense_basis_reference as dense_basis
    from tests.unit import _atmle_dense_reference as dense

    shipped_select = atmle.select_working_model
    shipped_dictionary = atmle.WorkingDictionary

    def select(
        basis: Any,
        multiplier: Any,
        response: Any,
        n_unpenalized: int,
        inner: Any,
        *rest: Any,
    ) -> Any:
        candidate = shipped_select(basis, multiplier, response, n_unpenalized, inner, *rest)
        started = time.perf_counter()
        try:
            reference = dense.select_working_model(
                np.asarray(basis), multiplier, response, n_unpenalized, inner
            )
            entry = compare_selections(candidate, reference)
        except Exception as error:  # the reference refusing is a recorded mismatch
            entry = {"kind": "selection", "match": False, "reference_error": repr(error)}
        _record(entry, started)
        return candidate

    class Dictionary:
        """``WorkingDictionary`` as ``_select`` calls it, with the dense fit beside it."""

        @classmethod
        def fit(cls, basis: Any, *args: Any, fitted: Any = None, **options: Any) -> Any:
            candidate = shipped_dictionary.fit(basis, *args, fitted=fitted, **options)
            started = time.perf_counter()
            try:
                reference = dense_basis.WorkingDictionary.fit(
                    basis if fitted is None else fitted, *args, **options
                )
                entry = compare_dictionaries(candidate, reference)
            except Exception as error:
                entry = {"kind": "dictionary", "match": False, "reference_error": repr(error)}
            _record(entry, started)
            return candidate

    atmle.select_working_model = select  # type: ignore[assignment]
    atmle.WorkingDictionary = Dictionary  # type: ignore[assignment,misc]
    _INSTALLED = True


class HookedPrimary:
    """The study's ``_primary`` with the hook installed and one record line per replicate."""

    def __call__(self, record: Any, key: Any, frame: Any, cells: Any = None) -> Any:
        from tests.studies import adaptive_tmle_trial

        install()
        _CURRENT["key"], _CURRENT["calls"] = list(key), []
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


def _write(record: Any, error: str | None) -> None:
    directory = os.environ.get(ENVIRONMENT)
    if not directory:
        raise RuntimeError(f"{ENVIRONMENT} names no record directory in this worker")
    line = {
        "study": getattr(record, "slug", None),
        "key": _CURRENT["key"],
        "error": error,
        "calls": _CURRENT["calls"],
        "match": all(call["match"] for call in _CURRENT["calls"]),
    }
    path = Path(directory) / f"{os.getpid()}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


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
        declared_run.RUN_NOTES.append(
            f"X141 C1 equivalence hook: tests/canonical/atmle_equivalence.py sha256 "
            f"{module_hash()}, records in {record_dir}"
        )
        return shipped(*args, **kwargs)

    declared_run.regenerate = noted
    script = HERE.parents[2] / STUDIES[study]
    sys.argv = [str(script), *arguments]
    runpy.run_path(str(script), run_name="__main__")


def records(directory: Path) -> Iterator[dict[str, Any]]:
    """Each replicate's last record (a replicate rerun after a restart is written again)."""
    last: dict[tuple[Any, ...], dict[str, Any]] = {}
    for path in sorted(directory.glob("*.jsonl")):
        for text in path.read_text(encoding="utf-8").splitlines():
            if text.strip():
                line = json.loads(text)
                last[(line["study"], *line["key"])] = line
    yield from last.values()


def summarize(directory: Path) -> dict[str, Any]:
    lines = list(records(directory))
    mismatched = [line for line in lines if not line["match"]]
    calls = [call for line in lines for call in line["calls"]]
    selections = [call for call in calls if call["kind"] == "selection" and "index" in call]
    return {
        "replicates": len(lines),
        "replicates_failed": sum(line["error"] is not None for line in lines),
        "replicates_mismatched": len(mismatched),
        "calls": len(calls),
        "selection_calls": sum(call["kind"] == "selection" for call in calls),
        "dictionary_calls": sum(call["kind"] == "dictionary" for call in calls),
        "largest_coef_relative": max((c["coef_relative"] for c in selections), default=0.0),
        "inexact_solutions": sum(c.get("inexact", 0) for c in selections),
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
    summary.add_argument("directory", type=Path)
    known, rest = parser.parse_known_args(argv)
    if known.command == "run":
        _run(known.study, known.record, rest)
    else:
        if rest:
            parser.error(f"unrecognized arguments: {rest}")
        print(json.dumps(summarize(known.directory), indent=1))


if __name__ == "__main__":
    main()
