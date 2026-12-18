"""X141 part 2 C1: the streamed direct representer against the dense one, end to end.

``python -m tests.canonical.riesz_equivalence shard STUDY --shard i/k --output OUT [--jobs J]
[--replicates R]`` fits every ``i - 1`` modulo ``k`` key of STUDY (``riesz_direct``,
``riesz_point``, ``riesz_regimen`` or ``riesz_weak_overlap``): its primary replicates
(``_sample`` and ``_primary`` of the study module) and its property draws (``_draw`` and
``_replication`` of its ``_properties`` module), in the declared seeds; ``--replicates R`` keeps
the keys whose replicate number is below ``R``. Each key is fitted end to end by pipelines that
differ only at the solver seam, the per-fold solve that returns the members'
:class:`~cleverly.riesz.min_distance.DirectFit` (``direct.fit_members`` on a point treatment;
``longitudinal.fit_streamed``, a one-member wrapper of the same ``fit_members``, at a regimen's
node), and each pipeline's representers feed its own targeting (``rows/X141/p2/plan.md``
section 5, ``rows/X141/p2/c1-design.md``):

- ``streamed``: the candidate as shipped;
- ``small``: the candidate with 97 rows per block at the seam (the appendix block cache kept,
  so a cache holding several blocks per inner fold is read back);
- ``nocache``: 97 rows per block with the cache forbidden, on a key that uses the appendix
  tuning;
- ``dense``: ``tests/unit/_riesz_dense.py``, main's dense solver, one member at a time on the
  materialized columns;
- ``permuted``: the dense solver on the rows in a fixed random permutation, with the units,
  the weights and both states permuted together; ``inner_assignment`` deals the folds over the
  sorted unit labels, so the folds are the same, which the hook asserts (a failed assertion is
  a crash record, never a reference difference);
- ``reversed``: the dense solver on the reversed rows, run only on a key where some pipeline
  disagrees with ``dense`` or some solve stopped at its sweep limit; the reference gap is then
  the larger of the two permutations'.

The block-size override reaches the seam only; the diagnostics after the fit read the default
blocks in every pipeline. A key whose ``streamed`` pipeline enters the seam nowhere and raises
nothing (an analytic arm alone) is recorded once and not fitted again.

Compared, per seam call and member (the calls of one key line up across pipelines): the chosen
``c1``, the grid's boundedness (which held-out losses are infinite), ``converged``,
``selection_converged``, the appendix passes, the inner sizes and the inner folds (discrete);
``alpha`` and ``alpha*`` on the training rows and the column scales (gap ``max |d| / max
|value|``), the penalty level and the held-out losses (gap ``|d| / (1 + |value|)``). A loss's
floor is ``max(1e-12, 4 n eps S / (1 + |L|))``, with ``S = sum w (alpha^2 + 2 |alpha*|)`` over
the ``n`` training rows at the dense fit, the rounding of a sum of ``n`` such terms (plan section
4); its gap is recorded divided by that floor over ``1e-12``. Per row the replicate function
returns: every float field (gap ``|d| / (1 + |value|)``), every string and integer field
(identical); the fields derived from the compared floats (:data:`DERIVED`) are not compared. The
warnings each pipeline raised (identical, as category and message) and an error (the same
class).

The rule: each candidate's gap against ``dense`` is at most 4 times the larger of the reference
gap (``dense`` against ``permuted``, and ``reversed`` where it ran) and ``1e-12``. A discrete
difference from ``dense`` is settled when a reference permutation differs from ``dense`` on the
same item, or, for a ``c1`` that differs, when ``dense``'s held-out losses at the two values lie
within the loss rule (a near tie); a settled ``c1`` leaves that member's ``alpha`` and the key's
row gaps out of the rule, since a different penalty moves them. Any other discrete difference is
a defect suspect. A key matches when no gap breaks the rule and nothing is a suspect.

``python -m tests.canonical.riesz_equivalence control --output OUT`` runs three mutations of the
candidate on fixed keys (a ``1e-9`` change to the observed columns of the first rows, the members
reversed, and an error in the first seam call); each must give a key that does not match, and
the shard runs it before its first key.

Records are JSON lines in ``OUT``, one file per worker process, one line per key, written after
the key, with infinities and NaNs as strings. A relaunch skips the recorded keys and refits a
key whose record is a crash; each worker names its key in flight in ``inflight-<pid>``. The
shard refuses a tracked-file change and another commit, study, shard or library version in the
same directory. ``python -m tests.canonical.riesz_equivalence summarize OUT [OUT ...]`` reads
every shard's records back and reports the keys, the matches, the suspects, the largest ratios,
the coverage of every group and branch, and the streamed rows against the committed
``replicates.parquet`` and ``property-replicates.parquet``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import dataclasses
import importlib
import json
import math
import os
import platform
import subprocess
import time
import traceback
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
STUDIES = ("riesz_direct", "riesz_point", "riesz_regimen", "riesz_weak_overlap")
REFERENCES = ("dense", "permuted", "reversed")
FLOOR = 1e-12
FACTOR = 4.0
SMALL_BLOCK = 97
PERMUTATION_SEED = 20261218
EPS = float(np.finfo(float).eps)
#: Row fields derived from the compared floats.
DERIVED = frozenset({"covered", "rejected"})
#: The tolerance of the readout against the committed rows.
ROW_TOLERANCE = 1e-10
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


class FoldMismatch(Exception):
    """A reference permutation dealt other inner folds: the reference is broken, not a value."""


# ------------------------------------------------------------------ the seam


@dataclasses.dataclass
class _State:
    pipeline: str = "streamed"
    calls: list[list[dict[str, Any]]] = dataclasses.field(default_factory=list)
    entered: int = 0
    tunings: set[str] = dataclasses.field(default_factory=set)
    mutation: str | None = None


_STATE = _State()
_ORIGINAL: dict[str, Callable[..., Any]] = {}


def _materialize(source: Any, appendix: bool) -> tuple[list[tuple[Any, Any]], list[Any] | None]:
    rows = np.arange(int(source.n), dtype=np.int64)
    columns = [(np.asarray(b, float), np.asarray(s, float)) for b, s in source.columns(rows)]
    low = None
    if appendix:
        low = [(np.asarray(b, float), np.asarray(s, float)) for b, s in source.low_columns(rows)]
    return columns, low


def _order(n: int, pipeline: str) -> np.ndarray:
    if pipeline == "permuted":
        return np.random.default_rng(PERMUTATION_SEED).permutation(n)
    if pipeline == "reversed":
        return np.arange(n)[::-1].copy()
    return np.arange(n)


def _summary(fit: Any, columns: tuple[Any, Any], weights: np.ndarray) -> dict[str, Any]:
    observed, intervened = columns
    alpha, alpha_star = fit.predict(observed), fit.predict(intervened)
    return {
        "c1": float(fit.c1),
        "level": float(fit.level),
        "grid": [float(c) for c in fit.grid],
        "losses": [float(v) for v in fit.losses],
        "converged": bool(fit.converged),
        "selection_converged": bool(fit.selection_converged),
        "passes": int(fit.passes),
        "inner_sizes": [int(v) for v in fit.inner_sizes],
        "inner_folds": None if fit.inner_folds is None else np.asarray(fit.inner_folds).tolist(),
        "scales": np.asarray(fit.scales, dtype=float),
        "alpha": alpha,
        "alpha_star": alpha_star,
        # The size of the held-out losses' summands, for their rounding floor.
        "summands": float(weights @ (alpha**2 + 2.0 * np.abs(alpha_star))),
        "rows": int(weights.shape[0]),
    }


def _dense(
    source: Any,
    weights: Any,
    units: Any,
    rng: np.random.Generator,
    where: Sequence[str],
    settings: dict[str, Any],
) -> list[Any]:
    from cleverly.riesz.min_distance import inner_assignment
    from tests.unit._riesz_dense import fit_direct_dense

    appendix = settings["tuning"] == "appendix"
    columns, low = _materialize(source, appendix)
    w = np.asarray(weights, dtype=float)
    u = np.asarray(units)
    order = _order(w.shape[0], _STATE.pipeline)
    inverse = np.argsort(order)
    cv = settings["penalty"] == "cv"
    expected = inner_assignment(u, settings["inner_folds"], copy.deepcopy(rng)) if cv else None
    fits = []
    for k, (observed, intervened) in enumerate(columns):
        fit = fit_direct_dense(
            observed[order],
            intervened[order],
            w[order],
            u[order],
            rng=copy.deepcopy(rng),
            low=None if low is None else (low[k][0][order], low[k][1][order]),
            where=where[k],
            **settings,
        )
        if fit.inner_folds is not None:
            back = np.asarray(fit.inner_folds)[inverse]
            if expected is not None and not np.array_equal(back, expected):
                raise FoldMismatch(f"{_STATE.pipeline}: the inner folds differ from the original's")
            fit = dataclasses.replace(fit, inner_folds=back)
        fits.append(fit)
    if cv:
        # The streamed solver draws the inner folds from ``rng`` once.
        inner_assignment(u, settings["inner_folds"], rng)
    _STATE.calls.append([_summary(fit, columns[k], w) for k, fit in enumerate(fits)])
    return fits


class _Mutated:
    """A control's view of the candidate's source (:func:`control`)."""

    def __init__(self, source: Any, mutation: str) -> None:
        self._source = source
        self._mutation = mutation

    def __getattr__(self, name: str) -> Any:
        return getattr(self._source, name)

    def columns(self, local: Any) -> list[tuple[Any, Any]]:
        found = self._source.columns(local)
        if self._mutation == "reverse" and len(found) > 1:
            return list(reversed(found))
        if self._mutation == "perturb":
            observed, intervened = found[0]
            observed = np.array(observed, dtype=float)
            observed[np.asarray(local) < 50] *= 1.0 + 1e-9
            found = [(observed, intervened), *found[1:]]
        return found


def _members(source: Any, weights: Any, units: Any, **kwargs: Any) -> list[Any]:
    from cleverly.riesz import _moments

    _STATE.entered += 1
    _STATE.tunings.add(f"{kwargs['tuning']}/{'cv' if kwargs['penalty'] == 'cv' else 'fixed'}")
    rng = kwargs.pop("rng")
    where = kwargs.pop("where")
    if _STATE.pipeline in REFERENCES:
        return _dense(source, weights, units, rng, where, kwargs)
    original = _ORIGINAL["fit_members"]
    given = source
    if _STATE.mutation == "raise":
        raise IndexError("control: an error in the candidate's first seam call")
    if _STATE.mutation is not None:
        given = _Mutated(source, _STATE.mutation)
    saved = (_moments._BLOCK_ROWS, _moments._NO_CACHE)
    if _STATE.pipeline in ("small", "nocache"):
        _moments._BLOCK_ROWS = SMALL_BLOCK
        _moments._NO_CACHE = _STATE.pipeline == "nocache"
    try:
        fits = original(given, weights, units, rng=rng, where=where, **kwargs)
    finally:
        _moments._BLOCK_ROWS, _moments._NO_CACHE = saved
    columns, _ = _materialize(source, False)
    w = np.asarray(weights, dtype=float)
    _STATE.calls.append([_summary(fit, columns[k], w) for k, fit in enumerate(fits)])
    return list(fits)


def _streamed(source: Any, weights: Any, units: Any, **kwargs: Any) -> Any:
    where = kwargs.pop("where")
    (fit,) = _members(source, weights, units, where=[where], **kwargs)
    return fit


def install() -> None:
    """Swap the solver seam of the point and the regimen routes for the hook (idempotent)."""
    from cleverly.riesz import direct, longitudinal

    if _ORIGINAL:
        return
    _ORIGINAL["fit_members"] = direct.fit_members
    direct.fit_members = _members
    longitudinal.fit_streamed = _streamed


# ------------------------------------------------------------------ one key


@dataclasses.dataclass(frozen=True)
class Task:
    """One key of a study: a primary replicate or a property draw."""

    study: str
    phase: str
    key: Any

    @property
    def name(self) -> str:
        """The key's record name."""
        return json.dumps([self.study, self.phase, _plain(self.key)])

    @property
    def replicate(self) -> int:
        """The key's replicate number."""
        return int(self.key[1]) if self.phase == "primary" else int(self.key[0][2])

    @property
    def group(self) -> str:
        """The scenario, or the property draw's family and group label."""
        if self.phase == "primary":
            return str(self.key[0])
        return f"{self.key[0][0]}/{self.key[0][1]}"


def _plain(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else str(number)
    return value


def _modules(study: str) -> tuple[Any, Any]:
    return (
        importlib.import_module(f"tests.studies.{study}"),
        importlib.import_module(f"tests.studies.{study}_properties"),
    )


def tasks(study: str, replicates: int | None = None) -> list[Task]:
    """Every primary replicate and property draw of ``study``, in a fixed order; with
    ``replicates``, those whose replicate number is below it."""
    module, properties = _modules(study)
    record = module.STUDY
    primary = [
        Task(study, "primary", (scenario, r, int(module.PRIMARY_N)))
        for scenario in record.scenarios
        for r in range(int(module.PRIMARY_REPLICATES))
    ]
    count = int(getattr(properties, "REPLICATES", module.PROPERTY_REPLICATES))
    drawn = [Task(study, "property", key) for key in properties._payloads(record, count)]
    found = primary + drawn
    return found if replicates is None else [t for t in found if t.replicate < replicates]


def _fitter(task: Task) -> tuple[Callable[[], Any], Callable[[Any], list[dict[str, Any]]]]:
    module, properties = _modules(task.study)
    if task.phase == "primary":
        return (
            lambda: module._sample(module.STUDY, task.key),
            lambda frame: module._primary(module.STUDY, task.key, frame),
        )
    return (
        lambda: properties._draw(task.key),
        lambda frame: properties._replication(task.key, frame),
    )


def _pipeline(name: str, frame: Any, fit: Callable[[Any], Any]) -> dict[str, Any]:
    _STATE.pipeline = name
    _STATE.calls = []
    _STATE.entered = 0
    out: dict[str, Any] = {"rows": None, "error": None, "warnings": []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out["rows"] = fit(frame.copy())
        except FoldMismatch:
            raise
        except Exception as error:
            out["error"] = type(error).__name__
            out["message"] = str(error)[:300]
        finally:
            _STATE.pipeline = "streamed"
    out["warnings"] = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    out["calls"] = _STATE.calls
    out["entered"] = _STATE.entered
    _STATE.calls = []
    return out


def _array_gap(left: Any, right: Any) -> float:
    a, b = np.asarray(left, float), np.asarray(right, float)
    if a.shape != b.shape:
        return math.inf
    if a.size == 0:
        return 0.0
    scale = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b))) / scale if scale > 0 else float(np.max(np.abs(a - b)))


def _scalar_gap(left: float, right: float) -> float:
    if not (math.isfinite(left) and math.isfinite(right)):
        same = (math.isnan(left) and math.isnan(right)) or left == right
        return 0.0 if same else math.inf
    return abs(left - right) / (1.0 + abs(right))


def _loss_floor(member: dict[str, Any], loss: float) -> float:
    """``max(1e-12, 4 n eps S / (1 + |L|))``: the rounding of a sum of ``n`` summands."""
    return max(FLOOR, 4.0 * member["rows"] * EPS * member["summands"] / (1.0 + abs(loss)))


def _loss_gaps(a: dict[str, Any], b: dict[str, Any]) -> float:
    """The losses' gap over their floor, times ``1e-12``, so the rule's floor applies."""
    worst = 0.0
    for x, y in zip(a["losses"], b["losses"], strict=True):
        if math.isinf(x) and math.isinf(y):
            continue
        worst = max(worst, _scalar_gap(x, y) * FLOOR / _loss_floor(b, y))
    return worst


DISCRETE = ("converged", "selection_converged", "passes", "inner_sizes", "inner_folds")


def _tie(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Whether ``dense``'s losses at the two chosen values lie within the loss rule."""
    grid = b["grid"]
    if a["c1"] not in grid or b["c1"] not in grid or not b["losses"]:
        return False
    x, y = b["losses"][grid.index(a["c1"])], b["losses"][grid.index(b["c1"])]
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    return _scalar_gap(x, y) <= FACTOR * _loss_floor(b, y)


def compare(candidate: dict[str, Any], dense: dict[str, Any]) -> dict[str, Any]:
    """The gaps, discrete differences and near ties of one pipeline against ``dense``."""
    gaps: dict[str, float] = {}
    discrete: list[str] = []
    ties: list[str] = []

    def gap(name: str, value: float) -> None:
        gaps[name] = max(gaps.get(name, 0.0), value)

    if candidate["error"] != dense["error"]:
        discrete.append(f"error:{candidate['error']}!={dense['error']}")
    if candidate["warnings"] != dense["warnings"]:
        discrete.append("warnings")
    if len(candidate["calls"]) != len(dense["calls"]):
        discrete.append(f"calls:{len(candidate['calls'])}!={len(dense['calls'])}")
    for i, (calls_a, calls_b) in enumerate(zip(candidate["calls"], dense["calls"], strict=False)):
        if len(calls_a) != len(calls_b):
            discrete.append(f"call{i}.members:{len(calls_a)}!={len(calls_b)}")
        for k, (a, b) in enumerate(zip(calls_a, calls_b, strict=False)):
            where = f"call{i}.member{k}"
            for item in DISCRETE:
                if a[item] != b[item]:
                    discrete.append(f"{where}.{item}")
            if [math.isinf(v) for v in a["losses"]] != [math.isinf(v) for v in b["losses"]]:
                discrete.append(f"{where}.bounded")
            elif a["losses"]:
                gap("losses", _loss_gaps(a, b))
            gap("scales", _array_gap(a["scales"], b["scales"]))
            if a["c1"] != b["c1"]:
                if _tie(a, b):
                    ties.append(f"{where}.c1")
                    continue
                discrete.append(f"{where}.c1")
            gap("level", _scalar_gap(a["level"], b["level"]))
            gap("alpha", _array_gap(a["alpha"], b["alpha"]))
            gap("alpha_star", _array_gap(a["alpha_star"], b["alpha_star"]))
    rows_a, rows_b = candidate["rows"] or [], dense["rows"] or []
    if len(rows_a) != len(rows_b):
        discrete.append(f"rows:{len(rows_a)}!={len(rows_b)}")
    if not ties:
        for row_a, row_b in zip(rows_a, rows_b, strict=False):
            for field in sorted(set(row_a) | set(row_b)):
                x, y = row_a.get(field), row_b.get(field)
                if field in DERIVED or isinstance(x, (bool, np.bool_)):
                    continue
                if isinstance(x, (float, np.floating)) and isinstance(y, (float, np.floating)):
                    gap(f"row.{field}", _scalar_gap(float(x), float(y)))
                elif x != y:
                    discrete.append(f"row.{field}")
    return {"gaps": gaps, "discrete": sorted(set(discrete)), "ties": ties}


def _unsettled(outputs: dict[str, dict[str, Any]]) -> bool:
    return any(
        not (member["converged"] and member["selection_converged"])
        for calls in outputs["streamed"]["calls"]
        for member in calls
    )


def judge(outputs: dict[str, dict[str, Any]], candidates: Sequence[str]) -> dict[str, Any]:
    """The rule over one key's pipelines."""
    dense = outputs["dense"]
    references = [compare(outputs[name], dense) for name in REFERENCES[1:] if name in outputs]
    reference_gaps: dict[str, float] = {}
    reference_discrete: set[str] = set()
    for reference in references:
        reference_discrete |= set(reference["discrete"]) | set(reference["ties"])
        for name, value in reference["gaps"].items():
            reference_gaps[name] = max(reference_gaps.get(name, 0.0), value)
    verdict: dict[str, Any] = {
        "reference_gaps": reference_gaps,
        "reference_discrete": sorted(reference_discrete),
    }
    matches = True
    worst = 0.0
    for name in candidates:
        found = compare(outputs[name], dense)
        ratios = {
            gap: value / max(reference_gaps.get(gap, 0.0), FLOOR)
            for gap, value in found["gaps"].items()
        }
        suspects = [item for item in found["discrete"] if item not in reference_discrete]
        settled = [item for item in found["discrete"] if item in reference_discrete]
        broken = {gap: ratio for gap, ratio in ratios.items() if ratio > FACTOR}
        worst = max([worst, *ratios.values()])
        matches = matches and not broken and not suspects
        verdict[name] = {
            "gaps": found["gaps"],
            "ratios": ratios,
            "broken": broken,
            "suspects": suspects,
            "settled": settled,
            "ties": found["ties"],
        }
    verdict["match"] = matches
    verdict["worst_ratio"] = worst
    return verdict


def _branches(outputs: dict[str, dict[str, Any]]) -> list[str]:
    """The rare branches the streamed pipeline reached, for the coverage counts."""
    members = [m for calls in outputs["streamed"]["calls"] for m in calls]
    found = []
    if any(math.isinf(v) for m in members for v in m["losses"]):
        found.append("infinite_loss")
    if any(not (m["converged"] and m["selection_converged"]) for m in members):
        found.append("unsettled")
    if any(m["passes"] > 1 for m in members):
        found.append("appendix_passes")
    if outputs["streamed"]["error"]:
        found.append("error")
    return found


def run_task(task: Task) -> dict[str, Any]:
    """Fit one key through every pipeline and judge it."""
    install()
    draw, fit = _fitter(task)
    started = time.perf_counter()
    frame = draw()
    _STATE.tunings = set()
    outputs = {"streamed": _pipeline("streamed", frame, fit)}
    record: dict[str, Any] = {"task": task.name, "group": task.group, "commit": _head()}
    if not outputs["streamed"]["entered"] and outputs["streamed"]["error"] is None:
        record.update(direct=False, match=True, seconds=time.perf_counter() - started)
        return record
    candidates = ["streamed", "small"]
    if any(t.startswith("appendix") for t in _STATE.tunings):
        candidates.append("nocache")
    for name in [*candidates[1:], "dense", "permuted"]:
        outputs[name] = _pipeline(name, frame, fit)
    verdict = judge(outputs, candidates)
    if not verdict["match"] or _unsettled(outputs):
        outputs["reversed"] = _pipeline("reversed", frame, fit)
        verdict = judge(outputs, candidates)
        record["reversed"] = True
    record.update(
        direct=True,
        calls=len(outputs["streamed"]["calls"]),
        tunings=sorted(_STATE.tunings),
        branches=_branches(outputs),
        rows=outputs["streamed"]["rows"],
        errors={name: out["error"] for name, out in outputs.items() if out["error"]},
        seconds=time.perf_counter() - started,
        **verdict,
    )
    return record


# ------------------------------------------------------------------ the control


#: The control's keys: a binary arm under the theorem tuning, and two arms under the appendix
#: tuning (``riesz_direct``'s DL-point group fits D-sieve, C-fixed and D-appendix).
CONTROL_KEYS = (("riesz_weak_overlap", 1200), ("riesz_direct", 1200))
MUTATIONS = ("perturb", "reverse", "raise")


def control(output: Path) -> dict[str, Any]:
    """Run each mutation on the control keys; every one must fail to match."""
    install()
    found: dict[str, Any] = {}
    for study, position in CONTROL_KEYS:
        task = tasks(study)[position]
        for mutation in MUTATIONS:
            _STATE.mutation = mutation
            try:
                record = run_task(task)
            finally:
                _STATE.mutation = None
            arms = [name for name in ("streamed", "small", "nocache") if name in record]
            found[f"{study}:{mutation}"] = {
                "match": bool(record.get("match")),
                "direct": record.get("direct"),
                "worst_ratio": record.get("worst_ratio"),
                # Every candidate arm must fail on its own, so an override that stopped
                # reaching the solver shows.
                "arms": {
                    name: bool(record[name]["broken"] or record[name]["suspects"]) for name in arms
                },
            }
    caught = all(
        not entry["match"] and entry["arms"] and all(entry["arms"].values())
        for entry in found.values()
    )
    result = {"caught": caught, "mutations": found, **_environment()}
    output.mkdir(parents=True, exist_ok=True)
    (output / "control.json").write_text(json.dumps(_plain(result), indent=1))
    return result


# ------------------------------------------------------------------ shards


def _commit() -> tuple[str, bool]:
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    # Tracked files only: untracked scratch cannot change the library or the studies.
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return head, bool(dirty)


_HEAD: list[str] = []


def _head() -> str:
    """The commit, read once per process."""
    if not _HEAD:
        _HEAD.append(_commit()[0])
    return _HEAD[0]


def _environment() -> dict[str, Any]:
    import scipy

    return {
        "commit": _commit()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threads": {name: os.environ.get(name) for name in THREADS},
    }


def parse_shard(text: str) -> tuple[int, int]:
    index, count = (int(part) for part in text.split("/"))
    if not 1 <= index <= count:
        raise ValueError(f"shard {text} is not i/k with 1 <= i <= k")
    return index, count


def recorded(output: Path) -> set[str]:
    """The keys already recorded in ``output``; a crash record does not count."""
    found: set[str] = set()
    for record in records([output]):
        if "crash" not in record:
            found.add(record["task"])
    return found


def _worker(task: Task, output: str) -> str:
    flight = Path(output) / f"inflight-{os.getpid()}"
    flight.write_text(task.name)
    try:
        record = run_task(task)
    except Exception:
        record = {"task": task.name, "crash": traceback.format_exc()[-2000:], "match": False}
    path = Path(output) / f"records-{os.getpid()}.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(_plain(record)) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    flight.write_text("")
    return task.name


def shard(
    study: str, index: int, count: int, output: Path, jobs: int, replicates: int | None
) -> None:
    _, dirty = _commit()
    if dirty:
        raise SystemExit("refusing a changed tracked file: commit or stash first")
    output.mkdir(parents=True, exist_ok=True)
    header = output / "header.json"
    expected = {
        **_environment(),
        "study": study,
        "shard": [index, count],
        "replicates": replicates,
    }
    if header.exists():
        if json.loads(header.read_text()) != expected:
            raise SystemExit("this output directory was written by another commit, shard or setup")
    else:
        header.write_text(json.dumps(expected))
    checked = output / "control.json"
    if not checked.exists() or not json.loads(checked.read_text())["caught"]:
        result = control(output)
        if not result["caught"]:
            raise SystemExit(f"the mutation control was not caught: {result['mutations']}")
    done = recorded(output)
    chosen = [
        task
        for position, task in enumerate(tasks(study, replicates))
        if position % count == index - 1 and task.name not in done
    ]
    print(
        f"{study} shard {index}/{count}: {len(chosen)} keys to fit, {len(done)} recorded",
        flush=True,
    )
    finished = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as pool:
        for _ in pool.map(_worker, chosen, [str(output)] * len(chosen), chunksize=1):
            finished += 1
            if finished % 50 == 0:
                print(f"{finished} of {len(chosen)} {time.strftime('%H:%M:%S')}", flush=True)
    print("SHARD-DONE", flush=True)


def records(directories: Sequence[Path]) -> Iterator[dict[str, Any]]:
    for directory in directories:
        for path in sorted(Path(directory).glob("records-*.jsonl")):
            for line in path.read_text().splitlines():
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue  # a line cut off by a stop


def readout(seen: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The streamed rows against the committed ``replicates.parquet`` and
    ``property-replicates.parquet`` (estimate and standard error, ``1e-10``)."""
    import pandas as pd

    out: dict[str, Any] = {}
    by_study: dict[str, list[dict[str, Any]]] = {}
    for record in seen.values():
        if record.get("rows"):
            study, phase, _ = json.loads(record["task"])
            by_study.setdefault(study, []).extend(
                {**row, "_phase": phase} for row in record["rows"]
            )
    for study, rows in by_study.items():
        folder = ROOT / "tests" / "canonical" / study
        frames = {
            "primary": pd.read_parquet(folder / "replicates.parquet"),
            "property": pd.read_parquet(folder / "property-replicates.parquet"),
        }
        keys = {
            "primary": ["scenario", "replicate", "estimand"],
            "property": ["property", "cell", "replicate"],
        }
        compared = over = missing = 0
        worst = 0.0
        for phase in ("primary", "property"):
            committed = frames[phase].set_index(keys[phase])
            for row in (r for r in rows if r["_phase"] == phase):
                index = tuple(row.get(k) for k in keys[phase])
                if index not in committed.index:
                    missing += 1
                    continue
                stored = committed.loc[index]
                for field in ("estimate", "std_error"):
                    if field not in row:
                        continue
                    gap = _scalar_gap(float(row[field]), float(stored[field]))
                    compared += 1
                    worst = max(worst, gap)
                    over += gap > ROW_TOLERANCE
        out[study] = {"compared": compared, "over": over, "missing": missing, "worst": worst}
    return out


def summarize(directories: Sequence[Path]) -> dict[str, Any]:
    """Every shard's keys, matches, suspects, largest ratios, coverage and readout."""
    seen: dict[str, dict[str, Any]] = {}
    for record in records(directories):
        # A refit's record wins over a crash, whatever the file order.
        if record["task"] not in seen or "crash" in seen[record["task"]]:
            seen[record["task"]] = record
    direct = [r for r in seen.values() if r.get("direct")]
    failed = [r for r in seen.values() if not r.get("match")]
    worst: dict[str, float] = {}
    coverage: dict[str, dict[str, int]] = {}
    for record in direct:
        study = json.loads(record["task"])[0]
        cell = coverage.setdefault(f"{study}:{record.get('group')}", {})
        for item in [*record.get("tunings", []), *record.get("branches", [])]:
            cell[item] = cell.get(item, 0) + 1
        if record.get("reversed"):
            cell["reversed"] = cell.get("reversed", 0) + 1
        cell["keys"] = cell.get("keys", 0) + 1
        for name in ("streamed", "small", "nocache"):
            for gap, ratio in record.get(name, {}).get("ratios", {}).items():
                worst[f"{name}.{gap}"] = max(worst.get(f"{name}.{gap}", 0.0), ratio)
    return {
        "keys": len(seen),
        "direct": len(direct),
        "match": not failed,
        "mismatched": [r["task"] for r in failed][:50],
        "crashed": sum("crash" in r for r in seen.values()),
        "ties": sum(
            bool(r.get(n, {}).get("ties")) for r in direct for n in ("streamed", "small", "nocache")
        ),
        "settled": sum(
            bool(r.get(n, {}).get("settled"))
            for r in direct
            for n in ("streamed", "small", "nocache")
        ),
        "worst_ratio": worst,
        "coverage": coverage,
        "readout": readout(seen),
        "commits": sorted({r.get("commit", "") for r in seen.values()} - {""}),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("shard")
    one.add_argument("study", choices=STUDIES)
    one.add_argument("--shard", required=True)
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--jobs", type=int, default=1)
    one.add_argument("--replicates", type=int, default=None)
    check = commands.add_parser("control")
    check.add_argument("--output", type=Path, required=True)
    many = commands.add_parser("summarize")
    many.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "shard":
        index, count = parse_shard(args.shard)
        shard(args.study, index, count, args.output, args.jobs, args.replicates)
    elif args.command == "control":
        result = control(args.output)
        print(json.dumps(_plain(result), indent=1))
        if not result["caught"]:
            raise SystemExit(1)
    else:
        print(json.dumps(summarize(args.directories), indent=1))


if __name__ == "__main__":
    main()
