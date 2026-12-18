"""X141 part 2 C1: the streamed direct representer against the dense one, end to end.

``python -m tests.canonical.riesz_equivalence shard STUDY --shard i/k --output OUT [--jobs J]
[--limit L]`` fits every ``i - 1`` modulo ``k`` key of STUDY (``riesz_direct``,
``riesz_point``, ``riesz_regimen`` or ``riesz_weak_overlap``): its primary replicates
(``_sample`` and ``_primary`` of the study module) and its property draws (``_draw`` and
``_replication`` of its ``_properties`` module), in the declared seeds. Each key is fitted end to
end by several pipelines that differ only at the solver seam, the per-fold solve that returns
the members' :class:`~cleverly.riesz.min_distance.DirectFit` (``direct.fit_members`` on a point
treatment, ``longitudinal.fit_streamed`` at a regimen's node), and each pipeline's representers
feed its own targeting (``rows/X141/p2/plan.md`` section 5):

- ``streamed``: the candidate as shipped;
- ``small``: the candidate with 97 rows per block and the appendix block cache forbidden
  (``cleverly.riesz._moments._BLOCK_ROWS`` and ``_NO_CACHE``), which change no value;
- ``dense``: ``tests/unit/_riesz_dense.py``, main's dense solver, one member at a time on the
  materialized columns;
- ``permuted``: the dense solver on the rows in a fixed random permutation, with the units,
  the weights and both states permuted together; ``inner_assignment`` deals the folds over the
  sorted unit labels, so the folds are the same, which the hook asserts;
- ``reversed``: the dense solver on the reversed rows, run only on a key where some pipeline
  disagrees with ``dense`` or some solve stopped at its sweep limit; the reference gap is then
  the larger of the two permutations'.

A key whose ``streamed`` pipeline reaches the seam nowhere (an analytic arm alone) is recorded
as such and not fitted again.

Compared, per seam call and member (the calls of one key line up across pipelines): the chosen
``c1``, the grid's boundedness (which held-out losses are infinite), ``converged``,
``selection_converged``, the appendix passes, the inner sizes and the inner folds (discrete);
``alpha`` and ``alpha*`` on the training rows (gap ``max |d| / max |value|``) and the held-out
losses (gap ``|d| / (1 + |value|)``). Per row the replicate function returns: every float field
(gap ``|d| / (1 + |value|)``), every string and integer field (identical); booleans derived from
the floats (``covered``) are not compared. The warnings each pipeline raised (identical, as
category and message) and an error (the same class).

The rule: each ``streamed`` and ``small`` gap against ``dense`` is at most 4 times the larger
of the reference gap (``dense`` against ``permuted``, and ``reversed`` where it ran) and
``1e-12``. A discrete difference from ``dense`` is a defect suspect unless a reference
permutation differs from ``dense`` on the same item (a near tie the dense solver itself does
not settle); the record keeps both kinds. A key matches when no continuous gap breaks the rule
and every discrete difference is a reference-settled one.

Records are JSON lines in ``OUT``, one file per worker process, one line per key, written after
the key; a relaunch skips the recorded keys. The shard refuses a dirty tree, and each line names
the commit. ``python -m tests.canonical.riesz_equivalence summarize OUT [OUT ...]`` reads every
shard's records back and reports the keys, the matches, the suspects and the largest ratios.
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
PIPELINES = ("streamed", "small", "dense", "permuted")
CANDIDATES = ("streamed", "small")
FLOOR = 1e-12
FACTOR = 4.0
SMALL_BLOCK = 97
PERMUTATION_SEED = 20261218
#: Row fields derived from the compared floats.
DERIVED = frozenset({"covered"})


# ------------------------------------------------------------------ the seam


@dataclasses.dataclass
class _State:
    pipeline: str = "streamed"
    calls: list[list[dict[str, Any]]] = dataclasses.field(default_factory=list)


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


def _summary(fit: Any, columns: tuple[Any, Any]) -> dict[str, Any]:
    observed, intervened = columns
    return {
        "c1": float(fit.c1),
        "grid": [float(c) for c in fit.grid],
        "losses": [float(v) for v in fit.losses],
        "converged": bool(fit.converged),
        "selection_converged": bool(fit.selection_converged),
        "passes": int(fit.passes),
        "inner_sizes": [int(v) for v in fit.inner_sizes],
        "inner_folds": None if fit.inner_folds is None else np.asarray(fit.inner_folds).tolist(),
        "alpha": fit.predict(observed),
        "alpha_star": fit.predict(intervened),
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
                raise AssertionError("a permuted run's inner folds differ from the original's")
            fit = dataclasses.replace(fit, inner_folds=back)
        fits.append(fit)
    if cv:
        # The streamed solver draws the inner folds from ``rng`` once.
        inner_assignment(u, settings["inner_folds"], rng)
    _STATE.calls.append([_summary(fit, columns[k]) for k, fit in enumerate(fits)])
    return fits


def _members(source: Any, weights: Any, units: Any, **kwargs: Any) -> list[Any]:
    from cleverly.riesz import _moments

    rng = kwargs.pop("rng")
    where = kwargs.pop("where")
    if _STATE.pipeline in ("dense", "permuted", "reversed"):
        return _dense(source, weights, units, rng, where, kwargs)
    original = _ORIGINAL["fit_members"]
    if _STATE.pipeline == "small":
        saved = (_moments._BLOCK_ROWS, _moments._NO_CACHE)
        _moments._BLOCK_ROWS, _moments._NO_CACHE = SMALL_BLOCK, True
        try:
            fits = original(source, weights, units, rng=rng, where=where, **kwargs)
        finally:
            _moments._BLOCK_ROWS, _moments._NO_CACHE = saved
    else:
        fits = original(source, weights, units, rng=rng, where=where, **kwargs)
    columns, _ = _materialize(source, False)
    _STATE.calls.append([_summary(fit, columns[k]) for k, fit in enumerate(fits)])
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
    _ORIGINAL["fit_streamed"] = longitudinal.fit_streamed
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
        return json.dumps([self.study, self.phase, _plain(self.key)])


def _plain(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _modules(study: str) -> tuple[Any, Any]:
    return (
        importlib.import_module(f"tests.studies.{study}"),
        importlib.import_module(f"tests.studies.{study}_properties"),
    )


def tasks(study: str, limit: int | None = None) -> list[Task]:
    """Every primary replicate and property draw of ``study``, in a fixed order."""
    module, properties = _modules(study)
    record = module.STUDY
    primary = [
        Task(study, "primary", (scenario, r, int(module.PRIMARY_N)))
        for scenario in record.scenarios
        for r in range(int(module.PRIMARY_REPLICATES))
    ]
    replicates = int(getattr(properties, "REPLICATES", module.PROPERTY_REPLICATES))
    drawn = [Task(study, "property", key) for key in properties._payloads(record, replicates)]
    found = primary + drawn
    return found if limit is None else found[:limit]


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
    out: dict[str, Any] = {"rows": None, "error": None, "warnings": []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out["rows"] = fit(frame.copy())
        except Exception as error:
            out["error"] = type(error).__name__
            out["message"] = str(error)[:300]
    out["warnings"] = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
    out["calls"] = _STATE.calls
    _STATE.pipeline, _STATE.calls = "streamed", []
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
    if math.isinf(left) or math.isinf(right) or math.isnan(left) or math.isnan(right):
        same = (math.isnan(left) and math.isnan(right)) or left == right
        return 0.0 if same else math.inf
    return abs(left - right) / (1.0 + abs(right))


DISCRETE = ("c1", "converged", "selection_converged", "passes", "inner_sizes", "inner_folds")


def compare(candidate: dict[str, Any], dense: dict[str, Any]) -> dict[str, Any]:
    """The gaps and discrete differences of one pipeline against ``dense``."""
    gaps: dict[str, float] = {}
    discrete: list[str] = []

    def gap(name: str, value: float) -> None:
        gaps[name] = max(gaps.get(name, 0.0), value)

    if (candidate["error"] is None) != (dense["error"] is None) or candidate["error"] != dense[
        "error"
    ]:
        discrete.append(f"error:{candidate['error']}!={dense['error']}")
    if candidate["warnings"] != dense["warnings"]:
        discrete.append("warnings")
    if len(candidate["calls"]) != len(dense["calls"]):
        discrete.append(f"calls:{len(candidate['calls'])}!={len(dense['calls'])}")
    for i, (calls_a, calls_b) in enumerate(zip(candidate["calls"], dense["calls"], strict=False)):
        for k, (a, b) in enumerate(zip(calls_a, calls_b, strict=False)):
            where = f"call{i}.member{k}"
            for item in DISCRETE:
                if a[item] != b[item]:
                    discrete.append(f"{where}.{item}")
            bounded_a = [math.isinf(v) for v in a["losses"]]
            bounded_b = [math.isinf(v) for v in b["losses"]]
            if bounded_a != bounded_b:
                discrete.append(f"{where}.bounded")
            elif a["losses"]:
                gap(
                    "losses",
                    max(_scalar_gap(x, y) for x, y in zip(a["losses"], b["losses"], strict=True)),
                )
            gap("alpha", _array_gap(a["alpha"], b["alpha"]))
            gap("alpha_star", _array_gap(a["alpha_star"], b["alpha_star"]))
    rows_a, rows_b = candidate["rows"] or [], dense["rows"] or []
    if len(rows_a) != len(rows_b):
        discrete.append(f"rows:{len(rows_a)}!={len(rows_b)}")
    for row_a, row_b in zip(rows_a, rows_b, strict=False):
        for field in sorted(set(row_a) | set(row_b)):
            x, y = row_a.get(field), row_b.get(field)
            if field in DERIVED or isinstance(x, bool) or isinstance(y, bool):
                continue
            if isinstance(x, (float, np.floating)) and isinstance(y, (float, np.floating)):
                gap(f"row.{field}", _scalar_gap(float(x), float(y)))
            elif x != y:
                discrete.append(f"row.{field}")
    return {"gaps": gaps, "discrete": sorted(set(discrete))}


def _unsettled(outputs: dict[str, dict[str, Any]]) -> bool:
    return any(
        not (member["converged"] and member["selection_converged"])
        for calls in outputs["streamed"]["calls"]
        for member in calls
    )


def judge(outputs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The rule over one key's pipelines."""
    dense = outputs["dense"]
    references = [
        compare(outputs[name], dense) for name in ("permuted", "reversed") if name in outputs
    ]
    reference_gaps: dict[str, float] = {}
    reference_discrete: set[str] = set()
    for reference in references:
        reference_discrete |= set(reference["discrete"])
        for name, value in reference["gaps"].items():
            reference_gaps[name] = max(reference_gaps.get(name, 0.0), value)
    verdict: dict[str, Any] = {
        "reference_gaps": reference_gaps,
        "reference_discrete": sorted(reference_discrete),
    }
    matches = True
    worst = 0.0
    for name in CANDIDATES:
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
        }
    verdict["match"] = matches
    verdict["worst_ratio"] = worst
    return verdict


def run_task(task: Task) -> dict[str, Any]:
    """Fit one key through every pipeline and judge it."""
    install()
    draw, fit = _fitter(task)
    started = time.perf_counter()
    frame = draw()
    outputs = {"streamed": _pipeline("streamed", frame, fit)}
    record: dict[str, Any] = {"task": task.name, "commit": _commit()[0]}
    if not outputs["streamed"]["calls"]:
        record.update(direct=False, match=True, seconds=time.perf_counter() - started)
        return record
    for name in PIPELINES[1:]:
        outputs[name] = _pipeline(name, frame, fit)
    verdict = judge(outputs)
    if not verdict["match"] or _unsettled(outputs):
        outputs["reversed"] = _pipeline("reversed", frame, fit)
        verdict = judge(outputs)
        record["reversed"] = True
    record.update(
        direct=True,
        calls=len(outputs["streamed"]["calls"]),
        rows=_plain_rows(outputs["streamed"]["rows"]),
        errors={name: out["error"] for name, out in outputs.items() if out["error"]},
        seconds=time.perf_counter() - started,
        **verdict,
    )
    return record


def _plain_rows(rows: Any) -> Any:
    if rows is None:
        return None
    return [{k: _plain(v) for k, v in row.items()} for row in rows]


# ------------------------------------------------------------------ shards


def _commit() -> tuple[str, bool]:
    head = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return head, bool(dirty)


def parse_shard(text: str) -> tuple[int, int]:
    index, count = (int(part) for part in text.split("/"))
    if not 1 <= index <= count:
        raise ValueError(f"shard {text} is not i/k with 1 <= i <= k")
    return index, count


def recorded(output: Path) -> set[str]:
    """The keys already recorded in ``output``."""
    found: set[str] = set()
    for path in sorted(output.glob("records-*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                try:
                    found.add(json.loads(line)["task"])
                except (json.JSONDecodeError, KeyError):
                    continue  # a line cut off by a stop
    return found


def _worker(task: Task, output: str) -> str:
    try:
        record = run_task(task)
    except Exception:
        record = {"task": task.name, "crash": traceback.format_exc()[-2000:], "match": False}
    path = Path(output) / f"records-{os.getpid()}.jsonl"
    with path.open("a") as handle:
        handle.write(json.dumps(record, default=_plain) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return task.name


def shard(study: str, index: int, count: int, output: Path, jobs: int, limit: int | None) -> None:
    head, dirty = _commit()
    if dirty:
        raise SystemExit("refusing a dirty tree: commit or stash first")
    output.mkdir(parents=True, exist_ok=True)
    header = output / "header.json"
    if header.exists():
        if json.loads(header.read_text())["commit"] != head:
            raise SystemExit("this output directory was written by another commit")
    else:
        header.write_text(json.dumps({"commit": head, "study": study, "shard": [index, count]}))
    done = recorded(output)
    chosen = [
        task
        for position, task in enumerate(tasks(study, limit))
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
                        continue


def summarize(directories: Sequence[Path]) -> dict[str, Any]:
    """Every shard's keys, matches, suspects and largest ratios."""
    seen: dict[str, dict[str, Any]] = {}
    for record in records(directories):
        seen[record["task"]] = record
    direct = [r for r in seen.values() if r.get("direct")]
    failed = [r for r in seen.values() if not r.get("match")]
    worst: dict[str, float] = {}
    for record in direct:
        for name in CANDIDATES:
            for gap, ratio in record.get(name, {}).get("ratios", {}).items():
                worst[f"{name}.{gap}"] = max(worst.get(f"{name}.{gap}", 0.0), ratio)
    return {
        "keys": len(seen),
        "direct": len(direct),
        "match": not failed,
        "mismatched": [r["task"] for r in failed][:50],
        "crashed": sum("crash" in r for r in seen.values()),
        "reversed": sum(bool(r.get("reversed")) for r in direct),
        "settled": sum(bool(r.get(name, {}).get("settled")) for r in direct for name in CANDIDATES),
        "worst_ratio": worst,
        "commits": sorted({r.get("commit", "") for r in seen.values()}),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("shard")
    one.add_argument("study", choices=STUDIES)
    one.add_argument("--shard", required=True)
    one.add_argument("--output", type=Path, required=True)
    one.add_argument("--jobs", type=int, default=1)
    one.add_argument("--limit", type=int, default=None, help="the first L keys only (smokes)")
    many = commands.add_parser("summarize")
    many.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args(argv)
    if args.command == "shard":
        index, count = parse_shard(args.shard)
        shard(args.study, index, count, args.output, args.jobs, args.limit)
    else:
        print(json.dumps(summarize(args.directories), indent=1))


if __name__ == "__main__":
    main()
