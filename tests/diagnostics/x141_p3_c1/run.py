"""X141 part 3, C1: fit blip-projection replicates on the kron path and on the stacked one.

``python -m tests.diagnostics.x141_p3_c1.run fit --out DIR [--replicates 100] [--shard i/k]
[--jobs J] [--keys SCENE ...]`` fits each key twice and appends one JSON line per key to
``DIR/records-<pid>.jsonl``; it skips the keys already recorded in ``DIR``, so a rerun resumes.
``python -m tests.diagnostics.x141_p3_c1.run summarize DIR [DIR ...]`` reads the records back
and prints the verdict. ``... smoke --out DIR`` times one key of each scene on both paths, the
brief's cost input.

The keys (``rows/X141/p3/plan.md`` section 5) are the first replicates of the ``blip_projection``
scenes ``q_cf``, ``d_pi``, ``d_r`` and ``n_sl`` (their ``property`` streams), and of the
``blip_projection_ladder`` primary ``l_1000`` (its record's replicate seed). Every one runs
the censored pre-node stage through ``_prefix.solve_stacked``.

Each key is fitted twice in one process:

1. **kron**: ``_prefix.solve_stacked`` is replaced by ``tests/unit/_prefix_kron.solve_kron``,
   the indicator design through ``solve_fluctuation``, as main fitted it. Each solve records a
   digest of its inputs.
2. **stacked**: the shipped path. Beside every solve the hook also runs, on the same inputs:
   the traced stacked solve (``traced.py``; it must equal the shipped result bit for bit,
   ``fidelity``), the traced kron solve, and the kron solve with the components' order
   reversed (the kron path's own rounding gap). It returns the shipped result.

**Solve level.** ``epsilon`` and the targeted values match when their gap, the largest entry gap
over the largest entry, is at most ``4 * max(self_gap, 1e-12)``, where ``self_gap`` is the
kron path's gap against its reversed-order solve. ``n_iter``, ``converged`` and ``failure``
match exactly. When a decision differs between the traced kron and stacked solves, the first
differing decision is a **near tie** when the kron path's statistic lies within its band of the
threshold: ``|statistic - threshold| <= max(4 |kron - stacked|, 1e-12 |threshold|)``, the gap
taken between the two paths' statistics at that decision. The outer decisions (the relative
score of ``trace`` against ``tol``, and ``max|step|`` against ``tol`` after an inner solve that
converged) and ``_classify``'s (``max|epsilon|`` against ``_SEPARATION_EPSILON``, the pinned
share against 0.01) are read the same way. A solve with a differing decision that is not a near
tie mismatches; so does a solve whose values miss the rule without a near tie.

**Fit level.** The two fits' estimates, standard errors and interval ends are compared field by
field over every coefficient of every fit, as the largest gap over the largest entry. They match
when the gap is at most ``1e-12``. When it is larger, a third fit runs with every solve on the
reversed-order kron path, and the rule becomes ``4 * max(fit_self_gap, 1e-12)``, the kron fit's
gap against that one. The two fits' solves must agree in number, and each solve's initial
fit, loss and mask (which the path cannot move) bit for bit: a difference means the learners
are not reproducible, which is reported and fails the key. The outcome a solve fluctuates is the
later node's targeted value, which the path does move; its gap is recorded and must lie within
``4 * 1e-12``. A key with a recorded near tie is reported
with its gaps and not held to the fit rule.

The run matches when every key was recorded, no key raised on one path only, no solve or fit
mismatched, every solve's fidelity held, and at most 1% of keys carry a near tie (more is
reported as a finding, not a failure).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
TOLERANCE = 1e-12
FACTOR = 4.0
TIE_SHARE = 0.01
#: ``(study, scene)``: the main study's property scenes and the ladder's primary.
SCENES = (
    ("blip_projection", "q_cf"),
    ("blip_projection", "d_pi"),
    ("blip_projection", "d_r"),
    ("blip_projection", "n_sl"),
    ("blip_projection_ladder", "l_1000"),
)
WRITE_ATTEMPTS = 10


def module_hashes() -> dict[str, str]:
    """The sha256 of this harness, its traced copies and the kron reference."""
    paths = (HERE, HERE.with_name("traced.py"), ROOT / "tests" / "unit" / "_prefix_kron.py")
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }


# ------------------------------------------------------------------------------------ gaps


def gap(left: Any, right: Any) -> float | None:
    """The largest entry gap over the largest entry of ``right``; ``None`` for a shape mismatch."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape:
        return None
    if not left.size:
        return 0.0
    both_nan = np.isnan(left) & np.isnan(right)
    if np.any(np.isnan(left) ^ np.isnan(right)):
        return float("inf")
    left, right = np.where(both_nan, 0.0, left), np.where(both_nan, 0.0, right)
    scale = float(np.max(np.abs(right)))
    return float(np.max(np.abs(left - right))) / (scale if scale > 0.0 else 1.0)


def bound(self_gap: float) -> float:
    return FACTOR * max(self_gap, TOLERANCE)


# ------------------------------------------------------------------------------- decisions


def _outer_events(fluctuation: Any, steps: list[tuple[float, bool]], tol: float) -> list[tuple]:
    """The outer loop's decisions: each iteration's relative score against ``tol``, and its
    ``max|step|`` against ``tol`` when the inner solve converged."""
    events = []
    for index, value in enumerate(fluctuation.trace[1:]):
        events.append(("score", index, 0, 0, float(value), tol, bool(value <= tol)))
        if index < len(steps) and steps[index][1]:
            moved = steps[index][0]
            events.append(("outer_step", index, 0, 0, moved, tol, bool(moved <= tol)))
    return events


def _classify_events(fluctuation: Any, mask: np.ndarray, alpha: float) -> list[tuple]:
    """``_classify``'s endpoint tests, on a solve that did not converge."""
    from cleverly.fluctuation import iterative

    if fluctuation.converged:
        return []
    epsilon = np.asarray(fluctuation.epsilon, dtype=float)
    largest = float(np.max(np.abs(epsilon))) if epsilon.size else 0.0
    separation = iterative._SEPARATION_EPSILON
    edge = 1.0 - alpha
    scored = np.asarray(fluctuation.targeted.observed, dtype=float)[mask]
    pinned = float(np.mean((scored <= edge * 1.000001) | (scored >= alpha * 0.999999)))
    return [
        ("separation", -1, 0, 0, largest, separation, bool(largest >= separation)),
        ("pinned", -1, 0, 0, pinned, 0.01, bool(pinned > 0.01)),
    ]


def first_difference(kron: list[tuple], stacked: list[tuple]) -> dict[str, Any] | None:
    """The first decision that differs between the two paths, read as a near tie or not.

    Events align by position. Two events at one position must be the same decision point
    (kind, outer, inner, trial); a position past either list's end, or two different points,
    is a divergence with no near tie (an earlier decision would have had to differ first).
    """
    for index in range(max(len(kron), len(stacked))):
        if index >= len(kron) or index >= len(stacked):
            return {"index": index, "kind": "length", "near_tie": False}
        k, s = kron[index], stacked[index]
        if k[:4] != s[:4]:
            return {
                "index": index,
                "kind": "point",
                "kron": k[:4],
                "stacked": s[:4],
                "near_tie": False,
            }
        if k[6] != s[6]:
            statistic, other, threshold = k[4], s[4], k[5]
            band = max(FACTOR * abs(statistic - other), TOLERANCE * abs(threshold))
            return {
                "index": index,
                "kind": k[0],
                "where": k[1:4],
                "kron": statistic,
                "stacked": other,
                "threshold": threshold,
                "band": band,
                "distance": abs(statistic - threshold),
                "near_tie": bool(abs(statistic - threshold) <= band),
            }
    return None


# ------------------------------------------------------------------------------------ hooks


_STATE: dict[str, Any] = {"solves": [], "digests": []}


def _digest(*arrays: Any) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(np.asarray(array))
        digest.update(str(value.dtype).encode() + str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()[:24]


@contextlib.contextmanager
def _patched(owner: Any, name: str, value: Any) -> Iterator[None]:
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


def _traced(solver: Any, owner: Any, name: str, replacement: Any, *args: Any, **options: Any):
    """Run ``solver`` with ``owner.name`` replaced by the traced copy; return the result, the
    inner events and each inner call's ``(max|step|, converged)``."""
    from tests.diagnostics.x141_p3_c1 import traced

    steps: list[tuple[float, bool]] = []

    def recording(*inner_args: Any, **inner_options: Any):
        step, converged, detail = replacement(*inner_args, **inner_options)
        moved = float(np.max(np.abs(step))) if np.size(step) else 0.0
        steps.append((moved, bool(converged)))
        return step, converged, detail

    traced.EVENTS.clear()
    traced._OUTER["index"] = -1
    with _patched(owner, name, recording), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = solver(*args, **options)
    events = [
        (e.kind, e.outer, e.inner, e.trial, e.statistic, e.threshold, e.decision)
        for e in traced.EVENTS
    ]
    return result, events, steps


def _same(left: Any, right: Any) -> bool:
    """Bit-identical fluctuation results (the traced copy against the shipped one)."""
    return (
        np.array_equal(left.epsilon, right.epsilon)
        and np.array_equal(left.targeted.observed, right.targeted.observed)
        and left.n_iter == right.n_iter
        and left.converged == right.converged
        and left.failure == right.failure
        and tuple(left.trace) == tuple(right.trace)
    )


def _reversed_kron(outcome, initial, loss, observed, names, **options):
    """The kron solve with the components in reverse order, returned in the original order."""
    from tests.unit._prefix_kron import solve_kron

    r, n = np.shape(outcome)
    fit = solve_kron(outcome[::-1], initial[::-1], loss, observed, tuple(names)[::-1], **options)
    targeted = np.asarray(fit.targeted.observed, dtype=float).reshape(r, n)[::-1].reshape(-1)
    return np.asarray(fit.epsilon, dtype=float)[::-1], targeted


def kron_solve(outcome, initial, loss, observed, names, **options):
    """The kron fit's ``solve_stacked``: the kron reference, its inputs digested."""
    from tests.unit._prefix_kron import solve_kron

    _STATE["digests"].append((_digest(initial, loss, observed), np.array(outcome, dtype=float)))
    return solve_kron(outcome, initial, loss, observed, names, **options)


def reversed_solve(outcome, initial, loss, observed, names, **options):
    """The third fit's ``solve_stacked``: the reversed-order kron solve."""
    import dataclasses

    from cleverly.fluctuation.iterative import InitialFit
    from tests.unit._prefix_kron import solve_kron

    r, n = np.shape(outcome)
    fit = solve_kron(outcome[::-1], initial[::-1], loss, observed, tuple(names)[::-1], **options)
    targeted = np.asarray(fit.targeted.observed, dtype=float).reshape(r, n)[::-1].reshape(-1)
    return dataclasses.replace(
        fit,
        epsilon=np.asarray(fit.epsilon, dtype=float)[::-1],
        targeted=InitialFit(targeted, {0.0: targeted}),
        names=tuple(names),
    )


def stacked_solve(outcome, initial, loss, observed, names, **options):
    """The stacked fit's ``solve_stacked``: the shipped solve, compared with the kron one."""
    from cleverly.fluctuation import _stacked, iterative
    from tests.diagnostics.x141_p3_c1 import traced
    from tests.unit._prefix_kron import solve_kron

    _STATE["digests"].append((_digest(initial, loss, observed), np.array(outcome, dtype=float)))
    shipped = _stacked.solve_stacked(outcome, initial, loss, observed, names, **options)
    quiet = {**options, "warn": False}
    copy, stacked_events, stacked_steps = _traced(
        _stacked.solve_stacked,
        _stacked,
        "_newton",
        traced.traced_newton,
        outcome,
        initial,
        loss,
        observed,
        names,
        **quiet,
    )
    kron, kron_events, kron_steps = _traced(
        solve_kron,
        iterative,
        "_newton_logistic",
        traced.traced_newton_logistic,
        outcome,
        initial,
        loss,
        observed,
        names,
        **options,
    )
    tol = float(options.get("tol", 1e-10))
    alpha = float(options.get("alpha", 0.9995))
    mask = np.tile(np.asarray(observed, dtype=bool), np.shape(outcome)[0])
    kron_all = (
        kron_events + _outer_events(kron, kron_steps, tol) + _classify_events(kron, mask, alpha)
    )
    stacked_all = (
        stacked_events
        + _outer_events(copy, stacked_steps, tol)
        + _classify_events(copy, mask, alpha)
    )
    reversed_epsilon, reversed_targeted = _reversed_kron(
        outcome, initial, loss, observed, names, **quiet
    )
    self_epsilon = gap(reversed_epsilon, kron.epsilon)
    self_targeted = gap(reversed_targeted, kron.targeted.observed)
    epsilon_gap = gap(shipped.epsilon, kron.epsilon)
    targeted_gap = gap(shipped.targeted.observed, kron.targeted.observed)
    values = (
        epsilon_gap is not None
        and targeted_gap is not None
        and epsilon_gap <= bound(self_epsilon or 0.0)
        and targeted_gap <= bound(self_targeted or 0.0)
    )
    decisions = (
        shipped.n_iter == kron.n_iter
        and shipped.converged == kron.converged
        and shipped.failure == kron.failure
    )
    # The decision sequences, in one order: inner events by position, then the outer ones.
    difference = first_difference(sorted(kron_all, key=_order), sorted(stacked_all, key=_order))
    near_tie = bool(difference and difference["near_tie"])
    _STATE["solves"].append(
        {
            "names": list(names)[:1],
            "r": int(np.shape(outcome)[0]),
            "n": int(np.shape(outcome)[1]),
            "fidelity": _same(copy, shipped),
            "epsilon_gap": epsilon_gap,
            "targeted_gap": targeted_gap,
            "self_epsilon": self_epsilon,
            "self_targeted": self_targeted,
            "values": bool(values),
            "decisions": bool(decisions),
            "n_iter": [kron.n_iter, shipped.n_iter],
            "converged": [kron.converged, shipped.converged],
            "failure": [kron.failure, shipped.failure],
            "difference": difference,
            "near_tie": near_tie,
            "match": bool((values and decisions and difference is None) or near_tie),
            "closest": _closest(kron_all),
        }
    )
    return shipped


def _order(event: tuple) -> tuple:
    """Inner events by outer iteration, then the outer decisions of that iteration, then the
    endpoint tests (outer -1 sorts last)."""
    kind, outer, inner, trial = event[:4]
    rank = {"gradient": 0, "condition": 0, "search": 0, "step": 0, "score": 1, "outer_step": 2}
    return (outer if outer >= 0 else 10**9, rank.get(kind, 3), inner, trial)


def _closest(events: list[tuple]) -> dict[str, Any] | None:
    """The kron decision nearest its threshold, relative to the threshold's scale: a tie
    statistic for the summary."""
    best = None
    for event in events:
        statistic, threshold = event[4], event[5]
        if not np.isfinite(statistic):
            continue
        distance = abs(statistic - threshold) / max(abs(threshold), 1e-300)
        if best is None or distance < best[0]:
            best = (distance, event)
    if best is None:
        return None
    return {"kind": best[1][0], "relative_distance": best[0]}


# -------------------------------------------------------------------------------------- fits


def _fit(study: str, scene: str, replicate: int) -> dict[str, Any]:
    """Fit the key's fits on the current ``_prefix.solve_stacked``: {fit: {coef: fields}}."""
    from tests.studies import blip_projection as main
    from tests.studies.evidence.schema import reported_inference
    from tests.studies.evidence.seeds import replicate_seed

    spec = main.SCENES[scene]
    if study == "blip_projection_ladder":
        from tests.studies import blip_projection_ladder as ladder

        frame, _ = ladder.PRIMARY.draw((scene, replicate, spec.n))
        seed = replicate_seed(ladder.STUDY, scene, replicate)
        fits = spec.fits[:1]
    else:
        frame = main.draw(scene, replicate, "property")
        seed = main.fit_seed(scene, replicate, "property")
        fits = tuple(f for f in spec.fits if not main.FITS[f].structural)
    out: dict[str, Any] = {}
    for name in fits:
        result = main.run_fit(main.FITS[name], spec.law, frame, seed)
        fields = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for coefficient in result:
                estimate = result[coefficient]
                se, low, high = reported_inference(estimate)
                fields[coefficient] = [float(estimate.psi), float(se), float(low), float(high)]
        out[name] = fields
    return out


def _fit_gap(left: dict[str, Any], right: dict[str, Any]) -> float | None:
    """The largest field gap over the two fits, field by field (estimate, SE, low, high)."""
    if left.keys() != right.keys() or any(left[f].keys() != right[f].keys() for f in left):
        return None
    worst = 0.0
    for fit in left:
        names = sorted(left[fit])
        a = np.array([left[fit][c] for c in names])
        b = np.array([right[fit][c] for c in names])
        for column in range(a.shape[1]):
            value = gap(a[:, column], b[:, column])
            if value is None:
                return None
            worst = max(worst, value)
    return worst


def run_key(study: str, scene: str, replicate: int) -> dict[str, Any]:
    """Both fits of one key, and their comparison."""
    from cleverly.longitudinal import _prefix

    record: dict[str, Any] = {"study": study, "scene": scene, "replicate": replicate}
    fits: dict[str, Any] = {}
    digests: dict[str, list[Any]] = {}
    errors: dict[str, str | None] = {}
    seconds: dict[str, float] = {}
    for path, solver in (("kron", kron_solve), ("stacked", stacked_solve)):
        _STATE["digests"] = []
        _STATE["solves"] = []
        start = time.perf_counter()
        try:
            with _patched(_prefix, "solve_stacked", solver):
                fits[path] = _fit(study, scene, replicate)
            errors[path] = None
        except Exception as error:
            fits[path] = None
            errors[path] = f"{type(error).__name__}: {error}"[:500]
        seconds[path] = time.perf_counter() - start
        digests[path] = list(_STATE["digests"])
    solves = list(_STATE["solves"])
    record |= {"seconds": seconds, "errors": errors, "solves": solves}
    pairs = list(zip(digests["kron"], digests["stacked"], strict=False))
    outcome_gaps = [gap(s[1], k[1]) for k, s in pairs]
    record["outcome_gap"] = max(
        (g if g is not None else float("inf") for g in outcome_gaps), default=0.0
    )
    record["inputs_agree"] = bool(
        len(digests["kron"]) == len(digests["stacked"])
        and all(k[0] == s[0] for k, s in pairs)
        and record["outcome_gap"] <= bound(0.0)
    )
    record["n_solves"] = len(digests["stacked"])
    near_tie = any(s["near_tie"] for s in solves)
    record["near_tie"] = near_tie
    if errors["kron"] or errors["stacked"]:
        same = (errors["kron"] or "").split(":")[0] == (errors["stacked"] or "").split(":")[0]
        record |= {"fit_gap": None, "fit_bound": None, "fit_match": bool(same and errors["kron"])}
    else:
        fit_gap = _fit_gap(fits["kron"], fits["stacked"])
        fit_bound = TOLERANCE
        if fit_gap is None or fit_gap > TOLERANCE:
            _STATE["digests"] = []
            with _patched(_prefix, "solve_stacked", reversed_solve):
                reversed_fit = _fit(study, scene, replicate)
            fit_bound = bound(_fit_gap(reversed_fit, fits["kron"]) or 0.0)
            record["fit_self_gap"] = _fit_gap(reversed_fit, fits["kron"])
        record |= {
            "fit_gap": fit_gap,
            "fit_bound": fit_bound,
            "fit_match": bool(fit_gap is not None and fit_gap <= fit_bound),
        }
    record["solve_match"] = all(s["match"] for s in solves)
    record["fidelity"] = all(s["fidelity"] for s in solves)
    record["match"] = bool(
        record["inputs_agree"]
        and record["fidelity"]
        and record["solve_match"]
        and (record["fit_match"] or near_tie)
        and record["n_solves"] > 0
    )
    return record


# ------------------------------------------------------------------------------------ driver


def keys(replicates: int, scenes: Sequence[str] | None = None) -> list[tuple[str, str, int]]:
    chosen = [(s, c) for s, c in SCENES if scenes is None or c in scenes]
    return [(study, scene, r) for study, scene in chosen for r in range(replicates)]


def _recorded(directory: Path) -> set[tuple[str, str, int]]:
    done = set()
    for path in directory.glob("records-*.jsonl"):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((row["study"], row["scene"], int(row["replicate"])))
    return done


def _write(directory: Path, record: dict[str, Any]) -> None:
    path = directory / f"records-{os.getpid()}.jsonl"
    line = json.dumps(record, default=_json) + "\n"
    for attempt in range(WRITE_ATTEMPTS):
        try:
            with path.open("a") as handle:
                handle.write(line)
            return
        except OSError:
            if attempt == WRITE_ATTEMPTS - 1:
                raise
            time.sleep(0.5)


def _json(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(type(value))


def _work(payload: tuple[str, str, str, int]) -> str:
    out, study, scene, replicate = payload
    record = run_key(study, scene, replicate)
    _write(Path(out), record)
    return f"{scene}/{replicate} match={record['match']} {record['seconds']}"


def fit(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = keys(args.replicates, args.keys)
    index, total = (int(x) for x in args.shard.split("/"))
    chosen = [k for position, k in enumerate(chosen) if position % total == index - 1]
    done = _recorded(out)
    todo = [k for k in chosen if k not in done]
    (out / f"run-{os.getpid()}.json").write_text(
        json.dumps({"hashes": module_hashes(), "keys": len(chosen), "todo": len(todo)}, indent=1)
    )
    print(f"{len(chosen)} keys, {len(todo)} to fit", flush=True)
    payloads = [(str(out), *k) for k in todo]
    if args.jobs <= 1:
        for payload in payloads:
            print(_work(payload), flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for line in pool.map(_work, payloads):
                print(line, flush=True)


def summarize(directories: Sequence[str], replicates: int) -> dict[str, Any]:
    rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for directory in directories:
        for path in Path(directory).glob("records-*.jsonl"):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                rows[(row["study"], row["scene"], int(row["replicate"]))] = row
    expected = keys(replicates)
    missing = [k for k in expected if k not in rows]
    present = [rows[k] for k in expected if k in rows]
    ties = sum(r["near_tie"] for r in present)
    solves = [s for r in present for s in r["solves"]]
    summary = {
        "expected": len(expected),
        "recorded": len(present),
        "missing": len(missing),
        "mismatched": [(r["scene"], r["replicate"]) for r in present if not r["match"]],
        "near_tie_keys": ties,
        "near_tie_share": ties / max(len(present), 1),
        "solves": len(solves),
        "fidelity_failures": sum(not s["fidelity"] for s in solves),
        "largest_epsilon_gap": max((s["epsilon_gap"] or 0.0 for s in solves), default=0.0),
        "largest_targeted_gap": max((s["targeted_gap"] or 0.0 for s in solves), default=0.0),
        "largest_fit_gap": max((r["fit_gap"] or 0.0 for r in present), default=0.0),
        "third_fits": sum("fit_self_gap" in r for r in present),
        "one_path_errors": sum(
            bool(r["errors"]["kron"]) != bool(r["errors"]["stacked"]) for r in present
        ),
        "seconds": {path: sum(r["seconds"][path] for r in present) for path in ("kron", "stacked")},
    }
    summary["tie_finding"] = summary["near_tie_share"] > TIE_SHARE
    summary["match"] = (
        not missing and not summary["mismatched"] and summary["fidelity_failures"] == 0
    )
    return summary


def smoke(args: argparse.Namespace) -> None:
    """One key of each scene on both paths, timed: the brief's cost input."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for study, scene in SCENES:
        record = run_key(study, scene, 0)
        _write(out, record)
        print(
            scene,
            record["seconds"],
            "match",
            record["match"],
            "solves",
            record["n_solves"],
            flush=True,
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("fit")
    run.add_argument("--out", required=True)
    run.add_argument("--replicates", type=int, default=100)
    run.add_argument("--shard", default="1/1")
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--keys", nargs="*", default=None)
    read = commands.add_parser("summarize")
    read.add_argument("directories", nargs="+")
    read.add_argument("--replicates", type=int, default=100)
    timing = commands.add_parser("smoke")
    timing.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "fit":
        fit(args)
    elif args.command == "smoke":
        smoke(args)
    else:
        summary = summarize(args.directories, args.replicates)
        print(json.dumps(summary, indent=1, default=_json))
        sys.exit(0 if summary["match"] else 1)


if __name__ == "__main__":
    main()
