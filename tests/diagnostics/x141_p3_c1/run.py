"""X141 part 3, C1: fit blip-projection replicates on the kron path and on the stacked one.

``python -m tests.diagnostics.x141_p3_c1.run fit --out DIR [--shard i/k] [--jobs J]
[--replicates CAP] [--keys SCENE ...] [--control NAME]`` fits each key twice and appends one JSON
line per key to ``DIR/records-<pid>.jsonl``; it skips the keys of the same control already
recorded in ``DIR``, so a rerun resumes. ``... summarize DIR [DIR ...] [--control NAME]
[--replicates CAP] [--keys SCENE ...]`` reads every shard's records and prints the verdict,
exiting 1 when it fails. ``... smoke --out DIR`` times one key of each scene. Every record
carries the hashes of this harness, of the code under test, numpy's version and
``OPENBLAS_NUM_THREADS``: run every shard of one run from one commit with one thread setting.

The keys (``rows/X141/p3/plan.md`` section 5) are the first :data:`REPLICATES` replicates of
the ``blip_projection`` scenes ``q_cf``, ``d_pi``, ``d_r`` and ``n_sl`` (their ``property``
streams) and of the ``blip_projection_ladder`` primary ``l_1000`` (its record's replicate
seed). Each runs the censored pre-node stage through ``_prefix.solve_stacked``.

Each key is fitted twice in one process:

1. **kron**: ``_prefix.solve_stacked`` is replaced by ``tests/unit/_prefix_kron.solve_kron``,
   the indicator design through ``solve_fluctuation``, as main fitted it.
2. **stacked**: the shipped path. Beside every solve the hook runs, on the same inputs, the
   traced stacked solve (``traced.py``), the traced kron solve, the untraced kron solve, and the
   traced kron solve on a fixed permutation of the units (:func:`permutation`), the
   **calibration solve**: reordering the units moves each per-component sum's rounding, so its
   gap to the kron solve is the kron path's own rounding. Each traced copy must equal the
   untraced solve it stands for bit for bit in every field (``fidelity``). The hook returns the
   shipped result.

**Solve level.** Every numeric field of the fluctuation is compared: ``epsilon``, the targeted
values, ``score``, ``score_initial``, ``score_scale``, ``trace``, ``loglik``,
``hessian_condition`` and ``epsilon_std_error``. The scores and the trace are read on the
relative-score scale as absolute gaps, the rest as the largest entry gap over the largest
entry. A field matches when its gap is at most ``4 * max(self, floor)``, ``self`` being the
calibration solve's gap to the kron one and ``floor`` ``1e-12`` (``1e-15`` for the
relative-score fields, whose honest self gaps are up to about ``3e-16``). A self gap that is not
finite or exceeds :data:`CALIBRATION_LIMIT` (``1e-12``; :data:`ABSOLUTE_CALIBRATION_LIMIT`,
``1e-14``, for the relative-score fields) leaves the solve uncalibrated, and it fails; so the
relative fields' rule is in effect ``cross <= 4e-12`` with ``self <= 1e-12``. ``n_iter``,
``converged``, ``failure``, the names, ``method`` and ``absolute_score_weights is None`` must
match exactly.

**Decisions.** The traced solves record every decision: the inner gradient, condition,
line-search and step tests, the outer relative score and step tests, and ``_classify``'s
separation and pinned-share tests (read only where ``_classify`` reads them). At the first
decision that differs between the kron and stacked paths, it is a **near tie** when the kron
statistic lies within ``band = max(4 |k - k_cal|, 1e-12 scale)`` of the threshold and the
stacked statistic within ``band`` of the kron one, ``k_cal`` being the calibration solve's
statistic at that decision and ``scale`` the threshold's size (``max(1, |loglik|)`` for a
line-search margin). The band is the kron path's own rounding: a band from the gap between the
two paths would call every differing decision a tie (design review 1, blocker 1). A solve with a
differing decision passes only as a near tie, its gaps reported. When the two paths agree but
the calibration solve takes a different decision, that is a tie of the kron path itself
(``self_tie``), reported and counted as a near tie. With neither, every field and decision is
held to the rule.

**Fit level.** The two fits' estimates, standard errors and interval ends are compared over
every coefficient of every fit, as the largest gap over the largest entry, and match at
``1e-12``. Past that, a third fit runs with every solve on the permuted kron path; its gap to
the kron fit must be at most ``1e-12``, and the bound stays ``4e-12``. The two fits must run the
same number of solves, with each solve's initial fit, loss and mask (which the path cannot
move) bit for bit equal; the fluctuated outcome, a later node's targeted value, must lie within
``4e-12``. A key with a near tie is not held to the fit rule. An error on either path fails the
key.

**Controls.** ``--control score`` (the stacked score scaled by ``1e-6``, which leaves
``epsilon`` and the targeted values alone), ``--control final-score`` (only the returned score
moved by ``1e-12`` on the relative-score scale) and ``--control weights`` (the loss weights laid
out unit-major) install a defect in the stacked path. ``summarize --control`` passes when the
control's records are clean (every key recorded once under one harness version, no unparsed
line, no error, every fidelity held) and the comparison itself catches every key: a field past
its bound, a differing exact decision, or a differing traced decision that is not a near tie.
A weights key whose loss is constant, or whose solves have one component, cannot show the
defect and is reported as blind. Summation order alone (``_sequential_sums`` against a pairwise
sum) moves results at rounding level, which the rule accepts by design.

**Verdict.** The run passes when every key was recorded under one harness version, with no
unparsed line and no disagreeing duplicate, no key errs or mismatches, every solve's fidelity
holds, and at most 1% of keys carry a near tie.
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

from cleverly.utils.bounds import OutcomeFloor

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
TOLERANCE = 1e-12
#: The floor of the fields read as absolute gaps on the relative-score scale (the scores and
#: the trace), where honest self gaps are up to about ``3e-16``: ``1e-12`` would admit any error in a
#: final score of ``1e-13`` (design review 2, blocker 1).
ABSOLUTE_TOLERANCE = 1e-15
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


#: The code under test, hashed beside the harness (design review 2, minor 1).
TESTED = (
    "src/cleverly/fluctuation/_stacked.py",
    "src/cleverly/fluctuation/iterative.py",
    "src/cleverly/fluctuation/_score.py",
    "src/cleverly/longitudinal/_prefix.py",
)


def module_hashes() -> dict[str, str]:
    """The sha256 of this harness, its traced copies, the kron reference and the code under
    test, with numpy's version and the BLAS thread setting."""
    paths = (
        HERE,
        HERE.with_name("traced.py"),
        ROOT / "tests" / "unit" / "_prefix_kron.py",
        *(ROOT / path for path in TESTED),
    )
    found = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    found["numpy"] = np.__version__
    found["OPENBLAS_NUM_THREADS"] = str(os.environ.get("OPENBLAS_NUM_THREADS"))
    return found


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


def bound(self_gap: float, floor: float = TOLERANCE) -> float:
    return FACTOR * max(self_gap, floor)


# ------------------------------------------------------------------------------- decisions

#: Event tuples: ``(kind, outer, inner, trial, statistic, threshold, decision, scale)``.

#: A self gap past this marks the kron path's own calibration unusable (review 1, major 4).
CALIBRATION_LIMIT = 1e-12
#: The same for the fields read on the relative-score scale, whose honest self gaps are at most
#: about ``3e-16``: a self gap of ``1e-12`` there would lift the bound past the final-score
#: control's defect (design review 3, minor 2).
ABSOLUTE_CALIBRATION_LIMIT = 1e-14


def _outer_events(fluctuation: Any, steps: list[tuple[float, bool]], tol: float) -> list[tuple]:
    """The outer loop's decisions: each iteration's relative score against ``tol``, and its
    ``max|step|`` against ``tol`` when the inner solve converged."""
    events = []
    for index, value in enumerate(fluctuation.trace[1:]):
        events.append(("score", index, 0, 0, float(value), tol, bool(value <= tol), tol))
        if index < len(steps) and steps[index][1]:
            moved = steps[index][0]
            events.append(("outer_step", index, 0, 0, moved, tol, bool(moved <= tol), tol))
    return events


def _classify_events(fluctuation: Any, mask: np.ndarray, floor: OutcomeFloor) -> list[tuple]:
    """``_classify``'s endpoint tests, on a solve that did not converge."""
    from cleverly.fluctuation import iterative

    if fluctuation.converged or fluctuation.failure in (
        "singular_hessian",
        "nonfinite_step",
        "line_search_exhausted",
    ):
        # ``_classify`` returns the inner solver's verdict first and reads no endpoint test.
        return []
    epsilon = np.asarray(fluctuation.epsilon, dtype=float)
    largest = float(np.max(np.abs(epsilon))) if epsilon.size else 0.0
    separation = iterative._SEPARATION_EPSILON
    edge, alpha = floor.lower, floor.upper
    scored = np.asarray(fluctuation.targeted.observed, dtype=float)[mask]
    pinned = float(np.mean((scored <= edge * 1.000001) | (scored >= alpha * 0.999999)))
    return [
        ("separation", -1, 0, 0, largest, separation, bool(largest >= separation), separation),
        ("pinned", -1, 0, 0, pinned, 0.01, bool(pinned > 0.01), 0.01),
    ]


def _order(event: tuple) -> tuple:
    """Inner events by outer iteration, then the outer decisions of that iteration, then the
    endpoint tests (outer -1 sorts last).

    The sort is stable and both traced copies emit their inner events in one order, so two
    paths that take the same decisions give the same sequence of points; any divergence shows
    as a ``point`` or ``length`` difference in :func:`first_difference`.
    """
    kind, outer, inner, trial = event[:4]
    rank = {"gradient": 0, "condition": 0, "search": 0, "step": 0, "score": 1, "outer_step": 2}
    return (outer if outer >= 0 else 10**9, rank.get(kind, 3), inner, trial)


def first_difference(
    kron: list[tuple], stacked: list[tuple], reverse: list[tuple]
) -> dict[str, Any] | None:
    """The first decision that differs between the kron and stacked paths, read as a near tie.

    ``reverse`` is the calibration solve, the kron path on a permutation of the units: its
    statistic at the same decision is the kron path's own rounding. A differing decision is a **near tie** when
    the kron statistic ``k`` lies within ``band = max(4 |k - k_rev|, 1e-12 scale)`` of the
    threshold, and the stacked statistic lies within ``band`` of ``k``: both paths' readings
    are as close to the threshold, and to each other, as reordering moves the kron path. The
    band comes from the kron path's rounding, never from the cross-path gap, which would make
    every differing decision a tie (design review 1, blocker 1).

    Events align by position. Two events at one position must be the same decision point
    (kind, outer, inner, trial); a position past either list's end, two different points, or a
    reversed path with a different point there, is a divergence with no near tie.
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
            found: dict[str, Any] = {
                "index": index,
                "kind": k[0],
                "where": list(k[1:4]),
                "kron": k[4],
                "stacked": s[4],
                "threshold": k[5],
                "distance": abs(k[4] - k[5]),
                "near_tie": False,
            }
            if index >= len(reverse) or reverse[index][:4] != k[:4]:
                return found | {"reverse": None}
            own = abs(k[4] - reverse[index][4])
            band = max(FACTOR * own, TOLERANCE * k[7])
            return found | {
                "reverse": reverse[index][4],
                "band": band,
                "near_tie": bool(abs(k[4] - k[5]) <= band and abs(k[4] - s[4]) <= band),
            }
    return None


# ------------------------------------------------------------------------------------ hooks


_STATE: dict[str, Any] = {"solves": [], "digests": []}
#: A deliberate defect of the stacked path, installed by ``fit --control``; see :data:`CONTROLS`.
_CONTROL: dict[str, Any] = {"name": None}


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
        (e.kind, e.outer, e.inner, e.trial, e.statistic, e.threshold, e.decision, e.scale)
        for e in traced.EVENTS
    ]
    return result, events, steps


def _optional(value: Any) -> np.ndarray | None:
    return None if value is None else np.asarray(value, dtype=float)


def _fields(fit: Any, r: int, n: int, inverse: np.ndarray | None = None) -> dict[str, Any]:
    """Every numeric output of a fluctuation; ``inverse`` puts a unit-permuted solve's targeted
    values back in the units' order.

    ``score``, ``score_initial`` and the ``trace`` are put on the relative-score scale (each
    component's score over its ``score_scale``), where self gaps are up to about ``3e-16``; a raw score
    near zero at convergence would make every relative gap noise.
    """
    scale = np.maximum(np.asarray(fit.score_scale, dtype=float), 1e-300)
    targeted = np.asarray(fit.targeted.observed, dtype=float).reshape(r, n)
    if inverse is not None:
        targeted = targeted[:, inverse]
    return {
        "epsilon": np.asarray(fit.epsilon, dtype=float),
        "targeted": targeted.reshape(-1),
        "score": np.asarray(fit.score, dtype=float) / scale,
        "score_initial": np.asarray(fit.score_initial, dtype=float) / scale,
        "score_scale": scale,
        "trace": np.asarray(fit.trace, dtype=float),
        "loglik": np.asarray([fit.loglik], dtype=float),
        "hessian_condition": np.asarray([fit.hessian_condition], dtype=float),
        "epsilon_std_error": _optional(fit.epsilon_std_error),
    }


def permutation(n: int) -> tuple[np.ndarray, np.ndarray]:
    """A fixed permutation of ``n`` units and its inverse: the calibration solve's order.

    Reordering the units moves every per-component sum's rounding, which reordering the
    components does not (design review 2, major 1).
    """
    order = np.random.default_rng(20261218 + n).permutation(n)
    return order, np.argsort(order)


#: Fields compared as an absolute gap: already on the relative-score scale.
ABSOLUTE = ("score", "score_initial", "trace")


def _field_gap(name: str, left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return 0.0 if left is None and right is None else float("inf")
    if name in ABSOLUTE:
        left, right = np.asarray(left), np.asarray(right)
        if left.shape != right.shape:
            return None
        both = np.isnan(left) & np.isnan(right)
        if np.any(np.isnan(left) ^ np.isnan(right)):
            return float("inf")
        return float(np.max(np.abs(np.where(both, 0.0, left - right)), initial=0.0))
    return gap(left, right)


def _bitwise(left: Any, right: Any) -> bool:
    """Bit-identical fluctuation results (the traced copy against the shipped one)."""
    if (left.n_iter, left.converged, left.failure, tuple(left.names), left.method) != (
        right.n_iter,
        right.converged,
        right.failure,
        tuple(right.names),
        right.method,
    ):
        return False
    pairs = [
        (left.epsilon, right.epsilon),
        (left.targeted.observed, right.targeted.observed),
        (left.score, right.score),
        (left.score_initial, right.score_initial),
        (left.score_scale, right.score_scale),
        (left.trace, right.trace),
        ([left.loglik], [right.loglik]),
        ([left.hessian_condition], [right.hessian_condition]),
    ]
    if (left.epsilon_std_error is None) != (right.epsilon_std_error is None):
        return False
    if left.epsilon_std_error is not None:
        pairs.append((left.epsilon_std_error, right.epsilon_std_error))
    return all(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True) for a, b in pairs)


def _decisions(fit: Any) -> tuple:
    return (fit.n_iter, bool(fit.converged), fit.failure)


def kron_solve(outcome, initial, loss, observed, names, **options):
    """The kron fit's ``solve_stacked``: the kron reference, its inputs digested."""
    from tests.unit._prefix_kron import solve_kron

    _STATE["digests"].append((_digest(initial, loss, observed), np.array(outcome, dtype=float)))
    return solve_kron(outcome, initial, loss, observed, names, **options)


def permuted_solve(outcome, initial, loss, observed, names, **options):
    """The third fit's ``solve_stacked``: the kron solve on permuted units, in their order."""
    import dataclasses

    from cleverly.fluctuation.iterative import InitialFit
    from tests.unit._prefix_kron import solve_kron

    r, n = np.shape(outcome)
    order, inverse = permutation(n)
    fit = solve_kron(
        np.asarray(outcome)[:, order],
        np.asarray(initial)[:, order],
        np.asarray(loss)[order],
        np.asarray(observed)[order],
        names,
        **options,
    )
    targeted = np.asarray(fit.targeted.observed, dtype=float).reshape(r, n)[:, inverse].reshape(-1)
    return dataclasses.replace(fit, targeted=InitialFit(targeted, {0.0: targeted}))


def compare_solve(outcome, initial, loss, observed, names, **options) -> tuple[Any, dict[str, Any]]:
    """The shipped stacked solve, and its comparison with the kron path on the same inputs."""
    from cleverly.fluctuation import _stacked, iterative
    from tests.diagnostics.x141_p3_c1 import traced
    from tests.unit._prefix_kron import solve_kron

    outcome = np.asarray(outcome, dtype=float)
    initial = np.asarray(initial, dtype=float)
    r, n = outcome.shape
    with _control():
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
        **quiet,
    )
    untraced = solve_kron(outcome, initial, loss, observed, names, **quiet)
    order, inverse = permutation(n)
    rev, rev_events, rev_steps = _traced(
        solve_kron,
        iterative,
        "_newton_logistic",
        traced.traced_newton_logistic,
        outcome[:, order],
        initial[:, order],
        np.asarray(loss)[order],
        np.asarray(observed)[order],
        names,
        **quiet,
    )
    tol = float(options.get("tol", 1e-10))
    floor = options["floor"]
    mask = np.tile(np.asarray(observed, dtype=bool), r)
    # The calibration solve's targeted values are in the permuted units' order, and so is its
    # mask (design review 3, major 1).
    permuted_mask = np.tile(np.asarray(observed, dtype=bool)[order], r)

    def sequence(
        fit: Any, events: list[tuple], steps: list[tuple[float, bool]], seen: np.ndarray
    ) -> list[tuple]:
        every = events + _outer_events(fit, steps, tol) + _classify_events(fit, seen, floor)
        return sorted(every, key=_order)

    kron_seq = sequence(kron, kron_events, kron_steps, mask)
    stacked_seq = sequence(copy, stacked_events, stacked_steps, mask)
    rev_seq = sequence(rev, rev_events, rev_steps, permuted_mask)

    kron_fields = _fields(kron, r, n)
    shipped_fields = _fields(shipped, r, n)
    rev_fields = _fields(rev, r, n, inverse)
    fields: dict[str, Any] = {}
    calibrated = _decisions(rev) == _decisions(kron)
    values = True
    for name in kron_fields:
        own = _field_gap(name, rev_fields[name], kron_fields[name])
        cross = _field_gap(name, shipped_fields[name], kron_fields[name])
        ceiling = ABSOLUTE_CALIBRATION_LIMIT if name in ABSOLUTE else CALIBRATION_LIMIT
        usable = own is not None and np.isfinite(own) and own <= ceiling
        calibrated = calibrated and usable
        floor = ABSOLUTE_TOLERANCE if name in ABSOLUTE else TOLERANCE
        limit = bound(own, floor) if usable else None
        ok = bool(usable and cross is not None and cross <= limit)
        values = values and ok
        fields[name] = {"gap": cross, "self": own, "bound": limit, "ok": ok}
    decisions = _decisions(shipped) == _decisions(kron)
    labels = (
        tuple(shipped.names) == tuple(names)
        and shipped.method == "iterative"
        and shipped.absolute_score_weights is None
    )
    difference = first_difference(kron_seq, stacked_seq, rev_seq)
    near_tie = bool(difference and difference["near_tie"])
    # The kron path flipping a decision under the permutation while the stacked path agrees
    # with it is a tie of the kron path itself: reported and counted as a near tie, never a
    # failure (design review 3, minor 1).
    self_tie = bool(
        difference is None
        and decisions
        and first_difference(kron_seq, rev_seq, rev_seq) is not None
    )
    near_tie = near_tie or self_tie
    # The traced copies must equal the untraced solves they stand for, on both paths.
    fidelity = _bitwise(copy, shipped) and _bitwise(kron, untraced)
    # With no differing decision every field is held to its rule; a differing decision passes
    # only as a near tie, its gaps reported.
    if difference is not None or self_tie:
        match = near_tie
    else:
        match = bool(values and decisions and calibrated)
    w = np.asarray(loss, dtype=float)
    seen = np.asarray(observed, dtype=bool)
    record = {
        "names": list(names)[:1],
        "r": r,
        "n": n,
        "fidelity": fidelity,
        "labels": bool(labels),
        "fields": fields,
        "calibrated": bool(calibrated),
        "values": bool(values),
        "decisions": bool(decisions),
        "n_iter": [kron.n_iter, shipped.n_iter, rev.n_iter],
        "converged": [kron.converged, shipped.converged, rev.converged],
        "failure": [kron.failure, shipped.failure, rev.failure],
        "difference": difference,
        "near_tie": near_tie,
        "self_tie": self_tie,
        "match": bool(match and fidelity and labels),
        "closest": _closest(kron_seq),
        # The witnesses the real inputs carry (review 1, minor 11).
        "observed_share": float(seen.mean()),
        "loss_observed": [float(w[seen].min()), float(w[seen].max())] if seen.any() else None,
        "loss_unobserved_nonzero": int(np.count_nonzero(w[~seen])),
        "loss_constant": bool(np.ptp(w) == 0.0),
    }
    return shipped, record


def stacked_solve(outcome, initial, loss, observed, names, **options):
    """The stacked fit's ``solve_stacked``: the shipped solve, compared with the kron one."""
    _STATE["digests"].append((_digest(initial, loss, observed), np.array(outcome, dtype=float)))
    shipped, record = compare_solve(outcome, initial, loss, observed, names, **options)
    _STATE["solves"].append(record)
    return shipped


def _closest(events: list[tuple]) -> dict[str, Any] | None:
    """The kron decision nearest its threshold, relative to its scale: a tie statistic for the
    summary."""
    best = None
    for event in events:
        statistic, threshold, scale = event[4], event[5], event[7]
        if not np.isfinite(statistic):
            continue
        distance = abs(statistic - threshold) / max(scale, 1e-300)
        if best is None or distance < best[0]:
            best = (distance, event)
    if best is None:
        return None
    return {"kind": best[1][0], "relative_distance": best[0]}


# ---------------------------------------------------------------------------------- controls


def _scaled_score(factor: float):
    from cleverly.fluctuation import _stacked

    original = _stacked._score

    def score(*args: Any) -> Any:
        return factor * original(*args)

    return score


class _RepeatingNumpy:
    """``numpy`` with ``tile`` answered by ``repeat``: the weight-tiling defect."""

    def __getattr__(self, name: str) -> Any:
        if name == "tile":
            return np.repeat
        return getattr(np, name)


def _final_score(solve: Any):
    """``solve_stacked`` whose returned score is off by ``1e-12`` on the relative-score scale,
    a hundredth of ``tol``: a defect in a term that vanishes at the truth."""
    import dataclasses

    def wrong(*args: Any, **kwargs: Any) -> Any:
        fit = solve(*args, **kwargs)
        shift = 1e-12 * np.asarray(fit.score_scale, dtype=float)
        return dataclasses.replace(fit, score=np.asarray(fit.score, dtype=float) + shift)

    return wrong


#: The deliberate defects ``fit --control NAME`` installs in the stacked path; each must turn
#: every key into a mismatch that the comparison itself finds. ``score`` shrinks the score a
#: millionfold (design review 1, major 2: it leaves epsilon and the targeted values alone);
#: ``final-score`` moves only the returned score by ``1e-12`` relative (design review 2,
#: blocker 1); ``weights`` lays the loss weights out unit-major (``np.repeat``) where the
#: components need them tiled, which no key with a constant observed loss can show.
CONTROLS = ("score", "final-score", "weights")


@contextlib.contextmanager
def _control() -> Iterator[None]:
    from cleverly.fluctuation import _stacked

    name = _CONTROL["name"]
    if name is None:
        yield
    elif name == "score":
        with _patched(_stacked, "_score", _scaled_score(1e-6)):
            yield
    elif name == "final-score":
        with _patched(_stacked, "solve_stacked", _final_score(_stacked.solve_stacked)):
            yield
    elif name == "weights":
        with _patched(_stacked, "np", _RepeatingNumpy()):
            yield
    else:
        raise ValueError(f"unknown control {name!r}")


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

    record: dict[str, Any] = {
        "study": study,
        "scene": scene,
        "replicate": replicate,
        "control": _CONTROL["name"],
        "hashes": module_hashes(),
    }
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
    record["outcome_bound"] = bound(0.0)
    record["inputs_agree"] = bool(
        len(digests["kron"]) == len(digests["stacked"])
        and all(k[0] == s[0] for k, s in pairs)
        and record["outcome_gap"] <= record["outcome_bound"]
    )
    record["n_solves"] = len(digests["stacked"])
    near_tie = any(s["near_tie"] for s in solves)
    record["near_tie"] = near_tie
    if errors["kron"] or errors["stacked"]:
        # An error on either path fails the key: both paths raising is reported, never passed
        # (design review 1, minor 5).
        record |= {"fit_gap": None, "fit_bound": None, "fit_match": False}
    else:
        fit_gap = _fit_gap(fits["kron"], fits["stacked"])
        fit_bound: float | None = TOLERANCE
        if fit_gap is None or fit_gap > TOLERANCE:
            _STATE["digests"] = []
            try:
                with _patched(_prefix, "solve_stacked", permuted_solve):
                    permuted_fit = _fit(study, scene, replicate)
                own = _fit_gap(permuted_fit, fits["kron"])
            except Exception as error:
                record["third_fit_error"] = f"{type(error).__name__}: {error}"[:500]
                own = None
            record["fit_self_gap"] = own
            usable = own is not None and np.isfinite(own) and own <= CALIBRATION_LIMIT
            fit_bound = bound(own) if usable else None
        record |= {
            "fit_gap": fit_gap,
            "fit_bound": fit_bound,
            "fit_match": bool(
                fit_gap is not None and fit_bound is not None and fit_gap <= fit_bound
            ),
        }
    record["solve_match"] = bool(solves) and all(s["match"] for s in solves)
    record["fidelity"] = all(s["fidelity"] for s in solves)
    record["match"] = bool(
        not errors["kron"]
        and not errors["stacked"]
        and record["inputs_agree"]
        and record["fidelity"]
        and record["solve_match"]
        and (record["fit_match"] or near_tie)
        and record["n_solves"] > 0
    )
    return record


# ------------------------------------------------------------------------------------ driver

#: Replicates per scene: the first of each scene's stream. More than the plan's 100 where a
#: key costs seconds, so the near-tie share reads finer (design review 1; ~5 CPU-hours).
REPLICATES = {"q_cf": 200, "d_pi": 500, "d_r": 500, "n_sl": 200, "l_1000": 500}


def keys(
    replicates: int | None = None, scenes: Sequence[str] | None = None
) -> list[tuple[str, str, int]]:
    """The run's keys; ``replicates`` caps each scene's count (a smoke or a control)."""
    chosen = [(s, c) for s, c in SCENES if scenes is None or c in scenes]
    return [
        (study, scene, r)
        for study, scene in chosen
        for r in range(
            REPLICATES[scene] if replicates is None else min(replicates, REPLICATES[scene])
        )
    ]


def _lines(directory: Path) -> tuple[list[dict[str, Any]], int]:
    """Every record in ``directory``, and the count of lines that do not parse."""
    rows, bad = [], 0
    for path in sorted(directory.glob("records-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def _recorded(directory: Path, control: str | None) -> set[tuple[str, str, int]]:
    """The keys of ``control`` (``None``: the run itself) already recorded in ``directory``."""
    rows, _ = _lines(directory)
    return {
        (row["study"], row["scene"], int(row["replicate"]))
        for row in rows
        if row.get("control") == control
    }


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
    if isinstance(value, (tuple, np.ndarray)):
        return list(value)
    raise TypeError(type(value))


def _work(payload: tuple[str, str | None, str, str, int]) -> str:
    out, control, study, scene, replicate = payload
    _CONTROL["name"] = control
    record = run_key(study, scene, replicate)
    _write(Path(out), record)
    return f"{scene}/{replicate} match={record['match']} {record['seconds']}"


def fit(args: argparse.Namespace) -> None:
    from tests.studies.blip_projection import require_study_extra

    # The learned keys (n_sl, l_1000) fit CatBoost; without it their Super Learner would lose a
    # member and the keys would not be the study's.
    require_study_extra()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chosen = keys(args.replicates, args.keys)
    index, total = (int(x) for x in args.shard.split("/"))
    chosen = [k for position, k in enumerate(chosen) if position % total == index - 1]
    done = _recorded(out, args.control)
    todo = [k for k in chosen if k not in done]
    (out / f"run-{os.getpid()}.json").write_text(
        json.dumps(
            {
                "hashes": module_hashes(),
                "keys": len(chosen),
                "todo": len(todo),
                "replicates": args.replicates,
                "control": args.control,
                "shard": args.shard,
            },
            indent=1,
        )
    )
    print(f"{len(chosen)} keys, {len(todo)} to fit", flush=True)
    payloads = [(str(out), args.control, *k) for k in todo]
    if args.jobs <= 1:
        for payload in payloads:
            print(_work(payload), flush=True)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for line in pool.map(_work, payloads):
                print(line, flush=True)


def summarize(
    directories: Sequence[str],
    replicates: int | None = None,
    control: str | None = None,
    scenes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The run's verdict over every shard's records.

    Without ``control``: every key recorded once (duplicates must agree; the worse one is
    kept), one harness version, no error, no mismatch, every solve's fidelity, and at most 1%
    of keys with a near tie. With ``control``: every key of that control recorded, and every
    one a mismatch.
    """
    rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    bad = 0
    disagreeing = []
    for directory in directories:
        found, broken = _lines(Path(directory))
        bad += broken
        for row in found:
            if row.get("control") != control:
                continue
            key = (row["study"], row["scene"], int(row["replicate"]))
            if key in rows and rows[key]["match"] != row["match"]:
                disagreeing.append(key)
            if key not in rows or not row["match"]:
                rows[key] = row
    expected = keys(replicates, scenes)
    missing = [k for k in expected if k not in rows]
    present = [rows[k] for k in expected if k in rows]
    hashes = {json.dumps(r.get("hashes"), sort_keys=True) for r in present}
    ties = sum(r["near_tie"] for r in present)
    solves = [s for r in present for s in r["solves"]]
    errors = [r for r in present if r["errors"]["kron"] or r["errors"]["stacked"]]

    def largest(field: str) -> float:
        values = [
            s["fields"][field]["gap"] for s in solves if s["fields"][field]["gap"] is not None
        ]
        return max(values, default=0.0)

    summary = {
        "control": control,
        "expected": len(expected),
        "recorded": len(present),
        "missing": len(missing),
        "unparsed_lines": bad,
        "disagreeing_duplicates": [list(k) for k in disagreeing],
        "harness_versions": len(hashes),
        "mismatched": [(r["scene"], r["replicate"]) for r in present if not r["match"]],
        "errors": [(r["scene"], r["replicate"], r["errors"]) for r in errors],
        "near_tie_keys": ties,
        "near_tie_share": ties / max(len(present), 1),
        "solves": len(solves),
        "fidelity_failures": sum(not s["fidelity"] for s in solves),
        "uncalibrated_solves": sum(not s["calibrated"] for s in solves),
        "unconverged_solves": sum(not all(s["converged"]) for s in solves),
        "largest_gaps": {
            field: largest(field) for field in (solves[0]["fields"] if solves else {})
        },
        "largest_fit_gap": max((r["fit_gap"] or 0.0 for r in present), default=0.0),
        "third_fits": sum("fit_self_gap" in r for r in present),
        "seconds": {path: sum(r["seconds"][path] for r in present) for path in ("kron", "stacked")},
    }
    clean = bool(
        not missing
        and not bad
        and not disagreeing
        and not errors
        and summary["harness_versions"] == 1
        and summary["fidelity_failures"] == 0
    )
    if control is not None:
        # A control passes only when the comparison itself finds every defect: no error, no
        # broken fidelity, one harness version, and in every key a field or decision that
        # failed its rule (design review 2, major 2). A weights key whose observed loss is
        # constant cannot show the defect and is reported, not counted.
        blind = [
            r
            for r in present
            if control == "weights"
            and all(s.get("loss_constant") or s["r"] == 1 for s in r["solves"])
        ]
        seen = [r for r in present if r not in blind]
        found = [r for r in seen if any(_caught(s) for s in r["solves"])]
        summary["blind_keys"] = [(r["scene"], r["replicate"]) for r in blind]
        summary["caught_keys"] = len(found)
        summary["match"] = bool(clean and seen and len(found) == len(seen))
        return summary
    summary["match"] = bool(
        clean
        and not summary["mismatched"]
        and not disagreeing
        and summary["harness_versions"] == 1
        and summary["fidelity_failures"] == 0
        and summary["near_tie_share"] <= TIE_SHARE
    )
    return summary


def _caught(solve: dict[str, Any]) -> bool:
    """Whether a solve's comparison failed a rule: a field past its bound, a differing exact
    decision, or a differing traced decision that is not a near tie."""
    difference = solve["difference"]
    return bool(
        any(not field["ok"] for field in solve["fields"].values())
        or not solve["decisions"]
        or (difference is not None and not difference["near_tie"])
    )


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
    run.add_argument("--replicates", type=int, default=None)
    run.add_argument("--shard", default="1/1")
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--keys", nargs="*", default=None)
    run.add_argument("--control", choices=CONTROLS, default=None)
    read = commands.add_parser("summarize")
    read.add_argument("directories", nargs="+")
    read.add_argument("--replicates", type=int, default=None)
    read.add_argument("--control", choices=CONTROLS, default=None)
    read.add_argument("--keys", nargs="*", default=None)
    timing = commands.add_parser("smoke")
    timing.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "fit":
        _CONTROL["name"] = args.control
        fit(args)
    elif args.command == "smoke":
        smoke(args)
    else:
        summary = summarize(args.directories, args.replicates, args.control, args.keys)
        print(json.dumps(summary, indent=1, default=_json))
        sys.exit(0 if summary["match"] else 1)


if __name__ == "__main__":
    main()
