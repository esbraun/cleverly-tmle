r"""The offline screen of X94 part D2: candidates that reduce the stacked initial's remainder bias.

**Status: exploration.**  The module is not in ``STUDY.modules``; its rows and readings go to the
plans repository (``rows/X94/screen-d2/``), and no test reads them.  Plan: ``rows/X94/
plan-d2-draft.md`` (rev 2.1) of the plans repository, sections 1 to 4.

**Why offline.**  Training the five-member network costs about eleven minutes per draw at
n = 2,000, and every candidate reuses the same fold networks.  So :func:`cache_draw` trains them
once, fits the four live arms (JI, JS, JS0, KS) and writes the networks' held-out predictions to a
compressed file; :func:`replay_draw` then fits every arm of a stage against those predictions
(:func:`replayed_networks`), which costs the targeting and the recursion only.

**Candidates** (:data:`CANDIDATES`), each a harness wrapper of a module attribute of
:mod:`cleverly.longitudinal.sequential` or :mod:`cleverly.longitudinal.joint`, never a change in
``src/``:

=====  ==================================================================================
id     change, on top of JS
=====  ==================================================================================
Hlin   node fluctuation ``logit Q~ + e0 + e1 log H_t`` with loss weight ``H_t``
H2/H4  one intercept per equal-count bin of ``log H_t``; H8 only when named on the command line
ISO    per-node isotonic calibration of the treatment and censoring heads, cross-fitted
=====  ==================================================================================

**Arms** (:func:`stage_arms`).  Stage A: JI, JS, JS0, KS and the candidates.  Stage B adds JSn
and, per candidate, its JSn version (``JSn-<c>``), its construction arm (``KS-<c>``: KS with the
candidate, or ``KS-ISO``: KS with the map fitted to the declared true probabilities) and its
negative control (``XH-<c>``: the basis on a permuted ``log H``, or ``ISO-shuf``: maps fitted to
``A_t`` and ``C_t`` shuffled within each node's at-risk rows).

**Controls before any reading** (:func:`replay_draw` raises when one fails):

* the member average: :func:`capture_members` asserts that ``expit`` of the members' mean logit
  is the stored ensemble prediction to ``1e-12``;
* the replay: every replayed JI, JS, JS0 and KS estimate and SE equals ``live-r*.json`` to
  ``1e-10``;
* the null candidates (on draw 0, or with ``controls=True``): one bin (``H1``) and the linear
  fluctuation with its slope fixed at 0 (``Hlin0``) equal JS to ``1e-10``.

**Readings beside the pilot's columns** (:func:`exact_r2`, :func:`d4_correlation`,
:func:`ic_gap`): ``r2`` and ``r2_n<t>``, the exact remainder by node; ``d4_n<t>``, the
``H``-weighted correlation of the targeted Q error with ``rho``; ``icgap_var``, ``icgap_cov`` and
``ic_var`` on the H arms.  :func:`read` turns the rows into the stage A kill readings or the stage
B rule table.

**Deviations from plan section 4**, each because the code differs from what the plan assumed:

1. ``Hlin`` solves its two coefficients with the shipped
   :func:`~cleverly.fluctuation.iterative.solve_fluctuation` on a two-column submodel, not a
   harness Newton: the solver takes any number of clever-covariate columns.  ``Hlin0`` passes the
   intercept column alone through the same path.
2. The bins are equal-count on the node's followers and merged by deleting an edge, so a bin is
   always an interval of ``log H``; a bin merges with its neighbour of smaller Kish size.  Rows
   off the followers (at risk, not following) take the bin of their own ``log H``, so their
   targeted value, which the next node reads, moves with that bin's coefficient.
3. The permuted basis of ``XH`` permutes ``log H`` among the node's at-risk rows (its loss weight
   is positive), seeded by regimen label and node, so :func:`ic_gap` rebuilds it.
4. :func:`exact_r2` evaluates the section 0 formula in its at-risk form,
   :math:`\sum_t P_n[I^{risk}_t \delta_t (1/\hat\pi_{1:t-1} - \pi_t/\hat\pi_{1:t})]`, which is the
   conditional mean of the plan's follower form given the history at ``t`` and has the same
   expectation with less noise.  ``P_0`` is the draw's empirical law (no fresh sample has a
   cross-fitted ``Q*``).  ``Q_t`` is ``law_q`` and ``Q*_t`` the targeted step's value.
5. ``d4_n<t>`` reads the targeted step's error ``Q*_t - Q_t``, the factor of the leftover term
   of plan section 1; at an ``ate`` target it pools both regimens' followers.
6. The law reference needs a third stream, ``screen_law_seed``; ``capture_members`` does not
   rebuild ``followers``, which no prediction reads.
7. ``n_members`` is the network's, not a fixed 5, so the unit test's two-member network replays
   with a stub of one further member.  The cache's ``meta`` also records the network's
   parameters, which :func:`replayed_networks` applies before the key check.
8. A1, F and D3 (stage B reporting) are not built: section 4's function list has none.
9. ``ISO``'s map is the isotonic fit with its end blocks merged to a Kish size of 30, read
   between blocks by linear interpolation and clipped outside, as ``IsotonicRegression(
   out_of_bounds="clip")`` reads its thresholds.
10. KS-ISO clips its mapped declared probabilities to ``[1e-6, 1 - 1e-6]``: an isotonic end
    block of 0 or 1 contradicts a unit's observed arm, which the fit refuses.
11. Signatures: :func:`replayed_networks` takes the loaded draw (:func:`load_draw`) and can
    replay a subset of members; :func:`isotonic_mechanism` and :func:`true_g_isotonic` take the
    fold assignment; :func:`ic_gap` takes the screen arm, whose basis it rebuilds;
    :func:`replay_draw` returns its rows and the controls' report.  ``replay`` writes
    ``rows-r<r>.csv.gz`` and ``controls-r<r>.json`` per draw under ``--out`` and skips a draw
    whose rows exist; stage B's candidates are named with ``--candidates`` (default the four).
    The null controls run on draw 0 only, the replay control on every draw.

**Commands** (thread variables at 1 at n = 2,000, as the pilot's guard requires)::

    python -m tests.studies.deep_ltmle_stack_screen cache --start 0 --draws 50 --jobs J \
        --cache /var/tmp/sd2-cache
    python -m tests.studies.deep_ltmle_stack_screen replay --stage A --start 0 --draws 50 \
        --jobs J --cache /var/tmp/sd2-cache --out /var/tmp/sd2-rows/stageA
    python -m tests.studies.deep_ltmle_stack_screen read --stage A --out /var/tmp/sd2-rows/stageA
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import cleverly.longitudinal.joint as joint_module
import cleverly.longitudinal.sequential as sequential
from cleverly.fluctuation.iterative import InitialFit, solve_fluctuation
from cleverly.fluctuation.submodel import Submodel
from cleverly.learners.torch.transformer import JointPredictions
from cleverly.utils.bounds import OutcomeFloor
from cleverly.utils.parallel import map_parallel
from tests.studies import deep_ltmle_crossfit as base
from tests.studies import deep_ltmle_stack as study
from tests.studies import deep_ltmle_stack_pilot as pilot
from tests.studies.evidence.seeds import stream_seed

SCREEN = "screen-d2"
#: The smallest Kish size of a bin or an isotonic end block.
KISH_MIN = 30.0
#: The replay and null-candidate controls' tolerance, and the member average's.
REPLAY_TOL = 1e-10
MEMBER_TOL = 1e-12
#: KS-ISO's guard on a mapped declared probability (:func:`true_g_isotonic`).
DECLARED_GUARD = 1e-6
#: Stage B's rules read draws from here on (plan section 3, draw reuse).
STAGE_B_FIRST = 50
LIVE_ARMS = ("JI", "JS", "JS0", "KS")
STAGE_A_CANDIDATES = ("Hlin", "H2", "H4", "ISO")
#: Each candidate's setting; H8 runs only when named.
CANDIDATES: dict[str, dict[str, Any]] = {
    "Hlin": {"fluctuation": "linear"},
    "H2": {"fluctuation": 2},
    "H4": {"fluctuation": 4},
    "H8": {"fluctuation": 8},
    "ISO": {"isotonic": "fit"},
}
#: The tie-break's parameter order (plan section 3).
PARAMETER_ORDER = ("Hlin", "ISO", "H2", "H4", "H8")
PREDICTION_FIELDS = (
    "q_observed",
    "q_regimen",
    "treatment",
    "censoring",
    "treatment_regimen",
    "censoring_regimen",
)
NODES = range(1, base.N_NODES + 1)


def screen_seed(replicate: int) -> int:
    """The sample seed of screen draw ``replicate``."""
    return stream_seed(study.STUDY, SCREEN, "sample", replicate)


def screen_fit_seed(replicate: int) -> int:
    """The fit seed (outer folds and networks) of screen draw ``replicate``."""
    return stream_seed(study.STUDY, SCREEN, "fit", replicate) % (2**31 - 1)


def screen_law_seed(replicate: int) -> int:
    """The seed of the law reference's simulated futures of screen draw ``replicate``."""
    return stream_seed(study.STUDY, SCREEN, "law", replicate) % (2**31 - 1)


# ----------------------------------------------------------------------------------- the arms


@dataclass(frozen=True)
class ScreenArm:
    """One screen arm: an S-d arm (``base``) with at most one candidate's wrapper."""

    label: str
    base: str
    role: str
    candidate: str | None = None
    fluctuation: str | int | None = None
    permuted: bool = False
    fixed_slope: bool = False
    isotonic: str | None = None
    true_isotonic: bool = False


def _candidate_arms(candidate: str) -> list[ScreenArm]:
    setting = CANDIDATES[candidate]
    arms = [
        ScreenArm(candidate, "JS", "candidate", candidate, **setting),
        ScreenArm(f"JSn-{candidate}", "JSn", "s-free", candidate, **setting),
    ]
    if candidate == "ISO":
        arms += [
            ScreenArm("KS-ISO", "KS", "construction", candidate, true_isotonic=True),
            ScreenArm("ISO-shuf", "JS", "control", candidate, isotonic="shuffle"),
        ]
    else:
        arms += [
            ScreenArm(f"KS-{candidate}", "KS", "construction", candidate, **setting),
            ScreenArm(f"XH-{candidate}", "JS", "control", candidate, permuted=True, **setting),
        ]
    return arms


SCREEN_ARMS: dict[str, ScreenArm] = {
    arm.label: arm
    for arm in (
        ScreenArm("JS", "JS", "host"),
        ScreenArm("JI", "JI", "reading"),
        ScreenArm("JS0", "JS0", "reading"),
        ScreenArm("KS", "KS", "reading"),
        ScreenArm("JSn", "JSn", "reading"),
        ScreenArm("H1", "JS", "null-control", fluctuation=1),
        ScreenArm("Hlin0", "JS", "null-control", fluctuation="linear", fixed_slope=True),
        *(arm for candidate in CANDIDATES for arm in _candidate_arms(candidate)),
    )
}
NULL_CONTROLS = ("H1", "Hlin0")


def stage_arms(stage: str, candidates: Sequence[str] | None = None) -> list[str]:
    """The arms a stage fits on each draw, in fit order."""
    chosen = list(STAGE_A_CANDIDATES if candidates is None else candidates)
    unknown = set(chosen) - set(CANDIDATES)
    if unknown:
        raise KeyError(f"unknown candidates {sorted(unknown)}")
    if stage == "A":
        return [*LIVE_ARMS, *chosen]
    if stage == "B":
        return [
            *LIVE_ARMS,
            "JSn",
            *(arm.label for c in chosen for arm in _candidate_arms(c)),
        ]
    raise KeyError(stage)


# ------------------------------------------------------------------------- the network cache


@contextlib.contextmanager
def _network_params(params: Mapping[str, Any] | None) -> Iterator[None]:
    """S-d's ensemble network with ``params`` set (the unit test's small network)."""
    if not params:
        yield
        return
    original = study.network

    def network(configuration: str) -> Any:
        template = original(configuration)
        return template.set_params(**params) if configuration == "ensemble" else template

    study.network = network
    try:
        yield
    finally:
        study.network = original


def _logit(p: np.ndarray) -> np.ndarray:
    return np.asarray(logit(np.asarray(p, dtype=float)))


def _member_mean(members: Sequence[JointPredictions]) -> JointPredictions:
    """``expit`` of the members' mean logit, field by field: the ensemble's prediction."""
    return JointPredictions(
        **{
            name: expit(np.mean([_logit(getattr(m, name)) for m in members], axis=0))
            for name in PREDICTION_FIELDS
        }
    )


@contextlib.contextmanager
def capture_members() -> Iterator[dict[str, Any]]:
    """Wrap :func:`~cleverly.longitudinal.joint.fit_networks` to keep every member's predictions.

    After the original returns, each fold network's held-out rows are predicted again by member
    0 alone (a shallow copy with ``members_ = ()``) and by each further member, and ``expit`` of
    the members' mean logit must equal the stored ensemble prediction to :data:`MEMBER_TOL`.
    The yielded dict maps each call's :func:`~tests.studies.deep_ltmle_crossfit.network_key`
    to its fold assignment and its per-fold ``{"ens": ..., "m0": ..., ...}`` predictions.
    """
    captured: dict[str, Any] = {}
    original = joint_module.fit_networks

    def capturing(data: Any, plans: Any, horizons: Any, **kwargs: Any) -> Any:
        fitted = original(data, plans, horizons, **kwargs)
        horizons = tuple(int(k) for k in horizons)
        tokens = joint_module.panel_tokens(data, scaler=kwargs["scaler"])
        arms, _ = joint_module._plan_inputs(data, plans)
        key = base.network_key(
            data,
            plans,
            horizons,
            folds=kwargs["folds"],
            learner=kwargs["learner"],
            scaler=kwargs["scaler"],
            seed=kwargs.get("learner_seed"),
        )
        folds = []
        for _, test, network, predictions in fitted:
            first = copy.copy(network)
            first.members_ = ()
            held, regimens = tokens.subset(test), arms[:, test]
            members = [
                first.predict_panel(held, regimens, horizons),
                *(m.predict_panel(held, regimens, horizons) for m in network.members_),
            ]
            mean = _member_mean(members)
            for name in PREDICTION_FIELDS:
                gap = np.max(np.abs(getattr(mean, name) - getattr(predictions, name)), initial=0)
                if not gap <= MEMBER_TOL:
                    raise AssertionError(f"the member average misses the ensemble's {name}: {gap}")
            sets = {"ens": predictions, **{f"m{j}": m for j, m in enumerate(members)}}
            folds.append(sets)
        captured[key] = {
            "assignment": np.asarray(kwargs["folds"].assignment),
            "folds": folds,
            "n_members": len(folds[0]) - 1,
        }
        return fitted

    joint_module.fit_networks = capturing
    try:
        yield captured
    finally:
        joint_module.fit_networks = original


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _torch_version() -> str:
    try:
        import torch

        return str(torch.__version__)
    except Exception:
        return "unavailable"


def draw_path(cache_dir: Path, replicate: int) -> Path:
    """The cached networks of a draw."""
    return Path(cache_dir) / f"draw-r{replicate:06d}.npz"


def live_path(cache_dir: Path, replicate: int) -> Path:
    """The live fits' rows of a draw."""
    return Path(cache_dir) / f"live-r{replicate:06d}.json"


def _fit_labelled(
    labels: Sequence[str], fit: Any
) -> tuple[dict[str, Any], dict[str, float], dict[str, dict[str, int]]]:
    """``fit(label, counts)`` for each label; a failed fit holds its error's text."""
    fits: dict[str, Any] = {}
    seconds: dict[str, float] = {}
    counts: dict[str, dict[str, int]] = {}
    for label in labels:
        started = time.perf_counter()
        held: dict[str, int] = dict.fromkeys(study.WARNING_COLUMNS, 0)
        try:
            fits[label] = fit(label, held)
        except Exception as error:  # a failed fit is a row, not a stop
            fits[label] = f"{type(error).__name__}: {error}"
        seconds[label] = time.perf_counter() - started
        counts[label] = held
    return fits, seconds, counts


def _write_atomic(path: Path, write: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "wb") as handle:
        write(handle)
    os.replace(temporary, path)


def cache_draw(
    replicate: int,
    cache_dir: Path,
    *,
    n: int = study.PRIMARY_N,
    network_params: Mapping[str, Any] | None = None,
) -> Path:
    """Train one draw's fold networks, fit the live arms, and cache both.

    Skips a draw whose ``.npz`` exists.  Writes ``live-r<r>.json`` (the live arms' rows in the
    pilot's layout) and then ``draw-r<r>.npz``, each through a temporary file and a rename, so
    an ``.npz`` on disk means a complete draw.
    """
    path = draw_path(cache_dir, replicate)
    if path.exists():
        return path
    frame = base.sample(n, screen_seed(replicate))
    seed = screen_fit_seed(replicate)
    params = dict(network_params or {})
    with _network_params(params), capture_members() as captured, base.shared_networks():
        fits, seconds, counts = _fit_labelled(
            LIVE_ARMS, lambda label, held: study.fit_arm(label, frame, seed, counts=held)
        )
    if len(captured) != 1:
        raise RuntimeError(f"draw {replicate} trained {len(captured)} network sets, not one")
    ((key, record),) = captured.items()
    law, noise = study.law_reference(frame, screen_law_seed(replicate))
    folds = _replay_folds_from(record["assignment"], [sets["ens"] for sets in record["folds"]])
    heads = study.network_errors(frame, {key: _with_stub(folds, record["n_members"])})
    rows = pilot.arm_rows(
        replicate, n, fits, seconds, counts, law, noise, heads, {"JI": "ensemble"}
    )
    text = json.dumps(pilot._jsonable(rows), default=str)
    _write_atomic(live_path(cache_dir, replicate), lambda handle: handle.write(text.encode()))
    meta = {
        "replicate": replicate,
        "sample_seed": screen_seed(replicate),
        "fit_seed": seed,
        "law_seed": screen_law_seed(replicate),
        "n": n,
        "network_key": key,
        "commit": _commit(),
        "torch": _torch_version(),
        "n_folds": len(record["folds"]),
        "n_members": record["n_members"],
        "network_params": params,
    }
    arrays: dict[str, np.ndarray] = {
        "meta": np.array(json.dumps(meta, sort_keys=True)),
        "assignment": record["assignment"].astype(np.int8),
        "law_q": law,
        "law_noise": noise,
    }
    for k, sets in enumerate(record["folds"]):
        for name, predictions in sets.items():
            for field in PREDICTION_FIELDS:
                arrays[f"{field}_k{k}_{name}"] = np.asarray(getattr(predictions, field), float)
    _write_atomic(path, lambda handle: np.savez_compressed(handle, **arrays))
    return path


class _Stub:
    """A fold network in a replay: no training record, and ``n_members - 1`` further members,
    so :func:`~tests.studies.deep_ltmle_stack.network_errors` keys it by its member count."""

    training_record = None

    def __init__(self, further: int) -> None:
        self.members_ = tuple(_Stub(0) for _ in range(further))


def _replay_folds_from(
    assignment: np.ndarray, predictions: Sequence[JointPredictions]
) -> list[tuple[np.ndarray, np.ndarray, Any, JointPredictions]]:
    """The fold list ``fit_networks`` returns, from an assignment, as ``Folds`` iterates it."""
    return [
        (np.flatnonzero(assignment != k), np.flatnonzero(assignment == k), None, prediction)
        for k, prediction in enumerate(predictions)
    ]


def _with_stub(folds: list[tuple[Any, ...]], n_members: int) -> list[tuple[Any, ...]]:
    return [(train, test, _Stub(n_members - 1), p) for train, test, _, p in folds]


def load_draw(path: Path) -> dict[str, Any]:
    """A cached draw: its ``meta``, assignment, law reference and per-fold prediction sets."""
    with np.load(path) as held:
        arrays = {name: held[name] for name in held.files}
    meta = json.loads(str(arrays.pop("meta")))
    sets = ["ens", *(f"m{j}" for j in range(meta["n_members"]))]
    folds = [
        {
            name: JointPredictions(**{f: arrays[f"{f}_k{k}_{name}"] for f in PREDICTION_FIELDS})
            for name in sets
        }
        for k in range(meta["n_folds"])
    ]
    return {
        "meta": meta,
        "assignment": arrays["assignment"].astype(int),
        "law_q": arrays["law_q"],
        "law_noise": arrays["law_noise"],
        "folds": folds,
    }


def replay_folds(
    draw: Mapping[str, Any], members: Sequence[int] | None = None
) -> list[tuple[np.ndarray, np.ndarray, Any, JointPredictions]]:
    """The cached draw as ``fit_networks``' return value: the ensemble's predictions, or the
    mean logit of the ``members`` named."""
    if members is None:
        chosen = [sets["ens"] for sets in draw["folds"]]
    else:
        chosen = [_member_mean([sets[f"m{j}"] for j in members]) for sets in draw["folds"]]
    folds = _replay_folds_from(draw["assignment"], chosen)
    return _with_stub(folds, draw["meta"]["n_members"])


@contextlib.contextmanager
def replayed_networks(
    draw: Mapping[str, Any], members: Sequence[int] | None = None
) -> Iterator[list[tuple[Any, ...]]]:
    """Patch :func:`~cleverly.longitudinal.joint.fit_networks` to return the cached draw.

    Each call's :func:`~tests.studies.deep_ltmle_crossfit.network_key` (tokens, followers, arms,
    horizons, weights, folds, the learner's parameters and seed) must equal the cached digest,
    so a replay reads the networks of exactly the fit that trained them.  The draw's network
    parameters are applied to S-d's ensemble template for the duration.
    """
    folds = replay_folds(draw, members)
    expected = draw["meta"]["network_key"]
    original = joint_module.fit_networks

    def replayed(data: Any, plans: Any, horizons: Any, **kwargs: Any) -> Any:
        key = base.network_key(
            data,
            plans,
            horizons,
            folds=kwargs["folds"],
            learner=kwargs["learner"],
            scaler=kwargs["scaler"],
            seed=kwargs.get("learner_seed"),
        )
        if key != expected:
            raise RuntimeError("the replayed fit's network key differs from the cached draw's")
        return folds

    with _network_params(draw["meta"]["network_params"]):
        joint_module.fit_networks = replayed
        try:
            yield folds
        finally:
            joint_module.fit_networks = original


# ------------------------------------------------------------------------- the H fluctuations


def _node_seed(label: str, time: int) -> int:
    digest = hashlib.blake2b(f"{SCREEN}|{label}|{time}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def node_x(loss_weights: np.ndarray, *, label: str, time: int, permuted: bool) -> np.ndarray:
    """``log H_t`` on the rows with a positive loss weight, ``-inf`` elsewhere; permuted among
    those rows (seeded by ``label`` and ``time``) for ``XH``."""
    weights = np.asarray(loss_weights, dtype=float)
    positive = weights > 0
    x = np.full(weights.shape, -np.inf)
    x[positive] = np.log(weights[positive])
    if permuted:
        rows = np.flatnonzero(positive)
        x[rows] = x[np.random.default_rng(_node_seed(label, time)).permutation(rows)]
    return x


def _kish(weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    return total**2 / float(np.sum(weights**2)) if total > 0 else 0.0


def bin_edges(x: np.ndarray, weights: np.ndarray, outcome: np.ndarray, n_bins: int) -> np.ndarray:
    """The interior edges of the equal-count bins of ``x`` (the node's followers).

    A bin is ``[edge_{j-1}, edge_j)``, so tied ``x`` share a bin.  While a bin is empty, has no
    root (``sequential._root_exists`` of its weighted mean outcome) or a Kish size below
    :data:`KISH_MIN`, the worst such bin merges with its neighbour of smaller Kish size.
    """
    if n_bins <= 1 or x.size == 0:
        return np.array([])
    edges = np.unique(np.quantile(x, np.arange(1, n_bins) / n_bins))
    while edges.size:
        index = np.searchsorted(edges, x, side="right")
        kish, bad = [], []
        for b in range(edges.size + 1):
            rows = index == b
            w = weights[rows]
            size = _kish(w)
            kish.append(size)
            mean = float(np.sum(w * outcome[rows]) / np.sum(w)) if size > 0 else np.nan
            if size < KISH_MIN or not sequential._root_exists(mean):
                bad.append(b)
        if not bad:
            break
        b = min(bad, key=lambda j: kish[j])
        if b == 0:
            drop = 0
        elif b == edges.size:
            drop = edges.size - 1
        else:
            drop = b - 1 if kish[b - 1] <= kish[b + 1] else b
        edges = np.delete(edges, drop)
    return edges


def node_basis(
    kind: str | int,
    loss_weights: np.ndarray,
    fitted_on: np.ndarray,
    outcome: np.ndarray,
    *,
    label: str,
    time: int,
    permuted: bool = False,
    fixed_slope: bool = False,
) -> np.ndarray:
    """The node's ``(n, p)`` basis: ``(1, log H)`` for ``"linear"`` (``(1,)`` with the slope
    fixed), or the indicators of the merged bins of ``log H`` for an integer ``kind``."""
    x = node_x(loss_weights, label=label, time=time, permuted=permuted)
    n = x.size
    if kind == "linear":
        if fixed_slope:
            return np.ones((n, 1))
        return np.column_stack([np.ones(n), np.where(np.isfinite(x), x, 0.0)])
    fitted = np.asarray(fitted_on, dtype=bool) & (np.asarray(loss_weights) > 0)
    edges = bin_edges(
        x[fitted], np.asarray(loss_weights)[fitted], np.asarray(outcome)[fitted], int(kind)
    )
    index = np.searchsorted(edges, x, side="right")
    return np.eye(edges.size + 1)[index]


def _solve_columns(
    columns: np.ndarray,
    names: tuple[str, ...],
    pseudo_outcome: np.ndarray,
    initial: np.ndarray,
    loss_weights: np.ndarray,
    fitted_on: np.ndarray,
    *,
    floor: OutcomeFloor,
    max_iter: int,
    tol: float,
) -> Any:
    """The shipped intercept solve of ``_fluctuate_node`` with ``columns`` as the submodel."""
    arm = sequential._REGIMEN_ARM
    constant = sequential.constant_target(pseudo_outcome, fitted_on)
    if constant is not None and np.all(np.asarray(initial)[fitted_on] == constant):
        zero = np.zeros(columns.shape[1])
        return sequential.Fluctuation(
            epsilon=zero,
            targeted=InitialFit(initial, {arm: initial}),
            score=zero,
            converged=True,
            n_iter=0,
            trace=(0.0,),
            method="iterative",
            names=names,
            score_initial=zero,
        )
    return solve_fluctuation(
        pseudo_outcome,
        InitialFit(initial, {arm: initial}),
        Submodel(columns, {arm: columns}, names, "sequential"),
        loss_weights,
        fitted_on,
        floor=floor,
        max_iter=max_iter,
        tol=tol,
    )


def _concatenated(solves: Sequence[Any], name: str) -> np.ndarray | None:
    values = [getattr(solve, name) for solve in solves]
    if any(value is None for value in values):
        return None
    return np.concatenate([np.atleast_1d(np.asarray(value, dtype=float)) for value in values])


@contextlib.contextmanager
def strata_fluctuation(
    kind: str | int, *, permuted: bool = False, fixed_slope: bool = False
) -> Iterator[None]:
    """Patch ``sequential._fluctuate_node`` with an H candidate's node fluctuation.

    ``kind="linear"`` solves ``logit Q~ + e0 + e1 log H_t`` with loss weight ``H_t``
    (``fixed_slope`` drops the slope column).  An integer ``kind`` is the number of equal-count
    bins of ``log H_t`` (:func:`node_basis`): the original fluctuation runs once per bin on the
    bin's followers, and the targeted rows and the coefficients are stitched by bin, as
    ``_fold_fluctuations`` stitches folds.  ``H_t`` is the loss weight, which is the clever
    weight under S-d's unit observation weights.  A declared stopping rule, step bound, best
    iterate, node bound or policy node is refused: S-d uses none of them.
    """
    original = sequential._fluctuate_node

    def dispatch(
        pseudo_outcome: np.ndarray,
        initial: np.ndarray,
        loss_weights: np.ndarray,
        fitted_on: np.ndarray,
        *,
        obs_weights: np.ndarray,
        label: str,
        time: int,
        floor: OutcomeFloor,
        max_iter: int,
        tol: float,
        arms: Any = None,
        probes: Any = None,
        stopping: str = "relative",
        stop: Any = None,
        step_bound: float | None = None,
        step_search: bool = True,
        iterate: str = "last",
        bound: Any = None,
    ) -> Any:
        if (
            arms is not None
            or probes is not None
            or bound is not None
            or stopping != "relative"
            or step_bound is not None
            or iterate != "last"
        ):
            raise RuntimeError("the screen's H fluctuation runs the shipped relative solve only")
        basis = node_basis(
            kind,
            loss_weights,
            fitted_on,
            pseudo_outcome,
            label=label,
            time=time,
            permuted=permuted,
            fixed_slope=fixed_slope,
        )
        settings = {"floor": floor, "max_iter": max_iter, "tol": tol}
        if kind == "linear":
            names = (f"epsilon[{label}, t={time}]", f"epsilon_logH[{label}, t={time}]")
            return _solve_columns(
                basis,
                names[: basis.shape[1]],
                pseudo_outcome,
                initial,
                loss_weights,
                fitted_on,
                **settings,
            )
        arm = sequential._REGIMEN_ARM
        observed = np.array(initial, dtype=float, copy=True)
        targeted = np.array(initial, dtype=float, copy=True)
        solves = []
        for j in range(basis.shape[1]):
            rows = basis[:, j] > 0
            solve = original(
                pseudo_outcome,
                initial,
                loss_weights,
                np.asarray(fitted_on, dtype=bool) & rows,
                obs_weights=obs_weights,
                label=f"{label}, bin {j + 1}" if basis.shape[1] > 1 else label,
                time=time,
                **settings,
            )
            if basis.shape[1] == 1:
                return solve
            solves.append(solve)
            observed = np.where(rows, solve.targeted.observed, observed)
            targeted = np.where(rows, solve.targeted.arms[arm], targeted)
        return replace(
            solves[0],
            epsilon=_concatenated(solves, "epsilon"),
            targeted=InitialFit(observed, {arm: targeted}),
            score=_concatenated(solves, "score"),
            score_initial=_concatenated(solves, "score_initial"),
            score_scale=_concatenated(solves, "score_scale"),
            converged=all(solve.converged for solve in solves),
            n_iter=sum(int(solve.n_iter) for solve in solves),
            trace=(),
            names=tuple(name for solve in solves for name in solve.names),
            n_solver_calls=len(solves),
        )

    sequential._fluctuate_node = dispatch
    try:
        yield
    finally:
        sequential._fluctuate_node = original


# ------------------------------------------------------------------------------ the ISO maps


def isotonic_map(x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> Any:
    """The isotonic map of ``y`` on ``x``, with its end blocks merged to Kish size 30.

    ``IsotonicRegression`` fits the blocks; the lowest and the highest block then absorb their
    neighbours until each has a Kish size of :data:`KISH_MIN` (or one block is left).  The map
    is constant on a block, linear between blocks and clipped outside, as
    ``IsotonicRegression(out_of_bounds="clip")`` reads its thresholds.
    """
    from sklearn.isotonic import IsotonicRegression

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=float)
    if x.size == 0:
        return lambda values: np.asarray(values, dtype=float)
    fitted = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        x, y, sample_weight=w
    )
    order = np.argsort(x, kind="stable")
    xs, ys, ws, fs = x[order], y[order], w[order], fitted.predict(x[order])
    starts = np.flatnonzero(np.r_[True, fs[1:] != fs[:-1]])
    blocks = [list(range(a, b)) for a, b in zip(starts, [*starts[1:], xs.size], strict=True)]

    while len(blocks) > 1 and _kish(ws[blocks[0]]) < KISH_MIN:
        blocks[:2] = [blocks[0] + blocks[1]]
    while len(blocks) > 1 and _kish(ws[blocks[-1]]) < KISH_MIN:
        blocks[-2:] = [blocks[-2] + blocks[-1]]
    knots_x: list[float] = []
    knots_y: list[float] = []
    for rows in blocks:
        value = float(np.sum(ws[rows] * ys[rows]) / np.sum(ws[rows]))
        for edge in sorted({float(xs[rows[0]]), float(xs[rows[-1]])}):
            knots_x.append(edge)
            knots_y.append(value)
    knots = np.asarray(knots_x)
    levels = np.asarray(knots_y)

    def apply(values: np.ndarray) -> np.ndarray:
        return np.asarray(np.interp(np.asarray(values, dtype=float), knots, levels))

    return apply


def _node_rng(seed: int, name: str, time: int) -> np.random.Generator:
    return np.random.default_rng([seed, _node_seed(name, time) % (2**32)])


def _cross_fitted(
    observed: np.ndarray,
    passes: np.ndarray | None,
    y: np.ndarray,
    at_risk: np.ndarray,
    assignment: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """One node's values mapped fold by fold, each fold's map fitted on the other folds'
    at-risk rows; ``passes`` is ``(R, n)`` or ``None``."""
    mapped = np.array(observed, dtype=float, copy=True)
    mapped_passes = None if passes is None else np.array(passes, dtype=float, copy=True)
    for k in np.unique(assignment):
        train = at_risk & (assignment != k) & (weights > 0)
        held = assignment == k
        fold_map = isotonic_map(observed[train], y[train], weights[train])
        mapped[held] = fold_map(observed[held])
        if mapped_passes is not None:
            mapped_passes[:, held] = fold_map(passes[:, held])
    return mapped, mapped_passes


@contextlib.contextmanager
def isotonic_mechanism(
    assignment: np.ndarray, *, shuffle: bool = False, seed: int = 0
) -> Iterator[None]:
    """Patch the joint path's treatment and censoring factors with cross-fitted isotonic maps.

    At each node, fold ``k``'s map regresses ``A_t`` on the observed-pass treatment head (and
    ``1 - C_t`` on the censoring head) over the other folds' at-risk rows
    (:func:`isotonic_map`), and maps fold ``k``'s observed-pass and regimen-pass heads before
    ``_treatment_factors`` and ``_censoring_factors`` read them, so before ``g_bounds``.
    ``shuffle`` permutes ``A_t`` and ``C_t`` within the node's at-risk rows first (ISO-shuf).
    """
    assignment = np.asarray(assignment)
    treatment_factors = joint_module._treatment_factors
    censoring_factors = joint_module._censoring_factors

    def at_risk(data: Any, time: int) -> np.ndarray:
        return np.asarray(
            data.uncensored_through(time - 1) & data.event_free_through(time - 1), dtype=bool
        )

    def outcome(values: np.ndarray, rows: np.ndarray, name: str, time: int) -> np.ndarray:
        values = np.array(values, dtype=float, copy=True)
        if shuffle:
            index = np.flatnonzero(rows)
            values[index] = values[_node_rng(seed, name, time).permutation(index)]
        return values

    def treatment(data: Any, plans: Any, observed: Any, passes: Any) -> Any:
        observed = np.array(observed, dtype=float, copy=True)
        passes = np.array(passes, dtype=float, copy=True)
        weights = np.asarray(data.weights, dtype=float)
        for t in range(1, data.n_times + 1):
            rows = at_risk(data, t)
            codes = np.nan_to_num(np.asarray(data.treatment[:, t - 1], dtype=float))
            y = outcome(codes, rows, "treatment", t)
            observed[:, t - 1], passes[:, :, t - 1] = _cross_fitted(
                observed[:, t - 1], passes[:, :, t - 1], y, rows, assignment, weights
            )
        return treatment_factors(data, plans, observed, passes)

    def censoring(data: Any, plans: Any, observed: Any, passes: Any, fitted: Any) -> Any:
        observed = np.array(observed, dtype=float, copy=True)
        passes = np.array(passes, dtype=float, copy=True)
        weights = np.asarray(data.weights, dtype=float)
        stayed = np.asarray(data.censoring_target, dtype=bool)
        for t in range(1, data.n_times + 1):
            rows = at_risk(data, t)
            y = outcome((~stayed[:, t - 1]).astype(float), rows, "censoring", t)
            observed[:, t - 1], passes[:, :, t - 1] = _cross_fitted(
                observed[:, t - 1], passes[:, :, t - 1], y, rows, assignment, weights
            )
        return censoring_factors(data, plans, observed, passes, fitted)

    joint_module._treatment_factors = treatment
    joint_module._censoring_factors = censoring
    try:
        yield
    finally:
        joint_module._treatment_factors = treatment_factors
        joint_module._censoring_factors = censoring_factors


def true_g_isotonic(
    frame: pd.DataFrame, assignment: np.ndarray, *, shuffle: bool = False, seed: int = 0
) -> pd.DataFrame:
    """``frame`` with its declared treatment and retention probabilities mapped by the
    cross-fitted isotonic maps of :func:`isotonic_mechanism` (KS-ISO).

    A map's end block can be 0 or 1, and a declared probability of 0 for an arm a unit took is
    refused by the fit, so the mapped values are clipped to ``[1e-6, 1 - 1e-6]``; the fit's
    ``g_bounds`` then bound the cumulative product as on every arm.
    """
    out = frame.copy()
    assignment = np.asarray(assignment)
    weights = np.ones(len(frame))
    for t in NODES:
        arms = frame[f"A{t}"].to_numpy(dtype=float)
        rows = ~np.isnan(arms)
        for column, y in ((f"_g{t}", arms), (f"_c{t}", frame[f"C{t}"].to_numpy(dtype=float))):
            y = np.nan_to_num(y)
            if shuffle:
                index = np.flatnonzero(rows)
                y = y.copy()
                y[index] = y[_node_rng(seed, column, t).permutation(index)]
            mapped, _ = _cross_fitted(
                frame[column].to_numpy(dtype=float), None, y, rows, assignment, weights
            )
            out[column] = np.clip(mapped, DECLARED_GUARD, 1.0 - DECLARED_GUARD)
    return out


# -------------------------------------------------------------------------------- the fits


def fit_screen_arm(
    label: str,
    frame: pd.DataFrame,
    seed: int,
    assignment: np.ndarray,
    *,
    counts: dict[str, int] | None = None,
) -> Any:
    """One screen arm's fit: its S-d base arm under its candidate's wrapper."""
    arm = SCREEN_ARMS[label]
    with contextlib.ExitStack() as stack:
        if arm.fluctuation is not None:
            stack.enter_context(
                strata_fluctuation(
                    arm.fluctuation, permuted=arm.permuted, fixed_slope=arm.fixed_slope
                )
            )
        if arm.isotonic is not None:
            stack.enter_context(
                isotonic_mechanism(assignment, shuffle=arm.isotonic == "shuffle", seed=seed)
            )
        if arm.true_isotonic:
            frame = true_g_isotonic(frame, assignment)
        return study.fit_arm(arm.base, frame, seed, counts=counts)


# ---------------------------------------------------------------------------- the readings


def _cells(target: str) -> tuple[list[tuple[int, str, int]], int]:
    regimens, h = study._cells(target)
    labels = list(base.REGIMENS)
    return [(r, labels[r], int(list(base.REGIMENS.values())[r])) for r in regimens], h


def _node_pieces(
    result: Any, frame: pd.DataFrame, law: np.ndarray, r: int, label: str, arm: int, h: int
) -> Iterator[dict[str, Any]]:
    """Per node of one cell: the masks, ``Q*_t``, ``Q_t``, the fitted and true weights."""
    horizon = base.HORIZONS[h]
    fit = result.fits[f"{label} @ t={horizon}"]
    cumulative = np.asarray(fit.cumulative, dtype=float)
    true_cumulative = np.ones(len(frame))
    for t in range(1, horizon + 1):
        step = fit.steps[t - 1]
        g = frame[f"_g{t}"].to_numpy()
        node = (g if arm == 1 else 1.0 - g) * frame[f"_c{t}"].to_numpy()
        true_cumulative = true_cumulative * node
        yield {
            "time": t,
            "step": step,
            "at_risk": np.asarray(step.at_risk, dtype=bool),
            "followers": np.asarray(step.trained_on, dtype=bool),
            "q_star": np.asarray(step.targeted, dtype=float),
            "q_true": law[r, h, :, t - 1],
            "fitted_previous": cumulative[:, t - 2] if t > 1 else np.ones(len(frame)),
            "fitted": cumulative[:, t - 1],
            "true_node": node,
            "true_cumulative": true_cumulative.copy(),
            "label": label,
        }


def exact_r2(result: Any, frame: pd.DataFrame, law: np.ndarray) -> dict[str, list[float]]:
    r"""Per target, the exact remainder: the sum over nodes (entry 0) and nodes 1 to 5.

    :math:`R_{2,t} = P_n[I^{risk}_t (Q^*_t - Q_t)(1/\hat\pi_{1:t-1} - \pi_t/\hat\pi_{1:t})]`,
    with ``pi_t`` the true treatment factor at the regimen's arm times the true retention, and
    ``pi-hat`` the fit's bounded cumulative mechanism.  An ``ate`` target subtracts the
    reference regimen's.
    """
    out: dict[str, list[float]] = {}
    for target in study.TARGETS:
        cells, h = _cells(target)
        by_node = np.full(base.N_NODES, np.nan)
        for position, (r, label, arm) in enumerate(cells):
            sign = 1.0 if position == 0 else -1.0
            for piece in _node_pieces(result, frame, law, r, label, arm, h):
                rows = piece["at_risk"]
                weight = 1.0 / piece["fitted_previous"] - piece["true_node"] / piece["fitted"]
                term = np.where(rows, (piece["q_star"] - piece["q_true"]) * weight, 0.0)
                t = piece["time"] - 1
                value = sign * float(np.mean(term))
                by_node[t] = value if np.isnan(by_node[t]) else by_node[t] + value
        out[target] = [float(np.nansum(by_node))] + [float(v) for v in by_node]
    return out


def _weighted_correlation(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    if x.size < 3 or np.sum(w) <= 0:
        return float("nan")
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    sx = np.average((x - mx) ** 2, weights=w)
    sy = np.average((y - my) ** 2, weights=w)
    if sx <= 0 or sy <= 0:
        return float("nan")
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(sx * sy))


def d4_correlation(result: Any, frame: pd.DataFrame, law: np.ndarray) -> dict[str, list[float]]:
    r"""Per target and node 1 to 5, the ``H_t``-weighted correlation over the node's followers
    of the targeted error ``Q*_t - Q_t`` with :math:`\rho_t = \hat\pi_{1:t}/\pi_{1:t} - 1`; an
    ``ate`` target pools both regimens' followers."""
    out: dict[str, list[float]] = {}
    for target in study.TARGETS:
        cells, h = _cells(target)
        pooled: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for r, label, arm in cells:
            for piece in _node_pieces(result, frame, law, r, label, arm, h):
                rows = piece["followers"]
                error = (piece["q_star"] - piece["q_true"])[rows]
                rho = (piece["fitted"] / piece["true_cumulative"] - 1.0)[rows]
                pooled.setdefault(piece["time"], []).append(
                    (error, rho, 1.0 / piece["fitted"][rows])
                )
        values = []
        for t in NODES:
            parts = pooled.get(t)
            if not parts:
                values.append(float("nan"))
                continue
            x, y, w = (np.concatenate([part[i] for part in parts]) for i in range(3))
            ok = np.isfinite(x) & np.isfinite(y)
            values.append(_weighted_correlation(x[ok], y[ok], w[ok]))
        out[target] = values
    return out


def ic_gap(result: Any, frame: pd.DataFrame, arm: ScreenArm) -> dict[str, dict[str, float]]:
    r"""For an H arm, per target: the IC-gap reading of plan section 1.

    At each node, ``m_t`` is the ``H_t``-weighted projection over the followers of the exact
    :math:`\rho_t` on the node's basis (:func:`node_basis`, rebuilt from the fit's bounded
    cumulative mechanism, which is what the fluctuation's loss weight was), and
    :math:`G = \sum_t I_t H_t m_t (Z^*_t - Q^*_t)`.  Returns ``icgap_var`` (the variance of
    ``G``), ``icgap_cov`` (its covariance with the reported ``D*``) and ``ic_var``.
    """
    out: dict[str, dict[str, float]] = {}
    nan = {"icgap_var": float("nan"), "icgap_cov": float("nan"), "ic_var": float("nan")}
    if arm.fluctuation is None:
        return {target: dict(nan) for target in study.TARGETS}
    law = np.zeros((len(base.REGIMENS), len(base.HORIZONS), len(frame), base.N_NODES))
    weights = np.ones(len(frame))
    for target, estimand in study.TARGETS.items():
        cells, h = _cells(target)
        gap = np.zeros(len(frame))
        for position, (r, label, regimen_arm) in enumerate(cells):
            sign = 1.0 if position == 0 else -1.0
            for piece in _node_pieces(result, frame, law, r, label, regimen_arm, h):
                rows = piece["followers"]
                step = piece["step"]
                at_risk = piece["at_risk"]
                loss = weights * np.where(at_risk, 1.0 / np.where(at_risk, piece["fitted"], 1), 0)
                basis = node_basis(
                    arm.fluctuation,
                    loss,
                    rows,
                    np.asarray(step.pseudo_outcome, dtype=float),
                    label=label,
                    time=piece["time"],
                    permuted=arm.permuted,
                    fixed_slope=arm.fixed_slope,
                )
                rho = piece["fitted"] / piece["true_cumulative"] - 1.0
                b, w, y = basis[rows], loss[rows], rho[rows]
                coefficients = np.linalg.lstsq(b * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)
                m = basis @ coefficients[0]
                residual = np.asarray(step.pseudo_outcome, float) - np.asarray(step.targeted)
                gap += sign * np.where(rows, loss * m * residual, 0.0)
        curve = np.asarray(result[estimand].influence_curve, dtype=float)
        out[target] = {
            "icgap_var": float(np.var(gap)),
            "icgap_cov": float(np.cov(gap, curve)[0, 1]),
            "ic_var": float(np.var(curve)),
        }
    return out


def _readings(result: Any, frame: pd.DataFrame, law: np.ndarray, arm: ScreenArm) -> dict:
    """The screen's columns of one fit, by target; NaN where a reading raises."""
    empty = {
        target: {
            "r2": float("nan"),
            **{f"r2_n{t}": float("nan") for t in NODES},
            **{f"d4_n{t}": float("nan") for t in NODES},
            "icgap_var": float("nan"),
            "icgap_cov": float("nan"),
            "ic_var": float("nan"),
        }
        for target in study.TARGETS
    }
    if isinstance(result, str):
        return empty
    try:
        r2 = exact_r2(result, frame, law)
        d4 = d4_correlation(result, frame, law)
        gap = ic_gap(result, frame, arm)
    except Exception:  # a failed reading is NaN, not a stop
        return empty
    return {
        target: {
            "r2": r2[target][0],
            **{f"r2_n{t}": r2[target][t] for t in NODES},
            **{f"d4_n{t}": d4[target][t - 1] for t in NODES},
            **gap[target],
        }
        for target in study.TARGETS
    }


# ----------------------------------------------------------------------------- the replay


def _gap(left: float, right: float) -> float:
    if np.isnan(left) and np.isnan(right):
        return 0.0
    return abs(float(left) - float(right))


def replay_draw(
    replicate: int,
    cache_dir: Path,
    stage: str,
    *,
    candidates: Sequence[str] | None = None,
    controls: bool | None = None,
) -> tuple[list[dict], dict[str, Any]]:
    """Every arm of ``stage`` on one cached draw, as rows in the pilot's layout plus the
    screen's columns, and the controls' report.

    Raises ``RuntimeError`` when a replayed live arm misses ``live-r<r>.json`` or a null
    candidate misses JS by more than :data:`REPLAY_TOL`.  ``controls`` defaults to draw 0.
    """
    draw = load_draw(draw_path(cache_dir, replicate))
    meta = draw["meta"]
    n = int(meta["n"])
    frame = base.sample(n, screen_seed(replicate))
    seed = screen_fit_seed(replicate)
    if meta["sample_seed"] != screen_seed(replicate) or meta["fit_seed"] != seed:
        raise RuntimeError(f"the cached draw {replicate} was sampled from other seeds")
    controls = replicate == 0 if controls is None else controls
    labels = stage_arms(stage, candidates)
    if controls:
        labels = [*labels, *NULL_CONTROLS]
    assignment = draw["assignment"]
    with replayed_networks(draw) as folds:
        fits, seconds, counts = _fit_labelled(
            labels,
            lambda label, held: fit_screen_arm(label, frame, seed, assignment, counts=held),
        )
    law, noise = draw["law_q"], draw["law_noise"]
    heads = study.network_errors(frame, {"ensemble": folds})
    rows = pilot.arm_rows(
        replicate, n, fits, seconds, counts, law, noise, heads, {"JI": "ensemble"}
    )
    readings = {label: _readings(fits[label], frame, law, SCREEN_ARMS[label]) for label in fits}
    for row in rows:
        row.update(readings[row["arm"]][row["target"]])
        row["stage"] = stage
    report = _controls(replicate, cache_dir, rows, controls)
    return rows, report


def _controls(replicate: int, cache_dir: Path, rows: list[dict], controls: bool) -> dict[str, Any]:
    """The replay and null-candidate controls of one draw; raises when one fails."""
    live = json.loads(live_path(cache_dir, replicate).read_text())
    by = {(row["arm"], row["target"]): row for row in rows}
    report: dict[str, Any] = {"replicate": replicate, "replay": {}, "null": {}}
    failures = []
    for row in live:
        key = (row["arm"], row["target"])
        mine = by[key]
        if str(row["error"] or "") != str(mine["error"] or ""):
            failures.append(f"{key}: live error {row['error']!r}, replay {mine['error']!r}")
            continue
        gap = max(_gap(row[c], mine[c]) for c in ("estimate", "std_error"))
        report["replay"][f"{key[0]}/{key[1]}"] = gap
        if not gap <= REPLAY_TOL:
            failures.append(f"{key}: replay misses live by {gap}")
    if controls:
        for label in NULL_CONTROLS:
            for target in study.TARGETS:
                mine, host = by[(label, target)], by[("JS", target)]
                gap = max(_gap(mine[c], host[c]) for c in ("estimate", "std_error"))
                report["null"][f"{label}/{target}"] = gap
                if not gap <= REPLAY_TOL:
                    failures.append(f"{label} at {target}: misses JS by {gap}")
    report["max_replay_gap"] = max(report["replay"].values(), default=float("nan"))
    report["max_null_gap"] = max(report["null"].values(), default=float("nan"))
    if failures:
        raise RuntimeError("controls failed:\n  " + "\n  ".join(failures))
    return report


def rows_path(out: Path, replicate: int) -> Path:
    """The replayed rows of one draw."""
    return Path(out) / f"rows-r{replicate:06d}.csv.gz"


def _replay_and_write(
    replicate: int,
    cache_dir: Path,
    stage: str,
    out: Path,
    candidates: Sequence[str] | None,
) -> int:
    path = rows_path(out, replicate)
    if path.exists():
        return replicate
    rows, report = replay_draw(replicate, cache_dir, stage, candidates=candidates)
    text = json.dumps(pilot._jsonable(report), indent=2, default=str)
    _write_atomic(
        Path(out) / f"controls-r{replicate:06d}.json", lambda handle: handle.write(text.encode())
    )
    frame = pd.DataFrame(rows)
    _write_atomic(
        path,
        lambda handle: frame.to_csv(
            handle, index=False, compression={"method": "gzip"}, float_format="%.17g"
        ),
    )
    return replicate


def load_screen_rows(out: Path) -> pd.DataFrame:
    """Every replayed draw's rows under ``out``."""
    paths = sorted(Path(out).glob("rows-r*.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"no screen rows under {out}")
    return pd.concat(
        [
            pd.read_csv(path, float_precision="round_trip", keep_default_na=False, na_values=[""])
            for path in paths
        ],
        ignore_index=True,
    )


# ---------------------------------------------------------------------------------- reading


def pilot_reference(root: Path = pilot.PILOT_HOME) -> dict[str, dict[str, float]]:
    """Per target, JS's SD, standardized bias and SE ratio over the committed pilot draws."""
    rows = pilot.load_rows(root)
    js = rows[(rows["arm"] == "JS") & rows["estimate"].notna()]
    out = {}
    for target, group in js.groupby("target"):
        sd = float(group["estimate"].std(ddof=1))
        out[str(target)] = {
            "sd": sd,
            "bias": float((group["estimate"] - group["truth"]).mean() / sd),
            "se_ratio": float(group["std_error"].mean() / sd),
            "draws": int(group["replicate"].nunique()),
        }
    return out


def _wide(rows: pd.DataFrame, value: str) -> pd.DataFrame:
    return rows.pivot_table(index=["replicate", "target"], columns="arm", values=value)


def _paired(wide: pd.DataFrame, left: str, right: str, target: str, sd: float) -> dict:
    """The paired mean of ``left - right`` at ``target`` in SD units, and its SE."""
    if left not in wide or right not in wide:
        return {"delta": float("nan"), "se": float("nan"), "draws": 0}
    d = (wide[left] - wide[right]).xs(target, level="target").dropna() / sd
    return {
        "delta": float(d.mean()) if len(d) else float("nan"),
        "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan"),
        "draws": len(d),
    }


def _candidates_in(rows: pd.DataFrame) -> list[str]:
    return [c for c in CANDIDATES if c in set(rows["arm"])]


def read(
    rows: pd.DataFrame, stage: str, reference: Mapping[str, Mapping[str, float]] | None = None
) -> dict[str, Any]:
    """The stage A kill readings or the stage B rule table (plan section 3), as a dict.

    Every bias and difference is in units of JS's SD over the committed pilot (``reference``,
    :func:`pilot_reference`); without the pilot, the screen's own JS SD is the unit and the
    report says so.
    """
    unit = "pilot JS SD"
    if reference is None:
        try:
            reference = pilot_reference()
        except FileNotFoundError:
            unit = "screen JS SD"
            reference = {}
    js = rows[rows["arm"] == "JS"]
    sd = {
        target: float(reference[target]["sd"])
        if target in reference
        else float(js[js["target"] == target]["estimate"].std(ddof=1))
        for target in study.TARGETS
    }
    if stage == "A":
        return _read_a(rows, sd, reference, unit)
    if stage == "B":
        return _read_b(rows, sd, reference, unit)
    raise KeyError(stage)


def _js_sanity(rows: pd.DataFrame, sd: dict, reference: Mapping) -> dict[str, Any]:
    js = rows[rows["arm"] == "JS"]
    out = {}
    for target in study.TARGETS:
        group = js[js["target"] == target].dropna(subset=["estimate"])
        bias = float((group["estimate"] - group["truth"]).mean() / sd[target])
        pilot_bias = reference.get(target, {}).get("bias", float("nan"))
        limit = 2.5 / np.sqrt(max(len(group), 1))
        out[target] = {
            "bias": bias,
            "pilot_bias": pilot_bias,
            "within": bool(abs(bias - pilot_bias) <= limit) if np.isfinite(pilot_bias) else None,
        }
    return out


def _read_a(rows: pd.DataFrame, sd: dict, reference: Mapping, unit: str) -> dict[str, Any]:
    estimates = _wide(rows, "estimate")
    r2 = _wide(rows, "r2")
    kill = {}
    for candidate in _candidates_in(rows):
        by_target = {t: _paired(estimates, candidate, "JS", t, sd[t]) for t in study.TARGETS}
        passes = all(by_target[t]["delta"] <= -0.03 for t in ("ate_t5", "risk_always_t5"))
        kill[candidate] = {"by_target": by_target, "continues": bool(passes)}
    remainder = {}
    for arm in ("JS", "JI", "JS0"):
        if arm not in estimates or "KS" not in estimates:
            continue
        remainder[arm] = {}
        for target in study.TARGETS:
            gap = (estimates[arm] - estimates["KS"]).xs(target, level="target")
            r = r2[arm].xs(target, level="target")
            both = pd.concat([gap, r], axis=1).dropna()
            d = (both.iloc[:, 0] - both.iloc[:, 1]) / sd[target]
            se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
            remainder[arm][target] = {
                "r2": float(both.iloc[:, 1].mean() / sd[target]),
                "js_minus_ks": float(both.iloc[:, 0].mean() / sd[target]),
                "agrees": bool(abs(float(d.mean())) <= 3 * se) if np.isfinite(se) else None,
            }
    d4 = {
        arm: {
            target: [float(group[f"d4_n{t}"].mean()) for t in NODES]
            for target, group in rows[rows["arm"] == arm].groupby("target")
        }
        for arm in ["JS", *_candidates_in(rows)]
        if arm in set(rows["arm"])
    }
    gaps = {}
    for candidate in _candidates_in(rows):
        part = rows[rows["arm"] == candidate]
        if part["icgap_var"].notna().any():
            gaps[candidate] = {
                str(target): {
                    "var_ratio": float((group["icgap_var"] / group["ic_var"]).mean()),
                    "cov_ratio": float((group["icgap_cov"] / group["ic_var"]).mean()),
                }
                for target, group in part.groupby("target")
            }
    return {
        "stage": "A",
        "unit": unit,
        "draws": int(rows["replicate"].nunique()),
        "kill": kill,
        "survivors": [c for c, v in kill.items() if v["continues"]],
        "remainder": remainder,
        "d4": d4,
        "ic_gap": gaps,
        "js_sanity": _js_sanity(rows, sd, reference),
    }


def _se_ratio(rows: pd.DataFrame, arm: str, target: str) -> float:
    group = rows[(rows["arm"] == arm) & (rows["target"] == target)].dropna(subset=["estimate"])
    if len(group) < 2:
        return float("nan")
    return float(group["std_error"].mean() / group["estimate"].std(ddof=1))


def _rmse(rows: pd.DataFrame, arm: str, target: str) -> float:
    group = rows[(rows["arm"] == arm) & (rows["target"] == target)].dropna(subset=["estimate"])
    return float(np.sqrt(np.mean((group["estimate"] - group["truth"]) ** 2)))


S_FREE_TARGETS = ("ate_t3", "ate_t5", "risk_always_t5", "risk_never_t5")


def _rules(rows: pd.DataFrame, candidate: str, sd: dict, reference: Mapping) -> dict[str, Any]:
    estimates = _wide(rows, "estimate")
    construction, control = (
        ("KS-ISO", "ISO-shuf") if candidate == "ISO" else (f"KS-{candidate}", f"XH-{candidate}")
    )
    out: dict[str, Any] = {}
    bias = {}
    for target in study.TARGETS:
        delta = _paired(estimates, candidate, "JS", target, sd[target])["delta"]
        b = reference.get(target, {}).get("bias", float("nan")) + delta
        bias[target] = {"bias": b, "pass": bool(abs(b) <= 0.15)}
    out["bias"] = {"by_target": bias, "pass": all(v["pass"] for v in bias.values())}
    jsn = rows[rows["arm"] == "JSn"]
    signed = []
    for target in S_FREE_TARGETS:
        group = jsn[jsn["target"] == target]
        sign = float(np.sign((group["estimate"] - group["truth"]).mean()))
        delta = _paired(estimates, f"JSn-{candidate}", "JSn", target, sd[target])["delta"]
        signed.append(sign * delta)
    pooled = float(np.mean(signed))
    out["s_free"] = {"pooled": pooled, "pass": bool(pooled <= -0.07)}
    floor, ceiling = {}, {}
    for target in study.TARGETS:
        paired = _se_ratio(rows, candidate, target) / _se_ratio(rows, "JS", target)
        js_ratio = reference.get(target, {}).get("se_ratio", float("nan"))
        floor[target] = js_ratio * paired
        ceiling[target] = paired - 1.0
    part = rows[rows["arm"] == candidate]
    coverage = float(part["covered"].mean())
    pooled_floor = float(np.mean(list(floor.values())))
    out["se_floor"] = {
        "by_target": floor,
        "pooled": pooled_floor,
        "coverage": coverage,
        "pass": bool(pooled_floor >= 0.97 and min(floor.values()) >= 0.93 and coverage >= 0.935),
    }
    out["se_ceiling"] = {
        "by_target": ceiling,
        "pass": bool(max(ceiling.values()) <= 0.05),
    }
    built = {t: _paired(estimates, construction, "KS", t, sd[t])["delta"] for t in study.TARGETS}
    out["construction"] = {
        "arm": construction,
        "by_target": built,
        "pass": bool(max(abs(v) for v in built.values()) <= 0.03),
    }
    shift = _paired(estimates, control, candidate, "ate_t5", sd["ate_t5"])
    out["control"] = {
        "arm": control,
        **shift,
        "pass": bool(abs(shift["delta"]) > 3 * shift["se"]),
    }
    ratios = {t: _rmse(rows, candidate, t) / _rmse(rows, "JS", t) for t in study.TARGETS}
    out["rmse"] = {"by_target": ratios, "pass": bool(max(ratios.values()) <= 1.05)}
    out["pass"] = all(rule["pass"] for rule in out.values() if isinstance(rule, dict))
    return out


def _read_b(rows: pd.DataFrame, sd: dict, reference: Mapping, unit: str) -> dict[str, Any]:
    ruled = rows[rows["replicate"] >= STAGE_B_FIRST]
    table = {c: _rules(ruled, c, sd, reference) for c in _candidates_in(rows)}
    reading = {c: _rules(rows, c, sd, reference) for c in _candidates_in(rows)}
    passing = [c for c, rules in table.items() if rules["pass"]]
    ranked = sorted(
        passing,
        key=lambda c: (
            abs(table[c]["bias"]["by_target"]["ate_t5"]["bias"]),
            table[c]["rmse"]["by_target"]["ate_t5"],
            PARAMETER_ORDER.index(c),
        ),
    )
    return {
        "stage": "B",
        "unit": unit,
        "rule_draws": int(ruled["replicate"].nunique()),
        "rules": table,
        "all_draws_reading": reading,
        "passing": passing,
        "winner": ranked[0] if ranked else None,
        "js_sanity": _js_sanity(ruled, sd, reference),
    }


# ------------------------------------------------------------------------------------- main


def _guard(path: Path, n: int) -> None:
    if Path(path).resolve().is_relative_to(study.ROOT.resolve()):
        raise SystemExit(f"refused: the screen writes outside the repository, not under {path}")
    pilot._guard(None, n)


def main(argv: Sequence[str] | None = None) -> None:
    """``cache``, ``replay`` or ``read``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("command", choices=("cache", "replay", "read"))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--draws", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--cache", type=Path, default=Path("/var/tmp/sd2-cache"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--stage", choices=("A", "B"), default="A")
    parser.add_argument("--candidates", nargs="*", default=None)
    parser.add_argument("--n", type=int, default=study.PRIMARY_N)
    known = parser.parse_args(argv)
    draws = range(known.start, known.start + known.draws)
    if known.command == "cache":
        _guard(known.cache, known.n)
        done = map_parallel(
            functools.partial(cache_draw, cache_dir=known.cache, n=known.n),
            list(draws),
            n_jobs=known.jobs,
        )
        print(json.dumps([str(path) for path in done], indent=2))
        return
    if known.out is None:
        raise SystemExit("refused: replay and read need --out")
    if known.command == "replay":
        _guard(known.out, known.n)
        done = map_parallel(
            functools.partial(
                _replay_and_write,
                cache_dir=known.cache,
                stage=known.stage,
                out=known.out,
                candidates=known.candidates,
            ),
            list(draws),
            n_jobs=known.jobs,
        )
        print(json.dumps({"stage": known.stage, "draws": done}))
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = read(load_screen_rows(known.out), known.stage)
    print(json.dumps(pilot._jsonable(report), indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
