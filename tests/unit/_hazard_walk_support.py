"""Fixtures and records of the node-wise hazard walk, for its golden witnesses (X137 part 2c).

The walk computes its row-local arithmetic in row blocks (``hazard._WALK_BLOCK``).  Its golden
records were taken by :func:`golden_records` at ``55f03a8b``, before any walk function was
blocked, and are stored in :data:`GOLDEN_PATH`.  Regenerate them only from that commit::

    PYTHONPATH=src python -m tests.unit._hazard_walk_support > tests/unit/golden/hazard_walk.json

Each fixture is built from numpy draws alone (no learner, no solver), so a record moves only
when the walk's arithmetic does.  :func:`walks` names the branches: a single node, bounded
nodes, full and empty cells, a slot state whose held cells differ by unit (with a loss-weighted
walk), trimmed weights, competing risks with several regimens and horizons, treatment paths
(with and without a trim), a working-model combination, a declared stopping rule and
``iterate="best"``.  Two small fits through :class:`~cleverly.longitudinal.LTMLE` with
deterministic learners add the end-to-end route.

A record of an array is its shape, its strides and a sha256 of its bytes in memory order.
:func:`environment` records the platform
primitives the walk calls (``exp``, ``log``, ``expit``, ``xlogy``, ``linalg.solve``).  They give
other bits on other CPUs, and then every walk record moves with them, so the golden comparison
runs only where they give the golden run's bits; elsewhere the blocked walk is compared with the
walk in one block on the same platform.
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.special import expit, xlogy
from sklearn.base import BaseEstimator, ClassifierMixin

from cleverly.fluctuation._score import StopContext
from cleverly.longitudinal import hazard as hz
from cleverly.longitudinal.hazard import HazardBounds, HazardInputs, HazardState, MSMTargets
from cleverly.utils.bounds import OutcomeFloor

#: The golden records, taken at ``55f03a8b``.
GOLDEN_PATH = Path(__file__).parent / "golden" / "hazard_walk.json"

#: The walk's step cap in the records: enough steps to accept and reject candidates.
MAX_STEPS = 25


def digest(array: Any) -> dict[str, Any]:
    """Shape, strides and sha256 of the bytes in memory order."""
    a = np.asarray(array)
    return {
        "shape": list(a.shape),
        "strides": list(a.strides),
        "sha256": hashlib.sha256(np.ravel(a, order="K").tobytes()).hexdigest(),
    }


def value_digest(array: Any) -> dict[str, Any]:
    """:func:`digest` of the values alone, in C order, without the strides."""
    a = np.ascontiguousarray(np.asarray(array))
    out = digest(a)
    del out["strides"]
    return out


def floats(values: Any) -> list[str]:
    """Every value in ``float.hex``, in order."""
    return [float(v).hex() for v in np.ravel(np.asarray(values, dtype=float))]


def environment() -> dict[str, Any]:
    """The bits of the platform primitives the walk reads, on fixed inputs."""
    rng = np.random.default_rng(0)
    x = rng.normal(scale=4.0, size=4096)
    m = rng.normal(size=(6, 6)) + 6.0 * np.eye(6)
    return {
        "exp": value_digest(np.exp(x)),
        "log": value_digest(np.log(np.abs(x) + 1e-3)),
        "expit": value_digest(expit(x)),
        "xlogy": value_digest(xlogy(np.abs(x), np.abs(x[::-1]) + 0.5)),
        "solve": value_digest(np.linalg.solve(m, x[:6])),
        "mean": value_digest(x.reshape(64, 64).mean(axis=-1)),
    }


# ------------------------------------------------------------------------- fixtures


@dataclass(frozen=True)
class Walk:
    """One synthetic walk: the start state, the inputs, the horizons and the walk options."""

    state: HazardState
    inputs: HazardInputs
    horizons: tuple[int, ...]
    options: dict[str, Any]
    combination: MSMTargets | None = None


def fitted_walk_inputs(result: Any, node_bounds: HazardBounds | None = None) -> HazardInputs:
    """The targeting inputs of a hazard fit, with the interval its walks were clipped into."""
    recipe = result.replay_recipe
    cumulative = [
        result.mechanism.cumulative(result.data, level, result.config.g_bounds)
        for level in recipe.hazard.levels
    ]
    inputs = hz.hazard_inputs(
        result.data, recipe.plans, cumulative, alpha=recipe.alpha, node_bounds=node_bounds
    )
    hazards = result.initial_hazards.hazards
    horizons = sorted({fit.horizon for fit in result.fits.values()})
    floors = hz.hazard_floors(recipe.alpha, inputs, hazards, horizons)
    return replace(inputs, floor=hz.walk_floor(floors, inputs, hazards))


def _hazards(rng: np.random.Generator, shape: tuple[int, ...], causes: int) -> np.ndarray:
    lam = rng.uniform(0.03, 0.3, size=(*shape, causes))
    return lam / np.maximum(1.0, lam.sum(axis=-1, keepdims=True) / 0.6)


def _panel(
    rng: np.random.Generator, n: int, times: int, causes: int, rates: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(n, T)`` at risk and ``(n, T, J)`` events drawn from ``(n, T, J)`` hazards."""
    at_risk = np.zeros((n, times), dtype=bool)
    events = np.zeros((n, times, causes))
    alive = np.ones(n, dtype=bool)
    for k in range(times):
        alive &= rng.uniform(size=n) > 0.08  # censoring before the node
        at_risk[:, k] = alive
        u = rng.uniform(size=n)
        edges = np.cumsum(rates[:, k], axis=1)
        cause = np.argmax(u[:, None] < edges, axis=1)
        happened = alive & (u < edges[:, -1])
        events[happened, k, cause[happened]] = 1.0
        alive &= ~happened
    return at_risk, events


def held_walk(
    seed: int,
    *,
    n: int = 61,
    times: int = 4,
    levels: int = 2,
    causes: int = 1,
    regimens: int = 2,
    horizons: tuple[int, ...] = (2, 4),
    full_at: tuple[int, int] | None = None,
    empty_at: tuple[int, int, int] | None = None,
    bounded: tuple[int, ...] = (),
    trimmed: bool = False,
    options: dict[str, Any] | None = None,
) -> Walk:
    """A walk at a baseline treatment of ``levels`` levels (a level state)."""
    rng = np.random.default_rng(seed)
    observed = rng.integers(0, levels, size=n)
    lam = _hazards(rng, (n, times, levels), causes)
    rates = lam[np.arange(n), :, observed].copy()
    if full_at is not None:
        k, level = full_at
        rates[observed == level, k] = 0.0
        rates[observed == level, k, 0] = 1.0
    if empty_at is not None:
        k, level, j = empty_at
        rates[observed == level, k, j] = 0.0
    at_risk, events = _panel(rng, n, times, causes, rates)
    weights = rng.uniform(0.5, 1.5, size=n)
    weights /= weights.mean()
    node_bounds = None
    if bounded:
        mask = np.zeros(times, dtype=bool)
        mask[list(bounded)] = True
        lower = np.where(mask[:, None], 0.01, 0.0) * np.ones((times, causes))
        scale = np.where(mask[:, None], 0.55, 1.0) * np.ones((times, causes))
        node_bounds = HazardBounds(mask, lower, scale)
    empty, full, excluded = hz._held_cells(at_risk, events, weights, observed, levels, node_bounds)
    if full_at is not None:
        assert full[full_at]
    if empty_at is not None:
        assert empty[empty_at]
    q = rng.dirichlet(np.ones(levels), size=(regimens, n))
    inverse = 1.0 / rng.uniform(0.15, 0.9, size=(n, times, levels))
    inputs = HazardInputs(
        at_risk=at_risk,
        events=events,
        observed=observed.astype(np.int64),
        inverse=inverse,
        q=q,
        weights=weights,
        floor=OutcomeFloor.fixed(float(expit(4.0))),
        empty=empty,
        full=full,
        node_bounds=node_bounds,
        excluded=excluded,
        weight=rng.uniform(0.2, 3.0, size=(regimens, n, times, levels)) if trimmed else None,
    )
    state = HazardState.from_hazards(lam, inputs.bounds, empty, full, node_bounds)
    return Walk(state, inputs, horizons, dict(options or {}))


def slot_walk(seed: int, *, n: int = 53, times: int = 3, slots: int = 3, causes: int = 2) -> Walk:
    """A loss-weighted walk on a slot state, whose held cells differ by unit.

    Slot ``u`` of unit ``i`` reads cell ``(u + i) % K``, so a full and an empty cell land at a
    different slot of each unit, as a modified treatment policy's slots do.
    """
    rng = np.random.default_rng(seed)
    n_cells = slots + 1
    cells = (np.arange(slots)[None, :] + np.arange(n)[:, None]) % n_cells
    observed = rng.integers(0, slots, size=n)
    keys = cells[np.arange(n), observed]
    lam = _hazards(rng, (n, times, slots), causes)
    rates = lam[np.arange(n), :, observed].copy()
    rates[keys == 1, 1] = 0.0
    rates[keys == 1, 1, 1] = 1.0  # cell 1 is full at node 2
    rates[keys == 2, 0, 0] = 0.0  # cell 2 holds no event of cause 1 at node 1
    at_risk, events = _panel(rng, n, times, causes, rates)
    weights = rng.uniform(0.5, 1.5, size=n)
    weights /= weights.mean()
    empty, full, _ = hz._held_cells(at_risk, events, weights, keys, n_cells, None)
    assert full[1, 1] and empty[0, 2, 0]
    inputs = HazardInputs(
        at_risk=at_risk,
        events=events,
        observed=observed.astype(np.int64),
        inverse=1.0 / rng.uniform(0.2, 0.9, size=(n, times, slots)),
        q=rng.dirichlet(np.ones(slots), size=(1, n)),
        weights=weights,
        floor=OutcomeFloor.fixed(float(expit(4.0))),
        empty=empty,
        full=full,
        loss_weight=rng.uniform(0.3, 2.5, size=(n, times)),
        cells=cells.astype(np.int64),
    )
    held_empty, held_full = inputs.held_cells()
    assert held_full.ndim == 3 and held_full.any()
    state = HazardState.from_hazards(lam, inputs.bounds, held_empty, held_full)
    return Walk(state, inputs, (1, 3), {})


#: The treatment paths of :func:`path_walk`: ``(a_1, a_2)`` with decisions at nodes 1 and 3.
PATHS = ((0, 0), (0, 1), (1, 1))


def path_walk(seed: int, *, n: int = 47, causes: int = 2, trimmed: bool = False) -> Walk:
    """A walk over treatment paths: a decision at nodes 1 and 3 of four (a multinode walk).

    Unit ``i`` follows path ``(a_1, a_2)``; the path ``(1, 0)`` is no slot, so a unit on it is
    scored at nodes 1 and 2 only, through slot ``(1, 1)``.
    """
    rng = np.random.default_rng(seed)
    times, slots, regimens = 4, len(PATHS), 2
    paths = np.array(PATHS)
    followed = rng.integers(0, 2, size=(n, 2))

    def prefix_key(path: np.ndarray, k: int) -> np.ndarray:
        return path[..., 0] if k < 2 else 2 + 2 * path[..., 0] + path[..., 1]

    cells = np.empty((n, times, slots), dtype=np.int64)
    match = np.empty((n, times, slots), dtype=bool)
    prefix = np.empty((n, times, slots), dtype=np.int64)
    observed_cells = np.empty((n, times), dtype=np.int64)
    for k in range(times):
        own = prefix_key(paths, k)
        cells[:, k] = own[None, :]
        observed_cells[:, k] = prefix_key(followed, k)
        match[:, k] = observed_cells[:, k][:, None] == own[None, :]
        first = np.array([int(np.flatnonzero(own == own[u])[0]) for u in range(slots)])
        prefix[:, k] = (np.arange(n)[:, None] * times + k) * slots + first[None, :]
    lam = _hazards(rng, (n, times, slots), causes)
    flat = lam.reshape(-1, causes)
    lam = flat[prefix].reshape(lam.shape)
    slot = np.argmax(match, axis=2)
    rates = lam[np.arange(n)[:, None], np.arange(times)[None, :], slot].copy()
    rates[observed_cells[:, 2] == 3, 2, 0] = 0.0  # prefix (0, 1): no cause-1 event at node 3
    at_risk, events = _panel(rng, n, times, causes, rates)
    weights = rng.uniform(0.5, 1.5, size=n)
    weights /= weights.mean()
    empty, full, excluded = hz._held_cells(at_risk, events, weights, observed_cells, 6, None)
    scored = at_risk & match.any(axis=2)
    inputs = HazardInputs(
        at_risk=scored,
        events=np.where(scored[:, :, None], events, 0.0),
        observed=np.asarray(np.argmax(match[:, 0, :], axis=1), dtype=np.int64),
        inverse=1.0 / rng.uniform(0.2, 0.9, size=(n, times, slots)),
        q=rng.dirichlet(np.ones(slots), size=(regimens, n)),
        weights=weights,
        floor=OutcomeFloor.fixed(float(expit(4.0))),
        empty=empty,
        full=full,
        excluded=excluded,
        cells=cells,
        prefix=prefix,
        observed_match=match,
        observed_cells=np.where(at_risk, observed_cells, -1),
        weight=rng.uniform(0.2, 3.0, size=(regimens, n, times, slots)) if trimmed else None,
    )
    held_empty, held_full = inputs.held_cells()
    state = HazardState.from_hazards(inputs.share_copies(lam), inputs.bounds, held_empty, held_full)
    return Walk(state, inputs, (2, 4), {})


def msm_walk(seed: int) -> Walk:
    """A competing-risks walk that targets a working model's coefficient scores."""
    walk = held_walk(seed, causes=2, horizons=(2, 3, 4), levels=3)
    rng = np.random.default_rng(seed + 1)
    n = walk.inputs.n
    cells = [(r, h) for r in range(2) for h in range(3)]
    p = 3
    design = np.stack(
        [
            np.column_stack([np.ones(n), np.full(n, float(r)), rng.normal(size=n) * (h + 1) / 3])
            for r, h in cells
        ],
        axis=1,
    )
    weights = rng.uniform(0.5, 1.5, size=(n, len(cells)))
    model = SimpleNamespace(
        design=design,
        weights=weights,
        weighted_design=np.asarray(design * weights[:, :, None], dtype=float),
        link="identity",
    )
    assert design.shape == (n, len(cells), p)
    combination = MSMTargets(
        model,  # type: ignore[arg-type]
        np.array([r for r, _ in cells], dtype=np.int64),
        np.array([h for _, h in cells], dtype=np.int64),
        2,
        3,
    )
    return replace(walk, combination=combination)


def walks() -> dict[str, Walk]:
    """Every synthetic fixture, by name."""
    stop = StopContext(None, 1.0)
    return {
        "single_node": held_walk(1, times=1, horizons=(1,)),
        "bounded": held_walk(2, causes=2, bounded=(1, 2), horizons=(1, 3, 4)),
        "full_cell": held_walk(3, full_at=(1, 1)),
        "empty_cell": held_walk(4, causes=2, empty_at=(2, 0, 1), horizons=(1, 2, 3, 4)),
        "full_and_empty_competing": held_walk(
            5, causes=2, levels=3, regimens=3, full_at=(2, 2), empty_at=(0, 1, 0)
        ),
        "slot_weighted": slot_walk(6),
        "trimmed": held_walk(7, trimmed=True),
        "trimmed_competing": held_walk(8, causes=2, regimens=3, trimmed=True, horizons=(1, 3)),
        "competing": held_walk(9, n=131, causes=2, regimens=3, horizons=(1, 2, 4)),
        "paths": path_walk(10),
        "paths_trimmed": path_walk(11, trimmed=True),
        "msm": msm_walk(12),
        "declared_rule": held_walk(
            13, causes=2, options={"stopping": "scaled_var", "stop": stop}, horizons=(2, 4)
        ),
        "declared_rule_unit_weights": _unit_weights(
            held_walk(14, options={"stopping": "sample_size", "stop": stop}),
        ),
        "best_iterate": held_walk(15, causes=2, regimens=2, options={"iterate": "best"}),
    }


def _unit_weights(walk: Walk) -> Walk:
    return replace(walk, inputs=replace(walk.inputs, weights=np.ones(walk.inputs.n)))


# ------------------------------------------------------------------------- records


def _state_record(state: HazardState) -> dict[str, Any]:
    return {
        "logits": digest(state.logits),
        "hazards": value_digest(state.hazards),
        "survival": value_digest(state.survival),
        "incidence": value_digest(state.incidence),
    }


def walk_records(walk: Walk) -> dict[str, Any]:
    """The walk-level outputs of one fixture."""
    state, inputs, horizons = walk.state, walk.inputs, walk.horizons
    rng = np.random.default_rng(99)
    record: dict[str, Any] = {}
    terms, scale, rows = hz._score_parts(state, inputs, horizons)
    record["score_parts"] = {"terms": digest(terms), "scale": digest(scale), "rows": digest(rows)}
    score, score_scale = hz.scores(state, inputs, horizons)
    record["scores"] = {"score": floats(score), "scale": floats(score_scale)}
    levels, curves = hz.influence(state, inputs, horizons)
    record["influence"] = {"levels": floats(levels), "curves": digest(curves)}
    shape = (inputs.n_regimens, inputs.n_causes, len(horizons))
    shared = rng.normal(size=shape)
    per_unit = rng.normal(size=(inputs.n, *shape))
    record["direction"] = {
        "shared": value_digest(hz.direction(state, inputs, horizons, shared)),
        "per_unit": value_digest(hz.direction(state, inputs, horizons, per_unit)),
    }
    # The start state is read last, so the scores above fill its arrays through the blocked
    # path rather than reading arrays this record filled whole.
    record["start"] = _state_record(state)
    record["walk_loss"] = {
        "all": float(hz.walk_loss(state, inputs)).hex(),
        "first": float(hz.walk_loss(state, inputs, last_node=1)).hex(),
        "terms": value_digest(hz._walk_terms(state, inputs)),
    }
    options = {"max_steps": MAX_STEPS, "warn": False, **walk.options}
    targets = tuple(("r", None, h) for h in range(int(np.prod(shape))))
    final, fit = hz.walk_curve(
        state,
        inputs,
        horizons,
        targets,  # type: ignore[arg-type]
        step_size=0.5,
        tol=1e-12,
        combination=walk.combination,
        **options,
    )
    record["walk"] = {
        "state": _state_record(final),
        "n_iter": fit.n_iter,
        "converged": fit.converged,
        "failure": fit.failure,
        "score_initial": floats(fit.score_initial),
        "score": floats(fit.score),
        "score_scale": floats(fit.score_scale),
        "trace": floats(fit.trace),
        "initial_levels": floats(fit.initial_levels),
        "sigma": floats(fit.sigma),
        "norm_trace": floats(fit.norm_trace),
        "walk_loss_trace": floats(fit.walk_loss_trace),
        "thresholds": None if fit.thresholds is None else floats(fit.thresholds),
        "rule_ratio": None if fit.rule_ratio is None else float(fit.rule_ratio).hex(),
        "best_iterate": fit.best_iterate,
    }
    levels, curves = hz.influence(final, inputs, horizons)
    record["walk"]["levels"] = floats(levels)
    record["walk"]["curves"] = digest(curves)
    return record


# ------------------------------------------------------------------------- end to end


class Tilted(ClassifierMixin, BaseEstimator):
    """A deterministic classifier: the weighted training mean, tilted by the design's rows.

    Its predictions are numpy arithmetic alone, so an end-to-end record does not move with a
    solver's release.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Tilted:
        mean = float(np.average(np.asarray(y, dtype=float), weights=sample_weight))
        self.mean_ = min(max(mean, 0.05), 0.95)
        self.centre_ = np.asarray(X, dtype=float).mean(axis=0)
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float) - self.centre_
        shift = 0.4 * np.tanh(x.sum(axis=1) / max(x.shape[1], 1))
        p = expit(np.log(self.mean_ / (1.0 - self.mean_)) + shift)
        return np.column_stack([1.0 - p, p])


#: The end-to-end fits: ``(causes, settings)``.
FITS: dict[str, tuple[int, dict[str, Any]]] = {
    "one_cause": (1, {}),
    "competing": (2, {"n_folds": 3}),
    "competing_rule_best": (2, {"stopping": "scaled_var", "iterate": "best"}),
}


def fit_result(name: str) -> Any:
    """One end-to-end node-wise hazard one-step fit."""
    from cleverly.datasets import make_point_survival
    from cleverly.longitudinal import LTMLE

    causes, settings = FITS[name]
    frame, _ = make_point_survival(n=240, seed=5, layout="wide", causes=causes, n_times=4)
    if causes == 1:
        outcome: Any = [f"Y{t}" for t in range(1, 5)]
    else:
        outcome = {
            "relapse": [f"R{t}" for t in range(1, 5)],
            "death": [f"D{t}" for t in range(1, 5)],
        }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE(
            {"never": 0, "always": 1},
            reference="never",
            random_state=0,
            survival_model="hazard",
            targeting="one_step",
            simultaneous=False,
            outcome_learner=Tilted(),
            treatment_learner=Tilted(),
            censoring_learner=Tilted(),
            **{"n_folds": 1, **settings},
        ).fit(
            frame,
            outcome=outcome,
            treatment="A",
            baseline=["W1", "W2"],
            censoring=[f"C{t}" for t in range(1, 5)],
        )


def fit_record(name: str) -> dict[str, Any]:
    """Every estimate and influence curve of :func:`fit_result`."""
    record: dict[str, Any] = {}
    for key, fit in fit_result(name).fits.items():
        record[str(key)] = {
            "psi": float(fit.psi_scaled).hex(),
            "curve": value_digest(fit.influence_curve_scaled),
            "n_iter": None if fit.hazard is None else fit.hazard.n_iter,
        }
    return record


def golden_records() -> dict[str, Any]:
    """Every record: the environment, each synthetic walk and each end-to-end fit."""
    return {
        "environment": environment(),
        "walks": {name: walk_records(walk) for name, walk in walks().items()},
        "fits": {name: fit_record(name) for name in FITS},
    }


def _render(records: dict[str, Any]) -> str:
    return json.dumps(records, indent=1) + "\n"


if __name__ == "__main__":
    sys.stdout.write(_render(golden_records()))
