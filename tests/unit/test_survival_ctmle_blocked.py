"""``SurvivalCTMLE``'s pooled censoring fit over row blocks (X169-F2).

The censoring candidates are fitted without building the stacked person-node design: the rows
are made one block at a time (``_StackedDesign``), the aliasing reads the ``R`` factor of a
tall-skinny QR (``_active_columns_blocked``) and Newton's sums run over the blocks
(``_newton_blocked``).  These checks hold the blocked fit to the dense fit it replaces, whose
code is copied here as the reference: same active columns, the same coefficients to rounding,
the same convergence and the same selection.  The last partial block is a component that a
whole-fit check could miss when the block size divides the rows, so a forced block size of 7
and a committed mutation that drops it witness it.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly.learners import GLM
from cleverly.learners.crossfit import Folds
from cleverly.learners.glm import _ALIAS_TOLERANCE, _active_columns, _active_columns_blocked
from cleverly.longitudinal import LongitudinalData, SurvivalCTMLE
from cleverly.longitudinal import collaborative as module

ARMS = {"a1": 1, "a0": 0}
BOUNDS = (0.01, 1.0)


# ------------------------------------------------------------------ the dense reference


def _dense_newton(design: Any, target: Any, weights: Any) -> module._Logistic:
    """The dense Newton fit the blocked one replaced (``collaborative._newton`` at 4b50873d)."""
    full = np.column_stack([np.ones(design.shape[0]), design])
    active = _active_columns(full, weights)
    x = full[:, active]
    coef = np.zeros(x.shape[1])
    converged = False
    deviance = _dense_deviance(x, coef, target, weights)
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(module._GLM_MAX_ITER):
            mu = expit(x @ coef)
            score = x.T @ (weights * (target - mu))
            information = (x * (weights * mu * (1.0 - mu))[:, None]).T @ x
            try:
                move = np.linalg.solve(information, score)
            except np.linalg.LinAlgError:
                move = np.linalg.lstsq(information, score, rcond=None)[0]
            if not np.all(np.isfinite(move)):
                break
            for _ in range(module._GLM_HALVINGS):
                trial = _dense_deviance(x, coef + move, target, weights)
                if np.isfinite(trial):
                    break
                move = move / 2.0
            else:
                break
            coef = coef + move
            deviance = trial
            if np.max(np.abs(move)) <= module._GLM_TOL * (1.0 + np.max(np.abs(coef))):
                converged = True
                break
        if not np.isfinite(deviance):
            converged = False
        eta = x @ coef
        if np.any(np.abs(eta[weights > 0]) > module._SEPARATION_ETA):
            converged = False
    return module._Logistic(coef, active, converged)


def _dense_deviance(x: Any, coef: Any, target: Any, weights: Any) -> float:
    with np.errstate(all="ignore"):
        eta = x @ coef
        value = float(2.0 * np.sum(weights * (np.logaddexp(0.0, eta) - target * eta)))
    return value if np.isfinite(value) else np.inf


def _stack(design: module._StackedDesign) -> np.ndarray:
    """The stacked design without its intercept column, as the dense fit built it."""
    return np.vstack([block.copy() for _, block in design.blocks(None)])[:, 1:]


def _dense_logistic(design: module._StackedDesign, target: Any, weights: Any) -> module._Logistic:
    return _dense_newton(_stack(design), target, weights)


# ------------------------------------------------------------------ the laws


def _frame(n: int, p: int, seed: int, n_times: int = 20) -> pd.DataFrame:
    """A law with censoring at every node that depends on ``W`` and ``A``."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, p))
    a = rng.binomial(1, expit(0.4 * w[:, 0] - 0.3 * w[:, 1]))
    time = np.full(n, float(n_times))
    event = np.zeros(n, dtype=int)
    alive = np.ones(n, dtype=bool)
    for k in range(1, n_times + 1):
        hit = alive & (rng.uniform(size=n) < expit(-3.0 + 0.5 * w[:, 0] - 0.5 * a))
        time[hit], event[hit] = k, 1
        alive &= ~hit
        if k < n_times:
            rate = expit(-3.0 + 0.4 * w[:, 1] - 0.3 * w[:, 2 % p] + 0.4 * a + 0.02 * k)
            gone = alive & (rng.uniform(size=n) < rate)
            time[gone] = k
            alive &= ~gone
    frame = pd.DataFrame(w, columns=[f"W{i + 1}" for i in range(p)])
    frame["A"], frame["time"], frame["event"] = a, time, event
    return frame


def _data(frame: pd.DataFrame) -> LongitudinalData:
    baseline = [name for name in frame.columns if name.startswith("W")]
    return LongitudinalData.from_time_to_event(
        frame, time="time", event="event", treatment="A", baseline=baseline
    )


def _designs(
    data: LongitudinalData, terms: tuple[str, ...], block_rows: int = module._G2_BLOCK_ROWS
) -> tuple[module._StackedDesign, np.ndarray, np.ndarray]:
    """The stacked design of ``terms`` on every row, its target and its weights."""
    mechanisms = module._Mechanisms(data, Folds.single(data.n), BOUNDS)
    fit_rows = mechanisms.positive
    fitted = [
        k
        for k in range(data.n_times)
        if mechanisms.censored[mechanisms.eligible[:, k] & fit_rows, k].any()
        and not mechanisms.censored[mechanisms.eligible[:, k] & fit_rows, k].all()
    ]
    members = [np.flatnonzero(mechanisms.eligible[:, k] & fit_rows) for k in fitted]
    design = module._StackedDesign(
        data.baseline,
        mechanisms.observed,
        members,
        tuple(fitted),
        [None if t == module.TREATMENT_TERM else mechanisms.covariates.index(t) for t in terms],
        block_rows,
    )
    target = np.concatenate(
        [mechanisms.censored[rows, k] for rows, k in zip(members, fitted, strict=True)]
    ).astype(float)
    weights = np.concatenate([data.weights[rows] for rows in members])
    return design, target, weights


def _sums(blocks: Iterator[tuple[slice, np.ndarray]], coef: Any, target: Any, weights: Any) -> Any:
    width = len(coef)
    information, score, deviance = np.zeros((width, width)), np.zeros(width), 0.0
    for at, x in blocks:
        mu = expit(x @ coef)
        w = weights[at]
        score += x.T @ (w * (target[at] - mu))
        information += (x * (w * mu * (1.0 - mu))[:, None]).T @ x
        eta = x @ coef
        deviance += float(np.sum(w * (np.logaddexp(0.0, eta) - target[at] * eta)))
    return information, score, deviance


# ------------------------------------------------------------------ same optimum


@pytest.mark.parametrize("p", [5, 20])
def test_the_blocked_fit_reaches_the_dense_optimum(p: int) -> None:
    data = _data(_frame(2_000, p, seed=p))
    names = tuple(data.baseline_names)
    pool = (module.TREATMENT_TERM, *names)
    rng = np.random.default_rng(p)
    term_sets = [pool, ()]
    term_sets += [
        tuple(pool[i] for i in sorted(rng.choice(len(pool), size=size, replace=False)))
        for size in rng.integers(1, len(pool), size=8)
    ]
    for terms in term_sets:
        design, target, weights = _designs(data, terms)
        assert design.n_rows > 10_000
        blocked = module._logistic_blocked(design, target, weights)
        dense = _dense_logistic(design, target, weights)
        assert np.array_equal(blocked.active, dense.active), terms
        assert blocked.converged == dense.converged
        np.testing.assert_allclose(blocked.coef, dense.coef, rtol=1e-10, atol=1e-12)


def test_the_stack_rows_are_the_dense_design_rows() -> None:
    data = _data(_frame(400, 3, seed=1, n_times=6))
    mechanisms = module._Mechanisms(data, Folds.single(data.n), BOUNDS)
    terms = (module.TREATMENT_TERM, "W2", "W1")
    design, _, _ = _designs(data, terms, block_rows=10)
    dense = np.vstack(
        [
            mechanisms._g2_design(rows, k, design.fitted, terms, None)
            for rows, k in zip(design.members, design.fitted, strict=True)
        ]
    )
    assert np.array_equal(_stack(design), dense)


# ------------------------------------------------------------------ blocked equals dense


def _dropping_last(design: module._StackedDesign) -> Iterator[tuple[slice, np.ndarray]]:
    """A mutation: every block but the last, as an off-by-one in the block loop would."""
    blocks = [(at, block.copy()) for at, block in design.blocks(None)]
    yield from blocks[:-1]


@pytest.mark.parametrize("mutated", [False, True])
def test_the_blocked_sums_equal_the_dense_sums_through_the_last_partial_block(
    mutated: bool,
) -> None:
    data = _data(_frame(300, 3, seed=2, n_times=5))
    terms = (module.TREATMENT_TERM, "W1", "W2", "W3")
    design, target, weights = _designs(data, terms, block_rows=10)
    assert design.n_rows % 10 != 0
    assert any(len(rows) % 10 for rows in design.members)
    coef = np.random.default_rng(0).normal(scale=0.3, size=design.n_columns)
    stack = np.column_stack([np.ones(design.n_rows), _stack(design)])
    dense = _sums(iter([(slice(None), stack)]), coef, target, weights)
    blocks = _dropping_last(design) if mutated else design.blocks(None)
    blocked = _sums(blocks, coef, target, weights)
    agree = all(
        np.allclose(b, d, rtol=1e-12, atol=0.0) for b, d in zip(blocked, dense, strict=True)
    )
    assert agree is not mutated


def test_a_dense_fit_is_one_block_bit_for_bit() -> None:
    rng = np.random.default_rng(3)
    design = rng.normal(size=(500, 4))
    target = rng.binomial(1, expit(design[:, 0])).astype(float)
    weights = rng.uniform(0.5, 2.0, size=500)
    fit = module._logistic(design, target, weights)
    reference = _dense_newton(design, target, weights)
    assert np.array_equal(fit.coef, reference.coef)
    assert np.array_equal(fit.active, reference.active)
    assert fit.converged == reference.converged


# ------------------------------------------------------------------ aliasing decisions


def _blocks_of(design: Any, weights: Any, size: int) -> Iterator[tuple[Any, Any]]:
    for low in range(0, design.shape[0], size):
        yield design[low : low + size], weights[low : low + size]


def _agree(design: Any, weights: Any, size: int = 7) -> tuple[Any, Any]:
    dense = _active_columns(design, weights)
    blocked = _active_columns_blocked(_blocks_of(design, weights, size), design.shape[1])
    return dense, blocked


def _with_residual(rng: Any, n: int, residual: float) -> np.ndarray:
    """Three columns: two random, and their sum plus a component of the given relative size."""
    base = rng.normal(size=(n, 2))
    orthogonal = rng.normal(size=n)
    orthogonal -= base @ np.linalg.lstsq(base, orthogonal, rcond=None)[0]
    combined = base.sum(axis=1)
    orthogonal *= residual * np.linalg.norm(combined) / np.linalg.norm(orthogonal)
    return np.column_stack([np.ones(n), base, combined + orthogonal])


def test_the_aliasing_cases_decide_as_the_dense_loop() -> None:
    rng = np.random.default_rng(4)
    n = 103
    x = rng.normal(size=(n, 3))
    ones = np.ones(n)
    weights = rng.uniform(0.2, 3.0, size=n)
    cases = {
        "duplicate": (np.column_stack([ones, x, x[:, 1]]), weights),
        "constant": (np.column_stack([ones, x, np.full(n, 2.5)]), weights),
        "zero column": (np.column_stack([ones, x, np.zeros(n)]), weights),
        "zero and negative weights": (
            np.column_stack([ones, x]),
            np.where(np.arange(n) % 5 == 0, 0.0, np.where(np.arange(n) % 7 == 0, -1.0, weights)),
        ),
        "scales 1e6 apart": (np.column_stack([ones, 1e6 * x[:, 0], 1e-6 * x[:, 1]]), weights),
        "kept at 1e-10": (_with_residual(rng, n, 1e-10), np.ones(n)),
        "dropped at 1e-12": (_with_residual(rng, n, 1e-12), np.ones(n)),
    }
    for name, (design, w) in cases.items():
        dense, blocked = _agree(design, w)
        assert np.array_equal(dense, blocked), name
    assert _agree(*cases["kept at 1e-10"])[0][-1]
    assert not _agree(*cases["dropped at 1e-12"])[0][-1]
    assert _ALIAS_TOLERANCE == 1e-11


def test_negative_weight_rows_are_dropped_before_the_root() -> None:
    rng = np.random.default_rng(5)
    design = np.column_stack([np.ones(50), rng.normal(size=(50, 2))])
    weights = np.ones(50)
    weights[-10:] = -1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, blocked = _agree(design, weights)
    assert blocked.all()


def _relative_residuals(design: Any, weights: Any) -> np.ndarray:
    """Each column's weighted Gram-Schmidt residual over its own norm, in the dense loop's order."""
    rows = weights > 0
    matrix = design[rows] * np.sqrt(weights[rows])[:, None]
    residuals = np.ones(matrix.shape[1])
    basis: list[Any] = []
    for column in range(matrix.shape[1]):
        vector = matrix[:, column].copy()
        norm = np.linalg.norm(vector)
        for unit in basis:
            vector -= (unit @ vector) * unit
        residuals[column] = np.linalg.norm(vector) / norm
        if residuals[column] >= _ALIAS_TOLERANCE:
            basis.append(vector / np.linalg.norm(vector))
    return residuals


def _planted_draw(rng: Any) -> tuple[Any, Any, int, tuple[Any, ...]]:
    """One design with a planted combination whose residual is clear of the tolerance.

    The planted residual is relative to the combination, but the column the loop measures is
    the last of the dependent set, which can sit after it.  A draw counts only when the
    measured residual is outside the band [1e-12.5, 1e-10.5] and every other column keeps a
    residual of at least 1e-3: the rounding of either path, about machine epsilon over that
    floor, then stays two orders below the gap to the tolerance.  Draws that miss are redrawn.
    """
    while True:
        n = int(rng.integers(40, 400))
        k = int(rng.integers(2, 8))
        base = rng.normal(size=(n, k)) * 10.0 ** rng.uniform(-3, 3, size=k)
        columns = [np.ones(n), *base.T]
        exponent = rng.choice([rng.uniform(-16, -12.5), rng.uniform(-10.5, -4)])
        mix = rng.normal(size=k)
        combined = base @ mix
        noise = rng.normal(size=n)
        span = np.column_stack(columns)
        noise -= span @ np.linalg.lstsq(span, noise, rcond=None)[0]
        noise *= 10.0**exponent * np.linalg.norm(combined) / np.linalg.norm(noise)
        position = int(rng.integers(1, len(columns) + 1))
        columns.insert(position, combined + noise)
        design = np.column_stack(columns)
        weights = rng.uniform(0.1, 5.0, size=n)
        weights[rng.uniform(size=n) < 0.1] = 0.0
        size = int(rng.integers(3, 50))
        residuals = np.sort(_relative_residuals(design, weights))
        measured = residuals[0]
        if residuals[1] >= 1e-3 and not 10.0**-12.5 <= measured <= 10.0**-10.5:
            return design, weights, size, (n, k, exponent, position, measured)


def test_random_planted_collinearity_decides_as_the_dense_loop() -> None:
    rng = np.random.default_rng(6)
    dropped = kept = 0
    for _ in range(200):
        design, weights, size, label = _planted_draw(rng)
        dense, blocked = _agree(design, weights, size=size)
        assert np.array_equal(dense, blocked), label
        dropped += int(not dense.all())
        kept += int(dense.all())
    # Both sides of the tolerance are exercised.
    assert dropped >= 40
    assert kept >= 40


# ------------------------------------------------------------------ the whole fit


def test_the_selection_and_risks_equal_the_dense_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    data = _data(_frame(600, 3, seed=7, n_times=6))

    def fit() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return SurvivalCTMLE(
                ARMS,
                reference="a0",
                horizons=[3, 6],
                outcome_learner=GLM(family="binomial"),
                selection_folds=3,
                random_state=0,
            ).fit(data)

    blocked = fit()
    # The whole fit again with every node's members split over many blocks of 7 rows, so the
    # fit's own censoring path sums partial blocks, not only the design helper.
    monkeypatch.setattr(module, "_G2_BLOCK_ROWS", 7)
    small = fit()
    monkeypatch.undo()
    monkeypatch.setattr(module, "_logistic_blocked", _dense_logistic)
    dense = fit()
    for streamed in (blocked, small):
        assert streamed.selection.keys() == dense.selection.keys()
        moved = 0
        for key, record in streamed.selection.items():
            other = dense.selection[key]
            assert record.moves == other.moves, key
            assert record.selected == other.selected
            assert record.dropped_terms == other.dropped_terms
            moved += sum(1 for move in record.moves if move is not None and move[0] == "g2")
        # The law censors on W2, W3 and A, so the g2 pool moves: the witness is not vacuous.
        assert moved > 0
        for name in streamed.estimates:
            np.testing.assert_allclose(
                streamed[name].psi, dense[name].psi, rtol=1e-10, atol=1e-12, err_msg=name
            )
