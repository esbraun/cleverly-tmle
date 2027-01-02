"""A projection's targeting walk does not read how the user codes its basis (X351).

The terms of a working model or a conditional contrast can be coded in many ways: age in years or
centred, a feature as 0/1 or 1/0.  The submodel is the same at each.  The one-step walk, the
bounded step, the declared stopping rules and the ranking of the iterates must be so as well.

The first half checks the solvers on arrays, against a reference written here in plain ``numpy``.
The second half checks fits.  Their propensity is constant and their outcome regression is least
squares, which a recoding does not change, so the targeting step is all that could move them.
"""

from __future__ import annotations

import dataclasses
import importlib
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._pooled_targeting import solve_pooled
from cleverly.bases import Linear, Modifiers
from cleverly.data import CausalData
from cleverly.effect_modification import EffectModification
from cleverly.estimators import CTMLE, DRTMLE, TMLE, targeting
from cleverly.exceptions import ConvergenceWarning
from cleverly.fluctuation import _basis, _score, iterative, one_step, submodel
from cleverly.fluctuation._basis import FreeBasis, Whitening
from cleverly.fluctuation._score import NO_ROOT_WARNING, StopContext, joint_rule_ratio
from cleverly.fluctuation.iterative import InitialFit, solve_fluctuation
from cleverly.fluctuation.one_step import solve_one_step
from cleverly.fluctuation.submodel import Submodel, restrict, stitch, stratify
from cleverly.learners.crossfit import random_partition
from cleverly.longitudinal import LTMLE
from cleverly.msm import MSM
from cleverly.utils.bounds import OutcomeFloor
from cleverly.validation.score import score_check
from tests.unit._source_mutation import mutate

#: The module, whose name on the package is the function.
tmle = importlib.import_module("cleverly.estimators.tmle")

RULES = ("scaled_var", "sample_size")
ALPHA = 0.9995
FLOOR = OutcomeFloor.fixed(ALPHA)


# ---- Laws and solvers on arrays -----------------------------------------------------------------


@dataclasses.dataclass
class Law:
    """A binary-treatment law on the ``[0, 1]`` scale, its initial fit and its raw basis."""

    y: np.ndarray
    q: np.ndarray
    basis: np.ndarray
    g: np.ndarray
    a: np.ndarray
    weights: np.ndarray

    @property
    def n(self) -> int:
        return self.y.size

    @property
    def initial(self) -> InitialFit:
        return InitialFit(self.q, {1.0: self.q, 0.0: self.q})

    def covariate(self, coding: Any = None) -> np.ndarray:
        x = self.basis if coding is None else self.basis @ coding
        return (self.a / self.g - (1 - self.a) / (1 - self.g))[:, None] * x

    def submodel(self, coding: Any = None, *, free: bool = True) -> Submodel:
        x = self.basis if coding is None else self.basis @ coding
        return Submodel(
            self.covariate(coding),
            {1.0: x / self.g[:, None], 0.0: -x / (1 - self.g)[:, None]},
            tuple(f"b{j}" for j in range(x.shape[1])),
            "effect_modification",
            free_basis=free,
        )


def law(kind: str = "binary", seed: int = 0, n: int = 300) -> Law:
    """Moderate, rare-outcome, poor-overlap, uneven-weight and lone-row laws."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)
    feature = rng.binomial(1, 0.2, n).astype(float)
    if kind == "lone":
        feature = (np.arange(n) == 7).astype(float)
    w = rng.normal(size=n)
    g = expit((1.8 if kind == "overlap" else 0.3) * w).clip(0.01, 0.99)
    a = rng.binomial(1, g).astype(float)
    if kind == "rare":
        y = rng.binomial(1, expit(-3.5 + 0.5 * w + 0.3 * a + 0.8 * a * v)).astype(float)
        q = np.full(n, expit(-3.2))
    else:
        y = rng.binomial(1, expit(0.5 * w + a * (0.5 + 0.7 * v))).astype(float)
        q = expit(0.4 * w - 0.2)
    weights = np.exp(rng.normal(size=n)) if kind == "weights" else np.ones(n)
    if kind == "lone":
        y[7] = 0.7  # Strictly inside, or no finite coefficient fits the row.
    basis = np.column_stack([np.ones(n), v, feature])
    return Law(y, q, basis, g, a, weights / weights.mean())


#: A mixing of all three columns, with shifts and units a user could bring.
MIXED = np.array([[1.0, 50.0, -1.1], [0.0, 10.0, 0.7], [0.3, 0.0, 3.4]])


def walk(at: Law, coding: Any = None, *, free: bool = True, **options: Any) -> Any:
    options = {"warn": False, "floor": FLOOR, **options}
    return solve_one_step(at.y, at.initial, at.submodel(coding, free=free), at.weights, **options)


def bounded(at: Law, coding: Any = None, *, free: bool = True, **options: Any) -> Any:
    options = {"warn": False, "floor": FLOOR, "step_bound": 0.05, "max_iter": 2000, **options}
    return solve_fluctuation(
        at.y, at.initial, at.submodel(coding, free=free), at.weights, **options
    )


def newton(at: Law, coding: Any = None, *, free: bool = True, **options: Any) -> Any:
    options = {"warn": False, "floor": FLOOR, **options}
    return solve_fluctuation(
        at.y, at.initial, at.submodel(coding, free=free), at.weights, **options
    )


SOLVERS: dict[str, Callable[..., Any]] = {
    "one_step": walk,
    "searched": bounded,
    "fixed": lambda *args, **kw: bounded(*args, **{"step_search": False, "max_iter": 300, **kw}),
}


def same_fit(first: Any, second: Any, atol: float = 1e-9) -> None:
    """Equal predictions, verdict and length of the walk."""
    np.testing.assert_allclose(
        second.targeted.observed, first.targeted.observed, rtol=0.0, atol=atol
    )
    assert second.converged == first.converged
    assert abs(second.n_iter - first.n_iter) <= 1


def information(at: Law, x: np.ndarray) -> np.ndarray:
    q = at.q.clip(1 - ALPHA, ALPHA)
    return np.asarray((x * (at.weights * q * (1 - q))[:, None]).T @ x / at.n)


def gram(at: Law, x: np.ndarray) -> np.ndarray:
    return np.asarray((x * at.weights[:, None]).T @ x / at.n)


def raw_score(at: Law, x: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.asarray(x.T @ (at.weights * (at.y - q)) / at.n)


# ---- A score equation without a finite solution --------------------------------------------------


def separated_law() -> Law:
    """Rows of small weight whose feature drives their predictions to zero without end."""
    n = 600
    at = np.arange(1, 49, 2)
    a = (np.arange(n) % 2).astype(float)
    feature = np.zeros(n)
    feature[at] = np.linspace(0.5, 1.0, at.size)
    y, q = np.where(a == 1, 0.5, 0.2), np.where(a == 1, 0.45, 0.200001)
    y[at], q[at] = 0.0, 1e-7
    weights = np.ones(n)
    weights[at] = 5e-4
    return Law(y, q, np.column_stack([np.ones(n), feature]), np.full(n, 0.5), a, weights)


RULE = {"stopping": "sample_size", "stop": StopContext(np.arange(600), 1.0)}

NO_ROOT: dict[str, tuple[Callable[..., Any], dict[str, Any]]] = {
    "one_step": (walk, {}),
    "bounded": (bounded, {}),
    "ruled": (newton, RULE),
    "newton": (newton, {}),
    # The walks of a submodel whose columns are not a basis that the user codes.
    "plain_one_step": (walk, {"free": False, "tol": 1e-5}),
    "plain_ruled_one_step": (walk, {"free": False, **RULE}),
}


@pytest.mark.parametrize(
    ("solver", "shift"),
    [
        (solver, shift)
        for solver, (_, options) in NO_ROOT.items()
        # A plain submodel's columns are not coded by a user, so nothing shifts them.
        for shift in ((0.0, 10.0, 1000.0) if options.get("free", True) else (0.0,))
    ],
)
def test_a_shifted_feature_does_not_hide_a_missing_solution(solver: str, shift: float) -> None:
    """The shift makes the separated direction small beside the others, and a solve can drop it."""
    solve, options = NO_ROOT[solver]
    coding = np.array([[1.0, shift], [0.0, 1.0]])
    floor = OutcomeFloor(1e-8, 1.0 - 5e-4)
    with pytest.warns(ConvergenceWarning) as caught:
        fit = solve(separated_law(), coding, floor=floor, **{**options, "warn": True})
    assert not fit.converged
    assert fit.failure == "separation_suspected"
    assert fit.separation.rows.sum() == 24
    # The score meets the tolerance, so the warning names the cause and not a missed tolerance.
    expected = NO_ROOT_WARNING.format(rows=24)
    assert [str(w.message).startswith(expected) for w in caught] == [True]


# ---- The metric, against a reference in numpy ---------------------------------------------------


def check_first_steps() -> None:
    """Two steps of the walk and one bounded step are the reference's."""
    at = law("rare", seed=3)
    x = at.covariate(MIXED)
    a = information(at, x)
    q, epsilon = at.q.clip(1 - ALPHA, ALPHA), np.zeros(3)
    for _ in range(2):
        s = raw_score(at, x, q)
        step = np.linalg.solve(a, s)
        epsilon = epsilon + 1e-3 * step / np.sqrt(s @ step)
        q = expit(np.log(at.q / (1 - at.q)) + x @ epsilon)
    np.testing.assert_allclose(walk(at, MIXED, max_steps=2).epsilon, epsilon, rtol=1e-7)
    one = bounded(at, MIXED, step_search=False, max_iter=1).epsilon
    assert np.sqrt(one @ a @ one) == pytest.approx(0.05, rel=1e-8)
    searched = bounded(at, MIXED, max_iter=1).epsilon
    assert np.linalg.matrix_rank(np.stack([one, searched]) / np.abs(one), tol=1e-7) == 1


def test_the_steps_are_those_of_the_information_metric() -> None:
    check_first_steps()


def test_a_metric_without_the_variance_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch, _basis, FreeBasis, "__init__", [("x, w * q * (1.0 - q), self", "x, w, self")]
    )
    with pytest.raises(AssertionError):
        check_first_steps()


def clusters(n: int) -> np.ndarray:
    return np.random.default_rng(9).integers(0, n // 3, n)


def reference_ratio(at: Law, x: np.ndarray, q: np.ndarray, rule: str, units: Any) -> float:
    """The joint ratio from raw columns, with the clusters summed by ``pandas``."""
    span = 7.0
    c = span * x * (at.weights * (at.y - q))[:, None]
    s = c.mean(axis=0)
    codes = np.arange(at.n) if units is None else units
    total = pd.DataFrame(c).groupby(codes).sum().to_numpy()
    m = total.shape[0]
    if rule == "sample_size":
        return float(m * np.sqrt(s @ np.linalg.solve(gram(at, x), s)))
    curves = total * m / at.n
    return float(
        np.sqrt(s @ np.linalg.solve(np.cov(curves.T), s)) * np.sqrt(m) * min(np.log(m), 10)
    )


def check_ratio(rule: str, clustered: bool = False) -> None:
    at = law("weights", seed=1)
    x = at.covariate(MIXED)
    units = clusters(at.n) if clustered else None
    stop = StopContext(units, 7.0)
    for solver in (walk, bounded, newton):
        limit = {"max_steps": 20} if solver is walk else {"max_iter": 1}
        fit = solver(at, MIXED, stopping=rule, stop=stop, **limit)
        reference = reference_ratio(at, x, fit.targeted.observed, rule, units)
        assert fit.rule_ratio == pytest.approx(reference, rel=1e-7)
        c = 7.0 * x * (at.weights * (at.y - fit.targeted.observed))[:, None]
        if rule == "sample_size":
            m = at.n if units is None else np.unique(units).size
            np.testing.assert_allclose(fit.thresholds, np.sqrt(np.diag(gram(at, x))) / m)
        elif units is None:
            bars = c.std(axis=0, ddof=1) / np.sqrt(at.n) / np.log(at.n)
            np.testing.assert_allclose(fit.thresholds, bars)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("clustered", [False, True])
def test_the_joint_ratio_is_the_reference(rule: str, clustered: bool) -> None:
    check_ratio(rule, clustered)


def test_the_information_in_the_sample_size_rule_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutate(
        monkeypatch,
        _basis,
        FreeBasis,
        "rule",
        [("summand = self._gram_rows", "summand = self._information_rows")],
    )
    with pytest.raises(AssertionError):
        check_ratio("sample_size")


def test_the_joint_ratio_is_the_largest_over_the_combinations() -> None:
    rng = np.random.default_rng(0)
    curves = rng.normal(size=(200, 3)) @ rng.normal(size=(3, 3)) + 0.1
    s = curves.mean(axis=0)
    stop = StopContext(None, 1.0)
    joint = joint_rule_ratio(s, curves, stop, "scaled_var")

    def ratio(a: np.ndarray) -> np.ndarray:
        spread = np.sqrt(np.einsum("ki,ij,kj->k", a, np.cov(curves.T), a))
        return np.asarray(np.abs(a @ s) / (spread / np.sqrt(200) / np.log(200)))

    drawn = ratio(rng.normal(size=(10_000, 3)))
    assert drawn.max() <= joint * (1 + 1e-12) and drawn.max() > 0.98 * joint
    best = np.linalg.solve(np.cov(curves.T), s)
    assert ratio(best[None])[0] == pytest.approx(joint, rel=1e-10)


def test_the_joint_rule_bounds_every_column_and_coefficient() -> None:
    """The declared rule leaves each coefficient within ``1 / log n`` of its standard error."""
    for kind in ("binary", "rare", "weights", "overlap"):
        for seed in range(5):
            at = law(kind, seed)
            fit = walk(at, MIXED, stopping="scaled_var", stop=StopContext(None, 1.0))
            assert fit.converged and fit.rule_ratio <= 1.0
            assert (np.abs(fit.score) <= fit.thresholds * (1 + 1e-9)).all()
            curve = (at.weights * (at.y - fit.targeted.observed))[:, None] * at.covariate()
            curve = curve @ np.linalg.inv(gram(at, at.basis))
            error = curve.std(axis=0, ddof=1) / np.sqrt(at.n)
            assert (np.abs(curve.mean(axis=0)) <= error / np.log(at.n) * (1 + 1e-9)).all()


@pytest.mark.parametrize("sizes", [(100, 100, 100), (40, 80, 180)])
def test_folds_meet_the_bound_of_their_sum(sizes: tuple[int, ...]) -> None:
    """Fold residuals can add up past the one-block bound, and not past the bound of the folds."""
    n = sum(sizes)
    bound = np.sqrt((n - 1) / n * sum(k / ((k - 1) * min(np.log(k), 10.0) ** 2) for k in sizes))
    largest = 0.0
    fold = np.repeat(np.arange(len(sizes)), sizes)
    for seed in range(40):
        at = law("binary", seed)
        q = np.empty(n)
        for k in range(len(sizes)):
            rows = fold == k
            part = Law(*(getattr(at, f.name)[rows] for f in dataclasses.fields(Law)))
            fit = walk(part, stopping="scaled_var", stop=StopContext(None, 1.0))
            assert fit.converged
            q[rows] = fit.targeted.observed
        curve = (at.y - q)[:, None] * at.covariate() @ np.linalg.inv(gram(at, at.basis))
        largest = max(
            largest,
            float(np.max(np.abs(curve.mean(axis=0)) / (curve.std(axis=0, ddof=1) / np.sqrt(n)))),
        )
    assert 1.0 / np.log(n) < largest <= bound


# ---- Recoding -----------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["binary", "rare", "overlap", "weights", "lone"])
@pytest.mark.parametrize("solver", list(SOLVERS))
def test_a_solver_takes_the_same_walk_at_every_coding(kind: str, solver: str) -> None:
    stop = StopContext(None, 1.0)
    for seed in range(3):
        at = law(kind, seed)
        for options in (
            {},
            {"stopping": "scaled_var", "stop": stop},
            {"stopping": "sample_size", "stop": stop},
            {"iterate": "best"},
        ):
            first, second = (SOLVERS[solver](at, coding, **options) for coding in (None, MIXED))
            same_fit(first, second)
            if solver != "fixed":
                assert first.converged
            if not options and first.converged:
                assert first.relative_score_norm <= 1e-10
                assert second.relative_score_norm <= 1e-10
    # The reports are in the user's columns: one coefficient vector, seen through the coding.
    np.testing.assert_allclose(MIXED @ second.epsilon, first.epsilon, rtol=1e-5, atol=1e-8)


def check_recoding(kind: str = "rare", solver: str = "one_step") -> None:
    at = law(kind, seed=0)
    first, second = (SOLVERS[solver](at, coding) for coding in (None, MIXED))
    assert first.converged
    same_fit(first, second)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("inverse[:, None] * (right.T / singular)", "np.eye(size.size)"),
        ("inverse[:, None] * (right.T / singular)", "np.diag(inverse)"),
    ],
    ids=["identity", "diagonal"],
)
def test_a_metric_that_reads_the_coding_is_caught(
    old: str, new: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_recoding()
    source = _basis.Whitening.of.__func__  # type: ignore[attr-defined]

    class Plain:
        of = staticmethod(source)

    mutate(monkeypatch, _basis, Plain, "of", [("@classmethod", ""), (old, new)])
    monkeypatch.setattr(_basis.Whitening, "of", classmethod(Plain.of))
    with pytest.raises(AssertionError):
        check_recoding()


def test_accepting_steps_on_the_raw_norm_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        one_step,
        one_step,
        "_solve_one_step_free",
        [
            (
                "candidate_state.norm > state.norm",
                "np.linalg.norm(score_columns(y, candidate.observed, submodel.observed, w, mask))"
                " > np.linalg.norm(score)",
            )
        ],
    )
    with pytest.raises(AssertionError):
        check_recoding()


def rare_feature(share: float, seed: int, n: int = 300) -> Law:
    """A continuous outcome whose effect differs in a feature that few rows carry."""
    rng = np.random.default_rng(seed)
    v = (np.arange(n) < share * n).astype(float)
    a = rng.integers(0, 2, n).astype(float)
    y = np.clip(0.4 + 0.1 * a * (1 + v) + 0.05 * rng.normal(size=n), 0.0, 1.0)
    return Law(
        y, np.full(n, 0.45), np.column_stack([np.ones(n), v]), np.full(n, 0.5), a, np.ones(n)
    )


#: 0/1, 1/0 and ``V + 2``.
FEATURE_CODES = (np.eye(2), np.array([[1.0, 1.0], [0.0, -1.0]]), np.array([[1.0, 2.0], [0.0, 1.0]]))


def check_loose_tolerance(solver: str) -> None:
    """At a loose ``tol`` the default test ends every coding at the same fit."""
    for share in (0.02, 0.05):
        for tol in (1e-3, 0.005):
            for seed in range(3):
                at = rare_feature(share, seed)
                fits = [SOLVERS[solver](at, coding, tol=tol) for coding in FEATURE_CODES]
                for coding, fit in zip(FEATURE_CODES, fits, strict=True):
                    assert fit.converged
                    same_fit(fits[0], fit)
                    x = at.covariate(coding)
                    s = raw_score(at, x, fit.targeted.observed)
                    assert (np.abs(s) <= tol * np.abs(x).mean(axis=0)).all()


@pytest.mark.parametrize("solver", ["one_step", "searched"])
def test_a_loose_tolerance_does_not_read_the_coding(
    solver: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_loose_tolerance(solver)
    state = FreeBasis.state

    def raw(self: FreeBasis, fit: InitialFit) -> Any:
        x, w, mask = self._scoring.observed, self._row_weights, self._mask
        score = _score.score_columns(self._outcome, fit.observed, x, w, mask)
        ratio = _score.relative_score(score, _score.score_scale(x, w, mask))
        return dataclasses.replace(state(self, fit), statistic=ratio)

    monkeypatch.setattr(FreeBasis, "state", raw)
    with pytest.raises(AssertionError):
        check_loose_tolerance(solver)


def lone_rows() -> list[Law]:
    """One row of weight 1e-6 carries a feature alone, and the other residuals nearly cancel."""
    n = 500
    a = (-1.0) ** np.arange(n)
    cancelling = np.full(n, 0.5)
    cancelling[2:] += a[2:] * np.repeat([0.25, -0.25], (n - 2) // 2)
    tiny = np.full(n, 0.5)
    tiny[0] += 2e-9
    weights = np.ones(n)
    weights[0] = 1e-6
    basis = np.column_stack([np.ones(n), np.arange(n) == 0]).astype(float)
    half = np.full(n, 0.5)
    return [Law(y, half, basis, half, (a > 0).astype(float), weights) for y in (cancelling, tiny)]


def check_lone_rows() -> None:
    for at in lone_rows():
        for shift in (0.0, 1.2, 1.3):
            fit = walk(at, np.array([[1.0, shift], [0.0, 1.0]]))
            assert fit.converged


def test_a_score_is_summed_in_the_whitened_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shifted column leaves its rounding in the raw sum, and whitening would enlarge it."""
    check_lone_rows()
    init = FreeBasis.__init__

    def remember(self: FreeBasis, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        x, w = self.submodel.observed[self._rows], self.weights[self._rows]
        gram_transform = Whitening.of(x, w, self._n).transform
        self.raw = {  # type: ignore[attr-defined]
            id(self._information_rows): self.metric.transform,
            id(self._gram_rows): gram_transform,
        }

    def summed_raw(self: FreeBasis, summand: np.ndarray, observed: np.ndarray) -> np.ndarray:
        x, w = self.submodel.observed[self._rows], self.weights[self._rows]
        score = x.T @ (w * (self._y - observed[self._rows])) / self._n
        return np.asarray(self.raw[id(summand)].T @ score)  # type: ignore[attr-defined]

    monkeypatch.setattr(FreeBasis, "__init__", remember)
    monkeypatch.setattr(FreeBasis, "_mean", summed_raw)
    with pytest.raises(AssertionError):
        check_lone_rows()


def whitened_norm(at: Law, observed: np.ndarray) -> float:
    s = raw_score(at, at.covariate(), observed)
    return float(np.sqrt(s @ np.linalg.solve(information(at, at.covariate()), s)))


def check_best_iterate() -> None:
    """The reported iterate has the smallest whitened score of the walk, at each coding."""
    at = law("binary")
    limit = 30
    norms = [
        whitened_norm(at, SOLVERS["fixed"](at, max_iter=k).targeted.observed)
        for k in range(1, limit + 1)
    ]
    smallest = int(np.argmin(norms)) + 1
    assert smallest < limit
    for coding in (None, MIXED):
        fit = SOLVERS["fixed"](at, coding, max_iter=limit, iterate="best")
        assert fit.best_iterate == smallest
        assert whitened_norm(at, fit.targeted.observed) == pytest.approx(min(norms), rel=1e-9)


@pytest.mark.parametrize("ranked", ["-iterations,", "iterate_norm(score),"])
def test_the_best_iterate_has_the_smallest_whitened_score(
    ranked: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another ranking is caught: the last iterate, or the smallest raw score."""
    check_best_iterate()
    mutate(
        monkeypatch,
        iterative,
        iterative,
        "_solve_fluctuation_bounded",
        [("iterate_norm(score) if state is None else state.norm,", ranked)],
    )
    with pytest.raises(AssertionError):
        check_best_iterate()


def test_a_newton_solve_ranks_its_iterates_by_the_whitened_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tight clip makes the solve repeat, so that there are iterates to rank."""
    offered: list[tuple[float, np.ndarray]] = []
    offer = iterative.BestIterate.offer

    def spy(self: Any, k: int, norm: float, state: Any) -> None:
        offered.append((norm, state[1].observed))
        offer(self, k, norm, state)

    monkeypatch.setattr(iterative.BestIterate, "offer", spy)
    at = law("overlap")
    alpha = 0.8
    newton(at, MIXED, iterate="best", floor=OutcomeFloor.fixed(alpha), max_iter=8)
    at.q = at.q.clip(1 - alpha, alpha)
    assert len(offered) == 8
    np.testing.assert_allclose(
        [norm for norm, _ in offered], [whitened_norm(at, q) for _, q in offered], rtol=1e-8
    )


def check_failure_labels() -> None:
    """The coefficient of a column in millionths is large, and that is not separation."""
    at = law("binary")
    small = 1e-6 * np.eye(3)
    for solve, options, label in (
        (bounded, {"step_search": False, "max_iter": 3}, "max_iter_reached"),
        (
            newton,
            {"iterate": "best", "floor": OutcomeFloor.fixed(0.8), "max_iter": 2},
            "bounds_pinned",
        ),
    ):
        for coding in (None, small):
            fit = solve(at, coding, **options)
            assert not fit.converged and fit.failure == label


def test_a_failure_label_does_not_read_the_units(monkeypatch: pytest.MonkeyPatch) -> None:
    check_failure_labels()
    monkeypatch.setattr(iterative, "_reach", lambda epsilon, basis: epsilon)
    with pytest.raises(AssertionError):
        check_failure_labels()


@pytest.mark.parametrize("kind", ["binary", "weights"])
def test_the_walks_end_where_newton_does(kind: str) -> None:
    at = law(kind, seed=2)
    # The initial score is far from zero, and no prediction meets the clip.
    root = newton(at)
    assert np.abs(root.epsilon).max() > 0.05 and np.abs(root.targeted.observed - 0.5).max() < 0.49
    for solver in (walk, bounded):
        np.testing.assert_allclose(
            solver(at, MIXED).targeted.observed, root.targeted.observed, atol=1e-8
        )


# ---- A declared rule does not read ``tol`` ------------------------------------------------------


def check_tolerance_is_not_read(rule: str, solver: str) -> None:
    solve = newton if solver == "newton" else SOLVERS[solver]
    stop = StopContext(None, 1.0)
    for kind in ("binary", "rare"):
        at = law(kind, seed=1)
        exact, loose = (solve(at, stopping=rule, stop=stop, tol=tol) for tol in (1e-10, 0.05))
        np.testing.assert_array_equal(loose.targeted.observed, exact.targeted.observed)
        assert (loose.converged, loose.n_iter) == (exact.converged, exact.n_iter)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("solver", [*SOLVERS, "newton"])
def test_a_declared_rule_does_not_read_the_tolerance(rule: str, solver: str) -> None:
    check_tolerance_is_not_read(rule, solver)


def test_a_rule_that_reads_the_tolerance_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(monkeypatch, _basis, FreeBasis, "rule", [("min(tol, RULE_TOL)", "tol")])
    with pytest.raises(AssertionError):
        check_tolerance_is_not_read("scaled_var", "one_step")


def test_an_exit_that_reads_the_tolerance_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed step of 0.05 never settles, so only the exit for a small step could end it."""
    check_tolerance_is_not_read("scaled_var", "fixed")
    mutate(monkeypatch, iterative, iterative, "_moved_nothing", [("min(tol, RULE_TOL)", "tol")])
    with pytest.raises(AssertionError):
        check_tolerance_is_not_read("scaled_var", "fixed")


# ---- Rank ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("options", [{}, {"stopping": "scaled_var"}, {"stopping": "sample_size"}])
@pytest.mark.parametrize("solver", ["one_step", "searched"])
def test_a_singular_block_moves_on_its_span(solver: str, options: dict[str, Any]) -> None:
    if options:
        options = {**options, "stop": StopContext(None, 1.0)}
    solve = SOLVERS[solver]
    # A feature no row carries, coded with and without a shift.
    at = law("binary")
    at.basis[:, 2] = 0.0
    shift = np.array([[1.0, 5.0, 3.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    first, second = solve(at, **options), solve(at, shift, **options)
    assert first.converged and first.epsilon[2] == 0.0
    same_fit(first, second)
    # A block of weight zero keeps its initial fit.
    at = law("binary")
    at.weights[:] = 0.0
    fit = solve(at, **options)
    assert fit.n_iter == 0 and not fit.epsilon.any()
    # One row carries the feature: its scaled ratio is ``log n`` however small the score is.
    fit = solve(law("lone"), **options)
    assert fit.converged and np.isfinite(fit.epsilon).all()


def test_fewer_units_than_columns_run_to_the_root() -> None:
    at = law("binary")
    stop = StopContext(np.arange(at.n) % 2, 1.0)
    first, second = (walk(at, c, stopping="scaled_var", stop=stop) for c in (None, MIXED))
    same_fit(first, second)
    assert first.converged
    np.testing.assert_allclose(first.targeted.observed, newton(at).targeted.observed, atol=1e-8)


def check_solved_thresholds() -> None:
    """One cluster holds every row of the feature, so its ratio is ``log m`` at any score."""
    at = law("binary")
    units = np.where(at.basis[:, 2] == 1.0, 0, 1 + np.arange(at.n))
    for coding in (None, MIXED):
        fit = walk(at, coding, stopping="scaled_var", stop=StopContext(units, 7.0))
        assert fit.converged and np.any(fit.score)
        assert (7.0 * np.abs(fit.score) <= fit.thresholds).all()


def test_a_solved_fit_puts_every_column_within_its_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_solved_thresholds()
    mutate(
        monkeypatch,
        _basis,
        FreeBasis,
        "rule",
        [("np.maximum(thresholds, solved * stop.span * scale)", "thresholds")],
    )
    with pytest.raises(AssertionError):
        check_solved_thresholds()


def check_newton_units() -> None:
    """A declared rule's Newton solve ends at the root whatever the size of the columns."""
    for kind, seed in (("binary", 0), ("lone", 4), ("lone", 15)):
        at = law(kind, seed)
        stop = StopContext(np.arange(at.n) % 2, 1.0)
        root = newton(at).targeted.observed
        for unit in (1.0, 1e-2, 1e-4, 1e-6):
            for rule in RULES:
                fit = newton(at, unit * np.eye(3), stopping=rule, stop=stop)
                assert fit.converged
                np.testing.assert_allclose(fit.targeted.observed, root, rtol=0.0, atol=1e-10)


def test_a_declared_newton_solve_does_not_read_the_units() -> None:
    check_newton_units()


def check_newton_weighted_form() -> None:
    stop = StopContext(None, 1.0)
    for options in ({"iterate": "best"}, *({"stopping": rule, "stop": stop} for rule in RULES)):
        fits = []
        for unit in (1.0, 1e-4):
            at, columns = cells(unit, seed=1)
            settings = {"target_weights": True, "warn": False, "floor": FLOOR, **options}
            fits.append(solve_fluctuation(at.y, at.initial, columns, at.weights, **settings))
            assert fits[-1].converged
            same_fit(fits[0], fits[-1], atol=1e-14)


def test_a_newton_solve_in_the_weighted_form_does_not_read_the_units(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_newton_weighted_form()
    mutate(
        monkeypatch,
        iterative,
        iterative,
        "_solve_fluctuation_ruled",
        [("basis.weights[mask]", "fit_weights[mask]")],
    )
    with pytest.raises(AssertionError):
        check_newton_weighted_form()


def check_recorded_errors() -> None:
    """The errors recorded for the coefficients are those of the user's columns."""
    stop = StopContext(None, 1.0)
    at = law("binary")
    x = at.covariate(MIXED)
    for options in ({"iterate": "best"}, *({"stopping": rule, "stop": stop} for rule in RULES)):
        fit = newton(at, MIXED, **options)
        q = fit.targeted.observed
        hessian = (x * (at.weights * q * (1 - q))[:, None]).T @ x
        np.testing.assert_allclose(
            fit.epsilon_std_error, np.sqrt(np.diag(np.linalg.inv(hessian))), rtol=1e-6
        )
        assert fit.hessian_condition == pytest.approx(np.linalg.cond(hessian), rel=1e-6)
    # A feature no row carries has no error, as under the default solver.
    at.basis[:, 2] = 0.0
    fit = newton(at, iterate="best")
    assert fit.converged and fit.epsilon_std_error is None


def test_a_newton_solve_records_the_errors_of_its_own_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_recorded_errors()
    mutate(
        monkeypatch,
        iterative,
        iterative,
        "_solve_fluctuation_ruled",
        [("_observe_at_fit(detail, fit_submodel, fit_weights, current, y, mask)", "pass")],
    )
    with pytest.raises((AssertionError, TypeError)):
        check_recorded_errors()


def test_newton_exits_on_raw_columns_are_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        iterative,
        iterative,
        "_solve_fluctuation_ruled",
        [
            ("design @ basis.metric.transform, basis.weights[mask]", "design, fit_weights[mask]"),
            ("basis.metric.transform @ step", "step"),
        ],
    )
    with pytest.raises(AssertionError):
        check_newton_units()


def test_a_direction_without_spread_is_never_met() -> None:
    rng = np.random.default_rng(0)
    curves = np.column_stack([rng.normal(size=50), 1e-7 * rng.normal(size=50)])
    stop = StopContext(None, 1.0)
    # The second direction's variance is 1e-14 of the first, which counts as none.
    assert joint_rule_ratio(np.array([0.0, 1e-9]), curves, stop, "scaled_var") == np.inf
    assert joint_rule_ratio(np.zeros(2), curves, stop, "scaled_var") == 0.0
    small = joint_rule_ratio(np.array([1e-12, 0.0]), curves[:, :1] * [1.0, 0.0], stop, "scaled_var")
    assert 0.0 < small < 1e-8


# ---- The weighted form --------------------------------------------------------------------------


def cells(unit: float, seed: int = 4) -> tuple[Law, Submodel]:
    """Four disjoint cells, one of them in another unit."""
    at = law("binary", seed)
    x = at.basis[:, [0]] * [1.0, 1.0, 1.0, unit]
    cell = 2 * (at.basis[:, 1] > 0) + at.a.astype(int)
    h = np.where(cell[:, None] == np.arange(4), x / np.where(at.a == 1, at.g, 1 - at.g)[:, None], 0)
    arms = {
        level: np.where(
            (2 * (at.basis[:, 1] > 0) + int(level))[:, None] == np.arange(4),
            x / (at.g if level else 1 - at.g)[:, None],
            0,
        )
        for level in (0.0, 1.0)
    }
    return at, Submodel(h, arms, ("a", "b", "c", "d"), "msm", free_basis=True)


def check_units_of_the_weighted_form() -> None:
    stop = StopContext(None, 1.0)
    for options in ({}, *({"stopping": rule, "stop": stop} for rule in RULES)):
        fits = []
        for unit in (1.0, 0.1, 10.0):
            at, columns = cells(unit)
            settings = {"target_weights": True, "warn": False, "floor": FLOOR, **options}
            fits.append(solve_one_step(at.y, at.initial, columns, at.weights, **settings))
            assert fits[-1].converged
            same_fit(fits[0], fits[-1])


def test_the_weighted_form_does_not_read_the_units(monkeypatch: pytest.MonkeyPatch) -> None:
    check_units_of_the_weighted_form()
    mutate(
        monkeypatch,
        submodel,
        submodel,
        "walk_form",
        [("loaded @ size, 1.0)", "1.0, 1.0)")],
    )
    monkeypatch.setattr(_basis, "walk_form", submodel.walk_form)
    with pytest.raises(AssertionError):
        check_units_of_the_weighted_form()


def check_unscored_rows() -> None:
    """The covariate of a row whose outcome is missing does not move the weighted form."""
    at, columns = cells(1.0)
    seen = np.arange(at.n) % 4 != 0
    grown = columns.observed * np.where(seen, 1.0, 1.0 + 5.0 * at.a)[:, None]
    fits = [
        solve_one_step(
            at.y,
            at.initial,
            moved,
            at.weights,
            seen,
            target_weights=True,
            warn=False,
            max_steps=20,
            floor=FLOOR,
        )
        for moved in (columns, dataclasses.replace(columns, observed=grown))
    ]
    np.testing.assert_allclose(fits[1].epsilon, fits[0].epsilon, rtol=1e-9)


def test_the_weighted_form_reads_the_scored_rows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    check_unscored_rows()
    mutate(
        monkeypatch,
        submodel,
        submodel,
        "walk_form",
        [("scored = np.where(mask, weights, 0.0)", "scored = weights")],
    )
    monkeypatch.setattr(_basis, "walk_form", submodel.walk_form)
    with pytest.raises(AssertionError):
        check_unscored_rows()


# ---- Fits ---------------------------------------------------------------------------------------

TERMS = ("one", "a", "V", "a:V")
FEATURE = ((0.0, 1.0), (1.0, 0.0), (37.2, 41.9))
AGE = ((0.0, 1.0), (50.0, 60.0), (0.0, 1000.0))


def design(arm: Any, data: Any) -> np.ndarray:
    v = np.asarray(data["V"], dtype=float)
    a = np.full(v.size, float(arm)) if np.ndim(arm) == 0 else np.asarray(arm, dtype=float)
    return np.column_stack([np.ones(v.size), a, v, a * v])


def axis(scale: str, **settings: Any) -> dict[str, Any]:
    """A working model for a link, a conditional contrast for a scale."""
    if scale in ("difference", "log_ratio"):
        contrast = EffectModification(Linear(["V"]), Modifiers(["V"]), scale, **settings)
        return {"effect_modification": contrast}
    return {"msm": MSM(design=design, terms=TERMS, link=scale, design_kind="known", **settings)}


def frame(kind: str = "age", n: int = 200, seed: int = 0) -> pd.DataFrame:
    """The outcome regression of the fits leaves out ``a:V``, so targeting has work to do."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n) if kind == "age" else rng.binomial(1, 0.3, n).astype(float)
    w = rng.normal(size=n)
    a = rng.binomial(1, 0.5, n).astype(float)
    y = 5.0 + 0.5 * w + a * (1.0 + v) + 0.5 * v + rng.normal(size=n)
    return pd.DataFrame({"Y": y, "A": a, "V": v, "W": w})


def fit(
    data: pd.DataFrame,
    estimator: Any = TMLE,
    columns: Any = None,
    caught: list[str] | None = None,
    **settings: Any,
) -> Any:
    options: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": DummyClassifier(),
        "n_folds": 5,
        "random_state": 0,
        "simultaneous": False,
        "q_bounds": (-10.0, 25.0),
        "max_iter": 300,
    }
    if settings.get("effect_modification") is not None:
        if settings["effect_modification"].scale == "log_ratio":
            options["q_bounds"] = (0.0, 20.0)
    elif settings.get("msm") is not None and settings["msm"].link == "log":
        options["q_bounds"] = (0.0, 20.0)
    covariates = [name for name in ("V", "W", "S") if name in data]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = estimator(**(options | settings)).fit(
            data, outcome="Y", treatment="A", covariates=covariates, **(columns or {})
        )
    if caught is not None:
        caught += [str(w.message) for w in seen if issubclass(w.category, ConvergenceWarning)]
    return result[0.0] if "intermediate" in (columns or {}) else result.single()


def headline(result: Any, low: float, high: float) -> tuple[np.ndarray, bool, int]:
    """The last coefficient per unit of the modifier, with its error and interval."""
    last = list(result.estimates.values())[-1]
    unit = high - low
    fluctuation = next(iter(result.fluctuations.values()))
    if isinstance(result.estimator, CTMLE):
        # A learned mechanism reports no interval, and the estimate is the whole headline.
        return np.array([last.psi * unit]), bool(fluctuation.converged), int(fluctuation.n_iter)
    numbers = [
        last.psi * unit,
        last.plugin_std_error * abs(unit),
        *sorted(x * unit for x in last.ci),
    ]
    return np.array(numbers), bool(fluctuation.converged), int(fluctuation.n_iter)


def check_codings(data: pd.DataFrame, codings: Any, solves: int = 1, **settings: Any) -> Any:
    """The same estimate, error, interval and verdict, to 1e-6 of the standard error."""
    results = []
    for low, high in codings:
        recoded = data.assign(V=low + (high - low) * data["V"])
        results.append(fit(recoded, **settings))
        first = headline(results[0], *codings[0])
        numbers, converged, steps = headline(results[-1], low, high)
        error = first[0][1] if first[0].size > 1 else 0.1
        np.testing.assert_allclose(numbers, first[0], rtol=0.0, atol=1e-6 * error)
        assert converged == first[1]
        assert abs(steps - first[2]) <= solves
    return results


OPTIONS: dict[str, dict[str, Any]] = {
    "walk": {"targeting": "one_step"},
    "walk-scaled": {"targeting": "one_step", "stopping": "scaled_var"},
    "walk-size": {"targeting": "one_step", "stopping": "sample_size"},
    "walk-best": {"targeting": "one_step", "iterate": "best"},
    "newton-scaled": {"stopping": "scaled_var"},
    "newton-size": {"stopping": "sample_size"},
    "newton-best": {"iterate": "best"},
    "searched": {"step_bound": 0.05},
    "fixed": {"step_bound": 0.05, "step_search": False},
    "searched-scaled": {"step_bound": 0.05, "stopping": "scaled_var"},
    "fixed-size-best": {
        "step_bound": 0.05,
        "step_search": False,
        "stopping": "sample_size",
        "iterate": "best",
    },
}
SCHEMES: dict[str, dict[str, Any]] = {
    "pooled": {"targeting_scheme": "pooled"},
    "fold": {"targeting_scheme": "fold"},
    "in_sample": {"cross_fit": False},
}


@pytest.mark.parametrize("scheme", list(SCHEMES))
@pytest.mark.parametrize("scale", ["difference", "log_ratio", "identity", "log"])
def test_a_walked_projection_is_the_same_at_every_coding(scale: str, scheme: str) -> None:
    settings = {**SCHEMES[scheme], **axis(scale), "targeting": "one_step"}
    results = check_codings(frame("feature"), FEATURE, 5, **settings)
    root = fit(frame("feature"), **SCHEMES[scheme], **axis(scale))
    psi, error = headline(root, 0.0, 1.0)[0][:2]
    assert headline(results[0], 0.0, 1.0)[0][0] == pytest.approx(psi, abs=1e-6 * error)
    if scale in ("difference", "identity"):
        check_codings(frame("age"), AGE, 5, **settings)


@pytest.mark.parametrize("option", [name for name in OPTIONS if name != "walk"])
def test_each_option_is_the_same_at_every_coding(option: str) -> None:
    for scale, scheme, kind in (
        ("difference", "fold", "age"),
        ("identity", "pooled", "age"),
        ("log_ratio", "in_sample", "feature"),
    ):
        codings = AGE if kind == "age" else FEATURE
        settings = {**SCHEMES[scheme], **axis(scale), **OPTIONS[option]}
        check_codings(frame(kind), codings, 5, **settings)


def dose_axis() -> dict[str, Any]:
    return {**axis("identity", doses=(-0.5, 0.5)), "cross_fit": False}


def dosed() -> pd.DataFrame:
    data = frame("age")
    dose = np.random.default_rng(5).uniform(-1.0, 1.0, len(data))
    return data.assign(A=dose, Y=data["Y"] + dose * (1.0 + data["V"]))


CONTINUOUS = {"treatment_kind": "continuous"}


def check_dose() -> None:
    check_codings(dosed(), AGE, columns=CONTINUOUS, targeting="one_step", **dose_axis())


def test_a_continuous_dose_is_the_same_at_every_coding() -> None:
    check_dose()
    for option in ("walk-scaled", "walk-size", "searched"):
        settings = {**dose_axis(), **OPTIONS[option]}
        check_codings(dosed(), AGE, columns=CONTINUOUS, **settings)


def check_stratified_dose() -> None:
    data = dosed().assign(S=np.arange(200) % 2)
    columns = {**CONTINUOUS, "strata": ["S"]}
    check_codings(data, AGE, 5, columns=columns, targeting="one_step", **dose_axis())


def test_a_stratified_dose_model_is_the_same_at_every_coding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check_stratified_dose()
    mutate(
        monkeypatch,
        submodel,
        submodel,
        "stratify",
        [("free_basis=first.free_basis", "free_basis=False")],
    )
    monkeypatch.setattr(tmle, "stratify", submodel.stratify)
    with pytest.raises(AssertionError):
        check_stratified_dose()


def test_a_dose_model_reads_its_fitting_form() -> None:
    """The metric of a dose model is that of the covariate and weights its walk moves along."""
    captured: list[tuple[Any, ...]] = []
    init = FreeBasis.__init__

    def spy(self: FreeBasis, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        captured.append((self, *args))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FreeBasis, "__init__", spy)
        fit(dosed(), columns=CONTINUOUS, targeting="one_step", **dose_axis())
    basis, outcome, initial, scoring, weights, mask = captured[0]
    form = scoring.fitting
    assert scoring.free_basis and form is not None
    x, w, q = form.submodel.observed, weights * form.scale * mask, initial.observed
    a = (x * (w * q * (1 - q))[:, None]).T @ x / outcome.size
    np.testing.assert_allclose(
        basis.metric.factor.T @ basis.metric.factor, a, rtol=1e-8, atol=1e-12
    )
    g = (x * w[:, None]).T @ x / outcome.size
    np.testing.assert_allclose(basis._gram_diagonal, np.diag(g), rtol=1e-8)


def test_ctmle_projections_are_the_same_at_every_coding() -> None:
    settings = {
        "estimator": CTMLE,
        "strategy": "oat",
        "oat_design": "per_arm",
        "treatment_learner": LogisticRegression(C=np.inf, max_iter=10_000),
        **axis("difference"),
    }
    for option in ("walk", "walk-scaled"):
        check_codings(frame("age"), AGE, 5, **settings, **OPTIONS[option])


def varied(route: str) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """A frame, its extra columns and its extra settings, for one route to the solver."""
    data = frame("age", n=300)
    rng = np.random.default_rng(11)
    extra: dict[str, Any] = {}
    if route == "strata":
        return data.assign(S=rng.integers(0, 2, 300)), {"strata": ["S"]}, extra
    if route == "arms":
        return data.assign(A=rng.integers(0, 3, 300).astype(float)), {}, extra
    if route == "intermediate":
        extra["intermediate_learner"] = DummyClassifier()
        return data.assign(Z=rng.integers(0, 2, 300).astype(float)), {"intermediate": "Z"}, extra
    if route == "clusters":
        return data.assign(c=np.arange(300) // 3), {"id": "c"}, extra
    if route == "weights":
        weights = np.where(np.arange(300) % 7 == 0, 0.0, rng.uniform(0.2, 3.0, 300))
        return data.assign(wt=weights), {"weights": "wt"}, extra
    seen = (rng.uniform(size=300) < 0.8).astype(float)
    extra["cross_fit"] = False
    extra["missingness_learner"] = DummyClassifier()
    return data.assign(Y=data["Y"].where(seen == 1.0), seen=seen), {"delta": "seen"}, extra


@pytest.mark.parametrize(
    "route", ["strata", "arms", "intermediate", "clusters", "weights", "missing"]
)
def test_each_route_is_the_same_at_every_coding(route: str) -> None:
    data, columns, extra = varied(route)
    models = [axis("identity")]
    if route != "arms":
        models.append(axis("difference"))
    for model in models:
        for option in ("walk", "walk-scaled"):
            settings = {**model, **extra, **OPTIONS[option]}
            check_codings(data, AGE, 10, columns=columns, **settings)


def test_a_mixed_basis_spans_the_same_model() -> None:
    mixing = np.array(
        [[1.0, 0.4, 50.0, -3.0], [0.0, 2.0, 1.0, 0.5], [0.3, 0.0, 10.0, 1.0], [0.0, 1.0, 0.0, 7.0]]
    )
    model = MSM(
        design=lambda arm, data: design(arm, data) @ mixing,
        terms=TERMS,
        link="identity",
        design_kind="known",
    )
    for option in ("walk", "walk-scaled", "walk-size", "searched"):
        plain = fit(frame("age"), **axis("identity"), **OPTIONS[option])
        mixed = fit(frame("age"), msm=model, **OPTIONS[option])
        beta = [np.array([e.psi for e in r.estimates.values()]) for r in (plain, mixed)]
        error = np.array([e.plugin_std_error for e in plain.estimates.values()])
        assert (np.abs(mixing @ beta[1] - beta[0]) <= 1e-6 * error).all()


@pytest.mark.parametrize("scale", ["difference", "log_ratio", "identity"])
def test_a_fold_without_the_feature_walks_as_newton_does(scale: str) -> None:
    """One fold holds no row of the feature, so its metric is singular."""
    data = frame("feature")
    data["V"] = 0.0
    held = next(test for _, test in random_partition(len(data), 5, seed=0))
    others = np.setdiff1d(np.arange(len(data)), held)[:24]
    data.loc[others, "V"] = 1.0
    data.loc[others, "A"] = np.tile([0.0, 1.0], 12)
    slopes = []
    for low, high in ((0.0, 1.0), (1.0, 0.0), (37.2, 41.9), (-1.1, 2.3)):
        recoded = data.assign(V=low + (high - low) * data["V"])
        for option in ({}, OPTIONS["walk"], OPTIONS["searched"], OPTIONS["newton-scaled"]):
            settings = {**SCHEMES["fold"], **axis(scale), **option}
            slopes.append(list(fit(recoded, **settings).estimates.values())[-1].psi * (high - low))
    np.testing.assert_allclose(slopes, slopes[0], rtol=0.0, atol=1e-7)


# ---- What a fit reports -------------------------------------------------------------------------


def test_a_walk_by_fold_converges_when_every_fold_does() -> None:
    """The scores of folds that missed their test can cancel in the pooled relative score."""
    settings = {**SCHEMES["fold"], **axis("difference"), "tol": 0.01, "max_iter": 10}
    result = fit(frame("age", seed=3), step_bound=0.05, step_search=False, **settings)
    (fluctuation,) = result.fluctuations.values()
    assert not all(record.converged for record in fluctuation.folds)
    assert _score.relative_score(fluctuation.score, fluctuation.score_scale) <= 0.01
    assert not fluctuation.converged


@pytest.mark.parametrize("scale", ["difference", "identity"])
def test_a_bounded_projection_reads_the_label_of_its_design(scale: str) -> None:
    labels = []
    for low, high in ((0.0, 1.0), (50.0, 60.0)):
        data = frame("age").assign(V=lambda f, low=low, high=high: low + (high - low) * f["V"])
        result = fit(data, step_bound=0.05, **axis(scale))
        plain = fit(data, **axis(scale))
        labels.append([str(e.support) for e in result.estimates.values()])
        assert result.fluctuations[next(iter(result.fluctuations))].converged
        assert labels[-1] == [str(e.support) for e in plain.estimates.values()]
    assert labels[0] == labels[1]


@pytest.mark.parametrize("rule", RULES)
def test_the_reports_read_a_joint_rule(rule: str) -> None:
    result = fit(frame("age"), targeting="one_step", stopping=rule, **axis("difference"))
    fluctuation = next(iter(result.fluctuations.values()))
    assert fluctuation.rule_ratio <= 1.0 and fluctuation.converged
    assert (np.abs(fluctuation.score) * 35.0 <= fluctuation.thresholds * (1 + 1e-9)).all()
    # Every report renders, and judges the joint ratio.
    assert score_check(result).passed and str(result.diagnostics.score_equations())
    assert "Under the declared stopping rule" in str(result.summary())


def cycling(tol: float = 1e-10) -> list[tuple[pd.DataFrame, dict[str, Any], int]]:
    """Fits whose log-ratio alternation cycles, pooled and by fold, by their seed."""
    declared = {"tol": tol, "targeting": "one_step", **axis("log_ratio")}
    return [
        (
            frame("feature", n=80, seed=49),
            {"stopping": "scaled_var", "cross_fit": False, **declared},
            49,
        ),
        (
            frame("age", n=100, seed=82),
            {"stopping": "sample_size", "targeting_scheme": "fold", **declared},
            82,
        ),
    ]


def settled_messages(data: pd.DataFrame, seed: int, settings: dict[str, Any]) -> list[str]:
    messages: list[str] = []
    fit(data, caught=messages, random_state=seed, **settings)
    return [m for m in messages if "did not settle" in m]


def test_an_alternation_that_does_not_settle_warns_once() -> None:
    pooled, folds = (settled_messages(data, seed, rest) for data, rest, seed in cycling())
    assert len(pooled) == len(folds) == 1
    assert "3 of 5 fold(s)" in folds[0]


@pytest.mark.parametrize("tol", [1e-10, 1e-3])
@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_a_settled_alternation_does_not_warn(tol: float, scheme: str) -> None:
    settings = {"tol": tol, **SCHEMES[scheme], **axis("log_ratio"), "targeting": "one_step"}
    assert settled_messages(frame("feature"), 0, settings) == []


# ---- The flag -----------------------------------------------------------------------------------


def solved(patch: pytest.MonkeyPatch, run: Callable[[], Any]) -> list[Submodel]:
    """Every submodel a point solver receives during ``run``."""
    seen: list[Submodel] = []
    for name in ("solve_one_step", "solve_fluctuation"):
        original = getattr(targeting, name)

        def spy(
            y: Any, q: Any, columns: Submodel, *args: Any, _of: Any = original, **kw: Any
        ) -> Any:
            seen.append(columns)
            return _of(y, q, columns, *args, **kw)

        patch.setattr(targeting, name, spy)
    run()
    assert seen
    return seen


def test_projections_carry_the_flag_and_other_targets_do_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def flags(run: Callable[[], Any]) -> set[bool]:
        with monkeypatch.context() as patch:
            return {columns.free_basis for columns in solved(patch, run)}

    data = frame("age")
    for scale in ("difference", "log_ratio", "identity"):
        for scheme in ("pooled", "fold"):
            source = frame("feature") if scale == "log_ratio" else data
            settings = {**SCHEMES[scheme], **axis(scale)}
            assert flags(lambda s=settings, d=source: fit(d, **s)) == {True}
    strata, columns, _ = varied("strata")
    assert flags(lambda: fit(strata, columns=columns, **axis("difference"))) == {True}
    assert flags(lambda: fit(dosed(), columns=CONTINUOUS, **dose_axis())) == {True}
    assert flags(lambda: fit(data, estimands=("ate",))) == {False}
    assert flags(lambda: fit(data, DRTMLE, **axis("difference"))) == {True}
    # A score assessment and a targeting curve solve a contrast on columns of their own.
    result = fit(data, targeting="one_step", estimands=("ate",))
    held = CausalData.from_frame(data, outcome="Y", treatment="A", covariates=["V", "W"])
    column = data[["V"]].to_numpy()
    pooled = lambda: solve_pooled(result, held, column, column, (1.0, 0.0), what="a curve")  # noqa: E731
    assert flags(pooled) == {False}


def test_a_transform_carries_the_flag() -> None:
    at = law("binary")
    columns = at.submodel()
    rows = np.arange(at.n)
    halves = [
        (rows[:150], restrict(columns, rows[:150])),
        (rows[150:], restrict(columns, rows[150:])),
    ]
    stratum = at.basis[:, 2]
    stacked = stratify((columns, columns), stratum.astype(int), (0.8, 0.2), ("0", "1"))
    for result in (halves[0][1], stitch(halves, at.n), columns.map_arms(lambda v: 2 * v), stacked):
        assert result.free_basis


def test_a_flag_lost_on_the_way_to_a_fold_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = {"targeting": "one_step", **SCHEMES["fold"], **axis("difference")}
    check_codings(frame("age"), AGE, 5, **settings)
    original = submodel.restrict
    monkeypatch.setattr(
        tmle,
        "restrict",
        lambda *args: dataclasses.replace(original(*args), free_basis=False),
    )
    with pytest.raises(AssertionError):
        check_codings(frame("age"), AGE, 5, **settings)


def test_a_flag_lost_on_a_dose_model_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    mutate(
        monkeypatch,
        targeting,
        targeting,
        "build_submodel",
        [("free_basis=True,", "free_basis=False,")],
    )
    monkeypatch.setattr(tmle, "build_submodel", targeting.build_submodel)
    with pytest.raises(AssertionError):
        check_dose()


# ---- A score equation without a finite solution -------------------------------------------------


@pytest.mark.parametrize("solver", [*SOLVERS, "newton"])
def test_a_separated_direction_is_not_converged_at_any_coding(solver: str) -> None:
    """A lone row with an outcome of one pulls its own direction without end (X337).

    The start-only clip of ``submodel_alpha="auto"`` lets that row's fit reach its outcome, where
    its score is zero to working precision and would read as solved.
    """
    solve = newton if solver == "newton" else SOLVERS[solver]
    options: dict[str, Any] = {"floor": OutcomeFloor(1e-7, 1.0 - 1e-7), "tol": 1e-3}
    if solver == "newton":
        options["iterate"] = "best"
    if solver == "one_step":
        options["step_size"] = 0.05
    at = law("lone")
    assert solve(at, **options).separation is None
    at.y[7] = 1.0
    for coding in (None, MIXED):
        fit = solve(at, coding, **options)
        assert fit.separation is not None and not fit.converged
        assert fit.failure == "separation_suspected"
        np.testing.assert_array_equal(np.flatnonzero(fit.separation.rows), [7])


class _CellPilot(ClassifierMixin, BaseEstimator):
    """An external pilot underestimates the event risk in the third cell."""

    def __init__(self, column=1, rare=0.004):
        self.column = column
        self.rare = rare

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.arange(2)
        return self

    def predict_proba(self, X):
        p = np.where(np.asarray(X)[:, self.column] == 2, self.rare, 0.25)
        return np.column_stack([1 - p, p])


class _PseudoPilot(RegressorMixin, BaseEstimator):
    def fit(self, X, y, sample_weight=None):
        return self

    def predict(self, X):
        return np.where(np.asarray(X)[:, 0] == 2, 0.03, 0.4)


def _cell_fit(mode, *, index=None, rule="scaled_var", cap=500, cluster=False, coding=None):
    rng = np.random.default_rng(937409101 if index is None else 837409100 + index)
    n = 400
    v = rng.integers(0, 3, n)
    risk = 0.3 if index is None else np.choose(v, [0.25, 0.35, 0.15])
    data = pd.DataFrame(
        {
            "V": v,
            "X": rng.normal(size=n),
            "A": rng.binomial(1, 0.5, n),
            "Y": rng.binomial(1, risk, n),
            "C": np.arange(n) // 2,
        }
    )

    def cells(a, w):
        x = np.eye(3)[w.V.to_numpy().astype(int)]
        h = a * x if index is None else np.column_stack([(1 - a) * x, a * x])
        return h if coding is None else h @ coding

    with warnings.catch_warnings(record=True) as notices:
        warnings.simplefilter("always")
        result = (
            TMLE(
                msm=MSM(
                    design=cells,
                    terms=tuple("abc" if index is None else "abcdef"),
                    design_kind="known",
                ),
                outcome_learner=_CellPilot(rare=0.004 if index is None else 0.015),
                treatment_learner=DummyClassifier(),
                n_folds=5,
                random_state=17,
                simultaneous=False,
                max_iter=cap,
                step_bound=0.5,
                iterate=mode,
                stopping=rule,
            )
            .fit(
                data, outcome="Y", treatment="A", covariates=["V", "X"], id="C" if cluster else None
            )
            .single()
        )
    return next(iter(result.fluctuations.values())), result, [w.category for w in notices]


def _same_estimates(left, right):
    assert left.estimates.keys() == right.estimates.keys()
    for name, e in left.estimates.items():
        other = right.estimates[name]
        assert (e.psi, e.ci, e.support.label) == (other.psi, other.ci, other.support.label)
        np.testing.assert_array_equal(e.influence_curve, other.influence_curve)


def _same_walk(best, last):
    assert best.best_iterate == last.n_iter and last.best_iterate is None
    assert best.converged and last.converged
    assert len(best.trace) == best.n_iter + 1
    np.testing.assert_equal(
        dataclasses.asdict(dataclasses.replace(best, best_iterate=None)), dataclasses.asdict(last)
    )


@pytest.mark.parametrize(
    ("index", "rule", "cluster", "step"),
    [
        (None, "scaled_var", False, 2),
        (2, "scaled_var", True, 4),
        (2, "scaled_var", False, 4),
        (2, "relative", False, 32),
    ],
)
def test_keep_passing_projection(index, rule, cluster, step):
    options = {"index": index, "rule": rule, "cluster": cluster}
    last, ref, expected = _cell_fit("last", cap=step, **options)
    best, result, seen = _cell_fit("best", **options)
    assert seen == expected == []
    _same_walk(best, last)
    _same_estimates(result, ref)


def test_distance_to_solved_projection():
    first, early, _ = _cell_fit("last", cap=1)
    best, result, _ = _cell_fit("best")
    root, solved, _ = _cell_fit("last", rule="relative")
    assert root.converged and first.rule_ratio > 1 >= best.rule_ratio

    def distance(at):
        return max(
            abs(at.estimates[k].psi - e.psi) / e.std_error for k, e in solved.estimates.items()
        )

    assert distance(result) < distance(early)


def test_two_node_projection_keeps_passing_updates():
    rng = np.random.default_rng([11, 0])
    n = 300
    v = rng.integers(0, 3, n)
    y1 = rng.binomial(1, np.choose(v, [0.2, 0.3, 0.15]))
    y2 = np.where(y1 == 1, 1, rng.binomial(1, 0.2, n))
    data = pd.DataFrame(
        {"V": v, "A": rng.binomial(1, 0.5, n), "Y1": y1, "Y2": y2, "C1": 1, "C2": 1}
    )

    def cells(label, h, x):
        c = np.eye(3)[np.asarray(x["V"]).astype(int)]
        a = float(str(label) == "treat")
        return np.column_stack([c * a, c * (1 - a)])

    def run(mode):
        return LTMLE(
            {"treat": 1, "control": 0},
            n_folds=1,
            msm=MSM(design=cells, terms=tuple("abcdef"), design_kind="known", link="logit"),
            outcome_learner=_CellPilot(0, 0.015),
            pseudo_learner=_PseudoPilot(),
            treatment_learner=DummyClassifier(),
            censoring_learner=DummyClassifier(),
            step_bound=0.5,
            stopping="scaled_var",
            iterate=mode,
            max_iter=400,
        ).fit(
            data,
            treatment="A",
            outcome=["Y1", "Y2"],
            baseline=["V"],
            censoring=["C1", "C2"],
            time_varying=[[], []],
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        _same_estimates(run("last"), run("best"))


def test_passing_boundary_keeps_companion(monkeypatch):
    """At equality the Gram statistic wins even when the information norm increased."""
    captured = []
    original = iterative._solve_fluctuation_bounded

    def record(y, q, h, w, mask, **kwargs):
        captured.append((y, q, h, w, mask, kwargs))
        return original(y, q, h, w, mask, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(iterative, "_solve_fluctuation_bounded", record)
        _cell_fit("last", index=2, rule="relative")
    ((y, q, h, w, mask, options),) = captured
    companion = InitialFit(np.full_like(y, 0.4), {a: np.full_like(y, 0.4) for a in h.arms})
    options.update(carry=[companion], warn=False)
    states = []
    state = FreeBasis.state

    def remember(self, fit):
        current = state(self, fit)
        states.append(current)
        return current

    with monkeypatch.context() as patch:
        patch.setattr(FreeBasis, "state", remember)
        last = original(y, q, h, w, mask, **options)
    tol = states[-1].statistic
    assert tol < min(s.statistic for s in states[:-1])
    assert states[-1].norm > min(s.norm for s in states[1:-1])
    options.update(tol=tol, iterate="best")
    best = original(y, q, h, w, mask, **options)
    assert np.any(last.carried[0].observed != companion.observed)
    _same_walk(best, last)


def test_exact_cell_projection_needs_no_step():
    # Each arm in each cell has one event in four and propensity one half.
    v = np.repeat([0, 1], 8)
    a = np.tile(np.repeat([0, 1], 4), 2)
    y = np.tile([1.0, 0.0, 0.0, 0.0], 4)
    x = np.eye(2)[v]
    q = np.full(16, 0.25)
    h = Submodel(2 * x, {0.0: 2 * x, 1.0: 2 * x}, ("a", "b"), "msm", free_basis=True)
    fit = solve_fluctuation(
        y,
        InitialFit(q, {0.0: q, 1.0: q}),
        h,
        np.ones_like(q),
        step_bound=0.5,
        iterate="best",
        floor=FLOOR,
    )
    assert fit.converged and fit.best_iterate == fit.n_iter == 0
    np.testing.assert_array_equal(fit.score, np.zeros(2))
    for arm, p in fit.targeted.arms.items():
        rows = a == arm
        beta = np.linalg.solve(x[rows].T @ x[rows], x[rows].T @ p[rows])
        np.testing.assert_array_equal(beta, [0.25, 0.25])


def test_unsolved_projection_keeps_information_minimum():
    best, result, seen = _cell_fit("best", index=65, cap=4)
    third, ref, _ = _cell_fit("last", index=65, cap=3)
    fourth, _, _ = _cell_fit("last", index=65, cap=4)
    assert best.best_iterate == 3 and best.n_iter == 4
    assert best.rule_ratio == third.rule_ratio > fourth.rule_ratio > 1
    assert best.trace == fourth.trace and ConvergenceWarning in seen
    _same_estimates(result, ref)


def test_passing_score_cannot_clear_separation():
    rng = np.random.default_rng([5, 0])
    g = rng.integers(0, 3, 300)
    y = rng.binomial(1, 0.3, 300).astype(float)
    y[g == 2] = 0
    h = 2 * np.eye(3)[g]
    q = np.full_like(y, 0.25)
    with pytest.warns(ConvergenceWarning):
        fit = solve_fluctuation(
            y,
            InitialFit(q, {1.0: q}),
            Submodel(h, {1.0: h}, tuple("abc"), "msm", free_basis=True),
            np.ones_like(y),
            step_bound=0.5,
            max_iter=500,
            tol=1e-3,
            iterate="best",
            floor=OutcomeFloor(1e-3, 1 - 1e-3),
        )
    assert fit.best_iterate == fit.n_iter < 500
    assert not fit.converged and fit.separation is not None
    assert fit.failure == "separation_suspected"


def test_passing_projection_survives_recoding():
    coding = 10 * np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    plain, ref, _ = _cell_fit("best")
    mixed, result, _ = _cell_fit("best", coding=coding)
    assert plain.best_iterate == mixed.best_iterate == 2
    for attr in ("psi", "influence_curve"):

        def values(r, attr=attr):
            return np.array([getattr(e, attr) for e in r.estimates.values()])

        np.testing.assert_allclose(coding @ values(result), values(ref), atol=1e-10)
    np.testing.assert_allclose(mixed.targeted.observed, plain.targeted.observed)


def test_masked_projection_preserves_row_alignment():
    rng = np.random.default_rng(937409101)
    n = 400
    v = rng.integers(0, 3, n)
    h = 2 * np.eye(3)[v]
    q = np.where(v == 2, 0.004, 0.25)
    y = rng.binomial(1, 0.3, n).astype(float)
    mask = np.arange(n) % 13 != 0
    y[~mask] = np.nan
    w = (np.arange(n) % 11 != 0).astype(float)
    folds = np.arange(n) % 5

    def run(rows, mode):
        x = h[rows]
        p = q[rows]
        return solve_fluctuation(
            y[rows],
            InitialFit(p, {1.0: p}),
            Submodel(x, {1.0: x}, tuple("abc"), "msm", free_basis=True),
            w[rows],
            mask[rows],
            step_bound=0.5,
            stopping="scaled_var",
            stop=StopContext(None, 1.0),
            iterate=mode,
            floor=FLOOR,
            max_iter=500,
        )

    for fold in range(5):
        rows = np.flatnonzero(folds == fold)
        perm = rng.permutation(len(rows))
        ref = run(rows, "last")
        moved = run(rows[perm], "best")
        assert ref.converged and moved.best_iterate == ref.n_iter
        np.testing.assert_allclose(moved.targeted.observed, ref.targeted.observed[perm], atol=1e-10)
